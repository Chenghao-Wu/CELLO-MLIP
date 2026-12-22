"""Triton kernels for the per-atom quadratic invariants of inference (2026-12-15).

gram   g[n, idx(a, b)] = sum_m x[n, m, a] x[n, m, b] for a <= b (row-major upper triangle, the
       order of torch.triu_indices and of cello.model.gram); backward dx[n, m, a] =
       sum_b D[n, a, b] x[n, m, b] with D the symmetric matrix of dE/dg (diagonal doubled).
cross  c[n, a * B + b] = sum_m x[n, m, a] y[n, m, b] (the second layer's cross terms between the
       message sums and the first-layer tensors); backward dx = D y, dy = D^T x.

The PyTorch forms (broadcast products, index_select) write and read several per-atom temporaries
of (2l+1) x pairs floats each - most of a two-layer model's memory traffic per step. Here one
program handles a block of atoms, keeps the products in registers and writes only the result.
First derivatives only (inference, forces and stress); training keeps the autograd path.
"""

import torch
import triton
import triton.language as tl

ATOMS = 16  # atoms per program
WARPS = 4


@triton.jit
def _gram_fwd(x_ptr, out_ptr, N, M: tl.constexpr, C: tl.constexpr, CP: tl.constexpr,
              BA: tl.constexpr):
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    a = tl.arange(0, CP)
    nm = n < N
    acc = tl.zeros((BA, CP, CP), dtype=tl.float32)
    for m in tl.static_range(M):
        xm = tl.load(x_ptr + (n[:, None] * M + m) * C + a[None, :], mask=nm[:, None] & (a[None, :] < C),
                     other=0.0)
        acc += xm[:, :, None] * xm[:, None, :]
    P: tl.constexpr = C * (C + 1) // 2
    ra = a[:, None]
    rb = a[None, :]
    idx = ra * C - (ra * (ra - 1)) // 2 + (rb - ra)
    keep = (ra <= rb) & (rb < C)
    tl.store(out_ptr + n[:, None, None] * P + idx[None], acc, mask=nm[:, None, None] & keep[None])


@triton.jit
def _gram_bwd(x_ptr, g_ptr, dx_ptr, N, M: tl.constexpr, C: tl.constexpr, CP: tl.constexpr,
              BA: tl.constexpr):
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    a = tl.arange(0, CP)
    nm = n < N
    P: tl.constexpr = C * (C + 1) // 2
    lo = tl.minimum(a[:, None], a[None, :])
    hi = tl.maximum(a[:, None], a[None, :])
    idx = lo * C - (lo * (lo - 1)) // 2 + (hi - lo)
    inside = (a[:, None] < C) & (a[None, :] < C)
    D = tl.load(g_ptr + n[:, None, None] * P + idx[None], mask=nm[:, None, None] & inside[None], other=0.0)
    D = tl.where((a[:, None] == a[None, :])[None], 2.0 * D, D)
    for m in tl.static_range(M):
        xm = tl.load(x_ptr + (n[:, None] * M + m) * C + a[None, :], mask=nm[:, None] & (a[None, :] < C),
                     other=0.0)
        dxm = tl.sum(D * xm[:, None, :], axis=2)
        tl.store(dx_ptr + (n[:, None] * M + m) * C + a[None, :], dxm, mask=nm[:, None] & (a[None, :] < C))


@triton.jit
def _cross_fwd(x_ptr, y_ptr, out_ptr, N, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
               AP: tl.constexpr, BP: tl.constexpr, BA: tl.constexpr):
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    a = tl.arange(0, AP)
    b = tl.arange(0, BP)
    nm = n < N
    acc = tl.zeros((BA, AP, BP), dtype=tl.float32)
    for m in tl.static_range(M):
        xm = tl.load(x_ptr + (n[:, None] * M + m) * A + a[None, :], mask=nm[:, None] & (a[None, :] < A),
                     other=0.0)
        ym = tl.load(y_ptr + (n[:, None] * M + m) * B + b[None, :], mask=nm[:, None] & (b[None, :] < B),
                     other=0.0)
        acc += xm[:, :, None] * ym[:, None, :]
    keep = (a[:, None] < A) & (b[None, :] < B)
    tl.store(out_ptr + n[:, None, None] * (A * B) + (a[:, None] * B + b[None, :])[None], acc,
             mask=nm[:, None, None] & keep[None])


@triton.jit
def _cross_bwd(x_ptr, y_ptr, g_ptr, dx_ptr, dy_ptr, N, M: tl.constexpr, A: tl.constexpr,
               B: tl.constexpr, AP: tl.constexpr, BP: tl.constexpr, BA: tl.constexpr):
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    a = tl.arange(0, AP)
    b = tl.arange(0, BP)
    nm = n < N
    keep = (a[:, None] < A) & (b[None, :] < B)
    D = tl.load(g_ptr + n[:, None, None] * (A * B) + (a[:, None] * B + b[None, :])[None],
                mask=nm[:, None, None] & keep[None], other=0.0)
    for m in tl.static_range(M):
        xa = nm[:, None] & (a[None, :] < A)
        yb = nm[:, None] & (b[None, :] < B)
        xm = tl.load(x_ptr + (n[:, None] * M + m) * A + a[None, :], mask=xa, other=0.0)
        ym = tl.load(y_ptr + (n[:, None] * M + m) * B + b[None, :], mask=yb, other=0.0)
        tl.store(dx_ptr + (n[:, None] * M + m) * A + a[None, :], tl.sum(D * ym[:, None, :], axis=2), mask=xa)
        tl.store(dy_ptr + (n[:, None] * M + m) * B + b[None, :], tl.sum(D * xm[:, :, None], axis=1), mask=yb)


def _pad(k):
    return max(2, triton.next_power_of_2(k))


class Gram(torch.autograd.Function):
    """[N, M, C] -> [N, C (C + 1) / 2] in torch.triu_indices order."""

    @staticmethod
    def forward(ctx, x):
        x32 = x.detach().float().contiguous()
        n, m, c = x32.shape
        out = x32.new_zeros(n, c * (c + 1) // 2)
        if n and c:
            _gram_fwd[(triton.cdiv(n, ATOMS),)](x32, out, n, M=m, C=c, CP=_pad(c), BA=ATOMS, num_warps=WARPS)
        ctx.save_for_backward(x32)
        ctx.dtype = x.dtype
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton Gram invariants support first derivatives only")
        (x32,) = ctx.saved_tensors
        n, m, c = x32.shape
        dx = torch.zeros_like(x32)
        if n and c:
            _gram_bwd[(triton.cdiv(n, ATOMS),)](x32, grad.float().contiguous(), dx, n, M=m, C=c, CP=_pad(c),
                                               BA=ATOMS, num_warps=WARPS)
        return dx.to(ctx.dtype)


class Cross(torch.autograd.Function):
    """x [N, M, A], y [N, M, B] -> [N, A B] = sum over m of x_a y_b, flattened a-major."""

    @staticmethod
    def forward(ctx, x, y):
        x32, y32 = x.detach().float().contiguous(), y.detach().float().contiguous()
        n, m, a = x32.shape
        b = y32.shape[2]
        out = x32.new_zeros(n, a * b)
        if n and a and b:
            _cross_fwd[(triton.cdiv(n, ATOMS),)](x32, y32, out, n, M=m, A=a, B=b, AP=_pad(a), BP=_pad(b),
                                                BA=ATOMS, num_warps=WARPS)
        ctx.save_for_backward(x32, y32)
        ctx.dtypes = (x.dtype, y.dtype)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton cross invariants support first derivatives only")
        x32, y32 = ctx.saved_tensors
        n, m, a = x32.shape
        b = y32.shape[2]
        dx, dy = torch.zeros_like(x32), torch.zeros_like(y32)
        if n and a and b:
            _cross_bwd[(triton.cdiv(n, ATOMS),)](x32, y32, grad.float().contiguous(), dx, dy, n, M=m, A=a, B=b,
                                                AP=_pad(a), BP=_pad(b), BA=ATOMS, num_warps=WARPS)
        return dx.to(ctx.dtypes[0]), dy.to(ctx.dtypes[1])


def gram(x, p=None, q=None):
    """Drop-in for cello.model.gram with the full upper triangle (p, q = triu_indices)."""
    return Gram.apply(x)


def cross(x, y):
    return Cross.apply(x, y)


# Fused layers (2026-12-15): the RMS gate, the l = 0 features, the Gram blocks and (layer 2) the
# cross terms of one layer in one kernel per block of atoms, reading the flat bond sums of the
# edge kernels and writing the readout features directly; the backward writes one contiguous
# gradient of the flat sums (no per-order views to accumulate). Gate: f = (1 + S <x^2>)^(-1/2)
# with S = 1 / (sigma kappa)^2 and <x^2> the mean square over all channels and components.


@triton.jit
def _rows(ptr, n, nm, ROW: tl.constexpr, OFF: tl.constexpr, C: tl.constexpr, CP: tl.constexpr):
    """[BA, CP] rows ptr[n, OFF + c] of a [N, ROW] array."""
    c = tl.arange(0, CP)
    return tl.load(ptr + n[:, None] * ROW + OFF + c[None, :], mask=nm[:, None] & (c[None, :] < C), other=0.0)


@triton.jit
def _put(ptr, n, nm, ROW: tl.constexpr, OFF: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, val):
    c = tl.arange(0, CP)
    tl.store(ptr + n[:, None] * ROW + OFF + c[None, :], val, mask=nm[:, None] & (c[None, :] < C))


@triton.jit
def _sumsq(ptr, n, nm, ROW: tl.constexpr, OFF: tl.constexpr, L: tl.constexpr, C: tl.constexpr,
           CP: tl.constexpr):
    acc = tl.zeros((n.shape[0],), dtype=tl.float32)
    for m in tl.static_range(2 * L + 1):
        x = _rows(ptr, n, nm, ROW, OFF + m * C, C, CP)
        acc += tl.sum(x * x, axis=1)
    return acc


@triton.jit
def _gram_store(x_ptr, n, nm, ROW: tl.constexpr, OFF: tl.constexpr, L: tl.constexpr, C: tl.constexpr,
                CP: tl.constexpr, f, out_ptr, OROW: tl.constexpr, OOFF: tl.constexpr,
                g_ptr, GROW: tl.constexpr, WRITE_G: tl.constexpr):
    """Gram block of the gated rows f x[n, OFF + m C + c] into out[n, OOFF + idx(a, b)]; with WRITE_G
    also the gated rows into g[n, m C + c]."""
    a = tl.arange(0, CP)
    acc = tl.zeros((n.shape[0], CP, CP), dtype=tl.float32)
    for m in tl.static_range(2 * L + 1):
        xm = _rows(x_ptr, n, nm, ROW, OFF + m * C, C, CP) * f[:, None]
        if WRITE_G:
            _put(g_ptr, n, nm, GROW, m * C, C, CP, xm)
        acc += xm[:, :, None] * xm[:, None, :]
    ra = a[:, None]
    rb = a[None, :]
    idx = ra * C - (ra * (ra - 1)) // 2 + (rb - ra)
    keep = (ra <= rb) & (rb < C)
    tl.store(out_ptr + n[:, None, None] * OROW + OOFF + idx[None], acc, mask=nm[:, None, None] & keep[None])


@triton.jit
def _gram_matrix(g_ptr, n, nm, GROW, GOFF: tl.constexpr, C: tl.constexpr, CP: tl.constexpr):
    """Symmetric D[n, a, b] from dE/d(Gram) entries (diagonal doubled)."""
    a = tl.arange(0, CP)
    lo = tl.minimum(a[:, None], a[None, :])
    hi = tl.maximum(a[:, None], a[None, :])
    idx = lo * C - (lo * (lo - 1)) // 2 + (hi - lo)
    inside = (a[:, None] < C) & (a[None, :] < C)
    D = tl.load(g_ptr + n[:, None, None] * GROW + GOFF + idx[None], mask=nm[:, None, None] & inside[None], other=0.0)
    return tl.where((a[:, None] == a[None, :])[None], 2.0 * D, D)


@triton.jit
def _layer1_fwd(x_ptr, feat_ptr, g1_ptr, g2_ptr, g3_ptr, f_ptr, N, S,
                C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                CP0: tl.constexpr, CP1: tl.constexpr, CP2: tl.constexpr, CP3: tl.constexpr,
                BA: tl.constexpr):
    """x [N, M1] first-layer sums -> feat [N, C0 + P1 + P2 + P3] (gated l = 0, Gram blocks) and the
    gated tensors g_l [N, (2l + 1) C_l]; f [N] the gate factor."""
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    nm = n < N
    M1: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    F: tl.constexpr = C0 + C1 * (C1 + 1) // 2 + C2 * (C2 + 1) // 2 + C3 * (C3 + 1) // 2
    ms = _sumsq(x_ptr, n, nm, M1, 0, 0, C0, CP0) + _sumsq(x_ptr, n, nm, M1, C0, 1, C1, CP1)
    ms += _sumsq(x_ptr, n, nm, M1, C0 + 3 * C1, 2, C2, CP2)
    if C3 > 0:
        ms += _sumsq(x_ptr, n, nm, M1, C0 + 3 * C1 + 5 * C2, 3, C3, CP3)
    f = 1.0 / tl.sqrt(1.0 + S * ms / M1)
    tl.store(f_ptr + n, f, mask=nm)
    _put(feat_ptr, n, nm, F, 0, C0, CP0, _rows(x_ptr, n, nm, M1, 0, C0, CP0) * f[:, None])
    _gram_store(x_ptr, n, nm, M1, C0, 1, C1, CP1, f, feat_ptr, F, C0, g1_ptr, 3 * C1, True)
    _gram_store(x_ptr, n, nm, M1, C0 + 3 * C1, 2, C2, CP2, f, feat_ptr, F, C0 + C1 * (C1 + 1) // 2,
                g2_ptr, 5 * C2, True)
    if C3 > 0:
        _gram_store(x_ptr, n, nm, M1, C0 + 3 * C1 + 5 * C2, 3, C3, CP3, f, feat_ptr, F,
                    C0 + C1 * (C1 + 1) // 2 + C2 * (C2 + 1) // 2, g3_ptr, 7 * C3, True)


@triton.jit
def _gated_grad(x_ptr, n, nm, ROW: tl.constexpr, OFF: tl.constexpr, L: tl.constexpr, C: tl.constexpr,
                CP: tl.constexpr, f, D, dg_ptr, DGROW: tl.constexpr, HAS_DG: tl.constexpr, out_ptr):
    """dE/d(gated rows) of one order: D (f x_m) (+ the direct gradient dg); written to out[n, OFF + ...]
    (scratch for the gate pass); returns sum over rows of (dE/d gated) . x."""
    dot = tl.zeros((n.shape[0],), dtype=tl.float32)
    for m in tl.static_range(2 * L + 1):
        xm = _rows(x_ptr, n, nm, ROW, OFF + m * C, C, CP)
        dgm = tl.sum(D * (xm * f[:, None])[:, None, :], axis=2)
        if HAS_DG:
            dgm += _rows(dg_ptr, n, nm, DGROW, m * C, C, CP)
        _put(out_ptr, n, nm, ROW, OFF + m * C, C, CP, dgm)
        dot += tl.sum(dgm * xm, axis=1)
    return dot


@triton.jit
def _gate_back(x_ptr, out_ptr, n, nm, ROW: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, f, k):
    """In place: out = f out - k x over a row segment of width C (k = f^3 S dot / width)."""
    xm = _rows(x_ptr, n, nm, ROW, 0, C, CP)
    om = _rows(out_ptr, n, nm, ROW, 0, C, CP)
    _put(out_ptr, n, nm, ROW, 0, C, CP, om * f[:, None] - k[:, None] * xm)


@triton.jit
def _layer1_bwd(x_ptr, f_ptr, dfeat_ptr, FROW, dg1_ptr, dg2_ptr, dg3_ptr, dx_ptr, N, S,
                C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                CP0: tl.constexpr, CP1: tl.constexpr, CP2: tl.constexpr, CP3: tl.constexpr,
                HAS1: tl.constexpr, HAS2: tl.constexpr, HAS3: tl.constexpr, MP: tl.constexpr,
                BA: tl.constexpr):
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    nm = n < N
    M1: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    P1: tl.constexpr = C1 * (C1 + 1) // 2
    P2: tl.constexpr = C2 * (C2 + 1) // 2
    f = tl.load(f_ptr + n, mask=nm, other=1.0)
    c0 = tl.arange(0, CP0)
    dg0 = tl.load(dfeat_ptr + n[:, None] * FROW + c0[None, :], mask=nm[:, None] & (c0[None, :] < C0), other=0.0)
    _put(dx_ptr, n, nm, M1, 0, C0, CP0, dg0)
    dot = tl.sum(dg0 * _rows(x_ptr, n, nm, M1, 0, C0, CP0), axis=1)
    D = _gram_matrix(dfeat_ptr, n, nm, FROW, C0, C1, CP1)
    dot += _gated_grad(x_ptr, n, nm, M1, C0, 1, C1, CP1, f, D, dg1_ptr, 3 * C1, HAS1, dx_ptr)
    D = _gram_matrix(dfeat_ptr, n, nm, FROW, C0 + P1, C2, CP2)
    dot += _gated_grad(x_ptr, n, nm, M1, C0 + 3 * C1, 2, C2, CP2, f, D, dg2_ptr, 5 * C2, HAS2, dx_ptr)
    if C3 > 0:
        D = _gram_matrix(dfeat_ptr, n, nm, FROW, C0 + P1 + P2, C3, CP3)
        dot += _gated_grad(x_ptr, n, nm, M1, C0 + 3 * C1 + 5 * C2, 3, C3, CP3, f, D, dg3_ptr, 7 * C3, HAS3,
                           dx_ptr)
    tl.debug_barrier()
    k = f * f * f * S * dot / M1
    c = tl.arange(0, MP)
    for start in tl.static_range(0, M1, MP):
        xm = tl.load(x_ptr + n[:, None] * M1 + start + c[None, :], mask=nm[:, None] & (start + c[None, :] < M1),
                     other=0.0)
        om = tl.load(dx_ptr + n[:, None] * M1 + start + c[None, :], mask=nm[:, None] & (start + c[None, :] < M1),
                     other=0.0)
        tl.store(dx_ptr + n[:, None] * M1 + start + c[None, :], om * f[:, None] - k[:, None] * xm,
                 mask=nm[:, None] & (start + c[None, :] < M1))


@triton.jit
def _cross_store(a_ptr, n, nm, AROW: tl.constexpr, AOFF: tl.constexpr, L: tl.constexpr, C: tl.constexpr,
                 CP: tl.constexpr, f, b_ptr, B: tl.constexpr, BP: tl.constexpr, out_ptr, OROW: tl.constexpr,
                 OOFF: tl.constexpr):
    """out[n, OOFF + a B + b] = sum_m f a[n, AOFF + m C + a] b_l[n, m B + b]."""
    a = tl.arange(0, CP)
    b = tl.arange(0, BP)
    acc = tl.zeros((n.shape[0], CP, BP), dtype=tl.float32)
    for m in tl.static_range(2 * L + 1):
        am = _rows(a_ptr, n, nm, AROW, AOFF + m * C, C, CP) * f[:, None]
        bm = _rows(b_ptr, n, nm, (2 * L + 1) * B, m * B, B, BP)
        acc += am[:, :, None] * bm[:, None, :]
    keep = (a[:, None] < C) & (b[None, :] < B)
    tl.store(out_ptr + n[:, None, None] * OROW + OOFF + (a[:, None] * B + b[None, :])[None], acc,
             mask=nm[:, None, None] & keep[None])


@triton.jit
def _layer2_order_fwd(a_ptr, n, nm, MA: tl.constexpr, L: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, f,
                      b_ptr, B: tl.constexpr, BP: tl.constexpr, x_ptr, W2: tl.constexpr, OFF: tl.constexpr):
    _gram_store(a_ptr, n, nm, MA, L * L * C, L, C, CP, f, x_ptr, W2, OFF, a_ptr, 1, False)
    if B > 0:
        _cross_store(a_ptr, n, nm, MA, L * L * C, L, C, CP, f, b_ptr, B, BP, x_ptr, W2, OFF + C * (C + 1) // 2)


@triton.jit
def _layer2_fwd(a_ptr, b1_ptr, b2_ptr, b3_ptr, x_ptr, f_ptr, N, S,
                C: tl.constexpr, CP: tl.constexpr, LMAX: tl.constexpr,
                B1: tl.constexpr, B2: tl.constexpr, B3: tl.constexpr,
                BP1: tl.constexpr, BP2: tl.constexpr, BP3: tl.constexpr, W2: tl.constexpr, BA: tl.constexpr):
    """Second-layer sums a [N, (LMAX + 1)^2 C] and gated first-layer tensors b_l [N, (2l + 1) B_l] ->
    x2 [N, W2]: gated l = 0 sums, then per l >= 1 the Gram block and the cross terms (model.second)."""
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    nm = n < N
    MA: tl.constexpr = (LMAX + 1) * (LMAX + 1) * C
    P: tl.constexpr = C * (C + 1) // 2
    ms = _sumsq(a_ptr, n, nm, MA, 0, 0, C, CP)
    if LMAX >= 1:
        ms += _sumsq(a_ptr, n, nm, MA, C, 1, C, CP)
    if LMAX >= 2:
        ms += _sumsq(a_ptr, n, nm, MA, 4 * C, 2, C, CP)
    if LMAX >= 3:
        ms += _sumsq(a_ptr, n, nm, MA, 9 * C, 3, C, CP)
    f = 1.0 / tl.sqrt(1.0 + S * ms / MA)
    tl.store(f_ptr + n, f, mask=nm)
    _put(x_ptr, n, nm, W2, 0, C, CP, _rows(a_ptr, n, nm, MA, 0, C, CP) * f[:, None])
    if LMAX >= 1:
        _layer2_order_fwd(a_ptr, n, nm, MA, 1, C, CP, f, b1_ptr, B1, BP1, x_ptr, W2, C)
    if LMAX >= 2:
        _layer2_order_fwd(a_ptr, n, nm, MA, 2, C, CP, f, b2_ptr, B2, BP2, x_ptr, W2, C + P + C * B1)
    if LMAX >= 3:
        _layer2_order_fwd(a_ptr, n, nm, MA, 3, C, CP, f, b3_ptr, B3, BP3, x_ptr, W2, C + 2 * P + C * (B1 + B2))


@triton.jit
def _layer2_order_bwd(a_ptr, n, nm, MA: tl.constexpr, L: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, f,
                      b_ptr, B: tl.constexpr, BP: tl.constexpr, dx_ptr, XROW, OFF: tl.constexpr,
                      da_ptr, db_ptr):
    """dE/d(gated a_l) into da (scratch) and dE/db_l into db; returns sum (dE/d gated a) . a."""
    D = _gram_matrix(dx_ptr, n, nm, XROW, OFF, C, CP)
    a = tl.arange(0, CP)
    b = tl.arange(0, BP)
    if B > 0:
        keep = (a[:, None] < C) & (b[None, :] < B)
        Dc = tl.load(dx_ptr + n[:, None, None] * XROW + OFF + C * (C + 1) // 2 + (a[:, None] * B + b[None, :])[None],
                     mask=nm[:, None, None] & keep[None], other=0.0)
    dot = tl.zeros((n.shape[0],), dtype=tl.float32)
    for m in tl.static_range(2 * L + 1):
        am = _rows(a_ptr, n, nm, MA, L * L * C + m * C, C, CP)
        gm = am * f[:, None]
        dam = tl.sum(D * gm[:, None, :], axis=2)
        if B > 0:
            bm = _rows(b_ptr, n, nm, (2 * L + 1) * B, m * B, B, BP)
            dam += tl.sum(Dc * bm[:, None, :], axis=2)
            _put(db_ptr, n, nm, (2 * L + 1) * B, m * B, B, BP, tl.sum(Dc * gm[:, :, None], axis=1))
        _put(da_ptr, n, nm, MA, L * L * C + m * C, C, CP, dam)
        dot += tl.sum(dam * am, axis=1)
    return dot


@triton.jit
def _layer2_bwd(a_ptr, b1_ptr, b2_ptr, b3_ptr, f_ptr, dx_ptr, XROW, da_ptr, db1_ptr, db2_ptr, db3_ptr, N, S,
                C: tl.constexpr, CP: tl.constexpr, LMAX: tl.constexpr,
                B1: tl.constexpr, B2: tl.constexpr, B3: tl.constexpr,
                BP1: tl.constexpr, BP2: tl.constexpr, BP3: tl.constexpr, MP: tl.constexpr, BA: tl.constexpr):
    n = tl.program_id(0) * BA + tl.arange(0, BA)
    nm = n < N
    MA: tl.constexpr = (LMAX + 1) * (LMAX + 1) * C
    P: tl.constexpr = C * (C + 1) // 2
    f = tl.load(f_ptr + n, mask=nm, other=1.0)
    c = tl.arange(0, CP)
    d0 = tl.load(dx_ptr + n[:, None] * XROW + c[None, :], mask=nm[:, None] & (c[None, :] < C), other=0.0)
    _put(da_ptr, n, nm, MA, 0, C, CP, d0)
    dot = tl.sum(d0 * _rows(a_ptr, n, nm, MA, 0, C, CP), axis=1)
    if LMAX >= 1:
        dot += _layer2_order_bwd(a_ptr, n, nm, MA, 1, C, CP, f, b1_ptr, B1, BP1, dx_ptr, XROW, C, da_ptr, db1_ptr)
    if LMAX >= 2:
        dot += _layer2_order_bwd(a_ptr, n, nm, MA, 2, C, CP, f, b2_ptr, B2, BP2, dx_ptr, XROW, C + P + C * B1,
                                 da_ptr, db2_ptr)
    if LMAX >= 3:
        dot += _layer2_order_bwd(a_ptr, n, nm, MA, 3, C, CP, f, b3_ptr, B3, BP3, dx_ptr, XROW,
                                 C + 2 * P + C * (B1 + B2), da_ptr, db3_ptr)
    tl.debug_barrier()
    k = f * f * f * S * dot / MA
    cc = tl.arange(0, MP)
    for start in tl.static_range(0, MA, MP):
        msk = nm[:, None] & (start + cc[None, :] < MA)
        am = tl.load(a_ptr + n[:, None] * MA + start + cc[None, :], mask=msk, other=0.0)
        om = tl.load(da_ptr + n[:, None] * MA + start + cc[None, :], mask=msk, other=0.0)
        tl.store(da_ptr + n[:, None] * MA + start + cc[None, :], om * f[:, None] - k[:, None] * am, mask=msk)


LAYER_ATOMS = 8  # atoms per program of the fused layer kernels


def _gate_constant(model, sigma):
    """S = 1 / (sigma kappa)^2 (0 without a gate or with an uncalibrated, infinite sigma)."""
    if not model.cfg.gate:
        return 0.0
    s = float(sigma)
    return 0.0 if s == float("inf") else 1.0 / (s * s * model.cfg.gate ** 2)


class Layer1(torch.autograd.Function):
    """Flat first-layer sums [N, M1] -> (features [N, C0 + sum P_l], gated b_1, b_2, b_3)."""

    @staticmethod
    def forward(ctx, x, S, c):
        x32 = x.detach().float().contiguous()
        n = len(x32)
        F = c[0] + sum(k * (k + 1) // 2 for k in c[1:])
        feat = x32.new_zeros(n, F)
        g = [x32.new_zeros(n, 2 * l + 1, k) for l, k in enumerate(c[1:], start=1)]
        f = x32.new_ones(n)
        meta = dict(C0=c[0], C1=c[1], C2=c[2], C3=c[3], **{f"CP{l}": _pad(k) for l, k in enumerate(c)})
        if n:
            _layer1_fwd[(triton.cdiv(n, LAYER_ATOMS),)](x32, feat, *g, f, n, S, BA=LAYER_ATOMS, num_warps=WARPS,
                                                         **meta)
        ctx.save_for_backward(x32, f)
        ctx.S, ctx.meta, ctx.F = S, meta, F
        return (feat, *g)

    @staticmethod
    def backward(ctx, dfeat, dg1, dg2, dg3):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton layer kernels support first derivatives only")
        x32, f = ctx.saved_tensors
        n, m1 = x32.shape
        dx = torch.zeros_like(x32)
        dfeat = dfeat.float() if dfeat is not None else x32.new_zeros(n, ctx.F)
        if dfeat.stride(1) != 1:
            dfeat = dfeat.contiguous()
        dgs = [t.float().contiguous() if t is not None else None for t in (dg1, dg2, dg3)]
        if n:
            _layer1_bwd[(triton.cdiv(n, LAYER_ATOMS),)](
                x32, f, dfeat, dfeat.stride(0), *[t if t is not None else x32 for t in dgs], dx, n, ctx.S,
                HAS1=dgs[0] is not None, HAS2=dgs[1] is not None, HAS3=dgs[2] is not None,
                MP=triton.next_power_of_2(min(m1, 64)), BA=LAYER_ATOMS, num_warps=WARPS, **ctx.meta)
        return dx, None, None


class Layer2(torch.autograd.Function):
    """Flat second-layer sums [N, (L + 1)^2 C] and gated b_1..b_3 -> x2 [N, W2] (model.second order)."""

    @staticmethod
    def forward(ctx, a, b1, b2, b3, S, C, L):
        a32 = a.detach().float().contiguous()
        bs = [t.detach().float().contiguous() for t in (b1, b2, b3)]
        n = len(a32)
        B = [t.shape[2] for t in bs]
        P = C * (C + 1) // 2
        W2 = C + L * P + C * sum(B[:L])
        x = a32.new_zeros(n, W2)
        f = a32.new_ones(n)
        meta = dict(C=C, CP=_pad(C), LMAX=L, B1=B[0], B2=B[1], B3=B[2], BP1=_pad(B[0]), BP2=_pad(B[1]),
                    BP3=_pad(B[2]))
        if n:
            _layer2_fwd[(triton.cdiv(n, LAYER_ATOMS),)](a32, *bs, x, f, n, S, W2=W2, BA=LAYER_ATOMS,
                                                         num_warps=WARPS, **meta)
        ctx.save_for_backward(a32, *bs, f)
        ctx.S, ctx.meta, ctx.W2 = S, meta, W2
        return x

    @staticmethod
    def backward(ctx, dx):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton layer kernels support first derivatives only")
        a32, b1, b2, b3, f = ctx.saved_tensors
        n, ma = a32.shape
        dx = dx.float()
        if dx.stride(1) != 1:
            dx = dx.contiguous()
        da = torch.zeros_like(a32)
        dbs = [torch.zeros_like(t) for t in (b1, b2, b3)]
        if n:
            _layer2_bwd[(triton.cdiv(n, LAYER_ATOMS),)](a32, b1, b2, b3, f, dx, dx.stride(0), da, *dbs, n, ctx.S,
                                                         MP=triton.next_power_of_2(min(ma, 64)), BA=LAYER_ATOMS,
                                                         num_warps=WARPS, **ctx.meta)
        return da, *dbs, None, None, None


def layer1(model, z, flat):
    """model.layer1 from the flat first-layer sums, with the gate, l = 0 features and Gram blocks in
    one kernel (Layer1); the bispectrum and the readout trunk as in the model."""

    from .model import bound, invariants, quartic

    cfg = model.cfg
    c = [f.out_features for f in model.filters]
    S = _gate_constant(model, model.sigma1) if cfg.gate else 0.0
    feat, *tensors = Layer1.apply(flat, S, tuple(c))
    aux = [model.embed(z), feat]
    out = {"b": tensors}
    if cfg.local != "G":
        v, Q, T = model._project(model.project, tensors, model.pscale)
        bisp, u = invariants(v, Q, T, model._index())
        out.update(v=v, Q=Q, T=T, Qv=u, bispectrum=bisp)
        aux.append(bisp * model.bscale)
        if cfg.local == "GBQ":
            out["quartic"] = quartic(u)
            aux.append(out["quartic"] * model.qscale)
    inputs = torch.cat(aux, 1)
    out["inputs"] = inputs
    if cfg.squash:
        inputs = bound(inputs, cfg.squash)
    out["h"] = model.act(model.lin1, inputs)
    if cfg.depth >= 3:
        out["h"] = model.hidden(model.lin2, out["h"])
    return out


def layer2(model, h1, tensors, flat):
    """model.layer2 from the flat second-layer sums (gate, Gram, cross terms in one kernel)."""

    from .model import bound

    cfg = model.cfg
    S = _gate_constant(model, model.sigma2) if cfg.gate else 0.0
    x2 = Layer2.apply(flat, *tensors, S, cfg.channels2, cfg.lmax2)
    if cfg.squash:
        x2 = bound(x2, cfg.squash)
    return model.hidden(model.mix2, torch.cat([h1, x2], 1), h1)



class Wide:
    """Gram and cross invariants of wide orders (beyond INVARIANT_MAX_C) as batched matrix products:
    [N, C, C] products and one gather, instead of the broadcast forms' (2l+1) x pairs temporaries."""

    _index = {}

    @classmethod
    def gram(cls, x, p=None, q=None):
        c = x.shape[2]
        key = (c, str(x.device))
        if key not in cls._index:
            a, b = torch.triu_indices(c, c, device=x.device)
            cls._index[key] = a * c + b
        return torch.matmul(x.transpose(1, 2), x).flatten(1).index_select(1, cls._index[key])

    @staticmethod
    def cross(x, y):
        return torch.matmul(x.transpose(1, 2), y).flatten(1)
