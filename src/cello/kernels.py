"""Triton kernels for full-element inference (pair or neighbor radial modulation).

moments_fwd   one program per atom over its CSR edge range (edges sorted by i):
              b_l[n, m, c] = sum_e Y_lm(u_e) w_lc(e); deterministic, no per-edge storage.
moments_bwd   one program per block of edges: recompute r, u, Y, dY/du, the radial
              functions and their r-derivatives, contract with dE/db[i_e] and write
              dE/dd_e = (dE/dr) u + (I - u u^T) dE/du / r.
coupling      one program per atom: energy 1/2 sum_k w_k s_nk s_jk (+ vector terms),
              dE/ds_n = sum_e w_e s_j and dE/dp_n accumulated over the atom's own edges,
              which is exact for a full list where every edge has its reverse, and the
              explicit dE/dd_e of each edge. One pass, no atomics.
messages      second layer of two-layer models, A2_l[n, m, c] = sum_e Y_lm(u_e) R2_lc(r_e)
              m_{j_e, c}: forward one program per atom (as moments_fwd); backward one
              program per block of edges for dE/dd_e (as moments_bwd, the radial
              functions times m_j) and one program per atom for dE/dm_n, gathered over the
              atom's own edges with Y_lm(-u) = (-1)^l Y_lm(u) (full list, every edge has
              its reverse). Deterministic, no atomics. Orientation-aware messages (2026-12-17): the
              edge messages s_e = m_j + U' o_e are formed once per edge from the neighbour's sender
              tensors (_edge_messages, the mixing as tensor-core dots) and read per edge by the bond
              sums; backward in two deterministic per-atom passes: dE/ds per edge and the
              direction part of dE/dd that o_e adds (_edge_messages_h, own edges), then dE/dm and
              dE/dt summed over each atom's incoming edges (_edge_messages_gather, edges by j).

Radial functions are analytic by default; with LUT_SPACING set they come from a table of
(g, dg/dr) with cubic Hermite interpolation (C1: continuous forces, curvature jumps at grid
points), for the lookup-versus-analytic comparison of the plan.

Shapes follow cello.fused: moments are concatenated per l as (2l+1, c_l) row-major.
Validated against cello.fused with TRITON_INTERPRET=1 on CPU (tests/test_kernels.py) and
on a GPU (tests/test_gpu.py).
"""

import torch
import triton
import triton.language as tl

from .basis import FIRST, TAPER


@triton.jit
def _harmonics(x, y, z):
    """The 16 real harmonics of cello.basis.harmonics."""
    y0 = x * 0 + 1.0
    y4 = 1.7320508075688772 * x * y
    y5 = 1.7320508075688772 * y * z
    y6 = 0.5 * (3 * z * z - 1)
    y7 = 1.7320508075688772 * x * z
    y8 = 0.8660254037844386 * (x * x - y * y)
    y9 = 0.7905694150420949 * y * (3 * x * x - y * y)
    y10 = 3.872983346207417 * x * y * z
    y11 = 0.6123724356957945 * y * (5 * z * z - 1)
    y12 = 0.5 * z * (5 * z * z - 3)
    y13 = 0.6123724356957945 * x * (5 * z * z - 1)
    y14 = 1.9364916731037085 * z * (x * x - y * y)
    y15 = 0.7905694150420949 * x * (x * x - 3 * y * y)
    return y0, x, y, z, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15


@triton.jit
def _pick(col, a0, a1, a2, a3, a4, a5, a6):
    """Assemble up to seven [E] vectors into an [E, 8] block (column index col [1, 8])."""
    out = tl.where(col == 0, a0[:, None], 0.0)
    out = tl.where(col == 1, a1[:, None], out)
    out = tl.where(col == 2, a2[:, None], out)
    out = tl.where(col == 3, a3[:, None], out)
    out = tl.where(col == 4, a4[:, None], out)
    out = tl.where(col == 5, a5[:, None], out)
    out = tl.where(col == 6, a6[:, None], out)
    return out


@triton.jit
def _ylm(col, L: tl.constexpr, x, y, z):
    """Harmonics of order L as an [E, 8] block (columns 2L+1..7 are zero)."""
    h = _harmonics(x, y, z)
    zero = x * 0
    if L == 0:
        return _pick(col, h[0], zero, zero, zero, zero, zero, zero)
    elif L == 1:
        return _pick(col, h[1], h[2], h[3], zero, zero, zero, zero)
    elif L == 2:
        return _pick(col, h[4], h[5], h[6], h[7], h[8], zero, zero)
    else:
        return _pick(col, h[9], h[10], h[11], h[12], h[13], h[14], h[15])


@triton.jit
def _dylm(col, L: tl.constexpr, x, y, z, K: tl.constexpr):
    """Component K (0 x, 1 y, 2 z) of the ambient gradient of the order-L harmonics."""
    zero = x * 0
    one = zero + 1.0
    if L == 0:
        return _pick(col, zero, zero, zero, zero, zero, zero, zero)
    elif L == 1:
        if K == 0:
            return _pick(col, one, zero, zero, zero, zero, zero, zero)
        elif K == 1:
            return _pick(col, zero, one, zero, zero, zero, zero, zero)
        else:
            return _pick(col, zero, zero, one, zero, zero, zero, zero)
    elif L == 2:
        if K == 0:
            return _pick(col, 1.7320508075688772 * y, zero, zero, 1.7320508075688772 * z,
                         1.7320508075688772 * x, zero, zero)
        elif K == 1:
            return _pick(col, 1.7320508075688772 * x, 1.7320508075688772 * z, zero, zero,
                         -1.7320508075688772 * y, zero, zero)
        else:
            return _pick(col, zero, 1.7320508075688772 * y, 3 * z, 1.7320508075688772 * x,
                         zero, zero, zero)
    else:
        if K == 0:
            return _pick(col, 0.7905694150420949 * 6 * x * y, 3.872983346207417 * y * z, zero,
                         zero, 0.6123724356957945 * (5 * z * z - 1),
                         1.9364916731037085 * 2 * x * z,
                         0.7905694150420949 * (3 * x * x - 3 * y * y))
        elif K == 1:
            return _pick(col, 0.7905694150420949 * (3 * x * x - 3 * y * y),
                         3.872983346207417 * x * z, 0.6123724356957945 * (5 * z * z - 1),
                         zero, zero, -1.9364916731037085 * 2 * y * z,
                         -0.7905694150420949 * 6 * x * y)
        else:
            return _pick(col, zero, 3.872983346207417 * x * y,
                         0.6123724356957945 * 10 * y * z, 0.5 * (15 * z * z - 3),
                         0.6123724356957945 * 10 * x * z,
                         1.9364916731037085 * (x * x - y * y), zero)


@triton.jit
def _radial(r, b, CUTOFF, SPACING, FIRST: tl.constexpr, TAPER: tl.constexpr):
    """Gaussians times the quintic taper and their r-derivatives; r [E, 1], b [1, NB]."""
    t = tl.minimum(tl.maximum((CUTOFF - r) / TAPER, 0.0), 1.0)
    env = t * t * t * (10 + t * (-15 + 6 * t))
    denv = -30 * t * t * (1 - t) * (1 - t) / TAPER
    q = (r - (b * SPACING + FIRST)) / SPACING
    gauss = tl.exp(-0.85 * q * q)
    return gauss * env, gauss * (-1.7 * q / SPACING) * env + gauss * denv


@triton.jit
def _radial_lut(r, b, lut_ptr, H, NG, NB: tl.constexpr):
    """Cubic Hermite interpolation of tabulated (g, dg/dr) on a grid of spacing H."""
    x = r / H
    k = tl.minimum(tl.maximum(x.to(tl.int32), 0), NG - 2)
    t = x - k
    base = (k * NB + b) * 2
    p0 = tl.load(lut_ptr + base)
    m0 = tl.load(lut_ptr + base + 1)
    p1 = tl.load(lut_ptr + base + 2 * NB)
    m1 = tl.load(lut_ptr + base + 2 * NB + 1)
    u = 1 - t
    g = (1 + 2 * t) * u * u * p0 + t * u * u * H * m0 + t * t * (3 - 2 * t) * p1 + t * t * (t - 1) * H * m1
    dg = (6 * t * t - 6 * t) / H * p0 + (3 * t * t - 4 * t + 1) * m0 \
        + (6 * t - 6 * t * t) / H * p1 + (3 * t * t - 2 * t) * m1
    return g, dg


@triton.jit
def _radial_any(r, b, CUTOFF, SPACING, lut_ptr, H, NG, NB: tl.constexpr, LUT: tl.constexpr,
                FIRST: tl.constexpr, TAPER: tl.constexpr):
    if LUT:
        g, dg = _radial_lut(r, b, lut_ptr, H, NG, NB)
        inside = r < CUTOFF  # the table ends near the cut-off (skin or element-cut-off edges)
        return tl.where(inside, g, 0.0), tl.where(inside, dg, 0.0)
    else:
        return _radial(r, b, CUTOFF, SPACING, FIRST, TAPER)


@triton.jit
def _radial_at(r, e, mask, rs_ptr, b, CUTOFF, SPACING, lut_ptr, H, NG, NB: tl.constexpr,
               LUT: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr):
    """Radial functions [E, NB] and d/dr at r, or at r * rs_e with element cut-offs
    (rs_e = cutoff / max(r_c(Z_i), r_c(Z_j)), cello.model.LREC.radius)."""
    if RCZ:
        s = tl.load(rs_ptr + e, mask=mask, other=1.0)[:, None]
        g, dg = _radial_any(r[:, None] * s, b, CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT, FIRST, TAPER)
        return g, dg * s
    else:
        return _radial_any(r[:, None], b, CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT, FIRST, TAPER)


@triton.jit
def _geometry(d_ptr, e, mask):
    dx = tl.load(d_ptr + 3 * e, mask=mask, other=1.0)
    dy = tl.load(d_ptr + 3 * e + 1, mask=mask, other=0.0)
    dz = tl.load(d_ptr + 3 * e + 2, mask=mask, other=0.0)
    r = tl.sqrt(dx * dx + dy * dy + dz * dz)
    return r, dx / r, dy / r, dz / r


@triton.jit
def _msg(m_ptr, e, j, c, mk, C: tl.constexpr, EDGE: tl.constexpr):
    """The edge message as an [E, CP] block: the per-edge s[e] of orientation-aware messages (_edge_messages)
    or the atom's scalar message m[j_e]."""
    if EDGE:
        return tl.load(m_ptr + e[:, None] * C + c[None, :], mask=mk, other=0.0)
    else:
        return tl.load(m_ptr + j[:, None] * C + c[None, :], mask=mk, other=0.0)


@triton.jit
def _tload(t_ptr, j, OFF: tl.constexpr, m: tl.constexpr, KL: tl.constexpr, T: tl.constexpr, a, mk):
    """Sender values t[j_e, OFF + m KL + a] as an [E, KP] block (t [N, T]: per order l, (2l+1, k_l) row-major)."""
    return tl.load(t_ptr + j[:, None] * T + OFF + m * KL + a[None, :], mask=mk, other=0.0)


@triton.jit
def _orient(t_ptr, j, mk, a, x, y, z, L: tl.constexpr, OFF: tl.constexpr, KL: tl.constexpr, T: tl.constexpr):
    """Orientation scalars of order L, o[e, a] = sum_m t[j_e, l = L, m, a] Y_Lm(u_e), as [E, KP]."""
    h = _harmonics(x, y, z)
    if L == 1:
        o = h[1][:, None] * _tload(t_ptr, j, OFF, 0, KL, T, a, mk)
        o += h[2][:, None] * _tload(t_ptr, j, OFF, 1, KL, T, a, mk)
        o += h[3][:, None] * _tload(t_ptr, j, OFF, 2, KL, T, a, mk)
    elif L == 2:
        o = h[4][:, None] * _tload(t_ptr, j, OFF, 0, KL, T, a, mk)
        o += h[5][:, None] * _tload(t_ptr, j, OFF, 1, KL, T, a, mk)
        o += h[6][:, None] * _tload(t_ptr, j, OFF, 2, KL, T, a, mk)
        o += h[7][:, None] * _tload(t_ptr, j, OFF, 3, KL, T, a, mk)
        o += h[8][:, None] * _tload(t_ptr, j, OFF, 4, KL, T, a, mk)
    else:
        o = h[9][:, None] * _tload(t_ptr, j, OFF, 0, KL, T, a, mk)
        o += h[10][:, None] * _tload(t_ptr, j, OFF, 1, KL, T, a, mk)
        o += h[11][:, None] * _tload(t_ptr, j, OFF, 2, KL, T, a, mk)
        o += h[12][:, None] * _tload(t_ptr, j, OFF, 3, KL, T, a, mk)
        o += h[13][:, None] * _tload(t_ptr, j, OFF, 4, KL, T, a, mk)
        o += h[14][:, None] * _tload(t_ptr, j, OFF, 5, KL, T, a, mk)
        o += h[15][:, None] * _tload(t_ptr, j, OFF, 6, KL, T, a, mk)
    return o


@triton.jit
def _utile(U_ptr, AOFF: tl.constexpr, KL: tl.constexpr, A: tl.constexpr, C: tl.constexpr, a, c):
    """U'[c, AOFF + a] as a [KP, CP] block (U' [C, A]: the mixing with the fixed orientation scales)."""
    return tl.load(U_ptr + c[None, :] * A + AOFF + a[:, None], mask=(a[:, None] < KL) & (c[None, :] < C), other=0.0)


@triton.jit
def _edge_messages(d_ptr, j_ptr, m_ptr, t_ptr, U_ptr, s_ptr, E, C: tl.constexpr, CP: tl.constexpr,
                   K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr, KP1: tl.constexpr, KP2: tl.constexpr,
                   KP3: tl.constexpr, T: tl.constexpr, A: tl.constexpr, BE: tl.constexpr, PREC: tl.constexpr):
    """Orientation-aware edge messages s[e, c] = m[j_e, c] + sum_a U'[c, a] o_a(e) with the orientation scalars o
    of the neighbour's sender tensors (cello.model.LREC.orientation), the mixing as tensor-core dots; one program
    per block of edges, s stored per edge for the bond sums and the backward kernels."""
    e = tl.program_id(0) * BE + tl.arange(0, BE)
    mask = e < E
    r, x, y, z = _geometry(d_ptr, e, mask)
    j = tl.load(j_ptr + e, mask=mask, other=0)
    c = tl.arange(0, CP)
    mk = mask[:, None] & (c[None, :] < C)
    s = tl.load(m_ptr + j[:, None] * C + c[None, :], mask=mk, other=0.0)
    if K1 > 0:
        a = tl.arange(0, KP1)
        o = _orient(t_ptr, j, mask[:, None] & (a[None, :] < K1), a, x, y, z, 1, 0, K1, T)
        s += tl.dot(o, _utile(U_ptr, 0, K1, A, C, a, c), input_precision=PREC)
    if K2 > 0:
        a = tl.arange(0, KP2)
        o = _orient(t_ptr, j, mask[:, None] & (a[None, :] < K2), a, x, y, z, 2, 3 * K1, K2, T)
        s += tl.dot(o, _utile(U_ptr, K1, K2, A, C, a, c), input_precision=PREC)
    if K3 > 0:
        a = tl.arange(0, KP3)
        o = _orient(t_ptr, j, mask[:, None] & (a[None, :] < K3), a, x, y, z, 3, 3 * K1 + 5 * K2, K3, T)
        s += tl.dot(o, _utile(U_ptr, K1 + K2, K3, A, C, a, c), input_precision=PREC)
    tl.store(s_ptr + e[:, None] * C + c[None, :], s, mask=mk)


@triton.jit
def _orient_dir(go, t_ptr, j, mk, a, x, y, z, col8, L: tl.constexpr, OFF: tl.constexpr, KL: tl.constexpr,
                T: tl.constexpr):
    """Direction part of order L for dE/do (go [E, KP]): sum_m (sum_a go[e, a] t[j_e, l = L, m, a]) dY_Lm/du as
    three [E] vectors."""
    zero = x * 0
    if L == 1:
        P = _pick(col8, tl.sum(go * _tload(t_ptr, j, OFF, 0, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 1, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 2, KL, T, a, mk), axis=1), zero, zero, zero, zero)
    elif L == 2:
        P = _pick(col8, tl.sum(go * _tload(t_ptr, j, OFF, 0, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 1, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 2, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 3, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 4, KL, T, a, mk), axis=1), zero, zero)
    else:
        P = _pick(col8, tl.sum(go * _tload(t_ptr, j, OFF, 0, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 1, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 2, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 3, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 4, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 5, KL, T, a, mk), axis=1),
                  tl.sum(go * _tload(t_ptr, j, OFF, 6, KL, T, a, mk), axis=1))
    return (tl.sum(P * _dylm(col8, L, x, y, z, 0), axis=1), tl.sum(P * _dylm(col8, L, x, y, z, 1), axis=1),
            tl.sum(P * _dylm(col8, L, x, y, z, 2), axis=1))


@triton.jit
def _filter_block(g, pair, W_ptr, chan_ptr, C: tl.constexpr, OFF: tl.constexpr, NC: tl.constexpr,
                  NB: tl.constexpr, CP: tl.constexpr, mask):
    """w[e, c] = chan[pair_e, OFF + c] * sum_b W[OFF + c, b] g[e, b] for c < C."""
    c = tl.arange(0, CP)
    b = tl.arange(0, NB)
    W = tl.load(W_ptr + (OFF + c[:, None]) * NB + b[None, :], mask=c[:, None] < C, other=0.0)
    w = tl.sum(g[:, None, :] * W[None, :, :], axis=2)
    ch = tl.load(chan_ptr + pair[:, None] * NC + OFF + c[None, :],
                 mask=mask[:, None] & (c[None, :] < C), other=0.0)
    return w * ch


@triton.jit
def _moments_fwd(d_ptr, rs_ptr, pair_ptr, rowptr_ptr, scale_ptr, chan_ptr, W_ptr, out_ptr,
                 CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                 C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                 NB: tl.constexpr, CP0: tl.constexpr, CP1: tl.constexpr, CP2: tl.constexpr,
                 CP3: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr):
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    NC: tl.constexpr = C0 + C1 + C2 + C3
    col = tl.arange(0, 8)[None, :]
    b = tl.arange(0, NB)[None, :]
    acc0 = tl.zeros((8, CP0), dtype=tl.float32)
    acc1 = tl.zeros((8, CP1), dtype=tl.float32)
    acc2 = tl.zeros((8, CP2), dtype=tl.float32)
    acc3 = tl.zeros((8, CP3), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        pair = tl.load(pair_ptr + e, mask=mask, other=0)
        g, _ = _radial_at(r, e, mask, rs_ptr, b, CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT, FIRST, TAPER, RCZ)
        sc = tl.load(scale_ptr + pair[:, None] * NB + b, mask=mask[:, None], other=0.0)
        g = 0.5 * g * sc
        w0 = _filter_block(g, pair, W_ptr, chan_ptr, C0, 0, NC, NB, CP0, mask)
        w1 = _filter_block(g, pair, W_ptr, chan_ptr, C1, C0, NC, NB, CP1, mask)
        w2 = _filter_block(g, pair, W_ptr, chan_ptr, C2, C0 + C1, NC, NB, CP2, mask)
        acc0 += tl.sum(_ylm(col, 0, x, y, z)[:, :, None] * w0[:, None, :], axis=0)
        acc1 += tl.sum(_ylm(col, 1, x, y, z)[:, :, None] * w1[:, None, :], axis=0)
        acc2 += tl.sum(_ylm(col, 2, x, y, z)[:, :, None] * w2[:, None, :], axis=0)
        if C3 > 0:  # compile-time: l_max = 2 models skip the l = 3 block
            w3 = _filter_block(g, pair, W_ptr, chan_ptr, C3, C0 + C1 + C2, NC, NB, CP3, mask)
            acc3 += tl.sum(_ylm(col, 3, x, y, z)[:, :, None] * w3[:, None, :], axis=0)
    M: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    m = tl.arange(0, 8)[:, None]
    base = out_ptr + n * M
    c = tl.arange(0, CP0)[None, :]
    tl.store(base + m * C0 + c, acc0, mask=(m < 1) & (c < C0))
    c = tl.arange(0, CP1)[None, :]
    tl.store(base + C0 + m * C1 + c, acc1, mask=(m < 3) & (c < C1))
    c = tl.arange(0, CP2)[None, :]
    tl.store(base + C0 + 3 * C1 + m * C2 + c, acc2, mask=(m < 5) & (c < C2))
    if C3 > 0:
        c = tl.arange(0, CP3)[None, :]
        tl.store(base + C0 + 3 * C1 + 5 * C2 + m * C3 + c, acc3, mask=(m < 7) & (c < C3))


@triton.jit
def _compact_pass(pos_ptr, j_ptr, rowptr_ptr, z_ptr, rc_ptr, box_ptr, count_ptr, off_ptr, oi_ptr, oj_ptr, od_ptr,
                  flag_ptr, CUT2, BE: tl.constexpr, RCZ: tl.constexpr, WRITE: tl.constexpr):
    """MD driver, one program per atom over its Verlet pairs (sorted by i): minimum-image pair vector
    d = pos[j] - pos[n] - box round(.. / box) and the pair test r < max(r_c(Z_n), r_c(Z_j)) (RCZ; else r^2 < CUT2).
    Count pass: the pair test, stored per pair in flag, and the number of kept pairs per atom; write pass
    (WRITE): the kept (i, j, d) from offset off[n] in list order (sorted by i), with the test read from flag -
    re-evaluating it in the separately compiled write kernel can flip pairs within an ulp of the cut-off and
    break the counts (2026-12-17: out-of-range writes, illegal memory accesses later)."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    px = tl.load(pos_ptr + 3 * n)
    py = tl.load(pos_ptr + 3 * n + 1)
    pz = tl.load(pos_ptr + 3 * n + 2)
    bx = tl.load(box_ptr)
    by = tl.load(box_ptr + 1)
    bz = tl.load(box_ptr + 2)
    if RCZ:
        rcn = tl.load(rc_ptr + tl.load(z_ptr + n))
    kept = tl.full((), 0, tl.int64)
    if WRITE:
        base = tl.load(off_ptr + n)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        j = tl.load(j_ptr + e, mask=mask, other=0)
        dx = tl.load(pos_ptr + 3 * j, mask=mask, other=0.0) - px
        dy = tl.load(pos_ptr + 3 * j + 1, mask=mask, other=0.0) - py
        dz = tl.load(pos_ptr + 3 * j + 2, mask=mask, other=0.0) - pz
        dx -= bx * tl.extra.cuda.libdevice.rint(dx / bx)
        dy -= by * tl.extra.cuda.libdevice.rint(dy / by)
        dz -= bz * tl.extra.cuda.libdevice.rint(dz / bz)
        if WRITE:
            keep = mask & (tl.load(flag_ptr + e, mask=mask, other=0) != 0)
        else:
            r2 = dx * dx + dy * dy + dz * dz
            if RCZ:
                rc = tl.maximum(rcn, tl.load(rc_ptr + tl.load(z_ptr + j, mask=mask, other=0), mask=mask, other=0.0))
                keep = mask & (r2 < rc * rc)
            else:
                keep = mask & (r2 < CUT2)
            tl.store(flag_ptr + e, keep.to(tl.int8), mask=mask)
        k = keep.to(tl.int32)
        if WRITE:
            pos = base + kept + tl.cumsum(k, axis=0) - k
            tl.store(oi_ptr + pos, n.to(tl.int64) + 0 * pos, mask=keep)
            tl.store(oj_ptr + pos, j, mask=keep)
            tl.store(od_ptr + 3 * pos, dx, mask=keep)
            tl.store(od_ptr + 3 * pos + 1, dy, mask=keep)
            tl.store(od_ptr + 3 * pos + 2, dz, mask=keep)
        kept += tl.sum(k, axis=0).to(tl.int64)
    if not WRITE:
        tl.store(count_ptr + n, kept)


def compact(model, z, pos, box, vi, vj, vrowptr):
    """Pairs of a Verlet list (vi sorted, CSR offsets vrowptr) inside the model's pair cut-offs: (i, j, d, rowptr)
    with minimum-image d, sorted by i (one host sync for the output size)."""
    cfg = model.cfg
    n = len(z)
    rcz = bool(cfg.element_cutoffs)
    rc = (model.rcut.float()[model.numbers].contiguous() if rcz else torch.ones(1, device=pos.device))
    z32 = z.to(torch.int32).contiguous()
    pos32 = pos.float().contiguous()
    box32 = box.float().contiguous()
    counts = torch.empty(n, dtype=torch.int64, device=pos.device)
    flags = torch.empty(len(vj), dtype=torch.int8, device=pos.device)
    args = (pos32, vj, vrowptr, z32, rc, box32)
    cut2 = float(cfg.graph_cutoff) ** 2
    _compact_pass[(n,)](*args, counts, counts, vj, vj, pos32, flags, cut2, BE=64, RCZ=rcz, WRITE=False, num_warps=2)
    rowptr = torch.zeros(n + 1, dtype=torch.int64, device=pos.device)
    torch.cumsum(counts, 0, out=rowptr[1:])
    total = int(rowptr[-1])
    i = torch.empty(total, dtype=torch.int64, device=pos.device)
    j = torch.empty(total, dtype=vj.dtype, device=pos.device)
    d = torch.empty(total, 3, dtype=torch.float32, device=pos.device)
    _compact_pass[(n,)](*args, counts, rowptr, i, j, d, flags, cut2, BE=64, RCZ=rcz, WRITE=True, num_warps=2)
    return i, j, d.to(pos.dtype), rowptr


@triton.jit
def _core_fwd(d_ptr, j_ptr, rowptr_ptr, z_ptr, zf_ptr, rcov_ptr, rcut_ptr, e_ptr, g_ptr, rs_ptr, local_ptr, sp_ptr,
              pair_ptr, NS, CUTOFF, FACTOR, BE: tl.constexpr, RCZ: tl.constexpr, CORE: tl.constexpr, SP: tl.constexpr):
    """Edge prelude, one program per atom over its own edges: the radial scale rs_e = cutoff / max(r_c(Z_i), r_c(Z_j))
    of element cut-offs (RCZ) and the ZBL core (CORE, cello.core.zbl): e[n] = 1/2 sum_e V(r_e) f(r_e / r_s) and
    dE/dd_e = 1/2 dP/dr u_e, P = V f, r_s = min(factor (r_cov,i + r_cov,j), cutoff). Per-slot tables: atomic
    number zf, covalent radius rcov, element cut-off rcut. Also per edge the pair index z_i S + z_j and, with SP, the
    neighbour's index among the system's species (local[z_j]) for the Moments kernels."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    zn = tl.load(z_ptr + n)
    zi = tl.load(zf_ptr + zn)
    rci = tl.load(rcov_ptr + zn)
    rki = tl.load(rcut_ptr + zn)
    pi = tl.exp(0.23 * tl.log(zi))
    acc = tl.zeros((BE,), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        dx = tl.load(d_ptr + 3 * e, mask=mask, other=1.0)
        dy = tl.load(d_ptr + 3 * e + 1, mask=mask, other=0.0)
        dz = tl.load(d_ptr + 3 * e + 2, mask=mask, other=0.0)
        r = tl.sqrt(dx * dx + dy * dy + dz * dz)
        zj = tl.load(z_ptr + tl.load(j_ptr + e, mask=mask, other=0), mask=mask, other=0)
        tl.store(pair_ptr + e, (zn * NS + zj).to(tl.int64), mask=mask)
        if SP:
            tl.store(sp_ptr + e, tl.load(local_ptr + zj, mask=mask, other=0), mask=mask)
        if RCZ:
            tl.store(rs_ptr + e, CUTOFF / tl.maximum(rki, tl.load(rcut_ptr + zj, mask=mask, other=1.0)), mask=mask)
        if CORE:
            zz = tl.load(zf_ptr + zj, mask=mask, other=1.0)
            rsw = tl.minimum(FACTOR * (rci + tl.load(rcov_ptr + zj, mask=mask, other=1.0)), CUTOFF)
            a = (pi + tl.exp(0.23 * tl.log(zz))) / 0.46850
            x = r * a
            e1 = tl.exp(-3.19980 * x)
            e2 = tl.exp(-0.94229 * x)
            e3 = tl.exp(-0.40290 * x)
            e4 = tl.exp(-0.20162 * x)
            phi = 0.18175 * e1 + 0.50986 * e2 + 0.28022 * e3 + 0.02817 * e4
            dphi = -(0.18175 * 3.19980 * e1 + 0.50986 * 0.94229 * e2 + 0.28022 * 0.40290 * e3 + 0.02817 * 0.20162 * e4)
            q = 14.3996454784 * zi * zz
            v = q * phi / r
            dv = q * (dphi * a / r - phi / (r * r))
            u = tl.minimum(r / rsw, 1.0)
            u2 = u * u
            u5 = u2 * u2 * u
            f = 1 - u5 * u * (28 - u * (48 - 21 * u))
            df = -168 * u5 * (1 - u) * (1 - u) / rsw
            acc += tl.where(mask, 0.5 * v * f, 0.0)
            coef = 0.5 * (dv * f + v * df) / r
            tl.store(g_ptr + 3 * e, coef * dx, mask=mask)
            tl.store(g_ptr + 3 * e + 1, coef * dy, mask=mask)
            tl.store(g_ptr + 3 * e + 2, coef * dz, mask=mask)
    if CORE:
        tl.store(e_ptr + n, tl.sum(acc, axis=0))


@triton.jit
def _radial_padded(r, e, mask, rs_ptr, CUTOFF, SPACING, lut_ptr, H, NG, NB: tl.constexpr,
                   NBP: tl.constexpr, LUT: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr,
                   RCZ: tl.constexpr):
    """Radial functions [E, NBP] with the NB real columns and zero padding (dot operands)."""
    b = tl.arange(0, NBP)[None, :]
    g, _ = _radial_at(r, e, mask, rs_ptr, tl.minimum(b, NB - 1), CUTOFF, SPACING, lut_ptr, H, NG, NB,
                      LUT, FIRST, TAPER, RCZ)
    return tl.where((b < NB) & mask[:, None], g, 0.0), b


@triton.jit
def _filter_dot(g, W_ptr, chan_ptr, pair, mask, OFF: tl.constexpr, C: tl.constexpr,
                NC: tl.constexpr, NB: tl.constexpr, NBP: tl.constexpr, CP: tl.constexpr,
                PREC: tl.constexpr):
    """w[e, c] = chan[pair_e, OFF + c] sum_b g[e, b] W[OFF + c, b] as one [E, NBP] x [NBP, CP] dot."""
    b = tl.arange(0, NBP)
    c = tl.arange(0, CP)
    Wt = tl.load(W_ptr + (OFF + c[None, :]) * NB + b[:, None], mask=(b[:, None] < NB) & (c[None, :] < C),
                 other=0.0)
    w = tl.dot(g, Wt, input_precision=PREC)
    ch = tl.load(chan_ptr + pair[:, None] * NC + OFF + c[None, :], mask=mask[:, None] & (c[None, :] < C),
                 other=0.0)
    return w * ch


@triton.jit
def _moments_fwd_dot(d_ptr, rs_ptr, pair_ptr, rowptr_ptr, scale_ptr, chan_ptr, W_ptr, out_ptr,
                     CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                     C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                     NB: tl.constexpr, NBP: tl.constexpr, CP0: tl.constexpr, CP1: tl.constexpr,
                     CP2: tl.constexpr, CP3: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr,
                     TAPER: tl.constexpr, RCZ: tl.constexpr, PREC: tl.constexpr,
                     DO0: tl.constexpr = True, DO123: tl.constexpr = True):
    """As _moments_fwd, with both contractions (radial filters, harmonics x filters) as tensor-core
    dots: [E, NBP] x [NBP, CP] and [16, E] x [E, CP] (harmonic rows padded to 16). DO0 / DO123
    select the orders, so that wide l = 0 blocks can run as a separate launch (registers)."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    NC: tl.constexpr = C0 + C1 + C2 + C3
    col = tl.arange(0, 16)[None, :]
    acc0 = tl.zeros((16, CP0), dtype=tl.float32)
    acc1 = tl.zeros((16, CP1), dtype=tl.float32)
    acc2 = tl.zeros((16, CP2), dtype=tl.float32)
    acc3 = tl.zeros((16, CP3), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        pair = tl.load(pair_ptr + e, mask=mask, other=0)
        g, b = _radial_padded(r, e, mask, rs_ptr, CUTOFF, SPACING, lut_ptr, H, NG, NB, NBP, LUT, FIRST,
                              TAPER, RCZ)
        sc = tl.load(scale_ptr + pair[:, None] * NB + b, mask=mask[:, None] & (b < NB), other=0.0)
        g = 0.5 * g * sc
        if DO0:
            w0 = _filter_dot(g, W_ptr, chan_ptr, pair, mask, 0, C0, NC, NB, NBP, CP0, PREC)
            acc0 += tl.dot(tl.trans(_ylm(col, 0, x, y, z)), w0, input_precision=PREC)
        if DO123:
            w1 = _filter_dot(g, W_ptr, chan_ptr, pair, mask, C0, C1, NC, NB, NBP, CP1, PREC)
            acc1 += tl.dot(tl.trans(_ylm(col, 1, x, y, z)), w1, input_precision=PREC)
            w2 = _filter_dot(g, W_ptr, chan_ptr, pair, mask, C0 + C1, C2, NC, NB, NBP, CP2, PREC)
            acc2 += tl.dot(tl.trans(_ylm(col, 2, x, y, z)), w2, input_precision=PREC)
            if C3 > 0:
                w3 = _filter_dot(g, W_ptr, chan_ptr, pair, mask, C0 + C1 + C2, C3, NC, NB, NBP, CP3, PREC)
                acc3 += tl.dot(tl.trans(_ylm(col, 3, x, y, z)), w3, input_precision=PREC)
    M: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    m = tl.arange(0, 16)[:, None]
    base = out_ptr + n * M
    if DO0:
        c = tl.arange(0, CP0)[None, :]
        tl.store(base + m * C0 + c, acc0, mask=(m < 1) & (c < C0))
    if DO123:
        c = tl.arange(0, CP1)[None, :]
        tl.store(base + C0 + m * C1 + c, acc1, mask=(m < 3) & (c < C1))
        c = tl.arange(0, CP2)[None, :]
        tl.store(base + C0 + 3 * C1 + m * C2 + c, acc2, mask=(m < 5) & (c < C2))
    if DO123 and C3 > 0:
        c = tl.arange(0, CP3)[None, :]
        tl.store(base + C0 + 3 * C1 + 5 * C2 + m * C3 + c, acc3, mask=(m < 7) & (c < C3))


@triton.jit
def _rows(tab_ptr, zn, OFF: tl.constexpr, C: tl.constexpr, NC: tl.constexpr, NSP: tl.constexpr,
          CP: tl.constexpr):
    """Pair-table rows (zn, s) for the NSP species of the system, columns OFF + c < C: [NSP, CP]."""
    s = tl.arange(0, NSP)
    c = tl.arange(0, CP)
    return tl.load(tab_ptr + (zn * NSP + s[:, None]) * NC + OFF + c[None, :], mask=c[None, :] < C, other=0.0)


@triton.jit
def _wtile(W_ptr, OFF: tl.constexpr, C: tl.constexpr, NB: tl.constexpr, NBP: tl.constexpr,
           CP: tl.constexpr):
    """Filter weights W[OFF + c, b] transposed: [NBP, CP]."""
    b = tl.arange(0, NBP)
    c = tl.arange(0, CP)
    return tl.load(W_ptr + (OFF + c[None, :]) * NB + b[:, None], mask=(b[:, None] < NB) & (c[None, :] < C),
                   other=0.0)


@triton.jit
def _species_scale(sp, NS, scale_ptr, zn, NB: tl.constexpr, NSP: tl.constexpr, NBP: tl.constexpr,
                   BE: tl.constexpr):
    """Radial-basis scales of each edge's element pair [BE, NBP] from the atom's rows (zn, s)."""
    b = tl.arange(0, NBP)
    sc = tl.zeros((BE, NBP), dtype=tl.float32)
    for s in range(0, NS, 1):  # explicit start and step: Triton 3.5 builds ast.Num for the defaults (gone in Python 3.14)
        row = tl.load(scale_ptr + (zn * NSP + s) * NB + b, mask=b < NB, other=0.0)
        sc = tl.where((sp == s)[:, None], row[None, :], sc)
    return sc


@triton.jit
def _species_chan(sp, NS, chan_ptr, zn, OFF: tl.constexpr, C: tl.constexpr, NC: tl.constexpr,
                  NSP: tl.constexpr, CP: tl.constexpr, BE: tl.constexpr):
    """Channel scales of each edge's element pair [BE, CP], selected from the atom's NS rows (one
    broadcast row load and select per species; no per-edge gather)."""
    c = tl.arange(0, CP)
    ch = tl.zeros((BE, CP), dtype=tl.float32)
    for s in range(0, NS, 1):
        row = tl.load(chan_ptr + (zn * NSP + s) * NC + OFF + c, mask=c < C, other=0.0)
        ch = tl.where((sp == s)[:, None], row[None, :], ch)
    return ch


@triton.jit
def _acc_species(acc, Y, w, sp, NS, chan_ptr, zn, OFF: tl.constexpr, C: tl.constexpr,
                 NC: tl.constexpr, NSP: tl.constexpr, CP: tl.constexpr, PREC: tl.constexpr):
    """acc[m, c] += sum_e Y[e, m] w[e, c] chan[(zn, sp_e), c]: per neighbour species one dot, the
    channel scale applied to the small [16, CP] product instead of every edge."""
    c = tl.arange(0, CP)
    for s in range(0, NS, 1):
        row = tl.load(chan_ptr + (zn * NSP + s) * NC + OFF + c, mask=c < C, other=0.0)
        acc += tl.dot(tl.trans(tl.where((sp == s)[:, None], Y, 0.0)), w, input_precision=PREC) * row[None, :]
    return acc


@triton.jit
def _moments_fwd_sp(d_ptr, rs_ptr, sp_ptr, z_ptr, rowptr_ptr, scale_ptr, chan_ptr, W_ptr, out_ptr, NS,
                    CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                    C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                    NB: tl.constexpr, NBP: tl.constexpr, CP0: tl.constexpr, CP1: tl.constexpr,
                    CP2: tl.constexpr, CP3: tl.constexpr, NSP: tl.constexpr, BE: tl.constexpr,
                    FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr, PREC: tl.constexpr):
    """As _moments_fwd_dot, without per-edge gathers of the element-pair scales: sp_e is the index of
    the neighbour's species among the NS species of the system, z_n the atom's species slot, and
    the tables hold rows (z_n, s). The radial-basis scale is selected per edge from NS rows, the
    channel scale multiplies each species' [16, C] partial sum."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    zn = tl.load(z_ptr + n)
    NC: tl.constexpr = C0 + C1 + C2 + C3
    col = tl.arange(0, 16)[None, :]
    acc0 = tl.zeros((16, CP0), dtype=tl.float32)
    acc1 = tl.zeros((16, CP1), dtype=tl.float32)
    acc2 = tl.zeros((16, CP2), dtype=tl.float32)
    acc3 = tl.zeros((16, CP3), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        sp = tl.load(sp_ptr + e, mask=mask, other=-1)
        g, b = _radial_padded(r, e, mask, rs_ptr, CUTOFF, SPACING, lut_ptr, H, NG, NB, NBP, LUT, FIRST,
                              TAPER, RCZ)
        g = 0.5 * g * _species_scale(sp, NS, scale_ptr, zn, NB, NSP, NBP, BE)
        w = tl.dot(g, _wtile(W_ptr, 0, C0, NB, NBP, CP0), input_precision=PREC)
        w = w * _species_chan(sp, NS, chan_ptr, zn, 0, C0, NC, NSP, CP0, BE)
        acc0 += tl.dot(tl.trans(_ylm(col, 0, x, y, z)), w, input_precision=PREC)
        w = tl.dot(g, _wtile(W_ptr, C0, C1, NB, NBP, CP1), input_precision=PREC)
        w = w * _species_chan(sp, NS, chan_ptr, zn, C0, C1, NC, NSP, CP1, BE)
        acc1 += tl.dot(tl.trans(_ylm(col, 1, x, y, z)), w, input_precision=PREC)
        w = tl.dot(g, _wtile(W_ptr, C0 + C1, C2, NB, NBP, CP2), input_precision=PREC)
        w = w * _species_chan(sp, NS, chan_ptr, zn, C0 + C1, C2, NC, NSP, CP2, BE)
        acc2 += tl.dot(tl.trans(_ylm(col, 2, x, y, z)), w, input_precision=PREC)
        if C3 > 0:
            w = tl.dot(g, _wtile(W_ptr, C0 + C1 + C2, C3, NB, NBP, CP3), input_precision=PREC)
            w = w * _species_chan(sp, NS, chan_ptr, zn, C0 + C1 + C2, C3, NC, NSP, CP3, BE)
            acc3 += tl.dot(tl.trans(_ylm(col, 3, x, y, z)), w, input_precision=PREC)
    M: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    m = tl.arange(0, 16)[:, None]
    base = out_ptr + n * M
    c = tl.arange(0, CP0)[None, :]
    tl.store(base + m * C0 + c, acc0, mask=(m < 1) & (c < C0))
    c = tl.arange(0, CP1)[None, :]
    tl.store(base + C0 + m * C1 + c, acc1, mask=(m < 3) & (c < C1))
    c = tl.arange(0, CP2)[None, :]
    tl.store(base + C0 + 3 * C1 + m * C2 + c, acc2, mask=(m < 5) & (c < C2))
    if C3 > 0:
        c = tl.arange(0, CP3)[None, :]
        tl.store(base + C0 + 3 * C1 + 5 * C2 + m * C3 + c, acc3, mask=(m < 7) & (c < C3))


@triton.jit
def _gtile(G_ptr, n, OFFM: tl.constexpr, L: tl.constexpr, C: tl.constexpr, M: tl.constexpr,
           CP: tl.constexpr):
    """dE/d(sums of order L) of atom n as a [16, CP] tile (rows m < 2L + 1)."""
    m = tl.arange(0, 16)
    c = tl.arange(0, CP)
    return tl.load(G_ptr + n * M + OFFM + m[:, None] * C + c[None, :],
                   mask=(m[:, None] < 2 * L + 1) & (c[None, :] < C), other=0.0)


@triton.jit
def _order_bwd(col, L: tl.constexpr, x, y, z, w, dw, G, PREC: tl.constexpr):
    """One order's dE/dr and ambient dE/du per edge (no pair scale): T = Y G, a = w G^T."""
    radial = tl.sum(tl.dot(_ylm(col, L, x, y, z), G, input_precision=PREC) * dw, axis=1)
    if L == 0:
        zero = x * 0
        return radial, zero, zero, zero
    A = tl.dot(w, tl.trans(G), input_precision=PREC)
    return (radial, tl.sum(A * _dylm(col, L, x, y, z, 0), axis=1), tl.sum(A * _dylm(col, L, x, y, z, 1), axis=1),
            tl.sum(A * _dylm(col, L, x, y, z, 2), axis=1))


@triton.jit
def _order_bwd_species(col, L: tl.constexpr, x, y, z, w, dw, G, sp, NS, chan_ptr, zn, OFF: tl.constexpr,
                       C: tl.constexpr, NC: tl.constexpr, NSP: tl.constexpr, CP: tl.constexpr,
                       PREC: tl.constexpr):
    """As _order_bwd with the channel scale of each edge's element pair folded into G per species."""
    c = tl.arange(0, CP)
    Y = _ylm(col, L, x, y, z)
    T = tl.zeros(w.shape, dtype=tl.float32)
    A = tl.zeros(Y.shape, dtype=tl.float32)
    for s in range(0, NS, 1):
        Gs = G * tl.load(chan_ptr + (zn * NSP + s) * NC + OFF + c, mask=c < C, other=0.0)[None, :]
        here = (sp == s)[:, None]
        T += tl.dot(tl.where(here, Y, 0.0), Gs, input_precision=PREC)
        if L > 0:
            A += tl.where(here, tl.dot(w, tl.trans(Gs), input_precision=PREC), 0.0)
    radial = tl.sum(T * dw, axis=1)
    if L == 0:
        zero = x * 0
        return radial, zero, zero, zero
    return (radial, tl.sum(A * _dylm(col, L, x, y, z, 0), axis=1), tl.sum(A * _dylm(col, L, x, y, z, 1), axis=1),
            tl.sum(A * _dylm(col, L, x, y, z, 2), axis=1))


@triton.jit
def _bonds_bwd_sp(d_ptr, rs_ptr, sp_ptr, z_ptr, j_ptr, rowptr_ptr, scale_ptr, chan_ptr, W_ptr, G1_ptr,
                  m_ptr, W2_ptr, G2_ptr, gd_ptr, NS, CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                  C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                  NB: tl.constexpr, NBP: tl.constexpr, CP0: tl.constexpr, CP1: tl.constexpr,
                  CP2: tl.constexpr, CP3: tl.constexpr, NSP: tl.constexpr, TWO: tl.constexpr,
                  CM: tl.constexpr, LMAX2: tl.constexpr, CPM: tl.constexpr, BE: tl.constexpr,
                  FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr, PREC: tl.constexpr,
                  DO0: tl.constexpr = True, DO123: tl.constexpr = True, DO2: tl.constexpr = True,
                  ACC: tl.constexpr = False, EDGE: tl.constexpr = False):
    """dE/dd_e of both layers in one pass over the atom's own edges (one program per atom): the
    atom's dE/db_l (and dE/dA2_l) are loaded once and contracted with tensor-core dots; geometry,
    harmonics and radial functions are computed once for both layers. Layer 2 enters through the
    sums A2_l[n] = sum_e Y_l(u_e) R2_l(r_e) m_{j_e}; dE/dm is the separate _messages_bwd_m. For very
    wide models the pass is split by DO0 (first-layer l = 0), DO123 (first-layer l >= 1) and DO2 (second
    layer) into launches that each keep their tiles in registers; ACC adds to gd (the atom's own edges,
    so the sum stays deterministic)."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    zn = tl.load(z_ptr + n)
    NC: tl.constexpr = C0 + C1 + C2 + C3
    M1: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    M2: tl.constexpr = (LMAX2 + 1) * (LMAX2 + 1) * CM
    col = tl.arange(0, 16)[None, :]
    if DO0:
        G0 = _gtile(G1_ptr, n, 0, 0, C0, M1, CP0)
    if DO123:
        G1 = _gtile(G1_ptr, n, C0, 1, C1, M1, CP1)
        G2 = _gtile(G1_ptr, n, C0 + 3 * C1, 2, C2, M1, CP2)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        sp = tl.load(sp_ptr + e, mask=mask, other=-1)
        b = tl.arange(0, NBP)[None, :]
        g, dg = _radial_at(r, e, mask, rs_ptr, tl.minimum(b, NB - 1), CUTOFF, SPACING, lut_ptr, H, NG, NB,
                           LUT, FIRST, TAPER, RCZ)
        keep = (b < NB) & mask[:, None]
        g = tl.where(keep, g, 0.0)
        dg = tl.where(keep, dg, 0.0)
        radial = x * 0
        gx = x * 0
        gy = x * 0
        gz = x * 0
        if DO0 or DO123:
            sc = 0.5 * _species_scale(sp, NS, scale_ptr, zn, NB, NSP, NBP, BE)
            gs = g * sc
            dgs = dg * sc
        if DO0:
            Wt = _wtile(W_ptr, 0, C0, NB, NBP, CP0)
            ch = _species_chan(sp, NS, chan_ptr, zn, 0, C0, NC, NSP, CP0, BE)
            a, p, q, t = _order_bwd(col, 0, x, y, z, tl.dot(gs, Wt, input_precision=PREC) * ch,
                                    tl.dot(dgs, Wt, input_precision=PREC) * ch, G0, PREC)
            radial += a
        if DO123:
            Wt = _wtile(W_ptr, C0, C1, NB, NBP, CP1)
            ch = _species_chan(sp, NS, chan_ptr, zn, C0, C1, NC, NSP, CP1, BE)
            a, p, q, t = _order_bwd(col, 1, x, y, z, tl.dot(gs, Wt, input_precision=PREC) * ch,
                                    tl.dot(dgs, Wt, input_precision=PREC) * ch, G1, PREC)
            radial += a
            gx += p
            gy += q
            gz += t
            Wt = _wtile(W_ptr, C0 + C1, C2, NB, NBP, CP2)
            ch = _species_chan(sp, NS, chan_ptr, zn, C0 + C1, C2, NC, NSP, CP2, BE)
            a, p, q, t = _order_bwd(col, 2, x, y, z, tl.dot(gs, Wt, input_precision=PREC) * ch,
                                    tl.dot(dgs, Wt, input_precision=PREC) * ch, G2, PREC)
            radial += a
            gx += p
            gy += q
            gz += t
            if C3 > 0:
                Wt = _wtile(W_ptr, C0 + C1 + C2, C3, NB, NBP, CP3)
                ch = _species_chan(sp, NS, chan_ptr, zn, C0 + C1 + C2, C3, NC, NSP, CP3, BE)
                a, p, q, t = _order_bwd(col, 3, x, y, z, tl.dot(gs, Wt, input_precision=PREC) * ch,
                                        tl.dot(dgs, Wt, input_precision=PREC) * ch,
                                        _gtile(G1_ptr, n, C0 + 3 * C1 + 5 * C2, 3, C3, M1, CP3), PREC)
                radial += a
                gx += p
                gy += q
                gz += t
        if TWO and DO2:
            cm = tl.arange(0, CPM)
            j = tl.load(j_ptr + e, mask=mask, other=0)
            mj = _msg(m_ptr, e, j, cm, mask[:, None] & (cm[None, :] < CM), CM, EDGE)
            gh = 0.5 * g
            dgh = 0.5 * dg
            Wt = _wtile(W2_ptr, 0, CM, NB, NBP, CPM)
            a, p, q, t = _order_bwd(col, 0, x, y, z, tl.dot(gh, Wt, input_precision=PREC) * mj,
                                    tl.dot(dgh, Wt, input_precision=PREC) * mj,
                                    _gtile(G2_ptr, n, 0, 0, CM, M2, CPM), PREC)
            radial += a
            if LMAX2 >= 1:
                Wt = _wtile(W2_ptr, CM, CM, NB, NBP, CPM)
                a, p, q, t = _order_bwd(col, 1, x, y, z, tl.dot(gh, Wt, input_precision=PREC) * mj,
                                        tl.dot(dgh, Wt, input_precision=PREC) * mj,
                                        _gtile(G2_ptr, n, CM, 1, CM, M2, CPM), PREC)
                radial += a
                gx += p
                gy += q
                gz += t
            if LMAX2 >= 2:
                Wt = _wtile(W2_ptr, 2 * CM, CM, NB, NBP, CPM)
                a, p, q, t = _order_bwd(col, 2, x, y, z, tl.dot(gh, Wt, input_precision=PREC) * mj,
                                        tl.dot(dgh, Wt, input_precision=PREC) * mj,
                                        _gtile(G2_ptr, n, 4 * CM, 2, CM, M2, CPM), PREC)
                radial += a
                gx += p
                gy += q
                gz += t
            if LMAX2 >= 3:
                Wt = _wtile(W2_ptr, 3 * CM, CM, NB, NBP, CPM)
                a, p, q, t = _order_bwd(col, 3, x, y, z, tl.dot(gh, Wt, input_precision=PREC) * mj,
                                        tl.dot(dgh, Wt, input_precision=PREC) * mj,
                                        _gtile(G2_ptr, n, 9 * CM, 3, CM, M2, CPM), PREC)
                radial += a
                gx += p
                gy += q
                gz += t
        proj = gx * x + gy * y + gz * z
        ox = radial * x + (gx - proj * x) / r
        oy = radial * y + (gy - proj * y) / r
        oz = radial * z + (gz - proj * z) / r
        if ACC:
            ox += tl.load(gd_ptr + 3 * e, mask=mask, other=0.0)
            oy += tl.load(gd_ptr + 3 * e + 1, mask=mask, other=0.0)
            oz += tl.load(gd_ptr + 3 * e + 2, mask=mask, other=0.0)
        tl.store(gd_ptr + 3 * e, ox, mask=mask)
        tl.store(gd_ptr + 3 * e + 1, oy, mask=mask)
        tl.store(gd_ptr + 3 * e + 2, oz, mask=mask)


@triton.jit
def _scatter_order(col, L: tl.constexpr, x, y, z, gh, W2_ptr, G2_ptr, n, CM: tl.constexpr, M2: tl.constexpr,
                   NB: tl.constexpr, NBP: tl.constexpr, CPM: tl.constexpr, PREC: tl.constexpr):
    """Per-edge sum_m Y_lm(u_e) G2_l[n, m, c] R2_lc(r_e) of one order [E, CPM]."""
    G = _gtile(G2_ptr, n, L * L * CM, L, CM, M2, CPM)
    T = tl.dot(_ylm(col, L, x, y, z), G, input_precision=PREC)
    return T * tl.dot(gh, _wtile(W2_ptr, L * CM, CM, NB, NBP, CPM), input_precision=PREC)


@triton.jit
def _messages_bwd_m_scatter(d_ptr, rs_ptr, j_ptr, rowptr_ptr, G2_ptr, W2_ptr, gm_ptr, CUTOFF, SPACING, lut_ptr,
                            H, NG, LUT: tl.constexpr, CM: tl.constexpr, LMAX: tl.constexpr, NB: tl.constexpr,
                            NBP: tl.constexpr, CPM: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr,
                            TAPER: tl.constexpr, RCZ: tl.constexpr, PREC: tl.constexpr):
    """dE/dm for wide messages: atom n contributes sum_l sum_m dE/dA2_l[n, m, c] Y_lm(u_e) R2_lc(r_e) to
    m_{j_e} of each of its edges (tensor-core dots on its own dE/dA2, atomic adds into dE/dm; the
    summation order, and so the last bits, vary between runs)."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    M2: tl.constexpr = (LMAX + 1) * (LMAX + 1) * CM
    col = tl.arange(0, 16)[None, :]
    cm = tl.arange(0, CPM)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        j = tl.load(j_ptr + e, mask=mask, other=0)
        gh, _ = _radial_padded(r, e, mask, rs_ptr, CUTOFF, SPACING, lut_ptr, H, NG, NB, NBP, LUT, FIRST,
                               TAPER, RCZ)
        gh = 0.5 * gh
        acc = _scatter_order(col, 0, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        if LMAX >= 1:
            acc += _scatter_order(col, 1, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        if LMAX >= 2:
            acc += _scatter_order(col, 2, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        if LMAX >= 3:
            acc += _scatter_order(col, 3, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        tl.atomic_add(gm_ptr + j[:, None] * CM + cm[None, :], acc, mask=mask[:, None] & (cm[None, :] < CM))


@triton.jit
def _edge_messages_h(d_ptr, rs_ptr, j_ptr, rowptr_ptr, G2_ptr, W2_ptr, t_ptr, U_ptr, h_ptr, gdo_ptr,
                     CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr, CM: tl.constexpr, LMAX: tl.constexpr,
                     NB: tl.constexpr, NBP: tl.constexpr, CPM: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
                     K3: tl.constexpr, KP1: tl.constexpr, KP2: tl.constexpr, KP3: tl.constexpr, T: tl.constexpr,
                     A: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr,
                     PREC: tl.constexpr):
    """Orientation-aware messages, backward step 1 over atom n's own edges: h[e, c] = dE/ds[e, c] = sum_l sum_m
    dE/dA2_l[n, m, c] Y_lm(u_e) R2_lc(r_e) stored per edge, and the part of dE/dd_e from the direction
    dependence of the orientation scalars o_e (dE/do = h U'), made tangential and divided by r, written to
    gdo[e]. No atomics: the per-atom sums over incoming edges are _edge_messages_gather."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    M2: tl.constexpr = (LMAX + 1) * (LMAX + 1) * CM
    col = tl.arange(0, 16)[None, :]
    col8 = tl.arange(0, 8)[None, :]
    cm = tl.arange(0, CPM)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        j = tl.load(j_ptr + e, mask=mask, other=0)
        gh, _ = _radial_padded(r, e, mask, rs_ptr, CUTOFF, SPACING, lut_ptr, H, NG, NB, NBP, LUT, FIRST,
                               TAPER, RCZ)
        gh = 0.5 * gh
        acc = _scatter_order(col, 0, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        if LMAX >= 1:
            acc += _scatter_order(col, 1, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        if LMAX >= 2:
            acc += _scatter_order(col, 2, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        if LMAX >= 3:
            acc += _scatter_order(col, 3, x, y, z, gh, W2_ptr, G2_ptr, n, CM, M2, NB, NBP, CPM, PREC)
        tl.store(h_ptr + e[:, None] * CM + cm[None, :], acc, mask=mask[:, None] & (cm[None, :] < CM))
        gx = x * 0
        gy = x * 0
        gz = x * 0
        if K1 > 0:
            a = tl.arange(0, KP1)
            go = tl.dot(acc, tl.trans(_utile(U_ptr, 0, K1, A, CM, a, cm)), input_precision=PREC)
            p, q, w = _orient_dir(go, t_ptr, j, mask[:, None] & (a[None, :] < K1), a, x, y, z, col8, 1, 0, K1, T)
            gx += p
            gy += q
            gz += w
        if K2 > 0:
            a = tl.arange(0, KP2)
            go = tl.dot(acc, tl.trans(_utile(U_ptr, K1, K2, A, CM, a, cm)), input_precision=PREC)
            p, q, w = _orient_dir(go, t_ptr, j, mask[:, None] & (a[None, :] < K2), a, x, y, z, col8, 2, 3 * K1,
                                  K2, T)
            gx += p
            gy += q
            gz += w
        if K3 > 0:
            a = tl.arange(0, KP3)
            go = tl.dot(acc, tl.trans(_utile(U_ptr, K1 + K2, K3, A, CM, a, cm)), input_precision=PREC)
            p, q, w = _orient_dir(go, t_ptr, j, mask[:, None] & (a[None, :] < K3), a, x, y, z, col8, 3,
                                  3 * K1 + 5 * K2, K3, T)
            gx += p
            gy += q
            gz += w
        proj = gx * x + gy * y + gz * z
        tl.store(gdo_ptr + 3 * e, (gx - proj * x) / r, mask=mask)
        tl.store(gdo_ptr + 3 * e + 1, (gy - proj * y) / r, mask=mask)
        tl.store(gdo_ptr + 3 * e + 2, (gz - proj * z) / r, mask=mask)


@triton.jit
def _gt_store(gt_ptr, n, acc, OFF: tl.constexpr, L: tl.constexpr, KL: tl.constexpr, T: tl.constexpr, a):
    """dE/dt[n, OFF + m KL + a] = acc[m, a] for m < 2L + 1, a < KL (acc [16, KP])."""
    m = tl.arange(0, 16)[:, None]
    tl.store(gt_ptr + n * T + OFF + m * KL + a[None, :], acc, mask=(m < 2 * L + 1) & (a[None, :] < KL))


@triton.jit
def _edge_messages_gather(d_ptr, perm_ptr, rowptr_ptr, h_ptr, U_ptr, gm_ptr, gt_ptr, CM: tl.constexpr,
                          CPM: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr, KP1: tl.constexpr,
                          KP2: tl.constexpr, KP3: tl.constexpr, T: tl.constexpr, A: tl.constexpr, BE: tl.constexpr,
                          PREC: tl.constexpr):
    """Orientation-aware messages, backward step 2, one program per atom n over the edges e with j_e = n (edges
    ordered by j through perm): dE/dm[n] = sum_e h[e] and dE/dt[n, l, m, a] = sum_e Y_lm(u_e) (h[e] U')_a as
    tensor-core dots. Deterministic, no atomics."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    col = tl.arange(0, 16)[None, :]
    cm = tl.arange(0, CPM)
    a1 = tl.arange(0, KP1)
    a2 = tl.arange(0, KP2)
    a3 = tl.arange(0, KP3)
    gm = tl.zeros((CPM,), dtype=tl.float32)
    acc1 = tl.zeros((16, KP1), dtype=tl.float32)
    acc2 = tl.zeros((16, KP2), dtype=tl.float32)
    acc3 = tl.zeros((16, KP3), dtype=tl.float32)
    for p0 in range(start, end, BE):
        p = p0 + tl.arange(0, BE)
        mask = p < end
        e = tl.load(perm_ptr + p, mask=mask, other=0)
        r, x, y, z = _geometry(d_ptr, e, mask)
        h = tl.load(h_ptr + e[:, None] * CM + cm[None, :], mask=mask[:, None] & (cm[None, :] < CM), other=0.0)
        gm += tl.sum(h, axis=0)
        if K1 > 0:
            go = tl.dot(h, tl.trans(_utile(U_ptr, 0, K1, A, CM, a1, cm)), input_precision=PREC)
            acc1 += tl.dot(tl.trans(_ylm(col, 1, x, y, z)), go, input_precision=PREC)
        if K2 > 0:
            go = tl.dot(h, tl.trans(_utile(U_ptr, K1, K2, A, CM, a2, cm)), input_precision=PREC)
            acc2 += tl.dot(tl.trans(_ylm(col, 2, x, y, z)), go, input_precision=PREC)
        if K3 > 0:
            go = tl.dot(h, tl.trans(_utile(U_ptr, K1 + K2, K3, A, CM, a3, cm)), input_precision=PREC)
            acc3 += tl.dot(tl.trans(_ylm(col, 3, x, y, z)), go, input_precision=PREC)
    tl.store(gm_ptr + n * CM + cm, gm, mask=cm < CM)
    if K1 > 0:
        _gt_store(gt_ptr, n, acc1, 0, 1, K1, T, a1)
    if K2 > 0:
        _gt_store(gt_ptr, n, acc2, 3 * K1, 2, K2, T, a2)
    if K3 > 0:
        _gt_store(gt_ptr, n, acc3, 3 * K1 + 5 * K2, 3, K3, T, a3)


@triton.jit
def _messages_fwd_dot(d_ptr, rs_ptr, j_ptr, rowptr_ptr, m_ptr, W_ptr, out_ptr,
                      CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                      C: tl.constexpr, LMAX: tl.constexpr, NB: tl.constexpr, NBP: tl.constexpr,
                      CP: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr,
                      RCZ: tl.constexpr, PREC: tl.constexpr, EDGE: tl.constexpr = False):
    """As _messages_fwd, with the radial map and the harmonic sum as tensor-core dots."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    col = tl.arange(0, 16)[None, :]
    bb = tl.arange(0, NBP)
    c = tl.arange(0, CP)
    acc0 = tl.zeros((16, CP), dtype=tl.float32)
    acc1 = tl.zeros((16, CP), dtype=tl.float32)
    acc2 = tl.zeros((16, CP), dtype=tl.float32)
    acc3 = tl.zeros((16, CP), dtype=tl.float32)
    wmask = (bb[:, None] < NB) & (c[None, :] < C)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        j = tl.load(j_ptr + e, mask=mask, other=0)
        g, _ = _radial_padded(r, e, mask, rs_ptr, CUTOFF, SPACING, lut_ptr, H, NG, NB, NBP, LUT, FIRST,
                              TAPER, RCZ)
        g = 0.5 * g
        mj = _msg(m_ptr, e, j, c, mask[:, None] & (c[None, :] < C), C, EDGE)
        Wt = tl.load(W_ptr + c[None, :] * NB + bb[:, None], mask=wmask, other=0.0)
        acc0 += tl.dot(tl.trans(_ylm(col, 0, x, y, z)), tl.dot(g, Wt, input_precision=PREC) * mj,
                       input_precision=PREC)
        if LMAX >= 1:
            Wt = tl.load(W_ptr + (C + c[None, :]) * NB + bb[:, None], mask=wmask, other=0.0)
            acc1 += tl.dot(tl.trans(_ylm(col, 1, x, y, z)), tl.dot(g, Wt, input_precision=PREC) * mj,
                           input_precision=PREC)
        if LMAX >= 2:
            Wt = tl.load(W_ptr + (2 * C + c[None, :]) * NB + bb[:, None], mask=wmask, other=0.0)
            acc2 += tl.dot(tl.trans(_ylm(col, 2, x, y, z)), tl.dot(g, Wt, input_precision=PREC) * mj,
                           input_precision=PREC)
        if LMAX >= 3:
            Wt = tl.load(W_ptr + (3 * C + c[None, :]) * NB + bb[:, None], mask=wmask, other=0.0)
            acc3 += tl.dot(tl.trans(_ylm(col, 3, x, y, z)), tl.dot(g, Wt, input_precision=PREC) * mj,
                           input_precision=PREC)
    M: tl.constexpr = (LMAX + 1) * (LMAX + 1) * C
    m = tl.arange(0, 16)[:, None]
    cc = c[None, :]
    base = out_ptr + n * M
    tl.store(base + m * C + cc, acc0, mask=(m < 1) & (cc < C))
    if LMAX >= 1:
        tl.store(base + C + m * C + cc, acc1, mask=(m < 3) & (cc < C))
    if LMAX >= 2:
        tl.store(base + 4 * C + m * C + cc, acc2, mask=(m < 5) & (cc < C))
    if LMAX >= 3:
        tl.store(base + 9 * C + m * C + cc, acc3, mask=(m < 7) & (cc < C))


@triton.jit
def _contract(G_ptr, i, mask, w, dw, OFFM: tl.constexpr, L: tl.constexpr, C: tl.constexpr,
              M: tl.constexpr, CP: tl.constexpr, x, y, z, col):
    """Return (sum_m B_m Y_m, sum_m A_m dY_m/du as three [E] vectors)."""
    m = tl.arange(0, 8)
    c = tl.arange(0, CP)
    G = tl.load(G_ptr + i[:, None, None] * M + OFFM + m[None, :, None] * C + c[None, None, :],
                mask=mask[:, None, None] & (m[None, :, None] < 2 * L + 1) & (c[None, None, :] < C),
                other=0.0)
    A = tl.sum(G * w[:, None, :], axis=2)
    B = tl.sum(G * dw[:, None, :], axis=2)
    radial = tl.sum(B * _ylm(col, L, x, y, z), axis=1)
    gx = tl.sum(A * _dylm(col, L, x, y, z, 0), axis=1)
    gy = tl.sum(A * _dylm(col, L, x, y, z, 1), axis=1)
    gz = tl.sum(A * _dylm(col, L, x, y, z, 2), axis=1)
    return radial, gx, gy, gz


@triton.jit
def _moments_bwd(d_ptr, rs_ptr, pair_ptr, i_ptr, G_ptr, scale_ptr, chan_ptr, W_ptr, gd_ptr, E,
                 CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                 C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                 NB: tl.constexpr, CP0: tl.constexpr, CP1: tl.constexpr, CP2: tl.constexpr,
                 CP3: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr):
    e = tl.program_id(0) * BE + tl.arange(0, BE)
    mask = e < E
    NC: tl.constexpr = C0 + C1 + C2 + C3
    M: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    col = tl.arange(0, 8)[None, :]
    b = tl.arange(0, NB)[None, :]
    r, x, y, z = _geometry(d_ptr, e, mask)
    pair = tl.load(pair_ptr + e, mask=mask, other=0)
    i = tl.load(i_ptr + e, mask=mask, other=0)
    g, dg = _radial_at(r, e, mask, rs_ptr, b, CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT, FIRST, TAPER, RCZ)
    sc = 0.5 * tl.load(scale_ptr + pair[:, None] * NB + b, mask=mask[:, None], other=0.0)
    g = g * sc
    dg = dg * sc
    radial = x * 0
    gx = x * 0
    gy = x * 0
    gz = x * 0
    w = _filter_block(g, pair, W_ptr, chan_ptr, C0, 0, NC, NB, CP0, mask)
    dw = _filter_block(dg, pair, W_ptr, chan_ptr, C0, 0, NC, NB, CP0, mask)
    a, p, q, s = _contract(G_ptr, i, mask, w, dw, 0, 0, C0, M, CP0, x, y, z, col)
    radial += a
    w = _filter_block(g, pair, W_ptr, chan_ptr, C1, C0, NC, NB, CP1, mask)
    dw = _filter_block(dg, pair, W_ptr, chan_ptr, C1, C0, NC, NB, CP1, mask)
    a, p, q, s = _contract(G_ptr, i, mask, w, dw, C0, 1, C1, M, CP1, x, y, z, col)
    radial += a
    gx += p
    gy += q
    gz += s
    w = _filter_block(g, pair, W_ptr, chan_ptr, C2, C0 + C1, NC, NB, CP2, mask)
    dw = _filter_block(dg, pair, W_ptr, chan_ptr, C2, C0 + C1, NC, NB, CP2, mask)
    a, p, q, s = _contract(G_ptr, i, mask, w, dw, C0 + 3 * C1, 2, C2, M, CP2, x, y, z, col)
    radial += a
    gx += p
    gy += q
    gz += s
    if C3 > 0:
        w = _filter_block(g, pair, W_ptr, chan_ptr, C3, C0 + C1 + C2, NC, NB, CP3, mask)
        dw = _filter_block(dg, pair, W_ptr, chan_ptr, C3, C0 + C1 + C2, NC, NB, CP3, mask)
        a, p, q, s = _contract(G_ptr, i, mask, w, dw, C0 + 3 * C1 + 5 * C2, 3, C3, M, CP3, x, y, z, col)
        radial += a
        gx += p
        gy += q
        gz += s
    proj = gx * x + gy * y + gz * z
    tl.store(gd_ptr + 3 * e, radial * x + (gx - proj * x) / r, mask=mask)
    tl.store(gd_ptr + 3 * e + 1, radial * y + (gy - proj * y) / r, mask=mask)
    tl.store(gd_ptr + 3 * e + 2, radial * z + (gz - proj * z) / r, mask=mask)


@triton.jit
def _coupling(d_ptr, rs_ptr, j_ptr, rowptr_ptr, s_ptr, p_ptr, K_ptr, KV_ptr, wt_ptr,
              e_ptr, gs_ptr, gp_ptr, gd_ptr, CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
              S: tl.constexpr, SP: tl.constexpr, V: tl.constexpr,
              NB: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr):
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    k = tl.arange(0, SP)
    b = tl.arange(0, NB)
    K = tl.load(K_ptr + k[:, None] * NB + b[None, :], mask=k[:, None] < S, other=0.0)
    s_n = tl.load(s_ptr + n * S + k, mask=k < S, other=0.0)
    # Per-atom weights (core switch; 1 without): E = sum_n wt_n e_n, so dE/ds_n takes
    # (wt_n + wt_j) / 2 per edge and dE/dd_e takes wt_n; e_n is stored unweighted.
    wt_n = tl.load(wt_ptr + n)
    energy = 0.0
    gs = tl.zeros((SP,), dtype=tl.float32)
    gp0x = 0.0
    gp0y = 0.0
    gp0z = 0.0
    gp1x = 0.0
    gp1y = 0.0
    gp1z = 0.0
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        j = tl.load(j_ptr + e, mask=mask, other=0)
        g, dg = _radial_at(r, e, mask, rs_ptr, b[None, :], CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT,
                           FIRST, TAPER, RCZ)
        g = tl.where(mask[:, None], g, 0.0)
        dg = tl.where(mask[:, None], dg, 0.0)
        w = tl.sum(g[:, None, :] * K[None, :, :], axis=2)
        dw = tl.sum(dg[:, None, :] * K[None, :, :], axis=2)
        s_j = tl.load(s_ptr + j[:, None] * S + k[None, :], mask=mask[:, None] & (k[None, :] < S), other=0.0)
        hw = 0.5 * (wt_n + tl.load(wt_ptr + j, mask=mask, other=0.0))
        prod = s_n[None, :] * s_j
        energy += 0.5 * tl.sum(tl.sum(w * prod, axis=1), axis=0)
        gs += tl.sum(w * s_j * hw[:, None], axis=0)
        radial = 0.5 * tl.sum(dw * prod, axis=1)
        tx = x * 0
        ty = x * 0
        tz = x * 0
        if V > 0:
            # V = 2 exchanged vectors; kernel_v rows: a_0, a_1 (p.p), b_0, b_1 ((p.n)(p.n)).
            for v in tl.static_range(2):
                av = tl.sum(g * tl.load(KV_ptr + v * NB + b)[None, :], axis=1)
                dav = tl.sum(dg * tl.load(KV_ptr + v * NB + b)[None, :], axis=1)
                bv = tl.sum(g * tl.load(KV_ptr + (V + v) * NB + b)[None, :], axis=1)
                dbv = tl.sum(dg * tl.load(KV_ptr + (V + v) * NB + b)[None, :], axis=1)
                pnx = tl.load(p_ptr + n * 3 * V + 3 * v)
                pny = tl.load(p_ptr + n * 3 * V + 3 * v + 1)
                pnz = tl.load(p_ptr + n * 3 * V + 3 * v + 2)
                pjx = tl.load(p_ptr + j * 3 * V + 3 * v, mask=mask, other=0.0)
                pjy = tl.load(p_ptr + j * 3 * V + 3 * v + 1, mask=mask, other=0.0)
                pjz = tl.load(p_ptr + j * 3 * V + 3 * v + 2, mask=mask, other=0.0)
                dot = pnx * pjx + pny * pjy + pnz * pjz
                an = pnx * x + pny * y + pnz * z
                bn = pjx * x + pjy * y + pjz * z
                energy += 0.5 * tl.sum(av * dot + bv * an * bn, axis=0)
                radial += 0.5 * (dav * dot + dbv * an * bn)
                # d[(p_n.u)(p_j.u)]/dd = [bn (p_n - an u) + an (p_j - bn u)] / r
                tx += 0.5 * bv * (bn * (pnx - an * x) + an * (pjx - bn * x)) / r
                ty += 0.5 * bv * (bn * (pny - an * y) + an * (pjy - bn * y)) / r
                tz += 0.5 * bv * (bn * (pnz - an * z) + an * (pjz - bn * z)) / r
                # dE/dp_n over the atom's own edges (the reverse edges give the same sum)
                cx = tl.sum(hw * (av * pjx + bv * bn * x), axis=0)
                cy = tl.sum(hw * (av * pjy + bv * bn * y), axis=0)
                cz = tl.sum(hw * (av * pjz + bv * bn * z), axis=0)
                if v == 0:
                    gp0x += cx
                    gp0y += cy
                    gp0z += cz
                else:
                    gp1x += cx
                    gp1y += cy
                    gp1z += cz
        tl.store(gd_ptr + 3 * e, wt_n * (radial * x + tx), mask=mask)
        tl.store(gd_ptr + 3 * e + 1, wt_n * (radial * y + ty), mask=mask)
        tl.store(gd_ptr + 3 * e + 2, wt_n * (radial * z + tz), mask=mask)
    tl.store(e_ptr + n, energy)
    tl.store(gs_ptr + n * S + k, gs, mask=k < S)
    if V > 0:
        tl.store(gp_ptr + n * 3 * V, gp0x)
        tl.store(gp_ptr + n * 3 * V + 1, gp0y)
        tl.store(gp_ptr + n * 3 * V + 2, gp0z)
        tl.store(gp_ptr + n * 3 * V + 3, gp1x)
        tl.store(gp_ptr + n * 3 * V + 4, gp1y)
        tl.store(gp_ptr + n * 3 * V + 5, gp1z)


@triton.jit
def _radial2_block(g, W_ptr, OFF: tl.constexpr, C: tl.constexpr, NB: tl.constexpr, CP: tl.constexpr):
    """w[e, c] = sum_b W[OFF + c, b] g[e, b] for c < C (second-layer radial functions)."""
    c = tl.arange(0, CP)
    b = tl.arange(0, NB)
    W = tl.load(W_ptr + (OFF + c[:, None]) * NB + b[None, :], mask=c[:, None] < C, other=0.0)
    return tl.sum(g[:, None, :] * W[None, :, :], axis=2)


@triton.jit
def _messages_fwd(d_ptr, rs_ptr, j_ptr, rowptr_ptr, m_ptr, W_ptr, out_ptr,
                  CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                  C: tl.constexpr, LMAX: tl.constexpr, NB: tl.constexpr, CP: tl.constexpr,
                  BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr,
                  EDGE: tl.constexpr = False):
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    col = tl.arange(0, 8)[None, :]
    b = tl.arange(0, NB)[None, :]
    c = tl.arange(0, CP)
    acc0 = tl.zeros((8, CP), dtype=tl.float32)
    acc1 = tl.zeros((8, CP), dtype=tl.float32)
    acc2 = tl.zeros((8, CP), dtype=tl.float32)
    acc3 = tl.zeros((8, CP), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        j = tl.load(j_ptr + e, mask=mask, other=0)
        g, _ = _radial_at(r, e, mask, rs_ptr, b, CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT, FIRST, TAPER, RCZ)
        g = 0.5 * g
        mj = _msg(m_ptr, e, j, c, mask[:, None] & (c[None, :] < C), C, EDGE)
        w = _radial2_block(g, W_ptr, 0, C, NB, CP) * mj
        acc0 += tl.sum(_ylm(col, 0, x, y, z)[:, :, None] * w[:, None, :], axis=0)
        if LMAX >= 1:
            w = _radial2_block(g, W_ptr, C, C, NB, CP) * mj
            acc1 += tl.sum(_ylm(col, 1, x, y, z)[:, :, None] * w[:, None, :], axis=0)
        if LMAX >= 2:
            w = _radial2_block(g, W_ptr, 2 * C, C, NB, CP) * mj
            acc2 += tl.sum(_ylm(col, 2, x, y, z)[:, :, None] * w[:, None, :], axis=0)
        if LMAX >= 3:
            w = _radial2_block(g, W_ptr, 3 * C, C, NB, CP) * mj
            acc3 += tl.sum(_ylm(col, 3, x, y, z)[:, :, None] * w[:, None, :], axis=0)
    M: tl.constexpr = (LMAX + 1) * (LMAX + 1) * C
    m = tl.arange(0, 8)[:, None]
    cc = c[None, :]
    base = out_ptr + n * M
    tl.store(base + m * C + cc, acc0, mask=(m < 1) & (cc < C))
    if LMAX >= 1:
        tl.store(base + C + m * C + cc, acc1, mask=(m < 3) & (cc < C))
    if LMAX >= 2:
        tl.store(base + 4 * C + m * C + cc, acc2, mask=(m < 5) & (cc < C))
    if LMAX >= 3:
        tl.store(base + 9 * C + m * C + cc, acc3, mask=(m < 7) & (cc < C))


@triton.jit
def _messages_bwd_d(d_ptr, rs_ptr, i_ptr, j_ptr, m_ptr, G_ptr, W_ptr, gd_ptr, E,
                    CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                    C: tl.constexpr, LMAX: tl.constexpr, NB: tl.constexpr, CP: tl.constexpr,
                    BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr,
                    EDGE: tl.constexpr = False):
    e = tl.program_id(0) * BE + tl.arange(0, BE)
    mask = e < E
    M: tl.constexpr = (LMAX + 1) * (LMAX + 1) * C
    col = tl.arange(0, 8)[None, :]
    b = tl.arange(0, NB)[None, :]
    c = tl.arange(0, CP)
    r, x, y, z = _geometry(d_ptr, e, mask)
    i = tl.load(i_ptr + e, mask=mask, other=0)
    j = tl.load(j_ptr + e, mask=mask, other=0)
    g, dg = _radial_at(r, e, mask, rs_ptr, b, CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT, FIRST, TAPER, RCZ)
    g = 0.5 * g
    dg = 0.5 * dg
    mj = _msg(m_ptr, e, j, c, mask[:, None] & (c[None, :] < C), C, EDGE)
    w = _radial2_block(g, W_ptr, 0, C, NB, CP) * mj
    dw = _radial2_block(dg, W_ptr, 0, C, NB, CP) * mj
    radial, gx, gy, gz = _contract(G_ptr, i, mask, w, dw, 0, 0, C, M, CP, x, y, z, col)
    if LMAX >= 1:
        w = _radial2_block(g, W_ptr, C, C, NB, CP) * mj
        dw = _radial2_block(dg, W_ptr, C, C, NB, CP) * mj
        a, p, q, s = _contract(G_ptr, i, mask, w, dw, C, 1, C, M, CP, x, y, z, col)
        radial += a
        gx += p
        gy += q
        gz += s
    if LMAX >= 2:
        w = _radial2_block(g, W_ptr, 2 * C, C, NB, CP) * mj
        dw = _radial2_block(dg, W_ptr, 2 * C, C, NB, CP) * mj
        a, p, q, s = _contract(G_ptr, i, mask, w, dw, 4 * C, 2, C, M, CP, x, y, z, col)
        radial += a
        gx += p
        gy += q
        gz += s
    if LMAX >= 3:
        w = _radial2_block(g, W_ptr, 3 * C, C, NB, CP) * mj
        dw = _radial2_block(dg, W_ptr, 3 * C, C, NB, CP) * mj
        a, p, q, s = _contract(G_ptr, i, mask, w, dw, 9 * C, 3, C, M, CP, x, y, z, col)
        radial += a
        gx += p
        gy += q
        gz += s
    proj = gx * x + gy * y + gz * z
    tl.store(gd_ptr + 3 * e, radial * x + (gx - proj * x) / r, mask=mask)
    tl.store(gd_ptr + 3 * e + 1, radial * y + (gy - proj * y) / r, mask=mask)
    tl.store(gd_ptr + 3 * e + 2, radial * z + (gz - proj * z) / r, mask=mask)


@triton.jit
def _gather_l(G_ptr, k, mask, w, OFFM: tl.constexpr, L: tl.constexpr, C: tl.constexpr,
              M: tl.constexpr, CP: tl.constexpr, x, y, z, col):
    """sum_e sum_m G[k_e, OFFM + m C + c] Y_lm(u_e) w[e, c] as a [CP] vector."""
    m = tl.arange(0, 8)
    c = tl.arange(0, CP)
    G = tl.load(G_ptr + k[:, None, None] * M + OFFM + m[None, :, None] * C + c[None, None, :],
                mask=mask[:, None, None] & (m[None, :, None] < 2 * L + 1) & (c[None, None, :] < C),
                other=0.0)
    t = tl.sum(G * _ylm(col, L, x, y, z)[:, :, None], axis=1)
    return tl.sum(t * w, axis=0)


@triton.jit
def _messages_bwd_m(d_ptr, rs_ptr, j_ptr, rowptr_ptr, G_ptr, W_ptr, gm_ptr,
                    CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                    C: tl.constexpr, LMAX: tl.constexpr, NB: tl.constexpr, CP: tl.constexpr,
                    BE: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr):
    # dE/dm_n = sum over edges e = (k -> n) of sum_lm G[k] Y_lm(u_e) R2(r_e); the reverse
    # of each such edge is one of n's own edges (n -> k) with u -> -u.
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    M: tl.constexpr = (LMAX + 1) * (LMAX + 1) * C
    col = tl.arange(0, 8)[None, :]
    b = tl.arange(0, NB)[None, :]
    c = tl.arange(0, CP)
    acc = tl.zeros((CP,), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        k = tl.load(j_ptr + e, mask=mask, other=0)
        g, _ = _radial_at(r, e, mask, rs_ptr, b, CUTOFF, SPACING, lut_ptr, H, NG, NB, LUT, FIRST, TAPER, RCZ)
        g = 0.5 * g
        acc += _gather_l(G_ptr, k, mask, _radial2_block(g, W_ptr, 0, C, NB, CP), 0, 0, C, M, CP,
                         x, y, z, col)
        if LMAX >= 1:
            acc -= _gather_l(G_ptr, k, mask, _radial2_block(g, W_ptr, C, C, NB, CP), C, 1, C, M, CP,
                             x, y, z, col)
        if LMAX >= 2:
            acc += _gather_l(G_ptr, k, mask, _radial2_block(g, W_ptr, 2 * C, C, NB, CP), 4 * C, 2, C,
                             M, CP, x, y, z, col)
        if LMAX >= 3:
            acc -= _gather_l(G_ptr, k, mask, _radial2_block(g, W_ptr, 3 * C, C, NB, CP), 9 * C, 3, C,
                             M, CP, x, y, z, col)
    tl.store(gm_ptr + n * C + c, acc, mask=c < C)


LUT_SPACING = None  # None: analytic radial functions; a float (A): tabulated, cubic Hermite
# Launch parameters: edges per block in the per-atom kernels (one program per atom) and in the
# per-edge-block kernels, and warps per program for each kind. Sweep (Si,
# 97,336 atoms): one warp per atom program and two per edge block are best on
# the A800 and the RTX 4090 D (+23 to +46 % over 4 / 4); 16 edges per block helps only when atoms
# have <= 16 neighbours.
ATOM_BLOCK, ATOM_WARPS = 32, 1
EDGE_BLOCK, EDGE_WARPS = 32, 2
# Forward bond sums as tensor-core dots (2026-12-15): edges per block and warps of the per-atom
# programs, and the dot precision ("tf32x3": three TF32 products, FP32-level error; "ieee": plain
# FP32 FMA; "tf32": one TF32 product, ~1e-3 relative). DOT = False restores the broadcast form,
# "auto" uses the dots where the channels fill them: moments with >= DOT_MIN_MOMENTS l = 0
# channels, messages with >= DOT_MIN_MESSAGES channels (RTX 3090 probe: L (64; c2 16) +30 % Si,
# +60 % MgO; S512 (32; c2 4) -3 to -8 % with dots, the narrow orders being padded to 16).
DOT, DOT_BLOCK, DOT_WARPS, DOT_PRECISION = "auto", 32, 1, "tf32x3"
DOT_MIN_MOMENTS, DOT_MIN_MESSAGES = 48, 8
DOT_SPLIT = False  # moments: l = 0 and l >= 1 as two launches
BWD_WARPS = 2  # fused backward (one program per atom)
BWD_BLOCK, BWD_STAGES = None, 3  # its edges per block (None: DOT_BLOCK) and pipelining stages; launches
# that exceed shared memory (cello XXL, 192 l = 0 channels) retry with 16 edges and one stage
SCATTER_MIN = 32  # message channels from which dE/dm uses the atomic scatter kernel (the gather kernel
# spills registers: cello XXL, 48 channels, 36 ms per step at 10^4 atoms)
FUSED_BWD_MIN = 48  # l = 0 channels from which the fused per-atom backward beats the per-edge kernels
SPLIT_BWD_MIN = 100  # l = 0 channels above which the fused backward runs as three launches (cello XXL; 128 -> 100
# on 2026-12-18: OA-lean-B2 / XL1024 (128 channels) at 97k +8 to +17 % on the A800 and the RTX 4090 D)
SPLIT_WARPS, SPLIT_STAGES = 4, 1  # their launch (A800, XXL, 10.6k atoms: 2 warps 0.117 / 0.081, 4 warps 0.167 /
# 0.111 M atom-steps/s Si / MgO; without the split 0.088 / 0.047)
# (RTX 3090: L, 64 channels, 4.5 vs ~10 ms for both layers; XS, 24 channels, 9.7 vs ~7 ms)


EDGE_MSG_BLOCK, EDGE_MSG_WARPS = 32, 2  # _edge_messages: edges per program and warps
# Narrow models (2026-12-17, cello S; cello.narrow): first layers below FUSED_BWD_MIN l = 0 channels take the packed
# moments forward and the one-edge-per-thread backward of both layers; second layers with at most NARROW_MSG_MAX packed
# (l, c) columns and 8 channels the packed messages forward and the vector dE/dm gather. Both need <= 8 analytic radial
# functions. Launches (edges per block, warps) tuned on the RTX 4090 D (CELLO-Mezzo, MgO 97k).
NARROW = True
NARROW_MSG_MAX = 32
NARROW_FWD = (16, 2)  # moments forward (one program per atom)
NARROW_MSG = (32, 1)  # messages forward and dE/dm gather (one program per atom)
NARROW_BWD = (64, 2)  # backward (one edge per thread)


def _narrow():
    from . import narrow

    return narrow


def _narrow_radial(cfg):
    return NARROW and cfg.radial_bases <= 8 and LUT_SPACING is None


def _narrow_layer1(model):
    return _narrow_radial(model.cfg) and model.filters[0].out_features < FUSED_BWD_MIN


def _narrow_layer2(cfg):
    return _narrow_radial(cfg) and cfg.channels2 <= 8 and (cfg.lmax2 + 1) * cfg.channels2 <= NARROW_MSG_MAX


TF32_DOTS = False  # True: TF32 dots too when TF32 matrix products are enabled (dev frames, cello L: forces
# +-1.4 meV/A mean, 34 max, vs 0.23 / 4.3 with TF32 in the dense layers only, 2026-12-15)


def _precision():
    """Dot precision: TF32 (one product) when the caller enabled TF32 matrix products
    (torch.backends.cuda.matmul.allow_tf32, as ILMlip runs in production) and TF32_DOTS, else
    DOT_PRECISION."""
    return "tf32" if torch.backends.cuda.matmul.allow_tf32 and TF32_DOTS else DOT_PRECISION


def _use_dot(width, threshold):
    return DOT is True or (DOT == "auto" and width >= threshold)
_TABLES = {}


def _lut(cfg, device):
    """(table, spacing, points) for the model's radial basis, or a dummy when analytic."""
    if LUT_SPACING is None:
        return torch.zeros(2, device=device), 1.0, 2, False
    key = (cfg.cutoff, cfg.spacing, cfg.radial_bases, LUT_SPACING, str(device))
    if key not in _TABLES:
        from .basis import radial

        n = int(cfg.cutoff / LUT_SPACING) + 3
        with torch.enable_grad():  # may be called inside an autograd Function's forward
            r = (torch.arange(n, dtype=torch.float64) * LUT_SPACING).requires_grad_()
            g = radial(r, cfg.radial_bases, cfg.cutoff, cfg.spacing)
            dg = torch.stack([torch.autograd.grad(g[:, k].sum(), r, retain_graph=True)[0]
                              for k in range(cfg.radial_bases)], 1)
        table = torch.stack([g.detach(), dg], -1).float().contiguous().to(device)
        _TABLES[key] = (table, LUT_SPACING, n, True)
    return _TABLES[key]


def _rowptr(i, n, link=None):
    """CSR offsets of edges sorted by i (checked once per evaluation: the check syncs with the host);
    shared through link (the prelude) when given."""
    if link is not None and "rowptr" in link:
        return link["rowptr"]
    if len(i) > 1 and not bool((i[1:] >= i[:-1]).all()):
        raise ValueError("Triton kernels need edges sorted by their first atom")
    counts = torch.bincount(i, minlength=n)
    out = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)]).to(torch.int64)
    if link is not None:
        link["rowptr"] = out
    return out


def _tables(model, z, i, j, link=None):
    cfg = model.cfg
    if cfg.radial_mode == "grouped":
        raise NotImplementedError("Triton kernels cover the pair and neighbor radial modes")
    scale, channel = model.pair_table()
    pair = link["pair"] if link is not None and "pair" in link else (z[i] * cfg.species + z[j]).to(torch.int64)
    W = torch.cat([f.weight for f in model.filters], 0)
    return (pair, scale.flatten(0, 1).contiguous().float(), channel.flatten(0, 1).contiguous().float(),
            W.contiguous().float())


SPECIES_MAX = 16  # one-hot species path (moments forward, fused backward) up to this many species


def _species(model, z, j, link=None):
    """Per-system pair tables for the one-hot path, or None (more than SPECIES_MAX species, or the
    broadcast kernels selected): sp [E] (index of the neighbour's species among the system's),
    tables scale [S * NSP, NB] and channel [S * NSP, NC] with rows (atom species, neighbour index).
    From the prelude (link) when it made them."""
    if link is not None and "species" in link:
        return link["species"]
    tables = _species_tables(model, z)
    if tables is not None:
        tables["sp"] = tables.pop("local")[z[j]].contiguous()
    return tables


def _species_tables(model, z):
    """_species without the per-edge index: the tables and local [S] (system index of each slot)."""
    cfg = model.cfg
    if not (DOT is True or DOT == "auto") or cfg.radial_mode == "grouped":
        return None
    counts = torch.bincount(z, minlength=cfg.species)
    slots = torch.nonzero(counts).flatten()
    if len(slots) > SPECIES_MAX:
        return None
    local = torch.zeros(cfg.species, dtype=torch.int32, device=z.device)
    local[slots] = torch.arange(len(slots), dtype=torch.int32, device=z.device)
    scale, channel = model.pair_table()
    nsp = SPECIES_MAX
    sc = scale.new_zeros(cfg.species, nsp, scale.shape[-1])
    ch = channel.new_zeros(cfg.species, nsp, channel.shape[-1])
    sc[:, : len(slots)] = scale[:, slots]
    ch[:, : len(slots)] = channel[:, slots]
    return dict(local=local, z=z.to(torch.int32).contiguous(), NSP=nsp, NS=len(slots),
                scale=sc.flatten(0, 1).contiguous().float(), chan=ch.flatten(0, 1).contiguous().float())


def _check(model):
    if model.cfg.radial_kind != "gauss" or model.cfg.envelope != "taper":
        raise NotImplementedError("the Triton kernels implement the default Gaussians with the quintic taper")


def _edge_scale(model, z, i, j, device, link=None):
    """Per-edge radial scale cutoff / max(r_c(Z_i), r_c(Z_j)) with element cut-offs (from the prelude when
    link holds it)."""
    _check(model)
    cfg = model.cfg
    if not cfg.element_cutoffs:
        return torch.ones(1, device=device), False
    if link is not None and "rs" in link:
        return link["rs"], True
    zi, zj = model.numbers[z[i]], model.numbers[z[j]]
    return (cfg.cutoff / torch.maximum(model.rcut[zi], model.rcut[zj])).float().contiguous(), True


def _launch_args(model):
    cfg = model.cfg
    c = [f.out_features for f in model.filters]
    # Each angular order is padded to its own power of two (not to the widest order).
    pad = [max(2, triton.next_power_of_2(k)) for k in c]
    return dict(C0=c[0], C1=c[1], C2=c[2], C3=c[3], NB=cfg.radial_bases, CP0=pad[0], CP1=pad[1],
                CP2=pad[2], CP3=pad[3], FIRST=FIRST, TAPER=TAPER), (cfg.cutoff, cfg.spacing)


CORE_KERNEL = True  # ZBL core and element radial scales in one Triton pass (prelude), else PyTorch


def _slot_tables(model, device):
    """Per species slot: atomic number, covalent radius, element cut-off (cached on the model)."""
    from .elements import COVALENT

    cache = model.__dict__.setdefault("_slot_tables", {})
    key = str(device)
    if key not in cache:
        numbers = model.numbers.to(device)
        rcov = torch.tensor(COVALENT, dtype=torch.float32, device=device)[numbers]
        rcut = (model.rcut.to(device).float()[numbers] if model.cfg.element_cutoffs
                else torch.ones(len(numbers), device=device))
        cache[key] = (numbers.float().contiguous(), rcov.contiguous(), rcut.contiguous())
    return cache[key]


class Core(torch.autograd.Function):
    """ZBL core energies per atom [n] from the prelude kernel; the energy enters with weight 1 (no core
    switch), so backward rescales the stored dE/dd (as Coupling)."""

    @staticmethod
    def forward(ctx, d, e, g):
        ctx.save_for_backward(g)
        return e.clone()

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("the Triton core supports first derivatives only")
        (g,) = ctx.saved_tensors
        scale = grad.max()
        if not torch.allclose(grad, scale.expand_as(grad)):
            raise RuntimeError("the Triton core expects d(sum of energies)")
        return (g * scale).to(grad.dtype), None, None


def prelude(model, z, i, j, d, n, link):
    """One pass over the edges before the layers: CSR offsets and element radial scales (kept in link for the
    Moments / Messages kernels) and the ZBL core energies [n] (None without a core)."""
    cfg = model.cfg
    rowptr = _rowptr(i, n, link)
    rcz, core = bool(cfg.element_cutoffs), bool(cfg.core)
    if not len(d) or cfg.radial_mode == "grouped" or not hasattr(model, "numbers"):
        return None
    d32 = d.detach().float().contiguous()
    zf, rcov, rcut = _slot_tables(model, d.device)
    E = len(d32)
    rs = d32.new_empty(E) if rcz else d32.new_zeros(1)
    e = d32.new_zeros(n)
    g = torch.empty_like(d32) if core else d32.new_zeros(1)
    tables = _species_tables(model, z)
    local = tables.pop("local") if tables is not None else torch.zeros(1, dtype=torch.int32, device=d.device)
    sp = torch.empty(E, dtype=torch.int32, device=d.device) if tables is not None else local
    pair = torch.empty(E, dtype=torch.int64, device=d.device)
    _core_fwd[(n,)](d32, j.contiguous(), rowptr, z.to(torch.int32).contiguous(), zf, rcov, rcut, e, g, rs, local, sp,
                    pair, cfg.species, cfg.cutoff, cfg.zbl_factor, BE=32, RCZ=rcz, CORE=core, SP=tables is not None,
                    num_warps=1)
    link["pair"] = pair
    if tables is not None:
        tables["sp"] = sp
        link["species"] = tables
    if rcz:
        link["rs"] = rs
    return Core.apply(d, e.to(d.dtype), g) if core else None


class Moments(torch.autograd.Function):
    """First-layer sums b_l. link (a dict shared with Messages of the same evaluation) enables the
    fused backward: Messages.backward leaves dE/dd to this backward, which adds both layers."""

    @staticmethod
    def forward(ctx, d, model, z, i, j, n, block=None, link=None):
        meta, (cutoff, spacing) = _launch_args(model)
        rowptr = _rowptr(i, n, link)
        c = [f.out_features for f in model.filters]
        out = d.new_zeros(n, sum((2 * l + 1) * k for l, k in enumerate(c)), dtype=torch.float32)
        d32 = d.detach().float().contiguous()
        lut = _lut(model.cfg, d.device)
        rs, rcz = _edge_scale(model, z, i, j, d.device, link)
        meta["RCZ"] = rcz
        W = torch.cat([f.weight for f in model.filters], 0).detach().contiguous().float()
        sp = _species(model, z, j, link) if block is None else None
        if sp is not None:
            dot = {**meta, **{f"CP{l}": max(16, triton.next_power_of_2(k)) for l, k in enumerate(c)}}
            nbp = max(16, triton.next_power_of_2(meta["NB"]))
            narrow = _narrow_layer1(model)
            if narrow:
                dot = {**meta, "NCP": max(16, triton.next_power_of_2(sum(c)))}
                for key in ("CP0", "CP1", "CP2", "CP3"):
                    dot.pop(key)
            if n and len(d32):
                args = (d32, rs, sp["sp"], sp["z"], rowptr, sp["scale"], sp["chan"], W, out, sp["NS"], cutoff,
                        spacing, *lut[:3])
                meta2 = dict(LUT=lut[3], NBP=nbp, NSP=sp["NSP"], PREC=_precision(), **dot)
                if narrow:
                    _narrow()._moments_fwd[(n,)](*args, BE=NARROW_FWD[0], num_warps=NARROW_FWD[1], **meta2)
                else:
                    try:
                        _moments_fwd_sp[(n,)](*args, BE=DOT_BLOCK, num_warps=DOT_WARPS, **meta2)
                    except triton.runtime.errors.OutOfResources:
                        _moments_fwd_sp[(n,)](*args, BE=16, num_warps=1, num_stages=1, **meta2)
            ctx.geom, ctx.lut = (cutoff, spacing), lut
            if narrow:  # both layers' backward one edge per thread (cello.narrow._edge_bwd)
                pair, scale, chan, W = _tables(model, z, i, j, link)
                ctx.save_for_backward(d32, rs, pair, i.contiguous(), j.contiguous(), scale, chan, W)
                ctx.sp, ctx.narrow, ctx.meta, ctx.link = None, True, meta, link
                if link is not None:
                    link["fused"] = True
                return out.to(d.dtype)
            if c[0] < FUSED_BWD_MIN:  # narrow first layer: the per-edge backward is faster
                pair, scale, chan, W = _tables(model, z, i, j, link)
                ctx.save_for_backward(d32, rs, pair, i, scale, chan, W)
                ctx.sp, ctx.meta, ctx.block = None, meta, block or EDGE_BLOCK
                return out.to(d.dtype)
            ctx.save_for_backward(d32, rs, i, j, rowptr, W)
            ctx.sp, ctx.dot, ctx.nbp, ctx.link = sp, dot, nbp, link
            if link is not None:
                link["fused"] = True
            return out.to(d.dtype)
        ctx.sp = None
        pair, scale, chan, W = _tables(model, z, i, j, link)
        if _use_dot(c[0], DOT_MIN_MOMENTS):
            dot = {**meta, **{f"CP{l}": max(16, triton.next_power_of_2(k)) for l, k in enumerate(c)}}
            parts = [(True, False), (False, True)] if DOT_SPLIT else [(True, True)]
            for do0, do123 in parts:
                _moments_fwd_dot[(n,)](d32, rs, pair, rowptr, scale, chan, W, out, cutoff, spacing, *lut[:3],
                                       LUT=lut[3], NBP=max(16, triton.next_power_of_2(meta["NB"])),
                                       BE=block or DOT_BLOCK, PREC=_precision(), num_warps=DOT_WARPS,
                                       DO0=do0, DO123=do123, **dot)
        else:
            _moments_fwd[(n,)](d32, rs, pair, rowptr, scale, chan, W, out, cutoff, spacing, *lut[:3],
                               LUT=lut[3], BE=block or ATOM_BLOCK, num_warps=ATOM_WARPS, **meta)
        ctx.save_for_backward(d32, rs, pair, i, scale, chan, W)
        ctx.meta, ctx.geom, ctx.block, ctx.lut = meta, (cutoff, spacing), block or EDGE_BLOCK, lut
        return out.to(d.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton moments support first derivatives only")
        if getattr(ctx, "narrow", False):
            d32, rs, pair, i, j, scale, chan, W = ctx.saved_tensors
            link = ctx.link or {}
            G2 = link.get("G2", grad.new_zeros(1).float())
            gdo = link.get("gdo")  # direction part of the orientation-aware messages (Messages.backward)
            gd = gdo.clone() if gdo is not None else torch.empty_like(d32)
            E = len(d32)
            if E:
                keys = ("C0", "C1", "C2", "C3", "NB", "FIRST", "TAPER", "RCZ")
                _narrow()._edge_bwd[(triton.cdiv(E, NARROW_BWD[0]),)](
                    d32, rs, pair, i, j, scale, chan, W, grad.float().contiguous(), link.get("m", G2),
                    link.get("W2", G2), G2, gd, E, *ctx.geom, TWO="G2" in link, CM=link.get("C", 1),
                    LMAX2=link.get("L", 0), BE=NARROW_BWD[0], ACC=gdo is not None, EDGE=link.get("edge", False),
                    num_warps=NARROW_BWD[1], **{k: ctx.meta[k] for k in keys})
            link.clear()
            return gd.to(grad.dtype), None, None, None, None, None, None, None
        if ctx.sp is not None:
            d32, rs, i, j, rowptr, W = ctx.saved_tensors
            gd = torch.zeros_like(d32)
            link = ctx.link or {}
            two = "G2" in link
            G2 = link.get("G2", grad.new_zeros(1).float())
            m32 = link.get("m", G2)
            W2 = link.get("W2", G2)
            gdo = link.get("gdo")  # direction part of the orientation-aware messages (Messages.backward)
            if gdo is not None:
                gd.copy_(gdo)
            n = len(rowptr) - 1
            if n and len(d32):
                args = (d32, rs, ctx.sp["sp"], ctx.sp["z"], j, rowptr, ctx.sp["scale"], ctx.sp["chan"], W,
                        grad.float().contiguous(), m32, W2, G2, gd, ctx.sp["NS"], *ctx.geom, *ctx.lut[:3])
                meta = dict(LUT=ctx.lut[3], NBP=ctx.nbp, NSP=ctx.sp["NSP"], TWO=two, CM=link.get("C", 1),
                            LMAX2=link.get("L", 0), CPM=link.get("CP", 16), PREC=_precision(),
                            num_warps=BWD_WARPS, EDGE=link.get("edge", False), **ctx.dot)
                if ctx.dot["C0"] > SPLIT_BWD_MIN:  # very wide: one launch per part of the pass
                    parts = [dict(DO0=True, DO123=False, DO2=False, ACC=gdo is not None),
                             dict(DO0=False, DO123=True, DO2=False, ACC=True)]
                    if two:
                        parts.append(dict(DO0=False, DO123=False, DO2=True, ACC=True))
                    meta["num_warps"] = SPLIT_WARPS
                    for part in parts:
                        _bonds_bwd_sp[(n,)](*args, BE=BWD_BLOCK or DOT_BLOCK, num_stages=SPLIT_STAGES, **meta, **part)
                else:
                    try:
                        _bonds_bwd_sp[(n,)](*args, BE=BWD_BLOCK or DOT_BLOCK, num_stages=BWD_STAGES,
                                            ACC=gdo is not None, **meta)
                    except triton.runtime.errors.OutOfResources:  # very wide models: smaller tiles
                        _bonds_bwd_sp[(n,)](*args, BE=16, num_stages=1, ACC=gdo is not None, **meta)
            link.clear()
            return gd.to(grad.dtype), None, None, None, None, None, None, None
        d32, rs, pair, i, scale, chan, W = ctx.saved_tensors
        gd = torch.zeros_like(d32)
        E = len(d32)
        if E:
            _moments_bwd[(triton.cdiv(E, ctx.block),)](
                d32, rs, pair, i, grad.float().contiguous(), scale, chan, W, gd, E, *ctx.geom,
                *ctx.lut[:3], LUT=ctx.lut[3], BE=ctx.block, num_warps=EDGE_WARPS, **ctx.meta)
        return gd.to(grad.dtype), None, None, None, None, None, None, None


class Coupling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, d, s, p, model, z, i, j, w=None, block=None):
        cfg = model.cfg
        n = len(s)
        rowptr = _rowptr(i, n)
        S = s.shape[1]
        V = 0 if p is None else p.shape[1]
        if V not in (0, 2):
            raise NotImplementedError("Triton coupling covers 0 or 2 exchanged vectors")
        d32 = d.detach().float().contiguous()
        s32 = s.detach().float().contiguous()
        p32 = p.detach().float().contiguous() if V else s32.new_zeros(1)
        K = model.kernel.weight.detach().float().contiguous()
        KV = model.kernel_v.weight.detach().float().contiguous() if V else K
        energy = s32.new_zeros(n)
        gs = torch.zeros_like(s32)
        gp = torch.zeros_like(p32)
        gd = torch.zeros_like(d32)
        lut = _lut(cfg, d.device)
        rs, rcz = _edge_scale(model, z, i, j, d.device)
        wt = s32.new_ones(n) if w is None else w.detach().float().contiguous()
        _coupling[(n,)](d32, rs, j.contiguous(), rowptr, s32, p32, K, KV, wt, energy, gs, gp, gd,
                        cfg.cutoff, cfg.spacing, *lut[:3], LUT=lut[3],
                        S=S, SP=triton.next_power_of_2(S), V=V,
                        NB=cfg.radial_bases, BE=block or ATOM_BLOCK, FIRST=FIRST, TAPER=TAPER, RCZ=rcz,
                        num_warps=ATOM_WARPS)
        ctx.save_for_backward(gd, gs, gp, energy)
        ctx.vector, ctx.weighted = V > 0, w is not None
        ctx.dtypes = (d.dtype, s.dtype, w.dtype if w is not None else d.dtype)
        return (wt * energy).to(d.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton coupling supports first derivatives only")
        gd, gs, gp, energy = ctx.saved_tensors
        scale = grad.max()
        if not torch.allclose(grad, scale.expand_as(grad)):
            raise RuntimeError("Triton coupling expects d(sum of energies)")
        out_p = (gp * scale).to(ctx.dtypes[1]) if ctx.vector else None
        out_w = (energy * scale).to(ctx.dtypes[2]) if ctx.weighted else None
        return ((gd * scale).to(ctx.dtypes[0]), (gs * scale).to(ctx.dtypes[1]), out_p,
                None, None, None, None, out_w, None)


class Messages(torch.autograd.Function):
    """Second-layer sums [N, (lmax2 + 1)^2 c2] of a two-layer model; m [N, c2] the atoms' scalar messages and,
    for orientation-aware messages, t [N, T] the sender tensors (LREC.sender_values): the edge messages
    m_j + U' o_e are then formed once per edge (_edge_messages) and dE/dt is returned as well."""

    @staticmethod
    def forward(ctx, d, m, model, z, i, j, n, block=None, link=None, t=None):
        cfg = model.cfg
        rowptr = _rowptr(i, n, link)
        C, L = cfg.channels2, cfg.lmax2
        W = model.radial2.weight.detach().float().contiguous()
        d32 = d.detach().float().contiguous()
        m32 = m.detach().float().contiguous()
        out = d32.new_zeros(n, (L + 1) ** 2 * C)
        lut = _lut(cfg, d.device)
        rs, rcz = _edge_scale(model, z, i, j, d.device, link)
        meta = dict(C=C, LMAX=L, NB=cfg.radial_bases, CP=max(2, triton.next_power_of_2(C)),
                    FIRST=FIRST, TAPER=TAPER, RCZ=rcz)
        j = j.contiguous()
        E = len(d32)
        msg, t32, U, orient = m32, None, None, None
        if t is not None:
            K1, K2, K3 = cfg.sender_channels
            orient = dict(K1=K1, K2=K2, K3=K3, KP1=max(16, triton.next_power_of_2(K1)),
                          KP2=max(16, triton.next_power_of_2(K2)), KP3=max(16, triton.next_power_of_2(K3)),
                          T=3 * K1 + 5 * K2 + 7 * K3, A=K1 + K2 + K3)
            t32 = t.detach().float().contiguous()
            U = (model.omix.weight * model.oscale).detach().float().contiguous()
            msg = d32.new_empty(E, C)
            perm = torch.argsort(j, stable=True)  # edges by neighbour, for the backward gather
            rowptr_j = torch.cat([j.new_zeros(1), torch.cumsum(torch.bincount(j, minlength=n), 0)]).to(torch.int64)
            if E:
                _edge_messages[(triton.cdiv(E, EDGE_MSG_BLOCK),)](
                    d32, j, m32, t32, U, msg, E, C=C, CP=max(16, triton.next_power_of_2(C)), BE=EDGE_MSG_BLOCK,
                    PREC=_precision(), num_warps=EDGE_MSG_WARPS, **orient)
        edge = t is not None
        narrow = _narrow_layer2(cfg)
        if E and narrow:
            _narrow()._messages_fwd[(n,)](d32, rs, j, rowptr, msg, W, out, cfg.cutoff, cfg.spacing,
                                          QP=max(16, triton.next_power_of_2((L + 1) * C)), BE=NARROW_MSG[0],
                                          PREC=_precision(), num_warps=NARROW_MSG[1], EDGE=edge, **meta)
        elif E and _use_dot(C, DOT_MIN_MESSAGES):
            dot = dict(meta, CP=max(16, triton.next_power_of_2(C)))
            _messages_fwd_dot[(n,)](d32, rs, j, rowptr, msg, W, out, cfg.cutoff, cfg.spacing, *lut[:3],
                                    LUT=lut[3], NBP=max(16, triton.next_power_of_2(cfg.radial_bases)),
                                    BE=block or DOT_BLOCK, PREC=_precision(), num_warps=DOT_WARPS, EDGE=edge, **dot)
        elif E:
            _messages_fwd[(n,)](d32, rs, j, rowptr, msg, W, out, cfg.cutoff, cfg.spacing, *lut[:3],
                                LUT=lut[3], BE=block or ATOM_BLOCK, num_warps=ATOM_WARPS, EDGE=edge, **meta)
        ctx.save_for_backward(d32, rs, m32, msg, i, j, rowptr, W, *([t32, U, perm, rowptr_j] if edge else []))
        ctx.meta, ctx.geom, ctx.block, ctx.lut, ctx.orient = meta, (cfg.cutoff, cfg.spacing), block, lut, orient
        ctx.narrow = narrow
        ctx.dtypes = (d.dtype, m.dtype, t.dtype if edge else None)
        ctx.link = link if link is not None and link.get("fused") else None
        return out.to(d.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("Triton messages support first derivatives only")
        d32, rs, m32, msg, i, j, rowptr, W, *rest = ctx.saved_tensors
        G = grad.float().contiguous()
        gm = torch.zeros_like(m32)
        E, n, C = len(d32), len(m32), ctx.meta["C"]
        edge = ctx.orient is not None
        gt = gdo = None
        if edge:  # dE/dm, dE/dt and the direction part of dE/dd that the orientation scalars add
            t32, U, perm, rowptr_j = rest
            gt, gdo = torch.zeros_like(t32), torch.zeros_like(d32)
            if E:
                h = torch.empty_like(msg)
                cpm = max(16, triton.next_power_of_2(C))
                _edge_messages_h[(n,)](
                    d32, rs, j, rowptr, G, W, t32, U, h, gdo, *ctx.geom, *ctx.lut[:3], LUT=ctx.lut[3], CM=C,
                    LMAX=ctx.meta["LMAX"], NB=ctx.meta["NB"], NBP=max(16, triton.next_power_of_2(ctx.meta["NB"])),
                    CPM=cpm, BE=16, FIRST=FIRST, TAPER=TAPER, RCZ=ctx.meta["RCZ"], PREC=_precision(), num_warps=2,
                    num_stages=1, **ctx.orient)  # Triton 3.5's default pipelining exceeds 99 KB shared memory (XXL)
                _edge_messages_gather[(n,)](d32, perm, rowptr_j, h, U, gm, gt, CM=C, CPM=cpm, BE=16,
                                            PREC=_precision(), num_warps=2, num_stages=1, **ctx.orient)
        gt_out = gt.to(ctx.dtypes[2]) if edge else None
        if not edge and E and ctx.narrow:
            _narrow()._atom_gm[(n,)](d32, rs, j, rowptr, G, W, gm, *ctx.geom, BE=NARROW_MSG[0], num_warps=NARROW_MSG[1],
                                     **ctx.meta)
        if ctx.link is not None:  # dE/dd of this layer is added by the fused Moments backward
            if not edge and E and ctx.narrow:
                pass
            elif not edge and E and C >= SCATTER_MIN:
                _messages_bwd_m_scatter[(n,)](
                    d32, rs, j, rowptr, G, W, gm, *ctx.geom, *ctx.lut[:3], LUT=ctx.lut[3], CM=C,
                    LMAX=ctx.meta["LMAX"], NB=ctx.meta["NB"], NBP=max(16, triton.next_power_of_2(ctx.meta["NB"])),
                    CPM=max(16, triton.next_power_of_2(C)), BE=16, FIRST=FIRST, TAPER=TAPER, RCZ=ctx.meta["RCZ"],
                    PREC=_precision(), num_warps=2)
            elif not edge and E:
                _messages_bwd_m[(n,)](d32, rs, j, rowptr, G, W, gm, *ctx.geom, *ctx.lut[:3],
                                      LUT=ctx.lut[3], BE=ctx.block or ATOM_BLOCK, num_warps=ATOM_WARPS,
                                      **ctx.meta)
            ctx.link.update(G2=G, m=msg, W2=W, C=C, L=ctx.meta["LMAX"], CP=max(16, triton.next_power_of_2(C)),
                            edge=edge, gdo=gdo)
            return None, gm.to(ctx.dtypes[1]), None, None, None, None, None, None, None, gt_out
        gd = torch.zeros_like(d32)
        if E:
            _messages_bwd_d[(triton.cdiv(E, ctx.block or EDGE_BLOCK),)](
                d32, rs, i, j, msg, G, W, gd, E, *ctx.geom, *ctx.lut[:3], LUT=ctx.lut[3],
                BE=ctx.block or EDGE_BLOCK, num_warps=EDGE_WARPS, EDGE=edge, **ctx.meta)
            if edge:
                gd += gdo
            elif not ctx.narrow:
                _messages_bwd_m[(n,)](d32, rs, j, rowptr, G, W, gm, *ctx.geom, *ctx.lut[:3],
                                      LUT=ctx.lut[3], BE=ctx.block or ATOM_BLOCK, num_warps=ATOM_WARPS,
                                      **ctx.meta)
        return gd.to(ctx.dtypes[0]), gm.to(ctx.dtypes[1]), None, None, None, None, None, None, None, gt_out
