"""Triton bond kernels for narrow models (cello S, 2026-12-17). Narrow first layers (kernels.FUSED_BWD_MIN) and second
layers (kernels.NARROW_MSG_MAX) waste most of the padded tensor-core dots of cello.kernels: every angular order is padded to
16 harmonics and 16 channels, the 8 radial functions to 16, and each dot runs three times (tf32x3, FP32-level forces).
Here:
- forward sums (one program per atom): all orders packed into one harmonic index q = l^2 + m (16) and one channel index p
  (first-layer filters [C0 | C1 | C2 | C3]; second-layer radial functions (l, c) -> l C + c), so the sum over edges is a
  single [16, E] x [E, P] dot whose block-diagonal part (same order) is stored; second-layer radial functions as FMAs;
- backward of both layers (_edge_bwd): one edge per thread in plain FP32 FMAs (radial basis of NB <= 8 functions and
  harmonics as named per-thread values, channels and orders unrolled at compile time): no padding, no cross-thread
  reductions;
- dE/dm (_atom_gm): one program per atom over its own edges (reverse edges, u -> -u), one edge per thread with the
  neighbour's dE/dA2 rows read as per-thread vectors.
RTX 4090 D, CELLO-Mezzo on MgO, 97,336 atoms, 65 pairs per atom: 3.7 ms per step for the
bond kernels against 12.1 ms with the cello.kernels path."""

import triton
import triton.language as tl

from .kernels import _geometry, _harmonics, _msg, _radial_padded, _species_chan, _species_scale, _wtile


@triton.jit
def _harm16(col, x, y, z):
    """The 16 harmonics as an [E, 16] block (col [1, 16])."""
    h = _harmonics(x, y, z)
    out = tl.where(col == 1, h[1][:, None], 0.0)
    out = tl.where(col == 2, h[2][:, None], out)
    out = tl.where(col == 3, h[3][:, None], out)
    out = tl.where(col == 4, h[4][:, None], out)
    out = tl.where(col == 5, h[5][:, None], out)
    out = tl.where(col == 6, h[6][:, None], out)
    out = tl.where(col == 7, h[7][:, None], out)
    out = tl.where(col == 8, h[8][:, None], out)
    out = tl.where(col == 9, h[9][:, None], out)
    out = tl.where(col == 10, h[10][:, None], out)
    out = tl.where(col == 11, h[11][:, None], out)
    out = tl.where(col == 12, h[12][:, None], out)
    out = tl.where(col == 13, h[13][:, None], out)
    out = tl.where(col == 14, h[14][:, None], out)
    out = tl.where(col == 15, h[15][:, None], out)
    return tl.where(col == 0, 1.0, out)


@triton.jit
def _orders(q):
    """Order l and index m of packed harmonic index q = l^2 + m."""
    lq = (q >= 1).to(tl.int32) + (q >= 4).to(tl.int32) + (q >= 9).to(tl.int32)
    return lq, q - lq * lq


@triton.jit
def _block1(q, p, C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr):
    """Offsets into an atom's first-layer sums [M] (order blocks (2l + 1, C_l) row-major) of the [16, P] tile
    (harmonic q, packed channel p), and the block-diagonal mask (same order, p < NC)."""
    lq, mq = _orders(q)
    lp = (p >= C0).to(tl.int32) + (p >= C0 + C1).to(tl.int32) + (p >= C0 + C1 + C2).to(tl.int32)
    coff = tl.where(lp == 0, 0, tl.where(lp == 1, C0, tl.where(lp == 2, C0 + C1, C0 + C1 + C2)))
    cl = tl.where(lp == 0, C0, tl.where(lp == 1, C1, tl.where(lp == 2, C2, C3)))
    moff = tl.where(lp == 0, 0, tl.where(lp == 1, C0, tl.where(lp == 2, C0 + 3 * C1, C0 + 3 * C1 + 5 * C2)))
    off = moff[None, :] + mq[:, None] * cl[None, :] + (p - coff)[None, :]
    return off, (lq[:, None] == lp[None, :]) & (p[None, :] < C0 + C1 + C2 + C3)


@triton.jit
def _block2(q, p, C: tl.constexpr, LMAX: tl.constexpr):
    """As _block1 for the second-layer sums [(LMAX + 1)^2 C] (row q C + c) and packed (l, c) = l C + c."""
    lq, _ = _orders(q)
    return q[:, None] * C + (p % C)[None, :], (lq[:, None] == (p // C)[None, :]) & (p[None, :] < (LMAX + 1) * C)


@triton.jit
def _moments_fwd(d_ptr, rs_ptr, sp_ptr, z_ptr, rowptr_ptr, scale_ptr, chan_ptr, W_ptr, out_ptr, NS,
                 CUTOFF, SPACING, lut_ptr, H, NG, LUT: tl.constexpr,
                 C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                 NB: tl.constexpr, NBP: tl.constexpr, NCP: tl.constexpr, NSP: tl.constexpr, BE: tl.constexpr,
                 FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr, PREC: tl.constexpr):
    """First-layer sums b[n] of one atom (one program per atom): acc[q, p] = sum_e Y_q(u_e) w_p(e), stored
    where q and p have the same order; w = (g sc) W^T chan with the species-pair scales of kernels._moments_fwd_sp."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    zn = tl.load(z_ptr + n)
    NC: tl.constexpr = C0 + C1 + C2 + C3
    M: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    col = tl.arange(0, 16)[None, :]
    Wt = _wtile(W_ptr, 0, NC, NB, NBP, NCP)
    acc = tl.zeros((16, NCP), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        sp = tl.load(sp_ptr + e, mask=mask, other=-1)
        g, b = _radial_padded(r, e, mask, rs_ptr, CUTOFF, SPACING, lut_ptr, H, NG, NB, NBP, LUT, FIRST, TAPER, RCZ)
        g = 0.5 * g * _species_scale(sp, NS, scale_ptr, zn, NB, NSP, NBP, BE)
        w = tl.dot(g, Wt, input_precision=PREC) * _species_chan(sp, NS, chan_ptr, zn, 0, NC, NC, NSP, NCP, BE)
        acc += tl.dot(tl.trans(_harm16(col, x, y, z)), w, input_precision=PREC)
    off, ok = _block1(tl.arange(0, 16), tl.arange(0, NCP), C0, C1, C2, C3)
    tl.store(out_ptr + n * M + off, acc, mask=ok)


# ---- One edge per thread (2026-12-17): the backward of narrow models in plain FP32 FMAs. Each thread holds its edge's
# radial basis (NB <= 8 named values), harmonics and the direction accumulators a_q; channels and orders are unrolled
# at compile time (static_range), so nothing is reduced across threads and no dot is padded.

@triton.jit
def _gpair(rr, env, denv, s, B: tl.constexpr, SPACING, FIRST: tl.constexpr):
    """Gaussian B times the taper at rr = r s, and d/dr (cello.kernels._radial with the element scale s)."""
    q = (rr - (B * SPACING + FIRST)) / SPACING
    gauss = tl.exp(-0.85 * q * q)
    return gauss * env, (gauss * (-1.7 * q / SPACING) * env + gauss * denv) * s


@triton.jit
def _basis8(r, s, CUTOFF, SPACING, NB: tl.constexpr, FIRST: tl.constexpr, TAPER: tl.constexpr):
    """The NB <= 8 radial functions and derivatives of an edge (unused ones zero)."""
    rr = r * s
    t = tl.minimum(tl.maximum((CUTOFF - rr) / TAPER, 0.0), 1.0)
    env = t * t * t * (10 + t * (-15 + 6 * t))
    denv = -30 * t * t * (1 - t) * (1 - t) / TAPER
    zero = r * 0
    g0, d0 = _gpair(rr, env, denv, s, 0, SPACING, FIRST)
    g1, d1, g2, d2, g3, d3, g4, d4, g5, d5, g6, d6, g7, d7 = (zero, zero, zero, zero, zero, zero, zero, zero, zero,
                                                              zero, zero, zero, zero, zero)
    if NB > 1:
        g1, d1 = _gpair(rr, env, denv, s, 1, SPACING, FIRST)
    if NB > 2:
        g2, d2 = _gpair(rr, env, denv, s, 2, SPACING, FIRST)
    if NB > 3:
        g3, d3 = _gpair(rr, env, denv, s, 3, SPACING, FIRST)
    if NB > 4:
        g4, d4 = _gpair(rr, env, denv, s, 4, SPACING, FIRST)
    if NB > 5:
        g5, d5 = _gpair(rr, env, denv, s, 5, SPACING, FIRST)
    if NB > 6:
        g6, d6 = _gpair(rr, env, denv, s, 6, SPACING, FIRST)
    if NB > 7:
        g7, d7 = _gpair(rr, env, denv, s, 7, SPACING, FIRST)
    return g0, g1, g2, g3, g4, g5, g6, g7, d0, d1, d2, d3, d4, d5, d6, d7


@triton.jit
def _fsum(W_ptr, row, NB: tl.constexpr, x0, x1, x2, x3, x4, x5, x6, x7):
    """sum_b x_b W[row, b] for b < NB (W [rows, NB]; uniform loads)."""
    base = W_ptr + row * NB
    acc = x0 * tl.load(base)
    if NB > 1:
        acc += x1 * tl.load(base + 1)
    if NB > 2:
        acc += x2 * tl.load(base + 2)
    if NB > 3:
        acc += x3 * tl.load(base + 3)
    if NB > 4:
        acc += x4 * tl.load(base + 4)
    if NB > 5:
        acc += x5 * tl.load(base + 5)
    if NB > 6:
        acc += x6 * tl.load(base + 6)
    if NB > 7:
        acc += x7 * tl.load(base + 7)
    return acc


@triton.jit
def _tangent(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, x, y, z):
    """sum_q a_q dY_q/du (ambient gradients of the polynomial forms of kernels._harmonics) as three vectors."""
    s3 = 1.7320508075688772
    A = 0.7905694150420949
    B = 3.872983346207417
    C = 0.6123724356957945
    D = 1.9364916731037085
    xx = x * x
    yy = y * y
    zz = z * z
    q = C * (5 * zz - 1)
    gx = a1 + s3 * (a4 * y + a7 * z + a8 * x) + 6 * A * x * y * a9 + B * y * z * a10 + q * a13 \
        + 2 * D * x * z * a14 + 3 * A * (xx - yy) * a15
    gy = a2 + s3 * (a4 * x + a5 * z - a8 * y) + 3 * A * (xx - yy) * a9 + B * x * z * a10 + q * a11 \
        - 2 * D * y * z * a14 - 6 * A * x * y * a15
    gz = a3 + s3 * (a5 * y + a7 * x) + 3 * z * a6 + B * x * y * a10 + 10 * C * y * z * a11 \
        + (7.5 * zz - 1.5) * a12 + 10 * C * x * z * a13 + D * (xx - yy) * a14
    return gx, gy, gz


@triton.jit
def _edge_bwd(d_ptr, rs_ptr, pair_ptr, i_ptr, j_ptr, scale_ptr, chan_ptr, W_ptr, G1_ptr, m_ptr, W2_ptr, G2_ptr,
              gd_ptr, E, CUTOFF, SPACING, C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
              NB: tl.constexpr, TWO: tl.constexpr, CM: tl.constexpr, LMAX2: tl.constexpr, BE: tl.constexpr,
              FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr, ACC: tl.constexpr = False,
              EDGE: tl.constexpr = False):
    """dE/dd_e of both layers, one edge per thread (one program per BE edges): radial part sum_c dw_c T_c and the
    direction accumulators a_q = sum_c w_c G[i_e, q, c] of both layers, then the tangential gradient (_tangent)."""
    e = tl.program_id(0) * BE + tl.arange(0, BE)
    mask = e < E
    NC: tl.constexpr = C0 + C1 + C2 + C3
    M1: tl.constexpr = C0 + 3 * C1 + 5 * C2 + 7 * C3
    r, x, y, z = _geometry(d_ptr, e, mask)
    i = tl.load(i_ptr + e, mask=mask, other=0)
    pair = tl.load(pair_ptr + e, mask=mask, other=0)
    if RCZ:
        s = tl.load(rs_ptr + e, mask=mask, other=1.0)
    else:
        s = r * 0 + 1.0
    g0, g1, g2, g3, g4, g5, g6, g7, d0, d1, d2, d3, d4, d5, d6, d7 = _basis8(r, s, CUTOFF, SPACING, NB, FIRST, TAPER)
    sc = scale_ptr + pair * NB
    zero = r * 0
    h0, h1, h2, h3, h4, h5, h6, h7 = zero, zero, zero, zero, zero, zero, zero, zero
    k0, k1, k2, k3, k4, k5, k6, k7 = zero, zero, zero, zero, zero, zero, zero, zero
    v = 0.5 * tl.load(sc)
    h0, k0 = g0 * v, d0 * v
    if NB > 1:
        v = 0.5 * tl.load(sc + 1)
        h1, k1 = g1 * v, d1 * v
    if NB > 2:
        v = 0.5 * tl.load(sc + 2)
        h2, k2 = g2 * v, d2 * v
    if NB > 3:
        v = 0.5 * tl.load(sc + 3)
        h3, k3 = g3 * v, d3 * v
    if NB > 4:
        v = 0.5 * tl.load(sc + 4)
        h4, k4 = g4 * v, d4 * v
    if NB > 5:
        v = 0.5 * tl.load(sc + 5)
        h5, k5 = g5 * v, d5 * v
    if NB > 6:
        v = 0.5 * tl.load(sc + 6)
        h6, k6 = g6 * v, d6 * v
    if NB > 7:
        v = 0.5 * tl.load(sc + 7)
        h7, k7 = g7 * v, d7 * v
    Y = _harmonics(x, y, z)
    radial = zero
    a1, a2, a3, a4, a5, a6, a7, a8 = zero, zero, zero, zero, zero, zero, zero, zero
    a9, a10, a11, a12, a13, a14, a15 = zero, zero, zero, zero, zero, zero, zero
    gb = G1_ptr + i * M1
    cb = chan_ptr + pair * NC
    for c in tl.static_range(C0):
        radial += tl.load(cb + c) * _fsum(W_ptr, c, NB, k0, k1, k2, k3, k4, k5, k6, k7) * tl.load(gb + c)
    for c in tl.static_range(C1):
        p = C0 + c
        ch = tl.load(cb + p)
        w = ch * _fsum(W_ptr, p, NB, h0, h1, h2, h3, h4, h5, h6, h7)
        dw = ch * _fsum(W_ptr, p, NB, k0, k1, k2, k3, k4, k5, k6, k7)
        u1 = tl.load(gb + C0 + c)
        u2 = tl.load(gb + C0 + C1 + c)
        u3 = tl.load(gb + C0 + 2 * C1 + c)
        radial += dw * (Y[1] * u1 + Y[2] * u2 + Y[3] * u3)
        a1 += w * u1
        a2 += w * u2
        a3 += w * u3
    for c in tl.static_range(C2):
        p = C0 + C1 + c
        ch = tl.load(cb + p)
        w = ch * _fsum(W_ptr, p, NB, h0, h1, h2, h3, h4, h5, h6, h7)
        dw = ch * _fsum(W_ptr, p, NB, k0, k1, k2, k3, k4, k5, k6, k7)
        o = C0 + 3 * C1 + c
        u4 = tl.load(gb + o)
        u5 = tl.load(gb + o + C2)
        u6 = tl.load(gb + o + 2 * C2)
        u7 = tl.load(gb + o + 3 * C2)
        u8 = tl.load(gb + o + 4 * C2)
        radial += dw * (Y[4] * u4 + Y[5] * u5 + Y[6] * u6 + Y[7] * u7 + Y[8] * u8)
        a4 += w * u4
        a5 += w * u5
        a6 += w * u6
        a7 += w * u7
        a8 += w * u8
    for c in tl.static_range(C3):
        p = C0 + C1 + C2 + c
        ch = tl.load(cb + p)
        w = ch * _fsum(W_ptr, p, NB, h0, h1, h2, h3, h4, h5, h6, h7)
        dw = ch * _fsum(W_ptr, p, NB, k0, k1, k2, k3, k4, k5, k6, k7)
        o = C0 + 3 * C1 + 5 * C2 + c
        u9 = tl.load(gb + o)
        u10 = tl.load(gb + o + C3)
        u11 = tl.load(gb + o + 2 * C3)
        u12 = tl.load(gb + o + 3 * C3)
        u13 = tl.load(gb + o + 4 * C3)
        u14 = tl.load(gb + o + 5 * C3)
        u15 = tl.load(gb + o + 6 * C3)
        radial += dw * (Y[9] * u9 + Y[10] * u10 + Y[11] * u11 + Y[12] * u12 + Y[13] * u13 + Y[14] * u14
                        + Y[15] * u15)
        a9 += w * u9
        a10 += w * u10
        a11 += w * u11
        a12 += w * u12
        a13 += w * u13
        a14 += w * u14
        a15 += w * u15
    if TWO:
        M2: tl.constexpr = (LMAX2 + 1) * (LMAX2 + 1) * CM
        j = tl.load(j_ptr + e, mask=mask, other=0)
        hb = G2_ptr + i * M2
        for c in tl.static_range(CM):
            if EDGE:
                mj = 0.5 * tl.load(m_ptr + e * CM + c, mask=mask, other=0.0)
            else:
                mj = 0.5 * tl.load(m_ptr + j * CM + c, mask=mask, other=0.0)
            radial += mj * _fsum(W2_ptr, c, NB, d0, d1, d2, d3, d4, d5, d6, d7) * tl.load(hb + c)
            if LMAX2 >= 1:
                w = mj * _fsum(W2_ptr, CM + c, NB, g0, g1, g2, g3, g4, g5, g6, g7)
                dw = mj * _fsum(W2_ptr, CM + c, NB, d0, d1, d2, d3, d4, d5, d6, d7)
                u1 = tl.load(hb + CM + c)
                u2 = tl.load(hb + 2 * CM + c)
                u3 = tl.load(hb + 3 * CM + c)
                radial += dw * (Y[1] * u1 + Y[2] * u2 + Y[3] * u3)
                a1 += w * u1
                a2 += w * u2
                a3 += w * u3
            if LMAX2 >= 2:
                w = mj * _fsum(W2_ptr, 2 * CM + c, NB, g0, g1, g2, g3, g4, g5, g6, g7)
                dw = mj * _fsum(W2_ptr, 2 * CM + c, NB, d0, d1, d2, d3, d4, d5, d6, d7)
                u4 = tl.load(hb + 4 * CM + c)
                u5 = tl.load(hb + 5 * CM + c)
                u6 = tl.load(hb + 6 * CM + c)
                u7 = tl.load(hb + 7 * CM + c)
                u8 = tl.load(hb + 8 * CM + c)
                radial += dw * (Y[4] * u4 + Y[5] * u5 + Y[6] * u6 + Y[7] * u7 + Y[8] * u8)
                a4 += w * u4
                a5 += w * u5
                a6 += w * u6
                a7 += w * u7
                a8 += w * u8
            if LMAX2 >= 3:
                w = mj * _fsum(W2_ptr, 3 * CM + c, NB, g0, g1, g2, g3, g4, g5, g6, g7)
                dw = mj * _fsum(W2_ptr, 3 * CM + c, NB, d0, d1, d2, d3, d4, d5, d6, d7)
                u9 = tl.load(hb + 9 * CM + c)
                u10 = tl.load(hb + 10 * CM + c)
                u11 = tl.load(hb + 11 * CM + c)
                u12 = tl.load(hb + 12 * CM + c)
                u13 = tl.load(hb + 13 * CM + c)
                u14 = tl.load(hb + 14 * CM + c)
                u15 = tl.load(hb + 15 * CM + c)
                radial += dw * (Y[9] * u9 + Y[10] * u10 + Y[11] * u11 + Y[12] * u12 + Y[13] * u13 + Y[14] * u14
                                + Y[15] * u15)
                a9 += w * u9
                a10 += w * u10
                a11 += w * u11
                a12 += w * u12
                a13 += w * u13
                a14 += w * u14
                a15 += w * u15
    gx, gy, gz = _tangent(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, x, y, z)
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
def _frow(W_ptr, row: tl.constexpr, c, cm, NB: tl.constexpr, g0, g1, g2, g3, g4, g5, g6, g7):
    """[E, CP] tile sum_b g_b[e] W[row + c, b] (rows of W as uniform [CP] vectors)."""
    base = W_ptr + (row + c) * NB
    acc = g0[:, None] * tl.load(base, mask=cm, other=0.0)[None, :]
    if NB > 1:
        acc += g1[:, None] * tl.load(base + 1, mask=cm, other=0.0)[None, :]
    if NB > 2:
        acc += g2[:, None] * tl.load(base + 2, mask=cm, other=0.0)[None, :]
    if NB > 3:
        acc += g3[:, None] * tl.load(base + 3, mask=cm, other=0.0)[None, :]
    if NB > 4:
        acc += g4[:, None] * tl.load(base + 4, mask=cm, other=0.0)[None, :]
    if NB > 5:
        acc += g5[:, None] * tl.load(base + 5, mask=cm, other=0.0)[None, :]
    if NB > 6:
        acc += g6[:, None] * tl.load(base + 6, mask=cm, other=0.0)[None, :]
    if NB > 7:
        acc += g7[:, None] * tl.load(base + 7, mask=cm, other=0.0)[None, :]
    return acc


@triton.jit
def _atom_gm(d_ptr, rs_ptr, j_ptr, rowptr_ptr, G_ptr, W_ptr, gm_ptr, CUTOFF, SPACING, C: tl.constexpr,
               LMAX: tl.constexpr, NB: tl.constexpr, CP: tl.constexpr, BE: tl.constexpr, FIRST: tl.constexpr,
               TAPER: tl.constexpr, RCZ: tl.constexpr):
    """dE/dm_n = sum over the reverse edges (k -> n) of sum_lm G2[k, lm, c] Y_lm R2_lc, gathered over n's own edges
    (u -> -u: sign (-1)^l), one program per atom. Each harmonic row G2[k, q, :] is read as one [CP] vector per thread
    ([E, CP] tiles with the channels within a thread; the neighbours k are scattered, so scalar gathers would touch
    one cache line per lane and channel); the per-thread partial sums are reduced once at the end."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    M: tl.constexpr = (LMAX + 1) * (LMAX + 1) * C
    c = tl.arange(0, CP)
    cm = c < C
    acc = tl.zeros((BE, CP), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        k = tl.load(j_ptr + e, mask=mask, other=0)
        if RCZ:
            s = tl.load(rs_ptr + e, mask=mask, other=1.0)
        else:
            s = r * 0 + 1.0
        g0, g1, g2, g3, g4, g5, g6, g7, d0, d1, d2, d3, d4, d5, d6, d7 = _basis8(r, s, CUTOFF, SPACING, NB, FIRST,
                                                                                 TAPER)
        w = tl.where(mask, 0.5, 0.0)
        g0, g1, g2, g3, g4, g5, g6, g7 = g0 * w, g1 * w, g2 * w, g3 * w, g4 * w, g5 * w, g6 * w, g7 * w
        Y = _harmonics(x, y, z)
        hb = G_ptr + k[:, None] * M + c[None, :]
        mk = mask[:, None] & cm[None, :]
        acc += _frow(W_ptr, 0, c, cm, NB, g0, g1, g2, g3, g4, g5, g6, g7) * tl.load(hb, mask=mk, other=0.0)
        if LMAX >= 1:
            t = Y[1][:, None] * tl.load(hb + C, mask=mk, other=0.0)
            t += Y[2][:, None] * tl.load(hb + 2 * C, mask=mk, other=0.0)
            t += Y[3][:, None] * tl.load(hb + 3 * C, mask=mk, other=0.0)
            acc -= _frow(W_ptr, C, c, cm, NB, g0, g1, g2, g3, g4, g5, g6, g7) * t
        if LMAX >= 2:
            t = Y[4][:, None] * tl.load(hb + 4 * C, mask=mk, other=0.0)
            t += Y[5][:, None] * tl.load(hb + 5 * C, mask=mk, other=0.0)
            t += Y[6][:, None] * tl.load(hb + 6 * C, mask=mk, other=0.0)
            t += Y[7][:, None] * tl.load(hb + 7 * C, mask=mk, other=0.0)
            t += Y[8][:, None] * tl.load(hb + 8 * C, mask=mk, other=0.0)
            acc += _frow(W_ptr, 2 * C, c, cm, NB, g0, g1, g2, g3, g4, g5, g6, g7) * t
        if LMAX >= 3:
            t = Y[9][:, None] * tl.load(hb + 9 * C, mask=mk, other=0.0)
            t += Y[10][:, None] * tl.load(hb + 10 * C, mask=mk, other=0.0)
            t += Y[11][:, None] * tl.load(hb + 11 * C, mask=mk, other=0.0)
            t += Y[12][:, None] * tl.load(hb + 12 * C, mask=mk, other=0.0)
            t += Y[13][:, None] * tl.load(hb + 13 * C, mask=mk, other=0.0)
            t += Y[14][:, None] * tl.load(hb + 14 * C, mask=mk, other=0.0)
            t += Y[15][:, None] * tl.load(hb + 15 * C, mask=mk, other=0.0)
            acc -= _frow(W_ptr, 3 * C, c, cm, NB, g0, g1, g2, g3, g4, g5, g6, g7) * t
    tl.store(gm_ptr + n * C + c, tl.sum(acc, axis=0), mask=cm)


@triton.jit
def _messages_fwd(d_ptr, rs_ptr, j_ptr, rowptr_ptr, m_ptr, W_ptr, out_ptr, CUTOFF, SPACING, C: tl.constexpr,
                    LMAX: tl.constexpr, NB: tl.constexpr, QP: tl.constexpr, CP: tl.constexpr, BE: tl.constexpr,
                    FIRST: tl.constexpr, TAPER: tl.constexpr, RCZ: tl.constexpr, PREC: tl.constexpr,
                    EDGE: tl.constexpr = False):
    """Second-layer sums A2[n] = sum_e Y(u_e) R2(r_e) m_e of one atom (one program per atom): the radial functions
    of all orders as FP32 FMAs ([E, QP] packed (l, c) columns), the sum over edges as one [16, E] x [E, QP] dot
    (CP unused: the launch passes the meta of the other message kernels)."""
    n = tl.program_id(0)
    start = tl.load(rowptr_ptr + n)
    end = tl.load(rowptr_ptr + n + 1)
    NQ: tl.constexpr = (LMAX + 1) * C
    col = tl.arange(0, 16)[None, :]
    p = tl.arange(0, QP)
    pm = p < NQ
    acc = tl.zeros((16, QP), dtype=tl.float32)
    for e0 in range(start, end, BE):
        e = e0 + tl.arange(0, BE)
        mask = e < end
        r, x, y, z = _geometry(d_ptr, e, mask)
        j = tl.load(j_ptr + e, mask=mask, other=0)
        if RCZ:
            s = tl.load(rs_ptr + e, mask=mask, other=1.0)
        else:
            s = r * 0 + 1.0
        g0, g1, g2, g3, g4, g5, g6, g7, d0, d1, d2, d3, d4, d5, d6, d7 = _basis8(r, s, CUTOFF, SPACING, NB, FIRST,
                                                                                 TAPER)
        mj = _msg(m_ptr, e, j, p % C, mask[:, None] & pm[None, :], C, EDGE)
        w = 0.5 * _frow(W_ptr, 0, p, pm, NB, g0, g1, g2, g3, g4, g5, g6, g7) * mj
        acc += tl.dot(tl.trans(_harm16(col, x, y, z)), w, input_precision=PREC)
    off, ok = _block2(tl.arange(0, 16), p, C, LMAX)
    tl.store(out_ptr + n * (LMAX + 1) * (LMAX + 1) * C + off, acc, mask=ok)
