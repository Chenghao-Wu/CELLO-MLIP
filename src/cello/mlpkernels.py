"""Fused readout layers for inference (2026-12-17): y = silu(x W^T + b) (+ skip) as one Triton matrix product with
the bias, SiLU and residual add in its epilogue (pre-activation z kept for the gradient), and the input gradient
(g * silu'(z)) W as one product with the SiLU derivative applied while the gradient tiles are loaded - no separate
elementwise kernels. First derivatives only (forces, stress); training keeps the autograd path of cello.model.
Dense-product precision follows torch.backends.cuda.matmul.allow_tf32 (TF32 or three-pass TF32 ~ FP32)."""

import torch
import triton
import triton.language as tl

CONFIGS = [triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
           for bm, bn, bk, w, s in ((64, 64, 32, 4, 3), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3), (128, 128, 32, 8, 3),
                                    (64, 64, 64, 4, 2), (128, 64, 64, 8, 2), (128, 128, 32, 4, 4), (128, 256, 32, 8, 3),
                                    (256, 128, 32, 8, 3), (128, 256, 16, 8, 4), (256, 64, 32, 8, 3), (64, 256, 32, 8, 3),
                                    (128, 128, 64, 8, 3))]


@triton.autotune(configs=CONFIGS, key=["N", "K", "SKIP", "PREC"])
@triton.jit
def _fwd(x_ptr, w_ptr, b_ptr, s_ptr, z_ptr, y_ptr, M, N: tl.constexpr, K: tl.constexpr, SKIP: tl.constexpr,
         PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """z = x W^T + b, y = silu(z) (+ s) for x [M, K], W [N, K]."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn[None, :] * K + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc += tl.dot(a, w, input_precision=PREC)
    z = acc + tl.load(b_ptr + rn, mask=rn < N, other=0.0)[None, :]
    y = z / (1 + tl.exp(-z))
    off = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if SKIP:
        y += tl.load(s_ptr + off, mask=mask, other=0.0)
    tl.store(z_ptr + off, z, mask=mask)
    tl.store(y_ptr + off, y, mask=mask)


@triton.autotune(configs=CONFIGS, key=["N", "K", "PREC"])
@triton.jit
def _bwd(g_ptr, z_ptr, w_ptr, gx_ptr, M, N: tl.constexpr, K: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr,
         BN: tl.constexpr, BK: tl.constexpr):
    """gx = (g * silu'(z)) W for g, z [M, N], W [N, K]; tiles: rows BM, output columns BN (over K), reduction BK
    (over N)."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rk = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for n0 in range(0, N, BK):
        rn = n0 + tl.arange(0, BK)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        g = tl.load(g_ptr + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
        z = tl.load(z_ptr + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
        s = 1 / (1 + tl.exp(-z))
        gz = g * s * (1 + z * (1 - s))
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
        acc += tl.dot(gz, w, input_precision=PREC)
    tl.store(gx_ptr + rm[:, None] * K + rk[None, :], acc, mask=(rm[:, None] < M) & (rk[None, :] < K))


def _precision():
    return "tf32" if torch.backends.cuda.matmul.allow_tf32 else "tf32x3"


class LinearSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, skip):
        x32 = x.detach().float().contiguous()
        w32 = weight.detach().float().contiguous()
        M, K = x32.shape
        N = w32.shape[0]
        z = x32.new_empty(M, N)
        y = x32.new_empty(M, N)
        s32 = skip.detach().float().contiguous() if skip is not None else y
        b32 = bias.detach().float().contiguous()
        prec = _precision()
        if M:
            grid = lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))  # noqa: E731
            _fwd[grid](x32, w32, b32, s32, z, y, M, N=N, K=K, SKIP=skip is not None, PREC=prec)
        ctx.save_for_backward(z, w32)
        ctx.prec, ctx.dtype, ctx.skip = prec, x.dtype, skip is not None
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("the fused readout supports first derivatives only")
        z, w32 = ctx.saved_tensors
        g = grad.float().contiguous()
        M, N = g.shape
        K = w32.shape[1]
        gx = g.new_empty(M, K)
        if M:
            grid = lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(K, meta["BN"]))  # noqa: E731
            _bwd[grid](g, z, w32, gx, M, N=N, K=K, PREC=ctx.prec)
        return gx.to(ctx.dtype), None, None, (grad if ctx.skip else None)


def linear_silu(x, weight, bias, skip=None):
    """silu(x W^T + b) (+ skip) with the fused kernels (inference only)."""
    return LinearSiLU.apply(x, weight, bias, skip)
