"""Inference operators with bounded per-edge memory.

Moments: the local density moments b_l[i] = sum_j R_l(Z_i, Z_j, r_ij) Y_l(u_ij). The
forward pass keeps no per-edge tensor; the backward pass recomputes each chunk of
edges (geometry and radial functions) and returns dE/dd_ij.

Coupling: E_c = 1/2 sum_ij [sum_k w_k(r) s_ik s_jk + sum_c {a_c(r) p_ic.p_jc +
b_c(r) (p_ic.n)(p_jc.n)}]. One pass over the edges accumulates the energy, dE/ds,
dE/dp and the explicit dE/dd; backward only rescales them.

Messages: the second layer's sums A2_l[i] = sum_j Y_l(u_ij) R2_l(r_ij) m_ij (two-layer
models) with m_ij = m_j, or m_ij = sum_k Q[j, k] Y_k(u_ij) for a per-atom message tensor Q
[N, K, c2] (orientation-aware messages, LREC.message_tensor); like Moments, no per-edge tensor is
kept and backward recomputes each chunk, returning dE/dd_ij and dE/dm (or dE/dQ).

Both support first derivatives (forces, stress, energy-only parameter gradients).
Force training needs mixed second derivatives and uses the autograd path of
cello.model, so these operators raise if asked to build a differentiable gradient.
"""

import torch
from torch.nn.functional import silu

from .basis import harmonics, radial
from .model import bound
from .core import core_switch, zbl

CHUNK = 1 << 16
COMPILE = "auto"  # torch.compile the dense per-atom part (invariants, readout); edge ops stay eager. "auto": for
# readouts >= COMPILE_MIN_HIDDEN wide (RTX 4090 D, OA-lean-B2 (1,024): 97k Si 0.162 -> 0.224 M atom-steps/s; S models
# (256-512) are not faster compiled)
COMPILE_MIN_HIDDEN = 1024
COMPILE_MODE = None  # torch.compile mode, e.g. "max-autotune-no-cudagraphs" (GEMM epilogue fusion)
INVARIANT_KERNELS = True  # Triton backend: Gram and cross invariants in cello.invkernels
LAYER_KERNELS = True  # ... and the whole gate + invariants of each layer in one kernel (cello.invkernels)
INVARIANT_MAX_C = 32  # widest l >= 1 order (and message width) for those kernels: Gram tiles stay in registers
FUSED_MLP = True  # Triton backend, not compiled: readout / mixing layers as fused product + bias + SiLU (cello.mlpkernels)
FUSED_MLP_MIN_ATOMS = 32768  # ... from this many atoms (RTX 4090 D, S models: 97k +3 to +9 %, 10.6k -5 to -8 % - launch
# overhead and occupancy at small sizes)


def _compile_on(model):
    return COMPILE is True or (COMPILE == "auto" and model.cfg.hidden >= COMPILE_MIN_HIDDEN)


def _compiled(model, name):
    """model.<name>, compiled once per model when COMPILE says so (edge passes stay outside)."""
    if not _compile_on(model):
        return getattr(model, name)
    cache = model.__dict__.setdefault("_compiled", {})
    if name not in cache:
        cache[name] = torch.compile(getattr(model, name), dynamic=False, mode=COMPILE_MODE)
    return cache[name]


def _edge_terms(model, z, i, j, d):
    """Per-edge contributions [E, sum (2l+1) c_l] to the moments, as in LREC.moments."""
    cfg = model.cfg
    nb = cfg.radial_bases
    r = d.norm(dim=-1)
    y = harmonics(d / r[:, None])
    g = radial(model.radius(z, i, j, r), nb, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope) * 0.5
    if cfg.radial_mode == "grouped":
        ns = cfg.species
        out = []
        for l, f in enumerate(model.filters):
            w = f.weight.view(f.out_features, ns, nb)[:, z[j]]  # [c, E, B]
            radial_c = torch.einsum("ceb,eb->ec", w, g)
            out.append((y[:, l * l : (l + 1) ** 2, None] * radial_c[:, None, :]).flatten(1))
        return torch.cat(out, 1)
    scale, channel = model.pair_table()
    pair = z[i] * cfg.species + z[j]
    g = g * scale.flatten(0, 1)[pair]
    m = channel.flatten(0, 1)[pair]
    out, start = [], 0
    for l, f in enumerate(model.filters):
        k = f.out_features
        w = f(g) * m[:, start : start + k]
        start += k
        out.append((y[:, l * l : (l + 1) ** 2, None] * w[:, None, :]).flatten(1))
    return torch.cat(out, 1)


class Moments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, d, model, z, i, j, n):
        width = sum((2 * l + 1) * f.out_features for l, f in enumerate(model.filters))
        out = d.new_zeros(n, width)
        with torch.no_grad():
            for lo in range(0, len(d), CHUNK):
                s = slice(lo, lo + CHUNK)
                out.index_add_(0, i[s], _edge_terms(model, z, i[s], j[s], d[s]))
        ctx.save_for_backward(d)
        ctx.model, ctx.z, ctx.i, ctx.j = model, z, i, j
        return out

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("fused moments support first derivatives only")
        (d,) = ctx.saved_tensors
        model, z, i, j = ctx.model, ctx.z, ctx.i, ctx.j
        gd = torch.zeros_like(d)
        for lo in range(0, len(d), CHUNK):
            s = slice(lo, lo + CHUNK)
            with torch.enable_grad():
                dc = d[s].detach().requires_grad_()
                terms = _edge_terms(model, z, i[s], j[s], dc)
                (gd[s],) = torch.autograd.grad((terms * grad[i[s]]).sum(), dc)
        return gd, None, None, None, None, None


def _message_terms(model, z, i, j, d, m):
    """Per-edge contributions [E, sum_l (2l+1) c2] to the second-layer sums."""
    return torch.cat([a.flatten(1) for a in _message_parts(model, z, i, j, d, m)], 1)


def _message_parts(model, z, i, j, d, m):
    cfg = model.cfg
    c2 = cfg.channels2
    r = d.norm(dim=-1)
    y = harmonics(d / r[:, None])
    w = model.radial2(radial(model.radius(z, i, j, r), cfg.radial_bases, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope) * 0.5)
    mj = m[j] if m.dim() == 2 else (m[j] * y[:, : m.shape[1], None]).sum(1)
    w = w.view(-1, cfg.lmax2 + 1, c2) * mj[:, None, :]
    return [y[:, l * l : (l + 1) ** 2, None] * w[:, l, None, :] for l in range(cfg.lmax2 + 1)]


def split_sums(flat, model):
    """[N, sum_l (2l+1) c2] -> list of [N, 2l+1, c2]."""
    c2, out, start = model.cfg.channels2, [], 0
    for l in range(model.cfg.lmax2 + 1):
        out.append(flat[:, start : start + (2 * l + 1) * c2].view(len(flat), 2 * l + 1, c2))
        start += (2 * l + 1) * c2
    return out


class Messages(torch.autograd.Function):
    @staticmethod
    def forward(ctx, d, m, model, z, i, j, n):
        width = (model.cfg.lmax2 + 1) ** 2 * model.cfg.channels2
        out = d.new_zeros(n, width)
        with torch.no_grad():
            for lo in range(0, len(d), CHUNK):
                s = slice(lo, lo + CHUNK)
                out.index_add_(0, i[s], _message_terms(model, z, i[s], j[s], d[s], m))
        ctx.save_for_backward(d, m)
        ctx.model, ctx.z, ctx.i, ctx.j = model, z, i, j
        return out

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("fused messages support first derivatives only")
        d, m = ctx.saved_tensors
        model, z, i, j = ctx.model, ctx.z, ctx.i, ctx.j
        gd, gm = torch.zeros_like(d), torch.zeros_like(m)
        for lo in range(0, len(d), CHUNK):
            s = slice(lo, lo + CHUNK)
            with torch.enable_grad():
                dc = d[s].detach().requires_grad_()
                mc = m.detach().requires_grad_()
                terms = _message_terms(model, z, i[s], j[s], dc, mc)
                gd[s], g = torch.autograd.grad((terms * grad[i[s]]).sum(), (dc, mc))
            gm += g
        return gd, gm, None, None, None, None, None


class Coupling(torch.autograd.Function):
    """Per-atom coupling energies w_i e_i with gradients accumulated in the same edge pass;
    w are per-atom weights (the core switch, None = 1) and dE/dw_i = e_i."""

    @staticmethod
    def forward(ctx, d, s, p, model, z, i, j, w=None):
        cfg = model.cfg
        e = d.new_zeros(len(s))
        wt = torch.ones_like(e) if w is None else w.detach()
        gs, gp, gd = torch.zeros_like(s), torch.zeros_like(p) if p is not None else None, torch.zeros_like(d)
        for lo in range(0, len(d), CHUNK):
            c = slice(lo, lo + CHUNK)
            with torch.enable_grad():
                dc = d[c].detach().requires_grad_()
                sc = s.detach().requires_grad_()
                pc = p.detach().requires_grad_() if p is not None else None
                r = dc.norm(dim=1)
                ii, jj = i[c], j[c]
                g = radial(model.radius(z, ii, jj, r), cfg.radial_bases, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope)
                pair = (sc[ii] * sc[jj] * model.kernel(g)).sum(1)
                if pc is not None:
                    n = (dc / r[:, None])[:, None, :]
                    pi, pj = pc[ii], pc[jj]
                    vec = torch.cat([(pi * pj).sum(-1), (pi * n).sum(-1) * (pj * n).sum(-1)], 1)
                    pair = pair + (vec * model.kernel_v(g)).sum(1)
                pair = 0.5 * pair
                inputs = [dc, sc] + ([pc] if pc is not None else [])
                grads = torch.autograd.grad((wt[ii] * pair).sum(), inputs)
            e.index_add_(0, ii, pair.detach())
            gd[c] = grads[0]
            gs += grads[1]
            if pc is not None:
                gp += grads[2]
        ctx.save_for_backward(gd, gs, e, *( [gp] if gp is not None else []))
        ctx.vector, ctx.weighted = p is not None, w is not None
        return wt * e

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("fused coupling supports first derivatives only")
        # The energy is a sum, so the incoming per-atom gradient must be uniform per
        # frame (dE/de_i = 1); a general weighting would need the per-edge split.
        gd, gs, e, *rest = ctx.saved_tensors
        scale = grad.max()
        if not torch.allclose(grad, scale.expand_as(grad)):
            raise RuntimeError("fused coupling expects d(sum of energies)")
        gp = rest[0] * scale if ctx.vector else None
        gw = e * scale if ctx.weighted else None
        return gd * scale, gs * scale, gp, None, None, None, None, gw


def atomic_energies(model, z, i, j, d, backend="torch", rowptr=None):
    """Same value as model(z, i, j, d) through the fused operators (see _atomic_energies); on the Triton backend the
    readout layers use the fused kernels of cello.mlpkernels (FUSED_MLP, not with COMPILE) for this call."""
    if (backend == "triton" and FUSED_MLP and not _compile_on(model) and d.is_cuda
            and len(z) >= FUSED_MLP_MIN_ATOMS):
        from .mlpkernels import linear_silu

        model.__dict__["_mlp"] = linear_silu
        try:
            return _atomic_energies(model, z, i, j, d, backend, rowptr)
        finally:
            model.__dict__.pop("_mlp", None)
    return _atomic_energies(model, z, i, j, d, backend, rowptr)


def _atomic_energies(model, z, i, j, d, backend="torch", rowptr=None):
    """Same value as model(z, i, j, d) through the fused operators (no post_pool,
    no gated_local coupling). backend="triton" uses cello.kernels (pair/neighbor modes,
    edges sorted by i, full neighbor list; two layers rely on every edge having its
    reverse)."""
    cfg = model.cfg
    if backend != "torch" and (cfg.radial_kind != "gauss" or cfg.envelope != "taper"):
        raise NotImplementedError("the Triton kernels implement the default Gaussians with the quintic taper")
    if backend == "triton":
        from . import kernels

        moments, coupling, messages = kernels.Moments, kernels.Coupling, kernels.Messages
    else:
        moments, coupling, messages = Moments, Coupling, Messages
    if cfg.post_pool or cfg.direction == "gated_local" or cfg.tensor_messages:
        raise NotImplementedError("use the autograd path for post_pool, gated_local and tensor messages")
    link = {} if backend == "triton" else None  # shared per-evaluation state (offsets, radial scales, fused backward)
    if link is not None and rowptr is not None:  # CSR offsets from the caller (edges known to be sorted by i)
        link["rowptr"] = rowptr
    triton_core = None
    if backend == "triton" and kernels.CORE_KERNEL and not cfg.core_switch:
        triton_core = kernels.prelude(model, z, i, j, d, len(z), link)
    flat = moments.apply(d, model, z, i, j, len(z), None, link) if link is not None else \
        moments.apply(d, model, z, i, j, len(z))
    tensors, start = [], 0
    for l, f in enumerate(model.filters):
        k = f.out_features
        tensors.append(flat[:, start : start + (2 * l + 1) * k].view(len(z), 2 * l + 1, k))
        start += (2 * l + 1) * k
    sums = None
    if cfg.layers == 2:
        @torch.compiler.disable  # the edge pass runs eagerly (Triton or chunked PyTorch)
        def sums(m, t=None):
            """Message sums; t (sender tensors, orientation-aware messages): the Triton kernels take the
            flattened senders, the chunked PyTorch path the per-atom message tensor."""
            if t is not None and backend != "triton":
                m = model.message_tensor(m, t)
            if backend == "triton":
                args = (d, m, model, z, i, j, len(z), None, link, None if t is None else model.sender_values(t))
                return split_sums(messages.apply(*args), model)
            return split_sums(messages.apply(d, m, model, z, i, j, len(z)), model)
    fast = None
    narrow = max(f.out_features for f in model.filters[1:]) <= INVARIANT_MAX_C and (
        cfg.layers == 1 or cfg.channels2 <= INVARIANT_MAX_C)
    if backend == "triton" and INVARIANT_KERNELS and narrow:
        from . import invkernels as fast
    elif backend == "triton" and INVARIANT_KERNELS:
        from .invkernels import Wide as fast
    plain = not (cfg.oriented or cfg.gram_rank or cfg.bispectrum2)  # the fused layer kernels' scope
    if fast is not None and LAYER_KERNELS and narrow and plain:
        env = fast.layer1(model, z, flat)
        if cfg.layers == 2:
            a = messages.apply(d, model.messages(env["h"]), model, z, i, j, len(z), None, link)
            env["sums"] = a
            env["h"] = fast.layer2(model, env["h"], env["b"], a)
    else:
        env = _compiled(model, "layer1")(z, tensors, fast)
        if cfg.layers == 2:
            a = sums(model.messages(env["h"]), _compiled(model, "senders")(env) if cfg.oriented else None)
            env["sums"] = a
            extra = _compiled(model, "bispectrum_second")(a)[1] * model.bscale2 if cfg.bispectrum2 else None
            env["h"] = _compiled(model, "layer2")(env["h"], env.get("g", env["b"]), a, fast, extra)
    energy = _compiled(model, "readout")(env["h"])
    scale = model.escale(z) if cfg.element_scale else None
    if scale is not None:
        energy = energy * scale
    core = switch = None
    if cfg.core and triton_core is not None:
        core = triton_core
    elif cfg.core:
        pair = zbl(d.norm(dim=1), model.numbers[z[i]], model.numbers[z[j]], cfg.cutoff, cfg.zbl_factor)
        core = d.new_zeros(len(z)).index_add_(0, i, 0.5 * pair)
        if cfg.core_switch:
            switch = core_switch(core, cfg.core_switch)
            energy = energy * switch
    if cfg.coupled:
        s = bound(model.gate(env["h"]), 0.25)
        p = None
        if cfg.vectors:
            x = model.source(env)
            p = torch.einsum("nki,vk->nvi", x, model.mix.weight)
            p = p * (0.5 + bound(model.gate_v(env["h"]), 0.25))[..., None]
        weights = switch if scale is None else (scale if switch is None else scale * switch)
        energy = energy + coupling.apply(d, s, p, model, z, i, j, weights)
    if core is not None:
        energy = energy + core
    if cfg.e0_train:
        energy = energy + model.de0(z)
    return energy
