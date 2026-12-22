"""The CELLO energy model (LREC: low-rank environment coupling).

Local G / GB / GBQ readouts of equivariant density moments (l <= 3), an optional second
message-passing layer and optional environment coupling. Every variant maps species z,
directed edges i -> j and edge vectors d_ij = r_j - r_i (+ periodic shift) to atomic
energies; forces and stress come from cello.physics.

build(cfg, seed) gives every module that has the same name and shape as in the plain-G
template the template's initial values, and draws all other modules from seeds derived
from (seed, name, shape), so that related configurations start from shared values.
"""

import hashlib
from dataclasses import asdict, dataclass, replace
from itertools import combinations_with_replacement

import torch
from torch import nn
from torch.nn.functional import silu

from .basis import SPACING, basis, cartesian, conventions, harmonics, radial
from .core import core_switch, zbl
from .elements import group_period_code

LOCALS = ("G", "GB", "GBQ")
DIRECTIONS = ("none", "projected_v", "Qv", "gated_local")
RADIAL = ("grouped", "pair", "neighbor")


@dataclass(frozen=True)
class ModelConfig:
    local: str = "G"
    channels: tuple = (24, 10, 6, 4)
    ranks: tuple = (4, 2, 1)  # projection ranks K1, K2, K3 for GB and GBQ
    species: int = 7
    embed: int = 16
    hidden: int = 96
    radial_bases: int = 8
    cutoff: float = 4.25
    spacing: float = SPACING
    scalars: int = 0  # environment scalars s_ik
    vectors: int = 0  # exchanged l=1 channels
    rank2: int = 0  # gated_local only: exchanged l=2 channels
    rank3: int = 0  # gated_local only: exchanged l=3 channels
    direction: str = "none"
    projection: str = "shared"  # Qv source: shared with the invariants or independent
    post_pool: bool = False
    # grouped: one radial filter per neighbor species (few-element models).
    # pair: shared radial filters, ordered (center, neighbor) element-pair modulation.
    # neighbor: same width, modulation from the neighbor element embedding only.
    radial_mode: str = "grouped"
    pair_embed: int = 16
    pair_hidden: int = 64
    core: bool = False  # fixed ZBL short-range term
    zbl_factor: float = 1.0  # ZBL switched off at zbl_factor * (r_cov,i + r_cov,j)
    core_switch: float = 0.0  # eV; > 0: learned energy times S(E_ZBL,i / core_switch)
    gate: float = 0.0  # kappa of the RMS gate on the bond sums of each layer; 0 = off
    # Trainable per-element corrections: de0 added to the fixed FP64 reference energies e0
    # (initial 0, i.e. the least-squares fit), and a per-element scale of the learned energy.
    e0_train: bool = False
    element_scale: bool = False
    # Radial functions "gauss" (default), "gaussw" (wide Gaussians) or "cheb" (Chebyshev); readout
    # hidden layers 2-4 (default 3); element vectors "embed" (learned table) or "group_period"
    # (a learned map of the two-hot group/period code).
    radial_kind: str = "gauss"
    # Cut-off envelope of the Gaussian radial functions: "taper" (default quintic taper) or "c3"
    # (C^3 polynomial over the whole range); see cello.basis.radial.
    envelope: str = "taper"
    depth: int = 3
    element_code: str = "embed"
    numbers: tuple = ()  # atomic number of each species slot; empty means slot = Z
    # Two-layer equivariant control: a second density built from neighbor messages.
    layers: int = 1
    channels2: int = 8
    lmax2: int = 3  # highest angular order of the second-layer messages (0 = radial only)
    # Saturation x / sqrt(1 + a x^2) of the readout inputs; 0 = off.
    squash: float = 0.04
    # Residual readout: h <- h + silu(W h + b) for the hidden-to-hidden layers
    # (lin2, the second layer's mixing, lin3), and the energy read from the last hidden state.
    residual: bool = False
    # Element cut-offs r_c(Z) indexed by atomic number; empty = one cut-off.
    # A pair uses max(r_c(Z_i), r_c(Z_j)) and radial functions are evaluated at
    # r * cutoff / r_c,ij, so `cutoff` is the reference range of the radial basis and
    # graph_cutoff the neighbour-list radius.
    element_cutoffs: tuple = ()
    # Orientation-aware messages: projections (k1, k2, k3) of the
    # neighbour's first-layer l = 1-3 tensors are contracted with Y_l(u_ij) into edge scalars
    # (v_j,a . u_ij, Q_j,b : T2(u_ij), ...), fixed unit RMS per channel, and added through U
    # (initial scale orient_init) to the scalar messages: m_ij = m_j + U o_ij. () = off.
    orient: tuple = ()
    orient_init: float = 0.01
    # Tensor messages: the sender tensors T_j,l of `orient` (at l = 1 joined by
    # orient_qv projections of the bispectrum's Q_a v_b vectors, GB/GBQ) also travel as tensors, into
    # second-layer tensors S_l = sum_j R(r_ij) [T_j,l (l -> l); Q_j u_ij (2 x 1 -> 1); the l = 2 part of
    # u_ij v_j^T (1 x 1 -> 2)]; the Gram blocks of S_l and their cross Gram with the receiver's own T_i,l
    # (fixed unit-RMS scales, own RMS gate) join the second-layer invariants.
    tensor_messages: bool = False
    orient_qv: int = 0
    # Low-rank Gram: first-layer l >= 1 tensors projected to min(gram_rank, c_l) channels
    # (fixed scales: the RMS of the order's unprojected channels, so the readout inputs keep the full
    # Gram's scale) before their Gram blocks and the second layer's cross Gram; 0 = all channels.
    gram_rank: int = 0
    # Second-layer bispectrum (order-3 invariants of the last layer): the gated second-
    # layer tensors (message sums, joined by the tensor-message sums) projected to ranks (k1, k2, k3) per l
    # and passed through the first layer's bispectrum classes; () = off.
    bispectrum2: tuple = ()

    def __post_init__(self):
        if self.local not in LOCALS or self.direction not in DIRECTIONS:
            raise ValueError(f"unknown local {self.local} or direction {self.direction}")
        if self.radial_mode not in RADIAL:
            raise ValueError(self.radial_mode)
        if self.numbers and len(self.numbers) != self.species:
            raise ValueError("numbers must list one atomic number per species slot")
        if self.projection not in ("shared", "independent"):
            raise ValueError(self.projection)
        gated = self.direction == "gated_local"
        if not gated and (self.rank2 or self.rank3):
            raise ValueError("rank-2/3 exchange exists only in gated_local")
        if (self.direction == "none") != (self.vectors == 0) and not gated:
            raise ValueError("vectors need a direction source and vice versa")
        if self.direction in ("projected_v", "Qv"):
            if not self.scalars:
                raise ValueError("direction branch is defined on top of scalar coupling")
            if self.local == "G" and (
                self.direction == "projected_v" or self.projection == "shared"
            ):
                raise ValueError("shared projections exist only for GB and GBQ")
        if self.projection == "independent" and self.direction != "Qv":
            raise ValueError("independent projection applies to the Qv source")
        if self.post_pool and not self.coupled:
            raise ValueError("post_pool needs a coupling")
        if self.layers not in (1, 2):
            raise ValueError("one or two layers")
        if not 0 <= self.lmax2 <= 3:
            raise ValueError("lmax2 must be 0-3")
        if self.radial_kind not in ("gauss", "gaussw", "cheb") or self.depth not in (2, 3, 4):
            raise ValueError("radial_kind gauss|gaussw|cheb and depth 2-4")
        if self.envelope not in ("taper", "c3") or (self.radial_kind == "cheb" and self.envelope != "taper"):
            raise ValueError("envelope taper|c3 (the Chebyshev basis has its own)")
        if self.element_code not in ("embed", "group_period"):
            raise ValueError(self.element_code)
        if self.residual and (self.post_pool or self.depth == 4):
            raise ValueError("the residual readout covers depth 2-3 without post_pool")
        if self.oriented and (self.layers != 2 or len(self.orient) > 3
                              or any(k > c for k, c in zip(self.orient, self.channels[1:]))):
            raise ValueError("orientation channels need two layers and k_l <= c_l for l = 1-3")
        if self.orient_qv and self.local == "G":
            raise ValueError("Q_a v_b senders need the GB / GBQ projections")
        if self.tensor_messages and not self.oriented:
            raise ValueError("tensor messages send the orientation tensors (orient / orient_qv)")
        if self.gram_rank < 0 or self.orient_qv < 0:
            raise ValueError("gram_rank and orient_qv are channel numbers")
        if self.bispectrum2 and (self.layers != 2 or len(self.bispectrum2) != 3
                                 or any(k and l > self.lmax2 for l, k in enumerate(self.bispectrum2, start=1))):
            raise ValueError("the second-layer bispectrum needs two layers, three ranks and l <= lmax2")

    @property
    def oriented(self):
        """Orientation-aware messages (sender tensors exist)."""
        return any(self.orient) or self.orient_qv > 0

    @property
    def sender_channels(self):
        """Channels of the sender tensors T_l, l = 1, 2, 3."""
        k = tuple(self.orient) + (0,) * (3 - len(self.orient))
        return (k[0] + self.orient_qv, k[1], k[2])

    @property
    def tensor_channels(self):
        """Channels of the tensor-message sums S_l, l = 1, 2, 3 (transport plus the coupled path)."""
        if not self.tensor_messages:
            return (0, 0, 0)
        k1, k2, k3 = self.sender_channels
        return (k1 + k2, k2 + k1, k3)

    @property
    def n_tensor(self):
        """Tensor-message invariants: Gram blocks of S_l and their cross Gram with the receiver's T_l."""
        return sum(n * (n + 1) // 2 + n * k for n, k in zip(self.tensor_channels, self.sender_channels))

    @property
    def gram_channels(self):
        """Channels of the l >= 1 tensors in the Gram blocks and the second layer's cross Gram."""
        return tuple(min(self.gram_rank, k) if self.gram_rank else k for k in self.channels[1:])

    @property
    def graph_cutoff(self):
        return max(self.element_cutoffs) if self.element_cutoffs else self.cutoff

    @property
    def coupled(self):
        return self.scalars > 0 or self.direction == "gated_local"

    @property
    def layout(self):
        return self.scalars, self.vectors, self.rank2, self.rank3

    @property
    def n_bispectrum(self):
        k1, k2, k3 = self.ranks
        return (
            k2 * k1 * (k1 + 1) // 2
            + k3 * k2 * k1
            + k2 * (k2 + 1) * (k2 + 2) // 6
            + k2 * k3 * (k3 + 1) // 2
        )

    @property
    def n_bispectrum2(self):
        if not self.bispectrum2:
            return 0
        k1, k2, k3 = self.bispectrum2
        return k2 * k1 * (k1 + 1) // 2 + k3 * k2 * k1 + k2 * (k2 + 1) * (k2 + 2) // 6 + k2 * k3 * (k3 + 1) // 2

    @property
    def n_quartic(self):
        return self.ranks[1] * self.ranks[0]

    @property
    def width(self):
        c = self.channels
        n = self.embed + c[0] + sum(k * (k + 1) // 2 for k in self.gram_channels)
        if self.local != "G":
            n += self.n_bispectrum
        if self.local == "GBQ":
            n += self.n_quartic
        return n

    @property
    def width2(self):
        """Second-layer invariants: l=0 channels, l>=1 Gram blocks, cross Gram with layer 1, and the
        tensor-message invariants."""
        c2, top = self.channels2, self.lmax2
        return (c2 + top * c2 * (c2 + 1) // 2 + c2 * sum(self.gram_channels[:top]) + self.n_tensor
                + self.n_bispectrum2)

    @property
    def n_pair(self):
        s, v, q, t = self.layout
        if self.direction == "gated_local":
            return s + 2 * v + q + t
        return s + 2 * v

    @property
    def n_source(self):
        k1, k2, _ = self.ranks
        return {"projected_v": k1, "Qv": k1 * k2}.get(self.direction, 0)


def bound(x, a):
    return x * torch.rsqrt(1 + a * x * x)


def invariants(v, Q, T, index):
    """Projected bispectrum classes 112, 123, 222, 233 and Qv.

    v [N,K1,3], Q [N,K2,3,3], T [N,K3,3,3,3]. Order: 112 as (a; b<=c) with
    v_c.Q_a v_b; 123 as (t; a; b) with T_ijk Q_a,jk v_b,i; 222 as a<=b<=c with
    tr(Q_a Q_b Q_c); 233 as (a; t<=s) with T_ijk S_ijl Q_a,kl. Returns u_ab = Q_a v_b.
    """
    p1, q1, a3, b3, c3, p3, q3 = index
    k1, k2, k3 = v.shape[1], Q.shape[1], T.shape[1]
    # Broadcast products summed over the Cartesian axes, and index_select on flattened pair
    # axes: per-atom tensors are tiny, so batched matmuls and advanced-index backward are slow.
    u = (Q[:, :, None] * v[:, None, :, None, :]).sum(-1)  # [N, K2, K1, 3] = Q_a v_b
    b112 = (u[:, :, :, None] * v[:, None, None]).sum(-1).flatten(2).index_select(2, p1 * k1 + q1).flatten(1)
    tq = (T[:, :, None] * Q[:, None, :, None]).sum((-1, -2))  # [N, K3, K2, 3]
    b123 = (tq[:, :, :, None] * v[:, None, None]).sum(-1).flatten(1)
    qq = (Q[:, :, None, :, :, None] * Q[:, None, :, None, :, :]).sum(-2)  # [N, K2, K2, 3, 3]
    b222 = (qq[:, :, :, None] * Q.transpose(-1, -2)[:, None, None]).sum((-1, -2))
    b222 = b222.flatten(1).index_select(1, (a3 * k2 + b3) * k2 + c3)
    tt = (T[:, :, None, :, :, :, None] * T[:, None, :, :, :, None, :]).sum((3, 4))  # [N, K3, K3, 3, 3]
    tt = tt.flatten(1, 2).index_select(1, p3 * k3 + q3)
    b233 = (tt[:, :, None] * Q[:, None]).sum((-1, -2)).transpose(1, 2).flatten(1)
    return torch.cat([b112, b123, b222, b233], 1), u


def gram(b, p, q):
    """Gram entries sum_m b[:, m, p] b[:, m, q] of [N, 2l+1, c] for index pairs (p, q)."""
    return (b.index_select(2, p) * b.index_select(2, q)).sum(1)


H2 = 3**0.5 / 2


def bond_quadrupole(u, v):
    """l = 2 components of u v^T (the symmetric traceless part, in the harmonic basis: B_m(u, v) with
    B_m(u, u) = y_2m(u) for unit u). u [E, 3], v [E, 3, k] -> [E, 5, k]."""
    ux, uy, uz = (u[:, a, None] for a in range(3))
    vx, vy, vz = v.unbind(1)
    return torch.stack([H2 * (ux * vy + uy * vx), H2 * (uy * vz + uz * vy), 0.5 * (2 * uz * vz - ux * vx - uy * vy),
                        H2 * (ux * vz + uz * vx), H2 * (ux * vx - uy * vy)], 1)


def quadrupole_bond(q, u):
    """Q u for the symmetric traceless Q = sum_m q_m M_m of harmonic components q (M_m the matrix of
    B_m, = sqrt(3/2) E_2[m]). q [E, 5, k], u [E, 3] -> [E, 3, k]."""
    ux, uy, uz = (u[:, a, None] for a in range(3))
    q0, q1, q2, q3, q4 = q.unbind(1)
    return torch.stack([H2 * (q0 * uy + q3 * uz + q4 * ux) - 0.5 * q2 * ux,
                        H2 * (q0 * ux + q1 * uz - q4 * uy) - 0.5 * q2 * uy,
                        H2 * (q1 * uy + q3 * ux) + q2 * uz], 1)


def _rms(batches):
    """RMS over atoms, channels and components of per-batch lists of [N, 2l+1, c] tensors."""
    total = sum(sum(t.square().sum() for t in ts) for ts in batches)
    count = sum(sum(t.numel() for t in ts) for ts in batches)
    return (total / count).sqrt().clamp_min(1e-12)


class GroupPeriodEmbedding(nn.Module):
    """Element vectors W [column one-hot (32) + period one-hot (7)] for each species slot."""

    def __init__(self, numbers, dim):
        super().__init__()
        self.register_buffer("code", group_period_code(numbers), persistent=False)
        self.proj = nn.Linear(self.code.shape[1], dim, bias=False)

    @property
    def weight(self):
        return self.proj(self.code)

    def forward(self, z):
        return self.proj(self.code[z])


class ElementTable(nn.Module):
    """One trainable number per species slot, initialised to a constant."""

    def __init__(self, species, value):
        super().__init__()
        self.value = float(value)
        self.weight = nn.Parameter(torch.full((species,), self.value))

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.fill_(self.value)

    def forward(self, z):
        return self.weight[z]


def quartic(u):
    """Selective quartic invariants |Q_a v_b|^2, order (a; b)."""
    return u.square().sum(-1).flatten(1)


class LREC(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c, nb, h = cfg.channels, cfg.radial_bases, cfg.hidden
        grouped = cfg.radial_mode == "grouped"
        # Prototype order: filters, embedding, MLP, readout, gate, kernel, inject.
        self.filters = nn.ModuleList(
            nn.Linear(cfg.species * nb if grouped else nb, k, bias=False) for k in c
        )
        for layer in self.filters:
            nn.init.normal_(layer.weight, std=0.44)
        numbers = cfg.numbers or range(cfg.species)
        if not grouped:
            self.pair_embed = (GroupPeriodEmbedding(numbers, cfg.pair_embed) if cfg.element_code == "group_period"
                               else nn.Embedding(cfg.species, cfg.pair_embed))
            width = cfg.pair_embed * (2 if cfg.radial_mode == "pair" else 1)
            self.pair_mlp = nn.Sequential(
                nn.Linear(width, cfg.pair_hidden), nn.SiLU(),
                nn.Linear(cfg.pair_hidden, nb + sum(c)),
            )
            self.register_buffer("e0", torch.zeros(cfg.species, dtype=torch.float64))
            self.pairs = None  # frozen pair table for deployment
        if cfg.core or cfg.element_cutoffs:
            self.register_buffer("numbers", torch.tensor(numbers), persistent=False)
        if cfg.gate:  # fixed RMS of each layer's bond sums (calibrate)
            self.register_buffer("sigma1", torch.ones(()))
            if cfg.layers == 2:
                self.register_buffer("sigma2", torch.ones(()))
        if cfg.e0_train:
            self.de0 = ElementTable(cfg.species, 0.0)
        if cfg.element_scale:
            self.escale = ElementTable(cfg.species, 1.0)
        if cfg.core_switch and not cfg.core:
            raise ValueError("the core switch needs the ZBL core")
        if cfg.element_cutoffs:
            if grouped or len(cfg.element_cutoffs) <= max(self.numbers):
                raise ValueError("element cut-offs need a full-element radial mode")
            self.register_buffer("rcut", torch.tensor(cfg.element_cutoffs), persistent=False)
        self.embed = (GroupPeriodEmbedding(numbers, cfg.embed) if cfg.element_code == "group_period"
                      else nn.Embedding(cfg.species, cfg.embed))
        for l, k in enumerate(cfg.gram_channels, start=1):
            self.register_buffer("gram" + str(l), torch.triu_indices(k, k))
        self.lin1 = nn.Linear(cfg.width, h)
        if cfg.depth >= 3:
            self.lin2 = nn.Linear(h, h)
        self.lin3 = nn.Linear(h, h)
        self.read = nn.Linear(h, 1)
        if cfg.depth == 4:
            self.lin4 = nn.Linear(h, h)
        if cfg.direction == "gated_local":
            s, v, q, t = cfg.layout
            if v > c[1] or q > c[2] or t > c[3]:
                raise ValueError("exchange channels exceed local channels")
            self.gate = nn.Linear(h, s + v + q + t)
            self.kernel = nn.Linear(nb, cfg.n_pair, bias=False)
        elif cfg.scalars:
            self.gate = nn.Linear(h, cfg.scalars)
            self.kernel = nn.Linear(nb, cfg.scalars, bias=False)
        if cfg.post_pool:
            self.inject = nn.Linear(cfg.n_pair, h, bias=False)
        # LREC additions, always initialized from derived seeds by build().
        k1, k2, k3 = cfg.ranks
        if cfg.local != "G":
            self.project = nn.ModuleList(
                nn.Linear(c[l], k, bias=False) for l, k in ((1, k1), (2, k2), (3, k3))
            )
            self.register_buffer("pscale", torch.ones(k1 + k2 + k3))
            self.register_buffer("bscale", torch.ones(cfg.n_bispectrum))
            p1, q1 = torch.triu_indices(k1, k1)
            p3, q3 = torch.triu_indices(k3, k3)
            a3, b3, c3 = torch.tensor(
                list(combinations_with_replacement(range(k2), 3))
            ).T.reshape(3, -1)
            for name, x in zip(
                ["p1", "q1", "a3", "b3", "c3", "p3", "q3"], [p1, q1, a3, b3, c3, p3, q3]
            ):
                self.register_buffer("index_" + name, x, persistent=False)
        if cfg.local == "GBQ":
            self.register_buffer("qscale", torch.ones(cfg.n_quartic))
        if cfg.layers == 2:
            c2 = cfg.channels2
            self.message = nn.Linear(h, c2)
            self.radial2 = nn.Linear(nb, (cfg.lmax2 + 1) * c2, bias=False)
            nn.init.normal_(self.radial2.weight, std=0.44)
            self.mix2 = nn.Linear(h + cfg.width2, h)
            for l in range(1, cfg.lmax2 + 1):
                self.register_buffer("gram2_" + str(l), torch.triu_indices(c2, c2), persistent=False)
        if cfg.n_source:
            if cfg.projection == "independent":
                self.dproject = nn.ModuleList(
                    nn.Linear(c[l], k, bias=False) for l, k in ((1, k1), (2, k2))
                )
                self.register_buffer("dpscale", torch.ones(k1 + k2))
            self.gate_v = nn.Linear(h, cfg.vectors)
            self.mix = nn.Linear(cfg.n_source, cfg.vectors, bias=False)
            self.kernel_v = nn.Linear(nb, 2 * cfg.vectors, bias=False)
            self.register_buffer("dscale", torch.ones(cfg.n_source))
        if cfg.oriented:  # created last, so all other modules keep their initial values
            self.olevels = [l for l, k in enumerate(cfg.orient, start=1) if k]
            self.oproject = nn.ModuleList(nn.Linear(c[l], cfg.orient[l - 1], bias=False) for l in self.olevels)
            self.omix = nn.Linear(sum(cfg.sender_channels), cfg.channels2, bias=False)
            with torch.no_grad():
                self.omix.weight.mul_(cfg.orient_init)
            self.register_buffer("oscale", torch.ones(sum(cfg.sender_channels)))
            if cfg.orient_qv:
                self.qvproject = nn.Linear(k1 * k2, cfg.orient_qv, bias=False)
        if cfg.tensor_messages:
            n = cfg.tensor_channels
            self.tradial = nn.Linear(nb, sum(n), bias=False)
            nn.init.normal_(self.tradial.weight, std=0.44)
            self.register_buffer("tscale", torch.ones(sum(n)))
            self.register_buffer("tinvscale", torch.ones(cfg.n_tensor))
            if cfg.gate:
                self.register_buffer("sigma3", torch.ones(()))
            for l, k in enumerate(n, start=1):
                self.register_buffer(f"tgram{l}", torch.triu_indices(k, k), persistent=False)
        if cfg.gram_rank:
            self.gproject = nn.ModuleList(nn.Linear(k, g, bias=False) for k, g in zip(c[1:], cfg.gram_channels) if g)
            self.register_buffer("gscale", torch.ones(sum(cfg.gram_channels)))
        if cfg.bispectrum2:
            n_in = [cfg.channels2 + t for t in cfg.tensor_channels]
            self.project2 = nn.ModuleList(nn.Linear(n, k, bias=False) for n, k in zip(n_in, cfg.bispectrum2))
            self.register_buffer("pscale2", torch.ones(sum(cfg.bispectrum2)))
            self.register_buffer("bscale2", torch.ones(cfg.n_bispectrum2))
            q1, q2, q3 = cfg.bispectrum2
            p1, r1 = torch.triu_indices(q1, q1)
            p3, r3 = torch.triu_indices(q3, q3)
            a3, b3, c3 = (torch.tensor(list(combinations_with_replacement(range(q2), 3))).T.reshape(3, -1)
                          if q2 else torch.zeros(3, 0, dtype=torch.long))
            for name, x in zip(["p1", "q1", "a3", "b3", "c3", "p3", "q3"], [p1, r1, a3, b3, c3, p3, r3]):
                self.register_buffer("index2_" + name, x, persistent=False)

    # Local environment -------------------------------------------------------

    def radius(self, z, i, j, r):
        """Argument of the radial functions: r, or r * cutoff / r_c,ij per element pair."""
        if not self.cfg.element_cutoffs:
            return r
        zi, zj = self.numbers[z[i]], self.numbers[z[j]]
        return r * (self.cfg.cutoff / torch.maximum(self.rcut[zi], self.rcut[zj]).to(r.dtype))

    def _index(self):
        return [
            getattr(self, "index_" + k) for k in ["p1", "q1", "a3", "b3", "c3", "p3", "q3"]
        ]

    @staticmethod
    def _project(layers, b, scale):
        """Channel projections per angular order, scaled, as Cartesian tensors."""
        out, start = [], 0
        for l, (layer, bl) in enumerate(zip(layers, b), start=1):
            y = layer(bl).transpose(1, 2)  # [N, K_l, 2l+1]
            k = y.size(1)
            y = y * scale[start : start + k, None]
            start += k
            out.append(cartesian(y, l))
        return out

    def pair_table(self):
        """Radial-basis scales [S,S,B] and channel scales [S,S,sum c] per (center, neighbor)."""
        if self.pairs is not None:
            return self.pairs
        e = self.pair_embed.weight
        n = len(e)
        if self.cfg.radial_mode == "pair":
            x = torch.cat([e[:, None].expand(n, n, -1), e[None].expand(n, n, -1)], -1)
        else:
            x = e[None].expand(n, n, -1)
        t = self.pair_mlp(x)
        nb = self.cfg.radial_bases
        return 1 + 0.5 * torch.tanh(t[..., :nb]), 1 + t[..., nb:]

    def freeze_pairs(self):
        """Precompute the pair table for inference. Do not train with a frozen table."""
        with torch.no_grad():
            self.pairs = None
            self.pairs = tuple(t.detach() for t in self.pair_table())

    def moments(self, z, i, j, d):
        """Filtered density moments b_l [N, 2l+1, c_l] for l = 0..3."""
        cfg = self.cfg
        nb = cfg.radial_bases
        if cfg.radial_mode == "grouped":
            ns = cfg.species
            x = d.new_zeros(len(z) * ns, 16, nb).index_add_(
                0, i * ns + z[j], basis(d, nb, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope)
            )
            a = x.view(len(z), ns, 16, nb).transpose(1, 2).reshape(len(z), 16, ns * nb)
            return [f(a[:, l * l : (l + 1) ** 2]) for l, f in enumerate(self.filters)]
        r = d.norm(dim=-1)
        y = harmonics(d / r[:, None])
        scale, channel = self.pair_table()
        pair = z[i] * cfg.species + z[j]
        g = radial(self.radius(z, i, j, r), nb, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope) * scale.flatten(0, 1)[pair] * 0.5
        m = channel.flatten(0, 1)[pair]
        out, start = [], 0
        for l, f in enumerate(self.filters):
            k = f.out_features
            w = f(g) * m[:, start : start + k]
            start += k
            edge = y[:, l * l : (l + 1) ** 2, None] * w[:, None, :]
            out.append(d.new_zeros(len(z), 2 * l + 1, k).index_add_(0, i, edge))
        return out

    def environment(self, z, i, j, d, moments=None, sums=None, fast=None):
        """Unified local interface. Returns a dict with h, the readout inputs, the
        filtered tensors b_l [N, 2l+1, c_l] and, for GB/GBQ, v, Q, T, Qv, invariants.
        Precomputed moments (cello.fused) replace the edge pass; sums(messages) replaces
        the second layer's edge pass (two layers); fast (cello.invkernels, inference only)
        replaces the Gram and cross invariants by fused kernels."""
        cfg = self.cfg
        b = self.moments(z, i, j, d) if moments is None else moments
        out = self.layer1(z, b, fast)
        if cfg.layers == 2:
            m = self.messages(out["h"])
            t = self.senders(out) if cfg.oriented else None
            a = self.message_sums(m, z, i, j, d, t) if sums is None else sums(m)
            out["sums"] = a
            extra = None
            if cfg.tensor_messages:
                s = self.tensor_sums(t, z, i, j, d)
                if cfg.gate:
                    gated = iter(self.rms_gate([x for x in s if x is not None], self.sigma3))
                    s = [None if x is None else next(gated) for x in s]
                out["tsums"] = s
                out["tinv"] = self.tensor_invariants(s, t)
                extra = out["tinv"] * self.tinvscale
            if cfg.bispectrum2:
                out["b2in"], out["bispectrum2"] = self.bispectrum_second(a, out.get("tsums"))
                b2 = out["bispectrum2"] * self.bscale2
                extra = b2 if extra is None else torch.cat([extra, b2], 1)
            out["h"] = self.layer2(out["h"], out.get("g", out["b"]), a, fast, extra)
        return out

    def layer1(self, z, b, fast=None):
        """First-layer invariants and readout trunk from the moments b_l (environment without the
        edge passes; a separate method so that inference can compile it, cello.fused)."""
        cfg = self.cfg
        gram_ = fast.gram if fast is not None else gram
        aux = [self.embed(z)]
        tensors = []
        if cfg.gate:
            b = self.rms_gate(b, self.sigma1)
        for l, bl in enumerate(b):
            if l == 0:
                aux.append(bl[:, 0])
            else:
                tensors.append(bl)
        grams = self.gram_tensors(tensors) if cfg.gram_rank else tensors
        for l, gl in enumerate(grams, start=1):
            aux.append(gram_(gl, *getattr(self, "gram" + str(l))))
        out = {"b": tensors}
        if cfg.gram_rank:
            out["g"] = grams
        if cfg.local != "G":
            v, Q, T = self._project(self.project, tensors, self.pscale)
            bisp, u = invariants(v, Q, T, self._index())
            out.update(v=v, Q=Q, T=T, Qv=u, bispectrum=bisp)
            aux.append(bisp * self.bscale)
            if cfg.local == "GBQ":
                out["quartic"] = quartic(u)
                aux.append(out["quartic"] * self.qscale)
        inputs = torch.cat(aux, 1)
        out["inputs"] = inputs
        if cfg.squash:
            inputs = bound(inputs, cfg.squash)
        out["h"] = self.act(self.lin1, inputs)
        if cfg.depth >= 3:
            out["h"] = self.hidden(self.lin2, out["h"])
        return out

    def gram_tensors(self, tensors):
        """First-layer tensors projected to gram_rank channels, times their fixed scales."""
        out, start, layers = [], 0, iter(self.gproject)
        for bl, k in zip(tensors, self.cfg.gram_channels):
            if k:
                bl = next(layers)(bl) * self.gscale[start : start + k]
                start += k
            out.append(bl)
        return out

    def hidden(self, layer, h, skip=None):
        """silu(layer(h)), plus the skip (default h) with the residual readout."""
        return self.act(layer, h, (h if skip is None else skip) if self.cfg.residual else None)

    def act(self, layer, h, skip=None):
        """silu(layer(h)) (+ skip). The inference path (cello.fused, Triton backend) may install a fused kernel as
        self._mlp (cello.mlpkernels.linear_silu: bias, SiLU and skip in the product's epilogue)."""
        mlp = self.__dict__.get("_mlp")
        if mlp is not None and h.is_cuda:
            return mlp(h, layer.weight, layer.bias, skip)
        y = silu(layer(h))
        return y if skip is None else y + skip

    def layer2(self, h1, tensors, a, fast=None, extra=None):
        """Second layer from the message sums a (gated here), the first-layer tensors and optional
        extra invariants (tensor messages)."""
        if self.cfg.gate:
            a = self.rms_gate(a, self.sigma2)
        return self.second(h1, tensors, a, fast, extra)

    def rms_gate(self, tensors, sigma):
        """Bond sums times (1 + rho^2 / kappa^2)^(-1/2), rho^2 = <A^2> / sigma^2 over all
        channels and components of the atom (a rotation-invariant scale, so equivariance
        holds). sigma is the fixed calibration RMS, so the factor stays within 0.2 % of 1
        at training densities and bounds the sums far above them (ILMlip, Eq. 1, with the
        amplitude a0 absorbed in cello's own fixed feature scales)."""
        width = sum(t.shape[1] * t.shape[2] for t in tensors)
        ms = sum(t.square().sum((1, 2)) for t in tensors) / width
        f = torch.rsqrt(1 + ms / (sigma * sigma * self.cfg.gate**2))
        return [t * f[:, None, None] for t in tensors]

    def head(self, h):
        """Last hidden layer(s) of the readout (pre-activation)."""
        g = self.lin3(h)
        if self.cfg.depth == 4:
            g = self.lin4(silu(g))
        return g

    def readout(self, h):
        """Atomic learned energies [N] from the last hidden state (read of final; the inference paths compile it)."""
        return self.read(self.final(h)).flatten()

    def final(self, h):
        """Readout features passed to `read`: silu(head(h)), or h + silu(lin3 h) when residual."""
        if self.cfg.residual:
            return self.hidden(self.lin3, h)
        if self.cfg.depth == 3:
            return self.act(self.lin3, h)
        return silu(self.head(h))

    def messages(self, h1):
        """Per-atom invariant messages phi(h1) [N, c2] of the two-layer model."""
        return silu(self.message(h1))

    def message_sums(self, m, z, i, j, d, t=None):
        """A2_l[i] = sum_j Y_l(u_ij) R2_l(r_ij) m_ij for l <= lmax2, each [N, 2l+1, c2], with
        m_ij = m_j, or m_j + U o_ij from the first-layer tensors with orientation-aware messages."""
        cfg = self.cfg
        c2 = cfg.channels2
        r = d.norm(dim=-1)
        y = harmonics(d / r[:, None])
        w = self.radial2(radial(self.radius(z, i, j, r), cfg.radial_bases, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope) * 0.5)
        mj = m[j]
        if cfg.oriented:
            mj = mj + self.omix(self.orientation(t, j, y))
        w = w.view(-1, cfg.lmax2 + 1, c2) * mj[:, None, :]
        return [d.new_zeros(len(z), 2 * l + 1, c2).index_add_(0, i, y[:, l * l : (l + 1) ** 2, None] * w[:, l, None, :])
                for l in range(cfg.lmax2 + 1)]

    def senders(self, out):
        """Sender tensors T_l [N, 2l+1, k_l], l = 1..3 (None for k_l = 0): projections of the first-layer
        tensors, at l = 1 joined by the projected Q_a v_b vectors (orient_qv)."""
        t = [None, None, None]
        for l, layer in zip(self.olevels, self.oproject):
            t[l - 1] = layer(out["b"][l - 1])
        if self.cfg.orient_qv:
            q = self.qvproject(out["Qv"].flatten(1, 2).transpose(1, 2))
            t[0] = q if t[0] is None else torch.cat([t[0], q], 2)
        return t

    def orientation(self, t, j, y):
        """Edge scalars o_ij [E, sum k_l]: sum_m T_l[j, m, a] Y_lm(u_ij) of the sender tensors, i.e.
        v_j,a . u_ij for l = 1 and sqrt(3/2) Q_j,b : (u u - I/3) for l = 2 (cello.basis), times the
        fixed scales."""
        out = [(tl[j] * y[:, l * l : (l + 1) ** 2, None]).sum(1) for l, tl in enumerate(t, start=1) if tl is not None]
        return torch.cat(out, 1) * self.oscale

    def bispectrum_second(self, a, ts=None):
        """Second-layer bispectrum (before bscale2) of the gated message sums a, joined per l by the
        tensor-message sums ts, and the projection inputs."""
        ga = self.rms_gate(a, self.sigma2) if self.cfg.gate else a
        ts = ts or [None, None, None]
        b2in = [x if y is None else torch.cat([x, y], 2) for x, y in zip(ga[1:], ts)]
        v, Q, T = self._project(self.project2, b2in, self.pscale2)
        index = [getattr(self, "index2_" + k) for k in ["p1", "q1", "a3", "b3", "c3", "p3", "q3"]]
        return b2in, invariants(v, Q, T, index)[0]

    def message_tensor(self, m, t):
        """Per-atom message tensor Q [N, K, c2] with m_ij = sum_k Q[j, k] Y_k(u_ij), K = (l + 1)^2 for the
        highest sender order l: Q[:, 0] = m_j and Q[:, l^2 + m'] = sum_a U[:, a] oscale_a T_l[:, m', a]
        (the orientation-aware messages as one tensor per atom, for the inference kernels)."""
        out, start = [m[:, None, :]], 0
        top = max(l for l, x in enumerate(t, start=1) if x is not None)
        U = self.omix.weight
        for l, x in enumerate(t[:top], start=1):
            if x is None:
                out.append(m.new_zeros(len(m), 2 * l + 1, m.shape[1]))
                continue
            k = x.shape[2]
            sl = slice(start, start + k)
            out.append(torch.einsum("nma,ca->nmc", x * self.oscale[sl], U[:, sl]))
            start += k
        return torch.cat(out, 1)

    def sender_values(self, t):
        """Sender tensors flattened per atom [N, 3 k1 + 5 k2 + 7 k3] (per l, (2l+1, k_l) row-major; absent
        orders contribute nothing), the input of the Triton orientation kernels."""
        return torch.cat([x.flatten(1) for x in t if x is not None], 1).contiguous()

    def tensor_sums(self, t, z, i, j, d):
        """Second-layer tensors of the tensor messages S_l [N, 2l+1, n_l], l = 1..3 (None if empty),
        times the fixed scales: sum_j R(r_ij) [T_j,l; Q_j u_ij (l = 1); l = 2 part of u_ij v_j^T (l = 2)]."""
        cfg = self.cfg
        r = d.norm(dim=-1)
        u = d / r[:, None]
        g = radial(self.radius(z, i, j, r), cfg.radial_bases, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope)
        w = self.tradial(g * 0.5) * self.tscale
        t1, t2, t3 = (None if x is None else x[j] for x in t)
        parts = [[t1, None if t2 is None else quadrupole_bond(t2, u)],
                 [t2, None if t1 is None else bond_quadrupole(u, t1)], [t3]]
        out, start = [], 0
        for l, p in enumerate(parts, start=1):
            p = [x for x in p if x is not None]
            if not p:
                out.append(None)
                continue
            x = torch.cat(p, 2)
            k = x.shape[2]
            out.append(d.new_zeros(len(z), 2 * l + 1, k).index_add_(0, i, x * w[:, None, start : start + k]))
            start += k
        return out

    def tensor_invariants(self, s, t):
        """Gram blocks of the tensor-message sums S_l and their cross Gram with the receiver's own T_l."""
        inv = []
        for l, (sl, tl) in enumerate(zip(s, t), start=1):
            if sl is None:
                continue
            inv.append(gram(sl, *getattr(self, f"tgram{l}")))
            if tl is not None:
                inv.append((sl[:, :, :, None] * tl[:, :, None, :]).sum(1).flatten(1))
        return torch.cat(inv, 1)

    def second(self, h1, tensors, sums, fast=None, extra=None):
        """Second-layer invariants (scalars, Gram per l, cross Gram with the first-layer
        tensors) of the message sums A2_l and the extra invariants, mixed into the hidden state."""
        cfg = self.cfg
        inv = []
        for l, a in enumerate(sums):
            if l == 0:
                inv.append(a[:, 0])
                continue
            if fast is not None:
                inv.append(fast.gram(a))
                inv.append(fast.cross(a, tensors[l - 1]))
                continue
            inv.append(gram(a, *getattr(self, "gram2_" + str(l))))
            inv.append((a[:, :, :, None] * tensors[l - 1][:, :, None, :]).sum(1).flatten(1))
        if extra is not None:
            inv.append(extra)
        x2 = torch.cat(inv, 1)
        if cfg.squash:
            x2 = bound(x2, cfg.squash)
        return self.hidden(self.mix2, torch.cat([h1, x2], 1), h1)

    def source(self, env):
        """Direction source vectors [N, K, 3] before mixing, fixed scale applied."""
        cfg = self.cfg
        if cfg.direction == "projected_v":
            x = env["v"]
        elif cfg.projection == "shared":
            x = env["Qv"].flatten(1, 2)
        else:
            v, Q = self._project(self.dproject, env["b"][:2], self.dpscale)
            x = torch.einsum("nkij,nbj->nkbi", Q, v).flatten(1, 2)
        return x * self.dscale[:, None]

    # Environment coupling ----------------------------------------------------

    def couple(self, env, i, j, d, z=None):
        cfg = self.cfg
        h = env["h"]
        r = d.norm(dim=1)
        n = (d / r[:, None])[:, None, :]
        w = radial(self.radius(z, i, j, r), cfg.radial_bases, cfg.cutoff, cfg.spacing, kind=cfg.radial_kind, env=cfg.envelope)
        gate = bound(self.gate(h), 0.25)
        if cfg.direction == "gated_local":
            s, *rest = cfg.layout
            val = [gate[:, :s][i] * gate[:, :s][j]]
            off = s
            for l, k in enumerate(rest):
                if k:
                    a = env["b"][l].transpose(1, 2)[:, :k] * (
                        0.5 + gate[:, off : off + k, None]
                    )
                    off += k
                    ai, aj = a[i], a[j]
                    val.append((ai * aj).sum(-1))
                    if l == 0:
                        val.append((ai * n).sum(-1) * (aj * n).sum(-1))
            m = torch.cat(val, 1) * self.kernel(w)
        else:
            m = gate[i] * gate[j] * self.kernel(w)
            if cfg.vectors:
                x = self.source(env)
                p = torch.einsum("nki,vk->nvi", x, self.mix.weight)
                p = p * (0.5 + bound(self.gate_v(h), 0.25))[..., None]
                pi, pj = p[i], p[j]
                pair = torch.cat(
                    [(pi * pj).sum(-1), (pi * n).sum(-1) * (pj * n).sum(-1)], 1
                )
                m = torch.cat([m, pair * self.kernel_v(w)], 1)
        return m.new_zeros(len(h), m.size(1)).index_add_(0, i, m)

    def _apply(self, fn, recurse=True):
        # Per-element reference energies stay FP64, unrounded, under .float() or .to(dtype).
        e0 = self.e0 if hasattr(self, "e0") else None
        super()._apply(fn, recurse)
        if e0 is not None:
            self.e0 = e0.to(device=self.e0.device, dtype=torch.float64)
        return self

    def forward(self, z, i, j, d):
        """Atomic energies [N] without e0. E = sum_i (e0[z_i] + e_i), pair term once."""
        cfg = self.cfg
        env = self.environment(z, i, j, d)
        energy = 0
        if cfg.coupled:
            m = self.couple(env, i, j, d, z)
            energy = 0.5 * m.sum(1)
            if cfg.post_pool:
                g = self.head(env["h"]) + self.inject(m)
        if cfg.post_pool:
            energy = energy + self.read(silu(g)).flatten()
        else:
            energy = energy + self.read(self.final(env["h"])).flatten()
        if cfg.element_scale:
            energy = energy * self.escale(z)
        if cfg.core:
            pair = zbl(d.norm(dim=1), self.numbers[z[i]], self.numbers[z[j]], cfg.cutoff, cfg.zbl_factor)
            core = d.new_zeros(len(z)).index_add_(0, i, 0.5 * pair)
            if cfg.core_switch:  # the learned energy vanishes inside the core
                energy = energy * core_switch(core, cfg.core_switch)
            energy = energy + core
        if cfg.e0_train:
            energy = energy + self.de0(z)
        return energy

    # Fixed feature scales ------------------------------------------------------

    @torch.no_grad()
    def calibrate(self, batches):
        """Set fixed scales to unit RMS on a fixed training calibration sample.

        Projections share one scale per channel over magnetic components. Invariants
        and direction sources get one scale per feature. Never call per batch."""
        scales = self._calibrate(batches)
        cfg = self.cfg
        if cfg.layers == 2 and (cfg.orient_qv or cfg.tensor_messages or cfg.gram_rank or cfg.bispectrum2):
            scales.update(self._calibrate_messages(batches))
        return scales

    @torch.no_grad()
    def _calibrate_messages(self, batches):
        """Second-layer scales again after every first-layer scale (the Q_a v_b senders depend on
        pscale, the cross Gram on gscale): oscale, sigma2, then tscale, sigma3 and tinvscale."""
        cfg, out = self.cfg, {}

        def env(b):
            return self.environment(b["z"], b["i"], b["j"], b["d"])

        if cfg.oriented:
            self.oscale.fill_(1.0)
            x = []
            for b in batches:
                first = self.layer1(b["z"], self.moments(b["z"], b["i"], b["j"], b["d"]))
                x.append(self.orientation(self.senders(first), b["j"], harmonics(b["d"] / b["d"].norm(dim=-1, keepdim=True))))
            self.oscale.copy_(1 / torch.cat(x).square().mean(0).sqrt().clamp_min(1e-12))
            out["oscale"] = self.oscale.tolist()
        if cfg.gate:
            self.sigma2.fill_(float("inf"))
            self.sigma2.fill_(_rms([env(b)["sums"] for b in batches]).item())
            out["sigma2"] = self.sigma2.item()
        if cfg.tensor_messages:
            self.tscale.fill_(1.0)
            if cfg.gate:
                self.sigma3.fill_(float("inf"))
            ms = torch.cat([torch.cat([x.square().mean(1) for x in env(b)["tsums"] if x is not None], 1)
                            for b in batches]).mean(0)
            self.tscale.copy_(1 / ms.sqrt().clamp_min(1e-12))
            if cfg.gate:
                self.sigma3.fill_(_rms([[x for x in env(b)["tsums"] if x is not None] for b in batches]).item())
                out["sigma3"] = self.sigma3.item()
            self.tinvscale.fill_(1.0)
            x = torch.cat([env(b)["tinv"] for b in batches])
            self.tinvscale.copy_(1 / x.square().mean(0).sqrt().clamp_min(1e-12))
            out.update(tscale=self.tscale.tolist(), tinvscale=self.tinvscale.tolist())
        if cfg.bispectrum2:  # last: projections at unit RMS per channel, then each invariant at unit RMS
            self.pscale2.fill_(1.0)
            self.bscale2.fill_(1.0)
            raw = torch.cat([torch.cat([t.flatten(2).square().mean(2) for t in
                                        self._project(self.project2, env(b)["b2in"], self.pscale2)], 1) for b in batches])
            self.pscale2.copy_(1 / raw.mean(0).sqrt().clamp_min(1e-12))
            x = torch.cat([env(b)["bispectrum2"] for b in batches])
            self.bscale2.copy_(1 / x.square().mean(0).sqrt().clamp_min(1e-12))
            out.update(pscale2=self.pscale2.tolist(), bscale2=self.bscale2.tolist())
        return out

    @torch.no_grad()
    def _calibrate(self, batches):
        cfg = self.cfg
        gates = {}
        if cfg.gate:  # layer by layer, each measured before its own gate
            self.sigma1.fill_(float("inf"))
            raw = [self.moments(b["z"], b["i"], b["j"], b["d"]) for b in batches]
            self.sigma1.fill_(_rms(raw).item())
            gates["sigma1"] = self.sigma1.item()
        if cfg.oriented:  # unit RMS of each orientation scalar over edges, before sigma2
            self.oscale.fill_(1.0)
            x = []
            for b in batches:
                first = self.layer1(b["z"], self.moments(b["z"], b["i"], b["j"], b["d"]))
                x.append(self.orientation(self.senders(first), b["j"], harmonics(b["d"] / b["d"].norm(dim=-1, keepdim=True))))
            self.oscale.copy_(1 / torch.cat(x).square().mean(0).sqrt().clamp_min(1e-12))
            gates["oscale"] = self.oscale.tolist()
        if cfg.gate:
            if cfg.layers == 2:
                self.sigma2.fill_(float("inf"))
                sums = [self.environment(b["z"], b["i"], b["j"], b["d"])["sums"] for b in batches]
                self.sigma2.fill_(_rms(sums).item())
                gates["sigma2"] = self.sigma2.item()
        if cfg.local == "G" and not cfg.n_source and not cfg.gram_rank:
            return gates

        def rms(stack):
            return stack.square().mean(0).sqrt().clamp_min(1e-12)

        def channel_rms(tensors):
            return torch.cat([t.flatten(2).square().mean(2) for t in tensors], 1)

        for name in ["pscale", "bscale", "qscale", "dpscale", "dscale", "gscale"]:
            if hasattr(self, name):
                getattr(self, name).fill_(1.0)
        envs = [self.environment(b["z"], b["i"], b["j"], b["d"]) for b in batches]
        if cfg.local != "G":
            raw = torch.cat(
                [channel_rms(self._project(self.project, e["b"], self.pscale)) for e in envs]
            )
            self.pscale.copy_(1 / raw.mean(0).sqrt().clamp_min(1e-12))
        if cfg.gram_rank:  # each projected channel at the RMS of its order's unprojected channels
            proj = torch.cat([torch.cat([g.square().mean(1) for g, k in zip(self.gram_tensors(e["b"]), cfg.gram_channels)
                                         if k], 1) for e in envs]).mean(0)
            full = torch.cat([torch.cat([bl.square().mean((1, 2))[:, None].expand(-1, k) for bl, k in zip(e["b"], cfg.gram_channels)
                                         if k], 1) for e in envs]).mean(0)
            self.gscale.copy_((full / proj.clamp_min(1e-24)).sqrt())
        if hasattr(self, "dpscale"):
            raw = torch.cat(
                [channel_rms(self._project(self.dproject, e["b"][:2], self.dpscale)) for e in envs]
            )
            self.dpscale.copy_(1 / raw.mean(0).sqrt().clamp_min(1e-12))
        envs = [self.environment(b["z"], b["i"], b["j"], b["d"]) for b in batches]
        if cfg.local != "G":
            self.bscale.copy_(1 / rms(torch.cat([e["bispectrum"] for e in envs])))
        if cfg.local == "GBQ":
            self.qscale.copy_(1 / rms(torch.cat([e["quartic"] for e in envs])))
        if cfg.n_source:
            x = torch.cat([self.source(e) for e in envs])
            self.dscale.copy_(1 / x.square().mean((0, 2)).sqrt().clamp_min(1e-12))
        return {**gates, **{
            k: getattr(self, k).tolist()
            for k in ["pscale", "bscale", "qscale", "dpscale", "dscale", "gscale"]
            if hasattr(self, k)
        }}

    def metadata(self):
        return {
            "config": asdict(self.cfg),
            "width": self.cfg.width,
            "n_bispectrum": self.cfg.n_bispectrum if self.cfg.local != "G" else 0,
            "n_quartic": self.cfg.n_quartic if self.cfg.local == "GBQ" else 0,
            "parameters": sum(p.numel() for p in self.parameters()),
            "conventions": conventions(),
            "invariant_order": invariants.__doc__,
        }


def template_config(cfg):
    """Plain-G counterpart that defines shared initial values for each seed."""
    tm = cfg.tensor_messages and any(cfg.orient)
    if cfg.direction == "gated_local":
        return replace(cfg, local="G", post_pool=False, orient_qv=0, tensor_messages=tm)
    return replace(
        cfg, local="G", vectors=0, direction="none", projection="shared", post_pool=False,
        orient_qv=0, tensor_messages=tm,
    )


def derived_seed(seed, name, shapes):
    key = f"LREC|{seed}|{name}|{shapes}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") >> 1


def build(cfg, seed):
    """Construct a model with the matched initialization rule described above."""
    torch.manual_seed(seed)
    reference = LREC(template_config(cfg)).state_dict()
    torch.manual_seed(seed)
    model = LREC(cfg)
    for name, module in model.named_modules():
        own = dict(module.named_parameters(recurse=False))
        if not own:
            continue
        keys = {k: f"{name}.{k}" for k in own}
        with torch.no_grad():
            if all(
                keys[k] in reference and reference[keys[k]].shape == p.shape
                for k, p in own.items()
            ):
                for k, p in own.items():
                    p.copy_(reference[keys[k]])
                continue
            shapes = [tuple(p.shape) for p in own.values()]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(derived_seed(seed, name, shapes))
                module.reset_parameters()
                if name.startswith("filters."):
                    nn.init.normal_(module.weight, std=0.44)
                if name == "pair_mlp.2":
                    module.weight.mul_(0.1)
                    module.bias.zero_()
                if name == "tradial":
                    nn.init.normal_(module.weight, std=0.44)
                if name == "omix":
                    module.weight.mul_(cfg.orient_init)
    return model
