"""Fixed geometric basis shared by every CELLO model.

Conventions, also written into checkpoint metadata by ``conventions()``:

- Real harmonics y_lm(u), l <= 3, in a fixed order, with
  sum_m y_lm(u) y_lm(v) = P_l(u.v), y_00 = 1 and y_1 = (x, y, z).
- E_l is an orthonormal (Frobenius) basis of symmetric traceless rank-l tensors with
  sum_m y_lm(u) E_l[m] = sqrt(c_l) * traceless(u^(x)l), c_2 = 3/2, c_3 = 5/2. Mapping
  harmonic components through E_l is an isometry, so Gram blocks are identical in
  either basis and every Cartesian contraction is O(3) invariant.
- Gaussian radial basis with centres first + k * spacing, width set by the spacing,
  times a quintic smoothstep that falls from 1 at cutoff - taper to 0 at the cutoff.
  Options: wide Gaussians ("gaussw": centres evenly from 0 to the cutoff,
  width = their spacing) and a C^3 polynomial envelope over the whole range ("c3").
"""

import hashlib

import numpy as np
import torch

SPACING = 3.25 / 7  # (4.25 - 1.0) / (8 - 1)
FIRST = 0.85
TAPER = 1.25


def harmonics(n):
    """Real orthonormal-component basis, sum over m of y_lm(u)y_lm(v) = P_l(u.v)."""
    x, y, z = n.unbind(-1)
    return torch.stack(
        [
            torch.ones_like(x),
            x,
            y,
            z,
            3**0.5 * x * y,
            3**0.5 * y * z,
            0.5 * (3 * z * z - 1),
            3**0.5 * x * z,
            3**0.5 * 0.5 * (x * x - y * y),
            (5 / 8) ** 0.5 * y * (3 * x * x - y * y),
            15**0.5 * x * y * z,
            (3 / 8) ** 0.5 * y * (5 * z * z - 1),
            0.5 * z * (5 * z * z - 3),
            (3 / 8) ** 0.5 * x * (5 * z * z - 1),
            15**0.5 * 0.5 * z * (x * x - y * y),
            (5 / 8) ** 0.5 * x * (x * x - 3 * y * y),
        ],
        -1,
    )


def envelope(r, cutoff=4.25, taper=TAPER, kind="taper"):
    """Cut-off envelope: "taper" (default) = quintic smoothstep from 1 at cutoff - taper to 0 at the
    cutoff (C^2; its third derivative jumps at both ends of the taper); "c3" = u^4 (1 + 4x + 10x^2 + 20x^3 +
    35x^4) with x = r / cutoff, u = 1 - x (C^3 at the cut-off, smooth over the whole range; the form of
    DPA4's C3CutoffEnvelope with exponent 5, written here from its published definition)."""
    if kind == "c3":
        x = (r / cutoff).clamp(0, 1)
        u = 1 - x
        return u**4 * (1 + x * (4 + x * (10 + x * (20 + 35 * x))))
    t = ((cutoff - r) / taper).clamp(0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


def radial(r, n=8, cutoff=4.25, spacing=SPACING, first=FIRST, taper=TAPER, kind="gauss", env="taper"):
    """Radial functions [..., n]: Gaussians times a cut-off envelope (kind "gauss", default:
    centres first + k * spacing, exp(-0.85 ((r - a) / spacing)^2); kind "gaussw", wide: n centres
    evenly from 0 to the cutoff, exp(-((r - a) / w)^2 / 2) with w = cutoff / (n - 1)), or
    Chebyshev polynomials T_k(2t - 1), k = 1..n, times 1 - 21t^5 + 35t^6 - 15t^7 with t = r /
    cutoff (kind "cheb", as in ILMlip and NEP; env is ignored); the envelopes vanish with at least
    two derivatives at the cut-off."""
    if kind == "cheb":
        t = (r / cutoff).clamp(0, 1)
        envelope_ = 1 - t**5 * (21 - t * (35 - 15 * t))
        x = 2 * t - 1
        poly = [torch.ones_like(x), x]
        for _ in range(n - 1):
            poly.append(2 * x * poly[-1] - poly[-2])
        return torch.stack(poly[1 : n + 1], -1) * envelope_[..., None]
    e = envelope(r, cutoff, taper, env)
    if kind == "gaussw":
        w = cutoff / max(n - 1, 1)
        a = torch.arange(n, device=r.device, dtype=r.dtype) * w
        return torch.exp(-0.5 * ((r[..., None] - a) / w) ** 2) * e[..., None]
    a = torch.arange(n, device=r.device, dtype=r.dtype) * spacing + first
    return torch.exp(-0.85 * ((r[..., None] - a) / spacing) ** 2) * e[..., None]


def basis(d, n=8, cutoff=4.25, spacing=SPACING, kind="gauss", env="taper"):
    """Edge basis [E, 16, n]: harmonics times radial functions, scale 0.5."""
    r = d.norm(dim=-1)
    y = harmonics(d / r[..., None])
    return y[..., None] * radial(r, n, cutoff, spacing, kind=kind, env=env)[..., None, :] * 0.5


def _traceless(u, l):
    eye = torch.eye(3, dtype=u.dtype)
    if l == 2:
        return u[:, :, None] * u[:, None, :] - eye / 3
    uuu = u[:, :, None, None] * u[:, None, :, None] * u[:, None, None, :]
    sym = (
        eye[None, :, :, None] * u[:, None, None, :]
        + eye[None, :, None, :] * u[:, None, :, None]
        + eye[None, None, :, :] * u[:, :, None, None]
    )
    return uuu - sym / 5


def _cartesian_maps():
    g = torch.Generator().manual_seed(0)
    u = torch.randn(256, 3, generator=g, dtype=torch.float64)
    u = u / u.norm(dim=1, keepdim=True)
    y = harmonics(u)
    maps = {}
    for l, scale in ((2, 1.5), (3, 2.5)):
        h = scale**0.5 * _traceless(u, l).reshape(len(u), -1)
        m = torch.linalg.lstsq(y[:, l * l : (l + 1) ** 2], h).solution
        assert torch.allclose(y[:, l * l : (l + 1) ** 2] @ m, h, atol=1e-12)
        assert torch.allclose(m @ m.T, torch.eye(2 * l + 1, dtype=m.dtype), atol=1e-12)
        maps[l] = m.reshape(2 * l + 1, *([3] * l))
    return maps


CARTESIAN = _cartesian_maps()


def cartesian(y, l):
    """Map harmonic components [..., 2l+1] to symmetric traceless tensors [..., 3^l]."""
    if l == 1:
        return y
    return torch.tensordot(y, _on(CARTESIAN[l], y), dims=([-1], [0]))


_ON = {}


def _on(t, like):
    """Copy of a CPU constant on like's device and dtype, cached (a copy per call would be a blocking
    host-to-device transfer, i.e. a host synchronisation in every training step)."""
    key = (id(t), like.device, like.dtype)
    out = _ON.get(key)
    if out is None:
        out = _ON[key] = t.to(like)
    return out


def conventions():
    digest = hashlib.sha256()
    for l in (2, 3):
        digest.update(np.ascontiguousarray(CARTESIAN[l].numpy()).tobytes())
    return {
        "harmonics": "real, fixed order, sum_m y_lm(u)y_lm(v)=P_l(u.v), y_1=(x,y,z)",
        "cartesian": "orthonormal symmetric traceless, H_l(u)=sqrt(c_l) traceless(u^l), c=(1,3/2,5/2)",
        "cartesian_sha256": digest.hexdigest(),
        "radial": f"gaussian exp(-0.85((r-a)/s)^2), a=first+k*s, quintic taper {TAPER} A",
        "edge": "d_ij = r_j - r_i + shift @ cell, full directed list",
        "stress": "tensile positive, sigma = (1/V) dE/d(strain), eV/A^3",
    }
