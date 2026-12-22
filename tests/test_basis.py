import numpy as np
import torch
from conftest import rotation

from cello.basis import CARTESIAN, cartesian, envelope, harmonics, radial


def legendre(l, t):
    return [torch.ones_like(t), t, (3 * t**2 - 1) / 2, (5 * t**3 - 3 * t) / 2][l]


def units(n, seed):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(n, 3, generator=g, dtype=torch.float64)
    return u / u.norm(dim=1, keepdim=True)


def test_addition_theorem():
    u, v = units(50, 1), units(50, 2)
    yu, yv = harmonics(u), harmonics(v)
    for l in range(4):
        s = slice(l * l, (l + 1) ** 2)
        lhs = (yu[:, s] * yv[:, s]).sum(1)
        torch.testing.assert_close(lhs, legendre(l, (u * v).sum(1)), rtol=0, atol=1e-13)


def test_cartesian_isometry_and_equivariance():
    u = units(40, 3)
    R = torch.from_numpy(rotation(4, reflect=True))
    y, yr = harmonics(u), harmonics(u @ R.T)
    for l in (1, 2, 3):
        s = slice(l * l, (l + 1) ** 2)
        h, hr = cartesian(y[:, s], l), cartesian(yr[:, s], l)
        torch.testing.assert_close(h.flatten(1).square().sum(1), y[:, s].square().sum(1), rtol=0, atol=1e-13)
        expected = h
        for _ in range(l):
            expected = torch.tensordot(expected, R, dims=([1], [1]))
        torch.testing.assert_close(hr, expected, rtol=0, atol=1e-12)
        if l > 1:
            flat = CARTESIAN[l].reshape(2 * l + 1, -1)
            torch.testing.assert_close(flat @ flat.T, torch.eye(2 * l + 1, dtype=flat.dtype), rtol=0, atol=1e-12)
            t = h.reshape(-1, *[3] * l)
            torch.testing.assert_close(t, t.transpose(1, 2), rtol=0, atol=1e-13)
            assert torch.einsum("nii...->n...", t).abs().max() < 1e-13


def test_envelopes_vanish_smoothly():
    """Both envelopes: 1 inside, value and first two (taper) or three (c3) derivatives 0 at the cut-off."""
    for kind, order in (("taper", 3), ("c3", 4)):
        x = torch.tensor([4.25 - 1e-9], dtype=torch.float64, requires_grad=True)
        y, out = envelope(x, 4.25, kind=kind), []
        out.append(y.item())
        for _ in range(order - 1):
            (y,) = torch.autograd.grad(y.sum(), x, create_graph=True)
            out.append(y.item())
        assert max(abs(v) for v in out) < 1e-6, (kind, out)
        r = torch.linspace(0, 6, 601, dtype=torch.float64)
        e = envelope(r, 4.25, kind=kind)
        assert (e[r >= 4.25] == 0).all() and (e.diff() <= 1e-15).all() and abs(e[0] - 1) < 1e-15


def test_radial_kinds():
    r = torch.linspace(0.5, 5, 50, dtype=torch.float64)
    for kind in ("gauss", "gaussw", "cheb"):
        f = radial(r, 8, 4.25, kind=kind)
        assert f.shape == (50, 8) and torch.isfinite(f).all()
        assert (f[r >= 4.25] == 0).all()
