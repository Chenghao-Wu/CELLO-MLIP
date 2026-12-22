"""Fixed short-range core: ZBL screened nuclear repulsion with a smooth switch.

E_core = 1/2 sum over directed edges of V_ZBL(r) f(r / r_s), with the universal ZBL
screening length a = 0.46850 / (Z_i^0.23 + Z_j^0.23) A, the polynomial envelope
f(x) = 1 - 28 x^6 + 48 x^7 - 21 x^8 (p = 6; f, f', f'' vanish at x = 1) and
r_s = min(factor * (r_cov,i + r_cov,j), graph cutoff) with factor 1 (default) or 0.65,
so the term is zero at the cutoff. No trainable parameters.

core_switch(e, zc): S = 1 - 10 x^3 + 15 x^4 - 6 x^5 with x = min(e / zc, 1) for an atom's ZBL
energy e (eV); multiplying the learned energy by S removes it inside the core, where only
the screened repulsion acts. S, S' and S'' are continuous. (ILMlip, arXiv:2611.33538,
Eq. 6; implemented from the paper.)
"""

import torch

from .basis import _on
from .elements import COVALENT

COULOMB = 14.3996454784  # e^2 / (4 pi eps0), eV A
PHI = ((0.18175, 3.19980), (0.50986, 0.94229), (0.28022, 0.40290), (0.02817, 0.20162))


def envelope(x):
    x = x.clamp(max=1.0)
    return 1 - 28 * x**6 + 48 * x**7 - 21 * x**8


_RADII = torch.tensor(COVALENT, dtype=torch.float64)


def zbl(r, zi, zj, cutoff, factor=1.0):
    """Pair energies [E] in eV for atomic numbers zi, zj (int) and distances r (A)."""
    radii = _on(_RADII, r)
    switch = (factor * (radii[zi] + radii[zj])).clamp(max=cutoff)
    zi, zj = zi.to(r), zj.to(r)
    x = r * (zi**0.23 + zj**0.23) / 0.46850
    phi = sum(c * torch.exp(-k * x) for c, k in PHI)
    return COULOMB * zi * zj / r * phi * envelope(r / switch)


def core_switch(e, zc):
    x = (e / zc).clamp(0.0, 1.0)
    return 1 - x**3 * (10 - 15 * x + 6 * x * x)
