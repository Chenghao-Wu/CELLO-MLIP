"""Forces and stress are derivatives of the energy; the energy is invariant and extensive."""

import numpy as np
import pytest
from conftest import by_name, rotation

from cello import CELLOCalculator


@pytest.fixture(scope="module")
def calc(model64):
    return CELLOCalculator(model64, device="cpu", dtype="float64", backend="autograd")


def test_finite_difference_forces_and_stress(structures, calc):
    atoms = by_name(structures, "LiFePO_mixed")
    atoms.calc = calc
    f, s = atoms.get_forces(), atoms.get_stress(voigt=False)
    h = 1e-5
    for a in (0, 7, 13, 30):
        for c in range(3):
            p = atoms.copy()
            p.calc = calc
            p.positions[a, c] += h
            up = p.get_potential_energy()
            p.positions[a, c] -= 2 * h
            fd = -(up - p.get_potential_energy()) / (2 * h)
            assert abs(fd - f[a, c]) < 1e-6
    cell = atoms.cell.array
    for a, b in ((0, 0), (1, 2), (2, 1)):
        e = []
        for sign in (1, -1):
            strain = np.eye(3)
            strain[a, b] += sign * h
            p = atoms.copy()
            p.set_cell(cell @ strain.T, scale_atoms=True)
            p.calc = calc
            e.append(p.get_potential_energy())
        sym = 0.5 * (s[a, b] + s[b, a])
        assert abs((e[0] - e[1]) / (2 * h) / atoms.get_volume() - sym) < 1e-7


def test_invariance_and_equivariance(structures, calc):
    atoms = by_name(structures, "CoCrFeMnNi32")
    atoms.calc = calc
    e, f = atoms.get_potential_energy(), atoms.get_forces()
    R = rotation(3)
    rot = atoms.copy()
    rot.set_cell(atoms.cell.array @ R.T, scale_atoms=False)
    rot.positions = atoms.positions @ R.T + [0.3, -1.1, 2.0]
    rot.calc = calc
    assert abs(rot.get_potential_energy() - e) < 1e-9
    assert np.abs(rot.get_forces() - f @ R.T).max() < 1e-9
    perm = np.random.default_rng(0).permutation(len(atoms))
    p = atoms[perm]
    p.calc = calc
    assert abs(p.get_potential_energy() - e) < 1e-9
    assert np.abs(p.get_forces() - f[perm]).max() < 1e-9


def test_extensive(structures, calc):
    atoms = by_name(structures, "MgO54")
    atoms.calc = calc
    big = atoms.repeat((2, 1, 1))
    big.calc = calc
    assert abs(big.get_potential_energy() - 2 * atoms.get_potential_energy()) < 1e-8
    np.testing.assert_allclose(big.get_stress(), atoms.get_stress(), atol=1e-10)
