import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from conftest import by_name

import cello
from cello import CELLOCalculator


@pytest.fixture(scope="module")
def calc(model64):
    return CELLOCalculator(model64, device="cpu", dtype="float64")


def test_available_models():
    assert cello.available_models() == ["CELLO-Mezzo-OAM"]


def test_molecule_equals_large_box(calc):
    mol = molecule("CH3CH2OH")
    mol.calc = calc
    e, f = mol.get_potential_energy(), mol.get_forces()
    with pytest.raises(Exception):
        mol.get_stress()
    box = mol.copy()
    box.set_cell([30.0, 30.0, 30.0])
    box.center()
    box.pbc = True
    box.calc = calc
    assert abs(box.get_potential_energy() - e) < 1e-9
    assert np.abs(box.get_forces() - f).max() < 1e-9
    assert abs(f.sum(0)).max() < 1e-9


def test_mixed_periodicity_raises(calc):
    slab = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 1.8, 0]], cell=[3.6, 3.6, 20], pbc=[True, True, False])
    slab.calc = calc
    with pytest.raises(NotImplementedError):
        slab.get_potential_energy()


def test_atomic_energies_sum(structures, calc):
    atoms = by_name(structures, "LiFePO_mixed")
    atoms.calc = calc
    assert abs(atoms.get_potential_energies().sum() - atoms.get_potential_energy()) < 1e-9


def test_unknown_model():
    with pytest.raises(FileNotFoundError):
        cello.load("no-such-model.pt")


def test_unsupported_element(calc):
    atoms = Atoms("Po2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[8, 8, 8], pbc=True)
    atoms.calc = calc
    with pytest.raises(ValueError, match="Po"):
        atoms.get_potential_energy()
