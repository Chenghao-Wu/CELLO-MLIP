"""The released model reproduces the energies, forces and stresses of the code it was trained with."""

import numpy as np
import pytest
import torch
from conftest import by_name

from cello import CELLOCalculator


def test_model_file(model64):
    assert model64.meta["name"] == "CELLO-Mezzo-OAM"
    assert sum(p.numel() for p in model64.parameters()) == 276_897


@pytest.mark.parametrize("dtype, tol", [("float64", 1e-9), ("float32", 2e-4)])
def test_reference_values(structures, reference, dtype, tol):
    calc = CELLOCalculator("CELLO-Mezzo-OAM", device="cpu", dtype=dtype, backend="autograd")
    for ref in reference["structures"]:
        atoms = by_name(structures, ref["name"])
        atoms.calc = calc
        e, f, s = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
        assert abs(e - ref["energy"]) / len(atoms) < tol, ref["name"]
        assert np.abs(f - np.array(ref["forces"])).max() < 10 * tol, ref["name"]
        assert np.abs(s - np.array(ref["stress"])).max() < tol, ref["name"]


def test_fused_torch_backend(structures, reference):
    calc = CELLOCalculator("CELLO-Mezzo-OAM", device="cpu", dtype="float64", backend="torch")
    for ref in reference["structures"]:
        atoms = by_name(structures, ref["name"])
        atoms.calc = calc
        assert abs(atoms.get_potential_energy() - ref["energy"]) < 1e-8
        assert np.abs(atoms.get_forces() - np.array(ref["forces"])).max() < 1e-8
        assert np.abs(atoms.get_stress() - np.array(ref["stress"])).max() < 1e-10
