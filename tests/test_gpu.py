"""Triton kernels (CUDA) against the autograd path."""

import numpy as np
import pytest
import torch
from ase.build import bulk
from conftest import by_name

from cello import CELLOCalculator

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_triton_matches_reference(structures, reference):
    calc = CELLOCalculator("CELLO-Mezzo-OAM", device="cuda", dtype="float32", backend="triton")
    for ref in reference["structures"]:
        atoms = by_name(structures, ref["name"])
        atoms.calc = calc
        assert abs(atoms.get_potential_energy() - ref["energy"]) / len(atoms) < 2e-4, ref["name"]
        assert np.abs(atoms.get_forces() - np.array(ref["forces"])).max() < 2e-3, ref["name"]
        assert np.abs(atoms.get_stress() - np.array(ref["stress"])).max() < 2e-4, ref["name"]


def test_auto_backend_is_triton():
    assert CELLOCalculator("CELLO-Mezzo-OAM", device="cuda").backend == "triton"


def test_native_md_triton():
    from cello.md import NativeMD

    atoms = bulk("MgO", "rocksalt", a=4.21, cubic=True).repeat((5, 5, 5))
    atoms.rattle(0.03, seed=2)
    md = NativeMD(atoms, "CELLO-Mezzo-OAM", device="cuda", temperature=300, seed=1)
    assert md.backend == "triton"
    ref = atoms.copy()
    ref.calc = CELLOCalculator("CELLO-Mezzo-OAM", device="cpu", dtype="float64")
    assert np.abs(md.forces.double().cpu().numpy() - ref.get_forces()).max() < 2e-3
    e0 = md.potential_energy + md.kinetic_energy
    md.run(100)
    assert abs(md.potential_energy + md.kinetic_energy - e0) / len(atoms) < 1e-4
