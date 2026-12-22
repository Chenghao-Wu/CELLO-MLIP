import numpy as np
import torch
from ase.build import bulk

from cello import CELLOCalculator
from cello.md import NativeMD


def test_native_md_forces_and_energy_conservation(model64):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((4, 4, 4))  # 21.7 A box, 512 atoms
    atoms.rattle(0.03, seed=1)
    md = NativeMD(atoms, model64, device="cpu", dtype=torch.float64, timestep=1.0, temperature=300, seed=3,
                  backend="autograd")
    ref = atoms.copy()
    ref.calc = CELLOCalculator(model64, device="cpu", dtype="float64")
    assert np.abs(md.forces.numpy() - ref.get_forces()).max() < 1e-9
    assert abs(md.potential_energy - ref.get_potential_energy()) < 1e-8
    e0 = md.potential_energy + md.kinetic_energy
    md.run(20)
    e1 = md.potential_energy + md.kinetic_energy
    assert abs(e1 - e0) / len(atoms) < 2e-5
    out = md.get_atoms()
    out.calc = CELLOCalculator(model64, device="cpu", dtype="float64")
    assert abs(out.get_potential_energy() - md.potential_energy) < 1e-8
    assert abs(out.get_temperature() / md.temperature - 1) < 1e-5  # ASE's k_B is CODATA 2014, ours 2018
