"""Throughput of the native GPU MD driver (NVE, whole step on the device)."""

import time

import torch
from ase.build import bulk

from cello.md import NativeMD

torch.backends.cuda.matmul.allow_tf32 = True
for reps in (11, 23):  # 10,648 and 97,336 atoms
    atoms = bulk("Si", "diamond", a=5.431, cubic=True).repeat((reps, reps, reps))
    md = NativeMD(atoms, "CELLO-Mezzo-OAM", device="cuda", timestep=1.0, temperature=300, seed=0)
    md.run(50)  # warm-up (kernel compilation)
    e0 = md.potential_energy + md.kinetic_energy
    torch.cuda.synchronize()
    tic = time.perf_counter()
    md.run(200)
    torch.cuda.synchronize()
    rate = len(atoms) * 200 / (time.perf_counter() - tic)
    drift = (md.potential_energy + md.kinetic_energy - e0) / len(atoms)
    print(f"{len(atoms):8d} atoms: {rate / 1e6:.2f} M atom-steps/s, T = {md.temperature:.0f} K, "
          f"energy drift {1e3 * drift:+.3f} meV/atom over 200 fs")
