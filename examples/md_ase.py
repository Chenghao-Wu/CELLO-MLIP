"""Langevin NVT of liquid-like Si with ASE dynamics and the CELLO calculator."""

from ase import units
from ase.build import bulk
from ase.io import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from cello import CELLOCalculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
atoms.calc = CELLOCalculator("CELLO-Mezzo-OAM")
MaxwellBoltzmannDistribution(atoms, temperature_K=2000)
Stationary(atoms)
dyn = Langevin(atoms, timestep=1.0 * units.fs, temperature_K=2000, friction=0.01 / units.fs)
traj = Trajectory("si_2000K.traj", "w", atoms)
dyn.attach(traj.write, interval=50)
dyn.attach(lambda: print(f"{dyn.nsteps:6d} T = {atoms.get_temperature():7.1f} K "
                         f"E = {atoms.get_potential_energy() / len(atoms):.4f} eV/atom"), interval=100)
dyn.run(2000)
