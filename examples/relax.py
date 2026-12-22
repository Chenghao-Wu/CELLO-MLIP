"""Relax a rattled, strained rock-salt MgO cell (positions and cell) with CELLO-Mezzo-OAM."""

from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

from cello import CELLOCalculator

atoms = bulk("MgO", "rocksalt", a=4.35, cubic=True).repeat((2, 2, 2))
atoms.rattle(0.05, seed=0)
atoms.calc = CELLOCalculator("CELLO-Mezzo-OAM")
FIRE(FrechetCellFilter(atoms), logfile="-").run(fmax=0.02, steps=500)
a = atoms.cell.lengths()[0] / 2
print(f"lattice constant {a:.4f} A, energy {atoms.get_potential_energy() / len(atoms):.4f} eV/atom")
