"""CELLO: Compact Equivariant Learning with Local Operators, machine-learning interatomic potentials.

    from cello import CELLOCalculator
    atoms.calc = CELLOCalculator("CELLO-Mezzo-OAM")
"""

from .calculator import CELLOCalculator, load, save
from .pretrained import available_models

__version__ = "0.1.0"
__all__ = ["CELLOCalculator", "available_models", "load", "save", "__version__"]
