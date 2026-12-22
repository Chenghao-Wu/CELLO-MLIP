"""Element symbols and covalent radii (Cordero et al. 2008, as tabulated in ASE), Z <= 94."""

SYMBOLS = ['X', 'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si',
           'P', 'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu',
           'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc',
           'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La',
           'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
           'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At',
           'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu']
COVALENT = [0.20, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21,
            1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26,
            1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64,
            1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44,
            2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90,
            1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48,
            1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87]
NUMBER = {s: z for z, s in enumerate(SYMBOLS)}
SLOTS = len(SYMBOLS)  # species index = atomic number for full-element models


def group_period(z):
    """(column in the 32-column long-form table, period), both 1-based; f-block in columns 3-16."""
    if z <= 0:
        return 0, 0
    starts = [1, 3, 11, 19, 37, 55, 87, 119]
    period = next(p for p in range(1, 8) if z < starts[p])
    k = z - starts[period - 1]  # position within the period
    if period == 1:
        return (1 if z == 1 else 32), 1
    if period in (2, 3):
        return (k + 1 if k < 2 else 26 + k - 1), period
    if period in (4, 5):
        return (k + 1 if k < 2 else 15 + k if k < 12 else 15 + k), period
    return k + 1, period


def group_period_code(numbers):
    """Two-hot code [len(numbers), 32 + 7] of column and period for each atomic number."""
    import torch

    code = torch.zeros(len(numbers), 39)
    for row, z in enumerate(numbers):
        col, per = group_period(int(z))
        if col:
            code[row, col - 1] = 1.0
            code[row, 32 + per - 1] = 1.0
    return code

