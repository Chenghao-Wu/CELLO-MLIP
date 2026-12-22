<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/CELLO-dark.svg">
    <img src="docs/assets/CELLO.svg" alt="CELLO logo" width="220">
  </picture>
</p>

# CELLO-MLIP

**CELLO** (Compact Equivariant Learning with Local Operators) is a family of machine-learning interatomic potentials
built for speed at a given accuracy. This package provides the model code, an [ASE](https://wiki.fysik.dtu.dk/ase/)
calculator, Triton GPU kernels for inference, a native GPU molecular-dynamics driver and the released weights.

Released model: **CELLO-Mezzo-OAM**, a universal potential with 277k parameters for 89 elements.

<p align="center">
  <img src="docs/assets/matbench_cps_params.png" alt="Matbench Discovery CPS against parameter count" width="49%">
  <img src="docs/assets/matbench_md_accuracy_speed.png" alt="Matbench Discovery MD accuracy against MD wall time" width="49%">
</p>

The figures compare CELLO-Mezzo-OAM with other models on Matbench Discovery.
- **Left:** combined performance score (CPS) against parameter count. The dashed line is the best CPS at that size or
  smaller.
- **Right:** MD accuracy (the combined MD score, CMDS, without its speed term) against the wall time of the MD
  benchmark. Grey lines join points of equal CMDS. The dotted red line is the CMDS of CELLO-Mezzo-OAM, 0.820. The
  dashed line is the best accuracy reached at that wall time or less.
- **Data:** the other models are the leaderboard entries at commit `1f254947`, with wall times measured on their own
  hardware. The CELLO-Mezzo-OAM results are self-evaluated ([below](#matbench-discovery-self-evaluated)).

## Installation

```bash
git clone https://github.com/Chenghao-Wu/CELLO-MLIP.git
cd CELLO-MLIP
pip install .            # or: pip install -e ".[test]" for development
```

Requirements: Python >= 3.10, PyTorch >= 2.4, ASE >= 3.23, vesin, NumPy. The GPU kernels need
[Triton](https://github.com/triton-lang/triton), which ships with PyTorch's Linux CUDA wheels
(`pip install ".[gpu]"` otherwise). The weights (1.1 MB) are part of the package.

## Quick start

```python
from ase.build import bulk
from cello import CELLOCalculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
atoms.calc = CELLOCalculator("CELLO-Mezzo-OAM")   # CUDA if available, else CPU
print(atoms.get_potential_energy())           # eV
print(atoms.get_forces())                     # eV/A
print(atoms.get_stress())                     # eV/A^3, ASE convention (tension positive)
```

Structure relaxation with ASE:

```python
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

FIRE(FrechetCellFilter(atoms)).run(fmax=0.02, steps=500)
```

More in [`examples/`](examples): relaxation, MD with ASE (Langevin NVT) and the native MD driver.

### Calculator options

```python
CELLOCalculator(model="CELLO-Mezzo-OAM", device=None, dtype="float32", backend="auto")
```

| option | values |
|---|---|
| `model` | a released model name (`cello.available_models()`), a model file path, or a model from `cello.load` |
| `device` | `"cpu"`, `"cuda"`, ...; `None` picks CUDA when available |
| `dtype` | `"float32"` (default) or `"float64"` |
| `backend` | `"auto"`: Triton kernels on CUDA in float32, otherwise `"autograd"`; `"torch"`: fused PyTorch operators with bounded memory per edge; `"triton"`: CUDA kernels |

All backends give the same energies, forces and stresses up to floating-point rounding (tested). Cells must be
periodic in all three directions or in none (molecules and clusters, without stress). For slabs, add vacuum and use
full periodicity. Per-atom energies are available with `atoms.get_potential_energies()`.

### Native GPU molecular dynamics

For large systems, `cello.md.NativeMD` runs NVE velocity Verlet with the whole step on the GPU: a device-resident
cell list with a 0.5 A skin, Triton pair compaction and the Triton kernels.

```python
import torch
from ase.build import bulk
from cello.md import NativeMD

torch.backends.cuda.matmul.allow_tf32 = True  # optional: TF32 in the dense layers
atoms = bulk("Si", "diamond", a=5.431, cubic=True).repeat((29, 29, 29))  # 195,112 atoms
md = NativeMD(atoms, "CELLO-Mezzo-OAM", device="cuda", timestep=1.0, temperature=300, seed=0)
md.run(1000)
print(md.temperature, md.potential_energy + md.kinetic_energy)
final = md.get_atoms()
```

It needs an orthorhombic periodic cell with box lengths of at least 3 x (6.0 + 0.5) = 19.5 A. Use ASE dynamics with
the calculator for other ensembles, thermostats and barostats.

## CELLO-Mezzo-OAM

| | |
|---|---|
| parameters | 276,897 |
| elements | 89: H to Pu, without Po, At, Rn, Fr, Ra |
| architecture | two equivariant layers: density moments with 24 / 12 / 6 channels at l = 0 / 1 / 2, quadratic (Gram) and low-rank cubic invariants (projection ranks 4 / 2), a second layer of 4 message channels with l <= 3; readout MLP 256 wide |
| radial range | element-pair cut-offs of 4.0-6.0 A (a pair uses the larger of its two element radii), ZBL repulsion at short range |
| weights | exponential moving average (0.999) of the checkpoint with the best MPtrj + sAlex validation |
| energy scale | PBE / PBE+U total energies as in MPtrj (raw: apply the Materials Project 2020 corrections yourself for phase diagrams) |

Validation on held-out MPtrj + sAlex structures: energy MAE 19.4 meV/atom, force MAE 65.2 meV/A.

### Matbench Discovery (self-evaluated)

Evaluated with the benchmark's own code (janosh/matbench-discovery at commit `1f254947`) on one seed. **These results
are not on the official leaderboard.** Comparisons use the leaderboard entries at the same commit.

| | CELLO-Mezzo-OAM | ILMlip-S-OAM-mpa | DPA-4.1C-Air-OAM |
|---|---|---|---|
| parameters | **0.28M** | 0.30M | 0.43M |
| CPS (combined performance score) | **0.769** | 0.740 | 0.751 |
| F1, unique prototypes | **0.842** | 0.793 | 0.803 |
| RMSD AUC | **0.729** | 0.698 | 0.722 |
| kappa_SRME (lower is better) | 0.625 | 0.630 | **0.615** |
| CMDS (combined MD score) | **0.820** | 0.774 | 0.779 |

- Discovery (WBM, 256,963 structures): FIRE + FrechetCellFilter, fmax 0.02 eV/A, at most 500 steps, float32.
  DAF 5.57, formation-energy MAE 0.028 eV/atom, R^2 0.846 (unique prototypes).
- kappa_SRME (PhononDB-PBE, 103 materials): default phonon settings (0.03 A displacements, 300 K), float64.
- MD benchmark (DynaMat v1.0, 8 systems, 20 ps NVT): vdos 6.16 %, adf 1.21 %, rdf 2.42 %, pressure W1 0.329 GPa,
  789 s total rollout time on one RTX 4090 D in float32 with the Triton kernels. The speed term depends on hardware.
  This is the highest CMDS among the 58 entries of the snapshot.

### Speed

MD throughput of `NativeMD` (NVE, 1 fs, energy and forces every step, TF32) on one RTX 4090 D, in million
atom-steps per second:

| system | ~1e4 atoms | ~1e5 atoms | ~1e6 atoms |
|---|---|---|---|
| Cu (fcc) | 3.5 | 7.9 | 7.7 |
| Si (diamond) | 3.8 | 8.8 | 8.5 |
| MgO (rock salt) | 3.2 | 6.1 | 6.0 |

## Testing

```bash
pip install -e ".[test]"
pytest            # GPU tests run when CUDA is available
```

The tests check the released weights against reference energies, forces and stresses computed with the training code,
finite-difference forces and stresses, rotation / translation / permutation invariance, extensivity, agreement of all
backends, and energy conservation of the native MD driver.

## Citation

A paper describing CELLO is in preparation. Until then, please cite this repository.

## License

Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), for the code and the CELLO-Mezzo-OAM weights. The weights were trained on
[OMat24 and sAlex](https://huggingface.co/datasets/facebook/OMAT24) (Meta FAIR, CC BY 4.0) and
[MPtrj](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842) (Deng et al.,
CC BY 4.0); please acknowledge these datasets when you use the model.
