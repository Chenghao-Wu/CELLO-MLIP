# Changelog

## Unreleased

- Licence changed from MIT to Apache License, Version 2.0.
- Released model renamed CELLO-Mezzo-OAM (same weights; file `CELLO-Mezzo-OAM.pt`).
- README: CELLO logo (`docs/assets/CELLO.svg`, with a dark-theme variant) and Matbench Discovery figures.

## 0.1.0 (2026-12-22)

First release.

- CELLO model code, ASE calculator (`cello.CELLOCalculator`) with autograd, fused PyTorch and Triton backends.
- Native GPU MD driver (`cello.md.NativeMD`).
- Released model: CELLO-Mezzo (276,897 parameters, 89 elements, OMat24 + sAlex + MPtrj, fine-tuned on MPtrj + sAlex).
