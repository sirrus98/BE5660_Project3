# BE5660_Project3

These are the main analysis functions behind the paper. 

## Inputs
- IDEAS II connectomes (Lausanne scale 36, 82 regions): `Count`, `MeanLength` and `MeanFA` matrices, probabilistic and deterministic tractography (OpenNeuro ds007401).
- MIND matrices (68 Desikan–Killiany regions), computed beforehand with the reference MIND implementation.
- Per-region resection overlap and covariates from IDEAS (OpenNeuro ds005602).

## Design matrices
- Connectome measures: intercept, diffusion protocol, age, sex.
- MIND: intercept, scanner and mean cortical thickness, age, sex.
- Cortical thickness: intercept, scanner, age, sex.

## Dependencies
numpy, pandas, scipy, networkx, bctpy, statsmodels
