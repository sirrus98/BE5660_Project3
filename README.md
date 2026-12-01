# Core methods

These are the core analysis functions behind the paper. Cohort selection, quality control, data paths and figure code are not included, and the files are not a pipeline that runs end to end.

| File | Methods section | Figure |
|---|---|---|
| `data.py` | Connectome loading, 30% density threshold, resected regions (>10% overlap), contralateral homologues | — |
| `normative.py` | W-scores (control regression, leave-one-out for controls), per-connection FA difference, connection z-scores, consensus network | 1A |
| `whole_brain.py` | Mean MIND, mean connection length, length distribution, mean FA, length dependence of the FA difference | 2, 3 |
| `onset_zone.py` | Onset zone versus contralateral homologue, network distance from the onset zone | 4 |
| `hubs.py` | Hub measures, rich club, connector hubs, rich-club/feeder/local connections, per-participant hub effect, spin test | 5 |
| `outcome.py` | Abnormal regions left after virtual resection, threshold grid, AUC, family-wise permutation | 6 |
| `stats.py` | Cohen's d, bootstrap CI, stratified permutation test, Wilcoxon tests, Benjamini–Hochberg FDR | all |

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
