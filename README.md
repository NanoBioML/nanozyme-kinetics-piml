# Nanozyme Kinetics — Physics-Motivated Multi-Output ML

Companion repository for **“Physics-motivated multioutput machine learning for nanozyme kinetics: predictive utility and limits of cross-publication transfer”** (Beilstein Journal of Nanotechnology; accepted in principle 1 December 2026).

## Version and reproducibility

**Authoritative version:** tie-stable nested-safe v2 completed 2 November 2026. Older Round 3 files are historical only; do not use their numerical results to reproduce the accepted manuscript.

* Code: `code/BJNANO_PIML_round4_tie_stable.py`
* Dataset: `data/Database_86_with_DOI.xlsx`, sheet `Matched_86`
* Machine-readable outputs: `results/tie_stable_v2/`
* Dependencies: `requirements.txt`; recorded environment was Python 3.11.0, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.
* Script SHA256: `537cd761bd4ba10a8736d51a4656c59351cbb9dcdaa3f40f8604a7983eb9d2b5`
* Dataset SHA256: `53d671193760a2a02c0655458068f80b26cfab3680d6d62d66a58381855a7622`

## Scope

86 complete NanozymeDB kinetic records from 23 publication groups; targets: `Km`, `kcat`, and `Vmax`. Reference model: physics-motivated numerical descriptors (pH, temperature, coarse material proxies and activity-dependent Arrhenius factor) with `ExtraTreesRegressor + RegressorChain`. The method is not physics-constrained and does not infer mechanistic activation energies.

## Primary results (log10-target R²)

| Target | Shuffled 5-fold CV mean ± SD | Publication-grouped pooled OOF |
|---|---:|---:|
| Km | 0.181 ± 0.340 | 0.026 |
| kcat | 0.480 ± 0.116 | −0.022 |
| Vmax | 0.331 ± 0.128 | −0.672 |

A Random Forest with the same physics-motivated input representation achieved shuffled-CV mean R² = 0.185, 0.540 and 0.353 respectively. These results do **not** demonstrate robust cross-publication transfer or deployment-ready nanozyme screening. Do not substitute older Round 3 scores.

## Reproduction

From the repository root:

```bash
python -m pip install -r requirements.txt
python code/BJNANO_test_ea_ties.py
python code/BJNANO_PIML_round4_tie_stable.py --data data/Database_86_with_DOI.xlsx --sheet Matched_86 --out results/independent_repeat
```

Do not add `--skip-cv` when reproducing the full reported study. The program creates a new timestamped output subdirectory, ending with `DONE` after a full successful run. Compare the newly generated CSV results against `results/tie_stable_v2/`. Exact values may depend on matching the recorded environment.

The workflow uses training-only target winsorization (refit inside each inner Arrhenius CV fold), median feature imputation, robust scaling, five-fold shuffled CV, publication-aware GroupKFold, matched-fold ablations, conventional-model benchmarks and pooled out-of-fold evaluation. The selected Arrhenius scaling parameter uses a deterministic smallest-Ea-within-1e-8 tie rule.

## Files in this update kit

```text
README.md
requirements.txt
code/BJNANO_PIML_round4_tie_stable.py
code/BJNANO_test_ea_ties.py
data/Database_86_with_DOI.xlsx
results/tie_stable_v2/   (original CSV, JSON, PNG and PDF outputs)
```

## Data license and provenance

Underlying measurements derive from NanozymeDB and their cited sources. The software in this repository is distributed under its repository's MIT license, but this does **not** relicense the source-derived dataset. Follow the original database and journal requirements for reuse.

## Historical material

Earlier `PIML_round3_reviewer_analysis_FINAL_CLEAN.py` and Round 3 results may remain available for transparency. They are **not** authoritative for the accepted manuscript. The previous GitHub README reported superseded shuffled-CV scores and should be replaced with this one.
