# CSP-CAD — Safety-Aware Predictive Maintenance

**Conformal Selective Prediction with Cost-Aware Deferral (CSP-CAD)** is a research framework for uncertainty-aware machine-failure prediction and selective maintenance decision support. This repository accompanies a final MSc thesis evaluating the framework on the **synthetic AI4I 2020 predictive-maintenance benchmark**.

**[Read the final thesis (PDF)](thesis/CSP_CAD_Final_Thesis.pdf)** · [LaTeX manuscript](thesis/source/CSP_CAD_Thesis.tex) · [Methodology](docs/METHODOLOGY.md) · [Experiment provenance](docs/PROVENANCE.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

## Thesis publication and researcher identity

- **Author:** Martin Walter Ampah
- **Institution:** Kumamoto University, Japan
- **Thesis DOI:** [10.5281/zenodo.24779932](https://doi.org/10.5281/zenodo.24779932)
- **ORCID:** [0009-0006-5806-8018](https://orcid.org/0009-0006-5806-8018)

## Research question and approach

The study asks how probability calibration, conformal prediction sets and cost-aware selective decisions can be combined to support more cautious maintenance decisions when predictions are uncertain. Random Forest, XGBoost and RUSBoost are evaluated using **5 × 10 repeated stratified cross-validation**. Within each outer fold, the data are allocated to training (50%), probability calibration (10%), conformal calibration (10%), policy tuning (10%), and held-out testing (20%). Thresholds and deferral-policy parameters are selected on tuning data; test data are reserved for evaluation.

The study considers hypothetical cost tuples **(false negative, false positive, deferral)** of `(10, 1, 1)`, `(20, 1, 2)` and `(30, 1, 5)`. The nominal marginal conformal target is 90% (`alpha = 0.10`). See the thesis for formal definitions, experiments, and interpretation.

## Results reported in the final thesis

The authoritative experiment is **`corrected_protocol_full_v1`**. The following values are mean held-out metrics over 50 overlapping test folds for scenario `(20, 1, 2)`, as recorded in the bundled thesis experiment summary:

| Model | AUROC | AUPRC | Marginal conformal coverage | Failure-class coverage | Retained fraction | Cost per sample |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.94600 | 0.68131 | 0.92836 | 0.27901 | 0.93429 | 0.24124 |
| XGBoost | 0.95572 | 0.68067 | 0.92586 | 0.26545 | 0.93218 | 0.25589 |
| RUSBoost | 0.95535 | 0.55666 | 0.91735 | 0.09909 | 0.92277 | 0.24873 |

**Primary source:** [`thesis/source/results/step3/corrected_all_models_50fold_summary.csv`](thesis/source/results/step3/corrected_all_models_50fold_summary.csv). The corresponding per-model manifests, held-out predictions, supporting tables, and figures are included under `thesis/source/`.

These results do **not** establish class-conditional conformal coverage, guaranteed retained recall, or real-world maintenance savings. The matched disagreement-action extension did not demonstrate a consistent improvement; see the thesis and its supplementary results.

## Repository guide

- [`thesis/`](thesis/) — final thesis PDF and self-contained LaTeX source, figures, bibliography, results and recorded experiment manifests.
- [`thesis/source/results/step3/`](thesis/source/results/step3/) — authoritative repeated-CV results, held-out prediction records, and tuning-only curves.
- [`thesis/source/results/step4_matched/`](thesis/source/results/step4_matched/) — matched disagreement-action analysis, with tuning-selected and diagnostic test results distinguished.
- [`repeated_cv/`](repeated_cv/) and [`Scripts/`](Scripts/) — available implementation and model training scripts; **not verified as byte-identical to the authoritative thesis execution source**.
- [`configs/`](configs/) — archived model configurations; not immutable evidence of execution-time settings.
- [`results/`](results/) and [`corrected_repeated_cv_results/`](corrected_repeated_cv_results/) — a **different** repeated-CV run (`20261114T203635883859Z_53561323`); do not substitute its metrics for thesis results.
- [`corrected_policy_outputs/`](corrected_policy_outputs/) — a separate single-run policy comparison; not the 50-fold thesis summary.
- [`Step4_Validation_Results/`](Step4_Validation_Results/) — supplementary diagnostic outputs.
- [`Data_file/ai4i2020.csv`](Data_file/ai4i2020.csv) — benchmark data; [attribution and licensing](docs/DATA_ATTRIBUTION.md).
- Two root-level `*_CORRECTED.ipynb` notebooks — available analysis notebooks; some referenced intermediate outputs are not tracked.

## Reproducibility and provenance

**The exact thesis experiment has not been independently reproduced from the code currently in this repository.** Its manifests identify source-file SHA-256 hashes that differ from the inspected current implementation. The source used for `corrected_protocol_full_v1` has not been located as a byte-identical copy. This repository therefore preserves the thesis experiment's **recorded outputs and provenance** while retaining the available implementation as a distinct code snapshot. See [provenance](docs/PROVENANCE.md) and [reproducibility](docs/REPRODUCIBILITY.md) before running or interpreting code.

## Limitations

AI4I is synthetic, and the study did not establish performance on external industrial assets or temporally held-out machines. Repeated-CV test folds overlap across repeats and must not be treated as independent replications. Marginal conformal coverage can coexist with substantially lower failure-class coverage. Cost ratios are hypothetical; policy-tuning curves are **not** independent test curves. The thesis release records an institutional submission date of August 7, 2026 while documenting subsequent analyses; consult the [release notes](docs/THESIS_RELEASE_NOTES.md) for that qualification.

## Data, citation and licensing

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository: https://doi.org/10.24432/C5HS5C (CC BY 4.0; see [attribution](docs/DATA_ATTRIBUTION.md)). The repository's `LICENSE` applies to the author's original code and documentation to the extent specified there; it does not override the dataset license. For citation of the research itself, use the [Master's thesis DOI](https://doi.org/10.5281/zenodo.24779932) and refer to the thesis title page and bibliography. This DOI identifies the archived thesis, not a separate peer-reviewed paper.
