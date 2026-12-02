# Experiment provenance and interpretation

## Authoritative thesis experiment

- **Run ID:** `corrected_protocol_full_v1`.
- **Source of record:** `CSP_CAD_Final_Thesis_Complete_Package.zip` (final thesis delivery).
- **Primary results:** [`thesis/source/results/step3/corrected_all_models_50fold_summary.csv`](../thesis/source/results/step3/corrected_all_models_50fold_summary.csv), 450 rows: three models × 50 folds × three cost scenarios.
- **Model-level records:** `thesis/source/results/step3/run_records/{RandomForest,XGBoost,RUSBoost}/` includes manifests, held-out prediction CSVs, and fold summaries. The held-out prediction CSVs contain 100,000 rows per model (50 folds × 2,000 test observations); repeated test partitions overlap.
- **Supplementary matched analysis:** `thesis/source/results/step4_matched/` distinguishes tuning-selected actions from held-out evaluation and diagnostic counterfactuals.
- **Execution evidence:** model manifests record the dataset SHA-256, configuration SHA-256, execution-source SHA-256 hashes, fold-partition hashes, software versions and run identifiers. The original Step 3 validation report states that 84 internal checks passed; these are not an independent training rerun.

## Separate existing repository experiment

- **Run ID:** `20261114T203635883859Z_53561323`.
- **Results:** `results/all_models_50fold_summary.csv` and `results/all_models_50fold_tuning_curves.csv`.
- **Manifests:** `corrected_repeated_cv_results/20261114T203635883859Z_53561323/{RandomForest,XGBoost,RUSBoost}/manifest.json`.
- This run also uses 50 repeated stratified folds and three cost scenarios, but **its metrics differ** from the authoritative thesis, particularly RUSBoost. It is preserved for traceability, not merged into or substituted for the thesis tables.

## Separate single-run policy comparison and diagnostics

- `corrected_policy_outputs/20261115T190522567778Z_policy_eval/` describes a seed-42, single-run independent-test policy comparison, not 50-fold repeated CV. Its manifest refers to `corrected_outputs/` source summaries and intermediate prediction files that are not tracked here.
- `Step4_Validation_Results/` includes singleton and safety-constrained disagreement diagnostics. The 50 repeated-CV test folds overlap; they are not 50 independent datasets. Some diagnostic manifests reference files outside their tracked directories.

## Source-code provenance limitation

The thesis manifests identify `repeated_cv_runner_final.py`, `cv_helpers.py` and `model_builders.py` by SHA-256. The inspected current repository copies of `repeated_cv/cv_helpers.py` and `repeated_cv/model_builders.py` do **not** match the thesis hashes. The current runner has a different filename; byte identity with the thesis runner has not been established. A read-only search of extracted files and ZIP archives in the researcher's Downloads directory did not find matching copies. This does not establish that the code is unavailable everywhere or that the thesis results are invalid.

Do not describe the available implementation as the exact code used to generate the thesis experiment or claim that rerunning it will reproduce the thesis metrics.

## Configuration and implementation cautions

- The archived RUSBoost YAML uses `model.estimator.max_depth: 4`, while the inspected current builder looks for `model.base_max_depth` and defaults to depth 1. This is a configuration-to-code mismatch; it has not been demonstrated to cause the thesis/repository result difference.
- The archived XGBoost configuration specifies `reg_lambda`, but the inspected current builder does not explicitly forward it to `XGBClassifier`; the effective default requires separate verification.
- The inspected conformal helper computes a NumPy higher-quantile from a transformed quantile level rather than directly selecting the one-based conformal order statistic described in the thesis. The numerical impact has not been established.
- YAML scaling flags alone do not prove that scaling was applied in the actual execution.
- Tuning-curve results are **policy-tuning** diagnostics, not independent held-out risk/cost curves.

## Hashes, evidence and limitations

The original final-delivery checksums are preserved at [`docs/THESIS_PACKAGE_SHA256SUMS.txt`](THESIS_PACKAGE_SHA256SUMS.txt). Their paths are relative to the **original** `Step7_Final_Delivery/` layout, not the reorganized repository. The implementation-batch mapping manifest records the new path and SHA-256 of every verbatim-copied source file. The existing root `SHA256SUMS.txt` covers a separate set of repository files and is intentionally left unchanged in this batch; it is **not** a comprehensive inventory of the enlarged repository.

The dataset DOI https://doi.org/10.24432/C5HS5C identifies the AI4I benchmark, not this code repository or a publication. Dataset licensing is documented in `docs/DATA_ATTRIBUTION.md`.
