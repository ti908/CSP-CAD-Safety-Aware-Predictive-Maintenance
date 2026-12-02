# Step 3 — corrected full-run validation and regenerated figures

**Status:** Full run completed and internally validated. Thesis source and original ZIPs remain untouched. The results below supersede the old experimental figures **only after the user's approval of integration**.

## Source traceability

- User-uploaded `new_corrected_results.zip`: `new_corrected_results/corrected_protocol_full_v1/{RandomForest,XGBoost,RUSBoost}/`.
- User-uploaded `full_corrected_run.log`: records completion through RUSBoost outer fold 50/50; all three models' manifest JSONs independently report 50/50 folds and `sanity_only=false`.
- Each model: `repeated_cv_fold_summary.csv` (150 rows), `repeated_cv_TUNING_ONLY_curve_records.csv` (15,000 rows), `heldout_predictions.csv` (100,000 rows), `manifest.json`.
- Execution run ID: `corrected_protocol_full_v1`; random seed 42; dataset SHA256 `2703c3ddac6ef7561156e135ffee11cc33d8fe455e5ed3467145b96fe4d45ead`.
- Model manifest source SHA256 entries match the locally available `Step3_Instrumented_Evaluation` Python files. Across all three models, fold partition hashes match for all 50 folds.
- The package contains combined fold summary, combined **tuning-only** curves, source audit checks, plots, table data and exact plotting/audit scripts.

## Validation

**84 of 84 automated checks passed** (`validation_checks.csv`), including per-model row/fold counts, test vs tuning partition identity, 50 folds and three scenarios, test-probability normalization, prediction-set size representation, held-out ROC-AUC/AUPRC/Brier recalculated independently from per-observation labels/probabilities, conformal coverage/failure-class coverage/set size recalculated from prediction sets, cost arithmetic, retained/deferral identity, selected-tau tuning-cost reconciliation, cross-model split hashes, and execution-source file hashes.

These checks verify **internal consistency and source linkage**, not independent retraining. They do not establish temporal validity, real-world savings, or class-conditional conformal guarantees.

## Corrected results: 50 held-out folds (mean per fold)

The numbers below are computed from `corrected_all_models_50fold_summary.csv` filtered to `cost_scenario=20_1_2` and `partition=test`. Ranking and conformal metrics are the same across cost scenarios for each model/fold.

| Model | AUROC | AUPRC | ECE | Marginal conformal coverage | Failure-class coverage | Retained fraction | Cost/sample at (20,1,2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.94600 | 0.68131 | 0.00814 | 0.92836 | 0.27901 | 0.93429 | 0.24124 |
| XGBoost | 0.95572 | 0.68067 | 0.00842 | 0.92586 | 0.26545 | 0.93218 | 0.25589 |
| RUSBoost | 0.95535 | 0.55666 | 0.00855 | 0.91735 | 0.09909 | 0.92277 | 0.24873 |

**Important:** Corrected RUSBoost AUROC and AUPRC differ substantially from the prior thesis version, as do its costs and coverage. The thesis abstract, tables, discussions and conclusions MUST be reconciled with these new numbers before publication. No old and new experimental metrics should be mixed.

All 450 selected policy taus are **0.50**, the bottom of the candidate grid. The held-out prediction files show empty conformal sets and singleton sets, with no two-label sets; the deferred fractions are respectively 6.571%, 6.782% and 7.723% for RF, XGB and RUS. This is an observed property of the executed implementation, not evidence that the method would generalize to other datasets.

## Generated figures (all PDF and PNG)

| Figure | Partition | Input files | Intended placement | Suggested caption |
|---|---|---|---|---|
| `heldout_auroc` | held-out test | per-fold summary, `roc_auc` | Chapter 4 predictive performance | Mean held-out AUROC over 50 overlapping stratified folds; threshold-independent and identical across cost scenarios. |
| `heldout_auprc` | held-out test | per-fold summary, `pr_auc` | Chapter 4 predictive performance | Mean held-out AUPRC over 50 overlapping stratified folds; threshold-independent and identical across cost scenarios. |
| `heldout_ece` | held-out test | per-fold summary, `ece` | Chapter 4 probability calibration | Mean held-out expected calibration error computed using corrected bin boundary handling. |
| `heldout_conformal_coverage` | held-out test | per-fold summary, `conformal_coverage`, `failure_class_coverage` | Chapter 4 conformal uncertainty | Held-out marginal and failure-class conformal coverage at alpha=0.10; dashed 90% line indicates nominal marginal target, not a class-conditional guarantee. |
| `heldout_cost_scenarios` | held-out test | per-fold summary, `best_cost_per_sample`, `C_FN`, `C_FP`, `C_DEF` | Chapter 4 cost analysis; replace rather than duplicate old plot | Mean held-out cost per sample for cost scenarios (C_FN,C_FP,C_DEF)=(10,1,1), (20,1,2), and (30,1,5), with policy selected on disjoint tuning partitions. |
| `tuning_risk_coverage` | **policy tuning only** | tuning-only curves, `coverage`, `retained_error` | Chapter 4 policy tuning (not test performance) | Mean risk–coverage sweep on policy-tuning data for scenario (20,1,2); the curves are **not** independent held-out performance estimates. |
| `heldout_roc_curves` | held-out test | per-observation `y_true`, `p_failure` | Chapter 4 predictive performance | Mean of foldwise held-out ROC curves over 50 overlapping stratified folds; foldwise interpolation is descriptive, not an independent-sample uncertainty interval. |
| `heldout_pr_curves` | held-out test | per-observation `y_true`, `p_failure` | Chapter 4 predictive performance | Mean of foldwise held-out precision–recall curves over 50 overlapping stratified folds; foldwise interpolation is descriptive. |
| `heldout_reliability` | held-out test | per-observation `y_true`, `p_failure` | Chapter 4 probability calibration | Held-out reliability diagrams with 10 equal-width probability bins; plotted bin values aggregate fold-level records descriptively and repeated observations are not independent. |

`tables/heldout_selected_policy_confusion_by_fold.csv` contains the six counts TN, FP, FN, TP, deferred negative and deferred positive, reconstructed for each fold from `heldout_predictions.csv`. These agree with the fold-summary false-positive/false-negative/deferred totals in the spot-checked fold. **Do not** depict a standard 2×2 confusion matrix that hides deferrals.

## Scientific cautions and remaining work

1. The underlying AI4I2020 dataset is synthetic; no temporal or machine-group validation has been performed.
2. Marginal coverage does not imply class-conditional coverage. Failure-class coverage is particularly poor, including 9.9% for RUSBoost.
3. Cost values are hypothetical penalties, not measured savings. All reported scenarios must be named explicitly.
4. The 50 repeated folds overlap; error bars or statistical tests must not treat them as independent experiments.
5. The ROC and PR curves are foldwise interpolated averages. Do not infer their area by integrating the plotted average curve; use the per-fold AUROC/AUPRC metrics in the summary.
6. The selected tau=0.50 means the confidence gate is not a meaningful additional restriction in this experiment. Deferral is dominated by conformal-set non-singletons (here, empty sets). Do not overclaim cost-aware tau adaptation.
7. LR/DT matched baselines, ablation studies, safety-disagreement reruns, and independent external validation are not included in this completed three-model run. They cannot be claimed as new findings.
8. Check that the model/configuration/dataset hashes and run ID are copied into the final reproducibility appendix. Audit the actual code's conformal-score and decision-rule semantics before final publication.

## Step 3 checklist

- DONE: full 3-model corrected run, 50 folds each; 300,000 per-observation held-out prediction records; 450 held-out scenario summaries; 45,000 tuning-only curve records.
- DONE: 84 validation checks, traceability hashes, 9 draft figures, per-fold deferral-aware confusion table, plotting and audit scripts.
- OPEN: optional matched baselines/ablations; final review of conformal score and decision rule; figure placement and full manuscript numerical reconciliation.
- NEEDED FROM USER: approve the corrected result set and decide whether matched LR/DT baselines are required before moving to Step 4.

**STOP at Step 3: no thesis files modified, no LaTeX compilation attempted.**
