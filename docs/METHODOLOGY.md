# Research methodology (final thesis summary)

**Source of record:** [`CSP_CAD_Thesis.tex`](../thesis/source/CSP_CAD_Thesis.tex) and the accompanying final [PDF](../thesis/CSP_CAD_Final_Thesis.pdf). This page summarizes rather than replaces the thesis definitions.

## Research setting

The study evaluates Conformal Selective Prediction with Cost-Aware Deferral (CSP-CAD) for binary machine-failure prediction on the synthetic UCI AI4I 2020 dataset (10,000 observations, approximately 3.39% failures). Inputs include operating temperatures, rotational speed, torque, tool wear and encoded product type. The evaluated classifiers are Random Forest, XGBoost and RUSBoost.

## Evaluation protocol

Repeated stratified cross-validation uses 5 folds × 10 repeats. Within each outer fold, disjoint partitions allocate 50% to model training, 10% to probability calibration, 10% to conformal calibration, 10% to policy tuning and 20% to independent testing. The held-out test partition is used to evaluate frozen policies, not to select their parameters. Test partitions overlap across repeats, so foldwise variation is descriptive.

## Uncertainty and decision policy

Model probability estimates are calibrated before conformal prediction sets are constructed at nominal miscoverage `alpha = 0.10`. A policy combines conformal set structure, confidence and a cost-aware decision rule to issue a retained prediction or defer. The decision cost distinguishes false negatives (`C_FN`), false positives (`C_FP`) and deferrals (`C_DEF`). Policy tuning considers `(10,1,1)`, `(20,1,2)` and `(30,1,5)`, with selection performed on tuning data only.

## Reported evaluation

The thesis reports held-out discrimination (AUROC, AUPRC), calibration, marginal and failure-class conformal coverage, prediction-set sizes, retained/deferral fractions, and costs per observation. It also examines disagreement-resolution actions under retained-recall targets. The matched supplementary extension uses tuning-only action selection followed by held-out evaluation; no consistent safety improvement was established.

## Interpretation boundaries

Nominal **marginal** conformal coverage is not a guarantee of failure-class coverage, retained recall, or operational safety. Cost tuples are hypothetical rather than observed industrial cost estimates. No temporal/machine-group holdout or external industrial validation is claimed. See the final thesis for equations, full tables, limitations and citations.
