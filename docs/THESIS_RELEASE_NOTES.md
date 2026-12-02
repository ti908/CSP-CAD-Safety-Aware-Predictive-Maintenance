# Final delivery — CSP-CAD master's thesis

## Release basis
Approved Step 6 audited manuscript. Official university submission date retained as **August 7, 2026**, by explicit author instruction. The date is an institutional submission date and is not a claim that all analyses were performed before that date.

## Contents
- `CSP_CAD_Final_Thesis.pdf`: audited 54-page review PDF.
- `CSP_CAD_Thesis_LaTeX/`: editable thesis source (`CSP_CAD_Thesis.tex`), `references.bib`, figures, source-derived experimental CSVs, manifests, and a matching compiled PDF.
- `STEP7_CHANGE_LOG_AND_OPEN_ISSUES.md`: this report.
- `SHA256SUMS.txt`: checksums for all delivered files other than the checksum file itself.

## Change log across approved steps
1. Inventoried earlier manuscript and experimental artifacts; classified original material for reuse, regeneration, or removal.
2. Regenerated and validated corrected repeated stratified CV evaluation (three models, 50 outer folds each, three hypothetical cost tuples), maintaining distinct training, probability-calibration, conformal-calibration, policy-tuning and independent test partitions.
3. Integrated corrected classifier, conformal, cost, and coverage results and graphics into the manuscript.
4. Added matched safety-constrained disagreement-resolution evaluation using tuning-only action selection and held-out assessment; summarized all three cost tuples and both recall targets.
5. Consolidated redundant main-text graphics, moved secondary diagnostics to an appendix, and shortened overflowing front-matter captions without changing full scientific captions.
6. Removed revision-history framing, renamed thesis/bibliography source, and audited numerical tables, source references, and document layout.
7. Repaired the LaTeX `\tau=0.50` rendering issue and retained the official submission date. This final delivery is a packaging operation; no scientific results were altered after the approved Step 6 audit.

## Verification inherited from Step 6
- 54 PDF pages; no fatal LaTeX errors, undefined references, or overfull boxes in audited build.
- Main classifier (3 rows), conformal (3 rows), cost (9 rows), and matched disagreement (18 rows) numerical tables checked against bundled CSV summaries.
- Source figure paths, LaTeX labels, and cited bibliography keys checked internally.
- Original archives not overwritten.

## Open issues and qualifications
- **Bibliographic metadata and scientific source attribution were not independently verified against publishers.** Resolving LaTeX citation keys does not establish accuracy of DOI, bibliographic metadata, or interpretation of source papers.
- Some front-matter list captions wrap across lines without overfull warnings; optional editorial refinement only.
- AI4I is a synthetic benchmark; results are not external industrial validation. No temporal/machine-group holdout validation was performed.
- The 50 outer test folds overlap across repeats; fold-level variability is descriptive, not independent confidence intervals.
- Marginal conformal coverage is not a failure-class coverage or held-out recall guarantee. Failure-class coverage was substantially lower.
- Cost tuples are hypothetical and jointly varied, not empirically validated maintenance costs or single-factor sensitivity experiments.
- Matched disagreement action selection frequently fell back to baseline due to tuning infeasibility; no consistent cost improvement or recall guarantee was established.
- Earlier logistic regression/decision tree baselines and statistical significance tests were not regenerated under the matched corrected protocol and are not claimed.
- The title-page date is the university's official submission date as directed by the author; the included analyses reflect later work. Verify institutional requirements if submitting this updated text as a formally dated document.
- No independent model-training rerun was performed during final packaging; numerical checks relied on bundled verified experiment outputs.

## Build instructions
From the `CSP_CAD_Thesis_LaTeX` directory, run:

```
pdflatex -interaction=nonstopmode -halt-on-error CSP_CAD_Thesis.tex
biber CSP_CAD_Thesis
pdflatex -interaction=nonstopmode -halt-on-error CSP_CAD_Thesis.tex
pdflatex -interaction=nonstopmode -halt-on-error CSP_CAD_Thesis.tex
```
