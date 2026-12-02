# Reproducibility and environment status

## What this archive verifies

The authoritative thesis experiment (`corrected_protocol_full_v1`) includes saved fold-level metrics, per-observation held-out predictions, model manifests, partition hashes and source-code hashes. The final thesis release also includes figure inputs and a plotting script (`thesis/source/results/step3/make_step3.py`). The release records internal validation checks but does **not** establish an independent model-training reproduction.

## What cannot currently be claimed

The repository's present `repeated_cv/` code has **not** been verified as byte-identical to the execution source identified in the thesis manifests. Two inspected helper/builder files have different SHA-256 hashes, and the thesis runner is recorded under another filename. Therefore the available code should not be advertised as a turnkey reproduction of the final thesis numbers. Existing `configs/` files are archived settings, not verified immutable run-time configuration snapshots. Some notebooks reference intermediate prediction CSVs that are not tracked in this repository.

## Available materials

- **Primary experiment outputs:** `thesis/source/results/step3/`.
- **Matched supplementary outputs:** `thesis/source/results/step4_matched/`.
- **Current implementation:** `repeated_cv/`, `Scripts/`, `configs/`, root notebooks.
- **Existing separate run:** `results/` and `corrected_repeated_cv_results/`.
- **Single-run policy comparison:** `corrected_policy_outputs/`.
- **Dataset:** `Data_file/ai4i2020.csv`; attribution in `docs/DATA_ATTRIBUTION.md`.
- **Environment:** root `requirements.txt` describes the available repository code environment; thesis manifests separately record versions used for the authoritative experiment. They should not be assumed identical.

## Manuscript compilation

From `thesis/source/`, with a LaTeX distribution providing `pdflatex` and `biber`:

```sh
pdflatex -interaction=nonstopmode -halt-on-error CSP_CAD_Thesis.tex
biber CSP_CAD_Thesis
pdflatex -interaction=nonstopmode -halt-on-error CSP_CAD_Thesis.tex
pdflatex -interaction=nonstopmode -halt-on-error CSP_CAD_Thesis.tex
```

The bundled compiled PDF is the authoritative deliverable. Compilation depends on locally installed LaTeX packages and has not been rerun as part of this repository alignment batch.

## Integrity checks

`docs/THESIS_PACKAGE_SHA256SUMS.txt` is an unmodified checksum record for the original Step 7 delivery paths. The implementation batch also supplies a `FILE_MAPPING.csv` with original ZIP paths, destination paths and hashes for every verbatim copy. The repository root `SHA256SUMS.txt` remains an earlier, noncomprehensive checksum list until a later approved update.

**No research notebook or model-training code is executed by the batch preparation or validation.**
