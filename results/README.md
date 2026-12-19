# Experiment results

These files are derived summaries from the pinned, official Tahoe dataset. The predecessor fixed held-out split and the grouped cross-validation split answer different questions and should be reported separately.

| Files | Contents | Produced by |
| --- | --- | --- |
| `drug_cv_summary.json`, `drug_cv_out_of_fold.csv`, `drug_cv_splits.json` | Five outer drug folds and three paired seeds per fold. Summary includes paired drug bootstrap intervals. The CSV has one row per drug–dose, fold, model, seed, checkpoint selection metric, and plate target. | `cwrl.evaluate_cv` on `config/drug-cv-v1` runs |
| [`drug_specific/`](drug_specific/README.md) | Table 2: drug-specific prediction after training-only offset removal, with Zero, cell-line-specific ridge, MLP and CWRL; full per-drug and per-seed scores and paired intervals. | `analysis.drug_specific` |
| `seed_robustness.json`, `seed_robustness_runs.csv`, `seed_robustness_per_drug.csv` | Fixed 60-epoch Baseline and weak CWRL on the original drug split for five paired seeds. | `analysis.evaluate_seeds` |
| `early_stopping_five_seeds.json`, `early_stopping_five_seeds.csv` | Same five seeds and original drug split, comparing validation-residual early stopping with fixed 60-epoch checkpoints. | `analysis.evaluate_early_stopping` per seed, then `analysis.aggregate_early_stopping` |
| `cross-plate-v1/train-plate6/`, `cross-plate-v1/train-plate14/` | Same five drug folds and three seeds, but models are trained and checkpoint-selected on one plate's responses only; every target (plate6, plate14, plate_mean) is scored, so the other plate's score is free of the training plate's shared DMSO control noise. | `cwrl.evaluate_cv` on `config/cross-plate-v1` runs |
| `analysis/simple_baselines_out_of_fold.csv`, `analysis/replicate_by_drug.csv` | Zero, training-mean, additive (mean + cell-line offset) and fingerprint-ridge baselines on the drug-cv-v1 folds, fitted on train drugs only and scored like `drug_cv_out_of_fold.csv`; plate 6 vs plate 14 agreement per drug. | `analysis.baselines` |
| `analysis/cell_line_offsets.csv`, `analysis/offset_transfer_by_drug.csv` | Per-plate cell-line offsets, their stability, DMSO control cell counts, and how offsets transfer between plates on the drug-cv-v1 folds. | `analysis.control_offsets` |
| `analysis/drug_excess_signal.csv` | Reproducible drug-specific, cell-line-specific signal beyond the offset, with drug annotations. | `analysis.drug_signal` |
| `analysis/directions_report.json` | What the CWRL cross-plate directions load on (Hallmark scores, G2/M share, offset share, driving drugs). | `analysis.directions` |
| `analysis/seed_power.json` | Seed-level variance components, single-seed false-positive rate, seeds needed for 80% power. | `analysis.seed_power` |
| `analysis/cell_cycle_by_drug_and_set.csv`, `analysis/cell_cycle_offset_by_set.csv`, `analysis/cell_cycle_fractions.csv`, `analysis/g2m_response_by_condition.csv` | Baseline cell-cycle composition (DMSO G2M and S fractions per cell line and plate) against drug responses scored on Hallmark sets: per drug and set, same-plate and cross-plate correlations for the full response and the drug-specific part, plus the drug-independent offset. | `analysis.cell_cycle` |
| `inputs/dmso_phase_counts.csv` | Cells per cell-cycle phase (G1, S, G2M) in the DMSO wells of plates 6 and 14, by sample and cell line, counted from the Tahoe-100M cell-level phase annotations. Totals match the DMSO cell counts in the aggregate store for every cell line. The script that counted them was not kept. | earlier exploratory work |

`legacy/` holds results produced before the code was refactored into this package: the original weight sweep and its held-out reevaluation (`cwrl_weight_ablation.json`, `cwrl_weight_test*.{json,csv}`) and the G2/M evaluation with a PCA comparator (`rq2_*`). Their scripts are kept verbatim in `analysis/legacy/`, but they import the earlier `cwrl.train_full` module, which is not part of this repository, so they cannot be rerun from this checkout. Report them only as historical context.

The local `runs/` directory links to full logs, checkpoints, and the biology export on the training machine. Those local files are excluded from Git. Use `runs/biology-detailed-v2/prediction_index.csv` to find the detailed gene-level Parquet files on that machine.

## Which table should I use?

Start with [the fold summary](drug_cv_summary.json) for a concise comparison covering all 94 drugs. To compare against simple baselines, use `analysis/simple_baselines_out_of_fold.csv`, which has the same fold, drug and target columns. For plots that show variation by drug, seed, or plate, use [the out-of-fold CSV](drug_cv_out_of_fold.csv). Use the original-split seed and early-stopping reports when reproducing those individual experiments.

### Out-of-fold CSV columns

| Column | Meaning |
| --- | --- |
| `fold`, `seed` | Outer drug split and paired training initialization. A drug has one outer fold and three seeds. |
| `drug`, `dose_um`, `matched_lines` | Drug name, dose in µM, and number of matched cell lines contributing to the score. |
| `model` | Baseline or CWRL. |
| `selected_on` | Validation metric used to select the checkpoint. Filter to a single criterion before comparing models. |
| `checkpoint_epoch`, `epochs_run` | Saved model epoch and total number of epochs executed. |
| `target` | Plate 6, Plate 14, or the mean of the two plate responses. |
| `response_mse`, `residual_mse`, `g2m_mse` | Squared error for full expression response, centered cell-line response, and the G2/M expression score, respectively. Lower is better. |

For a drug-equal summary, select one checkpoint criterion and target, average seeds within each drug and model, and then average across drugs. The three seed rows for a drug are repeated fits on the same drug. They do not count as three independent observations.

To plot individual genes, use the local biology export described in the [main README](../README.md#export-for-biology-analysis). The summary CSV reports error metrics. The biology Parquet files provide the prediction and observation values needed for gene-level plots.
