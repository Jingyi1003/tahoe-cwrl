# Experiment results

These files are derived summaries from the pinned, official Tahoe dataset. The predecessor fixed held-out split and the grouped cross-validation split answer different questions and should be reported separately.

| Files | Contents |
| --- | --- |
| `drug_cv_summary.json`, `drug_cv_out_of_fold.csv`, `drug_cv_splits.json` | Five outer drug folds and three paired seeds per fold. Summary includes paired drug bootstrap intervals. The CSV has one row per drug–dose, fold, model, seed, checkpoint selection metric, and plate target. |
| `seed_robustness.json`, `seed_robustness_runs.csv`, `seed_robustness_per_drug.csv` | Fixed 60-epoch Baseline and weak CWRL on the original drug split for five paired seeds. |
| `early_stopping_five_seeds.json`, `early_stopping_five_seeds.csv` | Same five seeds and original drug split, comparing validation-residual early stopping with fixed 60-epoch checkpoints. |
| `rq2_metrics.json`, `rq2_by_drug.csv` | G2/M expression-score evaluation for the original Baseline, PCA, and CWRL. The JSON also records the matched gene symbols and IDs. |
| `cwrl_weight_ablation.json` | Original validation-only weight sweep with rank fixed to two. |
| `cwrl_weight_test.json`, `cwrl_weight_test_by_drug.csv` | Held-out reevaluation of the validation-selected weak CWRL and zero-weight control on the original split. |

The local `runs/` directory links to full logs, checkpoints, and the biology export on the training machine. Those local files are excluded from Git. Use `runs/biology-detailed-v2/prediction_index.csv` to find the detailed gene-level Parquet files on that machine.

## Which table should I use?

Start with [the fold summary](drug_cv_summary.json) for a concise comparison covering all 94 drugs. For plots that show variation by drug, seed, or plate, use [the out-of-fold CSV](drug_cv_out_of_fold.csv). Use the original-split seed and early-stopping reports when reproducing those individual experiments.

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
