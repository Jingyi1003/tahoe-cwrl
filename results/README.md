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
