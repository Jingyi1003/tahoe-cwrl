# Drug-specific residual prediction (paper Table 2)

This experiment uses the same 94 drugs, 4,514 matched conditions, 49 cell lines, 62,710 genes, five drug-grouped folds and paired seeds (42, 43, 44) as the main comparison. These drugs have been examined in prior analyses.

The offset is estimated independently for each plate and cell line using only the observed training-drug residuals in each fold. After subtracting it, we center again over the matched cell lines of each drug. We train on the two-plate mean of the adjusted labels and also evaluate the same predictions against each adjusted plate separately. Zero on the adjusted mean is equivalent to the main analysis's training mean plus cell-line offset baseline in residual MSE.

- Zero predicts zero adjusted residuals.
- Ridge fits one linear kernel ridge model with an unpenalized intercept per cell line, using training-standardized fingerprints and log dose. We choose one penalty per fold on validation drugs from the grid 0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6 and center predictions across matched cell lines.
- MLP and CWRL train the original 32-unit tanh residual head from random initialization. The centered prediction uses fingerprints, log dose and cell-line identity. CWRL recomputes two positive cross-plate covariance directions from the adjusted training labels. The auxiliary weight is 1e-6. Both models use Adam (learning rate 0.003), whole-drug updates, validation adjusted MSE, patience 10 and a cap of 100 epochs.

| File | Contents |
| --- | --- |
| [summary.csv](summary.csv) | Unscaled MSE, paired differences, relative improvements, drug wins and conditional 95% bootstrap intervals for the mean label and individual plates |
| [by_drug.csv](by_drug.csv) | Per-drug, seed-averaged errors for all three targets and paired differences |
| [by_seed.csv](by_seed.csv) | Individual fold, drug, model and seed scores with selected epochs |
| [by_fold.csv](by_fold.csv) | Equal-weight drug means by outer fold |
| [audit.csv](audit.csv) | Coverage, centering and numerical equivalence to the original offset baseline |
| MLP*, CWRL*, Ridge*, zero* | Original per-fold scores and model-selection histories |
| [paired.pdf](paired.pdf) | Paired drug comparison against zero on the adjusted mean label |

The unit of aggregation is the drug. We average within each drug over its matched lines and genes, then average seed-specific errors before averaging drugs equally. The `mean` target is the MSE against the mean of the two adjusted plate labels. `delta_mse` is model minus reference (negative favors the model). `reduction_pct` is the percentage reduction relative to the reference mean MSE. The 95% intervals use 20,000 paired drug-bootstrap draws (seed 2026), conditional on the fitted models. The two plates and the three seeds are repeated measurements, rather than independent drugs.

## Table 2 results

| Model | Mean-target residual MSE (×10⁻⁴) | Improvement vs. zero (%) | Drug wins |
| --- | ---: | ---: | ---: |
| Zero | 1.990 | — | — |
| Cell-line-specific ridge | 1.989 | +0.035 | 54/94 |
| MLP | 1.990 | −0.003 | 18/94 |
| MLP + CWRL | 1.990 | −0.003 | 18/94 |

The ridge improvement is small and its paired interval includes zero. Neither neural model improves the average error relative to zero. CWRL and MLP are nearly identical under this configuration. See the full precision CSVs for comparisons.

Reproduction commands are in the [main README](../../README.md#drug-specific-residual-prediction). The intermediate labels and features can be rebuilt from the pinned official aggregate store and are excluded from Git.
