# Experiment configurations

Each JSON file defines the training budget, learning rate, paired initialization seed, model weights, and exact drug lists. Run Baseline and CWRL together with the same file to keep the split, initialization, and batch order matched.

| Config | Use |
| --- | --- |
| [`full-learning-curves-v1.json`](full-learning-curves-v1.json) | Original 58/18/18 drug split, seed 42, fixed 60 epochs, final checkpoint. |
| [`early-stopping-v1.json`](early-stopping-v1.json) | Same split and seed, up to 100 epochs, patience 10, checkpoint selected by validation residual MSE. |
| [`drug-cv-v1/`](drug-cv-v1/) | Fifteen configs for five outer drug folds and three paired seeds per fold. Each run saves separate checkpoints for validation response MSE and validation residual MSE. |

In `splits`, `train` updates parameters, `val` determines checkpoint selection, and `test` is held out for scoring. The splits list drugs, so all conditions for one drug stay together. In five-fold experiments, its test membership is held fixed across seeds.

`rank` is the number of cross-plate directions for CWRL. The entries under `weights` are loss coefficients `lambda`. A coefficient of zero yields the Baseline. `epochs` is the cap. When two `selection_metrics` are present, training stops after both metrics have gone `patience` epochs without an improvement or the cap is reached.
