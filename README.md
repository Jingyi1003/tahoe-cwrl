# Tahoe-100M: cell-cycle state, control noise, and cross-plate training (CWRL)

This repository holds the code, configs and result tables for our course project on Tahoe-100M plates 6 and 14. Some drugs were measured on both plates, which gives two independent responses for the same drug, dose and cell line. We use these replicate measurements to ask two questions.

- **RQ1.** Does the baseline cell-cycle composition of a cell line (the share of its DMSO cells in G2/M) shape how it responds to drugs?
- **RQ2.** Does a training loss that rewards agreement between the two plates (CWRL, Cross-Well Reproducible Residual Learning) help a neural network predict responses to drugs it has never seen?

## Main findings

1. Cell lines with more G2/M cells lose more G2/M and MYC/E2F expression and gain more interferon expression under almost every drug. The mean association persists across plates and is largely shared across drugs. Sixteen drugs (for example docetaxel and idarubicin) meet the cross-plate drug-specific association criterion.
2. A model that only adds a per-cell-line offset to the training mean beats the neural network on all 94 held-out drugs. The offset may contain both biology and shared DMSO control noise. It helps on the plate it was estimated on and barely helps on the other plate.
3. After removing offsets estimated only from training drugs, neither neural model improves on zero prediction; cell-line-specific ridge reduces MSE by only 0.035%. See [Table 2 results](results/drug_specific/README.md).
4. CWRL does not improve on the plain neural network. A gain seen with one seed disappeared under five-fold drug cross-validation, and models trained on one plate and scored on the other show no gain either.

The paper itself is on Overleaf. All of its numbers and figures come from the tables in [`results/`](results/README.md).

## If you only want to look at the results

You do not need to download Tahoe-100M or train anything for this. Every number in the paper is in a CSV or JSON file under `results/`, and the [results guide](results/README.md) explains each file and its columns. The most useful ones are listed below.

| Question | File |
| --- | --- |
| How do the neural models compare with simple baselines on held-out drugs? | `results/analysis/simple_baselines_out_of_fold.csv` and `results/drug_cv_out_of_fold.csv` |
| Can models predict drug-specific residuals after offset removal? | [Drug-specific results](results/drug_specific/README.md) |
| What happens when a model is trained on one plate and scored on the other? | `results/cross-plate-v1/train-plate6/` and `results/cross-plate-v1/train-plate14/` |
| What fraction of each cell line's DMSO cells is in G2/M? | `results/analysis/cell_cycle_fractions.csv` |
| How does the G2/M share relate to each drug's response, per gene set? | `results/analysis/cell_cycle_by_drug_and_set.csv` |
| How large and how stable is each cell line's offset? | `results/analysis/cell_line_offsets.csv` |

To redraw the paper figures you only need Python with a few plotting packages and one small metadata file from Tahoe-100M.

```sh
python3.11 -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy matplotlib pyarrow
mkdir -p input
curl -fL https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/cell_line_metadata.parquet \
  -o input/cell_line_metadata.parquet
python -m analysis.paper_figures --cell-line-metadata input/cell_line_metadata.parquet --out figures
```

This writes `Figure1` to `Figure3` and `FigureS1` to `FigureS3` (PDF and PNG) into `figures/`. The code is in `analysis/paper_figures.py`.

## Terms used throughout

| Term | Meaning |
| --- | --- |
| Paired condition | One drug, one dose and one cell line with enough cells on both plates. There are 4,514 of them (49 cell lines, 94 drugs, one dose per drug). |
| Response | Mean expression of treated cells minus mean expression of DMSO cells of the same cell line on the same plate, in units of `log1p(CP10K)`. |
| Residual | The response minus the average response of the same drug over all its cell lines. It is the part that is specific to the cell line. |
| Offset | A cell line's average residual over all drugs on one plate. It does not depend on the drug. |
| Drug-specific part | The residual minus the offset. |
| Same-plate / cross-plate | Whether two quantities (for example the G2/M share and the response, or the training target and the test target) come from the same plate or from different plates. |

## Start here (training and the full pipeline)

The rest of this README is for rerunning the experiments from the raw data. The prediction question is how a drug at a given dose changes gene expression in a given cell line. The model takes a chemical fingerprint, the dose, and the cell-line identity. It outputs one predicted expression change per gene. The Baseline fits the mean of the two observed plate responses. CWRL fits the same target and adds a loss on two cross-plate residual directions learned from training data. This repo trains the Baseline and weak CWRL from random initialization.

**480 files → about 13.49 million cells → 4,514 paired conditions.** A paired condition is one drug, one dose, and one cell line with usable measurements on both plates. The 4,514 conditions cover 49 cell lines and 94 drug–dose groups, with 62,710 gene outputs per condition. All conditions for a drug stay in the same split. There are 58 training drugs, 18 validation drugs, and 18 test drugs. The test split has previously been examined.

## Where to look

- To understand the workflow or reproduce training, start with this README and the [configuration guide](config/README.md).
- To read completed comparisons or make a summary plot, open the [results guide](results/README.md).
- On the training machine, open `runs/README.md` for the full logs, checkpoints, and biology exports. A fresh Git clone includes the code and summary tables. The commands below generate the local run files.

## File map

| File | Purpose |
| --- | --- |
| `README.md` | Explains the experiment, how to run it, and how to read the outputs. |
| [`results/`](results/README.md) | Shareable result summaries and per-drug tables from the completed experiments. |
| `runs/` (local only) | On the training machine, links to the full logs, checkpoints, and biology export. Git excludes this directory. |
| `.gitignore` | Keeps local data, weights, environments, caches, and run outputs out of Git. |
| `requirements.txt` | Pins the dependencies for collection, training, and export. |
| `requirements-tracking.txt` | Pins the optional W&B client for uploading metric history. |
| `config/full-learning-curves-v1.json` | Lists the exact drugs in each split and fixes the seed, learning rate, epochs, rank, and loss weights. |
| `config/early-stopping-v1.json` | Uses the same split and model settings with a 100-epoch cap and validation patience of 10. |
| `config/drug-cv-v1/` | Five outer drug folds with three seeds each. This is the main comparison in the paper. |
| `config/cross-plate-v1/` | The same folds, but each model is trained and its checkpoints are selected on one plate only. |
| `config/lambda-cv-v1/`, `config/random-projection-v1/` | The CWRL weight screen and a control with random instead of cross-plate directions. See the [configuration guide](config/README.md). |
| `cwrl/__init__.py` | Marks the Python package. |
| `cwrl/metadata.py` | Reads sample and drug annotations, converts doses to µM, and computes 1,024-bit Morgan fingerprints from official SMILES. |
| `cwrl/collect.py` | Streams official shards and stores expression sums, cell counts, and completed shard IDs in SQLite. |
| `cwrl/pairing.py` | Applies the cell-count thresholds and identifies the same drug, dose, and cell line across both plates. |
| `cwrl/model.py` | Builds response targets from the aggregates, computes cross-plate directions, and defines the two-head predictor. |
| `cwrl/train.py` | Trains both models from scratch, logs optimizer losses each step and train and validation metrics each epoch, and saves final checkpoints. |
| `cwrl/sync_metrics.py` | Sends completed metric histories to the W&B project named on the command line. |
| `cwrl/evaluate_cv.py` | Scores the two validation-selected checkpoints on each outer fold and aggregates scores by drug. |
| `cwrl/export_run_predictions.py` | Writes one signed validation prediction table per model run. |
| `cwrl/export.py` | Exports held-out predictions, plate observations, signed errors, and per-drug–dose metrics. |
| `analysis/` | Baselines, control-offset diagnostics, seed and power analysis, CWRL-direction interpretation, figures, and the scripts behind the seed and early-stopping tables. See [Workshop analyses](#workshop-analyses). |
| `analysis/legacy/` | Scripts behind `results/legacy/`, kept verbatim. They need the earlier `cwrl.train_full` module and do not run from this checkout. |
| `examples/plot_condition.R` | Plots observed versus predicted values for a drug, dose, and cell line. |

## Environment

Python 3.11. The requirements pin the versions used with Apple MPS. Create a virtual environment outside the checkout if you want a source-only directory.

```sh
python3.11 -m venv /path/to/tahoe-venv
/path/to/tahoe-venv/bin/python -m pip install -r requirements.txt
/path/to/tahoe-venv/bin/python -m pip check
```

## Data

The official dataset is [tahoebio/Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M), revision `349e2a55f5538a3e73b32a06c6bdd8e9e87011e8`. The input directory must contain official `sample_metadata.parquet`, `drug_metadata.parquet`, and `gene_metadata.parquet` from that revision's `metadata/` directory. The data store is the SQLite aggregate generated by `cwrl.collect`. You can reuse a store from the same revision or reproduce it as follows.

```sh
base=https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8
mkdir -p input runs
for table in sample_metadata drug_metadata gene_metadata cell_line_metadata; do
  curl -fL "$base/metadata/$table.parquet" -o "input/$table.parquet"
done
python -m cwrl.collect --inputs input --store runs/aggregates.sqlite
```

### From official cells to training rows

1. **Read the official shards.** Shards are pieces of the raw expression dataset. This experiment reads shard numbers `00446–00704` and `02560–02780`. The sample table maps each well to its plate, drug, and dose. The expression shard supplies each cell's line ID and sparse gene counts.
2. **Normalize each cell.** Exclude the leading special token from the library total. For each gene, compute `log1p(10,000 × gene count / total gene count for that cell)`. Unlisted genes have zero count. Skip cells with a missing line or zero gene counts.
3. **Aggregate by experimental condition.** Add those normalized values and count cells for each plate × drug × dose × cell-line group. Store per-gene sums and cell counts in SQLite. Dividing the sums by the cell count yields the mean normalized expression for the group. The collector commits the aggregate updates and the shard completion record together, then clears temporary downloads.
4. **Subtract the controls on each plate.** For each treatment group, subtract the mean expression of zero-dose DMSO (`DMSO_TF`) from the same plate and cell line. Available DMSO wells for that plate and cell line are pooled at the cell level. For illustration, if a gene's mean is 1.20 in treatment and 0.90 in DMSO, its response is +0.30 in units of mean `log1p(CP10K)`.
5. **Pair the plates.** Keep the same drug, dose, and cell line only when both plates have at least 20 treatment cells and at least 20 control cells. A drug–dose group must have at least two retained cell lines. This produces two observed response vectors per paired condition.
6. **Make the labels.** Average the two plate responses for the main training target. To measure cell-line-specific response, subtract the mean response across the matched cell lines of that drug–dose group on each plate. These separate plate residuals are used to estimate CWRL directions from training drugs only.

The SQLite store contains aggregates and shard IDs. A completed store can be reused for fresh training. The training command always starts both models from new parameters and writes the SHA-256 of the supplied store to its run manifest.

## Train

Run the commands from this checkout using the activated environment. The output directory must be new. The manifest records the data store hash, drug split, and software versions.

```sh
python -m cwrl.train --inputs input --store runs/aggregates.sqlite \
  --config config/full-learning-curves-v1.json --out runs/learning-curves-v1 --device mps
```

Use `--device cpu` or `--device cuda` where appropriate. The inputs are a 1,024-bit radius-2 Morgan fingerprint from canonical SMILES, `log1p` dose in µM, and a cell-line indicator. A shared head predicts the common response and a second head predicts cell-line differences. The latter is centered within each drug–dose group. The fit uses the mean of the two plates. CWRL additionally supervises the residual in two directions estimated from paired training data. An epoch metric measures the post-update model across the full named split. Epoch metrics are averaged equally across drugs. Step histories record the optimized objective, its response and auxiliary terms, and the local drug and dose. Epoch metrics also record predicted and measured residual RMS. W&B sync sends the numeric step metrics and a validation table indexed by epoch and drug.

### Optional early-stopping comparison

Use `config/early-stopping-v1.json` and a new output directory to compare the same pair under early stopping. Each model saves the checkpoint whenever validation residual MSE reaches a new minimum. It stops after 10 consecutive epochs without a strict improvement or at the 100-epoch cap. The completion files record both the final executed epoch and the selected checkpoint epoch. Test measurements are scored only after checkpoint selection.

## Optional W&B sync

Install `requirements-tracking.txt` in your tracking environment. The command below sends epoch metrics and selected configuration to the destination you specify. Authenticate with W&B using its normal login flow.

```sh
python -m cwrl.sync_metrics --run-dir runs/learning-curves-v1 \
  --entity YOUR_ENTITY --project YOUR_PROJECT --group full-learning-curves-v2
```

Pass `--evaluation-dir runs/biology-export` after exporting if you also want W&B to receive the held-out drug–dose table and the per-gene error artifact. The artifact contains MSE and MAE by gene, model, and plate, along with inter-plate MSE.

## Export for biology analysis

```sh
python -m cwrl.export --inputs input --store runs/aggregates.sqlite \
  --run-dir runs/learning-curves-v1 --out runs/biology-export
```

Start with `prediction_index.csv` to find the Parquet file for a drug and dose. Each file has one row per Ensembl ID, a gene symbol, and columns named `<source>_<kind>__<Cellosaurus ID>`. Sources are `baseline`, `cwrl`, `plate6`, and `plate14`. Kinds are `response` (relative to DMSO) and `residual` (relative to the same drug–dose group mean). A column such as `cwrl_minus_plate6_response__CVCL_0001` contains signed prediction error. The units are differences of mean single-cell `log1p(CP10K)`. Columns named `<model>_vs_<plate>_<kind>_mse` and corresponding `_mae` columns give per-gene errors across the matched cell lines at that drug and dose. Square the signed error column for the squared error of one specific cell line. Use `drug_dose_metrics.csv` to compare each model and plate across conditions. The files contain expression predictions, not estimates of cell-cycle phase proportions.

For a quick check in R with the `arrow` package, pass one row from `prediction_index.csv` to the example script.

```sh
Rscript examples/plot_condition.R runs/biology-export "DRUG" DOSE_UM CELLOSAURUS_ID plot.png
```

## Five-fold drug cross-validation

The configs in `config/drug-cv-v1/` freeze five outer drug folds and three paired training seeds per fold. The outer folds are built from a shuffled drug list using a fixed split seed of 2026. Each outer fold also fixes one validation subset drawn from its non-test drugs. The same validation subset is reused across seeds and methods within the fold. Selection uses only that fold's validation drugs.

Pass one fold/seed config to `cwrl.train` and write it to a new directory. Both methods save one checkpoint selected for validation response MSE and one selected for validation residual MSE. Training stops when neither criterion has improved for 10 epochs or the 100-epoch cap is reached. The resulting checkpoint names end in `-response_mse.pt` and `-residual_mse.pt`. The fixed-split biology export command expects a single checkpoint per model. Evaluate the cross-validation checkpoints by their selection criterion and outer fold.

To evaluate all folds, place the run directories under a common path named as the config stems, for example `runs/drug-cv-v1/fold-1-seed-42`. Pass the official MSigDB Human Hallmark 2025.1 symbols GMT to the evaluator. It uses the G2/M checkpoint gene set and aligns its uniquely matched symbols to the Tahoe Ensembl axis.

```sh
for cfg in config/drug-cv-v1/*.json; do
  run_name=$(basename "$cfg" .json)
  python -m cwrl.train --inputs input --store runs/aggregates.sqlite \
    --config "$cfg" --out "runs/drug-cv-v1/$run_name" --device mps
done
python -m cwrl.evaluate_cv --inputs input --store runs/aggregates.sqlite \
  --runs runs/drug-cv-v1 --gmt /path/to/h.all.v2025.1.Hs.symbols.gmt --output runs/drug-cv-results
```

The cross-plate runs use the same two commands with `config/cross-plate-v1/train-plate6/` (or `train-plate14/`) and a run directory such as `runs/cross-plate-v1/train-plate6`. Their evaluator output is committed in `results/cross-plate-v1/`.

The evaluator verifies the split and checkpoint epoch against the saved history before scoring. Each drug is evaluated in exactly one outer fold. Scores are averaged across seeds within drug before averaging across drugs. Positive CWRL-minus-Baseline MSE differences favor Baseline. The paired drug bootstrap describes variation across drugs conditional on the fitted folds. This is an internal robustness comparison of settings developed on the same drug panel.

### Per-run signed predictions

Use the prediction-only exporter after training to keep one Parquet file per model run. It reads the saved checkpoint or checkpoints, scores only the run's internal validation drug split, and writes one row per drug, dose, cell line, and gene. The table contains signed predictions and the checkpoint-selection rule, with no observed response columns. Each Parquet row group is one drug, dose, and cell line. Use column filters when reading a large file.

```sh
python -m cwrl.export_run_predictions --inputs input --store runs/aggregates.sqlite \
  --out runs/validation-predictions --runs runs/drug-cv-v1/fold-1-seed-42
```

A positive prediction indicates higher expression relative to the matched DMSO control. A negative prediction indicates lower expression. The units are changes in mean single-cell `log1p(CP10K)`. When a run has two saved checkpoints, the output gives a separate prediction column for each selection criterion.

## Drug-specific residual prediction

Reproduce Table 2 from the same official aggregate store and frozen drug CV splits. Each model is trained on the two-plate mean after training-only offset removal and recentering. The cached labels require about 2.2 GiB of disk space. Use a fresh output directory for a complete rerun.

```sh
export VECLIB_MAXIMUM_THREADS=4
python -m analysis.drug_specific.prepare --store runs/aggregates.sqlite --inputs input --out runs/drug-specific-cache
python -m analysis.drug_specific.audit --cache runs/drug-specific-cache --out runs/drug-specific
python -m analysis.drug_specific.run --cache runs/drug-specific-cache --out runs/drug-specific
python -m analysis.drug_specific.ridge --cache runs/drug-specific-cache --out runs/drug-specific
python -m analysis.drug_specific.summarize --out runs/drug-specific
# Optional visualization (requires matplotlib)
python -m analysis.drug_specific.plot --out runs/drug-specific
```

The neural runs use CPU and the three paired seeds and can resume completed fold/seed jobs from their output CSVs. The headline estimates, per-drug and per-seed scores, selected epochs, ridge validation scores and offset audit are in [results/drug_specific/](results/drug_specific/README.md). The cache and regenerated results stay under ignored `runs/`.

## Workshop analyses

These scripts read a low-memory cache of paired responses, one array per drug–dose group, so they also run on a laptop. Build the cache once, then run the analyses from the repository root.

```sh
python -m analysis.groups --store runs/aggregates.sqlite --inputs input --out runs/groups
python -m analysis.baselines --groups runs/groups --splits results/drug_cv_splits.json --inputs input --out results/analysis
python -m analysis.control_offsets --groups runs/groups --splits results/drug_cv_splits.json --out results/analysis
python -m analysis.drug_signal --groups runs/groups --offsets_dir results/analysis --inputs input --out results/analysis
python -m analysis.directions --groups runs/groups --offsets_dir results/analysis --inputs input \
  --gmt /path/to/h.all.v2025.1.Hs.symbols.gmt --out results/analysis
python -m analysis.seed_power --out results/analysis
python -m analysis.cell_cycle --groups runs/groups --phases results/inputs/dmso_phase_counts.csv --inputs input \
  --gmt /path/to/h.all.v2025.1.Hs.symbols.gmt --out results/analysis
python -m analysis.figures --analysis results/analysis --out figures
python -m analysis.figures_rq1 --analysis results/analysis --out figures
python -m analysis.paper_figures --cell-line-metadata input/cell_line_metadata.parquet --out figures
```

`analysis.groups` applies the same pairing, thresholds and DMSO subtraction as `cwrl.model.load_conditions`. The baselines are fitted on each fold's train drugs only, the drugs the neural models update on, and are scored with the definitions in `cwrl.evaluate_cv`.

One thing to keep in mind when reading any of these comparisons. Every treated condition of a cell line on a plate subtracts the same pooled DMSO mean, so noise in that control estimate is shared by all drugs on the plate, test drugs included. `analysis.control_offsets` shows that a cell-line offset estimated on the same plate lowers test residual MSE by about a third, while the same offset estimated on the other plate barely helps. Same-plate scores therefore reward learning this shared control term. The `config/cross-plate-v1` runs train and select on one plate, so their score on the other plate is free of it.

`analysis.cell_cycle` asks whether a cell line's baseline cell-cycle composition predicts its response. The response subtracts the same DMSO pool from which the baseline fraction is counted, so every association is computed both within a plate and across plates, and for the full response as well as the part left after removing the drug-independent offset.

`analysis.paper_figures` draws Figures 1 to 3 and the appendix figures of the course paper (FigureS1 to S3) from the committed tables in `results/`. Each figure is drawn at its printed size, 5.5 in wide to match the ICLR text width, so the PDFs can be included with `width=\linewidth` and the fonts come out at 7 pt.

The early-stopping and seed tables in `results/` come from `analysis.evaluate_seeds`, `analysis.evaluate_early_stopping` and `analysis.aggregate_early_stopping`. Rebuilding `early_stopping_five_seeds.csv` from the per-seed outputs reproduces the committed file byte for byte, and the JSON summary agrees to floating-point rounding.
