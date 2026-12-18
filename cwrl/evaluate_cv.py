"""Score validation-selected checkpoints on each outer fold and aggregate by drug."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .model import ResponseModel, batch, load_conditions
from .train import sha256


def load_mask(path, genes, metadata):
    fields, = [line.split("\t") for line in path.read_text().splitlines()
               if line.split("\t", 1)[0] == "HALLMARK_G2M_CHECKPOINT"]
    ids = set(genes)
    aliases = defaultdict(set)
    for row in pq.read_table(metadata, columns=["ensembl_id", "gene_symbol"]).to_pylist():
        if row["ensembl_id"] in ids:
            aliases[row["gene_symbol"]].add(row["ensembl_id"])
    selected = {next(iter(aliases[name])) for name in fields[2:] if len(aliases[name]) == 1}
    mask = np.isin(genes, list(selected))
    if mask.sum() != 199:
        raise ValueError(f"Expected 199 matched G2/M genes; got {mask.sum()}")
    return mask


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean_square(a, b):
    return (a - b).square().mean(dim=(-2, -1))


@torch.inference_mode()
def run(inputs, database, runs, gmt, output):
    data, vocab, genes, _ = load_conditions(database, inputs)
    digest = sha256(database)
    mask = torch.from_numpy(load_mask(gmt, genes, inputs / "gene_metadata.parquet"))
    folds = {}
    result = []
    device = torch.device("cpu")
    identity = torch.eye(len(vocab))
    for fold in range(1, 6):
        for seed in (42, 43, 44):
            directory = runs / f"fold-{fold}-seed-{seed}"
            manifest = json.loads((directory / "manifest.json").read_text())
            splits = {key:set(value) for key,value in manifest["splits"].items()}
            if manifest["aggregate_sha256"] != digest or manifest["outer_fold"] != fold or manifest["seed"] != seed:
                raise ValueError(f"Mismatched manifest for {directory.name}")
            if sum(map(len, splits.values())) != 94 or len(set.union(*splits.values())) != 94:
                raise ValueError(f"Invalid drug split for {directory.name}")
            if fold in folds and folds[fold] != manifest["splits"]:
                raise ValueError("Drug split changed across seeds")
            folds[fold] = manifest["splits"]
            holdout = [item for item in data if item.drug in splits["test"]]
            if {item.drug for item in holdout} != splits["test"]:
                raise ValueError("Incomplete test cohort")
            for method, weight in manifest["weights"].items():
                completion = json.loads((directory / f"{method}-completion.json").read_text())
                history = [json.loads(line) for line in (directory / f"{method}.jsonl").read_text().splitlines()]
                if len(history) != completion["epochs_run"]:
                    raise ValueError("Incomplete epoch history")
                for criterion in manifest["selection_metrics"]:
                    chosen = min(history, key=lambda entry:entry[f"val/{criterion}"])
                    path = directory / f"{method}-{criterion}.pt"
                    record = torch.load(path, map_location="cpu", weights_only=True)
                    if (record["genes"] != genes or record["cell_lines"] != vocab or record["lambda"] != weight
                            or record["checkpoint_epoch"] != chosen["epoch"]
                            or chosen["epoch"] != completion["checkpoint_epochs"][criterion]):
                        raise ValueError(f"Wrong checkpoint in {path}")
                    model = ResponseModel(len(holdout[0].features), len(vocab), len(genes))
                    model.load_state_dict(record["state_dict"])
                    model.eval()
                    for item in holdout:
                        features, cells, plates = batch(item, identity, device)
                        prediction, residual = model(features, cells)
                        response_truth = torch.cat((plates, plates.mean(dim=0, keepdim=True)))
                        residual_truth = response_truth - response_truth.mean(dim=1, keepdim=True)
                        g2m_target = response_truth[..., mask].mean(dim=-1, keepdim=True)
                        g2m_pred = prediction[..., mask].mean(dim=-1, keepdim=True)
                        full = mean_square(prediction, response_truth).tolist()
                        specific = mean_square(residual, residual_truth).tolist()
                        g2m_scores = mean_square(g2m_pred, g2m_target).tolist()
                        for target, a, b, c in zip(("plate6", "plate14", "plate_mean"), full, specific, g2m_scores):
                            result.append(dict(fold=fold, seed=seed,
                                               train_target=manifest.get("train_target", "mean"),
                                               projection=manifest.get("projection", "cross_plate"),
                                               drug=item.drug, dose_um=item.dose,
                                               matched_lines=len(cells), model=method, selected_on=criterion,
                                               checkpoint_epoch=chosen["epoch"], epochs_run=len(history),
                                               target=target, response_mse=a, residual_mse=b, g2m_mse=c))
            print(f"Scored fold {fold}, seed {seed}", flush=True)
    test_names = [drug for split in folds.values() for drug in split["test"]]
    if len(test_names) != len(set(test_names)) or set(test_names) != {item.drug for item in data}:
        raise ValueError("The outer folds must test every drug exactly once")
    output.mkdir(exist_ok=True)
    write_csv(output / "drug_cv_out_of_fold.csv", result)
    (output / "drug_cv_splits.json").write_text(json.dumps(folds, indent=2)+"\n")
    rows = []
    draws = np.random.default_rng(42).integers(94, size=(20000,94))
    for criterion, target, metric in (
        (criterion, target, metric)
        for criterion in ("response_mse","residual_mse")
        for target in ("plate6","plate14","plate_mean")
        for metric in ("response_mse","residual_mse","g2m_mse")
    ):
        table = defaultdict(list)
        by_fold_seed = defaultdict(list)
        for row in result:
            if row["selected_on"] == criterion and row["target"] == target:
                table[row["drug"],row["model"]].append(row[metric])
                by_fold_seed[row["fold"],row["seed"],row["model"]].append(row[metric])
        model_scores = {model: np.array([np.mean(table[drug,model]) for drug in sorted(test_names)])
                        for model in ("baseline", "cwrl")}
        delta = model_scores["cwrl"] - model_scores["baseline"]
        fold_seed_wins = sum(np.mean(by_fold_seed[fold,seed,"cwrl"]) <
                             np.mean(by_fold_seed[fold,seed,"baseline"])
                             for fold in folds for seed in (42,43,44))
        fold_differences = {}
        for fold, split in folds.items():
            mask_fold = np.isin(sorted(test_names), split["test"])
            fold_differences[fold] = float(delta[mask_fold].mean())
        rows.append(dict(selected_on=criterion,target=target,metric=metric,
                         baseline=float(model_scores["baseline"].mean()),
                         cwrl=float(model_scores["cwrl"].mean()),difference=float(delta.mean()),
                         drug_bootstrap_ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                         drugs_cwrl_better=int((delta<0).sum()),
                         fold_seed_pairs_cwrl_better=int(fold_seed_wins), fold_differences=fold_differences))
    (output / "drug_cv_summary.json").write_text(json.dumps(dict(
        dataset_sha256=digest, drugs=94, seeds=[42,43,44], matched_g2m_genes=int(mask.sum()),
        aggregation="Average repeated seeds within drug; give every drug equal weight.",
        bootstrap="Paired resampling of drugs, conditional on the fitted folds.",
        comparisons=rows), indent=2)+"\n")
    for row in rows:
        if row["selected_on"] == row["metric"] and row["target"] == "plate_mean" or (
            row["selected_on"]=="response_mse" and row["metric"]=="g2m_mse"):
            print(row, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "store", "runs", "gmt", "output"):
        parser.add_argument(f"--{key}",required=True,type=Path)
    args=parser.parse_args()
    run(args.inputs, args.store, args.runs, args.gmt, args.output)
