"""Evaluate fixed last-epoch checkpoints from paired seeds on the original holdout.

Produces results/seed_robustness.json, seed_robustness_runs.csv and seed_robustness_per_drug.csv from the
full-learning-curves-v1 run of seed 42 plus seeds 43-46 (same config with a different seed)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from cwrl.model import ResponseModel, load_conditions
from cwrl.train import evaluate, sha256


@torch.inference_mode()
def run(args):
    db, inputs = args.store, args.inputs
    conditions, lines, genes, _ = load_conditions(db, inputs)
    db_hash = sha256(db)
    settings = json.loads((args.runs[0] / "manifest.json").read_text())
    test_names = set(settings["splits"]["test"])
    test = [item for item in conditions if item.drug in test_names]
    if {item.drug for item in test} != test_names:
        raise ValueError("Test cohort is incomplete")
    del conditions
    identity = torch.eye(len(lines))
    rows, per_drug = [], []
    for path in args.runs:
        manifest = json.loads((path / "manifest.json").read_text())
        for key in ("aggregate_sha256", "splits", "weights", "rank", "epochs", "learning_rate"):
            if manifest[key] != settings[key]:
                raise ValueError(f"Run {path.name}: inconsistent {key}")
        if manifest["aggregate_sha256"] != db_hash:
            raise ValueError("Evaluation data differ from training data")
        for method, weight in manifest["weights"].items():
            model = ResponseModel(len(test[0].features), len(lines), len(genes))
            record = torch.load(path / f"{method}.pt", map_location="cpu", weights_only=True)
            if (record["genes"] != genes or record["cell_lines"] != lines
                    or record["lambda"] != weight or record["epochs"] != manifest["epochs"]):
                raise ValueError(f"Invalid checkpoint {path.name}/{method}")
            model.load_state_dict(record["state_dict"])
            test_scores, drugs = evaluate(model.eval(), test, identity, torch.device("cpu"), per_drug=True)
            history = [json.loads(line) for line in (path / f"{method}.jsonl").read_text().splitlines()]
            if len(history) != manifest["epochs"]:
                raise ValueError(f"Incomplete history for {path.name}/{method}")
            end = history[-1]
            label = dict(seed=manifest["seed"], model=method)
            rows.append(dict(label, **{k.replace("/", "_"): v for k,v in end.items()
                                      if k.startswith(("train/","val/"))},
                             **{f"test_{k}": v for k,v in test_scores.items()}))
            per_drug.extend(dict(label, **row) for row in drugs)
            print(label, rows[-1]["test_residual_mse"], flush=True)
    deltas = []
    for seed in sorted({row["seed"] for row in rows}):
        a, = [row for row in rows if row["seed"] == seed and row["model"] == "baseline"]
        b, = [row for row in rows if row["seed"] == seed and row["model"] == "cwrl"]
        deltas.append(dict(seed=seed, **{k:b[k]-a[k] for k in a if k.startswith(("val_","test_"))}))
    report = {"epochs": settings["epochs"], "test_drugs": sorted(test_names),
              "rows": rows, "cwrl_minus_baseline": deltas, "across_seeds": {}}
    for metric in ("val_residual_mse", "val_residual_correlation",
                   "test_residual_mse", "test_residual_correlation", "test_response_mse"):
        values = np.array([row[metric] for row in deltas])
        report["across_seeds"][metric] = {
            "mean_difference": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
            "range": [float(values.min()), float(values.max())],
            "seeds_favoring_cwrl": int((values > 0).sum() if metric.endswith("correlation") else (values < 0).sum())}
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, table in (("seed_robustness_runs.csv", rows), ("seed_robustness_per_drug.csv", per_drug)):
        with (args.out / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    (args.out / "seed_robustness.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("store", "inputs", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    run(parser.parse_args())
