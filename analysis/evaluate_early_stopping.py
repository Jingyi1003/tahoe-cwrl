"""Compare final-epoch and validation-selected checkpoints on a fixed drug split, for one seed.

--fixed is a full-learning-curves-v1 style run, --early the matching early-stopping-v1 run. Combine the
per-seed outputs with analysis.aggregate_early_stopping."""
import json
from pathlib import Path

import numpy as np
import torch

import argparse

from cwrl.model import ResponseModel, load_conditions
from cwrl.train import evaluate, sha256

parser = argparse.ArgumentParser(description=__doc__)
for key in ("store", "inputs", "fixed", "early", "output"):
    parser.add_argument(f"--{key}", type=Path, required=True)
args = parser.parse_args()
db, fixed, early, output = args.store, args.fixed, args.early, args.output
conditions, vocab, genes, _ = load_conditions(db, args.inputs)
ml, mr = [json.loads((p / "manifest.json").read_text()) for p in (fixed, early)]
for key in ("splits", "seed", "aggregate_sha256", "weights", "rank", "learning_rate"):
    assert ml[key] == mr[key], key
assert ml["aggregate_sha256"] == sha256(db)
test_drugs = set(ml["splits"]["test"])
test = [item for item in conditions if item.drug in test_drugs]
assert {item.drug for item in test} == test_drugs
del conditions
eye = torch.eye(len(vocab))
results = {}
samples = np.random.default_rng(42).integers(len(test_drugs), size=(20000, len(test_drugs)))
for label, directory, conf in (("fixed_60", fixed, ml), ("early_stop", early, mr)):
    results[label] = {}
    for method, weight in conf["weights"].items():
        history = [json.loads(line) for line in (directory / f"{method}.jsonl").read_text().splitlines()]
        checkpoint = torch.load(directory / f"{method}.pt", map_location="cpu", weights_only=True)
        assert checkpoint["genes"] == genes and checkpoint["cell_lines"] == vocab and checkpoint["lambda"] == weight
        epoch = checkpoint.get("checkpoint_epoch", checkpoint["epochs"])
        if label == "early_stop":
            assert epoch == min(history, key=lambda row:row["val/residual_mse"])["epoch"]
            assert len(history) == min(epoch + conf["patience"], conf["epochs"])
        model = ResponseModel(len(test[0].features), len(vocab), len(genes))
        model.load_state_dict(checkpoint["state_dict"])
        scores, by_drug = evaluate(model.eval(), test, eye, torch.device("cpu"), per_drug=True)
        results[label][method] = {"epochs_run": len(history), "checkpoint_epoch": epoch,
                                 "selected_validation_residual_mse": history[epoch-1]["val/residual_mse"],
                                 "test": scores, "by_drug": by_drug}
    by_method = results[label]
    doses = {name: {row["drug"]: row["residual_mse"] for row in item["by_drug"]}
             for name, item in by_method.items()}
    delta = np.array([doses["cwrl"][drug] - doses["baseline"][drug] for drug in sorted(test_drugs)])
    by_method["paired_test_residual_mse_difference"] = {
        "cwrl_minus_baseline": float(delta.mean()),
        "ci95": np.quantile(delta[samples].mean(axis=1), [.025,.975]).tolist(),
        "drugs_favoring_cwrl": int((delta<0).sum())}
output.write_text(json.dumps({"seed":ml["seed"],"patience":mr["patience"],"test_drugs":sorted(test_drugs),
                             "results":results}, indent=2)+"\n")
for label, methods in results.items():
    for model in ("baseline","cwrl"):
        print(label,model,{k:v for k,v in methods[model].items() if k!="by_drug"})
    print(methods["paired_test_residual_mse_difference"])
