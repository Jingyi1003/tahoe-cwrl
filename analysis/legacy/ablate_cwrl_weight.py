"""Validate a fixed-rank CWRL weight sweep on the original Tahoe drug split."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from diagnose_residuals import moments, summarize

WEIGHTS = (0., 1e-6, 1e-5, 3e-5, 1e-4)


@torch.inference_mode()
def validate(model, conditions, identity, device, batch):
    totals = {}
    for item in conditions:
        features, cells, actual = batch(item, identity, device)
        _, predicted = model(features, cells)
        observed = actual.mean(dim=0)
        observed = observed - observed.mean(dim=0)
        stats = moments(predicted.cpu().numpy(), observed.cpu().numpy())
        total, count = totals.get(item.drug, (np.zeros(4), 0))
        totals[item.drug] = (total + len(cells)*stats, count + len(cells))
    drug_stats = {name: total/count for name, (total, count) in totals.items()}
    rms, _, correlation, mse, _, _ = summarize(np.mean(list(drug_stats.values()), axis=0))
    return {"residual_mse": float(mse), "residual_correlation": float(correlation),
            "predicted_rms": float(rms),
            "drug_moments": {name: row.tolist() for name, row in drug_stats.items()}}


def run(project, output, checkpoint):
    sys.path.insert(0, str(project))
    from cwrl.train_full import ResponseModel, batch, directions, load_conditions

    root = project / "runs/full"
    config = json.loads((root / "models/metrics.json").read_text())
    selected = config["models"]["cwrl"]["selection"]
    rank, epochs = selected["rank"], config["epochs"]
    assert selected["weight"] == WEIGHTS[-1]
    assert torch.backends.mps.is_available()
    device = torch.device("mps")
    train_drugs, val_drugs, test_drugs = map(set, (config["splits"][k] for k in ("train", "val", "test")))
    assert not ((train_drugs & val_drugs) | (train_drugs & test_drugs) | (val_drugs & test_drugs))
    conditions, lines, genes, _ = load_conditions(root / "aggregates.sqlite", project / "input")
    train = [item for item in conditions if item.drug in train_drugs]
    validation = [item for item in conditions if item.drug in val_drugs]
    assert {item.drug for item in train} == train_drugs
    assert {item.drug for item in validation} == val_drugs
    del conditions

    identity = torch.eye(len(lines), device=device)
    # Reproduce the original eigensolver call before slicing its leading directions.
    projection = torch.from_numpy(directions(train, "cwrl", 8)[:, :rank].copy()).to(device)
    references = {
        0.: config["models"]["baseline"]["selection"]["validation_mse"],
        WEIGHTS[-1]: selected["validation_mse"],
    }
    report = {"rank": rank, "epochs": epochs, "seed": 42, "device": str(device),
              "validation_drugs": sorted(val_drugs),
              "optimizer_steps_per_trial": len(train)*epochs, "weights": WEIGHTS,
              "selection_rule": "Lowest validation residual MSE at final epoch",
              "trials": []}
    best = float("inf")
    for weight in WEIGHTS:
        torch.manual_seed(42)
        model = ResponseModel(len(train[0].features), len(lines), len(genes)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        rng = np.random.default_rng(42)
        for epoch in range(epochs):
            model.train()
            for index in rng.permutation(len(train)):
                features, cells, actual = batch(train[index], identity, device)
                full, residual = model(features, cells)
                mean = actual.mean(dim=0)
                loss = (full - mean).square().mean()
                if weight:
                    target = mean - mean.mean(dim=0)
                    loss = loss + weight * ((residual - target) @ projection).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if (epoch + 1) % 10 == 0:
                print(f"lambda={weight:g} epoch={epoch+1}/{epochs}", flush=True)

        trial = {"lambda": weight, **validate(model.eval(), validation, identity, device, batch)}
        mse = trial["residual_mse"]
        if weight in references:
            trial["original_validation_mse"] = references[weight]
            trial["difference_from_original"] = mse - references[weight]
        report["trials"].append(trial)
        if mse < best:
            best = mse
            report["best_lambda"] = weight
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"state_dict": model.cpu().state_dict(), "genes": genes,
                        "cell_lines": lines, "rank": rank, "lambda": weight}, temporary)
            temporary.replace(checkpoint)
        if weight:
            baseline = report["trials"][0]
            names = sorted(val_drugs)
            current = np.array([trial["drug_moments"][name] for name in names])
            zero = np.array([baseline["drug_moments"][name] for name in names])
            draws = np.random.default_rng(42).integers(len(names), size=(20000, len(names)))
            delta = summarize(current[draws].mean(axis=1)) - summarize(zero[draws].mean(axis=1))
            trial["paired_ci95_vs_zero"] = {
                "residual_correlation": np.quantile(delta[:, 2], [.025, .975]).tolist(),
                "residual_mse": np.quantile(delta[:, 3], [.025, .975]).tolist(),
            }
        temp_report = output.with_suffix(".tmp")
        temp_report.write_text(json.dumps(report, indent=2) + "\n")
        temp_report.replace(output)
        print({k: v for k, v in trial.items() if k != "drug_moments"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("project", "output", "checkpoint"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    run(args.project.resolve(), args.output, args.checkpoint)
