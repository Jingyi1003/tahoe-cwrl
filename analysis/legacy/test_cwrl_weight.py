"""Compare the validation-selected CWRL checkpoint with a reproduced zero-weight control."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from ablate_cwrl_weight import validate
from diagnose_residuals import summarize


def load_checkpoint(path, lines, genes):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["genes"] != genes or record["cell_lines"] != lines:
        raise ValueError(f"Checkpoint axes differ: {path}")
    return record


def run(project, output):
    sys.path.insert(0, str(project.resolve()))
    from cwrl.train_full import ResponseModel, batch, load_conditions

    root = project / "runs/full"
    config = json.loads((root / "models/metrics.json").read_text())
    sweep = json.loads((output / "cwrl_weight_ablation.json").read_text())
    winner = min(sweep["trials"], key=lambda trial: trial["residual_mse"])
    if winner["lambda"] != 1e-6 or sweep["best_lambda"] != 1e-6:
        raise ValueError("Unexpected validation selection")
    conditions, lines, genes, _ = load_conditions(root / "aggregates.sqlite", project / "input")
    split = {part: set(drugs) for part, drugs in config["splits"].items()}
    train = [item for item in conditions if item.drug in split["train"]]
    test = [item for item in conditions if item.drug in split["test"]]
    assert not split["test"] & (split["train"] | split["val"])
    assert {item.drug for item in test} == split["test"]
    assert sweep["optimizer_steps_per_trial"] == len(train) * sweep["epochs"]
    del conditions

    device = torch.device("mps")
    identity = torch.eye(len(lines), device=device)
    shape = (len(train[0].features), len(lines), len(genes))
    torch.manual_seed(sweep["seed"])
    zero = ResponseModel(*shape).to(device)
    optimizer = torch.optim.Adam(zero.parameters(), lr=.003)
    rng = np.random.default_rng(sweep["seed"])
    for epoch in range(sweep["epochs"]):
        for index in rng.permutation(len(train)):
            features, cells, actual = batch(train[index], identity, device)
            full, _ = zero(features, cells)
            loss = (full - actual.mean(dim=0)).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"lambda=0 epoch {epoch+1}/{sweep['epochs']}", flush=True)

    original = load_checkpoint(root / "models/baseline.pt", lines, genes)
    weight_delta = max((param.cpu() - original["state_dict"][name]).abs().max().item()
                       for name, param in zero.state_dict().items())
    if weight_delta > 1e-6:
        raise ValueError(f"Zero checkpoint did not reproduce original weights: {weight_delta}")
    torch.save({"state_dict": {name: p.cpu() for name, p in zero.state_dict().items()},
                "genes": genes, "cell_lines": lines, "lambda": 0.},
               output / "cwrl_ablation_zero.pt")

    best = load_checkpoint(output / "cwrl_ablation_best.pt", lines, genes)
    if best["lambda"] != winner["lambda"] or best["rank"] != sweep["rank"]:
        raise ValueError("Checkpoint differs from validation selection")
    weak = ResponseModel(*shape).to(device)
    weak.load_state_dict(best["state_dict"])
    scores = {name: validate(model.eval(), test, identity, device, batch)
              for name, model in (("zero", zero), ("weak", weak))}
    np.testing.assert_allclose(scores["zero"]["residual_mse"],
                               config["models"]["baseline"]["test_mse"]["residual_plate_mean"],
                               rtol=1e-5)
    drugs = sorted(split["test"])
    data = {name: np.array([score["drug_moments"][drug] for drug in drugs])
            for name, score in scores.items()}
    draws = np.random.default_rng(42).integers(len(drugs), size=(20000, len(drugs)))
    deltas = summarize(data["weak"][draws].mean(axis=1)) - summarize(data["zero"][draws].mean(axis=1))
    per_drug = data["weak"][:, 3] - data["zero"][:, 3]
    loo = (per_drug.sum() - per_drug) / (len(drugs) - 1)
    ordered = np.argsort(per_drug)
    drop_three = float(per_drug[ordered[3:]].mean())
    report = {
        "selected_lambda": winner["lambda"], "rank": best["rank"], "test_drugs": drugs,
        "paired_conditions": sum(len(item.lines) for item in test),
        "zero_max_weight_difference_from_baseline": weight_delta,
        "target": "Mean of the two plate residuals; equal weighting across drugs",
        "models": {name: {key: value for key, value in score.items() if key != "drug_moments"}
                   for name, score in scores.items()},
        "weak_minus_zero": {
            metric: {"estimate": scores["weak"][metric]-scores["zero"][metric],
                     "paired_ci95": np.quantile(deltas[:, column], [.025, .975]).tolist()}
            for metric, column in (("residual_mse", 3), ("residual_correlation", 2))
        },
        "drugs_improved": int((per_drug < 0).sum()),
        "leave_one_drug_out_mse_difference_range": [float(loo.min()), float(loo.max())],
        "drop_three_most_favorable_drugs": {
            "drugs": [drugs[i] for i in ordered[:3]], "mean_mse_difference": drop_three},
    }
    with (output / "cwrl_weight_test_by_drug.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["drug", "zero_mse", "weak_mse", "weak_minus_zero_mse",
                         "zero_correlation", "weak_correlation"])
        for drug, a, b, delta in zip(drugs, summarize(data["zero"]), summarize(data["weak"]), per_drug):
            writer.writerow([drug, a[3], b[3], delta, a[2], b[2]])
    (output / "cwrl_weight_test.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.project, args.output)
