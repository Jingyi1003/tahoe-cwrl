"""Diagnose held-out residual errors from frozen full-scale model checkpoints."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

METHODS = ("baseline", "pca", "cwrl")
TARGETS = ("plate6", "plate14", "plate_mean")


def moments(prediction, observed):
    p, y = prediction.astype(np.float64), observed.astype(np.float64)
    return np.array([np.mean(p*p), np.mean(y*y), np.mean(p*y), np.mean((p-y)**2)])


def summarize(stats):
    p2, y2, cross, mse = np.moveaxis(stats, -1, 0)
    p_rms, y_rms = np.sqrt(p2), np.sqrt(y2)
    scale = p_rms * y_rms
    correlation = np.divide(cross, scale, out=np.full_like(scale, np.nan), where=scale > 0)
    amplitude_error = (p_rms-y_rms)**2
    return np.stack([p_rms, y_rms, correlation, mse, amplitude_error, mse-amplitude_error], axis=-1)


@torch.inference_mode()
def run(project, rq2, output):
    sys.path.insert(0, str(project))
    from cwrl.train_full import ResponseModel, load_conditions

    root = project / "runs/full"
    config = json.loads((root / "models/metrics.json").read_text())
    g2m = json.loads(rq2.read_text())
    drugs = config["splits"]["test"]
    assert set(drugs) == set(g2m["test_drugs"])
    assert not set(drugs) & (set(config["splits"]["train"]) | set(config["splits"]["val"]))
    conditions, lines, genes, _ = load_conditions(root / "aggregates.sqlite", project / "input")
    conditions = [item for item in conditions if item.drug in drugs]
    mask = np.isin(genes, list(g2m["matched_genes"].values()))
    assert mask.sum() == len(g2m["matched_genes"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    identity = torch.eye(len(lines), device=device)
    models = {}
    for method in METHODS:
        record = torch.load(root / f"models/{method}.pt", map_location="cpu", weights_only=True)
        assert record["genes"] == genes and record["cell_lines"] == lines
        model = ResponseModel(len(conditions[0].features), len(lines), len(genes))
        model.load_state_dict(record["state_dict"])
        models[method] = model.to(device).eval()

    stats = np.zeros((len(drugs), 2, len(TARGETS), len(METHODS), 4))
    count = np.zeros(len(drugs))
    for item in conditions:
        index = drugs.index(item.drug)
        n = len(item.lines)
        count[index] += n
        y = item.residual()
        y = np.concatenate([y, y.mean(axis=0, keepdims=True)])
        features = torch.from_numpy(item.features).to(device)
        cells = identity[torch.from_numpy(item.lines).to(device)]
        for method_id, model in enumerate(models.values()):
            _, residual = model(features, cells)
            p = residual.cpu().numpy()
            for target, observed in enumerate(y):
                stats[index, 0, target, method_id] += n*moments(p, observed)
                stats[index, 1, target, method_id] += n*moments(
                    p[:, mask].mean(axis=-1, dtype=np.float64),
                    observed[:, mask].mean(axis=-1, dtype=np.float64))
    assert np.all(count > 0) and count.sum() == g2m["paired_conditions"]
    stats /= count[:, None, None, None, None]
    for target_id, target in enumerate(TARGETS):
        for method_id, method in enumerate(METHODS):
            expected = config["models"][method]["test_mse"][f"residual_{target}"]
            np.testing.assert_allclose(stats[:, 0, target_id, method_id, 3].mean(), expected, rtol=1e-5)

    names = ("prediction_rms", "observed_rms", "correlation", "mse",
             "amplitude_error", "alignment_error")
    results, rows = {}, []
    rng = np.random.default_rng(42)
    draws = rng.integers(len(drugs), size=(20000, len(drugs)))
    for scope_id, scope in enumerate(("all_genes", "g2m")):
        results[scope] = {}
        for target_id, target in enumerate(TARGETS):
            selected = stats[:, scope_id, target_id]
            estimates = summarize(selected.mean(axis=0))
            boot = summarize(selected[draws].mean(axis=1))
            diff = boot[:, 2] - boot[:, 0]
            results[scope][target] = {
                "models": {m: dict(zip(names, v.tolist())) for m, v in zip(METHODS, estimates)},
                "cwrl_minus_baseline": {
                    key: {"estimate": float(estimates[2, i]-estimates[0, i]),
                          "ci95": np.quantile(diff[:, i], [.025, .975]).tolist()}
                    for i, key in enumerate(names) if key != "observed_rms"
                },
            }
            for drug, drug_stats in zip(drugs, selected):
                for method, values in zip(METHODS, summarize(drug_stats)):
                    rows.append(dict(scope=scope, target=target, drug=drug, model=method,
                                     **dict(zip(names, values.tolist()))))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "residual_diagnostics_by_drug.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"test_drugs": drugs, "paired_conditions": int(count.sum()),
              "aggregation": "Equal drug weighting of cell-by-gene moments; paired drug bootstrap.",
              "results": results}
    (output / "residual_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    for scope, result in results.items():
        print(scope, json.dumps(result["plate_mean"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--rq2", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.project.resolve(), args.rq2, args.output)
