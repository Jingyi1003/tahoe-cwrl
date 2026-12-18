"""Score frozen Tahoe models on MSigDB G2/M responses of held-out drugs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

SET = "HALLMARK_G2M_CHECKPOINT"
METHODS = ("baseline", "pca", "cwrl")
PLATES = ("plate6", "plate14")


def gene_mapping(gmt, metadata, genes):
    fields, = [row.split("\t") for row in gmt.read_text().splitlines()
               if row.split("\t", 1)[0] == SET]
    members = set(fields[2:])
    ids = set(genes)
    candidates = defaultdict(set)
    for row in pq.read_table(metadata, columns=["gene_symbol", "ensembl_id"]).to_pylist():
        symbol, identifier = row["gene_symbol"], row["ensembl_id"]
        if symbol in members and identifier in ids:
            candidates[symbol].add(identifier)
    matched = {symbol: next(iter(candidates[symbol])) for symbol in sorted(members)
               if len(candidates[symbol]) == 1}
    mask = np.isin(genes, list(matched.values()))
    if mask.sum() != len(matched) or not matched:
        raise ValueError("Invalid G2/M mapping")
    return mask, matched, sorted(members - matched.keys())


def interval(values, draws):
    return [float(value) for value in np.quantile(values[draws].mean(axis=1), [.025, .975])]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(project, gmt, output):
    sys.path.insert(0, str(project))
    from cwrl.train_full import ResponseModel, load_conditions

    root = project / "runs/full"
    inputs = project / "input"
    config = json.loads((root / "models/metrics.json").read_text())
    test = set(config["splits"]["test"])
    if test & (set(config["splits"]["train"]) | set(config["splits"]["val"])):
        raise ValueError("Training and test drug lists overlap")
    conditions, lines, genes, _ = load_conditions(root / "aggregates.sqlite", inputs)
    conditions = [item for item in conditions if item.drug in test]
    if {item.drug for item in conditions} != test:
        raise ValueError("Incomplete test cohort")
    mask, matched, excluded = gene_mapping(gmt, inputs / "gene_metadata.parquet", genes)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    identity = torch.eye(len(lines), device=device)
    models = {}
    for method in METHODS:
        record = torch.load(root / f"models/{method}.pt", map_location="cpu", weights_only=True)
        if record["genes"] != genes or record["cell_lines"] != lines:
            raise ValueError(f"Axis mismatch for {method}")
        model = ResponseModel(len(conditions[0].features), len(lines), len(genes))
        model.load_state_dict(record["state_dict"])
        models[method] = model.to(device).eval()

    rows = []
    errors = defaultdict(list)
    for item in conditions:
        observed = item.response[..., mask].mean(axis=-1, dtype=np.float64)
        features = torch.from_numpy(item.features).to(device)
        line_features = identity[torch.from_numpy(item.lines).to(device)]
        predictions = {}
        for method, model in models.items():
            full, _ = model(features, line_features)
            predictions[method] = full.cpu().numpy()[:, mask].mean(axis=-1, dtype=np.float64)
        for plate, target in zip(PLATES, observed):
            for method, prediction in predictions.items():
                errors[item.drug, plate, method].extend((prediction - target)**2)
            rows.extend(dict(drug=item.drug, dose_um=item.dose, cell_line=lines[line],
                             plate=plate, observed=target[i],
                             **{name: scores[i] for name, scores in predictions.items()})
                        for i, line in enumerate(item.lines))

    drugs = sorted(test)
    matrix = {plate: np.array([[np.mean(errors[drug, plate, method]) for method in METHODS]
                               for drug in drugs]) for plate in PLATES}
    matrix["plate_average"] = (matrix["plate6"] + matrix["plate14"]) / 2
    draws = np.random.default_rng(42).integers(len(drugs), size=(20000, len(drugs)))
    metrics, by_drug = {}, []
    for plate, values in matrix.items():
        metrics[plate] = {method: float(value) for method, value in zip(METHODS, values.mean(axis=0))}
        for i, method in enumerate(METHODS[1:], start=1):
            diff = values[:, i] - values[:, 0]
            metrics[plate][f"{method}_minus_baseline"] = {
                "mean": float(diff.mean()), "bootstrap_95_ci": interval(diff, draws),
                "drugs_with_lower_mse": int((diff < 0).sum())}
        for drug, values_by_method in zip(drugs, values):
            by_drug.append(dict(drug=drug, plate=plate, **dict(zip(METHODS, values_by_method)),
                                cwrl_minus_baseline=values_by_method[2] - values_by_method[0]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "rq2_predictions.csv", rows)
    write_csv(output / "rq2_by_drug.csv", by_drug)
    report = dict(gene_set=SET, release="2025.1.Hs", matched_genes=matched,
                  excluded_symbols=excluded, test_drugs=drugs, paired_conditions=len(rows)//2,
                  mse=metrics)
    (output / "rq2_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "matched_genes"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--gmt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.project.resolve(), args.gmt, args.output)
