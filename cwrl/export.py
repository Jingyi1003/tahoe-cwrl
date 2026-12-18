"""Export per-gene held-out predictions and per-drug error tables from frozen checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .model import ResponseModel, batch, load_conditions
from .pairing import PLATES
from .train import sha256


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(pred, truth):
    diff = pred - truth
    return {"mse": float(np.mean(diff**2, dtype=np.float64)),
            "mae": float(np.mean(np.abs(diff), dtype=np.float64))}


@torch.inference_mode()
def run(args):
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    if sha256(args.store) != manifest["aggregate_sha256"]:
        raise ValueError("Evaluation database does not match training")
    conditions, vocab, genes, _ = load_conditions(args.store, args.inputs)
    test = set(manifest["splits"]["test"])
    conditions = [item for item in conditions if item.drug in test]
    if {item.drug for item in conditions} != test:
        raise ValueError("Cannot export an incomplete test cohort")
    identity = torch.eye(len(vocab))
    models = {}
    for name, weight in manifest["weights"].items():
        saved = torch.load(args.run_dir / f"{name}.pt", map_location="cpu", weights_only=True)
        if (saved["genes"] != genes or saved["cell_lines"] != vocab
                or saved["lambda"] != weight or saved["epochs"] != manifest["epochs"]):
            raise ValueError(f"{name} checkpoint does not match the training manifest")
        model = ResponseModel(len(conditions[0].features), len(vocab), len(genes))
        model.load_state_dict(saved["state_dict"])
        models[name] = model.eval()
    gene_rows = pq.read_table(args.inputs / "gene_metadata.parquet",
                              columns=["ensembl_id", "gene_symbol"]).to_pylist()
    symbols = {row["ensembl_id"]: row["gene_symbol"] for row in gene_rows}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "predictions").mkdir()
    (args.out / "gene_metrics").mkdir()
    index, summaries = [], []
    for number, item in enumerate(conditions, start=1):
        file = f"predictions/condition_{number:03d}.parquet"
        features, cells, observed = batch(item, identity, torch.device("cpu"))
        predictions = {name: tuple(t.numpy() for t in model(features, cells))
                       for name, model in models.items()}
        response, residual = observed.numpy(), item.residual()
        cols = {"ensembl_id": pa.array(genes), "gene_symbol": pa.array([symbols[g] for g in genes])}
        metric_file = f"gene_metrics/condition_{number:03d}.parquet"
        by_condition = {"file": file, "gene_metrics_file": metric_file,
                        "drug": item.drug, "dose_um": item.dose}
        for i, line in enumerate(item.lines):
            line_id = vocab[line]
            index.append(dict(by_condition, cell_line_id=line_id))
            for group, arrays in predictions.items():
                for kind, predicted in zip(("response", "residual"), arrays):
                    cols[f"{group}_{kind}__{line_id}"] = pa.array(predicted[i])
            for p, plate in enumerate(PLATES):
                for kind, truth in (("response", response[p]), ("residual", residual[p])):
                    cols[f"{plate}_{kind}__{line_id}"] = pa.array(truth[i])
                    for model, arrays in predictions.items():
                        prediction = arrays[("response", "residual").index(kind)][i]
                        cols[f"{model}_minus_{plate}_{kind}__{line_id}"] = pa.array(prediction - truth[i])
        # Per-gene errors average across the matched cell lines within this drug and dose.
        for p, plate in enumerate(PLATES):
            for model, (full, specific) in predictions.items():
                for kind, predicted, truth in (("response", full, response[p]),
                                               ("residual", specific, residual[p])):
                    error = predicted.astype(np.float64) - truth
                    prefix = f"{model}_vs_{plate}_{kind}"
                    cols[f"{prefix}_mse"] = pa.array(np.mean(error**2, axis=0))
                    cols[f"{prefix}_mae"] = pa.array(np.mean(np.abs(error), axis=0))
        for kind, observed_plates in (("response", response), ("residual", residual)):
            a, b = observed_plates.astype(np.float64)
            difference = a - b
            cols[f"plate6_vs_plate14_{kind}_mse"] = pa.array(np.mean(difference**2, axis=0))
        table = pa.table(cols)
        metric_names = [name for name in cols if name in ("ensembl_id", "gene_symbol")
                        or name.endswith(("_mse", "_mae"))]
        pq.write_table(table.select(metric_names), args.out / metric_file, compression="zstd",
                       use_dictionary=["ensembl_id", "gene_symbol"], use_byte_stream_split=True)
        pq.write_table(table, args.out / file, compression="zstd",
                       use_dictionary=["ensembl_id", "gene_symbol"], use_byte_stream_split=True)
        for p, plate in enumerate(PLATES):
            for name, (full, specific) in predictions.items():
                full_scores = metrics(full, response[p])
                specific_scores = metrics(specific, residual[p])
                scale = np.sqrt(np.mean(specific**2) * np.mean(residual[p]**2))
                corr = float(np.mean(specific * residual[p]) / scale) if scale > 0 else None
                summaries.append(dict(by_condition, plate=plate, model=name, matched_cell_lines=len(item.lines),
                                      response_mse=full_scores["mse"], response_mae=full_scores["mae"],
                                      residual_mse=specific_scores["mse"], residual_mae=specific_scores["mae"],
                                      residual_correlation=corr))
    write_rows(args.out / "prediction_index.csv", index)
    write_rows(args.out / "drug_dose_metrics.csv", summaries)
    (args.out / "manifest.json").write_text(json.dumps({
        "training": manifest, "conditions": len(index), "genes": len(genes),
        "checkpoint_sha256": {name: sha256(args.run_dir / f"{name}.pt") for name in models},
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "store", "run-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
