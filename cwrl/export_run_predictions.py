"""Write one prediction-only Parquet table per completed validation run."""
import argparse
import json
from pathlib import Path
import shutil
from time import monotonic, sleep

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .model import ResponseModel, batch, load_conditions
from .train import sha256


def wait_for(path, seconds):
    until = monotonic() + seconds
    while not path.is_file():
        if monotonic() >= until:
            raise TimeoutError(f"No completion record appeared at {path}")
        sleep(10)


@torch.inference_mode()
def export_run(directory, output, items, genes, symbols, lines, digest, wait_seconds):
    wait_for(directory / "manifest.json", wait_seconds)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["aggregate_sha256"] != digest:
        raise ValueError(f"Database differs from the training database for {directory.name}")
    validation = set(manifest["splits"]["val"])
    if validation & (set(manifest["splits"]["train"]) | set(manifest["splits"]["test"])):
        raise ValueError("Validation drugs must be separate")
    conditions = [item for item in items if item.drug in validation]
    if {item.drug for item in conditions} != validation:
        raise ValueError("Validation predictions would omit drugs")
    cpu = torch.device("cpu")
    identity = torch.eye(len(lines))
    selectors = tuple(manifest.get("selection_metrics", ()))
    if selectors and selectors != ("response_mse", "residual_mse"):
        raise ValueError("Unsupported checkpoint selectors")
    columns_by_checkpoint = {key: f"prediction_selected_by_{key}" for key in selectors}
    if not columns_by_checkpoint:
        columns_by_checkpoint[None] = "prediction"
    gene_axis, symbol_axis = pa.array(genes), pa.array(symbols)
    n_genes = len(genes)
    for method, weight in manifest["weights"].items():
        completion_path = directory / f"{method}-completion.json"
        if selectors or manifest.get("patience") or wait_seconds:
            wait_for(completion_path, wait_seconds)
        if completion_path.exists():
            completed = json.loads(completion_path.read_text())
        else:
            history = (directory / f"{method}.jsonl").read_text().splitlines()
            if len(history) != manifest["epochs"]:
                raise ValueError(f"Incomplete history for {directory.name}/{method}")
            completed = {"checkpoint_epoch": manifest["epochs"]}
        models = {}
        for criterion in columns_by_checkpoint:
            path = directory / (f"{method}-{criterion}.pt" if criterion else f"{method}.pt")
            selected_epoch = (completed["checkpoint_epochs"][criterion] if criterion
                              else completed["checkpoint_epoch"])
            state = torch.load(path, map_location=cpu, weights_only=True)
            if (state["genes"] != genes or state["cell_lines"] != lines
                    or state["lambda"] != weight
                    or state.get("checkpoint_epoch",state["epochs"]) != selected_epoch):
                raise ValueError(f"Checkpoint mismatch for {path}")
            model = ResponseModel(len(conditions[0].features), len(lines), n_genes)
            model.load_state_dict(state["state_dict"])
            models[criterion] = model.eval()
        if shutil.disk_usage(output).free < 20 * 1024**3:
            raise OSError("Stopped export to preserve 20 GiB of free disk")
        expected = sum(len(item.lines) for item in conditions) * n_genes
        metadata = {
            "manifest": json.dumps({key:manifest.get(key) for key in (
                "dataset_revision","aggregate_sha256","outer_fold","seed","rank")}),
            "weights_and_epochs": json.dumps({"model":method,"lambda":weight,
                                              "checkpoint_epochs":completed.get("checkpoint_epochs",
                                                  {"saved":completed["checkpoint_epoch"]})}),
            "split": "validation",
            "response_units": "change from DMSO in mean single-cell log1p(CP10K)",
            "row_group": "one drug, dose, and cell line",
        }
        final = output / f"{directory.name}-{method}.parquet"
        if final.is_file():
            if pq.read_metadata(final).num_rows != expected:
                raise ValueError(f"Existing export is incomplete: {final}")
            continue
        partial = final.with_suffix(".partial")
        with_writers = None
        try:
            for item in conditions:
                features, cells, _ = batch(item, identity, cpu)
                predictions = {name:model(features,cells)[0].numpy() for name,model in models.items()}
                for j,line in enumerate(item.lines):
                    columns = {
                        "drug": pa.repeat(pa.scalar(item.drug),n_genes),
                        "dose_um": pa.repeat(pa.scalar(item.dose),n_genes),
                        "cell_line_id": pa.repeat(pa.scalar(lines[line]),n_genes),
                        "ensembl_id": gene_axis, "gene_symbol": symbol_axis,
                    }
                    for criterion, name in columns_by_checkpoint.items():
                        columns[name] = pa.array(predictions[criterion][j])
                    table = pa.table(columns).replace_schema_metadata(metadata)
                    if with_writers is None:
                        with_writers = pq.ParquetWriter(
                            partial,table.schema,compression="zstd",
                            use_dictionary=["drug","dose_um","cell_line_id"],
                            use_byte_stream_split=list(columns_by_checkpoint.values()))
                    with_writers.write_table(table,row_group_size=n_genes)
        finally:
            if with_writers is not None:
                with_writers.close()
        if pq.read_metadata(partial).num_rows != expected:
            raise ValueError(f"Incorrect output size for {final}")
        partial.replace(final)
        print(final.name, f"{expected:,} prediction rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","store","out"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--wait-seconds",type=int,default=0)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    items,vocab,genes,_=load_conditions(args.store,args.inputs)
    rows=pq.read_table(args.inputs/"gene_metadata.parquet",columns=["ensembl_id","gene_symbol"]).to_pylist()
    lookup={row["ensembl_id"]:row["gene_symbol"] for row in rows}
    symbols=[lookup[g] for g in genes]
    digest=sha256(args.store)
    for directory in args.runs:
        export_run(directory,args.out,items,genes,symbols,vocab,digest,args.wait_seconds)


if __name__=="__main__":
    main()
