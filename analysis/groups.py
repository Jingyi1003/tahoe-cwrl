"""Shared helpers for the analysis scripts: a low-memory per-group cache of paired responses.

`python -m analysis.groups --store ... --inputs ... --out GROUPS` streams the aggregate store and writes one
array per drug-dose group (shape: plate x matched line x gene, units: change from DMSO in mean log1p(CP10K))
plus index.json. It applies exactly the pairing and control subtraction of cwrl.model.load_conditions,
but never holds the whole dataset in memory, so the analyses also run on small machines."""
import argparse
import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cwrl.collect import SHARDS
from cwrl.pairing import CONTROL, PLATES, paired_keys


def load_index(groups):
    return json.loads((groups / "index.json").read_text())


def load_group(groups, entry):
    return np.load(groups / f"g{entry['i']:03d}.npy")


def residuals(response):
    """Within-group (cell-line-specific) residual on each plate."""
    return response - response.mean(axis=1, keepdims=True)


def extract(store, inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(f"file:{store.resolve()}?mode=ro&immutable=1", uri=True)
    if missing := set(SHARDS) - {row[0] for row in db.execute("SELECT shard FROM finished")}:
        raise ValueError(f"Official aggregation has {len(missing)} unfinished shards")
    counts = {tuple(json.loads(k)): n for k, n in db.execute("SELECT condition, n FROM aggregates")}
    keys, audit = paired_keys(counts, 20)
    genes = pq.read_table(inputs / "gene_metadata.parquet", columns=["token_id", "ensembl_id"]).to_pylist()
    ids = np.array([g["token_id"] for g in genes if g["ensembl_id"]])
    vocab = sorted({line for _, _, line in keys})
    line_ids = {line: i for i, line in enumerate(vocab)}

    def mean(key):
        blob, = db.execute("SELECT expression FROM aggregates WHERE condition=?",
                           (json.dumps(key, separators=(",", ":")),)).fetchone()
        return np.frombuffer(zlib.decompress(blob), dtype="<f4")[ids] / counts[key]

    controls = {(p, l): mean((p, CONTROL, 0., l)) for p in PLATES for l in vocab if (p, CONTROL, 0., l) in counts}
    grouped = {}
    for drug, dose, line in keys:
        grouped.setdefault((drug, dose), []).append(line)
    index = []
    for i, ((drug, dose), lines) in enumerate(grouped.items()):
        response = np.array([[mean((p, drug, dose, l)) - controls[p, l] for l in lines] for p in PLATES],
                            dtype=np.float32)
        np.save(out / f"g{i:03d}.npy", response)
        index.append(dict(i=i, drug=drug, dose=dose, lines=[line_ids[l] for l in lines]))
    control_cells = {p: {l: counts.get((p, CONTROL, 0., l), 0) for l in vocab} for p in PLATES}
    (out / "index.json").write_text(json.dumps(dict(
        index=index, vocab=vocab, genes=[g["ensembl_id"] for g in genes if g["ensembl_id"]],
        control_cells=control_cells, audit=audit)))
    print(f"{sum(len(x['lines']) for x in index)} paired conditions in {len(index)} drug-dose groups; {audit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("store", "inputs", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    a = parser.parse_args()
    extract(a.store, a.inputs, a.out)
