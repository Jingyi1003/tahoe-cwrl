"""Load matched Tahoe responses and define the response model."""
from dataclasses import dataclass
import json
import sqlite3
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse.linalg import LinearOperator, eigsh
import torch
from torch import nn

from .collect import SHARDS
from .pairing import CONTROL, PLATES, paired_keys
from .metadata import read_fingerprints


@dataclass
class Condition:
    drug: str
    dose: float
    features: np.ndarray
    lines: np.ndarray
    response: np.ndarray

    def residual(self):
        return self.response - self.response.mean(axis=1, keepdims=True)


def load_conditions(store, inputs):
    with sqlite3.connect(f"file:{store.resolve()}?mode=ro", uri=True) as db:
        completed = {row[0] for row in db.execute("SELECT shard FROM finished")}
        if missing := set(SHARDS) - completed:
            raise ValueError(f"Official aggregation has {len(missing)} unfinished shards")
        counts = {tuple(json.loads(key)): n for key, n in
                  db.execute("SELECT condition, n FROM aggregates")}
        keys, audit = paired_keys(counts, 20)
        fingerprints = read_fingerprints(inputs / "drug_metadata.parquet")
        if missing := {key[0] for key in keys} - fingerprints.keys():
            raise ValueError(f"Missing official SMILES for {sorted(missing)}")
        genes = pq.read_table(inputs / "gene_metadata.parquet",
                              columns=["token_id", "ensembl_id"]).to_pylist()
        ids = np.array([row["token_id"] for row in genes if row["ensembl_id"]])
        vocab = sorted({line for _, _, line in keys})
        line_ids = {line: i for i, line in enumerate(vocab)}

        def mean(key):
            blob, = db.execute("SELECT expression FROM aggregates WHERE condition=?",
                               (json.dumps(key, separators=(",", ":")),)).fetchone()
            return np.frombuffer(zlib.decompress(blob), dtype="<f4")[ids] / counts[key]

        controls = {(plate, line): mean((plate, CONTROL, 0., line))
                    for plate in PLATES for line in vocab
                    if (plate, CONTROL, 0., line) in counts}
        grouped = {}
        for drug, dose, line in keys:
            grouped.setdefault((drug, dose), []).append(line)
        conditions = []
        for (drug, dose), lines in grouped.items():
            response = np.array([[mean((plate, drug, dose, line)) - controls[plate, line]
                                  for line in lines] for plate in PLATES], dtype=np.float32)
            features = np.r_[fingerprints[drug], np.log1p(dose)].astype(np.float32)
            conditions.append(Condition(drug, dose, features,
                                        np.array([line_ids[line] for line in lines]), response))
        audit.update(genes=len(ids), official_shards=len(completed), cell_lines=len(vocab))
        return conditions, vocab, [row["ensembl_id"] for row in genes if row["ensembl_id"]], audit


def cross_plate_directions(conditions, rank):
    residuals = [item.residual() for item in conditions]
    a, b = np.concatenate(residuals, axis=1)
    del residuals

    def multiply(v):
        return (a.T @ (b @ v) + b.T @ (a @ v)) / (2 * len(a))

    size = a.shape[1]
    operator = LinearOperator((size, size), matvec=multiply, dtype=np.float32)
    start = np.random.default_rng(42).normal(size=size).astype(np.float32)
    values, vectors = eigsh(operator, k=min(rank, size - 1), which="LA", v0=start)
    positive = np.flatnonzero(values > 0)[::-1]
    if not positive.size:
        raise ValueError("No positive cross-plate direction in the training data")
    return np.ascontiguousarray(vectors[:, positive])


class ResponseModel(nn.Module):
    def __init__(self, features, lines, genes):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(features, 32), nn.Tanh(), nn.Linear(32, genes))
        self.specific = nn.Sequential(nn.Linear(features + lines, 32), nn.Tanh(), nn.Linear(32, genes))

    def forward(self, features, cell_features):
        shared = self.shared(features)
        residual = self.specific(torch.cat((features.expand(len(cell_features), -1),
                                           cell_features), dim=1))
        residual = residual - residual.mean(dim=0)
        return shared + residual, residual


def batch(item, identity, device):
    features = torch.from_numpy(item.features).to(device)
    cells = identity.index_select(0, torch.from_numpy(item.lines).to(device))
    observed = torch.from_numpy(item.response).to(device)
    return features, cells, observed
