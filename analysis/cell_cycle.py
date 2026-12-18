"""RQ1: does a cell line's baseline cell-cycle composition predict its transcriptional drug response?

x = fraction of DMSO cells annotated G2M (or S) for a cell line on a plate (Tahoe cell-level phase calls,
    aggregated in a CSV with columns plate, sample, cell_line, phase, cells).
y = Hallmark gene-set score of the response (mean over the set's genes of treated minus same-plate DMSO,
    mean log1p CP10K), per drug-dose group and cell line.
Because y subtracts the same DMSO pool that x is counted from, noise in that pool enters both. Each
association is therefore computed same-plate (x and y from one plate) and cross-plate (x from one plate,
y from the other); only the cross-plate estimate is free of the shared control.
The response is also split into the drug-independent offset (mean within-group residual of the line over
all drug-dose groups, per plate) and the drug-specific excess (residual minus the leave-this-drug-out offset)."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .baselines import write_csv
from .directions import hallmark_masks
from .groups import load_group, load_index

COMBOS = {"same_6": (0, 0), "same_14": (1, 1), "cross_6to14": (0, 1), "cross_14to6": (1, 0)}


def pearson(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def run(groups, phases, inputs, gmt, out):
    out.mkdir(parents=True, exist_ok=True)
    meta = load_index(groups); idx = meta["index"]; vocab = meta["vocab"]
    counts = Counter()
    for r in csv.DictReader(phases.open()):
        counts[r["plate"], r["cell_line"], r["phase"]] += int(r["cells"])
    frac = {phase: np.array([[counts[p, l, phase] / sum(counts[p, l, z] for z in ("G1", "S", "G2M"))
                              for l in vocab] for p in ("plate6", "plate14")]) for phase in ("G2M", "S")}
    lookup = {r["ensembl_id"]: r["gene_symbol"] for r in pq.read_table(
        inputs / "gene_metadata.parquet", columns=["ensembl_id", "gene_symbol"]).to_pylist()}
    masks = hallmark_masks(gmt, np.array([lookup.get(e) for e in meta["genes"]], dtype=object))
    names = list(masks); m = np.stack([masks[n] for n in names], 1).astype(np.float32); m /= m.sum(0)
    annot = {r["drug"]: r for r in pq.read_table(inputs / "drug_metadata.parquet",
                                                  columns=["drug", "moa-broad", "moa-fine", "targets"]).to_pylist()}
    # set scores per group: response and within-group residual, (plate, line, set)
    scores = {}
    off_sum = np.zeros((2, len(vocab), len(names))); off_n = np.zeros(len(vocab))
    for g in idx:
        r = load_group(groups, g); s = r @ m; res = s - s.mean(1, keepdims=True)
        scores[g["i"]] = (s, res); off_sum[:, g["lines"]] += res; off_n[g["lines"]] += 1
    offset = off_sum / off_n[None, :, None]
    rows = []
    for g in idx:
        L = np.array(g["lines"]); s, res = scores[g["i"]]
        loo = (off_sum[:, L] - res) / (off_n[L] - 1)[None, :, None]
        excess = res - (loo - loo.mean(1, keepdims=True))
        info = annot.get(g["drug"], {})
        for k, name in enumerate(names):
            row = dict(drug=g["drug"], dose_um=g["dose"], moa_broad=info.get("moa-broad"), moa_fine=info.get("moa-fine"),
                       gene_set=name, n_lines=len(L))
            for combo, (px, py) in COMBOS.items():
                x = frac["G2M"][px, L]
                row[f"r_response_{combo}"] = pearson(x, s[py, :, k])
                row[f"slope_response_{combo}"] = float(np.polyfit(x, s[py, :, k], 1)[0])
                row[f"r_excess_{combo}"] = pearson(x, excess[py, :, k])
            row["mean_response"] = float(s[:, :, k].mean())
            rows.append(row)
    write_csv(out / "cell_cycle_by_drug_and_set.csv", rows)
    g2m = names.index("G2M_CHECKPOINT")
    write_csv(out / "g2m_response_by_condition.csv",
              [dict(drug=g["drug"], dose_um=g["dose"], cell_line=vocab[l],
                    g2m_response_plate6=float(scores[g["i"]][0][0, j, g2m]),
                    g2m_response_plate14=float(scores[g["i"]][0][1, j, g2m]))
               for g in idx for j, l in enumerate(g["lines"])])
    off_rows = []
    for k, name in enumerate(names):
        row = {"gene_set": name}
        for combo, (px, py) in COMBOS.items():
            row[f"r_offset_{combo}"] = pearson(frac["G2M"][px], offset[py, :, k])
        off_rows.append(row)
    write_csv(out / "cell_cycle_offset_by_set.csv", off_rows)
    line_rows = [dict(cell_line=l, **{f"g2m_fraction_{p}": float(frac["G2M"][i, j]) for i, p in enumerate(("plate6", "plate14"))},
                      **{f"s_fraction_{p}": float(frac["S"][i, j]) for i, p in enumerate(("plate6", "plate14"))})
                 for j, l in enumerate(vocab)]
    write_csv(out / "cell_cycle_fractions.csv", line_rows)
    print("G2M fraction cross-plate r =", pearson(frac["G2M"][0], frac["G2M"][1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("groups", "phases", "inputs", "gmt", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    a = p.parse_args()
    run(a.groups, a.phases, a.inputs, a.gmt, a.out)
