"""What the CWRL cross-plate directions represent.

Recomputes the directions as cwrl.model.cross_plate_directions does (top eigenvectors of the symmetrised
cross-plate covariance of within-group residuals), restricted to the K genes with the largest cross-plate
covariance so the matrix fits in memory; the share of the total cross-plate trace kept is reported.
Uses all drug-dose groups (descriptive; training estimates them from each fold's train drugs). For each
direction it reports Hallmark scores, the G2/M loading share, the share of cross-plate covariance that comes
from the drug-independent offset (exact decomposition, since drug excesses sum to zero within a line), and
the drugs contributing most. Hallmark score = mean z-scored loading over a set x sqrt(set size); it is
competitive and ignores gene-gene correlation, so read it descriptively. Requires control_offsets.py output."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .groups import load_group, load_index, residuals


def hallmark_masks(gmt, symbols):
    masks = {}
    for line in gmt.read_text().splitlines():
        fields = line.split("\t"); genes = set(fields[2:])
        mask = np.array([s in genes for s in symbols])
        if mask.sum() >= 10:
            masks[fields[0].removeprefix("HALLMARK_")] = mask
    return masks


def scores(weights, masks):
    z = (weights - weights.mean()) / weights.std()
    return {name: float(z[m].mean() * np.sqrt(m.sum())) for name, m in masks.items()}


def run(groups, offsets_dir, inputs, gmt, out, keep_genes, n_directions=4):
    meta = load_index(groups); idx = meta["index"]
    lookup = {r["ensembl_id"]: r["gene_symbol"] for r in pq.read_table(
        inputs / "gene_metadata.parquet", columns=["ensembl_id", "gene_symbol"]).to_pylist()}
    symbols = np.array([lookup.get(e) for e in meta["genes"]], dtype=object)
    diag = np.zeros(len(symbols)); n = 0
    for g in idx:
        res = residuals(load_group(groups, g)); diag += (res[0] * res[1]).sum(0); n += res.shape[1]
    keep = np.argsort(diag)[::-1][:keep_genes]
    cov = np.zeros((keep_genes, keep_genes))
    for g in idx:
        res = residuals(load_group(groups, g)[..., keep]).astype(np.float64); cov += res[0].T @ res[1]
    cov = (cov + cov.T) / (2 * n)
    values, vectors = np.linalg.eigh(cov); order = np.argsort(values)[::-1][:8]
    values, vectors = values[order], vectors[:, order]
    np.savez(out / "cwrl_directions.npz", values=values, vectors=vectors, genes=keep)
    masks = hallmark_masks(gmt, symbols[keep]); g2m = masks["G2M_CHECKPOINT"]
    z = np.load(offsets_dir / "offsets_all_drugs.npz"); offsets, counts = z["offsets"][..., keep], z["counts"]
    u = vectors[:, :n_directions]
    per_drug = np.array([(lambda res: ((res[0] @ u) * (res[1] @ u)).sum(0))(residuals(load_group(groups, g)[..., keep]))
                         for g in idx])
    offset_part = (counts[:, None] * (offsets[0] @ u) * (offsets[1] @ u)).sum(0)
    report = dict(kept_genes=keep_genes, kept_share_of_crossplate_trace=float(diag[keep].sum() / diag.sum()),
                  top2_share_of_kept_trace=float(values[:2].sum() / np.trace(cov)),
                  g2m_genes_kept=int(g2m.sum()), g2m_expected_loading_share=float(g2m.mean()), directions=[])
    for k in range(n_directions):
        top = sorted(scores(u[:, k], masks).items(), key=lambda x: -abs(x[1]))[:6]
        drivers = np.argsort(per_drug[:, k])[::-1][:5]
        report["directions"].append(dict(
            direction=k + 1, eigenvalue=float(values[k]), g2m_loading_share=float((u[g2m, k] ** 2).sum()),
            offset_share_of_crossplate_cov=float(offset_part[k] / per_drug[:, k].sum()), top_hallmarks=top,
            top_drugs=[(idx[j]["drug"], float(per_drug[j, k] / per_drug[:, k].sum())) for j in drivers]))
    full_masks = hallmark_masks(gmt, symbols); full = z["offsets"]; table = {}
    for l in range(full.shape[1]):
        s6, s14 = scores(full[0, l], full_masks), scores(full[1, l], full_masks)
        for name in s6:
            table.setdefault(name, []).append((s6[name], s14[name]))
    offset_hallmarks = sorted(({"hallmark": name, "mean_abs_score": float(np.abs(v).mean()),
                                "cross_plate_corr_of_scores": float(np.corrcoef(np.array(v).T)[0, 1]),
                                "frac_lines_same_sign": float(np.mean(np.sign(np.array(v)[:, 0]) == np.sign(np.array(v)[:, 1])))}
                               for name, v in table.items()), key=lambda r: -r["cross_plate_corr_of_scores"])
    report["offset_hallmarks"] = offset_hallmarks
    (out / "directions_report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("groups", "offsets_dir", "inputs", "gmt", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--keep-genes", type=int, default=6000)
    a = p.parse_args()
    run(a.groups, a.offsets_dir, a.inputs, a.gmt, a.out, a.keep_genes)
