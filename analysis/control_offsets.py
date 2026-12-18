"""Where the drug-independent cell-line offset comes from.

Every treated condition of a cell line on a plate subtracts the same pooled DMSO mean, so noise in that
control estimate becomes an offset shared by all drugs on that plate. This script
  1. estimates the offset per plate (mean within-group residual of each line over drug-dose groups),
  2. checks its stability across disjoint drug halves on the same plate and across plates,
  3. relates its size to the number of DMSO control cells,
  4. scores, on the drug-cv-v1 folds, offsets fitted on TRAIN drugs from plate 6, plate 14 or their mean
     against each single plate of the test drugs (residual MSE as in cwrl.evaluate_cv).
A model that gains only with same-plate offsets is exploiting the shared control term."""
import argparse
import json
from pathlib import Path

import numpy as np

from .baselines import corr, write_csv
from .groups import load_group, load_index, residuals


def run(groups, splits, out):
    out.mkdir(parents=True, exist_ok=True)
    meta = load_index(groups); idx = meta["index"]; vocab = meta["vocab"]; n_lines, n_genes = len(vocab), len(meta["genes"])
    halves = set(np.random.default_rng(0).permutation(sorted({g["drug"] for g in idx}))[:len(idx) // 2])
    sums = np.zeros((2, 2, n_lines, n_genes)); counts = np.zeros((2, n_lines))   # half x plate x line x gene
    for g in idx:
        h = int(g["drug"] in halves); sums[h][:, g["lines"]] += residuals(load_group(groups, g)); counts[h, g["lines"]] += 1
    total, n = sums.sum(0), counts.sum(0)
    offsets = (total / n[None, :, None]).astype(np.float32); half = sums / counts[:, None, :, None]
    np.savez(out / "offsets_all_drugs.npz", sums=total.astype(np.float32), counts=n, offsets=offsets)
    rows = [dict(cell_line=name, n_groups=int(n[l]),
                 dmso_cells_plate6=meta["control_cells"]["plate6"][name],
                 dmso_cells_plate14=meta["control_cells"]["plate14"][name],
                 offset_rms_plate6=float(np.sqrt((offsets[0, l] ** 2).mean())),
                 offset_rms_plate14=float(np.sqrt((offsets[1, l] ** 2).mean())),
                 cross_plate_corr=corr(offsets[0, l], offsets[1, l]),
                 split_half_corr_plate6=corr(half[0, 0, l], half[1, 0, l]),
                 split_half_corr_plate14=corr(half[0, 1, l], half[1, 1, l]))
            for l, name in enumerate(vocab)]
    write_csv(out / "cell_line_offsets.csv", rows)
    scored = []
    for fold, split in json.loads(splits.read_text()).items():
        train, test = set(split["train"]), set(split["test"])
        s = np.zeros((2, n_lines, n_genes), np.float32); c = np.zeros(n_lines)
        for g in idx:
            if g["drug"] in train:
                s[:, g["lines"]] += residuals(load_group(groups, g)); c[g["lines"]] += 1
        o = s / np.maximum(c, 1)[None, :, None]
        sources = {"none": np.zeros_like(o[0]), "plate6": o[0], "plate14": o[1], "plate_mean": o.mean(0)}
        for g in idx:
            if g["drug"] not in test:
                continue
            res = residuals(load_group(groups, g))
            for source, offset in sources.items():
                pred = offset[g["lines"]]; pred = pred - pred.mean(0)
                for t, target in enumerate(("plate6", "plate14")):
                    scored.append(dict(fold=fold, drug=g["drug"], offset_from=source, target=target,
                                       residual_mse=float(((pred - res[t]) ** 2).mean())))
    write_csv(out / "offset_transfer_by_drug.csv", scored)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("groups", "splits", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    a = p.parse_args()
    run(a.groups, a.splits, a.out)
