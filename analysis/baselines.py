"""Simple baselines on the frozen drug-cv-v1 folds, scored exactly like cwrl.evaluate_cv
(per drug-dose group, mean over matched lines and genes; targets plate6, plate14 and plate_mean).

Models, all fitted on each fold's TRAIN drugs only (the drugs the neural models update on):
  zero                  no change from DMSO
  global_mean           mean training response, no cell-line term
  global_mean+line      mean training response + each cell line's mean within-group residual ("additive")
  ridge+line            kernel ridge on the Morgan fingerprint and log dose for the shared response
                        (alpha by exact leave-one-drug-out inside the training drugs) + the line term
Also writes per-drug replicate statistics (plate 6 vs plate 14)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cwrl.metadata import read_fingerprints
from .groups import load_group, load_index, residuals

ALPHAS = (1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6)


def _fit_kernel_ridge(x_train, y_train):
    """Linear kernel ridge with an unpenalised intercept: features standardised and responses centred on
    the fitting drugs. Returns a function alpha -> predictor(x_new)."""
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-8
    a = (x_train - mu) / sd; ym = y_train.mean(0)
    lam, v = np.linalg.eigh(a @ a.T); vty = v.T @ (y_train - ym)
    def predictor(alpha):
        weights = v @ (vty / (lam + alpha)[:, None])
        return lambda x_new: (((x_new - mu) / sd) @ a.T) @ weights + ym
    return predictor


def kernel_ridge(x_train, y_train, x_test, drugs):
    """Choose alpha by exact leave-one-drug-out inside the training drugs (refitting standardisation and
    centring each time), then refit on all training drugs."""
    drugs = np.asarray(drugs); errors = np.zeros(len(ALPHAS))
    for drug in np.unique(drugs):
        held = drugs == drug
        fit = _fit_kernel_ridge(x_train[~held], y_train[~held])
        for k, alpha in enumerate(ALPHAS):
            errors[k] += ((fit(alpha)(x_train[held]) - y_train[held]) ** 2).sum()
    alpha = ALPHAS[int(np.argmin(errors))]
    return _fit_kernel_ridge(x_train, y_train)(alpha)(x_test), alpha


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


def run(groups, splits, inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    meta = load_index(groups); idx = meta["index"]; n_lines, n_genes = len(meta["vocab"]), len(meta["genes"])
    fingerprints = read_fingerprints(inputs / "drug_metadata.parquet")
    x = np.array([np.r_[fingerprints[g["drug"]], np.log1p(g["dose"])] for g in idx], dtype=np.float64)
    shared = np.zeros((len(idx), n_genes), np.float32); replicate = []
    for g in idx:
        r = load_group(groups, g); shared[g["i"]] = r.mean(0).mean(0); res = residuals(r)
        replicate.append(dict(drug=g["drug"], dose_um=g["dose"], matched_lines=len(g["lines"]),
                              replicate_response_mse=float(((r[0] - r[1]) ** 2).mean()),
                              replicate_residual_mse=float(((res[0] - res[1]) ** 2).mean()),
                              interplate_response_corr=corr(r[0], r[1]),
                              interplate_residual_corr=float((res[0] * res[1]).mean() / np.sqrt(
                                  (res[0] ** 2).mean() * (res[1] ** 2).mean()))))
    write_csv(out / "replicate_by_drug.csv", replicate)
    rows = []
    for fold, split in json.loads(splits.read_text()).items():
        train, test = set(split["train"]), set(split["test"])
        tr = [g for g in idx if g["drug"] in train]; te = [g for g in idx if g["drug"] in test]
        line_sum = np.zeros((n_lines, n_genes), np.float32); line_n = np.zeros(n_lines)
        for g in tr:
            t = load_group(groups, g).mean(0); line_sum[g["lines"]] += t - t.mean(0); line_n[g["lines"]] += 1
        line_offset = line_sum / np.maximum(line_n, 1)[:, None]
        mean_train = shared[[g["i"] for g in tr]].mean(0)
        ridge, alpha = kernel_ridge(x[[g["i"] for g in tr]], shared[[g["i"] for g in tr]].astype(np.float64),
                                    x[[g["i"] for g in te]], [g["drug"] for g in tr])
        print(f"fold {fold}: {len(tr)} train drugs, ridge alpha {alpha:g}", flush=True)
        for j, g in enumerate(te):
            r = load_group(groups, g); truth = np.concatenate([r, r.mean(0, keepdims=True)])
            truth_res = truth - truth.mean(1, keepdims=True)
            lr = line_offset[g["lines"]]; lr = lr - lr.mean(0); none = np.zeros_like(lr)
            models = {"zero": (np.zeros((1, n_genes), np.float32), none), "global_mean": (mean_train[None], none),
                      "global_mean+line": (mean_train[None] + lr, lr),
                      "ridge+line": (ridge[j][None].astype(np.float32) + lr, lr)}
            for name, (full, resid) in models.items():
                for t, target in enumerate(("plate6", "plate14", "plate_mean")):
                    rows.append(dict(fold=fold, drug=g["drug"], dose_um=g["dose"], matched_lines=len(g["lines"]),
                                     model=name, target=target,
                                     response_mse=float(((np.broadcast_to(full, truth[t].shape) - truth[t]) ** 2).mean()),
                                     residual_mse=float(((resid - truth_res[t]) ** 2).mean())))
    write_csv(out / "simple_baselines_out_of_fold.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("groups", "splits", "inputs", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    a = p.parse_args()
    run(a.groups, a.splits, a.inputs, a.out)
