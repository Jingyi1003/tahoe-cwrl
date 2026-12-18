"""Reproducible drug-specific, cell-line-specific signal beyond the additive offset.

For each drug-dose group, subtract the leave-this-drug-out offset of the SAME plate, which removes the
shared DMSO-control term, then measure what the two plates agree on:
  excess_reproducible_var = mean(excess_plate6 * excess_plate14), an estimate of signal variance that is
  free of noise independent between plates. Requires control_offsets.py output."""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .baselines import write_csv
from .groups import load_group, load_index, residuals


def run(groups, offsets_dir, inputs, out):
    meta = load_index(groups); idx = meta["index"]
    z = np.load(offsets_dir / "offsets_all_drugs.npz"); sums, counts = z["sums"], z["counts"]
    annotation = {r["drug"]: r for r in pq.read_table(
        inputs / "drug_metadata.parquet", columns=["drug", "targets", "moa-broad", "moa-fine"]).to_pylist()}
    rows = []
    for g in idx:
        lines = g["lines"]; r = load_group(groups, g); res = residuals(r)
        loo = (sums[:, lines] - res) / (counts[lines] - 1)[None, :, None]
        excess = res - (loo - loo.mean(1, keepdims=True))
        info = annotation.get(g["drug"], {})
        rows.append(dict(drug=g["drug"], dose_um=g["dose"], matched_lines=len(lines),
                         targets=info.get("targets"), moa_broad=info.get("moa-broad"), moa_fine=info.get("moa-fine"),
                         excess_reproducible_var=float((excess[0] * excess[1]).mean()),
                         excess_cross_plate_corr=float((excess[0] * excess[1]).mean() / np.sqrt(
                             (excess[0] ** 2).mean() * (excess[1] ** 2).mean())),
                         excess_var_plate6=float((excess[0] ** 2).mean()),
                         excess_var_plate14=float((excess[1] ** 2).mean()),
                         shared_response_rms=float(np.sqrt((r.mean(0).mean(0) ** 2).mean()))))
    rows.sort(key=lambda x: -x["excess_reproducible_var"])
    write_csv(out / "drug_excess_signal.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("groups", "offsets_dir", "inputs", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    a = p.parse_args()
    run(a.groups, a.offsets_dir, a.inputs, a.out)
