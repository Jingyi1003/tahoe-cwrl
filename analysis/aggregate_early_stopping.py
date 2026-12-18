"""Combine per-seed outputs of analysis.evaluate_early_stopping into results/early_stopping_five_seeds.{json,csv}.

For each pair of (protocol, model) it reports per-seed differences a - b, the means, and how many seeds favour a
(lower MSE, or higher correlation)."""
import argparse
import csv
import json
from pathlib import Path

import statistics

METRICS = ("residual_mse", "response_mse", "residual_correlation")
COMPARISONS = {"baseline_early_minus_fixed": (("early_stop", "baseline"), ("fixed_60", "baseline")),
               "cwrl_early_minus_fixed": (("early_stop", "cwrl"), ("fixed_60", "cwrl")),
               "early_cwrl_minus_baseline": (("early_stop", "cwrl"), ("early_stop", "baseline")),
               "fixed_cwrl_minus_baseline": (("fixed_60", "cwrl"), ("fixed_60", "baseline"))}


def run(inputs, out):
    reports = sorted((json.loads(p.read_text()) for p in inputs), key=lambda r: r["seed"])
    rows = []
    for report in reports:
        for protocol in ("fixed_60", "early_stop"):
            for model in ("baseline", "cwrl"):
                entry = report["results"][protocol][model]
                rows.append(dict(seed=report["seed"], protocol=protocol, model=model,
                                 epochs_run=entry["epochs_run"], checkpoint_epoch=entry["checkpoint_epoch"],
                                 val_residual_mse=entry["selected_validation_residual_mse"], **entry["test"]))
    lookup = {(r["seed"], r["protocol"], r["model"]): r for r in rows}
    seeds = [r["seed"] for r in reports]
    comparisons = {}
    for name, (a, b) in COMPARISONS.items():
        comparisons[name] = {}
        for metric in METRICS:
            va = [lookup[(s, *a)][metric] for s in seeds]; vb = [lookup[(s, *b)][metric] for s in seeds]
            better = [(x > y) if metric.endswith("correlation") else (x < y) for x, y in zip(va, vb)]
            comparisons[name][metric] = dict(by_seed={str(s): x - y for s, x, y in zip(seeds, va, vb)},
                                             mean_a=statistics.fmean(va), mean_b=statistics.fmean(vb),
                                             mean_difference=statistics.fmean([x - y for x, y in zip(va, vb)]),
                                             seeds_favoring_a=int(sum(better)))
    (out / "early_stopping_five_seeds.json").write_text(json.dumps(
        dict(comparisons=comparisons, rows=rows, seed_reports=reports), indent=2) + "\n")
    with (out / "early_stopping_five_seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, nargs="+", required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    run(a.inputs, a.out)
