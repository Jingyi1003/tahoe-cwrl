"""Seed variation and power for the CWRL-minus-baseline comparison, from committed result tables only.

Fixed split (results/seed_robustness_per_drug.csv): decompose per-drug differences into a seed-level shift
shared by all drugs and drug-by-seed noise; simulate how often a single seed with a drug bootstrap declares
a difference when the true effect is zero; estimate the paired seeds needed for 80% power (seed as the unit).
5-fold CV (results/drug_cv_out_of_fold.csv): fold-seed mean differences and cross-seed agreement per drug."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(results, out, simulations=4000, metric="residual_mse"):
    s = pd.read_csv(results / "seed_robustness_per_drug.csv")
    p = s.pivot_table(index=["seed", "drug"], columns="model", values=metric).reset_index()
    p["diff"] = p.cwrl - p.baseline; n_drugs = p.drug.nunique()
    seed_means = p.groupby("seed")["diff"].mean()
    p["within"] = p["diff"] - p.groupby("seed")["diff"].transform("mean")
    noise_sd = p["within"].std(); shift_sd = np.sqrt(max(seed_means.var(ddof=1) - noise_sd ** 2 / n_drugs, 0))
    wide = p.pivot_table(index="drug", columns="seed", values="within")
    cross_seed = wide.corr().values[np.triu_indices(wide.shape[1], 1)]
    rng = np.random.default_rng(0); false_positive = 0
    for _ in range(simulations):
        x = rng.normal(rng.normal(0, shift_sd), noise_sd, n_drugs)
        boot = x[rng.integers(n_drugs, size=(2000, n_drugs))].mean(1); lo, hi = np.quantile(boot, [.025, .975])
        false_positive += (hi < 0) or (lo > 0)
    run_sd = np.sqrt(shift_sd ** 2 + noise_sd ** 2 / n_drugs)
    seeds_for = lambda effect: float(((1.96 + 0.84) * run_sd / effect) ** 2)
    cv = pd.read_csv(results / "drug_cv_out_of_fold.csv")
    cv = cv[(cv.selected_on == "response_mse") & (cv.target == "plate_mean")]
    q = cv.pivot_table(index=["fold", "seed", "drug"], columns="model", values=metric).reset_index()
    q["diff"] = q.cwrl - q.baseline
    fold_seed = q.groupby(["fold", "seed"])["diff"].mean()
    report = dict(metric=metric, fixed_split_seed_means=seed_means.to_dict(), seed_shift_sd=shift_sd,
                  drug_by_seed_sd=noise_sd, sd_per_seed_run=run_sd,
                  per_drug_cross_seed_corr_mean=float(cross_seed.mean()),
                  single_seed_drug_bootstrap_false_positive_rate=false_positive / simulations,
                  seeds_for_80pct_power={"single_split_estimate_9.9e-6": seeds_for(9.9e-6),
                                         "cv_estimate_1.8e-6": seeds_for(1.8e-6)},
                  cv_fold_seed_mean_differences={f"{f}-{s}": v for (f, s), v in fold_seed.items()})
    (out / "seed_power.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, dict)}, indent=1, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results")); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    run(a.results, a.out)
