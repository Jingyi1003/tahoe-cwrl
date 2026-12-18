"""Workshop-paper figures from committed results plus the analysis outputs (analysis.* scripts).

  fig1_baselines            simple baselines vs the MLPs on the drug-cv-v1 folds (target: plate mean)
  fig2_offset_transfer      cell-line offsets help only on the plate they were estimated from
  fig3_seed_variation       CWRL-minus-baseline across seeds and folds
  fig4_per_drug_seeds       per-drug effects do not repeat across seeds
  fig5_power                paired seeds needed for 80% power
  fig6_drug_signal          reproducible drug-specific signal beyond the offset, by drug"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True})


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=200); plt.close(fig)


def mlp_by_drug(results):
    m = pd.read_csv(results / "drug_cv_out_of_fold.csv"); m = m[m.selected_on == "response_mse"]
    m = m.groupby(["drug", "model", "target"])[["response_mse", "residual_mse"]].mean().reset_index()
    m["model"] = m.model.map({"baseline": "MLP baseline", "cwrl": "MLP + CWRL"}); return m


def fig1(results, analysis, out):
    b = pd.read_csv(analysis / "simple_baselines_out_of_fold.csv")
    a = pd.concat([b.groupby(["drug", "model", "target"])[["response_mse", "residual_mse"]].mean().reset_index(),
                   mlp_by_drug(results)])
    means = a[a.target == "plate_mean"].groupby("model")[["response_mse", "residual_mse"]].mean()
    order = ["zero", "global_mean", "MLP + CWRL", "MLP baseline", "ridge+line", "global_mean+line"]
    names = {"zero": "Predict zero", "global_mean": "Training mean", "global_mean+line": "Mean + cell-line offset",
             "ridge+line": "Ridge (fingerprint) + cell-line offset", "MLP baseline": "MLP baseline", "MLP + CWRL": "MLP + CWRL"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, metric, title in zip(axs, ["response_mse", "residual_mse"], ["Full response", "Cell-line-specific residual"]):
        v = [means.loc[k, metric] * 1e4 for k in order]
        ax.barh(range(len(order)), v, height=.6,
                color=[GRAY if k in ("zero", "global_mean") else ORANGE if k.startswith("MLP") else BLUE for k in order])
        for i, x in enumerate(v):
            ax.text(x + .05, i, f"{x:.2f}", va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, color=INK); ax.set_xlabel("MSE vs. plate mean (×10⁻⁴)")
        ax.grid(axis="y", visible=False); ax.set_xlim(0, max(v) * 1.2)
    axs[0].set_yticks(range(len(order)), [names[k] for k in order]); save(fig, out, "fig1_baselines")
    return means


def fig2(analysis, results, out):
    t = pd.read_csv(analysis / "offset_transfer_by_drug.csv")
    t = t.groupby(["target", "offset_from", "drug"]).residual_mse.mean().groupby(["target", "offset_from"]).mean()
    mlp = mlp_by_drug(results); mlp = mlp[mlp.model == "MLP baseline"].groupby("target").residual_mse.mean()
    fig, ax = plt.subplots(figsize=(4.2, 2.6)); w = .25
    for i, target in enumerate(["plate6", "plate14"]):
        other = "plate14" if target == "plate6" else "plate6"
        vals = [t[target, "none"], t[target, other], t[target, target]]
        for j, (v, c, lab) in enumerate(zip(vals, [GRAY, ORANGE, BLUE], ["No offset", "Offset from the other plate",
                                                                         "Offset from the same plate"])):
            ax.bar(i + (j - 1) * w, v * 1e4, width=w * .92, color=c, label=lab if i == 0 else None)
        ax.plot([i - 1.5 * w, i + 1.5 * w], [mlp[target] * 1e4] * 2, color=INK, lw=1.2, ls="--",
                label="MLP baseline" if i == 0 else None)
    ax.set_xticks([0, 1], ["Test on plate 6", "Test on plate 14"]); ax.set_ylabel("Residual MSE (×10⁻⁴)")
    ax.grid(axis="x", visible=False); ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=2); ax.set_ylim(0, 6.6)
    save(fig, out, "fig2_offset_transfer"); return t


def fig3_to_5(results, analysis, out):
    sp = json.loads((analysis / "seed_power.json").read_text())
    fixed = np.array(list(sp["fixed_split_seed_means"].values())) * 1e5
    cv = np.array(list(sp["cv_fold_seed_mean_differences"].values())) * 1e5
    fig, ax = plt.subplots(figsize=(4.4, 2.6)); ax.axhline(0, color=INK2, lw=1)
    ax.scatter(np.linspace(-.12, .12, len(fixed)), fixed, s=36, color=ORANGE, zorder=3, edgecolor="white", lw=1.5)
    ax.scatter(1 + np.linspace(-.25, .25, len(cv)), cv, s=36, color=BLUE, zorder=3, edgecolor="white", lw=1.5)
    ax.set_xticks([0, 1], ["Fixed split\n5 seeds", "5-fold drug CV\n15 fold×seed runs"]); ax.set_xlim(-.6, 1.5)
    ax.set_ylabel("CWRL − baseline\nresidual MSE (×10⁻⁵)"); ax.grid(axis="x", visible=False)
    ax.text(1.48, ax.get_ylim()[0] * .92, "below 0 favours CWRL", fontsize=7, color=INK2, ha="right")
    save(fig, out, "fig3_seed_variation")
    s = pd.read_csv(results / "seed_robustness_per_drug.csv")
    p = s.pivot_table(index=["seed", "drug"], columns="model", values="residual_mse").reset_index()
    p["d"] = p.cwrl - p.baseline; p["r"] = p.d - p.groupby("seed").d.transform("mean")
    wide = p.pivot_table(index="drug", columns="seed", values="r") * 1e5
    fig, ax = plt.subplots(figsize=(3.0, 2.8)); lim = np.abs(wide[[42, 43]].values).max() * 1.1
    ax.scatter(wide[42], wide[43], s=30, color=BLUE, edgecolor="white", lw=1.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.axhline(0, color=GRAY, lw=.8); ax.axvline(0, color=GRAY, lw=.8)
    ax.set_xlabel("Seed 42: per-drug effect (×10⁻⁵)"); ax.set_ylabel("Seed 43: per-drug effect (×10⁻⁵)")
    ax.set_title(f"r = {wide[42].corr(wide[43]):.2f}; mean over seed pairs {sp['per_drug_cross_seed_corr_mean']:.2f}",
                 fontsize=8, color=INK)
    save(fig, out, "fig4_per_drug_seeds")
    sd = sp["sd_per_seed_run"]; deltas = np.logspace(-6, np.log10(5e-5), 60)
    fig, ax = plt.subplots(figsize=(3.6, 2.7)); ax.loglog(deltas * 1e5, ((1.96 + .84) * sd / deltas) ** 2, color=BLUE, lw=2)
    for d, lab in [(9.9e-6, "single-split\nestimate"), (1.8e-6, "5-fold CV\n|estimate|")]:
        n = ((1.96 + .84) * sd / d) ** 2
        ax.scatter([d * 1e5], [n], color=ORANGE, s=40, zorder=3, edgecolor="white", lw=1.5)
        ax.text(d * 1e5 * 1.15, n * 1.15, f"{lab}: ≈{n:.0f} seeds", fontsize=7, color=INK)
    ax.set_xlabel("True effect on residual MSE (×10⁻⁵)"); ax.set_ylabel("Paired seeds for 80% power")
    save(fig, out, "fig5_power")


def fig6(analysis, out, top=15):
    e = pd.read_csv(analysis / "drug_excess_signal.csv").head(top).iloc[::-1]
    label = [f"{d.split(' (')[0]}  ·  {m}" if isinstance(m, str) and m != "unclear" else d.split(" (")[0]
             for d, m in zip(e.drug, e.moa_fine)]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.barh(range(len(e)), e.excess_reproducible_var * 1e4, color=BLUE, height=.65)
    ax.set_yticks(range(len(e)), label, fontsize=7.5); ax.set_xscale("log")
    ax.set_xlabel("Reproducible drug-specific signal (×10⁻⁴, log scale)"); ax.grid(axis="y", visible=False)
    save(fig, out, "fig6_drug_signal")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results")); p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    print(fig1(a.results, a.analysis, a.out)); print(fig2(a.analysis, a.results, a.out)); fig3_to_5(a.results, a.analysis, a.out); fig6(a.analysis, a.out)
