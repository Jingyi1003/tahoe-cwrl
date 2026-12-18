"""RQ1 figures (baseline cell-cycle composition vs drug response) from analysis.cell_cycle outputs.

  figR1_g2m_association     per-drug correlation of the G2M response with the DMSO G2M fraction, for the full
                            response and the drug-specific excess, same-plate vs cross-plate
  figR2_gene_sets           the same association across Hallmark sets: drug-independent offset vs drug-specific part
  figR3_drug_replication    per-drug excess correlations from the two cross-plate directions"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .figures import BLUE, GRAY, INK, INK2, ORANGE, save


def p_of(r, n):
    t = r * np.sqrt((n - 2) / (1 - r ** 2)); return 2 * stats.t.sf(np.abs(t), n - 2)


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out


def run(analysis, out):
    d = pd.read_csv(analysis / "cell_cycle_by_drug_and_set.csv"); o = pd.read_csv(analysis / "cell_cycle_offset_by_set.csv")
    g = d[d.gene_set == "G2M_CHECKPOINT"].copy()
    # Fig R1
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    cols = [("same_6", "Same plate\n(6)"), ("same_14", "Same plate\n(14)"), ("cross_6to14", "Cross\n6→14"), ("cross_14to6", "Cross\n14→6")]
    rng = np.random.default_rng(0)
    for ax, kind, title in zip(axs, ["response", "excess"], ["Full G2/M response", "Drug-specific part (offset removed)"]):
        for i, (c, lab) in enumerate(cols):
            v = g[f"r_{kind}_{c}"].values
            ax.scatter(i + rng.uniform(-.18, .18, len(v)), v, s=9, color=ORANGE if c.startswith("same") else BLUE, alpha=.6, lw=0)
            ax.plot([i - .28, i + .28], [v.mean()] * 2, color=INK, lw=2)
        ax.axhline(0, color=INK2, lw=.8); ax.set_xticks(range(4), [l for _, l in cols], fontsize=7.5)
        ax.set_title(title, fontsize=9, color=INK); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Correlation with DMSO G2/M fraction\n(one point per drug, 49 lines)")
    save(fig, out, "figR1_g2m_association")
    # Fig R2
    d["exc_cross"] = (d.r_excess_cross_6to14 + d.r_excess_cross_14to6) / 2
    s = d.groupby("gene_set").exc_cross.mean().to_frame().join(o.set_index("gene_set"))
    s["offset_cross"] = s[["r_offset_cross_6to14", "r_offset_cross_14to6"]].mean(axis=1)
    s = s.sort_values("offset_cross"); s = pd.concat([s.head(8), s.tail(6)])
    fig, ax = plt.subplots(figsize=(5.4, 3.9)); y = np.arange(len(s))
    ax.barh(y + .2, s.offset_cross, height=.38, color=BLUE, label="Drug-independent offset")
    ax.barh(y - .2, s.exc_cross, height=.38, color=GRAY, label="Drug-specific part (mean over drugs)")
    ax.set_yticks(y, [n.replace("_", " ").title() for n in s.index], fontsize=7.5); ax.axvline(0, color=INK2, lw=.8)
    ax.set_xlabel("Cross-plate correlation with DMSO G2/M fraction"); ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2)
    save(fig, out, "figR2_gene_sets")
    # Fig R3
    n = g.n_lines.values
    pmax = np.maximum(p_of(g.r_excess_cross_6to14.values, n), p_of(g.r_excess_cross_14to6.values, n))
    hit = (bh(pmax) < .1) & (np.sign(g.r_excess_cross_6to14) == np.sign(g.r_excess_cross_14to6)).values
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.scatter(g.r_excess_cross_6to14[~hit], g.r_excess_cross_14to6[~hit], s=14, color=GRAY, lw=0)
    ax.scatter(g.r_excess_cross_6to14[hit], g.r_excess_cross_14to6[hit], s=22, color=BLUE, edgecolor="white", lw=1)
    for _, r in g[hit].iterrows():
        name = r.drug.split(" (")[0]
        offsets = {"Docetaxel": (5, 2), "Idarubicin": (5, 4), "Trimetrexate": (6, -9), "Temsirolimus": (-62, -9),
                   "Homoharringtonine": (5, 2)}
        if name in offsets:
            ax.annotate(name, (r.r_excess_cross_6to14, r.r_excess_cross_14to6), fontsize=7, color=INK,
                        xytext=offsets[name], textcoords="offset points")
    lim = .75; ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.axhline(0, color=GRAY, lw=.6); ax.axvline(0, color=GRAY, lw=.6)
    rr = stats.pearsonr(g.r_excess_cross_6to14, g.r_excess_cross_14to6)[0]
    ax.set_xlabel("Plate-6 G2/M fraction → plate-14 response (r)"); ax.set_ylabel("Plate-14 G2/M fraction → plate-6 response (r)")
    ax.set_title(f"Drug-specific G2/M part, per drug (agreement r = {rr:.2f})", fontsize=8, color=INK)
    save(fig, out, "figR3_drug_replication")
    print("hits", int(hit.sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); run(a.analysis, a.out)
