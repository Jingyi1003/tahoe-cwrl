"""Multi-panel figures for the course paper, built from committed result tables.

  Figure1  study design, baseline G2/M fraction across plates, stability of the cell-line offset
  Figure2  RQ1: example drugs, per-drug associations, drug x pathway heatmap, offset vs drug-specific by pathway
  Figure3  RQ2: per-drug errors by model, offset transfer between plates, seed-to-seed variation
Supplementary panels reuse analysis.figures and analysis.figures_rq1."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage

from .figures import BLUE, GRAY, INK, INK2, ORANGE, mlp_by_drug, save
from .figures_rq1 import bh, p_of

AQUA, YELLOW, MAGENTA = "#00b894", "#f2a600", "#ee7fac"
DIVERGING = LinearSegmentedColormap.from_list("bgo", [BLUE, "#ededed", ORANGE])


def label(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom")


def box(ax, xy, w, h, text, color="#f4f6f8", edge=INK2, size=7.2):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=color, ec=edge, lw=.8))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=INK2, lw=.9))


def names_for(meta_path):
    m = pd.read_parquet(meta_path, columns=["cell_name", "Cell_ID_Cellosaur", "Organ"]).drop_duplicates("Cell_ID_Cellosaur")
    return m.set_index("Cell_ID_Cellosaur")


def figure1(a, out, meta):
    fig = plt.figure(figsize=(7.2, 5.4)); gs = fig.add_gridspec(2, 3, height_ratios=[.95, 1], hspace=.42, wspace=.55)
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(-0.01, 1.0); ax.set_ylim(0.0, 0.92); ax.axis("off"); label(ax, "A", x=-0.02, y=.98)
    box(ax, (0.0, 0.55), 0.17, 0.3, "50 cancer cell lines\npooled in each well\n(Tahoe-100M)")
    box(ax, (0.22, 0.68), 0.15, 0.17, "Plate 6", "#e6f0fc"); box(ax, (0.22, 0.45), 0.15, 0.17, "Plate 14", "#fdeee6")
    box(ax, (0.41, 0.47), 0.24, 0.4, "Response =\ntreated − same-plate\nDMSO (pseudobulk;\n4,514 paired conditions,\n94 drugs)", size=6.8)
    box(ax, (0.69, 0.72), 0.3, 0.16, "Drug-specific response", "#ffffff")
    box(ax, (0.69, 0.47), 0.3, 0.2, "Drug-independent cell-line offset\n= cell-cycle-linked biology\n+ shared DMSO-control noise", "#fff6e0")
    for y in (0.765, 0.535):
        arrow(ax, (0.17, 0.7), (0.22, y))
    arrow(ax, (0.37, 0.765), (0.41, 0.72)); arrow(ax, (0.37, 0.535), (0.41, 0.6))
    arrow(ax, (0.65, 0.74), (0.69, 0.8)); arrow(ax, (0.65, 0.6), (0.69, 0.57))
    box(ax, (0.12, 0.04), 0.36, 0.26, "RQ1  Does baseline cell-cycle composition\nshape the response? Same- vs cross-plate\nassociations, offset vs drug-specific part", "#eef7f4")
    box(ax, (0.56, 0.04), 0.4, 0.26, "RQ2  Does a cross-plate loss (CWRL) help on\nunseen drugs? Drug-grouped CV, simple\nbaselines, cross-plate scoring, seeds", "#eef3fb")
    arrow(ax, (0.79, 0.47), (0.72, 0.30)); arrow(ax, (0.79, 0.47), (0.33, 0.30))
    # B: G2/M fraction across plates
    f = pd.read_csv(a / "cell_cycle_fractions.csv").join(meta, on="cell_line")
    top = f.Organ.value_counts().index[:4]; colors = dict(zip(top, [BLUE, ORANGE, AQUA, YELLOW]))
    ax = fig.add_subplot(gs[1, 0]); label(ax, "B", x=-0.3, y=1.08)
    for organ, sub in f.groupby(f.Organ.where(f.Organ.isin(top), "Other")):
        ax.scatter(sub.g2m_fraction_plate6 * 100, sub.g2m_fraction_plate14 * 100, s=16, lw=.4, ec="white",
                   color=colors.get(organ, GRAY), label=organ)
    ax.plot([0, 60], [0, 60], color=INK2, lw=.7, ls="--"); ax.set_xlim(0, 60); ax.set_ylim(0, 60)
    r = np.corrcoef(f.g2m_fraction_plate6, f.g2m_fraction_plate14)[0, 1]
    ax.set_xlabel("DMSO G2/M cells, plate 6 (%)", fontsize=8); ax.set_ylabel("Plate 14 (%)", fontsize=8)
    ax.set_title(f"Baseline G2/M fraction (r = {r:.2f})", fontsize=8.5, color=INK); ax.legend(fontsize=6, frameon=False, loc="upper left")
    # C: offset stability
    c = pd.read_csv(a / "cell_line_offsets.csv")
    ax = fig.add_subplot(gs[1, 1]); label(ax, "C", x=-0.3, y=1.08); rng = np.random.default_rng(0)
    for i, (col, lab) in enumerate([("split_half_corr_plate6", "Within\nplate 6"), ("split_half_corr_plate14", "Within\nplate 14"),
                                    ("cross_plate_corr", "Across\nplates")]):
        ax.scatter(i + rng.uniform(-.15, .15, len(c)), c[col], s=9, color=BLUE if i < 2 else ORANGE, lw=0, alpha=.8)
        ax.plot([i - .25, i + .25], [c[col].median()] * 2, color=INK, lw=1.8)
    ax.set_xticks(range(3), ["Within\nplate 6", "Within\nplate 14", "Across\nplates"], fontsize=7)
    ax.set_ylabel("Offset correlation", fontsize=8); ax.set_title("Offset stability per cell line", fontsize=8.5, color=INK); ax.grid(axis="x", visible=False)
    # D: offset size vs control cells
    ax = fig.add_subplot(gs[1, 2]); label(ax, "D", x=-0.3, y=1.08)
    for p, col in (("plate6", BLUE), ("plate14", ORANGE)):
        ax.scatter(c[f"dmso_cells_{p}"], c[f"offset_rms_{p}"] * 100, s=12, color=col, lw=0, alpha=.85, label=p.replace("plate", "Plate "))
    ax.set_xscale("log"); ax.set_xlabel("DMSO control cells", fontsize=8); ax.set_ylabel("Offset size (RMS, ×10⁻²)", fontsize=8)
    ax.set_title("Larger offsets with fewer controls", fontsize=8.5, color=INK); ax.legend(fontsize=6.5, frameon=False)
    save(fig, out, "Figure1")


def figure2(a, out, meta):
    d = pd.read_csv(a / "cell_cycle_by_drug_and_set.csv"); o = pd.read_csv(a / "cell_cycle_offset_by_set.csv")
    resp = pd.read_csv(a / "g2m_response_by_condition.csv"); fr = pd.read_csv(a / "cell_cycle_fractions.csv").set_index("cell_line")
    fig = plt.figure(figsize=(7.2, 8.8)); gs = fig.add_gridspec(3, 6, height_ratios=[.8, .9, 1.45], hspace=.55, wspace=1.2)
    # A: three example drugs
    for k, drug in enumerate(["Quinestrol", "Docetaxel", "Idarubicin (hydrochloride)"]):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2]);
        if k == 0: label(ax, "A", x=-0.3)
        sub = resp[resp.drug == drug]
        for p, col in (("plate6", BLUE), ("plate14", ORANGE)):
            x = fr.loc[sub.cell_line, f"g2m_fraction_{p}"].values * 100; y = sub[f"g2m_response_{p}"].values * 100
            ax.scatter(x, y, s=9, color=col, lw=0, alpha=.8, label=p.replace("plate", "Plate "))
            b = np.polyfit(x, y, 1); xs = np.array([x.min(), x.max()]); ax.plot(xs, np.polyval(b, xs), color=col, lw=1.2)
        ax.axhline(0, color=INK2, lw=.6); ax.set_title(drug.split(" (")[0], fontsize=8.5, color=INK)
        ax.set_xlabel("DMSO G2/M cells (%)", fontsize=7.5)
        if k == 0:
            ax.set_ylabel("G2/M response (×10⁻²)", fontsize=7.5); ax.legend(fontsize=6, frameon=False)
    # B: per-drug correlations, full vs drug-specific
    g = d[d.gene_set == "G2M_CHECKPOINT"]; rng = np.random.default_rng(0)
    cols = [("same_6", "Same\n6"), ("same_14", "Same\n14"), ("cross_6to14", "Cross\n6→14"), ("cross_14to6", "Cross\n14→6")]
    row2 = gs[1, :].subgridspec(1, 3, width_ratios=[1, 1, 1.2], wspace=.9)
    for j, (kind, title) in enumerate([("response", "Full G2/M response"), ("excess", "Drug-specific part")]):
        ax = fig.add_subplot(row2[j]);
        if j == 0: label(ax, "B", x=-0.42)
        for i, (cname, lab) in enumerate(cols):
            v = g[f"r_{kind}_{cname}"].values
            ax.scatter(i + rng.uniform(-.17, .17, len(v)), v, s=6, lw=0, alpha=.6, color=ORANGE if cname.startswith("same") else BLUE)
            ax.plot([i - .28, i + .28], [v.mean()] * 2, color=INK, lw=1.8)
        ax.axhline(0, color=INK2, lw=.7); ax.set_xticks(range(4), [l for _, l in cols], fontsize=6.3); ax.set_ylim(-.75, .75)
        ax.set_title(title, fontsize=8.5, color=INK); ax.grid(axis="x", visible=False)
        if j == 0: ax.set_ylabel("r with DMSO G2/M fraction\n(one point per drug)", fontsize=7.5)
    # C: heatmap drugs x pathways (drug-specific, cross-plate)
    d["exc"] = (d.r_excess_cross_6to14 + d.r_excess_cross_14to6) / 2
    mat = d.pivot_table(index="drug", columns="gene_set", values="exc")
    hm = d[d.gene_set == "G2M_CHECKPOINT"].set_index("drug")
    pmax = np.maximum(p_of(hm.r_excess_cross_6to14.values, hm.n_lines.values), p_of(hm.r_excess_cross_14to6.values, hm.n_lines.values))
    keep_d = hm.index[(bh(pmax) < .1) & (np.sign(hm.r_excess_cross_6to14) == np.sign(hm.r_excess_cross_14to6)).values]
    keep_s = mat.loc[keep_d].abs().mean().sort_values(ascending=False).index[:18]
    m = mat.loc[keep_d, keep_s]
    m = m.iloc[leaves_list(linkage(m.values, "average")), leaves_list(linkage(m.values.T, "average"))]
    row3 = gs[2, :].subgridspec(1, 2, width_ratios=[.17, 1], wspace=0)
    ax = fig.add_subplot(row3[1]); label(ax, "C", x=-0.2)
    im = ax.imshow(m.values, cmap=DIVERGING, vmin=-.6, vmax=.6, aspect="auto")
    ax.set_yticks(range(len(m)), [x.split(" (")[0] for x in m.index], fontsize=6.5)
    ax.set_xticks(range(m.shape[1]), [s.replace("_", " ").title() for s in m.columns], fontsize=6.2, rotation=45, ha="right")
    ax.grid(False); cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.015); cb.ax.tick_params(labelsize=6)
    cb.set_label("Cross-plate r, drug-specific part", fontsize=6.5)
    ax.set_title("Drugs with a reproducible drug-specific G2/M dependence", fontsize=8.5, color=INK)
    # D: pathway level, offset vs drug-specific
    s = d.groupby("gene_set").exc.mean().to_frame().join(o.set_index("gene_set"))
    s["off"] = s[["r_offset_cross_6to14", "r_offset_cross_14to6"]].mean(axis=1)
    s = s.sort_values("off"); s = pd.concat([s.head(6), s.tail(5)])
    ax = fig.add_subplot(row2[2]); label(ax, "D", x=-0.78); y = np.arange(len(s))
    ax.barh(y + .2, s.off, height=.38, color=BLUE, label="Offset"); ax.barh(y - .2, s.exc, height=.38, color=GRAY, label="Drug-specific")
    ax.set_yticks(y, [n.replace("_", " ").title().replace(" Response","").replace(" Signaling","") for n in s.index], fontsize=5.8); ax.axvline(0, color=INK2, lw=.7)
    ax.set_xlabel("Cross-plate r", fontsize=7.5); ax.grid(axis="y", visible=False)
    ax.legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(.35, -.3), ncol=2)
    ax.set_title("By pathway", fontsize=8.5, color=INK)
    save(fig, out, "Figure2")


def figure3(results, a, out):
    b = pd.read_csv(a / "simple_baselines_out_of_fold.csv")
    allm = pd.concat([b.groupby(["drug", "model", "target"])[["residual_mse"]].mean().reset_index(), mlp_by_drug(results)])
    allm = allm[allm.target == "plate_mean"].pivot(index="drug", columns="model", values="residual_mse") * 1e4
    order = [("zero", "Zero"), ("global_mean", "Training\nmean"), ("MLP baseline", "MLP"), ("MLP + CWRL", "MLP +\nCWRL"),
             ("global_mean+line", "Mean +\noffset")]
    fig = plt.figure(figsize=(7.2, 5.0)); gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=.6, wspace=.35)
    ax = fig.add_subplot(gs[:, 0]); label(ax, "A", x=-0.12); rng = np.random.default_rng(1)
    for i, (k, lab) in enumerate(order):
        v = allm[k].values
        ax.scatter(i + rng.uniform(-.22, .22, len(v)), v, s=7, lw=0, alpha=.55,
                   color=GRAY if k in ("zero", "global_mean") else ORANGE if k.startswith("MLP") else BLUE)
        ax.plot([i - .32, i + .32], [v.mean()] * 2, color="#ec4647", lw=2)
    for i in range(len(allm)):
        pass
    ax.set_xticks(range(len(order)), [l for _, l in order], fontsize=7.5); ax.set_yscale("log")
    ax.set_ylabel("Residual MSE per held-out drug (×10⁻⁴, log)", fontsize=8); ax.grid(axis="x", visible=False)
    ax.set_title("Per-drug test error, five drug folds", fontsize=8.5, color=INK)
    wins = int((allm["global_mean+line"] < allm["MLP baseline"]).sum())
    ax.text(.98, .02, f"Mean + offset < MLP on {wins}/94 drugs", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    t = pd.read_csv(a / "offset_transfer_by_drug.csv").groupby(["target", "offset_from", "drug"]).residual_mse.mean().groupby(["target", "offset_from"]).mean()
    ax = fig.add_subplot(gs[0, 1]); label(ax, "B", x=-0.3, y=1.08); w = .26
    for i, target in enumerate(["plate6", "plate14"]):
        other = "plate14" if target == "plate6" else "plate6"
        for j, (src, col, lab) in enumerate([("none", GRAY, "None"), (other, ORANGE, "Other plate"), (target, BLUE, "Same plate")]):
            ax.bar(i + (j - 1) * w, t[target, src] * 1e4, width=w * .92, color=col, label=lab if i == 0 else None)
    ax.set_xticks([0, 1], ["Plate 6", "Plate 14"], fontsize=7.5); ax.set_ylabel("Residual MSE (×10⁻⁴)", fontsize=7.5)
    ax.set_title("Offset estimated from…", fontsize=8.5, color=INK); ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0))
    ax.set_ylim(0, 6.5); ax.grid(axis="x", visible=False)
    sp = json.loads((a / "seed_power.json").read_text())
    fixed = np.array(list(sp["fixed_split_seed_means"].values())) * 1e5; cv = np.array(list(sp["cv_fold_seed_mean_differences"].values())) * 1e5
    ax = fig.add_subplot(gs[1, 1]); label(ax, "C", x=-0.3, y=1.08); ax.axhline(0, color=INK2, lw=.8)
    ax.scatter(np.linspace(-.12, .12, len(fixed)), fixed, s=22, color=ORANGE, ec="white", lw=1)
    ax.scatter(1 + np.linspace(-.25, .25, len(cv)), cv, s=22, color=BLUE, ec="white", lw=1)
    ax.set_xticks([0, 1], ["Fixed split\n5 seeds", "Drug CV\n15 runs"], fontsize=7.5); ax.set_xlim(-.5, 1.5)
    ax.set_ylabel("CWRL − MLP (×10⁻⁵)", fontsize=7.5); ax.set_title("CWRL effect across seeds", fontsize=8.5, color=INK); ax.grid(axis="x", visible=False)
    save(fig, out, "Figure3")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results")); p.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    p.add_argument("--cell-line-metadata", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); meta = names_for(a.cell_line_metadata)
    figure1(a.analysis, a.out, meta); figure2(a.analysis, a.out, meta); figure3(a.results, a.analysis, a.out)
