"""Figures for the course paper, drawn from the committed result tables.

Every figure is drawn at its printed size (5.5 in, the ICLR text width), so fonts come out at 7 pt in the PDF.

  Figure1   study design, baseline G2/M share across plates, stability of the cell-line offset
  Figure2   RQ1: example drugs, per-drug correlations, replication of the drug-specific part, pathways
  Figure3   RQ2: per-drug test error, offset transfer between plates, CWRL effect across seeds
  FigureS1  pathway profiles of the drugs highlighted in Figure 2C
  FigureS2  reproducible drug-specific signal by drug
  FigureS3  paired seeds needed for 80% power

Usage:
  python -m analysis.paper_figures --cell-line-metadata input/cell_line_metadata.parquet --out paper/figures
"""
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

from .figures import mlp_by_drug
from .figures_rq1 import bh, p_of

WIDTH = 5.5                     # ICLR \textwidth in inches
P6, P14 = "#3b6ea8", "#d4793a"  # plate 6, plate 14
ACCENT = P6                     # anything measured across plates
NEUTRAL = "#a6a6a6"
LIGHT = "#d9d9d9"
INK = "#222222"
MUTED = "#595959"
DIVERGING = LinearSegmentedColormap.from_list("div", [P6, "#f4f4f4", P14])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.grid": False, "axes.titlepad": 3, "axes.labelpad": 2,
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": .4, "legend.borderaxespad": .2,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=300); plt.close(fig)


def panel(ax, letter, dx=0.0, dy=0.0):
    """Bold panel letter left of the axis labels, just above the top of the axes (figure coordinates)."""
    fig = ax.figure
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x0 + dx, ax.get_position().y1 + .025 + dy, letter, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def fmt(r):
    return f"{r:.2f}".replace("-", "\u2212")


def short_drug(x):
    return x.split(" (")[0]


PATHWAY_NAMES = {
    "G2M_CHECKPOINT": "G2/M checkpoint", "E2F_TARGETS": "E2F targets", "MYC_TARGETS_V1": "MYC targets v1",
    "MYC_TARGETS_V2": "MYC targets v2", "WNT_BETA_CATENIN_SIGNALING": "Wnt/β-catenin", "ESTROGEN_RESPONSE_EARLY": "Estrogen early",
    "INTERFERON_ALPHA_RESPONSE": "Interferon-α", "INTERFERON_GAMMA_RESPONSE": "Interferon-γ", "MYOGENESIS": "Myogenesis",
    "COAGULATION": "Coagulation", "COMPLEMENT": "Complement", "MITOTIC_SPINDLE": "Mitotic spindle", "DNA_REPAIR": "DNA repair",
    "TNFA_SIGNALING_VIA_NFKB": "TNF-α/NF-κB", "INFLAMMATORY_RESPONSE": "Inflammatory", "MTORC1_SIGNALING": "mTORC1",
    "UNFOLDED_PROTEIN_RESPONSE": "Unfolded protein", "OXIDATIVE_PHOSPHORYLATION": "Oxidative phos.",
    "EPITHELIAL_MESENCHYMAL_TRANSITION": "EMT", "SPERMATOGENESIS": "Spermatogenesis",
}


def pathway_name(s):
    return PATHWAY_NAMES.get(s, s.replace("_", " ").capitalize())


def names_for(meta_path):
    m = pd.read_parquet(meta_path, columns=["cell_name", "Cell_ID_Cellosaur", "Organ"]).drop_duplicates("Cell_ID_Cellosaur")
    return m.set_index("Cell_ID_Cellosaur")


def strip(ax, x, values, color, width=.16, size=4, rng=None, mean=True):
    rng = rng or np.random.default_rng(0)
    ax.scatter(x + rng.uniform(-width, width, len(values)), values, s=size, lw=0, color=color, alpha=.7, zorder=2)
    if mean:
        ax.plot([x - width - .08, x + width + .08], [np.mean(values)] * 2, color=INK, lw=1.2, zorder=3)


def drug_specific_hits(g):
    pmax = np.maximum(p_of(g.r_excess_cross_6to14.values, g.n_lines.values), p_of(g.r_excess_cross_14to6.values, g.n_lines.values))
    return (bh(pmax) < .1) & (np.sign(g.r_excess_cross_6to14.values) == np.sign(g.r_excess_cross_14to6.values))


# ----------------------------------------------------------------------------------------------------------------------
def schematic(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 20); ax.axis("off")

    def box(x, y, w, h, text, edge=INK, lw=.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=edge, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.8, color=INK, linespacing=1.15)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=MUTED, lw=.6, shrinkA=0, shrinkB=0))

    box(0, 11, 17, 7, "Treated cells\n(plate $p$)")
    ax.text(19.2, 14.5, "−", ha="center", va="center", fontsize=9)
    box(21.5, 11, 17, 7, "DMSO cells\n(same plate $p$)")
    arrow((39.5, 14.5), (44.5, 14.5))
    box(45.5, 11, 15, 7, "Response\n(pseudobulk)")
    ax.text(63, 14.5, "=", ha="center", va="center", fontsize=9)
    box(65.5, 13, 34.5, 5.6, "Drug-specific part")
    box(65.5, 3.4, 34.5, 8.2, "Drug-independent cell-line offset\ncell-cycle biology + DMSO control noise", edge=P14, lw=.9)
    ax.text(0, 4.6, "49 cell lines pooled per well, drugs repeated on plates 6 and 14\n(4,514 paired conditions, 94 drugs)",
            fontsize=6.3, color=MUTED, va="center", linespacing=1.25)


def figure1(a, out, meta):
    fig = plt.figure(figsize=(WIDTH, 2.85))
    gs = fig.add_gridspec(2, 3, height_ratios=[.66, 1], left=.085, right=.985, top=.96, bottom=.14, hspace=.42, wspace=.52)
    ax = fig.add_subplot(gs[0, :]); schematic(ax); fig.text(.012, .955, "A", fontsize=9, fontweight="bold", va="top")
    # B: G2/M share on the two plates
    f = pd.read_csv(a / "cell_cycle_fractions.csv").join(meta, on="cell_line")
    top = f.Organ.value_counts().index[:4]
    colors = dict(zip(top, ["#2f8f83", "#8a6bb0", "#b8a03a", "#b5566c"]))
    ax = fig.add_subplot(gs[1, 0])
    for organ, sub in f.groupby(f.Organ.where(f.Organ.isin(top), "Other")):
        ax.scatter(sub.g2m_fraction_plate6 * 100, sub.g2m_fraction_plate14 * 100, s=9, lw=0, color=colors.get(organ, NEUTRAL),
                   label=organ, zorder=2)
    ax.plot([0, 60], [0, 60], color=MUTED, lw=.5, ls=(0, (3, 2)), zorder=1); ax.set_xlim(0, 60); ax.set_ylim(0, 60)
    r = np.corrcoef(f.g2m_fraction_plate6, f.g2m_fraction_plate14)[0, 1]
    ax.text(58, 3, f"$r$ = {r:.2f}", ha="right", fontsize=6.5)
    ax.set_xlabel("G2/M cells in DMSO, plate 6 (%)"); ax.set_ylabel("Plate 14 (%)")
    ax.legend(loc="upper left", fontsize=5.8, labelspacing=.25, handletextpad=.1)
    panel(ax, "B")
    # C: offset stability
    c = pd.read_csv(a / "cell_line_offsets.csv"); rng = np.random.default_rng(0)
    ax = fig.add_subplot(gs[1, 1])
    for i, col in enumerate(["split_half_corr_plate6", "split_half_corr_plate14", "cross_plate_corr"]):
        strip(ax, i, c[col].values, NEUTRAL if i < 2 else ACCENT, rng=rng, mean=False)
        ax.plot([i - .26, i + .26], [c[col].median()] * 2, color=INK, lw=1.2, zorder=3)
    ax.set_xticks(range(3), ["Within\nplate 6", "Within\nplate 14", "Between\nplates"]); ax.set_xlim(-.6, 2.6)
    ax.set_ylim(-.2, 1.05); ax.set_ylabel("Offset correlation per cell line")
    panel(ax, "C")
    # D: offset size against control cells
    ax = fig.add_subplot(gs[1, 2])
    for p, col in (("plate6", P6), ("plate14", P14)):
        ax.scatter(c[f"dmso_cells_{p}"], c[f"offset_rms_{p}"] * 100, s=8, lw=0, color=col, label=f"Plate {p[5:]}", zorder=2)
    ax.set_xscale("log"); ax.set_xlabel("DMSO cells per cell line"); ax.set_ylabel("Offset size (RMS, ×10$^{-2}$)")
    ax.legend(loc="upper right")
    panel(ax, "D")
    save(fig, out, "Figure1")


# ----------------------------------------------------------------------------------------------------------------------
def figure2(a, out, meta):
    d = pd.read_csv(a / "cell_cycle_by_drug_and_set.csv"); o = pd.read_csv(a / "cell_cycle_offset_by_set.csv")
    resp = pd.read_csv(a / "g2m_response_by_condition.csv"); fr = pd.read_csv(a / "cell_cycle_fractions.csv").set_index("cell_line")
    g = d[d.gene_set == "G2M_CHECKPOINT"].copy()
    fig = plt.figure(figsize=(WIDTH, 3.9))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.12], left=.1, right=.975, top=.93, bottom=.105, hspace=.62)
    top = outer[0].subgridspec(1, 3, wspace=.32)
    bot = outer[1].subgridspec(1, 3, width_ratios=[.9, 1.0, 1.0], wspace=.62)
    # A: example drugs
    for k, drug in enumerate(["Quinestrol", "Docetaxel", "Idarubicin (hydrochloride)"]):
        ax = fig.add_subplot(top[k]); sub = resp[resp.drug == drug]; rs = []
        for p, col in (("plate6", P6), ("plate14", P14)):
            x = fr.loc[sub.cell_line, f"g2m_fraction_{p}"].values * 100; y = sub[f"g2m_response_{p}"].values * 100
            ax.scatter(x, y, s=5, lw=0, color=col, alpha=.8, zorder=2)
            b = np.polyfit(x, y, 1); xs = np.array([x.min(), x.max()])
            ax.plot(xs, np.polyval(b, xs), color=col, lw=1, zorder=3, label=f"Plate {p[5:]}")
            rs.append(np.corrcoef(x, y)[0, 1])
        ax.axhline(0, color=MUTED, lw=.4, zorder=1)
        ax.set_title(f"$\\it{{{short_drug(drug)}}}$   $r$ = {fmt(rs[0])}, {fmt(rs[1])}", fontsize=7)
        ax.set_xlabel("G2/M cells in DMSO (%)")
        if k == 0: ax.set_ylabel("Change in G2/M score (×10$^{-2}$)")
        if k == 2: ax.legend(loc="lower left", fontsize=6)
        if k == 0: panel(ax, "A")
    # B: per-drug correlations
    rng = np.random.default_rng(0); ax = fig.add_subplot(bot[0]); x = 0
    for kind in ("response", "excess"):
        for cols, col in ((("same_6", "same_14"), NEUTRAL), (("cross_6to14", "cross_14to6"), ACCENT)):
            strip(ax, x, np.concatenate([g[f"r_{kind}_{c}"].values for c in cols]), col, size=2.5, rng=rng)
            x += 1
        x += .5
    ax.axhline(0, color=MUTED, lw=.4, zorder=1); ax.set_ylim(-.8, .8); ax.set_xlim(-.55, 4.05)
    ax.set_xticks([.5, 3.0], ["Full\nresponse", "Drug-specific\npart"])
    ax.set_ylabel("Correlation with G2/M share")
    ax.scatter([], [], s=8, color=NEUTRAL, label="Same plate"); ax.scatter([], [], s=8, color=ACCENT, label="Across plates")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .98), ncol=2, columnspacing=.6, handletextpad=0)
    panel(ax, "B", dy=.045)
    # C: replication of the drug-specific part
    ax = fig.add_subplot(bot[1]); hit = drug_specific_hits(g)
    ax.scatter(g.r_excess_cross_6to14[~hit], g.r_excess_cross_14to6[~hit], s=5, lw=0, color=LIGHT, zorder=2)
    ax.scatter(g.r_excess_cross_6to14[hit], g.r_excess_cross_14to6[hit], s=7, lw=0, color=ACCENT, zorder=3)
    lim = .75; ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=.5, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color=MUTED, lw=.3, zorder=1); ax.axvline(0, color=MUTED, lw=.3, zorder=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([-.5, 0, .5]); ax.set_yticks([-.5, 0, .5])
    where = {"Docetaxel": (.22, .16), "Idarubicin (hydrochloride)": (-.72, -.1), "Homoharringtonine": (-.02, -.3),
             "Trimetrexate": (.05, -.5), "Temsirolimus": (.0, -.69)}
    for _, row in g[hit].iterrows():
        if row.drug in where:
            ax.annotate(short_drug(row.drug), (row.r_excess_cross_6to14, row.r_excess_cross_14to6), xytext=where[row.drug],
                        fontsize=6, style="italic", arrowprops=dict(arrowstyle="-", color=MUTED, lw=.4, shrinkA=1, shrinkB=1.5))
    rr = np.corrcoef(g.r_excess_cross_6to14, g.r_excess_cross_14to6)[0, 1]
    ax.text(-.71, .71, f"$r$ = {rr:.2f}\n{int(hit.sum())} drugs with $q$ < 0.1", fontsize=6, va="top", linespacing=1.25,
            bbox=dict(fc="white", ec="none", pad=.5))
    ax.set_xlabel("DMSO plate 6 → response plate 14"); ax.set_ylabel("DMSO plate 14 → response plate 6")
    panel(ax, "C", dy=.045)
    # D: pathways
    d["exc"] = (d.r_excess_cross_6to14 + d.r_excess_cross_14to6) / 2
    s = d.groupby("gene_set").exc.mean().to_frame().join(o.set_index("gene_set"))
    s["off"] = s[["r_offset_cross_6to14", "r_offset_cross_14to6"]].mean(axis=1)
    s = s.sort_values("off"); s = pd.concat([s.head(5), s.tail(5)])
    ax = fig.add_subplot(bot[2]); y = np.arange(len(s))
    ax.barh(y + .2, s.off, height=.38, color=ACCENT, label="Cell-line offset", zorder=2)
    ax.barh(y - .2, s.exc, height=.38, color=NEUTRAL, label="Drug-specific (mean)", zorder=2)
    ax.axvline(0, color=INK, lw=.5, zorder=3); ax.set_yticks(y, [pathway_name(n) for n in s.index]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-.4, .4); ax.set_xticks([-.3, 0, .3]); ax.set_xlabel("Correlation with G2/M share")
    ax.legend(loc="lower center", bbox_to_anchor=(.3, .98), ncol=2, columnspacing=.5, handlelength=.8, fontsize=6)
    panel(ax, "D", dy=.045)
    save(fig, out, "Figure2")


# ----------------------------------------------------------------------------------------------------------------------
def figure3(results, a, out):
    b = pd.read_csv(a / "simple_baselines_out_of_fold.csv")
    allm = pd.concat([b.groupby(["drug", "model", "target"])[["residual_mse"]].mean().reset_index(), mlp_by_drug(results)])
    allm = allm[allm.target == "plate_mean"].pivot(index="drug", columns="model", values="residual_mse") * 1e4
    order = [("zero", "Zero", LIGHT), ("global_mean", "Train\nmean", LIGHT), ("MLP baseline", "MLP", NEUTRAL),
             ("MLP + CWRL", "MLP +\nCWRL", NEUTRAL), ("global_mean+line", "Mean +\noffset", ACCENT)]
    fig = plt.figure(figsize=(WIDTH, 1.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, .85], left=.1, right=.99, top=.88, bottom=.24, wspace=.5)
    # A: per-drug test error
    ax = fig.add_subplot(gs[0]); rng = np.random.default_rng(1)
    for i, (k, lab, col) in enumerate(order):
        strip(ax, i, allm[k].values, col, width=.22, size=3, rng=rng)
    ax.set_yscale("log"); ax.set_xticks(range(len(order)), [lab for _, lab, _ in order]); ax.set_xlim(-.6, 4.6)
    ax.set_ylabel("Residual MSE per drug (×10$^{-4}$)")
    wins = int((allm["global_mean+line"] < allm["MLP baseline"]).sum())
    ax.set_title(f"Mean + offset beats the MLP on {wins} of {len(allm)} drugs", fontsize=6.5, color=MUTED)
    panel(ax, "A")
    # B: offset transfer
    t = (pd.read_csv(a / "offset_transfer_by_drug.csv").groupby(["target", "offset_from", "drug"]).residual_mse.mean()
         .groupby(["target", "offset_from"]).mean())
    ax = fig.add_subplot(gs[1]); w = .27
    for i, target in enumerate(["plate6", "plate14"]):
        other = "plate14" if target == "plate6" else "plate6"
        for j, (src, col, lab) in enumerate([("none", LIGHT, "No offset"), (other, NEUTRAL, "Other plate"), (target, ACCENT, "Same plate")]):
            ax.bar(i + (j - 1) * w, t[target, src] * 1e4, width=w * .9, color=col, label=lab if i == 0 else None, zorder=2)
    ax.set_xticks([0, 1], ["Plate 6", "Plate 14"]); ax.set_xlabel("Test plate"); ax.set_ylabel("Residual MSE (×10$^{-4}$)"); ax.set_ylim(0, 8); ax.set_yticks([0, 2, 4, 6])
    ax.legend(loc="upper right", fontsize=6, title="Offset estimated on", title_fontsize=6)
    panel(ax, "B")
    # C: CWRL effect across seeds
    sp = json.loads((a / "seed_power.json").read_text())
    fixed = np.array(list(sp["fixed_split_seed_means"].values())) * 1e5
    cv = np.array(list(sp["cv_fold_seed_mean_differences"].values())) * 1e5
    ax = fig.add_subplot(gs[2]); ax.axhline(0, color=INK, lw=.5)
    ax.scatter(np.linspace(-.12, .12, len(fixed)), fixed, s=10, lw=0, color=P14, zorder=2)
    ax.scatter(1 + np.linspace(-.25, .25, len(cv)), cv, s=10, lw=0, color=ACCENT, zorder=2)
    ax.set_xticks([0, 1], ["Original split\n(5 seeds)", "Drug CV\n(15 runs)"]); ax.set_xlim(-.5, 1.5)
    ax.set_ylabel("CWRL − MLP (×10$^{-5}$)")
    panel(ax, "C")
    save(fig, out, "Figure3")


# ----------------------------------------------------------------------------------------------------------------------
def figure_s1(a, out):
    d = pd.read_csv(a / "cell_cycle_by_drug_and_set.csv")
    d["exc"] = (d.r_excess_cross_6to14 + d.r_excess_cross_14to6) / 2
    mat = d.pivot_table(index="drug", columns="gene_set", values="exc")
    g = d[d.gene_set == "G2M_CHECKPOINT"]; keep = g.drug[drug_specific_hits(g)].values
    sets = mat.loc[keep].abs().mean().sort_values(ascending=False).index[:12]
    m = mat.loc[keep, sets]
    m = m.iloc[leaves_list(linkage(m.values, "average")), leaves_list(linkage(m.values.T, "average"))]
    fig = plt.figure(figsize=(WIDTH, 3.0))
    ax = fig.add_axes([.25, .24, .58, .72]); cax = fig.add_axes([.85, .40, .015, .4])
    im = ax.imshow(m.values, cmap=DIVERGING, vmin=-.6, vmax=.6, aspect="auto")
    ax.set_yticks(range(len(m)), [short_drug(x) for x in m.index])
    ax.set_xticks(range(m.shape[1]), [pathway_name(x) for x in m.columns], rotation=40, ha="right")
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(.4); cb.set_label("Drug-specific correlation\nwith G2/M share", fontsize=6.5)
    save(fig, out, "FigureS1")


def figure_s2(a, out, top=15):
    e = pd.read_csv(a / "drug_excess_signal.csv").head(top).iloc[::-1]
    lab = [short_drug(dr) + (f" ({m})" if isinstance(m, str) and m != "unclear" else "") for dr, m in zip(e.drug, e.moa_fine)]
    fig = plt.figure(figsize=(WIDTH, 2.5)); ax = fig.add_axes([.42, .15, .55, .82])
    ax.barh(range(len(e)), e.excess_reproducible_var * 1e4, color=ACCENT, height=.62)
    ax.set_yticks(range(len(e)), lab); ax.tick_params(axis="y", length=0); ax.set_xscale("log")
    ax.set_xlabel("Reproducible drug-specific signal (×10$^{-4}$)")
    save(fig, out, "FigureS2")


def figure_s3(a, out):
    sp = json.loads((a / "seed_power.json").read_text()); sd = sp["sd_per_seed_run"]
    deltas = np.logspace(-6, np.log10(5e-5), 60)
    fig = plt.figure(figsize=(2.9, 2.0)); ax = fig.add_axes([.2, .2, .76, .76])
    ax.loglog(deltas * 1e5, ((1.96 + .84) * sd / deltas) ** 2, color=ACCENT, lw=1.2)
    for dlt, lab in [(9.9e-6, "single-split estimate"), (1.8e-6, "cross-validation estimate")]:
        n = ((1.96 + .84) * sd / dlt) ** 2
        ax.scatter([dlt * 1e5], [n], color=P14, s=10, lw=0, zorder=3)
        ax.text(dlt * 1e5 * 1.2, n * 1.1, f"{lab}, {n:.0f} seeds", fontsize=6)
    ax.set_xlabel("True effect on residual MSE (×10$^{-5}$)"); ax.set_ylabel("Paired seeds for 80% power")
    save(fig, out, "FigureS3")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results")); p.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    p.add_argument("--cell-line-metadata", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True); meta = names_for(args.cell_line_metadata)
    figure1(args.analysis, args.out, meta); figure2(args.analysis, args.out, meta); figure3(args.results, args.analysis, args.out)
    figure_s1(args.analysis, args.out); figure_s2(args.analysis, args.out); figure_s3(args.analysis, args.out)
