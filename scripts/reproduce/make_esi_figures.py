#!/usr/bin/env python3
# ruff: noqa: E501  (inline result tables and label text)
"""Generate Supplementary Figs. S1--S3 (`docs/paper/figures/figS*.{pdf,png}`) for esi.tex.

Size, type and colours follow the main figures (p1_chemsci_svg.py): 170.5 mm wide, no text
below 7 pt, and one colour per model in the whole paper. Pages are saved at their exact size
and placed unscaled: keep every label inside the canvas.

  S1  collinearity outside chemistry, across four encoders, and the RoFE control
  S2  50k readout and teacher ablations, 8-conformer shape intervention
  S3  SAE teacher attribution and three held-out molecules

Values come from `runs/*.json`, or from the ESI tables and text where noted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
DRAW_GRAY = "#94A3B8"
TEAL_PALE = "#80CBC4"

def apply_style() -> None:
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": "#D8DCE0", "axes.linewidth": 0.7})

def heading(fig, x: float, y: float, letter: str, title: str) -> None:
    fig.text(x, y, f"{letter}  ", fontsize=8.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(x + 0.022, y, title, fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top")

ROOT = Path(__file__).resolve().parent.parent.parent
RUNS = ROOT / "results"
OUT = ROOT / "outputs" / "figures"

def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT / name}.{{pdf,png}}")
from p1_chemsci_svg import (
    AMBER,
    BLUE,
    CHARCOAL,
    GRID,
    INK,
    MUTED,
    NAVY,
    OMNI_TEAL,
    PURPLE,
    SKY,
    SLATE,
    WIDTH_MM,
)

FIG_W = WIDTH_MM / 25.4
FIG_H = 2.55
HEAD_Y = 0.93
SMALL = 7.0  # smallest type, pt
NAVY_PALE = "#A9BACB"  # TabPFN-3.5 with pure-noise features
BLUE_PALE = "#B5D6E8"  # TabICLv2 with pure-noise features


def _grid(ax: plt.Axes, axis: Literal["x", "y"]) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=0.7)


def _bare_y(ax: plt.Axes) -> None:
    """Category axis: names only, no ticks."""
    ax.tick_params(axis="y", length=0)


# =============================================================================
# FIG S1: collinearity outside chemistry, across encoders, and the RoFE control
# =============================================================================
def make_fig_s1() -> None:
    s1 = json.loads((RUNS / "exp_rev_s1_collinearity_gen/results.json").read_text())
    rofe = json.loads((RUNS / "exp_followup_rofe/results.json").read_text())
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # --- Panel a: California Housing N x rho heatmap (TabPFN-3.5) ---
    heading(fig, 0.008, HEAD_Y, "a", "Penalty outside chemistry")
    ax_a = fig.add_axes((0.076, 0.185, 0.238, 0.655))
    cal = s1["axis5_N_by_rho_heatmaps"]["NonChem_CalHousing_d8to64"]
    n_grid = [int(n) for n in cal["n_grid"]]
    rho_grid = [float(r) for r in cal["rho_grid"]]
    rows = cal["predictors"]["tabpfn35-full"]
    mat = np.array(
        [[rows[str(n)][f"rho_{r}"] - rows[str(n)]["baseline"] for r in rho_grid] for n in n_grid]
    )
    cmap = mcolors.LinearSegmentedColormap.from_list("penalty", ["#FFFFFF", "#93A6BA", NAVY])
    ax_a.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=0.13, origin="lower")
    for i in range(len(n_grid)):
        for j in range(len(rho_grid)):
            v = float(mat[i, j])
            txt = f"{v:.2f}".replace("0.", ".").replace("-", "\u2212")
            txt = ".00" if txt == "\u2212.00" else txt
            color = "white" if v >= 0.085 else INK
            ax_a.text(j, i, txt, ha="center", va="center", fontsize=SMALL, color=color)
    ax_a.set_xticks(range(len(rho_grid)), [f"{r:g}".replace("0.", ".") for r in rho_grid])
    ax_a.set_yticks(range(len(n_grid)), [f"{n:,}" for n in n_grid])
    ax_a.tick_params(length=0)
    for side in ("left", "bottom"):
        ax_a.spines[side].set_visible(False)
    ax_a.set_xlabel(r"Correlation, $\rho$", labelpad=2)
    ax_a.set_ylabel("Training rows", labelpad=3)

    # --- Panel b: four molecular encoders (ExpansionRx, d = 64 -> 256) ---
    heading(fig, 0.340, HEAD_Y, "b", "Penalty in all four encoders")
    ax_b = fig.add_axes((0.425, 0.185, 0.215, 0.655))
    encs = [
        ("Omni_v3_64", "Baby-Omni"),
        ("CheMeleon_PCA64", "CheMeleon"),
        ("RDKit2D_PCA64", "RDKit2D"),
        ("MiniMol_PCA64", "MiniMol"),
    ]
    series = [
        ("tabpfn35-full", "d_0.0", NAVY_PALE, r"TabPFN-3.5, $\rho=0$"),
        ("tabpfn35-full", "d_0.8", NAVY, r"TabPFN-3.5, $\rho=0.8$"),
        ("tabicl2", "d_0.0", BLUE_PALE, r"TabICLv2, $\rho=0$"),
        ("tabicl2", "d_0.8", BLUE, r"TabICLv2, $\rho=0.8$"),
    ]
    yb = np.arange(len(encs))[::-1].astype(float)
    bh = 0.19
    for k, (model, key, color, name) in enumerate(series):
        vals = [s1["axis1_molecular_encoders"][enc][model][key] for enc, _ in encs]
        ax_b.barh(yb + (1.5 - k) * bh, vals, height=bh, color=color, label=name)
    ax_b.plot([0, 0], [-0.45, 3.45], color=INK, lw=0.6, zorder=4)
    ax_b.set_yticks(yb, [name for _, name in encs])
    _bare_y(ax_b)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_ylim(-1.75, 3.45)
    ax_b.set_xlim(-0.006, 0.125)
    ax_b.set_xticks([0, 0.04, 0.08, 0.12])
    _grid(ax_b, "x")
    ax_b.set_xlabel(r"$\Delta$RAE, ExpansionRx ($\downarrow$)", labelpad=2)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.36, 0.0),
        ncol=2,
        handlelength=0.9,
        handletextpad=0.4,
        columnspacing=0.8,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        borderpad=0.1,
    )

    # --- Panel c: RoFE (rotated PCA) vs unrotated PCA vs Baby-Omni ---
    heading(fig, 0.680, HEAD_Y, "c", "Rotation rescues wide PCA")
    ax_c = fig.add_axes((0.757, 0.185, 0.236, 0.655))
    rx = rofe["expansionrx"]["summary_ma_rae"]
    dims = [64, 128, 256, 512, 1024]
    xc = np.arange(len(dims))
    y_pca = [rx[f"PCA-{d}"] for d in dims]
    y_rofe = [rx[f"RoFE-{d}"] for d in dims]
    y_omni = [rx[f"Omni_v3_{d}"] for d in dims[:4]]
    ax_c.plot([-0.25, 4.2], [rx["CheMeleon-2048"]] * 2, color=SLATE, ls=":", lw=1.1)
    ax_c.errorbar(
        xc + 0.08,
        y_rofe,
        yerr=[rx[f"RoFE-{d}_std"] for d in dims],
        marker="D",
        color=PURPLE,
        lw=1.3,
        ms=3.2,
        elinewidth=0.8,
    )
    ax_c.plot(xc, y_pca, marker="o", color=AMBER, lw=1.3, ms=3.8)
    ax_c.plot(xc[:4], y_omni, marker="s", color=OMNI_TEAL, lw=1.8, ms=4.2)
    ax_c.text(-0.25, 0.7300, "CheMeleon-2048", color=MUTED, fontsize=SMALL)
    ax_c.text(4.22, y_pca[4], "PCA", color=AMBER, va="center", fontweight="bold")
    ax_c.text(4.25, y_rofe[4] - 0.007, "RoFE", color=PURPLE, va="center", fontweight="bold")
    ax_c.text(3.22, y_omni[3], "Baby-Omni", color=OMNI_TEAL, va="center", fontweight="bold")
    ax_c.set_xticks(xc, [str(d) for d in dims])
    ax_c.set_xlim(-0.35, 5.15)
    ax_c.set_ylim(0.645, 0.747)
    ax_c.set_yticks([0.66, 0.70, 0.74])
    _grid(ax_c, "y")
    ax_c.set_xlabel("Embedding dimension", labelpad=2)
    ax_c.set_ylabel(r"ExpansionRx MA-RAE ($\downarrow$)", labelpad=3)

    _save(fig, "figS1_collinearity_rofe")


# =============================================================================
# FIG S2: 50k readout and teacher ablations, 8-conformer shape intervention
# =============================================================================
def make_fig_s2() -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # --- Panel a: readout x activation, RAE vs effective rank (ESI Table S6) ---
    heading(fig, 0.008, HEAD_Y, "a", "Rank alone does not set accuracy")
    ax_a = fig.add_axes((0.078, 0.185, 0.245, 0.655))
    # Colours and markers of Fig. 3b: blue = LeakyReLU, dark = ReLU; hollow = mean, filled = sum
    pts = [  # label, RankMe, RAE, colour, marker, hollow, label offset (pt), alignment
        ("Mean, ReLU", 98.4, 0.7402, CHARCOAL, "o", True, (-6, 0), "right"),
        ("Mean, LeakyReLU", 105.7, 0.7590, BLUE, "o", True, (0, 6), "center"),
        ("Sum, ReLU", 65.7, 0.6560, CHARCOAL, "o", False, (0, 6), "center"),
        ("Sum, LeakyReLU", 113.2, 0.6672, BLUE, "o", False, (0, 6), "center"),
        ("JK-PNA-Log", 122.6, 0.6626, OMNI_TEAL, "s", False, (0, -11), "center"),
    ]
    for name, rank, rae, color, marker, hollow, offset, ha in pts:
        face = "white" if hollow else color
        ax_a.scatter(
            rank,
            rae,
            s=26,
            marker=marker,
            facecolor=face,
            edgecolor=color,
            linewidths=1.2,
            zorder=4,
        )
        ax_a.annotate(
            name,
            (rank, rae),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center" if offset[1] == 0 else "baseline",
            fontsize=SMALL,
            color=color,
            fontweight="bold" if marker == "s" else "normal",
        )
    ax_a.set_xlim(50, 143)
    ax_a.set_xticks([60, 80, 100, 120, 140])
    ax_a.set_ylim(0.640, 0.775)
    ax_a.set_yticks([0.66, 0.70, 0.74])
    _grid(ax_a, "y")
    ax_a.set_xlabel("Effective rank (RankMe)", labelpad=2)
    ax_a.set_ylabel(r"ExpansionRx RAE ($\downarrow$)", labelpad=3)

    # --- Panel b: teacher ablations at 64d and 256d (ESI Table S6: B0, T3, T4, T1, T2) ---
    heading(fig, 0.352, HEAD_Y, "b", "Monroe matters most")
    ax_b = fig.add_axes((0.445, 0.185, 0.195, 0.655))
    teachers = [
        ("All four", 0.6596, 0.6564),
        ("No MiniMol", 0.6707, 0.6577),
        ("No Mordred", 0.6863, 0.6718),
        ("Monroe only", 0.6975, 0.6937),
        ("No Monroe", 0.7145, 0.6975),
    ]
    yb = np.arange(len(teachers))[::-1].astype(float)
    y64 = [t[1] for t in teachers]
    y256 = [t[2] for t in teachers]
    ax_b.hlines(yb, y256, y64, color=DRAW_GRAY, lw=1.2, zorder=2)
    ax_b.scatter(y64, yb, s=26, color=TEAL_PALE, marker="s", linewidths=0, zorder=4, label="64d")
    ax_b.scatter(y256, yb, s=26, color=OMNI_TEAL, marker="s", linewidths=0, zorder=5, label="256d")
    ax_b.set_yticks(yb, [t[0] for t in teachers])
    ax_b.get_yticklabels()[0].set_fontweight("bold")
    _bare_y(ax_b)
    ax_b.set_ylim(-0.6, 4.6)
    ax_b.set_xlim(0.648, 0.722)
    ax_b.set_xticks([0.66, 0.68, 0.70, 0.72])
    _grid(ax_b, "x")
    ax_b.set_xlabel(r"ExpansionRx RAE ($\downarrow$)", labelpad=2)
    ax_b.legend(loc="upper right", handlelength=0.9, handletextpad=0.3, bbox_to_anchor=(1.0, 1.0))

    # --- Panel c: 8-conformer shape targets, 3 seeds (ESI Section S3; positive = better) ---
    # Error bars: s.d. of the two arms combined in quadrature.
    heading(fig, 0.672, HEAD_Y, "c", "Adding 8-conformer shape")
    ax_c = fig.add_axes((0.795, 0.185, 0.155, 0.655))
    outcomes = [
        (r"Mean3D, $R^2$", +0.0349, 0.0067, True),
        (r"FlexSD, $R^2$", +0.0313, 0.0105, True),
        ("PXR, MAE", +0.0075, 0.0044, True),
        (r"PBF, $R^2$", -0.0059, 0.0080, False),
        ("ExpansionRx, RAE", -0.0069, 0.0169, False),
        ("CYP, MAE", -0.0050, 0.0090, False),
    ]
    yc = np.arange(len(outcomes))[::-1].astype(float)
    ax_c.axvline(0.0, color=INK, lw=0.6, zorder=4)
    for yi, (_name, val, err, improved) in zip(yc, outcomes, strict=True):
        ax_c.barh(yi, val, height=0.56, color=OMNI_TEAL if improved else SLATE)
        ax_c.errorbar(val, yi, xerr=err, fmt="none", ecolor=INK, elinewidth=0.8, zorder=5)
        ax_c.text(
            1.05,
            yi,
            "3/3" if improved else "n.s.",
            transform=ax_c.get_yaxis_transform(),
            va="center",
            fontsize=SMALL,
            color=INK if improved else MUTED,
        )
    ax_c.set_yticks(yc, [o[0] for o in outcomes])
    _bare_y(ax_c)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_xlim(-0.026, 0.046)
    ax_c.set_xticks([-0.02, 0, 0.02, 0.04])
    _grid(ax_c, "x")
    ax_c.set_xlabel(r"Improvement ($\uparrow$)", labelpad=2)

    _save(fig, "figS2_readout_teacher_shape")


# =============================================================================
# FIG S3: SAE teacher attribution and three held-out molecules
# =============================================================================
def make_fig_s3() -> None:
    sae = json.loads((RUNS / "eval_r1_interpret_3d/results.json").read_text())["d1_sae_v3"]
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # --- Panel a: primary teacher of each live latent ---
    heading(fig, 0.008, HEAD_Y, "a", "Main teacher of each latent")
    ax_a = fig.add_axes((0.098, 0.185, 0.140, 0.655))
    counts, alive = sae["dominant_teacher_counts_all4"], sae["alive_neurons"]
    teachers = [
        ("CheMeleon_2D", "CheMeleon", SLATE),
        ("Monroe_3D", "Monroe", AMBER),
        ("Mordred_PhysChem", "Mordred", PURPLE),
        ("MiniMol_Bio", "MiniMol", SKY),
    ]
    ya = np.arange(len(teachers))[::-1].astype(float)
    for yi, (key, _name, color) in zip(ya, teachers, strict=True):
        pct = 100.0 * counts[key] / alive
        ax_a.barh(yi, pct, height=0.56, color=color)
        ax_a.text(pct + 2, yi, f"{pct:.1f}%", va="center", fontsize=SMALL)
    ax_a.set_yticks(ya, [name for _, name, _ in teachers])
    _bare_y(ax_a)
    ax_a.set_xlim(0, 80)
    ax_a.set_xticks([0, 40, 80])
    ax_a.set_xlabel(f"Share of {alive} latents, %", labelpad=2)

    # --- Panel b: Monroe vs best 2D teacher probe R^2 per concept latent ---
    heading(fig, 0.318, HEAD_Y, "b", "Monroe-specific information")
    ax_b = fig.add_axes((0.388, 0.185, 0.250, 0.655))
    ax_b.plot([0, 1], [0, 1], color=SLATE, lw=0.9, ls=":", zorder=1)
    named = {  # latent id: name, label offset (pt), alignment
        906: ("Fraction sp$^3$", (-5, 0), "right"),
        768: ("Carboxylic acid", (0, 6), "center"),
        177: ("Basic amine", (-5, 0), "right"),
        928: ("Pyridine", (-5, 0), "right"),
    }
    for c in sae["unique_concept_neurons"]:
        best_2d = max(c["r2_chemeleon"], c["r2_minimol"], c["r2_mordred"])
        monroe = c["r2_monroe3d"]
        if best_2d == 0 and monroe == 0:
            continue  # no teacher explains this latent
        unique = c["delta_r2_3d"] >= 0.05
        ax_b.scatter(
            best_2d,
            monroe,
            s=20 if unique else 13,
            color=AMBER if unique else SLATE,
            alpha=1.0 if unique else 0.6,
            linewidths=0,
            zorder=4 if unique else 3,
            clip_on=False,
        )
        if c["neuron_id"] in named:
            name, offset, ha = named[c["neuron_id"]]
            ax_b.annotate(
                name,
                (best_2d, monroe),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                va="center" if offset[1] == 0 else "baseline",
                fontsize=SMALL,
                color=INK,
            )
    ax_b.set_xlim(0, 1.02)
    ax_b.set_ylim(0, 1.02)
    ax_b.set_xticks([0, 0.5, 1])
    ax_b.set_yticks([0, 0.5, 1])
    ax_b.set_xlabel(r"Best 2D teacher, probe $R^2$", labelpad=2)
    ax_b.set_ylabel(r"Monroe, probe $R^2$", labelpad=3)

    # --- Panel c: absolute errors on three molecules (predictions from ESI Section S4) ---
    heading(fig, 0.672, HEAD_Y, "c", "Three held-out molecules")
    ax_c = fig.add_axes((0.818, 0.185, 0.145, 0.690))
    chem, omni512, omni64, monroe3d = (
        ("CheMeleon-2048", SLATE),
        ("Baby-Omni, 512d", OMNI_TEAL),
        ("Baby-Omni, 64d", TEAL_PALE),
        ("Monroe", AMBER),
    )
    molecules = [
        ("PXR #383", 3.29, [(chem, 4.25), (omni512, 3.50), (omni64, 3.35), (monroe3d, 3.51)]),
        ("Caco-2 #1234", 0.26, [(omni512, 0.72), (omni64, 0.47), (monroe3d, 0.32)]),
        ("MBPB #318", 1.21, [(omni512, 0.69), (omni64, 0.37), (monroe3d, 0.58)]),
    ]
    y, ticks, names = 0.0, [], []
    for title, truth, preds in molecules:
        ax_c.text(
            -0.88, y, title, transform=ax_c.get_yaxis_transform(), va="center", fontweight="bold"
        )
        for (name, color), pred in preds:
            y -= 1.0
            err = abs(pred - truth)
            ax_c.barh(y, err, height=0.72, color=color)
            ax_c.text(err + 0.03, y, f"{err:.2f}", va="center", fontsize=SMALL)
            ticks.append(y)
            names.append(name)
        y -= 1.35
    ax_c.set_yticks(ticks, names, fontsize=SMALL)
    _bare_y(ax_c)
    ax_c.set_ylim(y + 0.75, 0.5)
    ax_c.set_xlim(0, 1.05)
    ax_c.set_xticks([0, 0.5, 1])
    ax_c.set_xlabel(r"Absolute error ($\downarrow$)", labelpad=2)

    _save(fig, "figS3_sae_compound_anatomy")


def main() -> None:
    apply_style()
    for key in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize"):
        mpl.rcParams[key] = SMALL
    mpl.rcParams["legend.fontsize"] = SMALL
    make_fig_s1()
    make_fig_s2()
    make_fig_s3()


if __name__ == "__main__":
    main()
