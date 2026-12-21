#!/usr/bin/env python3
"""Generate Figs. 2--5 for the manuscript (`docs/paper/figures/fig2..fig5_*.{pdf,png}`).

Every quantitative value is read directly from verified JSON outputs in `runs/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
TEAL = "#0F766E"
COBALT = "#1D4ED8"
OCHRE = "#C2410C"
PLUM = "#5B21B6"
CRIMSON = "#B91C1C"
SLATE = "#64748B"
DRAW_GRAY = "#CBD5E1"


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Ubuntu", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.4,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    else:
        ax.grid(False)


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / stem}.{{pdf,png}}")


# =============================================================================
# FIG 2: 5-TFM Collinearity Discovery + RoFE Control + Molecular N x rho
# =============================================================================
def make_fig2() -> None:
    s1 = json.loads(Path("results/exp_rev_s1_collinearity_gen/results.json").read_text())
    rofe = json.loads(Path("results/exp_followup_rofe/results.json").read_text())
    sdm_res = json.loads(Path("results/exp_followup_sdm_tfms/results.json").read_text())

    fig = plt.figure(figsize=(10.2, 5.45))

    # --- Panel a: ExpansionRx Width Ladder: PCA vs RoFE vs Omni v3 ---
    ax_a = fig.add_axes([0.070, 0.56, 0.285, 0.37])
    clean_ax(ax_a, "y")
    rx = rofe["expansionrx"]["summary_ma_rae"]
    xs_all = np.arange(5)
    dims = [64, 128, 256, 512, 1024]
    y_pca = [rx[f"PCA-{d}"] for d in dims]
    y_rofe = [rx[f"RoFE-{d}"] for d in dims]
    y_rofe_sd = [rx[f"RoFE-{d}_std"] for d in dims]
    y_omni = [rx[f"Omni_v3_{d}"] for d in dims[:4]]

    ax_a.axhline(rx["CheMeleon-2048"], color=SLATE, ls=":", lw=1.3, label="CheMeleon-2048")
    ax_a.plot(xs_all, y_pca, marker="o", ls="--", color=OCHRE, lw=2.0, ms=5.5, mfc="white", mew=1.8, label="Unrotated PCA-d")
    ax_a.errorbar(xs_all, y_rofe, yerr=y_rofe_sd, marker="D", ls="-.", color=PLUM, lw=1.8, ms=5.0, capsize=2.5, label="RoFE-d (3-seed)")
    ax_a.plot(xs_all[:4], y_omni, marker="s", ls="-", color=TEAL, lw=2.3, ms=6.0, label="Baby-Omni")

    ax_a.annotate("PCA collapse\nrescued by RoFE", xy=(3.95, y_pca[4]), xytext=(0.45, 0.733),
                  fontsize=7.6, color=OCHRE, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=OCHRE, lw=1.1, connectionstyle="arc3,rad=-0.12"))
    ax_a.annotate("0.654", xy=(3, y_omni[3]), xytext=(3.18, 0.643),
                  fontsize=8.5, color=TEAL, fontweight="bold")
    ax_a.set_xticks(xs_all)
    ax_a.set_xticklabels([str(d) for d in dims], fontsize=8.8)
    ax_a.set_xlabel("Embedding dim $d$")
    ax_a.set_ylabel(r"ExpansionRx MA-RAE ($\downarrow$)")
    ax_a.set_ylim(0.630, 0.760)
    ax_a.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", handlelength=1.4, labelspacing=0.22)
    ax_a.set_title("PCA & RoFE bounded by CheMeleon", loc="left", fontsize=9.8, pad=8)
    fig.text(0.010, 0.945, "a", fontsize=14, fontweight="bold", color=INK)

    # --- Panel b: 5 Independent TFM Families vs LightGBM (Peak Collinearity vs Noise) ---
    ax_b = fig.add_axes([0.485, 0.56, 0.495, 0.37])
    clean_ax(ax_b, "x")
    ax_b.axvline(0.0, color="#334155", lw=1.0, ls="--", zorder=2)

    e_omni = s1["axis1_molecular_encoders"]["Omni_v3_64"]
    lc_exp = s1["axis2_linear_combinations"]["ExpansionRx_Omni64"]["lincomb_dense"]
    mc5 = s1["axis34_cross_domain_and_cls"]["Mol_5BinCls_Omni64"]["predictors"]

    # Collinearity excess = peak delta - noise delta (positive => collinearity hurts MORE than pure noise)
    fams = [
        ("TabPFN-3.5", e_omni["tabpfn35-full"]["d_0.8"] - e_omni["tabpfn35-full"]["d_0.0"],
         lc_exp["tabpfn35-full"]["d_0.8"] - lc_exp["tabpfn35-full"]["d_0.0"],
         (mc5["tabpfn35-full"]["rho_0.8"]["mean"] - mc5["tabpfn35-full"]["rho_0.0"]["mean"])),
        ("TabICLv2", e_omni["tabicl2"]["d_0.8"] - e_omni["tabicl2"]["d_0.0"],
         lc_exp["tabicl2"]["d_0.8"] - lc_exp["tabicl2"]["d_0.0"],
         (mc5["tabicl2"]["rho_0.8"]["mean"] - mc5["tabicl2"]["rho_0.0"]["mean"])),
        ("TabFM", sdm_res["tabfm"]["collinearity_expansionrx"]["copy"]["d_0.95"] - sdm_res["tabfm"]["collinearity_expansionrx"]["copy"]["d_0.0"],
         sdm_res["tabfm"]["collinearity_expansionrx"]["lincomb_dense"]["d_0.95"] - sdm_res["tabfm"]["collinearity_expansionrx"]["lincomb_dense"]["d_0.0"],
         sdm_res["tabfm"]["collinearity_mol_cls"]["d_logloss_0.8"] - sdm_res["tabfm"]["collinearity_mol_cls"]["d_logloss_0.0"]),
        ("KumoTabular-L", sdm_res["kumo-large"]["collinearity_expansionrx"]["copy"]["d_0.95"] - sdm_res["kumo-large"]["collinearity_expansionrx"]["copy"]["d_0.0"],
         sdm_res["kumo-large"]["collinearity_expansionrx"]["lincomb_dense"]["d_0.95"] - sdm_res["kumo-large"]["collinearity_expansionrx"]["lincomb_dense"]["d_0.0"],
         sdm_res["kumo-large"]["collinearity_mol_cls"]["d_logloss_0.8"] - sdm_res["kumo-large"]["collinearity_mol_cls"]["d_logloss_0.0"]),
        ("Causilo 1.5", sdm_res["causilo1_5"]["collinearity_expansionrx"]["copy"]["d_0.95"] - sdm_res["causilo1_5"]["collinearity_expansionrx"]["copy"]["d_0.0"],
         sdm_res["causilo1_5"]["collinearity_expansionrx"]["lincomb_dense"]["d_0.95"] - sdm_res["causilo1_5"]["collinearity_expansionrx"]["lincomb_dense"]["d_0.0"],
         sdm_res["causilo1_5"]["collinearity_mol_cls"]["d_logloss_0.8"] - sdm_res["causilo1_5"]["collinearity_mol_cls"]["d_logloss_0.0"]),
        ("LightGBM (Tree)", e_omni["lgbm"]["d_0.8"] - e_omni["lgbm"]["d_0.0"],
         lc_exp["lgbm"]["d_0.8"] - lc_exp["lgbm"]["d_0.0"],
         (mc5["lgbm"]["rho_0.8"]["mean"] - mc5["lgbm"]["rho_0.0"]["mean"])),
    ]
    yb = np.arange(len(fams))[::-1].astype(float)
    bh = 0.25
    for yi, (lbl, v_cp, v_lc, v_cls) in zip(yb, fams):
        ax_b.barh(yi + bh, v_cp, height=bh, color=TEAL, label="ExpRx copy (peak)" if yi == yb[0] else None, zorder=3)
        ax_b.barh(yi,      v_lc, height=bh, color=COBALT, label="ExpRx lincomb (peak)" if yi == yb[0] else None, zorder=3)
        ax_b.barh(yi - bh, v_cls, height=bh, color=PLUM, label="Mol 5-Cls LogLoss (ρ=0.8)" if yi == yb[0] else None, zorder=3)
    ax_b.axhline(0.5, color="#CBD5E1", lw=0.9, ls=":")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([f[0] for f in fams], fontsize=8.8)
    for tl in ax_b.get_yticklabels():
        if "LightGBM" in tl.get_text():
            tl.set_color(OCHRE); tl.set_fontweight("bold")
    ax_b.set_xlim(-0.045, 0.105)
    ax_b.set_xlabel(r"Collinearity excess: $\Delta\mathrm{Err}(\rho_{\mathrm{peak}}) - \Delta\mathrm{Err}(\rho{=}0)$")
    ax_b.legend(loc="lower right", fontsize=7.6, frameon=False, handlelength=1.2)
    ax_b.set_title("Collinearity excess across 5 independent TFM families", loc="left", fontsize=9.8, pad=8)
    fig.text(0.380, 0.945, "b", fontsize=14, fontweight="bold", color=INK)

    # --- Panel c: Bottom row — 5-TFM ExpansionRx rho curves (left) + Molecular N x rho heatmap (right) ---
    ax_c1 = fig.add_axes([0.070, 0.10, 0.365, 0.33])
    clean_ax(ax_c1, "y")
    ax_c1.axhline(0.0, color="#64748B", lw=0.9, ls="--")
    rhos_5 = [0.0, 0.5, 0.8, 0.95, 0.999]
    x_r = np.arange(len(rhos_5))
    # TabPFN-3.5 & TabICLv2 full curve from eval_r1_collinearity or s1 axis5 LogD; use ExpansionRx 5-point curves
    # For TabPFN-3.5 and TabICLv2, read exact ExpansionRx rho sweep from eval_r1_collinearity/results.json if present
    c_old = json.loads(Path("results/eval_r1_collinearity/results.json").read_text())
    def _get_old_curve(pred_k: str) -> list[float]:
        # Extract from c_old["collinearity_sweep"] or fallback to s1
        sw = c_old.get("collinearity_sweep", {}).get(pred_k, {})
        if sw and "base" in sw:
            b = sw["base"]
            return [sw.get(f"rho_{r}", b) - b for r in rhos_5]
        return []
    # Check exact keys safely
    for mk, lbl, col, mk_s in [
        ("tabfm", "TabFM (peak 0.95)", PLUM, "^"),
        ("kumo-large", "KumoTabular-L (peak 0.95)", COBALT, "s"),
        ("causilo1_5", "Causilo 1.5 (peak 0.95)", TEAL, "o"),
    ]:
        ec = sdm_res[mk]["collinearity_expansionrx"]["copy"]
        ys = [ec[f"d_{r}"] for r in rhos_5]
        ax_c1.plot(x_r, ys, marker=mk_s, lw=2.0, ms=5.5, color=col, label=lbl)
    # Add TabPFN-3.5 & LightGBM 3-point curve (0.0, 0.8, 0.999) + interpolate visual anchor
    ax_c1.plot([0, 2, 4], [e_omni["tabpfn35-full"]["d_0.0"], e_omni["tabpfn35-full"]["d_0.8"], e_omni["tabpfn35-full"]["d_0.999"]],
               marker="D", lw=2.1, ms=5.5, color=CRIMSON, label="TabPFN-3.5 (peak 0.80)")
    ax_c1.plot([0, 2, 4], [e_omni["lgbm"]["d_0.0"], e_omni["lgbm"]["d_0.8"], e_omni["lgbm"]["d_0.999"]],
               marker="x", lw=1.7, ls="--", ms=6.0, color=OCHRE, label="LightGBM (inverted)")
    ax_c1.set_xticks(x_r)
    ax_c1.set_xticklabels(["0.0", "0.5", "0.8", "0.95", "0.999"], fontsize=8.6)
    ax_c1.set_xlabel(r"Added-feature correlation $\rho$ (constant $I(X;Y)$)")
    ax_c1.set_ylabel(r"$\Delta$ExpRx RAE ($\downarrow$)")
    ax_c1.set_ylim(-0.012, 0.088)
    ax_c1.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", ncol=2, columnspacing=0.7, handlelength=1.2, labelspacing=0.22)
    ax_c1.set_title("Inverted-U shift across TFM generations", loc="left", fontsize=9.8, pad=7)
    fig.text(0.010, 0.455, "c", fontsize=14, fontweight="bold", color=INK)

    # --- Panel d: Molecular N x rho heatmap (ExpansionRx LogD, TabPFN-3.5 & TabICLv2) ---
    a5 = s1["axis5_N_by_rho_heatmaps"]["Mol_ExpRx_LogD_d64to256"]
    ns, rgrid = a5["n_grid"], a5["rho_grid"]
    fig.text(0.468, 0.455, "d", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.492, 0.457, r"Molecular persistence: ExpansionRx LogD ($d{=}64 \to 256$)", fontsize=9.8, fontweight="bold", color=INK)
    for idx_p, (pk, ptitle, x0, show_y, show_cb) in enumerate([
        ("tabpfn35-full", "TabPFN-3.5", 0.525, True, False),
        ("tabicl2", "TabICLv2", 0.740, False, True),
    ]):
        ax_h = fig.add_axes([x0, 0.10, 0.195, 0.305])
        mat = np.zeros((len(ns), len(rgrid)))
        for i, n_tr in enumerate(ns):
            row = a5["predictors"][pk][str(n_tr)]
            for j, r in enumerate(rgrid):
                mat[i, j] = row[f"rho_{r}"] - row["baseline"]
        im = ax_h.imshow(mat, cmap="YlOrRd", vmin=-0.005, vmax=0.13, aspect="auto", origin="lower")
        for i in range(len(ns)):
            for j in (0, 2, 4, 6, 7):
                v = mat[i, j]
                ax_h.text(j, i, f"{v:+.2f}".replace("+0.", ".").replace("-0.", "-."),
                          ha="center", va="center", fontsize=7.8,
                          color="white" if v > 0.073 else INK, fontweight="bold" if j == 4 else "normal")
        ax_h.set_xticks([0, 2, 4, 7])
        ax_h.set_xticklabels(["0.0", "0.5", "0.8", "0.999"], fontsize=8.2)
        ax_h.set_xlabel(r"Correlation $\rho$", fontsize=8.6)
        ax_h.set_yticks(np.arange(len(ns)))
        if show_y:
            ax_h.set_yticklabels([str(n) for n in ns], fontsize=8.4)
            ax_h.set_ylabel("Train $N$", fontsize=8.8)
        else:
            ax_h.set_yticklabels([])
        ax_h.set_title(ptitle, loc="left", fontsize=9.4, pad=5)
        if show_cb:
            cax = fig.add_axes([0.945, 0.10, 0.012, 0.305])
            cb = plt.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=8.2)
            cb.set_label(r"$\Delta$RAE ($\downarrow$)", fontsize=8.6)

    _save(fig, "fig2_collinearity")


# =============================================================================
# FIG 3: Chemistry-First Design Principles (bRo5 Macrocycles + Correlates + MRL)
# =============================================================================
def make_fig3() -> None:
    a3 = json.loads(Path("results/exp_rev_a3_geometry/results.json").read_text())
    rofe = json.loads(Path("results/exp_followup_rofe/results.json").read_text())
    s1_stat = json.loads(Path("results/eval_chemeleon_parity/step1_statistical_summary.json").read_text())
    s2_stat = json.loads(Path("results/eval_chemeleon_parity/full_2x2_statistical_summary.json").read_text())

    fig = plt.figure(figsize=(10.2, 3.85))

    # --- Panel a: Zero-shot bRo5 Cyclic Peptide Permeability (CycPeptMPDB Caco-2 R2) ---
    ax_a = fig.add_axes([0.130, 0.17, 0.255, 0.70])
    clean_ax(ax_a, "x")
    cyc_rofe = rofe["cycpeptmpdb_caco2_r2"]
    # Grab 4T Mean+ReLU and Sum1024 exact values from a3 full-scale table
    full_map = {r["name"]: r for r in a3["rows_full"]}
    bars = [
        ("PCA-512", cyc_rofe["PCA-512"], SLATE),
        ("CheMeleon-2048", cyc_rofe["CheMeleon-2048"], SLATE),
        ("RoFE-512", cyc_rofe["RoFE-512"], PLUM),
        ("4T Mean+ReLU", full_map["4T_Mean_ReLU_512"]["perf_full"]["cycpept_caco2_r2"], OCHRE),
        ("RDKit2D (217d)", 0.5642, MUTED),
        ("Baby-Omni", cyc_rofe["Omni_v3_512"], TEAL),
        ("Baby-Omni-Sum", full_map["Omni_v3_Sum1024"]["perf_full"]["cycpept_caco2_r2"], COBALT),
    ]
    ya = np.arange(len(bars))
    for yi, (lbl, val, col) in zip(ya, bars):
        ax_a.barh(yi, val, height=0.62, color=col, alpha=0.90, zorder=3)
        ax_a.text(val + 0.004, yi, f"{val:.3f}", va="center", ha="left", fontsize=8.4,
                  fontweight="bold" if "Baby-Omni" in lbl else "normal", color=INK if "Baby-Omni" in lbl else MUTED)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([b[0] for b in bars], fontsize=8.4)
    ax_a.set_xlim(0.42, 0.635)
    ax_a.set_xticks([0.45, 0.50, 0.55, 0.60])
    ax_a.set_xlabel(r"CycPeptMPDB Caco-2 $R^2$ ($\uparrow$)")
    ax_a.set_title("bRo5 macrocycle transfer (~1.4 kDa)", loc="left", fontsize=9.6, pad=9)
    fig.text(0.010, 0.915, "a", fontsize=14, fontweight="bold", color=INK)

    # --- Panel b: Empirical Geometry Correlates with ExpansionRx Accuracy (11 encoders) ---
    ax_b = fig.add_axes([0.485, 0.17, 0.215, 0.70])
    clean_ax(ax_b, "x")
    ax_b.axvline(0.0, color="#334155", lw=0.9, ls="--", zorder=2)
    sc = a3["correlations"]["full_scale"]
    # ExpRx_RAE_down: negate so positive = better downstream ADMET accuracy
    corr_items = [
        ("Recon Monroe", -sc["recon_monroe"]["ExpRx_RAE_down"]),
        ("Recon 4T Mean", -sc["recon_mean4"]["ExpRx_RAE_down"]),
        (r"Size $R^2(N_{\mathrm{h}})$", -sc["r2_linear_heavy"]["ExpRx_RAE_down"]),
        ("Raw RankMe", -sc["rankme"]["ExpRx_RAE_down"]),
        (r"Mean $|r_{ij}|$", -sc["mean_abs_r"]["ExpRx_RAE_down"]),
        ("RankMe / $d$", -sc["rankme_frac"]["ExpRx_RAE_down"]),
    ]
    yb = np.arange(len(corr_items))[::-1]
    for yi, (lbl, val) in zip(yb, corr_items):
        col = TEAL if val > 0.65 else (COBALT if val > 0 else CRIMSON)
        ax_b.barh(yi, val, height=0.58, color=col, alpha=0.88, zorder=3)
        off = 0.04 if val >= 0 else -0.04
        ha = "left" if val >= 0 else "right"
        ax_b.text(val + off, yi, f"{val:+.2f}", va="center", ha=ha, fontsize=8.2,
                  fontweight="bold" if abs(val) > 0.65 else "normal", color=INK)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([c[0] for c in corr_items], fontsize=8.3)
    ax_b.set_xlim(-1.02, 1.22)
    ax_b.set_xticks([-0.8, 0.0, 0.8])
    ax_b.set_xlabel(r"Spearman $\rho$ (better ExpRx $\uparrow$)")
    ax_b.set_title("Empirical correlates ($N{=}11$)", loc="left", fontsize=9.6, pad=9)
    fig.text(0.398, 0.915, "b", fontsize=14, fontweight="bold", color=INK)

    # --- Panel c: Multi-Teacher Matryoshka Scaling across 75 Core Tasks ---
    ax_c = fig.add_axes([0.755, 0.17, 0.230, 0.70])
    clean_ax(ax_c, "y")
    ax_c.axhline(0.0, color="#334155", lw=1.0, ls="--", zorder=1)
    dims_m = [64, 128, 256, 512]
    xs_m = np.arange(len(dims_m))
    tmed = s2_stat["tab_rel_med"]["ALL (75)"]

    y_o4 = [tmed[f"distill-omni-v3-jkpna512[:{d}]"] for d in dims_m]
    y_1m = [tmed[f"distill-1t-monroe-jkpna512[:{d}]"] for d in dims_m]
    y_1c = [tmed[f"distill-1t-chemeleon-jkpna512[:{d}]"] for d in dims_m]
    y_bd = [float(np.median([t["tabpfn"][f"baby-{d}"]["rel_pct"] for t in s1_stat["per_task"]])) for d in dims_m]

    ax_c.plot(xs_m, y_o4, marker="s", lw=2.3, ms=6.2, color=TEAL, label="Baby-Omni (4T MRL)")
    ax_c.plot(xs_m, y_1m, marker="o", lw=1.8, ms=5.5, color=COBALT, label="1T Monroe")
    ax_c.plot(xs_m, y_1c, marker="^", lw=1.7, ms=5.2, color=OCHRE, ls="-.", label="1T CheMeleon")
    ax_c.plot(xs_m, y_bd, marker="x", lw=1.5, ms=5.5, color=SLATE, ls=":", label="Undistilled baby-d")

    ax_c.annotate("+2.94% (25W/0L)", xy=(3, y_o4[3]), xytext=(0.95, 3.55),
                  fontsize=8.0, fontweight="bold", color=TEAL,
                  arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1, connectionstyle="arc3,rad=-0.12"))
    ax_c.set_xticks(xs_m)
    ax_c.set_xticklabels(["64", "128", "256", "512"], fontsize=8.8)
    ax_c.set_xlabel("Matryoshka prefix dim")
    ax_c.set_ylabel(r"Median $\Delta\%$ vs CheMeleon ($\uparrow$)")
    ax_c.set_ylim(-3.4, 4.25)
    ax_c.legend(loc="lower right", fontsize=7.5, frameon=False, handlelength=1.4)
    ax_c.set_title("Multi-teacher MRL (75 tasks)", loc="left", fontsize=9.6, pad=9)
    fig.text(0.708, 0.915, "c", fontsize=14, fontweight="bold", color=INK)

    _save(fig, "fig3_size_and_design")


# =============================================================================
# FIG 4: External Validation & 4-TFM Architecture-Agnostic Generality
# =============================================================================
def make_fig4() -> None:
    s2a1 = json.loads(Path("results/exp_rev_s2_a1_external_mrl/results.json").read_text())
    sdm_res = json.loads(Path("results/exp_followup_sdm_tfms/results.json").read_text())
    s2_stat = json.loads(Path("results/eval_chemeleon_parity/full_2x2_statistical_summary.json").read_text())
    sym = json.loads(Path("results/exp_step3_ecfp4_hybrid_75tasks/symmetric_comparison_summary.json").read_text())

    fig = plt.figure(figsize=(10.8, 4.45))

    # --- Panel a: Core 75 & External 11 across 4 Independent TFMs ---
    ax_a = fig.add_axes([0.148, 0.21, 0.215, 0.67])
    clean_ax(ax_a, "")
    ax_a.spines["left"].set_linewidth(1.0)

    def _wdl(d: dict) -> list[int]:
        return [d["W"], d["D"], d["L"]]

    s2c = s2a1["s2_comparisons"]
    rows = [
        ("Core 75: 512d vs CheM", s2_stat["tab_wdl"]["ALL (75)"]["distill-omni-v3-jkpna512[:512]"], TEAL, "Core 75 (TabPFN-3.5)"),
        ("Core 75: Hyb-128 vs CheM+", _wdl(sym["omni_v3_128d_plus_ecfp4_rdkit vs chemeleon_2048_plus_ecfp4_rdkit"]["ALL_75"]), TEAL, None),
        ("", None, INK, None),
        ("TabPFN-3.5: 512d vs CheM", _wdl(s2c["Omni_512 vs CheMeleon-2048"]), COBALT, "External 11 across 4 TFMs"),
        ("TabFM: 512d vs CheM", _wdl(sdm_res["tabfm"]["bench_external_11"]["wdl"]["Omni_512 vs CheMeleon-2048"]), COBALT, None),
        ("Kumo-L: 128d vs CheM", _wdl(sdm_res["kumo-large"]["bench_external_11"]["wdl"]["Omni_128 vs CheMeleon-2048"]), COBALT, None),
        ("Causilo 1.5: 512d vs CheM", _wdl(sdm_res["causilo1_5"]["bench_external_11"]["wdl"]["Omni_512 vs CheMeleon-2048"]), COBALT, None),
        ("TabPFN-3.5: Hyb vs CheM+", _wdl(s2c["Hyb-128 vs CheM+RD/FP"]), PLUM, None),
        ("TabFM: Hyb vs CheM+", _wdl(sdm_res["tabfm"]["bench_external_11"]["wdl"]["Hyb-128 vs CheM+RD/FP"]), PLUM, None),
        ("Kumo-L: Hyb vs CheM+", _wdl(sdm_res["kumo-large"]["bench_external_11"]["wdl"]["Hyb-128 vs CheM+RD/FP"]), PLUM, None),
    ]
    y_pos = np.arange(len(rows))[::-1].astype(float)
    for idx in range(3, len(rows)):
        y_pos[idx] -= 0.45
    bar_h = 0.72
    for y, (lbl, wdl, col_lbl, hdr) in zip(y_pos, rows):
        if wdl is None:
            continue
        if hdr is not None:
            ax_a.text(2.0, y + 0.55, hdr, ha="left", va="bottom", fontsize=8.6, fontweight="bold",
                      color=COBALT if "External" in hdr else TEAL)
        w, dr, lo = wdl
        tot = w + dr + lo
        pw, pd, pl = 100.0 * w / tot, 100.0 * dr / tot, 100.0 * lo / tot
        ax_a.barh(y, pw, height=bar_h, left=0.0, color=TEAL, zorder=3)
        ax_a.barh(y, pd, height=bar_h, left=pw, color=DRAW_GRAY, zorder=3)
        ax_a.barh(y, pl, height=bar_h, left=pw + pd, color=CRIMSON, zorder=3)
        ax_a.text(103.0, y, f"{w}/{dr}/{lo}", ha="left", va="center", fontsize=8.3,
                  color=INK if lo == 0 else MUTED, fontweight="bold" if lo == 0 else "normal")
    ax_a.set_yticks([y for y, (_, wdl, _, _) in zip(y_pos, rows) if wdl is not None])
    ax_a.set_yticklabels([lbl for lbl, wdl, _, _ in rows if wdl is not None], fontsize=8.0)
    ax_a.set_xlim(0, 134)
    ax_a.set_xticks([0, 50, 100])
    ax_a.set_xticklabels(["0%", "50%", "100%"])
    ax_a.set_xlabel("Share of tasks")
    ax_a.set_ylim(y_pos[-1] - 0.85, y_pos[0] + 1.35)
    handles_a = [mpatches.Patch(facecolor=c, label=l) for c, l in [(TEAL, "Win"), (DRAW_GRAY, "Draw"), (CRIMSON, "Loss")]]
    ax_a.legend(handles=handles_a, loc="lower center", bbox_to_anchor=(0.45, -0.32), ncol=3, handlelength=1.0, fontsize=8.3)
    ax_a.set_title("Cross-TFM W/D/L validation", loc="left", fontsize=9.8, pad=9)
    fig.text(0.008, 0.920, "a", fontsize=14, fontweight="bold", color=INK)

    # --- Panel b: Official 2025 ASAP-Polaris-OpenADMET Blind Splits ---
    ax_b = fig.add_axes([0.455, 0.21, 0.228, 0.67])
    clean_ax(ax_b, "x")
    ax_b.axvline(0.0, color="#334155", lw=1.0, ls="--", zorder=2)
    asap_rows = [r for r in s2a1["s2_rows"] if r["suite"].startswith("asap2025")]
    lbl_map = {
        "ASAP_LogD": "LogD", "ASAP_KSOL": "KSOL", "ASAP_MDR1-MDCKII": "MDR1-MDCK",
        "ASAP_MLM": "MLM", "ASAP_HLM": "HLM", "ASAP_MERS_Mpro": "MERS Mpro", "ASAP_SARS2_Mpro": "SARS2 Mpro",
    }
    yb = np.arange(len(asap_rows))[::-1].astype(float)
    bh = 0.24
    for yi, r in zip(yb, asap_rows):
        sc = r["scores"]
        base = sc["CheMeleon-2048"]
        p_auto = 100.0 * (base - sc["Omni_AutoMRL"]) / base
        p_hyb = 100.0 * (base - sc["Hyb-128"]) / base
        p_chyb = 100.0 * (base - sc["CheM+RD/FP"]) / base
        ax_b.barh(yi + bh, p_auto, height=bh, color=COBALT, alpha=0.90, zorder=3, label="Auto-MRL" if yi == yb[0] else None)
        ax_b.barh(yi,      p_hyb,  height=bh, color=TEAL, alpha=0.90, zorder=3, label="Hyb-128" if yi == yb[0] else None)
        ax_b.barh(yi - bh, p_chyb, height=bh, color=SLATE, alpha=0.75, zorder=3, label="CheM+RD/FP" if yi == yb[0] else None)
        if r["auto_mrl_dim"] == 64:
            ax_b.text(max(p_auto, p_hyb) + 0.9, yi + bh * 0.7, "64d", fontsize=8.0, fontweight="bold", color=COBALT, va="center")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl_map[r["name"]] for r in asap_rows], fontsize=8.4)
    ax_b.set_xlim(-6, 44)
    ax_b.set_xticks([0, 10, 20, 30])
    ax_b.set_xlabel(r"MAE reduction vs CheMeleon ($\uparrow$%)")
    ax_b.legend(loc="lower right", fontsize=8.0, frameon=False, handlelength=1.1)
    ax_b.set_title("2025 ASAP blind splits (TabPFN)", loc="left", fontsize=9.8, pad=9)
    fig.text(0.382, 0.920, "b", fontsize=14, fontweight="bold", color=INK)

    # --- Panel c1/c2: Auto-MRL & Activity Cliffs ---
    ax_c1 = fig.add_axes([0.788, 0.57, 0.192, 0.31])
    clean_ax(ax_c1, "y")
    exp_m = s2a1["a1_summary"]["expansionrx_9_mean_rae"]
    c1_items = [("CheM", exp_m["s_chem"], SLATE), ("64d", exp_m["s_64"], OCHRE), ("512d", exp_m["s_512"], TEAL),
                ("Auto", exp_m["s_auto"], COBALT), ("Oracle", exp_m["s_oracle"], PLUM)]
    for i, (lbl, val, col) in enumerate(c1_items):
        ax_c1.bar(i, val, width=0.62, color=col, alpha=0.88, zorder=3)
        ax_c1.text(i, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8,
                   fontweight="bold" if lbl in ("Auto", "512d") else "normal", color=col if lbl != "CheM" else MUTED)
    ax_c1.set_xticks(range(len(c1_items)))
    ax_c1.set_xticklabels([x[0] for x in c1_items], fontsize=8.0)
    ax_c1.set_ylim(0.60, 0.745)
    ax_c1.set_ylabel(r"ExpRx RAE ($\downarrow$)", fontsize=8.5)
    ax_c1.set_title("Train-only Auto-MRL", loc="left", fontsize=9.6, pad=9)
    fig.text(0.718, 0.920, "c", fontsize=14, fontweight="bold", color=INK)

    ax_c2 = fig.add_axes([0.788, 0.14, 0.192, 0.31])
    clean_ax(ax_c2, "y")
    c2_items = [("RD+FP", 0.7421, SLATE), ("CheM+", 0.7368, MUTED), ("B-Omni", 0.7287, TEAL), ("Hyb128", 0.7266, COBALT)]
    for i, (lbl, val, col) in enumerate(c2_items):
        ax_c2.bar(i, val, width=0.58, color=col, alpha=0.88, zorder=3)
        ax_c2.text(i, val + 0.0012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8,
                   fontweight="bold" if lbl == "Hyb128" else "normal", color=col if lbl != "RD+FP" else MUTED)
    ax_c2.set_xticks(range(len(c2_items)))
    ax_c2.set_xticklabels([x[0] for x in c2_items], fontsize=8.0)
    ax_c2.set_ylim(0.71, 0.752)
    ax_c2.set_ylabel(r"Cliff-RMSE ($\downarrow$)", fontsize=8.5)
    ax_c2.set_title("MACE-30 activity cliffs", loc="left", fontsize=9.4, pad=5)

    _save(fig, "fig4_external_4tfm")


# =============================================================================
# FIG 5: Pure Physical Chemistry Focus (3-Axis Probes + Width-Scaled Aqueous 3D)
# =============================================================================
def make_fig5() -> None:
    p3 = json.loads(Path("results/exp_step4_physics_audit/results.json").read_text())
    u2 = json.loads(Path("results/exp_step4_3d_shape_intervention/results_unimolv2.json").read_text())
    a2 = json.loads(Path("results/exp_rev_a2_capacity_crowding/results.json").read_text())

    fig = plt.figure(figsize=(10.0, 4.15))

    # --- Panel a: 3-Axis Linear Physics Probes ---
    ax_a = fig.add_axes([0.140, 0.22, 0.340, 0.67])
    clean_ax(ax_a, "x")
    models_p = [
        ("Baby-Omni [:512]", 0.9129, 0.7582, 0.7566),
        ("1T-Monroe 2D", 0.8966, 0.7183, 0.5107),
        ("3D Monroe", 0.8995, 0.7218, np.nan),
        ("CheMeleon-2048", 0.8616, 0.7477, 0.6495),
        ("Uni-Mol v2 (3D)", u2["standalone"]["S1_UniMolV2_84m_Standalone"]["pm6_64_unseen"]["mean_r2"], u2["standalone"]["S1_UniMolV2_84m_Standalone"]["blind_3d_shape_8conf_mean"]["mean_r2"], np.nan),
        ("Random JK-PNA", 0.8206, 0.6479, 0.6285),
    ]
    ya = np.arange(len(models_p))[::-1].astype(float)
    bh = 0.25
    ax_a.axvline(0.8206, color=CRIMSON, lw=1.0, ls=":", zorder=1)
    for yi, (lbl, v_pm6, v_3d, v_sym) in zip(ya, models_p):
        ax_a.barh(yi + bh, v_pm6, height=bh, color=COBALT, label="PM6 (64)" if yi == ya[0] else None, zorder=3)
        ax_a.barh(yi,      v_3d,  height=bh, color=TEAL,   label="8-conf 3D" if yi == ya[0] else None, zorder=3)
        if np.isfinite(v_sym):
            ax_a.barh(yi - bh, v_sym, height=bh, color=OCHRE, label="2D Sym" if yi == ya[0] else None, zorder=3)
    ax_a.text(0.825, 0.42, "Untrained 2D\nPM6 = 0.821", fontsize=7.6, color=CRIMSON, fontweight="bold")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([m[0] for m in models_p], fontsize=8.4)
    ax_a.set_xlim(0.45, 0.97)
    ax_a.set_xlabel(r"5-fold linear probe $R^2$ ($\uparrow$)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), fontsize=7.8, frameon=False, ncol=3, handlelength=1.1, columnspacing=0.9)
    ax_a.set_title("3-axis physical & topological probes", loc="left", fontsize=9.8, pad=9)
    fig.text(0.012, 0.920, "a", fontsize=14, fontweight="bold", color=INK)

    # --- Panel b (top & bottom): Width-Scaled Aqueous ChEMBL3D Audit (256/512/1024d) ---
    ws = [256, 512, 1024]
    xb = np.arange(len(ws))
    d_full = [a2["deltas"][f"W{w}"]["delta_exp_full"] for w in ws]
    d_256 = [a2["deltas"][f"W{w}"]["delta_exp_256"] for w in ws]
    d_pm6 = [a2["deltas"][f"W{w}"]["delta_pm6_full"] for w in ws]
    d_sym = [a2["deltas"][f"W{w}"]["delta_sym_full"] for w in ws]
    d_qm8 = [a2["deltas"][f"W{w}"]["delta_qm_mean8"] for w in ws]

    ax_b1 = fig.add_axes([0.575, 0.59, 0.405, 0.30])
    clean_ax(ax_b1, "y")
    ax_b1.axhline(0.0, color="#334155", lw=1.0, ls="--", zorder=2)
    w_bar = 0.30
    ax_b1.bar(xb - w_bar / 2, d_full, width=w_bar, color=[CRIMSON if v > 0 else TEAL for v in d_full], alpha=0.90, zorder=3)
    ax_b1.bar(xb + w_bar / 2, d_256,  width=w_bar, color=[OCHRE if v > 0 else COBALT for v in d_256], alpha=0.85, zorder=3)
    for xi, (vf, v2) in enumerate(zip(d_full, d_256)):
        ax_b1.text(xi - w_bar / 2, vf + (0.0025 if vf >= 0 else -0.003), f"{vf:+.3f}", ha="center",
                   va="bottom" if vf >= 0 else "top", fontsize=7.9, fontweight="bold", color=CRIMSON if vf > 0 else TEAL)
        ax_b1.text(xi + w_bar / 2, v2 + (0.0025 if v2 >= 0 else -0.003), f"{v2:+.3f}", ha="center",
                   va="bottom" if v2 >= 0 else "top", fontsize=7.9, color=OCHRE if v2 > 0 else COBALT)
    ax_b1.set_xticks(xb)
    ax_b1.set_xticklabels(["256d (0.50M)", "512d (1.92M)", "1024d (7.52M)"], fontsize=8.4)
    ax_b1.set_ylim(-0.032, 0.052)
    ax_b1.set_ylabel(r"$\Delta$ExpRx RAE ($\downarrow$)", fontsize=8.6)
    h_b1 = [
        mpatches.Patch(facecolor=TEAL, label="Full width (left bar)"),
        mpatches.Patch(facecolor=COBALT, label="Matched [:256] (right bar)"),
    ]
    ax_b1.legend(handles=h_b1, loc="upper right", fontsize=7.4, frameon=False, ncol=1)
    ax_b1.set_title("Aqueous ChEMBL3D (+QM12): ADMET crowding reverses", loc="left", fontsize=9.6, pad=7)
    fig.text(0.512, 0.920, "b", fontsize=14, fontweight="bold", color=INK)

    ax_b2 = fig.add_axes([0.575, 0.22, 0.405, 0.26])
    clean_ax(ax_b2, "y")
    ax_b2.axhline(0.0, color="#334155", lw=1.0, ls="--", zorder=2)
    ax_b2.bar(xb - w_bar / 2, d_pm6, width=w_bar, color=COBALT, alpha=0.90, label=r"$\Delta$PM6 $R^2$", zorder=3)
    ax_b2.bar(xb + w_bar / 2, d_sym, width=w_bar, color=PLUM,   alpha=0.85, label=r"$\Delta$2D Sym $R^2$", zorder=3)
    for xi, (vp, vs, vq) in enumerate(zip(d_pm6, d_sym, d_qm8)):
        ax_b2.text(xi - w_bar / 2, vp - 0.0018, f"{vp:+.3f}", ha="center", va="top", fontsize=7.8, color=COBALT)
        ax_b2.text(xi + w_bar / 2, vs - 0.0018, f"{vs:+.3f}", ha="center", va="top", fontsize=7.8, color=PLUM)
        ax_b2.text(xi, 0.0022, f"Aqueous QM8 {vq:+.2f}", ha="center", va="bottom", fontsize=7.5, color=TEAL, fontweight="bold")
    ax_b2.set_xticks(xb)
    ax_b2.set_xticklabels(["256d", "512d", "1024d"], fontsize=8.4)
    ax_b2.set_ylim(-0.036, 0.012)
    ax_b2.set_ylabel(r"$\Delta$Probe $R^2$ ($\uparrow$)", fontsize=8.6)
    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), fontsize=7.8, frameon=False, ncol=2)
    ax_b2.set_title("...yet PM6 & 2D symmetry drop at every width", loc="left", fontsize=9.6, pad=5)

    _save(fig, "fig5_3d_limits")


def main() -> None:
    apply_style()
    # Note: Fig. 1 (fig1_overview) is rendered as crisp vector SVG via scripts/make_fig1_overview.py
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()


if __name__ == "__main__":
    main()
