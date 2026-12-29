#!/usr/bin/env python3
"""Generate Figure 3 for Paper #1 (Chemical Science revision, Issue #17 + #19 polish).

Take-home: molecular readout helps cyclic-peptide Caco-2 transfer, but not PAMPA.

Panels:
  a: Molecular-weight shift from the pretraining corpus to cyclic peptides. The two
     example molecules share one drawing scale.
  b: Controlled 50k 2x2 factorial (Mean/Sum x ReLU/LeakyReLU; 4T, 256d, single seed).
  c: Caco-2 R2 and paired cluster 95% CIs of R2(Baby-Omni) - R2(comparator), grouped by
     readout. Teal intervals exclude zero.
  d: The same contrasts on PAMPA, on the scale of panel c (top), and Caco-2 RMSE by MW
     quartile (bottom).
"""

from __future__ import annotations

import json

from p1_chemsci_svg import (
    BLUE,
    CHARCOAL,
    GRID,
    HAIR,
    INK,
    MUTED,
    OMNI_TEAL,
    RUNS,
    SLATE,
    arrow,
    diamond,
    export,
    heading,
    line,
    marker,
    molecule,
    r2,
    rect,
    signed,
    text,
    x_axis,
    y_axis,
)

H = 762.0
PANEL_Y = 396.0  # heading baseline of panels c and d

IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
HEXAPEPTIDE = (
    "CC(C)CC1NC(=O)C(CC(C)C)NC(=O)C(CC(C)C)NC(=O)C2CCCN2C(=O)C(Cc2ccc(O)cc2)NC(=O)C(CC(C)C)NC1=O"
)

C_GROUPS = (
    (
        "Size-aware readout (Sum or JK-PNA)",
        (
            ("Baby-Omni-Sum", "Baby-Omni-Sum"),
            ("1T-CheMeleon_JKPNA512", "1T-CheMeleon JK-PNA"),
            ("Baby-Omni_512", "Baby-Omni (JK-PNA)"),
        ),
    ),
    (
        "Mean readout",
        (
            ("4T-Mean-ReLU_512+size", "4T-Mean + size"),
            ("CheMeleon-2048+size", "CheMeleon + size"),
            ("CheMeleon-2048", "CheMeleon"),
        ),
    ),
    ("No learned encoder", (("RDKit2D", "RDKit2D"), ("size_only", "Size only"))),
)
PAMPA_ROWS = (
    ("1T-CheMeleon_JKPNA512", "1T-CheMeleon JK-PNA"),
    ("Baby-Omni_512", "Baby-Omni (JK-PNA)"),
    ("CheMeleon-2048", "CheMeleon"),
    ("RDKit2D", "RDKit2D"),
)
NUM_X, DIFF_L, DIFF_R = 212.0, 240.0, 468.0  # shared columns of panels c and d


# ---------------------------------------------------------------------------
# Load verified primary JSON data
# ---------------------------------------------------------------------------
def load_data() -> dict:
    sc = json.loads((RUNS / "exp_p1_chemsci/size_controls/results.json").read_text())
    rf = {
        r["name"]: r for r in json.loads((RUNS / "eval_readout_frontier/results.json").read_text())
    }
    r1 = {r["name"]: r for r in json.loads((RUNS / "eval_r1_ablations/results.json").read_text())}

    # Controlled 50k 2x2 factorial (4T, 256d, single-seed screen)
    fact_2x2 = {
        "mean_relu": (
            float(rf["01_dmpnn_mean_relu"]["exp_rae"]),
            float(rf["01_dmpnn_mean_relu"]["cycpept_caco2_r2"]),
        ),
        "sum_relu": (
            float(r1["A2_dmpnn_sum_relu"]["exp_rae_256"]),
            float(r1["A2_dmpnn_sum_relu"]["bro5_caco2_r2"]),
        ),
        "mean_lrelu": (
            float(r1["A1_dmpnn_mean_leakyrelu"]["exp_rae_256"]),
            float(r1["A1_dmpnn_mean_leakyrelu"]["bro5_caco2_r2"]),
        ),
        "sum_lrelu": (
            float(rf["02_dmpnn_sum_leakyrelu"]["exp_rae"]),
            float(rf["02_dmpnn_sum_leakyrelu"]["cycpept_caco2_r2"]),
        ),
    }

    caco_arms = sc["endpoints"]["Caco2"]["arm_metrics"]

    def contrast(endpoint: str, key: str) -> dict:
        ep = sc["endpoints"][endpoint]
        row = {"r2": float(ep["arm_metrics"][key]["r2"])}
        if key != "Baby-Omni_512":
            ci = ep["paired_cluster_contrasts_r2"][f"Baby-Omni_512 vs {key}"]
            row["delta"] = float(ci["delta_abs"])
            row["ci_lo"], row["ci_hi"] = (float(v) for v in ci["delta_abs_ci95"])
        return row

    c_data = {key: contrast("Caco2", key) for _, rows in C_GROUPS for key, _ in rows}
    pampa = {key: contrast("PAMPA", key) for key, _ in PAMPA_ROWS}
    q_keys = ["Q1_low_MW", "Q2", "Q3", "Q4_high_MW"]
    q_bins = caco_arms["Baby-Omni_512"]["mw_stratified"]["bins"]
    mw_q = {
        "n": [int(q_bins[qk]["n_test"]) for qk in q_keys],
        "chem": [
            float(caco_arms["CheMeleon-2048"]["mw_stratified"]["bins"][q]["rmse"]) for q in q_keys
        ],
        "omni": [
            float(caco_arms["Baby-Omni_512"]["mw_stratified"]["bins"][q]["rmse"]) for q in q_keys
        ],
        "rdkit": [float(caco_arms["RDKit2D"]["mw_stratified"]["bins"][q]["rmse"]) for q in q_keys],
    }

    return {
        "corp": sc["student_corpus_macrocycle_audit"],
        "caco_aud": sc["endpoints"]["Caco2"]["endpoint_macrocycle_audit"],
        "pampa_aud": sc["endpoints"]["PAMPA"]["endpoint_macrocycle_audit"],
        "fact_2x2": fact_2x2,
        "c": c_data,
        "pampa": pampa,
        "mw_q": mw_q,
    }


# ---------------------------------------------------------------------------
# Panel a: molecular-weight shift from pretraining to cyclic peptides
# ---------------------------------------------------------------------------
def panel_a(d: dict) -> str:
    out = [heading(14, 24, "a", "Cyclic peptides lie far from the training data")]
    out.append(molecule(IBUPROFEN, 94, 108, 12.0))
    out.append(text(94, 172, "Drug-like molecule", "labelb", "middle"))
    out.append(text(94, 190, "ibuprofen, 206 Da", "small", "middle"))
    out.append(molecule(HEXAPEPTIDE, 350, 128, 12.0, rotate=30))
    for y, label, cls in (  # inside the 18-membered ring
        (113, "Cyclic", "labelb"),
        (130, "peptide", "labelb"),
        (148, "713 Da", "small"),
    ):
        out.append(text(362, y, label, cls, "middle"))

    pl, pr = 146.0, 386.0

    def sx(mw: float) -> float:
        return pl + mw / 1600.0 * (pr - pl)

    rows = (
        ("Distillation", "200,000", d["corp"], SLATE),
        ("PAMPA", "6,701", d["pampa_aud"], INK),
        ("Caco-2", "634", d["caco_aud"], INK),
    )
    pt, pb = 258.0, 336.0
    out.append(text(486, 254, "macrocycles", "small", "end"))
    out.append(line(sx(500), pt, sx(500), pb, SLATE, 1.1, stroke_dasharray="4 3"))
    out.append(text(sx(500), pt - 5, "500 Da", "small", "middle"))
    for i, (name, n, audit, color) in enumerate(rows):
        y = pt + 14.0 + i * 25.0
        q05, q50, q95, _ = audit["mw_quantiles_q05_q50_q95_max"]
        out.append(text(14, y + 5, f'{name} <tspan fill="{MUTED}">{n}</tspan>', "label"))
        out.append(line(sx(q05), y, sx(q95), y, color, 7.0, opacity="0.3"))
        out.append(diamond(sx(q50), y, 5.6, color, "#FFFFFF", 0.9))
        pct = audit["macrocycle_frac_pct"]
        out.append(text(486, y + 5, f"{pct:.0f}%" if pct > 1 else f"{pct:.2f}%", "tick", "end"))
    ticks = [(sx(v), f"{v:,}") for v in (0, 500, 1000, 1500)]
    out.append(x_axis(pl, pr, pb, ticks))
    out.append(text(486, pb + 19, "MW (Da)", "tick", "end"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel b: controlled 50k 2x2 factorial (Mean -> Sum under ReLU / LeakyReLU)
# ---------------------------------------------------------------------------
def panel_b(f2: dict) -> str:
    x0, y0 = 516.0, 24.0
    out = [heading(x0, y0, "b", "Sum pooling improves both benchmarks")]
    pl, pr = x0 + 62.0, x0 + 468.0
    pt, pb = y0 + 22.0, y0 + 292.0

    def sx(v: float) -> float:
        return pl + (v - 0.635) / (0.778 - 0.635) * (pr - pl)

    def sy(v: float) -> float:
        return pb - (v - 0.508) / (0.612 - 0.508) * (pb - pt)

    for tk in (0.52, 0.54, 0.56, 0.58, 0.60):
        out.append(line(pl, sy(tk), pr, sy(tk), GRID, 0.8))
        out.append(line(pl - 4, sy(tk), pl, sy(tk), INK, 1.0))
        out.append(text(pl - 8, sy(tk) + 5, f"{tk:.2f}", "tick", "end"))
    out.append(y_axis(x0, pl, pt, pb, f"Caco-2 {r2(' (\u2191)')}"))
    ticks = [(sx(v), f"{v:.2f}") for v in (0.65, 0.70, 0.75)]
    out.append(x_axis(pl, pr, pb, ticks, "ExpansionRx-9 MA-RAE (\u2193)"))

    for name, start, end, color, dy in (
        ("LeakyReLU", "mean_lrelu", "sum_lrelu", BLUE, -14.0),
        ("ReLU", "mean_relu", "sum_relu", CHARCOAL, 32.0),
    ):
        (xa, ya), (xb, yb) = f2[start], f2[end]
        ax, ay, bx, by = sx(xa), sy(ya), sx(xb), sy(yb)
        out.append(arrow(ax, ay, bx + (ax - bx) * 0.035, by + (ay - by) * 0.035, color, 2.0, 10.0))
        out.append(marker("o", ax, ay, color, hollow=True))
        out.append(marker("o", bx, by, color))
        out.append(text((ax + bx) / 2 + 8, (ay + by) / 2 + dy, name, "labelb", fill=color))
    for key, label, dx, dy, anchor in (
        ("sum_lrelu", "Sum", 0, -14, "middle"),
        ("sum_relu", "Sum", 0, -14, "middle"),
        ("mean_lrelu", "Mean", 0, 24, "middle"),
        ("mean_relu", "Mean", 0, 24, "middle"),
    ):
        x, y = f2[key]
        out.append(text(sx(x) + dx, sy(y) + dy, label, "label", anchor))
    return "".join(out)


# Panel c: Caco-2 R2 and paired differences, grouped by readout
# ---------------------------------------------------------------------------
def sx_diff(x0: float, v: float) -> float:
    return x0 + DIFF_L + (v + 0.08) / 0.53 * (DIFF_R - DIFF_L)


def diff_frame(x0: float, y0: float, pt: float, pb: float, metric: str) -> str:
    """Column titles, grid and zero line of an "R2 | Baby-Omni minus comparator" table."""
    out = [
        text(x0 + NUM_X, y0, metric, "labelb", "end"),
        text(x0 + DIFF_L, y0, "Baby-Omni minus comparator", "labelb"),
        line(x0, pt - 5, x0 + DIFF_R, pt - 5, HAIR, 1.0),
    ]
    for tk in (0.1, 0.2, 0.3, 0.4):
        out.append(line(sx_diff(x0, tk), pt, sx_diff(x0, tk), pb, GRID, 0.8))
    out.append(line(sx_diff(x0, 0), pt, sx_diff(x0, 0), pb, SLATE, 1.1, stroke_dasharray="4 3"))
    ticks = [(sx_diff(x0, v), signed(v, 1)) for v in (0, 0.1, 0.2, 0.3, 0.4)]
    out.append(x_axis(x0 + DIFF_L, x0 + DIFF_R, pb, ticks))
    return "".join(out)


def diff_row(x0: float, y: float, key: str, label: str, r: dict, indent: float = 0.0) -> str:
    own = key == "Baby-Omni_512"
    fill = OMNI_TEAL if own else INK
    out = [
        text(x0 + indent, y, label, "labelb" if own else "label", fill=fill),
        text(x0 + NUM_X, y, f"{r['r2']:.3f}", "smallb" if own else "tick", "end", fill=fill),
    ]
    yc = y - 5.0
    if own:
        out.append(marker("s", sx_diff(x0, 0), yc, OMNI_TEAL))
        out.append(text(sx_diff(x0, 0) + 12, y, "reference", "small"))
    else:
        color = OMNI_TEAL if r["ci_lo"] > 0 else SLATE
        out.append(line(sx_diff(x0, r["ci_lo"]), yc, sx_diff(x0, r["ci_hi"]), yc, color, 2.2))
        out.append(marker("o", sx_diff(x0, r["delta"]), yc, color))
    return "".join(out)


def panel_c(rows: dict) -> str:
    x0, y0 = 14.0, PANEL_Y
    out = [heading(x0, y0, "c", "Caco-2: the gain follows the readout")]
    pt, pb = y0 + 48.0, y0 + 312.0
    out.append(diff_frame(x0, y0 + 34, pt, pb, r2()))
    y = pt + 3.0
    for group, members in C_GROUPS:
        y += 14.0
        out.append(text(x0, y, group, "small", halo=True))
        for key, label in members:
            y += 21.5
            out.append(diff_row(x0, y, key, label, rows[key], indent=10.0))
        y += 18.0  # wider than the row pitch, so each heading sits with its own rows
    mid = x0 + (DIFF_L + DIFF_R) / 2
    out.append(text(mid, pb + 39, f"Difference in {r2(' (95% CI)')}", "label", "middle"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel d: the same contrasts on PAMPA (top) and Caco-2 RMSE by MW quartile (bottom)
# ---------------------------------------------------------------------------
def panel_d(pampa: dict, mw_q: dict) -> str:
    x0, y0 = 516.0, PANEL_Y
    out = [heading(x0, y0, "d", "PAMPA: no significant gain; Caco-2: gain at high MW")]
    pt, pb = y0 + 48.0, y0 + 142.0
    out.append(diff_frame(x0, y0 + 34, pt, pb, f"PAMPA {r2()}"))
    for i, (key, label) in enumerate(PAMPA_ROWS):
        out.append(diff_row(x0, pt + 17.0 + i * 21.5, key, label, pampa[key]))

    ql, qr = x0 + 62.0, x0 + DIFF_R
    qt, qb = y0 + 206.0, y0 + 312.0

    def sy(v: float) -> float:
        return qb - v / 0.75 * (qb - qt)

    for tk in (0.0, 0.2, 0.4, 0.6):
        if tk:
            out.append(line(ql, sy(tk), qr, sy(tk), GRID, 0.8))
        out.append(line(ql - 4, sy(tk), ql, sy(tk), INK, 1.0))
        out.append(text(ql - 8, sy(tk) + 5, f"{tk:.1f}" if tk else "0", "tick", "end"))
    out.append(y_axis(x0, ql, qt, qb, "Caco-2 RMSE (\u2193)"))
    series = (
        ("chem", "CheMeleon", SLATE),
        ("rdkit", "RDKit2D", CHARCOAL),
        ("omni", "Baby-Omni", OMNI_TEAL),
    )
    bar, step = 25.0, 101.0
    xs = [ql + 52.0 + i * step for i in range(4)]
    names = ("Q1 (lightest)", "Q2", "Q3", "Q4 (heaviest)")
    for i, (x, n) in enumerate(zip(xs, mw_q["n"], strict=True)):
        for k, (key, _, color) in enumerate(series):
            v = mw_q[key][i]
            left = x + (k - 1.5) * bar
            out.append(rect(left + 0.8, sy(v), bar - 1.6, qb - sy(v), color))
            if i == 3 and key != "rdkit":  # the Q4 contrast quoted in the text
                own = key == "omni"
                cls, fill = ("smallb", OMNI_TEAL) if own else ("tick", INK)
                xt = left + bar / 2 + (3.0 if own else 0.0)
                out.append(text(xt, sy(v) - 6, f"{v:.2f}", cls, "middle", fill=fill))
        out.append(text(x, qb + 19, names[i], "tick", "middle"))
        out.append(text(x, qb + 37, f"n = {n}", "small", "middle"))
    out.append(line(ql, qb, qr, qb, INK, 1.1))
    for (key, label, color), dx in zip(series, (0.0, 118.0, 214.0), strict=True):
        cls = "smallb" if key == "omni" else "tick"
        x, y = xs[0] - 1.5 * bar + 0.8 + dx, y0 + 191.0
        out.append(rect(x, y - 10.5, 11, 11, color))
        out.append(text(x + 17, y, label, cls, fill=OMNI_TEAL if key == "omni" else INK))
    return "".join(out)


def main() -> None:
    d = load_data()
    body = "\n".join(
        [
            line(14, 368, 986, 368, HAIR, 1.0),
            panel_a(d),
            panel_b(d["fact_2x2"]),
            panel_c(d["c"]),
            panel_d(d["pampa"], d["mw_q"]),
        ]
    )
    export("fig3_readout_transfer", body, H)


if __name__ == "__main__":
    main()
