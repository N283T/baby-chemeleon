#!/usr/bin/env python3
"""Generate Figure 4 for Paper #1 (Chemical Science revision, Issue #17 + #19 polish).

Take-home: more information does not always help; two independent stress tests.

Panels:
  a (Test A): Error after appending correlated columns (d = 64 -> 256), one small plot per
     predictor on a shared scale. The peak of each foundation model is labelled.
  b (Test A): Fixed-width shear, its controls and native ZCA whitening on TabPFN-3.5.
  c (Test B): Linear-probe shifts from auxiliary QM12 supervision at two widths (3 seeds).
  d (Test B): The matching downstream error, seed by seed. The tick is the seed mean.
(Stage 2 SDM sheared-ZCA subpanel moved to ESI per #19 so native vs sheared ZCA are never
visually conflated.)
"""

from __future__ import annotations

import json

import numpy as np
from p1_chemsci_svg import (
    BLUE,
    BLUE_LIGHT,
    CHARCOAL,
    GRID,
    HAIR,
    INK,
    MUTED,
    NAVY,
    OMNI_TEAL,
    RUNS,
    SLATE,
    export,
    heading,
    line,
    marker,
    poly,
    polyline,
    r2,
    rect,
    signed,
    text,
    x_axis,
    y_axis,
)

H = 700.0
ROW_Y = 358.0  # heading baseline of panels b, c and d
PT, PB = ROW_Y + 42.0, ROW_Y + 290.0
COL_X = (14.0, 350.0, 686.0)
COL_W = 300.0

FOUNDATION = ("TabICLv2", "TabPFN-3.5", "TabFM", "Kumo-L", "Causilo 1.5")
CLASSICAL = ("LightGBM", "Ridge")
B_LABELS = ("Shear", "Random rotation", "Matched spectrum", "Shear, inverted", "ZCA whitening")
C_LABELS = ("H-bonds (IMHB)", "Quantum (QM8)", "3D shape (PBF)", "PM6-64", "2D symmetry")


# ---------------------------------------------------------------------------
# Load verified primary JSON data
# ---------------------------------------------------------------------------
def load_data() -> dict:
    g1 = json.loads((RUNS / "exp_p1_chemsci/geometry/stage1_results.json").read_text())
    sdm_old = json.loads((RUNS / "exp_followup_sdm_tfms/results.json").read_text())
    qm = json.loads((RUNS / "exp_p1_chemsci/qm_width/results.json").read_text())
    c240 = json.loads((RUNS / "exp_chembl3d_joint_240k/results.json").read_text())

    rhos = ["0", "0.5", "0.8", "0.95", "0.999"]
    app = g1["part_a_append"]["Omni_64"]["no_clip"]["summary_across_seeds"]
    app_c10 = g1["part_a_append"]["Omni_64"]["clip10"]["summary_across_seeds"]
    assert (
        abs(
            app["tabpfn35-full"]["append_rho_0.8"]["mean_across_seeds"]
            - app_c10["tabpfn35-full"]["append_rho_0.8"]["mean_across_seeds"]
        )
        < 1e-6
    )

    def stage1_curve(pred: str) -> list[float]:
        b = app[pred]["baseline_d64"]["mean_across_seeds"]
        return [float(app[pred][f"append_rho_{r}"]["mean_across_seeds"] - b) for r in rhos]

    def sdm_curve(model_k: str) -> list[float]:
        ec = sdm_old[model_k]["collinearity_expansionrx"]["copy"]
        return [float(ec[f"d_{r}"]) for r in ["0.0", "0.5", "0.8", "0.95", "0.999"]]

    panel_a = {
        "rhos": ["0", "0.5", "0.8", "0.95", "0.999"],
        "TabICLv2": stage1_curve("tabicl2"),
        "TabPFN-3.5": stage1_curve("tabpfn35-full"),
        "TabFM": sdm_curve("tabfm"),
        "Kumo-L": sdm_curve("kumo-large"),
        "Causilo 1.5": sdm_curve("causilo1_5"),
        "LightGBM": stage1_curve("lgbm"),
        "Ridge": stage1_curve("ridge_global"),
    }

    def fixed_delta(base: str, cond: str) -> tuple[float, float]:
        d = g1["summary_across_seeds"][base]["tabpfn35-full"]
        id_m = d["identity"]["mean_across_seeds"]
        return (
            float(d[cond]["mean_across_seeds"] - id_m),
            float(d[cond]["sd_across_seeds"]),
        )

    pe = g1["part_e_real_embeddings"]["representations"]
    nat_zca_o64 = float(
        pe["Omni_64"]["variants"]["zca_1e-2"]["ma_rae"]["tabpfn35-full"]
        - pe["Omni_64"]["variants"]["raw"]["ma_rae"]["tabpfn35-full"]
    )
    nat_zca_o128 = float(
        pe["Omni_128"]["variants"]["zca_1e-2"]["ma_rae"]["tabpfn35-full"]
        - pe["Omni_128"]["variants"]["raw"]["ma_rae"]["tabpfn35-full"]
    )

    panel_b = [
        (
            "Shear (s = 1)",
            fixed_delta("Omni_64", "shear_s1"),
            fixed_delta("CheMeleon_PCA64", "shear_s1"),
        ),
        (
            "Haar orth. ctrl",
            fixed_delta("Omni_64", "ctrl_haar_orthogonal"),
            fixed_delta("CheMeleon_PCA64", "ctrl_haar_orthogonal"),
        ),
        (
            "SV-matched ctrl",
            fixed_delta("Omni_64", "ctrl_sv_matched_control"),
            fixed_delta("CheMeleon_PCA64", "ctrl_sv_matched_control"),
        ),
        (
            "Oracle inverse",
            fixed_delta("Omni_64", "rescue_oracle_inv_s1"),
            fixed_delta("CheMeleon_PCA64", "rescue_oracle_inv_s1"),
        ),
        ("Native ZCA (1e\u22122)", (nat_zca_o64, 0.0), (nat_zca_o128, 0.0)),
    ]

    pd_specs = [
        ("IMHB (size-adj.)", "delta_qm_imhb_size_ctrl"),
        ("QM8 (size-adj.)", "delta_qm_mean8_size_ctrl"),
        ("PBF (size-adj.)", "delta_qm_pbf_size_ctrl"),
        ("PM6-64 (raw)", "delta_pm6_raw"),
        ("2D Sym (raw)", "delta_sym_raw"),
    ]
    panel_c = []
    for lbl, key in pd_specs:
        w256 = qm["probe_deltas_multiseed"]["W256"][key]
        w1024 = qm["probe_deltas_multiseed"]["W1024"][key]
        panel_c.append(
            {
                "label": lbl,
                "m256": float(w256["mean"]),
                "s256": float(w256["sd_ddof1"]),
                "m1024": float(w1024["mean"]),
                "s1024": float(w1024["sd_ddof1"]),
            }
        )

    d_240k = float(
        c240["arms"]["C1_Joint240k_ChEMBL3D_QM12"]["openadmet_17"]["openadmet-expansionrx"][
            "mean_main"
        ]
        - c240["arms"]["C0_Joint240k_ChEMBL2D_NoQM"]["openadmet_17"]["openadmet-expansionrx"][
            "mean_main"
        ]
    )
    ps = qm["interaction_expansionrx"]["full_width"]["seed_level_interaction"]["per_seed"]
    seeds_order = ["1701", "42", "2026"]
    panel_d = {
        "d_240k": d_240k,
        "w256": [(s, float(ps[s]["delta_narrow"])) for s in seeds_order],
        "w1024": [(s, float(ps[s]["delta_wide"])) for s in seeds_order],
        "inter": [(s, float(ps[s]["interaction_narrow_minus_wide"])) for s in seeds_order],
    }

    return {"a": panel_a, "b": panel_b, "c": panel_c, "d": panel_d}


def section(x: float, y: float, width: float, title: str) -> str:
    """Muted label and rule that tie panels to one of the two tests."""
    return text(x, y, title, "smallb", fill=MUTED) + line(x, y + 8, x + width, y + 8, HAIR, 1.4)


# ---------------------------------------------------------------------------
# Panel a: Test A, appended correlated columns (d = 64 -> 256)
# ---------------------------------------------------------------------------
def panel_a(pa: dict) -> str:
    out = [
        heading(
            14,
            56,
            "a",
            "Foundation-model error peaks for partly redundant columns; "
            "classical models show no peak",
        )
    ]
    pt, pb = 114.0, 250.0
    y_min, y_max = -0.012, 0.122

    def sy(v: float) -> float:
        return pb - (v - y_min) / (y_max - y_min) * (pb - pt)

    width, pitch, x_first, split = 108.0, 129.0, 76.0, 20.0
    out.append(y_axis(14, x_first, pt, pb, "\u0394RAE (\u2193)"))
    for tk in (0.0, 0.05, 0.10):
        out.append(line(x_first - 4, sy(tk), x_first, sy(tk), INK, 1.0))
        out.append(text(x_first - 8, sy(tk) + 5, f"{tk:.2f}" if tk else "0", "tick", "end"))

    for i, name in enumerate(FOUNDATION + CLASSICAL):
        classical = name in CLASSICAL
        color = CHARCOAL if classical else NAVY
        left = x_first + i * pitch + (split if classical else 0.0)
        xs = [left + 11.0 + k * (width - 22.0) / 4.0 for k in range(5)]
        for tk in (0.05, 0.10):
            out.append(line(left, sy(tk), left + width, sy(tk), GRID, 0.8))
        pts = [(x, sy(v)) for x, v in zip(xs, pa[name], strict=True)]
        out.append(poly([(xs[0], sy(0)), *pts, (xs[-1], sy(0))], fill=color, opacity="0.12"))
        out.append(line(left, sy(0), left + width, sy(0), SLATE, 1.1, stroke_dasharray="4 3"))
        out.append(polyline(pts, color))
        out.extend(marker("o", x, y, color) for x, y in pts)
        out.append(text(left + width / 2, pt - 6, name, "label", "middle"))
        if not classical:
            k = int(np.argmax(pa[name]))
            out.append(
                text(
                    pts[k][0],
                    pts[k][1] - 11,
                    signed(pa[name][k], 3),
                    "smallb",
                    "middle",
                    fill=color,
                )
            )
        out.append(line(left, pb, left + width, pb, INK, 1.1))
        for k, x in enumerate(xs):
            out.append(line(x, pb, x, pb + 4, INK, 1.0))
            if k in (0, 2, 4):
                out.append(text(x, pb + 19, pa["rhos"][k], "tick", "middle"))

    tfm_r = x_first + 4 * pitch + width
    cls_l = x_first + 5 * pitch + split
    for left, right, label in (
        (x_first, tfm_r, "Tabular foundation models"),
        (cls_l, cls_l + pitch + width, "Classical models"),
    ):
        out.append(text(left, 84, label, "labelb"))
        out.append(line(left, 91, right, 91, HAIR, 1.0))
    out.append(
        text(
            (x_first + cls_l + pitch + width) / 2,
            pb + 40,
            "Correlation \u03c1 of the 192 appended columns (0, 0.5, 0.8, 0.95, 0.999)",
            "label",
            "middle",
        )
    )
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel b: Test A, fixed-width shear controls and native ZCA (TabPFN-3.5)
# ---------------------------------------------------------------------------
def panel_b(rows: list) -> str:
    x0 = COL_X[0]
    out = [heading(x0, ROW_Y, "b", "At fixed width, shifts stay small")]
    pl, pr = x0 + 144.0, x0 + COL_W

    def sx(v: float) -> float:
        return pl + (v + 0.013) / 0.044 * (pr - pl)

    for tk in (-0.01, 0.01, 0.02, 0.03):
        out.append(line(sx(tk), PT, sx(tk), PB, GRID, 0.8))
    out.append(line(sx(0), PT, sx(0), PB, SLATE, 1.1, stroke_dasharray="4 3"))

    # The second ZCA value is Baby-Omni at 128d, not CheMeleon
    omni = [(lbl, r[1]) for lbl, r in zip(B_LABELS, rows, strict=True)]
    omni.append(("ZCA, 128d prefix", rows[-1][2]))
    chem = [(lbl, r[2]) for lbl, r in zip(B_LABELS[:4], rows[:4], strict=True)]
    y = PT + 1.0
    for group, members, color, kind in (
        ("Baby-Omni (64d)", omni, OMNI_TEAL, "s"),
        ("CheMeleon PCA (64d)", chem, SLATE, "o"),
    ):
        y += 14.0
        out.append(
            text(x0, y, group, "smallb", fill=OMNI_TEAL if kind == "s" else MUTED, halo=True)
        )
        for label, (v, sd) in members:
            y += 19.6
            out.append(text(x0 + 10, y, label, "label"))
            if sd > 0:
                out.append(line(sx(v - sd), y - 5, sx(v + sd), y - 5, color, 1.8))
            out.append(marker(kind, sx(v), y - 5, color))
        y += 13.0
    ticks = [(sx(v), signed(v, 2)) for v in (-0.01, 0, 0.02)]
    out.append(x_axis(pl, pr, PB, ticks))
    out.append(
        text((x0 + pr) / 2, PB + 40, "\u0394RAE vs untransformed (\u2193)", "label", "middle")
    )
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel c: Test B, probe shifts from QM12 supervision (3 seeds, two widths)
# ---------------------------------------------------------------------------
def panel_c(rows: list[dict]) -> str:
    x0 = COL_X[1]
    out = [heading(x0, ROW_Y, "c", "Three probes gain, two slip")]
    pl, pr = x0 + 122.0, x0 + COL_W

    def sx(v: float) -> float:
        return pl + (v + 0.045) / 0.375 * (pr - pl)

    for x, label, color in ((pl, "256d", BLUE_LIGHT), (pl + 66, "1,024d", BLUE)):
        out.append(rect(x, ROW_Y + 17, 11, 11, color))
        out.append(text(x + 17, ROW_Y + 27.5, label, "tick"))
    for tk in (0.1, 0.2, 0.3):
        out.append(line(sx(tk), PT, sx(tk), PB, GRID, 0.8))

    y = PT + 1.0
    bar = 13.0
    for group, members in (("Size-adjusted", (0, 1, 2)), ("Unadjusted", (3, 4))):
        y += 14.0
        out.append(text(x0, y, group, "small", halo=True))
        y += 5.0
        for i in members:
            r = rows[i]
            out.append(text(x0 + 10, y + bar + 5.5, C_LABELS[i], "label"))
            for k, (m, sd, color) in enumerate(
                ((r["m256"], r["s256"], BLUE_LIGHT), (r["m1024"], r["s1024"], BLUE))
            ):
                top = y + k * (bar + 1.5)
                yc = top + bar / 2
                out.append(rect(min(sx(0), sx(m)), top, abs(sx(m) - sx(0)), bar, color))
                out.append(line(sx(m - sd), yc, sx(m + sd), yc, INK, 1.1))
                xt = sx(max(m + sd, 0.0)) + 5
                out.append(text(xt, yc + 5, signed(m, 2), "tick", halo=True))
            y += 2 * bar + 11.5
        y += 7.0
    out.append(line(sx(0), PT, sx(0), PB, INK, 1.1))
    out.append(x_axis(pl, pr, PB, [(sx(v), signed(v, 1)) for v in (0, 0.1, 0.2, 0.3)]))
    label = f"Change in probe {r2(' with QM12 (\u2191)')}"
    out.append(text((x0 + pr) / 2, PB + 40, label, "label", "middle"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel d: Test B, downstream error change from QM12 supervision, seed by seed
# ---------------------------------------------------------------------------
def panel_d(pd: dict) -> str:
    x0 = COL_X[2]
    out = [heading(x0, ROW_Y, "d", "No consistent downstream benefit")]
    pl, pr, num = x0 + 98.0, x0 + 244.0, x0 + COL_W

    def sx(v: float) -> float:
        return pl + (v + 0.022) / 0.08 * (pr - pl)

    styles = {"1701": ("D", BLUE), "42": ("o", SLATE), "2026": ("s", SLATE)}
    for (seed, (kind, color)), dx in zip(styles.items(), (6.0, 105.0, 148.0), strict=True):
        out.append(marker(kind, x0 + dx, ROW_Y + 22.5, color))
        label = f"seed {seed}" if seed == "1701" else seed
        out.append(text(x0 + dx + 10, ROW_Y + 27.5, label, "tick"))
    out.append(text(num, ROW_Y + 27.5, "mean", "smallb", "end"))
    for tk in (-0.02, 0.02, 0.04):
        out.append(line(sx(tk), PT, sx(tk), PB, GRID, 0.8))
    out.append(line(sx(0), PT, sx(0), PB, SLATE, 1.1, stroke_dasharray="4 3"))

    y = PT + 1.0
    for group, members in (
        ("240k molecules", (("one run", [("", pd["d_240k"])]),)),
        ("100k molecules, three seeds", (("256d", pd["w256"]), ("1,024d", pd["w1024"]))),
        ("Width effect (256d \u2212 1,024d)", (("difference", pd["inter"]),)),
    ):
        y += 14.0
        out.append(text(x0, y, group, "small", halo=True))
        for label, points in members:
            y += 28.0
            values = [v for _, v in points]
            mean = float(np.mean(values))
            yc = y - 5.0
            out.append(text(x0 + 10, y, label, "label"))
            out.append(text(num, y, signed(mean, 3), "tick", "end"))
            if len(points) == 1:
                out.append(marker("o", sx(mean), yc, INK))
                continue
            out.append(line(sx(min(values)), yc, sx(max(values)), yc, HAIR, 2.4))
            out.append(line(sx(mean), yc - 10, sx(mean), yc + 10, INK, 1.8))
            for seed, v in points:
                kind, color = styles[seed]
                out.append(marker(kind, sx(v), yc, color))
        y += 26.0
    out.append(x_axis(pl, pr, PB, [(sx(v), signed(v, 2)) for v in (-0.02, 0, 0.04)]))
    out.append(text((x0 + num) / 2, PB + 40, "\u0394RAE with QM12 (\u2193)", "label", "middle"))
    return "".join(out)


def main() -> None:
    d = load_data()
    body = "\n".join(
        [
            section(14, 22, 972, "Test A: redundant features (64d \u2192 256d)"),
            panel_a(d["a"]),
            section(COL_X[0], 326, COL_W, "Test A: transformed features"),
            section(COL_X[1], 326, 636, "Test B: extra 3D quantum supervision (QM12)"),
            panel_b(d["b"]),
            panel_c(d["c"]),
            panel_d(d["d"]),
        ]
    )
    export("fig4_info_boundaries", body, H)


if __name__ == "__main__":
    main()
