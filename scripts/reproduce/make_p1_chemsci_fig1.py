#!/usr/bin/env python3
"""Generate Figure 1 for Paper #1 (Chemical Science revision, Issue #17 + #19 polish).

Take-home: The need for wide representations depends on the downstream predictor.
Layout: two rows, three panels, 170.5 mm wide (RSC maximum 171 mm), Arial >= 7 pt.

Panels:
  a: Three routes to a narrow embedding (native ladder, post-hoc PCA/RoFE, distilled
     student). Square areas are proportional to encoder parameters and bar lengths to
     embedding dimensions. Also exported as fig1a_schematic_standalone.{svg,pdf,png}.
  b: Width ladder over 75 core tasks, 5-seed direct fine-tuning vs frozen TabPFN-3.5.
     CheMeleon-2048 is a detached reference because its pretraining targets differ.
  c: Post-hoc PCA vs RoFE of CheMeleon-2048 on ExpansionRx-9 (3 Haar seeds +/- s.d.).
     The 512d fits on the 190k unlabeled pool sit in their own strip.
"""

from __future__ import annotations

import json
import math

import numpy as np
from p1_chemsci_svg import (
    AMBER,
    CRIMSON,
    GRID,
    HAIR,
    INK,
    MUTED,
    NAVY,
    OMNI_TEAL,
    PURPLE,
    RUNS,
    SLATE,
    arrow,
    circle,
    diamond,
    export,
    heading,
    line,
    poly,
    polyline,
    rect,
    text,
    y_axis,
)

H = 612.0
PANEL_A_H = 226.0
PANEL_Y = 262.0  # heading baseline of panels b and c
NAVY_FILL = "#DCE6F0"
CRIMSON_FILL = "#F5DFDF"

PARAM_COUNTS = {
    64: (18_368, "18K"),
    128: (53_120, "53K"),
    256: (171_776, "172K"),
    512: (605_696, "606K"),
    1024: (2_259_968, "2.26M"),
    2048: (8_714_240, "8.71M"),
}


def signed_pct(v: float) -> str:
    return f"{v:+.1f}%".replace("-", "\u2212")


# ---------------------------------------------------------------------------
# Load verified primary JSON data
# ---------------------------------------------------------------------------
def load_data() -> dict:
    s1 = json.loads((RUNS / "eval_chemeleon_parity/step1_statistical_summary.json").read_text())
    rofe = json.loads((RUNS / "exp_followup_rofe/results.json").read_text())
    mt = json.loads((RUNS / "exp_p1_chemsci/matched_teachers/results.json").read_text())

    from chemprop import nn as cpnn

    for d, (expected_n, _) in PARAM_COUNTS.items():
        actual_n = sum(p.numel() for p in cpnn.BondMessagePassing(d_h=d, depth=6).parameters())
        assert actual_n == expected_n

    dims = [64, 128, 256, 512, 1024]
    ladder: dict[str, list[dict]] = {"ft": [], "tabpfn": []}
    for d in dims:
        m = f"baby-{d}"
        for mode in ("ft", "tabpfn"):
            rels = [t[mode][m]["rel_pct"] for t in s1["per_task"]]
            q25, med, q75 = np.percentile(rels, [25, 50, 75])
            ladder[mode].append(
                {
                    "d": d,
                    "param": PARAM_COUNTS[d][1],
                    "med": float(med),
                    "q25": float(q25),
                    "q75": float(q75),
                }
            )

    rx_sum = rofe["expansionrx"]["summary_ma_rae"]
    erx_arms = mt["suites"]["expansionrx"]["arms_all_row"]

    return {
        "dims": dims,
        "ladder": ladder,
        "rofe": {
            "raw_2048": float(rx_sum["CheMeleon-2048"]),
            "pca": [float(rx_sum[f"PCA-{d}"]) for d in dims],
            "rofe": [float(rx_sum[f"RoFE-{d}"]) for d in dims],
            "rofe_sd": [float(rx_sum[f"RoFE-{d}_std"]) for d in dims],
            "pca_190k_512": float(erx_arms["CheM-190k-PCA-512"]["suite_mean_across_seeds"]),
            "rofe_190k_512": float(erx_arms["CheM-190k-RoFE-512"]["suite_mean_across_seeds"]),
            "rofe_190k_512_sd": float(erx_arms["CheM-190k-RoFE-512"]["suite_sd_across_seeds"]),
        },
    }


# ---------------------------------------------------------------------------
# Panel a: three routes to a narrow embedding, glyphs drawn to scale
# ---------------------------------------------------------------------------
PARAM_SIDE = 40.0 / math.sqrt(PARAM_COUNTS[2048][0])  # square area = encoder parameters
DIM_LEN = 150.0 / 2048.0  # bar length = embedding dimensions
OMNI_PARAMS = 1_920_000  # Baby-Omni, 1.92M


def panel_a() -> str:
    x_enc, x_emb, x_box, x_end = 270.0, 480.0, 776.0, 986.0
    y1, y2, y3 = 97.0, 149.0, 197.0
    out = [heading(14, 24, "a", "Three routes to a narrow embedding")]

    for x, label, note, dx in (
        (14, "Route", "", 0),
        (x_enc, "Encoder", "area = parameters", 68),
        (x_emb, "Embedding", "length = dimensions", 89),
        (x_box, "Downstream learner", "", 0),
    ):
        out.append(text(x, 56, label, "stage"))
        if note:
            out.append(text(x + dx, 56, note, "small"))
    out.append(line(14, 65, x_end, 65, HAIR, 1.0))

    for y, name, note, color in (
        (y1, "Native compact encoder", "trained narrow (panel b)", INK),
        (y2, "Wide encoder + PCA / RoFE", "compressed afterwards (panel c)", INK),
        (y3, "Distilled compact student", "four teachers, one encoder (Fig. 2)", OMNI_TEAL),
    ):
        out.append(text(14, y - 3, name, "labelb", fill=color))
        out.append(text(14, y + 14, note, "small"))

    # Encoders
    x = x_enc
    for d in (64, 128, 256, 512, 1024):
        side = PARAM_SIDE * math.sqrt(PARAM_COUNTS[d][0])
        out.append(rect(x, y1 - side / 2, side, side, INK))
        x += side + 7.0
    side = PARAM_SIDE * math.sqrt(PARAM_COUNTS[2048][0])
    out.append(rect(x_enc, y2 - side / 2, side, side, SLATE))
    side = PARAM_SIDE * math.sqrt(OMNI_PARAMS)
    out.append(rect(x_enc, y3 - side / 2, side, side, OMNI_TEAL))
    for y, label in ((y1, "18K\u20132.26M"), (y2, "8.71M"), (y3, "1.92M")):
        out.append(text(x_enc + 80, y + 5, label, "small"))
        out.append(arrow(x_emb - 40, y, x_emb - 14, y, MUTED, 1.2, 5.5))

    # Embeddings
    for i, d in enumerate((64, 128, 256, 512, 1024)):
        out.append(rect(x_emb, y1 - 18 + i * 7.6, d * DIM_LEN, 5.4, INK))
    out.append(rect(x_emb, y2 - 13, 2048 * DIM_LEN, 10, SLATE, opacity="0.45"))
    out.append(rect(x_emb, y2 + 1, 1024 * DIM_LEN, 5.4, AMBER))  # PCA and RoFE, as in panel c
    out.append(rect(x_emb, y2 + 8.6, 1024 * DIM_LEN, 5.4, PURPLE))
    out.append(rect(x_emb, y3 - 5, 512 * DIM_LEN, 10, OMNI_TEAL))
    for y0, h, dims in ((y2 + 1, 13, (64, 128, 256, 512)), (y3 - 5, 10, (64, 128, 256))):
        for d in dims:
            out.append(line(x_emb + d * DIM_LEN, y0, x_emb + d * DIM_LEN, y0 + h, "#FFFFFF", 1.1))
    x_lab = x_emb + 160
    out.append(text(x_lab, y1 + 5, "64\u20131,024d", "small"))
    out.append(text(x_lab, y2 - 3, "2,048d, cut to", "small"))
    out.append(text(x_lab, y2 + 13, "64\u20131,024d", "small"))
    out.append(text(x_lab, y3 - 3, "64\u2013512d,", "small"))
    out.append(text(x_lab, y3 + 13, "nested", "small"))

    # Learners: only the native ladder is also fine-tuned
    out.append(rect(x_box, 72, x_end - x_box, 26, CRIMSON_FILL, rx="3"))
    out.append(circle(x_box + 16, 85, 4.0, "#FFFFFF", CRIMSON, 1.8))
    out.append(text(x_box + 30, 90, "Direct fine-tuning", "labelb", fill=CRIMSON))
    out.append(rect(x_box, 104, x_end - x_box, 112, NAVY_FILL, rx="3"))
    out.append(circle(x_box + 16, 153, 4.4, NAVY))
    out.append(text(x_box + 30, 158, "Frozen TabPFN-3.5", "labelb", fill=NAVY))
    out.append(text(x_box + 30, 175, "embedding stays fixed", "small"))
    for y, color in ((85.0, CRIMSON), (111.0, NAVY), (y2, NAVY), (y3, NAVY)):
        out.append(arrow(x_box - 26, y, x_box - 3, y, color, 1.4, 6.0))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel b: direct fine-tuning vs frozen TabPFN-3.5 width ladder (75 core tasks)
# ---------------------------------------------------------------------------
def panel_b(data: dict) -> str:
    x0, y0 = 14.0, PANEL_Y
    out = [heading(x0, y0, "b", "Fine-tuning needs width, TabPFN-3.5 far less")]
    pl, pr = x0 + 64.0, x0 + 462.0
    pt, pb = y0 + 22.0, y0 + 278.0
    y_min, y_max = -22.0, 5.0

    def sy(v: float) -> float:
        return pb - (v - y_min) / (y_max - y_min) * (pb - pt)

    # Left margin holds the 64d values, the gap before 2,048 the 1,024d values
    xs = [pl + 67.0 + i * 57.0 for i in range(5)] + [pr - 38.0]
    for tk in (-20, -15, -10, -5, 0, 5):
        yt = sy(tk)
        if tk:
            out.append(line(pl, yt, pr, yt, GRID, 0.8))
        out.append(line(pl - 4, yt, pl, yt, INK, 1.0))
        label = f"{tk:+d}".replace("-", "\u2212") if tk else "0"
        out.append(text(pl - 8, yt + 5, label, "tick", "end"))
    out.append(y_axis(x0, pl, pt, pb, "Score vs CheMeleon-2048 (%)"))
    out.append(line(pl, pb, pr, pb, INK, 1.1))

    series = (
        (data["ladder"]["ft"], CRIMSON, CRIMSON_FILL),
        (data["ladder"]["tabpfn"], NAVY, NAVY_FILL),
    )
    for rows, _, fill in series:  # interquartile range over the 75 tasks
        up = [(x, sy(r["q75"])) for x, r in zip(xs, rows, strict=False)]
        lo = [(x, sy(r["q25"])) for x, r in zip(xs, rows, strict=False)][::-1]
        out.append(poly(up + lo, fill=fill, opacity="0.75"))
    out.append(line(pl, sy(0), pr, sy(0), SLATE, 1.2, stroke_dasharray="4 3"))
    dx = 3.0  # offset so the two series do not hide each other
    for rows, color, _ in series:
        shift = -dx if color == NAVY else dx
        pts = [(x + shift, sy(r["med"])) for x, r in zip(xs, rows, strict=False)]
        out.append(polyline(pts, color))
        for x, y in pts:
            if color == NAVY:
                out.append(circle(x, y, 4.4, NAVY, "#FFFFFF", 0.9))
            else:
                out.append(circle(x, y, 4.0, "#FFFFFF", CRIMSON, 1.8))

    # CheMeleon-2048 is a detached reference: its pretraining targets differ
    out.append(diamond(xs[5], sy(0), 5.4, SLATE, "#FFFFFF", 0.9))
    out.append(text(xs[5], sy(0) - 25, "CheMeleon", "small", "middle"))

    for x, d in zip(xs, PARAM_COUNTS, strict=True):
        out.append(line(x, pb, x, pb + 4, INK, 1.0))
        out.append(text(x, pb + 19, f"{d:,}", "tick", "middle"))
        out.append(text(x, pb + 36, PARAM_COUNTS[d][1], "small", "middle"))
    out.append(
        text(
            (pl + pr) / 2,
            pb + 57,
            "Encoder width d (top) and parameters (bottom)",
            "label",
            "middle",
        )
    )

    ft, tab = data["ladder"]["ft"], data["ladder"]["tabpfn"]
    for x, y, value, anchor, color in (
        (xs[0] - 10, sy(tab[0]["med"]) + 5, tab[0]["med"], "end", NAVY),
        (xs[4] + 11, sy(0) - 6, tab[4]["med"], "start", NAVY),
        (xs[0] - 10, sy(ft[0]["med"]) + 5, ft[0]["med"], "end", CRIMSON),
        (xs[4] + 11, sy(0) + 17, ft[4]["med"], "start", CRIMSON),
    ):
        out.append(text(x, y, signed_pct(value), "smallb", anchor, fill=color, halo=True))

    out.append(text(xs[0], sy(2.0), "Frozen TabPFN-3.5", "labelb", fill=NAVY))
    out.append(text(xs[1] + 22, sy(-12.5) + 5, "Direct fine-tuning", "labelb", fill=CRIMSON))
    out.append(text(pr, sy(-17.5) + 5, "Median and interquartile range, 75 tasks", "small", "end"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel c: post-hoc PCA vs RoFE of CheMeleon-2048 on ExpansionRx-9
# ---------------------------------------------------------------------------
def panel_c(data: dict) -> str:
    x0, y0 = 516.0, PANEL_Y
    out = [heading(x0, y0, "c", "At 1,024d, PCA error jumps; RoFE error does not")]
    pl, pr = x0 + 64.0, x0 + 348.0  # fitted on each task's training data
    ql, qr = x0 + 362.0, x0 + 470.0  # fitted on the 190k unlabeled pool
    pt, pb = y0 + 22.0, y0 + 278.0
    y_min, y_max = 0.674, 0.762

    def sy(v: float) -> float:
        return pb - (v - y_min) / (y_max - y_min) * (pb - pt)

    rx, dims = data["rofe"], data["dims"]
    xs = [pl + 22.0 + i * 50.0 for i in range(5)]  # right margin holds the 1,024d values
    x_pca, x_rofe = ql + 24.0, qr - 24.0

    for tk in (0.68, 0.70, 0.72, 0.74, 0.76):
        out.append(line(pl, sy(tk), pr, sy(tk), GRID, 0.8))
        out.append(line(ql, sy(tk), qr, sy(tk), GRID, 0.8))
        out.append(line(pl - 4, sy(tk), pl, sy(tk), INK, 1.0))
        out.append(text(pl - 8, sy(tk) + 5, f"{tk:.2f}", "tick", "end"))
    out.append(y_axis(x0, pl, pt, pb, "ExpansionRx-9 MA-RAE (\u2193)"))
    for a, b in ((pl, pr), (ql, qr)):
        out.append(line(a, pb, b, pb, INK, 1.1))
        out.append(
            line(a, sy(rx["raw_2048"]), b, sy(rx["raw_2048"]), SLATE, 1.2, stroke_dasharray="4 3")
        )

    def rofe_point(x: float, mean: float, sd: float) -> str:
        bar = line(x, sy(mean - sd), x, sy(mean + sd), PURPLE, 1.3)
        return bar + diamond(x, sy(mean), 5.0, PURPLE, "#FFFFFF", 0.8)

    dx = 4.0  # offset so the two series do not hide each other
    out.append(polyline([(x + dx, sy(v)) for x, v in zip(xs, rx["rofe"], strict=True)], PURPLE))
    out.append(polyline([(x - dx, sy(v)) for x, v in zip(xs, rx["pca"], strict=True)], AMBER))
    for x, v, sd in zip(xs, rx["rofe"], rx["rofe_sd"], strict=True):
        out.append(rofe_point(x + dx, v, sd))
    for x, v in zip(xs, rx["pca"], strict=True):
        out.append(circle(x - dx, sy(v), 4.4, AMBER, "#FFFFFF", 0.8))
    out.append(circle(x_pca, sy(rx["pca_190k_512"]), 4.4, AMBER, "#FFFFFF", 0.8))
    out.append(rofe_point(x_rofe, rx["rofe_190k_512"], rx["rofe_190k_512_sd"]))

    for x, d in zip(xs, dims, strict=True):
        out.append(line(x, pb, x, pb + 4, INK, 1.0))
        out.append(text(x, pb + 19, f"{d:,}", "tick", "middle"))
    for x, label in ((x_pca, "PCA"), (x_rofe, "RoFE")):
        out.append(line(x, pb, x, pb + 4, INK, 1.0))
        out.append(text(x, pb + 19, label, "tick", "middle"))
    out.append(text((pl + pr) / 2, pb + 40, "Compressed dimension d", "label", "middle"))
    out.append(text((pl + pr) / 2, pb + 57, "fitted on training data", "small", "middle"))
    out.append(text((ql + qr) / 2, pb + 40, "d = 512", "label", "middle"))
    out.append(text((ql + qr) / 2, pb + 57, "fitted on 190k", "small", "middle"))

    for x, value, anchor, color in (
        (xs[-1] + 6, rx["pca"][-1], "start", AMBER),
        (xs[-1] + 13, rx["rofe"][-1], "start", PURPLE),
        (x_pca + 10, rx["pca_190k_512"], "start", AMBER),
        (x_rofe - 10, rx["rofe_190k_512"], "end", PURPLE),
    ):
        # 1 unit above centre keeps 0.7174 clear of the uncompressed line
        out.append(text(x, sy(value) + 4, f"{value:.4f}", "smallb", anchor, fill=color, halo=True))
    out.append(text((ql + qr) / 2, sy(rx["raw_2048"]) + 19, "Uncompressed", "small", "middle"))
    out.append(
        text((ql + qr) / 2, sy(rx["raw_2048"]) + 36, f"{rx['raw_2048']:.4f}", "small", "middle")
    )

    lx, ly = pl + 14.0, pt + 14.0
    out.append(circle(lx, ly, 4.4, AMBER))
    out.append(text(lx + 12, ly + 5, "PCA", "labelb", fill=AMBER))
    out.append(diamond(lx, ly + 20, 5.0, PURPLE))
    out.append(text(lx + 12, ly + 25, "RoFE, rotated PCA", "labelb", fill=PURPLE))
    out.append(text(lx + 12, ly + 42, "3 seeds \u00b1 s.d.", "small"))
    return "".join(out)


def main() -> None:
    data = load_data()
    rule = line(14, 232, 986, 232, HAIR, 1.0)
    body = "\n".join([rule, panel_a(), panel_b(data), panel_c(data)])
    export("fig1_width_challenge", body, H)
    export("fig1a_schematic_standalone", panel_a(), PANEL_A_H, export_tif=False)


if __name__ == "__main__":
    main()
