#!/usr/bin/env python3
"""Generate Figure 5 for Paper #1 (Chemical Science revision, Issue #17 + #18/#19 polish).

Take-home: one small, conformer-free encoder improves on CheMeleon-2048 in most suites, but
the gain depends on the number of labels and on the predictor.

Panels:
  a: Macro mean gain of Baby-Omni over CheMeleon-2048 by suite, with 95% cluster CIs
     (TabPFN-3.5). The tick is the suite median. Teal intervals exclude zero.
  b: Feature-extraction time per molecule on two datasets (log scale). Monroe was timed in
     its own environment, on External-11 only.
  c: External-11 learning curves with the number of feasible tasks at each budget, and the
     mean normalized AULC error of each representation.
  d: The contrast of panel a, on the same scale, for other predictors: ten external tasks on
     identical splits (top, point estimates) and four tasks at low N (bottom, 95% CIs).
"""

from __future__ import annotations

import json
import math

import numpy as np
from p1_chemsci_svg import (
    AMBER,
    CHARCOAL,
    GRID,
    HAIR,
    INK,
    MUTED,
    OMNI_TEAL,
    PURPLE,
    RUNS,
    SLATE,
    export,
    heading,
    line,
    marker,
    polyline,
    rect,
    signed,
    text,
    x_axis,
    y_axis,
)

H = 670.0
COL_X = (14.0, 516.0)
COL_W = 470.0
ROW_Y = (24.0, 350.0)  # heading baselines of panels a, b and c, d
GAIN_L, GAIN_R = 172.0, 408.0  # shared gain axis of panels a and d
LOW_N = (64, 256)

A_GROUPS = (
    (None, (("All tasks", "86", "main", "all86"),)),
    (
        "Core-75",
        (
            ("OpenADMET", "17", "main", "openadmet"),
            ("Polaris/TDC", "28", "main", "polaris28"),
            ("MoleculeACE", "30", "main", "moleculeace"),
        ),
    ),
    (
        "External-11",
        (
            ("ASAP", "7", "sens", "asap7_only"),
            ("TDC (grouped)", "4", "sens", "tdc4_grouped_only"),
        ),
    ),
)
C_SERIES = (
    ("RDKit2D+ECFP4-SVD64", "RDKit2D + FP", CHARCOAL, "o", False),
    ("4T-190k-RoFE-512", "4T-RoFE", PURPLE, "D", False),
    ("Hyb-128", "Hyb-128", OMNI_TEAL, "s", True),
    ("Baby-Omni_512", "Baby-Omni", OMNI_TEAL, "s", False),
)
UNMATCHED_TASK = "TDC_Carcinogens_Lagunin"  # not on identical splits across predictors


# ---------------------------------------------------------------------------
# Load verified primary JSON data
# ---------------------------------------------------------------------------
def rel_gain(new: float, ref: float, higher_is_better: bool) -> float:
    """Relative improvement of new over ref, in percent."""
    return 100.0 * (new - ref if higher_is_better else ref - new) / abs(ref)


def load_data() -> dict:
    base = RUNS / "exp_p1_chemsci"
    g86 = json.loads((base / "audit/unified_86tasks_grouped_boot5000.json").read_text())
    mt = json.loads((base / "matched_teachers/results.json").read_text())
    le = json.loads((base / "label_efficiency/primary_results.json").read_text())
    cp = json.loads((base / "label_efficiency/cross_predictor_primary_results.json").read_text())
    sdm = json.loads((RUNS / "exp_followup_sdm_tfms/results.json").read_text())

    suites = {
        "main": g86["suite_cluster_bootstrap_holm_M3"],
        "sens": g86["sensitivity_suites_holm_M3"],
    }
    panel_a = {}
    for _, members in A_GROUPS:
        for _, _, block, key in members:
            d = suites[block][key]["omni512_vs_chem"]
            lo, hi = d["macro_mean_rel_pct_ci95"]
            panel_a[key] = {
                "mean": float(d["macro_mean_rel_pct"]),
                "median": float(d["macro_median_rel_pct"]),
                "ci": (float(lo), float(hi)),
            }

    def encode_ms(suite: str, teacher: str | None = None) -> float:
        s = mt["suites"][suite]
        if teacher is None:
            return float(s["student_encode_meta"]["Baby-Omni_512"]["per_mol_encode_ms"])
        teachers = s["teacher_cache_coverage"]["cache_meta"]["teachers"]
        return float(teachers[teacher]["per_mol_encode_ms"])

    panel_b: list[tuple[float | None, float]] = [
        (encode_ms("expansionrx", teacher), encode_ms("external11", teacher))
        for teacher in (None, "chemeleon", "mordred")
    ]
    panel_b.append((None, 158.82 * 1000.0 / 3648.0))  # Monroe: 158.82 s for 3,648 molecules

    budgets = [32, 64, 128, 256, "full"]
    tasks = le["tasks"].values()

    def score(task: dict, key: str, n: int | str) -> float | None:
        curve = task["curves"][key]
        if n == "full":
            return curve["mean_scores"][-1]
        return curve["mean_scores"][curve["ns"].index(n)] if n in curve["ns"] else None

    def curve_gain(key: str, n: int | str) -> float:
        pairs = [
            (score(t, key, n), score(t, "CheMeleon-2048", n), t["higher_is_better"]) for t in tasks
        ]
        return float(
            np.mean([rel_gain(a, b, h) for a, b, h in pairs if a is not None and b is not None])
        )

    counts = [sum(score(t, "Baby-Omni_512", n) is not None for t in tasks) for n in budgets]
    assert counts == [11, 11, 11, 10, 11]
    aulc = le["aulc_suite_summary"]
    panel_c = {
        "budgets": budgets,
        "counts": counts,
        "gain": {key: [curve_gain(key, n) for n in budgets] for key, *_ in C_SERIES},
        "aulc": {
            key: float(aulc[key]["mean_normalized_aulc_error"])
            for key in (*(s[0] for s in C_SERIES), "CheMeleon-2048")
        },
    }

    # Common-10: external tasks on splits that are identical across the four TFMs
    tabpfn = [
        r["omni512_vs_chem"]["cluster"]["delta_rel_pct"]
        for r in g86["rows86"]
        if r["panel"] == "external11" and r["name"] != UNMATCHED_TASK
    ]

    def sdm_gains(model: str) -> list[float]:
        return [
            rel_gain(r["scores"]["Omni_512"], r["scores"]["CheMeleon-2048"], r["higher_is_better"])
            for r in sdm[model]["bench_external_11"]["rows"]
            if r["name"] != UNMATCHED_TASK
        ]

    common10 = []
    for label, gains in (
        ("TabPFN-3.5", tabpfn),
        ("TabFM", sdm_gains("tabfm")),
        ("Kumo-L", sdm_gains("kumo-large")),
        ("Causilo 1.5", sdm_gains("causilo1_5")),
    ):
        assert len(gains) == 10
        common10.append((label, float(np.mean(gains)), None))

    low_n = []
    for key, label in (
        ("tabpfn35-full", "TabPFN-3.5"),
        ("linear", "Linear"),
        ("tabicl2", "TabICLv2"),
        ("lgbm", "LightGBM"),
    ):
        d = cp["by_predictor"][key]["low_n_bootstrap_vs_chemeleon"]
        lo, hi = d["suite_low_n_macro_mean_ci95"]
        low_n.append((label, float(d["suite_low_n_macro_mean_pct"]), (float(lo), float(hi))))

    return {"a": panel_a, "b": panel_b, "c": panel_c, "d": (common10, low_n)}


# ---------------------------------------------------------------------------
# Shared gain axis of panels a and d
# ---------------------------------------------------------------------------
def sx_gain(x0: float, v: float) -> float:
    return x0 + GAIN_L + (v + 5.0) / 18.0 * (GAIN_R - GAIN_L)


def gain_frame(x0: float, y0: float, pt: float, pb: float, note: str) -> str:
    """Column titles, grid, zero line and axis of a "gain over CheMeleon-2048" table."""
    out = [
        text(x0 + GAIN_L, y0 + 34, "Gain", "labelb"),
        text(x0 + GAIN_L + 42, y0 + 34, note, "small"),
        text(x0 + COL_W, y0 + 34, "Mean", "labelb", "end"),
        line(x0, pt - 5, x0 + COL_W, pt - 5, HAIR, 1.0),
    ]
    for tk in (-4, 4, 8, 12):
        out.append(line(sx_gain(x0, tk), pt, sx_gain(x0, tk), pb, GRID, 0.8))
    out.append(line(sx_gain(x0, 0), pt, sx_gain(x0, 0), pb, SLATE, 1.1, stroke_dasharray="4 3"))
    ticks = [(sx_gain(x0, v), signed(v)) for v in (-4, 0, 4, 8, 12)]
    out.append(x_axis(x0 + GAIN_L, x0 + GAIN_R, pb, ticks, "Gain over CheMeleon-2048 (%)"))
    return "".join(out)


def gain_row(
    x0: float,
    y: float,
    mean: float,
    ci: tuple[float, float] | None,
    median: float | None = None,
    pooled: bool = False,
) -> str:
    """Interval, optional median tick and right-aligned mean; teal if the CI is above zero."""
    yc = y - 5.0
    color = INK if ci is None else OMNI_TEAL if ci[0] > 0 else SLATE
    out = []
    if ci is not None:
        out.append(line(sx_gain(x0, ci[0]), yc, sx_gain(x0, ci[1]), yc, color, 2.2))
    if median is not None:
        out.append(line(sx_gain(x0, median), yc - 10, sx_gain(x0, median), yc + 10, INK, 1.8))
    out.append(marker("s" if pooled else "o", sx_gain(x0, mean), yc, color))
    cls, fill = ("smallb", OMNI_TEAL) if pooled else ("tick", INK)
    out.append(text(x0 + COL_W, y, signed(mean, 2), cls, "end", fill=fill))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel a: gains by suite (TabPFN-3.5)
# ---------------------------------------------------------------------------
def panel_a(pa: dict) -> str:
    x0, y0 = COL_X[0], ROW_Y[0]
    pt, pb = y0 + 48.0, y0 + 242.0
    out = [
        heading(x0, y0, "a", "Clear gains in all suites but grouped TDC"),
        text(x0 + 150, y0 + 34, "Tasks", "labelb", "end"),
        gain_frame(x0, y0, pt, pb, "95% CI; tick = median"),
    ]
    y = pt - 5.0
    for group, members in A_GROUPS:
        if group:
            y += 32.0
            out.append(text(x0, y, group, "small"))
        for label, n, _, key in members:
            y += 21.5
            r, pooled = pa[key], group is None
            cls, fill = ("labelb", OMNI_TEAL) if pooled else ("label", INK)
            out.append(text(x0 + (0 if pooled else 10), y, label, cls, fill=fill))
            out.append(text(x0 + 150, y, n, "smallb" if pooled else "tick", "end", fill=fill))
            out.append(gain_row(x0, y, r["mean"], r["ci"], r["median"], pooled))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel b: feature-extraction time (excludes the downstream predictor)
# ---------------------------------------------------------------------------
def panel_b(rows: list[tuple[float | None, float]]) -> str:
    x0, y0 = COL_X[1], ROW_Y[0]
    pt, pb = y0 + 48.0, y0 + 242.0
    pl, pr = x0 + 138.0, x0 + COL_W
    out = [heading(x0, y0, "b", "About 0.1 ms per molecule, no conformers")]

    def sx(ms: float) -> float:
        return pl + (math.log10(ms) - math.log10(0.05)) / math.log10(400 / 0.05) * (pr - pl)

    for dx, label, hollow in ((0.0, "ExpansionRx", False), (124.0, "External-11", True)):
        out.append(marker("o", pl + dx + 5, y0 + 29, INK, hollow))
        out.append(text(pl + dx + 16, y0 + 34, label, "tick"))
    out.append(line(x0, pt - 5, x0 + COL_W, pt - 5, HAIR, 1.0))
    for tk in (0.1, 1.0, 10.0, 100.0):
        out.append(line(sx(tk), pt, sx(tk), pb, GRID, 0.8))

    specs = (
        ("Baby-Omni", "1.92M parameters", OMNI_TEAL, "s"),
        ("CheMeleon", "8.71M parameters", SLATE, "o"),
        ("Mordred", "2D descriptors", PURPLE, "o"),
        ("Monroe*", "3D conformers", AMBER, "o"),
    )
    pitch = (pb - pt) / len(rows)
    for i, ((name, detail, color, kind), values) in enumerate(zip(specs, rows, strict=True)):
        yc = pt + (i + 0.5) * pitch
        own = kind == "s"
        fill = OMNI_TEAL if own else INK
        out.append(text(x0, yc - 3, name, "labelb", fill=fill))
        out.append(text(x0, yc + 15, detail, "small"))
        measured = [(ms, k == 1) for k, ms in enumerate(values) if ms is not None]
        for k, (ms, hollow) in enumerate(measured):
            y = yc + (k - (len(measured) - 1) / 2) * 18.0
            out.append(line(pl, y, sx(ms), y, HAIR, 1.4))
            out.append(marker(kind, sx(ms), y, color, hollow))
            value = f"{ms:.3f}" if ms < 1 else f"{ms:.1f}"
            out.append(
                text(sx(ms) + 11, y + 5, value, "smallb" if own else "tick", fill=fill, halo=True)
            )
    ticks = [(sx(v), f"{v:g}") for v in (0.1, 1, 10, 100)]
    out.append(x_axis(pl, pr, pb, ticks, "Time per molecule (ms, log scale)"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel c: External-11 learning curves (TabPFN-3.5)
# ---------------------------------------------------------------------------
def panel_c(pc: dict) -> str:
    x0, y0 = COL_X[0], ROW_Y[1]
    pt, pb = y0 + 26.0, y0 + 253.0
    pl, pr = x0 + 54.0, x0 + 316.0
    out = [heading(x0, y0, "c", "Baby-Omni alone trails when labels are few")]

    def sy(v: float) -> float:
        return pb - (v + 4.0) / 16.0 * (pb - pt)

    xs = [pl + 20.0 + i * (pr - pl - 34.0) / 4.0 for i in range(5)]
    lo, hi = (xs[pc["budgets"].index(n)] for n in LOW_N)
    out.append(rect(lo - 14, pt, hi - lo + 28, pb - pt, "#F4F6F8"))
    out.append(text((lo + hi) / 2, pb - 10, "low N", "small", "middle"))
    for tk in (-4, 0, 4, 8, 12):
        if tk not in (-4, 0):
            out.append(line(pl, sy(tk), pr, sy(tk), GRID, 0.8))
        out.append(line(pl - 4, sy(tk), pl, sy(tk), INK, 1.0))
        out.append(text(pl - 8, sy(tk) + 5, signed(tk), "tick", "end"))
    out.append(line(pl, sy(0), pr, sy(0), SLATE, 1.1, stroke_dasharray="4 3"))
    out.append(y_axis(x0, pl, pt, pb, "Gain over CheMeleon-2048 (%)"))
    ticks = [(x, "Full" if n == "full" else str(n)) for x, n in zip(xs, pc["budgets"], strict=True)]
    out.append(x_axis(pl, pr, pb, ticks))
    for x, n in zip(xs, pc["counts"], strict=True):
        out.append(text(x, pb + 37, str(n), "small", "middle"))
    title = "Training molecules N (top) and tasks (bottom)"
    out.append(text((pl + pr) / 2, pb + 58, title, "label", "middle"))

    out.append(text(x0 + COL_W, pt + 12, "AULC (\u2193)", "labelb", "end"))
    nudge = {"Hyb-128": -2.0, "4T-190k-RoFE-512": 2.0}  # keeps the end labels apart
    for key, label, color, kind, hollow in C_SERIES:
        ys = [sy(v) for v in pc["gain"][key]]
        pts = list(zip(xs, ys, strict=True))
        out.append(polyline(pts, color, 2.5 if key == "Baby-Omni_512" else 1.9))
        out.extend(marker(kind, x, y, color, hollow) for x, y in pts)
        y = ys[-1] + 5 + nudge.get(key, 0.0)
        own = key == "Baby-Omni_512"
        out.append(text(pr + 8, y, label, "labelb", fill=color))
        out.append(
            text(
                x0 + COL_W,
                y,
                f"{pc['aulc'][key]:.3f}",
                "smallb" if own else "tick",
                "end",
                fill=OMNI_TEAL if own else INK,
            )
        )
    out.append(text(pr + 8, sy(0) + 5, "CheMeleon", "label", fill=MUTED))
    out.append(text(x0 + COL_W, sy(0) + 5, f"{pc['aulc']['CheMeleon-2048']:.3f}", "tick", "end"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel d: the contrast of panel a under other predictors
# ---------------------------------------------------------------------------
def panel_d(common10: list, low_n: list) -> str:
    x0, y0 = COL_X[1], ROW_Y[1]
    pt, pb = y0 + 48.0, y0 + 253.0
    out = [
        heading(x0, y0, "d", "The size of the gain depends on the predictor"),
        gain_frame(x0, y0, pt, pb, "95% CI at low N"),
    ]
    y = pt - 16.0
    for group, members in (
        ("10 external tasks, same splits", common10),
        ("4 tasks, low N (64\u2013256)", low_n),
    ):
        y += 28.0
        out.append(text(x0, y, group, "small", halo=True))
        for label, mean, ci in members:
            y += 19.6
            out.append(text(x0 + 10, y, label, "label"))
            out.append(gain_row(x0, y, mean, ci))
    return "".join(out)


def main() -> None:
    d = load_data()
    body = "\n".join(
        [
            line(14, 324, 986, 324, HAIR, 1.0),
            panel_a(d["a"]),
            panel_b(d["b"]),
            panel_c(d["c"]),
            panel_d(*d["d"]),
        ]
    )
    export("fig5_practical_realization", body, H)


if __name__ == "__main__":
    main()
