#!/usr/bin/env python3
"""Generate Figure 2 for Paper #1 (Chemical Science revision, Issue #17).

Take-home: four teachers distilled offline into one small 2D encoder; matched controls
separate the value of the teachers from the value of distillation.

Panels:
  a: Offline distillation (top) and inference (bottom). Teacher bar lengths are
     proportional to dimensions; the chameleon stands for Baby-Omni. Also exported as
     fig2a_schematic_standalone.{svg,pdf,png}.
  b: Teacher ablations over nested prefix widths (75 core tasks, frozen TabPFN-3.5).
  c: Matched controls grouped by what has to run at inference.
  d: Linear probes, drawn as the shift from an untrained encoder of the same design.
     Hollow markers are single-teacher students in both b and d.
"""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal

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
    SKY,
    SLATE,
    TEAL_FILL,
    arrow,
    character,
    export,
    heading,
    line,
    marker,
    molecule,
    polyline,
    r2,
    rect,
    signed,
    text,
    x_axis,
    y_axis,
)

H = 644.0
PANEL_A_H = 290.0
PANEL_Y = 330.0  # heading baseline of panels c and d

C_GROUPS = (
    ("4 teachers, distilled", (("Baby-Omni_512", "Baby-Omni (512d)"),)),
    (
        "4 teachers, run online",
        (
            ("4T-concat-4872", "4T-concat (4,872d)"),
            ("4T-190k-RoFE-512", "4T-RoFE (512d)"),
            ("4T-MLP-AE-512", "4T-MLP-AE (512d)"),
        ),
    ),
    (
        "1 pretrained model",
        (("Monroe-720", "Monroe (720d, 3D)"), ("CheMeleon-2048", "CheMeleon (2,048d)")),
    ),
)
C_STYLE = {
    "Baby-Omni_512": (OMNI_TEAL, "s"),
    "Monroe-720": (AMBER, "o"),
    "CheMeleon-2048": (SLATE, "o"),
}
D_ROWS = (  # JSON key, label, colour, marker, hollow
    ("Omni v3-JKPNA [:512]", "Baby-Omni", OMNI_TEAL, "s", False),
    ("1T-Monroe JK-PNA", "1T-Monroe", AMBER, "o", True),
    ("3D Monroe (720d, 3D ref)", "Monroe (3D)", AMBER, "o", False),
    ("CheMeleon (2048d)", "CheMeleon", SLATE, "o", False),
    ("RDKit2D (217d)", "RDKit2D", CHARCOAL, "D", False),
)
D_UNTRAINED = "Random JK-PNA (untrained)"


# ---------------------------------------------------------------------------
# Load verified primary JSON data
# ---------------------------------------------------------------------------
def load_data() -> dict:
    s1 = json.loads((RUNS / "eval_chemeleon_parity/step1_statistical_summary.json").read_text())
    s2 = json.loads((RUNS / "eval_chemeleon_parity/full_2x2_statistical_summary.json").read_text())
    mt = json.loads((RUNS / "exp_p1_chemsci/matched_teachers/results.json").read_text())
    dsm = json.loads((RUNS / "exp_p1_chemsci/audit/dataset_split_manifest.json").read_text())
    pa = json.loads((RUNS / "exp_step4_physics_audit/results.json").read_text())

    dims = [64, 128, 256, 512]
    tmed = s2["tab_rel_med"]["ALL (75)"]
    panel_b = {
        "dims": dims,
        "omni": [float(tmed[f"distill-omni-v3-jkpna512[:{d}]"]) for d in dims],
        "monroe": [float(tmed[f"distill-1t-monroe-jkpna512[:{d}]"]) for d in dims],
        "chem": [float(tmed[f"distill-1t-chemeleon-jkpna512[:{d}]"]) for d in dims],
        "nodistill": [
            float(np.median([t["tabpfn"][f"baby-{d}"]["rel_pct"] for t in s1["per_task"]]))
            for d in dims
        ],
    }

    # Panel c: matched 4T controls on ExpansionRx-9 and External-11
    erx_arms = mt["suites"]["expansionrx"]["arms_all_row"]
    ext_arms = mt["suites"]["external11"]["arms_all_row"]
    hib_map = {t["name"]: t["higher_is_better"] for t in dsm["external11"]}
    chem_ext = ext_arms["CheMeleon-2048"]["per_task_mean"]

    def ext_rel(arm: str) -> float:
        vals = []
        for tname, v in ext_arms[arm]["per_task_mean"].items():
            b = chem_ext[tname]
            vals.append(100.0 * ((v - b) / abs(b) if hib_map[tname] else (b - v) / abs(b)))
        return float(np.mean(vals))

    panel_c = [
        {
            "key": key,
            "label": label,
            "erx_mean": float(erx_arms[key]["suite_mean_across_seeds"]),
            "erx_sd": float(erx_arms[key]["suite_sd_across_seeds"]),
            "ext_rel": ext_rel(key),
        }
        for _, rows in C_GROUPS
        for key, label in rows
    ]

    # Panel d: physical linear probes
    pm6 = pa["pm6_64"]
    sh8 = pa["blind_3d_shape"]["mean_8conf"]
    sym = pa["symmetry_probe_bradley"]["r2"]
    panel_d = []
    for key, label, color, kind, hollow in D_ROWS:
        panel_d.append(
            {
                "label": label,
                "color": color,
                "marker": kind,
                "hollow": hollow,
                "pm6": float(pm6[key]["mean_r2"]),
                "shape8": float(sh8[key]["mean_r2"]),
                "sym": float(sym[key]) if key in sym else None,
            }
        )
    untrained = {
        "pm6": float(pm6[D_UNTRAINED]["mean_r2"]),
        "shape8": float(sh8[D_UNTRAINED]["mean_r2"]),
        "sym": float(sym[D_UNTRAINED]),
    }

    return {"b": panel_b, "c": panel_c, "d": panel_d, "untrained": untrained}


# ---------------------------------------------------------------------------
# Panel a: offline distillation (top) and inference (bottom)
# ---------------------------------------------------------------------------
def panel_a() -> str:
    out = [heading(14, 24, "a", "Four teachers, one small 2D encoder")]
    out.append(rect(14, 158, 472, 124, TEAL_FILL, rx="5"))
    teachers = (
        ("CheMeleon", "2D graph", 2048, SLATE),
        ("MiniMol", "quantum, assays", 512, SKY),
        ("Monroe", "3D conformers", 720, AMBER),
        ("Mordred", "2D descriptors", 1592, PURPLE),
    )
    bus, hub = 126.0, 246.0
    for i, (name, role, dim, color) in enumerate(teachers):
        x = 14.0 + i * 121.0
        out.append(text(x, 56, name, "labelb"))
        out.append(text(x, 74, role, "small"))
        out.append(rect(x, 83, dim * 0.027, 9, color))
        out.append(text(x + dim * 0.027 + 5, 92.5, f"{dim:,}d", "small"))
        out.append(line(x + 28, 101, x + 28, bus, MUTED, 1.2, stroke_dasharray="4 3"))
    out.append(line(42, bus, 14 + 3 * 121 + 28, bus, MUTED, 1.2, stroke_dasharray="4 3"))
    out.append(arrow(hub, bus, hub, 176, MUTED, 1.3, 7.0, stroke_dasharray="4 3"))
    out.append(text(hub + 12, 147, "distilled once, offline", "small"))

    out.append(text(26, 178, "At inference", "smallb", fill=OMNI_TEAL))
    mid = 217.0
    out.append(molecule("CCN(CC)CC(=O)Nc1c(C)cccc1C", 84, mid + 3, 11.5))
    out.append(arrow(150, mid, 178, mid, INK, 1.5, 7.0))
    out.append(character("colorways/baby-pose07-mint", hub, 239, 58))  # same baby as in the TOC
    out.append(text(hub, 256, "Baby-Omni", "labelb", "middle", fill=OMNI_TEAL))
    out.append(arrow(314, mid, 342, mid, INK, 1.5, 7.0))
    for i, dim in enumerate((64, 128, 256, 512)):
        y = mid - 37 + i * 19.5
        out.append(rect(350, y, dim * 0.17, 14, OMNI_TEAL))
        out.append(text(350 + dim * 0.17 + 6, y + 12.3, f"{dim}d", "small"))
    out.append(text(84, 274, "2D graph only", "small", "middle"))
    out.append(text(hub, 274, "1.92M, no conformers", "small", "middle"))
    out.append(text(406, 274, "nested prefixes", "small", "middle"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel b: teacher ablations over prefix widths (75 core tasks, TabPFN-3.5)
# ---------------------------------------------------------------------------
def panel_b(bd: dict) -> str:
    x0, y0 = 516.0, 24.0
    out = [heading(x0, y0, "b", "Four teachers beat one at every width")]
    pl, pr = x0 + 60.0, x0 + 356.0
    pt, pb = y0 + 22.0, y0 + 218.0
    y_min, y_max = -3.4, 3.6

    def sy(v: float) -> float:
        return pb - (v - y_min) / (y_max - y_min) * (pb - pt)

    xs = [pl + 24.0 + i * (pr - pl - 40.0) / 3.0 for i in range(4)]
    for tk in (-3, -2, -1, 0, 1, 2, 3):
        yt = sy(tk)
        if tk:
            out.append(line(pl, yt, pr, yt, GRID, 0.8))
        out.append(line(pl - 4, yt, pl, yt, INK, 1.0))
        out.append(text(pl - 8, yt + 5, signed(tk), "tick", "end"))
    out.append(line(pl, sy(0), pr, sy(0), SLATE, 1.2, stroke_dasharray="4 3"))
    out.append(y_axis(x0, pl, pt, pb, "Median gain (%)"))
    ticks = [(x, str(d)) for x, d in zip(xs, bd["dims"], strict=True)]
    out.append(x_axis(pl, pr, pb, ticks, "Prefix width d"))

    series = (
        ("nodistill", "No teacher", CHARCOAL, "o", False, -5.0),
        ("chem", "1T-CheMeleon", SLATE, "o", True, 13.0),
        ("monroe", "1T-Monroe", AMBER, "o", True, 5.0),
        ("omni", "Baby-Omni", OMNI_TEAL, "s", False, 5.0),
    )
    for key, label, color, kind, hollow, dy in series:
        pts = [(x, sy(v)) for x, v in zip(xs, bd[key], strict=True)]
        out.append(polyline(pts, color, 2.4 if key == "omni" else 1.8))
        out.extend(marker(kind, x, y, color, hollow) for x, y in pts)
        out.append(text(pr + 2, pts[-1][1] + dy, label, "labelb", fill=color))
    omni_y = sy(bd["omni"][-1])
    out.append(text(pr + 2, omni_y - 13, "four teachers", "small"))
    out.append(text(pl + 10, sy(0) - 7, "CheMeleon-2048", "small"))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel c: matched controls on ExpansionRx-9 and External-11
# ---------------------------------------------------------------------------
def round_half_up(v: float) -> str:
    """Match the manuscript rounding (0.65145 -> 0.6515)."""
    return str(Decimal(str(v)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def panel_c(rows: list[dict]) -> str:
    x0, y0 = 14.0, PANEL_Y
    out = [heading(x0, y0, "c", "Distilled versus online use of the four teachers")]
    by_key = {r["key"]: r for r in rows}
    pt, pb = y0 + 54.0, y0 + 262.0
    e_l, e_r, e_num = x0 + 152.0, x0 + 262.0, x0 + 314.0
    g_l, g_r, g_num = x0 + 336.0, x0 + 420.0, x0 + 472.0

    def sx_e(v: float) -> float:
        return e_l + (v - 0.632) / (0.722 - 0.632) * (e_r - e_l)

    def sx_g(v: float) -> float:
        return g_l + (v + 1.0) / 11.0 * (g_r - g_l)

    for left, right, name, unit in (
        (e_l, e_num, "ExpansionRx-9", "MA-RAE (\u2193)"),
        (g_l, g_num, "External-11", "gain, % (\u2191)"),
    ):
        out.append(text(left, y0 + 27, name, "labelb"))
        out.append(text(left, y0 + 44, unit, "small"))
        out.append(line(left, pt, right, pt, HAIR, 1.0))
    ref = by_key["CheMeleon-2048"]
    for x in (sx_e(ref["erx_mean"]), sx_g(0.0)):
        out.append(line(x, pt, x, pb, SLATE, 1.1, stroke_dasharray="4 3"))

    y = pt + 5.0
    for group, members in C_GROUPS:
        y += 14.0
        out.append(text(x0, y, group, "small", halo=True))
        for key, label in members:
            y += 20.0
            r = by_key[key]
            color, kind = C_STYLE.get(key, (CHARCOAL, "D"))
            bold = key == "Baby-Omni_512"
            num = "smallb" if bold else "tick"
            fill = OMNI_TEAL if bold else INK
            out.append(text(x0 + 10, y, label, "labelb" if bold else "label", fill=fill))
            yc = y - 5.0
            if r["erx_sd"] > 0:
                lo, hi = sx_e(r["erx_mean"] - r["erx_sd"]), sx_e(r["erx_mean"] + r["erx_sd"])
                out.append(line(lo, yc, hi, yc, color, 1.8))
            out.append(marker(kind, sx_e(r["erx_mean"]), yc, color))
            out.append(text(e_num, y, round_half_up(r["erx_mean"]), num, "end", fill=fill))
            out.append(marker(kind, sx_g(r["ext_rel"]), yc, color))
            out.append(text(g_num, y, signed(r["ext_rel"], 1), num, "end", fill=fill))
        y += 16.0  # wider than the row pitch, so each heading sits with its own rows
    out.append(x_axis(e_l, e_r, pb, [(sx_e(v), f"{v:.2f}") for v in (0.64, 0.68, 0.72)]))
    out.append(x_axis(g_l, g_r, pb, [(sx_g(v), signed(v)) for v in (0, 5, 10)]))
    return "".join(out)


# ---------------------------------------------------------------------------
# Panel d: linear probes relative to an untrained encoder
# ---------------------------------------------------------------------------
def panel_d(rows: list[dict], untrained: dict) -> str:
    x0, y0 = 516.0, PANEL_Y
    out = [heading(x0, y0, "d", "Quantum and 3D signal in a 2D embedding")]
    pt, pb = y0 + 54.0, y0 + 262.0
    probes = (
        ("pm6", "Quantum", "PM6, 64 targets", (0.76, 0.96), (0.8, 0.9)),
        ("shape8", "3D shape", "8 conformers", (0.56, 0.80), (0.6, 0.7)),
        ("sym", "2D symmetry", "graph only", (0.45, 0.95), (0.5, 0.7, 0.9)),
    )
    col_w, gap = 108.0, 20.0
    ys = [pt + 26.0 + i * 34.0 for i in range(len(rows))]
    y_ref = pt + 197.0
    for y, r in zip(ys, rows, strict=True):
        cls = "labelb" if r["label"] == "Baby-Omni" else "label"
        out.append(text(x0, y + 5, r["label"], cls, fill=OMNI_TEAL if cls == "labelb" else INK))
    out.append(text(x0, y_ref + 5, "Untrained", "small"))
    for k, (key, name, sub, (lo, hi), ticks) in enumerate(probes):
        left = x0 + 98.0 + k * (col_w + gap)

        def sx(v: float, left: float = left, lo: float = lo, hi: float = hi) -> float:
            return left + (v - lo) / (hi - lo) * col_w

        base = sx(untrained[key])
        out.append(text(left, y0 + 27, name, "labelb"))
        out.append(text(left, y0 + 44, sub, "small"))
        out.append(line(left, pt, left + col_w, pt, HAIR, 1.0))
        out.append(line(base, pt, base, pb, SLATE, 1.1, stroke_dasharray="4 3"))
        out.append(text(base + 8, y_ref + 5, f"{untrained[key]:.2f}", "small"))
        for y, r in zip(ys, rows, strict=True):
            if r[key] is None:
                out.append(text(base + 8, y + 5, "n/a", "small"))
                continue
            x = sx(r[key])
            out.append(line(base, y, x, y, r["color"], 2.4))
            out.append(marker(r["marker"], x, y, r["color"], r["hollow"]))
            cls = "smallb" if r["label"] == "Baby-Omni" else "tick"
            fill = OMNI_TEAL if cls == "smallb" else INK
            clear = 20.0  # keep the number off the dashed reference line
            xt = max(x, base + clear) if x >= base else min(x, base - clear)
            out.append(text(xt, y - 9, f"{r[key]:.2f}", cls, "middle", fill=fill))
        out.append(x_axis(left, left + col_w, pb, [(sx(v), f"{v:.1f}") for v in ticks]))
    out.append(text(x0 + 98 + 182, pb + 39, f"Linear probe {r2(' (\u2191)')}", "label", "middle"))
    return "".join(out)


def main() -> None:
    data = load_data()
    body = "\n".join(
        [
            line(14, 300, 986, 300, HAIR, 1.0),
            panel_a(),
            panel_b(data["b"]),
            panel_c(data["c"]),
            panel_d(data["d"], data["untrained"]),
        ]
    )
    export("fig2_teacher_transfer", body, H)
    export("fig2a_schematic_standalone", panel_a(), PANEL_A_H, width=500.0, export_tif=False)


if __name__ == "__main__":
    main()
