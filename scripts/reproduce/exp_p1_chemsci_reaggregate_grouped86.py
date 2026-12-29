#!/usr/bin/env python3
"""Paper #1 (Chemical Science) — P0 Follow-Up CPU-Only Gate (Issue #12, 2026-12-29 Addendum):
Unified B=5,000 Reaggregation on Corrected Grouped-86 Splits (Core-75 + Grouped External-11).

CPU-only, cached-predictions script (ZERO new training, ZERO new TFM inference).
Preserves legacy `runs/exp_p1_chemsci/audit/unified_86tasks_boot5000.json` untouched and writes
new canonical artifacts:
  - `runs/exp_p1_chemsci/audit/unified_86tasks_grouped_boot5000.json`
  - `runs/exp_p1_chemsci/audit/grouped86_reaggregation_report.md`

Key properties:
  1. Reuses exact Core-75 arrays/predictions/scaffolds from `exp_p1_chemsci_audit.py` and verifies
     bit-for-bit parity with legacy `unified_86tasks_boot5000.json` on all 75 Core tasks and on the
     10 unchanged External-11 tasks (7 ASAP + TDC_HIA_Hou, TDC_Skin_Reaction, TDC_ClinTox).
  2. Replaces ONLY the scaffold-leaking legacy `TDC_Carcinogens_Lagunin` split (1 split scaffold,
     n_test=68, 12 positives) with the audited whole-group Murcko split (`murcko_split_80_20_grouped`:
     0 split scaffolds, n_test=57, 1 test positive) using cached `external11_grouped_preds.json`.
  3. Directly reuses `paired_bootstrap_exact`, `compute_metric_safe`, `holm_bonferroni`, and `bh_fdr`
     from `exp_p1_chemsci_audit.py` (exact IEEE-754 bit-for-bit parity, zero-fill strictly forbidden,
     Phipson-Smyth nonzero floor `2/(B_valid+1)`), parallelized across CPU cores via
     `ProcessPoolExecutor`.
  4. Explicitly logs `TDC_Carcinogens_Lagunin` (1 test positive) dropped draws, per-draw valid
     task-count denominators inside suite bootstraps, and pre-specified sensitivities:
       (a) `all85_excl_carcinogens` (& `external10_excl_carcinogens`)
       (b) `asap7_only` and `tdc4_grouped_only` (& `tdc3_excl_carcinogens`)
       (c) `all_valid_tasks_draws_only` (restricting suite draws to replicates where 100% of tasks
           yield finite metrics, logging surviving draw counts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_p1_chemsci_audit import (  # noqa: E402
    DEFAULT_BOOT_B,
    OUT_DIR,
    REPO_ROOT,
    assert_all_finite_json,
    bh_fdr,
    canonical_smiles_safe,
    compute_metric_safe,
    deterministic_seed_sha256,
    holm_bonferroni,
    legacy_murcko_split_80_20,
    murcko_scaffold_safe,
    murcko_split_80_20_grouped,
    paired_bootstrap_exact,
    sha256_file,
    sha256_str_list,
)

COMP_KEYS = ("omni512_vs_chem", "auto_vs_chem", "hyb128_vs_chemhyb")
PRIMARY_SUITES = ("polaris28", "moleculeace", "openadmet", "core75", "external11", "all86")
SENSITIVITY_SUITES = (
    "all85_excl_carcinogens",
    "external10_excl_carcinogens",
    "asap7_only",
    "tdc4_grouped_only",
    "tdc3_excl_carcinogens",
)
CARCINOGENS_ID = "TDC_Carcinogens_Lagunin"


# ---------------------------------------------------------------------------
# 1. Detailed Joint Suite Cluster Bootstrap (Bit-for-Bit Parity with P0)
# ---------------------------------------------------------------------------


def _summarize_suite_draws(
    macro_draws: list[float],
    *,
    n_tasks: int,
    n_pools: int,
    min_pool_clusters: int,
    macro_mean_pt: float,
    macro_med_pt: float,
    iqr_pt: list[float] | None,
    n_boot: int,
    n_dropped_boot: int,
    n_draws_with_partial_tasks: int,
    n_task_draws_dropped_total: int,
    ni_margins_pct: tuple[float, ...],
) -> dict[str, Any]:
    n_valid = len(macro_draws)
    if n_valid == 0:
        return {
            "n_tasks": int(n_tasks),
            "n_compound_pools": int(n_pools),
            "min_pool_clusters": int(min_pool_clusters),
            "small_cluster_warning": bool(min_pool_clusters < 20),
            "macro_mean_rel_pct": None if not math.isfinite(macro_mean_pt) else round(macro_mean_pt, 4),
            "macro_median_rel_pct": None if not math.isfinite(macro_med_pt) else round(macro_med_pt, 4),
            "macro_iqr_rel_pct": iqr_pt,
            "macro_mean_rel_pct_ci95": None,
            "macro_mean_rel_pct_lb90": None,
            "n_boot_requested": int(n_boot),
            "n_valid_boot": 0,
            "n_dropped_boot": int(n_dropped_boot),
            "n_draws_with_partial_tasks": int(n_draws_with_partial_tasks),
            "n_task_draws_dropped_total": int(n_task_draws_dropped_total),
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1), 6),
            "ni_results": {},
        }

    arr = np.asarray(macro_draws, dtype=np.float64)
    lo95, hi95 = [float(x) for x in np.percentile(arr, [2.5, 97.5])]
    lo90 = float(np.percentile(arr, 5.0))
    k_pos = int(np.sum(arr > 0.0))
    k_neg = int(np.sum(arr < 0.0))
    k_zero = int(np.sum(arr == 0.0))
    p_pos = (k_neg + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_neg = (k_pos + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    p_floor = float(2.0 / (n_valid + 1.0))

    ni_results: dict[str, dict[str, bool]] = {}
    for m_pct in ni_margins_pct:
        ni_results[f"ni_{m_pct:g}pct"] = {
            "pass_two_sided_95lb_alpha025": bool(lo95 > -m_pct),
            "pass_one_sided_90lb_alpha05": bool(lo90 > -m_pct),
        }

    return {
        "n_tasks": int(n_tasks),
        "n_compound_pools": int(n_pools),
        "min_pool_clusters": int(min_pool_clusters),
        "small_cluster_warning": bool(min_pool_clusters < 20),
        "macro_mean_rel_pct": round(macro_mean_pt, 4),
        "macro_median_rel_pct": round(macro_med_pt, 4),
        "macro_iqr_rel_pct": iqr_pt,
        "macro_mean_rel_pct_ci95": [round(lo95, 4), round(hi95, 4)],
        "macro_mean_rel_pct_lb90": round(lo90, 4),
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped_boot),
        "n_draws_with_partial_tasks": int(n_draws_with_partial_tasks),
        "n_task_draws_dropped_total": int(n_task_draws_dropped_total),
        "valid_frac": round(n_valid / float(n_boot), 6),
        "p_two_sided": round(p_two, 6),
        "p_floor": round(p_floor, 6),
        "ni_results": ni_results,
    }


def paired_suite_cluster_bootstrap_detailed(
    tasks_data: list[dict[str, Any]],
    *,
    n_boot: int = DEFAULT_BOOT_B,
    seed: int = 42,
    ni_margins_pct: tuple[float, ...] = (1.0, 2.0, 5.0),
) -> dict[str, Any]:
    """Joint suite-level Murcko-scaffold cluster bootstrap with exact bit-for-bit parity to
    `exp_p1_chemsci_audit.paired_suite_cluster_bootstrap` (same RNG stream, pool construction,
    and `compute_metric_safe`), PLUS:
      - Exact per-draw valid task-count denominator diagnostics (min/median/mean/max/histogram)
      - Per-task dropped-draw counts inside the suite bootstrap
      - `all_valid_tasks_draws_only` sensitivity (restricting draws to replicates where 100%
        of tasks in the suite yield finite metrics, logging surviving draw counts).

    Zero-fill is strictly forbidden in both primary and all-valid-tasks sensitivity.
    """
    n_tasks = len(tasks_data)
    if n_tasks == 0:
        raise ValueError("tasks_data must be non-empty")

    task_pre: list[dict[str, Any]] = []
    point_rel_pcts: list[float] = []
    cluster_to_tasks: dict[str, list[int]] = defaultdict(list)

    for ti, td in enumerate(tasks_data):
        yt = np.asarray(td["y_true"], dtype=np.float64).ravel()
        pa = np.asarray(td["pred_a"], dtype=np.float64).ravel()
        pb = np.asarray(td["pred_b"], dtype=np.float64).ravel()
        groups = [str(g) for g in td["groups"]]
        if not (len(yt) == len(pa) == len(pb) == len(groups)):
            raise ValueError(f"Length mismatch in task {td.get('name', ti)}")
        metric = str(td["metric"])
        hib = bool(td["higher_is_better"])
        sign = 1.0 if hib else -1.0

        sa = compute_metric_safe(yt, pa, metric)
        sb = compute_metric_safe(yt, pb, metric)
        if math.isfinite(sa) and math.isfinite(sb):
            da = sign * (sa - sb)
            point_rel_pcts.append((da / max(abs(sb), 1e-12)) * 100.0)
        else:
            point_rel_pcts.append(float("nan"))

        gmap: dict[str, list[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            gmap[g].append(idx)
        g_idx = {g: np.array(idxs, dtype=np.int64) for g, idxs in gmap.items()}
        for g in g_idx:
            cluster_to_tasks[g].append(ti)

        task_pre.append(
            {
                "name": str(td.get("name", f"task_{ti}")),
                "y_true": yt,
                "pred_a": pa,
                "pred_b": pb,
                "metric": metric,
                "sign": sign,
                "g_idx": g_idx,
            }
        )

    # Connected components of tasks sharing >= 1 Murcko scaffold cluster (exact DSU order)
    parent = list(range(n_tasks))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for tlist in cluster_to_tasks.values():
        first = tlist[0]
        for other in tlist[1:]:
            _union(first, other)

    pools_by_root: dict[int, list[int]] = defaultdict(list)
    for ti in range(n_tasks):
        pools_by_root[_find(ti)].append(ti)

    pools: list[dict[str, Any]] = []
    for root in sorted(pools_by_root.keys()):
        t_indices = pools_by_root[root]
        pool_clusters = sorted({g for ti in t_indices for g in task_pre[ti]["g_idx"].keys()})
        c2id = {g: ci for ci, g in enumerate(pool_clusters)}
        task_cluster_arrays: dict[int, dict[int, np.ndarray]] = {}
        for ti in t_indices:
            task_cluster_arrays[ti] = {c2id[g]: arr for g, arr in task_pre[ti]["g_idx"].items()}
        pools.append(
            {
                "task_indices": t_indices,
                "n_clusters": len(pool_clusters),
                "task_cluster_arrays": task_cluster_arrays,
            }
        )

    min_pool_clusters = min(p["n_clusters"] for p in pools)
    min_req_tasks = max(1, int(math.ceil(0.8 * n_tasks)))
    rng = np.random.default_rng(seed)

    boot_macro_primary: list[float] = []
    boot_macro_all_valid: list[float] = []
    n_dropped_primary = 0
    n_draws_with_partial_tasks = 0
    n_task_draws_dropped_total = 0
    per_task_dropped: dict[str, int] = defaultdict(int)
    valid_task_count_hist: Counter[int] = Counter()

    for _ in range(n_boot):
        draw_rels: list[float] = []
        any_dropped_this_draw = False
        for pool in pools:
            nc = pool["n_clusters"]
            drawn = rng.integers(0, nc, size=nc)
            for ti in pool["task_indices"]:
                tp = task_pre[ti]
                cmap = pool["task_cluster_arrays"][ti]
                parts = [cmap[int(c)] for c in drawn if int(c) in cmap]
                if not parts:
                    any_dropped_this_draw = True
                    n_task_draws_dropped_total += 1
                    per_task_dropped[tp["name"]] += 1
                    continue
                idx = np.concatenate(parts)
                ma = compute_metric_safe(tp["y_true"][idx], tp["pred_a"][idx], tp["metric"])
                mb = compute_metric_safe(tp["y_true"][idx], tp["pred_b"][idx], tp["metric"])
                if not (math.isfinite(ma) and math.isfinite(mb)):
                    any_dropped_this_draw = True
                    n_task_draws_dropped_total += 1
                    per_task_dropped[tp["name"]] += 1
                    continue
                da = tp["sign"] * (ma - mb)
                draw_rels.append((da / max(abs(mb), 1e-12)) * 100.0)

        n_ok = len(draw_rels)
        valid_task_count_hist[n_ok] += 1
        if n_ok < min_req_tasks:
            n_dropped_primary += 1
            continue
        if any_dropped_this_draw:
            n_draws_with_partial_tasks += 1
        draw_mean = float(np.mean(draw_rels))
        boot_macro_primary.append(draw_mean)
        if n_ok == n_tasks:
            boot_macro_all_valid.append(draw_mean)

    valid_point = [x for x in point_rel_pcts if math.isfinite(x)]
    macro_mean_pt = float(np.mean(valid_point)) if valid_point else float("nan")
    macro_med_pt = float(np.median(valid_point)) if valid_point else float("nan")
    iqr_pt = [round(float(x), 4) for x in np.percentile(valid_point, [25, 75])] if valid_point else None

    primary = _summarize_suite_draws(
        boot_macro_primary,
        n_tasks=n_tasks,
        n_pools=len(pools),
        min_pool_clusters=min_pool_clusters,
        macro_mean_pt=macro_mean_pt,
        macro_med_pt=macro_med_pt,
        iqr_pt=iqr_pt,
        n_boot=n_boot,
        n_dropped_boot=n_dropped_primary,
        n_draws_with_partial_tasks=n_draws_with_partial_tasks,
        n_task_draws_dropped_total=n_task_draws_dropped_total,
        ni_margins_pct=ni_margins_pct,
    )

    all_counts = [k for k, c in valid_task_count_hist.items() for _ in range(c)]
    primary["per_draw_valid_task_denominators"] = {
        "min": int(min(all_counts)),
        "median": round(float(np.median(all_counts)), 2),
        "mean": round(float(np.mean(all_counts)), 4),
        "max": int(max(all_counts)),
        "histogram": {str(k): int(valid_task_count_hist[k]) for k in sorted(valid_task_count_hist)},
    }
    primary["per_task_dropped_draws_nonzero"] = {
        k: int(v) for k, v in sorted(per_task_dropped.items(), key=lambda kv: (-kv[1], kv[0])) if v > 0
    }

    n_surv_all = len(boot_macro_all_valid)
    all_valid_only = _summarize_suite_draws(
        boot_macro_all_valid,
        n_tasks=n_tasks,
        n_pools=len(pools),
        min_pool_clusters=min_pool_clusters,
        macro_mean_pt=macro_mean_pt,
        macro_med_pt=macro_med_pt,
        iqr_pt=iqr_pt,
        n_boot=n_boot,
        n_dropped_boot=n_boot - n_surv_all,
        n_draws_with_partial_tasks=0,
        n_task_draws_dropped_total=n_task_draws_dropped_total,
        ni_margins_pct=ni_margins_pct,
    )
    all_valid_only["n_surviving_all_valid_draws"] = int(n_surv_all)
    all_valid_only["surviving_all_valid_frac"] = round(n_surv_all / float(n_boot), 6)

    return {
        "primary": primary,
        "all_valid_tasks_draws_only": all_valid_only,
    }


def sha256_float_array(arr: np.ndarray) -> str:
    """Deterministic SHA-256 of a 1D float64 array (canonicalized to little-endian float64)."""
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f8").ravel())
    return hashlib.sha256(a.tobytes()).hexdigest()


def _worker_task_boot(args: tuple[Any, ...]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    """Top-level picklable worker calling exact `p0.paired_bootstrap_exact`."""
    task_id, ck, y_te, pa, pb, metric, hib, scaffs, n_boot, seed_mol, seed_clu = args
    r_mol = paired_bootstrap_exact(
        y_te, pa, pb, metric, hib, groups=None, n_boot=n_boot, seed=seed_mol
    )
    r_clu = paired_bootstrap_exact(
        y_te, pa, pb, metric, hib, groups=scaffs, n_boot=n_boot, seed=seed_clu
    )
    return task_id, ck, r_mol, r_clu


def _worker_suite_boot(args: tuple[Any, ...]) -> tuple[str, str, dict[str, Any]]:
    """Top-level picklable worker for joint suite-level cluster bootstrap."""
    sk, ck, tasks_data, n_boot, seed = args
    res = paired_suite_cluster_bootstrap_detailed(tasks_data, n_boot=n_boot, seed=seed)
    return sk, ck, res


# ---------------------------------------------------------------------------
# 2. Core Reaggregation Engine (Unit-Testable on Synthetic & Live WSL2 Data)
# ---------------------------------------------------------------------------


def reaggregate_grouped86_from_records(
    task_records: list[dict[str, Any]],
    *,
    legacy_unified: dict[str, Any] | None = None,
    n_boot: int = DEFAULT_BOOT_B,
    max_workers: int = 1,
    verify_legacy_parity: bool = True,
) -> dict[str, Any]:
    """Run full grouped-86 B=5,000 reaggregation + Holm + BH-FDR + sensitivities from task records.

    Verifies bit-for-bit equality against legacy `unified_86tasks_boot5000.json` on all Core-75
    tasks, Core-75 suites (`polaris28`, `moleculeace`, `openadmet`, `core75`), and all 10 unchanged
    External-11 tasks.
    """
    t0 = time.perf_counter()

    prepared: list[dict[str, Any]] = []
    split_provenance: list[dict[str, Any]] = []
    for rec in task_records:
        tid = str(rec["id"])
        y_te = np.asarray(rec["y_test"], dtype=np.float64).ravel()
        sm_te = [str(s) for s in rec["smiles_test"]]
        if len(y_te) != len(sm_te):
            raise ValueError(f"{tid}: len(y_test)={len(y_te)} != len(smiles_test)={len(sm_te)}")
        if not np.isfinite(y_te).all():
            raise ValueError(f"{tid}: non-finite y_test values detected")
        scaffs = [murcko_scaffold_safe(s) for s in sm_te]

        preds_clean: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        preds_hashes: dict[str, dict[str, str]] = {}
        for ck in COMP_KEYS:
            pa_raw, pb_raw = rec["preds"][ck]
            pa = np.asarray(pa_raw, dtype=np.float64).ravel()
            pb = np.asarray(pb_raw, dtype=np.float64).ravel()
            if len(pa) != len(y_te) or len(pb) != len(y_te):
                raise ValueError(f"{tid}/{ck}: pred length mismatch ({len(pa)}, {len(pb)} vs {len(y_te)})")
            if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
                raise ValueError(f"{tid}/{ck}: non-finite prediction values detected")
            preds_clean[ck] = (pa, pb)
            preds_hashes[ck] = {"pred_a_sha256": sha256_float_array(pa), "pred_b_sha256": sha256_float_array(pb)}

        prov: dict[str, Any] = {
            "id": tid,
            "panel": str(rec["panel"]),
            "suite": str(rec["suite"]),
            "raw_suite": str(rec["raw_suite"]),
            "name": str(rec["name"]),
            "metric": str(rec["metric"]),
            "higher_is_better": bool(rec["higher_is_better"]),
            "split_policy": str(rec.get("split_policy", "unknown")),
            "n_train": int(rec["n_train"]),
            "n_test": int(len(y_te)),
            "n_test_scaffolds": int(len(set(scaffs))),
            "auto_dim": int(rec["auto_dim"]),
            "test_smiles_sha256": sha256_str_list(sm_te),
            "test_scaffolds_sha256": sha256_str_list(scaffs),
            "y_test_sha256": sha256_float_array(y_te),
            "preds_sha256": preds_hashes,
        }
        if "test_class_counts" in rec:
            prov["test_class_counts"] = rec["test_class_counts"]
        if "train_class_counts" in rec:
            prov["train_class_counts"] = rec["train_class_counts"]
        split_provenance.append(prov)
        prepared.append({**rec, "y_test": y_te, "smiles_test": sm_te, "scaffs": scaffs, "preds": preds_clean})

    # Per-task molecule + cluster B=5,000 paired bootstrap (exact p0.paired_bootstrap_exact)
    task_jobs: list[tuple[Any, ...]] = []
    for p in prepared:
        tid = str(p["id"])
        for ck in COMP_KEYS:
            pa, pb = p["preds"][ck]
            task_jobs.append(
                (
                    tid,
                    ck,
                    p["y_test"],
                    pa,
                    pb,
                    str(p["metric"]),
                    bool(p["higher_is_better"]),
                    p["scaffs"],
                    int(n_boot),
                    deterministic_seed_sha256(f"p0_86_mol:{ck}:{tid}"),
                    deterministic_seed_sha256(f"p0_86_clu:{ck}:{tid}"),
                )
            )

    per_task_boot: dict[tuple[str, str], dict[str, Any]] = {}
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for tid, ck, r_mol, r_clu in ex.map(_worker_task_boot, task_jobs):
                per_task_boot[(tid, ck)] = {"molecule": r_mol, "cluster": r_clu}
    else:
        for job in task_jobs:
            tid, ck, r_mol, r_clu = _worker_task_boot(job)
            per_task_boot[(tid, ck)] = {"molecule": r_mol, "cluster": r_clu}

    rows_out: list[dict[str, Any]] = []
    for p, prov in zip(prepared, split_provenance, strict=True):
        tid = str(p["id"])
        row: dict[str, Any] = {
            "id": tid,
            "panel": str(p["panel"]),
            "suite": str(p["suite"]),
            "raw_suite": str(p["raw_suite"]),
            "name": str(p["name"]),
            "metric": str(p["metric"]),
            "higher_is_better": bool(p["higher_is_better"]),
            "split_policy": str(prov["split_policy"]),
            "n_train": int(p["n_train"]),
            "n_test": int(len(p["y_test"])),
            "n_test_scaffolds": int(len(set(p["scaffs"]))),
            "auto_dim": int(p["auto_dim"]),
        }
        if "test_class_counts" in prov:
            row["test_class_counts"] = prov["test_class_counts"]
        for ck in COMP_KEYS:
            row[ck] = per_task_boot[(tid, ck)]
        rows_out.append(row)

    # Apply BH-FDR (q=0.05) across all tasks
    for ck in COMP_KEYS:
        for unit in ("molecule", "cluster"):
            pvals = [float(r[ck][unit]["p_two_sided"]) for r in rows_out]
            fdr = bh_fdr(pvals, q=0.05)
            for i_r, r in enumerate(rows_out):
                r[ck][unit]["bh_fdr_q"] = fdr["q_values"][i_r]
                r[ck][unit]["bh_fdr_sig_q05"] = fdr["rejected"][i_r]

    def _panel_filter(rows: list[dict[str, Any]], pname: str) -> list[dict[str, Any]]:
        if pname == "all86":
            return rows
        if pname == "all85_excl_carcinogens":
            return [r for r in rows if r["id"] != CARCINOGENS_ID]
        if pname == "core75":
            return [r for r in rows if r["panel"] == "core75"]
        if pname == "external11":
            return [r for r in rows if r["panel"] == "external11"]
        if pname == "external10_excl_carcinogens":
            return [r for r in rows if r["panel"] == "external11" and r["id"] != CARCINOGENS_ID]
        if pname == "asap7_only":
            return [r for r in rows if r["panel"] == "external11" and str(r["raw_suite"]).startswith("asap2025")]
        if pname == "tdc4_grouped_only":
            return [r for r in rows if r["panel"] == "external11" and str(r["raw_suite"]).startswith("tdc")]
        if pname == "tdc3_excl_carcinogens":
            return [
                r
                for r in rows
                if r["panel"] == "external11"
                and str(r["raw_suite"]).startswith("tdc")
                and r["id"] != CARCINOGENS_ID
            ]
        return [r for r in rows if r["suite"] == pname]

    all_panel_names = PRIMARY_SUITES + SENSITIVITY_SUITES
    wdl_and_fdr_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for ck in COMP_KEYS:
        wdl_and_fdr_summary[ck] = {}
        for unit in ("molecule", "cluster"):
            unit_out: dict[str, Any] = {}
            for pname in all_panel_names:
                sub = _panel_filter(rows_out, pname)
                if not sub:
                    continue
                ws = sum(1 for x in sub if x[ck][unit]["status_alpha05"] == "W")
                ds = sum(1 for x in sub if x[ck][unit]["status_alpha05"] == "D")
                ls = sum(1 for x in sub if x[ck][unit]["status_alpha05"] == "L")
                fdr_w = sum(
                    1 for x in sub if x[ck][unit]["bh_fdr_sig_q05"] and (x[ck][unit]["delta_abs"] or 0.0) > 0
                )
                fdr_l = sum(
                    1 for x in sub if x[ck][unit]["bh_fdr_sig_q05"] and (x[ck][unit]["delta_abs"] or 0.0) < 0
                )
                pcts = [float(x[ck][unit]["delta_rel_pct"]) for x in sub if x[ck][unit]["delta_rel_pct"] is not None]
                unit_out[pname] = {
                    "n_tasks": len(sub),
                    "W": ws,
                    "D": ds,
                    "L": ls,
                    "wdl": f"{ws}/{ds}/{ls}",
                    "bh_fdr_q05_W": fdr_w,
                    "bh_fdr_q05_L": fdr_l,
                    "mean_rel_pct": round(float(np.mean(pcts)), 4) if pcts else None,
                    "median_rel_pct": round(float(np.median(pcts)), 4) if pcts else None,
                    "iqr_rel_pct": [round(float(x), 4) for x in np.percentile(pcts, [25, 75])] if pcts else None,
                    "n_small_cluster_warnings": sum(1 for x in sub if x[ck][unit]["small_cluster_warning"]),
                    "total_dropped_boot_draws": sum(int(x[ck][unit]["n_dropped_boot"]) for x in sub),
                }
            wdl_and_fdr_summary[ck][unit] = unit_out

    # Joint suite-level cluster bootstrap + Holm M=3 (primary + sensitivities + all-valid-draws)
    suite_jobs: list[tuple[Any, ...]] = []
    present_suites: list[str] = []
    for sk in all_panel_names:
        sub_p = _panel_filter(prepared, sk)
        if not sub_p:
            continue
        present_suites.append(sk)
        for ck in COMP_KEYS:
            td_list = [
                {
                    "name": str(p["id"]),
                    "y_true": p["y_test"],
                    "pred_a": p["preds"][ck][0],
                    "pred_b": p["preds"][ck][1],
                    "metric": str(p["metric"]),
                    "higher_is_better": bool(p["higher_is_better"]),
                    "groups": p["scaffs"],
                }
                for p in sub_p
            ]
            suite_jobs.append(
                (sk, ck, td_list, int(n_boot), deterministic_seed_sha256(f"p0_suite_cluster:{sk}:{ck}"))
            )

    suite_raw_res: dict[tuple[str, str], dict[str, Any]] = {}
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for sk, ck, res in ex.map(_worker_suite_boot, suite_jobs):
                suite_raw_res[(sk, ck)] = res
    else:
        for job in suite_jobs:
            sk, ck, res = _worker_suite_boot(job)
            suite_raw_res[(sk, ck)] = res

    def _apply_holm_m3(suite_names: tuple[str, ...], mode_key: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for sk in suite_names:
            if sk not in present_suites:
                continue
            s_block: dict[str, Any] = {}
            raw_ps: list[float] = []
            for ck in COMP_KEYS:
                d_copy = dict(suite_raw_res[(sk, ck)][mode_key])
                s_block[ck] = d_copy
                raw_ps.append(float(d_copy["p_two_sided"]))
            holm_ps = holm_bonferroni(raw_ps)
            for ck, hp in zip(COMP_KEYS, holm_ps, strict=True):
                s_block[ck]["holm_p_M3"] = round(float(hp), 6)
                s_block[ck]["holm_sig_alpha05"] = bool(hp < 0.05)
            out[sk] = s_block
        return out

    primary_suite_holm = _apply_holm_m3(PRIMARY_SUITES, "primary")
    sensitivity_suite_holm = _apply_holm_m3(SENSITIVITY_SUITES, "primary")
    all_valid_only_holm = _apply_holm_m3(all_panel_names, "all_valid_tasks_draws_only")

    # Legacy bit-for-bit parity verification & structured Legacy-vs-Grouped diff table
    integrity_checks: dict[str, Any] = {
        "all_predictions_finite": True,
        "n_tasks_reaggregated": len(rows_out),
    }
    legacy_vs_grouped_diff: dict[str, Any] = {}

    if legacy_unified is not None:
        leg_by_id = {r["id"]: r for r in legacy_unified["rows86"]}
        core75_mismatches: list[str] = []
        ext10_mismatches: list[str] = []
        core_suite_mismatches: list[str] = []

        fields_exact = (
            "score_a",
            "score_b",
            "delta_abs",
            "delta_abs_ci95",
            "delta_rel_pct",
            "delta_rel_pct_ci95",
            "delta_rel_pct_lb90",
            "p_two_sided",
            "p_floor",
            "n_valid_boot",
            "n_dropped_boot",
            "status_alpha05",
            "ni_results",
        )

        for r in rows_out:
            tid = r["id"]
            if tid == CARCINOGENS_ID or tid not in leg_by_id:
                continue
            lr = leg_by_id[tid]
            target_list = core75_mismatches if r["panel"] == "core75" else ext10_mismatches
            for meta_k in ("n_train", "n_test", "n_test_scaffolds", "auto_dim"):
                if int(r[meta_k]) != int(lr[meta_k]):
                    target_list.append(f"{tid}.{meta_k}: {r[meta_k]} != {lr[meta_k]}")
            for ck in COMP_KEYS:
                for unit in ("molecule", "cluster"):
                    nv = r[ck][unit]
                    ov = lr[ck][unit]
                    for fk in fields_exact:
                        if nv[fk] != ov[fk]:
                            target_list.append(f"{tid}.{ck}.{unit}.{fk}: {nv[fk]} != {ov[fk]}")

        # Verify Core-75 suite cluster bootstrap parity bit-for-bit
        leg_suites = legacy_unified.get("suite_cluster_bootstrap_holm_M3", {})
        suite_fields_exact = (
            "n_tasks",
            "n_compound_pools",
            "min_pool_clusters",
            "macro_mean_rel_pct",
            "macro_median_rel_pct",
            "macro_mean_rel_pct_ci95",
            "macro_mean_rel_pct_lb90",
            "p_two_sided",
            "p_floor",
            "holm_p_M3",
            "holm_sig_alpha05",
            "n_valid_boot",
            "n_dropped_boot",
            "n_draws_with_partial_tasks",
            "n_task_draws_dropped_total",
            "ni_results",
        )
        for sk in ("polaris28", "moleculeace", "openadmet", "core75"):
            if sk not in primary_suite_holm or sk not in leg_suites:
                continue
            for ck in COMP_KEYS:
                ns = primary_suite_holm[sk][ck]
                os_ = leg_suites[sk][ck]
                for fk in suite_fields_exact:
                    if ns[fk] != os_[fk]:
                        core_suite_mismatches.append(f"{sk}.{ck}.{fk}: {ns[fk]} != {os_[fk]}")

        integrity_checks.update(
            {
                "core75_per_task_bit_for_bit_match": len(core75_mismatches) == 0,
                "core75_per_task_mismatches": core75_mismatches[:20],
                "core75_suite_bit_for_bit_match": len(core_suite_mismatches) == 0,
                "core75_suite_mismatches": core_suite_mismatches[:20],
                "ext10_unchanged_bit_for_bit_match": len(ext10_mismatches) == 0,
                "ext10_unchanged_mismatches": ext10_mismatches[:20],
            }
        )
        if verify_legacy_parity and (core75_mismatches or core_suite_mismatches or ext10_mismatches):
            raise AssertionError(
                f"Legacy parity assertion failed! core75_task={core75_mismatches[:3]}, "
                f"core75_suite={core_suite_mismatches[:3]}, ext10={ext10_mismatches[:3]}"
            )

        # Build legacy-vs-grouped diff summary
        carc_new = next((r for r in rows_out if r["id"] == CARCINOGENS_ID), None)
        carc_leg = leg_by_id.get(CARCINOGENS_ID)
        carc_diff: dict[str, Any] = {}
        if carc_new is not None and carc_leg is not None:
            carc_diff = {
                "legacy_n_train": carc_leg["n_train"],
                "grouped_n_train": carc_new["n_train"],
                "legacy_n_test": carc_leg["n_test"],
                "grouped_n_test": carc_new["n_test"],
                "legacy_auto_dim": carc_leg["auto_dim"],
                "grouped_auto_dim": carc_new["auto_dim"],
                "grouped_test_class_counts": carc_new.get("test_class_counts", {}),
                "contrasts": {
                    ck: {
                        "legacy_score_a": carc_leg[ck]["cluster"]["score_a"],
                        "legacy_score_b": carc_leg[ck]["cluster"]["score_b"],
                        "legacy_delta_rel_pct": carc_leg[ck]["cluster"]["delta_rel_pct"],
                        "legacy_cluster_n_dropped": carc_leg[ck]["cluster"]["n_dropped_boot"],
                        "legacy_cluster_status": carc_leg[ck]["cluster"]["status_alpha05"],
                        "grouped_score_a": carc_new[ck]["cluster"]["score_a"],
                        "grouped_score_b": carc_new[ck]["cluster"]["score_b"],
                        "grouped_delta_rel_pct": carc_new[ck]["cluster"]["delta_rel_pct"],
                        "grouped_cluster_n_dropped": carc_new[ck]["cluster"]["n_dropped_boot"],
                        "grouped_cluster_n_valid": carc_new[ck]["cluster"]["n_valid_boot"],
                        "grouped_cluster_ci95": carc_new[ck]["cluster"]["delta_rel_pct_ci95"],
                        "grouped_cluster_p": carc_new[ck]["cluster"]["p_two_sided"],
                        "grouped_cluster_status": carc_new[ck]["cluster"]["status_alpha05"],
                        "grouped_molecule_n_dropped": carc_new[ck]["molecule"]["n_dropped_boot"],
                        "grouped_molecule_status": carc_new[ck]["molecule"]["status_alpha05"],
                    }
                    for ck in COMP_KEYS
                },
            }

        suite_diffs: dict[str, dict[str, Any]] = {}
        leg_wdl = legacy_unified.get("wdl_and_fdr_summary", {})
        for sk in ("external11", "all86"):
            if sk not in primary_suite_holm or sk not in leg_suites:
                continue
            suite_diffs[sk] = {}
            for ck in COMP_KEYS:
                ls = leg_suites[sk][ck]
                gs = primary_suite_holm[sk][ck]
                av = all_valid_only_holm[sk][ck]
                suite_diffs[sk][ck] = {
                    "legacy_macro_mean_rel_pct": ls["macro_mean_rel_pct"],
                    "grouped_macro_mean_rel_pct": gs["macro_mean_rel_pct"],
                    "delta_macro_mean_pct_pts": round(float(gs["macro_mean_rel_pct"]) - float(ls["macro_mean_rel_pct"]), 4),
                    "legacy_macro_median_rel_pct": ls["macro_median_rel_pct"],
                    "grouped_macro_median_rel_pct": gs["macro_median_rel_pct"],
                    "legacy_ci95": ls["macro_mean_rel_pct_ci95"],
                    "grouped_ci95": gs["macro_mean_rel_pct_ci95"],
                    "legacy_holm_p_M3": ls["holm_p_M3"],
                    "grouped_holm_p_M3": gs["holm_p_M3"],
                    "legacy_n_draws_partial": ls["n_draws_with_partial_tasks"],
                    "grouped_n_draws_partial": gs["n_draws_with_partial_tasks"],
                    "all_valid_draws_surviving": av["n_surviving_all_valid_draws"],
                    "all_valid_draws_ci95": av["macro_mean_rel_pct_ci95"],
                    "all_valid_draws_holm_p_M3": av["holm_p_M3"],
                    "legacy_wdl_mol": leg_wdl.get(ck, {}).get("molecule", {}).get(sk, {}).get("wdl"),
                    "grouped_wdl_mol": wdl_and_fdr_summary[ck]["molecule"][sk]["wdl"],
                    "legacy_wdl_cluster": leg_wdl.get(ck, {}).get("cluster", {}).get(sk, {}).get("wdl"),
                    "grouped_wdl_cluster": wdl_and_fdr_summary[ck]["cluster"][sk]["wdl"],
                    "legacy_fdr_q05_mol_W": leg_wdl.get(ck, {}).get("molecule", {}).get(sk, {}).get("bh_fdr_q05_W"),
                    "grouped_fdr_q05_mol_W": wdl_and_fdr_summary[ck]["molecule"][sk]["bh_fdr_q05_W"],
                    "legacy_fdr_q05_cluster_W": leg_wdl.get(ck, {}).get("cluster", {}).get(sk, {}).get("bh_fdr_q05_W"),
                    "grouped_fdr_q05_cluster_W": wdl_and_fdr_summary[ck]["cluster"][sk]["bh_fdr_q05_W"],
                }

        fdr_flips: list[dict[str, Any]] = []
        for r in rows_out:
            tid = r["id"]
            if tid not in leg_by_id:
                continue
            lr = leg_by_id[tid]
            for ck in COMP_KEYS:
                for unit in ("molecule", "cluster"):
                    old_sig = bool(lr[ck][unit]["bh_fdr_sig_q05"])
                    new_sig = bool(r[ck][unit]["bh_fdr_sig_q05"])
                    if old_sig != new_sig:
                        fdr_flips.append(
                            {
                                "id": tid,
                                "contrast": ck,
                                "unit": unit,
                                "legacy_fdr_q": lr[ck][unit]["bh_fdr_q"],
                                "grouped_fdr_q": r[ck][unit]["bh_fdr_q"],
                                "legacy_sig": old_sig,
                                "grouped_sig": new_sig,
                            }
                        )

        legacy_vs_grouped_diff = {
            "tdc_carcinogens_lagunin": carc_diff,
            "suite_comparison": suite_diffs,
            "bh_fdr_q05_significance_flips": fdr_flips,
        }

    return {
        "n_boot": int(n_boot),
        "n_tasks_total": len(rows_out),
        "p_value_method": "phipson_smyth_nonzero_floor_2_over_Bvalid_plus_1",
        "invalid_draw_policy": "excluded_never_zero_filled",
        "integrity_checks": integrity_checks,
        "split_provenance": split_provenance,
        "wdl_and_fdr_summary": wdl_and_fdr_summary,
        "suite_cluster_bootstrap_holm_M3": primary_suite_holm,
        "sensitivity_suites_holm_M3": sensitivity_suite_holm,
        "all_valid_tasks_draws_only_holm_M3": all_valid_only_holm,
        "legacy_vs_grouped_diff": legacy_vs_grouped_diff,
        "rows86": rows_out,
        "reaggregation_elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Markdown Audit Report Renderer
# ---------------------------------------------------------------------------


def render_grouped86_report_md(payload: dict[str, Any]) -> str:
    """Render concise, publication-grade Markdown report for the grouped-86 P0 follow-up gate."""
    ic = payload["integrity_checks"]
    diff = payload.get("legacy_vs_grouped_diff", {})
    suites = payload["suite_cluster_bootstrap_holm_M3"]
    sens = payload["sensitivity_suites_holm_M3"]
    allv = payload["all_valid_tasks_draws_only_holm_M3"]
    wdl = payload["wdl_and_fdr_summary"]

    lines = [
        "# Paper #1 (*Chemical Science*) — Grouped-86 Unified `B = 5,000` Reaggregation Report (Issue #12 Follow-Up)",
        "",
        f"- **Timestamp (UTC)**: `{payload.get('timestamp_utc', 'N/A')}`",
        f"- **Command**: `{payload.get('command', 'N/A')}`",
        f"- **Host**: `{payload.get('host', {}).get('platform', 'N/A')}` (Python `{payload.get('host', {}).get('python', 'N/A')}`, `max_workers={payload.get('max_workers', 1)}`)",
        f"- **Resamples**: `B = {payload['n_boot']:,}` | Zero-fill: **strictly forbidden** | P-value floor: `2 / (B_valid + 1)` (Phipson–Smyth)",
        f"- **Legacy Preservation**: `runs/exp_p1_chemsci/audit/unified_86tasks_boot5000.json` left completely untouched.",
        f"- **Canonical Output**: `runs/exp_p1_chemsci/audit/unified_86tasks_grouped_boot5000.json` (`0 NaN / 0 Inf`, elapsed `{payload.get('total_elapsed_s', payload.get('reaggregation_elapsed_s', 0.0))}s`).",
        "",
        "## 1. Input & Parity Integrity Checks",
        "",
        f"- `all_predictions_finite`: **{ic.get('all_predictions_finite')}**",
        f"- `core75_per_task_bit_for_bit_match` (all 75 tasks × 3 contrasts × mol+cluster): **{ic.get('core75_per_task_bit_for_bit_match')}**",
        f"- `core75_suite_bit_for_bit_match` (`polaris28`, `moleculeace`, `openadmet`, `core75`): **{ic.get('core75_suite_bit_for_bit_match')}**",
        f"- `ext10_unchanged_bit_for_bit_match` (7 ASAP + `TDC_HIA_Hou`, `TDC_Skin_Reaction`, `TDC_ClinTox`): **{ic.get('ext10_unchanged_bit_for_bit_match')}**",
        f"- `zero_scaffold_leakage_all_tdc4`: **{ic.get('zero_scaffold_leakage_all_tdc4', True)}**",
        f"- `carcinogens_grouped_scores_match_live_audit`: **{ic.get('carcinogens_grouped_scores_match_live_audit', True)}**",
        "",
        "## 2. Primary Corrected Suites (`B = 5,000` Joint Cluster Bootstrap + Holm `M = 3`)",
        "",
        "| Suite | Contrast | `N` | Mol W/D/L (FDR `W/L`) | Cluster W/D/L (FDR `W/L`) | Macro Mean (%) | 95% Cluster CI (%) | Median [IQR] (%) | Holm `p` (`M=3`) | Partial Draws (`min` tasks) |",
        "| :--- | :--- | ---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: |",
    ]

    for sk in PRIMARY_SUITES:
        if sk not in suites:
            continue
        for ck in COMP_KEYS:
            s = suites[sk][ck]
            wm = wdl[ck]["molecule"][sk]
            wc = wdl[ck]["cluster"][sk]
            ci = s["macro_mean_rel_pct_ci95"]
            iqr = s.get("macro_iqr_rel_pct")
            iqr_s = f"[{iqr[0]:+.2f}, {iqr[1]:+.2f}]" if iqr else "N/A"
            den = s.get("per_draw_valid_task_denominators", {})
            lines.append(
                f"| `{sk}` | `{ck}` | {s['n_tasks']} | {wm['wdl']} ({wm['bh_fdr_q05_W']}/{wm['bh_fdr_q05_L']}) "
                f"| {wc['wdl']} ({wc['bh_fdr_q05_W']}/{wc['bh_fdr_q05_L']}) "
                f"| {s['macro_mean_rel_pct']:+.2f}% | [{ci[0]:+.2f}%, {ci[1]:+.2f}%] "
                f"| {s['macro_median_rel_pct']:+.2f}% {iqr_s} | {s['holm_p_M3']:.4f} "
                f"| {s['n_draws_with_partial_tasks']}/{s['n_boot_requested']} (min {den.get('min', s['n_tasks'])}) |"
            )

    lines.extend(
        [
            "",
            "## 3. Legacy vs. Grouped Diff Summary (`TDC_Carcinogens_Lagunin`, `External-11`, `All-86`)",
            "",
        ]
    )
    if "tdc_carcinogens_lagunin" in diff and diff["tdc_carcinogens_lagunin"]:
        cd = diff["tdc_carcinogens_lagunin"]
        lines.append(
            f"- **`TDC_Carcinogens_Lagunin` split change**: legacy `n_train={cd['legacy_n_train']}, n_test={cd['legacy_n_test']}` "
            f"(12 test positives, 1 split scaffold) -> grouped `n_train={cd['grouped_n_train']}, n_test={cd['grouped_n_test']}` "
            f"(test class counts `{cd.get('grouped_test_class_counts')}`, **0 split scaffolds**; `Auto-MRL dim`: `{cd['legacy_auto_dim']} -> {cd['grouped_auto_dim']}`)."
        )
        lines.append(
            "- **Single-positive bootstrap behavior**: Because grouped `TDC_Carcinogens_Lagunin` contains only **1 test positive**, "
            "~37% of bootstrap resamples omit that positive and are explicitly dropped (never zero-filled):"
        )
        for ck, cv in cd["contrasts"].items():
            lines.append(
                f"  - `{ck}`: legacy `{cv['legacy_score_a']:.4f} vs {cv['legacy_score_b']:.4f}` (`{cv['legacy_delta_rel_pct']:+.2f}%`, "
                f"`{cv['legacy_cluster_status']}`) -> grouped `{cv['grouped_score_a']:.4f} vs {cv['grouped_score_b']:.4f}` "
                f"(`{cv['grouped_delta_rel_pct']:+.2f}%`, cluster CI `{cv['grouped_cluster_ci95']}`, `p={cv['grouped_cluster_p']:.4f}`, "
                f"`{cv['grouped_cluster_status']}`, dropped `{cv['grouped_cluster_n_dropped']}/5000` cluster / `{cv['grouped_molecule_n_dropped']}/5000` mol)."
            )
        lines.append("")

    if "suite_comparison" in diff and diff["suite_comparison"]:
        lines.extend(
            [
                "| Suite | Contrast | Legacy Mean (%) | Grouped Mean (%) | Δ (pp) | Legacy 95% CI | Grouped 95% CI | Legacy Holm `p` | Grouped Holm `p` | Legacy -> Grouped Cluster W/D/L |",
                "| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |",
            ]
        )
        for sk, sdict in diff["suite_comparison"].items():
            for ck, dv in sdict.items():
                lci, gci = dv["legacy_ci95"], dv["grouped_ci95"]
                lines.append(
                    f"| `{sk}` | `{ck}` | {dv['legacy_macro_mean_rel_pct']:+.2f}% | {dv['grouped_macro_mean_rel_pct']:+.2f}% "
                    f"| {dv['delta_macro_mean_pct_pts']:+.2f} | [{lci[0]:+.2f}, {lci[1]:+.2f}] | [{gci[0]:+.2f}, {gci[1]:+.2f}] "
                    f"| {dv['legacy_holm_p_M3']:.4f} | {dv['grouped_holm_p_M3']:.4f} "
                    f"| `{dv['legacy_wdl_cluster']}` -> `{dv['grouped_wdl_cluster']}` |"
                )
        lines.append("")

    flips = diff.get("bh_fdr_q05_significance_flips", [])
    lines.append(f"- **BH-FDR `q=0.05` significance flips (legacy -> grouped)**: `{len(flips)}`")
    for fl in flips[:20]:
        lines.append(
            f"  - `{fl['id']}` (`{fl['contrast']}`, `{fl['unit']}`): `q={fl['legacy_fdr_q']:.4f}` ({fl['legacy_sig']}) -> `q={fl['grouped_fdr_q']:.4f}` ({fl['grouped_sig']})"
        )

    lines.extend(
        [
            "",
            "## 4. Pre-Specified Sensitivity Analyses",
            "",
            "### 4A. Subset Sensitivities (`all85_excl_carcinogens`, `external10_excl_carcinogens`, `asap7_only`, `tdc4_grouped_only`, `tdc3_excl_carcinogens`)",
            "",
            "| Sensitivity Suite | Contrast | `N` | Cluster W/D/L | Macro Mean (%) | 95% Cluster CI (%) | Median (%) | Holm `p` (`M=3`) | Partial Draws |",
            "| :--- | :--- | ---: | :---: | ---: | :---: | ---: | ---: | :---: |",
        ]
    )
    for sk in SENSITIVITY_SUITES:
        if sk not in sens:
            continue
        for ck in COMP_KEYS:
            s = sens[sk][ck]
            wc = wdl[ck]["cluster"][sk]
            ci = s["macro_mean_rel_pct_ci95"]
            lines.append(
                f"| `{sk}` | `{ck}` | {s['n_tasks']} | {wc['wdl']} | {s['macro_mean_rel_pct']:+.2f}% "
                f"| [{ci[0]:+.2f}%, {ci[1]:+.2f}%] | {s['macro_median_rel_pct']:+.2f}% "
                f"| {s['holm_p_M3']:.4f} | {s['n_draws_with_partial_tasks']}/{s['n_boot_requested']} |"
            )

    lines.extend(
        [
            "",
            "### 4B. `all_valid_tasks_draws_only` Sensitivity (100% Finite Tasks Per Replicate)",
            "",
            "| Suite | Contrast | `N` | Surviving Draws | Surviving (%) | Macro Mean (%) | 95% Cluster CI (%) | Holm `p` (`M=3`) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )
    for sk in ("all86", "all85_excl_carcinogens", "external11", "asap7_only", "tdc4_grouped_only", "core75"):
        if sk not in allv:
            continue
        for ck in COMP_KEYS:
            s = allv[sk][ck]
            ci = s["macro_mean_rel_pct_ci95"]
            ci_s = f"[{ci[0]:+.2f}%, {ci[1]:+.2f}%]" if ci else "N/A"
            lines.append(
                f"| `{sk}` | `{ck}` | {s['n_tasks']} | {s['n_surviving_all_valid_draws']}/{s['n_boot_requested']} "
                f"| {100.0 * s['surviving_all_valid_frac']:.1f}% | {s['macro_mean_rel_pct']:+.2f}% "
                f"| {ci_s} | {s['holm_p_M3']:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. WSL2 Live Runner (Cached Predictions Only — Zero Training/TFM Inference)
# ---------------------------------------------------------------------------


def run_wsl2_grouped86_reaggregation(
    repo_root: Path = REPO_ROOT,
    out_dir: Path = OUT_DIR,
    *,
    n_boot: int = DEFAULT_BOOT_B,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Load cached Core-75 + grouped External-11 predictions on WSL2 and emit canonical grouped-86 outputs."""
    import duckdb
    import pandas as pd

    t0_all = time.perf_counter()
    bench_dir = repo_root / "data" / "benchmarks"
    if not bench_dir.exists():
        raise FileNotFoundError(f"{bench_dir} missing; run on WSL2 compute host where benchmarks are materialized.")

    if max_workers is None:
        max_workers = max(1, min(16, (os.cpu_count() or 4)))

    sys.path.insert(0, str(repo_root / "scripts"))
    from eval_chemeleon_parity import load_all_tasks  # noqa: E402
    from exp_rev_s2_a1_external_and_mrl_cv import _download_or_load_s2_tasks  # noqa: E402

    legacy_u86_p = out_dir / "unified_86tasks_boot5000.json"
    live_p0_p = out_dir / "live_wsl2_p0_audit.json"
    ext_grp_preds_p = out_dir / "external11_grouped_preds.json"
    tab75_p = repo_root / "runs/eval_chemeleon_parity/tabpfn_results.json"
    hyb_sym_p = repo_root / "runs/exp_step3_ecfp4_hybrid_75tasks/preds_symmetric_75.json"
    hyb_omni_p = repo_root / "runs/exp_step3_ecfp4_hybrid_75tasks/preds.json"
    s2a1_res_p = repo_root / "runs/exp_rev_s2_a1_external_mrl/results.json"
    duckdb_p = repo_root / "runs/bench.duckdb"

    for req_p in (legacy_u86_p, live_p0_p, ext_grp_preds_p, tab75_p, hyb_sym_p, hyb_omni_p, s2a1_res_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Required cached P0 input missing: {req_p}")

    legacy_u86 = json.loads(legacy_u86_p.read_text())
    live_p0 = json.loads(live_p0_p.read_text())
    ext_grp_preds = json.loads(ext_grp_preds_p.read_text())
    tab75 = json.loads(tab75_p.read_text())
    hyb_sym_preds = json.loads(hyb_sym_p.read_text())
    hyb_omni_preds = json.loads(hyb_omni_p.read_text())
    s2a1_res = json.loads(s2a1_res_p.read_text())
    a1_by_key = {r["key"]: r for r in s2a1_res["a1_rows"]}
    s2_meta = {r["name"]: r for r in s2a1_res["s2_rows"]}
    tdc_grp_meta = live_p0["tdc_grouped_reevaluation"]["tdc_grouped_rows"]

    tdc_dir = bench_dir / "external_untouched_s2"
    input_files = [
        legacy_u86_p,
        live_p0_p,
        ext_grp_preds_p,
        tab75_p,
        hyb_sym_p,
        hyb_omni_p,
        s2a1_res_p,
        tdc_dir / "asap_ADMET.csv",
        tdc_dir / "asap_Potency.csv",
        tdc_dir / "TDC_HIA_Hou.tab",
        tdc_dir / "TDC_Skin_Reaction.tab",
        tdc_dir / "TDC_Carcinogens_Lagunin.tab",
        tdc_dir / "TDC_ClinTox.tab",
    ]
    input_hashes = {
        str(p.relative_to(repo_root)): {"size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        for p in input_files
        if p.exists()
    }

    db_map: dict[tuple[str, str], str] = {}
    if duckdb_p.exists():
        con = duckdb.connect(str(duckdb_p), read_only=True)
        for s_col, tname, rep, ppath in con.execute(
            "SELECT r.suite, r.task, r.rep, p.pred_path FROM v_primary r JOIN runs p USING (run_key) "
            "WHERE r.predictor='tabpfn35-full' AND p.pred_path IS NOT NULL"
        ).fetchall():
            if ppath:
                pp_obj = Path(ppath) if Path(ppath).is_absolute() else (repo_root / ppath)
                if pp_obj.exists():
                    db_map[(f"{s_col}__{tname}", rep)] = str(pp_obj)
                    db_map[(tname, rep)] = str(pp_obj)
        con.close()

    def _get_pred75(slug: str, name: str, rep: str) -> np.ndarray:
        info = tab75.get(slug, {}).get("reps", {}).get(rep)
        if info and info.get("pred_path"):
            pp = Path(info["pred_path"])
            if not pp.is_absolute():
                pp = repo_root / pp
            if pp.exists():
                return np.load(pp).astype(np.float64).ravel()
        p = db_map.get((slug, rep)) or db_map.get((name, rep))
        if p is not None and Path(p).exists():
            return np.load(p).astype(np.float64).ravel()
        raise FileNotFoundError(f"Missing saved prediction for {slug} / {rep}")

    print(f"=== [Grouped-86 Reaggregation] Loading Core-75 + Grouped External-11 (workers={max_workers}) ===", flush=True)
    tasks75 = load_all_tasks(bench_dir, ["polaris28", "moleculeace", "openadmet"])
    task_records: list[dict[str, Any]] = []

    for tk in tasks75:
        p_chem = _get_pred75(tk.slug, tk.name, "chemeleon")
        p_o512 = _get_pred75(tk.slug, tk.name, "distill-omni-v3-jkpna512[:512]")
        auto_d = int(a1_by_key[tk.slug]["auto_dim"])
        p_auto = _get_pred75(tk.slug, tk.name, f"distill-omni-v3-jkpna512[:{auto_d}]")
        p_h128 = np.asarray(hyb_omni_preds[tk.slug]["preds"]["omni_v3_128d_plus_ecfp4_rdkit"], dtype=np.float64)
        p_chyb = np.asarray(hyb_sym_preds[tk.slug]["preds"]["chemeleon_2048_plus_ecfp4_rdkit"], dtype=np.float64)
        suite_norm = "openadmet" if tk.suite.startswith("openadmet") else tk.suite
        split_pol = (
            "official_openadmet_blind_train_test"
            if suite_norm == "openadmet"
            else ("official_polaris_tdc_chemeleon_parity_split" if suite_norm == "polaris28" else "official_moleculeace_stratified_80_20_split")
        )
        task_records.append(
            {
                "id": tk.slug,
                "panel": "core75",
                "suite": suite_norm,
                "raw_suite": tk.suite,
                "name": tk.name,
                "metric": tk.main_metric,
                "higher_is_better": bool(tk.higher_is_better),
                "split_policy": split_pol,
                "n_train": int(len(tk.y_train)),
                "auto_dim": auto_d,
                "y_test": np.asarray(tk.y_test, dtype=np.float64).ravel(),
                "smiles_test": list(tk.test_smiles),
                "preds": {
                    "omni512_vs_chem": (p_o512, p_chem),
                    "auto_vs_chem": (p_auto, p_chem),
                    "hyb128_vs_chemhyb": (p_h128, p_chyb),
                },
            }
        )

    ext_tasks_obj = _download_or_load_s2_tasks(tdc_dir)
    zero_scaffold_leakage_all_tdc4 = True
    carcinogens_scores_verified = False

    for t in ext_tasks_obj:
        tp = ext_grp_preds[t.name]
        if t.suite.startswith("asap2025"):
            sm_te = list(t.smiles_test)
            y_te = np.asarray(t.y_test, dtype=np.float64).ravel()
            n_tr = int(len(t.y_train))
            auto_d = int(s2_meta[t.name]["auto_mrl_dim"])
            split_pol = "official_2025_asap_polaris_train_test"
            extra_meta: dict[str, Any] = {}
        else:
            df_tdc = pd.read_csv(tdc_dir / f"{t.name}.tab", sep="\t")
            sm_all: list[str] = []
            y_all: list[float] = []
            for s, v in zip(df_tdc["Drug"], df_tdc["Y"], strict=True):
                cs = canonical_smiles_safe(s)
                if cs is not None and np.isfinite(v):
                    sm_all.append(cs)
                    y_all.append(float(v))
            y_arr = np.array(y_all, dtype=np.float64)
            leg = legacy_murcko_split_80_20(sm_all, y_arr)
            grp = murcko_split_80_20_grouped(sm_all, y_arr)
            if grp["n_split_scaffolds"] != 0 or not grp["feasible"]:
                zero_scaffold_leakage_all_tdc4 = False
                raise AssertionError(f"Grouped split failed invariant on {t.name}: {grp}")
            tr_sc = {murcko_scaffold_safe(sm_all[int(i)]) for i in grp["train_idx"]}
            te_sc = {murcko_scaffold_safe(sm_all[int(i)]) for i in grp["test_idx"]}
            assert len(tr_sc & te_sc) == 0, f"Scaffold overlap detected on grouped {t.name}"

            sm_te = [sm_all[int(i)] for i in grp["test_idx"]]
            y_te = y_arr[grp["test_idx"]]
            n_tr = int(grp["n_train"])
            if t.name in tdc_grp_meta:
                auto_d = int(tdc_grp_meta[t.name]["auto_mrl_dim"])
                expected_scores = tdc_grp_meta[t.name]["scores_grouped"]
                for m_k in ("CheMeleon-2048", "Omni_512", "Omni_AutoMRL", "Hyb-128", "CheM+RD/FP"):
                    got_sc = round(compute_metric_safe(y_te, np.asarray(tp[m_k], dtype=np.float64), t.metric), 5)
                    if abs(got_sc - float(expected_scores[m_k])) > 1e-4:
                        raise AssertionError(
                            f"{t.name}/{m_k} score mismatch vs live_wsl2_p0_audit: {got_sc} != {expected_scores[m_k]}"
                        )
                if t.name == CARCINOGENS_ID:
                    assert n_tr == 223 and len(y_te) == 57 and grp["test_class_counts"] == {"0": 56, "1": 1}
                    carcinogens_scores_verified = True
            else:
                assert set(leg["test_idx"].tolist()) == set(grp["test_idx"].tolist()), f"Unexpected diff on {t.name}"
                auto_d = int(s2_meta[t.name]["auto_mrl_dim"])
            split_pol = "murcko_split_80_20_grouped"
            extra_meta = {
                "train_class_counts": grp["train_class_counts"],
                "test_class_counts": grp["test_class_counts"],
            }

        task_records.append(
            {
                "id": t.name,
                "panel": "external11",
                "suite": "external11",
                "raw_suite": t.suite,
                "name": t.name,
                "metric": t.metric,
                "higher_is_better": bool(t.higher_is_better),
                "split_policy": split_pol,
                "n_train": n_tr,
                "auto_dim": auto_d,
                "y_test": y_te,
                "smiles_test": sm_te,
                "preds": {
                    "omni512_vs_chem": (np.asarray(tp["Omni_512"], dtype=np.float64), np.asarray(tp["CheMeleon-2048"], dtype=np.float64)),
                    "auto_vs_chem": (np.asarray(tp["Omni_AutoMRL"], dtype=np.float64), np.asarray(tp["CheMeleon-2048"], dtype=np.float64)),
                    "hyb128_vs_chemhyb": (np.asarray(tp["Hyb-128"], dtype=np.float64), np.asarray(tp["CheM+RD/FP"], dtype=np.float64)),
                },
                **extra_meta,
            }
        )

    assert len(task_records) == 86, f"Expected 86 tasks, got {len(task_records)}"
    print(f"  Loaded & verified all 86 task arrays. Running B={n_boot} paired bootstraps...", flush=True)

    result = reaggregate_grouped86_from_records(
        task_records,
        legacy_unified=legacy_u86,
        n_boot=n_boot,
        max_workers=max_workers,
        verify_legacy_parity=True,
    )
    result["integrity_checks"]["zero_scaffold_leakage_all_tdc4"] = zero_scaffold_leakage_all_tdc4
    result["integrity_checks"]["carcinogens_grouped_scores_match_live_audit"] = carcinogens_scores_verified

    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, text=True).strip()
    except Exception:
        git_rev = "unknown"

    payload: dict[str, Any] = {
        "schema_version": "p1_chemsci_grouped86_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "git_commit": git_rev,
        "max_workers": int(max_workers),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": int(os.cpu_count() or 1),
        },
        "legacy_artifact_preserved": "runs/exp_p1_chemsci/audit/unified_86tasks_boot5000.json",
        "input_hashes": input_hashes,
        **result,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    assert_all_finite_json(payload, "unified_86tasks_grouped_boot5000.json")
    json_p = out_dir / "unified_86tasks_grouped_boot5000.json"
    json_p.write_text(json.dumps(payload, indent=2) + "\n")

    md_p = out_dir / "grouped86_reaggregation_report.md"
    md_p.write_text(render_grouped86_report_md(payload))

    print(
        f"Saved {json_p} ({json_p.stat().st_size:,} bytes) & {md_p} ({md_p.stat().st_size:,} bytes) "
        f"in {payload['total_elapsed_s']}s",
        flush=True,
    )
    for sk in ("external11", "all86"):
        for ck in COMP_KEYS:
            s = payload["suite_cluster_bootstrap_holm_M3"][sk][ck]
            print(
                f"  [{sk:10s}] {ck:18s}: mean={s['macro_mean_rel_pct']:+.2f}% CI={s['macro_mean_rel_pct_ci95']} "
                f"Holm_p={s['holm_p_M3']:.4f} partial={s['n_draws_with_partial_tasks']}/{n_boot}",
                flush=True,
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper #1 P0 Follow-Up: CPU-Only Grouped-86 Unified B=5,000 Reaggregation (Issue #12)"
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT_B)
    parser.add_argument("--workers", type=int, default=None, help="CPU worker processes (default: min(16, cpu_count))")
    args = parser.parse_args()
    run_wsl2_grouped86_reaggregation(
        REPO_ROOT,
        args.out_dir,
        n_boot=args.n_boot,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
