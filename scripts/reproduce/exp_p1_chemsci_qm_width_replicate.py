#!/usr/bin/env python3
"""Paper #1 (Chemical Science) — P4-B Experiment (GitHub Issue #16 Part B):
Multi-Seed Width-Scaling Replication for Aqueous `ChEMBL3D` (`QM12`) Negative Transfer
and Size-Controlled Physical Property Probes.

Replicates the controlled 100k `256d` / `1024d` x `w_qm in {0.0, 0.50}` factorial
(identical 50k 4T + 49,985 zero-leak ChEMBL3D corpus, 50% single-teacher masking on
ChEMBL3D half, 25 epochs, fixed HPs matching `scripts/exp_rev_a2_capacity_crowding.py`)
across 2 additional training seeds (`42, 2026`, yielding 3 seeds total with existing `1701`
= 8 new training runs; optional `512d` = +4 runs).

Evaluates every arm at BOTH native full width `[:d_h]` AND matched prefix `[:256]` (plus `[:64]`) on:
  - OpenADMET ExpansionRx-9 (primary MA-RAE, plus optional PXR / CYP Inh / CYP TDI)
  - QM8 / IMHB / PBF (raw 5-fold RidgeCV AND train-fold `size_controlled_probe_r2`)
  - PM6-64 (raw AND `size_controlled_probe_r2`)
  - 2D topological symmetry (Bradley DoublePlusGood; raw AND `size_controlled_probe_r2`)
  - Reference baselines (`size_only`, `RDKit2D`, untrained `Random JK-PNA` 256d & 1024d)

Also provides:
  - `compute_width_qm_interaction`: exact primary interaction statistic
        `[Err(+QM12) - Err(Ctrl)]_256 - [Err(+QM12) - Err(Ctrl)]_1024`
    with per-seed direction agreement and seed dispersion (`mean ± sd`).
  - `paired_interaction_cluster_bootstrap`: paired Murcko-scaffold cluster bootstrap (`B=5,000`,
    shared compound-cluster draws across ExpansionRx-9 endpoints, Phipson–Smyth nonzero p-value).
  - `size_controlled_probe_r2`: train-fold linear residualization of physical targets `Y`
    against `[log(1 + N_heavy), MW]` followed by 5-fold RidgeCV R^2 ("physical signal
    beyond molecular size").
  - `--audit-existing-only`: lightweight Mac-compatible re-aggregation of existing single-seed
    `runs/exp_rev_a2_capacity_crowding/results.json` with explicit single-seed caveats.

Outputs under `runs/exp_p1_chemsci/qm_width/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_p1_chemsci_audit import (  # noqa: E402
    assert_all_finite_json,
    compute_metric_safe,
    deterministic_seed_sha256,
    murcko_scaffold_safe,
)
from exp_p1_chemsci_size_controls import compute_size_features  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "runs" / "exp_p1_chemsci" / "qm_width"
PRIMARY_SEEDS = (1701, 42, 2026)
PRIMARY_WIDTHS = (256, 1024)


# ---------------------------------------------------------------------------
# 1. Pure Interaction Statistic, Cluster Bootstrap & Size-Controlled Probe Primitives
# ---------------------------------------------------------------------------


def compute_width_qm_interaction(
    seed_records: dict[str, dict[str, float]],
    *,
    width_narrow: int = 256,
    width_wide: int = 1024,
) -> dict[str, Any]:
    """Compute primary width x QM12 interaction across seeds:
        `delta_narrow = Err(narrow, +QM12) - Err(narrow, Ctrl)`  (positive = QM12 degrades error)
        `delta_wide   = Err(wide,   +QM12) - Err(wide,   Ctrl)`
        `interaction  = delta_narrow - delta_wide`               (positive = crowding eases at wide)

    `seed_records` maps `seed_str -> {f"W{w}_Ctrl": err, f"W{w}_QM12": err}`.
    """
    k_nc = f"W{width_narrow}_Ctrl"
    k_nq = f"W{width_narrow}_QM12"
    k_wc = f"W{width_wide}_Ctrl"
    k_wq = f"W{width_wide}_QM12"

    per_seed: dict[str, dict[str, Any]] = {}
    d_narrows: list[float] = []
    d_wides: list[float] = []
    ints: list[float] = []

    for sd in sorted(seed_records.keys(), key=lambda x: int(x) if x.isdigit() else x):
        rec = seed_records[sd]
        dn = float(rec[k_nq]) - float(rec[k_nc])
        dw = float(rec[k_wq]) - float(rec[k_wc])
        inter = dn - dw
        per_seed[sd] = {
            "delta_narrow": round(dn, 6),
            "delta_wide": round(dw, 6),
            "interaction_narrow_minus_wide": round(inter, 6),
            "narrow_degrades": bool(dn > 0.0),
            "wide_improves_or_less_degraded": bool(inter > 0.0),
        }
        d_narrows.append(dn)
        d_wides.append(dw)
        ints.append(inter)

    n_seeds = len(ints)
    if n_seeds == 0:
        raise ValueError("Empty seed_records")

    mean_dn = float(np.mean(d_narrows))
    mean_dw = float(np.mean(d_wides))
    mean_int = float(np.mean(ints))
    sd_dn = float(np.std(d_narrows, ddof=1)) if n_seeds > 1 else 0.0
    sd_dw = float(np.std(d_wides, ddof=1)) if n_seeds > 1 else 0.0
    sd_int = float(np.std(ints, ddof=1)) if n_seeds > 1 else 0.0

    all_pos = all(x > 0.0 for x in ints)
    all_neg = all(x < 0.0 for x in ints)
    all_agree = bool(all_pos or all_neg)

    return {
        "width_narrow": int(width_narrow),
        "width_wide": int(width_wide),
        "n_seeds": int(n_seeds),
        "single_seed_caveat": bool(n_seeds < 3),
        "per_seed": per_seed,
        "mean_delta_narrow": round(mean_dn, 6),
        "sd_delta_narrow": round(sd_dn, 6),
        "mean_delta_wide": round(mean_dw, 6),
        "sd_delta_wide": round(sd_dw, 6),
        "mean_interaction": round(mean_int, 6),
        "sd_interaction": round(sd_int, 6),
        "all_seeds_agree_direction": all_agree,
        "direction": "positive_crowding_consistent" if all_pos else ("negative" if all_neg else "mixed"),
    }


def paired_interaction_cluster_bootstrap(
    endpoints_data: list[dict[str, Any]],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired Murcko-scaffold cluster bootstrap for the width x QM12 MA-RAE interaction.

    Each entry in `endpoints_data` represents one endpoint (e.g. one of the 9 ExpansionRx endpoints)
    with:
      - `name`: str
      - `y_true`: 1D array
      - `groups`: list[str] of test Murcko scaffolds (shared across endpoints -> shared cluster draw!)
      - `preds_by_seed`: dict[seed_str -> {"narrow_ctrl", "narrow_qm", "wide_ctrl", "wide_qm"}]

    For every bootstrap draw `b`, samples `n_clusters` Murcko scaffolds with replacement from the
    shared test scaffold pool, evaluates each endpoint's RAE for all 4 arms and every seed on the
    EXACT same resampled molecules, averages across endpoints (MA-RAE), and computes:
      - per-seed `delta_narrow`, `delta_wide`, `interaction = delta_narrow - delta_wide`
      - multi-seed mean `delta_narrow`, `delta_wide`, `interaction`
    with 95% CIs and Phipson–Smyth nonzero two-sided p-values (`>= 2 / (B_valid + 1)`).
    """
    if not endpoints_data:
        raise ValueError("endpoints_data must be non-empty")

    seed_keys = sorted(
        endpoints_data[0]["preds_by_seed"].keys(),
        key=lambda x: int(x) if x.isdigit() else x,
    )
    all_clusters = sorted({str(g) for ep in endpoints_data for g in ep["groups"]})
    c2id = {c: i for i, c in enumerate(all_clusters)}
    n_clusters = len(all_clusters)

    ep_pre: list[dict[str, Any]] = []
    for ep in endpoints_data:
        yt = np.asarray(ep["y_true"], dtype=np.float64).ravel()
        gmap: dict[int, list[int]] = defaultdict(list)
        for idx, g in enumerate(ep["groups"]):
            gmap[c2id[str(g)]].append(idx)
        cmap = {cid: np.array(idxs, dtype=np.int64) for cid, idxs in gmap.items()}
        pbs: dict[str, dict[str, np.ndarray]] = {}
        for sk in seed_keys:
            d = ep["preds_by_seed"][sk]
            pbs[sk] = {
                arm: np.asarray(d[arm], dtype=np.float64).ravel()
                for arm in ("narrow_ctrl", "narrow_qm", "wide_ctrl", "wide_qm")
            }
        ep_pre.append({"name": str(ep["name"]), "y_true": yt, "cmap": cmap, "preds": pbs})

    def _eval_ma_rae(drawn_clusters: np.ndarray | None) -> dict[str, tuple[float, float, float]] | None:
        out_seed: dict[str, tuple[float, float, float]] = {}
        # Build indices per endpoint once
        ep_idxs: list[np.ndarray] = []
        for ep in ep_pre:
            if drawn_clusters is None:
                ep_idxs.append(np.arange(len(ep["y_true"]), dtype=np.int64))
            else:
                parts = [ep["cmap"][int(c)] for c in drawn_clusters if int(c) in ep["cmap"]]
                if not parts:
                    return None
                ep_idxs.append(np.concatenate(parts))

        for sk in seed_keys:
            dn_list: list[float] = []
            dw_list: list[float] = []
            for ep, idx in zip(ep_pre, ep_idxs, strict=True):
                yt = ep["y_true"][idx]
                denom = float(np.mean(np.abs(yt - np.mean(yt))))
                if denom < 1e-12:
                    return None
                p = ep["preds"][sk]
                rae_nc = float(np.mean(np.abs(yt - p["narrow_ctrl"][idx]))) / denom
                rae_nq = float(np.mean(np.abs(yt - p["narrow_qm"][idx]))) / denom
                rae_wc = float(np.mean(np.abs(yt - p["wide_ctrl"][idx]))) / denom
                rae_wq = float(np.mean(np.abs(yt - p["wide_qm"][idx]))) / denom
                dn_list.append(rae_nq - rae_nc)
                dw_list.append(rae_wq - rae_wc)
            dn_m = float(np.mean(dn_list))
            dw_m = float(np.mean(dw_list))
            out_seed[sk] = (dn_m, dw_m, dn_m - dw_m)
        return out_seed

    point = _eval_ma_rae(None)
    if point is None:
        raise ValueError("Degenerate endpoint labels in point estimate")

    rng = np.random.default_rng(seed)
    boot_per_seed: dict[str, list[tuple[float, float, float]]] = {sk: [] for sk in seed_keys}
    boot_mean: list[tuple[float, float, float]] = []
    n_dropped = 0

    for _ in range(n_boot):
        drawn = rng.integers(0, n_clusters, size=n_clusters)
        res = _eval_ma_rae(drawn)
        if res is None:
            n_dropped += 1
            continue
        for sk in seed_keys:
            boot_per_seed[sk].append(res[sk])
        boot_mean.append(
            (
                float(np.mean([res[sk][0] for sk in seed_keys])),
                float(np.mean([res[sk][1] for sk in seed_keys])),
                float(np.mean([res[sk][2] for sk in seed_keys])),
            )
        )

    n_valid = len(boot_mean)

    def _summarize_vec(pt_val: float, samples: list[float]) -> dict[str, Any]:
        if not samples:
            return {"point": round(pt_val, 6), "ci95": None, "p_two_sided": 1.0, "p_floor": round(2.0 / (n_boot + 1), 6)}
        arr = np.asarray(samples, dtype=np.float64)
        lo, hi = [float(x) for x in np.percentile(arr, [2.5, 97.5])]
        k_pos = int(np.sum(arr > 0.0))
        k_neg = int(np.sum(arr < 0.0))
        k_zero = int(np.sum(arr == 0.0))
        p_pos = (k_neg + 0.5 * k_zero + 1.0) / (len(arr) + 1.0)
        p_neg = (k_pos + 0.5 * k_zero + 1.0) / (len(arr) + 1.0)
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        return {
            "point": round(pt_val, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "p_two_sided": round(p_two, 6),
            "p_floor": round(2.0 / (len(arr) + 1.0), 6),
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }

    per_seed_out: dict[str, Any] = {}
    for sk in seed_keys:
        bs = boot_per_seed[sk]
        per_seed_out[sk] = {
            "delta_narrow": _summarize_vec(point[sk][0], [x[0] for x in bs]),
            "delta_wide": _summarize_vec(point[sk][1], [x[1] for x in bs]),
            "interaction": _summarize_vec(point[sk][2], [x[2] for x in bs]),
        }

    pt_mean_dn = float(np.mean([point[sk][0] for sk in seed_keys]))
    pt_mean_dw = float(np.mean([point[sk][1] for sk in seed_keys]))
    pt_mean_int = float(np.mean([point[sk][2] for sk in seed_keys]))

    seed_ints = [point[sk][2] for sk in seed_keys]
    all_pos = all(x > 0.0 for x in seed_ints)
    all_neg = all(x < 0.0 for x in seed_ints)
    mean_inter_stat = _summarize_vec(pt_mean_int, [x[2] for x in boot_mean])
    ci_lb_pos = bool(mean_inter_stat["ci95"] is not None and mean_inter_stat["ci95"][0] > 0.0)

    decision = (
        "consistent_with_capacity_crowding_in_tested_setup"
        if (len(seed_keys) >= 3 and all_pos and ci_lb_pos)
        else "restrict_negative_transfer_to_observed_conditions"
    )

    return {
        "n_endpoints": len(ep_pre),
        "n_clusters": int(n_clusters),
        "small_cluster_warning": bool(n_clusters < 20),
        "n_seeds": len(seed_keys),
        "seeds": seed_keys,
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped),
        "valid_frac": round(n_valid / float(n_boot), 6),
        "per_seed_cluster_bootstrap": per_seed_out,
        "multi_seed_mean_cluster_bootstrap": {
            "delta_narrow": _summarize_vec(pt_mean_dn, [x[0] for x in boot_mean]),
            "delta_wide": _summarize_vec(pt_mean_dw, [x[1] for x in boot_mean]),
            "interaction": mean_inter_stat,
            "seed_interaction_sd_ddof1": round(float(np.std(seed_ints, ddof=1)), 6) if len(seed_ints) > 1 else 0.0,
            "all_seeds_agree_direction": bool(all_pos or all_neg),
            "all_seeds_positive_interaction": bool(all_pos),
        },
        "protocol_decision": decision,
    }


def size_controlled_probe_r2(
    Z: np.ndarray,
    Y: np.ndarray,
    size_feats: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute raw 5-fold RidgeCV probe R^2 AND size-controlled probe R^2 where targets `Y`
    are residualized against `size_feats` (`[log(1 + N_heavy), MW]`) STRICTLY inside each
    training fold (zero test leakage). Quantifies physical signal beyond molecular size.
    """
    X = np.nan_to_num(np.asarray(Z, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e6, 1e6)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    S = np.asarray(size_feats, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    n, n_targets = Y2.shape

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    alphas = np.logspace(-2, 5, 15)

    oof_raw = np.zeros_like(Y2)
    oof_size_only = np.zeros_like(Y2)
    oof_resid_true = np.zeros_like(Y2)
    oof_resid_pred = np.zeros_like(Y2)

    for tr, va in kf.split(X):
        sc_x = StandardScaler().fit(X[tr])
        sc_x.scale_ = np.where(sc_x.scale_ < 1e-6, 1.0, sc_x.scale_)
        Xtr = np.clip(sc_x.transform(X[tr]), -10.0, 10.0)
        Xva = np.clip(sc_x.transform(X[va]), -10.0, 10.0)

        sc_s = StandardScaler().fit(S[tr])
        sc_s.scale_ = np.where(sc_s.scale_ < 1e-6, 1.0, sc_s.scale_)
        Str = sc_s.transform(S[tr])
        Sva = sc_s.transform(S[va])

        D_tr = np.hstack([np.ones((len(tr), 1)), Str])
        D_va = np.hstack([np.ones((len(va), 1)), Sva])
        coef, *_ = np.linalg.lstsq(D_tr, Y2[tr], rcond=None)
        Yhat_s_tr = D_tr @ coef
        Yhat_s_va = D_va @ coef
        oof_size_only[va] = Yhat_s_va

        R_tr = Y2[tr] - Yhat_s_tr
        R_va = Y2[va] - Yhat_s_va
        oof_resid_true[va] = R_va

        pred_r = RidgeCV(alphas=alphas).fit(Xtr, Y2[tr]).predict(Xva)
        pred_res = RidgeCV(alphas=alphas).fit(Xtr, R_tr).predict(Xva)
        oof_raw[va] = pred_r[:, None] if pred_r.ndim == 1 else pred_r
        oof_resid_pred[va] = pred_res[:, None] if pred_res.ndim == 1 else pred_res

    raw_r2s = [max(-1.0, float(r2_score(Y2[:, j], oof_raw[:, j]))) for j in range(n_targets)]
    size_r2s = [max(-1.0, float(r2_score(Y2[:, j], oof_size_only[:, j]))) for j in range(n_targets)]
    resid_r2s = [
        max(-1.0, float(r2_score(oof_resid_true[:, j], oof_resid_pred[:, j])))
        if float(np.var(oof_resid_true[:, j])) > 1e-12
        else 0.0
        for j in range(n_targets)
    ]

    return {
        "n_samples": int(n),
        "n_targets": int(n_targets),
        "mean_raw_r2": round(float(np.mean(raw_r2s)), 5),
        "mean_size_only_r2": round(float(np.mean(size_r2s)), 5),
        "mean_size_controlled_resid_r2": round(float(np.mean(resid_r2s)), 5),
        "per_target_raw_r2": [round(x, 5) for x in raw_r2s],
        "per_target_size_only_r2": [round(x, 5) for x in size_r2s],
        "per_target_size_controlled_r2": [round(x, 5) for x in resid_r2s],
    }


# ---------------------------------------------------------------------------
# 2. Existing Single-Seed Re-Aggregation (Mac-Ready)
# ---------------------------------------------------------------------------


def audit_existing_a2_results(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Re-aggregate existing single-seed `runs/exp_rev_a2_capacity_crowding/results.json`
    with exact interaction statistics and explicit single-seed caveats (runs on Mac).
    """
    a2_p = REPO_ROOT / "runs" / "exp_rev_a2_capacity_crowding" / "results.json"
    a2 = json.loads(a2_p.read_text())
    arms = a2["arms"]

    rec_full = {
        "1701": {
            "W256_Ctrl": arms["W256_Ctrl"]["admet_full"]["openadmet-expansionrx"],
            "W256_QM12": arms["W256_QM12"]["admet_full"]["openadmet-expansionrx"],
            "W1024_Ctrl": arms["W1024_Ctrl"]["admet_full"]["openadmet-expansionrx"],
            "W1024_QM12": arms["W1024_QM12"]["admet_full"]["openadmet-expansionrx"],
        }
    }
    rec_prefix256 = {
        "1701": {
            "W256_Ctrl": arms["W256_Ctrl"]["admet_256"]["openadmet-expansionrx"],
            "W256_QM12": arms["W256_QM12"]["admet_256"]["openadmet-expansionrx"],
            "W1024_Ctrl": arms["W1024_Ctrl"]["admet_256"]["openadmet-expansionrx"],
            "W1024_QM12": arms["W1024_QM12"]["admet_256"]["openadmet-expansionrx"],
        }
    }

    summary = {
        "mode": "existing_single_seed_audit_only",
        "source_json": "runs/exp_rev_a2_capacity_crowding/results.json",
        "interaction_full_width": compute_width_qm_interaction(rec_full),
        "interaction_matched_prefix256": compute_width_qm_interaction(rec_prefix256),
        "probe_deltas_seed1701": {
            f"W{w}": {
                "delta_qm8_full": round(arms[f"W{w}_QM12"]["qm_mean8_full"] - arms[f"W{w}_Ctrl"]["qm_mean8_full"], 5),
                "delta_pm6_full": round(arms[f"W{w}_QM12"]["pm6_full"] - arms[f"W{w}_Ctrl"]["pm6_full"], 5),
                "delta_sym_full": round(arms[f"W{w}_QM12"]["sym_full"] - arms[f"W{w}_Ctrl"]["sym_full"], 5),
            }
            for w in (256, 512, 1024)
        },
        "planned_wsl2_replication": {
            "primary_widths": list(PRIMARY_WIDTHS),
            "additional_seeds": [42, 2026],
            "n_new_training_runs_primary": 8,
            "optional_w512_runs": 4,
            "budget_fallback_policy": (
                "If GPU budget is constrained, retain this single-seed result transparently "
                "and restrict capacity-crowding claims to observational single-seed evidence."
            ),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_all_finite_json(summary, "qm_width_existing_audit")
    (out_dir / "existing_single_seed_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# 3. Full WSL2 Multi-Seed Training & Evaluation Pipeline (Matching A2 Recipe)
# ---------------------------------------------------------------------------


def _train_arm_seeded(
    *,
    arm_name: str,
    d_h: int,
    mrl_dims: tuple[int, ...],
    smis_tr: list[str],
    y_teachers: list[np.ndarray],
    aux_qm12: np.ndarray | None,
    w_qm: float,
    epochs: int,
    seed: int,
    device: Any,
    ckpt_path: Path,
) -> tuple[Any, float]:
    """Train one arm matching `scripts/exp_rev_a2_capacity_crowding.py` with explicit `seed`.

    Unlike the original A2 `_train_arm` (which hardcoded seed=1701), this properly seeds
    PyTorch CPU/CUDA, NumPy, and DataLoader shuffling with `seed` so seeds 42 and 2026 are
    genuinely independent training runs.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from baby_chemeleon.arch import build_mp_and_agg
    from baby_chemeleon.distill import DistillConfig, MultiTeacherDistillStudent, _compute_distill_loss
    from scripts.exp_step4_3d_shape_intervention import _DistillDS, _collate
    from scripts.exp_step4_iso_param_banks import _load_ckpt_student

    t_dims = [y.shape[1] for y in y_teachers]
    if ckpt_path.exists():
        print(f"  [cached ckpt] {ckpt_path}", flush=True)
        return _load_ckpt_student(ckpt_path, d_h, t_dims, mrl_dims, device), 0.0

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    ds = _DistillDS(smis_tr, y_teachers, aux_qm12)
    bs = 512 if d_h <= 512 else 256
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    dl = DataLoader(
        ds,
        batch_size=bs,
        shuffle=True,
        generator=dl_gen,
        collate_fn=_collate,
        num_workers=6,
        pin_memory=True,
        persistent_workers=True,
    )

    mp, agg, _ = build_mp_and_agg(d_h=d_h, depth=6, mp_type="jk_dmpnn", agg_type="pna_log", activation="leakyrelu")
    student = MultiTeacherDistillStudent(mp, agg, t_dims, mrl_dims).to(device)
    aux_heads = None
    params_opt = list(student.parameters())
    if aux_qm12 is not None and w_qm > 0.0:
        aux_heads = nn.ModuleList([nn.Linear(m, aux_qm12.shape[1]) for m in mrl_dims]).to(device)
        params_opt += list(aux_heads.parameters())

    cfg = DistillConfig(d_h=d_h, depth=6, mrl_dims=mrl_dims, w_mse=1.0, w_cos=0.5, w_var=0.0, w_cov=0.005, w_rel=0.1)
    lr = 1.2e-3 if d_h <= 512 else 8.0e-4
    opt = torch.optim.AdamW(params_opt, lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(dl)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int, ws: int = warmup_steps, ts: int = total_steps) -> float:
        if step < ws:
            return float(step + 1) / float(ws)
        prog = (step - ws) / max(1, ts - ws)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    t0 = time.perf_counter()

    for ep_i in range(epochs):
        student.train()
        if aux_heads is not None:
            aux_heads.train()
        ep_loss = 0.0
        ep_qm = 0.0
        n_b = 0
        for bmg, ys, ay in dl:
            bmg.to(device)
            ys = [t.to(device, non_blocking=True) for t in ys]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z_full, preds = student(bmg)
                loss, _ = _compute_distill_loss(z_full, preds, ys, cfg, mrl_dims=mrl_dims)
                qm_l_val = 0.0
                if aux_heads is not None and ay is not None:
                    ay_d = ay.to(device, non_blocking=True).float()
                    valid_rows = torch.isfinite(ay_d).all(dim=1)
                    if int(valid_rows.sum()) >= 4:
                        ay_v = ay_d[valid_rows]
                        qm_l = torch.zeros((), device=device)
                        for m_dim, head in zip(mrl_dims, aux_heads, strict=True):
                            pred_v = head(z_full[valid_rows, :m_dim]).float()
                            sl1 = F.smooth_l1_loss(pred_v, ay_v)
                            cos = (1.0 - F.cosine_similarity(pred_v, ay_v, dim=-1)).mean()
                            qm_l = qm_l + (sl1 + 0.25 * cos)
                        qm_l = qm_l / float(len(mrl_dims))
                        loss = loss + w_qm * qm_l
                        qm_l_val = float(qm_l.detach().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_opt, 5.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach().item())
            ep_qm += qm_l_val
            n_b += 1
        if (ep_i + 1) in (1, 10, epochs):
            print(
                f"  [{arm_name}] ep {ep_i+1:2d}/{epochs} | loss={ep_loss/max(1,n_b):.4f} | "
                f"qm={ep_qm/max(1,n_b):.4f} | {(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"mp_state": student.mp.state_dict(), "agg_state": student.agg.state_dict(), "seed": int(seed), "d_h": int(d_h)},
        ckpt_path,
    )
    return student, train_s


def run_wsl2_multiseed_replication(
    *,
    out_dir: Path = OUT_DIR,
    widths: tuple[int, ...] = PRIMARY_WIDTHS,
    seeds: tuple[int, ...] = (42, 2026),
    epochs: int = 25,
    n_boot: int = 5000,
    eval_all_openadmet: bool = True,
    plan_only: bool = False,
) -> dict[str, Any]:
    """Full WSL2 training & evaluation for P4-B multi-seed width scaling + size-controlled probes.

    Matches `scripts/exp_rev_a2_capacity_crowding.py` exactly on corpus, masking, HPs, and
    evaluation suites, combines newly trained seeds `(42, 2026)` with existing seed `1701`,
    evaluates both native full width `[:d_h]` and matched prefix `[:256]`, runs size-controlled
    physical probes (`size_controlled_probe_r2`) + reference baselines (`size_only`, `RDKit2D`,
    `Random JK-PNA`), and computes the 3-seed interaction statistic + `B=5,000` cluster bootstrap CI.
    """
    import torch

    from baby_chemeleon.arch import build_mp_and_agg
    from baby_chemeleon.benchmarks import load_benchmark_suite
    from baby_chemeleon.distill import MultiTeacherDistillStudent
    from baby_chemeleon.tabular_eval import _compute_rdkit2d, resolve_default_weights

    # Ensure repo root is on sys.path for `scripts.*` imports
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.exp_chembl3d_joint_240k import _standardize_fit_on_valid
    from scripts.exp_chembl3d_qm_water_audit import QM12_NAMES, _ik14
    from scripts.exp_step4_3d_shape_intervention import (
        _encode_student,
        _eval_tabpfn,
        _load_bradley_smiles,
        _mol_symmetry,
        _rankme,
    )
    from scripts.exp_step4_iso_param_banks import _load_ckpt_student

    t0_all = time.perf_counter()
    distill_dir = REPO_ROOT / "data" / "distill_200k"
    c3d_tr_p = REPO_ROOT / "runs" / "exp_chembl3d_qm_water_audit" / "chembl3d_train50k_qm12.npz"
    chem_c3d_p = REPO_ROOT / "runs" / "exp_chembl3d_joint_240k" / "chemeleon2048_chembl3d50k.npy"
    if not distill_dir.exists() or not c3d_tr_p.exists() or not chem_c3d_p.exists():
        raise FileNotFoundError(
            "100k joint training data not materialized locally; execute on WSL2 compute host "
            "(or pass --audit-existing-only on Mac)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpts"
    pred_dir = out_dir / "preds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Plan manifest
    plan_runs = []
    for sd in seeds:
        for w in widths:
            mrl = (64, 128, 256) if w == 256 else ((64, 128, 256, 512) if w == 512 else (64, 128, 256, 512, 1024))
            for w_qm, suffix in [(0.0, "Ctrl"), (0.50, "QM12")]:
                plan_runs.append(
                    {
                        "arm_name": f"W{w}_{suffix}_s{sd}",
                        "d_h": int(w),
                        "mrl_dims": list(mrl),
                        "w_qm": float(w_qm),
                        "seed": int(sd),
                        "epochs": int(epochs),
                        "ckpt_path": str(ckpt_dir / f"W{w}_{suffix}_s{sd}.pt"),
                    }
                )
    if plan_only:
        plan_payload = {
            "status": "plan_only",
            "device_detected": "cuda" if torch.cuda.is_available() else "cpu",
            "n_runs": len(plan_runs),
            "runs": plan_runs,
        }
        assert_all_finite_json(plan_payload, "qm_width_plan")
        (out_dir / "replication_plan.json").write_text(json.dumps(plan_payload, indent=2) + "\n")
        return plan_payload

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()

    # ------------------------------------------------------------------
    # 1. Assemble EXACT 100k zero-leak joint corpus matching A2 (50k 4T + 49,985 ChEMBL3D)
    # ------------------------------------------------------------------
    smis_200k = [s.strip() for s in (distill_dir / "smiles.txt").read_text().splitlines() if s.strip()]
    rng_d = np.random.default_rng(1701)  # Fixed corpus split identical to A2 seed 1701!
    perm = np.arange(len(smis_200k), dtype=np.int64)
    rng_d.shuffle(perm)
    n_val = int(round(len(smis_200k) * 0.05))
    val_idx = np.sort(perm[:n_val])
    tr_idx_50k = np.sort(perm[n_val : n_val + 50000])

    val_ik14 = {ik for i in val_idx[:4000] if (ik := _ik14(smis_200k[int(i)])) is not None}
    c3d_tr_z = np.load(c3d_tr_p, allow_pickle=True)
    c3d_smis_raw = c3d_tr_z["smiles"].tolist()
    c3d_qm12_raw = c3d_tr_z["feat"].astype(np.float32)
    keep_c3d = [i for i, s in enumerate(c3d_smis_raw) if _ik14(s) not in val_ik14]
    c3d_smis = [c3d_smis_raw[i] for i in keep_c3d]
    c3d_qm12 = c3d_qm12_raw[keep_c3d]

    chem_c3d = np.load(chem_c3d_p).astype(np.float32)
    assert len(chem_c3d) == len(c3d_smis), f"ChEMBL3D mismatch: {len(chem_c3d)} vs {len(c3d_smis)}"

    n_d, n_c = len(tr_idx_50k), len(c3d_smis)
    n_tot = n_d + n_c
    smis_joint = [smis_200k[int(i)] for i in tr_idx_50k] + c3d_smis
    is_d = np.zeros(n_tot, dtype=bool)
    is_d[:n_d] = True

    chem_d = np.asarray(np.load(distill_dir / "teacher_chemeleon2048.npy", mmap_mode="r")[tr_idx_50k], dtype=np.float32)
    y_chem = _standardize_fit_on_valid(np.vstack([chem_d, chem_c3d]), np.ones(n_tot, dtype=bool))
    del chem_d, chem_c3d

    y_teachers: list[np.ndarray] = [y_chem]
    for tname, tf in [
        ("minimol", distill_dir / "teacher_minimol512.npy"),
        ("monroe", distill_dir / "teacher_monroe720.npy"),
        ("mordred", distill_dir / "teacher_mordred1592.npy"),
    ]:
        arr_d = np.asarray(np.load(tf, mmap_mode="r")[tr_idx_50k], dtype=np.float32)
        if tname == "mordred":
            arr_d = np.clip(np.nan_to_num(arr_d, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
        full = np.full((n_tot, arr_d.shape[1]), np.nan, dtype=np.float32)
        full[:n_d] = arr_d
        y_teachers.append(_standardize_fit_on_valid(full, is_d))
        del arr_d, full

    qm_full = np.full((n_tot, 12), np.nan, dtype=np.float32)
    qm_full[n_d:] = c3d_qm12
    y_qm12 = _standardize_fit_on_valid(qm_full, ~is_d)
    del qm_full
    gc.collect()
    t_dims = [y.shape[1] for y in y_teachers]
    print(f"[P4-B] Assembled 100k zero-leak corpus: N={n_tot:,} (50k 4T + {n_c:,} ChEMBL3D)", flush=True)

    # ------------------------------------------------------------------
    # 2. Load Physical Probes + Size Matrices + Blind OpenADMET Suites
    # ------------------------------------------------------------------
    c3d_te_z = np.load(REPO_ROOT / "runs/exp_chembl3d_qm_water_audit/chembl3d_test3k_qm12.npz", allow_pickle=True)
    qm_te_smis = c3d_te_z["smiles"].tolist()
    Y_qm_te = c3d_te_z["feat"].astype(np.float64)
    S_qm_te = compute_size_features(qm_te_smis)["size_matrix"]

    pm6_val_idx = val_idx[:4000]
    pm6_arr = np.asarray(np.load(distill_dir / "teacher_monroe_pm6_64.npy", mmap_mode="r")[pm6_val_idx], dtype=np.float32)
    ok_pm6 = np.isfinite(pm6_arr).all(axis=1)
    pm6_smis = [smis_200k[int(i)] for i in pm6_val_idx[ok_pm6]]
    Y_pm6 = pm6_arr[ok_pm6].astype(np.float64)
    Y_pm6 = Y_pm6[:, Y_pm6.std(axis=0) > 1e-6]
    S_pm6 = compute_size_features(pm6_smis)["size_matrix"]

    sym_smis = _load_bradley_smiles()
    y_sym = np.array([_mol_symmetry(s) for s in sym_smis], dtype=np.float64)
    S_sym = compute_size_features(sym_smis)["size_matrix"]

    bench_dir = REPO_ROOT / "data" / "benchmarks"
    suite_specs = [("openadmet-expansionrx", "openadmet-expansionrx", "rae")]
    if eval_all_openadmet:
        suite_specs.extend(
            [
                ("openadmet-pxr", "openadmet-pxr", "mae"),
                ("openadmet-cyp", "openadmet-cyp-inh", "mae"),
                ("openadmet-cyp", "openadmet-cyp-tdi", "pr_auc"),
            ]
        )
    suites_data = []
    for load_k, sname, mkey in suite_specs:
        eps = [e for e in load_benchmark_suite(load_k, bench_dir) if e.suite == sname]
        uniq, sn = [], set()
        for ep in eps:
            for s in ep.smiles_train + ep.smiles_test:
                if s not in sn:
                    sn.add(s)
                    uniq.append(s)
        suites_data.append((sname, mkey, eps, uniq, {s: i for i, s in enumerate(uniq)}))

    # ------------------------------------------------------------------
    # 3. Physical Probe Reference Baselines (size_only, RDKit2D, Random JK-PNA)
    # ------------------------------------------------------------------
    print("[P4-B] Evaluating physical probe reference baselines (size_only, RDKit2D, Random JK-PNA)...", flush=True)
    probe_baselines: dict[str, Any] = {}

    def _eval_physical_probes(Z_qm: np.ndarray, Z_pm6: np.ndarray, Z_sym: np.ndarray) -> dict[str, Any]:
        p_qm = size_controlled_probe_r2(Z_qm, Y_qm_te, S_qm_te, n_splits=5, seed=42)
        p_pm6 = size_controlled_probe_r2(Z_pm6, Y_pm6, S_pm6, n_splits=5, seed=42)
        p_sym = size_controlled_probe_r2(Z_sym, y_sym, S_sym, n_splits=5, seed=42)
        qm_raw_map = {n: p_qm["per_target_raw_r2"][i] for i, n in enumerate(QM12_NAMES)}
        qm_res_map = {n: p_qm["per_target_size_controlled_r2"][i] for i, n in enumerate(QM12_NAMES)}
        return {
            "qm_mean8_raw": round(float(np.mean(p_qm["per_target_raw_r2"][:8])), 5),
            "qm_mean8_size_ctrl": round(float(np.mean(p_qm["per_target_size_controlled_r2"][:8])), 5),
            "qm_size_only_mean8": round(float(np.mean(p_qm["per_target_size_only_r2"][:8])), 5),
            "qm_size_only_mean12": round(float(p_qm["mean_size_only_r2"]), 5),
            "qm_pbf_raw": qm_raw_map["PBF"],
            "qm_pbf_size_ctrl": qm_res_map["PBF"],
            "qm_imhb_raw": qm_raw_map["IMHB_count"],
            "qm_imhb_size_ctrl": qm_res_map["IMHB_count"],
            "pm6_raw": p_pm6["mean_raw_r2"],
            "pm6_size_ctrl": p_pm6["mean_size_controlled_resid_r2"],
            "pm6_size_only": p_pm6["mean_size_only_r2"],
            "sym_raw": p_sym["mean_raw_r2"],
            "sym_size_ctrl": p_sym["mean_size_controlled_resid_r2"],
            "sym_size_only": p_sym["mean_size_only_r2"],
        }

    probe_baselines["size_only"] = _eval_physical_probes(S_qm_te, S_pm6, S_sym)
    probe_baselines["RDKit2D"] = _eval_physical_probes(
        _compute_rdkit2d(qm_te_smis).astype(np.float32),
        _compute_rdkit2d(pm6_smis).astype(np.float32),
        _compute_rdkit2d(sym_smis).astype(np.float32),
    )
    for rw in sorted(set(widths)):
        torch.manual_seed(1701)
        mrl_r = (64, 128, 256) if rw == 256 else ((64, 128, 256, 512) if rw == 512 else (64, 128, 256, 512, 1024))
        mp_r, agg_r, _ = build_mp_and_agg(d_h=rw, depth=6, mp_type="jk_dmpnn", agg_type="pna_log", activation="leakyrelu")
        st_r = MultiTeacherDistillStudent(mp_r, agg_r, t_dims, mrl_r).to(device)
        probe_baselines[f"Random_JKPNA_{rw}"] = _eval_physical_probes(
            _encode_student(st_r, qm_te_smis, device),
            _encode_student(st_r, pm6_smis, device),
            _encode_student(st_r, sym_smis, device),
        )
        del st_r
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Evaluate All Arms Across Seeds (existing 1701 + newly trained seeds 42, 2026)
    # ------------------------------------------------------------------
    a2_dir = REPO_ROOT / "runs" / "exp_rev_a2_capacity_crowding"
    all_seeds = sorted(set((1701,) + tuple(seeds)))
    arm_results: dict[str, Any] = {}
    preds_full_by_seed_arm: dict[str, dict[str, dict[str, np.ndarray]]] = defaultdict(dict)
    preds_256_by_seed_arm: dict[str, dict[str, dict[str, np.ndarray]]] = defaultdict(dict)

    def _score_openadmet_from_pmap(pmap: dict[str, np.ndarray]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for sn, mkey, eps, _, _ in suites_data:
            vals = []
            for ep in eps:
                yp = pmap[f"{sn}__{ep.name}"]
                if mkey == "rae":
                    vals.append(compute_metric_safe(ep.y_test, yp, "rae"))
                elif mkey == "mae":
                    vals.append(compute_metric_safe(ep.y_test, yp, "mae"))
                elif mkey == "pr_auc":
                    vals.append(float(average_precision_score(ep.y_test, yp)))
            scores[sn] = round(float(np.mean(vals)), 5)
        return scores

    for sd in all_seeds:
        sd_str = str(sd)
        for w in widths:
            mrl = (64, 128, 256) if w == 256 else ((64, 128, 256, 512) if w == 512 else (64, 128, 256, 512, 1024))
            for w_qm, suffix in [(0.0, "Ctrl"), (0.50, "QM12")]:
                base_arm = f"W{w}_{suffix}"
                arm_name = f"{base_arm}_s{sd}"
                is_existing_1701 = sd == 1701 and (a2_dir / "ckpts" / f"{base_arm}.pt").exists()

                if is_existing_1701:
                    ckpt_p = a2_dir / "ckpts" / f"{base_arm}.pt"
                    print(f"[P4-B] Loading existing seed-1701 checkpoint {ckpt_p}", flush=True)
                    student = _load_ckpt_student(ckpt_p, w, t_dims, mrl, device)
                    train_s = 0.0
                    arm_pred_dir = a2_dir / "preds"
                    pred_prefix = base_arm
                else:
                    ckpt_p = ckpt_dir / f"{arm_name}.pt"
                    student, train_s = _train_arm_seeded(
                        arm_name=arm_name,
                        d_h=w,
                        mrl_dims=mrl,
                        smis_tr=smis_joint,
                        y_teachers=y_teachers,
                        aux_qm12=y_qm12 if w_qm > 0 else None,
                        w_qm=w_qm,
                        epochs=epochs,
                        seed=sd,
                        device=device,
                        ckpt_path=ckpt_p,
                    )
                    arm_pred_dir = pred_dir
                    pred_prefix = arm_name

                n_params = sum(p.numel() for p in student.mp.parameters()) + sum(p.numel() for p in student.agg.parameters())

                # Physical probes (raw + size-controlled!) at BOTH full [:w] and matched [:256]
                Z_qm = _encode_student(student, qm_te_smis, device)
                Z_pm6 = _encode_student(student, pm6_smis, device)
                Z_sym = _encode_student(student, sym_smis, device)
                probes_full = _eval_physical_probes(Z_qm, Z_pm6, Z_sym)
                probes_256 = (
                    probes_full
                    if w == 256
                    else _eval_physical_probes(Z_qm[:, :256], Z_pm6[:, :256], Z_sym[:, :256])
                )
                rm_full = _rankme(Z_qm)
                rm_256 = _rankme(Z_qm[:, :256])

                # OpenADMET evaluations at [:w], [:256], [:64]
                Z_by_suite = {sn: _encode_student(student, uq, device) for sn, _, _, uq, _ in suites_data}
                del student
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                def _eval_or_load_slice(sl_dim: int, tag: str) -> tuple[dict[str, float], dict[str, np.ndarray]]:
                    cpath = arm_pred_dir / f"{pred_prefix}_{tag}.npz"
                    if cpath.exists():
                        pz = np.load(cpath)
                        pmap = {k: pz[k] for k in pz.files}
                        # Ensure all requested suites exist in cache
                        needed = {f"{sn}__{ep.name}" for sn, _, eps, _, _ in suites_data for ep in eps}
                        if needed.issubset(pmap.keys()):
                            return _score_openadmet_from_pmap(pmap), pmap
                    pmap = {}
                    for sn, _, eps, _, s2i in suites_data:
                        Z = Z_by_suite[sn][:, :sl_dim]
                        for ep in eps:
                            tri = [s2i[s] for s in ep.smiles_train]
                            tei = [s2i[s] for s in ep.smiles_test]
                            pmap[f"{sn}__{ep.name}"] = _eval_tabpfn(
                                Z[tri], ep.y_train.astype(np.float32), Z[tei], ep.task_type, weights
                            )
                    save_p = pred_dir / f"{arm_name}_{tag}.npz"
                    np.savez_compressed(save_p, **pmap)
                    return _score_openadmet_from_pmap(pmap), pmap

                sc_full, pm_full = _eval_or_load_slice(w, "full")
                sc_256, pm_256 = (sc_full, pm_full) if w == 256 else _eval_or_load_slice(256, "d256")
                sc_64, _ = _eval_or_load_slice(64, "d64")

                preds_full_by_seed_arm[sd_str][base_arm] = pm_full
                preds_256_by_seed_arm[sd_str][base_arm] = pm_256

                arm_results[arm_name] = {
                    "base_arm": base_arm,
                    "seed": int(sd),
                    "d_h": int(w),
                    "w_qm": float(w_qm),
                    "n_params": int(n_params),
                    "train_s": round(train_s, 1),
                    "rankme_full": round(rm_full, 2),
                    "rankme_256": round(rm_256, 2),
                    "probes_full": probes_full,
                    "probes_256": probes_256,
                    "admet_full": sc_full,
                    "admet_256": sc_256,
                    "admet_64": sc_64,
                }
                print(
                    f"[P4-B] {arm_name:16s} | ExpFull={sc_full['openadmet-expansionrx']:.4f} | "
                    f"Exp256={sc_256['openadmet-expansionrx']:.4f} | "
                    f"QM8={probes_full['qm_mean8_raw']:.4f} (sc={probes_full['qm_mean8_size_ctrl']:.4f}) | "
                    f"PM6={probes_full['pm6_raw']:.4f} (sc={probes_full['pm6_size_ctrl']:.4f}) | "
                    f"Sym={probes_full['sym_raw']:.4f} (sc={probes_full['sym_size_ctrl']:.4f})",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # 5. Multi-Seed Width x QM12 Interaction + Paired Cluster Bootstrap (B=5,000)
    # ------------------------------------------------------------------
    exp_eps = suites_data[0][2]
    complete_seeds = [
        str(sd)
        for sd in all_seeds
        if all(f"W{w}_{suf}" in preds_full_by_seed_arm[str(sd)] for w in (256, 1024) for suf in ("Ctrl", "QM12"))
    ]

    interaction_summary: dict[str, Any] = {}
    if complete_seeds:
        for mode_label, p_source, admet_key in [
            ("full_width", preds_full_by_seed_arm, "admet_full"),
            ("matched_prefix256", preds_256_by_seed_arm, "admet_256"),
        ]:
            seed_recs = {
                sd: {
                    "W256_Ctrl": arm_results[f"W256_Ctrl_s{sd}"][admet_key]["openadmet-expansionrx"],
                    "W256_QM12": arm_results[f"W256_QM12_s{sd}"][admet_key]["openadmet-expansionrx"],
                    "W1024_Ctrl": arm_results[f"W1024_Ctrl_s{sd}"][admet_key]["openadmet-expansionrx"],
                    "W1024_QM12": arm_results[f"W1024_QM12_s{sd}"][admet_key]["openadmet-expansionrx"],
                }
                for sd in complete_seeds
            }
            ep_boot_data = []
            for ep in exp_eps:
                ep_key = f"openadmet-expansionrx__{ep.name}"
                ep_boot_data.append(
                    {
                        "name": ep.name,
                        "y_true": np.asarray(ep.y_test, dtype=np.float64),
                        "groups": [murcko_scaffold_safe(s) for s in ep.smiles_test],
                        "preds_by_seed": {
                            sd: {
                                "narrow_ctrl": p_source[sd]["W256_Ctrl"][ep_key],
                                "narrow_qm": p_source[sd]["W256_QM12"][ep_key],
                                "wide_ctrl": p_source[sd]["W1024_Ctrl"][ep_key],
                                "wide_qm": p_source[sd]["W1024_QM12"][ep_key],
                            }
                            for sd in complete_seeds
                        },
                    }
                )
            interaction_summary[mode_label] = {
                "seed_level_interaction": compute_width_qm_interaction(seed_recs, width_narrow=256, width_wide=1024),
                "cluster_bootstrap_interaction": paired_interaction_cluster_bootstrap(
                    ep_boot_data,
                    n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p4b_cluster_boot:{mode_label}"),
                ),
            }

        # Probe deltas aggregated across seeds (per-seed & mean±sd)
        probe_multi_seed: dict[str, Any] = {}
        for w in widths:
            w_recs = {}
            for pkey in (
                "qm_mean8_raw",
                "qm_mean8_size_ctrl",
                "qm_pbf_raw",
                "qm_pbf_size_ctrl",
                "qm_imhb_raw",
                "qm_imhb_size_ctrl",
                "pm6_raw",
                "pm6_size_ctrl",
                "sym_raw",
                "sym_size_ctrl",
            ):
                deltas_sd = [
                    arm_results[f"W{w}_QM12_s{sd}"]["probes_full"][pkey]
                    - arm_results[f"W{w}_Ctrl_s{sd}"]["probes_full"][pkey]
                    for sd in complete_seeds
                    if f"W{w}_QM12_s{sd}" in arm_results and f"W{w}_Ctrl_s{sd}" in arm_results
                ]
                if deltas_sd:
                    w_recs[f"delta_{pkey}"] = {
                        "per_seed": [round(float(x), 5) for x in deltas_sd],
                        "mean": round(float(np.mean(deltas_sd)), 5),
                        "sd_ddof1": round(float(np.std(deltas_sd, ddof=1)), 5) if len(deltas_sd) > 1 else 0.0,
                    }
            probe_multi_seed[f"W{w}"] = w_recs
    else:
        probe_multi_seed = {}

    payload = {
        "mode": "wsl2_multiseed_replication",
        "corpus_note": "100k zero-leak corpus (50k 4T + 49,985 ChEMBL3D with 50% single-teacher masking), 25 epochs, fixed A2 HPs.",
        "widths": list(widths),
        "seeds_evaluated": [int(s) for s in all_seeds],
        "n_boot": int(n_boot),
        "physical_probe_baselines": probe_baselines,
        "arms": arm_results,
        "interaction_expansionrx": interaction_summary,
        "probe_deltas_multiseed": probe_multi_seed,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }
    assert_all_finite_json(payload, "qm_width_results")
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved P4-B multi-seed results to {out_dir / 'results.json'} in {payload['elapsed_s']}s", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper #1 P4-B QM12 Width-Scaling Replication (Issue #16)")
    parser.add_argument("--audit-existing-only", action="store_true", help="Re-aggregate existing seed-1701 A2 results on Mac")
    parser.add_argument("--plan-only", action="store_true", help="Write replication plan manifest without training")
    parser.add_argument("--widths", type=int, nargs="+", default=list(PRIMARY_WIDTHS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--expansionrx-only", action="store_true", help="Skip PXR/CYP and evaluate ExpansionRx-9 + physical probes only")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if args.audit_existing_only:
        res = audit_existing_a2_results(args.out_dir)
        print(json.dumps(res["interaction_full_width"], indent=2))
    else:
        run_wsl2_multiseed_replication(
            out_dir=args.out_dir,
            widths=tuple(args.widths),
            seeds=tuple(args.seeds),
            epochs=args.epochs,
            n_boot=args.n_boot,
            eval_all_openadmet=not args.expansionrx_only,
            plan_only=args.plan_only,
        )


if __name__ == "__main__":
    main()
