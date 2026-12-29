#!/usr/bin/env python3
"""Paper #1 (Chemical Science) — P3 Experiment (GitHub Issue #15):
Direct Verification of Data-Efficient Molecular Property Prediction via
Fixed-Test Low-Label Learning Curves (`N in {32, 64, 128, 256, 512, 1024, full}`).

Guarantees strict experimental hygiene (Protocol Lock §4):
  - Audited splits for External-11: 7 official 2025 ASAP endpoints + 4 TDC binary
    tasks using group-preserving `murcko_split_80_20_grouped` (logging exact diffs vs
    `legacy_murcko_split_80_20`). Also supports secondary `--suite expansionrx`.
  - Paired nested subsets (`S_32 subset S_64 subset ... subset S_full`) across 10
    deterministic SHA-256 draws, identical across all compared representations.
  - Fixed test set across all N; all downstream scalers, imputers, SVDs, and Auto-MRL
    inner CV are fit STRICTLY inside each subset S_N (zero full-pool leakage; extra
    label budget = 0; Auto-MRL falls back deterministically to 512d when infeasible).
  - Pre-locked model roster (no post-hoc cherry-picking):
      * Primary 4: `Baby-Omni_512` (s1701 primary + independent s42/s2026 sensitivity
        on low-N grid), `CheMeleon-2048`, `CheM-190k-RoFE-512` (P2 190k transform),
        `4T-190k-RoFE-512` (P2 190k transform + cached 4T matrices, gracefully logged if
        not yet built).
      * Secondary: `RDKit2D+ECFP4-SVD64`, `Hyb-128`, `Auto-MRL`, `baby-512` (if present).
  - Cross-predictor check (`--cross-predictor` / `--cross-predictor-only`) on the 4
    pre-specified tasks (`ASAP_LogD`, `ASAP_MERS_Mpro`, `TDC_HIA_Hou`, `TDC_ClinTox`)
    comparing `TabPFN-3.5`, `TabICLv2` (plus optional `TabFM`), `LightGBM`, and
    `RidgeCV/LogisticRegression`.
  - Exact pre-specified primary statistics:
      * Low-N (`N in {64, 128, 256}`) per-task signed relative gain + suite macro mean &
        median (`Baby-Omni_512` vs `CheMeleon-2048` and vs `4T-190k-RoFE-512`), Holm M=2
        via joint paired draw + test-panel scaffold cluster bootstrap (`B = 5,000`,
        dropped-draw tracking, Phipson-Smyth nonzero floor `2/(B_valid+1)`).
      * Common-interval normalized AULC over `log2(N)` + censored crossing brackets
        (`[N_lo, N_hi]` or `>max N`, ZERO extrapolation) vs blinded reference target
        (`CheMeleon-2048` full-train).
      * Automated title-decision summary matching Protocol Lock §4.

Outputs under `runs/exp_p1_chemsci/label_efficiency/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_p1_chemsci_audit import (  # noqa: E402
    assert_all_finite_json,
    canonical_smiles_safe,
    compute_metric_safe,
    deterministic_seed_sha256,
    holm_bonferroni,
    legacy_murcko_split_80_20,
    murcko_scaffold_safe,
    murcko_split_80_20_grouped,
    sha256_str_list,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "runs" / "exp_p1_chemsci" / "label_efficiency"
DEFAULT_P2_DIR = REPO_ROOT / "runs" / "exp_p1_chemsci" / "matched_teachers"

DEFAULT_N_GRID = (32, 64, 128, 256, 512, 1024)
PILOT_N_GRID = (64, 256)
LOW_N_GRID = (64, 128, 256)
DEFAULT_N_DRAWS = 10
DEFAULT_N_BOOT = 5000
DEFAULT_ROFE_SEED = 101

PRIMARY_MODELS = (
    "Baby-Omni_512",
    "CheMeleon-2048",
    "CheM-190k-RoFE-512",
    "4T-190k-RoFE-512",
)
SECONDARY_MODELS = (
    "RDKit2D+ECFP4-SVD64",
    "Hyb-128",
    "Auto-MRL",
    "baby-512",
)
OMNI_SENSITIVITY_SEEDS = (
    ("Baby-Omni_512_s42", 42, "runs/distill-omni-v3-jkpna512-s42/export/mp.pt"),
    ("Baby-Omni_512_s2026", 2026, "runs/distill-omni-v3-jkpna512-s2026/export/mp.pt"),
)
CROSS_PREDICTOR_TASKS = ("ASAP_LogD", "ASAP_MERS_Mpro", "TDC_HIA_Hou", "TDC_ClinTox")
DEFAULT_CROSS_PREDICTORS = ("tabpfn35-full", "tabicl2", "lgbm", "linear")

TITLE_DATA_EFFICIENT = (
    "Designing compact representations for data-efficient molecular property "
    "prediction with tabular foundation models"
)
TITLE_FALLBACK = (
    "Designing compact representations for molecular property prediction "
    "with tabular foundation models"
)


@dataclass
class P3Task:
    suite: str
    panel: str
    name: str
    task_type: str  # "regression" or "classification"
    metric: str
    higher_is_better: bool
    smiles_train: list[str]
    y_train: np.ndarray
    smiles_test: list[str]
    y_test: np.ndarray
    split_policy: str
    split_audit: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# 1. Pure Subset-Generation, Preprocessing, P2 Transform, AULC & Crossing
# ---------------------------------------------------------------------------


def _build_nested_order(
    n_train: int,
    y_train: np.ndarray,
    *,
    task_type: str,
    seed: int,
    groups: list[str] | None = None,
    scaffold_balanced: bool = False,
) -> np.ndarray:
    """Create a deterministic permutation of `[0, ..., n_train - 1]` whose prefixes form nested subsets."""
    rng = np.random.default_rng(seed)
    if scaffold_balanced and groups is not None:
        gmap: dict[str, list[int]] = defaultdict(list)
        for i, g in enumerate(groups):
            gmap[str(g)].append(i)
        keys = list(gmap.keys())
        rng.shuffle(keys)
        buckets = []
        for k in keys:
            arr = list(gmap[k])
            rng.shuffle(arr)
            buckets.append(arr)
        order: list[int] = []
        pos = 0
        while len(order) < n_train:
            progressed = False
            for b in buckets:
                if pos < len(b):
                    order.append(b[pos])
                    progressed = True
            if not progressed:
                break
            pos += 1
        return np.asarray(order, dtype=np.int64)

    if task_type == "classification":
        y_int = np.asarray(y_train, dtype=int)
        classes = sorted(np.unique(y_int).tolist())
        if len(classes) >= 2:
            per_cls = []
            for c in classes:
                idx_c = np.flatnonzero(y_int == c)
                rng.shuffle(idx_c)
                per_cls.append(idx_c)
            scored: list[tuple[float, int, int]] = []
            for ci, idx_c in enumerate(per_cls):
                m = len(idx_c)
                for rank, orig_idx in enumerate(idx_c):
                    scored.append(((rank + 0.5) / float(m), ci, int(orig_idx)))
            scored.sort(key=lambda x: (x[0], x[1]))
            return np.asarray([x[2] for x in scored], dtype=np.int64)

    perm = np.arange(n_train, dtype=np.int64)
    rng.shuffle(perm)
    return perm


def generate_paired_nested_subsets(
    n_train: int,
    y_train: np.ndarray,
    *,
    task_name: str,
    task_type: str = "regression",
    n_grid: tuple[int, ...] = DEFAULT_N_GRID,
    n_draws: int = DEFAULT_N_DRAWS,
    min_per_class: int = 2,
    base_seed: int = 2026,
    groups: list[str] | None = None,
    scaffold_balanced: bool = False,
) -> dict[str, Any]:
    """Generate deterministic paired nested training subsets for all feasible N + full-train."""
    y_arr = np.asarray(y_train)
    if len(y_arr) != n_train:
        raise ValueError(f"len(y_train)={len(y_arr)} != n_train={n_train}")

    feasible_ns = sorted({int(n) for n in n_grid if 1 <= int(n) < n_train})
    all_ns = feasible_ns + [int(n_train)]
    draws: list[dict[str, Any]] = []

    for draw_id in range(n_draws):
        sd = deterministic_seed_sha256(
            f"p3_subset:{task_name}:{'scbal' if scaffold_balanced else 'std'}:draw{draw_id}",
            base_seed=base_seed,
        )
        order = _build_nested_order(
            n_train,
            y_arr,
            task_type=task_type,
            seed=sd,
            groups=groups,
            scaffold_balanced=scaffold_balanced,
        )
        subsets_for_draw: dict[str, dict[str, Any]] = {}
        for n_val in all_ns:
            idx = np.sort(order[:n_val]) if n_val == n_train else order[:n_val]
            lbl = "full" if n_val == n_train else str(n_val)
            feasible = True
            class_counts: dict[str, int] = {}
            if task_type == "classification":
                uniq, cnts = np.unique(y_arr[idx].astype(int), return_counts=True)
                class_counts = {str(int(u)): int(c) for u, c in zip(uniq, cnts, strict=True)}
                if len(uniq) < 2 or int(np.min(cnts)) < min_per_class:
                    feasible = False
            subsets_for_draw[lbl] = {
                "n_requested": int(n_val),
                "n_actual": int(len(idx)),
                "feasible": bool(feasible),
                "class_counts": class_counts,
                "indices": [int(i) for i in idx.tolist()],
            }
        draws.append({"draw_id": int(draw_id), "seed": int(sd), "subsets": subsets_for_draw})

    manifest_hash = sha256_str_list(
        [f"{d['draw_id']}:{k}:{d['subsets'][k]['indices']}" for d in draws for k in sorted(d["subsets"])]
    )
    return {
        "task_name": task_name,
        "task_type": task_type,
        "n_train_full": int(n_train),
        "n_grid_evaluated": all_ns,
        "n_draws": int(n_draws),
        "scaffold_balanced": bool(scaffold_balanced),
        "min_per_class": int(min_per_class),
        "manifest_sha256": manifest_hash,
        "draws": draws,
    }


def subset_only_auto_mrl_feasible(y_sub: np.ndarray, task_type: str, *, n_splits: int = 5) -> bool:
    """Check whether train-only inner CV is valid on subset `y_sub` without extra label budget."""
    n = len(y_sub)
    if n < max(2 * n_splits, 15):
        return False
    if task_type == "classification":
        uniq, cnts = np.unique(np.asarray(y_sub, dtype=int), return_counts=True)
        if len(uniq) < 2 or int(np.min(cnts)) < n_splits:
            return False
    return True


def _subset_impute_std_clip(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    clip_val: float = 10.0,
    drop_constant: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly train-subset-only median imputation, standardization, and clipping (zero NaN/Inf/warnings)."""
    tr = np.asarray(X_tr, dtype=np.float64).copy()
    te = np.asarray(X_te, dtype=np.float64).copy()
    tr[~np.isfinite(tr)] = np.nan
    te[~np.isfinite(te)] = np.nan

    fin_tr = np.isfinite(tr)
    has_fin = fin_tr.any(axis=0)
    if not np.any(has_fin):
        return (
            np.zeros((tr.shape[0], 1), dtype=np.float32),
            np.zeros((te.shape[0], 1), dtype=np.float32),
        )

    tr = tr[:, has_fin]
    te = te[:, has_fin]
    med = np.nanmedian(tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    nan_tr = np.isnan(tr)
    if np.any(nan_tr):
        tr[nan_tr] = np.broadcast_to(med[None, :], tr.shape)[nan_tr]
    nan_te = np.isnan(te)
    if np.any(nan_te):
        te[nan_te] = np.broadcast_to(med[None, :], te.shape)[nan_te]

    mu = tr.mean(axis=0)
    sd = tr.std(axis=0)
    if drop_constant:
        keep = sd > 1e-8
        if not np.any(keep):
            keep[0] = True
            sd[0] = 1.0
        tr = tr[:, keep]
        te = te[:, keep]
        mu = mu[keep]
        sd = np.where(sd[keep] < 1e-8, 1.0, sd[keep])
    else:
        sd = np.where(sd < 1e-8, 1.0, sd)

    tr_out = np.clip((tr - mu[None, :]) / sd[None, :], -clip_val, clip_val).astype(np.float32)
    te_out = np.clip((te - mu[None, :]) / sd[None, :], -clip_val, clip_val).astype(np.float32)
    return tr_out, te_out


def _subset_build_classical_features(
    Z_rdk_tr: np.ndarray,
    Z_rdk_te: np.ndarray,
    Z_fp_tr: np.ndarray,
    Z_fp_te: np.ndarray,
    *,
    max_svd: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build strictly subset-fit RDKit2D + ECFP4-SVD64 features (zero full-pool leakage)."""
    rd_tr, rd_te = _subset_impute_std_clip(Z_rdk_tr, Z_rdk_te, clip_val=10.0, drop_constant=True)
    fp_tr_raw = np.asarray(Z_fp_tr, dtype=np.float32)
    fp_te_raw = np.asarray(Z_fp_te, dtype=np.float32)
    k_svd = int(min(max_svd, max(1, fp_tr_raw.shape[0] - 1), fp_tr_raw.shape[1]))
    if float(np.abs(fp_tr_raw).sum()) < 1e-12:
        fp_tr = np.zeros((fp_tr_raw.shape[0], k_svd), dtype=np.float32)
        fp_te = np.zeros((fp_te_raw.shape[0], k_svd), dtype=np.float32)
    else:
        svd = TruncatedSVD(n_components=k_svd, random_state=seed).fit(fp_tr_raw)
        fp_tr = svd.transform(fp_tr_raw).astype(np.float32)
        fp_te = svd.transform(fp_te_raw).astype(np.float32)
    return np.hstack([rd_tr, fp_tr]), np.hstack([rd_te, fp_te]), k_svd


def apply_p2_rofe_npz(
    npz_path: Path,
    teacher_blocks: dict[str, np.ndarray],
    *,
    rot_seed: int | None = DEFAULT_ROFE_SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a P2-exported `.npz` 190k-unlabeled PCA/RoFE transform (zero pickle, zero leakage).

    Matches the exact P2 export contract under `runs/exp_p1_chemsci/matched_teachers/transforms/`:
      keys: `preproc_teacher_names`, `preproc_mode`, `preproc_clip_val`, `preproc_means_{i}`,
            `preproc_stds_{i}`, `preproc_keep_{i}`, `preproc_block_weights`, `pca_mean`,
            `pca_components`, `pca_explained_variance_ratio`, `rot_101`, `rot_202`, `rot_303`.
    """
    if not npz_path.exists():
        raise FileNotFoundError(f"P2 transform file not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        teacher_names = [str(x) for x in data["preproc_teacher_names"].tolist()]
        mode = str(data["preproc_mode"].item()) if np.ndim(data["preproc_mode"]) == 0 else str(data["preproc_mode"][0])
        clip_val = float(np.asarray(data["preproc_clip_val"]).reshape(-1)[0])
        block_weights = np.asarray(data["preproc_block_weights"], dtype=np.float64).reshape(-1)
        pca_mean = np.asarray(data["pca_mean"], dtype=np.float64).reshape(-1)
        pca_components = np.asarray(data["pca_components"], dtype=np.float64)
        evr = np.asarray(data["pca_explained_variance_ratio"], dtype=np.float64).reshape(-1)

        missing_teachers = [t for t in teacher_names if t not in teacher_blocks]
        if missing_teachers:
            raise KeyError(f"Missing teacher blocks {missing_teachers} required by {npz_path.name}")

        n_rows = int(np.asarray(teacher_blocks[teacher_names[0]]).shape[0])
        blocks_out: list[np.ndarray] = []
        complete_row = np.ones(n_rows, dtype=bool)
        per_teacher_cov: dict[str, dict[str, Any]] = {}

        for i, tname in enumerate(teacher_names):
            X = np.asarray(teacher_blocks[tname], dtype=np.float64)
            if X.shape[0] != n_rows:
                raise ValueError(f"Row mismatch for teacher {tname}: {X.shape[0]} != {n_rows}")
            keep = np.asarray(data[f"preproc_keep_{i}"], dtype=bool)
            mu = np.asarray(data[f"preproc_means_{i}"], dtype=np.float64)
            sd = np.asarray(data[f"preproc_stds_{i}"], dtype=np.float64)

            Xk = X[:, keep]
            fin = np.isfinite(Xk)
            row_ok = fin.all(axis=1)
            complete_row &= row_ok

            Z = np.where(fin, (Xk - mu[keep][None, :]) / sd[keep][None, :], 0.0)
            Z = np.clip(Z, -clip_val, clip_val) * float(block_weights[i])
            blocks_out.append(Z.astype(np.float32))
            per_teacher_cov[tname] = {
                "n_rows": n_rows,
                "n_complete_rows": int(row_ok.sum()),
                "complete_rate": round(float(row_ok.mean()), 5),
                "element_finite_rate": round(float(fin.mean()), 5),
            }

        X_imp = np.hstack(blocks_out).astype(np.float64)
        Z_proj = (X_imp - pca_mean[None, :]) @ pca_components.T
        rot_key = f"rot_{int(rot_seed)}" if rot_seed is not None else None
        if rot_key is not None:
            if rot_key not in data.files:
                raise KeyError(f"Rotation key {rot_key!r} not in {npz_path.name} (available: {data.files})")
            R = np.asarray(data[rot_key], dtype=np.float64)
            Z_proj = Z_proj @ R

    meta = {
        "transform_path": str(npz_path),
        "teacher_names": teacher_names,
        "balancing_mode": mode,
        "rot_seed": None if rot_seed is None else int(rot_seed),
        "effective_d": int(Z_proj.shape[1]),
        "explained_variance_ratio_sum": round(float(np.sum(evr)), 5),
        "n_rows": n_rows,
        "n_complete_all_teachers": int(complete_row.sum()),
        "complete_all_rate": round(float(complete_row.mean()), 5),
        "per_teacher_coverage": per_teacher_cov,
    }
    return Z_proj.astype(np.float32), meta


def load_p2_4t_cache(
    cache_dir: Path,
    suite: str,
    target_smiles: list[str],
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Load P2 downstream 4-teacher cache (`teacher_cache/{suite}_*`) aligned to `target_smiles`.

    Returns `(None, meta)` gracefully if any required cache file is not yet built.
    """
    smi_path = cache_dir / f"{suite}_smiles.txt"
    teacher_file_map = {
        "chemeleon": cache_dir / f"{suite}_chemeleon2048.npy",
        "minimol": cache_dir / f"{suite}_minimol512.npy",
        "monroe": cache_dir / f"{suite}_monroe720.npy",
        "mordred": cache_dir / f"{suite}_mordred1592.npy",
    }
    missing = [str(p) for p in [smi_path, *teacher_file_map.values()] if not p.exists()]
    if missing:
        return None, {
            "available": False,
            "suite": suite,
            "cache_dir": str(cache_dir),
            "missing_files": missing,
        }

    cached_smis = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    exact_map: dict[str, int] = {s: i for i, s in enumerate(cached_smis)}
    canon_map: dict[str, int] = {}
    for i, s in enumerate(cached_smis):
        cs = canonical_smiles_safe(s)
        if cs is not None and cs not in canon_map:
            canon_map[cs] = i

    row_src: list[int | None] = []
    n_exact = 0
    n_canon = 0
    for s in target_smiles:
        idx = exact_map.get(s)
        if idx is not None:
            row_src.append(idx)
            n_exact += 1
        else:
            cs = canonical_smiles_safe(s)
            cidx = canon_map.get(cs) if cs is not None else None
            if cidx is not None:
                row_src.append(cidx)
                n_canon += 1
            else:
                row_src.append(None)

    n_target = len(target_smiles)
    blocks: dict[str, np.ndarray] = {}
    per_teacher_meta: dict[str, dict[str, Any]] = {}
    for tname, fpath in teacher_file_map.items():
        raw = np.asarray(np.load(fpath), dtype=np.float32)
        if raw.shape[0] != len(cached_smis):
            raise ValueError(f"Cache row mismatch in {fpath}: {raw.shape[0]} != {len(cached_smis)}")
        aligned = np.full((n_target, raw.shape[1]), np.nan, dtype=np.float32)
        for dst_i, src_i in enumerate(row_src):
            if src_i is not None:
                aligned[dst_i] = raw[src_i]
        blocks[tname] = aligned
        fin_row = np.isfinite(aligned).all(axis=1)
        per_teacher_meta[tname] = {
            "dim": int(raw.shape[1]),
            "n_complete_rows": int(fin_row.sum()),
            "complete_rate": round(float(fin_row.mean()), 5),
        }

    n_matched = n_exact + n_canon
    meta = {
        "available": True,
        "suite": suite,
        "cache_dir": str(cache_dir),
        "n_target_smiles": n_target,
        "n_cached_smiles": len(cached_smis),
        "n_matched_exact": n_exact,
        "n_matched_canonical": n_canon,
        "n_unmatched": n_target - n_matched,
        "match_rate": round(float(n_matched) / max(n_target, 1), 5),
        "per_teacher": per_teacher_meta,
    }
    return blocks, meta


def split_tdc_task_audited(
    smiles: list[str],
    y: np.ndarray,
    *,
    task_name: str,
    split_mode: str = "grouped",
) -> dict[str, Any]:
    """Split a TDC binary task using `murcko_split_80_20_grouped` and log exact diff vs legacy split."""
    if split_mode not in ("grouped", "legacy"):
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    leg = legacy_murcko_split_80_20(smiles, y)
    grp = murcko_split_80_20_grouped(smiles, y)

    leg_tr = leg["train_idx"].tolist()
    leg_te = leg["test_idx"].tolist()
    grp_tr = grp["train_idx"].tolist()
    grp_te = grp["test_idx"].tolist()

    audit = {
        "task_name": task_name,
        "selected_split_mode": split_mode,
        "n_total": int(len(smiles)),
        "legacy_n_train": int(leg["n_train"]),
        "legacy_n_test": int(leg["n_test"]),
        "legacy_fallback_triggered": bool(leg["fallback_triggered"]),
        "legacy_n_moved_rows": int(leg["n_moved_rows"]),
        "legacy_n_split_scaffolds": int(leg["n_split_scaffolds"]),
        "grouped_n_train": int(grp["n_train"]),
        "grouped_n_test": int(grp["n_test"]),
        "grouped_fallback_triggered": bool(grp["fallback_triggered"]),
        "grouped_n_moved_groups": int(grp["n_moved_groups"]),
        "grouped_n_split_scaffolds": int(grp["n_split_scaffolds"]),
        "grouped_feasible": bool(grp["feasible"]),
        "train_indices_identical": bool(set(leg_tr) == set(grp_tr)),
        "test_indices_identical": bool(set(leg_te) == set(grp_te)),
        "n_reassigned_molecules": int(len(set(leg_te).symmetric_difference(set(grp_te)))),
    }
    chosen = grp if split_mode == "grouped" else leg
    return {
        "train_idx": chosen["train_idx"],
        "test_idx": chosen["test_idx"],
        "audit": audit,
    }


def compute_common_grid_aulc(
    ns: list[int],
    values: list[float],
    *,
    higher_is_better: bool,
) -> dict[str, Any]:
    """Compute normalized Area Under the Learning Curve (AULC) over `log2(N)` on the exact
    common observed N interval. Unified to lower-is-better error scale (`1 - score` for
    bounded higher-is-better metrics like AUROC/PR-AUC/R2, raw error for MAE/RMSE/RAE/LogLoss).
    """
    if len(ns) != len(values) or len(ns) < 2:
        raise ValueError("Need at least 2 (N, value) points for AULC")
    pairs = sorted(zip(ns, values, strict=True), key=lambda x: x[0])
    xs = np.log2(np.asarray([p[0] for p in pairs], dtype=np.float64))
    ys_raw = np.asarray([p[1] for p in pairs], dtype=np.float64)
    ys_err = (1.0 - ys_raw) if higher_is_better else ys_raw
    span = float(xs[-1] - xs[0])
    if span <= 0.0:
        raise ValueError("N grid must span at least two distinct sample sizes")
    area = float(np.trapezoid(ys_err, xs))
    return {
        "n_points": len(pairs),
        "n_min": int(pairs[0][0]),
        "n_max": int(pairs[-1][0]),
        "log2_span": round(span, 6),
        "normalized_aulc_error_lower_better": round(area / span, 6),
    }


def compute_censored_crossing_bracket(
    ns: list[int],
    curve_vals: list[float],
    target_val: float,
    *,
    higher_is_better: bool,
    ref_n: int | None = None,
) -> dict[str, Any]:
    """Find the first observed bracket `[N_lo, N_hi]` where `curve_vals` reaches `target_val`.

    ZERO EXTRAPOLATION:
      - If reached at the very first observed point `ns[0]`, bracket is `[None, ns[0]]` (`<= N_0`).
      - If first reached at `ns[i]` (`i > 0`), bracket is `[ns[i-1], ns[i]]`.
      - If never reached across observed `ns`, returns `censored=True` (`> max(ns)`).
      - When `ref_n` is supplied (e.g., `N_full` of reference baseline), reports exact
        efficiency ratio bracket `[ref_n / N_hi, ref_n / N_lo]` (or lower bound `>= ref_n / N_0`).
    """
    if len(ns) != len(curve_vals) or len(ns) == 0:
        raise ValueError("Empty (ns, curve_vals)")
    pairs = sorted(zip(ns, curve_vals, strict=True), key=lambda x: x[0])

    def _meets(v: float) -> bool:
        return (v >= target_val) if higher_is_better else (v <= target_val)

    for i, (n_val, val) in enumerate(pairs):
        if _meets(val):
            n_lo = None if i == 0 else int(pairs[i - 1][0])
            n_hi = int(n_val)
            ratio_bracket: dict[str, Any] = {}
            if ref_n is not None:
                ratio_bracket = {
                    "ref_n": int(ref_n),
                    "ratio_min": round(float(ref_n) / float(n_hi), 4),
                    "ratio_max": None if n_lo is None else round(float(ref_n) / float(n_lo), 4),
                    "label": f">={ref_n / n_hi:.2f}x" if n_lo is None else f"[{ref_n / n_hi:.2f}x, {ref_n / n_lo:.2f}x]",
                }
            return {
                "target_val": round(float(target_val), 6),
                "reached": True,
                "censored": False,
                "bracket_n_lo": n_lo,
                "bracket_n_hi": n_hi,
                "bracket_label": f"<={n_hi}" if n_lo is None else f"[{n_lo}, {n_hi}]",
                "efficiency_ratio": ratio_bracket,
            }

    max_n = int(pairs[-1][0])
    return {
        "target_val": round(float(target_val), 6),
        "reached": False,
        "censored": True,
        "bracket_n_lo": max_n,
        "bracket_n_hi": None,
        "bracket_label": f">{max_n}",
        "efficiency_ratio": {
            "ref_n": None if ref_n is None else int(ref_n),
            "ratio_min": None,
            "ratio_max": None if ref_n is None else round(float(ref_n) / float(max_n), 4),
            "label": "censored" if ref_n is None else f"<{ref_n / max_n:.2f}x",
        },
    }


# ---------------------------------------------------------------------------
# 2. Vectorized Fast Metrics, Paired Draw-Cluster Bootstrap & Title Decision
# ---------------------------------------------------------------------------


def _metric_vectorized_draws(
    y_true: np.ndarray,
    preds_draws: np.ndarray,
    metric: str,
) -> np.ndarray:
    """Fast vectorized metric evaluation over `(k_draws, n_test)`, exact-matched to `compute_metric_safe`."""
    yt = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(preds_draws, dtype=np.float64)
    k = p.shape[0]
    if len(yt) == 0:
        return np.full(k, np.nan, dtype=np.float64)
    if metric in ("mae", "mean_absolute_error"):
        return np.mean(np.abs(p - yt[None, :]), axis=1)
    if metric == "rmse":
        return np.sqrt(np.mean((p - yt[None, :]) ** 2, axis=1))
    if metric in ("mse", "mean_squared_error"):
        return np.mean((p - yt[None, :]) ** 2, axis=1)
    if metric == "rae":
        denom = float(np.mean(np.abs(yt - float(np.mean(yt)))))
        if denom < 1e-12:
            return np.full(k, np.nan, dtype=np.float64)
        return np.mean(np.abs(p - yt[None, :]), axis=1) / denom
    if metric == "r2":
        ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
        if ss_tot < 1e-12:
            return np.full(k, np.nan, dtype=np.float64)
        return 1.0 - np.sum((yt[None, :] - p) ** 2, axis=1) / ss_tot
    if metric in ("roc_auc", "auroc"):
        pos = yt > 0.5
        n_pos = int(np.sum(pos))
        n_neg = int(len(yt) - n_pos)
        if n_pos == 0 or n_neg == 0:
            return np.full(k, np.nan, dtype=np.float64)
        ranks = rankdata(p, axis=1)
        sum_pos = np.sum(ranks[:, pos], axis=1)
        return (sum_pos - (n_pos * (n_pos + 1) / 2.0)) / float(n_pos * n_neg)
    return np.asarray([compute_metric_safe(yt, p[i], metric) for i in range(k)], dtype=np.float64)


def _phipson_smyth_p(arr: np.ndarray) -> tuple[float, float]:
    """Two-sided Phipson-Smyth nonzero bootstrap p-value and exact floor `2/(B_valid+1)`."""
    n_valid = len(arr)
    k_pos = int(np.sum(arr > 0.0))
    k_neg = int(np.sum(arr < 0.0))
    k_zero = int(np.sum(arr == 0.0))
    p_pos = (k_neg + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_neg = (k_pos + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    p_floor = float(2.0 / (n_valid + 1.0))
    return p_two, p_floor


def paired_draw_cluster_bootstrap(
    y_true: np.ndarray,
    preds_a_draws: np.ndarray,
    preds_b_draws: np.ndarray,
    metric: str,
    higher_is_better: bool,
    *,
    groups: list[str] | np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 42,
) -> dict[str, Any]:
    """Joint paired bootstrap over fixed test clusters AND paired training draws.

    `preds_a_draws` and `preds_b_draws` have shape `(n_draws, n_test)`. Each bootstrap
    replicate resamples test clusters with replacement (same cluster indices across all
    draws and both models) AND resamples paired draw indices with replacement, then computes
    the mean relative gain across draws. Invalid draws (e.g. single-class binary resamples)
    are explicitly excluded and counted (never zero-filled).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    pa = np.asarray(preds_a_draws, dtype=np.float64)
    pb = np.asarray(preds_b_draws, dtype=np.float64)
    if pa.shape != pb.shape or pa.ndim != 2 or pa.shape[1] != len(yt):
        raise ValueError(f"Expected shape (n_draws, {len(yt)}), got {pa.shape} and {pb.shape}")

    n_draws, _ = pa.shape
    sign = 1.0 if higher_is_better else -1.0

    sa_all = _metric_vectorized_draws(yt, pa, metric)
    sb_all = _metric_vectorized_draws(yt, pb, metric)
    draw_abs_gains = sign * (sa_all - sb_all)
    draw_rel_gains = (draw_abs_gains / np.maximum(np.abs(sb_all), 1e-12)) * 100.0

    gmap: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        gmap[str(g)].append(idx)
    clusters = [np.array(gmap[k], dtype=np.int64) for k in sorted(gmap.keys())]
    n_clusters = len(clusters)

    rng = np.random.default_rng(seed)
    boot_rel: list[float] = []
    n_dropped = 0
    for _ in range(n_boot):
        c_draw = rng.integers(0, n_clusters, size=n_clusters)
        t_idx = np.concatenate([clusters[int(c)] for c in c_draw])
        d_draw = rng.integers(0, n_draws, size=n_draws)
        uniq_d, cnts_d = np.unique(d_draw, return_counts=True)

        yt_b = yt[t_idx]
        ma = _metric_vectorized_draws(yt_b, pa[uniq_d][:, t_idx], metric)
        mb = _metric_vectorized_draws(yt_b, pb[uniq_d][:, t_idx], metric)
        if not (np.all(np.isfinite(ma)) and np.all(np.isfinite(mb))):
            n_dropped += 1
            continue
        rels = (sign * (ma - mb) / np.maximum(np.abs(mb), 1e-12)) * 100.0
        boot_rel.append(float(np.sum(rels * cnts_d) / float(n_draws)))

    n_valid = len(boot_rel)
    if n_valid == 0:
        return {
            "n_draws": int(n_draws),
            "n_clusters": int(n_clusters),
            "small_cluster_warning": bool(n_clusters < 20),
            "mean_rel_gain_pct": round(float(np.mean(draw_rel_gains)), 4) if np.all(np.isfinite(draw_rel_gains)) else None,
            "n_boot_requested": int(n_boot),
            "n_valid_boot": 0,
            "n_dropped_boot": int(n_dropped),
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1.0), 6),
        }

    arr = np.asarray(boot_rel, dtype=np.float64)
    lo95, hi95 = [float(x) for x in np.percentile(arr, [2.5, 97.5])]
    p_two, p_floor = _phipson_smyth_p(arr)

    return {
        "n_draws": int(n_draws),
        "n_clusters": int(n_clusters),
        "small_cluster_warning": bool(n_clusters < 20),
        "mean_abs_gain": round(float(np.mean(draw_abs_gains)), 6),
        "sd_abs_gain_across_draws": round(float(np.std(draw_abs_gains, ddof=1)) if n_draws > 1 else 0.0, 6),
        "mean_rel_gain_pct": round(float(np.mean(draw_rel_gains)), 4),
        "sd_rel_gain_pct_across_draws": round(float(np.std(draw_rel_gains, ddof=1)) if n_draws > 1 else 0.0, 4),
        "rel_gain_pct_ci95": [round(lo95, 4), round(hi95, 4)],
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped),
        "valid_frac": round(float(n_valid) / float(n_boot), 6),
        "p_two_sided": round(p_two, 6),
        "p_floor": round(p_floor, 6),
    }


def suite_low_n_paired_bootstrap(
    task_payloads: dict[str, dict[str, Any]],
    *,
    low_n_grid: tuple[int, ...] = LOW_N_GRID,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 42,
) -> dict[str, Any]:
    """Suite-level paired draw + shared-panel test-cluster bootstrap over low-N (`N in {64, 128, 256}`).

    Each entry in `task_payloads[task_name]` must provide:
      - `y_true`: `(n_test,)`
      - `metric`: str
      - `higher_is_better`: bool
      - `groups`: list[str] (test Murcko scaffolds, length `n_test`)
      - `panel`: optional str (shared compound-cluster panel ID; defaults to `task_name`)
      - `by_n`: dict[int, dict] mapping `N` -> `{"preds_a": (k, n_test), "preds_b": (k, n_test),
        "draw_ids": optional list[int]}`

    Statistical guarantees:
      1. Tasks sharing a `panel` (e.g. 5 ASAP ADMET endpoints, 2 ASAP Potency endpoints, or
         9 ExpansionRx endpoints) share the EXACT SAME scaffold-cluster bootstrap draw per
         replicate `b`, respecting cross-endpoint compound overlap.
      2. Within each task, all nested `N in low_n_grid` share the EXACT SAME resampled
         `draw_id` vector per replicate `b`, respecting subset nesting `S_64 subset S_128 subset S_256`.
      3. Replicates where any task-N cell is non-finite (e.g. single-class draw or empty
         panel slice) are explicitly excluded and counted (`n_dropped_boot`), never zero-filled.
    """
    task_names = sorted(task_payloads.keys())
    prepared: dict[str, dict[str, Any]] = {}
    excluded_tasks: list[str] = []

    for tname in task_names:
        tp = task_payloads[tname]
        by_n_raw = tp.get("by_n", {})
        obs_ns = sorted(int(n) for n in low_n_grid if int(n) in by_n_raw)
        if not obs_ns:
            excluded_tasks.append(tname)
            continue
        yt = np.asarray(tp["y_true"], dtype=np.float64)
        groups = [str(g) for g in tp["groups"]]
        panel = str(tp.get("panel") or tname)
        sign = 1.0 if bool(tp["higher_is_better"]) else -1.0

        by_n_clean: dict[int, dict[str, Any]] = {}
        all_draw_ids: set[int] = set()
        for nv in obs_ns:
            entry = by_n_raw[nv]
            pa = np.asarray(entry["preds_a"], dtype=np.float64)
            pb = np.asarray(entry["preds_b"], dtype=np.float64)
            dids = [int(d) for d in entry.get("draw_ids", list(range(pa.shape[0])))]
            if pa.shape != pb.shape or pa.shape[0] != len(dids) or pa.shape[1] != len(yt):
                raise ValueError(f"Shape mismatch in {tname} N={nv}: {pa.shape}, {pb.shape}, len(dids)={len(dids)}")
            all_draw_ids.update(dids)
            did_to_row = {d: r for r, d in enumerate(dids)}
            by_n_clean[nv] = {"pa": pa, "pb": pb, "draw_ids": dids, "did_to_row": did_to_row}

        # Map each scaffold in this task to its molecule row indices
        sc_to_rows: dict[str, np.ndarray] = {}
        tmp_map: dict[str, list[int]] = defaultdict(list)
        for i, g in enumerate(groups):
            tmp_map[g].append(i)
        for sc, rows in tmp_map.items():
            sc_to_rows[sc] = np.asarray(rows, dtype=np.int64)

        prepared[tname] = {
            "y_true": yt,
            "metric": str(tp["metric"]),
            "higher_is_better": bool(tp["higher_is_better"]),
            "sign": sign,
            "groups": groups,
            "panel": panel,
            "obs_ns": obs_ns,
            "by_n": by_n_clean,
            "draw_pool": sorted(all_draw_ids),
            "sc_to_rows": sc_to_rows,
            "n_clusters": len(sc_to_rows),
        }

    inc_tasks = sorted(prepared.keys())
    if not inc_tasks:
        return {
            "n_tasks_included": 0,
            "included_tasks": [],
            "excluded_tasks": excluded_tasks,
            "n_boot_requested": int(n_boot),
            "n_valid_boot": 0,
            "n_dropped_boot": int(n_boot),
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1.0), 6),
        }

    # Build panel scaffold pools
    panel_scaffolds: dict[str, list[str]] = {}
    panel_to_tasks: dict[str, list[str]] = defaultdict(list)
    for tname in inc_tasks:
        panel_to_tasks[prepared[tname]["panel"]].append(tname)
    for pnl, ptasks in panel_to_tasks.items():
        sc_set: set[str] = set()
        for tname in ptasks:
            sc_set.update(prepared[tname]["sc_to_rows"].keys())
        panel_scaffolds[pnl] = sorted(sc_set)

    # Point estimates: per-task per-N, per-task low-N mean, per-N suite macro, suite macro mean & median
    per_task_point: dict[str, dict[str, Any]] = {}
    per_n_task_vals: dict[int, list[float]] = defaultdict(list)
    task_low_n_means: list[float] = []

    for tname in inc_tasks:
        tp = prepared[tname]
        yt = tp["y_true"]
        sign = tp["sign"]
        t_by_n_pt: dict[str, float] = {}
        t_vals: list[float] = []
        for nv in tp["obs_ns"]:
            sa = _metric_vectorized_draws(yt, tp["by_n"][nv]["pa"], tp["metric"])
            sb = _metric_vectorized_draws(yt, tp["by_n"][nv]["pb"], tp["metric"])
            rels = (sign * (sa - sb) / np.maximum(np.abs(sb), 1e-12)) * 100.0
            val = float(np.mean(rels))
            t_by_n_pt[str(nv)] = round(val, 4)
            t_vals.append(val)
            per_n_task_vals[nv].append(val)
        t_mean = float(np.mean(t_vals))
        task_low_n_means.append(t_mean)
        per_task_point[tname] = {
            "panel": tp["panel"],
            "n_test_clusters": int(tp["n_clusters"]),
            "small_cluster_warning": bool(tp["n_clusters"] < 20),
            "observed_low_ns": tp["obs_ns"],
            "per_n_mean_rel_gain_pct": t_by_n_pt,
            "low_n_mean_rel_gain_pct": round(t_mean, 4),
        }

    suite_macro_mean_pt = float(np.mean(task_low_n_means))
    suite_macro_median_pt = float(np.median(task_low_n_means))

    # Pre-index per-task scaffold lists into panel scaffold IDs for fast resampling
    panel_names = sorted(panel_scaffolds.keys())
    task_panel_sc_arrays: dict[str, list[np.ndarray]] = {}
    for tname in inc_tasks:
        pnl = prepared[tname]["panel"]
        sc_list = panel_scaffolds[pnl]
        sc_rows = prepared[tname]["sc_to_rows"]
        empty = np.empty((0,), dtype=np.int64)
        task_panel_sc_arrays[tname] = [sc_rows.get(sc, empty) for sc in sc_list]

    rng = np.random.default_rng(seed)
    boot_macro_means: list[float] = []
    boot_macro_medians: list[float] = []
    boot_per_n: dict[int, list[float]] = {nv: [] for nv in sorted(per_n_task_vals.keys())}
    n_dropped = 0
    per_n_dropped: dict[int, int] = {nv: 0 for nv in sorted(per_n_task_vals.keys())}

    for _ in range(n_boot):
        # 1. Resample panel scaffold clusters jointly
        panel_draws = {
            pnl: rng.integers(0, len(panel_scaffolds[pnl]), size=len(panel_scaffolds[pnl]))
            for pnl in panel_names
        }
        # 2. Resample paired draw IDs per task (shared across nested N!)
        task_draw_samples = {}
        for tname in inc_tasks:
            pool = prepared[tname]["draw_pool"]
            picked = rng.integers(0, len(pool), size=len(pool))
            task_draw_samples[tname] = [pool[int(i)] for i in picked]

        rep_task_means: list[float] = []
        rep_per_n_vals: dict[int, list[float]] = defaultdict(list)
        rep_valid = True

        for tname in inc_tasks:
            tp = prepared[tname]
            sc_arrs = task_panel_sc_arrays[tname]
            c_draw = panel_draws[tp["panel"]]
            parts = [sc_arrs[int(c)] for c in c_draw if len(sc_arrs[int(c)]) > 0]
            if not parts:
                rep_valid = False
                break
            t_idx = np.concatenate(parts)
            yt_b = tp["y_true"][t_idx]
            sampled_dids = task_draw_samples[tname]

            t_n_gains: list[float] = []
            for nv in tp["obs_ns"]:
                n_info = tp["by_n"][nv]
                d2r = n_info["did_to_row"]
                row_counts: dict[int, int] = defaultdict(int)
                for did in sampled_dids:
                    if did in d2r:
                        row_counts[d2r[did]] += 1
                if not row_counts:
                    rep_valid = False
                    break
                uniq_r = np.asarray(sorted(row_counts.keys()), dtype=np.int64)
                cnts_r = np.asarray([row_counts[int(r)] for r in uniq_r], dtype=np.float64)

                ma = _metric_vectorized_draws(yt_b, n_info["pa"][uniq_r][:, t_idx], tp["metric"])
                mb = _metric_vectorized_draws(yt_b, n_info["pb"][uniq_r][:, t_idx], tp["metric"])
                if not (np.all(np.isfinite(ma)) and np.all(np.isfinite(mb))):
                    rep_valid = False
                    break
                rels = (tp["sign"] * (ma - mb) / np.maximum(np.abs(mb), 1e-12)) * 100.0
                g_nv = float(np.sum(rels * cnts_r) / np.sum(cnts_r))
                t_n_gains.append(g_nv)
                rep_per_n_vals[nv].append(g_nv)

            if not rep_valid:
                break
            rep_task_means.append(float(np.mean(t_n_gains)))

        if not rep_valid:
            n_dropped += 1
            for nv in per_n_dropped:
                per_n_dropped[nv] += 1
            continue

        boot_macro_means.append(float(np.mean(rep_task_means)))
        boot_macro_medians.append(float(np.median(rep_task_means)))
        for nv, vals in rep_per_n_vals.items():
            boot_per_n[nv].append(float(np.mean(vals)))

    n_valid = len(boot_macro_means)
    if n_valid == 0:
        return {
            "n_tasks_included": len(inc_tasks),
            "included_tasks": inc_tasks,
            "excluded_tasks": excluded_tasks,
            "panels": {pnl: len(panel_scaffolds[pnl]) for pnl in panel_names},
            "suite_low_n_macro_mean_pct": round(suite_macro_mean_pt, 4),
            "suite_low_n_macro_median_pct": round(suite_macro_median_pt, 4),
            "per_task": per_task_point,
            "n_boot_requested": int(n_boot),
            "n_valid_boot": 0,
            "n_dropped_boot": int(n_dropped),
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1.0), 6),
        }

    arr_mean = np.asarray(boot_macro_means, dtype=np.float64)
    arr_med = np.asarray(boot_macro_medians, dtype=np.float64)
    mean_lo95, mean_hi95 = [float(x) for x in np.percentile(arr_mean, [2.5, 97.5])]
    med_lo95, med_hi95 = [float(x) for x in np.percentile(arr_med, [2.5, 97.5])]
    p_two, p_floor = _phipson_smyth_p(arr_mean)
    p_two_med, _ = _phipson_smyth_p(arr_med)

    per_n_summary: dict[str, dict[str, Any]] = {}
    for nv in sorted(per_n_task_vals.keys()):
        arr_nv = np.asarray(boot_per_n[nv], dtype=np.float64)
        lo_nv, hi_nv = [float(x) for x in np.percentile(arr_nv, [2.5, 97.5])]
        p_nv, _ = _phipson_smyth_p(arr_nv)
        per_n_summary[str(nv)] = {
            "n_tasks": len(per_n_task_vals[nv]),
            "macro_mean_rel_gain_pct": round(float(np.mean(per_n_task_vals[nv])), 4),
            "macro_median_rel_gain_pct": round(float(np.median(per_n_task_vals[nv])), 4),
            "ci95": [round(lo_nv, 4), round(hi_nv, 4)],
            "ci95_lb_gt_0": bool(lo_nv > 0.0),
            "p_two_sided": round(p_nv, 6),
            "n_valid_boot": int(len(arr_nv)),
            "n_dropped_boot": int(per_n_dropped[nv]),
        }

    return {
        "n_tasks_included": len(inc_tasks),
        "included_tasks": inc_tasks,
        "excluded_tasks": excluded_tasks,
        "panels": {pnl: len(panel_scaffolds[pnl]) for pnl in panel_names},
        "small_cluster_warning": bool(any(len(panel_scaffolds[pnl]) < 20 for pnl in panel_names)),
        "low_n_grid": list(low_n_grid),
        "suite_low_n_macro_mean_pct": round(suite_macro_mean_pt, 4),
        "suite_low_n_macro_mean_ci95": [round(mean_lo95, 4), round(mean_hi95, 4)],
        "suite_low_n_macro_median_pct": round(suite_macro_median_pt, 4),
        "suite_low_n_macro_median_ci95": [round(med_lo95, 4), round(med_hi95, 4)],
        "per_n_suite_macro": per_n_summary,
        "per_task": per_task_point,
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped),
        "valid_frac": round(float(n_valid) / float(n_boot), 6),
        "p_two_sided": round(p_two, 6),
        "p_two_sided_median": round(p_two_med, 6),
        "p_floor": round(p_floor, 6),
    }


def evaluate_primary_contrasts_and_title_decision(
    contrast_vs_chemeleon: dict[str, Any],
    contrast_vs_4t_rofe: dict[str, Any] | None = None,
    *,
    practical_threshold_pct: float = 3.0,
) -> dict[str, Any]:
    """Apply pre-specified Holm M=2 across primary contrasts and Protocol Lock §4 title rule."""
    p_chem = float(contrast_vs_chemeleon.get("p_two_sided", 1.0))
    if contrast_vs_4t_rofe is not None and contrast_vs_4t_rofe.get("n_valid_boot", 0) > 0:
        p_4t = float(contrast_vs_4t_rofe.get("p_two_sided", 1.0))
        adj = holm_bonferroni([p_chem, p_4t])
        p_chem_holm = round(adj[0], 6)
        p_4t_holm: float | None = round(adj[1], 6)
        holm_complete = True
    else:
        # Never shrink pre-specified M=2 family to M=1; apply conservative M=2 bound
        p_chem_holm = round(min(1.0, 2.0 * p_chem), 6)
        p_4t_holm = None
        holm_complete = False

    macro_mean = contrast_vs_chemeleon.get("suite_low_n_macro_mean_pct")
    ci95 = contrast_vs_chemeleon.get("suite_low_n_macro_mean_ci95")
    per_n = contrast_vs_chemeleon.get("per_n_suite_macro", {})
    positive_ns = sorted(int(k) for k, v in per_n.items() if v.get("ci95_lb_gt_0", False))

    crit_gain = bool(macro_mean is not None and float(macro_mean) >= practical_threshold_pct)
    crit_ci = bool(ci95 is not None and len(ci95) == 2 and float(ci95[0]) > 0.0)
    crit_holm = bool(p_chem_holm < 0.05)
    crit_multi_n = bool(len(positive_ns) >= 2)
    retain_title = bool(crit_gain and crit_ci and crit_holm and crit_multi_n)

    vs_4t_summary: dict[str, Any] | None = None
    if contrast_vs_4t_rofe is not None and contrast_vs_4t_rofe.get("n_valid_boot", 0) > 0:
        ci4t = contrast_vs_4t_rofe.get("suite_low_n_macro_mean_ci95", [0.0, 0.0])
        vs_4t_summary = {
            "suite_low_n_macro_mean_pct": contrast_vs_4t_rofe.get("suite_low_n_macro_mean_pct"),
            "suite_low_n_macro_mean_ci95": ci4t,
            "p_two_sided": contrast_vs_4t_rofe.get("p_two_sided"),
            "p_holm_m2": p_4t_holm,
            "superior_at_holm_alpha05": bool(p_4t_holm is not None and p_4t_holm < 0.05 and ci4t[0] > 0.0),
        }

    return {
        "holm_family_size_M": 2,
        "holm_family_complete": holm_complete,
        "primary_contrasts": {
            "Baby-Omni_512_vs_CheMeleon-2048": {
                "suite_low_n_macro_mean_pct": macro_mean,
                "suite_low_n_macro_median_pct": contrast_vs_chemeleon.get("suite_low_n_macro_median_pct"),
                "suite_low_n_macro_mean_ci95": ci95,
                "p_two_sided": round(p_chem, 6),
                "p_holm_m2": p_chem_holm,
            },
            "Baby-Omni_512_vs_4T-190k-RoFE-512": vs_4t_summary
            if vs_4t_summary is not None
            else {"available": False, "note": "4T-190k-RoFE-512 not yet available; conservative M=2 Holm applied."},
        },
        "title_decision": {
            "practical_threshold_pct": float(practical_threshold_pct),
            "criteria": {
                "low_n_macro_mean_ge_threshold": crit_gain,
                "low_n_macro_ci95_lb_gt_0": crit_ci,
                "holm_m2_p_lt_005": crit_holm,
                "multiple_low_n_points_ci95_lb_gt_0": crit_multi_n,
                "positive_ci95_low_n_points": positive_ns,
            },
            "retain_data_efficient_title": retain_title,
            "recommended_title": TITLE_DATA_EFFICIENT if retain_title else TITLE_FALLBACK,
            "interpretation_note": (
                "Low-N macro gain meets pre-specified practical (>=+3.0%), multi-N CI, and Holm M=2 thresholds."
                if retain_title
                else "Pre-specified practical/multi-N/Holm threshold not met; Protocol Lock §4 requires removing or restricting 'data-efficient' in title/abstract."
            ),
        },
    }


# ---------------------------------------------------------------------------
# 3. Dataset Loaders (Audited External-11 + Secondary ExpansionRx-9)
# ---------------------------------------------------------------------------


def load_audited_external11_tasks(
    cache_dir: Path,
    *,
    split_mode: str = "grouped",
) -> tuple[list[P3Task], list[dict[str, Any]]]:
    """Load External-11 tasks using official ASAP splits + audited `murcko_split_80_20_grouped` on 4 TDC tasks."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[P3Task] = []
    tdc_split_audits: list[dict[str, Any]] = []

    base_asap = "https://huggingface.co/datasets/openadmet/ASAP_Polaris_OpenADMET_challenge/resolve/main"
    for fn in ["ADMET.csv", "Potency.csv"]:
        p = cache_dir / f"asap_{fn}"
        if not p.exists():
            req = urllib.request.Request(f"{base_asap}/{fn}", headers={"User-Agent": "Mozilla/5.0"})
            p.write_bytes(urllib.request.urlopen(req, timeout=20).read())

    df_admet = pd.read_csv(cache_dir / "asap_ADMET.csv")
    for col, use_log10p1 in [
        ("LogD", False),
        ("KSOL", True),
        ("HLM", True),
        ("MLM", True),
        ("MDR1-MDCKII", True),
    ]:
        sub = df_admet[df_admet[col].notna()].copy()
        tr_df = sub[sub["Set"] == "Train"]
        te_df = sub[sub["Set"] == "Test"]
        sm_tr, y_tr, sm_te, y_te = [], [], [], []
        for s, v in zip(tr_df["CXSMILES"], tr_df[col], strict=True):
            cs = canonical_smiles_safe(s)
            if cs is not None and np.isfinite(v):
                sm_tr.append(cs)
                y_tr.append(float(np.log10(max(float(v), 0.0) + 1.0)) if use_log10p1 else float(v))
        for s, v in zip(te_df["CXSMILES"], te_df[col], strict=True):
            cs = canonical_smiles_safe(s)
            if cs is not None and np.isfinite(v):
                sm_te.append(cs)
                y_te.append(float(np.log10(max(float(v), 0.0) + 1.0)) if use_log10p1 else float(v))
        tasks.append(
            P3Task(
                suite="asap2025_admet",
                panel="asap2025_admet",
                name=f"ASAP_{col}",
                task_type="regression",
                metric="mae",
                higher_is_better=False,
                smiles_train=sm_tr,
                y_train=np.array(y_tr, dtype=np.float32),
                smiles_test=sm_te,
                y_test=np.array(y_te, dtype=np.float32),
                split_policy="official_2025_asap_polaris_train_test",
            )
        )

    df_pot = pd.read_csv(cache_dir / "asap_Potency.csv")
    for col, short in [("pIC50 (MERS-CoV Mpro)", "ASAP_MERS_Mpro"), ("pIC50 (SARS-CoV-2 Mpro)", "ASAP_SARS2_Mpro")]:
        sub = df_pot[df_pot[col].notna()].copy()
        tr_df = sub[sub["Set"] == "Train"]
        te_df = sub[sub["Set"] == "Test"]
        sm_tr, y_tr, sm_te, y_te = [], [], [], []
        for s, v in zip(tr_df["CXSMILES"], tr_df[col], strict=True):
            cs = canonical_smiles_safe(s)
            if cs is not None and np.isfinite(v):
                sm_tr.append(cs)
                y_tr.append(float(v))
        for s, v in zip(te_df["CXSMILES"], te_df[col], strict=True):
            cs = canonical_smiles_safe(s)
            if cs is not None and np.isfinite(v):
                sm_te.append(cs)
                y_te.append(float(v))
        tasks.append(
            P3Task(
                suite="asap2025_potency",
                panel="asap2025_potency",
                name=short,
                task_type="regression",
                metric="mae",
                higher_is_better=False,
                smiles_train=sm_tr,
                y_train=np.array(y_tr, dtype=np.float32),
                smiles_test=sm_te,
                y_test=np.array(y_te, dtype=np.float32),
                split_policy="official_2025_asap_polaris_train_test",
            )
        )

    tdc_specs = [
        ("TDC_HIA_Hou", 4259591),
        ("TDC_Skin_Reaction", 4259609),
        ("TDC_Carcinogens_Lagunin", 4259570),
        ("TDC_ClinTox", 4259572),
    ]
    for tname, fid in tdc_specs:
        p = cache_dir / f"{tname}.tab"
        if not p.exists():
            url = f"https://dataverse.harvard.edu/api/access/datafile/{fid}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            p.write_bytes(urllib.request.urlopen(req, timeout=20).read())
        df = pd.read_csv(p, sep="\t")
        sm_all, y_all = [], []
        for s, v in zip(df["Drug"], df["Y"], strict=True):
            cs = canonical_smiles_safe(s)
            if cs is not None and np.isfinite(v):
                sm_all.append(cs)
                y_all.append(float(v))
        y_arr = np.array(y_all, dtype=np.float32)
        sp = split_tdc_task_audited(sm_all, y_arr, task_name=tname, split_mode=split_mode)
        tri, tei = sp["train_idx"], sp["test_idx"]
        tdc_split_audits.append(sp["audit"])
        tasks.append(
            P3Task(
                suite="tdc_untouched_cls",
                panel=tname,
                name=tname,
                task_type="classification",
                metric="roc_auc",
                higher_is_better=True,
                smiles_train=[sm_all[i] for i in tri],
                y_train=y_arr[tri],
                smiles_test=[sm_all[i] for i in tei],
                y_test=y_arr[tei],
                split_policy=f"murcko_split_80_20_{split_mode}",
                split_audit=sp["audit"],
            )
        )

    return tasks, tdc_split_audits


def load_expansionrx_tasks(benchmark_dir: Path) -> list[P3Task]:
    """Load official blind OpenADMET ExpansionRx-9 endpoints (secondary P3 suite)."""
    from baby_chemeleon.benchmarks import load_benchmark_suite

    eps = [e for e in load_benchmark_suite("openadmet-expansionrx", benchmark_dir) if e.suite == "openadmet-expansionrx"]
    tasks: list[P3Task] = []
    for ep in eps:
        tasks.append(
            P3Task(
                suite="openadmet-expansionrx",
                panel="openadmet-expansionrx",
                name=ep.name,
                task_type=ep.task_type,
                metric=ep.primary_metric,
                higher_is_better=bool(ep.higher_is_better),
                smiles_train=list(ep.smiles_train),
                y_train=np.asarray(ep.y_train, dtype=np.float32),
                smiles_test=list(ep.smiles_test),
                y_test=np.asarray(ep.y_test, dtype=np.float32),
                split_policy="official_openadmet_expansionrx_train_test",
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# 4. Low-N-Safe Downstream Predictors & Subset-Only Auto-MRL
# ---------------------------------------------------------------------------


def _fit_predict_p3(
    predictor: str,
    task_type: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    weights: dict[str, str | None],
    seed: int = 42,
    sdm_predictors: dict[str, Any] | None = None,
) -> np.ndarray:
    """Fit and predict on subset `(X_tr, y_tr)` -> `X_te`, safely handling low-N regimes."""
    if predictor in ("tabpfn35-full", "tabpfn35-fast", "tabicl2"):
        from baby_chemeleon.tabular_eval import _fit_predict_one_fold

        yp, _, _ = _fit_predict_one_fold(
            predictor,
            task_type,  # type: ignore[arg-type]
            X_tr.astype(np.float32),
            y_tr.astype(np.float32),
            np.empty((0, X_tr.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            X_te.astype(np.float32),
            weights=weights,
            seed=seed,
        )
        return np.asarray(yp, dtype=np.float64)

    if predictor == "tabfm":
        if sdm_predictors is None or "tabfm" not in sdm_predictors:
            raise RuntimeError("TabFM predictor not initialized")
        return np.asarray(
            sdm_predictors["tabfm"].fit_predict(X_tr, y_tr, X_te, task_type, seed=seed),
            dtype=np.float64,
        )

    if predictor == "linear":
        if task_type == "regression":
            est = RidgeCV(alphas=np.logspace(-2, 6, 17))
            est.fit(X_tr.astype(np.float64), y_tr.astype(np.float64))
            return np.asarray(est.predict(X_te.astype(np.float64)), dtype=np.float64)
        est = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        est.fit(X_tr.astype(np.float64), y_tr.astype(int))
        return np.asarray(est.predict_proba(X_te.astype(np.float64)), dtype=np.float64)[:, 1]

    if predictor == "lgbm":
        import lightgbm as lgb

        n_tr = int(len(y_tr))
        min_child = int(min(20, max(2, n_tr // 5)))

        def _make_est(rseed: int, n_est: int = 500) -> Any:
            common = dict(
                n_estimators=n_est,
                learning_rate=0.05,
                num_leaves=min(31, max(4, n_tr // 2)),
                min_child_samples=min_child,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=rseed,
                n_jobs=8,
                verbose=-1,
            )
            return lgb.LGBMRegressor(**common) if task_type == "regression" else lgb.LGBMClassifier(**common)

        if task_type == "classification":
            _, cnts = np.unique(y_tr.astype(int), return_counts=True)
            n_cv = int(min(5, int(np.min(cnts))))
        else:
            n_cv = int(min(5, n_tr // 5))

        if n_cv < 2:
            est = _make_est(seed, n_est=100)
            y_fit = y_tr.astype(int) if task_type == "classification" else y_tr.astype(np.float64)
            est.fit(X_tr, y_fit)
            if task_type == "classification":
                return np.asarray(est.predict_proba(X_te), dtype=np.float64)[:, 1]
            return np.asarray(est.predict(X_te), dtype=np.float64)

        splitter = (
            StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=seed)
            if task_type == "classification"
            else KFold(n_splits=n_cv, shuffle=True, random_state=seed)
        )
        y_split = y_tr.astype(int) if task_type == "classification" else y_tr
        fold_preds = []
        for fi, (ti, vi) in enumerate(splitter.split(X_tr, y_split)):
            est = _make_est(seed + fi, n_est=500)
            y_ti = y_tr[ti].astype(int) if task_type == "classification" else y_tr[ti].astype(np.float64)
            y_vi = y_tr[vi].astype(int) if task_type == "classification" else y_tr[vi].astype(np.float64)
            est.fit(X_tr[ti], y_ti, eval_set=[(X_tr[vi], y_vi)], callbacks=[lgb.early_stopping(30, verbose=False)])
            if task_type == "classification":
                fold_preds.append(np.asarray(est.predict_proba(X_te), dtype=np.float64)[:, 1])
            else:
                fold_preds.append(np.asarray(est.predict(X_te), dtype=np.float64))
        return np.mean(fold_preds, axis=0)

    raise ValueError(f"Unsupported predictor: {predictor}")


def _subset_only_auto_mrl_select_dim(
    X512_sub: np.ndarray,
    y_sub: np.ndarray,
    *,
    task_type: str,
    metric: str,
    higher_is_better: bool,
    weights: dict[str, str | None],
    seed: int,
    cand_dims: tuple[int, ...] = (64, 128, 512),
) -> tuple[int, bool, dict[str, float]]:
    """Strictly subset-only Auto-MRL inner CV (zero extra label budget; deterministic 512d fallback)."""
    n_splits = 5 if len(y_sub) <= 2500 else 3
    if not subset_only_auto_mrl_feasible(y_sub, task_type, n_splits=n_splits):
        return 512, True, {}

    if task_type == "classification":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(splitter.split(X512_sub, y_sub.astype(int)))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(splitter.split(X512_sub))

    cv_scores: dict[str, float] = {}
    for d in cand_dims:
        oof = np.zeros(len(y_sub), dtype=np.float64)
        for tr_i, va_i in folds:
            Xtr_f, Xva_f = _subset_impute_std_clip(X512_sub[tr_i, :d], X512_sub[va_i, :d])
            oof[va_i] = _fit_predict_p3(
                "tabpfn35-full",
                task_type,
                Xtr_f,
                y_sub[tr_i],
                Xva_f,
                weights=weights,
                seed=42,
            )
        sc = compute_metric_safe(y_sub, oof, metric)
        if not math.isfinite(sc):
            return 512, True, {}
        cv_scores[str(d)] = float(sc)

    best_d = (
        max(cand_dims, key=lambda d: cv_scores[str(d)])
        if higher_is_better
        else min(cand_dims, key=lambda d: cv_scores[str(d)])
    )
    return int(best_d), False, {k: round(v, 5) for k, v in cv_scores.items()}


# ---------------------------------------------------------------------------
# 5. Representation Materialization (Pre-Locked Roster + P2 Transforms)
# ---------------------------------------------------------------------------


def _materialize_representations(
    uniq_smis: list[str],
    *,
    suite: str,
    mode: str,
    p2_dir: Path,
    rofe_seed: int,
    include_multiseed: bool,
    device: Any,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Encode unique suite SMILES once for all pre-locked models, logging availability transparently."""
    import torch
    from exp_step3_ecfp4_hybrid_75tasks import _ecfp4_dense
    from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
    from baby_chemeleon.tabular_eval import _compute_rdkit2d

    reps: dict[str, np.ndarray] = {}
    availability: dict[str, dict[str, Any]] = {}

    # 1. Baby-Omni_512 (s1701 primary)
    omni_p = REPO_ROOT / "runs/distill-omni-v3-jkpna512/export/mp.pt"
    mp_o, agg_o = _load_mp_and_agg(str(omni_p))
    Z_omni = _encode_smiles_frozen(mp_o.to(device), agg_o.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    del mp_o, agg_o
    reps["Baby-Omni_512"] = Z_omni[:, :512]
    availability["Baby-Omni_512"] = {"available": True, "source": str(omni_p), "dim": 512, "role": "primary"}

    # 2. CheMeleon-2048
    chem_p = REPO_ROOT / "data/benchmarks/chemeleon_mp.pt"
    mp_c, agg_c = _load_mp_and_agg(str(chem_p))
    Z_chem = _encode_smiles_frozen(mp_c.to(device), agg_c.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    del mp_c, agg_c
    reps["CheMeleon-2048"] = Z_chem
    availability["CheMeleon-2048"] = {"available": True, "source": str(chem_p), "dim": int(Z_chem.shape[1]), "role": "primary"}

    # 3. CheM-190k-RoFE-512 (from P2 saved transform)
    chem_rofe_p = p2_dir / "transforms" / "chem_190k_rofe_512.npz"
    if chem_rofe_p.exists():
        Z_chem_rofe, meta_cr = apply_p2_rofe_npz(chem_rofe_p, {"chemeleon": Z_chem}, rot_seed=rofe_seed)
        reps["CheM-190k-RoFE-512"] = Z_chem_rofe
        availability["CheM-190k-RoFE-512"] = {"available": True, "role": "primary", **meta_cr}
    else:
        availability["CheM-190k-RoFE-512"] = {
            "available": False,
            "role": "primary",
            "expected_path": str(chem_rofe_p),
            "reason": "P2 transform not yet exported (run P2 matched_teachers first).",
        }

    # 4. 4T-190k-RoFE-512 (from P2 saved transform + 4T teacher cache)
    rofe4t_p = p2_dir / "transforms" / "4t_190k_rofe_512.npz"
    blocks_4t, cache_meta = load_p2_4t_cache(p2_dir / "teacher_cache", suite, uniq_smis)
    if rofe4t_p.exists() and blocks_4t is not None:
        Z_4t_rofe, meta_4t = apply_p2_rofe_npz(rofe4t_p, blocks_4t, rot_seed=rofe_seed)
        reps["4T-190k-RoFE-512"] = Z_4t_rofe
        availability["4T-190k-RoFE-512"] = {
            "available": True,
            "role": "primary",
            "cache_meta": cache_meta,
            **meta_4t,
        }
    else:
        reasons = []
        if not rofe4t_p.exists():
            reasons.append(f"missing transform {rofe4t_p}")
        if blocks_4t is None:
            reasons.append(f"missing 4T teacher cache under {p2_dir / 'teacher_cache'} for suite={suite}")
        availability["4T-190k-RoFE-512"] = {
            "available": False,
            "role": "primary",
            "expected_transform": str(rofe4t_p),
            "cache_meta": cache_meta,
            "reason": "; ".join(reasons),
        }

    if mode == "primary":
        # Independent multi-seed sensitivity (s42, s2026) — NEVER ensembled with s1701
        if include_multiseed:
            for mname, sd_val, rel_p in OMNI_SENSITIVITY_SEEDS:
                ck = REPO_ROOT / rel_p
                if ck.exists():
                    mp_s, agg_s = _load_mp_and_agg(str(ck))
                    Z_s = _encode_smiles_frozen(mp_s.to(device), agg_s.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy().astype(np.float32)
                    del mp_s, agg_s
                    reps[mname] = Z_s[:, :512]
                    availability[mname] = {"available": True, "source": str(ck), "seed": sd_val, "dim": 512, "role": "multiseed_sensitivity"}
                else:
                    availability[mname] = {"available": False, "expected_path": str(ck), "seed": sd_val, "role": "multiseed_sensitivity"}

        # Undistilled baby-512 baseline (if checkpoint present)
        baby512_p = REPO_ROOT / "runs/baby-512/export/mp.pt"
        if not baby512_p.exists():
            baby512_p = REPO_ROOT / "runs/baby-512/export/foundation.pt"
        if baby512_p.exists():
            mp_b, agg_b = _load_mp_and_agg(str(baby512_p))
            Z_b = _encode_smiles_frozen(mp_b.to(device), agg_b.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy().astype(np.float32)
            del mp_b, agg_b
            reps["baby-512"] = Z_b
            availability["baby-512"] = {"available": True, "source": str(baby512_p), "dim": int(Z_b.shape[1]), "role": "secondary"}
        else:
            availability["baby-512"] = {"available": False, "expected_path": str(baby512_p), "role": "secondary"}

        # Classical raw features (RDKit2D + ECFP4, preprocessed strictly per-subset!)
        reps["_raw_rdkit2d"] = _compute_rdkit2d(uniq_smis).astype(np.float32)
        reps["_raw_ecfp4"] = _ecfp4_dense(uniq_smis).astype(np.float32)
        availability["RDKit2D+ECFP4-SVD64"] = {"available": True, "role": "secondary", "note": "Subset-only median impute/scale + TruncatedSVD(min(64, N-1))."}
        availability["Hyb-128"] = {"available": True, "role": "secondary", "note": "Baby-Omni[:128] + subset-only RDKit2D+ECFP4-SVD64."}
        availability["Auto-MRL"] = {"available": True, "role": "secondary", "note": "Subset-only inner CV over {64, 128, 512}; deterministic 512d fallback."}

    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return reps, availability


# ---------------------------------------------------------------------------
# 6. WSL2 Main Learning-Curve & Cross-Predictor Execution Harnesses
# ---------------------------------------------------------------------------


def _build_summary_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# Paper #1 P3 Label-Efficiency Learning Curves (`{payload['suite']}` / `{payload['mode']}`)",
        "",
        f"- **Elapsed**: {payload['elapsed_s']} s | **Draws**: {payload['n_draws']} | **Bootstrap B**: {payload['n_boot']}",
        f"- **Split Mode**: `{payload['split_mode']}` | **Scaffold-Balanced**: `{payload['scaffold_balanced']}`",
        "",
        "## Primary Contrasts (Low-N: N in {64, 128, 256}, Holm M=2)",
    ]
    dec = payload.get("primary_decision_summary", {})
    pc = dec.get("primary_contrasts", {})
    for cname, info in pc.items():
        if info.get("available") is False:
            lines.append(f"- **{cname}**: unavailable ({info.get('note', '')})")
        else:
            lines.append(
                f"- **{cname}**: macro mean `{info.get('suite_low_n_macro_mean_pct')}%` "
                f"(95% CI `{info.get('suite_low_n_macro_mean_ci95')}`, median `{info.get('suite_low_n_macro_median_pct')}%`, "
                f"raw `p={info.get('p_two_sided')}`, Holm `M=2 p={info.get('p_holm_m2')}`)"
            )
    td = dec.get("title_decision", {})
    lines.extend(
        [
            "",
            "## Automated Title Decision (Protocol Lock §4)",
            f"- **Retain `data-efficient` in title**: `{td.get('retain_data_efficient_title')}`",
            f"- **Recommended title**: *{td.get('recommended_title')}*",
            f"- **Criteria**: `{td.get('criteria')}`",
            "",
            "## Per-Task Censored Crossing vs CheMeleon-2048 Full-Train",
            "| Task | Metric | CheMeleon full | Baby-Omni crossing | Eff. ratio |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for tname, tinfo in payload.get("tasks", {}).items():
        cr = tinfo.get("crossing_vs_chemeleon_full", {})
        lines.append(
            f"| {tname} | {tinfo.get('metric')} | {cr.get('target_val')} | "
            f"`{cr.get('bracket_label')}` | `{cr.get('efficiency_ratio', {}).get('label')}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_p3_suite(
    *,
    out_dir: Path,
    suite: str = "external11",
    mode: str = "pilot",
    split_mode: str = "grouped",
    n_draws: int = DEFAULT_N_DRAWS,
    n_boot: int = DEFAULT_N_BOOT,
    rofe_seed: int = DEFAULT_ROFE_SEED,
    p2_dir: Path = DEFAULT_P2_DIR,
    scaffold_balanced: bool = False,
    include_multiseed: bool = True,
) -> dict[str, Any]:
    """Execute P3 fixed-test learning curves on External-11 (primary) or ExpansionRx-9 (secondary)."""
    import torch
    from baby_chemeleon.tabular_eval import resolve_default_weights

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()

    tdc_split_audits: list[dict[str, Any]] = []
    if suite == "external11":
        cache_dir = REPO_ROOT / "data" / "benchmarks" / "external_untouched_s2"
        if not cache_dir.exists():
            raise FileNotFoundError(f"External-11 cache not materialized at {cache_dir} (run on WSL2)")
        tasks, tdc_split_audits = load_audited_external11_tasks(cache_dir, split_mode=split_mode)
        retro_note = (
            "External-11 tasks were excluded from initial design and are now evaluated under "
            "a locked retrospective protocol (7 official ASAP + 4 audited grouped-Murcko TDC)."
        )
    elif suite == "expansionrx":
        bench_dir = REPO_ROOT / "data" / "benchmarks"
        if not bench_dir.exists():
            raise FileNotFoundError(f"Benchmarks dir not materialized at {bench_dir} (run on WSL2)")
        tasks = load_expansionrx_tasks(bench_dir)
        retro_note = "OpenADMET ExpansionRx-9 secondary P3 suite (official blind train/test splits)."
    else:
        raise ValueError(f"Unsupported suite: {suite}")

    n_grid = PILOT_N_GRID if mode == "pilot" else DEFAULT_N_GRID

    uniq_smis: list[str] = []
    seen: set[str] = set()
    for t in tasks:
        for s in t.smiles_train + t.smiles_test:
            if s not in seen:
                seen.add(s)
                uniq_smis.append(s)
    s2i = {s: i for i, s in enumerate(uniq_smis)}

    reps, availability = _materialize_representations(
        uniq_smis,
        suite=suite,
        mode=mode,
        p2_dir=p2_dir,
        rofe_seed=rofe_seed,
        include_multiseed=(include_multiseed and mode == "primary"),
        device=device,
    )

    active_models: list[str] = [m for m in PRIMARY_MODELS if m in reps]
    if mode == "primary":
        for m in ("RDKit2D+ECFP4-SVD64", "Hyb-128", "Auto-MRL"):
            active_models.append(m)
        if "baby-512" in reps:
            active_models.append("baby-512")

    multiseed_models = [m for m, _, _ in OMNI_SENSITIVITY_SEEDS if m in reps]
    low_n_plus_full_labels = {str(n) for n in LOW_N_GRID} | {"full"}

    manifests: dict[str, Any] = {}
    task_results: dict[str, Any] = {}

    # Collect per-task predictions for joint suite low-N bootstrap
    suite_preds_vs_chem: dict[str, dict[str, Any]] = {}
    suite_preds_vs_4t: dict[str, dict[str, Any]] = {}
    multiseed_suite_preds_vs_chem: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in multiseed_models}
    multiseed_suite_preds_vs_4t: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in multiseed_models}

    for t_idx_loop, t in enumerate(tasks, start=1):
        t_task0 = time.perf_counter()
        tri_all = np.array([s2i[s] for s in t.smiles_train], dtype=np.int64)
        tei = np.array([s2i[s] for s in t.smiles_test], dtype=np.int64)
        scaffolds_tr = [murcko_scaffold_safe(s) for s in t.smiles_train]
        scaffolds_te = [murcko_scaffold_safe(s) for s in t.smiles_test]

        man = generate_paired_nested_subsets(
            len(t.y_train),
            t.y_train,
            task_name=t.name,
            task_type=t.task_type,
            n_grid=n_grid,
            n_draws=n_draws,
            groups=scaffolds_tr if scaffold_balanced else None,
            scaffold_balanced=scaffold_balanced,
        )
        manifests[t.name] = {k: v for k, v in man.items() if k != "draws"}
        manifests[t.name]["panel"] = t.panel
        manifests[t.name]["split_policy"] = t.split_policy
        manifests[t.name]["n_test"] = int(len(t.y_test))
        manifests[t.name]["n_test_scaffolds"] = int(len(set(scaffolds_te)))

        per_n_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        per_n_preds: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
        per_n_draw_ids: dict[str, list[int]] = defaultdict(list)
        per_n_infeasible_draws: dict[str, int] = defaultdict(int)
        auto_mrl_diag: dict[str, dict[str, Any]] = defaultdict(lambda: {"selected_dims": defaultdict(int), "n_fallback_512": 0})

        full_pred_cache: dict[str, np.ndarray] = {}
        full_indices_ref: list[int] | None = None
        full_auto_mrl_cache: tuple[int, bool, np.ndarray] | None = None

        for draw in man["draws"]:
            draw_id = int(draw["draw_id"])
            for n_lbl, sub in draw["subsets"].items():
                if not sub["feasible"]:
                    per_n_infeasible_draws[n_lbl] += 1
                    continue
                per_n_draw_ids[n_lbl].append(draw_id)
                sub_idx = np.asarray(sub["indices"], dtype=np.int64)
                tr_sub = tri_all[sub_idx]
                y_sub = t.y_train[sub_idx]

                is_cached_full = (
                    n_lbl == "full"
                    and full_indices_ref is not None
                    and sub["indices"] == full_indices_ref
                )
                if n_lbl == "full" and full_indices_ref is None:
                    full_indices_ref = list(sub["indices"])

                cls_tr = cls_te = None
                if mode == "primary" and not is_cached_full:
                    cls_tr, cls_te, _ = _subset_build_classical_features(
                        reps["_raw_rdkit2d"][tr_sub],
                        reps["_raw_rdkit2d"][tei],
                        reps["_raw_ecfp4"][tr_sub],
                        reps["_raw_ecfp4"][tei],
                        max_svd=64,
                        seed=42,
                    )

                # Evaluate main active models (excluding Auto-MRL, done right after Baby-Omni_512)
                for mname in active_models:
                    if mname == "Auto-MRL":
                        continue
                    if is_cached_full and mname in full_pred_cache:
                        yp_arr = full_pred_cache[mname]
                    else:
                        if mname == "RDKit2D+ECFP4-SVD64":
                            assert cls_tr is not None and cls_te is not None
                            Xtr, Xte = _subset_impute_std_clip(cls_tr, cls_te)
                        elif mname == "Hyb-128":
                            assert cls_tr is not None and cls_te is not None
                            Xtr_raw = np.hstack([reps["Baby-Omni_512"][tr_sub, :128], cls_tr])
                            Xte_raw = np.hstack([reps["Baby-Omni_512"][tei, :128], cls_te])
                            Xtr, Xte = _subset_impute_std_clip(Xtr_raw, Xte_raw)
                        else:
                            Xtr, Xte = _subset_impute_std_clip(reps[mname][tr_sub], reps[mname][tei])

                        yp_arr = _fit_predict_p3(
                            "tabpfn35-full",
                            t.task_type,
                            Xtr,
                            y_sub,
                            Xte,
                            weights=weights,
                            seed=42,
                        )
                        if n_lbl == "full":
                            full_pred_cache[mname] = yp_arr

                    sc = compute_metric_safe(t.y_test, yp_arr, t.metric)
                    per_n_scores[n_lbl][mname].append(float(sc))
                    per_n_preds[n_lbl][mname].append(yp_arr)

                # Subset-only Auto-MRL (primary mode)
                if "Auto-MRL" in active_models:
                    if is_cached_full and full_auto_mrl_cache is not None:
                        sel_d, fb_used, yp_auto = full_auto_mrl_cache
                    else:
                        cv_seed = deterministic_seed_sha256(f"p3_automrl:{t.name}:d{draw_id}:{n_lbl}")
                        sel_d, fb_used, _ = _subset_only_auto_mrl_select_dim(
                            reps["Baby-Omni_512"][tr_sub],
                            y_sub,
                            task_type=t.task_type,
                            metric=t.metric,
                            higher_is_better=t.higher_is_better,
                            weights=weights,
                            seed=cv_seed,
                        )
                        if sel_d == 512:
                            yp_auto = per_n_preds[n_lbl]["Baby-Omni_512"][-1]
                        else:
                            Xtr_a, Xte_a = _subset_impute_std_clip(
                                reps["Baby-Omni_512"][tr_sub, :sel_d],
                                reps["Baby-Omni_512"][tei, :sel_d],
                            )
                            yp_auto = _fit_predict_p3(
                                "tabpfn35-full",
                                t.task_type,
                                Xtr_a,
                                y_sub,
                                Xte_a,
                                weights=weights,
                                seed=42,
                            )
                        if n_lbl == "full":
                            full_auto_mrl_cache = (sel_d, fb_used, yp_auto)

                    auto_mrl_diag[n_lbl]["selected_dims"][str(sel_d)] += 1
                    if fb_used:
                        auto_mrl_diag[n_lbl]["n_fallback_512"] += 1
                    sc_auto = compute_metric_safe(t.y_test, yp_auto, t.metric)
                    per_n_scores[n_lbl]["Auto-MRL"].append(float(sc_auto))
                    per_n_preds[n_lbl]["Auto-MRL"].append(yp_auto)

                # Independent multi-seed sensitivity (s42, s2026) on low-N grid + full
                if multiseed_models and n_lbl in low_n_plus_full_labels:
                    for ms_name in multiseed_models:
                        if is_cached_full and ms_name in full_pred_cache:
                            yp_ms = full_pred_cache[ms_name]
                        else:
                            Xtr_ms, Xte_ms = _subset_impute_std_clip(reps[ms_name][tr_sub], reps[ms_name][tei])
                            yp_ms = _fit_predict_p3(
                                "tabpfn35-full",
                                t.task_type,
                                Xtr_ms,
                                y_sub,
                                Xte_ms,
                                weights=weights,
                                seed=42,
                            )
                            if n_lbl == "full":
                                full_pred_cache[ms_name] = yp_ms
                        sc_ms = compute_metric_safe(t.y_test, yp_ms, t.metric)
                        per_n_scores[n_lbl][ms_name].append(float(sc_ms))
                        per_n_preds[n_lbl][ms_name].append(yp_ms)

        # Summarize curves, common-grid AULC, censored crossing, and per-N paired bootstrap
        obs_ns = sorted([int(k) if k != "full" else len(t.y_train) for k in per_n_scores.keys()])
        n_feas_map = {
            str(nv if nv != len(t.y_train) else "full"): {
                "n_actual": int(nv),
                "n_feasible_draws": len(per_n_draw_ids["full" if nv == len(t.y_train) else str(nv)]),
                "n_infeasible_draws": int(per_n_infeasible_draws["full" if nv == len(t.y_train) else str(nv)]),
            }
            for nv in obs_ns
        }

        curve_summary: dict[str, dict[str, Any]] = {}
        for mname in active_models:
            means, sds = [], []
            for nv in obs_ns:
                lbl = "full" if nv == len(t.y_train) else str(nv)
                vals = per_n_scores[lbl][mname]
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            aulc = compute_common_grid_aulc(obs_ns, means, higher_is_better=t.higher_is_better) if len(obs_ns) >= 2 else {}
            curve_summary[mname] = {
                "ns": obs_ns,
                "mean_scores": [round(x, 5) for x in means],
                "sd_scores_across_draws": [round(x, 5) for x in sds],
                "aulc": aulc,
            }

        # Multi-seed sensitivity per-task curves (independent seeds, never ensembled)
        ms_curves: dict[str, dict[str, Any]] = {}
        for ms_name in multiseed_models:
            ms_obs_ns = [
                nv for nv in obs_ns
                if len(per_n_scores["full" if nv == len(t.y_train) else str(nv)].get(ms_name, [])) > 0
            ]
            if ms_obs_ns:
                ms_means = [
                    float(np.mean(per_n_scores["full" if nv == len(t.y_train) else str(nv)][ms_name]))
                    for nv in ms_obs_ns
                ]
                ms_curves[ms_name] = {
                    "ns": ms_obs_ns,
                    "mean_scores": [round(x, 5) for x in ms_means],
                }

        # Blinded-to-results reference target: CheMeleon-2048 full-train
        chem_full_target = curve_summary["CheMeleon-2048"]["mean_scores"][-1]
        crossings: dict[str, Any] = {}
        for mname in active_models:
            crossings[mname] = compute_censored_crossing_bracket(
                obs_ns,
                curve_summary[mname]["mean_scores"],
                chem_full_target,
                higher_is_better=t.higher_is_better,
                ref_n=len(t.y_train),
            )

        # Per-N paired draw + test-cluster bootstrap vs CheMeleon-2048 and 4T-190k-RoFE-512
        per_n_boot_vs_chem: dict[str, Any] = {}
        per_n_boot_vs_4t: dict[str, Any] = {}
        by_n_chem: dict[int, dict[str, Any]] = {}
        by_n_4t: dict[int, dict[str, Any]] = {}
        ms_by_n_chem: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in multiseed_models}
        ms_by_n_4t: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in multiseed_models}

        for nv in obs_ns:
            lbl = "full" if nv == len(t.y_train) else str(nv)
            pa_o = np.asarray(per_n_preds[lbl]["Baby-Omni_512"], dtype=np.float64)
            pb_c = np.asarray(per_n_preds[lbl]["CheMeleon-2048"], dtype=np.float64)
            sd_c = deterministic_seed_sha256(f"p3_boot:{t.name}:N{lbl}:omni_vs_chem")
            per_n_boot_vs_chem[lbl] = paired_draw_cluster_bootstrap(
                t.y_test, pa_o, pb_c, t.metric, t.higher_is_better,
                groups=scaffolds_te, n_boot=n_boot, seed=sd_c,
            )
            if nv in LOW_N_GRID:
                by_n_chem[nv] = {"preds_a": pa_o, "preds_b": pb_c, "draw_ids": list(per_n_draw_ids[lbl])}
                for ms_name in multiseed_models:
                    if ms_name in per_n_preds[lbl]:
                        ms_by_n_chem[ms_name][nv] = {
                            "preds_a": np.asarray(per_n_preds[lbl][ms_name], dtype=np.float64),
                            "preds_b": pb_c,
                            "draw_ids": list(per_n_draw_ids[lbl]),
                        }

            if "4T-190k-RoFE-512" in active_models:
                pb_4t = np.asarray(per_n_preds[lbl]["4T-190k-RoFE-512"], dtype=np.float64)
                sd_4 = deterministic_seed_sha256(f"p3_boot:{t.name}:N{lbl}:omni_vs_4t")
                per_n_boot_vs_4t[lbl] = paired_draw_cluster_bootstrap(
                    t.y_test, pa_o, pb_4t, t.metric, t.higher_is_better,
                    groups=scaffolds_te, n_boot=n_boot, seed=sd_4,
                )
                if nv in LOW_N_GRID:
                    by_n_4t[nv] = {"preds_a": pa_o, "preds_b": pb_4t, "draw_ids": list(per_n_draw_ids[lbl])}
                    for ms_name in multiseed_models:
                        if ms_name in per_n_preds[lbl]:
                            ms_by_n_4t[ms_name][nv] = {
                                "preds_a": np.asarray(per_n_preds[lbl][ms_name], dtype=np.float64),
                                "preds_b": pb_4t,
                                "draw_ids": list(per_n_draw_ids[lbl]),
                            }

        suite_preds_vs_chem[t.name] = {
            "y_true": t.y_test,
            "metric": t.metric,
            "higher_is_better": t.higher_is_better,
            "groups": scaffolds_te,
            "panel": t.panel,
            "by_n": by_n_chem,
        }
        if "4T-190k-RoFE-512" in active_models:
            suite_preds_vs_4t[t.name] = {
                "y_true": t.y_test,
                "metric": t.metric,
                "higher_is_better": t.higher_is_better,
                "groups": scaffolds_te,
                "panel": t.panel,
                "by_n": by_n_4t,
            }
        for ms_name in multiseed_models:
            multiseed_suite_preds_vs_chem[ms_name][t.name] = {
                "y_true": t.y_test,
                "metric": t.metric,
                "higher_is_better": t.higher_is_better,
                "groups": scaffolds_te,
                "panel": t.panel,
                "by_n": ms_by_n_chem[ms_name],
            }
            if "4T-190k-RoFE-512" in active_models:
                multiseed_suite_preds_vs_4t[ms_name][t.name] = {
                    "y_true": t.y_test,
                    "metric": t.metric,
                    "higher_is_better": t.higher_is_better,
                    "groups": scaffolds_te,
                    "panel": t.panel,
                    "by_n": ms_by_n_4t[ms_name],
                }

        task_results[t.name] = {
            "suite": t.suite,
            "panel": t.panel,
            "task_type": t.task_type,
            "metric": t.metric,
            "higher_is_better": bool(t.higher_is_better),
            "split_policy": t.split_policy,
            "n_train_full": int(len(t.y_train)),
            "n_test": int(len(t.y_test)),
            "n_test_scaffolds": int(len(set(scaffolds_te))),
            "feasibility_by_n": n_feas_map,
            "curves": curve_summary,
            "multiseed_curves": ms_curves,
            "crossing_vs_chemeleon_full": crossings["Baby-Omni_512"],
            "all_crossings_vs_chemeleon_full": crossings,
            "paired_bootstrap_vs_chemeleon": per_n_boot_vs_chem,
            "paired_bootstrap_vs_4t_rofe": per_n_boot_vs_4t,
            "auto_mrl_diagnostics": {
                k: {"selected_dims": dict(v["selected_dims"]), "n_fallback_512": int(v["n_fallback_512"])}
                for k, v in auto_mrl_diag.items()
            },
            "elapsed_s": round(time.perf_counter() - t_task0, 2),
        }
        print(
            f"  [P3 {suite}/{mode}] {t_idx_loop:2d}/{len(tasks)} {t.name}: "
            f"crossing={crossings['Baby-Omni_512']['bracket_label']} "
            f"({task_results[t.name]['elapsed_s']}s)",
            flush=True,
        )

    # Suite-level primary statistics (low-N macro mean & median, Holm M=2, title decision)
    low_n_used = tuple(n for n in LOW_N_GRID if n in n_grid)
    boot_suite_vs_chem = suite_low_n_paired_bootstrap(
        suite_preds_vs_chem,
        low_n_grid=low_n_used,
        n_boot=n_boot,
        seed=deterministic_seed_sha256(f"p3_suite_boot:{suite}:{mode}:omni_vs_chem"),
    )
    boot_suite_vs_4t: dict[str, Any] | None = None
    if "4T-190k-RoFE-512" in active_models:
        boot_suite_vs_4t = suite_low_n_paired_bootstrap(
            suite_preds_vs_4t,
            low_n_grid=low_n_used,
            n_boot=n_boot,
            seed=deterministic_seed_sha256(f"p3_suite_boot:{suite}:{mode}:omni_vs_4t"),
        )

    primary_decision = evaluate_primary_contrasts_and_title_decision(
        boot_suite_vs_chem,
        boot_suite_vs_4t,
    )

    # Multi-seed sensitivity summary (independent seeds 1701, 42, 2026 reported separately + mean ± s.d.)
    multiseed_sensitivity: dict[str, Any] = {}
    if multiseed_models:
        per_seed_vs_chem: dict[str, Any] = {
            "s1701": {
                "suite_low_n_macro_mean_pct": boot_suite_vs_chem.get("suite_low_n_macro_mean_pct"),
                "suite_low_n_macro_median_pct": boot_suite_vs_chem.get("suite_low_n_macro_median_pct"),
                "suite_low_n_macro_mean_ci95": boot_suite_vs_chem.get("suite_low_n_macro_mean_ci95"),
            }
        }
        per_seed_vs_4t: dict[str, Any] = {}
        if boot_suite_vs_4t is not None:
            per_seed_vs_4t["s1701"] = {
                "suite_low_n_macro_mean_pct": boot_suite_vs_4t.get("suite_low_n_macro_mean_pct"),
                "suite_low_n_macro_median_pct": boot_suite_vs_4t.get("suite_low_n_macro_median_pct"),
                "suite_low_n_macro_mean_ci95": boot_suite_vs_4t.get("suite_low_n_macro_mean_ci95"),
            }
        for ms_name in multiseed_models:
            tag = ms_name.rsplit("_", 1)[-1]
            res_c = suite_low_n_paired_bootstrap(
                multiseed_suite_preds_vs_chem[ms_name],
                low_n_grid=low_n_used,
                n_boot=n_boot,
                seed=deterministic_seed_sha256(f"p3_suite_boot:{suite}:{mode}:{ms_name}_vs_chem"),
            )
            per_seed_vs_chem[tag] = {
                "suite_low_n_macro_mean_pct": res_c.get("suite_low_n_macro_mean_pct"),
                "suite_low_n_macro_median_pct": res_c.get("suite_low_n_macro_median_pct"),
                "suite_low_n_macro_mean_ci95": res_c.get("suite_low_n_macro_mean_ci95"),
                "p_two_sided": res_c.get("p_two_sided"),
            }
            if boot_suite_vs_4t is not None:
                res_4 = suite_low_n_paired_bootstrap(
                    multiseed_suite_preds_vs_4t[ms_name],
                    low_n_grid=low_n_used,
                    n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p3_suite_boot:{suite}:{mode}:{ms_name}_vs_4t"),
                )
                per_seed_vs_4t[tag] = {
                    "suite_low_n_macro_mean_pct": res_4.get("suite_low_n_macro_mean_pct"),
                    "suite_low_n_macro_median_pct": res_4.get("suite_low_n_macro_median_pct"),
                    "suite_low_n_macro_mean_ci95": res_4.get("suite_low_n_macro_mean_ci95"),
                    "p_two_sided": res_4.get("p_two_sided"),
                }

        c_vals = [float(v["suite_low_n_macro_mean_pct"]) for v in per_seed_vs_chem.values() if v["suite_low_n_macro_mean_pct"] is not None]
        multiseed_sensitivity["note"] = "Independent encoder seeds (s1701, s42, s2026) evaluated separately (zero prediction ensembling)."
        multiseed_sensitivity["vs_chemeleon"] = {
            "per_seed": per_seed_vs_chem,
            "n_seeds": len(c_vals),
            "mean_across_seeds_pct": round(float(np.mean(c_vals)), 4) if c_vals else None,
            "sd_across_seeds_pct": round(float(np.std(c_vals, ddof=1)), 4) if len(c_vals) > 1 else 0.0,
        }
        if per_seed_vs_4t:
            v4_vals = [float(v["suite_low_n_macro_mean_pct"]) for v in per_seed_vs_4t.values() if v["suite_low_n_macro_mean_pct"] is not None]
            multiseed_sensitivity["vs_4t_rofe"] = {
                "per_seed": per_seed_vs_4t,
                "n_seeds": len(v4_vals),
                "mean_across_seeds_pct": round(float(np.mean(v4_vals)), 4) if v4_vals else None,
                "sd_across_seeds_pct": round(float(np.std(v4_vals, ddof=1)), 4) if len(v4_vals) > 1 else 0.0,
            }

    # Suite AULC macro summary across all active models
    aulc_suite_summary: dict[str, Any] = {}
    for mname in active_models:
        vals = [
            tinfo["curves"][mname]["aulc"]["normalized_aulc_error_lower_better"]
            for tinfo in task_results.values()
            if "normalized_aulc_error_lower_better" in tinfo["curves"][mname].get("aulc", {})
        ]
        if vals:
            aulc_suite_summary[mname] = {
                "n_tasks": len(vals),
                "mean_normalized_aulc_error": round(float(np.mean(vals)), 6),
                "median_normalized_aulc_error": round(float(np.median(vals)), 6),
            }

    payload = {
        "suite": suite,
        "mode": mode,
        "pilot_warning": (
            "Pilot mode is for timing/VRAM profiling only; never use pilot scores for model selection or title decisions."
            if mode == "pilot"
            else None
        ),
        "split_mode": split_mode,
        "scaffold_balanced": bool(scaffold_balanced),
        "retrospective_note": retro_note,
        "n_draws": int(n_draws),
        "n_boot": int(n_boot),
        "rofe_seed": int(rofe_seed),
        "n_grid_requested": list(n_grid),
        "low_n_grid_evaluated": list(low_n_used),
        "active_models": active_models,
        "model_availability": availability,
        "tdc_split_diff_audit": tdc_split_audits,
        "manifests": manifests,
        "suite_low_n_bootstrap_vs_chemeleon": boot_suite_vs_chem,
        "suite_low_n_bootstrap_vs_4t_rofe": boot_suite_vs_4t,
        "primary_decision_summary": primary_decision,
        "multiseed_sensitivity": multiseed_sensitivity,
        "aulc_suite_summary": aulc_suite_summary,
        "tasks": task_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_all_finite_json(payload, "label_efficiency_results")

    prefix = f"{mode}" if suite == "external11" else f"{suite}_{mode}"
    if scaffold_balanced:
        prefix = f"{prefix}_scbal"
    (out_dir / f"{prefix}_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / f"{prefix}_summary.md").write_text(_build_summary_markdown(payload))
    return payload


def run_p3_cross_predictor(
    *,
    out_dir: Path,
    mode: str = "primary",
    split_mode: str = "grouped",
    n_draws: int = DEFAULT_N_DRAWS,
    n_boot: int = DEFAULT_N_BOOT,
    rofe_seed: int = DEFAULT_ROFE_SEED,
    p2_dir: Path = DEFAULT_P2_DIR,
    include_tabfm: bool = False,
) -> dict[str, Any]:
    """Run P3 cross-predictor check on the 4 pre-specified External-11 tasks."""
    import torch
    from baby_chemeleon.tabular_eval import resolve_default_weights

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()

    cache_dir = REPO_ROOT / "data" / "benchmarks" / "external_untouched_s2"
    if not cache_dir.exists():
        raise FileNotFoundError(f"External-11 cache not materialized at {cache_dir} (run on WSL2)")

    all_tasks, tdc_audits = load_audited_external11_tasks(cache_dir, split_mode=split_mode)
    tasks = [t for t in all_tasks if t.name in CROSS_PREDICTOR_TASKS]
    n_grid = PILOT_N_GRID if mode == "pilot" else DEFAULT_N_GRID
    low_n_used = tuple(n for n in LOW_N_GRID if n in n_grid)

    uniq_smis: list[str] = []
    seen: set[str] = set()
    for t in tasks:
        for s in t.smiles_train + t.smiles_test:
            if s not in seen:
                seen.add(s)
                uniq_smis.append(s)
    s2i = {s: i for i, s in enumerate(uniq_smis)}

    reps, availability = _materialize_representations(
        uniq_smis,
        suite="external11",
        mode="pilot",  # Primary 4 representations only for cross-predictor comparison
        p2_dir=p2_dir,
        rofe_seed=rofe_seed,
        include_multiseed=False,
        device=device,
    )
    active_models = [m for m in PRIMARY_MODELS if m in reps]

    predictors = list(DEFAULT_CROSS_PREDICTORS)
    sdm_predictors: dict[str, Any] = {}
    predictor_availability: dict[str, dict[str, Any]] = {p: {"available": True} for p in predictors}
    if include_tabfm:
        try:
            from exp_followup_sdm_tfms import SDMPredictor

            sdm_predictors["tabfm"] = SDMPredictor("tabfm", device=device, num_estimators=8)
            predictors.append("tabfm")
            predictor_availability["tabfm"] = {"available": True}
        except Exception as exc:
            predictor_availability["tabfm"] = {"available": False, "reason": str(exc)}

    by_predictor: dict[str, Any] = {}
    try:
        for pred_name in predictors:
            tp0 = time.perf_counter()
            pred_tasks_out: dict[str, Any] = {}
            suite_vs_chem: dict[str, dict[str, Any]] = {}
            suite_vs_4t: dict[str, dict[str, Any]] = {}

            for t in tasks:
                tri_all = np.array([s2i[s] for s in t.smiles_train], dtype=np.int64)
                tei = np.array([s2i[s] for s in t.smiles_test], dtype=np.int64)
                scaffolds_te = [murcko_scaffold_safe(s) for s in t.smiles_test]
                man = generate_paired_nested_subsets(
                    len(t.y_train),
                    t.y_train,
                    task_name=t.name,
                    task_type=t.task_type,
                    n_grid=n_grid,
                    n_draws=n_draws,
                )

                per_n_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
                per_n_preds: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
                per_n_dids: dict[str, list[int]] = defaultdict(list)
                full_cache: dict[str, np.ndarray] = {}
                full_ref: list[int] | None = None

                for draw in man["draws"]:
                    did = int(draw["draw_id"])
                    for n_lbl, sub in draw["subsets"].items():
                        if not sub["feasible"]:
                            continue
                        per_n_dids[n_lbl].append(did)
                        sub_idx = np.asarray(sub["indices"], dtype=np.int64)
                        tr_sub = tri_all[sub_idx]
                        y_sub = t.y_train[sub_idx]

                        is_cached_full = n_lbl == "full" and full_ref is not None and sub["indices"] == full_ref
                        if n_lbl == "full" and full_ref is None:
                            full_ref = list(sub["indices"])

                        for mname in active_models:
                            if is_cached_full and mname in full_cache:
                                yp = full_cache[mname]
                            else:
                                Xtr, Xte = _subset_impute_std_clip(reps[mname][tr_sub], reps[mname][tei])
                                yp = _fit_predict_p3(
                                    pred_name,
                                    t.task_type,
                                    Xtr,
                                    y_sub,
                                    Xte,
                                    weights=weights,
                                    seed=42,
                                    sdm_predictors=sdm_predictors,
                                )
                                if n_lbl == "full":
                                    full_cache[mname] = yp
                            sc = compute_metric_safe(t.y_test, yp, t.metric)
                            per_n_scores[n_lbl][mname].append(float(sc))
                            per_n_preds[n_lbl][mname].append(yp)

                obs_ns = sorted([int(k) if k != "full" else len(t.y_train) for k in per_n_scores.keys()])
                curves: dict[str, Any] = {}
                for mname in active_models:
                    means = [
                        float(np.mean(per_n_scores["full" if nv == len(t.y_train) else str(nv)][mname]))
                        for nv in obs_ns
                    ]
                    aulc = compute_common_grid_aulc(obs_ns, means, higher_is_better=t.higher_is_better) if len(obs_ns) >= 2 else {}
                    curves[mname] = {"ns": obs_ns, "mean_scores": [round(x, 5) for x in means], "aulc": aulc}

                chem_target = curves["CheMeleon-2048"]["mean_scores"][-1]
                crossing = compute_censored_crossing_bracket(
                    obs_ns,
                    curves["Baby-Omni_512"]["mean_scores"],
                    chem_target,
                    higher_is_better=t.higher_is_better,
                    ref_n=len(t.y_train),
                )

                by_n_c: dict[int, dict[str, Any]] = {}
                by_n_4: dict[int, dict[str, Any]] = {}
                for nv in obs_ns:
                    if nv in low_n_used:
                        lbl = "full" if nv == len(t.y_train) else str(nv)
                        pa = np.asarray(per_n_preds[lbl]["Baby-Omni_512"], dtype=np.float64)
                        pc = np.asarray(per_n_preds[lbl]["CheMeleon-2048"], dtype=np.float64)
                        by_n_c[nv] = {"preds_a": pa, "preds_b": pc, "draw_ids": list(per_n_dids[lbl])}
                        if "4T-190k-RoFE-512" in active_models:
                            p4 = np.asarray(per_n_preds[lbl]["4T-190k-RoFE-512"], dtype=np.float64)
                            by_n_4[nv] = {"preds_a": pa, "preds_b": p4, "draw_ids": list(per_n_dids[lbl])}

                suite_vs_chem[t.name] = {
                    "y_true": t.y_test,
                    "metric": t.metric,
                    "higher_is_better": t.higher_is_better,
                    "groups": scaffolds_te,
                    "panel": t.panel,
                    "by_n": by_n_c,
                }
                if "4T-190k-RoFE-512" in active_models:
                    suite_vs_4t[t.name] = {
                        "y_true": t.y_test,
                        "metric": t.metric,
                        "higher_is_better": t.higher_is_better,
                        "groups": scaffolds_te,
                        "panel": t.panel,
                        "by_n": by_n_4,
                    }

                pred_tasks_out[t.name] = {
                    "metric": t.metric,
                    "higher_is_better": bool(t.higher_is_better),
                    "curves": curves,
                    "crossing_vs_chemeleon_full": crossing,
                }

            boot_c = suite_low_n_paired_bootstrap(
                suite_vs_chem,
                low_n_grid=low_n_used,
                n_boot=n_boot,
                seed=deterministic_seed_sha256(f"p3_xpred:{pred_name}:{mode}:vs_chem"),
            )
            boot_4 = (
                suite_low_n_paired_bootstrap(
                    suite_vs_4t,
                    low_n_grid=low_n_used,
                    n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p3_xpred:{pred_name}:{mode}:vs_4t"),
                )
                if "4T-190k-RoFE-512" in active_models
                else None
            )
            by_predictor[pred_name] = {
                "low_n_bootstrap_vs_chemeleon": boot_c,
                "low_n_bootstrap_vs_4t_rofe": boot_4,
                "tasks": pred_tasks_out,
                "elapsed_s": round(time.perf_counter() - tp0, 2),
            }
            print(
                f"  [P3 cross-predictor] {pred_name}: low-N macro vs CheMeleon="
                f"{boot_c.get('suite_low_n_macro_mean_pct')}% ({by_predictor[pred_name]['elapsed_s']}s)",
                flush=True,
            )
    finally:
        for obj in sdm_predictors.values():
            if hasattr(obj, "close"):
                obj.close()

    payload = {
        "mode": mode,
        "split_mode": split_mode,
        "tasks_evaluated": [t.name for t in tasks],
        "predictors_evaluated": predictors,
        "predictor_availability": predictor_availability,
        "active_models": active_models,
        "model_availability": availability,
        "tdc_split_diff_audit": [a for a in tdc_audits if a["task_name"] in CROSS_PREDICTOR_TASKS],
        "n_draws": int(n_draws),
        "n_boot": int(n_boot),
        "n_grid_requested": list(n_grid),
        "low_n_grid_evaluated": list(low_n_used),
        "by_predictor": by_predictor,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_all_finite_json(payload, "cross_predictor_results")
    (out_dir / f"cross_predictor_{mode}_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper #1 P3 Label-Efficiency Learning Curves (Issue #15)")
    parser.add_argument("--suite", choices=["external11", "expansionrx"], default="external11")
    parser.add_argument("--mode", choices=["pilot", "primary"], default="pilot")
    parser.add_argument("--split-mode", choices=["grouped", "legacy"], default="grouped")
    parser.add_argument("--n-draws", type=int, default=DEFAULT_N_DRAWS)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--rofe-seed", type=int, default=DEFAULT_ROFE_SEED)
    parser.add_argument("--p2-dir", type=Path, default=DEFAULT_P2_DIR)
    parser.add_argument("--scaffold-balanced", action="store_true")
    parser.add_argument("--no-multiseed", action="store_true")
    parser.add_argument("--cross-predictor", action="store_true", help="Also run 4-task cross-predictor check")
    parser.add_argument("--cross-predictor-only", action="store_true", help="Run ONLY the 4-task cross-predictor check")
    parser.add_argument("--include-tabfm", action="store_true", help="Include NVIDIA TabFM in cross-predictor check")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    if not args.cross_predictor_only:
        run_p3_suite(
            out_dir=args.out_dir,
            suite=args.suite,
            mode=args.mode,
            split_mode=args.split_mode,
            n_draws=args.n_draws,
            n_boot=args.n_boot,
            rofe_seed=args.rofe_seed,
            p2_dir=args.p2_dir,
            scaffold_balanced=args.scaffold_balanced,
            include_multiseed=not args.no_multiseed,
        )

    if args.cross_predictor or args.cross_predictor_only:
        run_p3_cross_predictor(
            out_dir=args.out_dir,
            mode=args.mode,
            split_mode=args.split_mode,
            n_draws=args.n_draws,
            n_boot=args.n_boot,
            rofe_seed=args.rofe_seed,
            p2_dir=args.p2_dir,
            include_tabfm=args.include_tabfm,
        )


if __name__ == "__main__":
    main()
