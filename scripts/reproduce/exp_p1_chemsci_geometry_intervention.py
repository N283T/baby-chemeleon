#!/usr/bin/env python3
"""Paper #1 (Chemical Science) — P1 Experiment (GitHub Issue #13):
Fixed-Information, Fixed-Dimension Invertible Geometric Interventions,
Mechanism Controls, Oracle Undo, Train-Only Decorrelation Rescue,
Real-Embedding Connection, and Stage 2 External / Cross-TFM Verification.

Stage 1 (`--stage stage1` on blind ExpansionRx-9):
  - Part A: Append expansion re-verification (`d -> 4d`, `rho in {0, 0.5, 0.8, 0.95, 0.999, 1.0}`,
    3 seeds `101/202/303`) logging BOTH requested `rho` AND realized empirical pairwise `|r|`,
    explicitly contrasting `clip=10.0` vs `clip=None`.
  - Part B–D: Fixed-d invertible block upper-triangular shear `A_s = I + sU` (`s in {0, 0.3, 1.0, 2.0}`,
    `det=1`, `cond <= 1e3`), all 5 mechanism controls (`identity`, `permutation_sign`, `haar_orthogonal`,
    `diagonal_rescale`, `sv_matched_control`), global-scale Ridge mathematical invariance control +
    `TabPFN-3.5`, `TabICLv2`, `LightGBM`, `RidgeCV` (`linear`), preprocessing ablation
    (`global_scale_no_clip` vs `train_std_clip10`), oracle `A_s^{-1}` undo, and train-only rescues
    (`shrinkage_zca` eps `1e-2`/`1e-1`/`1e-4`, `pca_haar_full_d`, `shrinkage_cholesky`) across 3 seeds.
  - Part E: Descriptive connection to real embeddings (`Omni[:64/128]`, `1T-CheMeleon`, `1T-Monroe`,
    `CheM PCA/RoFE`, `CheMeleon-2048`) reporting realized geometry metrics + train-only whitening
    on native embeddings (honestly reporting negative rescue if whitening fails).
  - Pre-specified primary statistics: per-seed + 3-seed mean aggregation (never prediction-ensembled),
    paired `B=5,000` Murcko cluster bootstrap (+ molecule sensitivity), and Holm M=2 primary contrast
    (`shear_s1` vs `identity` on `Omni_64` & `CheMeleon_PCA64`).

Stage 2 (`--stage stage2`):
  - Retrospective locked External-11 (`TabPFN-3.5`, audited grouped Murcko splits on the 4 TDC tasks)
    for `Omni_64` and `CheMeleon_PCA64`.
  - Cross-TFM check (`TabFM`, `KumoTabular-Large`, `Causilo 1.5`) via NVIDIA `sdm` on representative
    endpoints (`ASAP_LogD`, `TDC_HIA_Hou`, plus ExpansionRx `LogD` / `HLM` subset), gracefully
    skipping and logging clearly if `sdm` is unavailable.

Outputs under `runs/exp_p1_chemsci/geometry/`. Does NOT alter existing `runs/` or Paper #2.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ortho_group
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from exp_p1_chemsci_audit import (  # noqa: E402
        DEFAULT_BOOT_B,
        assert_all_finite_json,
        canonical_smiles_safe,
        compute_metric_safe,
        deterministic_seed_sha256,
        holm_bonferroni,
        murcko_scaffold_safe,
        murcko_split_80_20_grouped,
        paired_bootstrap_exact,
    )

    _HAS_AUDIT_RDKIT = True
except ImportError:
    # Isolated NVIDIA `sdm` venv may not have `rdkit` installed; provide pure-Python/sklearn
    # equivalents needed for `--stage stage2 --sdm-only` while guarding chemistry functions.
    from sklearn.metrics import average_precision_score, log_loss, r2_score, roc_auc_score  # noqa: E402

    _HAS_AUDIT_RDKIT = False
    DEFAULT_BOOT_B = 5000

    def deterministic_seed_sha256(name: str, base_seed: int = 2026) -> int:
        digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big")

    def assert_all_finite_json(obj: Any, path: str = "$") -> None:
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"Non-finite float {obj!r} at {path}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                assert_all_finite_json(v, f"{path}.{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                assert_all_finite_json(v, f"{path}[{i}]")

    def compute_metric_safe(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        if metric in ("mae", "mean_absolute_error"):
            return float(np.mean(np.abs(yt - yp)))
        if metric == "rmse":
            return float(np.sqrt(np.mean((yt - yp) ** 2)))
        if metric in ("mse", "mean_squared_error"):
            return float(np.mean((yt - yp) ** 2))
        if metric == "rae":
            denom = float(np.mean(np.abs(yt - np.mean(yt))))
            return float("nan") if denom < 1e-12 else float(np.mean(np.abs(yt - yp)) / denom)
        if metric == "r2":
            return float("nan") if float(np.var(yt)) < 1e-12 else float(r2_score(yt, yp))
        if metric in ("roc_auc", "auroc"):
            return float("nan") if len(np.unique(yt)) < 2 else float(roc_auc_score(yt, yp))
        if metric == "pr_auc":
            return float("nan") if len(np.unique(yt)) < 2 else float(average_precision_score(yt, yp))
        if metric == "logloss":
            if len(np.unique(yt)) < 2:
                return float("nan")
            return float(log_loss(yt, np.clip(yp, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        raise ValueError(f"Unsupported metric: {metric}")

    def holm_bonferroni(pvals: list[float]) -> list[float]:
        m = len(pvals)
        if m == 0:
            return []
        order = sorted(range(m), key=lambda i: pvals[i])
        adj = [0.0] * m
        running_max = 0.0
        for rank, idx in enumerate(order):
            running_max = max(running_max, pvals[idx] * (m - rank))
            adj[idx] = min(1.0, running_max)
        return adj

    def canonical_smiles_safe(smi: str) -> str | None:
        raise RuntimeError("canonical_smiles_safe requires RDKit (run outside isolated --sdm-only venv)")

    def murcko_scaffold_safe(smi: str, *, include_chirality: bool = False) -> str:
        raise RuntimeError("murcko_scaffold_safe requires RDKit (run outside isolated --sdm-only venv)")

    def murcko_split_80_20_grouped(smiles: list[str], y: np.ndarray, *, train_frac: float = 0.8) -> dict[str, Any]:
        raise RuntimeError("murcko_split_80_20_grouped requires RDKit (run outside isolated --sdm-only venv)")

    def paired_bootstrap_exact(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("paired_bootstrap_exact requires exp_p1_chemsci_audit + RDKit")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "runs" / "exp_p1_chemsci" / "geometry"

SHEAR_STRENGTHS = (0.0, 0.3, 1.0, 2.0)
APPEND_RHOS = (0.0, 0.5, 0.8, 0.95, 0.999, 1.0)
RNG_SEEDS = (101, 202, 303)
ZCA_EPSILONS = (1e-2, 1e-1, 1e-4)
MAX_CONDITION_NUMBER = 1000.0
PRIMARY_DELTA_RAE_THRESHOLD = 0.010

SDM_DEFAULT_ROOT = Path.home() / "ghq" / "github.com" / "NVIDIA" / "structured-data-models"
SDM_FALLBACK_ROOT = Path("/home/nagaet/ghq/github.com/NVIDIA/structured-data-models")
SDM_MODEL_KEYS = ("tabfm", "kumo-large", "causilo1_5")


# ---------------------------------------------------------------------------
# 1. Pure Mathematical & Geometric Intervention Primitives (Unit-Tested)
# ---------------------------------------------------------------------------


def array_sha256(arr: np.ndarray) -> str:
    """Deterministic SHA-256 hash of a float64 contiguous array."""
    buf = np.ascontiguousarray(arr, dtype=np.float64).tobytes()
    return hashlib.sha256(buf).hexdigest()


def build_upper_triangular_shear(
    d: int,
    s: float,
    seed: int,
    *,
    block_size: int = 8,
    max_cond: float = MAX_CONDITION_NUMBER,
) -> dict[str, Any]:
    """Construct invertible block strictly-upper-triangular shear `A_s = I + s * U`.

    Properties guaranteed by construction (zero access to test data):
      - `det(A_s) == 1.0`, exact rank `d`, analytically invertible.
      - Block-structured strictly upper-triangular `U` normalized per block so that
        `s` controls correlation smoothly without exploding condition number.
      - Hard condition-number cap `cond(A_s) <= max_cond` via exact scalar damping of `U`
        if needed (logged transparently as `effective_s`).
    """
    if d < 2:
        raise ValueError(f"Dimension d must be >= 2, got {d}")
    rng = np.random.default_rng(seed)
    U = np.zeros((d, d), dtype=np.float64)
    bs = max(2, min(block_size, d))
    for st in range(0, d, bs):
        ed = min(d, st + bs)
        k = ed - st
        if k < 2:
            continue
        raw = rng.standard_normal((k, k))
        blk = np.triu(raw, k=1)
        for j in range(1, k):
            col_norm = float(np.linalg.norm(blk[:j, j]))
            if col_norm > 1e-12:
                blk[:j, j] /= col_norm
        U[st:ed, st:ed] = blk

    eff_s = float(s)
    A = np.eye(d, dtype=np.float64) + eff_s * U
    cond = float(np.linalg.cond(A))
    damped = False
    if cond > max_cond and eff_s > 0.0:
        lo, hi = 0.0, eff_s
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            c_mid = float(np.linalg.cond(np.eye(d, dtype=np.float64) + mid * U))
            if c_mid <= max_cond:
                lo = mid
            else:
                hi = mid
        eff_s = lo
        A = np.eye(d, dtype=np.float64) + eff_s * U
        cond = float(np.linalg.cond(A))
        damped = True

    A_inv = np.linalg.inv(A)
    if np.allclose(np.tril(A, k=-1), 0.0, atol=0.0):
        det_val = float(np.prod(np.diag(A)))
    else:
        sign_det, log_abs_det = np.linalg.slogdet(A)
        det_val = float(sign_det * math.exp(log_abs_det)) if math.isfinite(log_abs_det) else float("nan")
    return {
        "matrix": A,
        "inverse": A_inv,
        "d": int(d),
        "requested_s": float(s),
        "effective_s": float(eff_s),
        "damped_for_cond_cap": bool(damped),
        "cond_number": float(cond),
        "rank": int(np.linalg.matrix_rank(A)),
        "det": det_val,
        "matrix_sha256": array_sha256(A),
    }


def verify_invertible_roundtrip(Z: np.ndarray, A: np.ndarray, A_inv: np.ndarray | None = None) -> dict[str, float]:
    """Measure fp64 and fp32 round-trip relative L2 reconstruction error for `Z -> Z @ A -> Z_hat`."""
    Z64 = np.asarray(Z, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    Ai64 = np.linalg.inv(A64) if A_inv is None else np.asarray(A_inv, dtype=np.float64)

    denom64 = max(float(np.linalg.norm(Z64)), 1e-12)
    Z_rec64 = (Z64 @ A64) @ Ai64
    rel_l2_fp64 = float(np.linalg.norm(Z64 - Z_rec64) / denom64)

    Z32 = Z64.astype(np.float32)
    Z_rec32 = ((Z32 @ A64.astype(np.float32)) @ Ai64.astype(np.float32)).astype(np.float64)
    rel_l2_fp32 = float(np.linalg.norm(Z32.astype(np.float64) - Z_rec32) / max(float(np.linalg.norm(Z32)), 1e-12))

    return {
        "rel_l2_fp64": rel_l2_fp64,
        "rel_l2_fp32": rel_l2_fp32,
        "cond_number": float(np.linalg.cond(A64)),
        "rank": float(np.linalg.matrix_rank(A64)),
    }


def build_geometric_controls(
    d: int,
    A_ref: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    """Build matched-dimension control transforms isolating correlation from permutation,
    orthogonal rotation, per-column scaling, and singular-value conditioning.
    """
    rng = np.random.default_rng(seed)

    M_id = np.eye(d, dtype=np.float64)

    perm = rng.permutation(d)
    signs = rng.choice(np.array([-1.0, 1.0]), size=d)
    M_perm = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        M_perm[perm[j], j] = signs[j]

    M_haar = np.asarray(ortho_group.rvs(dim=d, random_state=rng), dtype=np.float64)

    col_norms = np.linalg.norm(A_ref, axis=0)
    M_diag = np.diag(np.where(col_norms > 1e-8, col_norms, 1.0))

    _, sv, _ = np.linalg.svd(A_ref, full_matrices=False)
    U_r = np.asarray(ortho_group.rvs(dim=d, random_state=rng), dtype=np.float64)
    V_r = np.asarray(ortho_group.rvs(dim=d, random_state=rng), dtype=np.float64)
    M_sv = U_r @ np.diag(sv) @ V_r.T

    return {
        "identity": M_id,
        "permutation_sign": M_perm,
        "haar_orthogonal": M_haar,
        "diagonal_rescale": M_diag,
        "sv_matched_control": M_sv,
    }


def compute_empirical_geometry(Z: np.ndarray) -> dict[str, float]:
    """Compute realized pairwise correlation, participation ratio, RankMe, and condition number."""
    X = np.asarray(Z, dtype=np.float64)
    n, d = X.shape
    stds = X.std(axis=0)
    live = stds > 1e-8
    Xl = X[:, live]
    if Xl.shape[1] >= 2:
        C = np.corrcoef(Xl, rowvar=False)
        C = np.nan_to_num(C, nan=0.0)
        iu = np.triu_indices(C.shape[0], k=1)
        abs_r = np.abs(C[iu])
        mean_abs_r = float(abs_r.mean())
        frac_gt05 = float((abs_r > 0.5).mean())
        frac_gt08 = float((abs_r > 0.8).mean())
        frac_gt095 = float((abs_r > 0.95).mean())
        eig_c = np.clip(np.linalg.eigvalsh(C)[::-1], 0.0, None)
        pr_corr = float((eig_c.sum() ** 2) / max(float((eig_c ** 2).sum()), 1e-12))
    else:
        mean_abs_r = frac_gt05 = frac_gt08 = frac_gt095 = 0.0
        pr_corr = 1.0

    Xc = X - X.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    p = sv / max(float(sv.sum()), 1e-12)
    p = p[p > 1e-12]
    rankme = float(np.exp(-np.sum(p * np.log(p))))
    cond = float(sv[0] / max(sv[-1], 1e-12)) if len(sv) > 1 else 1.0

    return {
        "n": int(n),
        "d": int(d),
        "live_dims": int(live.sum()),
        "mean_abs_r": round(mean_abs_r, 5),
        "frac_abs_r_gt05": round(frac_gt05, 5),
        "frac_abs_r_gt08": round(frac_gt08, 5),
        "frac_abs_r_gt095": round(frac_gt095, 5),
        "pr_corr": round(pr_corr, 4),
        "pr_corr_frac": round(pr_corr / max(d, 1), 5),
        "rankme": round(rankme, 4),
        "rankme_frac": round(rankme / max(d, 1), 5),
        "cond_data": round(min(cond, 1e12), 4),
    }


def preprocess_pair(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    mode: str = "train_std_clip10",
    clip_val: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Train-only standardization / scaling with explicit clip-rate diagnostics."""
    Xtr64 = np.asarray(X_tr, dtype=np.float64)
    Xte64 = np.asarray(X_te, dtype=np.float64)

    if mode == "none":
        return Xtr64.astype(np.float32), Xte64.astype(np.float32), {"clip_rate_tr": 0.0, "clip_rate_te": 0.0}

    if mode == "global_scale_no_clip":
        mu = Xtr64.mean(axis=0, keepdims=True)
        Xc_tr = Xtr64 - mu
        Xc_te = Xte64 - mu
        gscale = math.sqrt(max(float(np.mean(Xc_tr ** 2)), 1e-12))
        return (
            (Xc_tr / gscale).astype(np.float32),
            (Xc_te / gscale).astype(np.float32),
            {"clip_rate_tr": 0.0, "clip_rate_te": 0.0, "global_scale": round(gscale, 6)},
        )

    sc = StandardScaler().fit(Xtr64)
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    Ztr = sc.transform(Xtr64)
    Zte = sc.transform(Xte64)
    if mode == "train_std_no_clip":
        return Ztr.astype(np.float32), Zte.astype(np.float32), {"clip_rate_tr": 0.0, "clip_rate_te": 0.0}
    if mode == "train_std_clip10":
        cr_tr = float(np.mean(np.abs(Ztr) > clip_val))
        cr_te = float(np.mean(np.abs(Zte) > clip_val))
        return (
            np.clip(Ztr, -clip_val, clip_val).astype(np.float32),
            np.clip(Zte, -clip_val, clip_val).astype(np.float32),
            {"clip_rate_tr": round(cr_tr, 6), "clip_rate_te": round(cr_te, 6)},
        )
    raise ValueError(f"Unsupported preprocess mode: {mode}")


def fit_train_pca_full_rank(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    d: int,
    *,
    rotate_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train-only constant-column filter + standardization + unwhitened PCA(d) (+ optional Haar rotation)."""
    Xtr64 = np.asarray(X_tr, dtype=np.float64)
    Xte64 = np.asarray(X_te, dtype=np.float64)
    stds = Xtr64.std(axis=0)
    keep = stds > 1e-8
    if not np.any(keep):
        raise ValueError("All columns are constant on training fold")
    Xtr_k = Xtr64[:, keep]
    Xte_k = Xte64[:, keep]
    sc = StandardScaler().fit(Xtr_k)
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    Ztr_s = sc.transform(Xtr_k)
    Zte_s = sc.transform(Xte_k)

    k = int(min(d, Ztr_s.shape[0] - 1, Ztr_s.shape[1]))
    pca = PCA(n_components=k, whiten=False, random_state=42)
    Ptr = pca.fit_transform(Ztr_s)
    Pte = pca.transform(Zte_s)
    if rotate_seed is not None:
        R = np.asarray(ortho_group.rvs(dim=k, random_state=np.random.default_rng(rotate_seed)), dtype=np.float64)
        Ptr = Ptr @ R
        Pte = Pte @ R
    meta = {
        "requested_d": int(d),
        "effective_d": int(k),
        "n_live_in": int(keep.sum()),
        "explained_variance_ratio_sum": round(float(np.sum(pca.explained_variance_ratio_)), 5),
        "rotate_seed": rotate_seed,
    }
    return Ptr.astype(np.float64), Pte.astype(np.float64), meta


def fit_apply_train_only_rescue(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    method: str,
    *,
    shrinkage_eps: float = 1e-2,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit decorrelation / rescue map strictly on `Z_tr` and apply to `(Z_tr, Z_te)`."""
    Xtr = np.asarray(Z_tr, dtype=np.float64)
    Xte = np.asarray(Z_te, dtype=np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc_tr = Xtr - mu
    Xc_te = Xte - mu
    n, d = Xc_tr.shape

    if method == "shrinkage_zca":
        cov = (Xc_tr.T @ Xc_tr) / max(n - 1, 1)
        tr_scale = float(np.trace(cov)) / max(d, 1)
        cov_reg = (1.0 - shrinkage_eps) * cov + shrinkage_eps * tr_scale * np.eye(d)
        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        eigvals = np.clip(eigvals, 1e-8, None)
        W = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        return (Xc_tr @ W).astype(np.float64), (Xc_te @ W).astype(np.float64)

    if method == "shrinkage_cholesky":
        cov = (Xc_tr.T @ Xc_tr) / max(n - 1, 1)
        tr_scale = float(np.trace(cov)) / max(d, 1)
        cov_reg = (1.0 - shrinkage_eps) * cov + shrinkage_eps * tr_scale * np.eye(d)
        L = np.linalg.cholesky(cov_reg)
        W = np.linalg.inv(L).T
        return (Xc_tr @ W).astype(np.float64), (Xc_te @ W).astype(np.float64)

    if method == "pca_haar_full_d":
        k = min(d, n - 1)
        pca = PCA(n_components=k, whiten=False, random_state=42)
        Ptr = pca.fit_transform(Xc_tr)
        Pte = pca.transform(Xc_te)
        R = np.asarray(ortho_group.rvs(dim=k, random_state=np.random.default_rng(seed)), dtype=np.float64)
        return (Ptr @ R).astype(np.float64), (Pte @ R).astype(np.float64)

    raise ValueError(f"Unknown rescue method: {method}")


def global_scale_ridge_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    alphas: np.ndarray | None = None,
) -> np.ndarray:
    """Isotropic RidgeCV with global scalar scaling ONLY (mathematically invariant to any
    shared orthogonal transform `X -> X @ Q` with `Q in O(d)`).
    """
    Xtr, Xte, _ = preprocess_pair(X_tr, X_te, mode="global_scale_no_clip")
    grid = np.logspace(-3, 5, 25) if alphas is None else np.asarray(alphas, dtype=np.float64)
    reg = RidgeCV(alphas=grid)
    reg.fit(Xtr.astype(np.float64), np.asarray(y_tr, dtype=np.float64))
    return reg.predict(Xte.astype(np.float64)).astype(np.float64)


def build_append_redundant(
    X_tr_raw: np.ndarray,
    X_te_raw: np.ndarray,
    *,
    rho: float,
    n_copies: int = 3,
    mode: str = "copy",
    seed: int = 101,
    clip_val: float | None = 10.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Constant-MI-at-construction redundant append (`d -> (1+n_copies)*d`) logging
    both requested mixing parameter `rho` AND realized empirical pairwise `|r|` + clip rates.
    """
    pp_mode = "train_std_clip10" if clip_val is not None else "train_std_no_clip"
    # Standardize base features strictly on train WITHOUT pre-clipping so clip_val=10 vs None
    # is isolated at a single transparent boundary and clip_rate reflects all clipped entries.
    X0_tr, X0_te, _ = preprocess_pair(X_tr_raw, X_te_raw, mode="train_std_no_clip")
    rng = np.random.default_rng(seed)
    n_tr, d = X0_tr.shape
    n_te = X0_te.shape[0]
    m_add = n_copies * d
    s_noise = math.sqrt(max(0.0, 1.0 - rho * rho))

    if mode == "copy":
        tr_blocks = [X0_tr.astype(np.float64)]
        te_blocks = [X0_te.astype(np.float64)]
        for _ in range(n_copies):
            tr_blocks.append(rho * X0_tr + s_noise * rng.standard_normal((n_tr, d)))
            te_blocks.append(rho * X0_te + s_noise * rng.standard_normal((n_te, d)))
        Ztr_raw = np.hstack(tr_blocks)
        Zte_raw = np.hstack(te_blocks)
    elif mode == "lincomb_dense":
        R = rng.standard_normal((d, m_add))
        S_tr = X0_tr.astype(np.float64) @ R
        S_te = X0_te.astype(np.float64) @ R
        mu_s = S_tr.mean(axis=0, keepdims=True)
        std_s = np.where(S_tr.std(axis=0, keepdims=True) < 1e-8, 1.0, S_tr.std(axis=0, keepdims=True))
        S_tr = (S_tr - mu_s) / std_s
        S_te = (S_te - mu_s) / std_s
        add_tr = rho * S_tr + s_noise * rng.standard_normal((n_tr, m_add))
        add_te = rho * S_te + s_noise * rng.standard_normal((n_te, m_add))
        Ztr_raw = np.hstack([X0_tr.astype(np.float64), add_tr])
        Zte_raw = np.hstack([X0_te.astype(np.float64), add_te])
    else:
        raise ValueError(f"Unsupported append mode: {mode}")

    Ztr, Zte, clip_info = preprocess_pair(Ztr_raw, Zte_raw, mode=pp_mode, clip_val=clip_val or 10.0)
    geom = compute_empirical_geometry(Ztr)
    meta = {
        "requested_rho": float(rho),
        "mode": mode,
        "clip_val": None if clip_val is None else float(clip_val),
        **clip_info,
        **geom,
    }
    return Ztr, Zte, meta


# ---------------------------------------------------------------------------
# 2. Pure Multi-Seed Aggregation & Paired Cluster Bootstrap (Unit-Tested)
# ---------------------------------------------------------------------------


def aggregate_per_seed_scores(
    per_seed_scores: dict[str, dict[str, dict[str, dict[str, float]]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate `per_seed[seed][predictor][condition][endpoint]` into per-seed MA-RAE
    and multi-seed `mean ± s.d.` (strictly averaging per-seed metrics, never predictions).
    """
    seeds = sorted(per_seed_scores.keys(), key=lambda x: int(x) if x.isdigit() else x)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if not seeds:
        return out
    predictors = list(per_seed_scores[seeds[0]].keys())
    for pred in predictors:
        out[pred] = {}
        conds = list(per_seed_scores[seeds[0]][pred].keys())
        for cond in conds:
            seed_means: dict[str, float] = {}
            ep_across_seeds: dict[str, list[float]] = defaultdict(list)
            for sd in seeds:
                ep_map = per_seed_scores[sd][pred].get(cond, {})
                if not ep_map:
                    continue
                seed_means[sd] = float(np.mean(list(ep_map.values())))
                for ep_name, val in ep_map.items():
                    ep_across_seeds[ep_name].append(float(val))
            vals = list(seed_means.values())
            mean_val = float(np.mean(vals)) if vals else float("nan")
            sd_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[pred][cond] = {
                "n_seeds": int(len(vals)),
                "per_seed_mean": {k: round(v, 5) for k, v in seed_means.items()},
                "mean_across_seeds": round(mean_val, 5),
                "sd_across_seeds": round(sd_val, 5),
                "per_endpoint_mean": {ep: round(float(np.mean(vs)), 5) for ep, vs in ep_across_seeds.items()},
            }
    return out


def multi_seed_paired_ma_rae_bootstrap(
    endpoints_data: list[dict[str, Any]],
    preds_a_by_seed: dict[str, dict[str, np.ndarray]],
    preds_b_by_seed: dict[str, dict[str, np.ndarray]],
    *,
    unit: str = "cluster",
    n_boot: int = DEFAULT_BOOT_B,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap of `delta_MA_RAE = MA_RAE(A) - MA_RAE(B)` across multi-endpoint
    panels and multiple RNG seeds, resampling shared test compounds/scaffolds ONCE per
    replicate and averaging per-seed RAE (NEVER averaging predictions across seeds).

    Positive `delta_ma_rae_a_minus_b` means A has HIGHER (worse) MA-RAE than B.
    """
    seeds = sorted(preds_a_by_seed.keys())
    if not seeds or seeds != sorted(preds_b_by_seed.keys()):
        raise ValueError("Mismatched seed sets between A and B")
    if not endpoints_data:
        raise ValueError("endpoints_data cannot be empty")

    # Build shared resampling unit map across all endpoints (compound-cluster or compound)
    unit_ids: list[str] = []
    unit_to_ep_rows: list[dict[int, list[int]]] = []
    uid_map: dict[str, int] = {}

    ep_y: list[np.ndarray] = []
    ep_pa: list[list[np.ndarray]] = []  # [ep_idx][seed_idx]
    ep_pb: list[list[np.ndarray]] = []
    for ei, ep in enumerate(endpoints_data):
        yt = np.asarray(ep["y_test"], dtype=np.float64)
        ep_y.append(yt)
        ep_pa.append([np.asarray(preds_a_by_seed[sd][ep["name"]], dtype=np.float64) for sd in seeds])
        ep_pb.append([np.asarray(preds_b_by_seed[sd][ep["name"]], dtype=np.float64) for sd in seeds])
        keys = ep["scaffolds"] if unit == "cluster" else ep["smiles"]
        if len(keys) != len(yt):
            raise ValueError(f"Key length mismatch for endpoint {ep['name']}")
        for row_idx, k in enumerate(keys):
            ks = str(k)
            if ks not in uid_map:
                uid_map[ks] = len(unit_ids)
                unit_ids.append(ks)
                unit_to_ep_rows.append(defaultdict(list))
            unit_to_ep_rows[uid_map[ks]][ei].append(row_idx)

    n_units = len(unit_ids)
    n_eps = len(endpoints_data)
    n_seeds = len(seeds)

    # Exact point estimates per seed
    per_seed_ma_a: dict[str, float] = {}
    per_seed_ma_b: dict[str, float] = {}
    per_seed_delta: dict[str, float] = {}
    for si, sd in enumerate(seeds):
        raes_a = [compute_metric_safe(ep_y[ei], ep_pa[ei][si], "rae") for ei in range(n_eps)]
        raes_b = [compute_metric_safe(ep_y[ei], ep_pb[ei][si], "rae") for ei in range(n_eps)]
        ma_a = float(np.mean(raes_a))
        ma_b = float(np.mean(raes_b))
        per_seed_ma_a[sd] = round(ma_a, 6)
        per_seed_ma_b[sd] = round(ma_b, 6)
        per_seed_delta[sd] = round(ma_a - ma_b, 6)

    mean_a = float(np.mean(list(per_seed_ma_a.values())))
    mean_b = float(np.mean(list(per_seed_ma_b.values())))
    point_delta = mean_a - mean_b

    # Precompute compact numpy index arrays per (unit, endpoint) for fast vectorized bootstrap
    # For each endpoint ei, store per-unit row index arrays
    ep_unit_rows: list[list[np.ndarray]] = []
    for ei in range(n_eps):
        arrs = [
            np.asarray(unit_to_ep_rows[u][ei], dtype=np.int64) if ei in unit_to_ep_rows[u] else np.empty(0, dtype=np.int64)
            for u in range(n_units)
        ]
        ep_unit_rows.append(arrs)

    # Precompute per-endpoint absolute errors for each seed: shape (n_seeds, n_rows)
    ep_abs_a = [np.stack([np.abs(ep_y[ei] - ep_pa[ei][si]) for si in range(n_seeds)], axis=0) for ei in range(n_eps)]
    ep_abs_b = [np.stack([np.abs(ep_y[ei] - ep_pb[ei][si]) for si in range(n_seeds)], axis=0) for ei in range(n_eps)]

    # Precompute per-unit sums for fast O(n_units) bootstrap when possible:
    # Note: RAE denominator = mean(|y - mean(y)|) depends on bootstrap sample mean(y_b),
    # so we keep exact index counts per row via bincount weights w_row!
    unit_to_ep_idx_flat: list[tuple[np.ndarray, np.ndarray]] = []
    for ei in range(n_eps):
        u_list = []
        r_list = []
        for u in range(n_units):
            rows = ep_unit_rows[ei][u]
            if len(rows) > 0:
                u_list.append(np.full(len(rows), u, dtype=np.int64))
                r_list.append(rows)
        unit_to_ep_idx_flat.append((np.concatenate(u_list), np.concatenate(r_list)))

    rng = np.random.default_rng(seed)
    boot_deltas: list[float] = []
    n_dropped = 0
    for _ in range(n_boot):
        drawn = rng.integers(0, n_units, size=n_units)
        u_counts = np.bincount(drawn, minlength=n_units).astype(np.float64)
        ep_seed_deltas = np.zeros(n_seeds, dtype=np.float64)
        valid_rep = True
        for ei in range(n_eps):
            u_arr, r_arr = unit_to_ep_idx_flat[ei]
            w_r = u_counts[u_arr]
            # Accumulate row weights per row index (each row belongs to exactly one unit!)
            # Since each row appears once in r_arr, we index directly by r_arr
            w_tot = float(w_r.sum())
            if w_tot <= 0.0:
                valid_rep = False
                break
            yt = ep_y[ei][r_arr]
            y_bar = float(np.dot(w_r, yt) / w_tot)
            denom = float(np.dot(w_r, np.abs(yt - y_bar)) / w_tot)
            if denom < 1e-12:
                valid_rep = False
                break
            mae_a = (ep_abs_a[ei][:, r_arr] @ w_r) / w_tot
            mae_b = (ep_abs_b[ei][:, r_arr] @ w_r) / w_tot
            ep_seed_deltas += (mae_a - mae_b) / denom
        if not valid_rep:
            n_dropped += 1
            continue
        boot_deltas.append(float(np.mean(ep_seed_deltas / float(n_eps))))

    n_valid = len(boot_deltas)
    if n_valid == 0:
        return {
            "unit": unit,
            "n_units": int(n_units),
            "n_endpoints": int(n_eps),
            "n_seeds": int(n_seeds),
            "small_cluster_warning": bool(unit == "cluster" and n_units < 20),
            "per_seed_ma_rae_a": per_seed_ma_a,
            "per_seed_ma_rae_b": per_seed_ma_b,
            "per_seed_delta_a_minus_b": per_seed_delta,
            "mean_ma_rae_a": round(mean_a, 6),
            "mean_ma_rae_b": round(mean_b, 6),
            "delta_ma_rae_a_minus_b": round(point_delta, 6),
            "n_boot_requested": int(n_boot),
            "n_valid_boot": 0,
            "n_dropped_boot": int(n_dropped),
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1), 6),
        }

    arr = np.asarray(boot_deltas, dtype=np.float64)
    lo95, hi95 = [float(x) for x in np.percentile(arr, [2.5, 97.5])]
    k_pos = int(np.sum(arr > 0.0))
    k_neg = int(np.sum(arr < 0.0))
    k_zero = int(np.sum(arr == 0.0))
    p_pos = (k_neg + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_neg = (k_pos + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "unit": unit,
        "n_units": int(n_units),
        "n_endpoints": int(n_eps),
        "n_seeds": int(n_seeds),
        "small_cluster_warning": bool(unit == "cluster" and n_units < 20),
        "per_seed_ma_rae_a": per_seed_ma_a,
        "per_seed_ma_rae_b": per_seed_ma_b,
        "per_seed_delta_a_minus_b": per_seed_delta,
        "mean_ma_rae_a": round(mean_a, 6),
        "mean_ma_rae_b": round(mean_b, 6),
        "delta_ma_rae_a_minus_b": round(point_delta, 6),
        "delta_ma_rae_ci95": [round(lo95, 6), round(hi95, 6)],
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped),
        "valid_frac": round(n_valid / float(n_boot), 6),
        "p_two_sided": round(p_two, 6),
        "p_floor": round(2.0 / (n_valid + 1.0), 6),
    }


def summarize_p1_primary_contrasts(
    endpoints_data: list[dict[str, Any]],
    conditions_by_enc: dict[str, dict[str, Any]],
    *,
    predictor: str = "tabpfn35-full",
    encoders: tuple[str, ...] = ("Omni_64", "CheMeleon_PCA64"),
    n_boot: int = DEFAULT_BOOT_B,
) -> dict[str, Any]:
    """Compute pre-specified Holm M=2 primary contrasts (`shear_s1` vs `identity`)
    across all seeds (individually and 3-seed mean-of-metrics), checking Protocol Lock §2
    decision threshold (`delta >= +0.010`, 95% cluster CI LB > 0, Holm p < 0.05, and
    exceeding `ctrl_diagonal_rescale` & `ctrl_haar_orthogonal`).
    """
    present = [e for e in encoders if e in conditions_by_enc]
    if not present:
        return {}

    raw_contrasts: dict[str, Any] = {}
    pvals_mean: list[float] = []
    cnames: list[str] = []

    for enc_name in present:
        per_seed = conditions_by_enc[enc_name]["per_seed"]
        seeds = sorted(per_seed.keys(), key=lambda x: int(x) if x.isdigit() else x)

        preds_sh: dict[str, dict[str, np.ndarray]] = {}
        preds_id: dict[str, dict[str, np.ndarray]] = {}
        per_seed_cluster_boot: dict[str, Any] = {}
        for sd in seeds:
            p_map = per_seed[sd]["preds"][predictor]
            preds_sh[sd] = {ep["name"]: np.asarray(p_map["shear_s1"][ep["name"]], dtype=np.float64) for ep in endpoints_data}
            id_key = "identity" if "identity" in p_map else "shear_s0"
            preds_id[sd] = {ep["name"]: np.asarray(p_map[id_key][ep["name"]], dtype=np.float64) for ep in endpoints_data}
            per_seed_cluster_boot[sd] = multi_seed_paired_ma_rae_bootstrap(
                endpoints_data,
                {sd: preds_sh[sd]},
                {sd: preds_id[sd]},
                unit="cluster",
                n_boot=n_boot,
                seed=deterministic_seed_sha256(f"p1_primary_seed:{enc_name}:{sd}"),
            )

        boot_cluster_mean = multi_seed_paired_ma_rae_bootstrap(
            endpoints_data,
            preds_sh,
            preds_id,
            unit="cluster",
            n_boot=n_boot,
            seed=deterministic_seed_sha256(f"p1_primary_cluster:{enc_name}"),
        )
        boot_mol_mean = multi_seed_paired_ma_rae_bootstrap(
            endpoints_data,
            preds_sh,
            preds_id,
            unit="molecule",
            n_boot=n_boot,
            seed=deterministic_seed_sha256(f"p1_primary_mol:{enc_name}"),
        )

        # Control deltas (mean across seeds) for Protocol Lock §2 decision check
        agg = aggregate_per_seed_scores({sd: per_seed[sd]["scores"] for sd in seeds}).get(predictor, {})
        id_key = "identity" if "identity" in agg else "shear_s0"
        id_mean = float(agg[id_key]["mean_across_seeds"])
        sh_mean = float(agg["shear_s1"]["mean_across_seeds"])
        diag_mean = float(agg.get("ctrl_diagonal_rescale", {}).get("mean_across_seeds", id_mean))
        haar_mean = float(agg.get("ctrl_haar_orthogonal", {}).get("mean_across_seeds", id_mean))
        delta_sh = sh_mean - id_mean
        delta_diag = diag_mean - id_mean
        delta_haar = haar_mean - id_mean

        cnames.append(enc_name)
        pvals_mean.append(float(boot_cluster_mean["p_two_sided"]))
        raw_contrasts[enc_name] = {
            "predictor": predictor,
            "ma_rae_identity_mean": round(id_mean, 5),
            "ma_rae_shear_s1_mean": round(sh_mean, 5),
            "delta_ma_rae_shear_minus_id": round(delta_sh, 5),
            "delta_ma_rae_diagonal_rescale": round(delta_diag, 5),
            "delta_ma_rae_haar_orthogonal": round(delta_haar, 5),
            "exceeds_controls": bool(delta_sh > max(delta_diag, delta_haar)),
            "cluster_bootstrap_3seed_mean": boot_cluster_mean,
            "molecule_bootstrap_3seed_mean": boot_mol_mean,
            "per_seed_cluster_bootstrap": per_seed_cluster_boot,
        }

    adj = holm_bonferroni(pvals_mean)
    for cname, p_adj in zip(cnames, adj, strict=True):
        entry = raw_contrasts[cname]
        entry["p_holm_m2"] = round(float(p_adj), 6)
        ci_lb = float(entry["cluster_bootstrap_3seed_mean"].get("delta_ma_rae_ci95", [float("nan")])[0])
        passes = bool(
            entry["delta_ma_rae_shear_minus_id"] >= PRIMARY_DELTA_RAE_THRESHOLD
            and math.isfinite(ci_lb)
            and ci_lb > 0.0
            and p_adj < 0.05
            and entry["exceeds_controls"]
        )
        entry["passes_protocol_lock_h1_threshold"] = passes

    return raw_contrasts


# ---------------------------------------------------------------------------
# 3. Optional NVIDIA `sdm` Adapter & Predictor Dispatch
# ---------------------------------------------------------------------------


def try_import_sdm(sdm_root: Path = SDM_DEFAULT_ROOT) -> tuple[Any | None, str | None]:
    """Attempt to import NVIDIA `structured-data-models` (`sdm`) without crashing if absent."""
    for cand in (sdm_root, SDM_DEFAULT_ROOT, SDM_FALLBACK_ROOT):
        if cand.exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    try:
        import sdm  # type: ignore

        return sdm, None
    except Exception as exc:
        return None, f"NVIDIA sdm unavailable ({type(exc).__name__}: {exc})"


class OptionalSDMPredictor:
    """Thin leak-free wrapper around `sdm.models.{TabFM, KumoTabular, Causilo1_5}`."""

    def __init__(self, sdm_mod: Any, model_key: str, device: Any, num_estimators: int = 8) -> None:
        import torch

        self.sdm = sdm_mod
        self.model_key = model_key
        self.device = device
        self.num_estimators = int(num_estimators)
        self.autocast_dtype = torch.bfloat16 if model_key == "tabfm" else torch.float16
        self._models: dict[str, Any] = {}

    def _get(self, task_type: str) -> Any:
        import torch

        if task_type not in self._models:
            for k in list(self._models.keys()):
                del self._models[k]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if self.model_key == "kumo-large":
                self._models[task_type] = self.sdm.models.KumoTabular(task=task_type, size="large", device=self.device)
            elif self.model_key == "causilo1_5":
                self._models[task_type] = self.sdm.models.Causilo1_5(task=task_type, accept_license=True, device=self.device)
            elif self.model_key == "tabfm":
                self._models[task_type] = self.sdm.models.TabFM(task=task_type, accept_license=True, device=self.device)
            else:
                raise ValueError(f"Unsupported SDM model key: {self.model_key}")
        return self._models[task_type]

    def fit_predict(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        task_type: str,
        seed: int = 42,
    ) -> np.ndarray:
        import pandas as pd
        import torch

        model = self._get(task_type)
        x_tr_t = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)).to(self.device)
        x_te_t = torch.from_numpy(np.ascontiguousarray(X_te, dtype=np.float32)).to(self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)

        if task_type == "regression":
            y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32)).unsqueeze(1).to(self.device)
        else:
            y_tr_t = self.sdm.TableTensor.from_pandas(
                pd.DataFrame({"y": y_tr.astype(int)}),
                stypes={"y": "categorical"},
                device=self.device,
            )

        with torch.inference_mode(), torch.amp.autocast(self.device.type, self.autocast_dtype):
            out = model(
                x_context=x_tr_t,
                y_context=y_tr_t,
                x_query=x_te_t,
                num_estimators=self.num_estimators,
                estimator_batch_size=1,
                generator=gen,
            )

        if task_type == "regression":
            yp = out.numerical.float().mean(dim=-1).cpu().numpy().astype(np.float64)
        else:
            df_p = out.to_pandas()
            col1 = "1" if "1" in df_p.columns else df_p.columns[-1]
            yp = df_p[col1].to_numpy(dtype=np.float64)
        del x_tr_t, x_te_t, y_tr_t, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return yp

    def close(self) -> None:
        import torch

        self._models.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _eval_predictor(
    predictor: str,
    task_type: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    weights: dict[str, str | None],
    seed: int = 42,
) -> np.ndarray:
    if predictor == "ridge_global":
        if task_type != "regression":
            raise ValueError("ridge_global only supports regression")
        return global_scale_ridge_predict(X_tr, y_tr, X_te)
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


def _load_minimol_aligned(bench_dir: Path, smiles: list[str]) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Load MiniMol-512 embeddings aligned by exact or canonical SMILES."""
    mm_smi_p = bench_dir / "external" / "minimol512.smiles.txt"
    mm_npy_p = bench_dir / "external" / "minimol512.npy"
    if not (mm_smi_p.exists() and mm_npy_p.exists()):
        return None, {"present": False, "coverage": 0, "total": len(smiles)}
    mm_smis = [x.strip() for x in mm_smi_p.read_text().splitlines() if x.strip()]
    mm_arr = np.load(mm_npy_p)
    exact_map = {s: i for i, s in enumerate(mm_smis)}
    can_map: dict[str, int] = {}
    for i, s in enumerate(mm_smis):
        cs = canonical_smiles_safe(s)
        if cs is not None and cs not in can_map:
            can_map[cs] = i

    idxs: list[int] = []
    missing = 0
    for s in smiles:
        if s in exact_map:
            idxs.append(exact_map[s])
        else:
            cs = canonical_smiles_safe(s)
            if cs is not None and cs in can_map:
                idxs.append(can_map[cs])
            else:
                missing += 1
    meta = {
        "present": True,
        "coverage": int(len(smiles) - missing),
        "total": int(len(smiles)),
        "complete": bool(missing == 0),
    }
    if missing > 0:
        return None, meta
    arr = np.asarray(mm_arr[idxs], dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        meta["nonfinite_rows"] = int((~np.isfinite(arr).all(axis=1)).sum())
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr, meta


def _load_audited_external11(cache_dir: Path) -> list[Any]:
    """Load External-11 with official ASAP splits and audited grouped Murcko splits on the 4 TDC tasks,
    reading `TDC_*.tab` directly in raw file order to match P0 and P3 bit-for-bit.
    """
    import pandas as pd
    from exp_rev_s2_a1_external_and_mrl_cv import ExtTask, _download_or_load_s2_tasks

    tasks = _download_or_load_s2_tasks(cache_dir)
    audited: list[Any] = []
    for t in tasks:
        if t.suite == "tdc_untouched_cls":
            tab_path = cache_dir / f"{t.name}.tab"
            df = pd.read_csv(tab_path, sep="\t")
            sm_all: list[str] = []
            y_all: list[float] = []
            for s, v in zip(df["Drug"], df["Y"], strict=True):
                cs = canonical_smiles_safe(s)
                if cs is not None and np.isfinite(v):
                    sm_all.append(cs)
                    y_all.append(float(v))
            y_arr = np.asarray(y_all, dtype=np.float32)
            sp = murcko_split_80_20_grouped(sm_all, y_arr)
            tri, tei = sp["train_idx"], sp["test_idx"]
            audited.append(
                ExtTask(
                    suite=t.suite,
                    name=t.name,
                    task_type=t.task_type,
                    metric=t.metric,
                    higher_is_better=t.higher_is_better,
                    smiles_train=[sm_all[int(i)] for i in tri],
                    y_train=y_arr[tri],
                    smiles_test=[sm_all[int(i)] for i in tei],
                    y_test=y_arr[tei],
                )
            )
        else:
            audited.append(t)
    return audited


# ---------------------------------------------------------------------------
# 4. Stage 1 Execution Harness: Parts A, B-D, and E on ExpansionRx-9
# ---------------------------------------------------------------------------


def run_stage1_expansionrx(
    *,
    out_dir: Path,
    predictors: list[str],
    seeds: tuple[int, ...] = RNG_SEEDS,
    pilot: bool = False,
    n_boot: int = DEFAULT_BOOT_B,
) -> dict[str, Any]:
    """Run Stage 1 on ExpansionRx-9: Part A (append), Parts B–D (fixed-d shear + controls + rescue),
    and Part E (real native embeddings + train-only whitening).
    """
    import torch
    from baby_chemeleon.benchmarks import load_benchmark_suite
    from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
    from baby_chemeleon.tabular_eval import resolve_default_weights

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()
    bench_dir = REPO_ROOT / "data" / "benchmarks"

    eps = [e for e in load_benchmark_suite("openadmet-expansionrx", bench_dir) if e.suite == "openadmet-expansionrx"]
    if pilot:
        eps = eps[:2]
        seeds = (seeds[0],)
        n_boot = min(n_boot, 1000)

    uniq_smis: list[str] = []
    seen: set[str] = set()
    for ep in eps:
        for s in ep.smiles_train + ep.smiles_test:
            if s not in seen:
                seen.add(s)
                uniq_smis.append(s)
    s2i = {s: i for i, s in enumerate(uniq_smis)}

    mp_o, agg_o = _load_mp_and_agg(str(REPO_ROOT / "runs/distill-omni-v3-jkpna512/export/mp.pt"))
    Z_omni_full = _encode_smiles_frozen(mp_o.to(device), agg_o.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy()
    del mp_o, agg_o

    mp_c, agg_c = _load_mp_and_agg(str(REPO_ROOT / "data/benchmarks/chemeleon_mp.pt"))
    Z_chem_raw = _encode_smiles_frozen(mp_c.to(device), agg_c.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy()
    del mp_c, agg_c
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_specs: list[tuple[str, np.ndarray, bool]] = [
        ("Omni_64", Z_omni_full[:, :64], False),
        ("CheMeleon_PCA64", Z_chem_raw, True),
    ]
    Z_mm, mm_meta = _load_minimol_aligned(bench_dir, uniq_smis)
    if Z_mm is not None and not pilot:
        base_specs.append(("MiniMol_PCA64", Z_mm, True))

    endpoints_data = [
        {
            "name": ep.name,
            "y_test": np.asarray(ep.y_test, dtype=np.float64),
            "smiles": list(ep.smiles_test),
            "scaffolds": [murcko_scaffold_safe(s) for s in ep.smiles_test],
        }
        for ep in eps
    ]

    results: dict[str, Any] = {
        "stage": "pilot" if pilot else "stage1_expansionrx",
        "predictors": list(predictors),
        "seeds": list(seeds),
        "shear_strengths": list(SHEAR_STRENGTHS),
        "append_rhos": list(APPEND_RHOS),
        "zca_epsilons": list(ZCA_EPSILONS),
        "max_cond": MAX_CONDITION_NUMBER,
        "endpoints": [e.name for e in eps],
        "minimol_alignment": mm_meta,
        "part_a_append": {},
        "conditions": {},
        "summary_across_seeds": {},
        "preprocess_ablation": {},
        "part_e_real_embeddings": {},
        "primary_holm_contrasts": {},
    }

    # Precompute base train/test matrices per (encoder, endpoint) once
    ep_base_cache: dict[str, list[tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]]] = {}
    for enc_name, Z_raw, use_pca64 in base_specs:
        items = []
        for ep in eps:
            tri = np.array([s2i[s] for s in ep.smiles_train], dtype=np.int64)
            tei = np.array([s2i[s] for s in ep.smiles_test], dtype=np.int64)
            if use_pca64:
                X0_tr, X0_te, p_meta = fit_train_pca_full_rank(Z_raw[tri], Z_raw[tei], d=64)
            else:
                X0_tr = Z_raw[tri].astype(np.float64)
                X0_te = Z_raw[tei].astype(np.float64)
                p_meta = {"requested_d": 64, "effective_d": int(X0_tr.shape[1])}
            items.append((ep, X0_tr, X0_te, p_meta))
        ep_base_cache[enc_name] = items

    # ------------------------------------------------------------------
    # PART A: Append Expansion Re-Verification (d -> 4d, clip=10 vs None)
    # ------------------------------------------------------------------
    print("=== [P1 Part A] Append Expansion Re-Verification (d=64 -> 256, clip=10 vs None) ===", flush=True)
    append_rhos_run = (0.0, 0.8, 0.999) if pilot else APPEND_RHOS
    for enc_name, _, _ in base_specs:
        enc_a: dict[str, Any] = {}
        for clip_val in (10.0, None):
            clip_lbl = "clip10" if clip_val is not None else "no_clip"
            enc_a[clip_lbl] = {"per_seed": {}, "summary_across_seeds": {}}
            for sd in seeds:
                sd_rec: dict[str, Any] = {"scores": {p: {} for p in predictors}, "geometry": {}}
                # Baseline (d=64) under matched clip policy
                pp_base = "train_std_clip10" if clip_val is not None else "train_std_no_clip"
                for ep, X0_tr, X0_te, _ in ep_base_cache[enc_name]:
                    y_tr = np.asarray(ep.y_train, dtype=np.float64)
                    y_te = np.asarray(ep.y_test, dtype=np.float64)
                    Xb_tr, Xb_te, c_info = preprocess_pair(X0_tr, X0_te, mode=pp_base, clip_val=clip_val or 10.0)
                    if ep.name == eps[0].name:
                        sd_rec["geometry"]["baseline_d64"] = {**c_info, **compute_empirical_geometry(Xb_tr)}
                    for pred_name in predictors:
                        Xtr_u, Xte_u = (
                            preprocess_pair(X0_tr, X0_te, mode="global_scale_no_clip")[:2]
                            if pred_name == "ridge_global"
                            else (Xb_tr, Xb_te)
                        )
                        yp = _eval_predictor(pred_name, "regression", Xtr_u, y_tr, Xte_u, weights=weights, seed=42)
                        sd_rec["scores"][pred_name].setdefault("baseline_d64", {})[ep.name] = round(
                            compute_metric_safe(y_te, yp, "rae"), 5
                        )
                # Append rho sweep (d=64 -> 256)
                for rho in append_rhos_run:
                    r_key = f"append_rho_{rho:g}"
                    for ep, X0_tr, X0_te, _ in ep_base_cache[enc_name]:
                        y_tr = np.asarray(ep.y_train, dtype=np.float64)
                        y_te = np.asarray(ep.y_test, dtype=np.float64)
                        Ztr, Zte, meta_a = build_append_redundant(
                            X0_tr,
                            X0_te,
                            rho=rho,
                            n_copies=3,
                            mode="copy",
                            seed=deterministic_seed_sha256(f"append:{enc_name}:{ep.name}:{rho}:{sd}"),
                            clip_val=clip_val,
                        )
                        if ep.name == eps[0].name:
                            sd_rec["geometry"][r_key] = meta_a
                        for pred_name in predictors:
                            Xtr_u, Xte_u = (
                                preprocess_pair(Ztr, Zte, mode="global_scale_no_clip")[:2]
                                if pred_name == "ridge_global"
                                else (Ztr, Zte)
                            )
                            yp = _eval_predictor(pred_name, "regression", Xtr_u, y_tr, Xte_u, weights=weights, seed=42)
                            sd_rec["scores"][pred_name].setdefault(r_key, {})[ep.name] = round(
                                compute_metric_safe(y_te, yp, "rae"), 5
                            )
                enc_a[clip_lbl]["per_seed"][str(sd)] = sd_rec
            enc_a[clip_lbl]["summary_across_seeds"] = aggregate_per_seed_scores(
                {sd_k: v["scores"] for sd_k, v in enc_a[clip_lbl]["per_seed"].items()}
            )
        results["part_a_append"][enc_name] = enc_a

    # ------------------------------------------------------------------
    # PARTS B-D: Fixed-d Invertible Shear, 5 Controls, Oracle Undo & Rescue
    # ------------------------------------------------------------------
    print("=== [P1 Parts B-D] Fixed-d Invertible Shear, Controls, Oracle Undo & Train-Only Rescue ===", flush=True)
    for enc_name, _, _ in base_specs:
        enc_bucket: dict[str, Any] = {"per_seed": {}, "base_pca_meta": ep_base_cache[enc_name][0][3]}
        for sd in seeds:
            shear_specs = {
                s_val: build_upper_triangular_shear(
                    64, s_val, seed=deterministic_seed_sha256(f"shear:{s_val}:{sd}"), max_cond=MAX_CONDITION_NUMBER
                )
                for s_val in SHEAR_STRENGTHS
            }
            controls = build_geometric_controls(
                64, shear_specs[1.0]["matrix"], seed=deterministic_seed_sha256(f"ctrl:{sd}")
            )
            seed_rec: dict[str, Any] = {
                "preds": {p: {} for p in predictors},
                "scores": {p: {} for p in predictors},
                "roundtrip": {},
                "shear_matrix_meta": {
                    f"shear_s{s_val:g}": {
                        k: v for k, v in spec.items() if k not in ("matrix", "inverse")
                    }
                    for s_val, spec in shear_specs.items()
                },
                "geometry": {},
                "clip_rates": {},
            }

            for ep, X0_tr, X0_te, _ in ep_base_cache[enc_name]:
                y_tr = np.asarray(ep.y_train, dtype=np.float64)
                y_te = np.asarray(ep.y_test, dtype=np.float64)

                # Standardize base Z strictly on train before applying fixed-d invertible maps
                Z0_tr, Z0_te, _ = preprocess_pair(X0_tr, X0_te, mode="train_std_no_clip")
                Z0_tr64, Z0_te64 = Z0_tr.astype(np.float64), Z0_te.astype(np.float64)

                cond_mats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for s_val, spec in shear_specs.items():
                    A = spec["matrix"]
                    key = "identity" if s_val == 0.0 else f"shear_s{s_val:g}"
                    cond_mats[key] = (Z0_tr64 @ A, Z0_te64 @ A)
                    if ep.name == eps[0].name:
                        seed_rec["roundtrip"][key] = verify_invertible_roundtrip(Z0_tr64, A, spec["inverse"])
                for cname, M in controls.items():
                    if cname == "identity":
                        continue
                    cond_mats[f"ctrl_{cname}"] = (Z0_tr64 @ M, Z0_te64 @ M)

                # Oracle undo & train-only rescues applied to shear s=1.0
                Z1_tr, Z1_te = cond_mats["shear_s1"]
                A1_inv = shear_specs[1.0]["inverse"]
                cond_mats["rescue_oracle_inv_s1"] = (Z1_tr @ A1_inv, Z1_te @ A1_inv)
                rescue_specs = [
                    ("rescue_zca_1e-2_s1", "shrinkage_zca", 1e-2),
                    ("rescue_zca_1e-1_s1", "shrinkage_zca", 1e-1),
                    ("rescue_zca_1e-4_s1", "shrinkage_zca", 1e-4),
                    ("rescue_pca_haar_s1", "pca_haar_full_d", 0.0),
                    ("rescue_cholesky_1e-2_s1", "shrinkage_cholesky", 1e-2),
                ]
                for r_name, r_method, r_eps in rescue_specs:
                    cond_mats[r_name] = fit_apply_train_only_rescue(
                        Z1_tr, Z1_te, r_method, shrinkage_eps=r_eps, seed=sd
                    )

                for cond_name, (Ctr, Cte) in cond_mats.items():
                    if ep.name == eps[0].name:
                        seed_rec["geometry"][cond_name] = compute_empirical_geometry(Ctr)
                    for pred_name in predictors:
                        pp_mode = "global_scale_no_clip" if pred_name == "ridge_global" else "train_std_clip10"
                        Xtr_p, Xte_p, clip_info = preprocess_pair(Ctr, Cte, mode=pp_mode)
                        if ep.name == eps[0].name and pred_name == predictors[0]:
                            seed_rec["clip_rates"][cond_name] = clip_info
                        yp = _eval_predictor(pred_name, "regression", Xtr_p, y_tr, Xte_p, weights=weights, seed=42)
                        sc = compute_metric_safe(y_te, yp, "rae")
                        seed_rec["preds"][pred_name].setdefault(cond_name, {})[ep.name] = [round(float(v), 5) for v in yp]
                        seed_rec["scores"][pred_name].setdefault(cond_name, {})[ep.name] = round(sc, 5)

                # Part C(6): Preprocessing ablation (`global_scale_no_clip` vs `train_std_no_clip`) on seed 0 for TabPFN
                if sd == seeds[0] and "tabpfn35-full" in predictors:
                    for pp_ab in ("global_scale_no_clip", "train_std_no_clip"):
                        for cname in ("identity", "shear_s1", "ctrl_haar_orthogonal", "ctrl_diagonal_rescale"):
                            Ctr, Cte = cond_mats[cname]
                            Xtr_p, Xte_p, _ = preprocess_pair(Ctr, Cte, mode=pp_ab)
                            yp = _eval_predictor("tabpfn35-full", "regression", Xtr_p, y_tr, Xte_p, weights=weights, seed=42)
                            results["preprocess_ablation"].setdefault(enc_name, {}).setdefault(pp_ab, {}).setdefault(
                                cname, {}
                            )[ep.name] = round(compute_metric_safe(y_te, yp, "rae"), 5)

            enc_bucket["per_seed"][str(sd)] = seed_rec
        results["conditions"][enc_name] = enc_bucket
        results["summary_across_seeds"][enc_name] = aggregate_per_seed_scores(
            {sd_k: v["scores"] for sd_k, v in enc_bucket["per_seed"].items()}
        )

    # Summarize preprocessing ablation means
    for enc_name, pp_dict in results["preprocess_ablation"].items():
        for pp_ab, cond_dict in pp_dict.items():
            for cname, ep_dict in list(cond_dict.items()):
                cond_dict[cname] = {
                    "ma_rae": round(float(np.mean(list(ep_dict.values()))), 5),
                    "per_endpoint": ep_dict,
                }

    # ------------------------------------------------------------------
    # PART E: Connection to Real Native Embeddings + Train-Only Whitening
    # ------------------------------------------------------------------
    print("=== [P1 Part E] Connection to Real Embeddings + Native Whitening ===", flush=True)
    native_mats: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        "Omni_64": (Z_omni_full[:, :64], {"source": "runs/distill-omni-v3-jkpna512/export/mp.pt", "slice": 64}),
        "Omni_128": (Z_omni_full[:, :128], {"source": "runs/distill-omni-v3-jkpna512/export/mp.pt", "slice": 128}),
        "CheMeleon_2048": (Z_chem_raw, {"source": "data/benchmarks/chemeleon_mp.pt", "slice": 2048}),
    }
    for label, rel_ckpt in [
        ("1T_CheMeleon", "runs/distill-1t-chemeleon-jkpna512/export/mp.pt"),
        ("1T_Monroe", "runs/distill-1t-monroe-jkpna512/export/mp.pt"),
    ]:
        ckpt_p = REPO_ROOT / rel_ckpt
        if ckpt_p.exists():
            mp_t, agg_t = _load_mp_and_agg(str(ckpt_p))
            Zt = _encode_smiles_frozen(mp_t.to(device), agg_t.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy()
            del mp_t, agg_t
            if device.type == "cuda":
                torch.cuda.empty_cache()
            native_mats[f"{label}_64"] = (Zt[:, :64], {"source": rel_ckpt, "slice": 64})
            native_mats[f"{label}_128"] = (Zt[:, :128], {"source": rel_ckpt, "slice": 128})
        else:
            results["part_e_real_embeddings"][f"{label}_skipped"] = f"Checkpoint missing: {rel_ckpt}"

    part_e_preds = [p for p in ("tabpfn35-full", "lgbm", "linear") if p in predictors] or [predictors[0]]
    part_e_entries: dict[str, Any] = {}

    # Native fixed matrices + train-only whitening on native embeddings (skipping 2048d ZCA O(d^3) if slow, keep raw geometry)
    for rep_name, (Z_mat, rep_meta) in native_mats.items():
        rep_rec: dict[str, Any] = {"meta": rep_meta, "geometry_raw": {}, "variants": {}}
        allow_whiten = Z_mat.shape[1] <= 256
        variant_specs: list[tuple[str, str | None, float]] = [("raw", None, 0.0)]
        if allow_whiten:
            variant_specs.extend(
                [
                    ("zca_1e-2", "shrinkage_zca", 1e-2),
                    ("zca_1e-1", "shrinkage_zca", 1e-1),
                    ("zca_1e-4", "shrinkage_zca", 1e-4),
                    ("pca_haar_full_d", "pca_haar_full_d", 0.0),
                    ("cholesky_1e-2", "shrinkage_cholesky", 1e-2),
                ]
            )
        for v_name, r_method, r_eps in variant_specs:
            v_scores: dict[str, dict[str, float]] = {p: {} for p in part_e_preds}
            v_geom: dict[str, Any] = {}
            for ep in eps:
                tri = np.array([s2i[s] for s in ep.smiles_train], dtype=np.int64)
                tei = np.array([s2i[s] for s in ep.smiles_test], dtype=np.int64)
                y_tr = np.asarray(ep.y_train, dtype=np.float64)
                y_te = np.asarray(ep.y_test, dtype=np.float64)
                Xtr_0, Xte_0 = Z_mat[tri].astype(np.float64), Z_mat[tei].astype(np.float64)
                if r_method is not None:
                    Xtr_u, Xte_u = fit_apply_train_only_rescue(Xtr_0, Xte_0, r_method, shrinkage_eps=r_eps, seed=seeds[0])
                else:
                    Xtr_u, Xte_u = Xtr_0, Xte_0
                Xtr_p, Xte_p, c_info = preprocess_pair(Xtr_u, Xte_u, mode="train_std_clip10")
                if ep.name == eps[0].name:
                    v_geom = {**c_info, **compute_empirical_geometry(Xtr_p)}
                for pred_name in part_e_preds:
                    yp = _eval_predictor(pred_name, "regression", Xtr_p, y_tr, Xte_p, weights=weights, seed=42)
                    v_scores[pred_name][ep.name] = round(compute_metric_safe(y_te, yp, "rae"), 5)
            if v_name == "raw":
                rep_rec["geometry_raw"] = v_geom
            rep_rec["variants"][v_name] = {
                "geometry": v_geom,
                "ma_rae": {p: round(float(np.mean(list(m.values()))), 5) for p, m in v_scores.items()},
                "per_endpoint": v_scores,
            }
        part_e_entries[rep_name] = rep_rec

    # CheM train-fit PCA-64/128 and RoFE-64/128 (3 Haar seeds)
    for d_k in (64, 128):
        for kind, rot_list in [(f"CheM_PCA_{d_k}", [None]), (f"CheM_RoFE_{d_k}", list(seeds))]:
            k_scores: dict[str, dict[str, list[float]]] = {p: defaultdict(list) for p in part_e_preds}
            k_geom: dict[str, Any] = {}
            for r_sd in rot_list:
                for ep in eps:
                    tri = np.array([s2i[s] for s in ep.smiles_train], dtype=np.int64)
                    tei = np.array([s2i[s] for s in ep.smiles_test], dtype=np.int64)
                    y_tr = np.asarray(ep.y_train, dtype=np.float64)
                    y_te = np.asarray(ep.y_test, dtype=np.float64)
                    Ptr, Pte, _ = fit_train_pca_full_rank(Z_chem_raw[tri], Z_chem_raw[tei], d=d_k, rotate_seed=r_sd)
                    Xtr_p, Xte_p, c_info = preprocess_pair(Ptr, Pte, mode="train_std_clip10")
                    if ep.name == eps[0].name and r_sd == rot_list[0]:
                        k_geom = {**c_info, **compute_empirical_geometry(Xtr_p)}
                    for pred_name in part_e_preds:
                        yp = _eval_predictor(pred_name, "regression", Xtr_p, y_tr, Xte_p, weights=weights, seed=42)
                        k_scores[pred_name][ep.name].append(compute_metric_safe(y_te, yp, "rae"))
            part_e_entries[kind] = {
                "meta": {"source": "data/benchmarks/chemeleon_mp.pt", "d": d_k, "rot_seeds": rot_list},
                "geometry_raw": k_geom,
                "variants": {
                    "raw": {
                        "geometry": k_geom,
                        "ma_rae": {
                            p: round(float(np.mean([float(np.mean(vs)) for vs in ep_m.values()])), 5)
                            for p, ep_m in k_scores.items()
                        },
                        "per_endpoint": {
                            p: {ep_n: round(float(np.mean(vs)), 5) for ep_n, vs in ep_m.items()}
                            for p, ep_m in k_scores.items()
                        },
                    }
                },
            }

    results["part_e_real_embeddings"] = {
        "note": "Descriptive observational association only; never causal for teacher-content differences.",
        "representations": part_e_entries,
    }

    # ------------------------------------------------------------------
    # Primary Pre-Specified Holm Family (M=2, B=5,000 Murcko Cluster Bootstrap)
    # ------------------------------------------------------------------
    if "tabpfn35-full" in predictors:
        results["primary_holm_contrasts"] = summarize_p1_primary_contrasts(
            endpoints_data,
            results["conditions"],
            predictor="tabpfn35-full",
            encoders=("Omni_64", "CheMeleon_PCA64"),
            n_boot=n_boot,
        )

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_all_finite_json(results, "geometry_stage1_results")
    out_p = out_dir / ("pilot_results.json" if pilot else "stage1_results.json")
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_p} in {results['elapsed_s']}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# 5. Stage 2 Execution Harness: Retrospective Locked External-11 + Cross-TFM SDM
# ---------------------------------------------------------------------------


def _save_sdm_inputs_npz(path: Path, rep_tasks: list[dict[str, Any]]) -> Path:
    """Save representative Stage 2 endpoint arrays so an isolated NVIDIA `sdm` venv can run
    `--stage stage2 --sdm-only` without needing `chemprop`/`tabpfn`/`rdkit` installed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = [
        {
            "name": rt["name"],
            "task_type": rt["task_type"],
            "metric": rt["metric"],
            "higher_is_better": bool(rt["higher_is_better"]),
        }
        for rt in rep_tasks
    ]
    arrays: dict[str, Any] = {"meta_json": np.asarray(json.dumps(meta), dtype=str)}
    for i, rt in enumerate(rep_tasks):
        arrays[f"X_tr_{i}"] = np.asarray(rt["X_tr"], dtype=np.float64)
        arrays[f"y_tr_{i}"] = np.asarray(rt["y_tr"], dtype=np.float64)
        arrays[f"X_te_{i}"] = np.asarray(rt["X_te"], dtype=np.float64)
        arrays[f"y_te_{i}"] = np.asarray(rt["y_te"], dtype=np.float64)
    np.savez(path, **arrays)
    return path


def _load_sdm_inputs_npz(path: Path) -> list[dict[str, Any]]:
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"].item()))
        out: list[dict[str, Any]] = []
        for i, m in enumerate(meta):
            out.append(
                {
                    **m,
                    "X_tr": np.asarray(d[f"X_tr_{i}"], dtype=np.float64),
                    "y_tr": np.asarray(d[f"y_tr_{i}"], dtype=np.float64),
                    "X_te": np.asarray(d[f"X_te_{i}"], dtype=np.float64),
                    "y_te": np.asarray(d[f"y_te_{i}"], dtype=np.float64),
                }
            )
    return out


def run_stage2_sdm_from_tasks(
    rep_tasks: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = RNG_SEEDS,
    sdm_root: Path = SDM_DEFAULT_ROOT,
) -> dict[str, Any]:
    """Run cross-TFM fixed-d shear + controls + rescue across NVIDIA `sdm` models."""
    sdm_mod, sdm_err = try_import_sdm(sdm_root)
    sdm_section: dict[str, Any] = {
        "sdm_available": bool(sdm_mod is not None),
        "sdm_skip_reason": sdm_err,
        "models": {},
    }
    if sdm_mod is None:
        print(f"=== [P1 Stage 2 SDM] Skipping cross-TFM SDM check cleanly: {sdm_err} ===", flush=True)
        return sdm_section

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [P1 Stage 2 SDM] Running TabFM, KumoTabular-Large, Causilo 1.5 on representative endpoints ===", flush=True)
    sdm_conds = (
        "identity",
        "shear_s1",
        "ctrl_haar_orthogonal",
        "ctrl_diagonal_rescale",
        "rescue_oracle_inv_s1",
        "rescue_zca_1e-2_s1",
    )
    for mk in SDM_MODEL_KEYS:
        pred = OptionalSDMPredictor(sdm_mod, mk, device=device, num_estimators=8)
        m_out: dict[str, Any] = {"tasks": {}}
        try:
            for rt in rep_tasks:
                Z0_tr, Z0_te, _ = preprocess_pair(rt["X_tr"], rt["X_te"], mode="train_std_no_clip")
                Z0_tr64, Z0_te64 = Z0_tr.astype(np.float64), Z0_te.astype(np.float64)
                d_eff = int(Z0_tr64.shape[1])
                sc_map: dict[str, list[float]] = defaultdict(list)
                for sd in seeds:
                    sp1 = build_upper_triangular_shear(d_eff, 1.0, seed=deterministic_seed_sha256(f"sdm_s1:{sd}"))
                    ctrls = build_geometric_controls(d_eff, sp1["matrix"], seed=deterministic_seed_sha256(f"sdm_ctrl:{sd}"))
                    Z1_tr, Z1_te = Z0_tr64 @ sp1["matrix"], Z0_te64 @ sp1["matrix"]
                    mats = {
                        "identity": (Z0_tr64, Z0_te64),
                        "shear_s1": (Z1_tr, Z1_te),
                        "ctrl_haar_orthogonal": (Z0_tr64 @ ctrls["haar_orthogonal"], Z0_te64 @ ctrls["haar_orthogonal"]),
                        "ctrl_diagonal_rescale": (Z0_tr64 @ ctrls["diagonal_rescale"], Z0_te64 @ ctrls["diagonal_rescale"]),
                        "rescue_oracle_inv_s1": (Z1_tr @ sp1["inverse"], Z1_te @ sp1["inverse"]),
                        "rescue_zca_1e-2_s1": fit_apply_train_only_rescue(Z1_tr, Z1_te, "shrinkage_zca", shrinkage_eps=1e-2, seed=sd),
                    }
                    for cname in sdm_conds:
                        Xtr_p, Xte_p, _ = preprocess_pair(*mats[cname], mode="train_std_clip10")
                        yp = pred.fit_predict(Xtr_p, rt["y_tr"], Xte_p, rt["task_type"], seed=42)
                        sc_map[cname].append(compute_metric_safe(rt["y_te"], yp, rt["metric"]))
                id_m = float(np.mean(sc_map["identity"]))
                sign = 1.0 if rt["higher_is_better"] else -1.0
                m_out["tasks"][rt["name"]] = {
                    "metric": rt["metric"],
                    "higher_is_better": rt["higher_is_better"],
                    "conditions": {
                        c: {
                            "mean": round(float(np.mean(vs)), 5),
                            "sd": round(float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0, 5),
                            "signed_rel_delta_pct_vs_identity": round(
                                100.0 * sign * (float(np.mean(vs)) - id_m) / max(abs(id_m), 1e-12), 3
                            ),
                        }
                        for c, vs in sc_map.items()
                    },
                }
            m_out["completed"] = True
        except Exception as exc:
            m_out["completed"] = False
            m_out["error"] = str(exc)
        finally:
            pred.close()
        sdm_section["models"][mk] = m_out
    return sdm_section


def run_stage2_external_and_sdm(
    *,
    out_dir: Path,
    seeds: tuple[int, ...] = RNG_SEEDS,
    pilot: bool = False,
    n_boot: int = DEFAULT_BOOT_B,
    sdm_root: Path = SDM_DEFAULT_ROOT,
    skip_sdm: bool = False,
    sdm_only: bool = False,
) -> dict[str, Any]:
    """Stage 2: Retrospective locked External-11 (`TabPFN-3.5`) + representative endpoints
    (`ASAP_LogD`, `TDC_HIA_Hou`, ExpansionRx `LogD`/`HLM`) across NVIDIA `sdm` TFMs
    (`TabFM`, `KumoTabular-Large`, `Causilo 1.5`), gracefully skipping SDM if unavailable.
    Supports `--sdm-only` so an isolated `structured-data-models` venv can consume
    `stage2_sdm_inputs.npz` directly without `chemprop`/`tabpfn`/`rdkit`.
    """
    t0 = time.perf_counter()
    sdm_inputs_p = out_dir / "stage2_sdm_inputs.npz"
    out_p = out_dir / "stage2_results.json"

    if sdm_only:
        if not sdm_inputs_p.exists():
            raise FileNotFoundError(
                f"{sdm_inputs_p} missing. Run `--stage stage2 --skip-sdm` in main .venv first to export SDM inputs."
            )
        rep_tasks = _load_sdm_inputs_npz(sdm_inputs_p)
        sdm_section = run_stage2_sdm_from_tasks(rep_tasks, seeds=(seeds[0],) if pilot else seeds, sdm_root=sdm_root)
        sdm_out_p = out_dir / "stage2_sdm_results.json"
        sdm_payload = {"stage": "stage2_sdm_only", "seeds": list(seeds), "cross_tfm_sdm": sdm_section, "elapsed_s": round(time.perf_counter() - t0, 2)}
        assert_all_finite_json(sdm_payload, "geometry_stage2_sdm_results")
        sdm_out_p.write_text(json.dumps(sdm_payload, indent=2) + "\n")
        if out_p.exists():
            merged = json.loads(out_p.read_text())
            merged["cross_tfm_sdm"] = sdm_section
            assert_all_finite_json(merged, "geometry_stage2_merged")
            out_p.write_text(json.dumps(merged, indent=2) + "\n")
        print(f"Saved {sdm_out_p} in {sdm_payload['elapsed_s']}s", flush=True)
        return sdm_payload

    import torch
    from baby_chemeleon.benchmarks import load_benchmark_suite
    from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
    from baby_chemeleon.tabular_eval import resolve_default_weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()
    bench_dir = REPO_ROOT / "data" / "benchmarks"
    ext_cache = bench_dir / "external_untouched_s2"

    if pilot:
        seeds = (seeds[0],)
        n_boot = min(n_boot, 1000)

    ext_tasks = _load_audited_external11(ext_cache)
    if pilot:
        ext_tasks = [t for t in ext_tasks if t.name in ("ASAP_LogD", "TDC_HIA_Hou")]

    ext_uniq = list(dict.fromkeys([s for t in ext_tasks for s in t.smiles_train + t.smiles_test]))
    es2i = {s: i for i, s in enumerate(ext_uniq)}

    mp_o, agg_o = _load_mp_and_agg(str(REPO_ROOT / "runs/distill-omni-v3-jkpna512/export/mp.pt"))
    Z_ext_omni64 = _encode_smiles_frozen(mp_o.to(device), agg_o.to(device), ext_uniq, device=device, batch_size=512).cpu().numpy()[:, :64]
    del mp_o, agg_o

    mp_c, agg_c = _load_mp_and_agg(str(REPO_ROOT / "data/benchmarks/chemeleon_mp.pt"))
    Z_ext_chem = _encode_smiles_frozen(mp_c.to(device), agg_c.to(device), ext_uniq, device=device, batch_size=512).cpu().numpy()
    del mp_c, agg_c
    if device.type == "cuda":
        torch.cuda.empty_cache()

    stage2_conds = (
        "identity",
        "shear_s0.3",
        "shear_s1",
        "shear_s2",
        "ctrl_permutation_sign",
        "ctrl_haar_orthogonal",
        "ctrl_diagonal_rescale",
        "ctrl_sv_matched_control",
        "rescue_oracle_inv_s1",
        "rescue_zca_1e-2_s1",
        "rescue_pca_haar_s1",
    )

    ext11_results: dict[str, Any] = {}
    for enc_name, Z_raw, use_pca64 in [("Omni_64", Z_ext_omni64, False), ("CheMeleon_PCA64", Z_ext_chem, True)]:
        enc_out: dict[str, Any] = {"per_task": {}, "macro_signed_rel_delta_pct_vs_identity": {}}
        macro_deltas_by_cond: dict[str, list[float]] = defaultdict(list)

        for t in ext_tasks:
            tri = np.array([es2i[s] for s in t.smiles_train], dtype=np.int64)
            tei = np.array([es2i[s] for s in t.smiles_test], dtype=np.int64)
            y_tr = np.asarray(t.y_train, dtype=np.float64)
            y_te = np.asarray(t.y_test, dtype=np.float64)
            scaffolds_te = [murcko_scaffold_safe(s) for s in t.smiles_test]

            if use_pca64:
                X0_tr, X0_te, _ = fit_train_pca_full_rank(Z_raw[tri], Z_raw[tei], d=64)
            else:
                X0_tr, X0_te = Z_raw[tri].astype(np.float64), Z_raw[tei].astype(np.float64)
            d_eff = int(X0_tr.shape[1])
            Z0_tr, Z0_te, _ = preprocess_pair(X0_tr, X0_te, mode="train_std_no_clip")
            Z0_tr64, Z0_te64 = Z0_tr.astype(np.float64), Z0_te.astype(np.float64)

            t_scores: dict[str, list[float]] = defaultdict(list)
            t_preds_sd0: dict[str, np.ndarray] = {}
            for sd in seeds:
                shear_specs = {
                    sv: build_upper_triangular_shear(d_eff, sv, seed=deterministic_seed_sha256(f"s2_shear:{sv}:{sd}"))
                    for sv in SHEAR_STRENGTHS
                }
                ctrls = build_geometric_controls(d_eff, shear_specs[1.0]["matrix"], seed=deterministic_seed_sha256(f"s2_ctrl:{sd}"))
                Z1_tr, Z1_te = Z0_tr64 @ shear_specs[1.0]["matrix"], Z0_te64 @ shear_specs[1.0]["matrix"]
                mats: dict[str, tuple[np.ndarray, np.ndarray]] = {
                    "identity": (Z0_tr64, Z0_te64),
                    "shear_s0.3": (Z0_tr64 @ shear_specs[0.3]["matrix"], Z0_te64 @ shear_specs[0.3]["matrix"]),
                    "shear_s1": (Z1_tr, Z1_te),
                    "shear_s2": (Z0_tr64 @ shear_specs[2.0]["matrix"], Z0_te64 @ shear_specs[2.0]["matrix"]),
                    "ctrl_permutation_sign": (Z0_tr64 @ ctrls["permutation_sign"], Z0_te64 @ ctrls["permutation_sign"]),
                    "ctrl_haar_orthogonal": (Z0_tr64 @ ctrls["haar_orthogonal"], Z0_te64 @ ctrls["haar_orthogonal"]),
                    "ctrl_diagonal_rescale": (Z0_tr64 @ ctrls["diagonal_rescale"], Z0_te64 @ ctrls["diagonal_rescale"]),
                    "ctrl_sv_matched_control": (Z0_tr64 @ ctrls["sv_matched_control"], Z0_te64 @ ctrls["sv_matched_control"]),
                    "rescue_oracle_inv_s1": (Z1_tr @ shear_specs[1.0]["inverse"], Z1_te @ shear_specs[1.0]["inverse"]),
                    "rescue_zca_1e-2_s1": fit_apply_train_only_rescue(Z1_tr, Z1_te, "shrinkage_zca", shrinkage_eps=1e-2, seed=sd),
                    "rescue_pca_haar_s1": fit_apply_train_only_rescue(Z1_tr, Z1_te, "pca_haar_full_d", seed=sd),
                }
                for cname in stage2_conds:
                    Xtr_p, Xte_p, _ = preprocess_pair(*mats[cname], mode="train_std_clip10")
                    yp = _eval_predictor("tabpfn35-full", t.task_type, Xtr_p, y_tr, Xte_p, weights=weights, seed=42)
                    t_scores[cname].append(compute_metric_safe(y_te, yp, t.metric))
                    if sd == seeds[0]:
                        t_preds_sd0[cname] = yp

            id_sc = float(np.mean(t_scores["identity"]))
            sign = 1.0 if t.higher_is_better else -1.0
            cond_summary: dict[str, Any] = {}
            for cname in stage2_conds:
                m_sc = float(np.mean(t_scores[cname]))
                sd_sc = float(np.std(t_scores[cname], ddof=1)) if len(t_scores[cname]) > 1 else 0.0
                rel_pct = 100.0 * sign * (m_sc - id_sc) / max(abs(id_sc), 1e-12)
                macro_deltas_by_cond[cname].append(rel_pct)
                cond_summary[cname] = {
                    "mean": round(m_sc, 5),
                    "sd": round(sd_sc, 5),
                    "signed_rel_delta_pct_vs_identity": round(rel_pct, 3),
                }

            boot_s1 = paired_bootstrap_exact(
                y_te,
                t_preds_sd0["shear_s1"],
                t_preds_sd0["identity"],
                t.metric,
                higher_is_better=t.higher_is_better,
                groups=scaffolds_te,
                n_boot=n_boot,
                seed=deterministic_seed_sha256(f"s2_boot:{enc_name}:{t.name}"),
            )
            enc_out["per_task"][t.name] = {
                "metric": t.metric,
                "higher_is_better": bool(t.higher_is_better),
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "conditions": cond_summary,
                "shear_s1_vs_identity_cluster_boot_s0": boot_s1,
            }

        enc_out["macro_signed_rel_delta_pct_vs_identity"] = {
            cname: {
                "mean_pct": round(float(np.mean(vals)), 3),
                "median_pct": round(float(np.median(vals)), 3),
            }
            for cname, vals in macro_deltas_by_cond.items()
        }
        ext11_results[enc_name] = enc_out

    # Export representative task arrays for NVIDIA SDM (always saved so isolated SDM venv can run!)
    rep_tasks: list[dict[str, Any]] = []
    for t in ext_tasks:
        if t.name in ("ASAP_LogD", "TDC_HIA_Hou"):
            tri = np.array([es2i[s] for s in t.smiles_train], dtype=np.int64)
            tei = np.array([es2i[s] for s in t.smiles_test], dtype=np.int64)
            rep_tasks.append(
                {
                    "name": t.name,
                    "task_type": t.task_type,
                    "metric": t.metric,
                    "higher_is_better": bool(t.higher_is_better),
                    "X_tr": Z_ext_omni64[tri].astype(np.float64),
                    "y_tr": np.asarray(t.y_train, dtype=np.float64),
                    "X_te": Z_ext_omni64[tei].astype(np.float64),
                    "y_te": np.asarray(t.y_test, dtype=np.float64),
                }
            )
    try:
        exp_eps = [e for e in load_benchmark_suite("openadmet-expansionrx", bench_dir) if e.suite == "openadmet-expansionrx"]
        sel_exp = [e for e in exp_eps if any(k in e.name.lower() for k in ("logd", "hlm"))][:2]
        if sel_exp:
            ex_smis = list(dict.fromkeys([s for ep in sel_exp for s in ep.smiles_train + ep.smiles_test]))
            ex_s2i = {s: i for i, s in enumerate(ex_smis)}
            mp_o, agg_o = _load_mp_and_agg(str(REPO_ROOT / "runs/distill-omni-v3-jkpna512/export/mp.pt"))
            Z_ex_o64 = _encode_smiles_frozen(mp_o.to(device), agg_o.to(device), ex_smis, device=device, batch_size=512).cpu().numpy()[:, :64]
            del mp_o, agg_o
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for ep in sel_exp:
                tri = np.array([ex_s2i[s] for s in ep.smiles_train], dtype=np.int64)
                tei = np.array([ex_s2i[s] for s in ep.smiles_test], dtype=np.int64)
                rep_tasks.append(
                    {
                        "name": f"ExpRx_{ep.name}",
                        "task_type": "regression",
                        "metric": "rae",
                        "higher_is_better": False,
                        "X_tr": Z_ex_o64[tri].astype(np.float64),
                        "y_tr": np.asarray(ep.y_train, dtype=np.float64),
                        "X_te": Z_ex_o64[tei].astype(np.float64),
                        "y_te": np.asarray(ep.y_test, dtype=np.float64),
                    }
                )
    except Exception:
        pass

    _save_sdm_inputs_npz(sdm_inputs_p, rep_tasks)
    if skip_sdm:
        sdm_section = {
            "sdm_available": False,
            "sdm_skip_reason": "Skipped by --skip-sdm; exported stage2_sdm_inputs.npz for isolated SDM venv (--stage stage2 --sdm-only).",
            "models": {},
        }
    else:
        sdm_section = run_stage2_sdm_from_tasks(rep_tasks, seeds=seeds, sdm_root=sdm_root)

    payload = {
        "stage": "stage2_external_and_sdm",
        "retrospective_note": "External-11 tasks were excluded from initial design and are now evaluated under a locked retrospective protocol.",
        "tdc_split_policy": "murcko_split_80_20_grouped",
        "seeds": list(seeds),
        "sdm_inputs_path": str(sdm_inputs_p),
        "external11_tabpfn35": ext11_results,
        "cross_tfm_sdm": sdm_section,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_all_finite_json(payload, "geometry_stage2_results")
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {out_p} in {payload['elapsed_s']}s", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper #1 P1 Fixed-d Geometric Intervention (Issue #13)")
    parser.add_argument("--stage", choices=["pilot", "stage1", "stage2", "all"], default="pilot")
    parser.add_argument(
        "--predictors",
        nargs="+",
        default=["tabpfn35-full", "tabicl2", "lgbm", "linear", "ridge_global"],
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT_B)
    parser.add_argument("--sdm-root", type=Path, default=SDM_DEFAULT_ROOT)
    parser.add_argument("--skip-sdm", action="store_true", help="Skip SDM inside Stage 2 (exports stage2_sdm_inputs.npz)")
    parser.add_argument("--sdm-only", action="store_true", help="Run only NVIDIA SDM Stage 2 from stage2_sdm_inputs.npz")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    if args.stage in ("pilot", "stage1", "all") and not args.sdm_only:
        run_stage1_expansionrx(
            out_dir=args.out_dir,
            predictors=args.predictors,
            pilot=(args.stage == "pilot"),
            n_boot=args.n_boot,
        )
    if args.stage in ("stage2", "all") or args.sdm_only:
        run_stage2_external_and_sdm(
            out_dir=args.out_dir,
            pilot=False,
            n_boot=args.n_boot,
            sdm_root=args.sdm_root,
            skip_sdm=args.skip_sdm,
            sdm_only=args.sdm_only,
        )


if __name__ == "__main__":
    main()
