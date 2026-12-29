#!/usr/bin/env python3
"""Paper #1 (Chemical Science) — P4-A Experiment (GitHub Issue #16 Part A):
Molecular-Size Retention Controls on bRo5 Cyclic Peptides (`CycPeptMPDB` Caco-2 & PAMPA).

Directly tests whether the frozen-encoder bRo5 permeability jump from `Mean`-pooled
baselines (`CheMeleon-2048` 0.497, `4T Mean+ReLU` 0.534, `CheM-RoFE-512` 0.512) to
`JK-PNA-Log` (`Baby-Omni` 0.572; `1T-CheMeleon JK-PNA` 0.576) is explained purely by
scalar molecular size (`[log(1 + N_heavy), MW]`), by readout preservation of non-size
chemistry, or by multi-teacher information.

Arms (identical 5-fold Murcko-scaffold CV & downstream `TabPFN-3.5`):
  1. `size_only`: `[log(1 + N_heavy), MW]`
  2. `RDKit2D`: analytical physicochemical descriptors (strict train-fold median imputation)
  3. Mean-pooled baselines:
       - `CheMeleon-2048`
       - `4T-Mean-ReLU_512`
       - `CheM-RoFE-512` (train-fold PCA + Haar orthogonal rotation, 3 independent seeds 101/202/303)
  4. `Mean_baseline + size`: Mean-pooled + train-standardized `[log(1 + N_heavy), MW]`
     plus dimension-matched `+nuisance2` (Gaussian) and `+zero2` (zero-padding) controls
  5. Size-preserving encoders:
       - `Baby-Omni_512` across all 3 independent seeds (`1701`, `42`, `2026`; per-seed & mean±sd)
       - `1T-CheMeleon_JKPNA512`
       - `Baby-Omni-Sum` (`distill-omni-v3-sum1024`)
  6. `Encoder + size`: checks whether explicit size descriptors add residual signal beyond `JK-PNA-Log`
  7. `size_residualized` (diagnostic only): train-fold OLS residualization of embeddings against size;
     explicitly flagged as diagnostic because residualization also removes size-correlated chemistry.

Also audits macrocycle prevalence (`max_ring_size >= 12`) and heavy-atom/MW distributions in
the 200k student pretraining corpus vs CycPeptMPDB, computes 5-fold train-fitted `N_heavy` / `MW`
linear probes, fold-wise train-defined MW-quartile stratified RMSE, and paired `B=5,000`
Murcko-scaffold cluster bootstrap on both Caco-2 (primary) and PAMPA (secondary).

Outputs under `runs/exp_p1_chemsci/size_controls/`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import ortho_group, pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_p1_chemsci_audit import (  # noqa: E402
    assert_all_finite_json,
    compute_metric_safe,
    deterministic_seed_sha256,
    holm_bonferroni,
    murcko_scaffold_safe,
    paired_bootstrap_exact,
)

RDLogger.DisableLog("rdApp.*")  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "runs" / "exp_p1_chemsci" / "size_controls"
ROFE_SEEDS = (101, 202, 303)


# ---------------------------------------------------------------------------
# 1. Pure Molecular-Size, Residualization, RoFE & MW-Stratification Primitives
# ---------------------------------------------------------------------------


def scaffold_kfold_safe(smiles: list[str], n_splits: int = 5) -> np.ndarray:
    """Deterministic greedy largest-first Murcko-scaffold K-fold split (zero scaffold overlap)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[murcko_scaffold_safe(s, include_chirality=False)].append(i)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    fids = np.full(len(smiles), -1, dtype=np.int64)
    sizes = [0] * n_splits
    for grp in ordered:
        bf = int(np.argmin(sizes))
        for i in grp:
            fids[i] = bf
        sizes[bf] += len(grp)
    return fids


def compute_size_features(smiles: list[str], *, macrocycle_min_ring: int = 12) -> dict[str, Any]:
    """Compute `[log(1 + N_heavy), MW]` size matrix and macrocycle ring-size annotations."""
    n = len(smiles)
    n_heavy = np.zeros(n, dtype=np.float64)
    mw = np.zeros(n, dtype=np.float64)
    max_ring = np.zeros(n, dtype=np.int64)
    is_macro = np.zeros(n, dtype=bool)
    n_invalid = 0

    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(str(s).strip())
        if m is None:
            n_invalid += 1
            continue
        n_heavy[i] = float(m.GetNumHeavyAtoms())
        mw[i] = float(Descriptors.MolWt(m))
        ri = m.GetRingInfo()
        ar = ri.AtomRings()
        if ar:
            mr = max(len(r) for r in ar)
            max_ring[i] = int(mr)
            if mr >= macrocycle_min_ring:
                is_macro[i] = True

    size_mat = np.column_stack([np.log1p(n_heavy), mw]).astype(np.float64)
    return {
        "size_matrix": size_mat,
        "n_heavy": n_heavy,
        "mw": mw,
        "max_ring_size": max_ring,
        "is_macrocycle": is_macro,
        "n_invalid_smiles": int(n_invalid),
    }


def audit_corpus_macrocycle_prevalence(smiles: list[str], *, macrocycle_min_ring: int = 12) -> dict[str, Any]:
    """Quantify macrocycle prevalence and heavy-atom / MW quantiles in a molecular corpus."""
    info = compute_size_features(smiles, macrocycle_min_ring=macrocycle_min_ring)
    n = max(len(smiles), 1)
    nh = info["n_heavy"]
    mw = info["mw"]
    mac = info["is_macrocycle"]
    return {
        "n_molecules": int(len(smiles)),
        "n_invalid_smiles": int(info["n_invalid_smiles"]),
        "macrocycle_ring_definition": f"max_sssr_ring_size >= {macrocycle_min_ring}",
        "n_macrocycles": int(mac.sum()),
        "macrocycle_frac_pct": round(100.0 * float(mac.sum()) / float(n), 4),
        "n_heavy_quantiles_q05_q50_q95_max": [round(float(x), 2) for x in np.percentile(nh, [5, 50, 95, 100])],
        "mw_quantiles_q05_q50_q95_max": [round(float(x), 2) for x in np.percentile(mw, [5, 50, 95, 100])],
        "n_mw_gt_500": int(np.sum(mw > 500.0)),
        "n_mw_gt_1000": int(np.sum(mw > 1000.0)),
    }


def _train_impute_and_standardize(
    Atr: np.ndarray,
    Ate: np.ndarray,
    *,
    clip_val: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Train-only median imputation for non-finite/extreme values + variance-floored standardization."""
    Xtr = np.asarray(Atr, dtype=np.float64).copy()
    Xte = np.asarray(Ate, dtype=np.float64).copy()
    bad_tr = (~np.isfinite(Xtr)) | (np.abs(Xtr) > 1e12)
    bad_te = (~np.isfinite(Xte)) | (np.abs(Xte) > 1e12)
    if bad_tr.any() or bad_te.any():
        Xtr[bad_tr] = np.nan
        Xte[bad_te] = np.nan
        col_med = np.nanmedian(Xtr, axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        if bad_tr.any():
            rr, cc = np.where(bad_tr)
            Xtr[rr, cc] = col_med[cc]
        if bad_te.any():
            rr, cc = np.where(bad_te)
            Xte[rr, cc] = col_med[cc]
    Xtr = np.clip(Xtr, -1e6, 1e6)
    Xte = np.clip(Xte, -1e6, 1e6)
    sc = StandardScaler().fit(Xtr)
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    return (
        np.clip(sc.transform(Xtr), -clip_val, clip_val),
        np.clip(sc.transform(Xte), -clip_val, clip_val),
    )


def project_train_rofe(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    d_target: int = 512,
    rot_seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Strictly train-fold unwhitened PCA(k) + Haar orthogonal rotation (RoFE protocol).

    Returns `(Z_tr, Z_te, k_effective)` where `k_effective = min(d_target, N_train - 1, d_in)`.
    """
    Xtr64 = np.asarray(X_tr, dtype=np.float64)
    Xte64 = np.asarray(X_te, dtype=np.float64)
    k = min(int(d_target), int(Xtr64.shape[0] - 1), int(Xtr64.shape[1]))
    pca = PCA(n_components=k, whiten=False, random_state=42)
    Ztr = pca.fit_transform(Xtr64)
    Zte = pca.transform(Xte64)
    R = ortho_group.rvs(dim=k, random_state=np.random.default_rng(rot_seed))
    return (Ztr @ R).astype(np.float64), (Zte @ R).astype(np.float64), int(k)


def build_size_control_matrices(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    size_tr: np.ndarray,
    size_te: np.ndarray,
    *,
    mode: str,
    seed: int = 42,
    clip_val: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct strictly train-fitted size-control feature matrices.

    Modes:
      - `size_only`: train-standardized `[log(1 + N_heavy), MW]` only
      - `raw`: train-standardized `X` only
      - `plus_size`: `[std(X), std(size)]`
      - `plus_nuisance_gaussian`: `[std(X), N(0,1) matching size.shape[1]]` (dimension control)
      - `plus_zero_pad`: `[std(X), zeros matching size.shape[1]]` (dimension control)
      - `size_residualized`: diagnostic train-only linear OLS residualization of `X` against `size`
    """
    Str64 = np.asarray(size_tr, dtype=np.float64)
    Ste64 = np.asarray(size_te, dtype=np.float64)

    if mode == "size_only":
        tr_o, te_o = _train_impute_and_standardize(Str64, Ste64, clip_val=clip_val)
        return tr_o.astype(np.float32), te_o.astype(np.float32)

    Zx_tr, Zx_te = _train_impute_and_standardize(X_tr, X_te, clip_val=clip_val)
    if mode == "raw":
        return Zx_tr.astype(np.float32), Zx_te.astype(np.float32)

    Zs_tr, Zs_te = _train_impute_and_standardize(Str64, Ste64, clip_val=clip_val)
    k_s = Zs_tr.shape[1]

    if mode == "plus_size":
        return np.hstack([Zx_tr, Zs_tr]).astype(np.float32), np.hstack([Zx_te, Zs_te]).astype(np.float32)

    if mode == "plus_nuisance_gaussian":
        rng = np.random.default_rng(seed)
        g_tr = np.clip(rng.standard_normal((Zx_tr.shape[0], k_s)), -clip_val, clip_val)
        g_te = np.clip(rng.standard_normal((Zx_te.shape[0], k_s)), -clip_val, clip_val)
        return np.hstack([Zx_tr, g_tr]).astype(np.float32), np.hstack([Zx_te, g_te]).astype(np.float32)

    if mode == "plus_zero_pad":
        z_tr = np.zeros((Zx_tr.shape[0], k_s), dtype=np.float64)
        z_te = np.zeros((Zx_te.shape[0], k_s), dtype=np.float64)
        return np.hstack([Zx_tr, z_tr]).astype(np.float32), np.hstack([Zx_te, z_te]).astype(np.float32)

    if mode == "size_residualized":
        # Fit linear projection Zx ~ [1, Zs] STRICTLY on training fold
        D_tr = np.hstack([np.ones((Zs_tr.shape[0], 1)), Zs_tr])
        D_te = np.hstack([np.ones((Zs_te.shape[0], 1)), Zs_te])
        coef, *_ = np.linalg.lstsq(D_tr, Zx_tr, rcond=None)
        R_tr = Zx_tr - D_tr @ coef
        R_te = Zx_te - D_te @ coef
        Rr_tr, Rr_te = _train_impute_and_standardize(R_tr, R_te, clip_val=clip_val)
        return Rr_tr.astype(np.float32), Rr_te.astype(np.float32)

    raise ValueError(f"Unsupported size-control mode: {mode}")


def mw_quartile_stratified_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mw_train: np.ndarray,
    mw_test: np.ndarray,
) -> dict[str, Any]:
    """Evaluate RMSE stratified by fixed train-defined MW quartile bins + test-within-support."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    m_tr = np.asarray(mw_train, dtype=np.float64)
    m_te = np.asarray(mw_test, dtype=np.float64)

    q25, q50, q75 = [float(x) for x in np.percentile(m_tr, [25, 50, 75])]
    lo_sup, hi_sup = float(np.min(m_tr)), float(np.max(m_tr))
    in_sup = (m_te >= lo_sup) & (m_te <= hi_sup)

    edges = [-math.inf, q25, q50, q75, math.inf]
    labels = ["Q1_low_MW", "Q2", "Q3", "Q4_high_MW"]
    bins_out: dict[str, Any] = {}
    for bi, lbl in enumerate(labels):
        mask = (m_te > edges[bi]) & (m_te <= edges[bi + 1])
        n_b = int(mask.sum())
        bins_out[lbl] = {
            "n_test": n_b,
            "rmse": None if n_b == 0 else round(compute_metric_safe(yt[mask], yp[mask], "rmse"), 5),
            "mae": None if n_b == 0 else round(compute_metric_safe(yt[mask], yp[mask], "mae"), 5),
        }

    return {
        "train_mw_quartiles": [round(q25, 2), round(q50, 2), round(q75, 2)],
        "train_mw_support_range": [round(lo_sup, 2), round(hi_sup, 2)],
        "test_within_train_mw_support_frac": round(float(in_sup.mean()), 5),
        "bins": bins_out,
    }


def mw_quartile_stratified_errors_cv(
    y_true: np.ndarray,
    y_pred_oof: np.ndarray,
    mw: np.ndarray,
    fold_ids: np.ndarray,
) -> dict[str, Any]:
    """Strictly train-fold-defined MW-quartile stratified RMSE for K-fold OOF predictions.

    Each test molecule in fold `f` is assigned to a quartile bin defined ONLY by `mw[fold_ids != f]`,
    and `test_within_train_mw_support_frac` tracks whether each test molecule falls within its
    own fold's training MW support `[min(mw_tr), max(mw_tr)]`.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred_oof, dtype=np.float64)
    mw_a = np.asarray(mw, dtype=np.float64)
    fids = np.asarray(fold_ids, dtype=np.int64)
    n = len(yt)
    labels = ["Q1_low_MW", "Q2", "Q3", "Q4_high_MW"]

    bin_ids = np.full(n, -1, dtype=np.int64)
    in_sup = np.zeros(n, dtype=bool)
    fold_quartiles: list[list[float]] = []

    for fid in sorted(int(f) for f in np.unique(fids)):
        tr = fids != fid
        va = fids == fid
        q25, q50, q75 = [float(x) for x in np.percentile(mw_a[tr], [25, 50, 75])]
        fold_quartiles.append([round(q25, 2), round(q50, 2), round(q75, 2)])
        lo_s, hi_s = float(np.min(mw_a[tr])), float(np.max(mw_a[tr]))
        in_sup[va] = (mw_a[va] >= lo_s) & (mw_a[va] <= hi_s)
        edges = [-math.inf, q25, q50, q75, math.inf]
        for bi in range(4):
            m = va & (mw_a > edges[bi]) & (mw_a <= edges[bi + 1])
            bin_ids[m] = bi

    bins_out: dict[str, Any] = {}
    for bi, lbl in enumerate(labels):
        mask = bin_ids == bi
        n_b = int(mask.sum())
        bins_out[lbl] = {
            "n_test": n_b,
            "rmse": None if n_b == 0 else round(compute_metric_safe(yt[mask], yp[mask], "rmse"), 5),
            "mae": None if n_b == 0 else round(compute_metric_safe(yt[mask], yp[mask], "mae"), 5),
        }

    mean_q = np.mean(np.asarray(fold_quartiles, dtype=np.float64), axis=0)
    return {
        "mean_train_mw_quartiles": [round(float(x), 2) for x in mean_q],
        "test_within_train_mw_support_frac": round(float(in_sup.mean()), 5),
        "n_test_outside_train_mw_support": int((~in_sup).sum()),
        "bins": bins_out,
    }


def train_fold_heavy_atom_probe(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    n_heavy_tr: np.ndarray,
    n_heavy_te: np.ndarray,
) -> float:
    """Variance-floored RidgeCV probe predicting `N_heavy` (fixes P0-06 unguarded scaler blowup)."""
    Ztr, Zte = _train_impute_and_standardize(X_tr, X_te, clip_val=10.0)
    reg = RidgeCV(alphas=np.logspace(-2, 6, 17)).fit(Ztr, np.asarray(n_heavy_tr, dtype=np.float64))
    yp = reg.predict(Zte)
    return float(compute_metric_safe(n_heavy_te, yp, "r2"))


def oof_size_retention_probes(
    X: np.ndarray,
    n_heavy: np.ndarray,
    mw: np.ndarray,
    fold_ids: np.ndarray,
    *,
    rofe_d: int | None = None,
    rofe_seed: int | None = None,
) -> dict[str, Any]:
    """5-fold Murcko-scaffold OOF variance-floored RidgeCV probe for `N_heavy` & `MW` + norm correlation."""
    nh = np.asarray(n_heavy, dtype=np.float64)
    mw_a = np.asarray(mw, dtype=np.float64)
    fids = np.asarray(fold_ids, dtype=np.int64)
    alphas = np.logspace(-2, 6, 17)

    oof_nh = np.zeros(len(nh), dtype=np.float64)
    oof_mw = np.zeros(len(mw_a), dtype=np.float64)
    eff_dims: list[int] = []

    for fid in sorted(int(f) for f in np.unique(fids)):
        tr = np.flatnonzero(fids != fid)
        va = np.flatnonzero(fids == fid)
        if rofe_d is not None and rofe_seed is not None:
            Xtr_r, Xva_r, k_eff = project_train_rofe(X[tr], X[va], d_target=rofe_d, rot_seed=rofe_seed)
            eff_dims.append(k_eff)
        else:
            Xtr_r, Xva_r = X[tr], X[va]
            eff_dims.append(int(X.shape[1]))
        Ztr, Zva = _train_impute_and_standardize(Xtr_r, Xva_r, clip_val=10.0)
        oof_nh[va] = RidgeCV(alphas=alphas).fit(Ztr, nh[tr]).predict(Zva)
        oof_mw[va] = RidgeCV(alphas=alphas).fit(Ztr, mw_a[tr]).predict(Zva)

    X_clean = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(X_clean, axis=1)
    r_norm = float(pearsonr(norms, nh)[0]) if float(np.std(norms)) > 1e-12 else 0.0
    if not math.isfinite(r_norm):
        r_norm = 0.0

    return {
        "effective_dim_per_fold": eff_dims,
        "oof_r2_n_heavy": round(compute_metric_safe(nh, oof_nh, "r2"), 5),
        "oof_rmse_n_heavy": round(compute_metric_safe(nh, oof_nh, "rmse"), 5),
        "oof_r2_mw": round(compute_metric_safe(mw_a, oof_mw, "r2"), 5),
        "oof_rmse_mw": round(compute_metric_safe(mw_a, oof_mw, "rmse"), 5),
        "r_norm_n_heavy": round(r_norm, 5),
        "mean_l2_norm": round(float(np.mean(norms)), 5),
    }


# ---------------------------------------------------------------------------
# 2. WSL2 Execution Harness
# ---------------------------------------------------------------------------


def run_p4a_size_controls(
    *,
    out_dir: Path,
    endpoints: tuple[str, ...] = ("Caco2", "PAMPA"),
    n_boot: int = 5000,
) -> dict[str, Any]:
    """Run full CycPeptMPDB P4-A size-retention control suite on WSL2."""
    import pandas as pd
    import torch

    from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
    from baby_chemeleon.tabular_eval import _compute_rdkit2d, _fit_predict_one_fold, resolve_default_weights

    t0 = time.perf_counter()
    cyc_p = REPO_ROOT / "data" / "benchmarks" / "non_admet" / "cycpeptmpdb.csv"
    if not cyc_p.exists():
        raise FileNotFoundError(f"CycPeptMPDB CSV missing at {cyc_p} (run on WSL2)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()
    cdf = pd.read_csv(cyc_p, low_memory=False)

    # Audit student 200k corpus macrocycle prevalence if present
    distill_smi_p = REPO_ROOT / "data" / "distill_200k" / "smiles.txt"
    corpus_audit: dict[str, Any] = (
        audit_corpus_macrocycle_prevalence([s.strip() for s in distill_smi_p.read_text().splitlines() if s.strip()])
        if distill_smi_p.exists()
        else {"status": "distill_200k_smiles_not_present"}
    )

    # All required checkpoints (including all 3 Baby-Omni seeds, 1T-CheMeleon, 4T-Mean-ReLU, Baby-Omni-Sum)
    encoders_spec: dict[str, Path] = {
        "CheMeleon-2048": REPO_ROOT / "data/benchmarks/chemeleon_mp.pt",
        "Baby-Omni_512": REPO_ROOT / "runs/distill-omni-v3-jkpna512/export/mp.pt",
        "Baby-Omni_512_s42": REPO_ROOT / "runs/distill-omni-v3-jkpna512-s42/export/mp.pt",
        "Baby-Omni_512_s2026": REPO_ROOT / "runs/distill-omni-v3-jkpna512-s2026/export/mp.pt",
        "1T-CheMeleon_JKPNA512": REPO_ROOT / "runs/distill-1t-chemeleon-jkpna512/export/mp.pt",
        "4T-Mean-ReLU_512": REPO_ROOT / "runs/distill-omni-mrl512/export/mp.pt",
        "Baby-Omni-Sum": REPO_ROOT / "runs/distill-omni-v3-sum1024/export/mp.pt",
    }
    checkpoint_status = {k: {"path": str(v.relative_to(REPO_ROOT)), "present": v.exists()} for k, v in encoders_spec.items()}

    oof_dir = out_dir / "oof_preds"
    oof_dir.mkdir(parents=True, exist_ok=True)
    ep_results: dict[str, Any] = {}

    for col in endpoints:
        sub = cdf[cdf[col].notna() & (cdf[col] > -9.9)].copy()
        smis = [str(s).strip() for s in sub["SMILES"].tolist()]
        y = sub[col].to_numpy(dtype=np.float64)
        scaffolds = [murcko_scaffold_safe(s) for s in smis]
        fids = scaffold_kfold_safe(smis, n_splits=5)
        sz = compute_size_features(smis)
        S_mat = sz["size_matrix"]
        ep_macro_audit = audit_corpus_macrocycle_prevalence(smis)
        print(f"\n=== [P4-A] {col}: N={len(y)}, scaffolds={len(set(scaffolds))}, macrocycles={ep_macro_audit['macrocycle_frac_pct']}% ===", flush=True)

        # Extract frozen embeddings once per endpoint
        feats: dict[str, np.ndarray] = {"RDKit2D": _compute_rdkit2d(smis).astype(np.float32)}
        for ename, ckpt in encoders_spec.items():
            if ckpt.exists():
                mp, agg = _load_mp_and_agg(str(ckpt))
                feats[ename] = (
                    _encode_smiles_frozen(mp.to(device), agg.to(device), smis, device=device, batch_size=512)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                del mp, agg
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Train-fold 5-fold OOF N_heavy & MW linear probes for every loaded encoder + CheM-RoFE-512
        size_probes: dict[str, Any] = {}
        for ename, X_enc in feats.items():
            size_probes[ename] = oof_size_retention_probes(X_enc, sz["n_heavy"], sz["mw"], fids)
        if "CheMeleon-2048" in feats:
            for rs in ROFE_SEEDS:
                size_probes[f"CheM-RoFE-512_s{rs}"] = oof_size_retention_probes(
                    feats["CheMeleon-2048"], sz["n_heavy"], sz["mw"], fids, rofe_d=512, rofe_seed=rs
                )

        # Build full arm list: (arm_name, src_key, mode, rofe_seed_or_None)
        arms: list[tuple[str, str, str, int | None]] = [
            ("size_only", "RDKit2D", "size_only", None),
            ("RDKit2D", "RDKit2D", "raw", None),
        ]
        for ename in [
            "CheMeleon-2048",
            "4T-Mean-ReLU_512",
            "Baby-Omni_512",
            "Baby-Omni_512_s42",
            "Baby-Omni_512_s2026",
            "1T-CheMeleon_JKPNA512",
            "Baby-Omni-Sum",
        ]:
            if ename not in feats:
                continue
            arms.append((ename, ename, "raw", None))
            arms.append((f"{ename}+size", ename, "plus_size", None))
            if ename in ("CheMeleon-2048", "4T-Mean-ReLU_512"):
                arms.append((f"{ename}+nuisance2", ename, "plus_nuisance_gaussian", None))
                arms.append((f"{ename}+zero2", ename, "plus_zero_pad", None))
            if ename in ("CheMeleon-2048", "4T-Mean-ReLU_512", "Baby-Omni_512", "1T-CheMeleon_JKPNA512"):
                arms.append((f"{ename}_size_resid_diag", ename, "size_residualized", None))

        # CheM-RoFE-512 across 3 independent Haar seeds (raw, +size; plus +nuisance2/+zero2/resid on s101)
        if "CheMeleon-2048" in feats:
            for rs in ROFE_SEEDS:
                arms.append((f"CheM-RoFE-512_s{rs}", "CheMeleon-2048", "raw", rs))
                arms.append((f"CheM-RoFE-512_s{rs}+size", "CheMeleon-2048", "plus_size", rs))
                if rs == ROFE_SEEDS[0]:
                    arms.append((f"CheM-RoFE-512_s{rs}+nuisance2", "CheMeleon-2048", "plus_nuisance_gaussian", rs))
                    arms.append((f"CheM-RoFE-512_s{rs}+zero2", "CheMeleon-2048", "plus_zero_pad", rs))
                    arms.append((f"CheM-RoFE-512_s{rs}_size_resid_diag", "CheMeleon-2048", "size_residualized", rs))

        oof_preds: dict[str, np.ndarray] = {}
        arm_metrics: dict[str, Any] = {}

        for arm_name, src_key, mode, rofe_seed in arms:
            oof = np.zeros(len(y), dtype=np.float64)
            eff_dims_fold: list[int] = []
            for fid in range(5):
                tr = np.flatnonzero(fids != fid)
                va = np.flatnonzero(fids == fid)
                if rofe_seed is not None:
                    base_tr, base_va, k_eff = project_train_rofe(
                        feats[src_key][tr], feats[src_key][va], d_target=512, rot_seed=rofe_seed
                    )
                    eff_dims_fold.append(k_eff)
                else:
                    base_tr, base_va = feats[src_key][tr], feats[src_key][va]
                    eff_dims_fold.append(int(base_tr.shape[1]) if mode != "size_only" else int(S_mat.shape[1]))

                Xtr, Xva = build_size_control_matrices(
                    base_tr,
                    base_va,
                    S_mat[tr],
                    S_mat[va],
                    mode=mode,
                    seed=deterministic_seed_sha256(f"p4a:{col}:{arm_name}:f{fid}"),
                )
                yp, _, _ = _fit_predict_one_fold(
                    "tabpfn35-full",
                    "regression",
                    Xtr,
                    y[tr].astype(np.float32),
                    np.empty((0, Xtr.shape[1]), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    Xva,
                    weights=weights,
                    seed=42,
                )
                oof[va] = np.asarray(yp, dtype=np.float64)

            oof_preds[arm_name] = oof
            r2_v = compute_metric_safe(y, oof, "r2")
            rmse_v = compute_metric_safe(y, oof, "rmse")
            mae_v = compute_metric_safe(y, oof, "mae")
            arm_metrics[arm_name] = {
                "r2": round(r2_v, 5),
                "rmse": round(rmse_v, 5),
                "mae": round(mae_v, 5),
                "effective_input_dims_per_fold": eff_dims_fold,
                "mw_stratified": mw_quartile_stratified_errors_cv(y, oof, sz["mw"], fids),
                "diagnostic_only": bool(mode == "size_residualized"),
            }
            print(f"  [{col}] {arm_name:34s} | R2={r2_v:.4f} | RMSE={rmse_v:.4f} | MAE={mae_v:.4f}", flush=True)

        # Save OOF predictions for reproducibility
        np.savez_compressed(
            oof_dir / f"{col}.npz",
            y_true=y,
            fold_ids=fids,
            mw=sz["mw"],
            n_heavy=sz["n_heavy"],
            **{f"pred__{k}": v for k, v in oof_preds.items()},
        )

        # Multi-seed summaries (kept strictly separate from any prediction ensemble)
        multi_seed_summaries: dict[str, Any] = {}
        for grp_name, members in [
            ("Baby-Omni_512_3seed", ["Baby-Omni_512", "Baby-Omni_512_s42", "Baby-Omni_512_s2026"]),
            ("Baby-Omni_512+size_3seed", ["Baby-Omni_512+size", "Baby-Omni_512_s42+size", "Baby-Omni_512_s2026+size"]),
            ("CheM-RoFE-512_3seed", [f"CheM-RoFE-512_s{rs}" for rs in ROFE_SEEDS]),
            ("CheM-RoFE-512+size_3seed", [f"CheM-RoFE-512_s{rs}+size" for rs in ROFE_SEEDS]),
        ]:
            avail = [m for m in members if m in arm_metrics]
            if len(avail) >= 2:
                r2s = [arm_metrics[m]["r2"] for m in avail]
                rmses = [arm_metrics[m]["rmse"] for m in avail]
                multi_seed_summaries[grp_name] = {
                    "members": avail,
                    "n_seeds": len(avail),
                    "r2_per_seed": r2s,
                    "r2_mean": round(float(np.mean(r2s)), 5),
                    "r2_sd_ddof1": round(float(np.std(r2s, ddof=1)), 5),
                    "rmse_per_seed": rmses,
                    "rmse_mean": round(float(np.mean(rmses)), 5),
                    "rmse_sd_ddof1": round(float(np.std(rmses, ddof=1)), 5),
                }

        # Paired Murcko-scaffold cluster bootstrap (B=5,000) for both RMSE and R2
        contrast_pairs = [
            ("Baby-Omni_512", "CheMeleon-2048"),
            ("CheMeleon-2048+size", "CheMeleon-2048"),
            ("Baby-Omni_512", "CheMeleon-2048+size"),
            ("4T-Mean-ReLU_512+size", "4T-Mean-ReLU_512"),
            ("Baby-Omni_512", "4T-Mean-ReLU_512+size"),
            ("CheM-RoFE-512_s101+size", "CheM-RoFE-512_s101"),
            ("Baby-Omni_512", "CheM-RoFE-512_s101"),
            ("Baby-Omni_512", "CheM-RoFE-512_s101+size"),
            ("Baby-Omni_512", "1T-CheMeleon_JKPNA512"),
            ("Baby-Omni_512", "Baby-Omni-Sum"),
            ("Baby-Omni_512", "size_only"),
            ("Baby-Omni_512", "RDKit2D"),
            ("Baby-Omni_512+size", "Baby-Omni_512"),
            ("CheMeleon-2048+size", "CheMeleon-2048+nuisance2"),
            ("CheMeleon-2048+size", "CheMeleon-2048+zero2"),
            ("4T-Mean-ReLU_512+size", "4T-Mean-ReLU_512+nuisance2"),
            ("4T-Mean-ReLU_512+size", "4T-Mean-ReLU_512+zero2"),
        ]
        primary_family_keys = [
            "Baby-Omni_512 vs CheMeleon-2048",
            "CheMeleon-2048+size vs CheMeleon-2048",
            "Baby-Omni_512 vs CheMeleon-2048+size",
            "Baby-Omni_512 vs RDKit2D",
            "Baby-Omni_512 vs size_only",
            "Baby-Omni_512+size vs Baby-Omni_512",
        ]

        contrasts_rmse: dict[str, Any] = {}
        contrasts_r2: dict[str, Any] = {}
        for a, b in contrast_pairs:
            if a in oof_preds and b in oof_preds:
                key = f"{a} vs {b}"
                contrasts_rmse[key] = paired_bootstrap_exact(
                    y,
                    oof_preds[a],
                    oof_preds[b],
                    "rmse",
                    higher_is_better=False,
                    groups=scaffolds,
                    n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p4a_boot_rmse:{col}:{a}:{b}"),
                )
                contrasts_r2[key] = paired_bootstrap_exact(
                    y,
                    oof_preds[a],
                    oof_preds[b],
                    "r2",
                    higher_is_better=True,
                    groups=scaffolds,
                    n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p4a_boot_r2:{col}:{a}:{b}"),
                )

        # Holm-Bonferroni adjustment across primary family (both RMSE and R2)
        for cdict in (contrasts_rmse, contrasts_r2):
            present_primary = [k for k in primary_family_keys if k in cdict]
            if present_primary:
                hp = holm_bonferroni([float(cdict[k]["p_two_sided"]) for k in present_primary])
                for k, p_adj in zip(present_primary, hp, strict=True):
                    cdict[k]["holm_p_primary_family"] = round(float(p_adj), 6)
                    cdict[k]["holm_sig_alpha05"] = bool(p_adj < 0.05)

        ep_results[col] = {
            "n_molecules": int(len(y)),
            "n_scaffolds": int(len(set(scaffolds))),
            "endpoint_macrocycle_audit": ep_macro_audit,
            "size_retention_probes_5fold_oof": size_probes,
            "arm_metrics": arm_metrics,
            "multi_seed_summaries": multi_seed_summaries,
            "paired_cluster_contrasts_rmse": contrasts_rmse,
            "paired_cluster_contrasts_r2": contrasts_r2,
        }

    payload = {
        "terminology_note": "Downstream TabPFN trains on labeled cyclic-peptide folds; NOT zero-shot property prediction.",
        "n_boot": int(n_boot),
        "checkpoint_status": checkpoint_status,
        "student_corpus_macrocycle_audit": corpus_audit,
        "endpoints": ep_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_all_finite_json(payload, "size_controls_results")
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved P4-A size controls to {out_dir / 'results.json'} in {payload['elapsed_s']}s", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper #1 P4-A CycPeptMPDB Size Controls (Issue #16)")
    parser.add_argument("--endpoints", nargs="+", default=["Caco2", "PAMPA"])
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    run_p4a_size_controls(out_dir=args.out_dir, endpoints=tuple(args.endpoints), n_boot=args.n_boot)


if __name__ == "__main__":
    main()
