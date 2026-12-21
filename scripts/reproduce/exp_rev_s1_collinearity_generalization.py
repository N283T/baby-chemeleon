#!/usr/bin/env python3
"""Revision Experiment S1: Generalization of TFM Collinearity Sensitivity.

Tests whether the inverted-U collinearity degradation observed on `Omni v3[:64]`
under `TabPFN-3.5` and `TabICLv2` generalizes across five orthogonal axes:

  1. Multiple Molecular Encoders (blind ExpansionRx, d = 64 -> 256):
       - `Omni v3-JKPNA512[:64]`
       - `CheMeleon-2048` (train-fit PCA-64 base)
       - `MiniMol-512` (train-fit PCA-64 base)
       - `RDKit2D` (top-64 non-constant physicochemical descriptors)
  2. Multi-Feature Linear-Combination Redundancy (not just 1-to-1 noisy copies):
       - Copy:    X_add = rho * X0 + sqrt(1 - rho^2) * eps
       - LinComb: X_add = rho * (X0 @ R) + sqrt(1 - rho^2) * eps  (each added col mixes k=4 or all-d base cols)
     on both molecular (`Omni[:64]` ExpansionRx) and non-chemical (`California Housing`).
  3. Binary Classification Tasks (molecular + non-chemical, AUROC & Log-Loss):
       - Molecular: `OpenADMET CYP TDI` (2 tasks), `TDC BBB`, `TDC DILI`, `TDC AMES`
       - Non-chemical: `Breast Cancer Wisconsin` (d=30 -> 120), `Digits Even/Odd` (d=32 -> 128), `Ionosphere` (d=32 -> 128)
  4. Non-Chemical Tabular Regression Benchmarks (zero chemistry):
       - `California Housing` (d=8 -> 64, 8x expansion; N_tr=500)
       - `Diabetes` (d=10 -> 40, 4x expansion; 5-fold CV)
       - `Friedman #1` nonlinear benchmark (d=16 -> 64, 4x expansion; N_tr=500)
  5. 2D Sample-Size x Correlation Heatmap (`N x rho`):
       - Molecular (`ExpansionRx LogD`, d=64 -> 256, N in {100, 250, 500, 1000, 2500})
       - Non-chemical (`California Housing`, d=8 -> 64, N in {100, 250, 500, 1000, 2000})
       - Non-chemical (`Friedman #1`, d=16 -> 64, N in {100, 250, 500, 1000, 2000})
     across rho in {0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.999} x 3 seeds,
     comparing `tabpfn35-full`, `tabicl2`, `lgbm`, and `linear`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from chemprop.featurizers import CuikmolmakerMolGraphFeaturizer
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    make_friedman1,
)
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from baby_chemeleon.benchmarks import load_benchmark_suite
from baby_chemeleon.eval import _load_mp_and_agg
from baby_chemeleon.tabular_eval import _fit_predict_one_fold, resolve_default_weights

RDLogger.DisableLog("rdApp.*")  # type: ignore


def _std_clip(X_tr: np.ndarray, X_te: np.ndarray, clip_val: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(X_tr)
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    Xtr = np.clip(sc.transform(X_tr), -clip_val, clip_val).astype(np.float32)
    Xte = np.clip(sc.transform(X_te), -clip_val, clip_val).astype(np.float32)
    return Xtr, Xte


def _make_redundant(
    X_tr_raw: np.ndarray,
    X_te_raw: np.ndarray,
    rho: float | None,
    n_copies: int,
    mode: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact-MI-preserving redundant expansion.

    mode == 'baseline': return standardized base X0 only.
    mode == 'copy':     append n_copies noisy 1-to-1 copies of X0.
    mode == 'lincomb4': append n_copies*d columns, each a sparse k=4 linear combo of X0 cols + noise.
    mode == 'lincomb_dense': append n_copies*d dense random linear combos of X0 cols + noise.
    """
    X0_tr, X0_te = _std_clip(X_tr_raw, X_te_raw)
    if mode == "baseline" or rho is None:
        return X0_tr, X0_te

    rng = np.random.default_rng(seed)
    n_tr, d = X0_tr.shape
    n_te = X0_te.shape[0]
    m_add = n_copies * d
    s_noise = math.sqrt(max(0.0, 1.0 - rho * rho))

    if mode == "copy":
        tr_blocks = [X0_tr]
        te_blocks = [X0_te]
        for _ in range(n_copies):
            tr_blocks.append(rho * X0_tr + s_noise * rng.standard_normal((n_tr, d)))
            te_blocks.append(rho * X0_te + s_noise * rng.standard_normal((n_te, d)))
        return _std_clip(np.hstack(tr_blocks), np.hstack(te_blocks))

    if mode in ("lincomb4", "lincomb_dense"):
        R = np.zeros((d, m_add), dtype=np.float64)
        if mode == "lincomb4":
            k = min(4, d)
            for j in range(m_add):
                idx = rng.choice(d, size=k, replace=False)
                w = rng.standard_normal(k)
                R[idx, j] = w
        else:
            R = rng.standard_normal((d, m_add))
        # Normalize each linear combination on TRAIN so signal variance == 1.0 before mixing with noise
        S_tr_raw = X0_tr.astype(np.float64) @ R
        S_te_raw = X0_te.astype(np.float64) @ R
        mu_s = S_tr_raw.mean(axis=0, keepdims=True)
        std_s = S_tr_raw.std(axis=0, keepdims=True)
        std_s = np.where(std_s < 1e-8, 1.0, std_s)
        S_tr = (S_tr_raw - mu_s) / std_s
        S_te = (S_te_raw - mu_s) / std_s
        add_tr = rho * S_tr + s_noise * rng.standard_normal((n_tr, m_add))
        add_te = rho * S_te + s_noise * rng.standard_normal((n_te, m_add))
        return _std_clip(np.hstack([X0_tr, add_tr]), np.hstack([X0_te, add_te]))

    raise ValueError(f"Unknown mode: {mode}")


def _score(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "rae":
        mae = float(np.mean(np.abs(y_true - y_pred)))
        denom = float(np.mean(np.abs(y_true - np.mean(y_true))))
        return mae / max(denom, 1e-12)
    if metric == "auroc":
        return float(roc_auc_score(y_true, y_pred))
    if metric == "pr_auc":
        return float(average_precision_score(y_true, y_pred))
    if metric == "logloss":
        p = np.clip(y_pred, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, p))
    raise ValueError(metric)


def _eval_one(
    predictor: str,
    task_type: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    metric: str,
    weights: dict[str, str | None],
    seed: int,
) -> float:
    yp, _, _ = _fit_predict_one_fold(
        predictor,
        task_type,  # type: ignore[arg-type]
        X_tr,
        y_tr.astype(np.float32),
        np.empty((0, X_tr.shape[1]), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
        X_te,
        weights=weights,
        seed=seed,
    )
    return _score(y_te, yp, metric)


@torch.inference_mode()
def _encode_ckpt(path: str, smiles: list[str], device: torch.device, bs: int = 1024) -> np.ndarray:
    mp, agg = _load_mp_and_agg(path)
    mp = mp.to(device).eval()
    agg = agg.to(device).eval()
    feat = CuikmolmakerMolGraphFeaturizer(atom_featurizer_mode="V2")
    outs = []
    for st in range(0, len(smiles), bs):
        bmg = feat(smiles[st : st + bs])
        bmg.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outs.append(agg(mp(bmg), bmg.batch).float().cpu().numpy())
    del mp, agg
    torch.cuda.empty_cache()
    return np.vstack(outs).astype(np.float32)


def _rdkit2d_matrix(smiles: list[str]) -> np.ndarray:
    fns = [fn for _, fn in Descriptors._descList]
    out = np.zeros((len(smiles), len(fns)), dtype=np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for j, fn in enumerate(fns):
            try:
                v = float(fn(m))
                if math.isfinite(v):
                    out[i, j] = np.clip(v, -1e6, 1e6)
            except Exception:
                pass
    return out


def main() -> None:
    t0_all = time.perf_counter()
    out_dir = Path("runs/exp_rev_s1_collinearity_gen")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()
    bench_dir = Path("data/benchmarks")

    rhos_core = [0.0, 0.5, 0.8, 0.95, 0.999]
    predictors = ["tabpfn35-full", "tabicl2", "lgbm", "linear"]

    results: dict[str, Any] = {}

    # ==================================================================
    # AXIS 1: Multiple Molecular Encoders on Blind ExpansionRx (d=64 -> 256)
    # ==================================================================
    print("\n=== AXIS 1: Multiple Molecular Encoders (ExpansionRx, d=64->256) ===", flush=True)
    exp_eps = [e for e in load_benchmark_suite("openadmet-expansionrx", bench_dir) if e.suite == "openadmet-expansionrx"]
    exp_uniq, seen = [], set()
    for ep in exp_eps:
        for s in ep.smiles_train + ep.smiles_test:
            if s not in seen:
                seen.add(s)
                exp_uniq.append(s)
    exp_s2i = {s: i for i, s in enumerate(exp_uniq)}

    Z_omni = _encode_ckpt("runs/distill-omni-v3-jkpna512/export/mp.pt", exp_uniq, device)[:, :64]
    Z_chem = _encode_ckpt("data/benchmarks/chemeleon_mp.pt", exp_uniq, device)
    Z_rdk = _rdkit2d_matrix(exp_uniq)

    # Load MiniMol embeddings aligned by SMILES
    mm_smis = Path("data/benchmarks/external/minimol512.smiles.txt").read_text().splitlines()
    mm_arr = np.load("data/benchmarks/external/minimol512.npy")
    mm_map = {s.strip(): i for i, s in enumerate(mm_smis) if s.strip()}
    mm_hit = sum(1 for s in exp_uniq if s in mm_map)
    print(f"MiniMol coverage on ExpansionRx: {mm_hit}/{len(exp_uniq)}", flush=True)
    has_minimol = mm_hit == len(exp_uniq)
    Z_mm = np.vstack([mm_arr[mm_map[s]] for s in exp_uniq]).astype(np.float32) if has_minimol else None

    encoder_specs: list[tuple[str, np.ndarray, bool]] = [
        ("Omni_v3_64", Z_omni, False),
        ("CheMeleon_PCA64", Z_chem, True),
        ("RDKit2D_PCA64", Z_rdk, True),
    ]
    if Z_mm is not None:
        encoder_specs.append(("MiniMol_PCA64", Z_mm, True))

    axis1: dict[str, Any] = {}
    for enc_name, Z_raw, need_pca64 in encoder_specs:
        axis1[enc_name] = {}
        # Pre-compute train-fit PCA-64 per endpoint if needed
        ep_bases = []
        for ep in exp_eps:
            tri = [exp_s2i[s] for s in ep.smiles_train]
            tei = [exp_s2i[s] for s in ep.smiles_test]
            Xtr0, Xte0 = Z_raw[tri], Z_raw[tei]
            if need_pca64:
                sc0 = StandardScaler().fit(Xtr0)
                keep = sc0.scale_ > 1e-6
                Xtr_s = np.clip(sc0.transform(Xtr0)[:, keep], -10.0, 10.0)
                Xte_s = np.clip(sc0.transform(Xte0)[:, keep], -10.0, 10.0)
                pca = PCA(n_components=min(64, Xtr_s.shape[1]), random_state=42).fit(Xtr_s)
                Xtr0 = pca.transform(Xtr_s).astype(np.float32)
                Xte0 = pca.transform(Xte_s).astype(np.float32)
            ep_bases.append((ep, Xtr0, Xte0))

        for pred in predictors:
            seeds = [42, 43, 44] if pred == "tabpfn35-full" else [42]
            axis1[enc_name][pred] = {}
            for kind, rho in [("baseline", None)] + [(f"rho_{r}", r) for r in rhos_core]:
                mode = "baseline" if rho is None else "copy"
                seed_scores = []
                for sd in seeds:
                    vals = []
                    for ep, Xtr0, Xte0 in ep_bases:
                        Xtr, Xte = _make_redundant(Xtr0, Xte0, rho=rho, n_copies=3, mode=mode, seed=sd)
                        vals.append(_eval_one(pred, "regression", Xtr, ep.y_train, Xte, ep.y_test, "rae", weights, sd))
                    seed_scores.append(float(np.mean(vals)))
                axis1[enc_name][pred][kind] = {
                    "mean": round(float(np.mean(seed_scores)), 4),
                    "sd": round(float(np.std(seed_scores, ddof=1)) if len(seed_scores) > 1 else 0.0, 4),
                }
            b = axis1[enc_name][pred]["baseline"]["mean"]
            d0 = axis1[enc_name][pred]["rho_0.0"]["mean"] - b
            d8 = axis1[enc_name][pred]["rho_0.8"]["mean"] - b
            d99 = axis1[enc_name][pred]["rho_0.999"]["mean"] - b
            print(
                f"  [Axis1] {enc_name:16s} | {pred:13s} | base={b:.4f} | d(0.0)={d0:+.4f} | d(0.8)={d8:+.4f} | d(0.999)={d99:+.4f}",
                flush=True,
            )
    results["axis1_molecular_encoders"] = axis1

    # ==================================================================
    # AXIS 2: Multi-Feature Linear Combinations vs 1-to-1 Copies
    # ==================================================================
    print("\n=== AXIS 2: Multi-Feature Linear Combinations vs 1-to-1 Copies ===", flush=True)
    axis2: dict[str, Any] = {"ExpansionRx_Omni64": {}, "CaliforniaHousing_d8to64": {}}

    # 2a. ExpansionRx Omni64 (d=64 -> 256)
    for mode in ["copy", "lincomb4", "lincomb_dense"]:
        axis2["ExpansionRx_Omni64"][mode] = {}
        for pred in predictors:
            seeds = [42, 43] if pred == "tabpfn35-full" else [42]
            axis2["ExpansionRx_Omni64"][mode][pred] = {}
            for kind, rho in [("baseline", None)] + [(f"rho_{r}", r) for r in rhos_core]:
                m_use = "baseline" if rho is None else mode
                ss = []
                for sd in seeds:
                    vals = []
                    for ep in exp_eps:
                        tri = [exp_s2i[s] for s in ep.smiles_train]
                        tei = [exp_s2i[s] for s in ep.smiles_test]
                        Xtr, Xte = _make_redundant(Z_omni[tri], Z_omni[tei], rho=rho, n_copies=3, mode=m_use, seed=sd)
                        vals.append(_eval_one(pred, "regression", Xtr, ep.y_train, Xte, ep.y_test, "rae", weights, sd))
                    ss.append(float(np.mean(vals)))
                axis2["ExpansionRx_Omni64"][mode][pred][kind] = round(float(np.mean(ss)), 4)
            b = axis2["ExpansionRx_Omni64"][mode][pred]["baseline"]
            d0 = axis2["ExpansionRx_Omni64"][mode][pred]["rho_0.0"] - b
            d8 = axis2["ExpansionRx_Omni64"][mode][pred]["rho_0.8"] - b
            d99 = axis2["ExpansionRx_Omni64"][mode][pred]["rho_0.999"] - b
            print(
                f"  [Axis2 ExpRx] {mode:13s} | {pred:13s} | base={b:.4f} | d(0.0)={d0:+.4f} | d(0.8)={d8:+.4f} | d(0.999)={d99:+.4f}",
                flush=True,
            )

    # 2b. California Housing (d=8 -> 64, 7 added blocks -> total 64d, N_tr=500, N_te=1000)
    cal = fetch_california_housing()
    rng_cal = np.random.default_rng(1701)
    perm_cal = rng_cal.permutation(len(cal.data))
    cal_tr_x, cal_tr_y = cal.data[perm_cal[:500]].astype(np.float32), cal.target[perm_cal[:500]].astype(np.float32)
    cal_te_x, cal_te_y = cal.data[perm_cal[2000:3000]].astype(np.float32), cal.target[perm_cal[2000:3000]].astype(np.float32)

    for mode in ["copy", "lincomb4", "lincomb_dense"]:
        axis2["CaliforniaHousing_d8to64"][mode] = {}
        for pred in predictors:
            seeds = [42, 43, 44]
            axis2["CaliforniaHousing_d8to64"][mode][pred] = {}
            for kind, rho in [("baseline", None)] + [(f"rho_{r}", r) for r in rhos_core]:
                m_use = "baseline" if rho is None else mode
                ss = []
                for sd in seeds:
                    Xtr, Xte = _make_redundant(cal_tr_x, cal_te_x, rho=rho, n_copies=7, mode=m_use, seed=sd)
                    ss.append(_eval_one(pred, "regression", Xtr, cal_tr_y, Xte, cal_te_y, "rae", weights, sd))
                axis2["CaliforniaHousing_d8to64"][mode][pred][kind] = {
                    "mean": round(float(np.mean(ss)), 4),
                    "sd": round(float(np.std(ss, ddof=1)), 4),
                }
            b = axis2["CaliforniaHousing_d8to64"][mode][pred]["baseline"]["mean"]
            d0 = axis2["CaliforniaHousing_d8to64"][mode][pred]["rho_0.0"]["mean"] - b
            d8 = axis2["CaliforniaHousing_d8to64"][mode][pred]["rho_0.8"]["mean"] - b
            d99 = axis2["CaliforniaHousing_d8to64"][mode][pred]["rho_0.999"]["mean"] - b
            print(
                f"  [Axis2 CalH ] {mode:13s} | {pred:13s} | base={b:.4f} | d(0.0)={d0:+.4f} | d(0.8)={d8:+.4f} | d(0.999)={d99:+.4f}",
                flush=True,
            )
    results["axis2_linear_combinations"] = axis2

    # ==================================================================
    # AXIS 3 & 4: Non-Chemical Tabular (Regression + Classification) & Molecular Binary Classification
    # ==================================================================
    print("\n=== AXIS 3 & 4: Non-Chemical Tabular & Binary Classification ===", flush=True)

    # Build non-chemical datasets: list of (name, task_type, metric, n_copies, list_of_(Xtr, ytr, Xte, yte))
    nonchem_tasks: list[tuple[str, str, str, int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = []

    # 1. California Housing (d=8 -> 64, 3 fixed splits of N_tr=500, N_te=1000)
    cal_splits = []
    for sp in range(3):
        p = np.random.default_rng(100 + sp).permutation(len(cal.data))
        cal_splits.append((
            cal.data[p[:500]].astype(np.float32),
            cal.target[p[:500]].astype(np.float32),
            cal.data[p[2000:3000]].astype(np.float32),
            cal.target[p[2000:3000]].astype(np.float32),
        ))
    nonchem_tasks.append(("NonChem_CalHousing_reg", "regression", "rae", 7, cal_splits))

    # 2. Diabetes (d=10 -> 40, 5-fold CV)
    diab = load_diabetes()
    kf5 = KFold(n_splits=5, shuffle=True, random_state=42)
    diab_splits = [
        (diab.data[tr].astype(np.float32), diab.target[tr].astype(np.float32), diab.data[te].astype(np.float32), diab.target[te].astype(np.float32))
        for tr, te in kf5.split(diab.data)
    ]
    nonchem_tasks.append(("NonChem_Diabetes_reg", "regression", "rae", 3, diab_splits))

    # 3. Friedman #1 nonlinear (d=16 -> 64, 3 splits N_tr=500, N_te=1000)
    fr_splits = []
    for sp in range(3):
        Xf, yf = make_friedman1(n_samples=1500, n_features=16, noise=1.0, random_state=200 + sp)
        fr_splits.append((Xf[:500].astype(np.float32), yf[:500].astype(np.float32), Xf[500:].astype(np.float32), yf[500:].astype(np.float32)))
    nonchem_tasks.append(("NonChem_Friedman1_reg", "regression", "rae", 3, fr_splits))

    # 3b. OpenML cpu_act (real non-chemical systems regression, d=21 -> 84, 3 splits N_tr=500, N_te=1000)
    try:
        cpu = fetch_openml(name="cpu_act", version=1, as_frame=True, parser="auto")
        X_cp = cpu.data.to_numpy(dtype=np.float32)
        y_cp = cpu.target.to_numpy(dtype=np.float32)
        cp_splits = []
        for sp in range(3):
            p = np.random.default_rng(400 + sp).permutation(len(X_cp))
            cp_splits.append((X_cp[p[:500]], y_cp[p[:500]], X_cp[p[2000:3000]], y_cp[p[2000:3000]]))
        nonchem_tasks.append(("NonChem_CPUAct_reg", "regression", "rae", 3, cp_splits))
    except Exception as e:
        print(f"Skipping cpu_act: {e}", flush=True)

    # 4. Breast Cancer Wisconsin (d=30 -> 120, 5-fold Stratified CV, binary classification)
    bc = load_breast_cancer()
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    bc_splits = [
        (bc.data[tr].astype(np.float32), bc.target[tr].astype(np.float32), bc.data[te].astype(np.float32), bc.target[te].astype(np.float32))
        for tr, te in skf5.split(bc.data, bc.target)
    ]
    nonchem_tasks.append(("NonChem_BreastCancer_cls", "classification", "logloss", 3, bc_splits))

    # 5. Digits Even-vs-Odd (PCA-32 -> 128, 3 splits N_tr=500, N_te=500, binary classification)
    dig = load_digits()
    dig_y = (dig.target % 2).astype(np.float32)
    dig_splits = []
    for sp in range(3):
        p = np.random.default_rng(300 + sp).permutation(len(dig.data))
        tr_i, te_i = p[:500], p[500:1000]
        sc_d = StandardScaler().fit(dig.data[tr_i])
        pca_d = PCA(n_components=32, random_state=42).fit(sc_d.transform(dig.data[tr_i]))
        dig_splits.append((
            pca_d.transform(sc_d.transform(dig.data[tr_i])).astype(np.float32),
            dig_y[tr_i],
            pca_d.transform(sc_d.transform(dig.data[te_i])).astype(np.float32),
            dig_y[te_i],
        ))
    nonchem_tasks.append(("NonChem_DigitsBin_cls", "classification", "logloss", 3, dig_splits))

    # 6. OpenML Ionosphere (d=32 -> 128, 5-fold Stratified CV)
    try:
        iono = fetch_openml(name="ionosphere", version=1, as_frame=True, parser="auto")
        X_io = iono.data.to_numpy(dtype=np.float32)
        keep_io = X_io.std(axis=0) > 1e-6
        X_io = X_io[:, keep_io]
        y_io = (iono.target.astype(str) == "g").to_numpy(dtype=np.float32)
        io_splits = [
            (X_io[tr], y_io[tr], X_io[te], y_io[te]) for tr, te in skf5.split(X_io, y_io)
        ]
        nonchem_tasks.append(("NonChem_Ionosphere_cls", "classification", "logloss", 3, io_splits))
    except Exception as e:
        print(f"Skipping ionosphere: {e}", flush=True)

    # 7. Molecular Binary Classification (TDC BBB, DILI, AMES + OpenADMET CYP TDI) with Omni[:64] -> 256d
    mol_cls_eps = []
    for suite_k, ep_filter in [
        ("openadmet-cyp", lambda e: e.suite == "openadmet-cyp-tdi"),
        ("polaris28", lambda e: any(k in e.name.lower() for k in ("bbb-martins", "dili", "ames"))),
    ]:
        for e in load_benchmark_suite(suite_k, bench_dir):
            if ep_filter(e):
                mol_cls_eps.append(e)
    mc_uniq, seen_mc = [], set()
    for ep in mol_cls_eps:
        for s in ep.smiles_train + ep.smiles_test:
            if s not in seen_mc:
                seen_mc.add(s)
                mc_uniq.append(s)
    mc_s2i = {s: i for i, s in enumerate(mc_uniq)}
    Z_mc_omni = _encode_ckpt("runs/distill-omni-v3-jkpna512/export/mp.pt", mc_uniq, device)[:, :64]
    mol_cls_splits = []
    for ep in mol_cls_eps:
        tri = [mc_s2i[s] for s in ep.smiles_train]
        tei = [mc_s2i[s] for s in ep.smiles_test]
        mol_cls_splits.append((Z_mc_omni[tri], ep.y_train.astype(np.float32), Z_mc_omni[tei], ep.y_test.astype(np.float32)))
    nonchem_tasks.append(("Mol_5BinCls_Omni64", "classification", "logloss", 3, mol_cls_splits))

    axis34: dict[str, Any] = {}
    for tname, ttype, metric, n_cop, splits in nonchem_tasks:
        axis34[tname] = {"task_type": ttype, "metric": metric, "n_splits": len(splits), "d_base": int(splits[0][0].shape[1]), "d_exp": int(splits[0][0].shape[1] * (1 + n_cop)), "predictors": {}}
        for pred in predictors:
            axis34[tname]["predictors"][pred] = {}
            for kind, rho in [("baseline", None)] + [(f"rho_{r}", r) for r in rhos_core]:
                mode = "baseline" if rho is None else "copy"
                vals_primary = []
                vals_auroc = []
                for sp_i, (Xtr0, ytr, Xte0, yte) in enumerate(splits):
                    Xtr, Xte = _make_redundant(Xtr0, Xte0, rho=rho, n_copies=n_cop, mode=mode, seed=42 + sp_i)
                    yp, _, _ = _fit_predict_one_fold(
                        pred,
                        ttype,  # type: ignore[arg-type]
                        Xtr,
                        ytr,
                        np.empty((0, Xtr.shape[1]), dtype=np.float32),
                        np.empty((0,), dtype=np.float32),
                        Xte,
                        weights=weights,
                        seed=42 + sp_i,
                    )
                    vals_primary.append(_score(yte, yp, metric))
                    if ttype == "classification":
                        vals_auroc.append(_score(yte, yp, "auroc"))
                entry: dict[str, float] = {"mean": round(float(np.mean(vals_primary)), 4)}
                if ttype == "classification":
                    entry["auroc"] = round(float(np.mean(vals_auroc)), 4)
                axis34[tname]["predictors"][pred][kind] = entry

            b = axis34[tname]["predictors"][pred]["baseline"]["mean"]
            d0 = axis34[tname]["predictors"][pred]["rho_0.0"]["mean"] - b
            d8 = axis34[tname]["predictors"][pred]["rho_0.8"]["mean"] - b
            d99 = axis34[tname]["predictors"][pred]["rho_0.999"]["mean"] - b
            extra = ""
            if ttype == "classification":
                ba = axis34[tname]["predictors"][pred]["baseline"]["auroc"]
                a8 = axis34[tname]["predictors"][pred]["rho_0.8"]["auroc"] - ba
                extra = f" | AUROC base={ba:.4f}, d(0.8)={a8:+.4f}"
            print(
                f"  [Axis3/4] {tname:24s} | {pred:13s} | {metric} base={b:.4f} | d(0.0)={d0:+.4f} | d(0.8)={d8:+.4f} | d(0.999)={d99:+.4f}{extra}",
                flush=True,
            )
    results["axis34_cross_domain_and_cls"] = axis34

    # ==================================================================
    # AXIS 5: 2D Heatmap (Sample Size N x Correlation Strength rho)
    # ==================================================================
    print("\n=== AXIS 5: Sample Size N x Correlation rho Heatmaps ===", flush=True)
    rhos_grid = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.999]
    n_grid_mol = [100, 250, 500, 1000, 2500]
    n_grid_nonchem = [100, 250, 500, 1000, 2000]

    # 5a. Molecular: ExpansionRx LogD (largest endpoint: N_tr=5039, N_te=2282 -> subsample N_tr, fixed blind test)
    ep_logd = [e for e in exp_eps if "logd" in e.name.lower()][0]
    tri_ld = [exp_s2i[s] for s in ep_logd.smiles_train]
    tei_ld = [exp_s2i[s] for s in ep_logd.smiles_test]
    X_ld_tr_all, y_ld_tr_all = Z_omni[tri_ld], ep_logd.y_train.astype(np.float32)
    X_ld_te, y_ld_te = Z_omni[tei_ld], ep_logd.y_test.astype(np.float32)

    # 5b. Non-chemical: California Housing (d=8 -> 64, N_te=1000)
    p_ch = np.random.default_rng(777).permutation(len(cal.data))
    X_ch_tr_all, y_ch_tr_all = cal.data[p_ch[:2500]].astype(np.float32), cal.target[p_ch[:2500]].astype(np.float32)
    X_ch_te, y_ch_te = cal.data[p_ch[3000:4000]].astype(np.float32), cal.target[p_ch[3000:4000]].astype(np.float32)

    # 5c. Non-chemical: Friedman #1 (d=16 -> 64, N_te=1000)
    X_fr_all, y_fr_all = make_friedman1(n_samples=3500, n_features=16, noise=1.0, random_state=777)
    X_fr_tr_all, y_fr_tr_all = X_fr_all[:2500].astype(np.float32), y_fr_all[:2500].astype(np.float32)
    X_fr_te, y_fr_te = X_fr_all[2500:].astype(np.float32), y_fr_all[2500:].astype(np.float32)

    heatmap_specs = [
        ("Mol_ExpRx_LogD_d64to256", n_grid_mol, 3, X_ld_tr_all, y_ld_tr_all, X_ld_te, y_ld_te),
        ("NonChem_CalHousing_d8to64", n_grid_nonchem, 7, X_ch_tr_all, y_ch_tr_all, X_ch_te, y_ch_te),
        ("NonChem_Friedman1_d16to64", n_grid_nonchem, 3, X_fr_tr_all, y_fr_tr_all, X_fr_te, y_fr_te),
    ]

    axis5: dict[str, Any] = {}
    for hm_name, n_grid, n_cop, Xtr_pool, ytr_pool, Xte0, yte0 in heatmap_specs:
        axis5[hm_name] = {"n_grid": n_grid, "rho_grid": rhos_grid, "predictors": {}}
        for pred in predictors:
            axis5[hm_name]["predictors"][pred] = {}
            seeds = [42, 43, 44]
            for n_tr in n_grid:
                axis5[hm_name]["predictors"][pred][str(n_tr)] = {}
                for kind, rho in [("baseline", None)] + [(f"rho_{r}", r) for r in rhos_grid]:
                    mode = "baseline" if rho is None else "copy"
                    vals = []
                    for sd in seeds:
                        sub_idx = np.random.default_rng(sd * 1000 + n_tr).choice(len(Xtr_pool), size=n_tr, replace=False)
                        Xtr, Xte = _make_redundant(Xtr_pool[sub_idx], Xte0, rho=rho, n_copies=n_cop, mode=mode, seed=sd)
                        vals.append(_eval_one(pred, "regression", Xtr, ytr_pool[sub_idx], Xte, yte0, "rae", weights, sd))
                    axis5[hm_name]["predictors"][pred][str(n_tr)][kind] = round(float(np.mean(vals)), 4)
                row_d = axis5[hm_name]["predictors"][pred][str(n_tr)]
                b = row_d["baseline"]
                print(
                    f"  [Heatmap] {hm_name:26s} | {pred:13s} | N={n_tr:4d} | base={b:.4f} | "
                    f"d(0.0)={row_d['rho_0.0']-b:+.4f} | d(0.8)={row_d['rho_0.8']-b:+.4f} | d(0.95)={row_d['rho_0.95']-b:+.4f} | d(0.999)={row_d['rho_0.999']-b:+.4f}",
                    flush=True,
                )
    results["axis5_N_by_rho_heatmaps"] = axis5
    results["total_elapsed_s"] = round(time.perf_counter() - t0_all, 1)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_dir / 'results.json'} in {results['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
