#!/usr/bin/env python3
"""Revision Experiment A3: Representation Geometry vs. Downstream ADMET Audit.

Directly investigates why `RankMe` alone does not monotonically predict downstream ADMET
accuracy (e.g., `Sum+ReLU` RankMe 65.7 achieving Exp256=0.6560 vs `Sum+LeakyReLU` 113.2
at 0.6672 and `No-MRL` 143.3 at 0.6707).

Computes five complementary representation-geometry & information metrics on BOTH:
  (A) Controlled 50k 2x2 Readout + Architecture + MRL Ablation Panel (8 models, d=256), AND
  (B) Full-Scale Saved Checkpoints (11 models: CheMeleon-2048, baby-64..1024, 4T Mean+ReLU,
      1T-CheMeleon, 1T-Monroe, Omni v3-JKPNA512, Omni v3-Sum1024).

Geometry & information metrics (evaluated on unseen blind molecules):
  1. Effective rank: `RankMe` and normalized `RankMe / d`
  2. Feature redundancy: mean off-diagonal `|r_ij|`, `frac(|r_ij| > 0.5)`
  3. Covariance eigenspectrum: Participation Ratio `PR`, `PR/d`, Top-10 & Top-32 var share
  4. Molecular size retention: `|r(||z||, N_heavy)|`, linear `R2(Z -> N_heavy)`,
     linear `R2(Z -> MW)`, and `bRo5 / Ro5` norm ratio (CycPeptMPDB vs ExpansionRx)
  5. Teacher information retention: 5-fold RidgeCV variance-weighted `R2` reconstructing
     each of the 4 teachers (CheMeleon, MiniMol, Monroe, Mordred) on 2,000 unseen molecules.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from chemprop.featurizers import CuikmolmakerMolGraphFeaturizer
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from baby_chemeleon.arch import build_mp_and_agg
from baby_chemeleon.benchmarks import load_benchmark_suite
from baby_chemeleon.distill import DistillConfig, MultiTeacherDistillStudent, _compute_distill_loss
from baby_chemeleon.eval import _load_mp_and_agg
from baby_chemeleon.tabular_eval import _fit_predict_one_fold, resolve_default_weights
from scripts.eval_readout_frontier import _SubDataset, _collate, _rankme, _scaffold_kfold

RDLogger.DisableLog("rdApp.*")  # type: ignore


def _mol_sizes(smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n_heavy = np.zeros(len(smiles), dtype=np.float32)
    mw = np.zeros(len(smiles), dtype=np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            n_heavy[i] = float(m.GetNumHeavyAtoms())
            mw[i] = float(Descriptors.MolWt(m))
    return n_heavy, mw


def _geometry_metrics(Z: np.ndarray, Z_bro5: np.ndarray, n_heavy: np.ndarray, mw: np.ndarray) -> dict[str, float]:
    X = Z.astype(np.float64)
    n, d = X.shape
    rm = _rankme(X)

    # Off-diagonal absolute correlation
    std = X.std(axis=0)
    live = std > 1e-8
    Xl = X[:, live]
    if Xl.shape[1] >= 2:
        C = np.corrcoef(Xl, rowvar=False)
        C = np.nan_to_num(C, nan=0.0)
        iu = np.triu_indices(C.shape[0], k=1)
        abs_c = np.abs(C[iu])
        mean_abs_r = float(abs_c.mean())
        frac_gt05 = float((abs_c > 0.5).mean())
        frac_gt08 = float((abs_c > 0.8).mean())
    else:
        mean_abs_r = 0.0
        frac_gt05 = 0.0
        frac_gt08 = 0.0

    # Covariance eigenspectrum (standardized vs raw)
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(n - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals[::-1], 0.0, None)
    s1 = float(eigvals.sum())
    s2 = float((eigvals ** 2).sum())
    pr = (s1 * s1) / max(s2, 1e-12)
    top10_var = float(eigvals[: min(10, d)].sum() / max(s1, 1e-12))
    top32_var = float(eigvals[: min(32, d)].sum() / max(s1, 1e-12))
    eff_cond = float(eigvals[0] / max(eigvals[min(31, d - 1)], 1e-12))

    # Standardized correlation-matrix PR (removes feature scaling differences)
    if Xl.shape[1] >= 2:
        eig_c = np.clip(np.linalg.eigvalsh(C)[::-1], 0.0, None)
        pr_corr = float((eig_c.sum() ** 2) / max((eig_c ** 2).sum(), 1e-12))
    else:
        pr_corr = 1.0

    # Molecular size retention
    norms = np.linalg.norm(X, axis=1)
    norms_bro5 = np.linalg.norm(Z_bro5.astype(np.float64), axis=1)
    norm_ratio = float(norms_bro5.mean() / max(norms.mean(), 1e-12))
    r_norm_heavy = float(pearsonr(norms, n_heavy)[0]) if norms.std() > 1e-8 else 0.0
    rho_norm_heavy = float(spearmanr(norms, n_heavy).statistic) if norms.std() > 1e-8 else 0.0

    # Linear probe R^2 for N_heavy and MW (5-fold RidgeCV)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    alphas = np.logspace(-2, 4, 13)
    p_heavy = np.zeros(n, dtype=np.float64)
    p_mw = np.zeros(n, dtype=np.float64)
    for tr, va in kf.split(X):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xva = sc.transform(X[tr]), sc.transform(X[va])
        p_heavy[va] = RidgeCV(alphas=alphas).fit(Xtr, n_heavy[tr]).predict(Xva)
        p_mw[va] = RidgeCV(alphas=alphas).fit(Xtr, mw[tr]).predict(Xva)
    r2_heavy = float(r2_score(n_heavy, p_heavy))
    r2_mw = float(r2_score(mw, p_mw))

    return {
        "d": int(d),
        "live_dims": int(live.sum()),
        "rankme": round(rm, 3),
        "rankme_frac": round(rm / d, 4),
        "mean_abs_r": round(mean_abs_r, 4),
        "frac_r_gt05": round(frac_gt05, 4),
        "frac_r_gt08": round(frac_gt08, 4),
        "pr_cov": round(pr, 3),
        "pr_cov_frac": round(pr / d, 4),
        "pr_corr": round(pr_corr, 3),
        "pr_corr_frac": round(pr_corr / d, 4),
        "top10_var": round(top10_var, 4),
        "top32_var": round(top32_var, 4),
        "cond_1_32": round(eff_cond, 2),
        "norm_ratio_bro5": round(norm_ratio, 4),
        "r_norm_heavy": round(r_norm_heavy, 4),
        "rho_norm_heavy": round(rho_norm_heavy, 4),
        "r2_linear_heavy": round(r2_heavy, 4),
        "r2_linear_mw": round(r2_mw, 4),
    }


def _teacher_recon_r2(Z_val: np.ndarray, teacher_pcs: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """5-fold RidgeCV variance-weighted R^2 reconstructing top-32 PCs of each teacher."""
    X = Z_val.astype(np.float64)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    alphas = np.logspace(-2, 4, 13)
    out: dict[str, float] = {}
    for tname, (Y, var_w) in teacher_pcs.items():
        preds = np.zeros_like(Y)
        for tr, va in kf.split(X):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xva = sc.transform(X[tr]), sc.transform(X[va])
            reg = RidgeCV(alphas=alphas).fit(Xtr, Y[tr])
            preds[va] = reg.predict(Xva)
        r2s = np.array([r2_score(Y[:, j], preds[:, j]) for j in range(Y.shape[1])], dtype=np.float64)
        out[f"recon_{tname}"] = round(float(np.sum(r2s * var_w) / np.sum(var_w)), 4)
    out["recon_mean4"] = round(float(np.mean(list(out.values()))), 4)
    return out


@torch.inference_mode()
def _encode_mp_agg(mp: Any, agg: Any, smiles: list[str], device: torch.device, bs: int = 1024) -> np.ndarray:
    mp = mp.to(device).eval()
    agg = agg.to(device).eval()
    feat = CuikmolmakerMolGraphFeaturizer(atom_featurizer_mode="V2")
    outs = []
    for st in range(0, len(smiles), bs):
        bmg = feat(smiles[st : st + bs])
        bmg.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outs.append(agg(mp(bmg), bmg.batch).float().cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def _eval_openadmet_and_caco2(
    Z_suites: dict[str, np.ndarray],
    Z_caco: np.ndarray,
    suites_data: list[Any],
    y_caco: np.ndarray,
    fids_caco: np.ndarray,
    weights: dict[str, str | None],
    dim_slice: int | None = None,
) -> dict[str, float]:
    res: dict[str, float] = {}
    for sname, mkey, eps, _, s2i in suites_data:
        Z = Z_suites[sname]
        if dim_slice is not None and Z.shape[1] > dim_slice:
            Z = Z[:, :dim_slice]
        vals = []
        for ep in eps:
            tri = [s2i[s] for s in ep.smiles_train]
            tei = [s2i[s] for s in ep.smiles_test]
            sc = StandardScaler().fit(Z[tri])
            Xtr = np.clip(sc.transform(Z[tri]), -10.0, 10.0).astype(np.float32)
            Xte = np.clip(sc.transform(Z[tei]), -10.0, 10.0).astype(np.float32)
            yp, _, _ = _fit_predict_one_fold(
                "tabpfn35-full",
                ep.task_type,
                Xtr,
                ep.y_train.astype(np.float32),
                np.empty((0, Xtr.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                Xte,
                weights=weights,
                seed=42,
            )
            if mkey == "rae":
                mae = float(np.mean(np.abs(ep.y_test - yp)))
                denom = float(np.mean(np.abs(ep.y_test - np.mean(ep.y_test))))
                vals.append(mae / max(denom, 1e-12))
            elif mkey == "mae":
                vals.append(float(np.mean(np.abs(ep.y_test - yp))))
            elif mkey == "pr_auc":
                vals.append(float(average_precision_score(ep.y_test, yp)))
        res[sname] = round(float(np.mean(vals)), 4)

    # CycPeptMPDB Caco-2 5-fold Murcko CV
    Zc = Z_caco[:, :dim_slice] if (dim_slice is not None and Z_caco.shape[1] > dim_slice) else Z_caco
    oof = np.zeros_like(y_caco)
    for f in range(5):
        tr = fids_caco != f
        va = fids_caco == f
        sc = StandardScaler().fit(Zc[tr])
        Xtr = np.clip(sc.transform(Zc[tr]), -10.0, 10.0).astype(np.float32)
        Xva = np.clip(sc.transform(Zc[va]), -10.0, 10.0).astype(np.float32)
        yp, _, _ = _fit_predict_one_fold(
            "tabpfn35-full",
            "regression",
            Xtr,
            y_caco[tr],
            np.empty((0, Xtr.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            Xva,
            weights=weights,
            seed=42,
        )
        oof[va] = yp
    res["cycpept_caco2_r2"] = round(float(r2_score(y_caco, oof)), 4)
    return res


def main() -> None:
    t0_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()

    out_dir = Path("runs/exp_rev_a3_geometry")
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 50k train + 2k strictly unseen val slice from distill_200k
    n_tr = 50000
    n_val_start, n_val_end = 190000, 192500  # strictly in Omni v3's 10k val tail!
    all_lines = [s.strip() for s in Path("data/distill_200k/smiles.txt").read_text().splitlines() if s.strip()]
    smis_tr_raw = all_lines[:n_tr]
    smis_val_raw = all_lines[n_val_start:n_val_end]

    t_specs = [
        ("chemeleon", "data/distill_200k/teacher_chemeleon2048.npy"),
        ("minimol", "data/distill_200k/teacher_minimol512.npy"),
        ("monroe", "data/distill_200k/teacher_monroe720.npy"),
        ("mordred", "data/distill_200k/teacher_mordred1592.npy"),
    ]

    def _load_slice(st: int, ed: int) -> tuple[list[str], list[np.ndarray], np.ndarray]:
        sm = all_lines[st:ed]
        valid = np.ones(len(sm), dtype=bool)
        arrs = []
        for tname, tf in t_specs:
            a = np.asarray(np.load(tf, mmap_mode="r")[st:ed], dtype=np.float32)
            if tname == "mordred":
                a = np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
            else:
                valid &= np.isfinite(a).all(axis=1)
            arrs.append(a)
        sm_ok = [s for s, ok in zip(sm, valid, strict=True) if ok]
        return sm_ok, [a[valid] for a in arrs], valid

    smis_tr, raw_tr, _ = _load_slice(0, n_tr)
    smis_val, raw_val, _ = _load_slice(n_val_start, n_val_end)
    smis_val = smis_val[:2000]
    raw_val = [a[:2000] for a in raw_val]

    y_tr_list: list[np.ndarray] = []
    teacher_pcs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for (tname, _), atr, ava in zip(t_specs, raw_tr, raw_val, strict=True):
        sc = StandardScaler().fit(atr)
        keep = sc.scale_ > 1e-6
        ytr = np.clip(sc.transform(atr)[:, keep], -6.0, 6.0).astype(np.float32)
        yva = np.clip(sc.transform(ava)[:, keep], -6.0, 6.0).astype(np.float32)
        y_tr_list.append(ytr)
        pca = PCA(n_components=32, random_state=42).fit(yva)
        teacher_pcs[tname] = (pca.transform(yva).astype(np.float64), pca.explained_variance_ratio_.astype(np.float64))
    teacher_dims = [y.shape[1] for y in y_tr_list]
    print(f"Loaded 50k train ({len(smis_tr):,}) + 2k unseen val ({len(smis_val):,}), t_dims={teacher_dims}", flush=True)

    # 2. Load blind OpenADMET & CycPeptMPDB
    bench_dir = Path("data/benchmarks")
    suites_data = []
    for load_k, sname, mkey in [
        ("openadmet-expansionrx", "openadmet-expansionrx", "rae"),
        ("openadmet-pxr", "openadmet-pxr", "mae"),
        ("openadmet-cyp", "openadmet-cyp-inh", "mae"),
        ("openadmet-cyp", "openadmet-cyp-tdi", "pr_auc"),
    ]:
        eps = [e for e in load_benchmark_suite(load_k, bench_dir) if e.suite == sname]
        uniq, seen = [], set()
        for ep in eps:
            for s in ep.smiles_train + ep.smiles_test:
                if s not in seen:
                    seen.add(s)
                    uniq.append(s)
        suites_data.append((sname, mkey, eps, uniq, {s: i for i, s in enumerate(uniq)}))

    exp_smiles = suites_data[0][3]
    exp_heavy, exp_mw = _mol_sizes(exp_smiles)

    cdf = pd.read_csv("data/benchmarks/non_admet/cycpeptmpdb.csv", low_memory=False)
    sub_c = cdf[cdf["Caco2"].notna() & (cdf["Caco2"] > -9.9)].copy()
    smis_caco = [str(s).strip() for s in sub_c["SMILES"].tolist()]
    y_caco = sub_c["Caco2"].to_numpy(dtype=np.float32)
    fids_caco = _scaffold_kfold(smis_caco, n_splits=5)

    # ------------------------------------------------------------------
    # PART A: Controlled 50k 8-model panel (2x2 factorial + readout frontier + No-MRL)
    # ------------------------------------------------------------------
    ds_tr = _SubDataset(smis_tr, y_tr_list)
    dl_tr = DataLoader(
        ds_tr, batch_size=512, shuffle=True, collate_fn=_collate, num_workers=6, pin_memory=True, persistent_workers=True
    )

    panel_50k = [
        ("01_mean_relu", "dmpnn", "mean", "relu", (64, 128, 256)),
        ("A1_mean_leakyrelu", "dmpnn", "mean", "leakyrelu", (64, 128, 256)),
        ("A2_sum_relu", "dmpnn", "sum", "relu", (64, 128, 256)),
        ("02_sum_leakyrelu", "dmpnn", "sum", "leakyrelu", (64, 128, 256)),
        ("06_pna_log_silu", "dmpnn", "pna_log", "silu", (64, 128, 256)),
        ("09_jk_pna_sum_silu", "jk_dmpnn", "pna_sum", "silu", (64, 128, 256)),
        ("14_jk_pna_log_leakyrelu", "jk_dmpnn", "pna_log", "leakyrelu", (64, 128, 256)),
        ("B4_jk_pna_log_no_mrl", "jk_dmpnn", "pna_log", "leakyrelu", (256,)),
    ]

    rows_50k: list[dict[str, Any]] = []
    for name, mp_t, agg_t, act, mrl_dims in panel_50k:
        t0 = time.perf_counter()
        mp, agg, _ = build_mp_and_agg(d_h=256, depth=6, mp_type=mp_t, agg_type=agg_t, activation=act)
        ckpt_p = ckpt_dir / f"{name}.pt"
        if ckpt_p.exists():
            sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            mp.load_state_dict(sd["mp"])
            agg.load_state_dict(sd["agg"])
        else:
            torch.manual_seed(1701)
            np.random.seed(1701)
            student = MultiTeacherDistillStudent(mp, agg, teacher_dims, mrl_dims).to(device)
            cfg_l = DistillConfig(d_h=256, depth=6, mrl_dims=mrl_dims, w_mse=1.0, w_cos=0.5, w_var=0.0, w_cov=0.005, w_rel=0.1)
            opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-4)
            epochs = 10
            tot = epochs * len(dl_tr)
            ws = max(1, int(0.05 * tot))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: float(s + 1) / ws if s < ws else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - ws) / max(1, tot - ws)))
            )
            for _ in range(epochs):
                student.train()
                for bmg, ys in dl_tr:
                    bmg.to(device)
                    ys = [y.to(device, non_blocking=True) for y in ys]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        zf, preds = student(bmg)
                        loss, _ = _compute_distill_loss(zf, preds, ys, cfg_l, mrl_dims=mrl_dims)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                    opt.step()
                    sched.step()
            torch.save({"mp": student.mp.state_dict(), "agg": student.agg.state_dict()}, ckpt_p)
            mp, agg = student.mp, student.agg

        Z_suites = {sn: _encode_mp_agg(mp, agg, uq, device) for sn, _, _, uq, _ in suites_data}
        Z_caco = _encode_mp_agg(mp, agg, smis_caco, device)
        Z_val = _encode_mp_agg(mp, agg, smis_val, device)

        geom_256 = _geometry_metrics(Z_suites["openadmet-expansionrx"], Z_caco, exp_heavy, exp_mw)
        geom_64 = _geometry_metrics(Z_suites["openadmet-expansionrx"][:, :64], Z_caco[:, :64], exp_heavy, exp_mw)
        recon_256 = _teacher_recon_r2(Z_val, teacher_pcs)
        recon_64 = _teacher_recon_r2(Z_val[:, :64], teacher_pcs)
        perf_256 = _eval_openadmet_and_caco2(Z_suites, Z_caco, suites_data, y_caco, fids_caco, weights, dim_slice=None)
        perf_64 = _eval_openadmet_and_caco2(Z_suites, Z_caco, suites_data, y_caco, fids_caco, weights, dim_slice=64)

        row = {
            "name": name,
            "panel": "50k_controlled",
            "geom_full": geom_256,
            "geom_64": geom_64,
            "recon_full": recon_256,
            "recon_64": recon_64,
            "perf_full": perf_256,
            "perf_64": perf_64,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        rows_50k.append(row)
        print(
            f"[50k] {name:24s} | RM={geom_256['rankme']:5.1f} | |r|={geom_256['mean_abs_r']:.3f} | "
            f"PR_c={geom_256['pr_corr']:5.1f} | r(N)={geom_256['r_norm_heavy']:+.3f} | R2(H)={geom_256['r2_linear_heavy']:.3f} | "
            f"Recon={recon_256['recon_mean4']:.3f} | Exp256={perf_256['openadmet-expansionrx']:.4f} | "
            f"Exp64={perf_64['openadmet-expansionrx']:.4f} | Caco2={perf_256['cycpept_caco2_r2']:.4f} ({row['elapsed_s']}s)",
            flush=True,
        )
        del mp, agg
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART B: Full-scale saved checkpoints (11 models)
    # ------------------------------------------------------------------
    full_models = [
        ("CheMeleon-2048", "data/benchmarks/chemeleon_mp.pt"),
        ("baby-64", "runs/baby-64/export/mp.pt"),
        ("baby-128", "runs/baby-128/export/mp.pt"),
        ("baby-256", "runs/baby-256/export/mp.pt"),
        ("baby-512", "runs/baby-512/export/mp.pt"),
        ("baby-1024", "runs/baby-1024/export/mp.pt"),
        ("4T_Mean_ReLU_512", "runs/distill-omni-mrl512/export/mp.pt"),
        ("1T_CheMeleon_JKPNA512", "runs/distill-1t-chemeleon-jkpna512/export/mp.pt"),
        ("1T_Monroe_JKPNA512", "runs/distill-1t-monroe-jkpna512/export/mp.pt"),
        ("Omni_v3_JKPNA512", "runs/distill-omni-v3-jkpna512/export/mp.pt"),
        ("Omni_v3_Sum1024", "runs/distill-omni-v3-sum1024/export/mp.pt"),
    ]

    rows_full: list[dict[str, Any]] = []
    for name, path in full_models:
        t0 = time.perf_counter()
        mp, agg = _load_mp_and_agg(path)
        Z_suites = {sn: _encode_mp_agg(mp, agg, uq, device) for sn, _, _, uq, _ in suites_data}
        Z_caco = _encode_mp_agg(mp, agg, smis_caco, device)
        Z_val = _encode_mp_agg(mp, agg, smis_val, device)

        geom_full = _geometry_metrics(Z_suites["openadmet-expansionrx"], Z_caco, exp_heavy, exp_mw)
        recon_full = _teacher_recon_r2(Z_val, teacher_pcs)
        perf_full = _eval_openadmet_and_caco2(Z_suites, Z_caco, suites_data, y_caco, fids_caco, weights, dim_slice=None)

        row = {
            "name": name,
            "panel": "full_scale",
            "geom_full": geom_full,
            "recon_full": recon_full,
            "perf_full": perf_full,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        rows_full.append(row)
        print(
            f"[FULL] {name:22s} (d={geom_full['d']:4d}) | RM/d={geom_full['rankme_frac']:.3f} | |r|={geom_full['mean_abs_r']:.3f} | "
            f"PR_c/d={geom_full['pr_corr_frac']:.3f} | R2(H)={geom_full['r2_linear_heavy']:.3f} | "
            f"Recon={recon_full['recon_mean4']:.3f} | Exp={perf_full['openadmet-expansionrx']:.4f} | "
            f"Caco2={perf_full['cycpept_caco2_r2']:.4f} ({row['elapsed_s']}s)",
            flush=True,
        )
        del mp, agg
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART C: Spearman correlations between geometry/info metrics and downstream ADMET
    # ------------------------------------------------------------------
    def _corr_table(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, float]]:
        metrics = [
            ("rankme", lambda r: r["geom_full"]["rankme"]),
            ("rankme_frac", lambda r: r["geom_full"]["rankme_frac"]),
            ("mean_abs_r", lambda r: r["geom_full"]["mean_abs_r"]),
            ("pr_corr_frac", lambda r: r["geom_full"]["pr_corr_frac"]),
            ("top10_var", lambda r: r["geom_full"]["top10_var"]),
            ("r_norm_heavy", lambda r: r["geom_full"]["r_norm_heavy"]),
            ("r2_linear_heavy", lambda r: r["geom_full"]["r2_linear_heavy"]),
            ("recon_monroe", lambda r: r["recon_full"]["recon_monroe"]),
            ("recon_mean4", lambda r: r["recon_full"]["recon_mean4"]),
        ]
        targets = [
            ("ExpRx_RAE_down", lambda r: r["perf_full"]["openadmet-expansionrx"]),
            ("PXR_MAE_down", lambda r: r["perf_full"]["openadmet-pxr"]),
            ("CYP_Inh_down", lambda r: r["perf_full"]["openadmet-cyp-inh"]),
            ("CYP_TDI_up", lambda r: r["perf_full"]["openadmet-cyp-tdi"]),
            ("Caco2_R2_up", lambda r: r["perf_full"]["cycpept_caco2_r2"]),
        ]
        out: dict[str, dict[str, float]] = {}
        print(f"\n=== Spearman Correlations ({label}, N={len(rows)}) ===", flush=True)
        for mname, mfn in metrics:
            xv = [mfn(r) for r in rows]
            out[mname] = {}
            parts = []
            for tname, tfn in targets:
                yv = [tfn(r) for r in rows]
                rho = float(spearmanr(xv, yv).statistic)
                out[mname][tname] = round(rho, 3)
                parts.append(f"{tname}={rho:+.2f}")
            print(f"  {mname:16s}: " + " | ".join(parts), flush=True)
        return out

    corrs = {
        "50k_controlled": _corr_table(rows_50k, "50k Controlled Readout/MRL"),
        "full_scale": _corr_table(rows_full, "Full-Scale Checkpoints"),
    }

    summary = {
        "rows_50k": rows_50k,
        "rows_full": rows_full,
        "correlations": corrs,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_dir / 'results.json'} in {summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
