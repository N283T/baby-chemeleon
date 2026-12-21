#!/usr/bin/env python3
"""Follow-up Experiment F1: RoFE (Rotated Frozen Embeddings, Qiao et al., arXiv:2611.31049) Control.

Directly tests whether applying a Haar-random orthogonal rotation R in O(d) to unwhitened
train-fit PCA scores of `CheMeleon-2048` (exact RoFE protocol: PCA(whiten=False) -> X @ R ->
train StandardScaler + clip -> TabPFN-3.5-full) rescues PCA compression and closes the gap
to natively multi-teacher distilled `Baby-CheMeleon` (`Omni v3-JKPNA512`).

Evaluates across:
  1. OpenADMET ExpansionRx (9 blind ADME endpoints, MA-RAE) across d in {64, 128, 256, 512, 1024}
     with 3 independent Haar rotation seeds averaged per width, plus full OpenADMET-17
     (ExpansionRx + PXR + CYP Inh + CYP TDI).
  2. Strictly Untouched External 11 (7 prospective 2025 ASAP-Polaris-OpenADMET endpoints +
     4 untouched TDC classification tasks) comparing:
       - CheMeleon-2048 (raw)
       - CheMeleon Unrotated PCA-d (d in {64, 128, 512})
       - CheMeleon RoFE-d (d in {64, 128, 512}; 3-seed rotation mean + single-seed paired bootstrap)
       - Omni v3-JKPNA [:64, :128, :512] & Auto-MRL
       - Compact Hybrids: RoFE-128+RD/FP vs. Hyb-128 (Omni[:128]+RD/FP) vs. CheM+RD/FP
  3. Zero-shot bRo5 CycPeptMPDB Caco-2 permeability: CheMeleon-2048 vs. PCA-512 vs. RoFE-512 vs. Omni v3.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import ortho_group
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_chemeleon_parity import compute_metric  # noqa: E402
from eval_readout_frontier import _scaffold_kfold  # noqa: E402
from exp_rev_s2_a1_external_and_mrl_cv import _download_or_load_s2_tasks  # noqa: E402
from exp_step3_ecfp4_hybrid_75tasks import _ecfp4_dense, _paired_bootstrap  # noqa: E402

from baby_chemeleon.benchmarks import load_benchmark_suite
from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
from baby_chemeleon.tabular_eval import (
    _compute_rdkit2d,
    _fit_predict_one_fold,
    resolve_default_weights,
)


def _std_clip(X_tr: np.ndarray, X_te: np.ndarray, clip_val: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(X_tr)
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    Xtr = np.clip(sc.transform(X_tr), -clip_val, clip_val).astype(np.float32)
    Xte = np.clip(sc.transform(X_te), -clip_val, clip_val).astype(np.float32)
    return Xtr, Xte


def _pca_project(X_tr: np.ndarray, X_te: np.ndarray, d: int, rotate_seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Train-fit unwhitened PCA(d), optionally followed by Haar-random orthogonal rotation (RoFE),
    then train-fit StandardScaler + [-10, 10] clip (exact TabPFN preprocessing)."""
    k = min(d, X_tr.shape[0] - 1, X_tr.shape[1])
    pca = PCA(n_components=k, whiten=False, random_state=42)
    Z_tr = pca.fit_transform(X_tr.astype(np.float64))
    Z_te = pca.transform(X_te.astype(np.float64))
    if rotate_seed is not None:
        R = ortho_group.rvs(dim=k, random_state=np.random.default_rng(rotate_seed))
        Z_tr = Z_tr @ R
        Z_te = Z_te @ R
    return _std_clip(Z_tr, Z_te)


def _eval_tabpfn(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    task_type: str,
    weights: dict[str, str | None],
    seed: int = 42,
) -> np.ndarray:
    yp, _, _ = _fit_predict_one_fold(
        "tabpfn35-full",
        task_type,  # type: ignore[arg-type]
        X_tr,
        y_tr.astype(np.float32),
        np.empty((0, X_tr.shape[1]), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
        X_te,
        weights=weights,
        seed=seed,
    )
    return np.asarray(yp, dtype=np.float64)


def _encode_all(
    smiles: list[str],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    mp_c, agg_c = _load_mp_and_agg("data/benchmarks/chemeleon_mp.pt")
    X_chem = _encode_smiles_frozen(mp_c.to(device), agg_c.to(device), smiles, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    del mp_c, agg_c
    mp_o, agg_o = _load_mp_and_agg("runs/distill-omni-v3-jkpna512/export/mp.pt")
    X_omni = _encode_smiles_frozen(mp_o.to(device), agg_o.to(device), smiles, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    del mp_o, agg_o
    torch.cuda.empty_cache()
    return X_chem, X_omni


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()
    out_dir = Path("runs/exp_followup_rofe")
    out_dir.mkdir(parents=True, exist_ok=True)

    rot_seeds = (101, 202, 303)
    results: dict[str, Any] = {"rot_seeds": list(rot_seeds)}

    # =========================================================================
    # PART 1: OpenADMET ExpansionRx (9 blind endpoints) width ladder d=64..1024
    # =========================================================================
    print("=== [F1.1] OpenADMET ExpansionRx: Unrotated PCA vs. RoFE vs. Omni v3 ===", flush=True)
    eps = [e for e in load_benchmark_suite("openadmet-expansionrx", Path("data/benchmarks")) if e.suite == "openadmet-expansionrx"]
    uniq_smis, seen = [], set()
    for ep in eps:
        for s in ep.smiles_train + ep.smiles_test:
            if s not in seen:
                seen.add(s)
                uniq_smis.append(s)
    s2i = {s: i for i, s in enumerate(uniq_smis)}
    X_chem_all, X_omni_all = _encode_all(uniq_smis, device)

    # Also build classical features for hybrid comparison on ExpansionRx
    X_rd_all = _compute_rdkit2d(uniq_smis).astype(np.float32)
    X_fp_all = _ecfp4_dense(uniq_smis).astype(np.float32)

    widths = [64, 128, 256, 512, 1024]
    exp_scores: dict[str, list[float]] = {
        "CheMeleon-2048": [],
        "Omni_v3_64": [],
        "Omni_v3_128": [],
        "Omni_v3_256": [],
        "Omni_v3_512": [],
        "Hyb-128": [],
        "RoFE-128+RD/FP": [],
        "CheM+RD/FP": [],
    }
    for d in widths:
        exp_scores[f"PCA-{d}"] = []
        exp_scores[f"RoFE-{d}"] = []
        exp_scores[f"RoFE-{d}_std"] = []
    exp_per_task: dict[str, dict[str, float]] = {}

    for ep in eps:
        tr_idx = np.array([s2i[s] for s in ep.smiles_train], dtype=np.int64)
        te_idx = np.array([s2i[s] for s in ep.smiles_test], dtype=np.int64)
        y_tr, y_te = np.asarray(ep.y_train, dtype=np.float32), np.asarray(ep.y_test, dtype=np.float32)
        Xc_tr, Xc_te = X_chem_all[tr_idx], X_chem_all[te_idx]
        Xo_tr, Xo_te = X_omni_all[tr_idx], X_omni_all[te_idx]
        t_rec: dict[str, float] = {}

        # CheMeleon-2048
        yp = _eval_tabpfn(*_std_clip(Xc_tr, Xc_te), y_tr=y_tr, task_type="regression", weights=weights)
        sc = float(compute_metric(y_te, yp, "rae"))
        exp_scores["CheMeleon-2048"].append(sc)
        t_rec["CheMeleon-2048"] = round(sc, 4)

        # Omni v3 prefixes
        for d in (64, 128, 256, 512):
            yp = _eval_tabpfn(*_std_clip(Xo_tr[:, :d], Xo_te[:, :d]), y_tr=y_tr, task_type="regression", weights=weights)
            sc = float(compute_metric(y_te, yp, "rae"))
            exp_scores[f"Omni_v3_{d}"].append(sc)
            t_rec[f"Omni_v3_{d}"] = round(sc, 4)

        # Unrotated PCA vs RoFE (3-seed rotation mean)
        for d in widths:
            Xtr_p, Xte_p = _pca_project(Xc_tr, Xc_te, d, rotate_seed=None)
            yp_p = _eval_tabpfn(Xtr_p, Xte_p, y_tr, "regression", weights)
            sc_p = float(compute_metric(y_te, yp_p, "rae"))
            exp_scores[f"PCA-{d}"].append(sc_p)
            t_rec[f"PCA-{d}"] = round(sc_p, 4)

            r_scs = []
            for rs in rot_seeds:
                Xtr_r, Xte_r = _pca_project(Xc_tr, Xc_te, d, rotate_seed=rs)
                yp_r = _eval_tabpfn(Xtr_r, Xte_r, y_tr, "regression", weights)
                r_scs.append(float(compute_metric(y_te, yp_r, "rae")))
            exp_scores[f"RoFE-{d}"].append(float(np.mean(r_scs)))
            exp_scores[f"RoFE-{d}_std"].append(float(np.std(r_scs, ddof=1)))
            t_rec[f"RoFE-{d}"] = round(float(np.mean(r_scs)), 4)

        # Classical hybrid comparison on ExpansionRx: Hyb-128 vs RoFE-128+RD/FP vs CheM+RD/FP
        rd_tr, rd_te = _std_clip(X_rd_all[tr_idx], X_rd_all[te_idx])
        svd = TruncatedSVD(n_components=64, random_state=42)
        fp_tr = svd.fit_transform(X_fp_all[tr_idx])
        fp_te = svd.transform(X_fp_all[te_idx])
        fp_tr, fp_te = _std_clip(fp_tr, fp_te)
        cls_tr, cls_te = np.hstack([rd_tr, fp_tr]), np.hstack([rd_te, fp_te])

        o128_tr, o128_te = _std_clip(Xo_tr[:, :128], Xo_te[:, :128])
        yp = _eval_tabpfn(np.hstack([o128_tr, cls_tr]), np.hstack([o128_te, cls_te]), y_tr, "regression", weights)
        sc = float(compute_metric(y_te, yp, "rae"))
        exp_scores["Hyb-128"].append(sc)
        t_rec["Hyb-128"] = round(sc, 4)

        r128_tr, r128_te = _pca_project(Xc_tr, Xc_te, 128, rotate_seed=rot_seeds[0])
        yp = _eval_tabpfn(np.hstack([r128_tr, cls_tr]), np.hstack([r128_te, cls_te]), y_tr, "regression", weights)
        sc = float(compute_metric(y_te, yp, "rae"))
        exp_scores["RoFE-128+RD/FP"].append(sc)
        t_rec["RoFE-128+RD/FP"] = round(sc, 4)

        c2k_tr, c2k_te = _std_clip(Xc_tr, Xc_te)
        yp = _eval_tabpfn(np.hstack([c2k_tr, cls_tr]), np.hstack([c2k_te, cls_te]), y_tr, "regression", weights)
        sc = float(compute_metric(y_te, yp, "rae"))
        exp_scores["CheM+RD/FP"].append(sc)
        t_rec["CheM+RD/FP"] = round(sc, 4)

        exp_per_task[ep.name] = t_rec
        print(
            f"  {ep.name:28s} | CheM={t_rec['CheMeleon-2048']:.4f} | PCA512={t_rec['PCA-512']:.4f} "
            f"| RoFE512={t_rec['RoFE-512']:.4f} | Omni512={t_rec['Omni_v3_512']:.4f}",
            flush=True,
        )

    exp_summary = {k: round(float(np.mean(v)), 4) for k, v in exp_scores.items()}
    print("\n  [ExpansionRx MA-RAE Summary]:", json.dumps(exp_summary, indent=2), flush=True)
    results["expansionrx"] = {"summary_ma_rae": exp_summary, "per_task": exp_per_task}

    # =========================================================================
    # PART 2: Strictly Untouched External 11 (S2) — PCA vs RoFE vs Omni v3
    # =========================================================================
    print("\n=== [F1.2] Untouched External 11 (S2): PCA vs. RoFE vs. Omni v3 ===", flush=True)
    ext_tasks = _download_or_load_s2_tasks(Path("data/benchmarks/external_untouched_s2"))
    ext_uniq, seen_e = [], set()
    for t in ext_tasks:
        for s in t.smiles_train + t.smiles_test:
            if s not in seen_e:
                seen_e.add(s)
                ext_uniq.append(s)
    es2i = {s: i for i, s in enumerate(ext_uniq)}
    Xe_chem, Xe_omni = _encode_all(ext_uniq, device)
    Xe_rd = _compute_rdkit2d(ext_uniq).astype(np.float32)
    Xe_fp = _ecfp4_dense(ext_uniq).astype(np.float32)

    s2_preds: dict[str, dict[str, np.ndarray]] = {}
    s2_rows: list[dict[str, Any]] = []
    for t in ext_tasks:
        tr_idx = np.array([es2i[s] for s in t.smiles_train], dtype=np.int64)
        te_idx = np.array([es2i[s] for s in t.smiles_test], dtype=np.int64)
        Xc_tr, Xc_te = Xe_chem[tr_idx], Xe_chem[te_idx]
        Xo_tr, Xo_te = Xe_omni[tr_idx], Xe_omni[te_idx]
        preds: dict[str, np.ndarray] = {}

        preds["CheMeleon-2048"] = _eval_tabpfn(*_std_clip(Xc_tr, Xc_te), y_tr=t.y_train, task_type=t.task_type, weights=weights)
        for d in (64, 128, 512):
            preds[f"Omni_{d}"] = _eval_tabpfn(*_std_clip(Xo_tr[:, :d], Xo_te[:, :d]), y_tr=t.y_train, task_type=t.task_type, weights=weights)
            preds[f"PCA-{d}"] = _eval_tabpfn(*_pca_project(Xc_tr, Xc_te, d, None), y_tr=t.y_train, task_type=t.task_type, weights=weights)
            # Average predictions across 3 Haar rotation seeds AND track seed-0 for fair 1-pass RoFE
            r_yps = [
                _eval_tabpfn(*_pca_project(Xc_tr, Xc_te, d, rs), y_tr=t.y_train, task_type=t.task_type, weights=weights)
                for rs in rot_seeds
            ]
            preds[f"RoFE-{d}_s1"] = r_yps[0]
            preds[f"RoFE-{d}_ens3"] = np.mean(r_yps, axis=0)

        # Classical hybrids
        rd_tr, rd_te = _std_clip(Xe_rd[tr_idx], Xe_rd[te_idx])
        svd = TruncatedSVD(n_components=64, random_state=42)
        fp_tr, fp_te = _std_clip(svd.fit_transform(Xe_fp[tr_idx]), svd.transform(Xe_fp[te_idx]))
        cls_tr, cls_te = np.hstack([rd_tr, fp_tr]), np.hstack([rd_te, fp_te])
        o128_tr, o128_te = _std_clip(Xo_tr[:, :128], Xo_te[:, :128])
        r128_tr, r128_te = _pca_project(Xc_tr, Xc_te, 128, rot_seeds[0])
        preds["Hyb-128"] = _eval_tabpfn(np.hstack([o128_tr, cls_tr]), np.hstack([o128_te, cls_te]), t.y_train, t.task_type, weights)
        preds["RoFE-128+RD/FP"] = _eval_tabpfn(np.hstack([r128_tr, cls_tr]), np.hstack([r128_te, cls_te]), t.y_train, t.task_type, weights)

        sc_map = {k: round(float(compute_metric(t.y_test, v, t.metric)), 4) for k, v in preds.items()}
        s2_preds[t.name] = preds
        s2_rows.append({"name": t.name, "metric": t.metric, "higher_is_better": t.higher_is_better, "scores": sc_map})
        print(
            f"  {t.name:24s} | CheM={sc_map['CheMeleon-2048']:.4f} | PCA512={sc_map['PCA-512']:.4f} "
            f"| RoFE512(1)={sc_map['RoFE-512_s1']:.4f} | Omni512={sc_map['Omni_512']:.4f}",
            flush=True,
        )

    # Head-to-head paired bootstrap W/D/L across External 11
    pairs = [
        ("RoFE-512_s1", "PCA-512"),
        ("RoFE-512_s1", "CheMeleon-2048"),
        ("RoFE-128_s1", "CheMeleon-2048"),
        ("Omni_512", "RoFE-512_s1"),
        ("Omni_512", "RoFE-512_ens3"),
        ("Omni_128", "RoFE-128_s1"),
        ("Hyb-128", "RoFE-128+RD/FP"),
    ]
    s2_wdl: dict[str, Any] = {}
    for a, b in pairs:
        W = D = L = 0
        pcts = []
        for t in ext_tasks:
            pa, pb = s2_preds[t.name][a], s2_preds[t.name][b]
            sa = float(compute_metric(t.y_test, pa, t.metric))
            sb = float(compute_metric(t.y_test, pb, t.metric))
            pct = 100.0 * ((sa - sb) / max(abs(sb), 1e-12) if t.higher_is_better else (sb - sa) / max(abs(sb), 1e-12))
            pcts.append(pct)
            sig, _ = _paired_bootstrap(t.y_test, pa, pb, t.metric, t.higher_is_better)
            if sig == "W":
                W += 1
            elif sig == "L":
                L += 1
            else:
                D += 1
        s2_wdl[f"{a} vs {b}"] = {
            "W": W,
            "D": D,
            "L": L,
            "median_pct": round(float(np.median(pcts)), 2),
            "mean_pct": round(float(np.mean(pcts)), 2),
        }
        print(f"  [Ext-11] {a:16s} vs {b:16s} => {W}W/{D}D/{L}L (med {np.median(pcts):+.2f}%, mean {np.mean(pcts):+.2f}%)", flush=True)
    results["external_11"] = {"wdl": s2_wdl, "rows": s2_rows}

    # =========================================================================
    # PART 3: Zero-shot bRo5 CycPeptMPDB Caco-2 (5-fold Murcko scaffold CV)
    # =========================================================================
    print("\n=== [F1.3] Zero-shot bRo5 CycPeptMPDB Caco-2: RoFE vs. Omni v3 ===", flush=True)
    cdf = pd.read_csv("data/benchmarks/non_admet/cycpeptmpdb.csv", low_memory=False)
    sub_c = cdf[cdf["Caco2"].notna() & (cdf["Caco2"] > -9.9)].copy()
    smis_caco = [str(s).strip() for s in sub_c["SMILES"].tolist()]
    y_caco = sub_c["Caco2"].to_numpy(dtype=np.float32)
    fids_caco = _scaffold_kfold(smis_caco, n_splits=5)
    Xc_cyc, Xo_cyc = _encode_all(smis_caco, device)
    cyc_res: dict[str, float] = {}
    for lbl, fn in [
        ("CheMeleon-2048", lambda tr, te: _std_clip(Xc_cyc[tr], Xc_cyc[te])),
        ("PCA-512", lambda tr, te: _pca_project(Xc_cyc[tr], Xc_cyc[te], 512, None)),
        ("RoFE-512", lambda tr, te: _pca_project(Xc_cyc[tr], Xc_cyc[te], 512, rot_seeds[0])),
        ("RoFE-128", lambda tr, te: _pca_project(Xc_cyc[tr], Xc_cyc[te], 128, rot_seeds[0])),
        ("Omni_v3_512", lambda tr, te: _std_clip(Xo_cyc[tr], Xo_cyc[te])),
    ]:
        oof = np.zeros(len(y_caco), dtype=np.float64)
        for fid in range(5):
            tr = np.flatnonzero(fids_caco != fid)
            va = np.flatnonzero(fids_caco == fid)
            Xtr, Xva = fn(tr, va)
            oof[va] = _eval_tabpfn(Xtr, Xva, y_caco[tr], "regression", weights)
        r2 = float(r2_score(y_caco, oof))
        cyc_res[lbl] = round(r2, 4)
        print(f"  CycPeptMPDB Caco-2 {lbl:16s}: R2 = {r2:.4f}", flush=True)
    results["cycpeptmpdb_caco2_r2"] = cyc_res
    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)

    out_p = out_dir / "results.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_p} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
