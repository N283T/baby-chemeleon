#!/usr/bin/env python3
"""Part 2 of S1 (Axis 3, 4, 5): Non-Chemical Tabular, Binary Classification, and N x rho Heatmaps.

Merges with completed Axis 1 & Axis 2 outputs from `task-1287.log` (parsed & saved cleanly)
and saves incrementally after each section so zero compute is ever lost.
"""

from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    make_friedman1,
)
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_chemeleon_parity import load_all_tasks  # noqa: E402
from exp_rev_s1_collinearity_generalization import (  # noqa: E402
    _encode_ckpt,
    _eval_one,
    _make_redundant,
    _score,
)
from baby_chemeleon.benchmarks import load_benchmark_suite
from baby_chemeleon.tabular_eval import _fit_predict_one_fold, resolve_default_weights


def _parse_axis12_from_log(log_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    txt = log_path.read_text(errors="replace")
    axis1: dict[str, Any] = {}
    axis2: dict[str, Any] = {"ExpansionRx_Omni64": {}, "CaliforniaHousing_d8to64": {}}
    pat1 = re.compile(
        r"\[Axis1\]\s+(\S+)\s+\|\s+(\S+)\s+\|\s+base=([0-9.\-]+)\s+\|\s+d\(0\.0\)=([0-9.\-+]+)\s+\|\s+d\(0\.8\)=([0-9.\-+]+)\s+\|\s+d\(0\.999\)=([0-9.\-+]+)"
    )
    pat2 = re.compile(
        r"\[Axis2\s+(\S+)\s*\]\s+(\S+)\s+\|\s+(\S+)\s+\|\s+base=([0-9.\-]+)\s+\|\s+d\(0\.0\)=([0-9.\-+]+)\s+\|\s+d\(0\.8\)=([0-9.\-+]+)\s+\|\s+d\(0\.999\)=([0-9.\-+]+)"
    )
    for line in txt.splitlines():
        m1 = pat1.search(line)
        if m1:
            enc, pred, b, d0, d8, d99 = m1.groups()
            bf, d0f, d8f, d99f = float(b), float(d0), float(d8), float(d99)
            axis1.setdefault(enc, {})[pred] = {
                "baseline": round(bf, 4),
                "rho_0.0": round(bf + d0f, 4),
                "rho_0.8": round(bf + d8f, 4),
                "rho_0.999": round(bf + d99f, 4),
                "d_0.0": round(d0f, 4),
                "d_0.8": round(d8f, 4),
                "d_0.999": round(d99f, 4),
            }
        m2 = pat2.search(line)
        if m2:
            ds_tag, mode, pred, b, d0, d8, d99 = m2.groups()
            bf, d0f, d8f, d99f = float(b), float(d0), float(d8), float(d99)
            ds_key = "ExpansionRx_Omni64" if ds_tag == "ExpRx" else "CaliforniaHousing_d8to64"
            axis2[ds_key].setdefault(mode, {})[pred] = {
                "baseline": round(bf, 4),
                "rho_0.0": round(bf + d0f, 4),
                "rho_0.8": round(bf + d8f, 4),
                "rho_0.999": round(bf + d99f, 4),
                "d_0.0": round(d0f, 4),
                "d_0.8": round(d8f, 4),
                "d_0.999": round(d99f, 4),
            }
    return axis1, axis2


def main() -> None:
    t0_all = time.perf_counter()
    out_dir = Path("runs/exp_rev_s1_collinearity_gen")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()
    bench_dir = Path("data/benchmarks")

    rhos_core = [0.0, 0.5, 0.8, 0.95, 0.999]
    predictors = ["tabpfn35-full", "tabicl2", "lgbm", "linear"]

    log_p = Path("/home/nagaet/.gemini/antigravity/brain/adbff35c-cbf6-4c79-baa4-a3f03eeb6990/.system_generated/tasks/task-1287.log")
    axis1, axis2 = _parse_axis12_from_log(log_p)
    print(f"Parsed Axis 1 ({len(axis1)} encoders) and Axis 2 ({list(axis2.keys())}) from completed log.", flush=True)

    results: dict[str, Any] = {
        "axis1_molecular_encoders": axis1,
        "axis2_linear_combinations": axis2,
    }
    res_path.write_text(json.dumps(results, indent=2))

    # ==================================================================
    # AXIS 3 & 4: Non-Chemical Tabular (Regression + Classification) & Molecular Binary Classification
    # ==================================================================
    print("\n=== AXIS 3 & 4: Non-Chemical Tabular & Binary Classification ===", flush=True)
    cal = fetch_california_housing()
    nonchem_tasks: list[tuple[str, str, str, int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = []

    # 1. California Housing (d=8 -> 64, 3 splits N_tr=500, N_te=1000)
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

    # 3b. OpenML cpu_act (d=21 -> 84, 3 splits N_tr=500, N_te=1000)
    cpu = fetch_openml(name="cpu_act", version=1, as_frame=True, parser="auto")
    X_cp = cpu.data.to_numpy(dtype=np.float32)
    y_cp = cpu.target.to_numpy(dtype=np.float32)
    cp_splits = []
    for sp in range(3):
        p = np.random.default_rng(400 + sp).permutation(len(X_cp))
        cp_splits.append((X_cp[p[:500]], y_cp[p[:500]], X_cp[p[2000:3000]], y_cp[p[2000:3000]]))
    nonchem_tasks.append(("NonChem_CPUAct_reg", "regression", "rae", 3, cp_splits))

    # 4. Breast Cancer Wisconsin (d=30 -> 120, 5-fold Stratified CV)
    bc = load_breast_cancer()
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    bc_splits = [
        (bc.data[tr].astype(np.float32), bc.target[tr].astype(np.float32), bc.data[te].astype(np.float32), bc.target[te].astype(np.float32))
        for tr, te in skf5.split(bc.data, bc.target)
    ]
    nonchem_tasks.append(("NonChem_BreastCancer_cls", "classification", "logloss", 3, bc_splits))

    # 5. Digits Even-vs-Odd (PCA-32 -> 128, 3 splits N_tr=500, N_te=500)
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
    iono = fetch_openml(name="ionosphere", version=1, as_frame=True, parser="auto")
    X_io = iono.data.to_numpy(dtype=np.float32)
    X_io = X_io[:, X_io.std(axis=0) > 1e-6]
    y_io = (iono.target.astype(str) == "g").to_numpy(dtype=np.float32)
    io_splits = [(X_io[tr], y_io[tr], X_io[te], y_io[te]) for tr, te in skf5.split(X_io, y_io)]
    nonchem_tasks.append(("NonChem_Ionosphere_cls", "classification", "logloss", 3, io_splits))

    # 7. Molecular Binary Classification (OpenADMET CYP TDI + TDC BBB, DILI, AMES)
    mol_cls_pairs: list[tuple[list[str], np.ndarray, list[str], np.ndarray]] = []
    for e in load_benchmark_suite("openadmet-cyp", bench_dir):
        if e.suite == "openadmet-cyp-tdi":
            mol_cls_pairs.append((e.smiles_train, e.y_train.astype(np.float32), e.smiles_test, e.y_test.astype(np.float32)))
    for t in load_all_tasks(bench_dir, ["polaris28"]):
        if any(k in t.name.lower() for k in ("bbb-martins", "dili", "ames")):
            mol_cls_pairs.append((t.train_smiles, t.y_train.astype(np.float32), t.test_smiles, t.y_test.astype(np.float32)))
    mc_uniq, seen_mc = [], set()
    for tr_s, _, te_s, _ in mol_cls_pairs:
        for s in tr_s + te_s:
            if s not in seen_mc:
                seen_mc.add(s)
                mc_uniq.append(s)
    mc_s2i = {s: i for i, s in enumerate(mc_uniq)}
    Z_mc_omni = _encode_ckpt("runs/distill-omni-v3-jkpna512/export/mp.pt", mc_uniq, device)[:, :64]
    mol_cls_splits = [
        (Z_mc_omni[[mc_s2i[s] for s in tr_s]], ytr, Z_mc_omni[[mc_s2i[s] for s in te_s]], yte)
        for tr_s, ytr, te_s, yte in mol_cls_pairs
    ]
    nonchem_tasks.append(("Mol_5BinCls_Omni64", "classification", "logloss", 3, mol_cls_splits))

    axis34: dict[str, Any] = {}
    for tname, ttype, metric, n_cop, splits in nonchem_tasks:
        axis34[tname] = {
            "task_type": ttype,
            "metric": metric,
            "n_splits": len(splits),
            "d_base": int(splits[0][0].shape[1]),
            "d_exp": int(splits[0][0].shape[1] * (1 + n_cop)),
            "predictors": {},
        }
        for pred in predictors:
            axis34[tname]["predictors"][pred] = {}
            for kind, rho in [("baseline", None)] + [(f"rho_{r}", r) for r in rhos_core]:
                mode = "baseline" if rho is None else "copy"
                vals_primary, vals_auroc = [], []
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
        res_path.write_text(json.dumps(results, indent=2))

    # ==================================================================
    # AXIS 5: 2D Heatmap (Sample Size N x Correlation Strength rho)
    # ==================================================================
    print("\n=== AXIS 5: Sample Size N x Correlation rho Heatmaps ===", flush=True)
    rhos_grid = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.999]
    n_grid_mol = [100, 250, 500, 1000, 2500]
    n_grid_nonchem = [100, 250, 500, 1000, 2000]

    # 5a. Molecular: ExpansionRx LogD (largest endpoint: N_tr=5039, N_te=2282)
    exp_eps = [e for e in load_benchmark_suite("openadmet-expansionrx", bench_dir) if e.suite == "openadmet-expansionrx"]
    ep_logd = [e for e in exp_eps if "logd" in e.name.lower()][0]
    ld_smis = list(dict.fromkeys(ep_logd.smiles_train + ep_logd.smiles_test))
    ld_s2i = {s: i for i, s in enumerate(ld_smis)}
    Z_ld = _encode_ckpt("runs/distill-omni-v3-jkpna512/export/mp.pt", ld_smis, device)[:, :64]
    X_ld_tr_all = Z_ld[[ld_s2i[s] for s in ep_logd.smiles_train]]
    y_ld_tr_all = ep_logd.y_train.astype(np.float32)
    X_ld_te = Z_ld[[ld_s2i[s] for s in ep_logd.smiles_test]]
    y_ld_te = ep_logd.y_test.astype(np.float32)

    # 5b. Non-chemical: California Housing (d=8 -> 64)
    p_ch = np.random.default_rng(777).permutation(len(cal.data))
    X_ch_tr_all, y_ch_tr_all = cal.data[p_ch[:2500]].astype(np.float32), cal.target[p_ch[:2500]].astype(np.float32)
    X_ch_te, y_ch_te = cal.data[p_ch[3000:4000]].astype(np.float32), cal.target[p_ch[3000:4000]].astype(np.float32)

    # 5c. Non-chemical: Friedman #1 (d=16 -> 64)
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
        res_path.write_text(json.dumps(results, indent=2))

    results["part2_elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    res_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved COMPLETE S1 results to {res_path} (part 2: {results['part2_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
