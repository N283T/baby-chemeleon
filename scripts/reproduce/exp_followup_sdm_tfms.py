#!/usr/bin/env python3
"""Follow-up Experiment F2: Cross-TFM Collinearity Sensitivity & Baby-CheMeleon Generalization
across NVIDIA `structured-data-models` (KumoTabular-Large, Causilo 1.5, and TabFM).

Tests two fundamental questions beyond TabPFN-3.5 and TabICLv2:
  F2.1 Cross-TFM Collinearity Sensitivity (constant I(X;Y), rho in {0.0, 0.5, 0.8, 0.95, 0.999}):
       - Molecular ExpansionRx (all 9 blind endpoints, d=64->256 from Omni v3[:64]):
           * 1-to-1 noisy copies
           * Dense random linear combinations (lincomb_dense)
       - Non-chemical California Housing (d=8->64, N_tr=500, 3 seeds): copy + lincomb_dense
       - Non-chemical Friedman #1 (d=16->64, N_tr=500, 3 seeds): copy
       - Molecular 5-Task Binary Classification (CYP TDI x2 + BBB + DILI + AMES): LogLoss & AUROC
  F2.2 Cross-TFM Generalization of Locked Baby-CheMeleon Representations:
       - Strictly Untouched External 11 (7 prospective 2025 ASAP-Polaris-OpenADMET endpoints +
         4 untouched TDC classification tasks): CheMeleon-2048 vs. Omni[:64/:128/:512] and
         Hyb-128 vs. CheM+RD/FP vs. RDKit2D+ECFP4-SVD64 (paired bootstrap W/D/L, alpha=0.05)
       - Blind OpenADMET ExpansionRx-9 (MA-RAE): CheMeleon-2048, Omni[:64/:128/:512],
         Hyb-128, CheM+RD/FP, RDKit2D+ECFP4-SVD64.

Models evaluated via NVIDIA `structured-data-models`:
  - `KumoTabular-Large` (Qu et al., arXiv:2611.23001; float16, num_estimators=8)
  - `Causilo1_5`        (Jeong et al., arXiv:2612.08668; float16, num_estimators=8)
  - `TabFM`             (Kong et al., arXiv:2609.37959; bfloat16, num_estimators=8)
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_california_housing, make_friedman1
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

# Add NVIDIA structured-data-models from ghq
SDM_ROOT = Path("/home/nagaet/ghq/github.com/NVIDIA/structured-data-models")
if str(SDM_ROOT) not in sys.path:
    sys.path.insert(0, str(SDM_ROOT))
import sdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_chemeleon_parity import compute_metric  # noqa: E402
from exp_rev_s1_collinearity_generalization import _make_redundant  # noqa: E402
from exp_rev_s2_a1_external_and_mrl_cv import _download_or_load_s2_tasks  # noqa: E402
from exp_step3_ecfp4_hybrid_75tasks import _ecfp4_dense, _paired_bootstrap  # noqa: E402

from baby_chemeleon.benchmarks import load_benchmark_suite
from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
from baby_chemeleon.tabular_eval import _compute_rdkit2d


def _std_clip(X_tr: np.ndarray, X_te: np.ndarray, clip_val: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(X_tr)
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    Xtr = np.clip(sc.transform(X_tr), -clip_val, clip_val).astype(np.float32)
    Xte = np.clip(sc.transform(X_te), -clip_val, clip_val).astype(np.float32)
    return Xtr, Xte


def _encode_pair(smiles: list[str], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    mp_c, agg_c = _load_mp_and_agg("data/benchmarks/chemeleon_mp.pt")
    X_chem = _encode_smiles_frozen(mp_c.to(device), agg_c.to(device), smiles, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    del mp_c, agg_c
    mp_o, agg_o = _load_mp_and_agg("runs/distill-omni-v3-jkpna512/export/mp.pt")
    X_omni = _encode_smiles_frozen(mp_o.to(device), agg_o.to(device), smiles, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    del mp_o, agg_o
    torch.cuda.empty_cache()
    return X_chem, X_omni


class SDMPredictor:
    """Thin, leak-free wrapper around sdm.models.{KumoTabular, Causilo1_5, TabFM}."""

    def __init__(self, model_key: str, device: torch.device, num_estimators: int = 8) -> None:
        self.model_key = model_key
        self.device = device
        self.num_estimators = num_estimators
        self.autocast_dtype = torch.bfloat16 if model_key == "tabfm" else torch.float16
        self._models: dict[str, Any] = {}

    def _get(self, task_type: str) -> Any:
        if task_type not in self._models:
            # Free opposite task model first to keep VRAM comfortable on 16GB RTX 5080
            for k in list(self._models.keys()):
                del self._models[k]
            gc.collect()
            torch.cuda.empty_cache()
            if self.model_key == "kumo-large":
                self._models[task_type] = sdm.models.KumoTabular(task=task_type, size="large", device=self.device)
            elif self.model_key == "causilo1_5":
                self._models[task_type] = sdm.models.Causilo1_5(task=task_type, accept_license=True, device=self.device)
            elif self.model_key == "tabfm":
                self._models[task_type] = sdm.models.TabFM(task=task_type, accept_license=True, device=self.device)
            else:
                raise ValueError(self.model_key)
        return self._models[task_type]

    def fit_predict(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        task_type: str,
        seed: int = 42,
    ) -> np.ndarray:
        model = self._get(task_type)
        x_tr_t = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)).to(self.device)
        x_te_t = torch.from_numpy(np.ascontiguousarray(X_te, dtype=np.float32)).to(self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)

        if task_type == "regression":
            y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32)).unsqueeze(1).to(self.device)
        else:
            y_tr_t = sdm.TableTensor.from_pandas(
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
        torch.cuda.empty_cache()
        return yp

    def close(self) -> None:
        self._models.clear()
        gc.collect()
        torch.cuda.empty_cache()


def _rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    denom = float(np.mean(np.abs(y_true - np.mean(y_true))))
    return mae / max(denom, 1e-12)


def main() -> None:
    t0_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("runs/exp_followup_sdm_tfms")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "results.json"

    results: dict[str, Any] = json.loads(out_p.read_text()) if out_p.exists() else {}

    # -------------------------------------------------------------------------
    # Prepare shared datasets ONCE (ExpansionRx-9, External-11, Mol 5-Cls, CalHousing, Friedman1)
    # -------------------------------------------------------------------------
    print("Preparing shared embeddings and datasets...", flush=True)
    bench_dir = Path("data/benchmarks")

    # 1. ExpansionRx-9
    eps_exp = [e for e in load_benchmark_suite("openadmet-expansionrx", bench_dir) if e.suite == "openadmet-expansionrx"]
    exp_smis, seen = [], set()
    for ep in eps_exp:
        for s in ep.smiles_train + ep.smiles_test:
            if s not in seen:
                seen.add(s)
                exp_smis.append(s)
    exp_s2i = {s: i for i, s in enumerate(exp_smis)}
    X_exp_chem, X_exp_omni = _encode_pair(exp_smis, device)
    X_exp_rd = _compute_rdkit2d(exp_smis).astype(np.float32)
    X_exp_fp = _ecfp4_dense(exp_smis).astype(np.float32)

    # 2. Strictly Untouched External 11 (S2)
    ext_tasks = _download_or_load_s2_tasks(Path("data/benchmarks/external_untouched_s2"))
    ext_smis, seen_e = [], set()
    for t in ext_tasks:
        for s in t.smiles_train + t.smiles_test:
            if s not in seen_e:
                seen_e.add(s)
                ext_smis.append(s)
    ext_s2i = {s: i for i, s in enumerate(ext_smis)}
    X_ext_chem, X_ext_omni = _encode_pair(ext_smis, device)
    X_ext_rd = _compute_rdkit2d(ext_smis).astype(np.float32)
    X_ext_fp = _ecfp4_dense(ext_smis).astype(np.float32)

    # 3. Molecular 5-Task Binary Classification (CYP TDI x2 + TDC BBB, DILI, AMES)
    cls_tasks: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    eps_tdi = [e for e in load_benchmark_suite("openadmet-cyp", bench_dir) if e.suite == "openadmet-cyp-tdi"]
    tdi_smis = list(dict.fromkeys([s for ep in eps_tdi for s in ep.smiles_train + ep.smiles_test]))
    tdi_s2i = {s: i for i, s in enumerate(tdi_smis)}
    _, X_tdi_omni = _encode_pair(tdi_smis, device)
    for ep in eps_tdi:
        tr = np.array([tdi_s2i[s] for s in ep.smiles_train], dtype=np.int64)
        te = np.array([tdi_s2i[s] for s in ep.smiles_test], dtype=np.int64)
        cls_tasks.append((ep.name, X_tdi_omni[tr, :64], np.asarray(ep.y_train), X_tdi_omni[te, :64], np.asarray(ep.y_test)))

    # Add 3 untouched TDC binary classification tasks from External-11 (HIA_Hou, Skin_Reaction, ClinTox)
    # for fast, zero-leak molecular classification collinearity audit (total 5 mol cls tasks!)
    for t in ext_tasks:
        if t.name in ("TDC_HIA_Hou", "TDC_Skin_Reaction", "TDC_ClinTox"):
            tr = np.array([ext_s2i[s] for s in t.smiles_train], dtype=np.int64)
            te = np.array([ext_s2i[s] for s in t.smiles_test], dtype=np.int64)
            cls_tasks.append((t.name, X_ext_omni[tr, :64], t.y_train, X_ext_omni[te, :64], t.y_test))

    # 4. Non-chemical regression benchmarks (California Housing d=8->64, Friedman #1 d=16->64; N_tr=500, 3 seeds)
    cal = fetch_california_housing()
    X_cal_all, y_cal_all = cal.data.astype(np.float32), cal.target.astype(np.float32)

    rhos = [0.0, 0.5, 0.8, 0.95, 0.999]
    model_keys = ["kumo-large", "causilo1_5", "tabfm"]

    for mk in model_keys:
        if mk in results and results[mk].get("completed"):
            print(f"Skipping already completed model: {mk}", flush=True)
            continue
        t_m0 = time.perf_counter()
        print(f"\n==============================================================", flush=True)
        print(f"  RUNNING MODEL: {mk}", flush=True)
        print(f"==============================================================", flush=True)
        pred = SDMPredictor(mk, device=device, num_estimators=8)
        mres: dict[str, Any] = {"model": mk, "num_estimators": 8}

        try:
            # --- F2.1a: ExpansionRx-9 Collinearity Sweep (copy + lincomb_dense, d=64->256) ---
            print(f"[{mk}] F2.1a: ExpansionRx-9 Collinearity (d=64->256, copy & lincomb_dense)...", flush=True)
            exp_col: dict[str, Any] = {}
            # Baseline once
            base_raes = []
            for ep in eps_exp:
                tr = np.array([exp_s2i[s] for s in ep.smiles_train], dtype=np.int64)
                te = np.array([exp_s2i[s] for s in ep.smiles_test], dtype=np.int64)
                Xtr, Xte = _std_clip(X_exp_omni[tr, :64], X_exp_omni[te, :64])
                yp = pred.fit_predict(Xtr, np.asarray(ep.y_train), Xte, "regression", seed=42)
                base_raes.append(_rae(np.asarray(ep.y_test), yp))
            base_mean = float(np.mean(base_raes))
            exp_col["baseline"] = round(base_mean, 4)

            for mode in ("copy", "lincomb_dense"):
                mode_d: dict[str, float] = {}
                for r in rhos:
                    raes = []
                    for ei, ep in enumerate(eps_exp):
                        tr = np.array([exp_s2i[s] for s in ep.smiles_train], dtype=np.int64)
                        te = np.array([exp_s2i[s] for s in ep.smiles_test], dtype=np.int64)
                        Xtr, Xte = _make_redundant(X_exp_omni[tr, :64], X_exp_omni[te, :64], r, n_copies=3, mode=mode, seed=100 + ei)
                        yp = pred.fit_predict(Xtr, np.asarray(ep.y_train), Xte, "regression", seed=42)
                        raes.append(_rae(np.asarray(ep.y_test), yp))
                    val = float(np.mean(raes))
                    mode_d[f"rho_{r}"] = round(val, 4)
                    mode_d[f"d_{r}"] = round(val - base_mean, 4)
                exp_col[mode] = mode_d
                print(
                    f"  ExpRx ({mode:13s}): base={base_mean:.4f} | d(0.0)={mode_d['d_0.0']:+.4f} "
                    f"| d(0.5)={mode_d['d_0.5']:+.4f} | d(0.8)={mode_d['d_0.8']:+.4f} "
                    f"| d(0.95)={mode_d['d_0.95']:+.4f} | d(0.999)={mode_d['d_0.999']:+.4f}",
                    flush=True,
                )
            mres["collinearity_expansionrx"] = exp_col

            # --- F2.1b: Non-chemical California Housing (d=8->64, copy + lincomb_dense) & Friedman #1 (d=16->64, copy) ---
            print(f"[{mk}] F2.1b: Non-chemical CalHousing & Friedman #1 Collinearity...", flush=True)
            nc_col: dict[str, Any] = {}
            for ds_name, n_copies, modes in [
                ("CalHousing_d8to64", 7, ("copy", "lincomb_dense")),
                ("Friedman1_d16to64", 3, ("copy",)),
            ]:
                ds_res: dict[str, Any] = {}
                base_seeds = []
                splits = []
                for sd in (0, 1, 2):
                    rng = np.random.default_rng(sd + 1000)
                    if ds_name.startswith("Cal"):
                        perm = rng.permutation(len(X_cal_all))
                        Xtr0, ytr0 = X_cal_all[perm[:500]], y_cal_all[perm[:500]]
                        Xte0, yte0 = X_cal_all[perm[500:1500]], y_cal_all[perm[500:1500]]
                    else:
                        Xf, yf = make_friedman1(n_samples=1500, n_features=16, noise=1.0, random_state=sd + 1000)
                        Xtr0, ytr0 = Xf[:500].astype(np.float32), yf[:500].astype(np.float32)
                        Xte0, yte0 = Xf[500:].astype(np.float32), yf[500:].astype(np.float32)
                    splits.append((Xtr0, ytr0, Xte0, yte0))
                    Xtr_b, Xte_b = _std_clip(Xtr0, Xte0)
                    yp = pred.fit_predict(Xtr_b, ytr0, Xte_b, "regression", seed=42 + sd)
                    base_seeds.append(_rae(yte0, yp))
                b_m = float(np.mean(base_seeds))
                ds_res["baseline"] = round(b_m, 4)

                for mode in modes:
                    md: dict[str, float] = {}
                    for r in rhos:
                        scs = []
                        for sd, (Xtr0, ytr0, Xte0, yte0) in enumerate(splits):
                            Xtr_r, Xte_r = _make_redundant(Xtr0, Xte0, r, n_copies=n_copies, mode=mode, seed=500 + sd)
                            yp = pred.fit_predict(Xtr_r, ytr0, Xte_r, "regression", seed=42 + sd)
                            scs.append(_rae(yte0, yp))
                        v = float(np.mean(scs))
                        md[f"rho_{r}"] = round(v, 4)
                        md[f"d_{r}"] = round(v - b_m, 4)
                    ds_res[mode] = md
                    print(
                        f"  {ds_name:18s} ({mode:13s}): base={b_m:.4f} | d(0.0)={md['d_0.0']:+.4f} "
                        f"| d(0.8)={md['d_0.8']:+.4f} | d(0.999)={md['d_0.999']:+.4f}",
                        flush=True,
                    )
                nc_col[ds_name] = ds_res
            mres["collinearity_nonchem"] = nc_col

            # --- F2.1c: Molecular 5-Task Binary Classification Collinearity (d=64->256) ---
            print(f"[{mk}] F2.1c: Molecular 5-Task Classification Collinearity...", flush=True)
            cls_ll_base, cls_auc_base = [], []
            for cname, Xtr0, ytr0, Xte0, yte0 in cls_tasks:
                Xtr_b, Xte_b = _std_clip(Xtr0, Xte0)
                yp = np.clip(pred.fit_predict(Xtr_b, ytr0, Xte_b, "classification", seed=42), 1e-6, 1.0 - 1e-6)
                cls_ll_base.append(float(log_loss(yte0, yp)))
                cls_auc_base.append(float(roc_auc_score(yte0, yp)))
            ll_b, auc_b = float(np.mean(cls_ll_base)), float(np.mean(cls_auc_base))
            cls_col: dict[str, Any] = {"baseline_logloss": round(ll_b, 4), "baseline_auroc": round(auc_b, 4)}
            for r in (0.0, 0.8, 0.999):
                lls, aucs = [], []
                for ci, (cname, Xtr0, ytr0, Xte0, yte0) in enumerate(cls_tasks):
                    Xtr_r, Xte_r = _make_redundant(Xtr0, Xte0, r, n_copies=3, mode="copy", seed=300 + ci)
                    yp = np.clip(pred.fit_predict(Xtr_r, ytr0, Xte_r, "classification", seed=42), 1e-6, 1.0 - 1e-6)
                    lls.append(float(log_loss(yte0, yp)))
                    aucs.append(float(roc_auc_score(yte0, yp)))
                cls_col[f"d_logloss_{r}"] = round(float(np.mean(lls)) - ll_b, 4)
                cls_col[f"d_auroc_{r}"] = round(float(np.mean(aucs)) - auc_b, 4)
            print(
                f"  Mol 5-Cls: base LL={ll_b:.4f} AUC={auc_b:.4f} | dLL(0.0)={cls_col['d_logloss_0.0']:+.4f} "
                f"dLL(0.8)={cls_col['d_logloss_0.8']:+.4f} | dAUC(0.8)={cls_col['d_auroc_0.8']:+.4f}",
                flush=True,
            )
            mres["collinearity_mol_cls"] = cls_col

            # --- F2.2a: ExpansionRx-9 Full Representation Comparison ---
            # Skip >2000d on N>2500 rows for causilo1_5/tabfm to avoid 16GB VRAM unified-memory thrashing
            if mk == "kumo-large":
                print(f"[{mk}] F2.2a: Blind ExpansionRx-9 Representation Comparison...", flush=True)
                exp_bench: dict[str, list[float]] = {
                    "CheMeleon-2048": [],
                    "Omni_64": [],
                    "Omni_128": [],
                    "Omni_512": [],
                    "RDKit+ECFP4": [],
                    "Hyb-128": [],
                    "CheM+RD/FP": [],
                }
                for ep in eps_exp:
                    tr = np.array([exp_s2i[s] for s in ep.smiles_train], dtype=np.int64)
                    te = np.array([exp_s2i[s] for s in ep.smiles_test], dtype=np.int64)
                    ytr, yte = np.asarray(ep.y_train), np.asarray(ep.y_test)
                    rd_tr, rd_te = _std_clip(X_exp_rd[tr], X_exp_rd[te])
                    svd = TruncatedSVD(n_components=64, random_state=42)
                    fp_tr, fp_te = _std_clip(svd.fit_transform(X_exp_fp[tr]), svd.transform(X_exp_fp[te]))
                    cls_tr, cls_te = np.hstack([rd_tr, fp_tr]), np.hstack([rd_te, fp_te])
                    c_tr, c_te = _std_clip(X_exp_chem[tr], X_exp_chem[te])
                    o128_tr, o128_te = _std_clip(X_exp_omni[tr, :128], X_exp_omni[te, :128])

                    for rep_name, (Xt, Xe) in [
                        ("CheMeleon-2048", (c_tr, c_te)),
                        ("Omni_64", _std_clip(X_exp_omni[tr, :64], X_exp_omni[te, :64])),
                        ("Omni_128", (o128_tr, o128_te)),
                        ("Omni_512", _std_clip(X_exp_omni[tr, :512], X_exp_omni[te, :512])),
                        ("RDKit+ECFP4", (cls_tr, cls_te)),
                        ("Hyb-128", (np.hstack([o128_tr, cls_tr]), np.hstack([o128_te, cls_te]))),
                        ("CheM+RD/FP", (np.hstack([c_tr, cls_tr]), np.hstack([c_te, cls_te]))),
                    ]:
                        yp = pred.fit_predict(Xt, ytr, Xe, "regression", seed=42)
                        exp_bench[rep_name].append(_rae(yte, yp))
                exp_bench_sum = {k: round(float(np.mean(v)), 4) for k, v in exp_bench.items()}
                print(f"  [{mk}] ExpRx-9 MA-RAE: {exp_bench_sum}", flush=True)
                mres["bench_expansionrx"] = exp_bench_sum
            else:
                print(f"[{mk}] Skipping F2.2a >2000d on N=5039 ExpansionRx (16GB VRAM guard); running F2.2b External-11...", flush=True)

            # --- F2.2b: Strictly Untouched External 11 (S2) Representation Comparison ---
            print(f"[{mk}] F2.2b: Strictly Untouched External 11 (S2)...", flush=True)
            s2_preds: dict[str, dict[str, np.ndarray]] = {}
            s2_rows: list[dict[str, Any]] = []
            for t in ext_tasks:
                tr = np.array([ext_s2i[s] for s in t.smiles_train], dtype=np.int64)
                te = np.array([ext_s2i[s] for s in t.smiles_test], dtype=np.int64)
                rd_tr, rd_te = _std_clip(X_ext_rd[tr], X_ext_rd[te])
                svd = TruncatedSVD(n_components=64, random_state=42)
                fp_tr, fp_te = _std_clip(svd.fit_transform(X_ext_fp[tr]), svd.transform(X_ext_fp[te]))
                cls_tr, cls_te = np.hstack([rd_tr, fp_tr]), np.hstack([rd_te, fp_te])
                c_tr, c_te = _std_clip(X_ext_chem[tr], X_ext_chem[te])
                o128_tr, o128_te = _std_clip(X_ext_omni[tr, :128], X_ext_omni[te, :128])

                t_preds: dict[str, np.ndarray] = {}
                for rep_name, (Xt, Xe) in [
                    ("CheMeleon-2048", (c_tr, c_te)),
                    ("Omni_64", _std_clip(X_ext_omni[tr, :64], X_ext_omni[te, :64])),
                    ("Omni_128", (o128_tr, o128_te)),
                    ("Omni_512", _std_clip(X_ext_omni[tr, :512], X_ext_omni[te, :512])),
                    ("RDKit+ECFP4", (cls_tr, cls_te)),
                    ("Hyb-128", (np.hstack([o128_tr, cls_tr]), np.hstack([o128_te, cls_te]))),
                    ("CheM+RD/FP", (np.hstack([c_tr, cls_tr]), np.hstack([c_te, cls_te]))),
                ]:
                    t_preds[rep_name] = pred.fit_predict(Xt, t.y_train, Xe, t.task_type, seed=42)
                s2_preds[t.name] = t_preds
                sc_map = {k: round(float(compute_metric(t.y_test, v, t.metric)), 4) for k, v in t_preds.items()}
                s2_rows.append({"name": t.name, "metric": t.metric, "higher_is_better": t.higher_is_better, "scores": sc_map})
                print(
                    f"  {t.name:24s} | CheM={sc_map['CheMeleon-2048']:.4f} | Omni512={sc_map['Omni_512']:.4f} "
                    f"| Hyb128={sc_map['Hyb-128']:.4f} | CheM+={sc_map['CheM+RD/FP']:.4f}",
                    flush=True,
                )

            s2_wdl: dict[str, Any] = {}
            for a, b in [
                ("Omni_512", "CheMeleon-2048"),
                ("Omni_128", "CheMeleon-2048"),
                ("Omni_64", "CheMeleon-2048"),
                ("Hyb-128", "CheM+RD/FP"),
                ("Hyb-128", "RDKit+ECFP4"),
                ("CheM+RD/FP", "RDKit+ECFP4"),
            ]:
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
                print(f"  [{mk} Ext-11] {a:14s} vs {b:14s} => {W}W/{D}D/{L}L (med {np.median(pcts):+.2f}%)", flush=True)

            mres["bench_external_11"] = {"wdl": s2_wdl, "rows": s2_rows}
            mres["completed"] = True
            mres["elapsed_sec"] = round(time.perf_counter() - t_m0, 1)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            mres["error"] = str(exc)
            mres["completed"] = False
        finally:
            pred.close()
            results[mk] = mres
            out_p.write_text(json.dumps(results, indent=2))
            print(f"Saved checkpoint to {out_p} (elapsed {time.perf_counter()-t0_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
