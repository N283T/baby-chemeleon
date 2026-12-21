#!/usr/bin/env python3
"""Revision Experiments S2 + A1:
  - S2: Strictly Untouched External Benchmark Suite (11 tasks NEVER used in any model design,
        readout screen, or hyperparameter choice):
          * 7 prospective 2025 blind competition endpoints from `openadmet/ASAP_Polaris_OpenADMET_challenge`
            (official Train/Test split: LogD, KSOL, HLM, MLM, MDR1-MDCKII, MERS-CoV Mpro pIC50, SARS-CoV-2 Mpro pIC50)
          * 4 untouched TDC ADMET/Tox binary classification endpoints (80/20 Murcko scaffold split:
            HIA_Hou, Skin_Reaction, Carcinogens_Lagunin, ClinTox)
        Evaluates locked `Omni v3-JKPNA512` (64d, 128d, 512d, and Train-Only Inner-CV Auto-MRL),
        `CheMeleon-2048`, `RDKit2D+ECFP4-SVD64`, `Hyb-128`, symmetric `CheM+RD/FP`, and `ECFP4-2048`.
  - A1: Practical Train-Only Inner-CV MRL Dimension Selection (`d* in {64, 128, 512}`) across
        ALL 75 main benchmark tasks (Polaris/TDC 28 + MoleculeACE 30 + OpenADMET 17) + 11 S2 tasks (86 total!),
        comparing Always-64d, Always-128d, Always-512d, Train-Only Auto-MRL, and Ex-Post Oracle
        against each other and against `CheMeleon-2048`.
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_chemeleon_parity import compute_metric, load_all_tasks  # noqa: E402
from exp_step3_ecfp4_hybrid_75tasks import _ecfp4_dense, _paired_bootstrap  # noqa: E402

from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
from baby_chemeleon.tabular_eval import _compute_rdkit2d, _fit_predict_one_fold, resolve_default_weights

RDLogger.DisableLog("rdApp.*")  # type: ignore


@dataclass
class ExtTask:
    suite: str
    name: str
    task_type: str
    metric: str
    higher_is_better: bool
    smiles_train: list[str]
    y_train: np.ndarray
    smiles_test: list[str]
    y_test: np.ndarray


def _canon_smi(s: str) -> str | None:
    s0 = str(s).strip().split()[0]  # strip CXSMILES suffix if any
    m = Chem.MolFromSmiles(s0)
    if m is None:
        return None
    return Chem.MolToSmiles(m, canonical=True)


def _ik14(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        return inchi.MolToInchiKey(m)[:14]
    except Exception:
        return None


def _murcko_split_80_20(smiles: list[str], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic TDC-style Murcko scaffold 80/20 split (largest scaffolds in train)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) if m is not None else s
        groups[sc if sc else s].append(i)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n_tr_target = int(0.8 * len(smiles))
    tr_idx: list[int] = []
    te_idx: list[int] = []
    for g in ordered:
        if len(tr_idx) + len(g) <= n_tr_target:
            tr_idx.extend(g)
        else:
            te_idx.extend(g)
    # Guarantee both classes present in test for imbalanced binary tasks
    if len(np.unique(y[te_idx])) < 2:
        # fallback stratified group-like swap from smallest opposite-class group in train
        missing_cls = [c for c in np.unique(y) if c not in np.unique(y[te_idx])][0]
        cand = [i for i in tr_idx if y[i] == missing_cls][: max(2, int(0.2 * (y == missing_cls).sum()))]
        for i in cand:
            tr_idx.remove(i)
            te_idx.append(i)
    return np.array(tr_idx, dtype=np.int64), np.array(te_idx, dtype=np.int64)


def _download_or_load_s2_tasks(cache_dir: Path) -> list[ExtTask]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[ExtTask] = []

    # 1. Prospective 2025 ASAP-Polaris-OpenADMET blind competition (7 endpoints, official Train/Test)
    base_asap = "https://huggingface.co/datasets/openadmet/ASAP_Polaris_OpenADMET_challenge/resolve/main"
    for fn in ["ADMET.csv", "Potency.csv"]:
        p = cache_dir / f"asap_{fn}"
        if not p.exists():
            req = urllib.request.Request(f"{base_asap}/{fn}", headers={"User-Agent": "Mozilla/5.0"})
            p.write_bytes(urllib.request.urlopen(req, timeout=20).read())

    df_admet = pd.read_csv(cache_dir / "asap_ADMET.csv")
    asap_admet_specs = [
        ("LogD", False),
        ("KSOL", True),
        ("HLM", True),
        ("MLM", True),
        ("MDR1-MDCKII", True),
    ]
    for col, use_log10p1 in asap_admet_specs:
        sub = df_admet[df_admet[col].notna()].copy()
        tr_df = sub[sub["Set"] == "Train"]
        te_df = sub[sub["Set"] == "Test"]
        sm_tr, y_tr, sm_te, y_te = [], [], [], []
        for s, v in zip(tr_df["CXSMILES"], tr_df[col], strict=True):
            cs = _canon_smi(s)
            if cs is not None and np.isfinite(v):
                sm_tr.append(cs)
                y_tr.append(float(np.log10(max(float(v), 0.0) + 1.0)) if use_log10p1 else float(v))
        for s, v in zip(te_df["CXSMILES"], te_df[col], strict=True):
            cs = _canon_smi(s)
            if cs is not None and np.isfinite(v):
                sm_te.append(cs)
                y_te.append(float(np.log10(max(float(v), 0.0) + 1.0)) if use_log10p1 else float(v))
        tasks.append(
            ExtTask(
                suite="asap2025_admet",
                name=f"ASAP_{col}",
                task_type="regression",
                metric="mae",
                higher_is_better=False,
                smiles_train=sm_tr,
                y_train=np.array(y_tr, dtype=np.float32),
                smiles_test=sm_te,
                y_test=np.array(y_te, dtype=np.float32),
            )
        )

    df_pot = pd.read_csv(cache_dir / "asap_Potency.csv")
    for col, short in [("pIC50 (MERS-CoV Mpro)", "ASAP_MERS_Mpro"), ("pIC50 (SARS-CoV-2 Mpro)", "ASAP_SARS2_Mpro")]:
        sub = df_pot[df_pot[col].notna()].copy()
        tr_df = sub[sub["Set"] == "Train"]
        te_df = sub[sub["Set"] == "Test"]
        sm_tr, y_tr, sm_te, y_te = [], [], [], []
        for s, v in zip(tr_df["CXSMILES"], tr_df[col], strict=True):
            cs = _canon_smi(s)
            if cs is not None and np.isfinite(v):
                sm_tr.append(cs)
                y_tr.append(float(v))
        for s, v in zip(te_df["CXSMILES"], te_df[col], strict=True):
            cs = _canon_smi(s)
            if cs is not None and np.isfinite(v):
                sm_te.append(cs)
                y_te.append(float(v))
        tasks.append(
            ExtTask(
                suite="asap2025_potency",
                name=short,
                task_type="regression",
                metric="mae",
                higher_is_better=False,
                smiles_train=sm_tr,
                y_train=np.array(y_tr, dtype=np.float32),
                smiles_test=sm_te,
                y_test=np.array(y_te, dtype=np.float32),
            )
        )

    # 2. Untouched TDC ADMET/Tox binary classification tasks (4 datasets, Murcko scaffold 80/20)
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
            cs = _canon_smi(s)
            if cs is not None and np.isfinite(v):
                sm_all.append(cs)
                y_all.append(float(v))
        y_arr = np.array(y_all, dtype=np.float32)
        tri, tei = _murcko_split_80_20(sm_all, y_arr)
        tasks.append(
            ExtTask(
                suite="tdc_untouched_cls",
                name=tname,
                task_type="classification",
                metric="roc_auc",
                higher_is_better=True,
                smiles_train=[sm_all[i] for i in tri],
                y_train=y_arr[tri],
                smiles_test=[sm_all[i] for i in tei],
                y_test=y_arr[tei],
            )
        )

    return tasks


def _std_clip(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(X_tr)
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    Xtr = np.clip(sc.transform(X_tr), -10.0, 10.0).astype(np.float32)
    Xte = np.clip(sc.transform(X_te), -10.0, 10.0).astype(np.float32)
    return Xtr, Xte


def _inner_cv_select_dim(
    X512_tr: np.ndarray,
    y_tr: np.ndarray,
    task_type: str,
    metric: str,
    higher_is_better: bool,
    weights: dict[str, str | None],
    cand_dims: tuple[int, ...] = (64, 128, 512),
    n_splits: int = 5,
) -> tuple[int, dict[str, float]]:
    """Train-only inner CV selecting best MRL prefix dimension strictly from training data."""
    if task_type == "classification":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(splitter.split(X512_tr, y_tr.astype(int)))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(splitter.split(X512_tr))

    cv_scores: dict[str, float] = {}
    for d in cand_dims:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for tr_i, va_i in folds:
            Xtr, Xva = _std_clip(X512_tr[tr_i, :d], X512_tr[va_i, :d])
            yp, _, _ = _fit_predict_one_fold(
                "tabpfn35-full",
                task_type,  # type: ignore[arg-type]
                Xtr,
                y_tr[tr_i].astype(np.float32),
                np.empty((0, Xtr.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                Xva,
                weights=weights,
                seed=42,
            )
            oof[va_i] = yp
        cv_scores[str(d)] = float(compute_metric(y_tr, oof, metric))

    best_d = (
        max(cand_dims, key=lambda d: cv_scores[str(d)])
        if higher_is_better
        else min(cand_dims, key=lambda d: cv_scores[str(d)])
    )
    return int(best_d), {k: round(v, 4) for k, v in cv_scores.items()}


def main() -> None:
    t0_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()
    out_dir = Path("runs/exp_rev_s2_a1_external_mrl")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # PART 1 (S2): 11 Strictly Untouched External Endpoints (load cache if present)
    # ==================================================================
    s2_cache_p = out_dir / "s2_results.json"
    if s2_cache_p.exists():
        s2_cached = json.loads(s2_cache_p.read_text())
        exact_overlap = s2_cached["s2_exact_distill200k_overlap"]
        s2_rows = s2_cached["s2_rows"]
        s2_comparisons = s2_cached["s2_comparisons"]
        print(f"Loaded cached S2 results ({len(s2_rows)} tasks) from {s2_cache_p}", flush=True)
    else:
        print("\n=== PART 1 (S2): Strictly Untouched External Benchmark (11 tasks) ===", flush=True)
        ext_tasks = _download_or_load_s2_tasks(Path("data/benchmarks/external_untouched_s2"))

        # Check InChIKey-14 overlap against 200k PubChem distillation corpus
        distill_smis = [s.strip() for s in Path("data/distill_200k/smiles.txt").read_text().splitlines() if s.strip()]
        distill_set = set(distill_smis)

        ext_uniq, seen = [], set()
        for t in ext_tasks:
            for s in t.smiles_train + t.smiles_test:
                if s not in seen:
                    seen.add(s)
                    ext_uniq.append(s)
        ext_s2i = {s: i for i, s in enumerate(ext_uniq)}
        exact_overlap = sum(1 for s in ext_uniq if s in distill_set)
        print(f"Loaded {len(ext_tasks)} untouched external tasks ({len(ext_uniq)} unique mols; exact SMILES overlap with distill_200k: {exact_overlap})", flush=True)

        mp_omni, agg_omni = _load_mp_and_agg("runs/distill-omni-v3-jkpna512/export/mp.pt")
        Z_omni_ext = _encode_smiles_frozen(mp_omni, agg_omni, ext_uniq, device=device, batch_size=512).numpy().astype(np.float32)
        del mp_omni, agg_omni

        mp_chem, agg_chem = _load_mp_and_agg("data/benchmarks/chemeleon_mp.pt")
        Z_chem_ext = _encode_smiles_frozen(mp_chem, agg_chem, ext_uniq, device=device, batch_size=512).numpy().astype(np.float32)
        del mp_chem, agg_chem
        torch.cuda.empty_cache()

        Z_rdk_ext = _compute_rdkit2d(ext_uniq).astype(np.float32)
        Z_ecfp_ext = _ecfp4_dense(ext_uniq).astype(np.float32)

        s2_preds: dict[str, dict[str, list[float]]] = {}
        s2_rows = []

        for t in ext_tasks:
            tri = [ext_s2i[s] for s in t.smiles_train]
            tei = [ext_s2i[s] for s in t.smiles_test]

            svd = TruncatedSVD(n_components=min(64, len(tri) - 1), random_state=42).fit(Z_ecfp_ext[tri])
            fp64_tr = svd.transform(Z_ecfp_ext[tri]).astype(np.float32)
            fp64_te = svd.transform(Z_ecfp_ext[tei]).astype(np.float32)

            sc_r = StandardScaler().fit(Z_rdk_ext[tri])
            keep_r = sc_r.scale_ > 1e-6
            rdk_tr = np.clip(sc_r.transform(Z_rdk_ext[tri])[:, keep_r], -10.0, 10.0).astype(np.float32)
            rdk_te = np.clip(sc_r.transform(Z_rdk_ext[tei])[:, keep_r], -10.0, 10.0).astype(np.float32)

            auto_d, cv_dict = _inner_cv_select_dim(
                Z_omni_ext[tri], t.y_train, t.task_type, t.metric, t.higher_is_better, weights, cand_dims=(64, 128, 512), n_splits=5
            )

            feat_map = {
                "CheMeleon-2048": (Z_chem_ext[tri], Z_chem_ext[tei]),
                "Omni_64": (Z_omni_ext[tri, :64], Z_omni_ext[tei, :64]),
                "Omni_128": (Z_omni_ext[tri, :128], Z_omni_ext[tei, :128]),
                "Omni_512": (Z_omni_ext[tri, :512], Z_omni_ext[tei, :512]),
                "RDKit2D+ECFP4": (np.hstack([rdk_tr, fp64_tr]), np.hstack([rdk_te, fp64_te])),
                "Hyb-128": (np.hstack([Z_omni_ext[tri, :128], rdk_tr, fp64_tr]), np.hstack([Z_omni_ext[tei, :128], rdk_te, fp64_te])),
                "CheM+RD/FP": (np.hstack([Z_chem_ext[tri], rdk_tr, fp64_tr]), np.hstack([Z_chem_ext[tei], rdk_te, fp64_te])),
                "ECFP4-2048": (Z_ecfp_ext[tri], Z_ecfp_ext[tei]),
            }

            t_preds: dict[str, np.ndarray] = {}
            t_scores: dict[str, float] = {}
            for mname, (Xtr_raw, Xte_raw) in feat_map.items():
                Xtr, Xte = _std_clip(Xtr_raw, Xte_raw)
                yp, _, _ = _fit_predict_one_fold(
                    "tabpfn35-full",
                    t.task_type,  # type: ignore[arg-type]
                    Xtr,
                    t.y_train,
                    np.empty((0, Xtr.shape[1]), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    Xte,
                    weights=weights,
                    seed=42,
                )
                t_preds[mname] = yp
                t_scores[mname] = round(float(compute_metric(t.y_test, yp, t.metric)), 4)

            t_preds["Omni_AutoMRL"] = t_preds[f"Omni_{auto_d}"]
            t_scores["Omni_AutoMRL"] = t_scores[f"Omni_{auto_d}"]
            s2_preds[t.name] = {k: [float(x) for x in v] for k, v in t_preds.items()}
            s2_rows.append({
                "suite": t.suite, "name": t.name, "task_type": t.task_type, "metric": t.metric,
                "higher_is_better": t.higher_is_better, "n_train": len(t.y_train), "n_test": len(t.y_test),
                "auto_mrl_dim": auto_d, "auto_mrl_cv": cv_dict, "scores": t_scores,
            })

        s2_comparisons = {}
        pairs = [
            ("Omni_512", "CheMeleon-2048"), ("Omni_AutoMRL", "CheMeleon-2048"),
            ("Omni_64", "CheMeleon-2048"), ("Omni_128", "CheMeleon-2048"),
            ("Hyb-128", "CheM+RD/FP"), ("Hyb-128", "RDKit2D+ECFP4"),
            ("Hyb-128", "CheMeleon-2048"), ("CheM+RD/FP", "RDKit2D+ECFP4"),
            ("Omni_512", "ECFP4-2048"), ("Omni_AutoMRL", "Omni_512"),
        ]
        for a, b in pairs:
            w = d_cnt = l = 0
            pcts = []
            for t in ext_tasks:
                res, pct = _paired_bootstrap(t.y_test, np.array(s2_preds[t.name][a]), np.array(s2_preds[t.name][b]), t.metric, t.higher_is_better, n_boot=2000, seed=42)
                if res == "W": w += 1
                elif res == "L": l += 1
                else: d_cnt += 1
                pcts.append(pct)
            s2_comparisons[f"{a} vs {b}"] = {"W": w, "D": d_cnt, "L": l, "median_pct": round(float(np.median(pcts)), 2), "mean_pct": round(float(np.mean(pcts)), 2)}

        s2_cache_p.write_text(json.dumps({"s2_exact_distill200k_overlap": exact_overlap, "s2_rows": s2_rows, "s2_comparisons": s2_comparisons}, indent=2))
        (out_dir / "s2_preds.json").write_text(json.dumps(s2_preds))

    # ==================================================================
    # PART 2 (A1): Train-Only Inner-CV MRL Selection Across ALL 75 Main Tasks
    # ==================================================================
    print("\n=== PART 2 (A1): Train-Only Inner-CV Auto-MRL Across ALL 75 Main Tasks ===", flush=True)
    bench_dir = Path("data/benchmarks")
    tasks75 = load_all_tasks(bench_dir, ["polaris28", "moleculeace", "openadmet"])
    tab75 = json.loads(Path("runs/eval_chemeleon_parity/tabpfn_results.json").read_text())

    # Map DuckDB fallback for chemeleon predictions where pred_path might be in DuckDB or file
    con = duckdb.connect("runs/bench.duckdb", read_only=True)
    db_map: dict[tuple[str, str], str] = {}
    for s_col, tname, rep, ppath in con.execute(
        """
        SELECT r.suite, r.task, r.rep, p.pred_path
        FROM v_primary r JOIN runs p USING (run_key)
        WHERE r.predictor = 'tabpfn35-full' AND p.pred_path IS NOT NULL
        """
    ).fetchall():
        if ppath and Path(ppath).exists():
            db_map[(f"{s_col}__{tname}", rep)] = ppath
            db_map[(tname, rep)] = ppath
    con.close()

    def _get_pred(tk_key: str, tk_name: str, rep_name: str) -> np.ndarray | None:
        info = tab75.get(tk_key, {}).get("reps", {}).get(rep_name)
        if info and info.get("pred_path") and Path(info["pred_path"]).exists():
            return np.load(info["pred_path"]).astype(np.float64)
        for cand in [rep_name, "chemeleon2048" if rep_name == "chemeleon" else rep_name]:
            p = db_map.get((tk_key, cand)) or db_map.get((tk_name, cand))
            if p and Path(p).exists():
                return np.load(p).astype(np.float64)
        return None

    # Encode all unique train SMILES across 75 tasks ONCE with Omni v3
    uniq75, seen75 = [], set()
    for tk in tasks75:
        for s in tk.train_smiles:
            if s not in seen75:
                seen75.add(s)
                uniq75.append(s)
    s2i75 = {s: i for i, s in enumerate(uniq75)}
    mp_omni, agg_omni = _load_mp_and_agg("runs/distill-omni-v3-jkpna512/export/mp.pt")
    Z_omni_75 = _encode_smiles_frozen(mp_omni, agg_omni, uniq75, device=device, batch_size=1024).numpy().astype(np.float32)
    del mp_omni, agg_omni
    torch.cuda.empty_cache()

    a1_rows: list[dict[str, Any]] = []
    # Track predictions for bootstrap
    preds75: dict[str, dict[str, np.ndarray]] = {}
    for idx_t, tk in enumerate(tasks75):
        tk_key = tk.slug
        tri = [s2i75[s] for s in tk.train_smiles]
        # 5-fold inner CV for N<=2500, 3-fold inner CV for larger tasks (strictly train-only!)
        n_cv = 5 if len(tri) <= 2500 else 3
        auto_d, cv_dict = _inner_cv_select_dim(
            Z_omni_75[tri],
            tk.y_train.astype(np.float32),
            tk.task_type,
            tk.main_metric,
            tk.higher_is_better,
            weights,
            cand_dims=(64, 128, 512),
            n_splits=n_cv,
        )

        # Load official test predictions for 64, 128, 512, chemeleon
        p64 = _get_pred(tk_key, tk.name, "distill-omni-v3-jkpna512[:64]")
        p128 = _get_pred(tk_key, tk.name, "distill-omni-v3-jkpna512[:128]")
        p512 = _get_pred(tk_key, tk.name, "distill-omni-v3-jkpna512[:512]")
        pchem = _get_pred(tk_key, tk.name, "chemeleon")

        # Compute scores cleanly from official test predictions (works even when chemeleon is in DuckDB)
        s64 = float(compute_metric(tk.y_test, p64, tk.main_metric))
        s128 = float(compute_metric(tk.y_test, p128, tk.main_metric))
        s512 = float(compute_metric(tk.y_test, p512, tk.main_metric))
        schem = float(compute_metric(tk.y_test, pchem, tk.main_metric))

        score_map = {64: s64, 128: s128, 512: s512}
        pred_map = {64: p64, 128: p128, 512: p512}
        oracle_d = max((64, 128, 512), key=lambda d: score_map[d]) if tk.higher_is_better else min((64, 128, 512), key=lambda d: score_map[d])

        if all(x is not None for x in (p64, p128, p512, pchem)):
            preds75[tk_key] = {
                "Always_64": p64,  # type: ignore[dict-item]
                "Always_128": p128,  # type: ignore[dict-item]
                "Always_512": p512,  # type: ignore[dict-item]
                "Auto_MRL": pred_map[auto_d],  # type: ignore[dict-item]
                "Oracle_MRL": pred_map[oracle_d],  # type: ignore[dict-item]
                "CheMeleon": pchem,  # type: ignore[dict-item]
                "y_test": tk.y_test.astype(np.float64),
            }

        a1_rows.append({
            "key": tk_key,
            "suite": tk.suite,
            "name": tk.name,
            "metric": tk.main_metric,
            "higher_is_better": tk.higher_is_better,
            "n_train": int(len(tk.y_train)),
            "n_cv": n_cv,
            "auto_dim": auto_d,
            "oracle_dim": int(oracle_d),
            "cv_scores": cv_dict,
            "s_64": round(s64, 4),
            "s_128": round(s128, 4),
            "s_512": round(s512, 4),
            "s_auto": round(score_map[auto_d], 4),
            "s_oracle": round(score_map[oracle_d], 4),
            "s_chem": round(schem, 4),
        })
        if (idx_t + 1) % 15 == 0 or (idx_t + 1) == len(tasks75):
            print(f"  [A1] completed {idx_t+1}/{len(tasks75)} tasks ({time.perf_counter()-t0_all:.0f}s elapsed)", flush=True)

    # Aggregate A1 comparisons across all 75 tasks & per-suite
    a1_summary: dict[str, Any] = {
        "dim_selection_counts": {
            str(d): sum(1 for r in a1_rows if r["auto_dim"] == d) for d in (64, 128, 512)
        },
        "oracle_match_rate": round(float(np.mean([r["auto_dim"] == r["oracle_dim"] for r in a1_rows])), 4),
        "n_with_preds": len(preds75),
        "comparisons": {},
    }

    a1_pairs = [
        ("Auto_MRL", "CheMeleon"),
        ("Always_512", "CheMeleon"),
        ("Always_128", "CheMeleon"),
        ("Always_64", "CheMeleon"),
        ("Oracle_MRL", "CheMeleon"),
        ("Auto_MRL", "Always_512"),
        ("Auto_MRL", "Always_128"),
        ("Auto_MRL", "Always_64"),
        ("Oracle_MRL", "Always_512"),
    ]
    print("\n=== A1 Train-Only Inner-CV Auto-MRL Summary (75 Main Tasks) ===", flush=True)
    print(f"  Selected dim counts: {a1_summary['dim_selection_counts']}, Oracle exact match: {a1_summary['oracle_match_rate']:.1%}", flush=True)
    for a, b in a1_pairs:
        w = d_cnt = l = 0
        pcts = []
        suite_wdl: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for r in a1_rows:
            k = r["key"]
            hib = r["higher_is_better"]
            sa = r[{"Auto_MRL": "s_auto", "Always_512": "s_512", "Always_128": "s_128", "Always_64": "s_64", "Oracle_MRL": "s_oracle", "CheMeleon": "s_chem"}[a]]
            sb = r[{"Auto_MRL": "s_auto", "Always_512": "s_512", "Always_128": "s_128", "Always_64": "s_64", "Oracle_MRL": "s_oracle", "CheMeleon": "s_chem"}[b]]
            pct = ((sa - sb) if hib else (sb - sa)) / max(abs(sb), 1e-8) * 100.0
            pcts.append(pct)
            if k in preds75:
                res, _ = _paired_bootstrap(preds75[k]["y_test"], preds75[k][a], preds75[k][b], r["metric"], hib, n_boot=1000, seed=42)
                idx_wdl = {"W": 0, "D": 1, "L": 2}[res]
                suite_wdl[r["suite"]][idx_wdl] += 1
                if res == "W":
                    w += 1
                elif res == "L":
                    l += 1
                else:
                    d_cnt += 1
        key = f"{a} vs {b}"
        a1_summary["comparisons"][key] = {
            "W": w,
            "D": d_cnt,
            "L": l,
            "median_pct": round(float(np.median(pcts)), 2),
            "mean_pct": round(float(np.mean(pcts)), 2),
            "by_suite": {sk: f"{v[0]}/{v[1]}/{v[2]}" for sk, v in suite_wdl.items()},
        }
        print(
            f"  {key:24s}: {w:2d}W/{d_cnt:2d}D/{l:2d}L | med={np.median(pcts):+.2f}% | mean={np.mean(pcts):+.2f}% | {a1_summary['comparisons'][key]['by_suite']}",
            flush=True,
        )

    # Also compute ExpansionRx-9 exact MA-RAE for Always_64, Always_128, Always_512, Auto_MRL, Oracle_MRL, CheMeleon
    exp_rows = [r for r in a1_rows if "openadmet-expansionrx" in r["suite"] or r["name"].startswith("exp_")]
    if exp_rows:
        exp_agg = {
            k: round(float(np.mean([r[k] for r in exp_rows])), 4)
            for k in ("s_64", "s_128", "s_512", "s_auto", "s_oracle", "s_chem")
        }
        a1_summary["expansionrx_9_mean_rae"] = exp_agg
        print(f"  ExpansionRx-9 MA-RAE: {exp_agg}", flush=True)

    payload = {
        "s2_exact_distill200k_overlap": exact_overlap,
        "s2_rows": s2_rows,
        "s2_comparisons": s2_comparisons,
        "a1_rows": a1_rows,
        "a1_summary": a1_summary,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_dir / 'results.json'} in {payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
