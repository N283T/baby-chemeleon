#!/usr/bin/env python3
"""Paper #1 (Chemical Science) — P0 Audit (GitHub Issue #12):
Pre-submission Data, Split, Leakage, Statistical, Code, and Numerical Provenance Audit.

Runs cleanly on Mac Studio (against synced lightweight JSONs, scripts, and manuscript
sources without modifying any existing runs/ or Paper #2 artifacts) AND automatically
enables additional dataset-level checks (4-TDC legacy Murcko fallback execution,
exact SMILES/IK14 overlap breakdown, and 5,000-draw scaffold cluster bootstrap) when
executed on WSL2 where `data/benchmarks/` and `data/distill_200k/` are materialized.

Outputs (all under `runs/exp_p1_chemsci/audit/`):
  - `dataset_split_manifest.json`
  - `asset_hash_manifest.json`
  - `audit_statistics.json`
  - `code_and_leakage_audit.json`
  - `numerical_discrepancy_report.json`
  - `numerical_discrepancy_report.md`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, log_loss, r2_score, roc_auc_score

RDLogger.DisableLog("rdApp.*")  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "runs" / "exp_p1_chemsci" / "audit"
DEFAULT_BOOT_B = 5000


# ---------------------------------------------------------------------------
# 1. Deterministic Hashing, Chemistry & Overlap Primitives (Unit-Tested)
# ---------------------------------------------------------------------------


def deterministic_seed_sha256(name: str, base_seed: int = 2026) -> int:
    """Process-independent deterministic 32-bit integer seed derived from SHA-256."""
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str_list(items: list[str]) -> str:
    """Order-preserving SHA-256 digest of a list of strings."""
    h = hashlib.sha256()
    for item in items:
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def canonical_smiles_safe(smi: str) -> str | None:
    """Standardize a SMILES/CXSMILES string to RDKit canonical SMILES (retaining stereochemistry)."""
    s0 = str(smi).strip().split()[0] if str(smi).strip() else ""
    if not s0:
        return None
    mol = Chem.MolFromSmiles(s0)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def ik14_safe(smi: str) -> str | None:
    """Connectivity-layer InChIKey-14 (stereochemistry- and protonation-collapsed)."""
    s0 = str(smi).strip().split()[0] if str(smi).strip() else ""
    if not s0:
        return None
    mol = Chem.MolFromSmiles(s0)
    if mol is None:
        return None
    try:
        return inchi.MolToInchiKey(mol)[:14]
    except Exception:
        return None


def _murcko_smiles_raw(mol: Chem.Mol, *, include_chirality: bool = False) -> str:
    """Compute Bemis-Murcko scaffold SMILES with fallback for macOS RDKit MurckoDecompose bug."""
    if mol.GetRingInfo().NumRings() == 0:
        return ""
    try:
        return str(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality))
    except RuntimeError:
        sc_mol = MurckoScaffold._pyGetScaffoldForMol(mol)
        if sc_mol is None or sc_mol.GetNumAtoms() == 0:
            return ""
        return str(Chem.MolToSmiles(sc_mol, isomericSmiles=include_chirality))


def murcko_scaffold_safe(smi: str, *, include_chirality: bool = False) -> str:
    """Return Bemis-Murcko scaffold SMILES, keeping acyclic molecules distinct.

    Acyclic molecules have an empty Murcko scaffold string ``""``; mapping them to
    ``"__ACYCLIC__:" + canonical_smiles`` prevents collapsing all acyclic compounds
    into a single artificial cluster while making the acyclic policy explicit.
    """
    cs = canonical_smiles_safe(smi)
    if cs is None:
        return f"__INVALID__:{smi}"
    mol = Chem.MolFromSmiles(cs)
    if mol is None:
        return f"__INVALID__:{smi}"
    sc = _murcko_smiles_raw(mol, include_chirality=include_chirality)
    return sc if sc else f"__ACYCLIC__:{cs}"


def compute_overlap_stats(
    train_smis: list[str],
    test_smis: list[str],
) -> dict[str, Any]:
    """Compute exact canonical SMILES, IK14, and Murcko scaffold overlap between two lists."""
    tr_can = [c for s in train_smis if (c := canonical_smiles_safe(s)) is not None]
    te_can = [c for s in test_smis if (c := canonical_smiles_safe(s)) is not None]
    tr_ik = [ik for s in train_smis if (ik := ik14_safe(s)) is not None]
    te_ik = [ik for s in test_smis if (ik := ik14_safe(s)) is not None]
    tr_sc = [murcko_scaffold_safe(s) for s in train_smis]
    te_sc = [murcko_scaffold_safe(s) for s in test_smis]

    tr_can_set = set(tr_can)
    tr_ik_set = set(tr_ik)
    tr_sc_set = set(tr_sc)
    te_can_uniq = list(dict.fromkeys(te_can))
    te_ik_uniq = list(dict.fromkeys(te_ik))
    te_sc_uniq = list(dict.fromkeys(te_sc))

    ov_can_rows = sum(1 for c in te_can if c in tr_can_set)
    ov_can_uniq = sum(1 for c in te_can_uniq if c in tr_can_set)
    ov_ik_rows = sum(1 for ik in te_ik if ik in tr_ik_set)
    ov_ik_uniq = sum(1 for ik in te_ik_uniq if ik in tr_ik_set)
    ov_sc_rows = sum(1 for sc in te_sc if sc in tr_sc_set)
    ov_sc_uniq = sum(1 for sc in te_sc_uniq if sc in tr_sc_set)

    return {
        "n_train_rows": len(train_smis),
        "n_test_rows": len(test_smis),
        "n_train_unique_can": len(tr_can_set),
        "n_test_unique_can": len(te_can_uniq),
        "n_train_unique_ik14": len(tr_ik_set),
        "n_test_unique_ik14": len(te_ik_uniq),
        "n_train_unique_scaffolds": len(tr_sc_set),
        "n_test_unique_scaffolds": len(te_sc_uniq),
        "overlap_can_rows": ov_can_rows,
        "overlap_can_rows_pct": round(100.0 * ov_can_rows / max(len(te_can), 1), 3),
        "overlap_can_unique": ov_can_uniq,
        "overlap_ik14_rows": ov_ik_rows,
        "overlap_ik14_rows_pct": round(100.0 * ov_ik_rows / max(len(te_ik), 1), 3),
        "overlap_ik14_unique": ov_ik_uniq,
        "overlap_scaffold_rows": ov_sc_rows,
        "overlap_scaffold_unique": ov_sc_uniq,
        "is_strictly_disjoint_can": bool(ov_can_rows == 0),
        "is_strictly_disjoint_ik14": bool(ov_ik_rows == 0),
        "is_strictly_disjoint_scaffold": bool(ov_sc_rows == 0),
        "train_can_sha256": sha256_str_list(sorted(tr_can_set)),
        "test_can_sha256": sha256_str_list(sorted(te_can_uniq)),
    }


# ---------------------------------------------------------------------------
# 2. Legacy vs. Group-Preserving Murcko 80/20 Splitters (Unit-Tested)
# ---------------------------------------------------------------------------


def legacy_murcko_split_80_20(smiles: list[str], y: np.ndarray) -> dict[str, Any]:
    """Exact replica of `_murcko_split_80_20` from `exp_rev_s2_a1_external_and_mrl_cv.py`
    instrumented to detect whether the row-level class-imbalance fallback fires and
    how many scaffold groups it splits across train/test.
    """
    y_arr = np.asarray(y)
    groups: dict[str, list[int]] = defaultdict(list)
    sc_per_row: list[str] = []
    n_acyclic = 0
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        sc = _murcko_smiles_raw(m, include_chirality=False) if m is not None else ""
        if not sc:
            n_acyclic += 1
        key = sc if sc else s
        sc_per_row.append(key)
        groups[key].append(i)

    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n_tr_target = int(0.8 * len(smiles))
    tr_idx: list[int] = []
    te_idx: list[int] = []
    for g in ordered:
        if len(tr_idx) + len(g) <= n_tr_target:
            tr_idx.extend(g)
        else:
            te_idx.extend(g)

    fallback_triggered = False
    moved_rows: list[int] = []
    if len(te_idx) > 0 and len(np.unique(y_arr[te_idx])) < 2 and len(np.unique(y_arr)) >= 2:
        fallback_triggered = True
        missing_cls = [c for c in np.unique(y_arr) if c not in np.unique(y_arr[te_idx])][0]
        cand = [i for i in tr_idx if y_arr[i] == missing_cls][: max(2, int(0.2 * (y_arr == missing_cls).sum()))]
        for i in cand:
            tr_idx.remove(i)
            te_idx.append(i)
            moved_rows.append(i)

    tr_sc = {sc_per_row[i] for i in tr_idx}
    te_sc = {sc_per_row[i] for i in te_idx}
    split_scaffolds = sorted(tr_sc & te_sc)

    def _class_counts(indices: list[int]) -> dict[str, int]:
        if not indices:
            return {}
        vals, cnts = np.unique(y_arr[indices], return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(vals, cnts, strict=True)}

    return {
        "train_idx": np.array(tr_idx, dtype=np.int64),
        "test_idx": np.array(te_idx, dtype=np.int64),
        "n_total": len(smiles),
        "n_train": len(tr_idx),
        "n_test": len(te_idx),
        "n_groups": len(groups),
        "n_acyclic_rows": n_acyclic,
        "fallback_triggered": fallback_triggered,
        "n_moved_rows": len(moved_rows),
        "n_split_scaffolds": len(split_scaffolds),
        "split_scaffolds_sample": split_scaffolds[:10],
        "train_classes": sorted(int(c) for c in np.unique(y_arr[tr_idx])) if tr_idx else [],
        "test_classes": sorted(int(c) for c in np.unique(y_arr[te_idx])) if te_idx else [],
        "train_class_counts": _class_counts(tr_idx),
        "test_class_counts": _class_counts(te_idx),
    }


def murcko_split_80_20_grouped(
    smiles: list[str],
    y: np.ndarray,
    *,
    train_frac: float = 0.8,
) -> dict[str, Any]:
    """Group-preserving Murcko scaffold 80/20 split with whole-group class fallback.

    Never splits any scaffold group between train and test. If greedy largest-first
    allocation leaves a binary test split with only one class, whole scaffold groups
    containing the missing class are moved from train to test (smallest matching groups
    first) while verifying both classes remain present in both train and test.
    """
    y_arr = np.asarray(y)
    groups: dict[str, list[int]] = defaultdict(list)
    sc_per_row: list[str] = []
    n_acyclic = 0
    for i, s in enumerate(smiles):
        sc = murcko_scaffold_safe(s, include_chirality=False)
        if sc.startswith("__ACYCLIC__:"):
            n_acyclic += 1
        sc_per_row.append(sc)
        groups[sc].append(i)

    ordered_keys = sorted(groups.keys(), key=lambda k: (-len(groups[k]), groups[k][0]))
    n_tr_target = int(train_frac * len(smiles))
    tr_keys: list[str] = []
    te_keys: list[str] = []
    n_tr = 0
    for k in ordered_keys:
        g = groups[k]
        if n_tr + len(g) <= n_tr_target:
            tr_keys.append(k)
            n_tr += len(g)
        else:
            te_keys.append(k)

    def _flatten(keys: list[str]) -> list[int]:
        out: list[int] = []
        for k in keys:
            out.extend(groups[k])
        return out

    tr_idx = _flatten(tr_keys)
    te_idx = _flatten(te_keys)

    fallback_triggered = False
    moved_groups: list[str] = []
    feasible = True
    all_classes = sorted(np.unique(y_arr).tolist())

    if len(all_classes) >= 2 and (
        len(te_idx) == 0
        or len(tr_idx) == 0
        or len(np.unique(y_arr[te_idx])) < 2
        or len(np.unique(y_arr[tr_idx])) < 2
    ):
        fallback_triggered = True
        # First ensure test has all classes by moving smallest matching whole groups from train -> test
        present_te = set(np.unique(y_arr[te_idx]).tolist()) if te_idx else set()
        missing_te = [c for c in all_classes if c not in present_te]
        for m_cls in missing_te:
            present_tr_now = set(np.unique(y_arr[tr_idx]).tolist()) if tr_idx else set()
            cand_keys = [k for k in tr_keys if any(y_arr[i] == m_cls for i in groups[k])]
            cand_keys.sort(key=lambda k: (len(groups[k]), groups[k][0]))
            for ck in cand_keys:
                trial_tr_keys = [k for k in tr_keys if k != ck]
                trial_tr_idx = _flatten(trial_tr_keys)
                if not trial_tr_idx or not present_tr_now.issubset(set(np.unique(y_arr[trial_tr_idx]).tolist())):
                    continue
                tr_keys = trial_tr_keys
                te_keys.append(ck)
                moved_groups.append(ck)
                tr_idx = trial_tr_idx
                te_idx = _flatten(te_keys)
                if m_cls in set(np.unique(y_arr[te_idx]).tolist()):
                    break

        # Next ensure train has all classes by moving smallest matching whole groups from test -> train
        present_tr = set(np.unique(y_arr[tr_idx]).tolist()) if tr_idx else set()
        missing_tr = [c for c in all_classes if c not in present_tr]
        for m_cls in missing_tr:
            present_te_now = set(np.unique(y_arr[te_idx]).tolist()) if te_idx else set()
            cand_keys = [k for k in te_keys if any(y_arr[i] == m_cls for i in groups[k])]
            cand_keys.sort(key=lambda k: (len(groups[k]), groups[k][0]))
            for ck in cand_keys:
                trial_te_keys = [k for k in te_keys if k != ck]
                trial_te_idx = _flatten(trial_te_keys)
                if not trial_te_idx or not present_te_now.issubset(set(np.unique(y_arr[trial_te_idx]).tolist())):
                    continue
                te_keys = trial_te_keys
                tr_keys.append(ck)
                moved_groups.append(ck)
                te_idx = trial_te_idx
                tr_idx = _flatten(tr_keys)
                if m_cls in set(np.unique(y_arr[tr_idx]).tolist()):
                    break

        if not tr_idx or not te_idx or len(np.unique(y_arr[tr_idx])) < 2 or len(np.unique(y_arr[te_idx])) < 2:
            feasible = False

    tr_sc = {sc_per_row[i] for i in tr_idx}
    te_sc = {sc_per_row[i] for i in te_idx}
    assert len(tr_sc & te_sc) == 0, "Internal invariant violated: scaffold group split across train/test"

    def _class_counts(indices: list[int]) -> dict[str, int]:
        if not indices:
            return {}
        vals, cnts = np.unique(y_arr[indices], return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(vals, cnts, strict=True)}

    return {
        "train_idx": np.array(tr_idx, dtype=np.int64),
        "test_idx": np.array(te_idx, dtype=np.int64),
        "n_total": len(smiles),
        "n_train": len(tr_idx),
        "n_test": len(te_idx),
        "n_groups": len(groups),
        "n_acyclic_rows": n_acyclic,
        "fallback_triggered": fallback_triggered,
        "n_moved_groups": len(moved_groups),
        "n_split_scaffolds": 0,
        "feasible": feasible,
        "train_classes": sorted(int(c) for c in np.unique(y_arr[tr_idx])) if tr_idx else [],
        "test_classes": sorted(int(c) for c in np.unique(y_arr[te_idx])) if te_idx else [],
        "train_class_counts": _class_counts(tr_idx),
        "test_class_counts": _class_counts(te_idx),
    }


# ---------------------------------------------------------------------------
# 3. Statistical Primitives: Metrics, Cluster Bootstrap, Holm, BH-FDR, NI
# ---------------------------------------------------------------------------


def compute_metric_safe(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    """Compute benchmark metric; returns NaN on degenerate classification draws."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if metric in ("mae", "mean_absolute_error"):
        return float(np.mean(np.abs(yt - yp)))
    if metric == "rmse":
        return float(np.sqrt(np.mean((yt - yp) ** 2)))
    if metric in ("mse", "mean_squared_error"):
        return float(np.mean((yt - yp) ** 2))
    if metric == "rae":
        denom = float(np.mean(np.abs(yt - np.mean(yt))))
        if denom < 1e-12:
            return float("nan")
        return float(np.mean(np.abs(yt - yp)) / denom)
    if metric == "r2":
        if float(np.var(yt)) < 1e-12:
            return float("nan")
        return float(r2_score(yt, yp))
    if metric in ("pearson", "pearsonr"):
        if float(np.std(yt)) < 1e-12 or float(np.std(yp)) < 1e-12:
            return float("nan")
        v = float(pearsonr(yt, yp)[0])
        return v if math.isfinite(v) else float("nan")
    if metric in ("spearman", "spearmanr"):
        if float(np.std(yt)) < 1e-12 or float(np.std(yp)) < 1e-12:
            return float("nan")
        v = float(spearmanr(yt, yp).statistic)
        return v if math.isfinite(v) else float("nan")
    if metric in ("roc_auc", "auroc"):
        if len(np.unique(yt)) < 2:
            return float("nan")
        return float(roc_auc_score(yt, yp))
    if metric == "pr_auc":
        if len(np.unique(yt)) < 2:
            return float("nan")
        return float(average_precision_score(yt, yp))
    if metric == "logloss":
        if len(np.unique(yt)) < 2:
            return float("nan")
        p = np.clip(yp, 1e-6, 1.0 - 1e-6)
        return float(log_loss(yt, p, labels=[0, 1]))
    raise ValueError(f"Unsupported metric: {metric}")


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values (capped at 1.0)."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = pvals[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def bh_fdr(pvals: list[float], q: float = 0.05) -> dict[str, Any]:
    """Benjamini-Hochberg FDR adjusted q-values and rejection indicators."""
    m = len(pvals)
    if m == 0:
        return {"q_values": [], "rejected": [], "n_rejected": 0, "alpha_q": q}
    order = sorted(range(m), key=lambda i: pvals[i])
    qvals = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = pvals[idx] * m / float(rank_rev + 1)
        running_min = min(running_min, val)
        qvals[idx] = min(1.0, running_min)
    rejected = [bool(qv <= q) for qv in qvals]
    return {
        "q_values": [round(v, 6) for v in qvals],
        "rejected": rejected,
        "n_rejected": int(sum(rejected)),
        "alpha_q": float(q),
    }


def paired_bootstrap_exact(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str,
    higher_is_better: bool,
    *,
    groups: list[str] | np.ndarray | None = None,
    n_boot: int = DEFAULT_BOOT_B,
    seed: int = 42,
    ni_margins_pct: tuple[float, ...] = (1.0, 2.0, 5.0),
) -> dict[str, Any]:
    """Deterministic paired molecule- or cluster-level bootstrap with explicit invalid-draw tracking.

    Positive `delta_abs` and positive `delta_rel_pct` ALWAYS indicate model A is better than B.
    Invalid resamples (e.g. single-class binary draws for AUROC/PR-AUC/LogLoss or zero-variance
    RAE/R2) are explicitly excluded and counted (never zero-filled). P-values use the
    Phipson-Smyth nonzero floor `2 * (min(k_pos, k_neg) + 1) / (B_valid + 1)`.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    n = len(yt)
    if len(pa) != n or len(pb) != n:
        raise ValueError(f"Length mismatch: y={n}, pred_a={len(pa)}, pred_b={len(pb)}")

    sa = compute_metric_safe(yt, pa, metric)
    sb = compute_metric_safe(yt, pb, metric)
    sign = 1.0 if higher_is_better else -1.0
    delta_abs = sign * (sa - sb) if (math.isfinite(sa) and math.isfinite(sb)) else float("nan")
    denom_b = max(abs(sb), 1e-12) if math.isfinite(sb) else float("nan")
    delta_rel_pct = (delta_abs / denom_b) * 100.0 if (math.isfinite(delta_abs) and math.isfinite(denom_b)) else float("nan")

    rng = np.random.default_rng(seed)
    unit = "molecule"
    n_clusters = n
    cluster_indices: list[np.ndarray] | None = None
    if groups is not None:
        if len(groups) != n:
            raise ValueError(f"groups length {len(groups)} != y length {n}")
        unit = "cluster"
        gmap: dict[str, list[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            gmap[str(g)].append(idx)
        ordered_g = sorted(gmap.keys())
        cluster_indices = [np.array(gmap[k], dtype=np.int64) for k in ordered_g]
        n_clusters = len(cluster_indices)

    diffs_abs: list[float] = []
    diffs_rel: list[float] = []
    n_dropped = 0

    for _ in range(n_boot):
        if cluster_indices is None:
            idx = rng.integers(0, n, size=n)
        else:
            drawn = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([cluster_indices[int(c)] for c in drawn])
        ma = compute_metric_safe(yt[idx], pa[idx], metric)
        mb = compute_metric_safe(yt[idx], pb[idx], metric)
        if not (math.isfinite(ma) and math.isfinite(mb)):
            n_dropped += 1
            continue
        da = sign * (ma - mb)
        diffs_abs.append(da)
        diffs_rel.append((da / max(abs(mb), 1e-12)) * 100.0)

    n_valid = len(diffs_abs)
    if n_valid == 0:
        return {
            "unit": unit,
            "n_samples": n,
            "n_clusters": n_clusters,
            "small_cluster_warning": bool(unit == "cluster" and n_clusters < 20),
            "metric": metric,
            "higher_is_better": bool(higher_is_better),
            "score_a": None,
            "score_b": None,
            "delta_abs": None,
            "delta_rel_pct": None,
            "n_boot_requested": n_boot,
            "n_valid_boot": 0,
            "n_dropped_boot": n_dropped,
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1), 6),
            "status_alpha05": "INVALID",
            "ni_results": {},
        }

    arr_abs = np.asarray(diffs_abs, dtype=np.float64)
    arr_rel = np.asarray(diffs_rel, dtype=np.float64)
    abs_lo95, abs_hi95 = [float(x) for x in np.percentile(arr_abs, [2.5, 97.5])]
    rel_lo95, rel_hi95 = [float(x) for x in np.percentile(arr_rel, [2.5, 97.5])]
    rel_lo90 = float(np.percentile(arr_rel, 5.0))

    # Phipson-Smyth nonzero two-sided bootstrap p-value
    k_pos = int(np.sum(arr_abs > 0.0))
    k_neg = int(np.sum(arr_abs < 0.0))
    k_zero = int(np.sum(arr_abs == 0.0))
    # Split exact ties conservatively between tails
    p_pos = (k_neg + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_neg = (k_pos + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    p_floor = float(2.0 / (n_valid + 1.0))

    if abs_lo95 > 0.0:
        status = "W"
    elif abs_hi95 < 0.0:
        status = "L"
    else:
        status = "D"

    ni_results: dict[str, dict[str, bool]] = {}
    for m_pct in ni_margins_pct:
        ni_results[f"ni_{m_pct:g}pct"] = {
            "pass_two_sided_95lb_alpha025": bool(rel_lo95 > -m_pct),
            "pass_one_sided_90lb_alpha05": bool(rel_lo90 > -m_pct),
        }

    return {
        "unit": unit,
        "n_samples": int(n),
        "n_clusters": int(n_clusters),
        "small_cluster_warning": bool(unit == "cluster" and n_clusters < 20),
        "metric": metric,
        "higher_is_better": bool(higher_is_better),
        "score_a": round(sa, 6),
        "score_b": round(sb, 6),
        "ref_abs_denominator": round(denom_b, 6),
        "delta_abs": round(delta_abs, 6),
        "delta_abs_ci95": [round(abs_lo95, 6), round(abs_hi95, 6)],
        "delta_rel_pct": round(delta_rel_pct, 4),
        "delta_rel_pct_ci95": [round(rel_lo95, 4), round(rel_hi95, 4)],
        "delta_rel_pct_lb90": round(rel_lo90, 4),
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped),
        "valid_frac": round(n_valid / float(n_boot), 6),
        "p_two_sided": round(p_two, 6),
        "p_floor": round(p_floor, 6),
        "status_alpha05": status,
        "ni_results": ni_results,
    }


def paired_suite_cluster_bootstrap(
    tasks_data: list[dict[str, Any]],
    *,
    n_boot: int = DEFAULT_BOOT_B,
    seed: int = 42,
    ni_margins_pct: tuple[float, ...] = (1.0, 2.0, 5.0),
) -> dict[str, Any]:
    """Paired suite-level Murcko-scaffold cluster bootstrap with shared compound-cluster draws.

    Tasks sharing any test scaffold cluster are grouped into connected compound pools so every
    bootstrap draw applies the exact same cluster resamples across co-measured endpoints
    (preserving cross-endpoint correlation, e.g. OpenADMET ExpansionRx-9 and ASAP ADMET-5).
    Disjoint task pools are resampled independently at their own cluster cardinality.

    Degenerate per-task resamples (e.g. single-class AUROC/PR-AUC draws) are NEVER zero-filled:
    they are excluded from that draw's macro average (via nanmean) and explicitly counted.
    """
    n_tasks = len(tasks_data)
    if n_tasks == 0:
        raise ValueError("tasks_data must be non-empty")

    # Pre-process each task's arrays and cluster->row index map
    task_pre: list[dict[str, Any]] = []
    point_rel_pcts: list[float] = []
    cluster_to_tasks: dict[str, list[int]] = defaultdict(list)

    for ti, td in enumerate(tasks_data):
        yt = np.asarray(td["y_true"], dtype=np.float64).ravel()
        pa = np.asarray(td["pred_a"], dtype=np.float64).ravel()
        pb = np.asarray(td["pred_b"], dtype=np.float64).ravel()
        groups = [str(g) for g in td["groups"]]
        if not (len(yt) == len(pa) == len(pb) == len(groups)):
            raise ValueError(f"Length mismatch in task {td.get('name', ti)}")
        metric = str(td["metric"])
        hib = bool(td["higher_is_better"])
        sign = 1.0 if hib else -1.0

        sa = compute_metric_safe(yt, pa, metric)
        sb = compute_metric_safe(yt, pb, metric)
        if math.isfinite(sa) and math.isfinite(sb):
            da = sign * (sa - sb)
            point_rel_pcts.append((da / max(abs(sb), 1e-12)) * 100.0)
        else:
            point_rel_pcts.append(float("nan"))

        gmap: dict[str, list[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            gmap[g].append(idx)
        g_idx = {g: np.array(idxs, dtype=np.int64) for g, idxs in gmap.items()}
        for g in g_idx:
            cluster_to_tasks[g].append(ti)

        task_pre.append(
            {
                "name": str(td.get("name", f"task_{ti}")),
                "y_true": yt,
                "pred_a": pa,
                "pred_b": pb,
                "metric": metric,
                "sign": sign,
                "g_idx": g_idx,
            }
        )

    # Connected components of tasks sharing >= 1 scaffold cluster
    parent = list(range(n_tasks))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for tlist in cluster_to_tasks.values():
        first = tlist[0]
        for other in tlist[1:]:
            _union(first, other)

    pools_by_root: dict[int, list[int]] = defaultdict(list)
    for ti in range(n_tasks):
        pools_by_root[_find(ti)].append(ti)

    pools: list[dict[str, Any]] = []
    for root in sorted(pools_by_root.keys()):
        t_indices = pools_by_root[root]
        pool_clusters = sorted({g for ti in t_indices for g in task_pre[ti]["g_idx"].keys()})
        c2id = {g: ci for ci, g in enumerate(pool_clusters)}
        # Map each task in this pool to (cluster_id -> row_indices)
        task_cluster_arrays: dict[int, dict[int, np.ndarray]] = {}
        for ti in t_indices:
            task_cluster_arrays[ti] = {c2id[g]: arr for g, arr in task_pre[ti]["g_idx"].items()}
        pools.append(
            {
                "task_indices": t_indices,
                "n_clusters": len(pool_clusters),
                "task_cluster_arrays": task_cluster_arrays,
            }
        )

    min_pool_clusters = min(p["n_clusters"] for p in pools)
    rng = np.random.default_rng(seed)

    boot_macro_means: list[float] = []
    n_dropped_boot = 0
    n_draws_with_partial_tasks = 0
    n_task_draws_dropped_total = 0

    for _ in range(n_boot):
        draw_rels: list[float] = []
        any_dropped_this_draw = False
        for pool in pools:
            nc = pool["n_clusters"]
            drawn = rng.integers(0, nc, size=nc)
            for ti in pool["task_indices"]:
                tp = task_pre[ti]
                cmap = pool["task_cluster_arrays"][ti]
                parts = [cmap[int(c)] for c in drawn if int(c) in cmap]
                if not parts:
                    any_dropped_this_draw = True
                    n_task_draws_dropped_total += 1
                    continue
                idx = np.concatenate(parts)
                ma = compute_metric_safe(tp["y_true"][idx], tp["pred_a"][idx], tp["metric"])
                mb = compute_metric_safe(tp["y_true"][idx], tp["pred_b"][idx], tp["metric"])
                if not (math.isfinite(ma) and math.isfinite(mb)):
                    any_dropped_this_draw = True
                    n_task_draws_dropped_total += 1
                    continue
                da = tp["sign"] * (ma - mb)
                draw_rels.append((da / max(abs(mb), 1e-12)) * 100.0)

        if len(draw_rels) < max(1, int(math.ceil(0.8 * n_tasks))):
            n_dropped_boot += 1
            continue
        if any_dropped_this_draw:
            n_draws_with_partial_tasks += 1
        boot_macro_means.append(float(np.mean(draw_rels)))

    valid_point = [x for x in point_rel_pcts if math.isfinite(x)]
    macro_mean_pt = float(np.mean(valid_point)) if valid_point else float("nan")
    macro_med_pt = float(np.median(valid_point)) if valid_point else float("nan")

    n_valid = len(boot_macro_means)
    if n_valid == 0:
        return {
            "n_tasks": int(n_tasks),
            "n_compound_pools": len(pools),
            "min_pool_clusters": int(min_pool_clusters),
            "small_cluster_warning": bool(min_pool_clusters < 20),
            "macro_mean_rel_pct": None if not math.isfinite(macro_mean_pt) else round(macro_mean_pt, 4),
            "macro_median_rel_pct": None if not math.isfinite(macro_med_pt) else round(macro_med_pt, 4),
            "n_boot_requested": int(n_boot),
            "n_valid_boot": 0,
            "n_dropped_boot": int(n_dropped_boot),
            "n_draws_with_partial_tasks": int(n_draws_with_partial_tasks),
            "n_task_draws_dropped_total": int(n_task_draws_dropped_total),
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1), 6),
            "ni_results": {},
        }

    arr = np.asarray(boot_macro_means, dtype=np.float64)
    lo95, hi95 = [float(x) for x in np.percentile(arr, [2.5, 97.5])]
    lo90 = float(np.percentile(arr, 5.0))
    k_pos = int(np.sum(arr > 0.0))
    k_neg = int(np.sum(arr < 0.0))
    k_zero = int(np.sum(arr == 0.0))
    p_pos = (k_neg + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_neg = (k_pos + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    p_floor = float(2.0 / (n_valid + 1.0))

    ni_results: dict[str, dict[str, bool]] = {}
    for m_pct in ni_margins_pct:
        ni_results[f"ni_{m_pct:g}pct"] = {
            "pass_two_sided_95lb_alpha025": bool(lo95 > -m_pct),
            "pass_one_sided_90lb_alpha05": bool(lo90 > -m_pct),
        }

    return {
        "n_tasks": int(n_tasks),
        "n_compound_pools": len(pools),
        "min_pool_clusters": int(min_pool_clusters),
        "small_cluster_warning": bool(min_pool_clusters < 20),
        "macro_mean_rel_pct": round(macro_mean_pt, 4),
        "macro_median_rel_pct": round(macro_med_pt, 4),
        "macro_mean_rel_pct_ci95": [round(lo95, 4), round(hi95, 4)],
        "macro_mean_rel_pct_lb90": round(lo90, 4),
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped_boot),
        "n_draws_with_partial_tasks": int(n_draws_with_partial_tasks),
        "n_task_draws_dropped_total": int(n_task_draws_dropped_total),
        "valid_frac": round(n_valid / float(n_boot), 6),
        "p_two_sided": round(p_two, 6),
        "p_floor": round(p_floor, 6),
        "ni_results": ni_results,
    }


def analyze_external_overlap_train_vs_test(
    distill_smiles: list[str],
    ext_tasks: list[dict[str, Any]],
    *,
    s2_preds: dict[str, dict[str, list[float]]] | None = None,
    n_boot: int = DEFAULT_BOOT_B,
) -> dict[str, Any]:
    """Break down exact SMILES and IK14 overlap between `distill_200k` and External-11
    by train-only vs test-only vs both, and recompute metrics excluding test-overlapping molecules.
    """
    distill_raw = {str(s).strip() for s in distill_smiles if str(s).strip()}
    distill_can: set[str] = set()
    distill_ik: set[str] = set()
    for s in distill_raw:
        cs = canonical_smiles_safe(s)
        if cs is not None:
            distill_can.add(cs)
        ik = ik14_safe(s)
        if ik is not None:
            distill_ik.add(ik)

    all_raw: set[str] = set()
    tr_raw: set[str] = set()
    te_raw: set[str] = set()
    all_can: set[str] = set()
    tr_can: set[str] = set()
    te_can: set[str] = set()
    all_ik: set[str] = set()
    tr_ik: set[str] = set()
    te_ik: set[str] = set()

    per_task: list[dict[str, Any]] = []
    excl_can_scores: dict[str, dict[str, Any]] = {}
    excl_ik_scores: dict[str, dict[str, Any]] = {}
    boot_excl_can: dict[str, dict[str, Any]] = {"omni512_vs_chem": {}, "auto_vs_chem": {}, "hyb128_vs_chemhyb": {}}
    boot_excl_ik: dict[str, dict[str, Any]] = {"omni512_vs_chem": {}, "auto_vs_chem": {}, "hyb128_vs_chemhyb": {}}

    for td in ext_tasks:
        tname = str(td["name"])
        sm_tr = [str(s).strip() for s in td["smiles_train"]]
        sm_te = [str(s).strip() for s in td["smiles_test"]]
        y_te = np.asarray(td["y_test"], dtype=np.float64)
        metric = str(td["metric"])
        hib = bool(td["higher_is_better"])

        c_tr = [canonical_smiles_safe(s) for s in sm_tr]
        c_te = [canonical_smiles_safe(s) for s in sm_te]
        i_tr = [ik14_safe(s) for s in sm_tr]
        i_te = [ik14_safe(s) for s in sm_te]

        tr_raw.update(sm_tr)
        te_raw.update(sm_te)
        all_raw.update(sm_tr)
        all_raw.update(sm_te)
        tr_can.update(c for c in c_tr if c is not None)
        te_can.update(c for c in c_te if c is not None)
        all_can.update(c for c in c_tr if c is not None)
        all_can.update(c for c in c_te if c is not None)
        tr_ik.update(k for k in i_tr if k is not None)
        te_ik.update(k for k in i_te if k is not None)
        all_ik.update(k for k in i_tr if k is not None)
        all_ik.update(k for k in i_te if k is not None)

        ov_tr_can = [c is not None and c in distill_can for c in c_tr]
        ov_te_can = [c is not None and c in distill_can for c in c_te]
        ov_tr_ik = [k is not None and k in distill_ik for k in i_tr]
        ov_te_ik = [k is not None and k in distill_ik for k in i_te]

        per_task.append(
            {
                "name": tname,
                "n_train": len(sm_tr),
                "n_test": len(sm_te),
                "train_overlap_can_rows": int(sum(ov_tr_can)),
                "test_overlap_can_rows": int(sum(ov_te_can)),
                "train_overlap_ik14_rows": int(sum(ov_tr_ik)),
                "test_overlap_ik14_rows": int(sum(ov_te_ik)),
            }
        )

        if s2_preds is not None and tname in s2_preds:
            tp = s2_preds[tname]
            scaffs = [murcko_scaffold_safe(s) for s in sm_te]
            for tag, ov_mask, score_dst, boot_dst in [
                ("can", np.array(ov_te_can, dtype=bool), excl_can_scores, boot_excl_can),
                ("ik14", np.array(ov_te_ik, dtype=bool), excl_ik_scores, boot_excl_ik),
            ]:
                keep = ~ov_mask
                n_keep = int(keep.sum())
                sc_full = {}
                sc_excl = {}
                for mname, p_list in tp.items():
                    pa = np.asarray(p_list, dtype=np.float64)
                    sf = compute_metric_safe(y_te, pa, metric)
                    se = compute_metric_safe(y_te[keep], pa[keep], metric) if n_keep > 0 else float("nan")
                    sc_full[mname] = None if not math.isfinite(sf) else round(sf, 5)
                    sc_excl[mname] = None if not math.isfinite(se) else round(se, 5)
                score_dst[tname] = {
                    "n_test_full": int(len(y_te)),
                    "n_test_excluded": int(ov_mask.sum()),
                    "n_test_remaining": n_keep,
                    "scores_full": sc_full,
                    "scores_excluded": sc_excl,
                }
                if n_keep >= 4:
                    scaffs_k = [scaffs[i] for i in range(len(scaffs)) if keep[i]]
                    for ck, ma, mb in [
                        ("omni512_vs_chem", "Omni_512", "CheMeleon-2048"),
                        ("auto_vs_chem", "Omni_AutoMRL", "CheMeleon-2048"),
                        ("hyb128_vs_chemhyb", "Hyb-128", "CheM+RD/FP"),
                    ]:
                        if ma in tp and mb in tp:
                            boot_dst[ck][tname] = paired_bootstrap_exact(
                                y_te[keep],
                                np.asarray(tp[ma], dtype=np.float64)[keep],
                                np.asarray(tp[mb], dtype=np.float64)[keep],
                                metric,
                                hib,
                                groups=scaffs_k,
                                n_boot=n_boot,
                                seed=deterministic_seed_sha256(f"p0_ov_excl:{tag}:{ck}:{tname}"),
                            )

    def _split_summary(all_s: set[str], tr_s: set[str], te_s: set[str], ref_s: set[str]) -> dict[str, int]:
        ov_all = all_s & ref_s
        ov_tr = tr_s & ref_s
        ov_te = te_s & ref_s
        return {
            "n_unique_external": len(all_s),
            "n_overlap_total": len(ov_all),
            "n_overlap_train_only": len(ov_tr - ov_te),
            "n_overlap_test_only": len(ov_te - ov_tr),
            "n_overlap_both_train_and_test": len(ov_tr & ov_te),
            "n_overlap_any_test": len(ov_te),
        }

    def _agg_boot_wdl(bmap: dict[str, dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ck, tdict in bmap.items():
            if not tdict:
                continue
            ws = sum(1 for v in tdict.values() if v["status_alpha05"] == "W")
            ds = sum(1 for v in tdict.values() if v["status_alpha05"] == "D")
            ls = sum(1 for v in tdict.values() if v["status_alpha05"] == "L")
            pcts = [float(v["delta_rel_pct"]) for v in tdict.values() if v["delta_rel_pct"] is not None]
            out[ck] = {
                "n_tasks": len(tdict),
                "W": ws,
                "D": ds,
                "L": ls,
                "mean_rel_pct": round(float(np.mean(pcts)), 3) if pcts else None,
                "median_rel_pct": round(float(np.median(pcts)), 3) if pcts else None,
            }
        return out

    return {
        "n_distill_unique_raw": len(distill_raw),
        "n_distill_unique_can": len(distill_can),
        "n_distill_unique_ik14": len(distill_ik),
        "global_raw_smiles": _split_summary(all_raw, tr_raw, te_raw, distill_raw),
        "global_canonical_smiles": _split_summary(all_can, tr_can, te_can, distill_can),
        "global_ik14": _split_summary(all_ik, tr_ik, te_ik, distill_ik),
        "per_task_breakdown": per_task,
        "test_overlap_excluded_canonical": {
            "per_task_scores": excl_can_scores,
            "cluster_bootstrap_summary": _agg_boot_wdl(boot_excl_can),
            "cluster_bootstrap_per_task": boot_excl_can,
        },
        "test_overlap_excluded_ik14": {
            "per_task_scores": excl_ik_scores,
            "cluster_bootstrap_summary": _agg_boot_wdl(boot_excl_ik),
            "cluster_bootstrap_per_task": boot_excl_ik,
        },
    }


def fixed_size_retention_probe(
    Z: np.ndarray,
    n_heavy: np.ndarray,
    mw: np.ndarray,
    *,
    smiles: list[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Variance-floored RidgeCV(alphas=1e-2..1e6) size-retention probe fixing A3 P0-06 blowup.

    Evaluates 5-fold KFold (matching A3) AND optional 5-fold Murcko-scaffold CV when `smiles`
    is provided. Zero test leakage: StandardScaler variance floor and clipping are fit strictly
    inside each training fold.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    X = np.nan_to_num(np.asarray(Z, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    nh = np.asarray(n_heavy, dtype=np.float64).ravel()
    mw_a = np.asarray(mw, dtype=np.float64).ravel()
    alphas = np.logspace(-2, 6, 17)

    def _run_folds(folds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, list[float]]:
        p_h = np.zeros(len(nh), dtype=np.float64)
        p_m = np.zeros(len(mw_a), dtype=np.float64)
        chosen_alphas: list[float] = []
        for tr, va in folds:
            sc = StandardScaler().fit(X[tr])
            sc.scale_ = np.where(sc.scale_ < 1e-6, 1.0, sc.scale_)
            Xtr = np.clip(sc.transform(X[tr]), -10.0, 10.0)
            Xva = np.clip(sc.transform(X[va]), -10.0, 10.0)
            reg_h = RidgeCV(alphas=alphas).fit(Xtr, nh[tr])
            reg_m = RidgeCV(alphas=alphas).fit(Xtr, mw_a[tr])
            p_h[va] = reg_h.predict(Xva)
            p_m[va] = reg_m.predict(Xva)
            chosen_alphas.append(float(reg_h.alpha_))
        return (
            float(compute_metric_safe(nh, p_h, "r2")),
            float(compute_metric_safe(mw_a, p_m, "r2")),
            chosen_alphas,
        )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    kf_folds = [(tr, va) for tr, va in kf.split(X)]
    r2_h, r2_m, alphas_kf = _run_folds(kf_folds)

    out: dict[str, Any] = {
        "d": int(X.shape[1]),
        "n_samples": int(X.shape[0]),
        "alpha_grid_min_max": [1e-2, 1e6],
        "r2_linear_heavy": round(r2_h, 5),
        "r2_linear_mw": round(r2_m, 5),
        "chosen_alphas_heavy_kfold": [round(a, 4) for a in alphas_kf],
    }

    if smiles is not None:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(smiles):
            groups[murcko_scaffold_safe(s)].append(i)
        ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
        fids = np.full(len(smiles), -1, dtype=np.int64)
        sizes = [0] * n_splits
        for grp in ordered:
            bf = int(np.argmin(sizes))
            for i in grp:
                fids[i] = bf
            sizes[bf] += len(grp)
        sc_folds = [(np.flatnonzero(fids != f), np.flatnonzero(fids == f)) for f in range(n_splits)]
        if all(len(tr) > 0 and len(va) > 0 for tr, va in sc_folds):
            r2_hs, r2_ms, _ = _run_folds(sc_folds)
            out["r2_linear_heavy_scaffold_cv"] = round(r2_hs, 5)
            out["r2_linear_mw_scaffold_cv"] = round(r2_ms, 5)

    return out


def assert_all_finite_json(obj: Any, path: str = "$") -> None:
    """Recursively verify a JSON-serializable object contains no NaN/Inf floats."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite_json(v, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# 4. P0 Audit Builders (Manifests, Statistics, Discrepancies, Code Audit)
# ---------------------------------------------------------------------------


def build_asset_hash_manifest(repo_root: Path) -> dict[str, Any]:
    """Hash all Paper #1 primary scripts, manuscript files, and synced result JSONs,
    and explicitly record heavy assets absent from Mac checkout (WSL2-only).
    """
    tracked_lightweight = [
        "docs/paper/manuscript.tex",
        "docs/paper/esi.tex",
        "docs/paper/cover_letter_chemsci.tex",
        "docs/paper/cover_letter_chemsci.md",
        "docs/paper/references.bib",
        "scripts/exp_rev_s2_a1_external_and_mrl_cv.py",
        "scripts/exp_followup_rofe.py",
        "scripts/exp_followup_sdm_tfms.py",
        "scripts/eval_chemeleon_parity.py",
        "scripts/exp_step3_ecfp4_hybrid_75tasks.py",
        "scripts/exp_rev_s1_collinearity_generalization.py",
        "scripts/exp_rev_s1_part2_axis345.py",
        "scripts/exp_rev_a2_capacity_crowding.py",
        "scripts/exp_rev_a3_geometry_audit.py",
        "scripts/eval_readout_frontier.py",
        "scripts/exp_chembl3d_qm_water_audit.py",
        "scripts/exp_step4_physics_audit.py",
        "runs/exp_rev_s2_a1_external_mrl/s2_preds.json",
        "runs/exp_rev_s2_a1_external_mrl/s2_results.json",
        "runs/exp_rev_s2_a1_external_mrl/esi_full_86tasks_ci.json",
        "runs/exp_rev_s2_a1_external_mrl/results.json",
        "runs/exp_step3_ecfp4_hybrid_75tasks/summary.json",
        "runs/exp_step3_ecfp4_hybrid_75tasks/symmetric_comparison_summary.json",
        "runs/exp_step3_ecfp4_hybrid_75tasks/preds_symmetric_75.json",
        "runs/eval_chemeleon_parity/step1_statistical_summary.json",
        "runs/eval_chemeleon_parity/step2_jkpna512_statistical_summary.json",
        "runs/eval_chemeleon_parity/full_2x2_statistical_summary.json",
        "runs/eval_chemeleon_parity/tabpfn_results.json",
        "runs/exp_followup_rofe/results.json",
        "runs/exp_followup_sdm_tfms/results.json",
        "runs/exp_rev_s1_collinearity_gen/results.json",
        "runs/exp_rev_a2_capacity_crowding/results.json",
        "runs/exp_rev_a3_geometry/results.json",
        "runs/eval_readout_frontier/results.json",
        "runs/exp_chembl3d_qm_water_audit/results.json",
        "runs/eval_r1_collinearity/results.json",
        "runs/eval_biogen_adme/results.json",
        "runs/distill-omni-v3-jkpna512/eval_all_suites.json",
        "runs/distill-omni-v3-jkpna512/summary.json",
        "runs/distill-omni-v3-jkpna512-s42/eval_all_suites.json",
        "runs/distill-omni-v3-jkpna512-s42/summary.json",
        "runs/distill-omni-v3-jkpna512-s2026/eval_all_suites.json",
        "runs/distill-omni-v3-jkpna512-s2026/summary.json",
    ]
    heavy_wsl2_assets = [
        "data/distill_200k/smiles.txt",
        "data/distill_200k/teacher_chemeleon2048.npy",
        "data/distill_200k/teacher_minimol512.npy",
        "data/distill_200k/teacher_monroe720.npy",
        "data/distill_200k/teacher_mordred1592.npy",
        "data/benchmarks/chemeleon_mp.pt",
        "data/benchmarks/external_untouched_s2",
        "data/benchmarks/non_admet/cycpeptmpdb.csv",
        "runs/distill-omni-v3-jkpna512/export/mp.pt",
        "runs/distill-omni-v3-jkpna512-s42/export/mp.pt",
        "runs/distill-omni-v3-jkpna512-s2026/export/mp.pt",
        "runs/distill-1t-chemeleon-jkpna512/export/mp.pt",
        "runs/distill-1t-monroe-jkpna512/export/mp.pt",
        "runs/bench.duckdb",
    ]

    files_present: dict[str, dict[str, Any]] = {}
    files_missing: list[str] = []
    for rel in tracked_lightweight:
        p = repo_root / rel
        if p.exists() and p.is_file():
            files_present[rel] = {
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
        else:
            files_missing.append(rel)

    heavy_status: dict[str, dict[str, Any]] = {}
    for rel in heavy_wsl2_assets:
        p = repo_root / rel
        if p.exists():
            info: dict[str, Any] = {"present": True, "is_dir": p.is_dir()}
            if p.is_file():
                info["size_bytes"] = int(p.stat().st_size)
                if p.stat().st_size <= 100 * 1024 * 1024:
                    info["sha256"] = sha256_file(p)
            heavy_status[rel] = info
        else:
            heavy_status[rel] = {"present": False, "note": "Not materialized in this checkout (expected on WSL2 compute host)"}

    return {
        "audit_host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "n_lightweight_present": len(files_present),
        "n_lightweight_missing": len(files_missing),
        "lightweight_missing": files_missing,
        "lightweight_files": files_present,
        "heavy_assets_status": heavy_status,
    }


def build_dataset_split_manifest(repo_root: Path) -> dict[str, Any]:
    """Compile complete task manifest across Core 75, External 11, Biogen 6, and CycPeptMPDB 2."""
    esi86 = json.loads((repo_root / "runs/exp_rev_s2_a1_external_mrl/esi_full_86tasks_ci.json").read_text())
    s2r = json.loads((repo_root / "runs/exp_rev_s2_a1_external_mrl/s2_results.json").read_text())
    tab75 = json.loads((repo_root / "runs/eval_chemeleon_parity/tabpfn_results.json").read_text())
    biogen = json.loads((repo_root / "runs/eval_biogen_adme/results.json").read_text())

    core75_tasks: list[dict[str, Any]] = []
    for row in esi86["rows75"]:
        slug = row["slug"]
        tinfo = tab75.get(slug, {})
        suite = row["suite"]
        if suite.startswith("openadmet"):
            exposure = "design_informed_50k_screen"
            split_policy = "official_openadmet_blind_train_test"
        elif suite == "polaris28":
            exposure = "untouched_during_50k_screen"
            split_policy = "official_polaris_tdc_chemeleon_parity_split"
        elif suite == "moleculeace":
            exposure = "untouched_during_50k_screen"
            split_policy = "official_moleculeace_stratified_80_20_split"
        else:
            exposure = "unknown"
            split_policy = "unknown"

        core75_tasks.append(
            {
                "slug": slug,
                "suite": suite,
                "name": row["name"],
                "task_type": tinfo.get("task_type", "unknown"),
                "metric": row["metric"],
                "higher_is_better": bool(row["higher_is_better"]),
                "n_train": int(row["n_train"]),
                "n_test": int(row["n_test"]),
                "auto_mrl_dim": int(row["auto_dim"]),
                "split_policy": split_policy,
                "design_exposure": exposure,
            }
        )

    ext11_tasks: list[dict[str, Any]] = []
    for row in s2r["s2_rows"]:
        is_asap = row["suite"].startswith("asap2025")
        transform = (
            "log10(max(x, 0) + 1)"
            if row["name"] in ("ASAP_KSOL", "ASAP_HLM", "ASAP_MLM", "ASAP_MDR1-MDCKII")
            else "none"
        )
        ext11_tasks.append(
            {
                "suite": row["suite"],
                "name": row["name"],
                "task_type": row["task_type"],
                "metric": row["metric"],
                "higher_is_better": bool(row["higher_is_better"]),
                "target_transform": transform,
                "n_train": int(row["n_train"]),
                "n_test": int(row["n_test"]),
                "auto_mrl_dim": int(row["auto_mrl_dim"]),
                "split_policy": (
                    "official_2025_asap_polaris_train_test"
                    if is_asap
                    else "legacy_murcko_split_80_20_audit_required"
                ),
                "design_exposure": "retrospective_locked_external_excluded_from_initial_design",
            }
        )

    biogen_tasks_map: dict[str, dict[str, Any]] = {}
    for rec in biogen:
        t = rec["task"]
        if t not in biogen_tasks_map:
            biogen_tasks_map[t] = {
                "suite": "biogen-adme",
                "name": t,
                "task_type": rec["task_type"],
                "metric": rec["primary_metric"],
                "higher_is_better": bool(rec["higher_is_better"]),
                "n_train": int(rec["n_train"]),
                "n_test": int(rec["n_test"]),
                "split_policy": "official_biogen_adme_split",
                "design_exposure": "supplemental_benchmark",
            }

    cycpept_tasks = [
        {
            "suite": "cycpeptmpdb",
            "name": "CycPeptMPDB_Caco2",
            "task_type": "regression",
            "metric": "r2",
            "higher_is_better": True,
            "filter_rule": "Caco2.notna() & (Caco2 > -9.9)",
            "n_total_documented": 634,
            "split_policy": "5_fold_murcko_scaffold_cv",
            "design_exposure": "design_informed_50k_screen",
            "terminology_note": "Downstream TFM trains on labeled cyclic-peptide folds; NOT zero-shot property prediction (only 2D encoder pretraining lacked macrocycles).",
        },
        {
            "suite": "cycpeptmpdb",
            "name": "CycPeptMPDB_PAMPA",
            "task_type": "regression",
            "metric": "r2",
            "higher_is_better": True,
            "filter_rule": "PAMPA.notna() & (PAMPA > -9.9)",
            "split_policy": "5_fold_murcko_scaffold_cv",
            "design_exposure": "supplemental_benchmark",
        },
    ]

    suite_counts: dict[str, int] = defaultdict(int)
    for t in core75_tasks:
        suite_counts[f"core_{t['suite']}"] += 1
    for t in ext11_tasks:
        suite_counts[f"ext_{t['suite']}"] += 1

    return {
        "counts": {
            "core75_total": len(core75_tasks),
            "external11_total": len(ext11_tasks),
            "combined_86_total": len(core75_tasks) + len(ext11_tasks),
            "biogen_total": len(biogen_tasks_map),
            "cycpeptmpdb_total": len(cycpept_tasks),
            "by_suite": dict(sorted(suite_counts.items())),
        },
        "s2_exact_distill200k_overlap_reported": int(s2r["s2_exact_distill200k_overlap"]),
        "s2_unique_molecules_reported": 4121,
        "core75": core75_tasks,
        "external11": ext11_tasks,
        "biogen": [biogen_tasks_map[k] for k in sorted(biogen_tasks_map)],
        "cycpeptmpdb": cycpept_tasks,
    }


def audit_code_and_leakage(repo_root: Path) -> dict[str, Any]:
    """Static inspection of Paper #1 evaluation scripts for split, bootstrap, and preprocessing risks."""
    s2_src = (repo_root / "scripts/exp_rev_s2_a1_external_and_mrl_cv.py").read_text()
    hyb_src = (repo_root / "scripts/exp_step3_ecfp4_hybrid_75tasks.py").read_text()
    a3_src = (repo_root / "scripts/exp_rev_a3_geometry_audit.py").read_text()
    rofe_src = (repo_root / "scripts/exp_followup_rofe.py").read_text()
    s1_src = (repo_root / "scripts/exp_rev_s1_collinearity_generalization.py").read_text()

    # Check if 4 TDC datasets are locally cached to run live fallback audit
    tdc_live_audit: dict[str, Any] = {}
    tdc_dir = repo_root / "data/benchmarks/external_untouched_s2"
    tdc_names = ["TDC_HIA_Hou", "TDC_Skin_Reaction", "TDC_Carcinogens_Lagunin", "TDC_ClinTox"]
    if tdc_dir.exists():
        import pandas as pd

        for tname in tdc_names:
            p = tdc_dir / f"{tname}.tab"
            if p.exists():
                df = pd.read_csv(p, sep="\t")
                sm_all, y_all = [], []
                for s, v in zip(df["Drug"], df["Y"], strict=True):
                    cs = canonical_smiles_safe(s)
                    if cs is not None and np.isfinite(v):
                        sm_all.append(cs)
                        y_all.append(float(v))
                y_arr = np.array(y_all, dtype=np.float32)
                leg = legacy_murcko_split_80_20(sm_all, y_arr)
                grp = murcko_split_80_20_grouped(sm_all, y_arr)
                tdc_live_audit[tname] = {
                    "legacy_fallback_triggered": leg["fallback_triggered"],
                    "legacy_n_moved_rows": leg["n_moved_rows"],
                    "legacy_n_split_scaffolds": leg["n_split_scaffolds"],
                    "legacy_n_acyclic": leg["n_acyclic_rows"],
                    "grouped_fallback_triggered": grp["fallback_triggered"],
                    "grouped_n_moved_groups": grp["n_moved_groups"],
                    "grouped_n_split_scaffolds": grp["n_split_scaffolds"],
                    "grouped_feasible": grp["feasible"],
                }
    else:
        tdc_live_audit["status"] = "pending_wsl2_data_materialization"
        tdc_live_audit["required_path"] = "data/benchmarks/external_untouched_s2/TDC_*.tab"

    return {
        "murcko_split_80_20_inspection": {
            "script": "scripts/exp_rev_s2_a1_external_and_mrl_cv.py",
            "has_row_level_fallback": "tr_idx.remove(i)" in s2_src and "te_idx.append(i)" in s2_src,
            "acyclic_fallback_policy": "maps empty Murcko scaffold to raw SMILES string (`groups[sc if sc else s]`)",
            "risk": "If fallback triggers on imbalanced binary TDC tasks, individual rows are moved from train to test, potentially splitting a Murcko scaffold group across train and test.",
            "remediation": "Use `murcko_split_80_20_grouped` (whole-group swaps) and run live audit on the 4 TDC datasets on WSL2; report both legacy and grouped splits if fallback fired.",
            "live_tdc_audit": tdc_live_audit,
        },
        "paired_bootstrap_inspection": {
            "script": "scripts/exp_step3_ecfp4_hybrid_75tasks.py",
            "zero_fills_invalid_classification_draws": "diffs[b] = 0.0" in hyb_src,
            "risk": "Setting `diffs[b] = 0.0` on single-class AUROC/PR-AUC draws artificially shrinks bootstrap variance and biases percentile CIs toward zero.",
            "resample_unit": "molecule-level only (ignores shared chemical series / Murcko scaffold clusters)",
            "p_value_floor_issue": "Percentile CI check only or raw `p=0.0` possible without `2/(B+1)` floor.",
            "remediation": "Use `paired_bootstrap_exact` (`B=5000`, explicit `n_dropped_boot`, Phipson-Smyth floor `2/(B_valid+1)`, paired scaffold cluster bootstrap alongside molecule bootstrap).",
        },
        "preprocessing_leakage_inspection": {
            "auto_mrl_inner_cv_train_only": "_inner_cv_select_dim(" in s2_src and "Z_omni_ext[tri]" in s2_src,
            "rofe_pca_train_only": "pca.fit_transform(X_tr" in rofe_src and "pca.transform(X_te" in rofe_src,
            "rofe_small_n_width_truncation": "k = min(d, X_tr.shape[0] - 1, X_tr.shape[1])" in rofe_src,
            "rofe_small_n_note": "On External-11 tasks with N_train <= 512 (ASAP_LogD=352, KSOL=365, HLM=301, MLM=303, MDR1=425, TDC_HIA=462, Skin=323, Carcinogens=212), train-fit PCA-512/RoFE-512 actually truncates to effective width k = N_train - 1 < 512! Pretraining 190k-fit PCA/RoFE-512 in P2 (#14) resolves this effective-width confound.",
            "ecfp_svd_train_only": "TruncatedSVD(n_components=" in s2_src and ".fit(Z_ecfp_ext[tri])" in s2_src,
            "s1_lincomb_train_only_std": "mu_s = S_tr_raw.mean(" in s1_src and "S_te = (S_te_raw - mu_s) / std_s" in s1_src,
            "s1_clip_caveat": "MI invariance I([Z, X_add]; Y) = I(Z; Y) holds at construction prior to [-10, 10] clipping and internal TFM preprocessing.",
        },
        "geometry_a3_ridge_artifact": {
            "script": "scripts/exp_rev_a3_geometry_audit.py",
            "alpha_grid": "np.logspace(-2, 4, 13)" if "np.logspace(-2, 4, 13)" in a3_src else "other",
            "issue": "On CheMeleon-2048 (d=2048 > N_fold~1198) with StandardScaler on near-constant features (no variance floor on sc.scale_), RidgeCV produces r2_linear_heavy = -647.5006, which distorts the 11-encoder Spearman rank correlation for r2_linear_heavy.",
        },
        "teacher_pretraining_overlap_scope": {
            "student_200k_overlap_documented": {
                "ExpansionRx_ik14": "0.00%",
                "PXR_ik14": "0.00%",
                "CycPeptMPDB_ik14": "0.00%",
                "CYP_ik14": "0.80%",
                "MoleculeACE_ik14": "0.92%",
                "External11_exact_smiles": "25/4121 (0.61%)",
            },
            "caveat": "Zero-leakage applies to the 200k unlabeled PubChem student distillation corpus where audited; upstream pretraining corpora of frozen teachers (CheMeleon 1M PubChem, MiniMol 1.5M/bioassays, Monroe 3D corpus) have unknown exact overlap with downstream bioassays and must not be claimed zero-leak.",
        },
    }


def build_statistics_and_discrepancies(repo_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit all primary JSONs against manuscript/ESI claims and quantify every discrepancy."""
    esi86 = json.loads((repo_root / "runs/exp_rev_s2_a1_external_mrl/esi_full_86tasks_ci.json").read_text())
    s2a1 = json.loads((repo_root / "runs/exp_rev_s2_a1_external_mrl/results.json").read_text())
    sym75 = json.loads((repo_root / "runs/exp_step3_ecfp4_hybrid_75tasks/symmetric_comparison_summary.json").read_text())
    rofe = json.loads((repo_root / "runs/exp_followup_rofe/results.json").read_text())
    sdm = json.loads((repo_root / "runs/exp_followup_sdm_tfms/results.json").read_text())
    s1 = json.loads((repo_root / "runs/exp_rev_s1_collinearity_gen/results.json").read_text())
    a2 = json.loads((repo_root / "runs/exp_rev_a2_capacity_crowding/results.json").read_text())
    a3 = json.loads((repo_root / "runs/exp_rev_a3_geometry/results.json").read_text())
    r1_collin = json.loads((repo_root / "runs/eval_r1_collinearity/results.json").read_text())

    # 1. Three-seed Baby-Omni reproducibility & CV audit
    seed_dirs = [
        ("1701", "distill-omni-v3-jkpna512"),
        ("42", "distill-omni-v3-jkpna512-s42"),
        ("2026", "distill-omni-v3-jkpna512-s2026"),
    ]
    seed_metrics: dict[str, list[float]] = defaultdict(list)
    seed_runtime: dict[str, dict[str, Any]] = {}
    for sname, sdir in seed_dirs:
        ev = json.loads((repo_root / "runs" / sdir / "eval_all_suites.json").read_text())
        sm = json.loads((repo_root / "runs" / sdir / "summary.json").read_text())
        seed_runtime[sname] = {
            "wall_s": round(float(sm["wall_s"]), 2),
            "wall_min": round(float(sm["wall_s"]) / 60.0, 2),
            "mol_per_s": float(ev["mol_per_s"]),
            "rankme_full": float(ev["rankme_full"]),
            "bro5_ro5_norm_ratio": float(ev["bro5_ro5_norm_ratio"]),
            "n_total_params": int(ev["n_total_params"]),
        }
        s512 = ev["slices"]["512"]
        for k, v in s512.items():
            if isinstance(v, (int, float)) and k != "dim":
                seed_metrics[k].append(float(v))

    three_seed_cv_table: dict[str, dict[str, Any]] = {}
    cv_exceeding_07: list[dict[str, Any]] = []
    for k, arr in sorted(seed_metrics.items()):
        if len(arr) != 3:
            continue
        m = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        cv_pct = abs(sd / m) * 100.0 if abs(m) > 1e-12 else 0.0
        rec = {
            "values_1701_42_2026": [round(x, 4) for x in arr],
            "mean": round(m, 4),
            "sd_ddof1": round(sd, 4),
            "cv_pct": round(cv_pct, 2),
            "below_0_7_pct": bool(cv_pct < 0.7),
        }
        three_seed_cv_table[k] = rec
        if cv_pct >= 0.7:
            cv_exceeding_07.append({"metric": k, "mean": rec["mean"], "sd": rec["sd_ddof1"], "cv_pct": rec["cv_pct"]})

    # 2. ExpansionRx MA-RAE reconciliation across scripts/JSONs
    exprx_sources = {
        "eval_all_suites_3seed_mean": three_seed_cv_table["exp_rae"]["mean"],
        "eval_all_suites_s1701": three_seed_cv_table["exp_rae"]["values_1701_42_2026"][0],
        "exp_rev_a3_geometry_full": a3["rows_full"][-2]["perf_full"]["openadmet-expansionrx"],
        "exp_followup_rofe": rofe["expansionrx"]["summary_ma_rae"]["Omni_v3_512"],
        "exp_rev_s2_a1_summary": s2a1["a1_summary"]["expansionrx_9_mean_rae"]["s_512"],
        "exp_rev_s2_a1_auto_mrl": s2a1["a1_summary"]["expansionrx_9_mean_rae"]["s_auto"],
        "exp_followup_sdm_kumo_omni512": (
            sdm["kumo-large"].get("bench_expansionrx", {}).get("Omni_512")
            if isinstance(sdm["kumo-large"].get("bench_expansionrx"), dict)
            else None
        ),
    }

    # 3. Hyb-128 vs CheM+RD/FP W/D/L discrepancy (28/46/1 vs 27/46/2)
    sym_hyb = sym75["omni_v3_128d_plus_ecfp4_rdkit vs chemeleon_2048_plus_ecfp4_rdkit"]
    esi_hyb = esi86["suite_summary_75"]["hyb128_vs_chemhyb"]
    borderline_hyb_tasks = []
    for row in esi86["rows75"]:
        h = row["hyb128_vs_chemhyb"]
        # Tasks where CI is close to 0 or where sig=='L'
        if h["sig"] == "L" or (h["ci_lo"] <= 0.5 and h["ci_hi"] >= -0.5 and (h["ci_lo"] > -1.0 or h["ci_hi"] < 1.0)):
            borderline_hyb_tasks.append(
                {
                    "slug": row["slug"],
                    "suite": row["suite"],
                    "pct": h["pct"],
                    "ci_lo": h["ci_lo"],
                    "ci_hi": h["ci_hi"],
                    "sig_1000boot": h["sig"],
                }
            )

    # 4. External-11 small-N PCA effective width audit
    ext11_effective_width = []
    for row in s2a1["s2_rows"]:
        n_tr = int(row["n_train"])
        eff_pca512 = min(512, n_tr - 1)
        ext11_effective_width.append(
            {
                "name": row["name"],
                "n_train": n_tr,
                "n_test": int(row["n_test"]),
                "effective_train_pca512_dim": eff_pca512,
                "truncated_below_512": bool(eff_pca512 < 512),
            }
        )

    # 5. A3 Geometry 11-encoder Spearman sensitivity (with vs without CheMeleon-2048 outlier r2_linear_heavy=-647.5)
    rows_full = a3["rows_full"]
    exp_vals = [r["perf_full"]["openadmet-expansionrx"] for r in rows_full]
    caco_vals = [r["perf_full"]["cycpept_caco2_r2"] for r in rows_full]
    r2_heavy_all = [r["geom_full"]["r2_linear_heavy"] for r in rows_full]
    mean_r_all = [r["geom_full"]["mean_abs_r"] for r in rows_full]
    rankme_all = [r["geom_full"]["rankme"] for r in rows_full]
    rankme_frac_all = [r["geom_full"]["rankme_frac"] for r in rows_full]
    recon_4t_all = [r["recon_full"]["recon_mean4"] for r in rows_full]
    recon_mo_all = [r["recon_full"]["recon_monroe"] for r in rows_full]

    # Sensitivity dropping CheMeleon-2048 (index 0) where r2_linear_heavy=-647.5006
    no_chem_idx = [i for i, r in enumerate(rows_full) if r["name"] != "CheMeleon-2048"]
    a3_sensitivity = {
        "n_full_encoders": len(rows_full),
        "chemeleon_r2_linear_heavy_outlier": rows_full[0]["geom_full"]["r2_linear_heavy"],
        "chemeleon_mean_abs_r_counterexample": rows_full[0]["geom_full"]["mean_abs_r"],
        "omni_mean_abs_r": rows_full[-2]["geom_full"]["mean_abs_r"],
        "spearman_vs_exprx_all11": {
            "r2_linear_heavy": round(float(spearmanr(r2_heavy_all, exp_vals).statistic), 4),
            "mean_abs_r": round(float(spearmanr(mean_r_all, exp_vals).statistic), 4),
            "rankme": round(float(spearmanr(rankme_all, exp_vals).statistic), 4),
            "rankme_frac": round(float(spearmanr(rankme_frac_all, exp_vals).statistic), 4),
            "recon_monroe": round(float(spearmanr(recon_mo_all, exp_vals).statistic), 4),
            "recon_4t": round(float(spearmanr(recon_4t_all, exp_vals).statistic), 4),
        },
        "spearman_vs_exprx_no_chemeleon_n10": {
            "r2_linear_heavy": round(
                float(spearmanr([r2_heavy_all[i] for i in no_chem_idx], [exp_vals[i] for i in no_chem_idx]).statistic), 4
            ),
            "mean_abs_r": round(
                float(spearmanr([mean_r_all[i] for i in no_chem_idx], [exp_vals[i] for i in no_chem_idx]).statistic), 4
            ),
            "rankme": round(
                float(spearmanr([rankme_all[i] for i in no_chem_idx], [exp_vals[i] for i in no_chem_idx]).statistic), 4
            ),
            "rankme_frac": round(
                float(spearmanr([rankme_frac_all[i] for i in no_chem_idx], [exp_vals[i] for i in no_chem_idx]).statistic), 4
            ),
            "recon_monroe": round(
                float(spearmanr([recon_mo_all[i] for i in no_chem_idx], [exp_vals[i] for i in no_chem_idx]).statistic), 4
            ),
            "recon_4t": round(
                float(spearmanr([recon_4t_all[i] for i in no_chem_idx], [exp_vals[i] for i in no_chem_idx]).statistic), 4
            ),
        },
        "spearman_vs_caco2_all11": {
            "r2_linear_heavy": round(float(spearmanr(r2_heavy_all, caco_vals).statistic), 4),
            "recon_4t": round(float(spearmanr(recon_4t_all, caco_vals).statistic), 4),
        },
        "spearman_vs_caco2_no_chemeleon_n10": {
            "r2_linear_heavy": round(
                float(spearmanr([r2_heavy_all[i] for i in no_chem_idx], [caco_vals[i] for i in no_chem_idx]).statistic), 4
            ),
            "recon_4t": round(
                float(spearmanr([recon_4t_all[i] for i in no_chem_idx], [caco_vals[i] for i in no_chem_idx]).statistic), 4
            ),
        },
        "1t_chemeleon_jkpna_caco2_r2": next(
            r["perf_full"]["cycpept_caco2_r2"] for r in rows_full if r["name"] == "1T_CheMeleon_JKPNA512"
        ),
        "omni_v3_jkpna_caco2_r2": next(
            r["perf_full"]["cycpept_caco2_r2"] for r in rows_full if r["name"] == "Omni_v3_JKPNA512"
        ),
        "4t_mean_relu_caco2_r2": next(
            r["perf_full"]["cycpept_caco2_r2"] for r in rows_full if r["name"] == "4T_Mean_ReLU_512"
        ),
    }

    # 6. A2 Capacity crowding single-seed interaction summary
    a2_arms = a2["arms"]
    d256_full = a2_arms["W256_QM12"]["admet_full"]["openadmet-expansionrx"] - a2_arms["W256_Ctrl"]["admet_full"]["openadmet-expansionrx"]
    d512_full = a2_arms["W512_QM12"]["admet_full"]["openadmet-expansionrx"] - a2_arms["W512_Ctrl"]["admet_full"]["openadmet-expansionrx"]
    d1024_full = a2_arms["W1024_QM12"]["admet_full"]["openadmet-expansionrx"] - a2_arms["W1024_Ctrl"]["admet_full"]["openadmet-expansionrx"]
    d1024_256 = a2_arms["W1024_QM12"]["admet_256"]["openadmet-expansionrx"] - a2_arms["W1024_Ctrl"]["admet_256"]["openadmet-expansionrx"]
    a2_audit = {
        "n_training_seeds": 1,
        "seed": 1701,
        "delta_256_full": round(d256_full, 4),
        "delta_512_full": round(d512_full, 4),
        "delta_1024_full": round(d1024_full, 4),
        "delta_1024_prefix256": round(d1024_256, 4),
        "interaction_256_minus_1024_full": round(d256_full - d1024_full, 4),
        "interaction_256_minus_1024_prefix256": round(d256_full - d1024_256, 4),
        "caveat": "Single training seed (1701); bootstrap CIs in existing ESI Table S11 capture test-molecule resampling variance only, NOT training-seed variance.",
    }

    # 7. Per-task 86-task summary from esi_full_86tasks_ci.json
    rows86 = esi86["rows75"] + esi86["rows11"]
    omni_pcts_86 = [r["omni512_vs_chem"]["pct"] for r in rows86]
    omni_sigs_86 = [r["omni512_vs_chem"]["sig"] for r in rows86]
    auto_sigs_86 = [r["auto_vs_chem"]["sig"] for r in rows86]
    hyb_sigs_86 = [r["hyb128_vs_chemhyb"]["sig"] for r in rows86]

    stats_out = {
        "combined_86_from_esi_json": {
            "n_tasks": len(rows86),
            "omni512_vs_chem": {
                "W": omni_sigs_86.count("W"),
                "D": omni_sigs_86.count("D"),
                "L": omni_sigs_86.count("L"),
                "median_pct": round(float(np.median(omni_pcts_86)), 2),
                "mean_pct": round(float(np.mean(omni_pcts_86)), 2),
                "iqr_pct": [round(float(np.percentile(omni_pcts_86, 25)), 2), round(float(np.percentile(omni_pcts_86, 75)), 2)],
            },
            "auto_mrl_vs_chem": {
                "W": auto_sigs_86.count("W"),
                "D": auto_sigs_86.count("D"),
                "L": auto_sigs_86.count("L"),
            },
            "hyb128_vs_chemhyb_1000boot_esi": {
                "W": hyb_sigs_86.count("W"),
                "D": hyb_sigs_86.count("D"),
                "L": hyb_sigs_86.count("L"),
            },
        },
        "three_seed_runtime_and_throughput": seed_runtime,
        "three_seed_reproducibility_cv": three_seed_cv_table,
        "three_seed_metrics_with_cv_ge_0_7pct": cv_exceeding_07,
        "expansionrx_ma_rae_across_sources": exprx_sources,
        "hyb128_wdl_comparison": {
            "symmetric_summary_2000boot_core75": sym_hyb["ALL_75"],
            "esi_json_1000boot_core75": esi_hyb["all75"],
            "borderline_tasks": borderline_hyb_tasks,
        },
        "external11_train_pca512_truncation_audit": ext11_effective_width,
        "a3_geometry_sensitivity": a3_sensitivity,
        "a2_capacity_crowding_audit": a2_audit,
        "whitening_counterexamples_from_eval_r1": r1_collin.get("part2_whitening", {}),
        "rofe_single_seed_vs_ensemble_ext11": {
            "Omni_512_vs_RoFE_512_s1": rofe["external_11"]["wdl"]["Omni_512 vs RoFE-512_s1"],
            "Omni_512_vs_RoFE_512_ens3": rofe["external_11"]["wdl"]["Omni_512 vs RoFE-512_ens3"],
        },
        "s1_collinearity_omni64_tabpfn_summary": s1["axis1_molecular_encoders"]["Omni_v3_64"],
    }

    # Compile structured discrepancy ledger (P0-01 .. P0-12)
    discrepancies: list[dict[str, Any]] = [
        {
            "id": "P0-01",
            "severity": "HIGH",
            "category": "numerical_contradiction",
            "location": "manuscript.tex §2.2 (line 77) vs ESI Table S8 & eval_all_suites.json",
            "manuscript_claim": "3-seed reproducibility confirms CV < 0.7%",
            "verified_reality": (
                f"Across 3 independent seeds (1701, 42, 2026; ddof=1), {len(cv_exceeding_07)}/{len(three_seed_cv_table)} "
                f"metrics exceed 0.7% CV, including ExpansionRx RAE = 0.6502 +/- 0.0074 (CV = 1.14%), Biogen MAE (1.05%), "
                f"CYP TDI PR-AUC (1.41%), and CycPeptMPDB PAMPA R2 (2.52%). Only "
                f"{len(three_seed_cv_table) - len(cv_exceeding_07)}/{len(three_seed_cv_table)} metrics "
                f"(RankMe 0.08%, ExpRx Spearman 0.08%, MACE Cliff RMSE 0.18%, MACE RMSE 0.19%, CYP Inh MAE 0.31%, "
                f"PXR MAE 0.49%, Caco-2 R2 0.54%, Biogen Spearman 0.60%) are < 0.7%."
            ),
            "required_action": "Replace blanket 'CV < 0.7%' with exact per-metric CV range (e.g. '0.1–1.4% across ADMET endpoints, 1.14% on ExpansionRx RAE, 2.52% on bRo5 PAMPA R2').",
        },
        {
            "id": "P0-02",
            "severity": "HIGH",
            "category": "code_split_bug_risk",
            "location": "scripts/exp_rev_s2_a1_external_and_mrl_cv.py::_murcko_split_80_20",
            "manuscript_claim": "deterministic 80/20 Murcko-scaffold splits for the 4 external TDC classification tasks",
            "verified_reality": (
                "`_murcko_split_80_20` contains a row-level class-imbalance fallback (`tr_idx.remove(i); te_idx.append(i)`) "
                "that moves individual molecules rather than whole scaffold groups if test has <2 classes, and maps empty acyclic "
                "scaffolds to raw SMILES. Must be checked live on WSL2 against the 4 TDC datasets (`HIA_Hou`, `Skin_Reaction`, "
                "`Carcinogens_Lagunin`, `ClinTox`)."
            ),
            "required_action": "Run live check on WSL2; if fallback fired on any TDC task, evaluate all models on whole-group `murcko_split_80_20_grouped` alongside legacy split table.",
        },
        {
            "id": "P0-03",
            "severity": "HIGH",
            "category": "statistical_methodology",
            "location": "scripts/exp_step3_ecfp4_hybrid_75tasks.py::_paired_bootstrap & manuscript/ESI tables",
            "manuscript_claim": "Paired molecule-level bootstrap (alpha = 0.05) across 86 tasks; Hyb-128 vs CheM+RD/FP = 28/46/1 (Table 1, Table S13) vs 27/46/2 (Table S14).",
            "verified_reality": (
                "(1) Legacy `_paired_bootstrap` sets `diffs[b] = 0.0` on single-class AUROC/PR-AUC draws, biasing percentile CIs. "
                "(2) Resample counts vary across tables (1,000 in `esi_full_86tasks_ci.json` -> 27/46/2 vs 2,000 in `symmetric_comparison_summary.json` -> 28/46/1). "
                "(3) Only molecule-level bootstrap is reported; scaffold/chemical-series cluster bootstrap, Holm family control, BH-FDR q=0.05, and nonzero p-value floor `2/(B+1)` are missing."
            ),
            "required_action": "Standardize on `B=5,000` paired bootstrap (molecule + scaffold cluster sensitivity, explicit dropped-draw counts, floor `2/(B_valid+1)`, pre-specified Holm + BH-FDR q=0.05) and synchronize Table 1 / S13 / S14.",
        },
        {
            "id": "P0-04",
            "severity": "MEDIUM",
            "category": "numerical_setting_drift",
            "location": "manuscript.tex, esi.tex, Fig. 2a, Fig. 4c, Tables S5, S7, S8",
            "manuscript_claim": "Baby-Omni [:512] ExpansionRx MA-RAE appears as 0.6502, 0.6509, 0.6518, 0.6536, 0.6537, 0.6539, and 0.6541 across sections.",
            "verified_reality": (
                "Values arise from distinct evaluation runs/configs: 0.6502 (3-seed mean in `eval_all_suites`), 0.6518 (seed 1701 `eval_all_suites`), "
                "0.6509 (`exp_rev_a3_geometry`), 0.6537 (`exp_followup_rofe`), 0.6539 (`exp_rev_s2_a1` / `tabpfn_results.json`), "
                "0.6536/0.6541 (residual-calibration run). Differences (~0.003 RAE) reflect TabPFN evaluator/scaler/seed settings."
            ),
            "required_action": "Lock one canonical primary evaluation protocol (explicitly declaring seed, scaler, clip, and n_estimators) for main tables/figures and document run-specific differences in ESI provenance table.",
        },
        {
            "id": "P0-05",
            "severity": "MEDIUM",
            "category": "numerical_setting_drift",
            "location": "ESI Table S7 vs Table S8 (`RankMe`) and manuscript §2.2 vs `eval_all_suites.json` (`bRo5/Ro5 norm ratio`)",
            "manuscript_claim": "Baby-Omni RankMe = 253.3 (Table S7) vs 312.9 (Table S8); bRo5/Ro5 norm ratio = 1.33 (manuscript §2.2) vs 1.05 (`eval_all_suites.json`).",
            "verified_reality": (
                "Table S7 (`exp_rev_a3_geometry`) computes RankMe (253.3) and bRo5/Ro5 ratio (1.334) on ExpansionRx (Ro5) vs CycPeptMPDB Caco-2 (bRo5), "
                "whereas Table S8 (`eval_all_suites.json`) computes RankMe (312.9) on PubChem 10k val and bRo5/Ro5 ratio (1.05) on a different Ro5 reference pool."
            ),
            "required_action": "State the exact molecular evaluation pool alongside every reported RankMe and bRo5/Ro5 norm ratio.",
        },
        {
            "id": "P0-06",
            "severity": "HIGH",
            "category": "statistical_artifact",
            "location": "ESI Table S7 & Fig. 3b (`r2_linear_heavy` for CheMeleon-2048)",
            "manuscript_claim": "CheMeleon-2048 `R^2(N_heavy) < 0†`; 11-encoder Spearman correlation `rho = +0.69` between size retention and ExpansionRx accuracy.",
            "verified_reality": (
                "In `exp_rev_a3_geometry_audit.py`, `CheMeleon-2048` (d=2048 > N_fold~1198) had unguarded `StandardScaler` + `RidgeCV(alphas=1e-2..1e4)`, "
                "causing numerical blow-up `r2_linear_heavy = -647.5006`. Removing CheMeleon-2048 changes 10-encoder Spearman vs ExpansionRx from "
                f"{a3_sensitivity['spearman_vs_exprx_all11']['r2_linear_heavy']} to {a3_sensitivity['spearman_vs_exprx_no_chemeleon_n10']['r2_linear_heavy']} "
                f"and vs Caco-2 from {a3_sensitivity['spearman_vs_caco2_all11']['r2_linear_heavy']} to {a3_sensitivity['spearman_vs_caco2_no_chemeleon_n10']['r2_linear_heavy']}."
            ),
            "required_action": "Fix `StandardScaler` variance floor + extended Ridge alpha grid on WSL2 (or report the n=10 sensitivity alongside), and never interpret n=11 observational Spearman as causal.",
        },
        {
            "id": "P0-07",
            "severity": "MEDIUM",
            "category": "confounder_and_counterexample",
            "location": "manuscript §2.1–2.2, ESI Table S5, Table S6, Table S7",
            "manuscript_claim": "RoFE-512 vs Baby-Omni[:512] on External-11; low pairwise correlation and covariance regularization drive accuracy.",
            "verified_reality": (
                "(1) On 8/11 External-11 tasks, `N_train <= 512` (down to 212 on Carcinogens), so train-fit `PCA-512`/`RoFE-512` silently truncates to `k = N_train - 1 < 512` (resolved by 190k-unlabeled-fit PCA/RoFE in P2 #14). "
                "(2) Counterexamples exist in primary JSONs: CheMeleon-2048 has LOWER mean `|r|` (0.0902) than Baby-Omni (0.1403); 50k `w_cov=0` (0.6560) matches/edges full loss (0.6564); "
                "`1T_CheMeleon_JKPNA512` achieves Caco-2 R2=0.5759 vs `Baby-Omni` 0.5763; `eval_r1_collinearity` shows 64d PCA (0.6670) slightly beats raw (0.6741). "
                "(3) 'RoFE remains bounded by single-teacher limits' is an empirical observation on CheMeleon-only RoFE, NOT a mathematical impossibility theorem."
            ),
            "required_action": "Disclose all counterexamples candidly; test 4-teacher matched-d PCA/RoFE/AE in P2 (#14) and size-only/Mean+size controls in P4-A (#16).",
        },
        {
            "id": "P0-08",
            "severity": "MEDIUM",
            "category": "compute_accounting",
            "location": "manuscript §2.2, §2.3, §4.2 & Cover Letter (`~14 min`, `14,242 mol/s`, `>500x`, `4.7x`)",
            "manuscript_claim": "~14 min training on one RTX 5080; 14,242 mol/s; >500x faster than 3D Monroe; 4.7x faster TFM runtime on L4.",
            "verified_reality": (
                "Verified student-only distillation wall times: 845.8s (14.1m, s1701), 824.0s (13.7m, s42), 851.2s (14.2m, s2026); throughput: 14,242 / 14,749 / 14,642 mol/s. "
                "Crucially, ~14 min EXCLUDES one-time offline teacher extraction across 200k molecules, ETKDGv3+MMFF94s 3D conformer generation for Monroe, and upstream teacher pretraining."
            ),
            "required_action": "Explicitly label ~14 min as 'student-only offline distillation (excluding one-time teacher feature extraction and upstream teacher pretraining)' and provide a unified compute/VRAM table in P2 (#14).",
        },
        {
            "id": "P0-09",
            "severity": "HIGH",
            "category": "claim_gap_title_evidence",
            "location": "Title, Abstract, Introduction (`data-efficient molecular property prediction`)",
            "manuscript_claim": "Designing compact representations for data-efficient molecular property prediction with tabular foundation models.",
            "verified_reality": (
                "Existing N x rho experiment (`Fig. 2d`) only measures how the synthetic collinearity penalty scales with N, NOT whether Baby-Omni reaches target accuracy with fewer experimental labels than CheMeleon-2048 or matched 4T baselines."
            ),
            "required_action": "Directly measure fixed-test label-efficiency learning curves (N=32..1024, full) in P3 (#15); weaken 'data-efficient' in title/abstract if low-N gains are absent or narrow.",
        },
        {
            "id": "P0-10",
            "severity": "HIGH",
            "category": "causal_identification",
            "location": "manuscript §2.1 & Fig. 2 (`TFM collinearity sensitivity`)",
            "manuscript_claim": "Controlled interventions show imperfect correlation impairs TFMs at constant I(X;Y).",
            "verified_reality": (
                "Existing d=64 -> 256 append intervention increases feature width 4x simultaneously with injecting correlated columns, and applies [-10, 10] clipping after construction. "
                "Also, `rho` is the Gaussian mixing parameter, distinct from realized empirical pairwise correlation `r`."
            ),
            "required_action": "Execute fixed-d invertible geometric intervention (`A_s = I + sU`), oracle `A_s^{-1}` undo, orthogonal/scale/spectrum controls, and train-only decorrelation rescue in P1 (#13); report realized empirical `|r|` separately from `rho`.",
        },
        {
            "id": "P0-11",
            "severity": "MEDIUM",
            "category": "single_seed_limitation",
            "location": "manuscript §2.4, Table 2, Fig. 5b, ESI Tables S10–S11 (`ChEMBL3D width-scaling`)",
            "manuscript_claim": "Controlled 100k width-scaling experiment (256d/512d/1024d) reverses ADMET degradation at 512d/1024d.",
            "verified_reality": (
                "All 6 width-scaling arms used a single training seed (1701); reported paired bootstrap p-values (`p < 5e-4`) quantify test-set molecule resampling variability ONLY, not training-seed reproducibility. "
                "Furthermore, the 100k corpus masks 3/4 teachers on the 50k ChEMBL3D half, which is a different regime from the 240k production recipe."
            ),
            "required_action": "Replicate 256d and 1024d with 2 additional seeds (42, 2026) in P4-B (#16) if GPU budget allows, OR keep single-seed result transparently downgraded to an observational hypothesis.",
        },
        {
            "id": "P0-12",
            "severity": "LOW",
            "category": "terminology_and_literature_scope",
            "location": "manuscript §1, §2.1, §2.2, §4.3",
            "manuscript_claim": "(1) External-11 described as 'excluded from model selection'; (2) CycPeptMPDB transfer; (3) TSA citation for column collinearity.",
            "verified_reality": (
                "(1) External-11 was excluded from initial design, but is now ALREADY OBSERVED; all subsequent evaluations on External-11 are retrospective locked evaluations (not new blind tests). "
                "(2) CycPeptMPDB downstream TFM uses labeled cyclic-peptide train folds (never call 'zero-shot property prediction'). "
                "(3) Prabakaran et al. (TSA) analyzes row/context softmax attention, not direct proof of column collinearity; Hu & Ghelichi addresses noise immunity; Monroe pioneered embedding decorrelation for TabPFN; RoFE introduced Haar-rotated PCA."
            ),
            "required_action": "Enforce exact terminology across manuscript, ESI, and cover letter; cite Monroe/RoFE/Hu & Ghelichi/TSA with precise distinction from our contribution.",
        },
    ]

    discrepancy_report = {
        "n_discrepancies": len(discrepancies),
        "by_severity": {
            sev: sum(1 for d in discrepancies if d["severity"] == sev)
            for sev in ("HIGH", "MEDIUM", "LOW")
        },
        "items": discrepancies,
    }
    return stats_out, discrepancy_report


def render_discrepancy_markdown(report: dict[str, Any], stats: dict[str, Any]) -> str:
    """Render human-readable Markdown numerical & methodological discrepancy report."""
    lines = [
        "# Paper #1 (Chemical Science) — P0 Numerical & Methodological Discrepancy Report (Issue #12)",
        "",
        f"- **Total findings**: {report['n_discrepancies']} "
        f"(HIGH: {report['by_severity']['HIGH']}, MEDIUM: {report['by_severity']['MEDIUM']}, LOW: {report['by_severity']['LOW']})",
        f"- **Combined 86-task baseline (ESI JSON)**: Baby-Omni[:512] vs CheMeleon-2048 = "
        f"{stats['combined_86_from_esi_json']['omni512_vs_chem']['W']}W/"
        f"{stats['combined_86_from_esi_json']['omni512_vs_chem']['D']}D/"
        f"{stats['combined_86_from_esi_json']['omni512_vs_chem']['L']}L "
        f"(median {stats['combined_86_from_esi_json']['omni512_vs_chem']['median_pct']:+.2f}%, "
        f"IQR {stats['combined_86_from_esi_json']['omni512_vs_chem']['iqr_pct']})",
        "",
        "## Discrepancy Ledger",
        "",
        "| ID | Severity | Category | Location | Manuscript Claim | Verified Reality | Required Action |",
        "| :---: | :---: | :--- | :--- | :--- | :--- | :--- |",
    ]
    for d in report["items"]:
        lines.append(
            f"| **{d['id']}** | {d['severity']} | `{d['category']}` | `{d['location']}` | "
            f"{d['manuscript_claim']} | {d['verified_reality']} | {d['required_action']} |"
        )

    lines.extend(
        [
            "",
            "## 3-Seed Reproducibility CV Audit (`distill-omni-v3-jkpna512`, seeds 1701/42/2026, ddof=1)",
            "",
            "| Metric | s1701 | s42 | s2026 | Mean ± SD | CV (%) | < 0.7%? |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for k, r in stats["three_seed_reproducibility_cv"].items():
        v = r["values_1701_42_2026"]
        flag = "Yes" if r["below_0_7_pct"] else "**No**"
        lines.append(
            f"| `{k}` | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | {r['mean']:.4f} ± {r['sd_ddof1']:.4f} | {r['cv_pct']:.2f}% | {flag} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_p0_audit(repo_root: Path = REPO_ROOT, out_dir: Path = OUT_DIR) -> dict[str, Path]:
    """Execute full P0 audit and write finite-verified JSON + Markdown outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_manifest = build_asset_hash_manifest(repo_root)
    dataset_manifest = build_dataset_split_manifest(repo_root)
    code_audit = audit_code_and_leakage(repo_root)
    stats_out, discrepancy_report = build_statistics_and_discrepancies(repo_root)

    outputs: dict[str, Any] = {
        "asset_hash_manifest.json": asset_manifest,
        "dataset_split_manifest.json": dataset_manifest,
        "code_and_leakage_audit.json": code_audit,
        "audit_statistics.json": stats_out,
        "numerical_discrepancy_report.json": discrepancy_report,
    }
    written: dict[str, Path] = {}
    for fname, payload in outputs.items():
        assert_all_finite_json(payload, fname)
        p = out_dir / fname
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        written[fname] = p

    md_p = out_dir / "numerical_discrepancy_report.md"
    md_p.write_text(render_discrepancy_markdown(discrepancy_report, stats_out))
    written["numerical_discrepancy_report.md"] = md_p
    return written


def run_p0_live_wsl2_audit(
    repo_root: Path = REPO_ROOT,
    out_dir: Path = OUT_DIR,
    *,
    n_boot: int = DEFAULT_BOOT_B,
    skip_a3_probe: bool = False,
    skip_tdc_reeval: bool = False,
    force_tdc_reeval: bool = False,
) -> dict[str, Any]:
    """Execute full live WSL2 P0 Audit (Issue #12) against materialized benchmarks & predictions.

    Performs:
      (a) Live 4-TDC `_murcko_split_80_20` vs `murcko_split_80_20_grouped` audit; if legacy
          fallback split any scaffold (or test indices differ), re-evaluates all External-11
          models on the grouped split so both legacy and grouped tables exist.
      (b) Exact `distill_200k` SMILES & IK14 overlap breakdown by train vs test on External-11
          AND recomputes metrics + cluster bootstraps excluding test-overlapping molecules.
      (c) Unified `B=5,000` paired bootstrap (BOTH molecule-level and Murcko-scaffold cluster-level,
          zero-fill eliminated, Phipson-Smyth floor `2/(B_valid+1)`, Holm for primary suite
          contrasts, raw + BH-FDR q=0.05 across all 86 tasks), resolving `Hyb-128` 28/46/1 vs 27/46/2.
      (d) Fixed variance-floored `RidgeCV(alphas=1e-2..1e6)` size-retention probe `r2_linear_heavy`
          for all 11 full-scale encoders in A3 and recomputed 11-encoder Spearman correlations.
    """
    import duckdb
    import pandas as pd
    from rdkit.Chem import Descriptors

    t0 = time.perf_counter()
    bench_dir = repo_root / "data" / "benchmarks"
    if not bench_dir.exists():
        raise FileNotFoundError(
            f"{bench_dir} not found; --run-live-wsl2 requires materialized WSL2 benchmarks."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    # Refresh static P0 manifests first
    run_p0_audit(repo_root, out_dir)

    sys.path.insert(0, str(repo_root / "scripts"))
    from eval_chemeleon_parity import load_all_tasks  # noqa: E402
    from exp_rev_s2_a1_external_and_mrl_cv import _download_or_load_s2_tasks  # noqa: E402

    # ------------------------------------------------------------------
    # (a) Live 4-TDC legacy vs grouped Murcko split audit (+ conditional re-eval)
    # ------------------------------------------------------------------
    print("=== [P0-Live (a)] 4-TDC Legacy vs Grouped Murcko Split Audit ===", flush=True)
    tdc_dir = bench_dir / "external_untouched_s2"
    tdc_names = ["TDC_HIA_Hou", "TDC_Skin_Reaction", "TDC_Carcinogens_Lagunin", "TDC_ClinTox"]
    tdc_audit: dict[str, Any] = {}
    tdc_raw_data: dict[str, tuple[list[str], np.ndarray, dict[str, Any], dict[str, Any]]] = {}
    any_split_scaffold = False
    any_split_diff = False

    for tname in tdc_names:
        p = tdc_dir / f"{tname}.tab"
        if not p.exists():
            tdc_audit[tname] = {"status": "missing_file", "path": str(p)}
            continue
        df = pd.read_csv(p, sep="\t")
        sm_all: list[str] = []
        y_all: list[float] = []
        for s, v in zip(df["Drug"], df["Y"], strict=True):
            cs = canonical_smiles_safe(s)
            if cs is not None and np.isfinite(v):
                sm_all.append(cs)
                y_all.append(float(v))
        y_arr = np.array(y_all, dtype=np.float32)
        leg = legacy_murcko_split_80_20(sm_all, y_arr)
        grp = murcko_split_80_20_grouped(sm_all, y_arr)
        tdc_raw_data[tname] = (sm_all, y_arr, leg, grp)

        leg_te_set = set(leg["test_idx"].tolist())
        grp_te_set = set(grp["test_idx"].tolist())
        n_test_sym_diff = len(leg_te_set ^ grp_te_set)
        if leg["n_split_scaffolds"] > 0:
            any_split_scaffold = True
        if n_test_sym_diff > 0:
            any_split_diff = True

        tdc_audit[tname] = {
            "n_total": leg["n_total"],
            "n_acyclic_rows": leg["n_acyclic_rows"],
            "legacy": {
                "n_train": leg["n_train"],
                "n_test": leg["n_test"],
                "fallback_triggered": leg["fallback_triggered"],
                "n_moved_rows": leg["n_moved_rows"],
                "n_split_scaffolds": leg["n_split_scaffolds"],
                "split_scaffolds_sample": leg["split_scaffolds_sample"],
                "train_class_counts": leg["train_class_counts"],
                "test_class_counts": leg["test_class_counts"],
            },
            "grouped": {
                "n_train": grp["n_train"],
                "n_test": grp["n_test"],
                "fallback_triggered": grp["fallback_triggered"],
                "n_moved_groups": grp["n_moved_groups"],
                "n_split_scaffolds": grp["n_split_scaffolds"],
                "feasible": grp["feasible"],
                "train_class_counts": grp["train_class_counts"],
                "test_class_counts": grp["test_class_counts"],
            },
            "n_test_sym_diff_rows": int(n_test_sym_diff),
            "splits_identical": bool(n_test_sym_diff == 0),
        }
        print(
            f"  {tname:24s} | legacy_fb={leg['fallback_triggered']} split_scaf={leg['n_split_scaffolds']} "
            f"| grouped_fb={grp['fallback_triggered']} feasible={grp['feasible']} | diff_rows={n_test_sym_diff}",
            flush=True,
        )

    # Load all 11 External-11 tasks (legacy splits matching s2_preds.json)
    ext_tasks_obj = _download_or_load_s2_tasks(tdc_dir)
    s2_preds_p = repo_root / "runs" / "exp_rev_s2_a1_external_mrl" / "s2_preds.json"
    s2_preds = json.loads(s2_preds_p.read_text()) if s2_preds_p.exists() else {}

    # Conditional re-evaluation on grouped TDC splits if legacy split any scaffold or differs
    tdc_grouped_reeval: dict[str, Any] = {
        "triggered": False,
        "any_legacy_split_scaffold": any_split_scaffold,
        "any_split_diff": any_split_diff,
    }
    if (any_split_scaffold or any_split_diff or force_tdc_reeval) and not skip_tdc_reeval:
        import torch
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import StandardScaler

        from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg
        from baby_chemeleon.tabular_eval import _compute_rdkit2d, _fit_predict_one_fold, resolve_default_weights
        from exp_rev_s2_a1_external_and_mrl_cv import _inner_cv_select_dim, _std_clip
        from exp_step3_ecfp4_hybrid_75tasks import _ecfp4_dense

        print("  -> Re-evaluating External-11 TDC tasks with differing grouped Murcko splits...", flush=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = resolve_default_weights()

        tasks_to_reeval = [
            tname
            for tname in tdc_names
            if tname in tdc_raw_data
            and (force_tdc_reeval or not tdc_audit[tname]["splits_identical"] or tdc_audit[tname]["legacy"]["n_split_scaffolds"] > 0)
        ]
        uniq_smis = sorted({s for tn in tasks_to_reeval for s in tdc_raw_data[tn][0]})
        s2i_g = {s: i for i, s in enumerate(uniq_smis)}

        mp_o, agg_o = _load_mp_and_agg(str(repo_root / "runs/distill-omni-v3-jkpna512/export/mp.pt"))
        Z_o = _encode_smiles_frozen(mp_o, agg_o, uniq_smis, device=device, batch_size=512).numpy().astype(np.float32)
        del mp_o, agg_o
        mp_c, agg_c = _load_mp_and_agg(str(repo_root / "data/benchmarks/chemeleon_mp.pt"))
        Z_c = _encode_smiles_frozen(mp_c, agg_c, uniq_smis, device=device, batch_size=512).numpy().astype(np.float32)
        del mp_c, agg_c
        if device.type == "cuda":
            torch.cuda.empty_cache()

        Z_r = _compute_rdkit2d(uniq_smis).astype(np.float32)
        Z_r = np.where(np.isfinite(Z_r) & (np.abs(Z_r) < 1e12), np.clip(Z_r, -1e6, 1e6), 0.0).astype(np.float32)
        Z_f = _ecfp4_dense(uniq_smis).astype(np.float32)

        grouped_preds_all = {k: dict(v) for k, v in s2_preds.items()}
        grouped_tdc_rows: dict[str, Any] = {}
        for tname in tasks_to_reeval:
            sm_all, y_arr, _, grp = tdc_raw_data[tname]
            tri_rows = grp["train_idx"]
            tei_rows = grp["test_idx"]
            tri = [s2i_g[sm_all[int(i)]] for i in tri_rows]
            tei = [s2i_g[sm_all[int(i)]] for i in tei_rows]
            y_tr, y_te = y_arr[tri_rows], y_arr[tei_rows]

            svd = TruncatedSVD(n_components=min(64, len(tri) - 1), random_state=42).fit(Z_f[tri])
            fp_tr = svd.transform(Z_f[tri]).astype(np.float32)
            fp_te = svd.transform(Z_f[tei]).astype(np.float32)

            sc_r = StandardScaler().fit(Z_r[tri])
            keep_r = sc_r.scale_ > 1e-6
            rdk_tr = np.clip(sc_r.transform(Z_r[tri])[:, keep_r], -10.0, 10.0).astype(np.float32)
            rdk_te = np.clip(sc_r.transform(Z_r[tei])[:, keep_r], -10.0, 10.0).astype(np.float32)

            auto_d, cv_dict = _inner_cv_select_dim(
                Z_o[tri], y_tr, "classification", "roc_auc", True, weights, cand_dims=(64, 128, 512), n_splits=5
            )
            feat_map = {
                "CheMeleon-2048": (Z_c[tri], Z_c[tei]),
                "Omni_64": (Z_o[tri, :64], Z_o[tei, :64]),
                "Omni_128": (Z_o[tri, :128], Z_o[tei, :128]),
                "Omni_512": (Z_o[tri, :512], Z_o[tei, :512]),
                "RDKit2D+ECFP4": (np.hstack([rdk_tr, fp_tr]), np.hstack([rdk_te, fp_te])),
                "Hyb-128": (np.hstack([Z_o[tri, :128], rdk_tr, fp_tr]), np.hstack([Z_o[tei, :128], rdk_te, fp_te])),
                "CheM+RD/FP": (np.hstack([Z_c[tri], rdk_tr, fp_tr]), np.hstack([Z_c[tei], rdk_te, fp_te])),
                "ECFP4-2048": (Z_f[tri], Z_f[tei]),
            }
            t_preds: dict[str, list[float]] = {}
            t_scores: dict[str, float] = {}
            for mname, (Xtr_raw, Xte_raw) in feat_map.items():
                Xtr, Xte = _std_clip(Xtr_raw, Xte_raw)
                yp, _, _ = _fit_predict_one_fold(
                    "tabpfn35-full",
                    "classification",
                    Xtr,
                    y_tr,
                    np.empty((0, Xtr.shape[1]), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    Xte,
                    weights=weights,
                    seed=42,
                )
                yp_arr = np.asarray(yp, dtype=np.float64)
                t_preds[mname] = [float(x) for x in yp_arr]
                t_scores[mname] = round(compute_metric_safe(y_te, yp_arr, "roc_auc"), 5)
            t_preds["Omni_AutoMRL"] = t_preds[f"Omni_{auto_d}"]
            t_scores["Omni_AutoMRL"] = t_scores[f"Omni_{auto_d}"]
            grouped_preds_all[tname] = t_preds
            grouped_tdc_rows[tname] = {
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "auto_mrl_dim": int(auto_d),
                "auto_mrl_cv": cv_dict,
                "scores_grouped": t_scores,
            }

        # Build complete grouped External-11 comparison table
        grouped_ext11_boot: dict[str, dict[str, Any]] = {}
        for ck, ma, mb in [
            ("omni512_vs_chem", "Omni_512", "CheMeleon-2048"),
            ("auto_vs_chem", "Omni_AutoMRL", "CheMeleon-2048"),
            ("hyb128_vs_chemhyb", "Hyb-128", "CheM+RD/FP"),
        ]:
            suite_td: list[dict[str, Any]] = []
            per_t: dict[str, Any] = {}
            for t in ext_tasks_obj:
                if t.name in grouped_tdc_rows:
                    sm_all, y_arr, _, grp = tdc_raw_data[t.name]
                    sm_te_g = [sm_all[int(i)] for i in grp["test_idx"]]
                    y_te_g = y_arr[grp["test_idx"]].astype(np.float64)
                else:
                    sm_te_g = t.smiles_test
                    y_te_g = t.y_test.astype(np.float64)
                pa = np.asarray(grouped_preds_all[t.name][ma], dtype=np.float64)
                pb = np.asarray(grouped_preds_all[t.name][mb], dtype=np.float64)
                scaffs = [murcko_scaffold_safe(s) for s in sm_te_g]
                per_t[t.name] = {
                    "molecule": paired_bootstrap_exact(
                        y_te_g, pa, pb, t.metric, t.higher_is_better, groups=None, n_boot=n_boot,
                        seed=deterministic_seed_sha256(f"p0_grp_mol:{ck}:{t.name}"),
                    ),
                    "cluster": paired_bootstrap_exact(
                        y_te_g, pa, pb, t.metric, t.higher_is_better, groups=scaffs, n_boot=n_boot,
                        seed=deterministic_seed_sha256(f"p0_grp_clu:{ck}:{t.name}"),
                    ),
                }
                suite_td.append(
                    {
                        "name": t.name,
                        "y_true": y_te_g,
                        "pred_a": pa,
                        "pred_b": pb,
                        "metric": t.metric,
                        "higher_is_better": t.higher_is_better,
                        "groups": scaffs,
                    }
                )
            grouped_ext11_boot[ck] = {
                "suite_cluster_bootstrap": paired_suite_cluster_bootstrap(
                    suite_td, n_boot=n_boot, seed=deterministic_seed_sha256(f"p0_grp_suite:{ck}")
                ),
                "wdl_molecule": {
                    s: sum(1 for v in per_t.values() if v["molecule"]["status_alpha05"] == s) for s in ("W", "D", "L")
                },
                "wdl_cluster": {
                    s: sum(1 for v in per_t.values() if v["cluster"]["status_alpha05"] == s) for s in ("W", "D", "L")
                },
                "per_task": per_t,
            }

        (out_dir / "external11_grouped_preds.json").write_text(json.dumps(grouped_preds_all))
        tdc_grouped_reeval = {
            "triggered": True,
            "any_legacy_split_scaffold": any_split_scaffold,
            "any_split_diff": any_split_diff,
            "tasks_reevaluated": tasks_to_reeval,
            "tdc_grouped_rows": grouped_tdc_rows,
            "external11_grouped_bootstrap": grouped_ext11_boot,
        }

    # ------------------------------------------------------------------
    # (b) Exact distill_200k vs External-11 train/test overlap breakdown & exclusion sensitivity
    # ------------------------------------------------------------------
    print("=== [P0-Live (b)] External-11 Overlap Breakdown & Exclusion Sensitivity ===", flush=True)
    distill_smi_p = repo_root / "data" / "distill_200k" / "smiles.txt"
    ext_dicts = [
        {
            "name": t.name,
            "suite": t.suite,
            "smiles_train": t.smiles_train,
            "smiles_test": t.smiles_test,
            "y_test": t.y_test,
            "metric": t.metric,
            "higher_is_better": t.higher_is_better,
        }
        for t in ext_tasks_obj
    ]
    if distill_smi_p.exists():
        distill_smis = [s.strip() for s in distill_smi_p.read_text().splitlines() if s.strip()]
        overlap_audit = analyze_external_overlap_train_vs_test(
            distill_smis, ext_dicts, s2_preds=s2_preds, n_boot=n_boot
        )
        print(
            f"  External-11 unique: can={overlap_audit['global_canonical_smiles']['n_unique_external']}, "
            f"overlap_can={overlap_audit['global_canonical_smiles']['n_overlap_total']} "
            f"(tr_only={overlap_audit['global_canonical_smiles']['n_overlap_train_only']}, "
            f"te_only={overlap_audit['global_canonical_smiles']['n_overlap_test_only']}, "
            f"both={overlap_audit['global_canonical_smiles']['n_overlap_both_train_and_test']}); "
            f"overlap_ik14={overlap_audit['global_ik14']['n_overlap_total']} "
            f"(any_test={overlap_audit['global_ik14']['n_overlap_any_test']})",
            flush=True,
        )
    else:
        overlap_audit = {"status": "distill_200k_smiles_missing", "path": str(distill_smi_p)}

    # ------------------------------------------------------------------
    # (c) Unified B=5,000 paired bootstrap (molecule + cluster + Holm + BH-FDR) across ALL 86 tasks
    # ------------------------------------------------------------------
    print(f"=== [P0-Live (c)] Unified 86-Task Paired Bootstrap (B={n_boot}, mol + cluster) ===", flush=True)
    tasks75 = load_all_tasks(bench_dir, ["polaris28", "moleculeace", "openadmet"])
    tab75 = json.loads((repo_root / "runs/eval_chemeleon_parity/tabpfn_results.json").read_text())
    hyb_sym_preds = json.loads((repo_root / "runs/exp_step3_ecfp4_hybrid_75tasks/preds_symmetric_75.json").read_text())
    hyb_omni_preds = json.loads((repo_root / "runs/exp_step3_ecfp4_hybrid_75tasks/preds.json").read_text())
    s2a1_res = json.loads((repo_root / "runs/exp_rev_s2_a1_external_mrl/results.json").read_text())
    a1_by_key = {r["key"]: r for r in s2a1_res["a1_rows"]}
    s2_meta = {r["name"]: r for r in s2a1_res["s2_rows"]}

    db_map: dict[tuple[str, str], str] = {}
    duckdb_p = repo_root / "runs/bench.duckdb"
    if duckdb_p.exists():
        con = duckdb.connect(str(duckdb_p), read_only=True)
        for s_col, tname, rep, ppath in con.execute(
            "SELECT r.suite, r.task, r.rep, p.pred_path FROM v_primary r JOIN runs p USING (run_key) "
            "WHERE r.predictor='tabpfn35-full' AND p.pred_path IS NOT NULL"
        ).fetchall():
            if ppath:
                pp_obj = Path(ppath) if Path(ppath).is_absolute() else (repo_root / ppath)
                if pp_obj.exists():
                    db_map[(f"{s_col}__{tname}", rep)] = str(pp_obj)
                    db_map[(tname, rep)] = str(pp_obj)
        con.close()

    def _get_pred75(slug: str, name: str, rep: str) -> np.ndarray:
        info = tab75.get(slug, {}).get("reps", {}).get(rep)
        if info and info.get("pred_path"):
            pp = Path(info["pred_path"])
            if not pp.is_absolute():
                pp = repo_root / pp
            if pp.exists():
                return np.load(pp).astype(np.float64).ravel()
        p = db_map.get((slug, rep)) or db_map.get((name, rep))
        if p is not None and Path(p).exists():
            return np.load(p).astype(np.float64).ravel()
        raise FileNotFoundError(f"Missing saved prediction for {slug} / {rep}")

    comp_keys = ("omni512_vs_chem", "auto_vs_chem", "hyb128_vs_chemhyb")
    rows86_unified: list[dict[str, Any]] = []
    suite_inputs: dict[str, dict[str, list[dict[str, Any]]]] = {
        ck: defaultdict(list) for ck in comp_keys
    }

    # Core 75
    for tk in tasks75:
        p_chem = _get_pred75(tk.slug, tk.name, "chemeleon")
        p_o512 = _get_pred75(tk.slug, tk.name, "distill-omni-v3-jkpna512[:512]")
        auto_d = int(a1_by_key[tk.slug]["auto_dim"])
        p_auto = _get_pred75(tk.slug, tk.name, f"distill-omni-v3-jkpna512[:{auto_d}]")
        p_h128 = np.asarray(hyb_omni_preds[tk.slug]["preds"]["omni_v3_128d_plus_ecfp4_rdkit"], dtype=np.float64)
        p_chyb = np.asarray(hyb_sym_preds[tk.slug]["preds"]["chemeleon_2048_plus_ecfp4_rdkit"], dtype=np.float64)
        y_te = np.asarray(tk.y_test, dtype=np.float64).ravel()
        scaffs = [murcko_scaffold_safe(s) for s in tk.test_smiles]
        suite_norm = "openadmet" if tk.suite.startswith("openadmet") else tk.suite

        row: dict[str, Any] = {
            "id": tk.slug,
            "panel": "core75",
            "suite": suite_norm,
            "raw_suite": tk.suite,
            "name": tk.name,
            "metric": tk.main_metric,
            "higher_is_better": bool(tk.higher_is_better),
            "n_train": int(len(tk.y_train)),
            "n_test": int(len(y_te)),
            "n_test_scaffolds": int(len(set(scaffs))),
            "auto_dim": auto_d,
        }
        for ck, pa, pb in [
            ("omni512_vs_chem", p_o512, p_chem),
            ("auto_vs_chem", p_auto, p_chem),
            ("hyb128_vs_chemhyb", p_h128, p_chyb),
        ]:
            row[ck] = {
                "molecule": paired_bootstrap_exact(
                    y_te, pa, pb, tk.main_metric, tk.higher_is_better, groups=None, n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p0_86_mol:{ck}:{tk.slug}"),
                ),
                "cluster": paired_bootstrap_exact(
                    y_te, pa, pb, tk.main_metric, tk.higher_is_better, groups=scaffs, n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p0_86_clu:{ck}:{tk.slug}"),
                ),
            }
            td_item = {
                "name": tk.slug,
                "y_true": y_te,
                "pred_a": pa,
                "pred_b": pb,
                "metric": tk.main_metric,
                "higher_is_better": bool(tk.higher_is_better),
                "groups": scaffs,
            }
            suite_inputs[ck][suite_norm].append(td_item)
            suite_inputs[ck]["core75"].append(td_item)
            suite_inputs[ck]["all86"].append(td_item)
        rows86_unified.append(row)

    # External 11 (legacy splits matching s2_preds.json)
    for t in ext_tasks_obj:
        tp = s2_preds[t.name]
        y_te = np.asarray(t.y_test, dtype=np.float64).ravel()
        scaffs = [murcko_scaffold_safe(s) for s in t.smiles_test]
        row = {
            "id": t.name,
            "panel": "external11",
            "suite": "external11",
            "raw_suite": t.suite,
            "name": t.name,
            "metric": t.metric,
            "higher_is_better": bool(t.higher_is_better),
            "n_train": int(len(t.y_train)),
            "n_test": int(len(y_te)),
            "n_test_scaffolds": int(len(set(scaffs))),
            "auto_dim": int(s2_meta[t.name]["auto_mrl_dim"]),
        }
        for ck, ma, mb in [
            ("omni512_vs_chem", "Omni_512", "CheMeleon-2048"),
            ("auto_vs_chem", "Omni_AutoMRL", "CheMeleon-2048"),
            ("hyb128_vs_chemhyb", "Hyb-128", "CheM+RD/FP"),
        ]:
            pa = np.asarray(tp[ma], dtype=np.float64).ravel()
            pb = np.asarray(tp[mb], dtype=np.float64).ravel()
            row[ck] = {
                "molecule": paired_bootstrap_exact(
                    y_te, pa, pb, t.metric, t.higher_is_better, groups=None, n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p0_86_mol:{ck}:{t.name}"),
                ),
                "cluster": paired_bootstrap_exact(
                    y_te, pa, pb, t.metric, t.higher_is_better, groups=scaffs, n_boot=n_boot,
                    seed=deterministic_seed_sha256(f"p0_86_clu:{ck}:{t.name}"),
                ),
            }
            td_item = {
                "name": t.name,
                "y_true": y_te,
                "pred_a": pa,
                "pred_b": pb,
                "metric": t.metric,
                "higher_is_better": bool(t.higher_is_better),
                "groups": scaffs,
            }
            suite_inputs[ck]["external11"].append(td_item)
            suite_inputs[ck]["all86"].append(td_item)
        rows86_unified.append(row)

    # Apply BH-FDR (q=0.05) across all 86 tasks for each contrast & unit
    fdr_summaries: dict[str, dict[str, Any]] = {}
    for ck in comp_keys:
        fdr_summaries[ck] = {}
        for unit in ("molecule", "cluster"):
            pvals = [float(r[ck][unit]["p_two_sided"]) for r in rows86_unified]
            fdr = bh_fdr(pvals, q=0.05)
            for idx_r, r in enumerate(rows86_unified):
                r[ck][unit]["bh_fdr_q"] = fdr["q_values"][idx_r]
                r[ck][unit]["bh_fdr_sig_q05"] = fdr["rejected"][idx_r]

            def _wdl_panel(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
                ws = sum(1 for x in sub_rows if x[ck][unit]["status_alpha05"] == "W")
                ds = sum(1 for x in sub_rows if x[ck][unit]["status_alpha05"] == "D")
                ls = sum(1 for x in sub_rows if x[ck][unit]["status_alpha05"] == "L")
                fdr_w = sum(
                    1
                    for x in sub_rows
                    if x[ck][unit]["bh_fdr_sig_q05"] and (x[ck][unit]["delta_abs"] or 0.0) > 0
                )
                fdr_l = sum(
                    1
                    for x in sub_rows
                    if x[ck][unit]["bh_fdr_sig_q05"] and (x[ck][unit]["delta_abs"] or 0.0) < 0
                )
                pcts = [float(x[ck][unit]["delta_rel_pct"]) for x in sub_rows if x[ck][unit]["delta_rel_pct"] is not None]
                return {
                    "n_tasks": len(sub_rows),
                    "W": ws,
                    "D": ds,
                    "L": ls,
                    "wdl": f"{ws}/{ds}/{ls}",
                    "bh_fdr_q05_W": fdr_w,
                    "bh_fdr_q05_L": fdr_l,
                    "mean_rel_pct": round(float(np.mean(pcts)), 3) if pcts else None,
                    "median_rel_pct": round(float(np.median(pcts)), 3) if pcts else None,
                    "iqr_rel_pct": [round(float(x), 3) for x in np.percentile(pcts, [25, 75])] if pcts else None,
                    "n_small_cluster_warnings": sum(1 for x in sub_rows if x[ck][unit]["small_cluster_warning"]),
                    "total_dropped_boot_draws": sum(int(x[ck][unit]["n_dropped_boot"]) for x in sub_rows),
                }

            fdr_summaries[ck][unit] = {
                "all86": _wdl_panel(rows86_unified),
                "core75": _wdl_panel([r for r in rows86_unified if r["panel"] == "core75"]),
                "external11": _wdl_panel([r for r in rows86_unified if r["panel"] == "external11"]),
                "polaris28": _wdl_panel([r for r in rows86_unified if r["suite"] == "polaris28"]),
                "moleculeace": _wdl_panel([r for r in rows86_unified if r["suite"] == "moleculeace"]),
                "openadmet": _wdl_panel([r for r in rows86_unified if r["suite"] == "openadmet"]),
            }

    # Primary suite-level cluster bootstrap + Holm-Bonferroni (family M=3 contrasts per suite)
    suite_cluster_holm: dict[str, dict[str, Any]] = {}
    for sk in ("polaris28", "moleculeace", "openadmet", "core75", "external11", "all86"):
        suite_res: dict[str, Any] = {}
        raw_ps: list[float] = []
        for ck in comp_keys:
            res_sc = paired_suite_cluster_bootstrap(
                suite_inputs[ck][sk],
                n_boot=n_boot,
                seed=deterministic_seed_sha256(f"p0_suite_cluster:{sk}:{ck}"),
            )
            suite_res[ck] = res_sc
            raw_ps.append(float(res_sc["p_two_sided"]))
        holm_ps = holm_bonferroni(raw_ps)
        for ck, hp in zip(comp_keys, holm_ps, strict=True):
            suite_res[ck]["holm_p_M3"] = round(float(hp), 6)
            suite_res[ck]["holm_sig_alpha05"] = bool(hp < 0.05)
        suite_cluster_holm[sk] = suite_res

    unified86_payload = {
        "n_boot": int(n_boot),
        "n_tasks_total": len(rows86_unified),
        "p_value_method": "phipson_smyth_nonzero_floor_2_over_Bvalid_plus_1",
        "invalid_draw_policy": "excluded_never_zero_filled",
        "wdl_and_fdr_summary": fdr_summaries,
        "suite_cluster_bootstrap_holm_M3": suite_cluster_holm,
        "rows86": rows86_unified,
    }
    assert_all_finite_json(unified86_payload, "unified_86tasks_boot5000.json")
    (out_dir / "unified_86tasks_boot5000.json").write_text(json.dumps(unified86_payload, indent=2) + "\n")
    print(
        "  [Unified B=5000] Core75 Hyb-128 vs CheM+RD/FP: "
        f"mol={fdr_summaries['hyb128_vs_chemhyb']['molecule']['core75']['wdl']}, "
        f"cluster={fdr_summaries['hyb128_vs_chemhyb']['cluster']['core75']['wdl']}; "
        f"All86 Omni512 vs CheM: mol={fdr_summaries['omni512_vs_chem']['molecule']['all86']['wdl']}, "
        f"cluster={fdr_summaries['omni512_vs_chem']['cluster']['all86']['wdl']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # (d) Fixed variance-floored RidgeCV(alphas=1e-2..1e6) size-retention probe on all 11 A3 encoders
    # ------------------------------------------------------------------
    a3_fixed_audit: dict[str, Any] = {"skipped": bool(skip_a3_probe)}
    if not skip_a3_probe:
        import torch
        from baby_chemeleon.benchmarks import load_benchmark_suite
        from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg

        print("=== [P0-Live (d)] Fixed A3 11-Encoder Variance-Floored Size-Retention Probe ===", flush=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        exp_eps = [e for e in load_benchmark_suite("openadmet-expansionrx", bench_dir) if e.suite == "openadmet-expansionrx"]
        exp_uniq, seen_e = [], set()
        for ep in exp_eps:
            for s in ep.smiles_train + ep.smiles_test:
                if s not in seen_e:
                    seen_e.add(s)
                    exp_uniq.append(s)

        exp_heavy = np.zeros(len(exp_uniq), dtype=np.float64)
        exp_mw = np.zeros(len(exp_uniq), dtype=np.float64)
        for i, s in enumerate(exp_uniq):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                exp_heavy[i] = float(m.GetNumHeavyAtoms())
                exp_mw[i] = float(Descriptors.MolWt(m))

        a3_orig = json.loads((repo_root / "runs/exp_rev_a3_geometry/results.json").read_text())
        orig_by_name = {r["name"]: r for r in a3_orig["rows_full"]}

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
        probe_rows: list[dict[str, Any]] = []
        for mname, rel_p in full_models:
            ckpt_p = repo_root / rel_p
            if not ckpt_p.exists():
                probe_rows.append({"name": mname, "present": False, "path": rel_p})
                continue
            mp, agg = _load_mp_and_agg(str(ckpt_p))
            Z = _encode_smiles_frozen(mp, agg, exp_uniq, device=device, batch_size=512).numpy().astype(np.float32)
            del mp, agg
            if device.type == "cuda":
                torch.cuda.empty_cache()

            pr = fixed_size_retention_probe(Z, exp_heavy, exp_mw, smiles=exp_uniq, n_splits=5, seed=42)
            orig_r = orig_by_name.get(mname, {})
            pr_rec = {
                "name": mname,
                "present": True,
                "orig_r2_linear_heavy": orig_r.get("geom_full", {}).get("r2_linear_heavy"),
                "orig_r2_linear_mw": orig_r.get("geom_full", {}).get("r2_linear_mw"),
                **pr,
                "perf_full": orig_r.get("perf_full", {}),
            }
            probe_rows.append(pr_rec)
            print(
                f"  [A3-Fix] {mname:24s} | orig R2(H)={str(pr_rec['orig_r2_linear_heavy']):>10s} "
                f"-> fixed R2(H)={pr['r2_linear_heavy']:.4f} (scaf={pr['r2_linear_heavy_scaffold_cv']:.4f}) "
                f"| R2(MW)={pr['r2_linear_mw']:.4f}",
                flush=True,
            )

        present_rows = [r for r in probe_rows if r.get("present") and r.get("perf_full")]
        targets = [
            ("ExpRx_RAE_down", "openadmet-expansionrx"),
            ("PXR_MAE_down", "openadmet-pxr"),
            ("CYP_Inh_down", "openadmet-cyp-inh"),
            ("CYP_TDI_up", "openadmet-cyp-tdi"),
            ("Caco2_R2_up", "cycpept_caco2_r2"),
        ]

        def _spearman_block(sub: list[dict[str, Any]], key_x: str) -> dict[str, float]:
            xv = [float(r[key_x]) for r in sub]
            return {
                tlabel: round(float(spearmanr(xv, [float(r["perf_full"][tkey]) for r in sub]).statistic), 4)
                for tlabel, tkey in targets
            }

        no_chem = [r for r in present_rows if r["name"] != "CheMeleon-2048"]
        a3_fixed_audit = {
            "n_encoders_evaluated": len(present_rows),
            "n_expansionrx_unique_mols": len(exp_uniq),
            "encoders": probe_rows,
            "spearman_all_fixed_r2_linear_heavy": _spearman_block(present_rows, "r2_linear_heavy") if len(present_rows) >= 3 else {},
            "spearman_all_fixed_r2_linear_heavy_scaffold": _spearman_block(present_rows, "r2_linear_heavy_scaffold_cv") if len(present_rows) >= 3 else {},
            "spearman_all_fixed_r2_linear_mw": _spearman_block(present_rows, "r2_linear_mw") if len(present_rows) >= 3 else {},
            "spearman_no_chemeleon_fixed_r2_linear_heavy": _spearman_block(no_chem, "r2_linear_heavy") if len(no_chem) >= 3 else {},
            "spearman_all_orig_r2_linear_heavy": _spearman_block(present_rows, "orig_r2_linear_heavy") if len(present_rows) >= 3 else {},
        }

    live_payload = {
        "mode": "live_wsl2_p0_audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_boot": int(n_boot),
        "tdc_4tasks_murcko_audit": tdc_audit,
        "tdc_grouped_reevaluation": tdc_grouped_reeval,
        "external11_distill200k_overlap": overlap_audit,
        "unified_86tasks_summary": {
            "path": "runs/exp_p1_chemsci/audit/unified_86tasks_boot5000.json",
            "wdl_and_fdr_summary": fdr_summaries,
            "suite_cluster_bootstrap_holm_M3": suite_cluster_holm,
        },
        "a3_fixed_size_retention_probe": a3_fixed_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    assert_all_finite_json(live_payload, "live_wsl2_p0_audit.json")
    (out_dir / "live_wsl2_p0_audit.json").write_text(json.dumps(live_payload, indent=2) + "\n")
    print(f"Saved live WSL2 P0 audit to {out_dir / 'live_wsl2_p0_audit.json'} in {live_payload['elapsed_s']}s", flush=True)
    return live_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper #1 Chemical Science P0 Audit (Issue #12)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--run-live-wsl2",
        action="store_true",
        help="Run full WSL2 live P0 audit (4-TDC splits, overlap exclusion, B=5000 86-task boot, A3 fixed probe)",
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT_B)
    parser.add_argument("--skip-a3-probe", action="store_true")
    parser.add_argument("--skip-tdc-reeval", action="store_true")
    parser.add_argument("--force-tdc-reeval", action="store_true")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.run_live_wsl2:
        run_p0_live_wsl2_audit(
            REPO_ROOT,
            args.out_dir,
            n_boot=args.n_boot,
            skip_a3_probe=args.skip_a3_probe,
            skip_tdc_reeval=args.skip_tdc_reeval,
            force_tdc_reeval=args.force_tdc_reeval,
        )
    else:
        written = run_p0_audit(REPO_ROOT, args.out_dir)
        print(f"Completed Paper #1 P0 audit in {time.perf_counter() - t0:.2f}s:")
        for k, p in written.items():
            print(f"  - {k}: {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
