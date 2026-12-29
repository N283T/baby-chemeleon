#!/usr/bin/env python3
"""Paper #1 (Chemical Science) — P2 Experiment (GitHub Issue #14):
Matched 4-Teacher, Matched-Dimension Strong Controls Separating Teacher Content
from 2D Graph Distillation Geometry.

Full end-to-end pipeline:
  1. Fit 190k unlabeled pretraining transforms (strictly matching Baby-Omni's 190k/10k
     PubChem split, zero downstream leakage) and export pure `.npz` transforms under
     `runs/exp_p1_chemsci/matched_teachers/transforms/` (shared with P3):
       - `chem_190k_rofe_512.npz`
       - `monroe_190k_rofe_512.npz`
       - `4t_190k_rofe_512.npz` (`block_balanced`)
       - `4t_190k_rofe_512_equal_feature.npz` (`equal_feature` sensitivity)
       - `4t_190k_rofe_64.npz`, `4t_190k_rofe_128.npz` (auxiliary widths)
  2. Train masked 4T autoencoders (`4T-Linear-512` and `4T-MLP-AE-512`, 3 seeds
     `1701, 42, 2026`, early-stopped strictly on 10k unlabeled validation loss).
  3. Cache aligned downstream 4-teacher matrices (`chemeleon` 2048d, `minimol` 512d,
     `monroe` 720d, `mordred` 1592d) under `runs/exp_p1_chemsci/matched_teachers/teacher_cache/`
     for BOTH `ExpansionRx-9` and `External-11`, reusing existing caches / `scripts/teachers/`
     extractors and explicitly logging Monroe conformer failures and Mordred NaNs.
  4. Evaluate ALL arms on BOTH `ExpansionRx-9` (MA-RAE) and `External-11` (retrospective
     locked, audited grouped Murcko splits on the 4 TDC tasks) under identical `TabPFN-3.5`
     config & train-only scaler:
       - Single-teacher: `CheMeleon-2048`, `CheM-190k-PCA-512`, `CheM-190k-RoFE-512` (3 Haar seeds),
         `Monroe-720`, `Monroe-190k-RoFE-512` (3 Haar seeds), `1T-CheMeleon-JKPNA512`, `1T-Monroe-JKPNA512`
       - Matched 4T: `4T-190k-PCA-512`, `4T-190k-RoFE-512` (`block_balanced` + `equal_feature`,
         3 Haar seeds), `4T-190k-RoFE-64/128`, `4T-train-RoFE-512` (logging effective width
         `min(512, N_train-1)`), `4T-Linear-512` (3 seeds), `4T-MLP-AE-512` (3 seeds),
         raw `4T-concat-4872` (with explicit OOM guard)
       - Locked `Baby-Omni[:512]` (3 seeds `1701, 42, 2026`, per-seed & mean separate,
         NO prediction ensemble conflation)
  5. Report BOTH `complete_case` (shared valid test rows across all 4 teachers) AND `all_row`
     (imputed + explicit per-teacher validity mask) metrics, paired `B=5,000` Murcko cluster
     bootstrap (+ molecule sensitivity), Holm `M=2` (`Baby-Omni` vs `4T-190k-RoFE-512` and
     vs `4T-MLP-AE-512`), NI@2% bounds, and a unified compute/VRAM/coverage table.

Outputs under `runs/exp_p1_chemsci/matched_teachers/`. Does NOT alter existing `runs/` or Paper #2.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ortho_group
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "runs" / "exp_p1_chemsci" / "matched_teachers"

ROT_SEEDS = (101, 202, 303)
AE_SEEDS = (1701, 42, 2026)
OMNI_SEED_CKPTS = {
    1701: "runs/distill-omni-v3-jkpna512/export/mp.pt",
    42: "runs/distill-omni-v3-jkpna512-s42/export/mp.pt",
    2026: "runs/distill-omni-v3-jkpna512-s2026/export/mp.pt",
}
SINGLE_TEACHER_STUDENT_CKPTS = {
    "1T-CheMeleon-JKPNA512": "runs/distill-1t-chemeleon-jkpna512/export/mp.pt",
    "1T-Monroe-JKPNA512": "runs/distill-1t-monroe-jkpna512/export/mp.pt",
}
TEACHER_DIMS = {
    "chemeleon": 2048,
    "minimol": 512,
    "monroe": 720,
    "mordred": 1592,
}
TEACHER_ORDER = ("chemeleon", "minimol", "monroe", "mordred")


# ---------------------------------------------------------------------------
# 1. Leak-Free 4-Teacher Preprocessor, Missingness, PCA/RoFE & `.npz` I/O
# ---------------------------------------------------------------------------


@dataclass
class FourTeacherPreprocessor:
    """Train-only standardization, imputation, constant-column mask, and block weighting."""

    teacher_names: list[str]
    mode: str  # "block_balanced" or "equal_feature"
    clip_val: float
    means: list[np.ndarray]
    stds: list[np.ndarray]
    keep_cols: list[np.ndarray]
    block_weights: list[float]
    raw_dims: list[int]
    kept_dims: list[int]

    @property
    def total_dim(self) -> int:
        return int(sum(self.kept_dims))


def fit_4t_pretrain_preprocessor(
    teacher_blocks_tr: dict[str, np.ndarray],
    *,
    mode: str = "block_balanced",
    clip_val: float = 6.0,
) -> FourTeacherPreprocessor:
    """Fit per-teacher standardization and imputation strictly on unlabeled 190k train split."""
    if mode not in ("block_balanced", "equal_feature"):
        raise ValueError(f"Unsupported balancing mode: {mode}")

    names = list(teacher_blocks_tr.keys())
    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    keep_cols: list[np.ndarray] = []
    block_weights: list[float] = []
    raw_dims: list[int] = []
    kept_dims: list[int] = []

    for name in names:
        X = np.asarray(teacher_blocks_tr[name], dtype=np.float64)
        raw_dims.append(int(X.shape[1]))
        finite = np.isfinite(X)
        cnt = np.maximum(finite.sum(axis=0), 1)
        mu = np.where(finite, X, 0.0).sum(axis=0) / cnt
        centered = np.where(finite, X - mu[None, :], 0.0)
        var = (centered ** 2).sum(axis=0) / np.maximum(cnt - 1, 1)
        sd = np.sqrt(np.maximum(var, 0.0))
        keep = sd > 1e-6
        if not np.any(keep):
            keep[0] = True
            sd[0] = 1.0
        kd = int(keep.sum())
        means.append(mu.astype(np.float64))
        stds.append(np.where(keep, sd, 1.0).astype(np.float64))
        keep_cols.append(keep)
        kept_dims.append(kd)
        w = (1.0 / math.sqrt(float(kd))) if mode == "block_balanced" else 1.0
        block_weights.append(float(w))

    return FourTeacherPreprocessor(
        teacher_names=names,
        mode=mode,
        clip_val=float(clip_val),
        means=means,
        stds=stds,
        keep_cols=keep_cols,
        block_weights=block_weights,
        raw_dims=raw_dims,
        kept_dims=kept_dims,
    )


def transform_4t_blocks(
    preproc: FourTeacherPreprocessor,
    teacher_blocks: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Transform aligned teacher matrices using fitted train stats; return:
      - `X_imputed`: `(N, D_tot)` float32 matrix with non-finite entries imputed to 0 (train mean)
      - `finite_mask`: `(N, D_tot)` bool mask of originally finite entries (for masked AE loss)
      - `coverage`: per-teacher and all-teacher complete-case row validity report + `(N, T)` teacher mask
    """
    n_rows = int(np.asarray(teacher_blocks[preproc.teacher_names[0]]).shape[0])
    blocks_out: list[np.ndarray] = []
    masks_out: list[np.ndarray] = []
    teacher_row_masks: list[np.ndarray] = []
    complete_row = np.ones(n_rows, dtype=bool)
    per_teacher_cov: dict[str, dict[str, Any]] = {}

    for idx, name in enumerate(preproc.teacher_names):
        X = np.asarray(teacher_blocks[name], dtype=np.float64)
        if X.shape[0] != n_rows:
            raise ValueError(f"Row mismatch for teacher {name}: {X.shape[0]} != {n_rows}")
        keep = preproc.keep_cols[idx]
        Xk = X[:, keep]
        fin = np.isfinite(Xk)
        row_ok = fin.all(axis=1)
        row_any = fin.any(axis=1)
        complete_row &= row_ok
        teacher_row_masks.append(row_ok.astype(np.float32))

        mu_k = preproc.means[idx][keep]
        sd_k = preproc.stds[idx][keep]
        Z = np.where(fin, (Xk - mu_k[None, :]) / sd_k[None, :], 0.0)
        Z = np.clip(Z, -preproc.clip_val, preproc.clip_val) * preproc.block_weights[idx]
        blocks_out.append(Z.astype(np.float32))
        masks_out.append(fin)
        n_nan_elems = int((~fin).sum())
        per_teacher_cov[name] = {
            "n_rows": n_rows,
            "n_complete_rows": int(row_ok.sum()),
            "n_any_valid_rows": int(row_any.sum()),
            "n_failed_rows": int((~row_ok).sum()),
            "n_all_nan_rows": int((~row_any).sum()),
            "n_nan_elements": n_nan_elems,
            "complete_rate": round(float(row_ok.mean()), 5),
            "element_finite_rate": round(float(fin.mean()), 5),
        }

    X_imp = np.hstack(blocks_out).astype(np.float32)
    mask_all = np.hstack(masks_out)
    teacher_mask_mat = np.column_stack(teacher_row_masks).astype(np.float32)
    coverage = {
        "n_rows": n_rows,
        "n_complete_all_teachers": int(complete_row.sum()),
        "complete_all_rate": round(float(complete_row.mean()), 5),
        "complete_row_mask": complete_row,
        "teacher_row_valid_mask": teacher_mask_mat,
        "per_teacher": per_teacher_cov,
    }
    return X_imp, mask_all, coverage


def effective_train_pca_width(n_train: int, d_target: int, d_in: int) -> int:
    """Actual rank/width produced by train-fold-fit PCA when `N_train <= d_target`."""
    return int(max(1, min(d_target, n_train - 1, d_in)))


def fit_unlabeled_pca_rofe(
    X_pretrain_tr: np.ndarray,
    d: int,
    *,
    rot_seeds: tuple[int, ...] = ROT_SEEDS,
) -> dict[str, Any]:
    """Fit unwhitened PCA(d) strictly on unlabeled 190k matrix + Haar orthogonal rotations."""
    k = effective_train_pca_width(X_pretrain_tr.shape[0], d, X_pretrain_tr.shape[1])
    pca = PCA(n_components=k, whiten=False, random_state=42)
    pca.fit(X_pretrain_tr.astype(np.float64))
    rotations = {
        int(rs): np.asarray(ortho_group.rvs(dim=k, random_state=np.random.default_rng(rs)), dtype=np.float64)
        for rs in rot_seeds
    }
    return {
        "requested_d": int(d),
        "effective_d": int(k),
        "explained_variance_ratio_sum": round(float(np.sum(pca.explained_variance_ratio_)), 5),
        "pca": pca,
        "pca_mean": np.asarray(pca.mean_, dtype=np.float64),
        "pca_components": np.asarray(pca.components_, dtype=np.float64),
        "pca_explained_variance_ratio": np.asarray(pca.explained_variance_ratio_, dtype=np.float64),
        "rotations": rotations,
    }


def apply_unlabeled_pca_rofe(
    model: dict[str, Any],
    X: np.ndarray,
    rot_seed: int | None = None,
) -> np.ndarray:
    """Project `X` with pretraining-fitted PCA and optional Haar orthogonal rotation."""
    X64 = np.asarray(X, dtype=np.float64)
    if "pca_mean" in model and "pca_components" in model:
        Z = (X64 - model["pca_mean"][None, :]) @ model["pca_components"].T
    else:
        Z = model["pca"].transform(X64)
    if rot_seed is not None:
        Z = Z @ model["rotations"][int(rot_seed)]
    return Z.astype(np.float32)


def save_pretrain_transform_npz(
    path: Path,
    preproc: FourTeacherPreprocessor,
    pca_rofe: dict[str, Any],
) -> Path:
    """Serialize preprocessor + PCA + Haar rotations to pure `.npz` (zero pickle, shared with P3)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "preproc_teacher_names": np.asarray(preproc.teacher_names, dtype=str),
        "preproc_mode": np.asarray(preproc.mode, dtype=str),
        "preproc_clip_val": np.float64(preproc.clip_val),
        "preproc_block_weights": np.asarray(preproc.block_weights, dtype=np.float64),
        "preproc_raw_dims": np.asarray(preproc.raw_dims, dtype=np.int64),
        "preproc_kept_dims": np.asarray(preproc.kept_dims, dtype=np.int64),
        "pca_requested_d": np.int64(pca_rofe["requested_d"]),
        "pca_effective_d": np.int64(pca_rofe["effective_d"]),
        "pca_mean": np.asarray(pca_rofe["pca_mean"], dtype=np.float64),
        "pca_components": np.asarray(pca_rofe["pca_components"], dtype=np.float64),
        "pca_explained_variance_ratio": np.asarray(pca_rofe["pca_explained_variance_ratio"], dtype=np.float64),
    }
    for i in range(len(preproc.teacher_names)):
        arrays[f"preproc_means_{i}"] = np.asarray(preproc.means[i], dtype=np.float64)
        arrays[f"preproc_stds_{i}"] = np.asarray(preproc.stds[i], dtype=np.float64)
        arrays[f"preproc_keep_{i}"] = np.asarray(preproc.keep_cols[i], dtype=np.bool_)
    for rs, mat in pca_rofe["rotations"].items():
        arrays[f"rot_{int(rs)}"] = np.asarray(mat, dtype=np.float64)
    np.savez(path, **arrays)
    return path


def load_pretrain_transform_npz(path: Path) -> tuple[FourTeacherPreprocessor, dict[str, Any]]:
    """Load pure `.npz` pretraining transform saved by `save_pretrain_transform_npz`."""
    with np.load(path, allow_pickle=False) as d:
        names = [str(x) for x in d["preproc_teacher_names"].tolist()]
        mode = str(d["preproc_mode"].item())
        clip_val = float(d["preproc_clip_val"].item())
        block_weights = [float(x) for x in d["preproc_block_weights"].tolist()]
        means = [np.asarray(d[f"preproc_means_{i}"], dtype=np.float64) for i in range(len(names))]
        stds = [np.asarray(d[f"preproc_stds_{i}"], dtype=np.float64) for i in range(len(names))]
        keep_cols = [np.asarray(d[f"preproc_keep_{i}"], dtype=np.bool_) for i in range(len(names))]
        raw_dims = [int(len(m)) for m in means]
        kept_dims = [int(k.sum()) for k in keep_cols]

        preproc = FourTeacherPreprocessor(
            teacher_names=names,
            mode=mode,
            clip_val=clip_val,
            means=means,
            stds=stds,
            keep_cols=keep_cols,
            block_weights=block_weights,
            raw_dims=raw_dims,
            kept_dims=kept_dims,
        )

        rotations: dict[int, np.ndarray] = {}
        for k in d.files:
            if k.startswith("rot_"):
                rs = int(k.split("_", 1)[1])
                rotations[rs] = np.asarray(d[k], dtype=np.float64)

        evr = np.asarray(d["pca_explained_variance_ratio"], dtype=np.float64)
        pca_rofe = {
            "requested_d": int(d["pca_requested_d"].item()),
            "effective_d": int(d["pca_effective_d"].item()),
            "explained_variance_ratio_sum": round(float(np.sum(evr)), 5),
            "pca_mean": np.asarray(d["pca_mean"], dtype=np.float64),
            "pca_components": np.asarray(d["pca_components"], dtype=np.float64),
            "pca_explained_variance_ratio": evr,
            "rotations": rotations,
        }
    return preproc, pca_rofe


def apply_saved_transform(
    path: Path,
    teacher_blocks: dict[str, np.ndarray],
    *,
    rot_seed: int | None = 101,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Convenience one-liner (for P2 & P3) applying a saved `.npz` 190k PCA/RoFE transform."""
    preproc, pca_rofe = load_pretrain_transform_npz(path)
    X_imp, _, cov = transform_4t_blocks(preproc, teacher_blocks)
    Z = apply_unlabeled_pca_rofe(pca_rofe, X_imp, rot_seed=rot_seed)
    return Z, cov["teacher_row_valid_mask"], cov


def load_cached_4t_suite(
    cache_dir: Path,
    suite: str,
    smiles: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load cached downstream 4-teacher matrices aligned to `smiles` (exact or canonical match)."""
    smi_path = cache_dir / f"{suite}_smiles.txt"
    if not smi_path.exists():
        raise FileNotFoundError(f"Cached SMILES index missing: {smi_path}")
    cached_smis = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    exact_map = {s: i for i, s in enumerate(cached_smis)}
    can_map: dict[str, int] = {}
    for i, s in enumerate(cached_smis):
        cs = canonical_smiles_safe(s)
        if cs is not None and cs not in can_map:
            can_map[cs] = i

    row_idx: list[int] = []
    missing_smis: list[str] = []
    for s in smiles:
        if s in exact_map:
            row_idx.append(exact_map[s])
        else:
            cs = canonical_smiles_safe(s)
            if cs is not None and cs in can_map:
                row_idx.append(can_map[cs])
            else:
                row_idx.append(-1)
                missing_smis.append(s)

    blocks: dict[str, np.ndarray] = {}
    per_teacher_cov: dict[str, Any] = {}
    for tname, tdim in TEACHER_DIMS.items():
        p = cache_dir / f"{suite}_{tname}{tdim}.npy"
        if not p.exists():
            raise FileNotFoundError(f"Cached teacher matrix missing: {p}")
        src = np.load(p, mmap_mode="r")
        out = np.full((len(smiles), src.shape[1]), np.nan, dtype=np.float32)
        valid_pos = [i for i, r in enumerate(row_idx) if r >= 0]
        if valid_pos:
            src_rows = np.asarray([row_idx[i] for i in valid_pos], dtype=np.int64)
            out[valid_pos] = np.asarray(src[src_rows], dtype=np.float32)
        blocks[tname] = out
        fin = np.isfinite(out)
        per_teacher_cov[tname] = {
            "n_rows": len(smiles),
            "n_complete_rows": int(fin.all(axis=1).sum()),
            "n_all_nan_rows": int((~fin.any(axis=1)).sum()),
            "element_finite_rate": round(float(fin.mean()), 5),
        }

    meta_p = cache_dir / f"{suite}_cache_meta.json"
    cache_meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return blocks, {
        "suite": suite,
        "n_requested": len(smiles),
        "n_missing_from_index": len(missing_smis),
        "per_teacher": per_teacher_cov,
        "cache_meta": cache_meta,
    }


# ---------------------------------------------------------------------------
# 2. Masked 4-Teacher Linear Bottleneck & MLP Autoencoder (3 Seeds)
# ---------------------------------------------------------------------------


class MaskedTeacherAutoencoder(nn.Module):
    """Nonlinear MLP or linear bottleneck autoencoder for 4-teacher matched-d compression."""

    def __init__(
        self,
        in_dim: int,
        bottleneck_dim: int = 512,
        hidden_dim: int = 1024,
        *,
        linear_only: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.hidden_dim = int(hidden_dim)
        self.linear_only = bool(linear_only)
        if linear_only:
            self.encoder = nn.Linear(in_dim, bottleneck_dim)
            self.decoder = nn.Linear(bottleneck_dim, in_dim)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, bottleneck_dim),
            )
            self.decoder = nn.Sequential(
                nn.Linear(bottleneck_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, in_dim),
            )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decoder(z)
        return z, x_hat


def masked_reconstruction_loss(
    x_hat: torch.Tensor,
    x_true: torch.Tensor,
    mask: torch.Tensor,
    *,
    w_cos: float = 0.25,
) -> torch.Tensor:
    """Masked SmoothL1 + row-wise cosine reconstruction loss over valid teacher entries."""
    m = mask.to(dtype=x_hat.dtype)
    elem_l1 = F.smooth_l1_loss(x_hat, x_true, reduction="none") * m
    sl1 = elem_l1.sum() / m.sum().clamp_min(1.0)
    if w_cos > 0.0:
        xh_m = x_hat * m
        xt_m = x_true * m
        row_valid = m.sum(dim=-1) > 1.0
        if bool(row_valid.any()):
            cos = (1.0 - F.cosine_similarity(xh_m[row_valid], xt_m[row_valid], dim=-1)).mean()
        else:
            cos = torch.zeros((), device=x_hat.device, dtype=x_hat.dtype)
        return sl1 + w_cos * cos
    return sl1


def train_masked_ae(
    X_tr: np.ndarray,
    M_tr: np.ndarray,
    X_va: np.ndarray,
    M_va: np.ndarray,
    *,
    bottleneck_dim: int = 512,
    hidden_dim: int = 1024,
    linear_only: bool = False,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    seed: int = 1701,
    device: torch.device | None = None,
) -> tuple[MaskedTeacherAutoencoder, dict[str, Any]]:
    """Train masked 4T autoencoder with early stopping strictly on unlabeled 10k val loss."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MaskedTeacherAutoencoder(
        in_dim=X_tr.shape[1],
        bottleneck_dim=bottleneck_dim,
        hidden_dim=hidden_dim,
        linear_only=linear_only,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_tr = X_tr.shape[0]
    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    t0 = time.perf_counter()

    Xva_t = torch.from_numpy(np.ascontiguousarray(X_va, dtype=np.float32)).to(dev)
    Mva_t = torch.from_numpy(np.ascontiguousarray(M_va, dtype=np.bool_)).to(dev)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            xb = torch.from_numpy(np.ascontiguousarray(X_tr[idx], dtype=np.float32)).to(dev)
            mb = torch.from_numpy(np.ascontiguousarray(M_tr[idx], dtype=np.bool_)).to(dev)
            opt.zero_grad(set_to_none=True)
            _, x_hat = model(xb)
            loss = masked_reconstruction_loss(x_hat, xb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        val_losses = []
        with torch.inference_mode():
            for st in range(0, Xva_t.shape[0], batch_size):
                xb = Xva_t[st : st + batch_size]
                mb = Mva_t[st : st + batch_size]
                _, x_hat = model(xb)
                val_losses.append(float(masked_reconstruction_loss(x_hat, xb, mb).item()))
        v_loss = float(np.mean(val_losses))
        if v_loss < best_val - 1e-5:
            best_val = v_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_enc_params = int(sum(p.numel() for p in model.encoder.parameters()))
    meta = {
        "seed": int(seed),
        "linear_only": bool(linear_only),
        "in_dim": int(X_tr.shape[1]),
        "bottleneck_dim": int(bottleneck_dim),
        "hidden_dim": int(hidden_dim),
        "n_params_total": n_params,
        "n_params_encoder": n_enc_params,
        "best_epoch": int(best_epoch),
        "best_unlabeled_val_loss": round(best_val, 6),
        "train_s": round(time.perf_counter() - t0, 2),
    }
    return model, meta


@torch.inference_mode()
def encode_with_ae(
    model: MaskedTeacherAutoencoder,
    X: np.ndarray,
    *,
    batch_size: int = 1024,
    device: torch.device | None = None,
) -> np.ndarray:
    dev = device or next(model.parameters()).device
    model = model.to(dev).eval()
    outs = []
    for st in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[st : st + batch_size], dtype=np.float32)).to(dev)
        outs.append(model.encode(xb).float().cpu().numpy())
    return np.vstack(outs).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Pure Suite-Level Multi-Seed Paired Bootstrap, Holm M=2, NI@2% & Ledger
# ---------------------------------------------------------------------------


def paired_suite_multiseed_bootstrap(
    tasks: list[dict[str, Any]],
    preds_a_seeds: list[dict[str, np.ndarray]],
    preds_b_seeds: list[dict[str, np.ndarray]],
    *,
    unit: str = "cluster",
    n_boot: int = DEFAULT_BOOT_B,
    seed: int = 42,
    ni_margin_pct: float = 2.0,
    ni_margin_abs_rae: float = 0.010,
) -> dict[str, Any]:
    """Paired bootstrap comparing multi-seed method A vs multi-seed method B across a suite.

    STRICT SEPARATION OF SEEDS FROM ENSEMBLES:
      - `preds_a_seeds[s][task_name]` is seed `s`'s test predictions.
      - For every bootstrap replicate (resampling shared compound clusters or molecules
        within each task), we compute each seed's metric SEPARATELY, then average the
        per-seed metrics across seeds (NEVER averaging predictions across seeds!).
      - Positive `macro_rel_gain_pct` and positive `mean_abs_gain` ALWAYS mean A is better than B.
      - Computes exact two-sided Phipson-Smyth p-value (`>= 2/(B_valid+1)`), 95% CI,
        and NI@2% bounds (two-sided 95% CI LB > -2.0% at one-sided alpha=0.025, plus
        90% CI LB > -2.0% at alpha=0.05).
    """
    if not tasks or not preds_a_seeds or not preds_b_seeds:
        raise ValueError("Empty tasks or predictions")

    n_tasks = len(tasks)
    n_sa = len(preds_a_seeds)
    n_sb = len(preds_b_seeds)

    # Point estimates: per-seed suite summaries & per-task mean across seeds
    per_seed_a_task: list[dict[str, float]] = [{} for _ in range(n_sa)]
    per_seed_b_task: list[dict[str, float]] = [{} for _ in range(n_sb)]
    task_rel_gains: list[float] = []
    task_abs_gains: list[float] = []
    task_metrics_summary: dict[str, Any] = {}

    for t in tasks:
        tname = t["name"]
        yt = np.asarray(t["y_test"], dtype=np.float64)
        metric = t["metric"]
        hib = bool(t["higher_is_better"])
        sign = 1.0 if hib else -1.0

        sa_vals = [compute_metric_safe(yt, preds_a_seeds[s][tname], metric) for s in range(n_sa)]
        sb_vals = [compute_metric_safe(yt, preds_b_seeds[s][tname], metric) for s in range(n_sb)]
        for s, v in enumerate(sa_vals):
            per_seed_a_task[s][tname] = float(v)
        for s, v in enumerate(sb_vals):
            per_seed_b_task[s][tname] = float(v)

        ma = float(np.mean(sa_vals))
        mb = float(np.mean(sb_vals))
        da = sign * (ma - mb)
        rel = (da / max(abs(mb), 1e-12)) * 100.0
        task_abs_gains.append(da)
        task_rel_gains.append(rel)
        task_metrics_summary[tname] = {
            "metric": metric,
            "higher_is_better": hib,
            "score_a_per_seed": [round(v, 5) for v in sa_vals],
            "score_a_mean": round(ma, 5),
            "score_a_sd": round(float(np.std(sa_vals, ddof=1)) if n_sa > 1 else 0.0, 5),
            "score_b_per_seed": [round(v, 5) for v in sb_vals],
            "score_b_mean": round(mb, 5),
            "score_b_sd": round(float(np.std(sb_vals, ddof=1)) if n_sb > 1 else 0.0, 5),
            "signed_abs_gain_a_over_b": round(da, 5),
            "signed_rel_gain_pct_a_over_b": round(rel, 3),
        }

    # Build resampling units per task (shared across all tasks with overlapping scaffolds/smiles!)
    unit_ids: list[str] = []
    uid_map: dict[str, int] = {}
    task_unit_rows: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(n_tasks)]
    for ti, t in enumerate(tasks):
        keys = t["scaffolds"] if unit == "cluster" else t["smiles"]
        if len(keys) != len(t["y_test"]):
            raise ValueError(f"Key mismatch for task {t['name']}")
        for r, k in enumerate(keys):
            ks = str(k)
            if ks not in uid_map:
                uid_map[ks] = len(unit_ids)
                unit_ids.append(ks)
            task_unit_rows[ti][uid_map[ks]].append(r)

    # Check if tasks share compounds (e.g. ExpansionRx) vs disjoint tasks (e.g. External-11):
    # Resample per-task independently when disjoint OR jointly over shared compound-clusters!
    # Resampling the union of units preserves exact cross-endpoint correlation when compounds overlap;
    # to avoid empty resamples for small disjoint tasks, resample each connected task-component jointly!
    # Build connected components of tasks sharing at least 1 unit
    unit_to_tasks: dict[int, set[int]] = defaultdict(set)
    for ti in range(n_tasks):
        for u in task_unit_rows[ti]:
            unit_to_tasks[u].add(ti)
    visited = [False] * n_tasks
    components: list[tuple[list[int], list[int]]] = []
    for ti in range(n_tasks):
        if visited[ti]:
            continue
        q = [ti]
        visited[ti] = True
        comp_tasks: list[int] = []
        comp_units_set: set[int] = set()
        while q:
            cur = q.pop()
            comp_tasks.append(cur)
            for u in task_unit_rows[cur]:
                comp_units_set.add(u)
                for nxt in unit_to_tasks[u]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        q.append(nxt)
        components.append((sorted(comp_tasks), sorted(comp_units_set)))

    # Precompute arrays per (component, task)
    comp_unit_arrays: list[tuple[list[int], int, dict[int, list[np.ndarray]]]] = []
    for comp_tasks, comp_units in components:
        u_local_map = {u: i for i, u in enumerate(comp_units)}
        t_arrays: dict[int, list[np.ndarray]] = {}
        for ti in comp_tasks:
            arrs = [np.empty(0, dtype=np.int64) for _ in range(len(comp_units))]
            for u, rows in task_unit_rows[ti].items():
                arrs[u_local_map[u]] = np.asarray(rows, dtype=np.int64)
            t_arrays[ti] = arrs
        comp_unit_arrays.append((comp_tasks, len(comp_units), t_arrays))

    task_y = [np.asarray(t["y_test"], dtype=np.float64) for t in tasks]
    task_pa = [[np.asarray(preds_a_seeds[s][t["name"]], dtype=np.float64) for s in range(n_sa)] for t in tasks]
    task_pb = [[np.asarray(preds_b_seeds[s][t["name"]], dtype=np.float64) for s in range(n_sb)] for t in tasks]
    task_metric = [t["metric"] for t in tasks]
    task_sign = [1.0 if bool(t["higher_is_better"]) else -1.0 for t in tasks]

    rng = np.random.default_rng(seed)
    boot_rel: list[float] = []
    boot_abs: list[float] = []
    n_dropped = 0
    for _ in range(n_boot):
        t_rel_vals: list[float] = []
        t_abs_vals: list[float] = []
        valid_rep = True
        for comp_tasks, n_cu, t_arrays in comp_unit_arrays:
            drawn = rng.integers(0, n_cu, size=n_cu)
            for ti in comp_tasks:
                chunks = [t_arrays[ti][int(c)] for c in drawn if len(t_arrays[ti][int(c)]) > 0]
                if not chunks:
                    valid_rep = False
                    break
                idx = np.concatenate(chunks)
                yt_b = task_y[ti][idx]
                met = task_metric[ti]
                ma_s = [compute_metric_safe(yt_b, task_pa[ti][s][idx], met) for s in range(n_sa)]
                mb_s = [compute_metric_safe(yt_b, task_pb[ti][s][idx], met) for s in range(n_sb)]
                if not (all(math.isfinite(x) for x in ma_s) and all(math.isfinite(x) for x in mb_s)):
                    valid_rep = False
                    break
                ma_b = float(np.mean(ma_s))
                mb_b = float(np.mean(mb_s))
                da_b = task_sign[ti] * (ma_b - mb_b)
                t_abs_vals.append(da_b)
                t_rel_vals.append((da_b / max(abs(mb_b), 1e-12)) * 100.0)
            if not valid_rep:
                break
        if not valid_rep:
            n_dropped += 1
            continue
        boot_rel.append(float(np.mean(t_rel_vals)))
        boot_abs.append(float(np.mean(t_abs_vals)))

    n_valid = len(boot_rel)
    min_comp_units = min(n_cu for _, n_cu, _ in comp_unit_arrays)
    point_rel = float(np.mean(task_rel_gains))
    point_rel_med = float(np.median(task_rel_gains))
    point_abs = float(np.mean(task_abs_gains))

    if n_valid == 0:
        return {
            "unit": unit,
            "n_tasks": n_tasks,
            "n_seeds_a": n_sa,
            "n_seeds_b": n_sb,
            "min_component_units": int(min_comp_units),
            "small_cluster_warning": bool(unit == "cluster" and min_comp_units < 20),
            "macro_rel_gain_pct": round(point_rel, 4),
            "median_rel_gain_pct": round(point_rel_med, 4),
            "mean_abs_gain": round(point_abs, 6),
            "n_boot_requested": int(n_boot),
            "n_valid_boot": 0,
            "n_dropped_boot": int(n_dropped),
            "valid_frac": 0.0,
            "p_two_sided": 1.0,
            "p_floor": round(2.0 / (n_boot + 1), 6),
            "per_task": task_metrics_summary,
        }

    arr_rel = np.asarray(boot_rel, dtype=np.float64)
    arr_abs = np.asarray(boot_abs, dtype=np.float64)
    rel_lo95, rel_hi95 = [float(x) for x in np.percentile(arr_rel, [2.5, 97.5])]
    rel_lo90 = float(np.percentile(arr_rel, 5.0))
    abs_lo95, abs_hi95 = [float(x) for x in np.percentile(arr_abs, [2.5, 97.5])]

    k_pos = int(np.sum(arr_rel > 0.0))
    k_neg = int(np.sum(arr_rel < 0.0))
    k_zero = int(np.sum(arr_rel == 0.0))
    p_pos = (k_neg + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_neg = (k_pos + 0.5 * k_zero + 1.0) / (n_valid + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    ni_rel_pass_alpha025 = bool(rel_lo95 > -ni_margin_pct)
    ni_rel_pass_alpha05 = bool(rel_lo90 > -ni_margin_pct)
    ni_abs_pass_alpha025 = bool(abs_lo95 > -ni_margin_abs_rae)

    return {
        "unit": unit,
        "n_tasks": int(n_tasks),
        "n_seeds_a": int(n_sa),
        "n_seeds_b": int(n_sb),
        "min_component_units": int(min_comp_units),
        "small_cluster_warning": bool(unit == "cluster" and min_comp_units < 20),
        "macro_rel_gain_pct": round(point_rel, 4),
        "median_rel_gain_pct": round(point_rel_med, 4),
        "macro_rel_gain_pct_ci95": [round(rel_lo95, 4), round(rel_hi95, 4)],
        "macro_rel_gain_pct_lb90": round(rel_lo90, 4),
        "mean_abs_gain": round(point_abs, 6),
        "mean_abs_gain_ci95": [round(abs_lo95, 6), round(abs_hi95, 6)],
        "n_boot_requested": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_dropped_boot": int(n_dropped),
        "valid_frac": round(n_valid / float(n_boot), 6),
        "p_two_sided": round(p_two, 6),
        "p_floor": round(2.0 / (n_valid + 1.0), 6),
        "ni_bounds": {
            "margin_rel_pct": float(ni_margin_pct),
            "pass_ni_2pct_alpha025_two_sided_95lb": ni_rel_pass_alpha025,
            "pass_ni_2pct_alpha05_one_sided_90lb": ni_rel_pass_alpha05,
            "margin_abs_rae": float(ni_margin_abs_rae),
            "pass_ni_abs_rae_0010_alpha025": ni_abs_pass_alpha025,
        },
        "per_task": task_metrics_summary,
    }


def evaluate_p2_primary_holm_contrasts(
    suite_name: str,
    tasks: list[dict[str, Any]],
    preds_by_arm: dict[str, list[dict[str, np.ndarray]]],
    *,
    omni_key: str = "Baby-Omni_512",
    rofe_key: str = "4T-190k-RoFE-512",
    ae_key: str = "4T-MLP-AE-512",
    n_boot: int = DEFAULT_BOOT_B,
) -> dict[str, Any]:
    """Run pre-specified Holm M=2 primary contrasts (`Baby-Omni` vs `4T-190k-RoFE-512` and
    vs `4T-MLP-AE-512`) with cluster + molecule bootstrap, NI@2% bounds, and Protocol Lock §3
    automated decision verdict.
    """
    if omni_key not in preds_by_arm:
        return {"error": f"Missing primary arm {omni_key}"}

    contrasts: dict[str, Any] = {}
    pvals: list[float] = []
    keys_run: list[str] = []
    is_exprx = suite_name.lower().startswith("expansionrx")

    for target_key in (rofe_key, ae_key):
        if target_key not in preds_by_arm:
            continue
        cname = f"{omni_key}_vs_{target_key}"
        b_cluster = paired_suite_multiseed_bootstrap(
            tasks,
            preds_by_arm[omni_key],
            preds_by_arm[target_key],
            unit="cluster",
            n_boot=n_boot,
            seed=deterministic_seed_sha256(f"p2_holm_cluster:{suite_name}:{cname}"),
        )
        b_mol = paired_suite_multiseed_bootstrap(
            tasks,
            preds_by_arm[omni_key],
            preds_by_arm[target_key],
            unit="molecule",
            n_boot=n_boot,
            seed=deterministic_seed_sha256(f"p2_holm_mol:{suite_name}:{cname}"),
        )
        # Seed-0 single-seed contrast (strictly separate from 3-seed mean)
        b_s0 = paired_suite_multiseed_bootstrap(
            tasks,
            [preds_by_arm[omni_key][0]],
            [preds_by_arm[target_key][0]],
            unit="cluster",
            n_boot=n_boot,
            seed=deterministic_seed_sha256(f"p2_holm_s0:{suite_name}:{cname}"),
        )
        contrasts[cname] = {
            "cluster_bootstrap_3seed_mean": b_cluster,
            "molecule_bootstrap_3seed_mean": b_mol,
            "cluster_bootstrap_primary_seed0": b_s0,
        }
        keys_run.append(cname)
        pvals.append(float(b_cluster["p_two_sided"]))

    adj = holm_bonferroni(pvals)
    for cname, p_adj in zip(keys_run, adj, strict=True):
        bc = contrasts[cname]["cluster_bootstrap_3seed_mean"]
        contrasts[cname]["p_holm_m2"] = round(float(p_adj), 6)
        rel_ci_lb = float(bc.get("macro_rel_gain_pct_ci95", [float("nan")])[0])
        abs_ci_lb = float(bc.get("mean_abs_gain_ci95", [float("nan")])[0])
        if is_exprx:
            superior = bool(bc["mean_abs_gain"] >= 0.010 and abs_ci_lb > 0.0 and p_adj < 0.05)
            non_inferior = bool(
                bc["ni_bounds"]["pass_ni_2pct_alpha025_two_sided_95lb"]
                or bc["ni_bounds"]["pass_ni_abs_rae_0010_alpha025"]
            )
        else:
            superior = bool(bc["macro_rel_gain_pct"] >= 2.0 and rel_ci_lb > 0.0 and p_adj < 0.05)
            non_inferior = bool(bc["ni_bounds"]["pass_ni_2pct_alpha025_two_sided_95lb"])

        if superior:
            verdict = "SUPERIOR_OVER_4T_CONTROL"
        elif non_inferior:
            verdict = "NON_INFERIOR_EFFICIENCY_FRAMING_DROP_ACCURACY_SUPERIORITY"
        else:
            verdict = "INFERIOR_OR_INCONCLUSIVE_DROP_SUPERIORITY_CLAIM"
        contrasts[cname]["protocol_lock_verdict"] = verdict

    return contrasts


def summarize_compute_and_coverage(
    method_name: str,
    *,
    requires_teachers_at_inference: bool,
    requires_3d_conformers_at_inference: bool,
    n_params_inference: int | None,
    offline_teacher_extract_s: float | None,
    student_or_ae_train_s: float,
    per_mol_encode_ms: float | None,
    transform_s: float,
    tfm_infer_s: float,
    peak_vram_mb: float,
    coverage_rate: float,
    params_provenance: str = "measured_loaded_checkpoint",
    encode_timing_provenance: str = "measured_on_suite",
    upstream_teacher_pretrain_cost: str = "unknown_external_pretraining",
) -> dict[str, Any]:
    """Structured compute & coverage ledger item for Table 1 / ESI compute table.

    Never emits unmeasured numeric placeholders: use `None` + explicit provenance string
    whenever an external teacher's parameter count or cached encoding time was not directly measured.
    """
    return {
        "method": method_name,
        "requires_teachers_at_inference": bool(requires_teachers_at_inference),
        "requires_3d_conformers_at_inference": bool(requires_3d_conformers_at_inference),
        "n_params_inference": None if n_params_inference is None else int(n_params_inference),
        "params_provenance": params_provenance,
        "offline_teacher_extract_s": None if offline_teacher_extract_s is None else round(float(offline_teacher_extract_s), 2),
        "student_or_ae_train_s": round(float(student_or_ae_train_s), 2),
        "per_mol_encode_ms": None if per_mol_encode_ms is None else round(float(per_mol_encode_ms), 4),
        "encode_timing_provenance": encode_timing_provenance,
        "transform_s": round(float(transform_s), 3),
        "tfm_infer_s": round(float(tfm_infer_s), 3),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "coverage_rate": round(float(coverage_rate), 5),
        "upstream_teacher_pretrain_cost": upstream_teacher_pretrain_cost,
    }


def format_compute_coverage_markdown(rows: list[dict[str, Any]]) -> str:
    """Render unified compute/VRAM/coverage ledger as Markdown table."""
    hdr = (
        "| Method | Teachers@Inf | 3D Conf@Inf | Inf Params | Train (s) | Encode (ms/mol) | "
        "Transform (s) | TFM Infer (s) | Peak VRAM (MB) | Coverage | Timing / Params Provenance |\n"
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n"
    )
    lines = [hdr]
    for r in rows:
        params_str = "unmeasured" if r["n_params_inference"] is None else f"{r['n_params_inference']:,}"
        enc_str = "unmeasured" if r["per_mol_encode_ms"] is None else f"{r['per_mol_encode_ms']:.3f}"
        prov = f"{r.get('encode_timing_provenance', '')}; {r.get('params_provenance', '')}"
        lines.append(
            f"| `{r['method']}` | {'Yes' if r['requires_teachers_at_inference'] else 'No'} | "
            f"{'Yes' if r['requires_3d_conformers_at_inference'] else 'No'} | "
            f"{params_str} | {r['student_or_ae_train_s']:.1f} | "
            f"{enc_str} | {r['transform_s']:.2f} | {r['tfm_infer_s']:.2f} | "
            f"{r['peak_vram_mb']:.0f} | {100.0 * r['coverage_rate']:.2f}% | "
            f"`{prov}` |\n"
        )
    return "".join(lines)


# ---------------------------------------------------------------------------
# 4. WSL2 Teacher Cache Builder (CheMeleon, MiniMol, Monroe, Mordred)
# ---------------------------------------------------------------------------


def _find_python_with_module(module_name: str, explicit: Path | None, candidates: list[Path]) -> Path | None:
    """Locate a Python executable that can import `module_name`."""
    check_list = ([explicit] if explicit is not None else []) + [Path(sys.executable)] + candidates
    seen: set[str] = set()
    for py in check_list:
        if py is None:
            continue
        sp = str(py)
        if sp in seen or not py.exists():
            continue
        seen.add(sp)
        try:
            r = subprocess.run(
                [sp, "-c", f"import {module_name}"],
                capture_output=True,
                timeout=15,
                check=False,
            )
            if r.returncode == 0:
                return py
        except Exception:
            continue
    return None


def _compute_mordred_aligned_1592(
    smiles: list[str],
    distill_dir: Path,
    nproc: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute Mordred 2D descriptors aligned to the exact 1592 columns & scale of
    `data/distill_200k/teacher_mordred1592.npy`.
    """
    import warnings
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")  # type: ignore
    warnings.filterwarnings("ignore", category=FutureWarning)
    from mordred import Calculator, descriptors

    t0 = time.perf_counter()
    calc = Calculator(descriptors, ignore_3D=True)
    calc.config(timeout=1)

    def _raw_block(smis: list[str]) -> np.ndarray:
        mols = []
        valid_i = []
        for i, s in enumerate(smis):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                m.SetProp("_Name", "")
                mols.append(m)
                valid_i.append(i)
        out = np.full((len(smis), len(calc)), np.nan, dtype=np.float32)
        if mols:
            df = calc.pandas(mols, nproc=nproc, quiet=True).fill_missing()
            vals = df.to_numpy(dtype=np.float32)
            for pos, row_i in enumerate(valid_i):
                out[row_i] = vals[pos]
        out[~np.isfinite(out)] = np.nan
        return out

    raw = _raw_block(smiles)

    # Locate exact 1592 column keep mask + optional standardization stats
    stats_candidates = [
        distill_dir / "teacher_mordred1592.stats.npz",
        REPO_ROOT / "data" / "pubchem_1m" / "targets.stats.npz",
    ]
    stats_path = next((p for p in stats_candidates if p.exists()), None)
    alignment_mode = "unknown"
    aligned: np.ndarray | None = None

    if stats_path is not None:
        with np.load(stats_path) as st:
            keep = np.asarray(st["keep"], dtype=np.bool_)
            mean_k = np.asarray(st["mean"], dtype=np.float64)[keep]
            std_k = np.asarray(st["std"], dtype=np.float64)[keep]
        if len(keep) == raw.shape[1] and int(keep.sum()) == TEACHER_DIMS["mordred"]:
            # Verify on 32 PubChem rows whether teacher_mordred1592.npy is standardized or raw
            ref_smi_p = distill_dir / "smiles.txt"
            ref_npy_p = distill_dir / "teacher_mordred1592.npy"
            is_standardized = True
            if ref_smi_p.exists() and ref_npy_p.exists():
                ref_smis = [s.strip() for s in ref_smi_p.read_text().splitlines()[:32] if s.strip()]
                ref_mat = np.asarray(np.load(ref_npy_p, mmap_mode="r")[: len(ref_smis)], dtype=np.float64)
                probe_raw = _raw_block(ref_smis)[:, keep].astype(np.float64)
                probe_std = np.clip((probe_raw - mean_k[None, :]) / np.where(std_k > 1e-8, std_k, 1.0)[None, :], -6.0, 6.0)
                fin = np.isfinite(ref_mat) & np.isfinite(probe_raw)
                if bool(fin.any()):
                    err_raw = float(np.median(np.abs(ref_mat[fin] - probe_raw[fin])))
                    err_std = float(np.median(np.abs(ref_mat[fin] - probe_std[fin])))
                    is_standardized = err_std <= err_raw
            rk = raw[:, keep].astype(np.float64)
            if is_standardized:
                z = (rk - mean_k[None, :]) / np.where(std_k > 1e-8, std_k, 1.0)[None, :]
                aligned = np.where(np.isfinite(z), np.clip(z, -6.0, 6.0), np.nan).astype(np.float32)
                alignment_mode = f"stats_npz_standardized:{stats_path.name}"
            else:
                aligned = rk.astype(np.float32)
                alignment_mode = f"stats_npz_raw:{stats_path.name}"

    if aligned is None:
        # Fallback: align columns directly by computing probe on 64 rows of distill_200k
        ref_smi_p = distill_dir / "smiles.txt"
        ref_npy_p = distill_dir / "teacher_mordred1592.npy"
        if ref_smi_p.exists() and ref_npy_p.exists():
            ref_smis = [s.strip() for s in ref_smi_p.read_text().splitlines()[:64] if s.strip()]
            ref_mat = np.asarray(np.load(ref_npy_p, mmap_mode="r")[: len(ref_smis)], dtype=np.float64)
            probe_raw = _raw_block(ref_smis).astype(np.float64)
            # Match each column j of ref_mat to raw column with highest |corr| (or identical values)
            p_mu = np.nanmean(probe_raw, axis=0)
            p_sd = np.nanstd(probe_raw, axis=0)
            p_norm = np.where(np.isfinite(probe_raw) & (p_sd > 1e-12), (probe_raw - p_mu) / np.where(p_sd > 1e-12, p_sd, 1.0), 0.0)
            r_mu = np.nanmean(ref_mat, axis=0)
            r_sd = np.nanstd(ref_mat, axis=0)
            r_norm = np.where(np.isfinite(ref_mat) & (r_sd > 1e-12), (ref_mat - r_mu) / np.where(r_sd > 1e-12, r_sd, 1.0), 0.0)
            corr = (r_norm.T @ p_norm) / max(len(ref_smis), 1)
            best_cols = np.argmax(np.abs(corr), axis=1)
            # Fit linear affine scale (a*raw + b) per column on finite probe entries to match ref scale
            out = np.full((len(smiles), ref_mat.shape[1]), np.nan, dtype=np.float32)
            for j, c_idx in enumerate(best_cols):
                x_p = probe_raw[:, c_idx]
                y_p = ref_mat[:, j]
                fin = np.isfinite(x_p) & np.isfinite(y_p)
                if fin.sum() >= 3 and np.std(x_p[fin]) > 1e-8:
                    slope, intercept = np.polyfit(x_p[fin], y_p[fin], 1)
                    vals = slope * raw[:, c_idx].astype(np.float64) + intercept
                    out[:, j] = np.where(np.isfinite(vals), np.clip(vals, -6.0, 6.0), np.nan).astype(np.float32)
                else:
                    out[:, j] = raw[:, c_idx]
            aligned = out
            alignment_mode = "probe_correlation_affine_aligned"
        else:
            aligned = raw[:, : TEACHER_DIMS["mordred"]].astype(np.float32)
            alignment_mode = "fallback_prefix_1592"

    fin = np.isfinite(aligned)
    return aligned, {
        "alignment_mode": alignment_mode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_rows": len(smiles),
        "n_rows_with_any_nan": int((~fin.all(axis=1)).sum()),
        "element_nan_rate": round(float((~fin).mean()), 6),
    }


def fill_embeddings_from_pools(
    uniq_smis: list[str],
    target_dim: int,
    pools: list[tuple[Path, Path]],
) -> tuple[np.ndarray, list[int]]:
    """Fill `(len(uniq_smis), target_dim)` embedding matrix from `(smiles.txt, .npy)` pools,
    strictly guarding `src_arr.shape == (len(src_smis), target_dim)` so mismatched auxiliary
    `(smiles, extra.npy)` pairings are cleanly skipped instead of raising IndexError.
    """
    n = len(uniq_smis)
    buf = np.full((n, target_dim), np.nan, dtype=np.float32)
    filled = np.zeros(n, dtype=bool)
    can_queries = [canonical_smiles_safe(s) for s in uniq_smis]
    for p_smi, p_npy in pools:
        if filled.all() or not (p_smi.exists() and p_npy.exists()):
            continue
        src_smis = [s.strip() for s in p_smi.read_text().splitlines() if s.strip()]
        src_arr = np.load(p_npy, mmap_mode="r")
        if src_arr.ndim != 2 or int(src_arr.shape[0]) != len(src_smis) or int(src_arr.shape[1]) != target_dim:
            continue
        ex_map = {s: i for i, s in enumerate(src_smis)}
        ca_map: dict[str, int] = {}
        for i, s in enumerate(src_smis):
            cs = canonical_smiles_safe(s)
            if cs is not None and cs not in ca_map:
                ca_map[cs] = i
        hit_dst = []
        hit_src = []
        for dst_i, s in enumerate(uniq_smis):
            if filled[dst_i]:
                continue
            if s in ex_map:
                hit_dst.append(dst_i)
                hit_src.append(ex_map[s])
            elif can_queries[dst_i] is not None and can_queries[dst_i] in ca_map:
                hit_dst.append(dst_i)
                hit_src.append(ca_map[can_queries[dst_i]])
        if hit_dst:
            vals = np.asarray(src_arr[np.asarray(hit_src, dtype=np.int64)], dtype=np.float32)
            buf[hit_dst] = vals
            filled[hit_dst] = True
    missing_idx = [i for i in range(n) if not filled[i]]
    return buf, missing_idx


def ensure_downstream_4t_cache(
    *,
    suite: str,
    smiles: list[str],
    cache_dir: Path,
    distill_dir: Path,
    bench_dir: Path,
    device: torch.device,
    minimol_python: Path | None = None,
    monroe_python: Path | None = None,
    monroe_ckpt: Path | None = None,
    extra_minimol_pools: list[tuple[Path, Path]] | None = None,
    extra_monroe_pools: list[tuple[Path, Path]] | None = None,
    refresh_cache: bool = False,
    mordred_nproc: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build or reuse cached 4-teacher matrices (`chemeleon`, `minimol`, `monroe`, `mordred`)
    for downstream benchmark SMILES, reusing existing `.npy` pools and invoking `scripts/teachers/`
    extractors for any uncovered molecules. Also exports `{suite}_missing_{minimol,monroe}.txt`
    whenever rows remain uncovered so isolated teacher venvs can extract them cleanly.
    """
    from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg

    cache_dir.mkdir(parents=True, exist_ok=True)
    smi_p = cache_dir / f"{suite}_smiles.txt"
    meta_p = cache_dir / f"{suite}_cache_meta.json"

    # Fast path: reuse existing cache if complete and no refresh requested
    if (
        not refresh_cache
        and smi_p.exists()
        and all((cache_dir / f"{suite}_{t}{d}.npy").exists() for t, d in TEACHER_DIMS.items())
    ):
        existing_smis = [s.strip() for s in smi_p.read_text().splitlines() if s.strip()]
        if existing_smis == smiles:
            blocks, meta = load_cached_4t_suite(cache_dir, suite, smiles)
            return blocks, meta

    uniq_smis = list(dict.fromkeys(smiles))
    n = len(uniq_smis)
    cache_meta: dict[str, Any] = {"suite": suite, "n_unique_smiles": n, "teachers": {}}

    def _fill_from_pools(target_dim: int, pools: list[tuple[Path, Path]]) -> tuple[np.ndarray, list[int]]:
        return fill_embeddings_from_pools(uniq_smis, target_dim, pools)

    # 1. CheMeleon-2048 (always locally extractable on GPU)
    t_c0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    mp_c, agg_c = _load_mp_and_agg(str(bench_dir / "chemeleon_mp.pt"))
    chem_n_params = int(sum(p.numel() for p in mp_c.parameters()) + sum(p.numel() for p in agg_c.parameters()))
    X_chem = _encode_smiles_frozen(mp_c.to(device), agg_c.to(device), uniq_smis, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    chem_vram = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
    del mp_c, agg_c
    if device.type == "cuda":
        torch.cuda.empty_cache()
    chem_s = time.perf_counter() - t_c0
    np.save(cache_dir / f"{suite}_chemeleon2048.npy", X_chem)
    cache_meta["teachers"]["chemeleon"] = {
        "n_rows": n,
        "n_extracted_fresh": n,
        "n_complete_rows": int(np.isfinite(X_chem).all(axis=1).sum()),
        "n_params": chem_n_params,
        "elapsed_s": round(chem_s, 3),
        "per_mol_encode_ms": round(1000.0 * chem_s / max(n, 1), 4),
        "peak_vram_mb": round(chem_vram, 1),
    }

    # 2. MiniMol-512 (reuse external/distill/extra pools + extract missing via scripts/teachers/extract_minimol.py)
    t_m0 = time.perf_counter()
    mm_pools: list[tuple[Path, Path]] = [
        (cache_dir / f"{suite}_missing_minimol.txt", cache_dir / f"{suite}_minimol512_extra.npy"),
        (cache_dir / f"{suite}_smiles.txt", cache_dir / f"{suite}_minimol512_extra.npy"),
        (bench_dir / "external" / "minimol512.smiles.txt", bench_dir / "external" / "minimol512.npy"),
        (distill_dir / "smiles.txt", distill_dir / "teacher_minimol512.npy"),
    ]
    if extra_minimol_pools:
        mm_pools = list(extra_minimol_pools) + mm_pools
    X_mini, mm_missing = _fill_from_pools(512, mm_pools)
    mm_note = "reused_from_pools"
    mm_extracted_n = 0
    mm_extract_s = 0.0
    if mm_missing:
        (cache_dir / f"{suite}_missing_minimol.txt").write_text("\n".join(uniq_smis[i] for i in mm_missing) + "\n")
        py_mm = _find_python_with_module(
            "minimol",
            minimol_python,
            [
                Path.home() / "ghq" / "github.com" / "graphcore-research" / "minimol" / ".venv" / "bin" / "python",
                REPO_ROOT / ".venv-minimol" / "bin" / "python",
                Path.home() / "venvs" / "minimol" / "bin" / "python",
                Path.home() / "miniconda3" / "envs" / "minimol" / "bin" / "python",
            ],
        )
        if py_mm is not None:
            t_mm_ex = time.perf_counter()
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                s_in = td_p / "missing.txt"
                n_out = td_p / "minimol.npy"
                s_in.write_text("\n".join(uniq_smis[i] for i in mm_missing) + "\n")
                r = subprocess.run(
                    [str(py_mm), str(REPO_ROOT / "scripts/teachers/extract_minimol.py"), "--smiles", str(s_in), "--out", str(n_out)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if r.returncode == 0 and n_out.exists():
                    arr_new = np.load(n_out).astype(np.float32)
                    X_mini[mm_missing] = arr_new
                    mm_extracted_n = len(mm_missing)
                    mm_extract_s = time.perf_counter() - t_mm_ex
                    mm_note = f"extracted_{len(mm_missing)}_via_{py_mm}"
                else:
                    mm_note = f"extractor_failed_rc{r.returncode}: {r.stderr[-300:]}"
        else:
            mm_note = f"missing_{len(mm_missing)}_rows_exported_to_{suite}_missing_minimol.txt"
    np.save(cache_dir / f"{suite}_minimol512.npy", X_mini)
    mm_fin = np.isfinite(X_mini)
    cache_meta["teachers"]["minimol"] = {
        "n_rows": n,
        "n_complete_rows": int(mm_fin.all(axis=1).sum()),
        "n_failed_rows": int((~mm_fin.all(axis=1)).sum()),
        "n_from_pools": int(n - len(mm_missing)),
        "n_extracted_fresh": int(mm_extracted_n),
        "elapsed_s": round(time.perf_counter() - t_m0, 2),
        "per_mol_encode_ms": round(1000.0 * mm_extract_s / mm_extracted_n, 4) if mm_extracted_n > 0 else None,
        "note": mm_note,
    }

    # 3. Monroe-720 (reuse external/biogen/distill/extra pools + extract missing via scripts/teachers/extract_monroe.py)
    t_mo0 = time.perf_counter()
    mo_pools: list[tuple[Path, Path]] = [
        (cache_dir / f"{suite}_missing_monroe.txt", cache_dir / f"{suite}_monroe720_extra.npy"),
        (cache_dir / f"{suite}_smiles.txt", cache_dir / f"{suite}_monroe720_extra.npy"),
        (bench_dir / "external" / "monroe720.smiles.txt", bench_dir / "external" / "monroe720.npy"),
        (bench_dir / "biogen" / "external" / "monroe720.smiles.txt", bench_dir / "biogen" / "external" / "monroe720.npy"),
        (distill_dir / "smiles.txt", distill_dir / "teacher_monroe720.npy"),
    ]
    if extra_monroe_pools:
        mo_pools = list(extra_monroe_pools) + mo_pools
    X_monr, mo_missing = _fill_from_pools(720, mo_pools)
    mo_note = "reused_from_pools"
    mo_extracted_n = 0
    mo_extract_s = 0.0
    if mo_missing:
        (cache_dir / f"{suite}_missing_monroe.txt").write_text("\n".join(uniq_smis[i] for i in mo_missing) + "\n")
        py_mo = _find_python_with_module(
            "monroe",
            monroe_python,
            [
                Path.home() / "ghq" / "github.com" / "blazejba" / "monroe" / ".venv" / "bin" / "python",
                REPO_ROOT / ".venv-monroe" / "bin" / "python",
                Path.home() / "venvs" / "monroe" / "bin" / "python",
                Path.home() / "miniconda3" / "envs" / "monroe" / "bin" / "python",
            ],
        )
        ckpt_candidates = ([monroe_ckpt] if monroe_ckpt is not None else []) + [
            Path.home() / "ghq" / "github.com" / "blazejba" / "monroe" / "checkpoint",
            Path.home() / "ghq" / "github.com" / "blazejba" / "Monroe" / "checkpoints" / "default",
            Path.home() / "Monroe" / "checkpoints" / "default",
            REPO_ROOT / "data" / "monroe_ckpt",
        ]
        ckpt_found = next((p for p in ckpt_candidates if p is not None and p.exists()), None)
        if py_mo is not None and ckpt_found is not None:
            t_mo_ex = time.perf_counter()
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                s_in = td_p / "missing.txt"
                n_out = td_p / "monroe.npy"
                s_in.write_text("\n".join(uniq_smis[i] for i in mo_missing) + "\n")
                r = subprocess.run(
                    [
                        str(py_mo),
                        str(REPO_ROOT / "scripts/teachers/extract_monroe.py"),
                        "--smiles",
                        str(s_in),
                        "--out",
                        str(n_out),
                        "--ckpt",
                        str(ckpt_found),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if r.returncode == 0 and n_out.exists():
                    arr_new = np.load(n_out).astype(np.float32)
                    X_monr[mo_missing] = arr_new
                    mo_extracted_n = len(mo_missing)
                    mo_extract_s = time.perf_counter() - t_mo_ex
                    mo_note = f"extracted_{len(mo_missing)}_via_{py_mo}"
                else:
                    mo_note = f"extractor_failed_rc{r.returncode}: {r.stderr[-300:]}"
        else:
            mo_note = f"missing_{len(mo_missing)}_rows_exported_to_{suite}_missing_monroe.txt"
    np.save(cache_dir / f"{suite}_monroe720.npy", X_monr)
    mo_fin = np.isfinite(X_monr)
    cache_meta["teachers"]["monroe"] = {
        "n_rows": n,
        "n_complete_rows": int(mo_fin.all(axis=1).sum()),
        "n_conformer_or_extract_failures": int((~mo_fin.all(axis=1)).sum()),
        "failure_rate": round(float((~mo_fin.all(axis=1)).mean()), 5),
        "n_from_pools": int(n - len(mo_missing)),
        "n_extracted_fresh": int(mo_extracted_n),
        "elapsed_s": round(time.perf_counter() - t_mo0, 2),
        "per_mol_encode_ms": round(1000.0 * mo_extract_s / mo_extracted_n, 4) if mo_extracted_n > 0 else None,
        "note": mo_note,
    }

    # 4. Mordred-1592 (reuse distill_200k matches + compute remaining aligned to exact 1592 cols)
    t_md0 = time.perf_counter()
    X_mord, md_missing = _fill_from_pools(1592, [(distill_dir / "smiles.txt", distill_dir / "teacher_mordred1592.npy")])
    md_align_meta: dict[str, Any] = {"alignment_mode": "reused_from_distill_200k"}
    md_extracted_n = 0
    md_extract_s = 0.0
    if md_missing:
        t_md_ex = time.perf_counter()
        arr_md, md_align_meta = _compute_mordred_aligned_1592(
            [uniq_smis[i] for i in md_missing], distill_dir=distill_dir, nproc=mordred_nproc
        )
        X_mord[md_missing] = arr_md
        md_extracted_n = len(md_missing)
        md_extract_s = time.perf_counter() - t_md_ex
    np.save(cache_dir / f"{suite}_mordred1592.npy", X_mord)
    md_fin = np.isfinite(X_mord)
    cache_meta["teachers"]["mordred"] = {
        "n_rows": n,
        "n_complete_rows": int(md_fin.all(axis=1).sum()),
        "n_rows_with_any_nan": int((~md_fin.all(axis=1)).sum()),
        "element_nan_rate": round(float((~md_fin).mean()), 6),
        "n_from_pools": int(n - len(md_missing)),
        "n_extracted_fresh": int(md_extracted_n),
        "elapsed_s": round(time.perf_counter() - t_md0, 2),
        "per_mol_encode_ms": round(1000.0 * md_extract_s / md_extracted_n, 4) if md_extracted_n > 0 else None,
        **md_align_meta,
    }

    smi_p.write_text("\n".join(uniq_smis) + "\n")
    assert_all_finite_json(cache_meta, f"teacher_cache_meta_{suite}")
    meta_p.write_text(json.dumps(cache_meta, indent=2) + "\n")

    blocks, meta = load_cached_4t_suite(cache_dir, suite, smiles)
    return blocks, meta


# ---------------------------------------------------------------------------
# 5. Downstream Evaluation Engine (ExpansionRx-9 + External-11)
# ---------------------------------------------------------------------------


def _std_clip(X_tr: np.ndarray, X_te: np.ndarray, clip_val: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(X_tr.astype(np.float64))
    sc.scale_ = np.where(sc.scale_ < 1e-8, 1.0, sc.scale_)
    return (
        np.clip(sc.transform(X_tr.astype(np.float64)), -clip_val, clip_val).astype(np.float32),
        np.clip(sc.transform(X_te.astype(np.float64)), -clip_val, clip_val).astype(np.float32),
    )


def _eval_tabpfn_safe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    task_type: str,
    weights: dict[str, str | None],
    *,
    seed: int = 42,
) -> tuple[np.ndarray | None, float, float, str | None]:
    """Run TabPFN-3.5 with explicit OOM guard & timing/VRAM capture."""
    from baby_chemeleon.tabular_eval import _fit_predict_one_fold

    Xtr_s, Xte_s = _std_clip(X_tr, X_te, clip_val=10.0)
    try:
        yp, dt, vram = _fit_predict_one_fold(
            "tabpfn35-full",
            task_type,  # type: ignore[arg-type]
            Xtr_s,
            y_tr.astype(np.float32),
            np.empty((0, Xtr_s.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            Xte_s,
            weights=weights,
            seed=seed,
        )
        return np.asarray(yp, dtype=np.float64), float(dt), float(vram), None
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return None, 0.0, 0.0, f"OOM_OR_RUNTIME_ERROR: {exc}"


def _encode_student_timed(
    ckpt_path: Path,
    smiles: list[str],
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    from baby_chemeleon.eval import _encode_smiles_frozen, _load_mp_and_agg

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    mp, agg = _load_mp_and_agg(str(ckpt_path))
    n_params = int(sum(p.numel() for p in mp.parameters()) + sum(p.numel() for p in agg.parameters()))
    Z = _encode_smiles_frozen(mp.to(device), agg.to(device), smiles, device=device, batch_size=512).cpu().numpy().astype(np.float32)
    dt = time.perf_counter() - t0
    vram = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
    del mp, agg
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return Z, {
        "n_params": n_params,
        "encode_s": round(dt, 3),
        "per_mol_encode_ms": round(1000.0 * dt / max(len(smiles), 1), 4),
        "peak_vram_mb": round(vram, 1),
    }


def _load_suite_tasks(suite: str, bench_dir: Path, *, pilot: bool = False) -> list[dict[str, Any]]:
    """Load standardized task descriptors for `expansionrx` or `external11` (audited grouped TDC)."""
    tasks: list[dict[str, Any]] = []
    if suite == "expansionrx":
        from baby_chemeleon.benchmarks import load_benchmark_suite

        eps = [e for e in load_benchmark_suite("openadmet-expansionrx", bench_dir) if e.suite == "openadmet-expansionrx"]
        if pilot:
            eps = eps[:2]
        for ep in eps:
            tasks.append(
                {
                    "suite": "expansionrx",
                    "name": ep.name,
                    "task_type": "regression",
                    "metric": "rae",
                    "higher_is_better": False,
                    "smiles_train": list(ep.smiles_train),
                    "y_train": np.asarray(ep.y_train, dtype=np.float64),
                    "smiles_test": list(ep.smiles_test),
                    "y_test": np.asarray(ep.y_test, dtype=np.float64),
                    "scaffolds_test": [murcko_scaffold_safe(s) for s in ep.smiles_test],
                }
            )
    elif suite == "external11":
        import pandas as pd
        from exp_rev_s2_a1_external_and_mrl_cv import _download_or_load_s2_tasks

        ext_cache = bench_dir / "external_untouched_s2"
        ext_tasks = _download_or_load_s2_tasks(ext_cache)
        if pilot:
            ext_tasks = [t for t in ext_tasks if t.name in ("ASAP_LogD", "TDC_HIA_Hou")]
        for t in ext_tasks:
            if t.suite == "tdc_untouched_cls":
                # Read TDC_*.tab directly in raw file order to match P0 and P3 splits bit-for-bit
                df = pd.read_csv(ext_cache / f"{t.name}.tab", sep="\t")
                sm_all: list[str] = []
                y_all: list[float] = []
                for s, v in zip(df["Drug"], df["Y"], strict=True):
                    cs = canonical_smiles_safe(s)
                    if cs is not None and np.isfinite(v):
                        sm_all.append(cs)
                        y_all.append(float(v))
                y_arr = np.asarray(y_all, dtype=np.float64)
                sp = murcko_split_80_20_grouped(sm_all, y_arr)
                tri, tei = sp["train_idx"], sp["test_idx"]
                sm_tr = [sm_all[int(i)] for i in tri]
                y_tr = y_arr[tri]
                sm_te = [sm_all[int(i)] for i in tei]
                y_te = y_arr[tei]
            else:
                sm_tr, y_tr = list(t.smiles_train), np.asarray(t.y_train, dtype=np.float64)
                sm_te, y_te = list(t.smiles_test), np.asarray(t.y_test, dtype=np.float64)
            tasks.append(
                {
                    "suite": "external11",
                    "name": t.name,
                    "task_type": t.task_type,
                    "metric": t.metric,
                    "higher_is_better": bool(t.higher_is_better),
                    "smiles_train": sm_tr,
                    "y_train": y_tr,
                    "smiles_test": sm_te,
                    "y_test": y_te,
                    "scaffolds_test": [murcko_scaffold_safe(s) for s in sm_te],
                }
            )
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    return tasks


def evaluate_suite_all_arms(
    *,
    suite: str,
    out_dir: Path,
    transforms_dir: Path,
    ckpts_dir: Path,
    cache_dir: Path,
    distill_dir: Path,
    bench_dir: Path,
    pretrain_summary: dict[str, Any],
    device: torch.device,
    pilot: bool = False,
    n_boot: int = DEFAULT_BOOT_B,
    minimol_python: Path | None = None,
    monroe_python: Path | None = None,
    monroe_ckpt: Path | None = None,
    extra_minimol_pools: list[tuple[Path, Path]] | None = None,
    extra_monroe_pools: list[tuple[Path, Path]] | None = None,
    refresh_cache: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Evaluate all P2 arms on `suite` under BOTH `all_row` (imputed+mask) AND `complete_case`."""
    from baby_chemeleon.tabular_eval import resolve_default_weights

    t0_suite = time.perf_counter()
    weights = resolve_default_weights()
    tasks = _load_suite_tasks(suite, bench_dir, pilot=pilot)
    uniq_smis = list(dict.fromkeys([s for t in tasks for s in t["smiles_train"] + t["smiles_test"]]))
    s2i = {s: i for i, s in enumerate(uniq_smis)}

    # 1. Ensure 4-teacher downstream cache
    blocks_4t, cache_cov = ensure_downstream_4t_cache(
        suite=suite,
        smiles=uniq_smis,
        cache_dir=cache_dir,
        distill_dir=distill_dir,
        bench_dir=bench_dir,
        device=device,
        minimol_python=minimol_python,
        monroe_python=monroe_python,
        monroe_ckpt=monroe_ckpt,
        extra_minimol_pools=extra_minimol_pools,
        extra_monroe_pools=extra_monroe_pools,
        refresh_cache=refresh_cache,
    )

    # 2. Load 190k transforms
    pre_4t_bb, pca_4t_bb_512 = load_pretrain_transform_npz(transforms_dir / "4t_190k_rofe_512.npz")
    X_4t_bb, _, cov_4t_bb = transform_4t_blocks(pre_4t_bb, blocks_4t)
    mask_4t = cov_4t_bb["teacher_row_valid_mask"]  # (N, 4)
    complete_mask_all = cov_4t_bb["complete_row_mask"]  # (N,) bool

    has_eq = (transforms_dir / "4t_190k_rofe_512_equal_feature.npz").exists()
    if has_eq:
        pre_4t_eq, pca_4t_eq_512 = load_pretrain_transform_npz(transforms_dir / "4t_190k_rofe_512_equal_feature.npz")
        X_4t_eq, _, _ = transform_4t_blocks(pre_4t_eq, blocks_4t)

    pre_chem, pca_chem_512 = load_pretrain_transform_npz(transforms_dir / "chem_190k_rofe_512.npz")
    X_chem_proc, _, _ = transform_4t_blocks(pre_chem, {"chemeleon": blocks_4t["chemeleon"]})

    pre_monr, pca_monr_512 = load_pretrain_transform_npz(transforms_dir / "monroe_190k_rofe_512.npz")
    X_monr_proc, _, cov_monr = transform_4t_blocks(pre_monr, {"monroe": blocks_4t["monroe"]})
    mask_monr = cov_monr["teacher_row_valid_mask"]  # (N, 1)

    rot_seeds_run = (ROT_SEEDS[0],) if pilot else ROT_SEEDS
    ae_seeds_run = (AE_SEEDS[0],) if pilot else AE_SEEDS

    # Precompute representation matrices per arm: arm_name -> list of (seed_label, matrix_all_rows, extra_mask_or_None)
    arm_mats: dict[str, list[tuple[str, np.ndarray, np.ndarray | None]]] = {}
    arm_timing: dict[str, dict[str, float]] = defaultdict(lambda: {"transform_s": 0.0, "tfm_infer_s": 0.0, "peak_vram_mb": 0.0})
    student_encode_meta: dict[str, dict[str, Any]] = {}

    # Single-teacher baselines
    arm_mats["CheMeleon-2048"] = [("fixed", blocks_4t["chemeleon"], None)]

    t_tr = time.perf_counter()
    arm_mats["CheM-190k-PCA-512"] = [("fixed", apply_unlabeled_pca_rofe(pca_chem_512, X_chem_proc, None), None)]
    arm_timing["CheM-190k-PCA-512"]["transform_s"] += time.perf_counter() - t_tr

    t_tr = time.perf_counter()
    arm_mats["CheM-190k-RoFE-512"] = [
        (f"rot{rs}", apply_unlabeled_pca_rofe(pca_chem_512, X_chem_proc, rs), None) for rs in rot_seeds_run
    ]
    arm_timing["CheM-190k-RoFE-512"]["transform_s"] += time.perf_counter() - t_tr

    arm_mats["Monroe-720"] = [("fixed", X_monr_proc, mask_monr)]
    t_tr = time.perf_counter()
    arm_mats["Monroe-190k-RoFE-512"] = [
        (f"rot{rs}", apply_unlabeled_pca_rofe(pca_monr_512, X_monr_proc, rs), mask_monr) for rs in rot_seeds_run
    ]
    arm_timing["Monroe-190k-RoFE-512"]["transform_s"] += time.perf_counter() - t_tr

    for s_name, rel_p in SINGLE_TEACHER_STUDENT_CKPTS.items():
        ckpt_p = REPO_ROOT / rel_p
        if ckpt_p.exists():
            Zs, em = _encode_student_timed(ckpt_p, uniq_smis, device)
            arm_mats[s_name] = [("s1701", Zs[:, :512], None)]
            student_encode_meta[s_name] = em

    # Matched 4T pretrain-fit PCA / RoFE
    t_tr = time.perf_counter()
    arm_mats["4T-190k-PCA-512"] = [("fixed", apply_unlabeled_pca_rofe(pca_4t_bb_512, X_4t_bb, None), mask_4t)]
    arm_timing["4T-190k-PCA-512"]["transform_s"] += time.perf_counter() - t_tr

    t_tr = time.perf_counter()
    arm_mats["4T-190k-RoFE-512"] = [
        (f"rot{rs}", apply_unlabeled_pca_rofe(pca_4t_bb_512, X_4t_bb, rs), mask_4t) for rs in rot_seeds_run
    ]
    arm_timing["4T-190k-RoFE-512"]["transform_s"] += time.perf_counter() - t_tr

    if has_eq:
        t_tr = time.perf_counter()
        arm_mats["4T-190k-RoFE-512-eqfeat"] = [
            (f"rot{rs}", apply_unlabeled_pca_rofe(pca_4t_eq_512, X_4t_eq, rs), mask_4t) for rs in rot_seeds_run
        ]
        arm_timing["4T-190k-RoFE-512-eqfeat"]["transform_s"] += time.perf_counter() - t_tr

    # Auxiliary 64d / 128d 4T-190k-RoFE (logged without test-set best-d selection)
    for d_aux in (64, 128):
        aux_p = transforms_dir / f"4t_190k_rofe_{d_aux}.npz"
        if aux_p.exists():
            _, pca_aux = load_pretrain_transform_npz(aux_p)
            arm_mats[f"4T-190k-RoFE-{d_aux}"] = [
                (f"rot{rs}", apply_unlabeled_pca_rofe(pca_aux, X_4t_bb, rs), mask_4t) for rs in rot_seeds_run
            ]

    # 4T Linear & MLP Autoencoders (3 seeds)
    for linear_only, arm_name, prefix in [
        (True, "4T-Linear-512", "4t_linear_512"),
        (False, "4T-MLP-AE-512", "4t_mlp_ae_512"),
    ]:
        seed_entries = []
        t_tr = time.perf_counter()
        for sd in ae_seeds_run:
            ckpt_p = ckpts_dir / f"{prefix}_s{sd}.pt"
            if not ckpt_p.exists():
                continue
            model = MaskedTeacherAutoencoder(
                in_dim=X_4t_bb.shape[1], bottleneck_dim=512, hidden_dim=1024, linear_only=linear_only
            )
            model.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
            Z_ae = encode_with_ae(model, X_4t_bb, device=device)
            del model
            seed_entries.append((f"s{sd}", Z_ae, mask_4t))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if seed_entries:
            arm_mats[arm_name] = seed_entries
            arm_timing[arm_name]["transform_s"] += time.perf_counter() - t_tr

    # Raw 4T-concat-4872 (OOM-guarded during TabPFN evaluation)
    arm_mats["4T-concat-4872"] = [("fixed", X_4t_bb, mask_4t)]

    # Locked Baby-Omni[:512] (3 seeds 1701, 42, 2026)
    omni_seeds = (1701,) if pilot else (1701, 42, 2026)
    omni_entries = []
    for sd in omni_seeds:
        ckpt_p = REPO_ROOT / OMNI_SEED_CKPTS[sd]
        if ckpt_p.exists():
            Zo, em = _encode_student_timed(ckpt_p, uniq_smis, device)
            omni_entries.append((f"s{sd}", Zo[:, :512], None))
            if sd == 1701:
                student_encode_meta["Baby-Omni_512"] = em
    if omni_entries:
        arm_mats["Baby-Omni_512"] = omni_entries

    # 3. Evaluate every arm across all tasks (all_row AND complete_case)
    # Predictions stored as preds[regime][arm_name][seed_idx][task_name] -> np.ndarray
    preds_all_row: dict[str, list[dict[str, np.ndarray]]] = {}
    preds_complete: dict[str, list[dict[str, np.ndarray]]] = {}
    scores_all_row: dict[str, list[dict[str, float]]] = {}
    scores_complete: dict[str, list[dict[str, float]]] = {}
    arm_seed_labels: dict[str, list[str]] = {}
    oom_log: dict[str, dict[str, str]] = {}
    train_rofe_effective_widths: dict[str, int] = {}
    task_coverage_summary: dict[str, Any] = {}

    for t in tasks:
        tei = np.array([s2i[s] for s in t["smiles_test"]], dtype=np.int64)
        cc_te = complete_mask_all[tei]
        task_coverage_summary[t["name"]] = {
            "n_train": int(len(t["y_train"])),
            "n_test_all": int(len(t["y_test"])),
            "n_test_complete_case": int(cc_te.sum()),
            "complete_case_rate": round(float(cc_te.mean()), 5),
        }

    # Evaluate static precomputed arms
    for arm_name, seed_list in arm_mats.items():
        arm_seed_labels[arm_name] = [lbl for lbl, _, _ in seed_list]
        preds_all_row[arm_name] = [{} for _ in seed_list]
        preds_complete[arm_name] = [{} for _ in seed_list]
        scores_all_row[arm_name] = [{} for _ in seed_list]
        scores_complete[arm_name] = [{} for _ in seed_list]

        for si, (slbl, Z_mat, extra_mask) in enumerate(seed_list):
            for t in tasks:
                tri = np.array([s2i[s] for s in t["smiles_train"]], dtype=np.int64)
                tei = np.array([s2i[s] for s in t["smiles_test"]], dtype=np.int64)
                cc_te = complete_mask_all[tei]
                Xtr_all = np.hstack([Z_mat[tri], extra_mask[tri]]) if extra_mask is not None else Z_mat[tri]
                Xte_all = np.hstack([Z_mat[tei], extra_mask[tei]]) if extra_mask is not None else Z_mat[tei]
                yp, dt, vram, err = _eval_tabpfn_safe(
                    Xtr_all, t["y_train"], Xte_all, t["task_type"], weights, seed=42
                )
                arm_timing[arm_name]["tfm_infer_s"] += dt
                arm_timing[arm_name]["peak_vram_mb"] = max(arm_timing[arm_name]["peak_vram_mb"], vram)
                if yp is None:
                    oom_log.setdefault(arm_name, {})[f"{t['name']}:{slbl}"] = err or "unknown_error"
                    continue
                preds_all_row[arm_name][si][t["name"]] = yp
                scores_all_row[arm_name][si][t["name"]] = compute_metric_safe(t["y_test"], yp, t["metric"])
                if int(cc_te.sum()) >= 5:
                    preds_complete[arm_name][si][t["name"]] = yp[cc_te]
                    scores_complete[arm_name][si][t["name"]] = compute_metric_safe(
                        t["y_test"][cc_te], yp[cc_te], t["metric"]
                    )

    # Evaluate train-fold-fit `4T-train-RoFE-512` (explicitly logging effective width min(512, N_train-1))
    arm_name = "4T-train-RoFE-512"
    arm_seed_labels[arm_name] = [f"rot{rs}" for rs in rot_seeds_run]
    preds_all_row[arm_name] = [{} for _ in rot_seeds_run]
    preds_complete[arm_name] = [{} for _ in rot_seeds_run]
    scores_all_row[arm_name] = [{} for _ in rot_seeds_run]
    scores_complete[arm_name] = [{} for _ in rot_seeds_run]
    for t in tasks:
        tri = np.array([s2i[s] for s in t["smiles_train"]], dtype=np.int64)
        tei = np.array([s2i[s] for s in t["smiles_test"]], dtype=np.int64)
        cc_te = complete_mask_all[tei]
        t_tr = time.perf_counter()
        k_eff = effective_train_pca_width(len(tri), 512, X_4t_bb.shape[1])
        train_rofe_effective_widths[t["name"]] = int(k_eff)
        pca_tr = PCA(n_components=k_eff, whiten=False, random_state=42)
        Ztr_p = pca_tr.fit_transform(X_4t_bb[tri].astype(np.float64))
        Zte_p = pca_tr.transform(X_4t_bb[tei].astype(np.float64))
        arm_timing[arm_name]["transform_s"] += time.perf_counter() - t_tr
        for si, rs in enumerate(rot_seeds_run):
            R = np.asarray(ortho_group.rvs(dim=k_eff, random_state=np.random.default_rng(rs)), dtype=np.float64)
            Xtr_r = np.hstack([(Ztr_p @ R).astype(np.float32), mask_4t[tri]])
            Xte_r = np.hstack([(Zte_p @ R).astype(np.float32), mask_4t[tei]])
            yp, dt, vram, err = _eval_tabpfn_safe(Xtr_r, t["y_train"], Xte_r, t["task_type"], weights, seed=42)
            arm_timing[arm_name]["tfm_infer_s"] += dt
            arm_timing[arm_name]["peak_vram_mb"] = max(arm_timing[arm_name]["peak_vram_mb"], vram)
            if yp is None:
                oom_log.setdefault(arm_name, {})[f"{t['name']}:rot{rs}"] = err or "unknown_error"
                continue
            preds_all_row[arm_name][si][t["name"]] = yp
            scores_all_row[arm_name][si][t["name"]] = compute_metric_safe(t["y_test"], yp, t["metric"])
            if int(cc_te.sum()) >= 5:
                preds_complete[arm_name][si][t["name"]] = yp[cc_te]
                scores_complete[arm_name][si][t["name"]] = compute_metric_safe(
                    t["y_test"][cc_te], yp[cc_te], t["metric"]
                )

    # 4. Aggregate per-seed & mean metrics cleanly (NEVER prediction-ensembled!)
    def _summarize_regime(scores_dict: dict[str, list[dict[str, float]]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for aname, seed_scores in scores_dict.items():
            per_seed_macro: dict[str, float] = {}
            per_task_vals: dict[str, list[float]] = defaultdict(list)
            for lbl, smap in zip(arm_seed_labels[aname], seed_scores, strict=True):
                if len(smap) == len(tasks) and all(math.isfinite(v) for v in smap.values()):
                    per_seed_macro[lbl] = round(float(np.mean(list(smap.values()))), 5)
                for tn, v in smap.items():
                    if math.isfinite(v):
                        per_task_vals[tn].append(float(v))
            vals = list(per_seed_macro.values())
            out[aname] = {
                "n_seeds_complete": len(vals),
                "per_seed_suite_mean": per_seed_macro,
                "suite_mean_across_seeds": round(float(np.mean(vals)), 5) if vals else None,
                "suite_sd_across_seeds": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0,
                "per_task_mean": {tn: round(float(np.mean(vs)), 5) for tn, vs in per_task_vals.items()},
                "oom_errors": oom_log.get(aname, {}),
            }
        return out

    # Prepare task dicts for complete-case and all-row bootstrap
    tasks_all = [
        {
            "name": t["name"],
            "metric": t["metric"],
            "higher_is_better": t["higher_is_better"],
            "y_test": t["y_test"],
            "smiles": t["smiles_test"],
            "scaffolds": t["scaffolds_test"],
        }
        for t in tasks
    ]
    tasks_cc = []
    for t in tasks:
        tei = np.array([s2i[s] for s in t["smiles_test"]], dtype=np.int64)
        cc_te = complete_mask_all[tei]
        if int(cc_te.sum()) >= 5:
            tasks_cc.append(
                {
                    "name": t["name"],
                    "metric": t["metric"],
                    "higher_is_better": t["higher_is_better"],
                    "y_test": t["y_test"][cc_te],
                    "smiles": [s for s, ok in zip(t["smiles_test"], cc_te, strict=True) if ok],
                    "scaffolds": [sc for sc, ok in zip(t["scaffolds_test"], cc_te, strict=True) if ok],
                }
            )

    def _filter_complete_arms(preds_dict: dict[str, list[dict[str, np.ndarray]]], tlist: list[dict[str, Any]]) -> dict[str, list[dict[str, np.ndarray]]]:
        req = {t["name"] for t in tlist}
        out = {}
        for aname, slist in preds_dict.items():
            ok_seeds = [smap for smap in slist if req.issubset(smap.keys())]
            if ok_seeds:
                out[aname] = ok_seeds
        return out

    holm_all_row = evaluate_p2_primary_holm_contrasts(
        f"{suite}_all_row",
        tasks_all,
        _filter_complete_arms(preds_all_row, tasks_all),
        n_boot=n_boot,
    )
    holm_complete = (
        evaluate_p2_primary_holm_contrasts(
            f"{suite}_complete_case",
            tasks_cc,
            _filter_complete_arms(preds_complete, tasks_cc),
            n_boot=n_boot,
        )
        if tasks_cc
        else {"note": "Insufficient complete-case test rows across all 4 teachers"}
    )

    suite_payload = {
        "suite": suite,
        "retrospective_note": (
            "Retrospective locked evaluation (excluded from initial design; audited grouped Murcko splits on TDC)."
            if suite == "external11"
            else "Official blind OpenADMET ExpansionRx-9 split."
        ),
        "n_tasks": len(tasks),
        "n_unique_smiles": len(uniq_smis),
        "teacher_cache_coverage": cache_cov,
        "four_teacher_suite_coverage": {k: v for k, v in cov_4t_bb.items() if k not in ("complete_row_mask", "teacher_row_valid_mask")},
        "per_task_coverage": task_coverage_summary,
        "train_rofe_effective_widths": train_rofe_effective_widths,
        "arms_all_row": _summarize_regime(scores_all_row),
        "arms_complete_case": _summarize_regime(scores_complete),
        "primary_holm_all_row": holm_all_row,
        "primary_holm_complete_case": holm_complete,
        "oom_log": oom_log,
        "student_encode_meta": student_encode_meta,
        "elapsed_s": round(time.perf_counter() - t0_suite, 2),
    }
    return suite_payload, dict(arm_timing)


# ---------------------------------------------------------------------------
# 6. Main Orchestrator: 190k Pretrain Fit + Downstream Evaluation + Ledger
# ---------------------------------------------------------------------------


def run_p2_matched_teachers(
    *,
    out_dir: Path,
    balancing: str = "block_balanced",
    pilot: bool = False,
    skip_pretrain: bool = False,
    skip_downstream: bool = False,
    resume_suites: bool = False,
    prepare_cache_only: bool = False,
    refresh_cache: bool = False,
    suites: tuple[str, ...] = ("expansionrx", "external11"),
    n_boot: int = DEFAULT_BOOT_B,
    minimol_python: Path | None = None,
    monroe_python: Path | None = None,
    monroe_ckpt: Path | None = None,
    extra_minimol_pools: list[tuple[Path, Path]] | None = None,
    extra_monroe_pools: list[tuple[Path, Path]] | None = None,
) -> dict[str, Any]:
    """Execute full P2 matched 4-teacher controls on WSL2."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    distill_dir = REPO_ROOT / "data" / "distill_200k"
    bench_dir = REPO_ROOT / "data" / "benchmarks"
    transforms_dir = out_dir / "transforms"
    ckpts_dir = out_dir / "ckpts"
    cache_dir = out_dir / "teacher_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    transforms_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    pretrain_json = out_dir / ("pilot_pretrain_summary.json" if pilot else "pretrain_summary.json")

    if prepare_cache_only:
        prep_report: dict[str, Any] = {}
        for suite in suites:
            tasks = _load_suite_tasks(suite, bench_dir, pilot=pilot)
            uniq_smis = list(dict.fromkeys([s for t in tasks for s in t["smiles_train"] + t["smiles_test"]]))
            _, cov = ensure_downstream_4t_cache(
                suite=suite,
                smiles=uniq_smis,
                cache_dir=cache_dir,
                distill_dir=distill_dir,
                bench_dir=bench_dir,
                device=device,
                minimol_python=minimol_python,
                monroe_python=monroe_python,
                monroe_ckpt=monroe_ckpt,
                extra_minimol_pools=extra_minimol_pools,
                extra_monroe_pools=extra_monroe_pools,
                refresh_cache=refresh_cache,
            )
            prep_report[suite] = cov
        assert_all_finite_json(prep_report, "prepare_cache_report")
        (out_dir / "prepare_cache_report.json").write_text(json.dumps(prep_report, indent=2) + "\n")
        return prep_report

    if skip_pretrain and pretrain_json.exists() and (transforms_dir / "4t_190k_rofe_512.npz").exists():
        pretrain_summary = json.loads(pretrain_json.read_text())
    else:
        required = [
            distill_dir / "smiles.txt",
            distill_dir / "teacher_chemeleon2048.npy",
            distill_dir / "teacher_minimol512.npy",
            distill_dir / "teacher_monroe720.npy",
            distill_dir / "teacher_mordred1592.npy",
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing 200k teacher matrices (run on WSL2 compute host): {missing}")

        smis_200k = [s.strip() for s in (distill_dir / "smiles.txt").read_text().splitlines() if s.strip()]
        n_tot = len(smis_200k)
        rng_split = np.random.default_rng(1701)
        perm = np.arange(n_tot, dtype=np.int64)
        rng_split.shuffle(perm)
        n_val = max(1, int(round(n_tot * 0.05)))
        val_idx = np.sort(perm[:n_val])
        tr_idx = np.sort(perm[n_val:])
        if pilot:
            tr_idx = tr_idx[:10000]
            val_idx = val_idx[:2000]

        teacher_files = {
            "chemeleon": distill_dir / "teacher_chemeleon2048.npy",
            "minimol": distill_dir / "teacher_minimol512.npy",
            "monroe": distill_dir / "teacher_monroe720.npy",
            "mordred": distill_dir / "teacher_mordred1592.npy",
        }
        blocks_tr = {k: np.asarray(np.load(p, mmap_mode="r")[tr_idx], dtype=np.float32) for k, p in teacher_files.items()}
        blocks_va = {k: np.asarray(np.load(p, mmap_mode="r")[val_idx], dtype=np.float32) for k, p in teacher_files.items()}

        # 1. Single-teacher 190k PCA/RoFE transforms (`CheMeleon`, `Monroe`)
        pre_chem = fit_4t_pretrain_preprocessor({"chemeleon": blocks_tr["chemeleon"]}, mode="block_balanced", clip_val=6.0)
        X_chem_tr, _, _ = transform_4t_blocks(pre_chem, {"chemeleon": blocks_tr["chemeleon"]})
        pca_chem_512 = fit_unlabeled_pca_rofe(X_chem_tr, d=512, rot_seeds=ROT_SEEDS)
        save_pretrain_transform_npz(transforms_dir / "chem_190k_rofe_512.npz", pre_chem, pca_chem_512)
        del X_chem_tr

        pre_monr = fit_4t_pretrain_preprocessor({"monroe": blocks_tr["monroe"]}, mode="block_balanced", clip_val=6.0)
        X_monr_tr, _, _ = transform_4t_blocks(pre_monr, {"monroe": blocks_tr["monroe"]})
        pca_monr_512 = fit_unlabeled_pca_rofe(X_monr_tr, d=512, rot_seeds=ROT_SEEDS)
        save_pretrain_transform_npz(transforms_dir / "monroe_190k_rofe_512.npz", pre_monr, pca_monr_512)
        del X_monr_tr

        # 2. 4-teacher `block_balanced` (primary) + `equal_feature` sensitivity transforms
        preproc_bb = fit_4t_pretrain_preprocessor(blocks_tr, mode="block_balanced", clip_val=6.0)
        X_tr, M_tr, cov_tr = transform_4t_blocks(preproc_bb, blocks_tr)
        X_va, M_va, cov_va = transform_4t_blocks(preproc_bb, blocks_va)

        pca_rofe_512 = fit_unlabeled_pca_rofe(X_tr, d=512, rot_seeds=ROT_SEEDS)
        save_pretrain_transform_npz(transforms_dir / "4t_190k_rofe_512.npz", preproc_bb, pca_rofe_512)
        for d_aux in (64, 128):
            pca_aux = fit_unlabeled_pca_rofe(X_tr, d=d_aux, rot_seeds=ROT_SEEDS)
            save_pretrain_transform_npz(transforms_dir / f"4t_190k_rofe_{d_aux}.npz", preproc_bb, pca_aux)

        eq_meta: dict[str, Any] = {}
        if not pilot or balancing == "equal_feature":
            preproc_eq = fit_4t_pretrain_preprocessor(blocks_tr, mode="equal_feature", clip_val=6.0)
            X_tr_eq, _, _ = transform_4t_blocks(preproc_eq, blocks_tr)
            pca_eq_512 = fit_unlabeled_pca_rofe(X_tr_eq, d=512, rot_seeds=ROT_SEEDS)
            save_pretrain_transform_npz(transforms_dir / "4t_190k_rofe_512_equal_feature.npz", preproc_eq, pca_eq_512)
            eq_meta = {
                "effective_d": pca_eq_512["effective_d"],
                "explained_variance_ratio_sum": pca_eq_512["explained_variance_ratio_sum"],
            }
            del X_tr_eq

        # 3. Masked 4-Teacher Linear & MLP Autoencoders (3 seeds)
        ae_seeds = (AE_SEEDS[0],) if pilot else AE_SEEDS
        ae_meta: dict[str, Any] = {}
        for linear_only, prefix in [(True, "4t_linear_512"), (False, "4t_mlp_ae_512")]:
            for sd in ae_seeds:
                model, meta = train_masked_ae(
                    X_tr,
                    M_tr,
                    X_va,
                    M_va,
                    bottleneck_dim=512,
                    hidden_dim=1024,
                    linear_only=linear_only,
                    epochs=5 if pilot else 30,
                    seed=sd,
                    device=device,
                )
                torch.save(model.state_dict(), ckpts_dir / f"{prefix}_s{sd}.pt")
                ae_meta[f"{prefix}_s{sd}"] = meta
                del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        pretrain_summary = {
            "mode": "pilot" if pilot else "full_190k_fit",
            "balancing_primary": "block_balanced",
            "n_pretrain_train": int(len(tr_idx)),
            "n_pretrain_val": int(len(val_idx)),
            "total_4t_kept_dim": preproc_bb.total_dim,
            "per_teacher_kept_dims": dict(zip(preproc_bb.teacher_names, preproc_bb.kept_dims, strict=True)),
            "pretrain_train_coverage": {
                k: v for k, v in cov_tr.items() if k not in ("complete_row_mask", "teacher_row_valid_mask")
            },
            "pretrain_val_coverage": {
                k: v for k, v in cov_va.items() if k not in ("complete_row_mask", "teacher_row_valid_mask")
            },
            "transforms_exported": {
                "chem_190k_rofe_512": str((transforms_dir / "chem_190k_rofe_512.npz").relative_to(REPO_ROOT)),
                "monroe_190k_rofe_512": str((transforms_dir / "monroe_190k_rofe_512.npz").relative_to(REPO_ROOT)),
                "4t_190k_rofe_512": str((transforms_dir / "4t_190k_rofe_512.npz").relative_to(REPO_ROOT)),
                "4t_190k_rofe_512_equal_feature": (
                    str((transforms_dir / "4t_190k_rofe_512_equal_feature.npz").relative_to(REPO_ROOT))
                    if (transforms_dir / "4t_190k_rofe_512_equal_feature.npz").exists()
                    else None
                ),
            },
            "pca_rofe_512": {
                "effective_d": pca_rofe_512["effective_d"],
                "explained_variance_ratio_sum": pca_rofe_512["explained_variance_ratio_sum"],
                "rot_seeds": list(ROT_SEEDS),
            },
            "pca_rofe_512_equal_feature": eq_meta,
            "ae_models": ae_meta,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        assert_all_finite_json(pretrain_summary, "matched_teachers_pretrain_summary")
        pretrain_json.write_text(json.dumps(pretrain_summary, indent=2) + "\n")

    if skip_downstream:
        return pretrain_summary

    # ------------------------------------------------------------------
    # Downstream Benchmark Evaluation: ExpansionRx-9 & External-11
    # ------------------------------------------------------------------
    suite_results: dict[str, Any] = {}
    agg_timing: dict[str, dict[str, float]] = defaultdict(lambda: {"transform_s": 0.0, "tfm_infer_s": 0.0, "peak_vram_mb": 0.0})
    for suite in suites:
        suite_ckpt_p = out_dir / (f"pilot_suite_{suite}_checkpoint.json" if pilot else f"suite_{suite}_checkpoint.json")
        if resume_suites and suite_ckpt_p.exists():
            print(f"\n=== [P2 Downstream] Reusing completed suite checkpoint: {suite_ckpt_p} ===", flush=True)
            ckpt_obj = json.loads(suite_ckpt_p.read_text())
            s_res, s_tim = ckpt_obj["suite_payload"], ckpt_obj["arm_timing"]
        else:
            print(f"\n=== [P2 Downstream] Evaluating {suite} ===", flush=True)
            s_res, s_tim = evaluate_suite_all_arms(
                suite=suite,
                out_dir=out_dir,
                transforms_dir=transforms_dir,
                ckpts_dir=ckpts_dir,
                cache_dir=cache_dir,
                distill_dir=distill_dir,
                bench_dir=bench_dir,
                pretrain_summary=pretrain_summary,
                device=device,
                pilot=pilot,
                n_boot=min(n_boot, 1000) if pilot else n_boot,
                minimol_python=minimol_python,
                monroe_python=monroe_python,
                monroe_ckpt=monroe_ckpt,
                extra_minimol_pools=extra_minimol_pools,
                extra_monroe_pools=extra_monroe_pools,
                refresh_cache=refresh_cache,
            )
            suite_ckpt_obj = {"suite_payload": s_res, "arm_timing": s_tim}
            assert_all_finite_json(suite_ckpt_obj, f"suite_checkpoint_{suite}")
            suite_ckpt_p.write_text(json.dumps(suite_ckpt_obj, indent=2) + "\n")
            print(f"Saved per-suite checkpoint: {suite_ckpt_p}", flush=True)
        suite_results[suite] = s_res
        for arm_k, tv in s_tim.items():
            agg_timing[arm_k]["transform_s"] += tv["transform_s"]
            agg_timing[arm_k]["tfm_infer_s"] += tv["tfm_infer_s"]
            agg_timing[arm_k]["peak_vram_mb"] = max(agg_timing[arm_k]["peak_vram_mb"], tv["peak_vram_mb"])

    # ------------------------------------------------------------------
    # Unified Compute, VRAM & Coverage Table (Strictly Measured Values Only)
    # ------------------------------------------------------------------
    omni_summary_p = REPO_ROOT / "runs/distill-omni-v3-jkpna512/summary.json"
    omni_train_s = float(json.loads(omni_summary_p.read_text()).get("wall_s", 0.0)) if omni_summary_p.exists() else 0.0

    first_suite = suite_results[suites[0]]
    cov_4t_rate = float(first_suite["four_teacher_suite_coverage"]["complete_all_rate"])
    cov_monr_rate = float(first_suite["four_teacher_suite_coverage"]["per_teacher"]["monroe"]["complete_rate"])

    # Pull actual measured per-teacher encode ms/mol across suites (never hardcode unmeasured placeholders!)
    measured_teacher_ms: dict[str, float | None] = {t: None for t in TEACHER_ORDER}
    chem_params_measured: int | None = None
    for s_res in suite_results.values():
        t_meta = s_res["teacher_cache_coverage"].get("cache_meta", {}).get("teachers", {})
        if chem_params_measured is None and t_meta.get("chemeleon", {}).get("n_params") is not None:
            chem_params_measured = int(t_meta["chemeleon"]["n_params"])
        for tname in TEACHER_ORDER:
            val = t_meta.get(tname, {}).get("per_mol_encode_ms")
            if val is not None and measured_teacher_ms[tname] is None:
                measured_teacher_ms[tname] = float(val)

    chem_ms = measured_teacher_ms["chemeleon"]
    monr_ms = measured_teacher_ms["monroe"]
    all4_ms = (
        float(sum(v for v in measured_teacher_ms.values() if v is not None))
        if all(v is not None for v in measured_teacher_ms.values())
        else None
    )
    all4_timing_prov = (
        "measured_sum_all_4_teachers"
        if all4_ms is not None
        else "unmeasured_cached_pool(" + ",".join(t for t, v in measured_teacher_ms.items() if v is None) + ")"
    )

    omni_meta = first_suite["student_encode_meta"].get("Baby-Omni_512")
    omni_params = int(omni_meta["n_params"]) if omni_meta is not None else None
    omni_ms = float(omni_meta["per_mol_encode_ms"]) if omni_meta is not None else None
    omni_vram = max(float(omni_meta["peak_vram_mb"]) if omni_meta is not None else 0.0, agg_timing["Baby-Omni_512"]["peak_vram_mb"])

    ae_lin_train_s = float(np.mean([v["train_s"] for k, v in pretrain_summary.get("ae_models", {}).items() if k.startswith("4t_linear")])) if any(k.startswith("4t_linear") for k in pretrain_summary.get("ae_models", {})) else 0.0
    ae_mlp_train_s = float(np.mean([v["train_s"] for k, v in pretrain_summary.get("ae_models", {}).items() if k.startswith("4t_mlp")])) if any(k.startswith("4t_mlp") for k in pretrain_summary.get("ae_models", {})) else 0.0
    ae_lin_params = next((int(v["n_params_encoder"]) for k, v in pretrain_summary.get("ae_models", {}).items() if k.startswith("4t_linear")), None)
    ae_mlp_params = next((int(v["n_params_encoder"]) for k, v in pretrain_summary.get("ae_models", {}).items() if k.startswith("4t_mlp")), None)
    kept_4t_dim = int(pretrain_summary.get("total_4t_kept_dim", 0))

    compute_rows = [
        summarize_compute_and_coverage(
            "Baby-Omni_512",
            requires_teachers_at_inference=False,
            requires_3d_conformers_at_inference=False,
            n_params_inference=omni_params,
            offline_teacher_extract_s=None,
            student_or_ae_train_s=omni_train_s,
            per_mol_encode_ms=omni_ms,
            transform_s=agg_timing["Baby-Omni_512"]["transform_s"],
            tfm_infer_s=agg_timing["Baby-Omni_512"]["tfm_infer_s"],
            peak_vram_mb=omni_vram,
            coverage_rate=1.0,
            params_provenance="measured_loaded_checkpoint",
            encode_timing_provenance="measured_on_suite" if omni_ms is not None else "unmeasured",
        ),
        summarize_compute_and_coverage(
            "CheMeleon-2048",
            requires_teachers_at_inference=True,
            requires_3d_conformers_at_inference=False,
            n_params_inference=chem_params_measured,
            offline_teacher_extract_s=0.0,
            student_or_ae_train_s=0.0,
            per_mol_encode_ms=chem_ms,
            transform_s=0.0,
            tfm_infer_s=agg_timing["CheMeleon-2048"]["tfm_infer_s"],
            peak_vram_mb=agg_timing["CheMeleon-2048"]["peak_vram_mb"],
            coverage_rate=1.0,
            params_provenance="measured_loaded_chemeleon_mp" if chem_params_measured is not None else "unmeasured_cached_pool",
            encode_timing_provenance="measured_on_suite" if chem_ms is not None else "unmeasured_cached_pool",
        ),
        summarize_compute_and_coverage(
            "CheM-190k-RoFE-512",
            requires_teachers_at_inference=True,
            requires_3d_conformers_at_inference=False,
            n_params_inference=(chem_params_measured + 2048 * 512) if chem_params_measured is not None else None,
            offline_teacher_extract_s=None,
            student_or_ae_train_s=0.0,
            per_mol_encode_ms=chem_ms,
            transform_s=agg_timing["CheM-190k-RoFE-512"]["transform_s"],
            tfm_infer_s=agg_timing["CheM-190k-RoFE-512"]["tfm_infer_s"],
            peak_vram_mb=agg_timing["CheM-190k-RoFE-512"]["peak_vram_mb"],
            coverage_rate=1.0,
            params_provenance="measured_chemeleon_plus_pca_rofe_matrix" if chem_params_measured is not None else "unmeasured_cached_pool",
            encode_timing_provenance="measured_on_suite" if chem_ms is not None else "unmeasured_cached_pool",
        ),
        summarize_compute_and_coverage(
            "Monroe-720",
            requires_teachers_at_inference=True,
            requires_3d_conformers_at_inference=True,
            n_params_inference=None,
            offline_teacher_extract_s=None,
            student_or_ae_train_s=0.0,
            per_mol_encode_ms=monr_ms,
            transform_s=0.0,
            tfm_infer_s=agg_timing["Monroe-720"]["tfm_infer_s"],
            peak_vram_mb=agg_timing["Monroe-720"]["peak_vram_mb"],
            coverage_rate=cov_monr_rate,
            params_provenance="external_monroe_ckpt_not_loaded_in_main_venv",
            encode_timing_provenance="measured_fresh_extraction" if monr_ms is not None else "unmeasured_cached_pool",
        ),
        summarize_compute_and_coverage(
            "4T-190k-RoFE-512",
            requires_teachers_at_inference=True,
            requires_3d_conformers_at_inference=True,
            n_params_inference=(kept_4t_dim * 512) if kept_4t_dim > 0 else None,
            offline_teacher_extract_s=None,
            student_or_ae_train_s=0.0,
            per_mol_encode_ms=all4_ms,
            transform_s=agg_timing["4T-190k-RoFE-512"]["transform_s"],
            tfm_infer_s=agg_timing["4T-190k-RoFE-512"]["tfm_infer_s"],
            peak_vram_mb=agg_timing["4T-190k-RoFE-512"]["peak_vram_mb"],
            coverage_rate=cov_4t_rate,
            params_provenance="projector_only_plus_unmeasured_external_4t_teachers",
            encode_timing_provenance=all4_timing_prov,
        ),
        summarize_compute_and_coverage(
            "4T-Linear-512",
            requires_teachers_at_inference=True,
            requires_3d_conformers_at_inference=True,
            n_params_inference=ae_lin_params,
            offline_teacher_extract_s=None,
            student_or_ae_train_s=ae_lin_train_s,
            per_mol_encode_ms=all4_ms,
            transform_s=agg_timing["4T-Linear-512"]["transform_s"],
            tfm_infer_s=agg_timing["4T-Linear-512"]["tfm_infer_s"],
            peak_vram_mb=agg_timing["4T-Linear-512"]["peak_vram_mb"],
            coverage_rate=cov_4t_rate,
            params_provenance="ae_encoder_only_plus_unmeasured_external_4t_teachers",
            encode_timing_provenance=all4_timing_prov,
        ),
        summarize_compute_and_coverage(
            "4T-MLP-AE-512",
            requires_teachers_at_inference=True,
            requires_3d_conformers_at_inference=True,
            n_params_inference=ae_mlp_params,
            offline_teacher_extract_s=None,
            student_or_ae_train_s=ae_mlp_train_s,
            per_mol_encode_ms=all4_ms,
            transform_s=agg_timing["4T-MLP-AE-512"]["transform_s"],
            tfm_infer_s=agg_timing["4T-MLP-AE-512"]["tfm_infer_s"],
            peak_vram_mb=agg_timing["4T-MLP-AE-512"]["peak_vram_mb"],
            coverage_rate=cov_4t_rate,
            params_provenance="ae_encoder_only_plus_unmeasured_external_4t_teachers",
            encode_timing_provenance=all4_timing_prov,
        ),
        summarize_compute_and_coverage(
            "4T-concat-4872",
            requires_teachers_at_inference=True,
            requires_3d_conformers_at_inference=True,
            n_params_inference=None,
            offline_teacher_extract_s=None,
            student_or_ae_train_s=0.0,
            per_mol_encode_ms=all4_ms,
            transform_s=0.0,
            tfm_infer_s=agg_timing["4T-concat-4872"]["tfm_infer_s"],
            peak_vram_mb=agg_timing["4T-concat-4872"]["peak_vram_mb"],
            coverage_rate=cov_4t_rate,
            params_provenance="external_4t_teachers_not_loaded_in_main_venv",
            encode_timing_provenance=all4_timing_prov,
        ),
    ]

    full_results = {
        "mode": "pilot" if pilot else "full",
        "pretrain_summary": pretrain_summary,
        "suites": suite_results,
        "compute_and_coverage_table": compute_rows,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    assert_all_finite_json(full_results, "matched_teachers_full_results")
    out_p = out_dir / ("pilot_results.json" if pilot else "results.json")
    out_p.write_text(json.dumps(full_results, indent=2) + "\n")
    (out_dir / "compute_and_coverage_table.md").write_text(format_compute_coverage_markdown(compute_rows))
    print(f"Saved {out_p} and compute_and_coverage_table.md in {full_results['total_elapsed_s']}s", flush=True)
    return full_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper #1 P2 Matched 4-Teacher Controls (Issue #14)")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--balancing", choices=["block_balanced", "equal_feature"], default="block_balanced")
    parser.add_argument("--suites", nargs="+", choices=["expansionrx", "external11"], default=["expansionrx", "external11"])
    parser.add_argument(
        "--skip-pretrain",
        "--reuse-pretrain",
        dest="skip_pretrain",
        action="store_true",
        help="Reuse existing 190k transforms, AE checkpoints, and pretrain_summary.json",
    )
    parser.add_argument("--skip-downstream", action="store_true", help="Only fit 190k transforms and AEs")
    parser.add_argument("--resume-suites", action="store_true", help="Reuse completed suite_*_checkpoint.json files if present")
    parser.add_argument("--prepare-cache-only", action="store_true", help="Only build downstream 4T caches and export missing SMILES lists")
    parser.add_argument("--refresh-cache", action="store_true", help="Rebuild downstream 4T caches (e.g., after extracting extra MiniMol/Monroe pools)")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT_B)
    parser.add_argument("--minimol-python", type=Path, default=None)
    parser.add_argument("--monroe-python", type=Path, default=None)
    parser.add_argument("--monroe-ckpt", type=Path, default=None)
    parser.add_argument("--extra-minimol-pool", nargs=2, action="append", metavar=("SMILES_TXT", "EMB_NPY"), default=[])
    parser.add_argument("--extra-monroe-pool", nargs=2, action="append", metavar=("SMILES_TXT", "EMB_NPY"), default=[])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    run_p2_matched_teachers(
        out_dir=args.out_dir,
        balancing=args.balancing,
        pilot=(args.mode == "pilot"),
        skip_pretrain=args.skip_pretrain,
        skip_downstream=args.skip_downstream,
        resume_suites=args.resume_suites,
        prepare_cache_only=args.prepare_cache_only,
        refresh_cache=args.refresh_cache,
        suites=tuple(args.suites),
        n_boot=args.n_boot,
        minimol_python=args.minimol_python,
        monroe_python=args.monroe_python,
        monroe_ckpt=args.monroe_ckpt,
        extra_minimol_pools=[(Path(a), Path(b)) for a, b in args.extra_minimol_pool],
        extra_monroe_pools=[(Path(a), Path(b)) for a, b in args.extra_monroe_pool],
    )


if __name__ == "__main__":
    main()
