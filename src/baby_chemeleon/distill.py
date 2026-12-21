"""Multi-Teacher TFM-Optimized Representation Distillation for baby-chemeleon.

Distills one or more frozen molecular foundation model teachers (e.g., CheMeleon,
MiniMol, Monroe, Uni-Mol 3D, Mordred/RDKit2D) into a single compact 2D D-MPNN
(``d_h = 256 / 512 / 1024``) tailored for Tabular Foundation Models (TabPFN / TabICL):

  1. Per-teacher Linear projection heads (forces linearly accessible representations).
  2. Combined masked Huber/MSE + Cosine alignment loss across all teachers.
  3. VICReg Variance + Covariance Decorrelation regularizer on the student bottleneck
     so every column is informative and non-redundant under TFM column attention and
     ~500-feature subsampling.
  4. Mini-batch Relational (pairwise cosine-similarity matrix) distillation loss to
     preserve local neighborhood and activity-cliff geometry.
  5. Optional Matryoshka Representation Learning (MRL) prefix supervision
     (e.g., ``64, 128, 256, 512``) so one model serves optimal slices for MOLPAIR,
     TabICL v2, TabPFN Fast, and TabPFN Full without post-hoc PCA.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop.data.collate import BatchCuikMolGraph
from chemprop.featurizers import CuikmolmakerMolGraphFeaturizer
from torch.utils.data import DataLoader, Dataset

from baby_chemeleon.arch import build_mp_and_agg
from baby_chemeleon.data import PinnableBatchCuikMolGraph, read_smiles
from baby_chemeleon.eval import _load_mp_and_agg


@dataclass(frozen=True)
class DistillConfig:
    d_h: int = 512
    depth: int = 6
    mp_type: str = "dmpnn"
    agg_type: str = "mean"
    activation: str = "relu"
    mrl_dims: tuple[int, ...] = (64, 128, 256, 512)
    batch_size: int = 512
    max_epochs: int = 40
    patience: int = 8
    max_lr: float = 1e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.05
    w_mse: float = 1.0
    w_cos: float = 0.5
    w_var: float = 0.0
    w_cov: float = 0.005
    w_rel: float = 0.1
    mrl_cov: bool = False
    local_rel_tau: float = 0.0
    w_phys_anchor: float = 0.0
    clip_target: float = 6.0
    num_workers: int = 8
    seed: int = 1701


class _MultiTeacherDataset(Dataset):
    def __init__(
        self,
        smiles: list[str],
        indices: np.ndarray,
        teacher_arrays: list[np.ndarray],
        teacher_means: list[np.ndarray],
        teacher_stds: list[np.ndarray],
        clip: float = 6.0,
    ) -> None:
        self.smiles = smiles
        self.indices = np.asarray(indices, dtype=np.int64)
        self.teacher_arrays = teacher_arrays
        self.teacher_means = teacher_means
        self.teacher_stds = teacher_stds
        self.clip = clip
        self.featurizer = CuikmolmakerMolGraphFeaturizer(atom_featurizer_mode="V2")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[BatchCuikMolGraph, list[torch.Tensor]]:
        return self.__getitems__([index])

    def __getitems__(self, batch_pos: list[int]) -> tuple[BatchCuikMolGraph, list[torch.Tensor]]:
        rows = self.indices[batch_pos]
        bmg = self.featurizer([self.smiles[int(i)] for i in rows])
        bmg = PinnableBatchCuikMolGraph(bmg.V, bmg.E, bmg.edge_index, bmg.rev_edge_index, bmg.batch)
        ys: list[torch.Tensor] = []
        for arr, mu, sd in zip(
            self.teacher_arrays, self.teacher_means, self.teacher_stds, strict=True
        ):
            raw = np.asarray(arr[rows], dtype=np.float32)
            norm = (raw - mu[None, :]) / sd[None, :]
            if self.clip > 0:
                norm = np.where(np.isfinite(norm), np.clip(norm, -self.clip, self.clip), np.nan)
            ys.append(torch.from_numpy(norm.astype(np.float32, copy=False)))
        return bmg, ys


def _passthrough_collate(
    batch: (
        tuple[BatchCuikMolGraph, list[torch.Tensor]]
        | list[tuple[BatchCuikMolGraph, list[torch.Tensor]]]
    ),
) -> tuple[BatchCuikMolGraph, list[torch.Tensor]]:
    if isinstance(batch, tuple):
        return batch
    return batch[0]


class MultiTeacherDistillStudent(nn.Module):
    """D-MPNN student with linear Matryoshka projection heads for each teacher."""

    def __init__(
        self,
        mp: Any,
        agg: nn.Module,
        teacher_dims: list[int],
        mrl_dims: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.mp = mp
        self.agg = agg
        self.d_h = int(mp.output_dim)
        self.mrl_dims = tuple(sorted({d for d in mrl_dims if 0 < d <= self.d_h} | {self.d_h}))
        # heads[t_idx][mrl_idx] maps student[:, :k] -> teacher_t
        self.heads = nn.ModuleList(
            [
                nn.ModuleList([nn.Linear(k, td) for k in self.mrl_dims])
                for td in teacher_dims
            ]
        )

    def encode(self, bmg: BatchCuikMolGraph) -> torch.Tensor:
        return self.agg(self.mp(bmg), bmg.batch)

    def forward(self, bmg: BatchCuikMolGraph) -> tuple[torch.Tensor, list[list[torch.Tensor]]]:
        z = self.encode(bmg)
        preds: list[list[torch.Tensor]] = []
        for t_heads in self.heads:
            assert isinstance(t_heads, nn.ModuleList)
            t_preds = [head(z[:, :k]) for k, head in zip(self.mrl_dims, t_heads, strict=True)]
            preds.append(t_preds)
        return z, preds


def _vicreg_loss(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance (prevent dead/collapsed dims) + Covariance (decorrelate columns) penalty."""
    zf = z.float()
    b, d = zf.shape
    if b < 2:
        zero = zf.sum() * 0.0
        return zero, zero
    zc = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    # Normalized correlation matrix off-diagonal penalty (scale-invariant)
    zn = zc / std.unsqueeze(0)
    corr = (zn.T @ zn) / float(b)
    off_diag = corr.pow(2).sum() - corr.diagonal().pow(2).sum()
    cov_loss = off_diag / float(max(1, d * (d - 1)))
    return var_loss, cov_loss


def _relational_loss(
    z_student: torch.Tensor, z_teacher: torch.Tensor, local_tau: float = 0.0
) -> torch.Tensor:
    """Match pairwise batch cosine-similarity matrices (optionally emphasizing nearest neighbors)."""
    zt = z_teacher.float()
    valid_row = torch.isfinite(zt).all(dim=1)
    n_v = int(valid_row.sum())
    if n_v < 4:
        return z_student.sum() * 0.0
    zs_n = F.normalize(z_student.float()[valid_row], dim=-1)
    zt_n = F.normalize(zt[valid_row], dim=-1)
    s_s = zs_n @ zs_n.T
    s_t = zt_n @ zt_n.T
    if local_tau > 0.0:
        # Emphasize fine-grained congeneric nearest neighbors while retaining global geometry
        eye_mask = torch.eye(n_v, device=s_t.device, dtype=torch.bool)
        logits = s_t.detach().masked_fill(eye_mask, -1e9) / float(local_tau)
        local_w = torch.softmax(logits, dim=-1) * float(n_v - 1)  # mean ~1.0 off-diag
        w = (1.0 + 4.0 * local_w).masked_fill(eye_mask, 0.0)
        sq = (s_s - s_t).pow(2) * w
        return sq.sum() / w.sum().clamp_min(1.0)
    return F.mse_loss(s_s, s_t)


def _compute_distill_loss(
    z: torch.Tensor,
    preds_by_teacher: list[list[torch.Tensor]],
    targets_by_teacher: list[torch.Tensor],
    cfg: DistillConfig,
    teacher_weights: list[float] | None = None,
    mrl_dims: tuple[int, ...] = (),
    phys_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    mse_total = z.sum() * 0.0
    cos_total = z.sum() * 0.0
    rel_total = z.sum() * 0.0
    anc_loss = z.sum() * 0.0
    n_t = len(targets_by_teacher)
    raw_w = teacher_weights if teacher_weights is not None else [1.0] * n_t
    w_sum = max(sum(raw_w), 1e-12)
    norm_w = [w / w_sum for w in raw_w]

    for tw, t_preds, y_t in zip(norm_w, preds_by_teacher, targets_by_teacher, strict=True):
        yf = y_t.float()
        finite = torch.isfinite(yf)
        y_clean = torch.nan_to_num(yf, nan=0.0)
        n_slices = float(len(t_preds))
        for p_k in t_preds:
            pf = p_k.float()
            if bool(finite.any()):
                loss_k = F.smooth_l1_loss(pf[finite], y_clean[finite])
                mse_total = mse_total + tw * loss_k / n_slices
            valid_rows = finite.all(dim=1)
            if bool(valid_rows.any()):
                cos_k = 1.0 - F.cosine_similarity(pf[valid_rows], y_clean[valid_rows], dim=-1)
                cos_total = cos_total + tw * cos_k.mean() / n_slices
        if cfg.w_rel > 0:
            rel_total = rel_total + tw * _relational_loss(z, yf, local_tau=cfg.local_rel_tau)

    if cfg.mrl_cov and len(mrl_dims) > 1:
        var_acc = z.sum() * 0.0
        cov_acc = z.sum() * 0.0
        for k in mrl_dims:
            vl, cl = _vicreg_loss(z[:, :k])
            var_acc = var_acc + vl / float(len(mrl_dims))
            cov_acc = cov_acc + cl / float(len(mrl_dims))
        var_loss, cov_loss = var_acc, cov_acc
    else:
        var_loss, cov_loss = _vicreg_loss(z)

    if cfg.w_phys_anchor > 0.0 and phys_target is not None:
        pf = phys_target.float()
        k_anc = pf.shape[1]
        fin_a = torch.isfinite(pf)
        if bool(fin_a.any()):
            anc_loss = F.smooth_l1_loss(z[:, :k_anc].float()[fin_a], torch.nan_to_num(pf, nan=0.0)[fin_a])

    total = (
        cfg.w_mse * mse_total
        + cfg.w_cos * cos_total
        + cfg.w_var * var_loss
        + cfg.w_cov * cov_loss
        + cfg.w_rel * rel_total
        + cfg.w_phys_anchor * anc_loss
    )
    stats = {
        "total": float(total.item()),
        "mse": float(mse_total.item()),
        "cos": float(cos_total.item()),
        "var": float(var_loss.item()),
        "cov": float(cov_loss.item()),
        "rel": float(rel_total.item()),
        "anc": float(anc_loss.item()),
    }
    return total, stats


def _compute_teacher_stats(
    arr: np.ndarray, train_idx: np.ndarray, chunk_size: int = 32768
) -> tuple[np.ndarray, np.ndarray]:
    """Streaming train-only mean/std for large float16/float32 teacher memmaps."""
    d = arr.shape[1]
    cnt = np.zeros(d, dtype=np.float64)
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    for st in range(0, len(train_idx), chunk_size):
        block = np.asarray(arr[train_idx[st : st + chunk_size]], dtype=np.float64)
        fin = np.isfinite(block)
        clean = np.where(fin, block, 0.0)
        cnt += fin.sum(axis=0)
        s1 += clean.sum(axis=0)
        s2 += (clean * clean).sum(axis=0)
    safe_cnt = np.maximum(cnt, 1.0)
    mean = s1 / safe_cnt
    var = np.maximum(s2 / safe_cnt - mean * mean, 0.0)
    std = np.sqrt(var)
    mean = np.where(cnt > 0, mean, 0.0).astype(np.float32)
    std = np.where((cnt > 1) & (std > 1e-6), std, 1.0).astype(np.float32)
    return mean, std


def _export_student_mp(
    student: MultiTeacherDistillStudent,
    out_dir: Path,
    arch_spec: dict[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": {k: v.detach().cpu() for k, v in student.mp.state_dict().items()},
        "mrl_dims": list(student.mrl_dims),
    }
    if hasattr(student.mp, "hparams"):
        payload["hyper_parameters"] = {
            k: (v.name if isinstance(v, Enum) else v)
            for k, v in student.mp.hparams.items()
            if k != "cls" and not isinstance(v, nn.Module)
        }
    if arch_spec is not None and (
        arch_spec.get("mp_type", "dmpnn") != "dmpnn"
        or arch_spec.get("agg_type", "mean") != "mean"
        or arch_spec.get("activation", "relu") != "relu"
    ):
        payload["arch_spec"] = arch_spec
        payload["agg_state_dict"] = {
            k: v.detach().cpu() for k, v in student.agg.state_dict().items()
        }
    mp_path = out_dir / "mp.pt"
    torch.save(payload, mp_path)
    return mp_path


def distill(
    smiles_path: Path,
    teachers: list[tuple[str, Path]],
    out_dir: Path,
    cfg: DistillConfig,
    *,
    teacher_weights: list[float] | None = None,
    init_mp: Path | None = None,
    max_samples: int = 0,
    phys_anchor_path: Path | None = None,
    split_seed: int | None = None,
    ortho_prev_deltas: list[dict[str, torch.Tensor]] | None = None,
    w_ortho_delta: float = 0.0,
    freeze_backbone_epochs: int = 0,
    init_heads: Path | None = None,
    save_heads_path: Path | None = None,
) -> Path:
    """Train a Multi-Teacher TFM-optimized student D-MPNN and export ``export/mp.pt``."""
    if not teachers:
        raise ValueError("At least one teacher (name, npy_path) is required.")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    out_dir.mkdir(parents=True, exist_ok=True)
    smiles = read_smiles(smiles_path)
    n_total = len(smiles)

    teacher_names = [n for n, _ in teachers]
    teacher_arrays = [np.load(p, mmap_mode="r") for _, p in teachers]
    has_phys_anchor = phys_anchor_path is not None and cfg.w_phys_anchor > 0.0
    if has_phys_anchor:
        assert phys_anchor_path is not None
        phys_arr = np.load(phys_anchor_path, mmap_mode="r")
        if phys_arr.shape[0] != n_total:
            raise ValueError(
                f"phys_anchor has {phys_arr.shape[0]} rows, expected {n_total}"
            )
    for name, arr in zip(teacher_names, teacher_arrays, strict=True):
        if arr.shape[0] != n_total:
            raise ValueError(
                f"Teacher {name!r} has {arr.shape[0]} rows, "
                f"expected {n_total} matching {smiles_path}"
            )

    rng = np.random.default_rng(cfg.seed if split_seed is None else split_seed)
    all_idx = np.arange(n_total, dtype=np.int64)
    if max_samples > 0 and max_samples < n_total:
        all_idx = rng.choice(all_idx, size=max_samples, replace=False)
    rng.shuffle(all_idx)
    n_val = max(1, int(round(len(all_idx) * cfg.val_fraction)))
    val_idx = np.sort(all_idx[:n_val])
    tr_idx = np.sort(all_idx[n_val:])

    ds_arrays = list(teacher_arrays)
    if has_phys_anchor:
        ds_arrays.append(phys_arr)
    teacher_means: list[np.ndarray] = []
    teacher_stds: list[np.ndarray] = []
    for arr in ds_arrays:
        mu, sd = _compute_teacher_stats(arr, tr_idx)
        teacher_means.append(mu)
        teacher_stds.append(sd)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch_spec: dict[str, Any] | None = None
    if init_mp is not None:
        mp, agg = _load_mp_and_agg(str(init_mp))
        raw_ckpt = torch.load(init_mp, map_location="cpu", weights_only=False)
        if isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("arch_spec"), dict):
            arch_spec = raw_ckpt["arch_spec"]
    else:
        mp, agg, arch_spec = build_mp_and_agg(
            d_h=cfg.d_h,
            depth=cfg.depth,
            mp_type=cfg.mp_type,
            agg_type=cfg.agg_type,
            activation=cfg.activation,
        )

    student = MultiTeacherDistillStudent(
        mp, agg, [int(a.shape[1]) for a in teacher_arrays], cfg.mrl_dims
    ).to(device)
    if init_heads is not None:
        h_sd = torch.load(init_heads, map_location=device, weights_only=True)
        student.heads.load_state_dict(h_sd)
        print(f"  Loaded warm-started teacher heads from {init_heads}", flush=True)

    # Optional O-LoRA-style weight-delta orthogonality penalty relative to init_mp snapshot
    ortho_p0_snap: dict[str, torch.Tensor] = {}
    ortho_prev_gpu: list[dict[str, torch.Tensor]] = []
    use_ortho = bool(w_ortho_delta > 0.0 and ortho_prev_deltas)
    if use_ortho:
        assert ortho_prev_deltas is not None
        for prefix, mod in (("mp::", student.mp), ("agg::", student.agg)):
            for k, p in mod.named_parameters():
                if p.requires_grad and p.ndim >= 2:
                    ortho_p0_snap[f"{prefix}{k}"] = p.detach().clone()
        ortho_prev_gpu = [
            {k: v.to(device=device, dtype=torch.float32) for k, v in d.items() if k in ortho_p0_snap}
            for d in ortho_prev_deltas
        ]

    tr_ds = _MultiTeacherDataset(
        smiles, tr_idx, ds_arrays, teacher_means, teacher_stds, clip=cfg.clip_target
    )
    va_ds = _MultiTeacherDataset(
        smiles, val_idx, ds_arrays, teacher_means, teacher_stds, clip=cfg.clip_target
    )
    pin = device.type == "cuda"
    nw = cfg.num_workers if len(tr_idx) >= 2048 else 0
    tr_loader = DataLoader(
        tr_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
        collate_fn=_passthrough_collate,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
        collate_fn=_passthrough_collate,
    )

    opt = torch.optim.AdamW(student.parameters(), lr=cfg.max_lr, weight_decay=cfg.weight_decay)
    total_steps = max(1, cfg.max_epochs * len(tr_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_bf16 = device.type == "cuda"

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": {
                    "d_h": student.d_h,
                    "depth": cfg.depth,
                    "mrl_dims": list(student.mrl_dims),
                },
                "distill": asdict(cfg),
                "teachers": [
                    {"name": n, "path": str(p), "dim": int(a.shape[1])}
                    for (n, p), a in zip(teachers, teacher_arrays, strict=True)
                ],
                "init_mp": str(init_mp) if init_mp else None,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(val_idx)),
            },
            indent=2,
        )
    )

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_ep = -1
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    t_start = time.perf_counter()

    t_summary = [f"{n}({a.shape[1]}d)" for n, a in zip(teacher_names, teacher_arrays, strict=True)]
    print(
        f"Distilling teachers={t_summary} "
        f"-> student d_h={student.d_h} (mrl={student.mrl_dims}), "
        f"train={len(tr_idx)}, val={len(val_idx)}, device={device}",
        flush=True,
    )

    stat_keys = ("total", "mse", "cos", "var", "cov", "rel", "anc")
    n_teachers = len(teacher_arrays)
    for ep in range(cfg.max_epochs):
        t_ep = time.perf_counter()
        # LP-FT: optionally freeze mp + agg during initial epochs to warm-start teacher heads cleanly
        bb_frozen = ep < freeze_backbone_epochs
        for p in student.mp.parameters():
            p.requires_grad = not bb_frozen
        for p in student.agg.parameters():
            p.requires_grad = not bb_frozen
        student.train()
        if bb_frozen:
            student.mp.eval()
            student.agg.eval()
        tr_acc: dict[str, list[float]] = {k: [] for k in stat_keys}
        for bmg, ys in tr_loader:
            bmg.to(device)
            ys_dev = [y.to(device, non_blocking=True) for y in ys]
            t_ys = ys_dev[:n_teachers]
            p_y = ys_dev[n_teachers] if has_phys_anchor else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                z, preds = student(bmg)
                loss, st = _compute_distill_loss(
                    z,
                    preds,
                    t_ys,
                    cfg,
                    teacher_weights=teacher_weights,
                    mrl_dims=student.mrl_dims,
                    phys_target=p_y,
                )
            if use_ortho and not bb_frozen:
                ow_terms = []
                for pd in ortho_prev_gpu:
                    for prefix, mod in (("mp::", student.mp), ("agg::", student.agg)):
                        for k, p in mod.named_parameters():
                            fk = f"{prefix}{k}"
                            if fk in pd:
                                d_cur = (p.float() - ortho_p0_snap[fk].float()).reshape(-1)
                                d_prv = pd[fk].reshape(-1)
                                cos = torch.dot(d_cur, d_prv) / (d_cur.norm() * d_prv.norm() + 1e-8)
                                ow_terms.append(cos * cos)
                if ow_terms:
                    loss = loss + float(w_ortho_delta) * torch.stack(ow_terms).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step()
            sched.step()
            for k, v in st.items():
                tr_acc[k].append(v)

        student.eval()
        va_acc: dict[str, list[float]] = {k: [] for k in stat_keys}
        with torch.no_grad():
            for bmg, ys in va_loader:
                bmg.to(device)
                ys_dev = [y.to(device, non_blocking=True) for y in ys]
                t_ys = ys_dev[:n_teachers]
                p_y = ys_dev[n_teachers] if has_phys_anchor else None
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    z, preds = student(bmg)
                    _, st = _compute_distill_loss(
                        z,
                        preds,
                        t_ys,
                        cfg,
                        teacher_weights=teacher_weights,
                        mrl_dims=student.mrl_dims,
                        phys_target=p_y,
                    )
                for k, v in st.items():
                    va_acc[k].append(v)

        va_tot = float(np.mean(va_acc["total"]))
        tr_tot = float(np.mean(tr_acc["total"]))
        row = {
            "epoch": float(ep),
            "train_loss": tr_tot,
            "val_loss": va_tot,
            "val_mse": float(np.mean(va_acc["mse"])),
            "val_cos": float(np.mean(va_acc["cos"])),
            "val_var": float(np.mean(va_acc["var"])),
            "val_cov": float(np.mean(va_acc["cov"])),
            "val_rel": float(np.mean(va_acc["rel"])),
            "epoch_s": time.perf_counter() - t_ep,
        }
        history.append(row)
        print(
            f"  ep {ep:02d} | tr={tr_tot:.4f} va={va_tot:.4f} "
            f"(mse={row['val_mse']:.4f} cos={row['val_cos']:.4f} "
            f"cov={row['val_cov']:.4f} rel={row['val_rel']:.4f}) [{row['epoch_s']:.1f}s]",
            flush=True,
        )

        if va_tot < best_val - 1e-5:
            best_val = va_tot
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    if best_state is not None:
        student.load_state_dict(best_state)
    if save_heads_path is not None:
        save_heads_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in student.heads.state_dict().items()}, save_heads_path)
    mp_path = _export_student_mp(student, out_dir / "export", arch_spec=arch_spec)

    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "best_val_loss": best_val,
                "best_epoch": best_ep,
                "n_mp_params": sum(p.numel() for p in student.mp.parameters()),
                "n_agg_params": sum(p.numel() for p in student.agg.parameters()),
                "arch_spec": arch_spec,
                "wall_s": time.perf_counter() - t_start,
                "mp_path": str(mp_path),
            },
            indent=2,
        )
    )
    return mp_path
