"""Practical deployment utilities: Hyb-128 classical-descriptor hybrid and Auto-MRL selector."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from baby_chemeleon.encoder import BabyCheMeleon


def compute_rdkit2d(smiles: Sequence[str]) -> np.ndarray:
    """Compute all RDKit 2D physicochemical descriptors as float32 (non-finite -> NaN)."""
    blocker = rdBase.BlockLogs()  # noqa: F841
    funcs = [fn for _, fn in Descriptors._descList]
    out = np.full((len(smiles), len(funcs)), np.nan, dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        for j, fn in enumerate(funcs):
            try:
                v = float(fn(mol))
                out[i, j] = v if np.isfinite(v) else np.nan
            except Exception:
                out[i, j] = np.nan
    return out


def compute_ecfp4(smiles: Sequence[str], n_bits: int = 2048) -> np.ndarray:
    """Compute Morgan fingerprints (radius 2, ``n_bits``) as float32."""
    blocker = rdBase.BlockLogs()  # noqa: F841
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            out[i] = gen.GetFingerprintAsNumPy(mol)
    return out


class Hyb128Featurizer:
    """Zero-leak compact hybrid featurizer (Paper #1 ``Hyb-128``, 409d).

    Concatenates:
      1. ``Baby-Omni [:128]`` (128d)
      2. Train-imputed ``RDKit2D`` descriptors (217d in RDKit 2026)
      3. Train-fit ``TruncatedSVD(64)`` of 2048-bit ``ECFP4`` fingerprints (64d)
    followed by train-only ``StandardScaler`` and ``[-10, 10]`` outlier clipping.
    """

    def __init__(
        self,
        encoder: BabyCheMeleon,
        *,
        omni_dim: int = 128,
        svd_dim: int = 64,
        clip_value: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.encoder = encoder
        self.omni_dim = int(omni_dim)
        self.svd_dim = int(svd_dim)
        self.clip_value = float(clip_value)
        self.random_state = int(random_state)
        self._rd_keep_: np.ndarray | None = None
        self._rd_imputer_: SimpleImputer | None = None
        self._svd_: TruncatedSVD | None = None
        self._scaler_: StandardScaler | None = None

    def fit_transform(self, smiles: Sequence[str]) -> np.ndarray:
        z = self.encoder.encode(smiles, dim=self.omni_dim)
        rd = compute_rdkit2d(smiles)
        fp = compute_ecfp4(smiles)

        # Keep RDKit columns with at least one finite training value
        self._rd_keep_ = np.any(np.isfinite(rd), axis=0)
        rd_kept = rd[:, self._rd_keep_]
        self._rd_imputer_ = SimpleImputer(strategy="median")
        rd_clean = self._rd_imputer_.fit_transform(rd_kept).astype(np.float32)

        n_comp = min(self.svd_dim, fp.shape[0] - 1, fp.shape[1] - 1)
        self._svd_ = TruncatedSVD(n_components=max(1, n_comp), random_state=self.random_state)
        fp_svd = self._svd_.fit_transform(fp).astype(np.float32)

        raw = np.concatenate([z, rd_clean, fp_svd], axis=1)
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        self._scaler_ = StandardScaler()
        scaled = self._scaler_.fit_transform(raw)
        return np.clip(scaled, -self.clip_value, self.clip_value).astype(np.float32)

    def transform(self, smiles: Sequence[str]) -> np.ndarray:
        if (
            self._rd_keep_ is None
            or self._rd_imputer_ is None
            or self._svd_ is None
            or self._scaler_ is None
        ):
            raise RuntimeError("Call fit_transform() on training SMILES before transform().")
        z = self.encoder.encode(smiles, dim=self.omni_dim)
        rd = compute_rdkit2d(smiles)[:, self._rd_keep_]
        rd_clean = self._rd_imputer_.transform(rd).astype(np.float32)
        fp_svd = self._svd_.transform(compute_ecfp4(smiles)).astype(np.float32)

        raw = np.concatenate([z, rd_clean, fp_svd], axis=1)
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = self._scaler_.transform(raw)
        return np.clip(scaled, -self.clip_value, self.clip_value).astype(np.float32)


@dataclass(frozen=True)
class AutoMRLResult:
    best_dim: int
    cv_scores: dict[int, float]


class AutoMRLSelector:
    """Train-only inner-CV Matryoshka prefix selector over ``{64, 128, 512}``.

    Selects the optimal nested prefix dimension strictly on training data before fitting
    the final downstream tabular model (Paper #1 Section 2.3).
    """

    def __init__(
        self,
        candidate_dims: Sequence[int] = (64, 128, 512),
        *,
        n_splits: int = 5,
        task_type: str = "regression",
        random_state: int = 42,
        clip_value: float = 10.0,
    ) -> None:
        self.candidate_dims = tuple(int(d) for d in candidate_dims)
        self.n_splits = int(n_splits)
        self.task_type = task_type
        self.random_state = int(random_state)
        self.clip_value = float(clip_value)

    def select(
        self,
        X_full: np.ndarray,
        y: np.ndarray,
        estimator_factory: Callable[[], Any],
        score_fn: Callable[[np.ndarray, np.ndarray], float],
        *,
        higher_is_better: bool = False,
    ) -> AutoMRLResult:
        """Evaluate every candidate prefix via inner CV and return the winning dimension."""
        y_arr = np.asarray(y)
        n = len(y_arr)
        splits = 3 if n > 2500 else self.n_splits
        if self.task_type == "classification":
            cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=self.random_state)
            split_iter = list(cv.split(X_full, y_arr))
        else:
            cv = KFold(n_splits=splits, shuffle=True, random_state=self.random_state)
            split_iter = list(cv.split(X_full))

        cv_scores: dict[int, float] = {}
        for d in self.candidate_dims:
            if d > X_full.shape[1]:
                continue
            oof = np.zeros(n, dtype=np.float64)
            for tr, va in split_iter:
                scaler = StandardScaler()
                X_tr = np.clip(scaler.fit_transform(X_full[tr, :d]), -self.clip_value, self.clip_value)
                X_va = np.clip(scaler.transform(X_full[va, :d]), -self.clip_value, self.clip_value)
                est = estimator_factory()
                est.fit(X_tr, y_arr[tr])
                if self.task_type == "classification" and hasattr(est, "predict_proba"):
                    oof[va] = est.predict_proba(X_va)[:, 1]
                else:
                    oof[va] = est.predict(X_va)
            cv_scores[d] = float(score_fn(y_arr, oof))

        if not cv_scores:
            raise ValueError(f"None of candidate_dims={self.candidate_dims} fit X_full width {X_full.shape[1]}")

        best_dim = (
            max(cv_scores, key=lambda k: cv_scores[k])
            if higher_is_better
            else min(cv_scores, key=lambda k: cv_scores[k])
        )
        return AutoMRLResult(best_dim=best_dim, cv_scores=cv_scores)
