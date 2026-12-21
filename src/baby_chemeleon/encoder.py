"""High-level inference and Chemprop-compatible encoder API for Baby-CheMeleon."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from chemprop import nn as cpnn
from chemprop.featurizers import CuikmolmakerMolGraphFeaturizer
from rdkit import Chem, rdBase

from baby_chemeleon.arch import load_arch_checkpoint
from baby_chemeleon.hub import MODEL_REGISTRY, download_checkpoint


def load_mp_and_agg(checkpoint_path: str | Path) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Load ``(mp, agg, metadata)`` from any Paper #1 ``.pt`` checkpoint."""
    p = Path(checkpoint_path)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint payload at {p}: expected dict")

    loaded = load_arch_checkpoint(ckpt)
    if loaded is not None:
        mp, agg = loaded
        meta = {
            "arch_spec": ckpt.get("arch_spec", {}),
            "mrl_dims": tuple(ckpt.get("mrl_dims", (ckpt["arch_spec"]["d_h"],))),
            "d_h": int(ckpt["arch_spec"]["d_h"]),
        }
        return mp, agg, meta

    if "hyper_parameters" in ckpt and "state_dict" in ckpt:
        hp = ckpt["hyper_parameters"]
        mp = cpnn.BondMessagePassing(**hp)
        mp.load_state_dict(ckpt["state_dict"])
        agg = cpnn.MeanAggregation()
        d_h = int(hp["d_h"])
        meta = {"hyper_parameters": hp, "mrl_dims": (d_h,), "d_h": d_h}
        return mp, agg, meta

    raise ValueError(f"Unrecognized Baby-CheMeleon checkpoint keys in {p}: {list(ckpt.keys())}")


class BabyCheMeleon(nn.Module):
    """Conformer-free 2D molecular graph encoder (Baby-CheMeleon / Baby-Omni).

    Example
    -------
    >>> enc = BabyCheMeleon.from_pretrained("baby-omni")
    >>> Z = enc.encode(["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"], dim=512)
    >>> Z.shape
    (3, 512)
    """

    def __init__(
        self,
        mp: nn.Module,
        agg: nn.Module,
        *,
        d_h: int,
        mrl_dims: tuple[int, ...] | None = None,
        model_name: str = "custom",
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.mp = mp
        self.agg = agg
        self.d_h = int(d_h)
        self.mrl_dims = tuple(mrl_dims) if mrl_dims is not None else (self.d_h,)
        self.model_name = model_name
        self._featurizer: CuikmolmakerMolGraphFeaturizer | None = None
        if device is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
        self.to(dev)
        self.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path = "baby-omni",
        *,
        device: str | torch.device | None = None,
        cache_dir: str | Path | None = None,
        verify_sha256: bool = True,
    ) -> BabyCheMeleon:
        """Load a pretrained model by registry name or local ``.pt`` checkpoint path."""
        candidate = Path(model_name_or_path)
        if candidate.is_file():
            ckpt_path = candidate
            name = candidate.stem
        elif str(model_name_or_path).lower() in MODEL_REGISTRY:
            name = str(model_name_or_path).lower()
            ckpt_path = download_checkpoint(
                name, cache_dir=cache_dir, verify_sha256=verify_sha256
            )
        else:
            valid = ", ".join(sorted(MODEL_REGISTRY))
            raise FileNotFoundError(
                f"{model_name_or_path!r} is neither an existing file nor a registered model ({valid})."
            )

        mp, agg, meta = load_mp_and_agg(ckpt_path)
        return cls(
            mp,
            agg,
            d_h=meta["d_h"],
            mrl_dims=meta["mrl_dims"],
            model_name=name,
            device=device,
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def featurizer(self) -> CuikmolmakerMolGraphFeaturizer:
        if self._featurizer is None:
            self._featurizer = CuikmolmakerMolGraphFeaturizer()
        return self._featurizer

    def forward(self, bmg: Any, *, dim: int | None = None) -> torch.Tensor:
        """Differentiable forward pass on a Chemprop ``BatchCuikMolGraph`` (for fine-tuning)."""
        H_v = self.mp(bmg)
        z = self.agg(H_v, bmg.batch)
        if dim is not None:
            if not (1 <= dim <= self.d_h):
                raise ValueError(f"dim must be in [1, {self.d_h}], got {dim}")
            z = z[:, :dim]
        return z

    @torch.no_grad()
    def encode(
        self,
        smiles: Sequence[str],
        *,
        dim: int | None = None,
        batch_size: int = 512,
        strict: bool = False,
    ) -> np.ndarray:
        """Encode SMILES strings into a float32 NumPy matrix of shape ``(N, dim)``.

        Parameters
        ----------
        smiles:
            Sequence of SMILES strings.
        dim:
            Matryoshka prefix dimension (e.g., ``64``, ``128``, ``256``, ``512`` for
            ``baby-omni``). Defaults to the full embedding dimension ``self.d_h``.
        batch_size:
            Batch size for C++ Cuikmolmaker featurization and GPU forward pass.
        strict:
            If True, raise ``ValueError`` on invalid SMILES; otherwise emit ``NaN`` rows.
        """
        out_dim = self.d_h if dim is None else int(dim)
        if not (1 <= out_dim <= self.d_h):
            raise ValueError(f"dim must be in [1, {self.d_h}], got {out_dim}")

        n = len(smiles)
        if n == 0:
            return np.empty((0, out_dim), dtype=np.float32)

        blocker = rdBase.BlockLogs()  # noqa: F841
        valid_idx: list[int] = []
        valid_smi: list[str] = []
        invalid_idx: list[int] = []
        for i, smi in enumerate(smiles):
            if isinstance(smi, str) and smi.strip() and Chem.MolFromSmiles(smi) is not None:
                valid_idx.append(i)
                valid_smi.append(smi)
            else:
                invalid_idx.append(i)

        if invalid_idx:
            if strict:
                raise ValueError(f"Found {len(invalid_idx)} invalid SMILES (first index {invalid_idx[0]}).")
            warnings.warn(
                f"Returning NaN rows for {len(invalid_idx)} invalid SMILES.",
                stacklevel=2,
            )

        out = np.full((n, out_dim), np.nan, dtype=np.float32)
        if not valid_smi:
            return out

        self.eval()
        dev = self.device
        chunks: list[np.ndarray] = []
        for start in range(0, len(valid_smi), batch_size):
            bmg = self.featurizer(valid_smi[start : start + batch_size])
            bmg.to(dev)
            z = self.forward(bmg, dim=out_dim)
            chunks.append(z.detach().cpu().numpy().astype(np.float32))
        emb = np.concatenate(chunks, axis=0)
        out[valid_idx] = emb
        return out
