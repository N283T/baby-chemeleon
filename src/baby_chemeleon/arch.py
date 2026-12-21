"""Clean Paper #1 2D molecular GNN architectures and checkpoint serialization.

Provides Cuikmolmaker-compatible message-passing encoders and graph readouts used in
Baby-CheMeleon / Baby-Omni:

- ``JKBondMessagePassing``: 6-hop directed-bond MPNN with learned per-channel softmax
  Jumping Knowledge (fusing raw atom features, hop-1 local messages, and multi-hop JK).
- ``PNAReadout`` (``size_mode="log"`` / ``"sum"``): size-preserving Principal
  Neighbourhood Aggregation readout anchoring extensive scale to unity at ``N = 25``
  heavy atoms (``log(1 + N) / log(26)``).
- Stock Chemprop v2 ``BondMessagePassing`` with ``MeanAggregation`` / ``SumAggregation``
  for Stage 1 ``baby-d`` width baselines and ``Baby-Omni-Sum``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from chemprop import nn as cpnn
from chemprop.data.collate import BatchCuikMolGraph


def _make_activation(name: str) -> nn.Module:
    low = name.lower()
    if low == "relu":
        return nn.ReLU()
    if low == "leakyrelu":
        return nn.LeakyReLU(0.1)
    if low == "elu":
        return nn.ELU()
    if low == "silu":
        return nn.SiLU()
    if low == "gelu":
        return nn.GELU()
    if low == "prelu":
        return nn.PReLU()
    raise ValueError(f"Unsupported activation: {name!r}")


def _scatter_counts(batch: torch.Tensor, num_graphs: int, dtype: torch.dtype) -> torch.Tensor:
    ones = torch.ones(batch.shape[0], device=batch.device, dtype=dtype)
    counts = torch.zeros(num_graphs, device=batch.device, dtype=dtype)
    counts.scatter_add_(0, batch, ones)
    return counts.clamp_min(1.0)


def _scatter_sum(H: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    out = torch.zeros(num_graphs, H.shape[1], device=H.device, dtype=H.dtype)
    out.index_add_(0, batch, H)
    return out


def _scatter_mean(
    H: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s = _scatter_sum(H, batch, num_graphs)
    counts = _scatter_counts(batch, num_graphs, H.dtype).unsqueeze(1)
    return s / counts, s, counts


def _scatter_max(H: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    idx = batch.unsqueeze(1).expand(-1, H.shape[1])
    out = torch.zeros(num_graphs, H.shape[1], device=H.device, dtype=H.dtype)
    out.scatter_reduce_(0, idx, H, reduce="amax", include_self=False)
    return out


def _scatter_std(
    H: torch.Tensor, batch: torch.Tensor, mean: torch.Tensor, counts: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    diff2 = (H - mean[batch]).pow(2)
    var = _scatter_sum(diff2, batch, num_graphs) / counts
    return torch.sqrt(var.clamp_min(0.0) + 1e-5)


class PNAReadout(nn.Module):
    """Size-preserving Principal Neighbourhood Aggregation readout.

    - ``size_mode="log"`` (used in **Baby-Omni**): combines three LayerNorm streams
      ``[LN_mu(mu), LN_mu(mu) * log(1+N)/log(26), LN_max(max), LN_std(std)] -> Linear(4d -> d)``.
    - ``size_mode="sum"``: combines ``[mu, sum/20, max, std] -> Linear(4d -> d)``.
    """

    def __init__(self, d_h: int, size_mode: str = "log", sum_scale: float = 20.0) -> None:
        super().__init__()
        self.d_h = d_h
        self.size_mode = size_mode
        self.sum_scale = sum_scale
        self.log_ref = math.log(26.0)
        if size_mode == "log":
            self.ln_mean = nn.LayerNorm(d_h)
            self.ln_max = nn.LayerNorm(d_h)
            self.ln_std = nn.LayerNorm(d_h)
        elif size_mode != "sum":
            raise ValueError(f"Unsupported PNAReadout size_mode: {size_mode!r}")
        self.proj = nn.Linear(4 * d_h, d_h)

    def forward(self, H: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        mean, s, counts = _scatter_mean(H, batch, num_graphs)
        mx = _scatter_max(H, batch, num_graphs)
        sd = _scatter_std(H, batch, mean, counts, num_graphs)
        if self.size_mode == "log":
            m_n = self.ln_mean(mean)
            ext = m_n * (torch.log1p(counts) / self.log_ref)
            feat = torch.cat([m_n, ext, self.ln_max(mx), self.ln_std(sd)], dim=-1)
        else:
            feat = torch.cat([mean, s / self.sum_scale, mx, sd], dim=-1)
        return self.proj(feat)


def _directed_bond_message(H: torch.Tensor, bmg: BatchCuikMolGraph) -> torch.Tensor:
    """Chemprop directed-bond message aggregation without backtracking."""
    idx_v = bmg.edge_index[1].unsqueeze(1).expand(-1, H.shape[1])
    M_v = torch.zeros(bmg.V.shape[0], H.shape[1], dtype=H.dtype, device=H.device)
    M_v.scatter_add_(0, idx_v, H)
    return M_v[bmg.edge_index[0]] - H[bmg.rev_edge_index]


def _aggregate_to_atoms(H: torch.Tensor, bmg: BatchCuikMolGraph) -> torch.Tensor:
    idx_v = bmg.edge_index[1].unsqueeze(1).expand(-1, H.shape[1])
    M_v = torch.zeros(bmg.V.shape[0], H.shape[1], dtype=H.dtype, device=H.device)
    M_v.scatter_add_(0, idx_v, H)
    return M_v


class JKBondMessagePassing(nn.Module):
    """Directed-bond MPNN with per-channel Jumping Knowledge across message-passing hops."""

    def __init__(
        self,
        d_v: int = 72,
        d_e: int = 14,
        d_h: int = 512,
        depth: int = 6,
        activation: str = "leakyrelu",
    ) -> None:
        super().__init__()
        self.d_v = d_v
        self.d_e = d_e
        self.d_h = d_h
        self.depth = depth
        self.activation_name = activation
        self.W_i = nn.Linear(d_v + d_e, d_h, bias=False)
        self.W_h = nn.Linear(d_h, d_h, bias=False)
        self.tau = _make_activation(activation)
        self.hop_logits = nn.Parameter(torch.zeros(depth, d_h))
        self.W_o = nn.Linear(d_v + 2 * d_h, d_h)

    @property
    def output_dim(self) -> int:
        return self.d_h

    def forward(self, bmg: BatchCuikMolGraph) -> torch.Tensor:
        H_0 = self.W_i(torch.cat([bmg.V[bmg.edge_index[0]], bmg.E], dim=1))
        H = self.tau(H_0)
        hop_atoms: list[torch.Tensor] = [_aggregate_to_atoms(H, bmg)]
        for _ in range(1, self.depth):
            M = _directed_bond_message(H, bmg)
            H = self.tau(H_0 + self.W_h(M))
            hop_atoms.append(_aggregate_to_atoms(H, bmg))
        stacked = torch.stack(hop_atoms, dim=0)
        w = torch.softmax(self.hop_logits, dim=0).unsqueeze(1)
        M_jk = (stacked * w).sum(dim=0)
        M_local = hop_atoms[0]
        return self.W_o(torch.cat([bmg.V, M_local, M_jk], dim=1))


def build_mp_and_agg(
    *,
    d_h: int = 512,
    depth: int = 6,
    mp_type: str = "jk_dmpnn",
    agg_type: str = "pna_log",
    activation: str = "leakyrelu",
    d_v: int = 72,
    d_e: int = 14,
) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Construct ``(mp, agg, arch_spec)`` for Paper #1 encoder configurations."""
    mt = mp_type.lower()
    if mt == "dmpnn":
        act_arg: Any = (
            activation
            if activation.lower() in ("relu", "leakyrelu", "prelu", "tanh", "elu")
            else _make_activation(activation)
        )
        mp: nn.Module = cpnn.BondMessagePassing(
            d_v=d_v, d_e=d_e, d_h=d_h, depth=depth, dropout=0.0, activation=act_arg
        )
    elif mt == "jk_dmpnn":
        mp = JKBondMessagePassing(d_v=d_v, d_e=d_e, d_h=d_h, depth=depth, activation=activation)
    else:
        raise ValueError(f"Unknown mp_type: {mp_type!r}")

    at = agg_type.lower()
    if at == "mean":
        agg: nn.Module = cpnn.MeanAggregation()
    elif at == "sum":
        agg = cpnn.SumAggregation()
    elif at == "norm":
        agg = cpnn.NormAggregation()
    elif at == "pna_log":
        agg = PNAReadout(d_h=d_h, size_mode="log")
    elif at == "pna_sum":
        agg = PNAReadout(d_h=d_h, size_mode="sum")
    else:
        raise ValueError(f"Unknown agg_type: {agg_type!r}")

    arch_spec = {
        "d_h": d_h,
        "depth": depth,
        "mp_type": mt,
        "agg_type": at,
        "activation": activation.lower(),
        "d_v": d_v,
        "d_e": d_e,
    }
    return mp, agg, arch_spec


def load_arch_checkpoint(ckpt: dict[str, Any]) -> tuple[nn.Module, nn.Module] | None:
    """Restore ``(mp, agg)`` from a checkpoint dictionary containing ``arch_spec``."""
    spec = ckpt.get("arch_spec")
    if not isinstance(spec, dict):
        return None
    mp, agg, _ = build_mp_and_agg(**spec)
    mp.load_state_dict(ckpt["state_dict"])
    agg_sd = ckpt.get("agg_state_dict")
    if isinstance(agg_sd, dict) and agg_sd:
        agg.load_state_dict(agg_sd)
    return mp, agg
