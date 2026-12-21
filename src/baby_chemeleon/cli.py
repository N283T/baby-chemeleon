"""Command-line interface for Baby-CheMeleon."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from baby_chemeleon.encoder import BabyCheMeleon
from baby_chemeleon.hub import download_checkpoint, list_models


def _read_smiles(path: Path, smiles_col: str) -> list[str]:
    if path.suffix.lower() in (".smi", ".txt"):
        return [line.strip().split()[0] for line in path.read_text().splitlines() if line.strip()]
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or smiles_col not in reader.fieldnames:
            raise ValueError(f"Column {smiles_col!r} not found in {path} (columns: {reader.fieldnames})")
        return [row[smiles_col].strip() for row in reader]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="baby-chemeleon",
        description="Compact 2D molecular representations for tabular foundation models.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-models", help="List available pretrained Baby-CheMeleon checkpoints.")

    p_dl = sub.add_parser("download", help="Download a pretrained checkpoint to the local cache.")
    p_dl.add_argument("model", default="baby-omni", nargs="?", help="Model name (default: baby-omni)")
    p_dl.add_argument("--cache-dir", type=Path, default=None)
    p_dl.add_argument("--force", action="store_true")

    p_enc = sub.add_parser("encode", help="Encode SMILES from a CSV/SMI file into a .npy matrix.")
    p_enc.add_argument("input", type=Path, help="Input CSV or .smi/.txt file")
    p_enc.add_argument("--out", "-o", type=Path, required=True, help="Output .npy path")
    p_enc.add_argument("--smiles-col", default="smiles", help="SMILES column name for CSV input")
    p_enc.add_argument("--model", default="baby-omni", help="Model name or local .pt path")
    p_enc.add_argument("--dim", type=int, default=None, help="Matryoshka prefix dim (e.g. 64, 128, 512)")
    p_enc.add_argument("--batch-size", type=int, default=512)
    p_enc.add_argument("--device", default=None, help="Device (cuda, cpu; default: auto)")

    args = parser.parse_args(argv)

    if args.cmd == "list-models":
        for name, spec in list_models().items():
            dims = "/".join(str(d) for d in spec.mrl_dims)
            print(f"{name:15s} | {spec.params_m:4.2f}M | dims={dims:15s} | {spec.description}")
    elif args.cmd == "download":
        p = download_checkpoint(args.model, cache_dir=args.cache_dir, force=args.force)
        print(f"Cached {args.model} -> {p}")
    elif args.cmd == "encode":
        smiles = _read_smiles(args.input, args.smiles_col)
        enc = BabyCheMeleon.from_pretrained(args.model, device=args.device)
        Z = enc.encode(smiles, dim=args.dim, batch_size=args.batch_size)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, Z)
        print(f"Saved {Z.shape} float32 embeddings -> {args.out}")


if __name__ == "__main__":
    main()
