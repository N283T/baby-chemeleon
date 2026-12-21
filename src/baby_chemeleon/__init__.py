"""Baby-CheMeleon: Compact 2D molecular representations for tabular foundation models."""

from baby_chemeleon.arch import (
    JKBondMessagePassing,
    PNAReadout,
    build_mp_and_agg,
    load_arch_checkpoint,
)
from baby_chemeleon.encoder import BabyCheMeleon, load_mp_and_agg
from baby_chemeleon.hub import MODEL_REGISTRY, ModelSpec, download_checkpoint, list_models
from baby_chemeleon.mrl import (
    AutoMRLResult,
    AutoMRLSelector,
    Hyb128Featurizer,
    compute_ecfp4,
    compute_rdkit2d,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AutoMRLResult",
    "AutoMRLSelector",
    "BabyCheMeleon",
    "Hyb128Featurizer",
    "JKBondMessagePassing",
    "MODEL_REGISTRY",
    "ModelSpec",
    "PNAReadout",
    "build_mp_and_agg",
    "compute_ecfp4",
    "compute_rdkit2d",
    "download_checkpoint",
    "list_models",
    "load_arch_checkpoint",
    "load_mp_and_agg",
]
