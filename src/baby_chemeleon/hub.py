"""Pretrained model registry, verified downloads, and local checkpoint caching."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RELEASE_TAG = "v1.0.0"
REPO_SLUG = "N283T/baby-chemeleon"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    dim: int
    mrl_dims: tuple[int, ...]
    params_m: float
    sha256: str
    description: str

    @property
    def url(self) -> str:
        return f"https://github.com/{REPO_SLUG}/releases/download/{RELEASE_TAG}/{self.filename}"


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "baby-omni": ModelSpec(
        name="baby-omni",
        filename="baby-omni.pt",
        dim=512,
        mrl_dims=(64, 128, 256, 512),
        params_m=1.92,
        sha256="46b8a949ba5338347e29c541bc1ca445f70e9ca1bbd57d059d58c716316bd1ed",
        description="Flagship 4-teacher MRL distilled 2D encoder (JK-DMPNN + PNA-Log, 512d)",
    ),
    "baby-omni-sum": ModelSpec(
        name="baby-omni-sum",
        filename="baby-omni-sum.pt",
        dim=1024,
        mrl_dims=(64, 128, 256, 512, 1024),
        params_m=2.26,
        sha256="42fce41a337906888ce0d9332ae1485695952821e35d3b759bf8ae780da9a6ef",
        description="4-teacher MRL distilled Sum+LeakyReLU variant (1024d; strong bRo5 macrocycle transfer)",
    ),
    "baby-64": ModelSpec(
        name="baby-64",
        filename="baby-64.pt",
        dim=64,
        mrl_dims=(64,),
        params_m=0.02,
        sha256="68351bb39895644e66736bba870675c6770cd71b56701256589b2f50dda4b867",
        description="Stage 1 undistilled 1M-PubChem RDKit2D-pretrained width baseline (64d)",
    ),
    "baby-128": ModelSpec(
        name="baby-128",
        filename="baby-128.pt",
        dim=128,
        mrl_dims=(128,),
        params_m=0.05,
        sha256="386d4d0835f18daac0b89c1cc37dc4a83a941bc1ba178c3452fd1b97ccccd6cd",
        description="Stage 1 undistilled 1M-PubChem RDKit2D-pretrained width baseline (128d)",
    ),
    "baby-256": ModelSpec(
        name="baby-256",
        filename="baby-256.pt",
        dim=256,
        mrl_dims=(256,),
        params_m=0.17,
        sha256="c90ea7f0d3fccb7dd14b1cf4e0dd12d231322c3a24be628c25345c1a0dc8cb4e",
        description="Stage 1 undistilled 1M-PubChem RDKit2D-pretrained width baseline (256d)",
    ),
    "baby-512": ModelSpec(
        name="baby-512",
        filename="baby-512.pt",
        dim=512,
        mrl_dims=(512,),
        params_m=0.61,
        sha256="c050846872101fe08e9434b271eece287b428733952d5c4402016f54419159df",
        description="Stage 1 undistilled 1M-PubChem RDKit2D-pretrained width baseline (512d)",
    ),
    "baby-1024": ModelSpec(
        name="baby-1024",
        filename="baby-1024.pt",
        dim=1024,
        mrl_dims=(1024,),
        params_m=2.26,
        sha256="c2c73cdb8195394b7651143f2328b6d43eab7ef4a6791477c30bc32a8bab680c",
        description="Stage 1 undistilled 1M-PubChem RDKit2D-pretrained width baseline (1024d)",
    ),
}


def list_models() -> dict[str, ModelSpec]:
    """Return a copy of the pretrained model registry."""
    return dict(MODEL_REGISTRY)


def default_cache_dir() -> Path:
    env = os.environ.get("BABY_CHEMELEON_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "baby-chemeleon" / RELEASE_TAG


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_checkpoint(
    model_name: str = "baby-omni",
    *,
    cache_dir: Path | str | None = None,
    force: bool = False,
    verify_sha256: bool = True,
) -> Path:
    """Download and cache a pretrained checkpoint from GitHub Releases (with SHA256 check)."""
    key = model_name.lower()
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model {model_name!r}. Available models: {valid}")

    spec = MODEL_REGISTRY[key]
    dest_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec.filename

    if dest.exists() and not force:
        if not verify_sha256 or _sha256(dest) == spec.sha256:
            return dest

    headers = {"User-Agent": "baby-chemeleon-hub/1.0"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    tmp = dest.with_suffix(".pt.tmp")
    req = urllib.request.Request(spec.url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            buf = resp.read(1 << 18)
            if not buf:
                break
            out.write(buf)

    if verify_sha256:
        actual = _sha256(tmp)
        if actual != spec.sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 mismatch for {spec.filename}: expected {spec.sha256}, got {actual}"
            )

    tmp.replace(dest)
    return dest
