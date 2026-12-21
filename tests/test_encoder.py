"""Unit tests for Baby-CheMeleon architecture, MRL utilities, CLI, and checkpoint parity."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from baby_chemeleon import (
    AutoMRLSelector,
    BabyCheMeleon,
    Hyb128Featurizer,
    build_mp_and_agg,
    list_models,
    load_arch_checkpoint,
)
from baby_chemeleon.cli import main as cli_main

SAMPLE_SMILES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "O=C(O)c1ccccc1O",
    "Cc1ccc(S(=O)(=O)N)cc1",
    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
]


def test_registry_has_all_paper1_models() -> None:
    reg = list_models()
    expected = {"baby-omni", "baby-omni-sum", "baby-64", "baby-128", "baby-256", "baby-512", "baby-1024"}
    assert expected.issubset(reg.keys())
    assert reg["baby-omni"].dim == 512
    assert reg["baby-omni"].mrl_dims == (64, 128, 256, 512)
    assert len(reg["baby-omni"].sha256) == 64


def test_jk_pna_log_roundtrip_and_prefix_slicing() -> None:
    torch.manual_seed(0)
    mp, agg, spec = build_mp_and_agg(
        d_h=64, depth=3, mp_type="jk_dmpnn", agg_type="pna_log", activation="leakyrelu"
    )
    ckpt = {
        "arch_spec": spec,
        "state_dict": mp.state_dict(),
        "agg_state_dict": agg.state_dict(),
        "mrl_dims": [16, 32, 64],
    }
    loaded = load_arch_checkpoint(ckpt)
    assert loaded is not None
    mp2, agg2 = loaded

    enc = BabyCheMeleon(mp2, agg2, d_h=64, mrl_dims=(16, 32, 64), device="cpu")
    z64 = enc.encode(SAMPLE_SMILES[:4], dim=64)
    z16 = enc.encode(SAMPLE_SMILES[:4], dim=16)

    assert z64.shape == (4, 64)
    assert z16.shape == (4, 16)
    assert z64.dtype == np.float32
    assert np.all(np.isfinite(z64))
    np.testing.assert_allclose(z64[:, :16], z16, atol=1e-6)


def test_invalid_smiles_handling() -> None:
    mp, agg, _ = build_mp_and_agg(d_h=32, depth=2, mp_type="jk_dmpnn", agg_type="pna_log")
    enc = BabyCheMeleon(mp, agg, d_h=32, device="cpu")

    with pytest.warns(UserWarning, match="invalid SMILES"):
        z = enc.encode(["CCO", "NOT_A_SMILES", "c1ccccc1"], dim=32, strict=False)
    assert z.shape == (3, 32)
    assert np.all(np.isfinite(z[0]))
    assert np.all(np.isnan(z[1]))
    assert np.all(np.isfinite(z[2]))

    with pytest.raises(ValueError, match="invalid SMILES"):
        enc.encode(["CCO", "NOT_A_SMILES"], dim=32, strict=True)


def test_hyb128_featurizer_train_only_fit_transform() -> None:
    torch.manual_seed(1)
    mp, agg, _ = build_mp_and_agg(d_h=64, depth=2, mp_type="jk_dmpnn", agg_type="pna_log")
    enc = BabyCheMeleon(mp, agg, d_h=64, device="cpu")
    hyb = Hyb128Featurizer(enc, omni_dim=32, svd_dim=4, random_state=42)

    X_tr = hyb.fit_transform(SAMPLE_SMILES[:7])
    X_te = hyb.transform(SAMPLE_SMILES[7:])
    assert X_tr.shape[0] == 7
    assert X_te.shape == (3, X_tr.shape[1])
    assert np.all(np.isfinite(X_tr))
    assert np.all(np.isfinite(X_te))
    assert np.max(np.abs(X_tr)) <= 10.0 + 1e-5
    assert np.max(np.abs(X_te)) <= 10.0 + 1e-5


def test_auto_mrl_selector() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 128)).astype(np.float32)
    # Signal lives purely in first 16 dims -> smaller prefix should beat 128d
    w = np.zeros(128, dtype=np.float32)
    w[:16] = rng.normal(size=16)
    y = X @ w + 0.1 * rng.normal(size=60)

    sel = AutoMRLSelector(candidate_dims=(16, 64, 128), n_splits=3, task_type="regression")
    res = sel.select(X, y, estimator_factory=lambda: Ridge(alpha=1.0), score_fn=mean_absolute_error)
    assert res.best_dim == 16
    assert set(res.cv_scores.keys()) == {16, 64, 128}


def test_cli_list_models(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["list-models"])
    out = capsys.readouterr().out
    assert "baby-omni" in out
    assert "baby-omni-sum" in out


@pytest.mark.skipif(
    not os.environ.get("BABY_CHEMELEON_TEST_WEIGHTS_DIR"),
    reason="Set BABY_CHEMELEON_TEST_WEIGHTS_DIR to run local checkpoint loading tests.",
)
def test_local_release_checkpoints_load_and_encode() -> None:
    wdir = Path(os.environ["BABY_CHEMELEON_TEST_WEIGHTS_DIR"])
    for name, expected_dim in [
        ("baby-omni", 512),
        ("baby-omni-sum", 1024),
        ("baby-64", 64),
        ("baby-512", 512),
    ]:
        enc = BabyCheMeleon.from_pretrained(wdir / f"{name}.pt", device="cpu")
        z = enc.encode(SAMPLE_SMILES[:5])
        assert z.shape == (5, expected_dim)
        assert np.all(np.isfinite(z))
