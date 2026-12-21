<p align="center">
  <img src="assets/baby-chemeleon-logo-horizontal.svg" alt="Baby-CheMeleon" width="420" />
</p>

<h3 align="center">Designing compact representations for data-efficient molecular property prediction with tabular foundation models</h3>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25489435"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25489435.svg" alt="DOI: 10.5281/zenodo.25489435" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0F766E.svg" alt="License: MIT" /></a>
  <a href="https://github.com/N283T/baby-chemeleon/releases"><img src="https://img.shields.io/badge/Weights-v1.0.0%20(CC--BY--4.0)-1D4ED8.svg" alt="Weights: v1.0.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-334155.svg" alt="Python 3.11+" />
</p>

**Baby-CheMeleon** is a family of compact, conformer-free 2D molecular graph encoders designed specifically for in-context **tabular foundation models (TFMs)** such as `TabPFN-3.5`, `TabICLv2`, `TabFM`, `KumoTabular-Large`, and `Causilo 1.5`.

Its flagship encoder, **Baby-Omni** (1.92M parameters, `JK-DMPNN + PNA-Log`, 512d nested Matryoshka embeddings), is trained offline in ~14 minutes on 200k unlabeled PubChem molecules from four complementary teachers (`3D Monroe`, `MiniMol`, `CheMeleon`, and `Mordred`) — requiring **zero 3D conformer generation at inference** (`14,242 mol/s` on a single RTX 5080).

<p align="center">
  <img src="assets/fig1_overview.png" alt="Baby-CheMeleon Conceptual Overview" width="100%" />
</p>

---

## Highlights

- **TFM Collinearity Sensitivity (5/5 TFM families):** Controlled constant-$I(X;Y)$ perturbations across `TabPFN-3.5`, `TabICLv2`, `TabFM`, `KumoTabular-Large`, and `Causilo 1.5` show that imperfectly correlated features degrade TFM predictions far more severely than independent noise, contrasting with tree-based (`LightGBM`) and linear (`RidgeCV`) models.
- **86-Task Validation (30W / 56D / 0L):** Using $4.5\times$ fewer parameters than `CheMeleon-2048` (1.92M vs. 8.71M), locked `Baby-Omni [:512]` achieves **25W/50D/0L** (median $+2.94\%$) on 75 core tasks and **5W/6D/0L** (median $+5.32\%$) on 11 external tasks excluded from model selection under `TabPFN-3.5`, with consistent gains across four independent TFM architectures.
- **Macrocycle Extrapolation without Macrocycle Pretraining:** Size-preserving `JK-PNA-Log` (`Baby-Omni`, $R^2 = 0.572$) and `Sum+LeakyReLU` (`Baby-Omni-Sum`, $R^2 = 0.581$) preserve heavy-atom-count scaling and transfer frozen from small molecules to $\sim 1.4\ \text{kDa}$ cyclic peptides (`CycPeptMPDB` Caco-2), outperforming `CheMeleon-2048` ($0.497$), `RoFE-512` ($0.512$), and analytical `RDKit2D` ($0.564$).
- **Flexible Deployment (`Auto-MRL` & `Hyb-128`):** Nested Matryoshka prefixes (`64 / 128 / 256 / 512d`) support train-only inner-CV dimension selection (`Auto-MRL`: **32W/53D/1L** across 86 tasks) and a compact 409d hybrid with `RDKit2D + ECFP4-SVD64` (`Hyb-128`: **33W/52D/1L** vs. 2,329d `CheM+RD/FP`, $4.7\times$ faster TFM runtime).

---

## Installation

```bash
pip install git+https://github.com/N283T/baby-chemeleon.git
```

Or with `uv`:

```bash
uv pip install git+https://github.com/N283T/baby-chemeleon.git
```

Optional extras for downstream TFMs or offline distillation:

```bash
pip install "baby-chemeleon[tfm] @ git+https://github.com/N283T/baby-chemeleon.git"
pip install "baby-chemeleon[distill] @ git+https://github.com/N283T/baby-chemeleon.git"
```

---

## Quickstart

### 1. Encode SMILES with `Baby-Omni` (5 lines)

```python
from baby_chemeleon import BabyCheMeleon

enc = BabyCheMeleon.from_pretrained("baby-omni")  # auto-downloads & verifies SHA256
smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]

Z_512 = enc.encode(smiles, dim=512)  # (3, 512) float32 — full SAR / clearance / binding
Z_64  = enc.encode(smiles, dim=64)   # (3, 64)  float32 — compact prefix for LogD / solubility / permeability
```

### 2. Compact Classical-Descriptor Hybrid (`Hyb-128`, 409d)

```python
from baby_chemeleon import BabyCheMeleon, Hyb128Featurizer

enc = BabyCheMeleon.from_pretrained("baby-omni")
hyb = Hyb128Featurizer(enc)

X_train = hyb.fit_transform(train_smiles)  # train-only RDKit2D + ECFP4-SVD64 + Baby-Omni [:128]
X_test  = hyb.transform(test_smiles)       # zero data leakage
```

### 3. Train-Only Matryoshka Dimension Selection (`Auto-MRL`)

```python
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from baby_chemeleon import AutoMRLSelector

selector = AutoMRLSelector(candidate_dims=(64, 128, 512), n_splits=5, task_type="regression")
res = selector.select(
    Z_train_512,
    y_train,
    estimator_factory=lambda: RidgeCV(),  # or TabPFNRegressor()
    score_fn=mean_absolute_error,
    higher_is_better=False,
)
print(res.best_dim, res.cv_scores)
```

### 4. Command-Line Interface

```bash
baby-chemeleon list-models
baby-chemeleon encode molecules.csv --smiles-col smiles --model baby-omni --dim 512 -o embeddings.npy
```

---

## Pretrained Model Zoo (`v1.0.0`)

All checkpoints are hosted on [GitHub Releases (`v1.0.0`)](https://github.com/N283T/baby-chemeleon/releases/tag/v1.0.0) and permanently archived on [Zenodo (`10.5281/zenodo.25489435`)](https://doi.org/10.5281/zenodo.25489435) (including all three training seeds of `Baby-Omni` and the 200k PubChem distillation SMILES) with SHA256 verification and automatic caching in `~/.cache/baby-chemeleon/v1.0.0` (override with `BABY_CHEMELEON_CACHE_DIR`).

| Model Name | Role | Params | Dims (MRL) | Size | Notes |
|---|---|---:|---|---:|---|
| **`baby-omni`** | Flagship 4-teacher distilled (`JK-DMPNN + PNA-Log`) | 1.92M | `64 / 128 / 256 / 512` | 7.4 MB | Recommended default (30W/56D/0L vs. CheMeleon across 86 tasks) |
| **`baby-omni-sum`** | 4-teacher distilled (`D-MPNN + Sum + LeakyReLU`) | 2.26M | `64 / 128 / 256 / 512 / 1024` | 8.7 MB | Highest bRo5 macrocycle Caco-2 transfer ($R^2 = 0.581$) |
| `baby-64` | Stage 1 undistilled width baseline | 0.02M | `64` | 75 KB | 1M PubChem RDKit2D pretrained |
| `baby-128` | Stage 1 undistilled width baseline | 0.05M | `128` | 210 KB | 1M PubChem RDKit2D pretrained |
| `baby-256` | Stage 1 undistilled width baseline | 0.17M | `256` | 674 KB | 1M PubChem RDKit2D pretrained |
| `baby-512` | Stage 1 undistilled width baseline | 0.61M | `512` | 2.4 MB | 1M PubChem RDKit2D pretrained |
| `baby-1024` | Stage 1 undistilled width baseline | 2.26M | `1024` | 8.7 MB | 1M PubChem RDKit2D pretrained |

---

## Summary of Benchmark Results (86 Tasks)

| Comparison | Downstream Model | Core 75 (Med. $\Delta\%$) | External 11 (Med. $\Delta\%$) | All 86 (W/D/L) |
|---|---|---:|---:|---:|
| **`Baby-Omni [:512]`** vs. `CheMeleon-2048` | `TabPFN-3.5` | **25/50/0 (+2.94%)** | **5/6/0 (+5.32%)** | **30/56/0** |
| **`Baby-Omni (Auto-MRL)`** vs. `CheMeleon-2048` | `TabPFN-3.5` | **26/48/1 (+2.99%)** | **6/5/0 (+5.32%)** | **32/53/1** |
| `Baby-Omni [:512]` vs. `CheMeleon-2048` | Direct FT (5-seed) | **6/67/2 (+1.62%)** | — | — |
| `Baby-Omni [:512]` vs. `CheMeleon-2048` | `TabFM` | — | **3/8/0 (+5.82%)** | — |
| `Baby-Omni [:128]` vs. `CheMeleon-2048` | `KumoTabular-Large` | — | **6/3/2 (+6.26%)** | — |
| `Baby-Omni [:512]` vs. `CheMeleon-2048` | `Causilo 1.5` | — | 3/6/2 (+0.27%) | — |
| **`Hyb-128`** vs. `CheM+RD/FP` (2,329d) | `TabPFN-3.5` | **28/46/1 (+2.11%)** | **5/6/0 (+2.03%)** | **33/52/1** |
| **`Hyb-128`** vs. `RDKit2D+ECFP4` | `TabPFN-3.5` | **33/40/2 (+2.16%)** | **4/7/0 (+2.10%)** | **37/47/2** |

---

## Reproducing Paper Figures & Results

Verified numerical result JSONs for all 86 benchmark tasks, 5-TFM collinearity sweeps, RoFE controls, cross-encoder geometry audits, 3-axis physical probes, SAE decompositions, and ChEMBL3D width-scaling experiments are bundled in `results/` (~610 KB). Regenerate all quantitative manuscript and ESI figures on CPU in seconds:

```bash
python scripts/reproduce/make_figures.py      # -> outputs/figures/fig2..fig5_*.{pdf,png}
python scripts/reproduce/make_esi_figures.py  # -> outputs/figures/figS1..figS3_*.{pdf,png}
```

Full experiment scripts and reproduction mappings are documented in [`scripts/reproduce/README.md`](scripts/reproduce/README.md).

## Citation

```bibtex
@misc{nagae2026babychemeleon,
  title  = {Designing compact representations for data-efficient molecular property prediction with tabular foundation models},
  author = {Nagae, Tsubasa and Tomii, Kentaro},
  year   = {2026},
  doi    = {10.5281/zenodo.25489435},
  url    = {https://github.com/N283T/baby-chemeleon}
}
```

## License & Acknowledgements

- **Code:** [MIT License](LICENSE)
- **Pretrained weights & figure data:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- Built upon [Chemprop v2](https://github.com/chemprop/chemprop), [CheMeleon](https://doi.org/10.1021/acs.jcim.6c01546), [RDKit](https://www.rdkit.org), and the open benchmarks from OpenADMET, ASAP Discovery / Polaris, TDC, MoleculeACE, CycPeptMPDB, Biogen ADME, and ChEMBL3D.
