<p align="center">
  <img src="assets/baby-chemeleon-logo-horizontal.svg" alt="Baby-CheMeleon" width="320" />
</p>

<h3 align="center">Rethinking molecular representations for tabular foundation models: compactness, chemical knowledge and predictive utility</h3>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25489434"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25489434.svg" alt="DOI: 10.5281/zenodo.25489434" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0F766E.svg" alt="License: MIT" /></a>
  <a href="https://github.com/N283T/baby-chemeleon/releases"><img src="https://img.shields.io/badge/Weights-v1.0.0%20(CC--BY--4.0)-1D4ED8.svg" alt="Weights: v1.0.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-334155.svg" alt="Python 3.11+" />
</p>

**Baby-CheMeleon** is a family of compact, conformer-free 2D molecular graph encoders for in-context **tabular foundation models (TFMs)** (`TabPFN-3.5`, `TabICLv2`, `TabFM`, `KumoTabular-Large`, `Causilo 1.5`).

Its flagship model, **Baby-Omni** (1.92M parameters, `JK-DMPNN + PNA-Log`, nested `64/128/256/512d` Matryoshka prefixes), distills four frozen teachers (`CheMeleon`, `MiniMol`, `3D Monroe`, `Mordred`) offline on 200k unlabeled PubChem molecules and runs from 2D molecular graphs alone at ~0.11–0.12 ms/mol (encoder-only latency, RTX 5080).

<p align="center">
  <img src="assets/fig1_overview.png" alt="Width sensitivity across fine-tuning and frozen TabPFN-3.5" width="100%" />
</p>

## Key Findings

- **Width requirements depend on the downstream learner:** Across 75 core tasks, shrinking native encoder width to 64d drops median score by `−15.6%` under direct fine-tuning versus `−2.8%` with frozen `TabPFN-3.5` (relative to `CheMeleon-2048`).
- **Compact 86-task gains:** Across 86 benchmark tasks (75 core + 11 external, 5,000-resample Murcko-scaffold cluster bootstrap), `Baby-Omni` (512d) improves over `CheMeleon-2048` by **+4.78%** (95% CI `3.75–6.09%`, Holm `p = 0.0012`), led by Core-75 (`+4.70%`) and 7 retrospective ASAP endpoints (`+7.71%`; 4 grouped TDC tasks null, `+1.25%`).
- **Distillation vs. online 4-teacher compression:** `Baby-Omni` meets a 2% relative non-inferiority margin against 190k-fit `4T-190k-RoFE-512` on ExpansionRx-9 (`0.6515` vs. `0.6512` MA-RAE) without test-time conformers, while the online four-teacher projection leads by `2.73%` on External-11.
- **Readout & boundary conditions:** Size-preserving `JK-PNA-Log` improves cyclic-peptide Caco-2 permeability prediction (`R² = 0.572` vs. `0.492`; no significant gain on PAMPA). Two independent stress tests further map limits of appended correlated features and auxiliary aqueous 3D supervision, while compact hybrids (`Hyb-128`, 409d) achieve the lowest full-curve normalized AULC error (`0.3576`).

## Installation

```bash
pip install git+https://github.com/N283T/baby-chemeleon.git
```

Optional extras for downstream TFMs or distillation:

```bash
pip install "baby-chemeleon[tfm] @ git+https://github.com/N283T/baby-chemeleon.git"
pip install "baby-chemeleon[distill] @ git+https://github.com/N283T/baby-chemeleon.git"
```

## Quickstart

```python
from baby_chemeleon import BabyCheMeleon, Hyb128Featurizer

enc = BabyCheMeleon.from_pretrained("baby-omni")  # auto-downloads & verifies SHA256
smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]

Z_512 = enc.encode(smiles, dim=512)  # (3, 512) float32
Z_64  = enc.encode(smiles, dim=64)   # (3, 64)  float32 nested prefix

# Compact 409d hybrid: Baby-Omni [:128] + train-fit RDKit2D + ECFP4-SVD64
hyb = Hyb128Featurizer(enc)
X_train = hyb.fit_transform(train_smiles)
X_test  = hyb.transform(test_smiles)
```

CLI:

```bash
baby-chemeleon list-models
baby-chemeleon encode molecules.csv --smiles-col smiles --model baby-omni --dim 512 -o embeddings.npy
```

## Pretrained Models (`v1.0.0`)

Checkpoints are hosted on [GitHub Releases (`v1.0.0`)](https://github.com/N283T/baby-chemeleon/releases/tag/v1.0.0) and archived on [Zenodo (`10.5281/zenodo.25489434`)](https://doi.org/10.5281/zenodo.25489434) (including 3 seeds of `Baby-Omni` and the 200k PubChem distillation SMILES).

| Model | Architecture | Params | Dims | Size |
|---|---|---:|---|---:|
| **`baby-omni`** | 4T distilled `JK-DMPNN + PNA-Log` (default) | 1.92M | `64 / 128 / 256 / 512` | 7.4 MB |
| **`baby-omni-sum`** | 4T distilled `D-MPNN + Sum + LeakyReLU` | 2.26M | `64 / 128 / 256 / 512 / 1024` | 8.7 MB |
| `baby-64` … `baby-1024` | Undistilled 1M-PubChem width ladder | 18K–2.26M | `64` … `1024` | 75 KB–8.7 MB |

## Reproducing Paper Figures & Audits

Verified JSON outputs for all 86 tasks, matched 4-teacher controls, fixed-$d$ geometry interventions, learning curves, cyclic-peptide size controls, and 3-seed aqueous QM12 probes are bundled in `results/`. Regenerate all manuscript and ESI figures on CPU:

```bash
python scripts/reproduce/make_figures.py      # -> outputs/figures/fig1..fig5_*.{svg,pdf,png}
python scripts/reproduce/make_esi_figures.py  # -> outputs/figures/figS1..figS3_*.{pdf,png}
```

See [`scripts/reproduce/README.md`](scripts/reproduce/README.md) for the complete figure and experiment script mapping.

## Citation

```bibtex
@misc{nagae2026babychemeleon,
  title  = {Rethinking molecular representations for tabular foundation models: compactness, chemical knowledge and predictive utility},
  author = {Nagae, Tsubasa and Tomii, Kentaro},
  year   = {2026},
  doi    = {10.5281/zenodo.25489434},
  url    = {https://github.com/N283T/baby-chemeleon}
}
```

## License

Code: [MIT](LICENSE) · Pretrained weights & reproduction data: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
