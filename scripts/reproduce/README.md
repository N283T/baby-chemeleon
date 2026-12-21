# Paper Reproduction Scripts

This directory contains the curated Paper #1 experiment and figure-generation scripts from
*"Designing compact representations for data-efficient molecular property prediction with tabular foundation models"*.

| Paper Section / Figure | Script | Description |
|---|---|---|
| Section 2.1 / Fig. 2b–d, Fig. S1a–b | `exp_rev_s1_collinearity_generalization.py`, `exp_rev_s1_part2_axis345.py` | Constant-$I(X;Y)$ collinearity interventions across molecular encoders, linear combinations, non-chemical regression/classification, and $N \times \rho$ scaling |
| Section 2.1 / Fig. 2b–c, Fig. 4a | `exp_followup_sdm_tfms.py` | Cross-architecture evaluation on `TabFM`, `KumoTabular-Large`, and `Causilo 1.5` |
| Section 2.1 / Fig. 2a, Fig. 3a, Fig. S1c | `exp_followup_rofe.py` | 3-seed Haar-rotated PCA (`RoFE`) control on ExpansionRx, external 11 tasks, and `CycPeptMPDB` |
| Section 2.2 / Fig. 3a–b, Table S7 | `exp_rev_a3_geometry_audit.py` | Cross-encoder geometry and teacher-reconstruction analysis (`RankMe`, standardized mean $|r_{ij}|$, $\text{PR}_{\text{corr}}$, size $R^2$, teacher reconstruction) |
| Section 2.3 / Fig. 4, Table 1, Tables S13–S16 | `exp_rev_s2_a1_external_and_mrl_cv.py` | Locked external 11-task validation (`ASAP-Polaris-OpenADMET` 2025 + external TDC) and train-only `Auto-MRL` |
| Section 2.4 / Fig. 5b, Table 2, Tables S10–S11 | `exp_rev_a2_capacity_crowding.py` | Controlled 100k $3 \times 2$ width-scaling aqueous `ChEMBL3D` (`AIMNet2-CPCM`) experiment (`256 / 512 / 1024d`) |
| Figs. 2–5 & Figs. S1–S3 | `make_figures.py`, `make_esi_figures.py` | Standalone figure generation directly from the bundled `results/` JSON files (`outputs/figures/`) |
| Offline 4-Teacher Distillation | `src/baby_chemeleon/distill.py` | Multi-teacher Matryoshka + relational cosine + covariance regularization loss (Equation 2) |

### Instant Figure Reproduction (CPU, ~2 seconds)

```bash
python scripts/reproduce/make_figures.py
python scripts/reproduce/make_esi_figures.py
```

All 15 source JSON files (including complete 86-task 95% confidence intervals in `results/exp_rev_s2_a1_external_mrl/esi_full_86tasks_ci.json`) are included in `results/`.

> **Note:** Pretraining and full benchmark runs expect public datasets (`Polaris/TDC`, `MoleculeACE`, `OpenADMET`, `ASAP-Polaris-OpenADMET`, `CycPeptMPDB`, `Biogen ADME`, `ChEMBL3D`) and optional TFM packages (`pip install "baby-chemeleon[tfm,distill]"`). Inference with pretrained checkpoints only requires the base package (`pip install baby-chemeleon`).
