# Paper Reproduction Scripts

Curated experiment and figure-generation scripts accompanying:
*"Rethinking molecular representations for tabular foundation models: compactness, chemical knowledge and predictive utility"*.

| Paper Section / Figure | Script | Description |
|---|---|---|
| Fig. 1–5 (main figures) | `make_figures.py` (`make_p1_chemsci_fig{1..5}.py`, `p1_chemsci_svg.py`) | Generates all five manuscript figures directly from `results/` into `outputs/figures/` |
| Figs. S1–S3 (ESI) | `make_esi_figures.py` | Generates all three ESI figures from `results/` into `outputs/figures/` |
| Unified 86-task audit & cluster bootstrap | `exp_p1_chemsci_audit.py`, `exp_p1_chemsci_reaggregate_grouped86.py` | Split provenance, overlap checks, and 5,000-resample Murcko-scaffold cluster bootstrap |
| Section 2.2 / Fig. 2c, Tables S8–S9 | `exp_p1_chemsci_matched_teachers.py` | 17-arm matched 4-teacher controls (`4T-190k-RoFE`, `4T-MLP-AE`, `4T-concat`, compute/coverage) |
| Section 2.3 / Fig. 3c–d, Table S13 | `exp_p1_chemsci_size_controls.py` | 19-arm `CycPeptMPDB` Caco-2 and PAMPA size-control transfer study |
| Section 2.4 / Fig. 4a–b, Tables S1–S6 | `exp_p1_chemsci_geometry_intervention.py`, `exp_rev_s1_collinearity_generalization.py`, `exp_followup_sdm_tfms.py` | Redundant column append, fixed-$d$ invertible shear/controls, and ZCA whitening across five TFM families |
| Section 2.4 / Fig. 4c–d, Table 1, Table S15 | `exp_p1_chemsci_qm_width_replicate.py` | 3-seed 100k aqueous `ChEMBL3D` (`AIMNet2-CPCM`) width-scaling replication |
| Section 2.5 / Fig. 5c–d, Tables S17–S19 | `exp_p1_chemsci_label_efficiency.py` | External-11 nested learning curves, normalized AULC, and 4-predictor low-$N$ comparisons |
| Offline 4-teacher distillation | `src/baby_chemeleon/distill.py` | Multi-teacher Matryoshka + relational cosine + normalized correlation penalty |

## Quick Figure Reproduction (CPU)

```bash
python scripts/reproduce/make_figures.py
python scripts/reproduce/make_esi_figures.py
```

All 34 verified JSON artifacts (including `results/exp_p1_chemsci/audit/unified_86tasks_grouped_boot5000.json`) are bundled in `results/`. Note that `results/exp_p1_chemsci/geometry/stage1_results.json` omits the raw per-molecule prediction array (`conditions`) for repository size while preserving all summary, append, ZCA, and Holm-contrast fields verbatim.
