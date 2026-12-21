#!/usr/bin/env python3
"""Revision Experiment A2: Capacity Crowding vs. Objective Conflict Width Test (256d / 512d / 1024d).

Directly tests whether the negative transfer observed when adding aqueous QM-3D targets
(ChEMBL3D AIMNet2 CPCM-water) to 4-teacher distillation is caused by:
  (H1) Capacity crowding inside the bottleneck (degradation should shrink monotonically as width expands 256 -> 512 -> 1024), OR
  (H2) Objective/representation conflict (degradation persists even at 1024d = 4x capacity).

Controlled 3x2 factorial (identical 100k zero-leak joint corpus: 50k PubChem 4T + 50k ChEMBL3D,
25 epochs, seed=1701, `jk_dmpnn + pna_log + leakyrelu`):
  - W256_Ctrl / W256_QM12   (d_h=256,  MRL=(64,128,256))
  - W512_Ctrl / W512_QM12   (d_h=512,  MRL=(64,128,256,512))
  - W1024_Ctrl / W1024_QM12 (d_h=1024, MRL=(64,128,256,512,1024))

Evaluates EVERY model at BOTH native full width (`[:d_h]`) AND matched compact prefixes (`[:256]`, `[:64]`)
so TabPFN's own dimensionality sensitivity cannot confound the capacity-crowding test!
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import RDLogger
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from baby_chemeleon.arch import build_mp_and_agg
from baby_chemeleon.benchmarks import load_benchmark_suite
from baby_chemeleon.distill import DistillConfig, MultiTeacherDistillStudent, _compute_distill_loss
from baby_chemeleon.tabular_eval import resolve_default_weights

from scripts.exp_chembl3d_joint_240k import _standardize_fit_on_valid
from scripts.exp_chembl3d_qm_water_audit import QM12_NAMES, _ik14
from scripts.exp_step4_3d_shape_intervention import (
    _DistillDS,
    _collate,
    _encode_student,
    _eval_tabpfn,
    _load_bradley_smiles,
    _mol_symmetry,
    _rankme,
    _ridge_r2_cv,
)
from scripts.exp_step4_iso_param_banks import _load_ckpt_student, _paired_bootstrap_exp_rae

RDLogger.DisableLog("rdApp.*")  # type: ignore


def _train_arm(
    arm_name: str,
    d_h: int,
    mrl_dims: tuple[int, ...],
    smis_tr: list[str],
    y_teachers: list[np.ndarray],
    aux_qm12: np.ndarray | None,
    w_qm: float,
    epochs: int,
    device: torch.device,
    ckpt_path: Path,
) -> tuple[MultiTeacherDistillStudent, float]:
    t_dims = [y.shape[1] for y in y_teachers]
    if ckpt_path.exists():
        print(f"  [cached ckpt] {ckpt_path}", flush=True)
        return _load_ckpt_student(ckpt_path, d_h, t_dims, mrl_dims, device), 0.0

    torch.manual_seed(1701)
    np.random.seed(1701)
    ds = _DistillDS(smis_tr, y_teachers, aux_qm12)
    bs = 512 if d_h <= 512 else 256
    dl = DataLoader(
        ds, batch_size=bs, shuffle=True, collate_fn=_collate, num_workers=6, pin_memory=True, persistent_workers=True
    )
    mp, agg, _ = build_mp_and_agg(d_h=d_h, depth=6, mp_type="jk_dmpnn", agg_type="pna_log", activation="leakyrelu")
    student = MultiTeacherDistillStudent(mp, agg, t_dims, mrl_dims).to(device)
    aux_heads = None
    params_opt = list(student.parameters())
    if aux_qm12 is not None and w_qm > 0.0:
        aux_heads = nn.ModuleList([nn.Linear(m, aux_qm12.shape[1]) for m in mrl_dims]).to(device)
        params_opt += list(aux_heads.parameters())

    cfg = DistillConfig(d_h=d_h, depth=6, mrl_dims=mrl_dims, w_mse=1.0, w_cos=0.5, w_var=0.0, w_cov=0.005, w_rel=0.1)
    lr = 1.2e-3 if d_h <= 512 else 8.0e-4
    opt = torch.optim.AdamW(params_opt, lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(dl)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int, ws: int = warmup_steps, ts: int = total_steps) -> float:
        if step < ws:
            return float(step + 1) / float(ws)
        prog = (step - ws) / max(1, ts - ws)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    t0 = time.perf_counter()
    for ep_i in range(epochs):
        student.train()
        if aux_heads is not None:
            aux_heads.train()
        ep_loss = 0.0
        ep_qm = 0.0
        n_b = 0
        for bmg, ys, ay in dl:
            bmg.to(device)
            ys = [t.to(device, non_blocking=True) for t in ys]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z_full, preds = student(bmg)
                loss, _ = _compute_distill_loss(z_full, preds, ys, cfg, mrl_dims=mrl_dims)
                qm_l_val = 0.0
                if aux_heads is not None and ay is not None:
                    ay_d = ay.to(device, non_blocking=True).float()
                    valid_rows = torch.isfinite(ay_d).all(dim=1)
                    if int(valid_rows.sum()) >= 4:
                        ay_v = ay_d[valid_rows]
                        qm_l = torch.zeros((), device=device)
                        for m_dim, head in zip(mrl_dims, aux_heads, strict=True):
                            pred_v = head(z_full[valid_rows, :m_dim]).float()
                            sl1 = F.smooth_l1_loss(pred_v, ay_v)
                            cos = (1.0 - F.cosine_similarity(pred_v, ay_v, dim=-1)).mean()
                            qm_l = qm_l + (sl1 + 0.25 * cos)
                        qm_l = qm_l / float(len(mrl_dims))
                        loss = loss + w_qm * qm_l
                        qm_l_val = float(qm_l.detach().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_opt, 5.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach().item())
            ep_qm += qm_l_val
            n_b += 1
        if (ep_i + 1) in (1, 10, epochs):
            print(
                f"  [{arm_name}] ep {ep_i+1:2d}/{epochs} | loss={ep_loss/max(1,n_b):.4f} | qm={ep_qm/max(1,n_b):.4f} | {(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mp_state": student.mp.state_dict(), "agg_state": student.agg.state_dict()}, ckpt_path)
    return student, train_s


def main() -> None:
    t0_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_default_weights()

    out_dir = Path("runs/exp_rev_a2_capacity_crowding")
    ckpt_dir = out_dir / "ckpts"
    pred_dir = out_dir / "preds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    # 1. Assemble exact zero-leak 100k dataset: 50k PubChem 4T + 50k ChEMBL3D
    smis_200k = [s.strip() for s in Path("data/distill_200k/smiles.txt").read_text().splitlines() if s.strip()]
    rng_d = np.random.default_rng(1701)
    perm = np.arange(len(smis_200k), dtype=np.int64)
    rng_d.shuffle(perm)
    n_val = int(round(len(smis_200k) * 0.05))
    val_idx = np.sort(perm[:n_val])
    tr_idx_50k = np.sort(perm[n_val : n_val + 50000])

    val_ik14 = {ik for i in val_idx[:4000] if (ik := _ik14(smis_200k[int(i)])) is not None}
    c3d_tr_z = np.load("runs/exp_chembl3d_qm_water_audit/chembl3d_train50k_qm12.npz", allow_pickle=True)
    c3d_smis_raw = c3d_tr_z["smiles"].tolist()
    c3d_qm12_raw = c3d_tr_z["feat"].astype(np.float32)
    keep_c3d = [i for i, s in enumerate(c3d_smis_raw) if _ik14(s) not in val_ik14]
    c3d_smis = [c3d_smis_raw[i] for i in keep_c3d]
    c3d_qm12 = c3d_qm12_raw[keep_c3d]

    chem_c3d = np.load("runs/exp_chembl3d_joint_240k/chemeleon2048_chembl3d50k.npy").astype(np.float32)
    assert len(chem_c3d) == len(c3d_smis)

    n_d, n_c = len(tr_idx_50k), len(c3d_smis)
    n_tot = n_d + n_c
    smis_joint = [smis_200k[int(i)] for i in tr_idx_50k] + c3d_smis
    is_d = np.zeros(n_tot, dtype=bool)
    is_d[:n_d] = True

    chem_d = np.asarray(np.load("data/distill_200k/teacher_chemeleon2048.npy", mmap_mode="r")[tr_idx_50k], dtype=np.float32)
    y_chem = _standardize_fit_on_valid(np.vstack([chem_d, chem_c3d]), np.ones(n_tot, dtype=bool))
    del chem_d, chem_c3d

    y_teachers: list[np.ndarray] = [y_chem]
    for tname, tf in [
        ("minimol", "data/distill_200k/teacher_minimol512.npy"),
        ("monroe", "data/distill_200k/teacher_monroe720.npy"),
        ("mordred", "data/distill_200k/teacher_mordred1592.npy"),
    ]:
        arr_d = np.asarray(np.load(tf, mmap_mode="r")[tr_idx_50k], dtype=np.float32)
        if tname == "mordred":
            arr_d = np.clip(np.nan_to_num(arr_d, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
        full = np.full((n_tot, arr_d.shape[1]), np.nan, dtype=np.float32)
        full[:n_d] = arr_d
        y_teachers.append(_standardize_fit_on_valid(full, is_d))
        del arr_d, full

    qm_full = np.full((n_tot, 12), np.nan, dtype=np.float32)
    qm_full[n_d:] = c3d_qm12
    y_qm12 = _standardize_fit_on_valid(qm_full, ~is_d)
    del qm_full
    gc.collect()
    print(f"Assembled 100k zero-leak joint corpus: N={n_tot:,} (50k 4T + {n_c:,} ChEMBL3D)", flush=True)

    # 2. Load evaluation sets
    c3d_te_z = np.load("runs/exp_chembl3d_qm_water_audit/chembl3d_test3k_qm12.npz", allow_pickle=True)
    qm_te_smis = c3d_te_z["smiles"].tolist()
    Y_qm_te = c3d_te_z["feat"].astype(np.float64)

    pm6_val_idx = val_idx[:4000]
    pm6_arr = np.asarray(np.load("data/distill_200k/teacher_monroe_pm6_64.npy", mmap_mode="r")[pm6_val_idx], dtype=np.float32)
    ok_pm6 = np.isfinite(pm6_arr).all(axis=1)
    pm6_smis = [smis_200k[int(i)] for i in pm6_val_idx[ok_pm6]]
    Y_pm6 = pm6_arr[ok_pm6].astype(np.float64)
    Y_pm6 = Y_pm6[:, Y_pm6.std(axis=0) > 1e-6]

    sym_smis = _load_bradley_smiles()
    y_sym = np.array([_mol_symmetry(s) for s in sym_smis], dtype=np.float64)

    bench_dir = Path("data/benchmarks")
    suites_data = []
    for load_k, sname, mkey in [
        ("openadmet-expansionrx", "openadmet-expansionrx", "rae"),
        ("openadmet-pxr", "openadmet-pxr", "mae"),
        ("openadmet-cyp", "openadmet-cyp-inh", "mae"),
        ("openadmet-cyp", "openadmet-cyp-tdi", "pr_auc"),
    ]:
        eps = [e for e in load_benchmark_suite(load_k, bench_dir) if e.suite == sname]
        uniq, sn = [], set()
        for ep in eps:
            for s in ep.smiles_train + ep.smiles_test:
                if s not in sn:
                    sn.add(s)
                    uniq.append(s)
        suites_data.append((sname, mkey, eps, uniq, {s: i for i, s in enumerate(uniq)}))

    exp_smis_all = suites_data[0][3]
    sub_idx_3d = np.sort(np.random.default_rng(42).choice(len(exp_smis_all), size=1500, replace=False))
    sub_smis_3d = [exp_smis_all[int(i)] for i in sub_idx_3d]
    exp_z = np.load("runs/exp_step4_physics_audit/exprx_8conf_16d_1500.npz")
    ok_sh_exp = exp_z["ok"].astype(bool)
    smi_to_pbf = {s: float(exp_z["feat"][i, 4]) for i, (s, o) in enumerate(zip(sub_smis_3d, ok_sh_exp, strict=True)) if o}

    arms = [
        ("W256_Ctrl", 256, (64, 128, 256), 0.0),
        ("W256_QM12", 256, (64, 128, 256), 0.50),
        ("W512_Ctrl", 512, (64, 128, 256, 512), 0.0),
        ("W512_QM12", 512, (64, 128, 256, 512), 0.50),
        ("W1024_Ctrl", 1024, (64, 128, 256, 512, 1024), 0.0),
        ("W1024_QM12", 1024, (64, 128, 256, 512, 1024), 0.50),
    ]

    epochs = 25
    arm_results: dict[str, Any] = {}
    arm_preds_full: dict[str, dict[str, np.ndarray]] = {}
    arm_preds_256: dict[str, dict[str, np.ndarray]] = {}

    for arm_name, d_h, mrl_dims, w_qm in arms:
        student, train_s = _train_arm(
            arm_name,
            d_h,
            mrl_dims,
            smis_joint,
            y_teachers,
            y_qm12 if w_qm > 0 else None,
            w_qm,
            epochs=epochs,
            device=device,
            ckpt_path=ckpt_dir / f"{arm_name}.pt",
        )
        n_params = sum(p.numel() for p in student.mp.parameters()) + sum(p.numel() for p in student.agg.parameters())

        # Probes (at native full width AND matched 256d)
        Z_qm = _encode_student(student, qm_te_smis, device)
        r2_qm_full = _ridge_r2_cv(Z_qm, Y_qm_te, n_splits=5)
        r2_qm_256 = _ridge_r2_cv(Z_qm[:, :256], Y_qm_te, n_splits=5)

        Z_pm6 = _encode_student(student, pm6_smis, device)
        r2_pm6_full = float(np.mean(_ridge_r2_cv(Z_pm6, Y_pm6, n_splits=5)))
        r2_pm6_256 = float(np.mean(_ridge_r2_cv(Z_pm6[:, :256], Y_pm6, n_splits=5)))

        Z_sym = _encode_student(student, sym_smis, device)
        r2_sym_full = float(_ridge_r2_cv(Z_sym, y_sym, n_splits=5)[0])
        r2_sym_256 = float(_ridge_r2_cv(Z_sym[:, :256], y_sym, n_splits=5)[0])

        rm_full = _rankme(Z_qm)
        rm_256 = _rankme(Z_qm[:, :256])

        # OpenADMET evaluations at native [:d_h], matched [:256], and matched [:64]
        Z_by_suite = {sn: _encode_student(student, uq, device) for sn, _, _, uq, _ in suites_data}
        del student
        gc.collect()
        torch.cuda.empty_cache()

        def _eval_slice(sl_dim: int, tag: str) -> tuple[dict[str, float], dict[str, np.ndarray]]:
            cpath = pred_dir / f"{arm_name}_{tag}.npz"
            if cpath.exists():
                pz = np.load(cpath)
                pmap = {k: pz[k] for k in pz.files}
            else:
                pmap = {}
                for sn, _, eps, _, s2i in suites_data:
                    Z = Z_by_suite[sn][:, :sl_dim]
                    for ep in eps:
                        tri = [s2i[s] for s in ep.smiles_train]
                        tei = [s2i[s] for s in ep.smiles_test]
                        pmap[f"{sn}__{ep.name}"] = _eval_tabpfn(
                            Z[tri], ep.y_train.astype(np.float32), Z[tei], ep.task_type, weights
                        )
                np.savez_compressed(cpath, **pmap)

            scores: dict[str, float] = {}
            for sn, mkey, eps, _, _ in suites_data:
                vals = []
                for ep in eps:
                    yp = pmap[f"{sn}__{ep.name}"]
                    if mkey == "rae":
                        mae = float(np.mean(np.abs(ep.y_test - yp)))
                        denom = float(np.mean(np.abs(ep.y_test - np.mean(ep.y_test))))
                        vals.append(mae / max(denom, 1e-12))
                    elif mkey == "mae":
                        vals.append(float(np.mean(np.abs(ep.y_test - yp))))
                    elif mkey == "pr_auc":
                        vals.append(float(average_precision_score(ep.y_test, yp)))
                scores[sn] = round(float(np.mean(vals)), 4)

            # High-PBF Caco-2 Papp & MPPB
            exp_eps = suites_data[0][2]
            for target_ep, short_k in [("exp_caco2_papp", "hi_pbf_caco2"), ("exp_mppb", "hi_pbf_mppb")]:
                ep = [e for e in exp_eps if e.name == target_ep][0]
                yp = pmap[f"openadmet-expansionrx__{ep.name}"]
                pbfs = np.array([smi_to_pbf.get(s, np.nan) for s in ep.smiles_test], dtype=np.float64)
                ok = np.isfinite(pbfs)
                med = float(np.median(pbfs[ok]))
                hi = ok & (pbfs >= med)
                scores[short_k] = round(float(np.mean(np.abs(ep.y_test[hi] - yp[hi]))), 4)
            return scores, pmap

        sc_full, pm_full = _eval_slice(d_h, "full")
        sc_256, pm_256 = (sc_full, pm_full) if d_h == 256 else _eval_slice(256, "d256")
        sc_64, _ = _eval_slice(64, "d64")

        arm_preds_full[arm_name] = pm_full
        arm_preds_256[arm_name] = pm_256

        qm_dict = {n: round(float(v), 4) for n, v in zip(QM12_NAMES, r2_qm_full, strict=True)}
        qm_mean8_full = round(float(np.mean(r2_qm_full[:8])), 4)
        qm_mean8_256 = round(float(np.mean(r2_qm_256[:8])), 4)

        arm_results[arm_name] = {
            "d_h": d_h,
            "w_qm": w_qm,
            "n_params": int(n_params),
            "train_s": round(train_s, 1),
            "rankme_full": round(rm_full, 2),
            "rankme_256": round(rm_256, 2),
            "qm_mean8_full": qm_mean8_full,
            "qm_mean8_256": qm_mean8_256,
            "qm_pbf_full": qm_dict["PBF"],
            "qm_imhb_full": qm_dict["IMHB_count"],
            "pm6_full": round(r2_pm6_full, 4),
            "pm6_256": round(r2_pm6_256, 4),
            "sym_full": round(r2_sym_full, 4),
            "sym_256": round(r2_sym_256, 4),
            "admet_full": sc_full,
            "admet_256": sc_256,
            "admet_64": sc_64,
        }
        print(
            f"[A2] {arm_name:10s} ({n_params/1e6:4.2f}M) | QM8={qm_mean8_full:.4f} (PBF={qm_dict['PBF']:.3f}, IMHB={qm_dict['IMHB_count']:.3f}) | "
            f"PM6={r2_pm6_full:.4f} | Sym={r2_sym_full:.4f} | ExpFull={sc_full['openadmet-expansionrx']:.4f} | "
            f"Exp256={sc_256['openadmet-expansionrx']:.4f} | Exp64={sc_64['openadmet-expansionrx']:.4f} | PXR={sc_full['openadmet-pxr']:.4f}",
            flush=True,
        )

    # Paired bootstrap QM12 - Ctrl at each width (both full and matched 256d!)
    exp_eps = suites_data[0][2]
    deltas: dict[str, Any] = {}
    print("\n=== A2 Capacity Crowding vs. Objective Conflict Paired Deltas (QM12 - Ctrl) ===", flush=True)
    for w in (256, 512, 1024):
        c_k, q_k = f"W{w}_Ctrl", f"W{w}_QM12"
        bf = _paired_bootstrap_exp_rae(arm_preds_full[q_k], arm_preds_full[c_k], exp_eps, n_boot=2000)
        b2 = _paired_bootstrap_exp_rae(arm_preds_256[q_k], arm_preds_256[c_k], exp_eps, n_boot=2000)
        d_full, p_full = bf["diff_a_minus_b"], bf["p_two_sided"]
        d_256, p_256 = b2["diff_a_minus_b"], b2["p_two_sided"]
        deltas[f"W{w}"] = {
            "delta_qm_mean8": round(arm_results[q_k]["qm_mean8_full"] - arm_results[c_k]["qm_mean8_full"], 4),
            "delta_pm6_full": round(arm_results[q_k]["pm6_full"] - arm_results[c_k]["pm6_full"], 4),
            "delta_sym_full": round(arm_results[q_k]["sym_full"] - arm_results[c_k]["sym_full"], 4),
            "delta_exp_full": d_full,
            "ci95_exp_full": [bf["ci95_lo"], bf["ci95_hi"]],
            "p_exp_full": p_full,
            "delta_exp_256": d_256,
            "ci95_exp_256": [b2["ci95_lo"], b2["ci95_hi"]],
            "p_exp_256": p_256,
            "delta_exp_64": round(
                arm_results[q_k]["admet_64"]["openadmet-expansionrx"] - arm_results[c_k]["admet_64"]["openadmet-expansionrx"], 4
            ),
            "delta_pxr_full": round(
                arm_results[q_k]["admet_full"]["openadmet-pxr"] - arm_results[c_k]["admet_full"]["openadmet-pxr"], 4
            ),
        }
        print(
            f"  W={w:4d} | dQM8={deltas[f'W{w}']['delta_qm_mean8']:+.4f} | dPM6={deltas[f'W{w}']['delta_pm6_full']:+.4f} | "
            f"dSym={deltas[f'W{w}']['delta_sym_full']:+.4f} | dExpFull={d_full:+.4f} (p={p_full:.4g}) | "
            f"dExp256={d_256:+.4f} (p={p_256:.4g}) | dExp64={deltas[f'W{w}']['delta_exp_64']:+.4f}",
            flush=True,
        )

    out = {"arms": arm_results, "deltas": deltas, "total_elapsed_s": round(time.perf_counter() - t0_all, 1)}
    (out_dir / "results.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_dir / 'results.json'} in {out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
