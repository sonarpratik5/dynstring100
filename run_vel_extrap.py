"""Option 1: Continuous Velocity Extrapolation (k=4, 6, 7, 8, 10) + Freeze-and-Confirm at Unseen Speeds.

Trains and evaluates 3 seeds [42, 43, 44] x 5 models on `train_T2_c1` (AB/CD, ONLY k in {1,2,3,5},
BOUNCE ONLY k in {1,2}; trained strictly with marginalized_copy_loss, ZERO velocity/boundary labels):
  1. Vel-Markov1       (3 params: zero-learning Markov-1 velocity baseline, #95)
  2. M1-Soft-Vel       (Static sliding-window Transformer + Continuous Velocity Head)
  3. M2b-Vel           (Huber-Yaad continuous fast-weight memory, alpha_min=0.0)
  4. M2b-ResGate-Vel   (Zero-EBM Freeze-and-Confirm, alpha_min=0.5, AB/CD calibrated)
  5. M4-EYaad-Vel      (Continuous-Velocity JEPA-EBM + Freeze-and-Confirm, AB/CD calibrated)

Evaluation Suites (ALL on unseen XY, mixed sparse w=1 + 50/50 balanced w=50, eval_n=96):
  - Suite V1: Full Speed Extrapolation Curve k in {1, 2, 3, 5, 4, 6, 7, 8, 10} (sparse vs balanced, exact & H=8 rollout)
  - Suite V2: Zero-Shot Compositional Unseen Speed + BOUNCE (k in {6, 7, 8} on XY)
  - Suite V3: Mid-Stream Shift INTO Unseen Speed (HOP(2)->HOP(7) & HOP(3)->HOP(8) at t=12)
  - Suite V4: Immediate-Lag Glitches AT Unseen Speed k=7:
      * g6-OOD Teleport Glitch (stratified by |Delta| <= 20 vs |Delta| > 20 + v_obs/c_peak logging)
      * MD-Glitch-OOD (k=7 -> 1-frame k=8/k=6 perturbation -> k=7)
      * MD-Shift-OOD (identical 0..6 prefix -> persistent k=8)
  - Suite V5: Long Multi-Shift Unseen-Speed Stream (T=128 across {2, 7, 3, 8, 6}) + C1 Quirk Leakage + Trigger X-Ray

Outputs:
  - results/vel_extrap_results.json
  - results/fig7_vel_extrap.png
  - results/checkpoints_vel/<model>_s<seed>.pt
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data import (
    DEFAULT_K,
    DEFAULT_L,
    OOD_XY,
    T2,
    TRAIN_RULES,
    _frames_and_masks_from_positions,
    _generate_standard_episode,
    _pick_distant_pos,
    _resolve_width,
    render_frame,
    sample_batch,
    step_state,
    step_wrap,
)
from eval_step1a import (
    eval_long_stream_from_logits,
    evaluate_immediate_glitch,
)
from eval_suites import (
    _needs_grad_at_eval,
    build_suite_c_cache,
    evaluate_b4_split,
    evaluate_c1_quirk,
    evaluate_standard_split,
    predict_probs_and_tokens,
)
from models_static import count_parameters, marginalized_copy_loss
from models_velocity import (
    M2bResGateVel,
    M4EYaadVel,
    build_velocity_model,
)
from run_v2_showdown import (
    _clear,
    _sync,
    get_device,
    seed_everything,
)


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_VEL_DIR = RESULTS_DIR / "checkpoints_vel"
METRICS_JSON = RESULTS_DIR / "metrics.json"
OUT_JSON = RESULTS_DIR / "vel_extrap_results.json"
OUT_FIG = RESULTS_DIR / "fig7_vel_extrap.png"

VEL_MODELS = [
    "Vel-Markov1",
    "M1-Soft-Vel",
    "M2b-Vel",
    "M2b-ResGate-Vel",
    "M4-EYaad-Vel",
]


# ---------------------------------------------------------------------------
# Pre-Flight Training Data Integrity Audit (ZERO k in {4, 6, 7, 8, 10} or XY!)
# ---------------------------------------------------------------------------


def audit_training_data_no_extrap_leak(n_check: int = 1024, seed: int = 999) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    b = sample_batch(n_check, split="train_T2_c1", width_mode="mixed", rng=rng, device="cpu")
    meta = b["meta"]
    seen_strides = sorted({int(m["stride"]) for m in meta})
    bounce_strides = sorted({int(m["stride"]) for m in meta if m["boundary"] == "BOUNCE"})
    seen_alphas = sorted({tuple(m["alphabet"]) for m in meta})
    forbidden_k = {4, 6, 7, 8, 10}
    assert set(seen_strides).isdisjoint(forbidden_k), f"Forbidden strides in train: {seen_strides}"
    assert set(bounce_strides) <= {1, 2}, f"Unexpected BOUNCE strides in train: {bounce_strides}"
    assert tuple(OOD_XY[0]) not in seen_alphas, f"XY leaked into train alphabets: {seen_alphas}"
    return {
        "n_checked": n_check,
        "train_strides": seen_strides,
        "train_bounce_strides": bounce_strides,
        "train_alphabets": [list(a) for a in seen_alphas],
        "forbidden_strides_present": [],
        "xy_present": False,
    }


# ---------------------------------------------------------------------------
# Suite V1–V5 Generators (ALL on Unseen XY, Mixed Sparse + 50/50 Balanced)
# ---------------------------------------------------------------------------


def _sample_rule_batches(
    rules: Sequence[Tuple[str, int]],
    n_episodes: int,
    batch_size: int,
    width_mode: str,
    seed: int,
    device: torch.device,
    force_context_boundary: bool = False,
    length: int = DEFAULT_L,
    K: int = DEFAULT_K,
    T: int = 16,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    batches: List[Dict[str, Any]] = []
    rem = n_episodes
    while rem > 0:
        bs = min(batch_size, rem)
        fl, ml, mtl = [], [], []
        for _ in range(bs):
            f, m, mt = _generate_standard_episode(
                alphabets=OOD_XY,
                rules=rules,
                length=length,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
                enable_c1=False,
                force_context_boundary=force_context_boundary,
            )
            fl.append(f)
            ml.append(m)
            mtl.append(mt)
        batches.append({
            "frames": torch.from_numpy(np.stack(fl, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(ml, axis=0)).bool().to(device),
            "context_len": K,
            "meta": mtl,
        })
        rem -= bs
    return batches


def sample_v3_shift_into_unseen(
    stride_pre: int,
    stride_post: int,
    n_episodes: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    shift_t: int = 12,
    T: int = 24,
    length: int = DEFAULT_L,
) -> List[Dict[str, Any]]:
    """Mid-stream WRAP shift from seen `stride_pre` into unseen `stride_post` at `shift_t=12`."""
    rng = np.random.default_rng(seed)
    batches: List[Dict[str, Any]] = []
    rem = n_episodes
    while rem > 0:
        bs = min(batch_size, rem)
        fl, ml, mtl = [], [], []
        for _ in range(bs):
            alphabet = OOD_XY[0]
            width = _resolve_width("mixed", length, rng)
            d = 1 if rng.random() < 0.5 else -1
            pos0 = int(rng.integers(0, length))
            positions = [pos0]
            p = pos0
            for t in range(T - 1):
                k_cur = stride_pre if t < shift_t else stride_post
                p, _ = step_wrap(p, d, k_cur, length)
                positions.append(p)
            f, m = _frames_and_masks_from_positions(positions, width, length, alphabet)
            fl.append(f)
            ml.append(m)
            mtl.append({
                "alphabet": alphabet,
                "boundary": "WRAP",
                "stride_pre": stride_pre,
                "stride_post": stride_post,
                "width": width,
                "length": length,
                "dir0": d,
                "shift_t": shift_t,
                "obs_t": shift_t,
                "positions": positions,
            })
        batches.append({
            "frames": torch.from_numpy(np.stack(fl, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(ml, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": mtl,
        })
        rem -= bs
    return batches


def sample_v4_ood_k7_suites(
    n_episodes: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    length: int = DEFAULT_L,
    T: int = 16,
    pert_t: int = 5,
    glitch_t: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """Suite V4: Glitches & Matched-Displacement AT unseen speed k=7 on XY!

    - `g6_ood_k7`: WRAP + HOP(7) with 1-frame teleport glitch at frame 6 (min_dist=15).
      Records circular jump magnitudes `jump_5to6` and `jump_6to7` for |Delta|<=20 vs >20 stratification!
    - `md_glitch_ood_k7`: WRAP + HOP(7) on 0..5, frame 6 displaced +d (5->6 is k=8, 6->7 is k=6),
      resumes k=7 on 7..15.
    - `md_shift_ood_k7_to_8`: Identical 0..6 prefix (k=7 then 5->6 is k=8), persistently k=8 for t>=5.
    """
    rng = np.random.default_rng(seed)
    out: Dict[str, List[Dict[str, Any]]] = {
        "g6_ood_k7": [],
        "md_glitch_ood_k7": [],
        "md_shift_ood_k7_to_8": [],
    }
    rem = n_episodes
    while rem > 0:
        bs = min(batch_size, rem)
        f_g6, fc_g6, m_g6, mt_g6 = [], [], [], []
        f_mg, fc_mg, m_mg, mt_mg = [], [], [], []
        f_ms, m_ms, mt_ms = [], [], []

        for _ in range(bs):
            alphabet = OOD_XY[0]
            width = _resolve_width("mixed", length, rng)
            d = 1 if rng.random() < 0.5 else -1
            pos0 = int(rng.integers(0, length))

            # Clean HOP(7) trajectory
            pos_clean = [pos0]
            p = pos0
            for _ in range(T - 1):
                p, _ = step_wrap(p, d, 7, length)
                pos_clean.append(p)
            fr_clean, mk_clean = _frames_and_masks_from_positions(pos_clean, width, length, alphabet)

            # 1. g6_ood_k7: teleport frame 6 (min_dist=15)
            p_tele = _pick_distant_pos([pos_clean[5], pos_clean[6], pos_clean[7]], length, rng, min_dist=15)
            pos_g6 = list(pos_clean)
            pos_g6[glitch_t] = p_tele
            fr_g6, mk_g6 = _frames_and_masks_from_positions(pos_g6, width, length, alphabet)
            raw_56 = (pos_g6[6] - pos_g6[5]) % length
            dist_56 = min(raw_56, length - raw_56)
            raw_67 = (pos_g6[7] - pos_g6[6]) % length
            dist_67 = min(raw_67, length - raw_67)

            # 2. md_glitch_ood_k7: frame 6 displaced +d -> 5->6 is k=8, 6->7 is k=6
            p6_k8, _ = step_wrap(pos_clean[pert_t], d, 8, length)
            pos_mg = list(pos_clean)
            pos_mg[pert_t + 1] = p6_k8
            fr_mg, mk_mg = _frames_and_masks_from_positions(pos_mg, width, length, alphabet)

            # 3. md_shift_ood_k7_to_8: identical 0..6 prefix, persistently k=8 for t>=5
            pos_ms = list(pos_clean[: pert_t + 1]) + [p6_k8]
            p = p6_k8
            for _ in range(T - (pert_t + 2)):
                p, _ = step_wrap(p, d, 8, length)
                pos_ms.append(p)
            fr_ms, mk_ms = _frames_and_masks_from_positions(pos_ms, width, length, alphabet)
            assert np.array_equal(fr_mg[: pert_t + 2], fr_ms[: pert_t + 2])

            f_g6.append(fr_g6)
            fc_g6.append(fr_clean)
            m_g6.append(mk_g6)
            mt_g6.append({
                "alphabet": alphabet, "boundary": "WRAP", "stride": 7, "width": width, "length": length,
                "dir0": d, "glitch_t": glitch_t, "positions": pos_g6,
                "dist_5to6": int(dist_56), "dist_6to7": int(dist_67),
                "within_R20": bool(dist_56 <= 20 and dist_67 <= 20),
            })

            f_mg.append(fr_mg)
            fc_mg.append(fr_clean)
            m_mg.append(mk_mg)
            mt_mg.append({
                "alphabet": alphabet, "boundary": "WRAP", "stride": 7, "width": width, "length": length,
                "dir0": d, "pert_t": pert_t, "positions": pos_mg,
            })

            f_ms.append(fr_ms)
            m_ms.append(mk_ms)
            mt_ms.append({
                "alphabet": alphabet, "boundary": "WRAP", "stride_pre": 7, "stride_post": 8,
                "width": width, "length": length, "dir0": d, "obs_t": pert_t, "positions": pos_ms,
            })

        out["g6_ood_k7"].append({
            "frames": torch.from_numpy(np.stack(f_g6, axis=0)).long().to(device),
            "frames_clean": torch.from_numpy(np.stack(fc_g6, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(m_g6, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": mt_g6,
        })
        out["md_glitch_ood_k7"].append({
            "frames": torch.from_numpy(np.stack(f_mg, axis=0)).long().to(device),
            "frames_clean": torch.from_numpy(np.stack(fc_mg, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(m_mg, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": mt_mg,
        })
        out["md_shift_ood_k7_to_8"].append({
            "frames": torch.from_numpy(np.stack(f_ms, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(m_ms, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": mt_ms,
        })
        rem -= bs
    return out


def sample_v5_long_unseen_stream(
    T: int = 128,
    n_episodes: int = 96,
    batch_size: int = 16,
    seed: int = 75128,
    device: torch.device = torch.device("cpu"),
    length: int = DEFAULT_L,
) -> List[Dict[str, Any]]:
    """Suite V5: T=128 multi-shift WRAP stream on XY shifting across {2, 7, 3, 8, 6} every 25-30 steps."""
    rng = np.random.default_rng(seed)
    speed_cycle = [2, 7, 3, 8, 6]
    batches: List[Dict[str, Any]] = []
    rem = n_episodes
    while rem > 0:
        bs = min(batch_size, rem)
        fl, ml, mtl = [], [], []
        for _ in range(bs):
            alphabet = OOD_XY[0]
            width = _resolve_width("mixed", length, rng)
            d = 1 if rng.random() < 0.5 else -1
            pos0 = int(rng.integers(0, length))

            shift_points: List[int] = []
            cur_t = int(rng.integers(24, 30))
            while cur_t < T - 8:
                shift_points.append(cur_t)
                cur_t += int(rng.integers(25, 31))

            start_idx = int(rng.integers(0, len(speed_cycle)))
            strides_seq = [speed_cycle[(start_idx + i) % len(speed_cycle)] for i in range(len(shift_points) + 1)]

            positions = [pos0]
            p = pos0
            seg_idx = 0
            shift_obs_ts: List[int] = []
            for t in range(T - 1):
                if seg_idx < len(shift_points) and t == shift_points[seg_idx]:
                    seg_idx += 1
                    shift_obs_ts.append(t)
                p, _ = step_wrap(p, d, strides_seq[seg_idx], length)
                positions.append(p)
            f, m = _frames_and_masks_from_positions(positions, width, length, alphabet)
            fl.append(f)
            ml.append(m)
            mtl.append({
                "alphabet": alphabet,
                "boundary": "WRAP",
                "width": width,
                "length": length,
                "shift_obs_ts": shift_obs_ts,
                "strides_seq": strides_seq,
                "positions": positions,
            })
        batches.append({
            "frames": torch.from_numpy(np.stack(fl, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(ml, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": mtl,
        })
        rem -= bs
    return batches


# ---------------------------------------------------------------------------
# Suite V4 / V5 Evaluators & Trigger + v_obs/c_peak X-Ray
# ---------------------------------------------------------------------------


def evaluate_v4_suites(
    model: nn.Module,
    v4_suites: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    model.eval()
    ctx = torch.enable_grad if _needs_grad_at_eval(model) else torch.no_grad

    # 1. g6_ood_k7 + |Delta| <= 20 vs > 20 stratification + v_obs / c_peak logging (#95 point 4)
    g6_t8, g6_t9, g6_t10, g6_ro = [], [], [], []
    g6_in_r20, g6_out_r20 = [], []
    vobs_5, vobs_6, cpk_5, cpk_6 = [], [], [], []

    for batch in v4_suites["g6_ood_k7"]:
        frames = batch["frames"]
        fc = batch["frames_clean"]
        K = int(batch["context_len"])
        H = frames.shape[1] - K
        meta = batch["meta"]
        with ctx():
            out = model(frames, context_len=K, return_aux=True)
            logits = out["logits"].detach()
        diag = out.get("diagnostics", {})
        if "v_obs" in diag and torch.is_tensor(diag["v_obs"]):
            vo = diag["v_obs"].detach().cpu().numpy()  # [B, T] or [B, T-1]
            idx5 = 5 if vo.shape[1] == frames.shape[1] - 1 else 6
            idx6 = min(idx5 + 1, vo.shape[1] - 1)
            vobs_5.extend(np.abs(vo[:, idx5]).tolist())
            vobs_6.extend(np.abs(vo[:, idx6]).tolist())
        if "c_peak" in diag and torch.is_tensor(diag["c_peak"]):
            cp = diag["c_peak"].detach().cpu().numpy()
            idx5 = 5 if cp.shape[1] == frames.shape[1] - 1 else 6
            idx6 = min(idx5 + 1, cp.shape[1] - 1)
            cpk_5.extend(cp[:, idx5].tolist())
            cpk_6.extend(cp[:, idx6].tolist())

        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            ex = (preds == fc[:, 1:]).all(dim=-1).float().cpu().numpy()
            g6_t8.extend(ex[:, 7].tolist())
            g6_t9.extend(ex[:, 8].tolist())
            g6_t10.extend(ex[:, 9].tolist())
            for b, m in enumerate(meta):
                if m["within_R20"]:
                    g6_in_r20.append(float(ex[b, 7]))
                else:
                    g6_out_r20.append(float(ex[b, 7]))
        with ctx():
            ro = model.rollout(frames[:, :K], steps=H).detach()
        with torch.no_grad():
            g6_ro.extend((ro == fc[:, K:]).all(dim=-1).float().mean(dim=-1).cpu().tolist())

    # 2. md_glitch_ood_k7 (t8 lag-0, t9, rollout)
    mg = evaluate_immediate_glitch(model, v4_suites["md_glitch_ood_k7"], glitch_t=6, do_rollout=True)

    # 3. md_shift_ood_k7_to_8 (t7 lag-1, t8 lag-2, t9 lag-3, post_t8_15, rec)
    ms_t7, ms_t8, ms_t9, ms_post, ms_rec = [], [], [], [], []
    for batch in v4_suites["md_shift_ood_k7_to_8"]:
        frames = batch["frames"]
        K = int(batch["context_len"])
        with ctx():
            logits = model(frames, context_len=K, return_aux=False)["logits"].detach()
        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            ex = (preds == frames[:, 1:]).all(dim=-1).float().cpu().numpy()
            ms_t7.extend(ex[:, 6].tolist())
            ms_t8.extend(ex[:, 7].tolist())
            ms_t9.extend(ex[:, 8].tolist())
            ms_post.extend(ex[:, 7:].mean(axis=-1).tolist())
            bsz, t_tr = ex.shape
            for b in range(bsz):
                ot = 5
                max_avail = (t_tr - 1) - ot
                rec = None
                for d in range(1, max_avail + 1):
                    t = ot + d
                    if ex[b, t] > 0.5 and (d == max_avail or ex[b, t + 1] > 0.5):
                        rec = float(d)
                        break
                ms_rec.append(rec if rec is not None else float(max_avail + 1))

    return {
        "g6_ood_k7": {
            "acc_t8_lag0": float(np.mean(g6_t8)),
            "acc_t9_lag1": float(np.mean(g6_t9)),
            "acc_t10_lag2": float(np.mean(g6_t10)),
            "rollout_t8_15": float(np.mean(g6_ro)),
            "acc_t8_within_R20": float(np.mean(g6_in_r20)) if g6_in_r20 else float("nan"),
            "n_within_R20": int(len(g6_in_r20)),
            "acc_t8_beyond_R20": float(np.mean(g6_out_r20)) if g6_out_r20 else float("nan"),
            "n_beyond_R20": int(len(g6_out_r20)),
            "abs_v_obs_tr5_mean": float(np.mean(vobs_5)) if vobs_5 else float("nan"),
            "abs_v_obs_tr6_mean": float(np.mean(vobs_6)) if vobs_6 else float("nan"),
            "c_peak_tr5_mean": float(np.mean(cpk_5)) if cpk_5 else float("nan"),
            "c_peak_tr6_mean": float(np.mean(cpk_6)) if cpk_6 else float("nan"),
        },
        "md_glitch_ood_k7": {
            "acc_t8_lag0": mg["acc_t8"],
            "acc_t9_lag1": mg["acc_t9"],
            "rollout_t8_15": mg["rollout_t8_15"],
        },
        "md_shift_ood_k7_to_8": {
            "acc_t7_lag1": float(np.mean(ms_t7)),
            "acc_t8_lag2": float(np.mean(ms_t8)),
            "acc_t9_lag3": float(np.mean(ms_t9)),
            "post_shift_t8_15": float(np.mean(ms_post)),
            "recovery_steps": float(np.mean(ms_rec)),
        },
    }


def evaluate_v5_long(
    model: nn.Module,
    batches: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    ctx = torch.enable_grad if _needs_grad_at_eval(model) else torch.no_grad
    all_ov, all_q4, all_rec, all_ps = [], [], [], []
    for batch in batches:
        frames = batch["frames"]
        with ctx():
            logits = model(frames, context_len=DEFAULT_K, return_aux=False)["logits"].detach()
        r = eval_long_stream_from_logits(model, frames, logits, batch["meta"])
        all_ov.extend(r["overall"])
        all_q4.extend(r["q4"])
        all_rec.extend(r["rec_steps"])
        all_ps.extend(r["post_shift"])
    return {
        "overall_acc": float(np.mean(all_ov)),
        "final_quarter_acc": float(np.mean(all_q4)),
        "mean_shift_rec_steps": float(np.mean(all_rec)),
        "mean_shift_post_acc": float(np.mean(all_ps)),
    }


def collect_vel_trigger_xray(
    model: nn.Module,
    v4_suites: Dict[str, List[Dict[str, Any]]],
    v3_2to7: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Trigger firing X-ray for M2b-ResGate-Vel and M4-EYaad-Vel across OOD-speed events."""
    model.eval()
    ctx = torch.enable_grad if _needs_grad_at_eval(model) else torch.no_grad

    def _gather(batches: List[Dict[str, Any]], selector) -> Dict[str, float]:
        fl_v, e2_v, el1_v, w_v, cpk_v = [], [], [], [], []
        for batch in batches:
            with ctx():
                out = model(batch["frames"], context_len=int(batch["context_len"]), return_aux=True)
            d = out.get("diagnostics", {})
            fl = (d.get("flush_mask") if "flush_mask" in d else d.get("flush_2step")).detach().cpu().numpy()
            w = (d.get("w_cauchy") if "w_cauchy" in d else d.get("w_t")).detach().cpu().numpy()
            e2 = d["trig_e2step"].detach().cpu().numpy() if "trig_e2step" in d else fl
            el1 = d["trig_elaw1"].detach().cpu().numpy() if "trig_elaw1" in d else np.zeros_like(fl)
            cp = d["c_peak"].detach().cpu().numpy() if "c_peak" in d else np.ones_like(fl)
            bsz, t_tr = fl.shape
            cp_offset = 1 if cp.shape[1] == t_tr + 1 else 0
            for b in range(bsz):
                for tr in selector(batch["meta"][b], t_tr):
                    if 0 <= tr < t_tr:
                        fl_v.append(float(fl[b, tr]))
                        e2_v.append(float(e2[b, tr]))
                        el1_v.append(float(el1[b, tr]))
                        w_v.append(float(w[b, tr]))
                        cpk_v.append(float(cp[b, tr + cp_offset]))
        return {
            "frac_flush": float(np.mean(fl_v)) if fl_v else 0.0,
            "frac_e2step": float(np.mean(e2_v)) if e2_v else 0.0,
            "frac_elaw1": float(np.mean(el1_v)) if el1_v else 0.0,
            "mean_w_t": float(np.mean(w_v)) if w_v else 0.0,
            "mean_c_peak": float(np.mean(cpk_v)) if cpk_v else 0.0,
        }

    return {
        "clean_k7_steps": _gather(v4_suites["g6_ood_k7"], lambda m, t: [2, 3, 4, 8, 9, 10]),
        "g6_ood_tele_tr6": _gather(v4_suites["g6_ood_k7"], lambda m, t: [6]),
        "md_glitch_ood_tr6": _gather(v4_suites["md_glitch_ood_k7"], lambda m, t: [6]),
        "md_shift_ood_tr6": _gather(v4_suites["md_shift_ood_k7_to_8"], lambda m, t: [6]),
        "shift_2to7_step1_tr12": _gather(v3_2to7, lambda m, t: [int(m["obs_t"])]),
        "shift_2to7_step2_tr13": _gather(v3_2to7, lambda m, t: [int(m["obs_t"]) + 1]),
    }


# ---------------------------------------------------------------------------
# Training Loop (Strictly marginalized_copy_loss on train_T2_c1, ZERO labels!)
# ---------------------------------------------------------------------------


def train_velocity_run(
    model_name: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[nn.Module, float, Dict[str, Any]]:
    seed_everything(seed)
    model = build_velocity_model(model_name).to(device).train()
    n_params = count_parameters(model)

    # Vel-Markov1 has only 3 scalar head params (sigma, eps, bnd_bias); still train with exact same copy loss!
    use_steps = min(steps, 250) if model_name == "Vel-Markov1" else steps
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-2 if model_name != "Vel-Markov1" else 0.0,
    )
    warmup = max(20, min(60, use_steps // 10))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, use_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(seed)

    _sync(device)
    t0 = time.perf_counter()
    last_pred, last_aux = 0.0, 0.0

    for step in range(1, use_steps + 1):
        batch = sample_batch(batch_size, split="train_T2_c1", width_mode="mixed", rng=rng, device=device)
        frames = batch["frames"]
        K = int(batch["context_len"])
        # Leak-free contract: forward() receives ONLY `frames` and `context_len`, NEVER `meta`!
        optimizer.zero_grad(set_to_none=True)
        out = model(frames, context_len=K, return_aux=True)
        pred_loss = marginalized_copy_loss(out["logits"], frames, start_t=2)
        aux_loss = out.get("aux_loss", pred_loss.new_zeros(()))
        loss = pred_loss + aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        last_pred = float(pred_loss.detach().item())
        last_aux = float(aux_loss.detach().item())
        if step % 200 == 0 or step == use_steps:
            print(
                f"  [{model_name:15s} s={seed}] step {step:3d}/{use_steps} | loss={last_pred:.4f} aux={last_aux:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    _sync(device)
    train_sec = time.perf_counter() - t0
    model.eval()
    return model, float(train_sec), {"n_params": n_params, "steps": use_steps, "final_pred_loss": last_pred, "final_aux_loss": last_aux}


# ---------------------------------------------------------------------------
# 3-Seed Summary Aggregation
# ---------------------------------------------------------------------------


def aggregate_vel_results(per_seed: Dict[str, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    speed_ks = [1, 2, 3, 5, 4, 6, 7, 8, 10]
    summ: Dict[str, Any] = {}

    for mname in per_seed.keys():
        ms: Dict[str, Any] = {"v1_speeds": {}}
        for k in speed_ks:
            sk = f"k{k}"
            sp_ex = [per_seed[mname][str(s)]["v1_speeds"][sk]["sparse"]["exact_frame"] for s in seeds]
            ba_ex = [per_seed[mname][str(s)]["v1_speeds"][sk]["balanced"]["exact_frame"] for s in seeds]
            cb_ex = [0.5 * (a + b) for a, b in zip(sp_ex, ba_ex)]
            cb_ro = [
                0.5 * (
                    per_seed[mname][str(s)]["v1_speeds"][sk]["sparse"]["rollout_exact_frame"]
                    + per_seed[mname][str(s)]["v1_speeds"][sk]["balanced"]["rollout_exact_frame"]
                )
                for s in seeds
            ]
            ms["v1_speeds"][sk] = {
                "sparse_exact": {"mean": float(np.mean(sp_ex)), "std": float(np.std(sp_ex))},
                "balanced_exact": {"mean": float(np.mean(ba_ex)), "std": float(np.std(ba_ex))},
                "combined_exact": {"mean": float(np.mean(cb_ex)), "std": float(np.std(cb_ex)), "per_seed": cb_ex},
                "combined_rollout": {"mean": float(np.mean(cb_ro)), "std": float(np.std(cb_ro)), "per_seed": cb_ro},
            }

        scalar_extractors = {
            "v2_bounce_extrap_exact": lambda r: r["v2_bounce_extrap"]["combined"]["exact_frame"],
            "v2_bounce_extrap_rollout": lambda r: r["v2_bounce_extrap"]["combined"]["rollout_exact_frame"],
            "v2_bounce_extrap_sparse": lambda r: r["v2_bounce_extrap"]["sparse"]["exact_frame"],
            "v2_bounce_extrap_balanced": lambda r: r["v2_bounce_extrap"]["balanced"]["exact_frame"],
            "v3_2to7_post": lambda r: r["v3_shift_2_to_7"]["post_shift_acc"],
            "v3_2to7_lag1": lambda r: r["v3_shift_2_to_7"]["lag1_acc"],
            "v3_2to7_lag2": lambda r: r["v3_shift_2_to_7"]["lag2_acc"],
            "v3_2to7_rec": lambda r: r["v3_shift_2_to_7"]["recovery_steps"],
            "v3_3to8_post": lambda r: r["v3_shift_3_to_8"]["post_shift_acc"],
            "v3_3to8_lag2": lambda r: r["v3_shift_3_to_8"]["lag2_acc"],
            "v3_3to8_rec": lambda r: r["v3_shift_3_to_8"]["recovery_steps"],
            "v4_g6_ood_t8": lambda r: r["v4_ood_k7"]["g6_ood_k7"]["acc_t8_lag0"],
            "v4_g6_ood_rollout": lambda r: r["v4_ood_k7"]["g6_ood_k7"]["rollout_t8_15"],
            "v4_g6_ood_inR20": lambda r: r["v4_ood_k7"]["g6_ood_k7"]["acc_t8_within_R20"],
            "v4_g6_ood_outR20": lambda r: r["v4_ood_k7"]["g6_ood_k7"]["acc_t8_beyond_R20"],
            "v4_md_glitch_ood_t8": lambda r: r["v4_ood_k7"]["md_glitch_ood_k7"]["acc_t8_lag0"],
            "v4_md_glitch_ood_ro": lambda r: r["v4_ood_k7"]["md_glitch_ood_k7"]["rollout_t8_15"],
            "v4_md_shift_ood_t7": lambda r: r["v4_ood_k7"]["md_shift_ood_k7_to_8"]["acc_t7_lag1"],
            "v4_md_shift_ood_t8": lambda r: r["v4_ood_k7"]["md_shift_ood_k7_to_8"]["acc_t8_lag2"],
            "v4_md_shift_ood_t9": lambda r: r["v4_ood_k7"]["md_shift_ood_k7_to_8"]["acc_t9_lag3"],
            "v4_md_shift_ood_rec": lambda r: r["v4_ood_k7"]["md_shift_ood_k7_to_8"]["recovery_steps"],
            "v5_long128_overall": lambda r: r["v5_long128"]["overall_acc"],
            "v5_long128_q4": lambda r: r["v5_long128"]["final_quarter_acc"],
            "v5_long128_rec": lambda r: r["v5_long128"]["mean_shift_rec_steps"],
            "c1_dp77_ab": lambda r: r["c1_quirk"]["delta_p_77_given_42_ab"],
            "c1_dp77_xy": lambda r: r["c1_quirk"]["delta_p_77_given_42_xy"],
        }
        for k, fn in scalar_extractors.items():
            vals = [float(fn(per_seed[mname][str(s)])) for s in seeds]
            valid = [v for v in vals if np.isfinite(v)]
            ms[k] = {
                "mean": float(np.mean(valid)) if valid else float("nan"),
                "std": float(np.std(valid)) if valid else float("nan"),
                "per_seed": vals,
            }

        # Trigger X-ray aggregation if present
        if per_seed[mname][str(seeds[0])].get("trigger_xray"):
            tx_agg: Dict[str, Any] = {}
            for ev in per_seed[mname][str(seeds[0])]["trigger_xray"].keys():
                tx_agg[ev] = {}
                for fk in per_seed[mname][str(seeds[0])]["trigger_xray"][ev].keys():
                    vals = [float(per_seed[mname][str(s)]["trigger_xray"][ev][fk]) for s in seeds]
                    tx_agg[ev][fk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            ms["trigger_xray"] = tx_agg

        summ[mname] = ms
    return summ


# ---------------------------------------------------------------------------
# Publication Figure 7: Speed Extrapolation & OOD-Speed Freeze-and-Confirm
# ---------------------------------------------------------------------------


def plot_fig7_vel_extrap(results: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.3,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 160,
        "savefig.dpi": 200,
    })

    summ = results["summary"]
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.8))

    styles = {
        "Vel-Markov1": ("Vel-Markov1 (3p, Zero-Mem)", "#333333", ":", "x"),
        "M1-Soft-Vel": ("M1-Soft-Vel (Static SW)", "#4C72B0", "--", "s"),
        "M2b-Vel": ("M2b-Vel (Huber-Yaad)", "#DD8452", "-.", "^"),
        "M2b-ResGate-Vel": ("M2b-ResGate-Vel (Zero-EBM)", "#8172B3", "-", "D"),
        "M4-EYaad-Vel": ("M4-EYaad-Vel (JEPA EBM)", "#2B7A3E", "-", "*"),
    }

    # --- Panel A: Suite V1 Full Speed Extrapolation Curve (k=1..10, H=8 Rollout) ---
    ax = axes[0, 0]
    ks = [1, 2, 3, 4, 5, 6, 7, 8, 10]
    # Shade unseen extrapolation region k >= 6 and interp k=4
    ax.axvspan(5.5, 10.4, color="#FFE6E6", alpha=0.35, label="Unseen Extrap (k ≥ 6)")
    ax.axvline(4.0, color="#FFCC80", linestyle=":", linewidth=2.0, alpha=0.8)

    # Overlay prior discrete-head M1-Soft / M4-EYaad from metrics.json (k=4 and k=6!)
    if METRICS_JSON.exists():
        mj = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
        m1s_prev = mj.get("track2_dynamic", {}).get("M1-Soft", {}).get("eval", {})
        if m1s_prev:
            prev_xy = m1s_prev["suite_a"]["ood_xy_combined"]["exact_frame"] * 100.0
            prev_k4 = m1s_prev["suite_b"]["b1_interp_k4"]["exact_frame"] * 100.0
            prev_k6 = m1s_prev["suite_b"]["b1_extrap_k6"]["exact_frame"] * 100.0
            ax.plot([3, 4, 5, 6], [prev_xy, prev_k4, prev_xy, prev_k6], color="#C44E52", linestyle=":", marker="v", markersize=7, linewidth=2.0, label="Prior Discrete M1-Soft (0% @ k=6)")

    for mname, (lbl, col, ls, mk) in styles.items():
        if mname not in summ:
            continue
        ys = [summ[mname]["v1_speeds"][f"k{k}"]["combined_rollout"]["mean"] * 100.0 for k in ks]
        es = [summ[mname]["v1_speeds"][f"k{k}"]["combined_rollout"]["std"] * 100.0 for k in ks]
        msz = 9 if mk == "*" else 5.5
        ax.errorbar(ks, ys, yerr=es, capsize=2.5, label=lbl, color=col, linestyle=ls, marker=mk, markersize=msz, linewidth=2.0)

    ax.set_xticks(ks)
    ax.set_xlabel("Stride k on Unseen XY (Train saw ONLY k ∈ {1, 2, 3, 5})")
    ax.set_ylabel("H=8 Autoregressive Rollout Exact Acc (%)")
    ax.set_title("A. Suite V1: Continuous Velocity Extrapolation (k=1..10, XY)")
    ax.set_ylim(-4, 108)
    ax.legend(loc="lower left", fontsize=7.3, ncol=2, frameon=True, framealpha=0.92)

    # --- Panel B: Suites V2 & V3 (Compositional BOUNCE k=6..8 & Shift Into Unseen Speed) ---
    ax = axes[0, 1]
    b_metrics = [
        ("v2_bounce_extrap_exact", "V2 BOUNCE\nk=6..8 (1-step)"),
        ("v2_bounce_extrap_rollout", "V2 BOUNCE\nk=6..8 (H=8 Ro)"),
        ("v3_2to7_lag2", "V3 Shift\n2→7 (Lag-2)"),
        ("v3_2to7_post", "V3 Shift\n2→7 (Post)"),
        ("v3_3to8_lag2", "V3 Shift\n3→8 (Lag-2)"),
        ("v5_long128_q4", "V5 T=128\nUnseen Q4"),
    ]
    xb = np.arange(len(b_metrics))
    wb = 0.155
    for idx, (mname, (lbl, col, _, _)) in enumerate(styles.items()):
        means = [summ[mname][k]["mean"] * 100.0 for k, _ in b_metrics]
        stds = [summ[mname][k]["std"] * 100.0 for k, _ in b_metrics]
        offset = (idx - 2.0) * wb
        ax.bar(xb + offset, means, yerr=stds, capsize=2, width=wb, label=lbl.split(" (")[0], color=col, alpha=0.92)
    ax.set_xticks(xb)
    ax.set_xticklabels([t for _, t in b_metrics], fontsize=8.1)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%) [3-seed mean ± std]")
    ax.set_title("B. Suites V2/V3/V5: Zero-Shot BOUNCE k=6..8 & Unseen-Speed Shifts")
    ax.legend(loc="lower right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.92)

    # --- Panel C: Suite V4 Immediate-Lag Glitches & MD AT Unseen Speed k=7 ---
    ax = axes[1, 0]
    c_metrics = [
        ("v4_g6_ood_t8", "g6-OOD\nTele t8 (Lag-0)"),
        ("v4_g6_ood_rollout", "g6-OOD\nRollout"),
        ("v4_md_glitch_ood_t8", "MD-Glitch-OOD\nk=7→8/6→7 (t8)"),
        ("v4_md_glitch_ood_ro", "MD-Glitch-OOD\nRollout"),
        ("v4_md_shift_ood_t8", "MD-Shift-OOD\nk=7→8 (Lag-2)"),
        ("v4_md_shift_ood_t9", "MD-Shift-OOD\nk=7→8 (Lag-3)"),
    ]
    xc = np.arange(len(c_metrics))
    for idx, (mname, (lbl, col, _, _)) in enumerate(styles.items()):
        means = [summ[mname][k]["mean"] * 100.0 for k, _ in c_metrics]
        stds = [summ[mname][k]["std"] * 100.0 for k, _ in c_metrics]
        offset = (idx - 2.0) * wb
        ax.bar(xc + offset, means, yerr=stds, capsize=2, width=wb, label=lbl.split(" (")[0], color=col, alpha=0.92)
    ax.set_xticks(xc)
    ax.set_xticklabels([t for _, t in c_metrics], fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%) [3-seed mean ± std]")
    ax.set_title("C. Suite V4: Lag-0 Glitches & Persistence AT Unseen Speed k=7")
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True, framealpha=0.92)

    # --- Panel D: Trigger Firing X-Ray at Unseen Speeds (ResGate-Vel vs M4-EYaad-Vel) ---
    ax = axes[1, 1]
    ev_list = [
        ("clean_k7_steps", "Clean\nk=7"),
        ("g6_ood_tele_tr6", "g6-OOD\nTele (tr=6)"),
        ("md_glitch_ood_tr6", "MD-Glitch\nk=7→8/6"),
        ("md_shift_ood_tr6", "MD-Shift\n2nd k=8"),
        ("shift_2to7_step1_tr12", "2→7 Shift\nStep 1"),
        ("shift_2to7_step2_tr13", "2→7 Shift\nStep 2"),
    ]
    xd = np.arange(len(ev_list))
    wd = 0.27
    rg_tx = summ["M2b-ResGate-Vel"]["trigger_xray"]
    m4_tx = summ["M4-EYaad-Vel"]["trigger_xray"]

    rg_fl = [rg_tx[e]["frac_flush"]["mean"] * 100.0 for e, _ in ev_list]
    rg_fs = [rg_tx[e]["frac_flush"]["std"] * 100.0 for e, _ in ev_list]
    m4_e2 = [m4_tx[e]["frac_e2step"]["mean"] * 100.0 for e, _ in ev_list]
    m4_e2s = [m4_tx[e]["frac_e2step"]["std"] * 100.0 for e, _ in ev_list]
    m4_fl = [m4_tx[e]["frac_flush"]["mean"] * 100.0 for e, _ in ev_list]
    m4_fls = [m4_tx[e]["frac_flush"]["std"] * 100.0 for e, _ in ev_list]

    ax.bar(xd - wd, rg_fl, yerr=rg_fs, capsize=2.5, width=wd, label="M2b-ResGate-Vel Flush (%)", color="#8172B3")
    ax.bar(xd, m4_e2, yerr=m4_e2s, capsize=2.5, width=wd, label="M4-EYaad-Vel E_2step Flush (%)", color="#4C72B0")
    ax.bar(xd + wd, m4_fl, yerr=m4_fls, capsize=2.5, width=wd, label="M4-EYaad-Vel Total Flush (%)", color="#2B7A3E")
    ax.set_xticks(xd)
    ax.set_xticklabels([t for _, t in ev_list], fontsize=8.1)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Flush Trigger Rate (%) [3-seed mean ± std]")
    ax.set_title("D. OOD-Speed Trigger Selectivity: ResGate-Vel vs. M4-EYaad-Vel")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("DynString-100 Option 1: Continuous Velocity Extrapolation (k=4..10) + Freeze-and-Confirm at Unseen Speeds", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="DynString-100 Option 1 Velocity Extrapolation Showdown")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--eval-n", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t_global = time.perf_counter()
    CKPT_VEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_audit = audit_training_data_no_extrap_leak(1024)
    print(f"=== DynString-100 Option 1 Velocity Extrapolation | device={device} | steps={args.steps} B={args.batch_size} eval_n={args.eval_n} ===", flush=True)
    print(f"[Train Audit] {train_audit}", flush=True)

    # Pre-generate all deterministic unseen-XY suites ONCE
    speed_ks = [1, 2, 3, 5, 4, 6, 7, 8, 10]
    v1_cache: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for k in speed_ks:
        v1_cache[f"k{k}"] = {
            "sparse": _sample_rule_batches([("WRAP", k)], args.eval_n, 32, "sparse", 71000 + 10 * k + 1, device),
            "balanced": _sample_rule_batches([("WRAP", k)], args.eval_n, 32, "balanced", 71000 + 10 * k + 2, device),
        }
    v2_cache = {
        "sparse": _sample_rule_batches([("BOUNCE", 6), ("BOUNCE", 7), ("BOUNCE", 8)], args.eval_n, 32, "sparse", 72001, device, force_context_boundary=True),
        "balanced": _sample_rule_batches([("BOUNCE", 6), ("BOUNCE", 7), ("BOUNCE", 8)], args.eval_n, 32, "balanced", 72002, device, force_context_boundary=True),
    }
    v3_2to7 = sample_v3_shift_into_unseen(2, 7, args.eval_n, 32, seed=73027, device=device)
    v3_3to8 = sample_v3_shift_into_unseen(3, 8, args.eval_n, 32, seed=73038, device=device)
    v4_suites = sample_v4_ood_k7_suites(args.eval_n, 32, seed=74007, device=device)
    v5_long128 = sample_v5_long_unseen_stream(T=128, n_episodes=args.eval_n, batch_size=16, seed=75128, device=device)
    suite_c_cache = build_suite_c_cache(args.eval_n, batch_size=32, device=device, base_seed=30000)

    per_seed: Dict[str, Dict[str, Any]] = {m: {} for m in VEL_MODELS}

    for seed in args.seeds:
        rng_cal = np.random.default_rng(95000 + seed)
        cal_batches = [
            sample_batch(32, split="train_T2", width_mode="mixed", rng=rng_cal, device=device)
            for _ in range(4)
        ]

        for mname in VEL_MODELS:
            print(f"\n>>> Training {mname} (seed={seed})...", flush=True)
            model, train_sec, tinfo = train_velocity_run(
                model_name=mname,
                seed=seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )

            cal_info: Optional[Dict[str, Any]] = None
            if hasattr(model, "calibrate_thresholds_from_loader"):
                cal_info = model.calibrate_thresholds_from_loader(cal_batches)
                print(f"  [Calibrated {mname} s={seed} on AB/CD] { {k: v for k, v in cal_info.items() if k != 'stats'} }", flush=True)

            ckpt_path = CKPT_VEL_DIR / f"{mname}_s{seed}.pt"
            torch.save(model.state_dict(), ckpt_path)

            # Evaluate V1..V5 + C1
            v1_res: Dict[str, Any] = {}
            for k in speed_ks:
                sk = f"k{k}"
                v1_res[sk] = {
                    "sparse": evaluate_standard_split(model, v1_cache[sk]["sparse"], do_rollout=True),
                    "balanced": evaluate_standard_split(model, v1_cache[sk]["balanced"], do_rollout=True),
                }

            v2_sp = evaluate_standard_split(model, v2_cache["sparse"], do_rollout=True)
            v2_ba = evaluate_standard_split(model, v2_cache["balanced"], do_rollout=True)
            v2_res = {
                "sparse": v2_sp,
                "balanced": v2_ba,
                "combined": {k: 0.5 * (v2_sp[k] + v2_ba[k]) for k in v2_sp},
            }

            v3_27 = evaluate_b4_split(model, v3_2to7)
            v3_38 = evaluate_b4_split(model, v3_3to8)
            v4_res = evaluate_v4_suites(model, v4_suites)
            v5_res = evaluate_v5_long(model, v5_long128, device=device)
            c1_res = evaluate_c1_quirk(model, suite_c_cache["c1_quirk_ab"], suite_c_cache["c1_quirk_xy"])

            tx_res: Optional[Dict[str, Any]] = None
            if isinstance(model, (M2bResGateVel, M4EYaadVel)):
                tx_res = collect_vel_trigger_xray(model, v4_suites, v3_2to7)

            per_seed[mname][str(seed)] = {
                "seed": seed,
                "train_time_sec": round(train_sec, 2),
                "train_info": tinfo,
                "calibration_ab_cd": cal_info,
                "checkpoint": str(ckpt_path),
                "v1_speeds": v1_res,
                "v2_bounce_extrap": v2_res,
                "v3_shift_2_to_7": v3_27,
                "v3_shift_3_to_8": v3_38,
                "v4_ood_k7": v4_res,
                "v5_long128": v5_res,
                "c1_quirk": c1_res,
                "trigger_xray": tx_res,
            }

            k6_ro = 0.5 * (v1_res["k6"]["sparse"]["rollout_exact_frame"] + v1_res["k6"]["balanced"]["rollout_exact_frame"])
            k10_ro = 0.5 * (v1_res["k10"]["sparse"]["rollout_exact_frame"] + v1_res["k10"]["balanced"]["rollout_exact_frame"])
            print(
                f"  => {mname:15s} s={seed} | V1(k6/k10 ro)={k6_ro*100:5.1f}/{k10_ro*100:5.1f}% | V2_BND_ro={v2_res['combined']['rollout_exact_frame']*100:5.1f}% "
                f"| V3(2->7/3->8)={v3_27['post_shift_acc']*100:5.1f}/{v3_38['post_shift_acc']*100:5.1f}% "
                f"| V4(g6/MDg/MDs_t8)={v4_res['g6_ood_k7']['acc_t8_lag0']*100:5.1f}/{v4_res['md_glitch_ood_k7']['acc_t8_lag0']*100:5.1f}/{v4_res['md_shift_ood_k7_to_8']['acc_t8_lag2']*100:5.1f}% "
                f"| V5_Q4={v5_res['final_quarter_acc']*100:5.1f}%",
                flush=True,
            )
            del model
            _clear(device)

    summary = aggregate_vel_results(per_seed, args.seeds)
    out_obj = {
        "meta": {
            "device": str(device),
            "torch_version": torch.__version__,
            "seeds": list(args.seeds),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "eval_n": args.eval_n,
            "train_audit": train_audit,
            "wall_time_sec": round(time.perf_counter() - t_global, 2),
        },
        "per_seed": per_seed,
        "summary": summary,
    }
    OUT_JSON.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    plot_fig7_vel_extrap(out_obj, OUT_FIG)
    print(f"\nALL VELOCITY EXTRAPOLATION RUNS DONE in {out_obj['meta']['wall_time_sec']:.1f}s! Saved {OUT_JSON} and {OUT_FIG}.", flush=True)


if __name__ == "__main__":
    main()
