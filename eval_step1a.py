"""Step 1A Stress Tests & Mechanism Ablation for DynString-100 (Zero Retraining).

Evaluates existing saved checkpoints in `results/checkpoints/` locally on Apple M5:
  - Test 1A.1: Long Multi-Shift Streams (T in {64, 128, 200}), including native M1
    AND sliding-window (W=16) M1 no-strawman control!
  - Test 1A.2: Immediate-Lag Glitch Stress Tests (Lag-0 glitch_t=6, Direct last-frame
    glitch_t=7, and Shift+Glitch collision at shift_t=12, glitch_t=16).
  - Test 1A.3: Zero-Cost M4-EYaad Mechanism Ablation isolating E_law across 5 gate modes
    (A: Full E-Yaad, B: No-E_law, C: No-Cosine, D: Pure Cauchy-Yaad, E: Unweighted fast
    weights) at both default and best-Pareto thresholds, with exact per-event trigger
    firing diagnostics (clean vs. glitch vs. stride-shift vs. boundary-shift).

Outputs:
  - results/step1a_results.json
  - results/fig4_step1a_stress_test.png
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import (
    DEFAULT_K,
    DEFAULT_L,
    OOD_XY,
    VOCAB_SIZE,
    _frames_and_masks_from_positions,
    _pick_distant_pos,
    _resolve_width,
    render_frame,
    sample_batch,
    step_state,
)
from eval_suites import (
    _needs_grad_at_eval,
    build_suite_b_cache,
    evaluate_b4_split,
    predict_probs_and_tokens,
)
from models_dynamic import (
    M4EYaadHybrid,
    _compute_single_frame_state,
    build_dynamic_model,
    huber_grad,
)
from models_static import build_static_model, copy_predict_tokens


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
METRICS_PATH = RESULTS_DIR / "metrics.json"
OUT_JSON = RESULTS_DIR / "step1a_results.json"
OUT_FIG = RESULTS_DIR / "fig4_step1a_stress_test.png"


# ---------------------------------------------------------------------------
# Device & Checkpoint Helpers
# ---------------------------------------------------------------------------


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    if prefer == "mps" or (prefer == "auto" and torch.backends.mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _clear(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


MODEL_SPECS: List[Tuple[str, str, str, str]] = [
    # (label, model_name, frontend_mode, ckpt_filename)
    ("M1-Hard", "M1-Hard", "hard", "M1-Hard_T2_wd1e-2.pt"),
    ("M1-Soft", "M1-Soft", "soft", "M1-Soft_T2_wd1e-2.pt"),
    ("M2a_hard", "M2a", "hard", "M2a_hard.pt"),
    ("M2b_hard", "M2b", "hard", "M2b_hard.pt"),
    ("M2b_soft", "M2b", "soft", "M2b_soft.pt"),
    ("M3-Amort_hard", "M3-Amort", "hard", "M3-Amort_hard.pt"),
    ("M3_hard", "M3", "hard", "M3_hard.pt"),
    ("M4-EYaad_hard", "M4-EYaad", "hard", "M4-EYaad_hard.pt"),
    ("M4-EYaad_soft", "M4-EYaad", "soft", "M4-EYaad_soft.pt"),
]


def load_checkpoint_model(
    model_name: str, frontend_mode: str, ckpt_filename: str, device: torch.device
) -> nn.Module:
    if model_name in {"M0a", "M0b", "M0c", "M1-Soft", "M1-Hard"}:
        m = build_static_model(model_name)
    else:
        m = build_dynamic_model(model_name, frontend_mode=frontend_mode)
    ckpt_path = CKPT_DIR / ckpt_filename
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m = m.to(device).eval()
    return m


# ---------------------------------------------------------------------------
# Sliding-Window Wrapper for Static M1 (No-Strawman Control for T > 16)
# ---------------------------------------------------------------------------


def forward_static_sliding_window(
    model: nn.Module,
    frames: torch.Tensor,
    window: int = 16,
    chunk_windows: int = 16,
) -> torch.Tensor:
    """Strictly causal sliding-window inference for static M1 at arbitrary T.

    - For t < window - 1: uses single forward pass on frames[:, :window].
    - For t >= window - 1: calls `_encode_and_predict_all(frames[:, t - window + 1 : t + 1])[:, -1]`
      to predict frames[:, t+1] from the most recent `window` frames, keeping RoPE
      positions strictly inside [0, W-1].
    Returns copy_logits [B, T-1, L, L].
    """
    bsz, t_len, length = frames.shape
    if t_len <= window:
        with torch.no_grad():
            return model(frames, context_len=DEFAULT_K, return_aux=False)["logits"]

    logits_out = torch.empty((bsz, t_len - 1, length, length), device=frames.device, dtype=torch.float32)
    with torch.no_grad():
        # First window covers transitions 0 .. window - 2 (predicting frames 1 .. window - 1)
        first_all, _ = model._encode_and_predict_all(frames[:, :window])
        logits_out[:, : window - 1] = first_all[:, :-1]

        # Remaining transitions t = window - 1 .. t_len - 2 (predicting frame t+1 from t-W+1..t)
        rem_ts = list(range(window - 1, t_len - 1))
        for start in range(0, len(rem_ts), chunk_windows):
            sub_ts = rem_ts[start : start + chunk_windows]
            win_list = [frames[:, t - window + 1 : t + 1] for t in sub_ts]
            win_cat = torch.cat(win_list, dim=0)
            out_all, _ = model._encode_and_predict_all(win_cat)  # [n*B, W, L, L]
            last_step = out_all[:, -1].view(len(sub_ts), bsz, length, length)
            for idx, t in enumerate(sub_ts):
                logits_out[:, t] = last_step[idx]
    return logits_out


# ---------------------------------------------------------------------------
# Test 1A.1: Long Multi-Shift Streams (T in {64, 128, 200})
# ---------------------------------------------------------------------------


def sample_long_multishift_batches(
    T: int,
    n_episodes: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    length: int = DEFAULT_L,
) -> List[Dict[str, Any]]:
    """Generate unseen XY streams of length T with sequential stride shifts every 25-30 steps.

    70% WRAP shifting across trained strides {1, 2, 3, 5}; 30% BOUNCE shifting across
    trained bounce strides {1, 2} (ensuring in-distribution primitives & repeated wall hits).
    Records exact counterfactual `shift_obs_ts` (every step where new rule first differs).
    """
    rng = np.random.default_rng(seed)
    batches: List[Dict[str, Any]] = []
    remaining = n_episodes

    while remaining > 0:
        bs = min(batch_size, remaining)
        frames_list, masks_list, meta_list = [], [], []
        for _ in range(bs):
            alphabet = OOD_XY[0]
            width = _resolve_width("mixed", length, rng)
            max_pos = length - width
            boundary = "WRAP" if rng.random() < 0.70 else "BOUNCE"
            stride_pool = [1, 2, 3, 5] if boundary == "WRAP" else [1, 2]

            # Build shift schedule every 25-30 steps starting after initial ~25-step segment
            shift_points: List[int] = []
            cur_t = int(rng.integers(24, 30))
            while cur_t < T - 8:
                shift_points.append(cur_t)
                cur_t += int(rng.integers(25, 31))

            strides_seq: List[int] = [int(rng.choice(stride_pool))]
            for _ in shift_points:
                choices = [s for s in stride_pool if s != strides_seq[-1]]
                strides_seq.append(int(rng.choice(choices)))

            pos0 = int(rng.integers(0, length if boundary == "WRAP" else max_pos + 1))
            dir0 = 1 if rng.random() < 0.5 else -1
            if boundary == "BOUNCE":
                if pos0 == 0:
                    dir0 = 1
                elif pos0 == max_pos:
                    dir0 = -1

            positions = [pos0]
            p, d = pos0, dir0
            seg_idx = 0
            shift_obs_ts: List[int] = []
            pending_old_stride: Optional[int] = None

            for t in range(T - 1):
                if seg_idx < len(shift_points) and t == shift_points[seg_idx]:
                    pending_old_stride = strides_seq[seg_idx]
                    seg_idx += 1
                cur_stride = strides_seq[seg_idx]
                p_new, d_new = step_state(p, d, cur_stride, boundary, length, width)
                if pending_old_stride is not None:
                    p_old, _ = step_state(p, d, pending_old_stride, boundary, length, width)
                    if p_new != p_old:
                        shift_obs_ts.append(t)
                        pending_old_stride = None
                positions.append(p_new)
                p, d = p_new, d_new

            f, m = _frames_and_masks_from_positions(positions, width, length, alphabet)
            frames_list.append(f)
            masks_list.append(m)
            meta_list.append({
                "alphabet": alphabet,
                "boundary": boundary,
                "width": width,
                "length": length,
                "shift_points": shift_points,
                "shift_obs_ts": shift_obs_ts,
                "strides_seq": strides_seq,
                "positions": positions,
            })

        batches.append({
            "frames": torch.from_numpy(np.stack(frames_list, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(masks_list, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": meta_list,
        })
        remaining -= bs

    return batches


def eval_long_stream_from_logits(
    model: nn.Module,
    frames: torch.Tensor,
    logits: torch.Tensor,
    meta: List[Dict[str, Any]],
    warmup_t: int = 8,
    max_rec_lag: int = 10,
) -> Dict[str, List[float]]:
    """Score a single long-stream batch (excluding unobservable `obs_t` onset steps)."""
    with torch.no_grad():
        _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
        exact = (preds == frames[:, 1:]).all(dim=-1).cpu().numpy()  # [B, T-1]

    bsz, t_tr = exact.shape
    t_len = t_tr + 1
    q4_start = int(0.75 * t_len)

    overall_hits: List[float] = []
    q4_hits: List[float] = []
    rec_steps: List[float] = []
    post_shift_hits: List[float] = []

    for b in range(bsz):
        obs_set = set(meta[b]["shift_obs_ts"])
        for t in range(warmup_t, t_tr):
            if t in obs_set:
                continue
            hit = float(exact[b, t])
            overall_hits.append(hit)
            if t >= q4_start:
                q4_hits.append(hit)

        for ot in meta[b]["shift_obs_ts"]:
            max_avail = min(max_rec_lag, (t_tr - 1) - ot)
            if max_avail <= 0:
                continue
            rec: Optional[float] = None
            for d in range(1, max_avail + 1):
                t = ot + d
                if t in obs_set:
                    break
                hit = float(exact[b, t])
                if d <= 8:
                    post_shift_hits.append(hit)
                if rec is None and hit > 0.5:
                    if d == max_avail or (t + 1 < t_tr and exact[b, t + 1]):
                        rec = float(d)
            rec_steps.append(rec if rec is not None else float(max_rec_lag + 1))

    return {
        "overall": overall_hits,
        "q4": q4_hits,
        "rec_steps": rec_steps,
        "post_shift": post_shift_hits,
    }


def evaluate_long_multishift(
    model: nn.Module,
    batches: List[Dict[str, Any]],
    device: torch.device,
    sliding_window: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    all_ov, all_q4, all_rec, all_ps = [], [], [], []
    batch_times_ms: List[float] = []

    for b_idx, batch in enumerate(batches):
        frames = batch["frames"]
        _sync(device)
        t0 = time.perf_counter()
        if sliding_window is not None:
            logits = forward_static_sliding_window(model, frames, window=sliding_window)
        else:
            with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
                logits = model(frames, context_len=DEFAULT_K, return_aux=False)["logits"].detach()
        _sync(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Exclude first warmup batch from latency average if multiple batches exist
        if b_idx > 0 or len(batches) == 1:
            batch_times_ms.append(dt_ms)

        res = eval_long_stream_from_logits(model, frames, logits, batch["meta"])
        all_ov.extend(res["overall"])
        all_q4.extend(res["q4"])
        all_rec.extend(res["rec_steps"])
        all_ps.extend(res["post_shift"])
        del logits
        _clear(device)

    return {
        "overall_acc": float(np.mean(all_ov)) if all_ov else 0.0,
        "final_quarter_acc": float(np.mean(all_q4)) if all_q4 else 0.0,
        "mean_shift_rec_steps": float(np.mean(all_rec)) if all_rec else 11.0,
        "mean_shift_post_acc": float(np.mean(all_ps)) if all_ps else 0.0,
        "wall_ms_per_batch": float(np.mean(batch_times_ms)) if batch_times_ms else 0.0,
    }


# ---------------------------------------------------------------------------
# Test 1A.2: Immediate-Lag Glitch & Shift+Glitch Collision Stress Tests
# ---------------------------------------------------------------------------


def sample_immediate_glitch_batches(
    glitch_t: int,
    n_episodes: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Corrupt frame `glitch_t` (6 or 7) in clean OOD XY episodes; keep clean ground truth too."""
    rng = np.random.default_rng(seed)
    batches: List[Dict[str, Any]] = []
    rem = n_episodes
    while rem > 0:
        bs = min(batch_size, rem)
        base = sample_batch(bs, split="ood_XY", width_mode="mixed", rng=rng, device="cpu")
        frames_clean = base["frames"].clone()
        frames_corrupt = base["frames"].clone()
        meta = base["meta"]

        for b in range(bs):
            m = meta[b]
            positions = list(m["positions"])
            boundary = m["boundary"]
            width = int(m["width"])
            L = int(m["length"])
            alphabet = m["alphabet"]
            upper = L if boundary == "WRAP" else (L - width + 1)
            avoid = [positions[glitch_t - 1], positions[glitch_t], positions[glitch_t + 1]]
            p_g = _pick_distant_pos(avoid, upper_exclusive=upper, rng=rng, min_dist=min(15, max(3, upper // 4)))
            f_g, _ = render_frame(p_g, width, L, alphabet[0], alphabet[1])
            frames_corrupt[b, glitch_t] = torch.from_numpy(f_g)
            m["glitch_t"] = glitch_t
            m["glitch_pos"] = p_g

        batches.append({
            "frames": frames_corrupt.to(device),
            "frames_clean": frames_clean.to(device),
            "actor_mask": base["actor_mask"].to(device),
            "context_len": DEFAULT_K,
            "meta": meta,
        })
        rem -= bs
    return batches


def sample_shift_glitch_collision_batches(
    n_episodes: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    shift_t: int = 12,
    glitch_t: int = 16,
    T: int = 24,
) -> List[Dict[str, Any]]:
    """B4-stride shift HOP(2)->HOP(3) at t=12 followed by 1-frame teleport glitch at t=16."""
    rng = np.random.default_rng(seed)
    batches: List[Dict[str, Any]] = []
    rem = n_episodes
    while rem > 0:
        bs = min(batch_size, rem)
        base = sample_batch(bs, split="B4_stride", width_mode="mixed", rng=rng, device="cpu")
        frames_clean = base["frames"].clone()
        frames_corrupt = base["frames"].clone()
        meta = base["meta"]

        for b in range(bs):
            m = meta[b]
            positions = list(m["positions"])
            width = int(m["width"])
            L = int(m["length"])
            alphabet = m["alphabet"]
            avoid = [positions[glitch_t - 1], positions[glitch_t], positions[glitch_t + 1]]
            p_g = _pick_distant_pos(avoid, upper_exclusive=L, rng=rng, min_dist=15)
            f_g, _ = render_frame(p_g, width, L, alphabet[0], alphabet[1])
            frames_corrupt[b, glitch_t] = torch.from_numpy(f_g)
            m["shift_t"] = shift_t
            m["glitch_t"] = glitch_t
            m["glitch_pos"] = p_g

        batches.append({
            "frames": frames_corrupt.to(device),
            "frames_clean": frames_clean.to(device),
            "actor_mask": base["actor_mask"].to(device),
            "context_len": DEFAULT_K,
            "meta": meta,
        })
        rem -= bs
    return batches


def evaluate_immediate_glitch(
    model: nn.Module,
    batches: List[Dict[str, Any]],
    glitch_t: int,
    do_rollout: bool = True,
) -> Dict[str, float]:
    model.eval()
    acc_by_t: Dict[int, List[float]] = {t: [] for t in (8, 9, 10, 11)}
    ro_hits: List[float] = []
    ro_full_hits: List[float] = []

    for batch in batches:
        frames = batch["frames"]
        frames_clean = batch["frames_clean"]
        K = int(batch["context_len"])
        H = frames.shape[1] - K

        with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
            logits = model(frames, context_len=K, return_aux=False)["logits"].detach()

        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            # Compare against clean ground-truth frames_clean[:, 1:]
            exact = (preds == frames_clean[:, 1:]).all(dim=-1).float().cpu().numpy()  # [B, T-1]
            for tgt_t in (8, 9, 10, 11):
                # logits[:, tgt_t - 1] predicts frame tgt_t
                acc_by_t[tgt_t].extend(exact[:, tgt_t - 1].tolist())

        if do_rollout and glitch_t == 6:
            with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
                ro = model.rollout(frames[:, :K], steps=H).detach()
            with torch.no_grad():
                ro_ex = (ro == frames_clean[:, K:]).all(dim=-1).float().cpu().numpy()
                ro_hits.extend(ro_ex.mean(axis=-1).tolist())
                ro_full_hits.extend(ro_ex.all(axis=-1).astype(float).tolist())

    out = {f"acc_t{t}": float(np.mean(acc_by_t[t])) for t in (8, 9, 10, 11)}
    if do_rollout and ro_hits:
        out["rollout_t8_15"] = float(np.mean(ro_hits))
        out["rollout_full_exact"] = float(np.mean(ro_full_hits))
    return out


def evaluate_shift_glitch_collision(
    model: nn.Module,
    batches: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Shift at t=12 (obs_t=12), glitch at t=16.

    - post_shift_t13_15: predicting clean frames 14, 15, 16 (using logits[:, 13, 14, 15])
      before the glitch frame 16 is ever observed!
    - post_glitch_t18_20: predicting clean frames 18, 19, 20 (using logits[:, 17, 18, 19])
      immediately after opposing corrupted transitions 15->16 and 16->17!
    """
    model.eval()
    ps_14, ps_15, ps_16 = [], [], []
    pg_18, pg_19, pg_20 = [], [], []

    for batch in batches:
        frames = batch["frames"]
        frames_clean = batch["frames_clean"]
        K = int(batch["context_len"])

        with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
            logits = model(frames, context_len=K, return_aux=False)["logits"].detach()

        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            exact = (preds == frames_clean[:, 1:]).all(dim=-1).float().cpu().numpy()  # [B, T-1]
            # logits[:, t] predicts frame t+1
            ps_14.extend(exact[:, 13].tolist())
            ps_15.extend(exact[:, 14].tolist())
            ps_16.extend(exact[:, 15].tolist())
            pg_18.extend(exact[:, 17].tolist())
            pg_19.extend(exact[:, 18].tolist())
            pg_20.extend(exact[:, 19].tolist())

    ps_all = ps_14 + ps_15 + ps_16
    pg_all = pg_18 + pg_19 + pg_20
    return {
        "post_shift_t13_15": float(np.mean(ps_all)),
        "acc_t14_lag1": float(np.mean(ps_14)),
        "acc_t15_lag2": float(np.mean(ps_15)),
        "acc_t16_lag3_clean": float(np.mean(ps_16)),
        "post_glitch_t18_20": float(np.mean(pg_all)),
        "acc_t18_glitch_lag0": float(np.mean(pg_18)),
        "acc_t19_glitch_lag1": float(np.mean(pg_19)),
        "acc_t20_glitch_lag2": float(np.mean(pg_20)),
    }


# ---------------------------------------------------------------------------
# Test 1A.3: Zero-Cost M4-EYaad Mechanism Ablation (5 Gate Modes + Trigger Rates)
# ---------------------------------------------------------------------------


GATE_MODES = (
    "A_full_eyaa",       # Cauchy + E_law (trig_1step) + Cosine (trig_2step)
    "B_no_elaw",         # Cauchy + Cosine only (trig_1step disabled)
    "C_no_cosine",       # Cauchy + E_law only (trig_2step disabled)
    "D_pure_cauchy",     # Cauchy only (no flush triggers)
    "E_unweighted_fw",   # w_t = 1.0, no flush triggers (pure Huber fast weights)
)


def run_m4_ablated(
    model: M4EYaadHybrid,
    frames: torch.Tensor,
    mode: str,
) -> Dict[str, Any]:
    """Exact replica of M4EYaadHybrid._run_hybrid_scan with configurable gate ablation mode
    and full per-step trigger firing diagnostics (no modification to models_dynamic.py)."""
    assert mode in GATE_MODES, f"Unknown mode: {mode}"
    model.eval()
    bsz, t_len, length = frames.shape
    t_tr = t_len - 1
    device = frames.device
    dtype = next(model.parameters()).dtype

    use_elaw = mode in ("A_full_eyaa", "C_no_cosine")
    use_cosine = mode in ("A_full_eyaa", "B_no_elaw")
    use_cauchy = mode != "E_unweighted_fw"

    with torch.enable_grad():
        h_trans = model.frontend(frames)
        u_single = _compute_single_frame_state(model.frontend, frames)
        with torch.no_grad():
            u_bar = _compute_single_frame_state(model.target_frontend, frames)

        phi_both = model.energy.precompute_source_features(u_single[:, :-1])
        h_bar_all = model.energy.encode_targets(u_bar)
        h_bar_prev = h_bar_all[:, :-1]
        h_bar_slots = h_bar_all[:, 1:]

        n_all = bsz * t_tr
        z_cand_flat, _ = model.energy.infer_z_single_step(
            phi_both=phi_both.reshape(n_all, 2, model.n_slots, length, model.energy.d_hidden),
            h_bar_slots=h_bar_slots.reshape(n_all, model.n_slots, length, model.energy.d_slot),
            h_bar_prev=h_bar_prev.reshape(n_all, model.n_slots, length, model.energy.d_slot),
            n_steps=model.n_law_steps,
            lr=model.z_lr,
            z_reg=model.z_reg,
            create_graph_last=False,
        )
        z_cand = z_cand_flat.reshape(bsz, t_tr, model.d_z).detach()
        with torch.no_grad():
            e_law, e_law_dir = model.energy.energy_from_precomputed_with_dir(
                phi_both, h_bar_slots, z_cand, h_bar_prev=h_bar_prev
            )
            d_cand_all = e_law_dir.argmin(dim=-1)

    with torch.no_grad():
        x_trans = model.trans_pool(h_trans, h_ref=u_single)
        x_state = model.state_pool(u_single)

        p_keys = F.normalize(model.slot_keys, p=2, dim=-1)
        route_k = F.softmax(model.k_router(x_trans), dim=-1)
        k_base = torch.matmul(route_k, p_keys)
        k_all = F.normalize(k_base + 0.1 * model.k_res(x_trans), p=2, dim=-1)
        v_all = model.v_proj(x_trans) / math.sqrt(float(model.d_v))
        q_delta = model.q_res(x_state).view(bsz, t_len, model.n_read_queries, model.d_k)
        q_all = F.normalize(
            p_keys.view(1, 1, model.n_read_queries, model.d_k) + 0.1 * q_delta, p=2, dim=-1
        )
        alpha_all = torch.sigmoid(model.alpha_gate(x_trans))
        beta_all = torch.sigmoid(model.beta_gate(x_trans))

        s_mat = torch.zeros((bsz, model.d_k, model.d_v), device=device, dtype=dtype)
        z_cur = torch.zeros((bsz, model.d_z), device=device, dtype=dtype)
        d_prev = torch.zeros(bsz, device=device, dtype=torch.long)
        prev_v = torch.zeros((bsz, model.d_v), device=device, dtype=dtype)
        prev_high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
        has_prev_step = torch.zeros(bsz, device=device, dtype=torch.bool)

        c2 = max(0.05, float(model.c_scale)) ** 2
        tau_cur = float(model.tau_cur)
        tau_law = float(model.tau_law)
        delta = float(model.delta)

        mem_reads = [torch.bmm(q_all[:, 0], s_mat).reshape(bsz, model.mem_out_dim)]
        z_hist = [z_cur]
        elaw_fired_list: List[torch.Tensor] = []
        cos_fired_list: List[torch.Tensor] = []
        flush_list: List[torch.Tensor] = []
        w_list: List[torch.Tensor] = []
        ecur_list: List[torch.Tensor] = []
        elaw_val_list: List[torch.Tensor] = []

        for t in range(1, t_len):
            tr = t - 1
            k_t = k_all[:, t]
            v_t = v_all[:, t]
            a_t = alpha_all[:, t]
            b_t = beta_all[:, t]
            z_c = z_cand[:, tr]
            el_t = e_law[:, tr]
            d_c = d_cand_all[:, tr]

            if t == 1:
                e_cur_t = el_t
                w_cauchy = (
                    (c2 / (c2 + e_cur_t.clamp(min=0.0))).clamp(min=0.05, max=1.0)
                    if use_cauchy
                    else torch.ones_like(e_cur_t)
                )
                trig_1step = torch.zeros(bsz, device=device, dtype=torch.bool)
                trig_2step = torch.zeros(bsz, device=device, dtype=torch.bool)
                flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)
                alpha_eff = a_t
                beta_eff = b_t * w_cauchy.unsqueeze(-1)
                z_cur = z_c
                d_prev = d_c
                high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
            else:
                _, e_cur_dir = model.energy.energy_from_precomputed_with_dir(
                    phi_both[:, tr], h_bar_slots[:, tr], z_cur, h_bar_prev=h_bar_prev[:, tr]
                )
                e_cur_t = torch.gather(e_cur_dir, 1, d_prev.unsqueeze(1)).squeeze(1)

                w_cauchy = (
                    (c2 / (c2 + e_cur_t.clamp(min=0.0))).clamp(min=0.0, max=1.0)
                    if use_cauchy
                    else torch.ones_like(e_cur_t)
                )

                cos_v = F.cosine_similarity(prev_v, v_t, dim=-1, eps=1e-6)
                high_cur = e_cur_t > tau_cur

                trig_1step = (high_cur & (el_t < tau_law)) if use_elaw else torch.zeros(bsz, device=device, dtype=torch.bool)
                trig_2step = (
                    (prev_high_cur & high_cur & has_prev_step & (cos_v > 0.5))
                    if use_cosine
                    else torch.zeros(bsz, device=device, dtype=torch.bool)
                )
                flush_t = trig_1step | trig_2step
                flush_f = flush_t.to(dtype).unsqueeze(-1)

                alpha_eff = torch.where(flush_t.unsqueeze(-1), torch.full_like(a_t, 0.05), a_t)
                beta_flush = torch.clamp(b_t, min=0.85)
                beta_default = b_t * w_cauchy.unsqueeze(-1)
                beta_eff = torch.where(flush_t.unsqueeze(-1), beta_flush, beta_default)

                eta_z = 0.25 * w_cauchy.unsqueeze(-1)
                z_ema = (1.0 - eta_z) * z_cur + eta_z * z_c
                z_cur = flush_f * z_c + (1.0 - flush_f) * z_ema
                update_dir = flush_t | (~high_cur)
                d_prev = torch.where(update_dir, d_c, d_prev)

            s_pred = alpha_eff.unsqueeze(-1) * s_mat
            v_pred = torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
            r_t = v_t - v_pred
            r_clipped = huber_grad(r_t, delta=delta)
            r_eff = torch.where(flush_t.unsqueeze(-1), r_t, r_clipped)
            s_mat = s_pred + beta_eff.unsqueeze(-1) * torch.bmm(k_t.unsqueeze(2), r_eff.unsqueeze(1))

            prev_v = v_t
            prev_high_cur = high_cur & (~flush_t)
            has_prev_step = ~flush_t

            elaw_fired_list.append(trig_1step.float())
            cos_fired_list.append(trig_2step.float())
            flush_list.append(flush_t.float())
            w_list.append(w_cauchy)
            ecur_list.append(e_cur_t)
            elaw_val_list.append(el_t)
            z_hist.append(z_cur)
            mem_reads.append(torch.bmm(q_all[:, t], s_mat).reshape(bsz, model.mem_out_dim))

        m_seq = torch.stack(mem_reads, dim=1)
        z_seq = torch.stack(z_hist, dim=1)
        cond_seq = torch.cat([model.mem_norm(m_seq), model.z_norm(z_seq)], dim=-1)
        all_logits, _ = model.decoder(u_single, cond_seq)

    return {
        "logits": all_logits[:, :-1],
        "elaw_fired": torch.stack(elaw_fired_list, dim=1),  # [B, T-1] indexed by tr = t-1 (transition t-1 -> t)
        "cos_fired": torch.stack(cos_fired_list, dim=1),
        "flush": torch.stack(flush_list, dim=1),
        "w_cauchy": torch.stack(w_list, dim=1),
        "e_cur": torch.stack(ecur_list, dim=1),
        "e_law": torch.stack(elaw_val_list, dim=1),
    }


def verify_m4_ablation_equivalence(model: M4EYaadHybrid, batch: Dict[str, Any]) -> float:
    """Assert Mode A matches M4EYaadHybrid.forward() identically."""
    frames = batch["frames"][:4]
    with torch.enable_grad():
        ref = model(frames, context_len=DEFAULT_K, return_aux=False)["logits"].detach()
    abl = run_m4_ablated(model, frames, mode="A_full_eyaa")["logits"].detach()
    max_diff = float((ref - abl).abs().max().item())
    assert max_diff < 1e-4, f"Ablation Mode A diverged from M4EYaadHybrid.forward: max_diff={max_diff}"
    return max_diff


def _aggregate_trigger_stats(
    out_list: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]],
    event_selector,
) -> Dict[str, float]:
    """Aggregate frac_elaw_fired, frac_cos_fired, frac_any_flush, mean_w_t, mean_e_cur, mean_e_law."""
    elaw_v, cos_v, fl_v, w_v, ec_v, el_v = [], [], [], [], [], []
    for out, meta in out_list:
        ef = out["elaw_fired"].cpu().numpy()
        cf = out["cos_fired"].cpu().numpy()
        fl = out["flush"].cpu().numpy()
        wc = out["w_cauchy"].cpu().numpy()
        ec = out["e_cur"].cpu().numpy()
        el = out["e_law"].cpu().numpy()
        bsz, t_tr = ef.shape
        for b in range(bsz):
            idxs = event_selector(meta[b], t_tr)
            for tr in idxs:
                if 0 <= tr < t_tr:
                    elaw_v.append(float(ef[b, tr]))
                    cos_v.append(float(cf[b, tr]))
                    fl_v.append(float(fl[b, tr]))
                    w_v.append(float(wc[b, tr]))
                    ec_v.append(float(ec[b, tr]))
                    el_v.append(float(el[b, tr]))
    return {
        "n_steps": float(len(elaw_v)),
        "frac_elaw_fired": float(np.mean(elaw_v)) if elaw_v else 0.0,
        "frac_cos_fired": float(np.mean(cos_v)) if cos_v else 0.0,
        "frac_any_flush": float(np.mean(fl_v)) if fl_v else 0.0,
        "mean_w_t": float(np.mean(w_v)) if w_v else 0.0,
        "mean_e_cur": float(np.mean(ec_v)) if ec_v else 0.0,
        "mean_e_law": float(np.mean(el_v)) if el_v else 0.0,
    }


def evaluate_m4_ablation_suite(
    model: M4EYaadHybrid,
    glitch6_batches: List[Dict[str, Any]],
    b4_stride_batches: List[Dict[str, Any]],
    b4_boundary_batches: List[Dict[str, Any]],
    long128_batches: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run all 5 gate modes across the 4 test suites + trigger diagnostics on Mode A."""
    results_by_mode: Dict[str, Any] = {}
    trigger_diagnostics: Dict[str, Any] = {}

    for mode in GATE_MODES:
        # 1. Lag-0 Glitch (glitch_t=6)
        g_t8, g_t9, g_t10 = [], [], []
        g_outs = []
        for batch in glitch6_batches:
            out = run_m4_ablated(model, batch["frames"], mode=mode)
            with torch.no_grad():
                _, preds = predict_probs_and_tokens(model, out["logits"], batch["frames"][:, :-1])
                ex = (preds == batch["frames_clean"][:, 1:]).all(dim=-1).float().cpu().numpy()
            g_t8.extend(ex[:, 7].tolist())
            g_t9.extend(ex[:, 8].tolist())
            g_t10.extend(ex[:, 9].tolist())
            if mode == "A_full_eyaa":
                g_outs.append((out, batch["meta"]))

        # 2. B4-Stride
        b4s_post, b4s_rec, b4s_lag1 = [], [], []
        b4s_outs = []
        for batch in b4_stride_batches:
            out = run_m4_ablated(model, batch["frames"], mode=mode)
            with torch.no_grad():
                _, preds = predict_probs_and_tokens(model, out["logits"], batch["frames"][:, :-1])
                ex = (preds == batch["frames"][:, 1:]).all(dim=-1).float().cpu().numpy()
            bsz, t_tr = ex.shape
            for b in range(bsz):
                ot = int(batch["meta"][b]["obs_t"])
                max_avail = (t_tr - 1) - ot
                rec = None
                for d in range(1, max_avail + 1):
                    t = ot + d
                    hit = float(ex[b, t])
                    b4s_post.append(hit)
                    if d == 1:
                        b4s_lag1.append(hit)
                    if rec is None and hit > 0.5 and (d == max_avail or ex[b, t + 1] > 0.5):
                        rec = float(d)
                b4s_rec.append(rec if rec is not None else 9.0)
            if mode == "A_full_eyaa":
                b4s_outs.append((out, batch["meta"]))

        # 3. B4-Boundary
        b4b_post, b4b_rec, b4b_lag1 = [], [], []
        b4b_outs = []
        for batch in b4_boundary_batches:
            out = run_m4_ablated(model, batch["frames"], mode=mode)
            with torch.no_grad():
                _, preds = predict_probs_and_tokens(model, out["logits"], batch["frames"][:, :-1])
                ex = (preds == batch["frames"][:, 1:]).all(dim=-1).float().cpu().numpy()
            bsz, t_tr = ex.shape
            for b in range(bsz):
                ot = int(batch["meta"][b]["obs_t"])
                max_avail = (t_tr - 1) - ot
                rec = None
                for d in range(1, max_avail + 1):
                    t = ot + d
                    hit = float(ex[b, t])
                    b4b_post.append(hit)
                    if d == 1:
                        b4b_lag1.append(hit)
                    if rec is None and hit > 0.5 and (d == max_avail or ex[b, t + 1] > 0.5):
                        rec = float(d)
                b4b_rec.append(rec if rec is not None else 9.0)
            if mode == "A_full_eyaa":
                b4b_outs.append((out, batch["meta"]))

        # 4. Long Multi-Shift T=128
        l_ov, l_q4, l_rec = [], [], []
        for batch in long128_batches:
            out = run_m4_ablated(model, batch["frames"], mode=mode)
            res = eval_long_stream_from_logits(model, batch["frames"], out["logits"], batch["meta"])
            l_ov.extend(res["overall"])
            l_q4.extend(res["q4"])
            l_rec.extend(res["rec_steps"])
            del out
            _clear(device)

        results_by_mode[mode] = {
            "glitch6_lag0_t8": float(np.mean(g_t8)),
            "glitch6_lag1_t9": float(np.mean(g_t9)),
            "glitch6_lag2_t10": float(np.mean(g_t10)),
            "b4_stride_post_acc": float(np.mean(b4s_post)),
            "b4_stride_lag1_acc": float(np.mean(b4s_lag1)),
            "b4_stride_rec_steps": float(np.mean(b4s_rec)),
            "b4_boundary_post_acc": float(np.mean(b4b_post)),
            "b4_boundary_lag1_acc": float(np.mean(b4b_lag1)),
            "b4_boundary_rec_steps": float(np.mean(b4b_rec)),
            "long128_overall_acc": float(np.mean(l_ov)),
            "long128_q4_acc": float(np.mean(l_q4)),
            "long128_rec_steps": float(np.mean(l_rec)),
        }

        if mode == "A_full_eyaa":
            # Indexing note: tr = t - 1 is the transition (t-1 -> t).
            # For glitch_t=6: transitions 5->6 (tr=5) and 6->7 (tr=6) are glitch transitions;
            # clean steps are tr in {2, 3, 4, 8, 9, 10, 11}.
            # For B4 (obs_t): transition obs_t -> obs_t+1 is tr = obs_t (1st new-rule transition!),
            # and obs_t+1 -> obs_t+2 is tr = obs_t + 1 (2nd new-rule transition!).
            trigger_diagnostics = {
                "clean_steps": _aggregate_trigger_stats(g_outs, lambda m, t_tr: [2, 3, 4, 8, 9, 10, 11]),
                "glitch_steps_5to6_6to7": _aggregate_trigger_stats(g_outs, lambda m, t_tr: [5, 6]),
                "glitch_step_5to6_only": _aggregate_trigger_stats(g_outs, lambda m, t_tr: [5]),
                "glitch_step_6to7_only": _aggregate_trigger_stats(g_outs, lambda m, t_tr: [6]),
                "b4_stride_step1_tr_obs": _aggregate_trigger_stats(b4s_outs, lambda m, t_tr: [int(m["obs_t"])]),
                "b4_stride_step2_tr_obs1": _aggregate_trigger_stats(b4s_outs, lambda m, t_tr: [int(m["obs_t"]) + 1]),
                "b4_boundary_step1_tr_obs": _aggregate_trigger_stats(b4b_outs, lambda m, t_tr: [int(m["obs_t"])]),
                "b4_boundary_step2_tr_obs1": _aggregate_trigger_stats(b4b_outs, lambda m, t_tr: [int(m["obs_t"]) + 1]),
            }
        _clear(device)

    return {
        "modes": results_by_mode,
        "trigger_diagnostics_mode_A": trigger_diagnostics,
    }


# ---------------------------------------------------------------------------
# Publication Figure 4: Step 1A Stress Tests & Mechanism Ablation
# ---------------------------------------------------------------------------


def plot_fig4_step1a(results: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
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

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))

    # --- Panel A: Test 1A.1 Long Multi-Shift Streams (Final-Quarter Acc across T=64, 128, 200) ---
    ax = axes[0, 0]
    t1 = results["test_1a1_long_streams"]
    Ts = [64, 128, 200]
    plot_models = [
        ("M1-Hard (native)", "#4C72B0", ":", "s"),
        ("M1-Hard (SW W=16)", "#1F77B4", "--", "s"),
        ("M1-Soft (native)", "#64B5CD", ":", "o"),
        ("M2b_memoryless", "#333333", ":", "x"),
        ("M2a_hard", "#C44E52", "-.", "^"),
        ("M2b_hard", "#DD8452", "-.", "o"),
        ("M3_hard", "#937860", "--", "D"),
        ("M4-EYaad_hard", "#2B7A3E", "-", "*"),
        ("M4-EYaad_soft", "#66C2A5", "--", "*"),
    ]
    for lbl, col, ls, mk in plot_models:
        if lbl not in t1:
            continue
        ys = [t1[lbl][f"T{T}"]["final_quarter_acc"] * 100.0 for T in Ts]
        msz = 9 if mk == "*" else 5.5
        ax.plot(Ts, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=msz, linewidth=2.0)
    ax.set_xticks(Ts)
    ax.set_xlabel("Stream Length T (shifts every 25–30 steps)")
    ax.set_ylabel("Final-Quarter Exact-Frame Acc (%)")
    ax.set_title("A. Test 1A.1: Long Multi-Shift Streams (OOD XY, Zoomed)")
    ax.set_ylim(72, 101.5)
    ax.legend(loc="lower left", fontsize=7.6, ncol=2, frameon=True, framealpha=0.92)

    # --- Panel B: Test 1A.2 Immediate-Lag Glitch Stress Tests ---
    ax = axes[0, 1]
    t2 = results["test_1a2_immediate_glitch"]
    m_order = ["M1-Hard", "M1-Soft", "M2b_memoryless", "M2a_hard", "M2b_hard", "M2b_soft", "M3-Amort_hard", "M3_hard", "M4-EYaad_hard", "M4-EYaad_soft"]
    present = [m for m in m_order if m in t2]
    g6_t8 = [t2[m]["lag0_glitch_t6"]["acc_t8"] * 100.0 for m in present]
    g6_ro = [t2[m]["lag0_glitch_t6"].get("rollout_t8_15", 0.0) * 100.0 for m in present]
    col_pg = [t2[m]["shift_glitch_collision"]["post_glitch_t18_20"] * 100.0 for m in present]
    short_lbl = [
        m.replace("_hard", " (H)").replace("_soft", " (S)").replace("-Amort", "-Am").replace("M2b_memoryless", "Memoryless")
        for m in present
    ]
    x = np.arange(len(present))
    w = 0.26
    ax.bar(x - w, g6_t8, width=w, label="Lag-0 Glitch (t=6 → acc@t=8)", color="#C44E52", alpha=0.9)
    ax.bar(x, g6_ro, width=w, label="Lag-0 Glitch Rollout (t=8..15)", color="#DD8452", alpha=0.9)
    ax.bar(x + w, col_pg, width=w, label="Shift+Glitch Collision (t=18..20)", color="#2B7A3E", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, rotation=28, ha="right", fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%)")
    ax.set_title("B. Test 1A.2: Immediate-Lag Glitch & Shift Collision")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Helper for Panel C & D ablation bar charts
    mode_labels = [
        ("A_full_eyaa", "A: Full\nE-Yaad"),
        ("B_no_elaw", "B: No\nE_law"),
        ("C_no_cosine", "C: No\nCosine"),
        ("D_pure_cauchy", "D: Pure\nCauchy"),
        ("E_unweighted_fw", "E: Unwgt\nFast-Wt"),
    ]
    xm = np.arange(len(mode_labels))
    wm = 0.21

    for ax_sub, abl_key, title_txt in [
        (axes[1, 0], "M4-EYaad_hard_default", "C. Test 1A.3: M4-EYaad (H) Default (tau_law=1.0 → E_law fires 0%)"),
        (axes[1, 1], "M4-EYaad_soft_calibrated_elaw", "D. Test 1A.3: M4-EYaad (S) Calibrated (tau_cur=2.2, tau_law=1.95, c=0.5)"),
    ]:
        t3 = results["test_1a3_m4_ablation"].get(abl_key, {})
        modes = t3.get("modes", {})
        if not modes:
            continue
        v_g6 = [modes[k]["glitch6_lag0_t8"] * 100.0 for k, _ in mode_labels]
        v_b4s = [modes[k]["b4_stride_post_acc"] * 100.0 for k, _ in mode_labels]
        v_b4b = [modes[k]["b4_boundary_post_acc"] * 100.0 for k, _ in mode_labels]
        v_l128 = [modes[k]["long128_overall_acc"] * 100.0 for k, _ in mode_labels]
        b1 = ax_sub.bar(xm - 1.5 * wm, v_g6, width=wm, label="Lag-0 Glitch (t=8)", color="#C44E52")
        b2 = ax_sub.bar(xm - 0.5 * wm, v_b4s, width=wm, label="B4-Stride Post", color="#4C72B0")
        b3 = ax_sub.bar(xm + 0.5 * wm, v_b4b, width=wm, label="B4-Boundary Post", color="#55A868")
        b4 = ax_sub.bar(xm + 1.5 * wm, v_l128, width=wm, label="Long T=128 Overall", color="#8172B3")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_sub.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2)
        ax_sub.set_xticks(xm)
        ax_sub.set_xticklabels([lbl for _, lbl in mode_labels], fontsize=8.5)
        ax_sub.set_ylim(0, 120)
        ax_sub.set_ylabel("Exact-Frame Accuracy (%)")
        ax_sub.set_title(title_txt)
        ax_sub.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("DynString-100 Step 1A: Long Multi-Shift Streams, Lag-0 Glitches & E-Yaad Gate Ablation", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="DynString-100 Step 1A Stress Tests")
    parser.add_argument("--eval-n", type=int, default=96)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    t_start = time.perf_counter()
    eval_n = int(args.eval_n)
    print(f"=== Step 1A Stress Tests on {device} (ZERO Retraining, eval_n={eval_n}) ===", flush=True)

    # Load best Pareto thresholds for M4 from metrics.json
    best_pareto_cfg: Dict[str, Dict[str, float]] = {}
    if METRICS_PATH.exists():
        m_json = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        for k in ("M4-EYaad_hard", "M4-EYaad_soft"):
            pts = m_json.get("pareto_sweeps", {}).get(k, [])
            if pts:
                best = max(
                    pts,
                    key=lambda p: p["c2a_exact"] + p["b4_stride_post_acc"] + p["b4_boundary_post_acc"] - 0.05 * p["b4_stride_rec_steps"],
                )
                best_pareto_cfg[k] = {
                    "tau_cur": float(best["tau_cur"]),
                    "tau_law": float(best["tau_law"]),
                    "c_scale": float(best["c_scale"]),
                }

    # Pre-generate all deterministic test batches on device
    long_batches = {
        T: sample_long_multishift_batches(T=T, n_episodes=eval_n, batch_size=8, seed=51000 + T, device=device)
        for T in (64, 128, 200)
    }
    glitch6_batches = sample_immediate_glitch_batches(glitch_t=6, n_episodes=eval_n, batch_size=16, seed=52006, device=device)
    glitch7_batches = sample_immediate_glitch_batches(glitch_t=7, n_episodes=eval_n, batch_size=16, seed=52007, device=device)
    collision_batches = sample_shift_glitch_collision_batches(n_episodes=eval_n, batch_size=16, seed=52012, device=device)
    suite_b_cache = build_suite_b_cache(eval_n, batch_size=16, device=device, base_seed=20000)

    results: Dict[str, Any] = {
        "meta": {
            "device": str(device),
            "eval_n": eval_n,
            "m1_temporal_pe": "1D RoPE (base=100.0, no fixed max_T buffer; O(T^2) temporal attention); tested both native and sliding-window W=16.",
            "best_pareto_cfg": best_pareto_cfg,
        },
        "test_1a1_long_streams": {},
        "test_1a2_immediate_glitch": {},
        "test_1a3_m4_ablation": {},
    }

    # --- Run Tests 1A.1 & 1A.2 across all 9 saved checkpoints (+ M1 sliding-window W=16 controls) ---
    for label, model_name, fmode, ckpt_file in MODEL_SPECS:
        print(f"\n>>> Loading {label} ({ckpt_file})...", flush=True)
        model = load_checkpoint_model(model_name, fmode, ckpt_file, device)

        # Test 1A.1 (native)
        res_t1: Dict[str, Any] = {}
        for T in (64, 128, 200):
            # Keep M3_hard safe at T=200 (batch_size=8 already small)
            r = evaluate_long_multishift(model, long_batches[T], device=device, sliding_window=None)
            res_t1[f"T{T}"] = r
            print(
                f"  [1A.1 {label:14s} T={T:3d}] overall={r['overall_acc']*100:5.1f}% q4={r['final_quarter_acc']*100:5.1f}% "
                f"rec={r['mean_shift_rec_steps']:.2f} post={r['mean_shift_post_acc']*100:5.1f}% ({r['wall_ms_per_batch']:.1f}ms/B8)",
                flush=True,
            )
        t1_key = f"{label} (native)" if label in ("M1-Hard", "M1-Soft") else label
        results["test_1a1_long_streams"][t1_key] = res_t1

        # No-strawman sliding-window W=16 control for static M1-Hard and M1-Soft
        if label in ("M1-Hard", "M1-Soft"):
            res_sw: Dict[str, Any] = {}
            for T in (64, 128, 200):
                r_sw = evaluate_long_multishift(model, long_batches[T], device=device, sliding_window=16)
                res_sw[f"T{T}"] = r_sw
                print(
                    f"  [1A.1 {label} (SW16) T={T:3d}] overall={r_sw['overall_acc']*100:5.1f}% q4={r_sw['final_quarter_acc']*100:5.1f}% "
                    f"rec={r_sw['mean_shift_rec_steps']:.2f} post={r_sw['mean_shift_post_acc']*100:5.1f}% ({r_sw['wall_ms_per_batch']:.1f}ms/B8)",
                    flush=True,
                )
            results["test_1a1_long_streams"][f"{label} (SW W=16)"] = res_sw

        # Test 1A.2: Immediate-Lag Glitches + Shift+Glitch Collision
        g6 = evaluate_immediate_glitch(model, glitch6_batches, glitch_t=6, do_rollout=True)
        g7 = evaluate_immediate_glitch(model, glitch7_batches, glitch_t=7, do_rollout=False)
        col = evaluate_shift_glitch_collision(model, collision_batches)
        results["test_1a2_immediate_glitch"][label] = {
            "lag0_glitch_t6": g6,
            "last_frame_glitch_t7": g7,
            "shift_glitch_collision": col,
        }
        print(
            f"  [1A.2 {label:14s}] g6(t8/t9/t10/ro)={g6['acc_t8']*100:4.1f}/{g6['acc_t9']*100:4.1f}/{g6['acc_t10']*100:4.1f}/{g6['rollout_t8_15']*100:4.1f}% "
            f"| g7(t8/t9/t10)={g7['acc_t8']*100:4.1f}/{g7['acc_t9']*100:4.1f}/{g7['acc_t10']*100:4.1f}% "
            f"| col(ps/pg/t18)={col['post_shift_t13_15']*100:4.1f}/{col['post_glitch_t18_20']*100:4.1f}/{col['acc_t18_glitch_lag0']*100:4.1f}%",
            flush=True,
        )

        # Test 1A.3: M4-EYaad Mechanism Ablation (Default + Best Pareto)
        if label in ("M4-EYaad_hard", "M4-EYaad_soft"):
            assert isinstance(model, M4EYaadHybrid)
            eq_diff = verify_m4_ablation_equivalence(model, glitch6_batches[0])
            print(f"  [1A.3 {label}] Mode-A vs native forward max_diff = {eq_diff:.2e} (verified exact!)", flush=True)

            configs: List[Tuple[str, Dict[str, float]]] = [
                ("default", {"tau_cur": float(model.tau_cur), "tau_law": float(model.tau_law), "c_scale": float(model.c_scale)}),
            ]
            if label in best_pareto_cfg:
                configs.append(("best_pareto", best_pareto_cfg[label]))
            configs.append(("calibrated_elaw", {"tau_cur": 2.2, "tau_law": 1.95, "c_scale": 0.5}))

            for cfg_name, cfg in configs:
                model.set_pareto_params(tau_cur=cfg["tau_cur"], tau_law=cfg["tau_law"], c_scale=cfg["c_scale"])
                abl = evaluate_m4_ablation_suite(
                    model=model,
                    glitch6_batches=glitch6_batches,
                    b4_stride_batches=suite_b_cache["b4_stride"],
                    b4_boundary_batches=suite_b_cache["b4_boundary"],
                    long128_batches=long_batches[128],
                    device=device,
                )
                abl["thresholds"] = cfg
                key_out = f"{label}_{cfg_name}"
                results["test_1a3_m4_ablation"][key_out] = abl
                print(f"  [1A.3 {key_out} ({cfg})]:", flush=True)
                for mk, mv in abl["modes"].items():
                    print(
                        f"    {mk:16s} | g6_t8={mv['glitch6_lag0_t8']*100:5.1f}% | b4s={mv['b4_stride_post_acc']*100:5.1f}% (rec={mv['b4_stride_rec_steps']:.2f}) "
                        f"| b4b={mv['b4_boundary_post_acc']*100:5.1f}% (rec={mv['b4_boundary_rec_steps']:.2f}) | T128={mv['long128_overall_acc']*100:5.1f}% (q4={mv['long128_q4_acc']*100:5.1f}%)",
                        flush=True,
                    )
                td = abl["trigger_diagnostics_mode_A"]
                for tk in ("clean_steps", "glitch_steps_5to6_6to7", "b4_stride_step1_tr_obs", "b4_stride_step2_tr_obs1", "b4_boundary_step1_tr_obs"):
                    s = td[tk]
                    print(
                        f"    [Trig {tk:24s}] elaw={s['frac_elaw_fired']*100:5.1f}% cos={s['frac_cos_fired']*100:5.1f}% "
                        f"w_t={s['mean_w_t']:.3f} e_cur={s['mean_e_cur']:.2f} e_law={s['mean_e_law']:.2f}",
                        flush=True,
                    )

        del model
        _clear(device)

    # Zero-cost Memoryless Baseline (Opus-advisor #58: M2b_hard with alpha_scale=0, delta=4.0, omega_weight=0)
    print("\n>>> Evaluating M2b_memoryless (alpha_scale=0.0, delta=4.0, omega_weight=0.0)...", flush=True)
    m_ml = load_checkpoint_model("M2b", "hard", "M2b_hard.pt", device)
    m_ml.set_pareto_params(delta=4.0, alpha_scale=0.0)
    if hasattr(m_ml, "omega_weight"):
        m_ml.omega_weight = 0.0
    res_ml_t1: Dict[str, Any] = {}
    for T in (64, 128, 200):
        r = evaluate_long_multishift(m_ml, long_batches[T], device=device, sliding_window=None)
        res_ml_t1[f"T{T}"] = r
        print(
            f"  [1A.1 M2b_memoryless T={T:3d}] overall={r['overall_acc']*100:5.1f}% q4={r['final_quarter_acc']*100:5.1f}% "
            f"rec={r['mean_shift_rec_steps']:.2f} post={r['mean_shift_post_acc']*100:5.1f}% ({r['wall_ms_per_batch']:.1f}ms/B8)",
            flush=True,
        )
    results["test_1a1_long_streams"]["M2b_memoryless"] = res_ml_t1
    g6_ml = evaluate_immediate_glitch(m_ml, glitch6_batches, glitch_t=6, do_rollout=True)
    g7_ml = evaluate_immediate_glitch(m_ml, glitch7_batches, glitch_t=7, do_rollout=False)
    col_ml = evaluate_shift_glitch_collision(m_ml, collision_batches)
    b4s_ml = evaluate_b4_split(m_ml, suite_b_cache["b4_stride"])
    b4b_ml = evaluate_b4_split(m_ml, suite_b_cache["b4_boundary"])
    results["test_1a2_immediate_glitch"]["M2b_memoryless"] = {
        "lag0_glitch_t6": g6_ml,
        "last_frame_glitch_t7": g7_ml,
        "shift_glitch_collision": col_ml,
        "b4_stride_post_acc": b4s_ml["post_shift_acc"],
        "b4_stride_rec_steps": b4s_ml["recovery_steps"],
        "b4_boundary_post_acc": b4b_ml["post_shift_acc"],
        "b4_boundary_rec_steps": b4b_ml["recovery_steps"],
    }
    print(
        f"  [1A.2 M2b_memoryless] g6(t8/t9/t10/ro)={g6_ml['acc_t8']*100:4.1f}/{g6_ml['acc_t9']*100:4.1f}/{g6_ml['acc_t10']*100:4.1f}/{g6_ml['rollout_t8_15']*100:4.1f}% "
        f"| b4s={b4s_ml['post_shift_acc']*100:4.1f}% (rec={b4s_ml['recovery_steps']:.2f}) | b4b={b4b_ml['post_shift_acc']*100:4.1f}% "
        f"| col(ps/pg/t18)={col_ml['post_shift_t13_15']*100:4.1f}/{col_ml['post_glitch_t18_20']*100:4.1f}/{col_ml['acc_t18_glitch_lag0']*100:4.1f}%",
        flush=True,
    )
    del m_ml
    _clear(device)

    results["meta"]["wall_time_sec"] = round(time.perf_counter() - t_start, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_fig4_step1a(results, OUT_FIG)
    print(f"\nSaved {OUT_JSON} and {OUT_FIG} in {results['meta']['wall_time_sec']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
