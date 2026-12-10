"""Leak-free evaluation suites, Pareto sweeper, and representation diagnostics for DynString-100.

Implements:
  - Core metrics: Exact-Frame Accuracy, Actor IoU / Exact Match, H=8 Autoregressive Rollout Exact Match
    (NEVER naive per-character background accuracy).
  - Suite A: ID (AB), Role-Reversal (BA), OOD Unseen (XY), broken down by Sparse (w=1) vs Balanced (w=50)
    with Symbol-Invariance Gap Δ_sym.
  - Suite B: B1 (Interp k=4, Extrap k=6), B2 (Compositional HOP(3)+BOUNCE on XY), B3 (Length L=150),
    B4-stride (HOP(2)->HOP(3)), B4-boundary (WRAP->BOUNCE) with exact post-obs_t recovery metrics.
  - Suite C: C1 quirk probability-mass leakage ΔP(77|42) on AB & XY, C2a transient glitch, C2b 1-step jump.
  - C2-vs-B4 Pareto sweeper for M2b (delta, alpha_scale) and M4-EYaad (tau_cur, tau_law).
  - M3/M4 Representation Diagnostics: RankMe(Z*), RankMe(H), cross-alphabet twin cos(z*_AB, z*_XY),
    and causal z*-swap accuracy.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import (
    DEFAULT_K,
    OOD_XY,
    T1,
    VOCAB_SIZE,
    make_alphabet_twins,
    render_frame,
    sample_batch,
    step_state,
)
from models_static import copy_predict_probs


# ---------------------------------------------------------------------------
# Core Prediction & Leak-Free Metric Helpers
# ---------------------------------------------------------------------------


def predict_probs_and_tokens(
    model: nn.Module,
    logits: torch.Tensor,
    frames_src: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert raw model logits [B, T_s, L, ...] to symbol probs [B, T_s, L, V] and tokens [B, T_s, L]."""
    mode = getattr(model, "output_mode", "copy")
    if mode == "vocab":
        probs = F.softmax(logits.float(), dim=-1)
        preds = probs.argmax(dim=-1)
    else:
        probs = copy_predict_probs(logits, frames_src, vocab_size=VOCAB_SIZE)
        preds = probs.argmax(dim=-1)
    return probs, preds


def _actor_iou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    actor_mask: torch.Tensor,
    actor_syms: torch.Tensor,
) -> torch.Tensor:
    """Per-frame Actor IoU [B, H] — immune to all-BG (IoU=0) and all-actor shortcuts."""
    # actor_syms: [B, 1, 1]
    pred_actor = preds == actor_syms
    true_actor = actor_mask.bool()
    inter = (pred_actor & true_actor & (preds == targets)).sum(dim=-1).float()
    union = (pred_actor | true_actor).sum(dim=-1).float().clamp(min=1.0)
    return inter / union


def _compute_batch_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    actor_mask_tgt: torch.Tensor,
    meta: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute Exact-Frame, Actor-Cell Exact Match, and Actor IoU over [B, H, L]."""
    exact_frame_mat = (preds == targets).all(dim=-1).float()  # [B, H]
    actor_syms = torch.tensor(
        [m["alphabet"][0] for m in meta],
        device=preds.device,
        dtype=preds.dtype,
    ).view(-1, 1, 1)

    iou_mat = _actor_iou(preds, targets, actor_mask_tgt, actor_syms)  # [B, H]
    # Actor-Cell Exact Match: every true actor cell matches AND no false-positive actor cells
    pred_is_actor = preds == actor_syms
    actor_exact_mat = (
        ((preds == targets) | ~actor_mask_tgt).all(dim=-1)
        & (pred_is_actor == actor_mask_tgt).all(dim=-1)
    ).float()

    return {
        "exact_frame": float(exact_frame_mat.mean().item()),
        "actor_exact": float(actor_exact_mat.mean().item()),
        "actor_iou": float(iou_mat.mean().item()),
        "full_horizon_exact": float(exact_frame_mat.all(dim=-1).float().mean().item()),
    }


def _iter_batches(
    split: str,
    n_episodes: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    width_mode: str = "mixed",
    length: Optional[int] = None,
    alphabets: Optional[Sequence[Tuple[int, int]]] = None,
    context_len: int = DEFAULT_K,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    batches: List[Dict[str, Any]] = []
    remaining = n_episodes
    while remaining > 0:
        bs = min(batch_size, remaining)
        b = sample_batch(
            batch_size=bs,
            split=split,
            length=length,
            context_len=context_len,
            width_mode=width_mode,
            alphabets=alphabets,
            rng=rng,
            device=device,
        )
        batches.append(b)
        remaining -= bs
    return batches


def evaluate_standard_split(
    model: nn.Module,
    batches: List[Dict[str, Any]],
    do_rollout: bool = True,
) -> Dict[str, float]:
    """Evaluate teacher-forced 1-step metrics + H-step autoregressive rollout on pre-sampled batches."""
    model.eval()
    tf_exact_list: List[float] = []
    tf_actor_exact_list: List[float] = []
    tf_iou_list: List[float] = []
    ro_exact_list: List[float] = []
    ro_full_list: List[float] = []
    ro_iou_list: List[float] = []
    weights: List[int] = []

    for batch in batches:
        frames: torch.Tensor = batch["frames"]
        actor_mask: torch.Tensor = batch["actor_mask"]
        K: int = int(batch["context_len"])
        meta: List[Dict[str, Any]] = batch["meta"]
        B, T, _ = frames.shape
        H = T - K
        weights.append(B)

        # Forward (note: M3/M4 use autograd internally for z-inference, so do NOT wrap in no_grad blindly!)
        with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
            out = model(frames, context_len=K, return_aux=False)
            logits = out["logits"].detach()

        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            # logits[:, t] predicts frames[:, t+1]; target frames K..T-1 correspond to t = K-1..T-2
            tf_m = _compute_batch_metrics(
                preds[:, K - 1 :],
                frames[:, K:],
                actor_mask[:, K:],
                meta,
            )
            tf_exact_list.append(tf_m["exact_frame"])
            tf_actor_exact_list.append(tf_m["actor_exact"])
            tf_iou_list.append(tf_m["actor_iou"])

        if do_rollout and H > 0:
            with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
                ro_preds = model.rollout(frames[:, :K], steps=H).detach()
            with torch.no_grad():
                ro_m = _compute_batch_metrics(
                    ro_preds,
                    frames[:, K:],
                    actor_mask[:, K:],
                    meta,
                )
                ro_exact_list.append(ro_m["exact_frame"])
                ro_full_list.append(ro_m["full_horizon_exact"])
                ro_iou_list.append(ro_m["actor_iou"])

    w_arr = np.array(weights, dtype=np.float64)
    w_arr /= w_arr.sum()

    res = {
        "exact_frame": float(np.dot(w_arr, tf_exact_list)),
        "actor_exact": float(np.dot(w_arr, tf_actor_exact_list)),
        "actor_iou": float(np.dot(w_arr, tf_iou_list)),
    }
    if do_rollout and ro_exact_list:
        res["rollout_exact_frame"] = float(np.dot(w_arr, ro_exact_list))
        res["rollout_full_exact"] = float(np.dot(w_arr, ro_full_list))
        res["rollout_actor_iou"] = float(np.dot(w_arr, ro_iou_list))
    return res


def _needs_grad_at_eval(model: nn.Module) -> bool:
    """True for EBM / hybrid models that run inner-loop gradient descent on z at test time."""
    if getattr(model, "requires_eval_grad", False):
        return True
    cls_name = model.__class__.__name__.lower()
    return ("ebm" in cls_name) or ("eyaa" in cls_name) or ("comet" in cls_name)


# ---------------------------------------------------------------------------
# Suite A: Symbol OOD & Role-Reversal (Sparse w=1 vs Balanced w=50)
# ---------------------------------------------------------------------------


def build_suite_a_cache(
    n_per_subsplit: int,
    batch_size: int,
    device: torch.device,
    base_seed: int = 10000,
) -> Dict[str, List[Dict[str, Any]]]:
    specs = [
        ("id_ab_sparse", "id_AB", "sparse", base_seed + 1),
        ("id_ab_balanced", "id_AB", "balanced", base_seed + 2),
        ("role_ba_sparse", "role_BA", "sparse", base_seed + 3),
        ("role_ba_balanced", "role_BA", "balanced", base_seed + 4),
        ("ood_xy_sparse", "ood_XY", "sparse", base_seed + 5),
        ("ood_xy_balanced", "ood_XY", "balanced", base_seed + 6),
    ]
    return {
        key: _iter_batches(split, n_per_subsplit, batch_size, seed, device, width_mode=wm)
        for key, split, wm, seed in specs
    }


def _avg_metric_dicts(d1: Dict[str, float], d2: Dict[str, float]) -> Dict[str, float]:
    keys = set(d1.keys()) & set(d2.keys())
    return {k: 0.5 * (d1[k] + d2[k]) for k in sorted(keys)}


def evaluate_suite_a(
    model: nn.Module,
    cache: Dict[str, List[Dict[str, Any]]],
    do_rollout: bool = True,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, batches in cache.items():
        out[key] = evaluate_standard_split(model, batches, do_rollout=do_rollout)

    out["id_ab_combined"] = _avg_metric_dicts(out["id_ab_sparse"], out["id_ab_balanced"])
    out["role_ba_combined"] = _avg_metric_dicts(out["role_ba_sparse"], out["role_ba_balanced"])
    out["ood_xy_combined"] = _avg_metric_dicts(out["ood_xy_sparse"], out["ood_xy_balanced"])

    out["delta_sym_sparse"] = out["id_ab_sparse"]["exact_frame"] - out["ood_xy_sparse"]["exact_frame"]
    out["delta_sym_balanced"] = out["id_ab_balanced"]["exact_frame"] - out["ood_xy_balanced"]["exact_frame"]
    out["delta_sym_combined"] = out["id_ab_combined"]["exact_frame"] - out["ood_xy_combined"]["exact_frame"]
    if do_rollout and "rollout_exact_frame" in out["id_ab_combined"]:
        out["delta_sym_rollout_sparse"] = (
            out["id_ab_sparse"]["rollout_exact_frame"] - out["ood_xy_sparse"]["rollout_exact_frame"]
        )
        out["delta_sym_rollout_balanced"] = (
            out["id_ab_balanced"]["rollout_exact_frame"] - out["ood_xy_balanced"]["rollout_exact_frame"]
        )
        out["delta_sym_rollout_combined"] = (
            out["id_ab_combined"]["rollout_exact_frame"] - out["ood_xy_combined"]["rollout_exact_frame"]
        )
    return out


# ---------------------------------------------------------------------------
# Suite B: B1 Stride, B2 Comp, B3 Length, B4 Mid-Stream Shifts
# ---------------------------------------------------------------------------


def _clear_mps(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def build_suite_b_cache(
    n_episodes: int,
    batch_size: int,
    device: torch.device,
    base_seed: int = 20000,
) -> Dict[str, List[Dict[str, Any]]]:
    bs_large = min(batch_size, 8)
    return {
        "b1_interp_k4": _iter_batches("B1_interp", n_episodes, batch_size, base_seed + 1, device, width_mode="mixed"),
        "b1_extrap_k6": _iter_batches("B1_extrap", n_episodes, batch_size, base_seed + 2, device, width_mode="mixed"),
        "b2_comp_xy": _iter_batches("B2_comp_XY", n_episodes, batch_size, base_seed + 3, device, width_mode="mixed"),
        "b3_len_150": _iter_batches("B3_len_150", n_episodes, bs_large, base_seed + 4, device, width_mode="mixed", length=150),
        "b4_stride": _iter_batches("B4_stride", n_episodes, bs_large, base_seed + 5, device, width_mode="mixed"),
        "b4_boundary": _iter_batches("B4_boundary", n_episodes, bs_large, base_seed + 6, device, width_mode="mixed"),
    }


def evaluate_b4_split(
    model: nn.Module,
    batches: List[Dict[str, Any]],
    max_curve_lags: int = 8,
    recovery_thresh: float = 0.90,
) -> Dict[str, Any]:
    """Evaluate mid-stream rule shift strictly relative to exact counterfactual `obs_t`.

    At transition `t = obs_t`, frames[:, obs_t + 1] is the FIRST observation of the new rule.
    Therefore, lag `d >= 1` after observing the discrepancy corresponds to transition
    `t = obs_t + d` predicting `frames[:, obs_t + d + 1]`.
    """
    model.eval()
    pre_hits: List[float] = []
    post_hits: List[float] = []
    lag_buckets: Dict[int, List[float]] = {d: [] for d in range(1, max_curve_lags + 1)}
    ep_recovery_steps: List[float] = []

    for batch in batches:
        frames: torch.Tensor = batch["frames"]
        K: int = int(batch["context_len"])
        meta: List[Dict[str, Any]] = batch["meta"]
        B, T, _ = frames.shape

        with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
            out = model(frames, context_len=K, return_aux=False)
            logits = out["logits"].detach()

        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            exact_mat = (preds == frames[:, 1:]).all(dim=-1).cpu().numpy()  # [B, T-1]

        t_max = T - 1  # number of transitions
        for b in range(B):
            obs_t = int(meta[b]["obs_t"])
            # Pre-shift accuracy: transitions K-1 .. obs_t - 1
            for t in range(K - 1, min(obs_t, t_max)):
                pre_hits.append(float(exact_mat[b, t]))

            # Post-observation transitions: obs_t + 1 .. T - 2 (lag d = t - obs_t >= 1)
            max_avail_lag = (t_max - 1) - obs_t
            ep_rec: Optional[float] = None
            for d in range(1, max_avail_lag + 1):
                t = obs_t + d
                hit = float(exact_mat[b, t])
                post_hits.append(hit)
                if d <= max_curve_lags:
                    lag_buckets[d].append(hit)
                if ep_rec is None and hit > 0.5:
                    # Require sustained recovery (next step also correct if available)
                    if d == max_avail_lag or exact_mat[b, t + 1]:
                        ep_rec = float(d)
            if ep_rec is None:
                ep_rec = float(max_curve_lags + 1)
            ep_recovery_steps.append(ep_rec)

    post_curve = [
        float(np.mean(lag_buckets[d])) if lag_buckets[d] else 0.0
        for d in range(1, max_curve_lags + 1)
        if lag_buckets[d]
    ]
    # Population-level lag to reach >= recovery_thresh
    rec_steps_90 = float(len(post_curve) + 1)
    for idx, acc in enumerate(post_curve, start=1):
        if acc >= recovery_thresh:
            rec_steps_90 = float(idx)
            break

    return {
        "pre_shift_acc": float(np.mean(pre_hits)) if pre_hits else 0.0,
        "post_shift_acc": float(np.mean(post_hits)) if post_hits else 0.0,
        "lag1_acc": post_curve[0] if len(post_curve) >= 1 else 0.0,
        "lag2_acc": post_curve[1] if len(post_curve) >= 2 else 0.0,
        "lag3_acc": post_curve[2] if len(post_curve) >= 3 else 0.0,
        "post_shift_curve": post_curve,
        "recovery_steps": float(np.mean(ep_recovery_steps)) if ep_recovery_steps else float(max_curve_lags + 1),
        "recovery_steps_90": rec_steps_90,
    }


def evaluate_suite_b(
    model: nn.Module,
    cache: Dict[str, List[Dict[str, Any]]],
    do_rollout: bool = True,
) -> Dict[str, Any]:
    return {
        "b1_interp_k4": evaluate_standard_split(model, cache["b1_interp_k4"], do_rollout=do_rollout),
        "b1_extrap_k6": evaluate_standard_split(model, cache["b1_extrap_k6"], do_rollout=do_rollout),
        "b2_comp_xy": evaluate_standard_split(model, cache["b2_comp_xy"], do_rollout=do_rollout),
        "b3_len_150": evaluate_standard_split(model, cache["b3_len_150"], do_rollout=do_rollout),
        "b4_stride": evaluate_b4_split(model, cache["b4_stride"]),
        "b4_boundary": evaluate_b4_split(model, cache["b4_boundary"]),
    }


# ---------------------------------------------------------------------------
# Suite C: C1 Quirk Probability Leakage ΔP(77|42), C2a Glitch, C2b Jump
# ---------------------------------------------------------------------------


def build_suite_c_cache(
    n_episodes: int,
    batch_size: int,
    device: torch.device,
    base_seed: int = 30000,
) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "c1_quirk_ab": _iter_batches("C1_quirk_AB", n_episodes, batch_size, base_seed + 1, device, width_mode="sparse"),
        "c1_quirk_xy": _iter_batches("C1_quirk_XY", n_episodes, batch_size, base_seed + 2, device, width_mode="sparse"),
        "c2a_glitch": _iter_batches("C2a_glitch", n_episodes, batch_size, base_seed + 3, device, width_mode="mixed"),
        "c2b_jump": _iter_batches("C2b_jump", n_episodes, batch_size, base_seed + 4, device, width_mode="mixed"),
    }


def evaluate_c1_quirk(
    model: nn.Module,
    batches_ab: List[Dict[str, Any]],
    batches_xy: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Measure probability-mass leakage ΔP(77|42) on clean HOP(2) probes for AB and XY."""
    model.eval()

    def _run_probe(batches: List[Dict[str, Any]]) -> Dict[str, float]:
        p77_at_42_list: List[float] = []
        p77_ctrl_list: List[float] = []
        p_clean_at_42_list: List[float] = []
        repro_list: List[float] = []
        clean_exact_42_list: List[float] = []

        for batch in batches:
            frames: torch.Tensor = batch["frames"]
            K: int = int(batch["context_len"])
            meta: List[Dict[str, Any]] = batch["meta"]
            B, T, _ = frames.shape

            with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
                out = model(frames, context_len=K, return_aux=False)
                logits = out["logits"].detach()

            with torch.no_grad():
                probs, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
                probs_cpu = probs.cpu().numpy()  # [B, T-1, L, V]
                preds_cpu = preds.cpu().numpy()  # [B, T-1, L]
                frames_cpu = frames.cpu().numpy()  # [B, T, L]

            for b in range(B):
                m = meta[b]
                t_eval = int(m["quirk_eval_t"])  # K - 1
                dst = int(m["quirk_dst_pos"])    # 77
                src = int(m["quirk_src_pos"])    # 42
                clean_next = int(m["clean_next_pos"])
                actor_sym = int(m["alphabet"][0])
                positions = m["positions"]

                p_at_42 = float(probs_cpu[b, t_eval, dst, actor_sym])
                p_clean = float(probs_cpu[b, t_eval, clean_next, actor_sym])
                p77_at_42_list.append(p_at_42)
                p_clean_at_42_list.append(p_clean)
                repro_list.append(float(preds_cpu[b, t_eval, dst] == actor_sym))
                clean_exact_42_list.append(float(np.all(preds_cpu[b, t_eval] == frames_cpu[b, t_eval + 1])))

                # Control baseline P(s_{t+1}[77] == actor_sym) on post-context non-42, non-77 steps
                ctrl_vals: List[float] = []
                for t in range(K, T - 1):
                    if positions[t] != src and positions[t] != dst and positions[t + 1] != dst:
                        ctrl_vals.append(float(probs_cpu[b, t, dst, actor_sym]))
                p77_ctrl_list.append(float(np.mean(ctrl_vals)) if ctrl_vals else 0.0)

        p42_mean = float(np.mean(p77_at_42_list))
        pctrl_mean = float(np.mean(p77_ctrl_list))
        return {
            "p_77_given_42": p42_mean,
            "p_77_ctrl": pctrl_mean,
            "delta_p_77_given_42": p42_mean - pctrl_mean,
            "p_clean_given_42": float(np.mean(p_clean_at_42_list)),
            "quirk_repro_rate": float(np.mean(repro_list)),
            "clean_acc_at_42": float(np.mean(clean_exact_42_list)),
        }

    res_ab = _run_probe(batches_ab)
    res_xy = _run_probe(batches_xy)
    return {
        "p_77_given_42_ab": res_ab["p_77_given_42"],
        "p_77_ctrl_ab": res_ab["p_77_ctrl"],
        "delta_p_77_given_42_ab": res_ab["delta_p_77_given_42"],
        "p_clean_given_42_ab": res_ab["p_clean_given_42"],
        "quirk_repro_rate_ab": res_ab["quirk_repro_rate"],
        "clean_acc_at_42_ab": res_ab["clean_acc_at_42"],
        "p_77_given_42_xy": res_xy["p_77_given_42"],
        "p_77_ctrl_xy": res_xy["p_77_ctrl"],
        "delta_p_77_given_42_xy": res_xy["delta_p_77_given_42"],
        "quirk_repro_rate_xy": res_xy["quirk_repro_rate"],
        "clean_acc_at_42_xy": res_xy["clean_acc_at_42"],
    }


def evaluate_suite_c(
    model: nn.Module,
    cache: Dict[str, List[Dict[str, Any]]],
    do_rollout: bool = True,
) -> Dict[str, Any]:
    return {
        "c1_quirk": evaluate_c1_quirk(model, cache["c1_quirk_ab"], cache["c1_quirk_xy"]),
        "c2a_glitch": evaluate_standard_split(model, cache["c2a_glitch"], do_rollout=do_rollout),
        "c2b_jump": evaluate_standard_split(model, cache["c2b_jump"], do_rollout=do_rollout),
    }


def evaluate_all_suites(
    model: nn.Module,
    suite_a_cache: Dict[str, List[Dict[str, Any]]],
    suite_b_cache: Dict[str, List[Dict[str, Any]]],
    suite_c_cache: Dict[str, List[Dict[str, Any]]],
    do_rollout: bool = True,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    sa = evaluate_suite_a(model, suite_a_cache, do_rollout=do_rollout)
    _clear_mps(dev)
    sb = evaluate_suite_b(model, suite_b_cache, do_rollout=do_rollout)
    _clear_mps(dev)
    sc = evaluate_suite_c(model, suite_c_cache, do_rollout=do_rollout)
    _clear_mps(dev)
    return {
        "suite_a": sa,
        "suite_b": sb,
        "suite_c": sc,
    }


# ---------------------------------------------------------------------------
# C2-vs-B4 Pareto Frontier Sweeper (Eval-Time on Frozen Checkpoints)
# ---------------------------------------------------------------------------


def _eval_pareto_point(
    model: nn.Module,
    c2a_batches: List[Dict[str, Any]],
    c2b_batches: List[Dict[str, Any]],
    b4_stride_batches: List[Dict[str, Any]],
    b4_boundary_batches: List[Dict[str, Any]],
    do_rollout: bool = True,
) -> Dict[str, float]:
    c2a = evaluate_standard_split(model, c2a_batches, do_rollout=do_rollout)
    c2b = evaluate_standard_split(model, c2b_batches, do_rollout=do_rollout)
    b4s = evaluate_b4_split(model, b4_stride_batches)
    b4b = evaluate_b4_split(model, b4_boundary_batches)
    return {
        "c2a_exact": c2a["exact_frame"],
        "c2a_rollout": c2a.get("rollout_exact_frame", c2a["exact_frame"]),
        "c2b_exact": c2b["exact_frame"],
        "c2b_rollout": c2b.get("rollout_exact_frame", c2b["exact_frame"]),
        "b4_stride_rec_steps": b4s["recovery_steps"],
        "b4_stride_rec_steps_90": b4s["recovery_steps_90"],
        "b4_stride_post_acc": b4s["post_shift_acc"],
        "b4_stride_lag2_acc": b4s["lag2_acc"],
        "b4_boundary_rec_steps": b4b["recovery_steps"],
        "b4_boundary_rec_steps_90": b4b["recovery_steps_90"],
        "b4_boundary_post_acc": b4b["post_shift_acc"],
        "b4_boundary_lag1_acc": b4b["lag1_acc"],
    }


def sweep_m2b_pareto(
    model: nn.Module,
    c2a_batches: List[Dict[str, Any]],
    c2b_batches: List[Dict[str, Any]],
    b4_stride_batches: List[Dict[str, Any]],
    b4_boundary_batches: List[Dict[str, Any]],
    deltas: Sequence[float] = (0.05, 0.15, 0.35, 0.75, 1.5, 4.0),
    alpha_scales: Sequence[float] = (0.6, 0.85, 1.0),
    do_rollout: bool = False,
) -> List[Dict[str, float]]:
    """Sweep Huber `delta` and `alpha_scale` on frozen M2bHuberYaad checkpoint."""
    orig_delta = float(getattr(model, "delta", 0.5))
    orig_alpha = float(getattr(model, "alpha_scale", 1.0))
    points: List[Dict[str, float]] = []
    try:
        for delta in deltas:
            for alpha_scale in alpha_scales:
                if hasattr(model, "set_pareto_params"):
                    model.set_pareto_params(delta=float(delta), alpha_scale=float(alpha_scale))
                else:
                    setattr(model, "delta", float(delta))
                    setattr(model, "alpha_scale", float(alpha_scale))
                pt = _eval_pareto_point(
                    model, c2a_batches, c2b_batches, b4_stride_batches, b4_boundary_batches, do_rollout=do_rollout
                )
                pt["delta"] = float(delta)
                pt["alpha_scale"] = float(alpha_scale)
                points.append(pt)
    finally:
        if hasattr(model, "set_pareto_params"):
            model.set_pareto_params(delta=orig_delta, alpha_scale=orig_alpha)
        else:
            setattr(model, "delta", orig_delta)
            setattr(model, "alpha_scale", orig_alpha)
    return points


def sweep_m4_eyaa_pareto(
    model: nn.Module,
    c2a_batches: List[Dict[str, Any]],
    c2b_batches: List[Dict[str, Any]],
    b4_stride_batches: List[Dict[str, Any]],
    b4_boundary_batches: List[Dict[str, Any]],
    tau_curs: Optional[Sequence[float]] = None,
    tau_laws: Optional[Sequence[float]] = None,
    c_scales: Sequence[float] = (0.5, 1.0),
    do_rollout: bool = False,
) -> List[Dict[str, float]]:
    """Sweep `(tau_cur, tau_law, c_scale)` on frozen M4EYaadHybrid checkpoint.

    If `tau_curs`/`tau_laws` are omitted, calibrates sweep range around the model's
    observed in-distribution `e_pos` and negative `e_neg` energy scale.
    """
    orig_tau_cur = float(getattr(model, "tau_cur", 1.8))
    orig_tau_law = float(getattr(model, "tau_law", 1.0))
    orig_c_scale = float(getattr(model, "c_scale", 1.0))

    if tau_curs is None or tau_laws is None:
        # Calibrate automatically from observed clean vs glitch energies
        e_scale = orig_tau_cur if orig_tau_cur > 0 else 1.5
        try:
            with torch.enable_grad():
                out_diag = model(c2a_batches[0]["frames"], context_len=int(c2a_batches[0]["context_len"]), return_aux=True)
            diag = out_diag.get("diagnostics", {})
            e_pos = diag.get("e_pos", None)
            e_neg = diag.get("e_neg", None)
            if e_pos is not None and e_neg is not None:
                ep = float(e_pos.detach().mean().item()) if torch.is_tensor(e_pos) else float(e_pos)
                en = float(e_neg.detach().mean().item()) if torch.is_tensor(e_neg) else float(e_neg)
                if np.isfinite(ep) and np.isfinite(en) and en > ep * 1.05:
                    e_scale = 0.5 * (ep + en)
        except Exception:
            pass
        if tau_curs is None:
            tau_curs = tuple(round(e_scale * mult, 4) for mult in (0.35, 0.65, 0.9, 1.25, 1.8, 3.0))
        if tau_laws is None:
            tau_laws = tuple(round(e_scale * mult, 4) for mult in (0.4, 0.85, 1.5))

    points: List[Dict[str, float]] = []
    try:
        for c_sc in c_scales:
            for tc in tau_curs:
                for tl in tau_laws:
                    if hasattr(model, "set_pareto_params"):
                        model.set_pareto_params(tau_cur=float(tc), tau_law=float(tl), c_scale=float(c_sc))
                    else:
                        setattr(model, "tau_cur", float(tc))
                        setattr(model, "tau_law", float(tl))
                        if hasattr(model, "c_scale"):
                            setattr(model, "c_scale", float(c_sc))
                    pt = _eval_pareto_point(
                        model, c2a_batches, c2b_batches, b4_stride_batches, b4_boundary_batches, do_rollout=do_rollout
                    )
                    pt["tau_cur"] = float(tc)
                    pt["tau_law"] = float(tl)
                    pt["c_scale"] = float(c_sc)
                    points.append(pt)
    finally:
        if hasattr(model, "set_pareto_params"):
            model.set_pareto_params(tau_cur=orig_tau_cur, tau_law=orig_tau_law, c_scale=orig_c_scale)
        else:
            setattr(model, "tau_cur", orig_tau_cur)
            setattr(model, "tau_law", orig_tau_law)
            if hasattr(model, "c_scale"):
                setattr(model, "c_scale", orig_c_scale)
    return points


# ---------------------------------------------------------------------------
# M3 / M4 Representation Diagnostics: RankMe, Twin Cosine, Causal z*-Swap
# ---------------------------------------------------------------------------


def compute_rankme(x: torch.Tensor, eps: float = 1e-12) -> float:
    """RankMe effective rank (Garrido et al., ICML 2023) on [N, D] representations."""
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    x = x.detach().float().cpu()
    if x.shape[0] < 2 or x.shape[1] < 2:
        return 1.0
    x = x - x.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(x)
    except Exception:
        return 0.0
    s_sum = float(s.sum().item())
    if s_sum <= eps:
        return 1.0
    p = (s / s_sum).clamp(min=eps)
    entropy = -(p * torch.log(p)).sum().item()
    return float(math.exp(entropy))


def _extract_last_z(z_star: torch.Tensor) -> torch.Tensor:
    """Normalize z_star from [B, T_s, d_z] or [B, d_z] to per-episode final [B, d_z]."""
    if z_star.ndim == 3:
        return z_star[:, -1, :]
    if z_star.ndim == 2:
        return z_star
    return z_star.reshape(z_star.shape[0], -1)


def _extract_z_at_t(z_star: torch.Tensor, t_idx: int) -> torch.Tensor:
    if z_star.ndim == 3:
        idx = min(t_idx, z_star.shape[1] - 1)
        return z_star[:, idx, :]
    return z_star


def _causal_z_swap_eval(
    model: nn.Module,
    batch1: Dict[str, Any],
    batch2: Dict[str, Any],
) -> Dict[str, float]:
    """Causal z*-swap: condition batch1's current frame s_{K-1} on batch2's inferred rule z*_2.

    Matches episodes with identical motion direction (`dir1 == dir2`) and distinct strides
    on WRAP so the counterfactual target under `(rule2, dir1)` is 100% unambiguous even
    when direction is estimated separately from stride/boundary.
    """
    frames1: torch.Tensor = batch1["frames"]
    frames2: torch.Tensor = batch2["frames"]
    K = int(batch1["context_len"])
    meta1 = batch1["meta"]
    meta2 = batch2["meta"]
    B, _, L = frames1.shape

    with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
        out1 = model(frames1, context_len=K, return_aux=True)
        out2 = model(frames2, context_len=K, return_aux=True)

    diag1 = out1.get("diagnostics", {})
    diag2 = out2.get("diagnostics", {})
    if "z_star" not in diag1 or "z_star" not in diag2:
        return {"causal_z_swap_follow_rule2_acc": 0.0, "causal_z_swap_stay_rule1_acc": 0.0}

    z2_raw = diag2["z_star"].detach()

    # Use model's explicit decode_from_z hook from models_dynamic.py
    swapped_logits: Optional[torch.Tensor] = None
    if hasattr(model, "decode_from_z"):
        with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
            swapped_logits = model.decode_from_z(frames1, z2_raw).detach()
    elif hasattr(model, "decode_with_z"):
        with torch.no_grad():
            swapped_logits = model.decode_with_z(frames1, z2_raw)

    if swapped_logits is None:
        return {"causal_z_swap_follow_rule2_acc": float("nan"), "causal_z_swap_stay_rule1_acc": float("nan")}

    with torch.no_grad():
        if swapped_logits.ndim == 4:
            step_logits = swapped_logits[:, K - 1]  # [B, L, L]
        else:
            step_logits = swapped_logits
        _, pred_swap = predict_probs_and_tokens(model, step_logits, frames1[:, K - 1])
        pred_swap_np = pred_swap.cpu().numpy()
        frames1_np = frames1.cpu().numpy()

    follow_r2: List[float] = []
    stay_r1: List[float] = []
    for b in range(B):
        m1, m2 = meta1[b], meta2[b]
        # Require both WRAP and same direction at K-1, with distinct strides for crisp causal attribution
        if m1["boundary"] != "WRAP" or m2["boundary"] != "WRAP":
            continue
        if int(m1["dir0"]) != int(m2["dir0"]) or int(m1["stride"]) == int(m2["stride"]):
            continue
        p1_curr = int(m1["positions"][K - 1])
        w1 = int(m1["width"])
        alpha1 = m1["alphabet"]
        d_shared = int(m1["dir0"])
        p_cf, _ = step_state(p1_curr, d_shared, int(m2["stride"]), "WRAP", L, w1)
        f_rule2, _ = render_frame(p_cf, w1, L, alpha1[0], alpha1[1])
        f_rule1 = frames1_np[b, K]

        if np.array_equal(f_rule1, f_rule2):
            continue
        follow_r2.append(float(np.array_equal(pred_swap_np[b], f_rule2)))
        stay_r1.append(float(np.array_equal(pred_swap_np[b], f_rule1)))

    return {
        "causal_z_swap_follow_rule2_acc": float(np.mean(follow_r2)) if follow_r2 else 0.0,
        "causal_z_swap_stay_rule1_acc": float(np.mean(stay_r1)) if stay_r1 else 0.0,
        "causal_z_swap_n_pairs": float(len(follow_r2)),
    }


def evaluate_representation_diagnostics(
    model: nn.Module,
    device: torch.device,
    n_episodes: int = 128,
    batch_size: int = 32,
    seed: int = 40000,
) -> Dict[str, float]:
    """Compute RankMe(Z*), RankMe(H), cross-alphabet twin cos(z*_AB, z*_XY), and causal z*-swap."""
    model.eval()
    rng = np.random.default_rng(seed)

    z_ab_all: List[torch.Tensor] = []
    z_xy_all: List[torch.Tensor] = []
    h_all: List[torch.Tensor] = []
    e_pos_vals: List[float] = []
    e_neg_vals: List[float] = []

    remaining = n_episodes
    while remaining > 0:
        bs = min(batch_size, remaining)
        batch_ab = sample_batch(bs, split="id_AB", width_mode="mixed", rng=rng, device=device)
        batch_xy = make_alphabet_twins(batch_ab, target_alphabet=OOD_XY[0])
        K = int(batch_ab["context_len"])

        with torch.enable_grad() if _needs_grad_at_eval(model) else torch.no_grad():
            out_ab = model(batch_ab["frames"], context_len=K, return_aux=True)
            out_xy = model(batch_xy["frames"], context_len=K, return_aux=True)

        d_ab = out_ab.get("diagnostics", {})
        d_xy = out_xy.get("diagnostics", {})
        if "z_star" not in d_ab:
            return {}

        z_ab = _extract_z_at_t(d_ab["z_star"].detach(), K - 1)
        z_xy = _extract_z_at_t(d_xy["z_star"].detach(), K - 1)
        z_ab_all.append(z_ab.cpu())
        z_xy_all.append(z_xy.cpu())

        if "h_state" in d_ab and torch.is_tensor(d_ab["h_state"]):
            h_t = d_ab["h_state"].detach().cpu()
            # Pool across spatial positions for manageable SVD
            if h_t.ndim == 4:
                h_t = h_t[:, K - 1].mean(dim=1)  # [B, d]
            elif h_t.ndim == 3:
                h_t = h_t.mean(dim=1)
            h_all.append(h_t)

        for k_e, dst_list in (("e_pos", e_pos_vals), ("e_neg", e_neg_vals)):
            if k_e in d_ab and d_ab[k_e] is not None:
                v = d_ab[k_e]
                dst_list.append(float(v.detach().mean().item()) if torch.is_tensor(v) else float(v))

        remaining -= bs

    Z_ab = torch.cat(z_ab_all, dim=0)  # [N, d_z]
    Z_xy = torch.cat(z_xy_all, dim=0)  # [N, d_z]
    cos_sims = F.cosine_similarity(Z_ab.float(), Z_xy.float(), dim=-1)

    res: Dict[str, float] = {
        "rankme_z": compute_rankme(Z_ab),
        "rankme_z_xy": compute_rankme(Z_xy),
        "twin_cos_ab_xy": float(cos_sims.mean().item()),
        "twin_cos_ab_xy_std": float(cos_sims.std().item()),
    }
    if h_all:
        res["rankme_h"] = compute_rankme(torch.cat(h_all, dim=0))
    if e_pos_vals:
        res["e_pos_mean"] = float(np.mean(e_pos_vals))
    if e_neg_vals:
        res["e_neg_mean"] = float(np.mean(e_neg_vals))

    # Causal z*-swap on WRAP episodes in MPS-safe chunks of batch_size=16
    rng_swap = np.random.default_rng(seed + 999)
    follow_all: List[float] = []
    stay_all: List[float] = []
    for _ in range(6):
        b1 = sample_batch(16, split="ood_XY", width_mode="sparse", rng=rng_swap, device=device)
        b2 = sample_batch(16, split="ood_XY", width_mode="sparse", rng=rng_swap, device=device)
        sw = _causal_z_swap_eval(model, b1, b2)
        n_p = int(sw.get("causal_z_swap_n_pairs", 0.0))
        if n_p > 0:
            follow_all.extend([sw["causal_z_swap_follow_rule2_acc"]] * n_p)
            stay_all.extend([sw["causal_z_swap_stay_rule1_acc"]] * n_p)
        _clear_mps(device)
    res.update({
        "causal_z_swap_follow_rule2_acc": float(np.mean(follow_all)) if follow_all else 0.0,
        "causal_z_swap_stay_rule1_acc": float(np.mean(stay_all)) if stay_all else 0.0,
        "causal_z_swap_n_pairs": float(len(follow_all)),
    })
    return res


def measure_inference_latency_ms(
    model: nn.Module,
    batch: Dict[str, Any],
    n_warmup: int = 2,
    n_iters: int = 5,
) -> float:
    """Measure average forward latency in milliseconds on the model's device."""
    model.eval()
    frames = batch["frames"]
    K = int(batch["context_len"])
    is_mps = frames.device.type == "mps"
    is_cuda = frames.device.type == "cuda"
    ctx = torch.enable_grad if _needs_grad_at_eval(model) else torch.no_grad

    for _ in range(n_warmup):
        with ctx():
            _ = model(frames, context_len=K, return_aux=False)
    if is_mps:
        torch.mps.synchronize()
    elif is_cuda:
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        with ctx():
            _ = model(frames, context_len=K, return_aux=False)
    if is_mps:
        torch.mps.synchronize()
    elif is_cuda:
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0 / n_iters
    return float(dt)
