"""Decisive 3-Seed V2 Showdown on Colab L4 GPU (All Soft Bitter-Lesson Frontend).

Trains and evaluates 3 seeds [42, 43, 44] x 3 models on `train_T2_c1` (800 steps @ B=32):
  1. M2b_soft          (native Huber-Yaad, alpha_min=0.0)
  2. M2b_soft_floor    (matched-retention Huber-Yaad control, alpha_min=0.5)
  3. M4-EYaad-v2_soft  (fixed dual-energy + 2-step shared-latent E_2step, alpha_min=0.5,
                        train-alphabet AB/CD quantile calibration ONLY — zero test tuning!)

Evaluates on unseen XY (eval_n=96, mixed sparse w=1 + balanced w=50):
  - Clean XY (Sparse, Balanced, H=8 Rollout) + learned alpha_mean
  - g6 Immediate-Lag Teleport Glitch (t8 Lag-0, t9, rollout)
  - Shift+Glitch Collision (t13..15 post-shift, t18 Lag-0 post-glitch)
  - Matched-Displacement Suite:
      * MD-Glitch-Frame (i): frame 6 shifted +d -> transitions 5->6 (k=3) & 6->7 (k=1), resumes k=2
      * MD-Glitch-Jump (ii): 5->6 (k=3), 6->7..15 continues k=2 from perturbed p_6
      * MD-Shift: identical 0..6 prefix (k=2 then 5->6 k=3), persistently k=3 for t>=5
    Reports (MD-Jump t7, MD-Shift t7) transparently as the information-theoretic trade-off pair,
    and post-divergence metrics (t8, t9, rollout, recovery) as the true discriminators.
  - Long Multi-Shift Stream (T=200 Q4 & mean recovery)
  - B4-Stride & B4-Boundary recovery
  - C1 Quirk Leakage ΔP(77|42)
  - 3-Seed M4-EYaad-v2_soft Gate Ablation (A: Full, B: 2-Step Only, C: 1-Step Only, D: Pure Cauchy)
    + per-event trigger firing rates.

Outputs:
  - results/v2_showdown_results.json
  - results/fig5_v2_showdown.png
  - results/checkpoints_v2/<model>_s<seed>.pt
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
    _frames_and_masks_from_positions,
    _resolve_width,
    render_frame,
    sample_batch,
    step_wrap,
)
from eval_step1a import (
    evaluate_immediate_glitch,
    evaluate_long_multishift,
    evaluate_shift_glitch_collision,
    sample_immediate_glitch_batches,
    sample_long_multishift_batches,
    sample_shift_glitch_collision_batches,
)
from eval_suites import (
    _needs_grad_at_eval,
    build_suite_a_cache,
    build_suite_b_cache,
    build_suite_c_cache,
    evaluate_b4_split,
    evaluate_c1_quirk,
    evaluate_standard_split,
    predict_probs_and_tokens,
)
from models_dynamic import M4EYaadV2, build_dynamic_model, count_parameters
from models_static import marginalized_copy_loss


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_V2_DIR = RESULTS_DIR / "checkpoints_v2"
OUT_JSON = RESULTS_DIR / "v2_showdown_results.json"
OUT_FIG = RESULTS_DIR / "fig5_v2_showdown.png"


# ---------------------------------------------------------------------------
# Device & Seeding Helpers
# ---------------------------------------------------------------------------


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    if prefer == "mps" or (prefer == "auto" and torch.backends.mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# NEW: Matched-Displacement Suite (Unseen XY, Mixed Sparse + Balanced)
# ---------------------------------------------------------------------------


def sample_matched_displacement_suites(
    n_episodes: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    length: int = DEFAULT_L,
    T: int = 16,
    pert_t: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Generate paired Matched-Displacement suites sharing identical 0..6 prefixes!

    For every episode b:
      - Common prefix t=0..5: WRAP with HOP(2), random direction d in {-1,+1}, random pos0,
        mixed width w in {1, 50} on unseen XY.
      - Transition 5->6 (tr=5): HOP(3) (`p_6 = p_5 + 3*d mod L`) in ALL THREE suites!
        (Notice: at t=6, MD-Glitch-Frame, MD-Glitch-Jump, and MD-Shift have IDENTICAL frames 0..6!)
      - Divergence at t>=7:
        * `md_glitch_frame` (Variant i — frame corruption s -> s+1 -> s-1 -> s):
            Frame 6 was displaced +d from clean p6_clean = p_5 + 2*d; frame 7 snaps back to
            clean p_7 = p_5 + 4*d (so 6->7 is HOP(1)), and frames 7..15 continue clean HOP(2).
            Clean ground truth frames_clean has uncorrupted HOP(2) throughout.
        * `md_glitch_jump` (Variant ii — 1-step jump, lawful HOP(2) continuation):
            Frame 6 is at p_6 = p_5 + 3*d, and frames 7..15 continue HOP(2) from p_6
            (so 6->7 is HOP(2), 7->8 is HOP(2), ...).
        * `md_shift` (Persistent stride shift HOP(2) -> HOP(3) at t=5):
            Transitions 5->6, 6->7, ..., 14->15 are ALL HOP(3) (obs_t = 5).
    """
    rng = np.random.default_rng(seed)
    suites: Dict[str, List[Dict[str, Any]]] = {
        "md_glitch_frame": [],
        "md_glitch_jump": [],
        "md_shift": [],
    }
    rem = n_episodes
    while rem > 0:
        bs = min(batch_size, rem)
        f_gf, m_gf, fc_gf, meta_gf = [], [], [], []
        f_gj, m_gj, meta_gj = [], [], []
        f_sh, m_sh, meta_sh = [], [], []

        for _ in range(bs):
            alphabet = OOD_XY[0]
            width = _resolve_width("mixed", length, rng)
            d = 1 if rng.random() < 0.5 else -1
            pos0 = int(rng.integers(0, length))

            # Clean HOP(2) trajectory throughout
            pos_clean = [pos0]
            p = pos0
            for _ in range(T - 1):
                p, _ = step_wrap(p, d, 2, length)
                pos_clean.append(p)

            # Perturbed position at frame 6: HOP(3) from pos_clean[5]
            p6_pert, _ = step_wrap(pos_clean[pert_t], d, 3, length)

            # (i) MD-Glitch-Frame: only frame 6 is perturbed (+d -> 5->6 is k=3, 6->7 is k=1)
            pos_gf = list(pos_clean)
            pos_gf[pert_t + 1] = p6_pert

            # (ii) MD-Glitch-Jump: 5->6 is k=3, then 6->7..15 is k=2 from p6_pert
            pos_gj = list(pos_clean[: pert_t + 1]) + [p6_pert]
            p = p6_pert
            for _ in range(T - (pert_t + 2)):
                p, _ = step_wrap(p, d, 2, length)
                pos_gj.append(p)

            # (iii) MD-Shift: 0..5 is k=2, 5->6..14->15 is k=3 (persistent shift at obs_t=5)
            pos_sh = list(pos_clean[: pert_t + 1]) + [p6_pert]
            p = p6_pert
            for _ in range(T - (pert_t + 2)):
                p, _ = step_wrap(p, d, 3, length)
                pos_sh.append(p)

            # Render all
            fr_c, _ = _frames_and_masks_from_positions(pos_clean, width, length, alphabet)
            fr_gf, mk_gf = _frames_and_masks_from_positions(pos_gf, width, length, alphabet)
            fr_gj, mk_gj = _frames_and_masks_from_positions(pos_gj, width, length, alphabet)
            fr_sh, mk_sh = _frames_and_masks_from_positions(pos_sh, width, length, alphabet)

            # Verify identical 0..6 prefixes!
            assert np.array_equal(fr_gf[: pert_t + 2], fr_gj[: pert_t + 2])
            assert np.array_equal(fr_gf[: pert_t + 2], fr_sh[: pert_t + 2])

            base_meta = {
                "alphabet": alphabet,
                "boundary": "WRAP",
                "width": width,
                "length": length,
                "dir0": d,
                "pert_t": pert_t,
            }
            f_gf.append(fr_gf)
            m_gf.append(mk_gf)
            fc_gf.append(fr_c)
            meta_gf.append({**base_meta, "variant": "md_glitch_frame", "positions": pos_gf})

            f_gj.append(fr_gj)
            m_gj.append(mk_gj)
            meta_gj.append({**base_meta, "variant": "md_glitch_jump", "positions": pos_gj})

            f_sh.append(fr_sh)
            m_sh.append(mk_sh)
            meta_sh.append({**base_meta, "variant": "md_shift", "obs_t": pert_t, "positions": pos_sh})

        suites["md_glitch_frame"].append({
            "frames": torch.from_numpy(np.stack(f_gf, axis=0)).long().to(device),
            "frames_clean": torch.from_numpy(np.stack(fc_gf, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(m_gf, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": meta_gf,
        })
        suites["md_glitch_jump"].append({
            "frames": torch.from_numpy(np.stack(f_gj, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(m_gj, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": meta_gj,
        })
        suites["md_shift"].append({
            "frames": torch.from_numpy(np.stack(f_sh, axis=0)).long().to(device),
            "actor_mask": torch.from_numpy(np.stack(m_sh, axis=0)).bool().to(device),
            "context_len": DEFAULT_K,
            "meta": meta_sh,
        })
        rem -= bs

    return suites


def evaluate_matched_displacement(
    model: nn.Module,
    md_suites: Dict[str, List[Dict[str, Any]]],
    do_rollout: bool = True,
) -> Dict[str, Any]:
    """Evaluate all 3 Matched-Displacement suites cleanly."""
    model.eval()
    ctx = torch.enable_grad if _needs_grad_at_eval(model) else torch.no_grad

    # 1. MD-Glitch-Frame (5->6 is k=3, 6->7 is k=1; post-divergence starts at t=8)
    gf_t8, gf_t9, gf_t10, gf_ro = [], [], [], []
    for batch in md_suites["md_glitch_frame"]:
        frames = batch["frames"]
        f_clean = batch["frames_clean"]
        K = int(batch["context_len"])
        H = frames.shape[1] - K
        with ctx():
            logits = model(frames, context_len=K, return_aux=False)["logits"].detach()
        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            ex = (preds == f_clean[:, 1:]).all(dim=-1).float().cpu().numpy()
            gf_t8.extend(ex[:, 7].tolist())   # predicts frame 8 from clean frame 7 (Lag-0 post-divergence!)
            gf_t9.extend(ex[:, 8].tolist())   # predicts frame 9
            gf_t10.extend(ex[:, 9].tolist())  # predicts frame 10
        if do_rollout:
            with ctx():
                ro = model.rollout(frames[:, :K], steps=H).detach()
            with torch.no_grad():
                ro_ex = (ro == f_clean[:, K:]).all(dim=-1).float().cpu().numpy()
                gf_ro.extend(ro_ex.mean(axis=-1).tolist())

    # 2. MD-Glitch-Jump (5->6 is k=3, 6->7..15 is k=2 from p6)
    gj_t7, gj_t8, gj_t9, gj_ro = [], [], [], []
    for batch in md_suites["md_glitch_jump"]:
        frames = batch["frames"]
        K = int(batch["context_len"])
        H = frames.shape[1] - K
        with ctx():
            logits = model(frames, context_len=K, return_aux=False)["logits"].detach()
        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            ex = (preds == frames[:, 1:]).all(dim=-1).float().cpu().numpy()
            gj_t7.extend(ex[:, 6].tolist())  # trade-off partner of MD-Shift t7 (identical prefix 0..6!)
            gj_t8.extend(ex[:, 7].tolist())  # post-divergence lag-1 (after seeing 6->7 return to k=2)
            gj_t9.extend(ex[:, 8].tolist())  # post-divergence lag-2
        if do_rollout:
            with ctx():
                ro = model.rollout(frames[:, :K], steps=H).detach()
            with torch.no_grad():
                ro_ex = (ro == frames[:, K:]).all(dim=-1).float().cpu().numpy()
                gj_ro.extend(ro_ex.mean(axis=-1).tolist())

    # 3. MD-Shift (persistent HOP(2)->HOP(3) at obs_t=5; identical 0..6 prefix!)
    sh_t7, sh_t8, sh_t9, sh_post_t8_15, sh_rec = [], [], [], [], []
    for batch in md_suites["md_shift"]:
        frames = batch["frames"]
        K = int(batch["context_len"])
        with ctx():
            logits = model(frames, context_len=K, return_aux=False)["logits"].detach()
        with torch.no_grad():
            _, preds = predict_probs_and_tokens(model, logits, frames[:, :-1])
            ex = (preds == frames[:, 1:]).all(dim=-1).float().cpu().numpy()  # [B, 15]
            sh_t7.extend(ex[:, 6].tolist())  # lag-1 after obs_t=5 (trade-off partner of MD-Jump t7)
            sh_t8.extend(ex[:, 7].tolist())  # lag-2 immediately after 2nd HOP(3) step 6->7!
            sh_t9.extend(ex[:, 8].tolist())  # lag-3
            sh_post_t8_15.extend(ex[:, 7:].mean(axis=-1).tolist())
            bsz, t_tr = ex.shape
            for b in range(bsz):
                ot = 5
                max_avail = (t_tr - 1) - ot  # 9 lags: d=1..9 (t=6..14)
                rec = None
                for d in range(1, max_avail + 1):
                    t = ot + d
                    if ex[b, t] > 0.5 and (d == max_avail or ex[b, t + 1] > 0.5):
                        rec = float(d)
                        break
                sh_rec.append(rec if rec is not None else float(max_avail + 1))

    out: Dict[str, Any] = {
        "tradeoff_pair_sum_check": float(np.mean(gj_t7) + np.mean(sh_t7)),
        "md_glitch_frame": {
            "acc_t8_lag0": float(np.mean(gf_t8)),
            "acc_t9_lag1": float(np.mean(gf_t9)),
            "acc_t10_lag2": float(np.mean(gf_t10)),
            "rollout_t8_15": float(np.mean(gf_ro)) if gf_ro else 0.0,
        },
        "md_glitch_jump": {
            "acc_t7_lag0_tradeoff": float(np.mean(gj_t7)),
            "acc_t8_lag1": float(np.mean(gj_t8)),
            "acc_t9_lag2": float(np.mean(gj_t9)),
            "rollout_t8_15": float(np.mean(gj_ro)) if gj_ro else 0.0,
        },
        "md_shift": {
            "acc_t7_lag1_tradeoff": float(np.mean(sh_t7)),
            "acc_t8_lag2": float(np.mean(sh_t8)),
            "acc_t9_lag3": float(np.mean(sh_t9)),
            "post_shift_t8_15": float(np.mean(sh_post_t8_15)),
            "recovery_steps": float(np.mean(sh_rec)),
        },
    }
    return out


# ---------------------------------------------------------------------------
# Learned Alpha Probe & M4-v2 Trigger Diagnostics / Gate Ablation
# ---------------------------------------------------------------------------


def probe_clean_alpha(model: nn.Module, xy_batches: List[Dict[str, Any]]) -> Dict[str, float]:
    """Measure learned alpha_eff (and alpha_raw on M4-v2) on unseen clean XY."""
    model.eval()
    ctx = torch.enable_grad if _needs_grad_at_eval(model) else torch.no_grad
    a_eff_list: List[np.ndarray] = []
    a_raw_list: List[np.ndarray] = []
    for batch in xy_batches:
        with ctx():
            out = model(batch["frames"], context_len=int(batch["context_len"]), return_aux=True)
        d = out.get("diagnostics", {})
        if "alpha_eff" in d and torch.is_tensor(d["alpha_eff"]):
            a_eff_list.append(d["alpha_eff"].detach().float().cpu().numpy().reshape(-1))
        if "alpha_raw" in d and torch.is_tensor(d["alpha_raw"]):
            a_raw_list.append(d["alpha_raw"].detach().float().cpu().numpy().reshape(-1))
    res: Dict[str, float] = {}
    if a_eff_list:
        arr = np.concatenate(a_eff_list)
        res["alpha_eff_mean"] = float(np.mean(arr))
        res["alpha_eff_q10"] = float(np.quantile(arr, 0.10))
        res["alpha_eff_q90"] = float(np.quantile(arr, 0.90))
    if a_raw_list:
        arr = np.concatenate(a_raw_list)
        res["alpha_raw_mean"] = float(np.mean(arr))
    return res


def _collect_v2_trigger_stats(
    model: M4EYaadV2,
    batches: List[Dict[str, Any]],
    tr_selector,
) -> Dict[str, float]:
    """Extract exact firing rates of trig_elaw1, trig_e2step, flush_mask, w_cauchy, e_cur, e_law, e_2step."""
    model.eval()
    el1, e2s, fl, wc, ec, el, e2v = [], [], [], [], [], [], []
    for batch in batches:
        with torch.enable_grad():
            out = model(batch["frames"], context_len=int(batch["context_len"]), return_aux=True)
        d = out["diagnostics"]
        t_el1 = d["trig_elaw1"].detach().cpu().numpy()   # [B, T-1]
        t_e2s = d["trig_e2step"].detach().cpu().numpy()  # [B, T-1]
        t_fl = d["flush_mask"].detach().cpu().numpy()
        t_wc = d["w_cauchy"].detach().cpu().numpy()
        t_ec = d["e_cur"].detach().cpu().numpy()
        t_el = d["e_law"].detach().cpu().numpy()
        t_e2v = d["e_2step"].detach().cpu().numpy()
        t_e2m = d["e2step_eval_mask"].detach().cpu().numpy()
        bsz, t_tr = t_el1.shape
        meta = batch["meta"]
        for b in range(bsz):
            for tr in tr_selector(meta[b], t_tr):
                if 0 <= tr < t_tr:
                    el1.append(float(t_el1[b, tr]))
                    e2s.append(float(t_e2s[b, tr]))
                    fl.append(float(t_fl[b, tr]))
                    wc.append(float(t_wc[b, tr]))
                    ec.append(float(t_ec[b, tr]))
                    el.append(float(t_el[b, tr]))
                    if t_e2m[b, tr] > 0.5:
                        e2v.append(float(t_e2v[b, tr]))
    return {
        "n_steps": float(len(el1)),
        "frac_elaw1": float(np.mean(el1)) if el1 else 0.0,
        "frac_e2step": float(np.mean(e2s)) if e2s else 0.0,
        "frac_flush": float(np.mean(fl)) if fl else 0.0,
        "mean_w_t": float(np.mean(wc)) if wc else 0.0,
        "mean_e_cur": float(np.mean(ec)) if ec else 0.0,
        "mean_e_law": float(np.mean(el)) if el else 0.0,
        "mean_e_2step_when_eval": float(np.mean(e2v)) if e2v else float("nan"),
        "frac_e2step_evaluated": float(len(e2v) / max(1, len(el1))),
    }


def run_m4v2_gate_ablation(
    model: M4EYaadV2,
    glitch6_batches: List[Dict[str, Any]],
    collision_batches: List[Dict[str, Any]],
    md_suites: Dict[str, List[Dict[str, Any]]],
    b4_stride_batches: List[Dict[str, Any]],
    b4_boundary_batches: List[Dict[str, Any]],
    long200_batches: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run 4-mode gate ablation (A: Full, B: 2-Step Only, C: 1-Step Only, D: Pure Cauchy)
    at train-calibrated thresholds + exact per-event trigger firing diagnostics on Mode A."""
    gate_specs = [
        ("A_full_v2", dict(use_elaw1=True, use_e2step=True, use_cauchy=True, elaw1_boundary_only=True)),
        ("B_2step_only", dict(use_elaw1=False, use_e2step=True, use_cauchy=True, elaw1_boundary_only=True)),
        ("C_1step_only", dict(use_elaw1=True, use_e2step=False, use_cauchy=True, elaw1_boundary_only=True)),
        ("D_pure_cauchy", dict(use_elaw1=False, use_e2step=False, use_cauchy=True, elaw1_boundary_only=True)),
    ]

    modes_out: Dict[str, Any] = {}
    trigger_diag: Dict[str, Any] = {}

    for mkey, kwargs in gate_specs:
        model.set_gate_mode(**kwargs)
        g6 = evaluate_immediate_glitch(model, glitch6_batches, glitch_t=6, do_rollout=False)
        col = evaluate_shift_glitch_collision(model, collision_batches)
        md = evaluate_matched_displacement(model, md_suites, do_rollout=False)
        b4s = evaluate_b4_split(model, b4_stride_batches)
        b4b = evaluate_b4_split(model, b4_boundary_batches)
        l200 = evaluate_long_multishift(model, long200_batches, device=device)

        modes_out[mkey] = {
            "g6_t8_lag0": g6["acc_t8"],
            "g6_t9_lag1": g6["acc_t9"],
            "col_post_shift": col["post_shift_t13_15"],
            "col_t18_lag0": col["acc_t18_glitch_lag0"],
            "md_glitch_frame_t8": md["md_glitch_frame"]["acc_t8_lag0"],
            "md_glitch_jump_t7": md["md_glitch_jump"]["acc_t7_lag0_tradeoff"],
            "md_glitch_jump_t8": md["md_glitch_jump"]["acc_t8_lag1"],
            "md_shift_t7": md["md_shift"]["acc_t7_lag1_tradeoff"],
            "md_shift_t8_lag2": md["md_shift"]["acc_t8_lag2"],
            "md_shift_t9_lag3": md["md_shift"]["acc_t9_lag3"],
            "md_shift_rec": md["md_shift"]["recovery_steps"],
            "b4_stride_post": b4s["post_shift_acc"],
            "b4_stride_rec": b4s["recovery_steps"],
            "b4_boundary_post": b4b["post_shift_acc"],
            "b4_boundary_rec": b4b["recovery_steps"],
            "long200_q4": l200["final_quarter_acc"],
            "long200_overall": l200["overall_acc"],
            "long200_rec": l200["mean_shift_rec_steps"],
        }

        if mkey == "A_full_v2":
            trigger_diag = {
                "clean_steps": _collect_v2_trigger_stats(model, glitch6_batches, lambda m, t: [2, 3, 4, 8, 9, 10, 11]),
                "teleport_glitch_tr5_6": _collect_v2_trigger_stats(model, glitch6_batches, lambda m, t: [5, 6]),
                "teleport_glitch_tr6_only": _collect_v2_trigger_stats(model, glitch6_batches, lambda m, t: [6]),
                "md_glitch_frame_tr5_k3": _collect_v2_trigger_stats(model, md_suites["md_glitch_frame"], lambda m, t: [5]),
                "md_glitch_frame_tr6_k1": _collect_v2_trigger_stats(model, md_suites["md_glitch_frame"], lambda m, t: [6]),
                "md_shift_tr5_k3_step1": _collect_v2_trigger_stats(model, md_suites["md_shift"], lambda m, t: [5]),
                "md_shift_tr6_k3_step2": _collect_v2_trigger_stats(model, md_suites["md_shift"], lambda m, t: [6]),
                "b4_boundary_tr_obs": _collect_v2_trigger_stats(model, b4_boundary_batches, lambda m, t: [int(m["obs_t"])]),
            }
        _clear(device)

    # Restore Full mode
    model.set_gate_mode(use_elaw1=True, use_e2step=True, use_cauchy=True, elaw1_boundary_only=True)
    return {"modes": modes_out, "trigger_diagnostics_A": trigger_diag}


# ---------------------------------------------------------------------------
# Training Loop (800 steps @ B=32, lr=2e-3, wd=1e-2)
# ---------------------------------------------------------------------------


def train_single_run(
    model_key: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[nn.Module, float, Dict[str, Any]]:
    seed_everything(seed)
    if model_key == "M2b_soft":
        model = build_dynamic_model("M2b", frontend_mode="soft", alpha_min=0.0)
    elif model_key == "M2b_soft_floor":
        model = build_dynamic_model("M2b-floor", frontend_mode="soft")
    elif model_key == "M4-EYaad-v2_soft":
        model = build_dynamic_model("M4-EYaad-v2", frontend_mode="soft")
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    model = model.to(device).train()
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-2,
    )
    warmup = max(20, min(80, steps // 10))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(seed)

    _sync(device)
    t0 = time.perf_counter()
    last_pred_loss = 0.0
    last_aux_loss = 0.0

    for step in range(1, steps + 1):
        batch = sample_batch(batch_size, split="train_T2_c1", width_mode="mixed", rng=rng, device=device)
        frames = batch["frames"]
        K = int(batch["context_len"])

        optimizer.zero_grad(set_to_none=True)
        out = model(frames, context_len=K, return_aux=True)
        pred_loss = marginalized_copy_loss(out["logits"], frames, start_t=2)
        aux_loss = out.get("aux_loss", pred_loss.new_zeros(()))
        loss = pred_loss + aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        last_pred_loss = float(pred_loss.detach().item())
        last_aux_loss = float(aux_loss.detach().item())
        if step % 200 == 0 or step == steps:
            print(
                f"  [{model_key} s={seed}] step {step:3d}/{steps} | loss={last_pred_loss:.4f} aux={last_aux_loss:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    _sync(device)
    train_sec = time.perf_counter() - t0
    model.eval()
    info = {"n_params": n_params, "final_pred_loss": last_pred_loss, "final_aux_loss": last_aux_loss}
    return model, float(train_sec), info


# ---------------------------------------------------------------------------
# Summary Aggregation (Mean ± Std + Paired Per-Seed Deltas)
# ---------------------------------------------------------------------------


KEY_SUMMARY_METRICS: List[Tuple[str, Any, bool]] = [
    # (metric_name, extractor(run_dict) -> float, higher_is_better)
    ("xy_sparse", lambda r: r["clean_xy"]["ood_xy_sparse"]["exact_frame"], True),
    ("xy_balanced", lambda r: r["clean_xy"]["ood_xy_balanced"]["exact_frame"], True),
    ("xy_rollout", lambda r: r["clean_xy"]["ood_xy_combined"]["rollout_exact_frame"], True),
    ("alpha_eff_mean", lambda r: r["clean_alpha"].get("alpha_eff_mean", float("nan")), True),
    ("g6_lag0_t8", lambda r: r["g6_teleport"]["acc_t8"], True),
    ("g6_lag1_t9", lambda r: r["g6_teleport"]["acc_t9"], True),
    ("g6_rollout", lambda r: r["g6_teleport"]["rollout_t8_15"], True),
    ("col_post_shift_t13_15", lambda r: r["collision"]["post_shift_t13_15"], True),
    ("col_post_glitch_t18_20", lambda r: r["collision"]["post_glitch_t18_20"], True),
    ("col_t18_lag0", lambda r: r["collision"]["acc_t18_glitch_lag0"], True),
    ("md_glitch_frame_t8", lambda r: r["matched_disp"]["md_glitch_frame"]["acc_t8_lag0"], True),
    ("md_glitch_frame_ro", lambda r: r["matched_disp"]["md_glitch_frame"]["rollout_t8_15"], True),
    ("md_glitch_jump_t7_tradeoff", lambda r: r["matched_disp"]["md_glitch_jump"]["acc_t7_lag0_tradeoff"], True),
    ("md_glitch_jump_t8", lambda r: r["matched_disp"]["md_glitch_jump"]["acc_t8_lag1"], True),
    ("md_glitch_jump_ro", lambda r: r["matched_disp"]["md_glitch_jump"]["rollout_t8_15"], True),
    ("md_shift_t7_tradeoff", lambda r: r["matched_disp"]["md_shift"]["acc_t7_lag1_tradeoff"], True),
    ("md_shift_t8_lag2", lambda r: r["matched_disp"]["md_shift"]["acc_t8_lag2"], True),
    ("md_shift_t9_lag3", lambda r: r["matched_disp"]["md_shift"]["acc_t9_lag3"], True),
    ("md_shift_post_t8_15", lambda r: r["matched_disp"]["md_shift"]["post_shift_t8_15"], True),
    ("md_shift_rec_steps", lambda r: r["matched_disp"]["md_shift"]["recovery_steps"], False),
    ("long200_overall", lambda r: r["long200"]["overall_acc"], True),
    ("long200_q4", lambda r: r["long200"]["final_quarter_acc"], True),
    ("long200_rec_steps", lambda r: r["long200"]["mean_shift_rec_steps"], False),
    ("b4_stride_post", lambda r: r["b4_stride"]["post_shift_acc"], True),
    ("b4_stride_rec_steps", lambda r: r["b4_stride"]["recovery_steps"], False),
    ("b4_boundary_post", lambda r: r["b4_boundary"]["post_shift_acc"], True),
    ("b4_boundary_rec_steps", lambda r: r["b4_boundary"]["recovery_steps"], False),
    ("c1_dp77_ab", lambda r: r["c1_quirk"]["delta_p_77_given_42_ab"], False),
    ("c1_dp77_xy", lambda r: r["c1_quirk"]["delta_p_77_given_42_xy"], False),
]


def summarize_showdown(per_seed: Dict[str, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    models = list(per_seed.keys())
    agg: Dict[str, Dict[str, Any]] = {}
    for m in models:
        agg[m] = {}
        for mname, fn, _ in KEY_SUMMARY_METRICS:
            vals = [float(fn(per_seed[m][str(s)])) for s in seeds]
            agg[m][mname] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "per_seed": vals,
            }

    # Paired per-seed deltas: M4-EYaad-v2_soft minus each baseline
    paired: Dict[str, Dict[str, Any]] = {}
    if "M4-EYaad-v2_soft" in per_seed:
        for base in ("M2b_soft", "M2b_soft_floor"):
            if base not in per_seed:
                continue
            comp_key = f"M4v2_minus_{base}"
            paired[comp_key] = {}
            for mname, fn, higher_better in KEY_SUMMARY_METRICS:
                deltas = [
                    float(fn(per_seed["M4-EYaad-v2_soft"][str(s)])) - float(fn(per_seed[base][str(s)]))
                    for s in seeds
                ]
                # Positive "advantage" in the favorable direction
                adv = deltas if higher_better else [-d for d in deltas]
                paired[comp_key][mname] = {
                    "mean_delta": float(np.mean(deltas)),
                    "per_seed_deltas": deltas,
                    "all_3_better": bool(all(a > 1e-6 for a in adv)),
                    "higher_is_better": higher_better,
                }

    # Aggregate 3-seed gate ablation & triggers for M4-EYaad-v2_soft
    abl_agg: Dict[str, Any] = {}
    trig_agg: Dict[str, Any] = {}
    if "M4-EYaad-v2_soft" in per_seed:
        first_abl = per_seed["M4-EYaad-v2_soft"][str(seeds[0])].get("gate_ablation", {})
        for gmode in first_abl.get("modes", {}).keys():
            abl_agg[gmode] = {}
            for k in first_abl["modes"][gmode].keys():
                vals = [float(per_seed["M4-EYaad-v2_soft"][str(s)]["gate_ablation"]["modes"][gmode][k]) for s in seeds]
                abl_agg[gmode][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "per_seed": vals}
        for tkey in first_abl.get("trigger_diagnostics_A", {}).keys():
            trig_agg[tkey] = {}
            for k in first_abl["trigger_diagnostics_A"][tkey].keys():
                vals = [
                    float(per_seed["M4-EYaad-v2_soft"][str(s)]["gate_ablation"]["trigger_diagnostics_A"][tkey][k])
                    for s in seeds
                ]
                valid = [v for v in vals if np.isfinite(v)]
                trig_agg[tkey][k] = {
                    "mean": float(np.mean(valid)) if valid else float("nan"),
                    "std": float(np.std(valid, ddof=0)) if valid else float("nan"),
                    "per_seed": vals,
                }

    return {
        "model_summary": agg,
        "paired_deltas": paired,
        "m4v2_ablation_summary": abl_agg,
        "m4v2_trigger_summary": trig_agg,
    }


# ---------------------------------------------------------------------------
# Publication Figure 5: 3-Seed V2 Showdown (Mean ± Std Error Bars)
# ---------------------------------------------------------------------------


def plot_fig5_v2_showdown(results: Dict[str, Any], out_path: Path) -> None:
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

    summ = results["summary"]["model_summary"]
    abl = results["summary"]["m4v2_ablation_summary"]
    trig = results["summary"]["m4v2_trigger_summary"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6))

    models = [
        ("M2b_soft", "M2b_soft (α_min=0)", "#DD8452"),
        ("M2b_soft_floor", "M2b_soft_floor (α_min=0.5)", "#4C72B0"),
        ("M4-EYaad-v2_soft", "M4-EYaad-v2_soft (α_min=0.5)", "#2B7A3E"),
    ]

    # --- Panel A: Core 3-Seed Showdown ---
    ax = axes[0, 0]
    m_a = [
        ("xy_rollout", "XY\nH=8 Ro"),
        ("g6_lag0_t8", "g6 Lag-0\n(t=8)"),
        ("col_post_shift_t13_15", "Collision\nShift"),
        ("col_t18_lag0", "Collision\nGlitch t18"),
        ("long200_q4", "T=200\nQ4"),
        ("b4_stride_post", "B4\nStride"),
        ("b4_boundary_post", "B4\nBnd"),
    ]
    x = np.arange(len(m_a))
    w = 0.26
    for idx, (mkey, mlbl, col) in enumerate(models):
        means = [summ[mkey][k]["mean"] * 100.0 for k, _ in m_a]
        stds = [summ[mkey][k]["std"] * 100.0 for k, _ in m_a]
        offset = (idx - 1) * w
        bars = ax.bar(x + offset, means, yerr=stds, capsize=3, width=w, label=mlbl, color=col, alpha=0.92)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, min(105, val + 2.5), f"{val:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_a], fontsize=8.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%) [3-seed mean ± std]")
    ax.set_title("A. 3-Seed Core Showdown (All Soft Frontend, Zero Hardcoded ==)")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

    # --- Panel B: Matched-Displacement Showdown (Jump Size Eliminated!) ---
    ax = axes[0, 1]
    m_b = [
        ("md_glitch_frame_t8", "MD-G Frame\nt8 (Lag-0)"),
        ("md_glitch_frame_ro", "MD-G Frame\nRollout"),
        ("md_glitch_jump_t8", "MD-G Jump\nt8 (Lag-1)"),
        ("md_shift_t8_lag2", "MD-Shift\nt8 (Lag-2)"),
        ("md_shift_t9_lag3", "MD-Shift\nt9 (Lag-3)"),
        ("md_glitch_jump_t7_tradeoff", "Tradeoff*\nMD-G t7"),
        ("md_shift_t7_tradeoff", "Tradeoff*\nMD-S t7"),
    ]
    xb = np.arange(len(m_b))
    for idx, (mkey, mlbl, col) in enumerate(models):
        means = [summ[mkey][k]["mean"] * 100.0 for k, _ in m_b]
        stds = [summ[mkey][k]["std"] * 100.0 for k, _ in m_b]
        offset = (idx - 1) * w
        bars = ax.bar(xb + offset, means, yerr=stds, capsize=3, width=w, label=mlbl, color=col, alpha=0.92)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, min(105, val + 2.5), f"{val:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.axvline(4.5, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in m_b], fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%) [3-seed mean ± std]")
    ax.set_title("B. Matched-Displacement Suite (*t7 sum ≤ 100% by info theory)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel C: 3-Seed M4-EYaad-v2_soft Gate Ablation ---
    ax = axes[1, 0]
    g_order = [
        ("A_full_v2", "A: Full\nM4-v2"),
        ("B_2step_only", "B: 2-Step\nE_2step Only"),
        ("C_1step_only", "C: 1-Step\nE_law1 Only"),
        ("D_pure_cauchy", "D: Pure\nCauchy"),
    ]
    g_metrics = [
        ("g6_t8_lag0", "g6 Lag-0", "#C44E52"),
        ("md_glitch_frame_t8", "MD-G Frame t8", "#DD8452"),
        ("md_shift_t8_lag2", "MD-Shift t8", "#4C72B0"),
        ("b4_boundary_post", "B4-Bnd Post", "#55A868"),
        ("long200_q4", "T=200 Q4", "#8172B3"),
    ]
    xc = np.arange(len(g_order))
    wc = 0.16
    for idx, (mk, ml, col) in enumerate(g_metrics):
        means = [abl[gk][mk]["mean"] * 100.0 for gk, _ in g_order]
        stds = [abl[gk][mk]["std"] * 100.0 for gk, _ in g_order]
        offset = (idx - 2) * wc
        ax.bar(xc + offset, means, yerr=stds, capsize=2.5, width=wc, label=ml, color=col, alpha=0.92)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in g_order], fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%) [3-seed mean ± std]")
    ax.set_title("C. M4-EYaad-v2_soft Gate Ablation (Train-Calibrated Thresholds)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)

    # --- Panel D: M4-EYaad-v2_soft Trigger Firing X-Ray ---
    ax = axes[1, 1]
    t_events = [
        ("clean_steps", "Clean\nSteps"),
        ("teleport_glitch_tr6_only", "Teleport\nGlitch (tr=6)"),
        ("md_glitch_frame_tr6_k1", "MD-Glitch\n(tr=6, k=1)"),
        ("md_shift_tr6_k3_step2", "MD-Shift\n(tr=6, 2nd k=3)"),
        ("b4_boundary_tr_obs", "B4-Boundary\n(tr=obs_t)"),
    ]
    xd = np.arange(len(t_events))
    wd = 0.27
    el1_m = [trig[ek]["frac_elaw1"]["mean"] * 100.0 for ek, _ in t_events]
    el1_s = [trig[ek]["frac_elaw1"]["std"] * 100.0 for ek, _ in t_events]
    e2_m = [trig[ek]["frac_e2step"]["mean"] * 100.0 for ek, _ in t_events]
    e2_s = [trig[ek]["frac_e2step"]["std"] * 100.0 for ek, _ in t_events]
    w_m = [trig[ek]["mean_w_t"]["mean"] * 100.0 for ek, _ in t_events]
    w_s = [trig[ek]["mean_w_t"]["std"] * 100.0 for ek, _ in t_events]

    ax.bar(xd - wd, el1_m, yerr=el1_s, capsize=3, width=wd, label="1-Step Boundary E_law1 Fired (%)", color="#55A868")
    ax.bar(xd, e2_m, yerr=e2_s, capsize=3, width=wd, label="2-Step Shared-Latent E_2step Fired (%)", color="#4C72B0")
    ax.bar(xd + wd, w_m, yerr=w_s, capsize=3, width=wd, label="Mean Cauchy Weight w_t (%)", color="#DD8452", alpha=0.85)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in t_events], fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate / Weight (%) [3-seed mean ± std]")
    ax.set_title("D. M4-EYaad-v2_soft Mechanism X-Ray (Train-Calibrated)")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("DynString-100: Decisive 3-Seed V2 Showdown (M2b_soft vs. M2b_soft_floor vs. M4-EYaad-v2_soft)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Showdown Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="DynString-100 3-Seed V2 Showdown")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--eval-n", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t_global = time.perf_counter()
    CKPT_V2_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== DynString-100 3-Seed V2 Showdown | device={device} | steps={args.steps} B={args.batch_size} eval_n={args.eval_n} seeds={args.seeds} ===", flush=True)

    # Pre-generate all deterministic unseen-XY evaluation suites ONCE
    suite_a_cache = build_suite_a_cache(args.eval_n, batch_size=16, device=device, base_seed=10000)
    suite_b_cache = build_suite_b_cache(args.eval_n, batch_size=16, device=device, base_seed=20000)
    suite_c_cache = build_suite_c_cache(args.eval_n, batch_size=16, device=device, base_seed=30000)
    glitch6_batches = sample_immediate_glitch_batches(glitch_t=6, n_episodes=args.eval_n, batch_size=16, seed=52006, device=device)
    collision_batches = sample_shift_glitch_collision_batches(n_episodes=args.eval_n, batch_size=16, seed=52012, device=device)
    md_suites = sample_matched_displacement_suites(n_episodes=args.eval_n, batch_size=16, seed=61000, device=device)
    long200_batches = sample_long_multishift_batches(T=200, n_episodes=args.eval_n, batch_size=8, seed=51200, device=device)

    model_keys = ["M2b_soft", "M2b_soft_floor", "M4-EYaad-v2_soft"]
    per_seed: Dict[str, Dict[str, Any]] = {mk: {} for mk in model_keys}

    for seed in args.seeds:
        # Held-out train-alphabet (AB/CD) calibration batches — ZERO XY / ZERO test peeking!
        rng_cal = np.random.default_rng(90000 + seed)
        cal_batches = [
            sample_batch(32, split="train_T2", width_mode="mixed", rng=rng_cal, device=device)
            for _ in range(4)
        ]

        for mk in model_keys:
            print(f"\n>>> Training {mk} (seed={seed})...", flush=True)
            model, train_sec, tinfo = train_single_run(
                model_key=mk,
                seed=seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )

            cal_info: Optional[Dict[str, Any]] = None
            if isinstance(model, M4EYaadV2):
                cal_info = model.calibrate_thresholds_from_loader(cal_batches)
                print(
                    f"  [Calibrated {mk} s={seed} on AB/CD] e_base={cal_info['e_base']} c={cal_info['c_scale']} "
                    f"tau_cur={cal_info['tau_cur']} tau_law={cal_info['tau_law']} tau_2step={cal_info['tau_2step']}",
                    flush=True,
                )

            ckpt_path = CKPT_V2_DIR / f"{mk}_s{seed}.pt"
            torch.save(model.state_dict(), ckpt_path)

            # Evaluate full decisive test suite on unseen XY
            xy_sp = evaluate_standard_split(model, suite_a_cache["ood_xy_sparse"], do_rollout=True)
            xy_ba = evaluate_standard_split(model, suite_a_cache["ood_xy_balanced"], do_rollout=True)
            xy_comb = {k: 0.5 * (xy_sp[k] + xy_ba[k]) for k in xy_sp}
            clean_alpha = probe_clean_alpha(model, suite_a_cache["ood_xy_sparse"][:2] + suite_a_cache["ood_xy_balanced"][:2])
            g6 = evaluate_immediate_glitch(model, glitch6_batches, glitch_t=6, do_rollout=True)
            col = evaluate_shift_glitch_collision(model, collision_batches)
            md = evaluate_matched_displacement(model, md_suites, do_rollout=True)
            long200 = evaluate_long_multishift(model, long200_batches, device=device)
            b4s = evaluate_b4_split(model, suite_b_cache["b4_stride"])
            b4b = evaluate_b4_split(model, suite_b_cache["b4_boundary"])
            c1 = evaluate_c1_quirk(model, suite_c_cache["c1_quirk_ab"], suite_c_cache["c1_quirk_xy"])

            gate_abl: Optional[Dict[str, Any]] = None
            if isinstance(model, M4EYaadV2):
                gate_abl = run_m4v2_gate_ablation(
                    model=model,
                    glitch6_batches=glitch6_batches,
                    collision_batches=collision_batches,
                    md_suites=md_suites,
                    b4_stride_batches=suite_b_cache["b4_stride"],
                    b4_boundary_batches=suite_b_cache["b4_boundary"],
                    long200_batches=long200_batches,
                    device=device,
                )

            per_seed[mk][str(seed)] = {
                "seed": seed,
                "train_time_sec": round(train_sec, 2),
                "train_info": tinfo,
                "calibration_ab_cd": cal_info,
                "checkpoint": str(ckpt_path),
                "clean_xy": {
                    "ood_xy_sparse": xy_sp,
                    "ood_xy_balanced": xy_ba,
                    "ood_xy_combined": xy_comb,
                },
                "clean_alpha": clean_alpha,
                "g6_teleport": g6,
                "collision": col,
                "matched_disp": md,
                "long200": long200,
                "b4_stride": b4s,
                "b4_boundary": b4b,
                "c1_quirk": c1,
                "gate_ablation": gate_abl,
            }

            print(
                f"  => {mk} s={seed} | XY_ro={xy_comb['rollout_exact_frame']*100:5.1f}% a_eff={clean_alpha.get('alpha_eff_mean',0):.3f} "
                f"| g6_t8={g6['acc_t8']*100:5.1f}% | col(ps/t18)={col['post_shift_t13_15']*100:5.1f}/{col['acc_t18_glitch_lag0']*100:5.1f}% "
                f"| MD(Gf_t8/Gj_t8/Sh_t8)={md['md_glitch_frame']['acc_t8_lag0']*100:5.1f}/{md['md_glitch_jump']['acc_t8_lag1']*100:5.1f}/{md['md_shift']['acc_t8_lag2']*100:5.1f}% "
                f"| T200_Q4={long200['final_quarter_acc']*100:5.1f}% | B4s={b4s['post_shift_acc']*100:5.1f}% B4b={b4b['post_shift_acc']*100:5.1f}%",
                flush=True,
            )

            del model
            _clear(device)

    summary = summarize_showdown(per_seed, args.seeds)
    out_obj = {
        "meta": {
            "device": str(device),
            "torch_version": torch.__version__,
            "seeds": list(args.seeds),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "eval_n": args.eval_n,
            "wall_time_sec": round(time.perf_counter() - t_global, 2),
        },
        "per_seed": per_seed,
        "summary": summary,
    }
    OUT_JSON.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    plot_fig5_v2_showdown(out_obj, OUT_FIG)
    print(f"\nALL DONE in {out_obj['meta']['wall_time_sec']:.1f}s! Saved {OUT_JSON} and {OUT_FIG}.", flush=True)


if __name__ == "__main__":
    main()
