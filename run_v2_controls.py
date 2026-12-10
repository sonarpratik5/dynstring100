"""Final 3 Sanity-Check Controls for DynString-100 V2 Showdown (KEEP-EBM vs. KILL-EBM).

Controls:
  (a) M2b_soft_md_aug (3 seeds [42, 43, 44], 800 steps @ B=32, alpha_min=0.0):
      Bitter-Lesson data-augmentation control trained on train_T2_c1 augmented on AB/CD
      with ~5% matched-displacement 1-frame perturbations and ~15% mid-episode persistent
      stride shifts STRICTLY within trained strides {1, 2, 3, 5} (ZERO k=0, 4, 6 leakage!).
  (b) M2b_soft_resgate (3 seeds [42, 43, 44], 800 steps @ B=32, alpha_min=0.5):
      Zero-EBM residual-norm Cauchy freeze + 2-step consistent-residual release control
      trained on exact unaugmented train_T2_c1 and calibrated strictly on held-out AB/CD
      batches via `calibrate_thresholds_from_loader`.
  (c) Zero-retraining evaluation of saved checkpoints M1-Hard (SW W=16), M1-Soft (SW W=16),
      and M3-Amort_hard on the exact V2 Matched-Displacement, g6, and Collision suites.

Outputs:
  - results/v2_controls_results.json
  - results/fig6_v2_controls.png
  - results/checkpoints_v2/<control>_s<seed>.pt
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
    _frames_and_masks_from_positions,
    render_frame,
    sample_batch,
    step_wrap,
)
from eval_step1a import (
    evaluate_immediate_glitch,
    evaluate_long_multishift,
    evaluate_shift_glitch_collision,
    forward_static_sliding_window,
    load_checkpoint_model,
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
from models_dynamic import M2bResGate, build_dynamic_model, count_parameters
from models_static import marginalized_copy_loss
from run_v2_showdown import (
    KEY_SUMMARY_METRICS,
    evaluate_matched_displacement,
    get_device,
    probe_clean_alpha,
    sample_matched_displacement_suites,
    seed_everything,
    _clear,
    _sync,
)


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_V2_DIR = RESULTS_DIR / "checkpoints_v2"
V2_SHOWDOWN_JSON = RESULTS_DIR / "v2_showdown_results.json"
OUT_JSON = RESULTS_DIR / "v2_controls_results.json"
OUT_FIG = RESULTS_DIR / "fig6_v2_controls.png"


# ---------------------------------------------------------------------------
# Control (a): Leak-Free Matched-Displacement & Shift Data Augmentation (AB/CD ONLY)
# ---------------------------------------------------------------------------

# Strictly within trained strides {1, 2, 3, 5} — NEVER creates k=0, 4, or 6!
ALLOWED_SHIFT_TARGETS: Dict[int, List[int]] = {
    1: [2],
    2: [1, 3],
    3: [2, 5],
    5: [3],
}


def sample_train_t2_c1_md_aug(
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device | str,
    p_shift: float = 0.23,
    p_md_glitch: float = 0.22,
) -> Dict[str, Any]:
    """Sample `train_T2_c1` (AB/CD only) augmented with in-vocabulary persistent shifts
    (~15% overall) and 1-frame MD perturbations (~5% overall), strictly within {1, 2, 3, 5}.

    Because 4/6 of TRAIN_RULES are WRAP (66.7%), applying p_shift=0.22 on clean WRAP
    episodes yields ~14-15% overall persistent shifts; applying p_md_glitch=0.16 on
    eligible stride in {2, 3} WRAP episodes (2/6 = 33.3%) yields ~5% overall MD glitches.
    """
    base = sample_batch(batch_size, split="train_T2_c1", width_mode="mixed", rng=rng, device="cpu")
    frames = base["frames"].clone()
    masks = base["actor_mask"].clone()
    meta = base["meta"]
    bsz, t_len, length = frames.shape

    for b in range(bsz):
        m = meta[b]
        # Only augment clean WRAP episodes (preserve C1 quirks/teleports and BOUNCE untouched)
        if m["boundary"] != "WRAP" or m.get("random_glitch_t") is not None or len(m.get("quirk_steps", [])) > 0:
            m["aug_type"] = "none"
            continue

        stride = int(m["stride"])
        d = int(m["dir0"])
        width = int(m["width"])
        alphabet = m["alphabet"]
        positions = list(m["positions"])

        u = float(rng.random())
        if u < p_shift and stride in ALLOWED_SHIFT_TARGETS:
            # Persistent stride shift strictly inside {1, 2, 3, 5}
            shift_t = int(rng.integers(4, t_len - 4))
            k_new = int(rng.choice(ALLOWED_SHIFT_TARGETS[stride]))
            p = positions[shift_t]
            new_pos = list(positions[: shift_t + 1])
            for _ in range(t_len - 1 - shift_t):
                p, _ = step_wrap(p, d, k_new, length)
                new_pos.append(p)
            f_new, mk_new = _frames_and_masks_from_positions(new_pos, width, length, alphabet)
            frames[b] = torch.from_numpy(f_new)
            masks[b] = torch.from_numpy(mk_new)
            m["positions"] = new_pos
            m["aug_type"] = "persistent_shift"
            m["aug_shift_t"] = shift_t
            m["aug_stride_new"] = k_new
        elif stride in (2, 3) and rng.random() < p_md_glitch:
            # 1-frame MD perturbation keeping ALL transition strides strictly inside {1, 2, 3, 5}:
            #   stride==2 with +d -> (3, 1); with -d -> (1, 3)
            #   stride==3 with -2d -> (1, 5)
            tg = int(rng.integers(3, t_len - 2))
            if stride == 2:
                offset = d if rng.random() < 0.5 else -d
            else:
                offset = -2 * d
            p_pert = (positions[tg] + offset) % length
            positions[tg] = p_pert
            f_g, mk_g = render_frame(p_pert, width, length, alphabet[0], alphabet[1])
            frames[b, tg] = torch.from_numpy(f_g)
            masks[b, tg] = torch.from_numpy(mk_g)
            m["positions"] = positions
            m["aug_type"] = "md_1frame_glitch"
            m["aug_glitch_t"] = tg
        else:
            m["aug_type"] = "none"

    return {
        "frames": frames.to(device),
        "actor_mask": masks.to(device),
        "context_len": base["context_len"],
        "meta": meta,
    }


def verify_md_augmentation_no_b1_leakage(n_check: int = 1024, seed: int = 12345) -> Dict[str, Any]:
    """Assert ZERO held-out B1 strides (k=0, 4, 6) appear in augmented training transitions."""
    rng = np.random.default_rng(seed)
    b = sample_train_t2_c1_md_aug(n_check, rng=rng, device="cpu")
    meta = b["meta"]
    n_shift = 0
    n_md = 0
    observed_aug_strides: set[int] = set()
    b1_leak_count = 0

    for m in meta:
        atype = m.get("aug_type", "none")
        if atype == "none":
            continue
        if atype == "persistent_shift":
            n_shift += 1
        elif atype == "md_1frame_glitch":
            n_md += 1
        pos = m["positions"]
        L = int(m["length"])
        for t in range(len(pos) - 1):
            raw = (pos[t + 1] - pos[t]) % L
            step = min(raw, L - raw)
            observed_aug_strides.add(step)
            if step in (0, 4, 6) or step not in (1, 2, 3, 5):
                b1_leak_count += 1

    assert b1_leak_count == 0, f"B1 stride leakage detected in Control (a) augmentation: {observed_aug_strides}"
    return {
        "n_checked": n_check,
        "frac_persistent_shift": round(n_shift / n_check, 4),
        "frac_md_1frame_glitch": round(n_md / n_check, 4),
        "observed_aug_strides": sorted(observed_aug_strides),
        "b1_leak_count": b1_leak_count,
    }


# ---------------------------------------------------------------------------
# Control (b): ResGate Trigger X-Ray Diagnostics
# ---------------------------------------------------------------------------


def _collect_resgate_trigger_stats(
    model: M2bResGate,
    batches: List[Dict[str, Any]],
    tr_selector,
) -> Dict[str, float]:
    model.eval()
    fl, wc, rc, d2 = [], [], [], []
    for batch in batches:
        with torch.no_grad():
            out = model(batch["frames"], context_len=int(batch["context_len"]), return_aux=True)
        d = out["diagnostics"]
        t_fl = d["flush_2step"].detach().cpu().numpy()
        t_wc = d["w_t"].detach().cpu().numpy()
        t_rc = d["r_cur"].detach().cpu().numpy()
        t_d2 = d["d_2step"].detach().cpu().numpy()
        bsz, t_tr = t_fl.shape
        meta = batch["meta"]
        for b in range(bsz):
            for tr in tr_selector(meta[b], t_tr):
                if 0 <= tr < t_tr:
                    fl.append(float(t_fl[b, tr]))
                    wc.append(float(t_wc[b, tr]))
                    rc.append(float(t_rc[b, tr]))
                    d2.append(float(t_d2[b, tr]))
    return {
        "n_steps": float(len(fl)),
        "frac_flush_2step": float(np.mean(fl)) if fl else 0.0,
        "mean_w_t": float(np.mean(wc)) if wc else 0.0,
        "mean_r_cur": float(np.mean(rc)) if rc else 0.0,
        "mean_d_2step": float(np.mean(d2)) if d2 else 0.0,
    }


def collect_all_resgate_triggers(
    model: M2bResGate,
    glitch6_batches: List[Dict[str, Any]],
    md_suites: Dict[str, List[Dict[str, Any]]],
    b4_boundary_batches: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "clean_steps": _collect_resgate_trigger_stats(model, glitch6_batches, lambda m, t: [2, 3, 4, 8, 9, 10, 11]),
        "teleport_glitch_tr5_6": _collect_resgate_trigger_stats(model, glitch6_batches, lambda m, t: [5, 6]),
        "teleport_glitch_tr6_only": _collect_resgate_trigger_stats(model, glitch6_batches, lambda m, t: [6]),
        "md_glitch_frame_tr5_k3": _collect_resgate_trigger_stats(model, md_suites["md_glitch_frame"], lambda m, t: [5]),
        "md_glitch_frame_tr6_k1": _collect_resgate_trigger_stats(model, md_suites["md_glitch_frame"], lambda m, t: [6]),
        "md_shift_tr5_k3_step1": _collect_resgate_trigger_stats(model, md_suites["md_shift"], lambda m, t: [5]),
        "md_shift_tr6_k3_step2": _collect_resgate_trigger_stats(model, md_suites["md_shift"], lambda m, t: [6]),
        "b4_boundary_tr_obs": _collect_resgate_trigger_stats(model, b4_boundary_batches, lambda m, t: [int(m["obs_t"])]),
    }


# ---------------------------------------------------------------------------
# Control (c): Static SW-M1 & M3-Amort Evaluation Wrapper
# ---------------------------------------------------------------------------


class SlidingWindowStaticAdapter(nn.Module):
    """Wraps M1-Hard / M1-Soft so forward() uses exact sliding window W=16 for T>16."""

    def __init__(self, base_model: nn.Module, window: int = 16) -> None:
        super().__init__()
        self.base_model = base_model
        self.window = window
        self.output_mode = getattr(base_model, "output_mode", "copy")

    def forward(self, frames: torch.Tensor, context_len: int = DEFAULT_K, return_aux: bool = False) -> Dict[str, Any]:
        if frames.shape[1] <= self.window:
            return self.base_model(frames, context_len=context_len, return_aux=return_aux)
        logits = forward_static_sliding_window(self.base_model, frames, window=self.window)
        return {"logits": logits, "aux_loss": logits.new_zeros(()), "diagnostics": {}}

    @torch.no_grad()
    def rollout(self, frames_ctx: torch.Tensor, steps: int) -> torch.Tensor:
        return self.base_model.rollout(frames_ctx, steps=steps)


# ---------------------------------------------------------------------------
# Training Loop for Controls (a) & (b)
# ---------------------------------------------------------------------------


def train_control_run(
    control_key: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[nn.Module, float, Dict[str, Any]]:
    seed_everything(seed)
    if control_key == "M2b_soft_md_aug":
        model = build_dynamic_model("M2b", frontend_mode="soft", alpha_min=0.0)
        use_md_aug = True
    elif control_key == "M2b_soft_resgate":
        model = build_dynamic_model("M2b-resgate", frontend_mode="soft")
        use_md_aug = False
    else:
        raise ValueError(f"Unknown control_key: {control_key}")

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
    last_loss = 0.0
    for step in range(1, steps + 1):
        if use_md_aug:
            batch = sample_train_t2_c1_md_aug(batch_size, rng=rng, device=device)
        else:
            batch = sample_batch(batch_size, split="train_T2_c1", width_mode="mixed", rng=rng, device=device)
        frames = batch["frames"]
        K = int(batch["context_len"])

        optimizer.zero_grad(set_to_none=True)
        out = model(frames, context_len=K, return_aux=True)
        loss = marginalized_copy_loss(out["logits"], frames, start_t=2) + out.get("aux_loss", 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        last_loss = float(loss.detach().item())
        if step % 200 == 0 or step == steps:
            print(f"  [{control_key} s={seed}] step {step:3d}/{steps} | loss={last_loss:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    _sync(device)
    train_sec = time.perf_counter() - t0
    model.eval()
    return model, float(train_sec), {"n_params": n_params, "final_loss": last_loss}


# ---------------------------------------------------------------------------
# Summary & Paired Deltas vs M4-EYaad-v2_soft
# ---------------------------------------------------------------------------


def aggregate_controls(
    per_seed: Dict[str, Dict[str, Any]],
    seeds: Sequence[int],
    v2_showdown: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    agg: Dict[str, Dict[str, Any]] = {}
    for mk, sdict in per_seed.items():
        agg[mk] = {}
        for mname, fn, _ in KEY_SUMMARY_METRICS:
            vals = [float(fn(sdict[str(s)])) for s in seeds]
            agg[mk][mname] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "per_seed": vals,
            }

    # Paired deltas: M4-EYaad-v2_soft (from v2_showdown_results.json) minus each new control!
    paired: Dict[str, Dict[str, Any]] = {}
    if v2_showdown is not None and "M4-EYaad-v2_soft" in v2_showdown.get("per_seed", {}):
        m4_runs = v2_showdown["per_seed"]["M4-EYaad-v2_soft"]
        for ctrl in per_seed.keys():
            ck = f"M4v2_minus_{ctrl}"
            paired[ck] = {}
            for mname, fn, higher_better in KEY_SUMMARY_METRICS:
                deltas = [
                    float(fn(m4_runs[str(s)])) - float(fn(per_seed[ctrl][str(s)]))
                    for s in seeds
                ]
                adv = deltas if higher_better else [-d for d in deltas]
                paired[ck][mname] = {
                    "mean_delta": float(np.mean(deltas)),
                    "per_seed_deltas": deltas,
                    "all_3_better": bool(all(a > 1e-6 for a in adv)),
                    "higher_is_better": higher_better,
                }

    # ResGate trigger summary across 3 seeds
    rg_trig_agg: Dict[str, Any] = {}
    if "M2b_soft_resgate" in per_seed:
        first_t = per_seed["M2b_soft_resgate"][str(seeds[0])].get("trigger_diagnostics", {})
        for tk in first_t.keys():
            rg_trig_agg[tk] = {}
            for k in first_t[tk].keys():
                vals = [float(per_seed["M2b_soft_resgate"][str(s)]["trigger_diagnostics"][tk][k]) for s in seeds]
                rg_trig_agg[tk][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "per_seed": vals}

    return {
        "control_summary": agg,
        "paired_deltas_vs_m4v2": paired,
        "resgate_trigger_summary": rg_trig_agg,
    }


# ---------------------------------------------------------------------------
# Publication Figure 6: Final 7-Model KEEP-EBM vs KILL-EBM Showdown
# ---------------------------------------------------------------------------


def plot_fig6_v2_controls(
    ctrl_res: Dict[str, Any],
    v2_showdown: Dict[str, Any],
    out_path: Path,
) -> None:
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

    v2_s = v2_showdown["summary"]["model_summary"]
    ct_s = ctrl_res["summary"]["control_summary"]
    c_eval = ctrl_res["control_c_saved"]

    # Unified lookup: (label, color, get_mean_std(metric))
    def _from_3seed(src: Dict[str, Any], key: str):
        def _fn(metric: str) -> Tuple[float, float]:
            x = src[key][metric]
            return x["mean"] * 100.0, x["std"] * 100.0
        return _fn

    def _from_single(src: Dict[str, Any]):
        def _fn(metric: str) -> Tuple[float, float]:
            mapping = {
                "g6_lag0_t8": src["g6_teleport"]["acc_t8"],
                "col_t18_lag0": src["collision"]["acc_t18_glitch_lag0"],
                "col_post_shift_t13_15": src["collision"]["post_shift_t13_15"],
                "md_glitch_frame_t8": src["matched_disp"]["md_glitch_frame"]["acc_t8_lag0"],
                "md_glitch_frame_ro": src["matched_disp"]["md_glitch_frame"]["rollout_t8_15"],
                "md_shift_t8_lag2": src["matched_disp"]["md_shift"]["acc_t8_lag2"],
                "md_shift_t9_lag3": src["matched_disp"]["md_shift"]["acc_t9_lag3"],
                "long200_q4": src.get("long200_q4", float("nan")),
                "b4_boundary_post": src.get("b4_boundary_post", float("nan")),
            }
            return float(mapping.get(metric, float("nan"))) * 100.0, 0.0
        return _fn

    all_models = [
        ("SW-M1-Soft", "#64B5CD", _from_single(c_eval["M1-Soft (SW W=16)"])),
        ("M3-Amort", "#937860", _from_single(c_eval["M3-Amort_hard"])),
        ("M2b_soft", "#DD8452", _from_3seed(v2_s, "M2b_soft")),
        ("M2b_floor", "#4C72B0", _from_3seed(v2_s, "M2b_soft_floor")),
        ("M2b_MD-Aug", "#C44E52", _from_3seed(ct_s, "M2b_soft_md_aug")),
        ("M2b_ResGate", "#8172B3", _from_3seed(ct_s, "M2b_soft_resgate")),
        ("M4-EYaad-v2", "#2B7A3E", _from_3seed(v2_s, "M4-EYaad-v2_soft")),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.8))

    # --- Panel A: Core Glitch vs Shift Metrics (7 Models) ---
    ax = axes[0, 0]
    metrics_a = [
        ("g6_lag0_t8", "g6 Lag-0\n(Teleport)"),
        ("col_t18_lag0", "Collision\nGlitch t18"),
        ("md_glitch_frame_t8", "MD-G-Frame\nt8 (Lag-0)"),
        ("md_shift_t8_lag2", "MD-Shift\nt8 (Lag-2)"),
    ]
    x = np.arange(len(metrics_a))
    n_m = len(all_models)
    w = 0.115
    for idx, (mlbl, col, fn) in enumerate(all_models):
        means = [fn(k)[0] for k, _ in metrics_a]
        stds = [fn(k)[1] for k, _ in metrics_a]
        offset = (idx - (n_m - 1) / 2.0) * w
        ax.bar(x + offset, means, yerr=stds, capsize=2, width=w, label=mlbl, color=col, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_a], fontsize=8.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%)")
    ax.set_title("A. 7-Model Showdown: Teleport, Collision & Matched-Displacement")
    ax.legend(loc="upper center", ncol=4, fontsize=7.6, frameon=True, framealpha=0.92)

    # --- Panel B: 3-Seed Head-to-Head on Full Suite (Controls a & b vs M4-EYaad-v2) ---
    ax = axes[0, 1]
    four_models = [
        ("M2b_floor", "#4C72B0", _from_3seed(v2_s, "M2b_soft_floor")),
        ("M2b_MD-Aug (Ctrl a)", "#C44E52", _from_3seed(ct_s, "M2b_soft_md_aug")),
        ("M2b_ResGate (Ctrl b)", "#8172B3", _from_3seed(ct_s, "M2b_soft_resgate")),
        ("M4-EYaad-v2 (EBM)", "#2B7A3E", _from_3seed(v2_s, "M4-EYaad-v2_soft")),
    ]
    metrics_b = [
        ("xy_rollout", "XY\nH=8 Ro"),
        ("g6_lag0_t8", "g6\nLag-0"),
        ("md_glitch_frame_t8", "MD-G-F\nt8"),
        ("md_shift_t8_lag2", "MD-Sh\nt8"),
        ("long200_q4", "T=200\nQ4"),
        ("b4_stride_post", "B4\nStride"),
        ("b4_boundary_post", "B4\nBnd"),
    ]
    xb = np.arange(len(metrics_b))
    wb = 0.20
    for idx, (mlbl, col, fn) in enumerate(four_models):
        means = [fn(k)[0] for k, _ in metrics_b]
        stds = [fn(k)[1] for k, _ in metrics_b]
        offset = (idx - 1.5) * wb
        ax.bar(xb + offset, means, yerr=stds, capsize=2.5, width=wb, label=mlbl, color=col, alpha=0.92)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in metrics_b], fontsize=8.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact-Frame Accuracy (%) [3-seed mean ± std]")
    ax.set_title("B. KEEP-EBM vs. KILL-EBM: Controls (a) & (b) vs. M4-EYaad-v2")
    ax.legend(loc="lower right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel C: Per-Seed Stability Scatter (MD-G-Frame t8 vs g6 Lag-0) ---
    ax = axes[1, 0]
    scatter_specs = [
        ("M2b_soft", v2_s["M2b_soft"], "#DD8452", "o"),
        ("M2b_floor", v2_s["M2b_soft_floor"], "#4C72B0", "s"),
        ("M2b_MD-Aug (Ctrl a)", ct_s["M2b_soft_md_aug"], "#C44E52", "^"),
        ("M2b_ResGate (Ctrl b)", ct_s["M2b_soft_resgate"], "#8172B3", "D"),
        ("M4-EYaad-v2 (EBM)", v2_s["M4-EYaad-v2_soft"], "#2B7A3E", "*"),
    ]
    for lbl, src, col, mk in scatter_specs:
        xs = [v * 100.0 for v in src["md_glitch_frame_t8"]["per_seed"]]
        ys = [v * 100.0 for v in src["g6_lag0_t8"]["per_seed"]]
        sz = 180 if mk == "*" else 85
        ax.scatter(xs, ys, color=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, alpha=0.9, label=lbl)
    ax.set_xlim(-5, 106)
    ax.set_ylim(-5, 106)
    ax.set_xlabel("MD-Glitch-Frame t8 Accuracy (%) [3 individual seeds]")
    ax.set_ylabel("g6 Teleport Lag-0 Accuracy (%) [3 individual seeds]")
    ax.set_title("C. Per-Seed Glitch Robustness Stability (Upper-Right = Best)")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

    # --- Panel D: Trigger Firing X-Ray Comparison (M2b_ResGate vs M4-EYaad-v2) ---
    ax = axes[1, 1]
    rg_tr = ctrl_res["summary"]["resgate_trigger_summary"]
    m4_tr = v2_showdown["summary"]["m4v2_trigger_summary"]
    ev_list = [
        ("clean_steps", "Clean\nSteps"),
        ("teleport_glitch_tr6_only", "Teleport\n(tr=6)"),
        ("md_glitch_frame_tr6_k1", "MD-Glitch\n(tr=6, k=1)"),
        ("md_shift_tr6_k3_step2", "MD-Shift\n(tr=6, 2nd k=3)"),
        ("b4_boundary_tr_obs", "B4-Bnd\n(tr=obs_t)"),
    ]
    xd = np.arange(len(ev_list))
    wd = 0.28
    rg_fl = [rg_tr[ek]["frac_flush_2step"]["mean"] * 100.0 for ek, _ in ev_list]
    rg_fs = [rg_tr[ek]["frac_flush_2step"]["std"] * 100.0 for ek, _ in ev_list]
    m4_e2 = [m4_tr[ek]["frac_e2step"]["mean"] * 100.0 for ek, _ in ev_list]
    m4_e2s = [m4_tr[ek]["frac_e2step"]["std"] * 100.0 for ek, _ in ev_list]
    m4_fl = [m4_tr[ek]["frac_flush"]["mean"] * 100.0 for ek, _ in ev_list]
    m4_fls = [m4_tr[ek]["frac_flush"]["std"] * 100.0 for ek, _ in ev_list]

    ax.bar(xd - wd, rg_fl, yerr=rg_fs, capsize=3, width=wd, label="M2b_ResGate 2-Step Flush (%)", color="#8172B3")
    ax.bar(xd, m4_e2, yerr=m4_e2s, capsize=3, width=wd, label="M4-v2 E_2step Flush (%)", color="#4C72B0")
    ax.bar(xd + wd, m4_fl, yerr=m4_fls, capsize=3, width=wd, label="M4-v2 Total Flush (E_2step+E_law1) (%)", color="#2B7A3E")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in ev_list], fontsize=8.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Flush Trigger Rate (%) [3-seed mean ± std]")
    ax.set_title("D. Flush Selectivity: Residual-Norm (Ctrl b) vs. Shared-Latent EBM (M4-v2)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("DynString-100 Final Controls: Is the JEPA Shared-Latent Energy Necessary? (KEEP-EBM vs. KILL-EBM)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="DynString-100 Final 3 Sanity-Check Controls")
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
    print(f"=== DynString-100 Final 3 Controls | device={device} | steps={args.steps} B={args.batch_size} eval_n={args.eval_n} ===", flush=True)

    # 0. Verify ZERO B1 stride leakage in Control (a) augmentation
    aug_audit = verify_md_augmentation_no_b1_leakage(n_check=1024)
    print(f"[Audit Control (a) Augmentation] {aug_audit}", flush=True)

    # Pre-generate EXACT same deterministic unseen-XY evaluation suites as run_v2_showdown.py!
    suite_a_cache = build_suite_a_cache(args.eval_n, batch_size=16, device=device, base_seed=10000)
    suite_b_cache = build_suite_b_cache(args.eval_n, batch_size=16, device=device, base_seed=20000)
    suite_c_cache = build_suite_c_cache(args.eval_n, batch_size=16, device=device, base_seed=30000)
    glitch6_batches = sample_immediate_glitch_batches(glitch_t=6, n_episodes=args.eval_n, batch_size=16, seed=52006, device=device)
    collision_batches = sample_shift_glitch_collision_batches(n_episodes=args.eval_n, batch_size=16, seed=52012, device=device)
    md_suites = sample_matched_displacement_suites(n_episodes=args.eval_n, batch_size=16, seed=61000, device=device)
    long200_batches = sample_long_multishift_batches(T=200, n_episodes=args.eval_n, batch_size=8, seed=51200, device=device)

    # --- Control (c): Zero-retraining saved checkpoints on V2 MD + g6 + Collision ---
    print("\n=== Control (c): Saved Checkpoints on V2 MD + g6 + Collision ===", flush=True)
    control_c_saved: Dict[str, Any] = {}
    for lbl, mname, fmode, ckpt, use_sw in [
        ("M1-Hard (SW W=16)", "M1-Hard", "hard", "M1-Hard_T2_wd1e-2.pt", True),
        ("M1-Soft (SW W=16)", "M1-Soft", "soft", "M1-Soft_T2_wd1e-2.pt", True),
        ("M3-Amort_hard", "M3-Amort", "hard", "M3-Amort_hard.pt", False),
    ]:
        raw_m = load_checkpoint_model(mname, fmode, ckpt, device)
        eval_m: nn.Module = SlidingWindowStaticAdapter(raw_m, window=16) if use_sw else raw_m
        g6 = evaluate_immediate_glitch(eval_m, glitch6_batches, glitch_t=6, do_rollout=True)
        col = evaluate_shift_glitch_collision(eval_m, collision_batches)
        md = evaluate_matched_displacement(eval_m, md_suites, do_rollout=True)
        b4b = evaluate_b4_split(eval_m, suite_b_cache["b4_boundary"])
        control_c_saved[lbl] = {
            "g6_teleport": g6,
            "collision": col,
            "matched_disp": md,
            "b4_boundary_post": b4b["post_shift_acc"],
        }
        print(
            f"  [Ctrl (c) {lbl:18s}] g6_t8={g6['acc_t8']*100:5.1f}% | col(ps/t18)={col['post_shift_t13_15']*100:5.1f}/{col['acc_t18_glitch_lag0']*100:5.1f}% "
            f"| MD(Gf_t8/Gf_ro/Gj_t8/Sh_t8/Sh_t9)={md['md_glitch_frame']['acc_t8_lag0']*100:5.1f}/{md['md_glitch_frame']['rollout_t8_15']*100:5.1f}/"
            f"{md['md_glitch_jump']['acc_t8_lag1']*100:5.1f}/{md['md_shift']['acc_t8_lag2']*100:5.1f}/{md['md_shift']['acc_t9_lag3']*100:5.1f}% "
            f"| Tradeoff(G_t7/S_t7)={md['md_glitch_jump']['acc_t7_lag0_tradeoff']*100:4.1f}/{md['md_shift']['acc_t7_lag1_tradeoff']*100:4.1f}%",
            flush=True,
        )
        del raw_m, eval_m
        _clear(device)

    # --- Controls (a) & (b): 3-Seed Training & Evaluation ---
    ctrl_keys = ["M2b_soft_md_aug", "M2b_soft_resgate"]
    per_seed: Dict[str, Dict[str, Any]] = {ck: {} for ck in ctrl_keys}

    for seed in args.seeds:
        rng_cal = np.random.default_rng(90000 + seed)
        cal_batches = [
            sample_batch(32, split="train_T2", width_mode="mixed", rng=rng_cal, device=device)
            for _ in range(4)
        ]

        for ck in ctrl_keys:
            print(f"\n>>> Training {ck} (seed={seed})...", flush=True)
            model, train_sec, tinfo = train_control_run(
                control_key=ck,
                seed=seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )

            cal_info: Optional[Dict[str, Any]] = None
            trig_diag: Optional[Dict[str, Any]] = None
            if isinstance(model, M2bResGate):
                cal_info = model.calibrate_thresholds_from_loader(cal_batches)
                st = cal_info["stats"]
                print(
                    f"  [Calibrated {ck} s={seed} on AB/CD] r_base={cal_info['r_base']} c_r={cal_info['c_r']} "
                    f"tau_r={cal_info['tau_r']} tau_cons={cal_info['tau_cons']} | "
                    f"r_sep={st['r_separable']} (q92={st['r_clean_inlier_q92']:.3f} vs sh_q25={st['r_local_shift_q25']:.3f}) | "
                    f"d_sep={st['d_separable']} (q90={st['d_clean_inlier_q90']:.3f} vs inc_q25={st['d_incompat_q25']:.3f})",
                    flush=True,
                )

            ckpt_path = CKPT_V2_DIR / f"{ck}_s{seed}.pt"
            torch.save(model.state_dict(), ckpt_path)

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

            if isinstance(model, M2bResGate):
                trig_diag = collect_all_resgate_triggers(model, glitch6_batches, md_suites, suite_b_cache["b4_boundary"])

            per_seed[ck][str(seed)] = {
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
                "trigger_diagnostics": trig_diag,
            }
            print(
                f"  => {ck} s={seed} | XY_ro={xy_comb['rollout_exact_frame']*100:5.1f}% a_eff={clean_alpha.get('alpha_eff_mean',0):.3f} "
                f"| g6_t8={g6['acc_t8']*100:5.1f}% | col(ps/t18)={col['post_shift_t13_15']*100:5.1f}/{col['acc_t18_glitch_lag0']*100:5.1f}% "
                f"| MD(Gf_t8/Gj_t8/Sh_t8)={md['md_glitch_frame']['acc_t8_lag0']*100:5.1f}/{md['md_glitch_jump']['acc_t8_lag1']*100:5.1f}/{md['md_shift']['acc_t8_lag2']*100:5.1f}% "
                f"| T200_Q4={long200['final_quarter_acc']*100:5.1f}% | B4s={b4s['post_shift_acc']*100:5.1f}% B4b={b4b['post_shift_acc']*100:5.1f}%",
                flush=True,
            )
            del model
            _clear(device)

    v2_showdown = json.loads(V2_SHOWDOWN_JSON.read_text(encoding="utf-8")) if V2_SHOWDOWN_JSON.exists() else None
    summary = aggregate_controls(per_seed, args.seeds, v2_showdown=v2_showdown)

    out_obj = {
        "meta": {
            "device": str(device),
            "torch_version": torch.__version__,
            "seeds": list(args.seeds),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "eval_n": args.eval_n,
            "aug_b1_audit": aug_audit,
            "wall_time_sec": round(time.perf_counter() - t_global, 2),
        },
        "control_c_saved": control_c_saved,
        "per_seed": per_seed,
        "summary": summary,
    }
    OUT_JSON.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    if v2_showdown is not None:
        plot_fig6_v2_controls(out_obj, v2_showdown, OUT_FIG)
    print(f"\nALL CONTROLS DONE in {out_obj['meta']['wall_time_sec']:.1f}s! Saved {OUT_JSON} and {OUT_FIG}.", flush=True)


if __name__ == "__main__":
    main()
