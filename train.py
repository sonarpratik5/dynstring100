"""MPS-accelerated training and experiment runner for DynString-100.

Supports modular execution:
  --mode benchmark-static   : 50-step MPS speed benchmark on Track 1 static models
  --mode benchmark-dynamic  : 50-step MPS speed benchmark on Track 2 dynamic models
  --mode track1             : Run Track 1 Bitter-Lesson Ladder + T3 diversity + WD=0 transience
  --mode track2             : Run Track 2 Dynamic Memory, COMET JEPA-EBM, and E-Yaad (Hard & Soft)
  --mode pareto-diag        : Run C2-vs-B4 Pareto sweeps + M3/M4 representation diagnostics on saved checkpoints
  --mode plot               : Generate fig1, fig2, fig3 from results/metrics.json
  --mode all                : Run full pipeline end-to-end
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from data import DEFAULT_K, sample_batch
from eval_suites import (
    _eval_pareto_point,
    build_suite_a_cache,
    build_suite_b_cache,
    build_suite_c_cache,
    evaluate_all_suites,
    evaluate_representation_diagnostics,
    evaluate_standard_split,
    measure_inference_latency_ms,
    sweep_m2b_pareto,
    sweep_m4_eyaa_pareto,
)
from models_static import (
    build_static_model,
    count_parameters,
    marginalized_copy_loss,
    vocab_loss,
)
from plot_results import generate_all_plots


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
METRICS_PATH = RESULTS_DIR / "metrics.json"


# ---------------------------------------------------------------------------
# Device, Seeding, & Atomic JSON Helpers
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


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def load_metrics(path: Path = METRICS_PATH) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "meta": {},
        "track1_ladder": {},
        "track2_dynamic": {},
        "pareto_sweeps": {"reference_points": {}},
    }


def save_metrics(metrics: Dict[str, Any], path: Path = METRICS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Model Factory Wrapper & Training Loop
# ---------------------------------------------------------------------------


def build_any_model(
    model_name: str,
    frontend_mode: str = "hard",
    d_model: int = 96,
    n_layers: int = 3,
    n_heads: int = 4,
) -> nn.Module:
    static_names = {"M0a", "M0b", "M0c", "M1-Soft", "M1-Hard"}
    if model_name in static_names:
        return build_static_model(
            model_name,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
        )
    # Import dynamic models lazily so Track 1 never depends on models_dynamic.py
    from models_dynamic import build_dynamic_model

    return build_dynamic_model(
        model_name,
        frontend_mode=frontend_mode,
        d_model=d_model,
    )


def compute_prediction_loss(
    model: nn.Module,
    logits: torch.Tensor,
    frames: torch.Tensor,
    start_t: int = 2,
) -> torch.Tensor:
    if getattr(model, "output_mode", "copy") == "vocab":
        return vocab_loss(logits, frames, start_t=start_t)
    return marginalized_copy_loss(logits, frames, start_t=start_t)


def train_model(
    model: nn.Module,
    train_split: str,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int = 42,
    eval_every: int = 200,
    start_t: int = 2,
    grad_clip: float = 1.0,
    quick_eval_cache: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    run_label: str = "",
) -> Tuple[nn.Module, List[Dict[str, Any]], float]:
    """Train a single model with AdamW + warmup-cosine schedule & periodic OOD XY checkpoints."""
    seed_everything(seed)
    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    warmup_steps = max(20, min(80, steps // 10))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(seed)

    trajectory: List[Dict[str, Any]] = []
    running_loss = 0.0
    running_aux = 0.0
    running_count = 0

    _sync_device(device)
    t_start = time.perf_counter()

    for step in range(1, steps + 1):
        batch = sample_batch(
            batch_size=batch_size,
            split=train_split,
            width_mode="mixed",
            rng=rng,
            device=device,
        )
        frames = batch["frames"]
        K = int(batch["context_len"])

        optimizer.zero_grad(set_to_none=True)
        out = model(frames, context_len=K, return_aux=True)
        pred_loss = compute_prediction_loss(model, out["logits"], frames, start_t=start_t)
        aux_loss = out.get("aux_loss", pred_loss.new_zeros(()))
        loss = pred_loss + aux_loss
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        running_loss += float(pred_loss.detach().item())
        running_aux += float(aux_loss.detach().item())
        running_count += 1

        if (step % eval_every == 0) or (step == steps):
            avg_loss = running_loss / max(1, running_count)
            avg_aux = running_aux / max(1, running_count)
            running_loss = 0.0
            running_aux = 0.0
            running_count = 0

            rec: Dict[str, Any] = {
                "step": step,
                "train_loss": avg_loss,
                "aux_loss": avg_aux,
                "lr": float(scheduler.get_last_lr()[0]),
            }
            if quick_eval_cache is not None:
                m_ab = evaluate_standard_split(model, quick_eval_cache["id_ab"], do_rollout=False)
                m_xy_s = evaluate_standard_split(model, quick_eval_cache["ood_xy_sparse"], do_rollout=False)
                m_xy_b = evaluate_standard_split(model, quick_eval_cache["ood_xy_balanced"], do_rollout=False)
                rec["id_ab_exact"] = m_ab["exact_frame"]
                rec["ood_xy_sparse_exact"] = m_xy_s["exact_frame"]
                rec["ood_xy_balanced_exact"] = m_xy_b["exact_frame"]
                rec["ood_xy_exact"] = 0.5 * (m_xy_s["exact_frame"] + m_xy_b["exact_frame"])
                model.train()

            _clear_device_cache(device)
            trajectory.append(rec)
            elapsed = time.perf_counter() - t_start
            if quick_eval_cache is not None:
                print(
                    f"  [{run_label}] step {step:4d}/{steps} | loss={avg_loss:.4f} aux={avg_aux:.4f} "
                    f"| ID_AB={rec['id_ab_exact']*100:5.1f}% | XY_sp={rec['ood_xy_sparse_exact']*100:5.1f}% "
                    f"XY_bal={rec['ood_xy_balanced_exact']*100:5.1f}% | {elapsed:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"  [{run_label}] step {step:4d}/{steps} | loss={avg_loss:.4f} aux={avg_aux:.4f} | {elapsed:.1f}s",
                    flush=True,
                )

    _sync_device(device)
    train_time = time.perf_counter() - t_start
    model.eval()
    return model, trajectory, float(train_time)


def _build_quick_eval_cache(device: torch.device, n_ep: int = 32, batch_size: int = 16) -> Dict[str, List[Dict[str, Any]]]:
    rng1 = np.random.default_rng(77001)
    rng2 = np.random.default_rng(77002)
    rng3 = np.random.default_rng(77003)

    def _chunks(split: str, wm: str, rng: np.random.Generator) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        rem = n_ep
        while rem > 0:
            bs = min(batch_size, rem)
            out.append(sample_batch(bs, split=split, width_mode=wm, rng=rng, device=device))
            rem -= bs
        return out

    return {
        "id_ab": _chunks("id_AB", "mixed", rng1),
        "ood_xy_sparse": _chunks("ood_XY", "sparse", rng2),
        "ood_xy_balanced": _chunks("ood_XY", "balanced", rng3),
    }


# ---------------------------------------------------------------------------
# 50-Step M5 MPS Benchmarks
# ---------------------------------------------------------------------------


def run_benchmark(
    model_specs: List[Tuple[str, str]],
    batch_size: int,
    steps: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    print(f"\n=== {steps}-Step Benchmark on {device} (B={batch_size}) ===", flush=True)
    results: Dict[str, Dict[str, float]] = {}
    for name, fmode in model_specs:
        key = f"{name}_{fmode}" if name not in {"M0a", "M0b", "M0c", "M1-Soft", "M1-Hard"} else name
        model = build_any_model(name, frontend_mode=fmode).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-2)
        rng = np.random.default_rng(123)

        # Warmup 3 steps
        for _ in range(3):
            b = sample_batch(batch_size, split="train_T2_c1", width_mode="mixed", rng=rng, device=device)
            opt.zero_grad(set_to_none=True)
            out = model(b["frames"], context_len=int(b["context_len"]), return_aux=True)
            loss = compute_prediction_loss(model, out["logits"], b["frames"], start_t=2) + out.get("aux_loss", 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        _sync_device(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        for _ in range(steps):
            b = sample_batch(batch_size, split="train_T2_c1", width_mode="mixed", rng=rng, device=device)
            opt.zero_grad(set_to_none=True)
            out = model(b["frames"], context_len=int(b["context_len"]), return_aux=True)
            loss = compute_prediction_loss(model, out["logits"], b["frames"], start_t=2) + out.get("aux_loss", 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.detach().item())
        _sync_device(device)
        dt = time.perf_counter() - t0
        ms_per_step = dt * 1000.0 / steps
        results[key] = {
            "n_params": n_params,
            "ms_per_step": round(ms_per_step, 2),
            "est_1000_steps_sec": round(ms_per_step, 1),
            "loss_at_end": round(last_loss, 4),
        }
        print(
            f"  {key:16s} | params={n_params:7,d} | {ms_per_step:6.1f} ms/step "
            f"(1k steps ~ {ms_per_step:5.1f}s) | loss@{steps}={last_loss:.4f}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Track 1: Bitter-Lesson Ladder + T3 Diversity + WD Transience
# ---------------------------------------------------------------------------


def run_track1(
    device: torch.device,
    steps: int = 600,
    batch_size: int = 16,
    lr: float = 2.5e-3,
    eval_n: int = 64,
    seed: int = 42,
    resume: bool = True,
) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    metrics.setdefault("meta", {}).update({
        "device": str(device),
        "torch_version": torch.__version__,
        "seed": seed,
        "track1_steps": steps,
        "track1_batch_size": batch_size,
        "eval_n": eval_n,
    })

    quick_cache = _build_quick_eval_cache(device, n_ep=32, batch_size=16)
    suite_a_cache = build_suite_a_cache(eval_n, batch_size=16, device=device)
    suite_b_cache = build_suite_b_cache(eval_n, batch_size=16, device=device)
    suite_c_cache = build_suite_c_cache(eval_n, batch_size=16, device=device)

    # (run_key, model_name, train_split, regime_label, weight_decay)
    run_specs = [
        ("M0a_T2_wd1e-2", "M0a", "train_T2_c1", "T2", 1e-2),
        ("M0b_T2_wd1e-2", "M0b", "train_T2_c1", "T2", 1e-2),
        ("M0c_T2_wd1e-2", "M0c", "train_T2_c1", "T2", 1e-2),
        ("M1-Soft_T2_wd1e-2", "M1-Soft", "train_T2_c1", "T2", 1e-2),
        ("M1-Hard_T2_wd1e-2", "M1-Hard", "train_T2_c1", "T2", 1e-2),
        # Diversity scaling (T3: 8-pair)
        ("M0b_T3_wd1e-2", "M0b", "train_T3_c1", "T3", 1e-2),
        ("M0c_T3_wd1e-2", "M0c", "train_T3_c1", "T3", 1e-2),
        ("M1-Soft_T3_wd1e-2", "M1-Soft", "train_T3_c1", "T3", 1e-2),
        # ICL transience / WD=0 controls (Singh et al. 2023)
        ("M0c_T3_wd0", "M0c", "train_T3_c1", "T3", 0.0),
        ("M1-Soft_T2_wd0", "M1-Soft", "train_T2_c1", "T2", 0.0),
    ]

    print(f"\n================ TRACK 1: Bitter-Lesson Ladder ({steps} steps, B={batch_size}, eval_n={eval_n}) ================", flush=True)
    for idx, (run_key, model_name, train_split, regime, wd) in enumerate(run_specs):
        existing = metrics.get("track1_ladder", {}).get(run_key)
        ckpt_path = CKPT_DIR / f"{run_key}.pt"
        if resume and existing is not None and ckpt_path.exists():
            # Re-evaluate on matched eval_n if needed, otherwise skip
            if existing.get("eval_n") == eval_n:
                print(f"[{idx+1}/{len(run_specs)}] Skipping completed {run_key}.", flush=True)
                continue
            print(f"[{idx+1}/{len(run_specs)}] Re-evaluating saved checkpoint {run_key} on eval_n={eval_n}...", flush=True)
            model = build_any_model(model_name).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.eval()
            eval_res = evaluate_all_suites(model, suite_a_cache, suite_b_cache, suite_c_cache, do_rollout=True)
            lat_ms = measure_inference_latency_ms(model, suite_a_cache["ood_xy_sparse"][0])
            existing["eval"] = eval_res
            existing["eval_n"] = eval_n
            existing["infer_ms_per_batch"] = round(lat_ms, 2)
            save_metrics(metrics)
            del model
            _clear_device_cache(device)
            continue

        print(f"\n[{idx+1}/{len(run_specs)}] Training {run_key} ({model_name} on {train_split}, wd={wd})...", flush=True)
        model = build_any_model(model_name)
        n_params = count_parameters(model)
        model, traj, train_time = train_model(
            model=model,
            train_split=train_split,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=wd,
            device=device,
            seed=seed,
            eval_every=100,
            start_t=2,
            quick_eval_cache=quick_cache,
            run_label=run_key,
        )

        torch.save(model.state_dict(), ckpt_path)
        _clear_device_cache(device)

        eval_res = evaluate_all_suites(model, suite_a_cache, suite_b_cache, suite_c_cache, do_rollout=True)
        lat_ms = measure_inference_latency_ms(model, suite_a_cache["ood_xy_sparse"][0])

        sa = eval_res["suite_a"]
        sc = eval_res["suite_c"]
        print(
            f"  => {run_key} DONE ({train_time:.1f}s) | ID_AB={sa['id_ab_combined']['exact_frame']*100:.1f}% "
            f"| XY_sp={sa['ood_xy_sparse']['exact_frame']*100:.1f}% XY_bal={sa['ood_xy_balanced']['exact_frame']*100:.1f}% "
            f"| XY_ro={sa['ood_xy_combined']['rollout_exact_frame']*100:.1f}% "
            f"| Δ_sym={sa['delta_sym_combined']*100:+.1f}% | ΔP(77|42)_AB={sc['c1_quirk']['delta_p_77_given_42_ab']*100:+.2f}%",
            flush=True,
        )

        metrics.setdefault("track1_ladder", {})[run_key] = {
            "model_name": model_name,
            "train_split": train_split,
            "regime": regime,
            "weight_decay": wd,
            "n_params": n_params,
            "eval_n": eval_n,
            "train_time_sec": round(train_time, 2),
            "infer_ms_per_batch": round(lat_ms, 2),
            "checkpoint": str(ckpt_path),
            "trajectory": traj,
            "eval": eval_res,
        }
        save_metrics(metrics)
        del model
        _clear_device_cache(device)


# ---------------------------------------------------------------------------
# Track 2: Dynamic Memory, COMET JEPA-EBM & Hybrid E-Yaad
# ---------------------------------------------------------------------------


def run_track2(
    device: torch.device,
    steps_fast: int = 550,
    steps_m3: int = 350,
    batch_size_fast: int = 16,
    batch_size_m3: int = 16,
    lr: float = 2.0e-3,
    eval_n: int = 64,
    seed: int = 42,
    resume: bool = True,
) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    metrics.setdefault("meta", {}).update({
        "track2_steps_fast": steps_fast,
        "track2_steps_m3": steps_m3,
        "track2_batch_size_fast": batch_size_fast,
        "track2_batch_size_m3": batch_size_m3,
    })

    quick_cache = _build_quick_eval_cache(device, n_ep=32, batch_size=16)
    suite_a_cache = build_suite_a_cache(eval_n, batch_size=16, device=device)
    suite_b_cache = build_suite_b_cache(eval_n, batch_size=16, device=device)
    suite_c_cache = build_suite_c_cache(eval_n, batch_size=16, device=device)

    # Mirror M1-Hard and M1-Soft from Track 1 into Track 2 for unified comparison
    for t1_key, t2_key, fmode in [
        ("M1-Hard_T2_wd1e-2", "M1-Hard", "hard"),
        ("M1-Soft_T2_wd1e-2", "M1-Soft", "soft"),
    ]:
        if t1_key in metrics.get("track1_ladder", {}):
            src = metrics["track1_ladder"][t1_key]
            metrics.setdefault("track2_dynamic", {})[t2_key] = {
                **src,
                "frontend_mode": fmode,
            }
    save_metrics(metrics)

    # (run_key, model_name, frontend_mode, steps, batch_size)
    dyn_specs = [
        ("M2a_hard", "M2a", "hard", steps_fast, batch_size_fast),
        ("M2b_hard", "M2b", "hard", steps_fast, batch_size_fast),
        ("M3-Amort_hard", "M3-Amort", "hard", steps_fast, batch_size_fast),
        ("M3_hard", "M3", "hard", steps_m3, batch_size_m3),
        ("M4-EYaad_hard", "M4-EYaad", "hard", steps_fast, batch_size_m3),
        # Bitter-Lesson Soft Frontend Parity
        ("M2b_soft", "M2b", "soft", steps_fast, batch_size_fast),
        ("M4-EYaad_soft", "M4-EYaad", "soft", steps_fast, batch_size_m3),
    ]

    print(f"\n================ TRACK 2: Dynamic Memory, EBM & E-Yaad (eval_n={eval_n}) ================", flush=True)
    for idx, (run_key, model_name, fmode, n_steps, bs) in enumerate(dyn_specs):
        ckpt_path = CKPT_DIR / f"{run_key}.pt"
        if resume and run_key in metrics.get("track2_dynamic", {}) and ckpt_path.exists():
            print(f"[{idx+1}/{len(dyn_specs)}] Skipping completed {run_key}.", flush=True)
            continue

        print(f"\n[{idx+1}/{len(dyn_specs)}] Training {run_key} ({model_name}, frontend={fmode}, steps={n_steps}, B={bs})...", flush=True)
        model = build_any_model(model_name, frontend_mode=fmode)
        n_params = count_parameters(model)
        eval_every = 100

        model, traj, train_time = train_model(
            model=model,
            train_split="train_T2_c1",
            steps=n_steps,
            batch_size=bs,
            lr=lr,
            weight_decay=1e-2,
            device=device,
            seed=seed,
            eval_every=eval_every,
            start_t=2,
            quick_eval_cache=quick_cache,
            run_label=run_key,
        )

        torch.save(model.state_dict(), ckpt_path)
        _clear_device_cache(device)

        eval_res = evaluate_all_suites(model, suite_a_cache, suite_b_cache, suite_c_cache, do_rollout=True)
        lat_ms = measure_inference_latency_ms(model, suite_a_cache["ood_xy_sparse"][0])

        diag_res: Dict[str, float] = {}
        if model_name in {"M3", "M3-Amort", "M4-EYaad"}:
            diag_res = evaluate_representation_diagnostics(model, device=device, n_episodes=96, batch_size=16)
            print(
                f"  [Diag {run_key}] RankMe(Z*)={diag_res.get('rankme_z', 0):.2f} | "
                f"TwinCos={diag_res.get('twin_cos_ab_xy', 0):.3f} | "
                f"SwapFollowR2={diag_res.get('causal_z_swap_follow_rule2_acc', 0)*100:.1f}% "
                f"(StayR1={diag_res.get('causal_z_swap_stay_rule1_acc', 0)*100:.1f}%)",
                flush=True,
            )

        sa = eval_res["suite_a"]
        sb = eval_res["suite_b"]
        sc = eval_res["suite_c"]
        print(
            f"  => {run_key} DONE ({train_time:.1f}s) | XY={sa['ood_xy_combined']['exact_frame']*100:.1f}% "
            f"(ro={sa['ood_xy_combined']['rollout_exact_frame']*100:.1f}%) "
            f"| C2a={sc['c2a_glitch']['exact_frame']*100:.1f}% C2b={sc['c2b_jump']['exact_frame']*100:.1f}% "
            f"| B4_str={sb['b4_stride']['post_shift_acc']*100:.1f}% (rec={sb['b4_stride']['recovery_steps']:.2f}) "
            f"| B4_bnd={sb['b4_boundary']['post_shift_acc']*100:.1f}% (rec={sb['b4_boundary']['recovery_steps']:.2f})",
            flush=True,
        )

        metrics.setdefault("track2_dynamic", {})[run_key] = {
            "model_name": model_name,
            "frontend_mode": fmode,
            "train_split": "train_T2_c1",
            "weight_decay": 1e-2,
            "n_params": n_params,
            "eval_n": eval_n,
            "train_time_sec": round(train_time, 2),
            "infer_ms_per_batch": round(lat_ms, 2),
            "checkpoint": str(ckpt_path),
            "trajectory": traj,
            "eval": eval_res,
            "diagnostics": diag_res,
        }
        save_metrics(metrics)
        del model
        _clear_device_cache(device)


# ---------------------------------------------------------------------------
# Pareto Sweeps & Diagnostics on Frozen Checkpoints
# ---------------------------------------------------------------------------


def run_pareto_and_diagnostics(device: torch.device, eval_n: int = 64) -> None:
    metrics = load_metrics()
    track2 = metrics.get("track2_dynamic", {})
    if not track2:
        print("No track2_dynamic entries found; skipping Pareto sweep.", flush=True)
        return

    print(f"\n================ C2-vs-B4 Pareto Sweeps (eval_n={eval_n}) ================", flush=True)
    suite_b_cache = build_suite_b_cache(eval_n, batch_size=16, device=device)
    suite_c_cache = build_suite_c_cache(eval_n, batch_size=16, device=device)

    c2a_b = suite_c_cache["c2a_glitch"]
    c2b_b = suite_c_cache["c2b_jump"]
    b4s_b = suite_b_cache["b4_stride"]
    b4b_b = suite_b_cache["b4_boundary"]

    pareto_out: Dict[str, Any] = {"reference_points": {}}

    def _load_model(run_key: str) -> Optional[nn.Module]:
        entry = track2.get(run_key)
        if not entry:
            return None
        ckpt = Path(entry["checkpoint"])
        if not ckpt.exists():
            ckpt = CKPT_DIR / ckpt.name
        if not ckpt.exists():
            return None
        m = build_any_model(entry["model_name"], frontend_mode=entry.get("frontend_mode", "hard"))
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m = m.to(device).eval()
        return m

    # Reference single-point models
    for ref_key in ("M1-Hard", "M1-Soft", "M2a_hard", "M3-Amort_hard", "M3_hard"):
        m = _load_model(ref_key)
        if m is None:
            continue
        pt = _eval_pareto_point(m, c2a_b, c2b_b, b4s_b, b4b_b, do_rollout=True)
        pareto_out["reference_points"][ref_key] = pt
        print(
            f"  [Ref {ref_key:13s}] C2a={pt['c2a_exact']*100:5.1f}% | B4_str_rec={pt['b4_stride_rec_steps']:.2f} "
            f"(post={pt['b4_stride_post_acc']*100:5.1f}%) | B4_bnd_post={pt['b4_boundary_post_acc']*100:5.1f}%",
            flush=True,
        )

    # Sweep M2b (hard & soft)
    for m2b_key in ("M2b_hard", "M2b_soft"):
        m = _load_model(m2b_key)
        if m is None:
            continue
        pts = sweep_m2b_pareto(
            m,
            c2a_b,
            c2b_b,
            b4s_b,
            b4b_b,
            deltas=(0.05, 0.15, 0.35, 0.75, 1.5, 4.0),
            alpha_scales=(0.6, 0.85, 1.0),
            do_rollout=False,
        )
        pareto_out[m2b_key] = pts
        best_c2 = max(pts, key=lambda p: p["c2a_exact"])
        best_b4 = min(pts, key=lambda p: p["b4_stride_rec_steps"])
        print(
            f"  [Sweep {m2b_key:10s}] {len(pts)} pts | best C2a={best_c2['c2a_exact']*100:.1f}% "
            f"(d={best_c2['delta']},a={best_c2['alpha_scale']}) | fastest B4_str={best_b4['b4_stride_rec_steps']:.2f} "
            f"(C2a={best_b4['c2a_exact']*100:.1f}%)",
            flush=True,
        )

    # Sweep M4-EYaad (hard & soft)
    for m4_key in ("M4-EYaad_hard", "M4-EYaad_soft"):
        m = _load_model(m4_key)
        if m is None:
            continue
        pts = sweep_m4_eyaa_pareto(
            m,
            c2a_b,
            c2b_b,
            b4s_b,
            b4b_b,
            c_scales=(0.5, 1.0),
            do_rollout=False,
        )
        pareto_out[m4_key] = pts
        best_c2 = max(pts, key=lambda p: p["c2a_exact"])
        best_b4 = min(pts, key=lambda p: p["b4_stride_rec_steps"])
        best_bnd = max(pts, key=lambda p: p["b4_boundary_post_acc"])
        print(
            f"  [Sweep {m4_key:12s}] {len(pts)} pts | best C2a={best_c2['c2a_exact']*100:.1f}% "
            f"| fastest B4_str={best_b4['b4_stride_rec_steps']:.2f} (C2a={best_b4['c2a_exact']*100:.1f}%) "
            f"| best B4_bnd={best_bnd['b4_boundary_post_acc']*100:.1f}% (C2a={best_bnd['c2a_exact']*100:.1f}%)",
            flush=True,
        )

    metrics["pareto_sweeps"] = pareto_out
    save_metrics(metrics)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="DynString-100 Training & Evaluation Pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["benchmark-static", "benchmark-dynamic", "track1", "track2", "pareto-diag", "plot", "all"],
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--track1-steps", type=int, default=600)
    parser.add_argument("--track1-bs", type=int, default=16)
    parser.add_argument("--track1-lr", type=float, default=2.5e-3)
    parser.add_argument("--track2-steps-fast", type=int, default=550)
    parser.add_argument("--track2-steps-m3", type=int, default=350)
    parser.add_argument("--track2-bs-fast", type=int, default=16)
    parser.add_argument("--track2-bs-m3", type=int, default=16)
    parser.add_argument("--track2-lr", type=float, default=2.0e-3)
    parser.add_argument("--eval-n", type=int, default=64)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"DynString-100 runner | mode={args.mode} | device={device} | torch={torch.__version__}", flush=True)

    t_global = time.perf_counter()

    if args.mode == "benchmark-static":
        res = run_benchmark(
            [("M0a", "hard"), ("M0b", "hard"), ("M0c", "hard"), ("M1-Soft", "soft"), ("M1-Hard", "hard")],
            batch_size=args.track1_bs,
            steps=50,
            device=device,
        )
        m = load_metrics()
        m.setdefault("meta", {}).setdefault("benchmark_ms_per_step", {}).update(res)
        save_metrics(m)
        return

    if args.mode == "benchmark-dynamic":
        res = run_benchmark(
            [("M2a", "hard"), ("M2b", "hard"), ("M3-Amort", "hard"), ("M3", "hard"), ("M4-EYaad", "hard")],
            batch_size=16,
            steps=30,
            device=device,
        )
        m = load_metrics()
        m.setdefault("meta", {}).setdefault("benchmark_ms_per_step", {}).update(res)
        save_metrics(m)
        return

    if args.mode in ("track1", "all"):
        run_track1(
            device=device,
            steps=args.track1_steps,
            batch_size=args.track1_bs,
            lr=args.track1_lr,
            eval_n=args.eval_n,
            seed=args.seed,
            resume=not args.no_resume,
        )

    if args.mode in ("track2", "all"):
        run_track2(
            device=device,
            steps_fast=args.track2_steps_fast,
            steps_m3=args.track2_steps_m3,
            batch_size_fast=args.track2_bs_fast,
            batch_size_m3=args.track2_bs_m3,
            lr=args.track2_lr,
            eval_n=args.eval_n,
            seed=args.seed,
            resume=not args.no_resume,
        )

    if args.mode in ("pareto-diag", "all"):
        run_pareto_and_diagnostics(device=device, eval_n=args.eval_n)

    if args.mode in ("plot", "all"):
        paths = generate_all_plots(METRICS_PATH, RESULTS_DIR)
        for p in paths:
            print(f"Generated plot: {p}", flush=True)

    total_sec = time.perf_counter() - t_global
    m = load_metrics()
    m.setdefault("meta", {})["last_run_wall_time_sec"] = round(total_sec, 2)
    save_metrics(m)
    print(f"\nCompleted mode={args.mode} in {total_sec:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
