"""Publication-quality plotting for DynString-100 experiments.

Reads `results/metrics.json` and writes:
  - results/fig1_bitter_lesson_ood.png
  - results/fig2_c2_vs_b4_pareto.png
  - results/fig3_diagnostics_and_c1.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def _pareto_frontier(points: list[tuple[float, float]], minimize_x: bool = True, maximize_y: bool = True) -> list[tuple[float, float]]:
    """Return non-dominated Pareto frontier sorted by x."""
    if not points:
        return []
    pts = sorted(points, key=lambda p: (p[0] if minimize_x else -p[0], -p[1] if maximize_y else p[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -float("inf") if maximize_y else float("inf")
    for x, y in pts:
        if (maximize_y and y > best_y + 1e-9) or (not maximize_y and y < best_y - 1e-9):
            frontier.append((x, y))
            best_y = y
    return frontier


def plot_fig1_bitter_lesson(metrics: dict[str, Any], out_path: Path) -> None:
    track1: dict[str, Any] = metrics.get("track1_ladder", {})
    if not track1:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # --- Panel A: 5-model Bitter-Lesson Ladder on T2 (Sparse vs Balanced OOD XY + ID AB) ---
    ax = axes[0]
    order = ["M0a", "M0b", "M0c", "M1-Soft", "M1-Hard"]
    labels, xy_sparse, xy_bal, ab_all = [], [], [], []
    for name in order:
        key = f"{name}_T2_wd1e-2"
        if key not in track1:
            # fallback search
            matches = [k for k, v in track1.items() if v.get("model_name") == name and v.get("regime") == "T2" and v.get("weight_decay", 0) > 0]
            key = matches[0] if matches else None
        if key is None or key not in track1:
            continue
        sa = track1[key].get("eval", {}).get("suite_a", {})
        labels.append(name)
        xy_sparse.append(sa.get("ood_xy_sparse", {}).get("exact_frame", np.nan) * 100.0)
        xy_bal.append(sa.get("ood_xy_balanced", {}).get("exact_frame", np.nan) * 100.0)
        ab_all.append(sa.get("id_ab_combined", {}).get("exact_frame", np.nan) * 100.0)

    x = np.arange(len(labels))
    w = 0.27
    if labels:
        b1 = ax.bar(x - w, ab_all, width=w, label="ID AB (Combined)", color="#4C72B0", alpha=0.88)
        b2 = ax.bar(x, xy_sparse, width=w, label="OOD XY (Sparse w=1)", color="#DD8452", alpha=0.92)
        b3 = ax.bar(x + w, xy_bal, width=w, label="OOD XY (Balanced w=50)", color="#55A868", alpha=0.92)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Exact-Frame Accuracy (%)")
    ax.set_title("A. Bitter-Lesson Ladder (T2: AB+CD)")
    ax.legend(loc="upper center", ncol=1, fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel B: Alphabet Diversity T2 (2-pair) vs T3 (8-pair) ---
    ax = axes[1]
    div_models = ["M0b", "M0c", "M1-Soft"]
    t2_vals, t3_vals, t2_bal, t3_bal, present = [], [], [], [], []
    for name in div_models:
        k2 = f"{name}_T2_wd1e-2"
        k3 = f"{name}_T3_wd1e-2"
        if k2 in track1 and k3 in track1:
            present.append(name)
            t2_vals.append(track1[k2]["eval"]["suite_a"]["ood_xy_sparse"]["exact_frame"] * 100.0)
            t3_vals.append(track1[k3]["eval"]["suite_a"]["ood_xy_sparse"]["exact_frame"] * 100.0)
            t2_bal.append(track1[k2]["eval"]["suite_a"]["ood_xy_balanced"]["exact_frame"] * 100.0)
            t3_bal.append(track1[k3]["eval"]["suite_a"]["ood_xy_balanced"]["exact_frame"] * 100.0)

    if present:
        x2 = np.arange(len(present))
        w2 = 0.2
        bars_all = [
            ax.bar(x2 - 1.5 * w2, t2_vals, width=w2, label="T2 (2-pair) Sparse", color="#DD8452", alpha=0.65),
            ax.bar(x2 - 0.5 * w2, t3_vals, width=w2, label="T3 (8-pair) Sparse", color="#C44E52", alpha=0.95),
            ax.bar(x2 + 0.5 * w2, t2_bal, width=w2, label="T2 (2-pair) Bal", color="#55A868", alpha=0.65),
            ax.bar(x2 + 1.5 * w2, t3_bal, width=w2, label="T3 (8-pair) Bal", color="#2B7A3E", alpha=0.95),
        ]
        for bars in bars_all:
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x2)
        ax.set_xticklabels(present)
    ax.set_ylim(0, 112)
    ax.set_ylabel("OOD XY Exact-Frame Accuracy (%)")
    ax.set_title("B. Training Diversity Scaling (2 vs. 8 Pairs)")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.9)

    # --- Panel C: Training Trajectories (OOD XY + WD=0 vs WD=1e-2 ICL Transience Check) ---
    ax = axes[2]
    palette = {
        "M0b_T2_wd1e-2": ("M0b (T2, WD=1e-2)", "#8172B3", "-"),
        "M0c_T2_wd1e-2": ("M0c (T2, WD=1e-2)", "#C44E52", "-"),
        "M1-Soft_T2_wd1e-2": ("M1-Soft (T2, WD=1e-2)", "#DD8452", "-"),
        "M1-Hard_T2_wd1e-2": ("M1-Hard (T2, WD=1e-2)", "#55A868", "-"),
        "M0c_T3_wd1e-2": ("M0c (T3, WD=1e-2)", "#C44E52", "--"),
        "M1-Soft_T3_wd1e-2": ("M1-Soft (T3, WD=1e-2)", "#DD8452", "--"),
        "M1-Soft_T2_wd0": ("M1-Soft (T2, WD=0)", "#1F77B4", ":"),
        "M0c_T3_wd0": ("M0c (T3, WD=0)", "#000000", ":"),
        "M1-Soft_T3_wd0": ("M1-Soft (T3, WD=0)", "#1F77B4", ":"),
    }
    plotted = False
    for key, (lbl, color, ls) in palette.items():
        if key not in track1:
            continue
        traj = track1[key].get("trajectory", [])
        if not traj:
            continue
        steps = [p["step"] for p in traj]
        vals = [p.get("ood_xy_exact", np.nan) * 100.0 for p in traj]
        ax.plot(steps, vals, label=lbl, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "No trajectory data", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylim(-2, 108)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("OOD XY Exact-Frame Accuracy (%)")
    ax.set_title("C. OOD XY Trajectory & WD Transience Check")
    ax.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.9)

    fig.suptitle("DynString-100: Bitter-Lesson Inductive Bias Ladder, Diversity Scaling & OOD Dynamics", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_c2_vs_b4_pareto(metrics: dict[str, Any], out_path: Path) -> None:
    pareto = metrics.get("pareto_sweeps", {})
    track2 = metrics.get("track2_dynamic", {})
    if not pareto and not track2:
        return

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))

    ref = pareto.get("reference_points", {})

    # Style map for reference models
    ref_styles = {
        "M1-Hard": ("M1-Hard (Static)", "#4C72B0", "s", 90),
        "M2a_hard": ("M2a (L2 DeltaNet)", "#C44E52", "^", 105),
        "M3-Amort_hard": ("M3-Amort (0-GD)", "#8172B3", "v", 90),
        "M3_hard": ("M3 (COMET JEPA-EBM)", "#937860", "D", 95),
        "M1-Soft": ("M1-Soft (Static)", "#64B5CD", "s", 65),
    }

    sweep_styles = {
        "M2b_hard": ("M2b Huber-Yaad (Hard)", "#DD8452", "o", "-"),
        "M4-EYaad_hard": ("M4 E-Yaad (Hard)", "#2B7A3E", "*", "-"),
        "M2b_soft": ("M2b Huber-Yaad (Soft)", "#E5A073", "o", "--"),
        "M4-EYaad_soft": ("M4 E-Yaad (Soft)", "#66C2A5", "*", "--"),
    }

    # --- Panel A: C2a Glitch Recovery vs B4-Stride Recovery Steps ---
    ax = axes[0]
    for skey, (lbl, col, mk, ls) in sweep_styles.items():
        pts = pareto.get(skey, [])
        if not pts:
            continue
        xs = [p["b4_stride_rec_steps"] for p in pts]
        ys = [p["c2a_exact"] * 100.0 for p in pts]
        ax.scatter(xs, ys, color=col, marker=mk, alpha=0.35, s=45 if mk != "*" else 85)
        front = _pareto_frontier(list(zip(xs, ys)), minimize_x=True, maximize_y=True)
        if front:
            fx, fy = zip(*front)
            ax.plot(fx, fy, color=col, linestyle=ls, linewidth=2.2, marker=mk, markersize=7 if mk != "*" else 10, label=lbl)

    for rkey, (lbl, col, mk, sz) in ref_styles.items():
        if rkey not in ref:
            continue
        r = ref[rkey]
        ax.scatter([r["b4_stride_rec_steps"]], [r["c2a_exact"] * 100.0], color=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, zorder=6, label=lbl)

    ax.set_xlabel("B4-Stride Post-obs_t Recovery Steps (lower = faster)")
    ax.set_ylabel("C2a Transient Glitch Accuracy (%) (higher = safer)")
    ax.set_title("A. Surprise Paradox: C2a vs. B4-Stride (Zoomed)")
    ax.set_ylim(88.5, 100.8)
    ax.set_xlim(0.85, 4.8)
    ax.legend(loc="lower left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.92)

    # --- Panel B: C2a Glitch Recovery vs B4-Boundary (WRAP->BOUNCE) Post-Shift Accuracy ---
    ax = axes[1]
    for skey, (lbl, col, mk, ls) in sweep_styles.items():
        pts = pareto.get(skey, [])
        if not pts:
            continue
        xs = [p["b4_boundary_post_acc"] * 100.0 for p in pts]
        ys = [p["c2a_exact"] * 100.0 for p in pts]
        ax.scatter(xs, ys, color=col, marker=mk, alpha=0.35, s=45 if mk != "*" else 85)
        # Maximize both X (B4 boundary post-shift accuracy) and Y (C2a glitch accuracy)
        front = _pareto_frontier(list(zip(xs, ys)), minimize_x=False, maximize_y=True)
        if front:
            fx, fy = zip(*front)
            ax.plot(fx, fy, color=col, linestyle=ls, linewidth=2.2, marker=mk, markersize=7 if mk != "*" else 10, label=lbl)

    for rkey, (lbl, col, mk, sz) in ref_styles.items():
        if rkey not in ref:
            continue
        r = ref[rkey]
        ax.scatter([r["b4_boundary_post_acc"] * 100.0], [r["c2a_exact"] * 100.0], color=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, zorder=6, label=lbl)

    ax.set_xlabel("B4-Boundary (Online Dir-Flip) Post-obs_t Acc (%)")
    ax.set_ylabel("C2a Transient Glitch Accuracy (%)")
    ax.set_title("B. Sparse Boundary Discovery: C2a vs. B4-Boundary (Zoomed)")
    ax.set_xlim(84.0, 101.2)
    ax.set_ylim(88.5, 100.8)
    ax.legend(loc="lower left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.92)

    # --- Panel C: Post-obs_t Lag Recovery Curve on B4-Stride & B4-Boundary ---
    ax = axes[2]
    curve_keys = [
        ("M1-Hard", "M1-Hard (Static)", "#4C72B0", ":"),
        ("M2a_hard", "M2a (L2 DeltaNet)", "#C44E52", "--"),
        ("M2b_hard", "M2b (Huber-Yaad)", "#DD8452", "-."),
        ("M3_hard", "M3 (COMET EBM)", "#937860", "--"),
        ("M4-EYaad_hard", "M4 (E-Yaad Hybrid)", "#2B7A3E", "-"),
    ]
    for key, lbl, col, ls in curve_keys:
        if key not in track2:
            continue
        b4 = track2[key].get("eval", {}).get("suite_b", {}).get("b4_stride", {})
        curve = b4.get("post_shift_curve", [])
        if curve:
            lags = np.arange(1, len(curve) + 1)
            ax.plot(lags, [v * 100.0 for v in curve], label=lbl, color=col, linestyle=ls, linewidth=2.1, marker="o", markersize=4)

    ax.axhline(90.0, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Steps After First Discrepancy (t - obs_t)")
    ax.set_ylabel("Exact-Frame Accuracy (%)")
    ax.set_title("C. B4-Stride Online Recovery Curve")
    ax.set_ylim(-3, 106)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.9)

    fig.suptitle("DynString-100: C2a Glitch Resistance vs. B4 Shift Adaptation Pareto Frontier", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_diagnostics_and_c1(metrics: dict[str, Any], out_path: Path) -> None:
    track1 = metrics.get("track1_ladder", {})
    track2 = metrics.get("track2_dynamic", {})

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))

    # --- Panel A: C1 Quirk Probability-Mass Leakage ΔP(77|42) ---
    ax = axes[0]
    c1_items: list[tuple[str, float, float, float]] = []
    # Gather key models from Track 1 & Track 2
    candidate_runs = [
        ("M0a", track1.get("M0a_T2_wd1e-2")),
        ("M0b", track1.get("M0b_T2_wd1e-2")),
        ("M0c", track1.get("M0c_T2_wd1e-2")),
        ("M1-Soft", track1.get("M1-Soft_T2_wd1e-2")),
        ("M1-Hard", track1.get("M1-Hard_T2_wd1e-2") or track2.get("M1-Hard")),
        ("M2a", track2.get("M2a_hard")),
        ("M2b", track2.get("M2b_hard")),
        ("M3-Amort", track2.get("M3-Amort_hard")),
        ("M3", track2.get("M3_hard")),
        ("M4-EYaad", track2.get("M4-EYaad_hard")),
    ]
    for lbl, entry in candidate_runs:
        if not entry:
            continue
        c1 = entry.get("eval", {}).get("suite_c", {}).get("c1_quirk", {})
        if not c1:
            continue
        dp_ab = c1.get("delta_p_77_given_42_ab", 0.0) * 100.0
        dp_xy = c1.get("delta_p_77_given_42_xy", 0.0) * 100.0
        clean42 = c1.get("clean_acc_at_42_ab", 0.0) * 100.0
        c1_items.append((lbl, dp_ab, dp_xy, clean42))

    if c1_items:
        x = np.arange(len(c1_items))
        w = 0.34
        lbls = [it[0] for it in c1_items]
        ab_leak = [it[1] for it in c1_items]
        xy_leak = [it[2] for it in c1_items]
        ax.bar(x - w / 2, ab_leak, width=w, label="ΔP(77|42) on AB (Quirk Pair)", color="#C44E52", alpha=0.9)
        ax.bar(x + w / 2, xy_leak, width=w, label="ΔP(77|42) on XY (Coord Control)", color="#4C72B0", alpha=0.85)
        for xi, va, vx in zip(x, ab_leak, xy_leak):
            if abs(va) >= 0.5:
                ax.text(xi - w / 2, va + 0.8, f"{va:.1f}", ha="center", va="bottom", fontsize=6.8)
            if abs(vx) >= 0.5:
                ax.text(xi + w / 2, vx + 0.8, f"{vx:.1f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, rotation=28, ha="right")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_ylim(-1.5, max(max(ab_leak + xy_leak) * 1.15, 10.0))
    ax.set_ylabel("Probability-Mass Leakage ΔP(77|42) (%)")
    ax.set_title("A. C1 Spurious Quirk Leakage (Lower = Less Memorized)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.9)

    # --- Panel B: M3 / M4 Representation Diagnostics ---
    ax = axes[1]
    diag_keys = [
        ("M3-Amort (H)", track2.get("M3-Amort_hard")),
        ("M3 EBM (H)", track2.get("M3_hard")),
        ("M4 E-Yaad (H)", track2.get("M4-EYaad_hard")),
        ("M4 E-Yaad (S)", track2.get("M4-EYaad_soft")),
    ]
    d_lbls, twin_cos, swap_follow, swap_stay, rankmes = [], [], [], [], []
    for lbl, entry in diag_keys:
        if not entry or not entry.get("diagnostics"):
            continue
        d = entry["diagnostics"]
        d_lbls.append(lbl)
        twin_cos.append(d.get("twin_cos_ab_xy", 0.0) * 100.0)
        swap_follow.append(d.get("causal_z_swap_follow_rule2_acc", 0.0) * 100.0)
        swap_stay.append(d.get("causal_z_swap_stay_rule1_acc", 0.0) * 100.0)
        rankmes.append(d.get("rankme_z", 0.0))

    if d_lbls:
        x = np.arange(len(d_lbls))
        w = 0.26
        b1 = ax.bar(x - w, twin_cos, width=w, label="Twin cos(z_AB, z_XY) (%)", color="#4C72B0")
        b2 = ax.bar(x, swap_follow, width=w, label="Causal z*-Swap Follow Rule2 (%)", color="#55A868")
        b3 = ax.bar(x + w, swap_stay, width=w, label="Causal z*-Swap Ignore z* (%)", color="#C44E52", alpha=0.8)
        for i, rm in enumerate(rankmes):
            ax.text(x[i], 103.5, f"RankMe={rm:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels(d_lbls, rotation=12)
        ax.set_ylim(0, 118)
    ax.set_ylabel("Score (%)")
    ax.set_title("B. M3/M4 Latent-Rule Diagnostics & Causal z*-Swap")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.9)

    # --- Panel C: Suite B & C Summary Heatmap across Track 2 Models ---
    ax = axes[2]
    hm_models = [
        ("M1-Hard", track2.get("M1-Hard")),
        ("M2a (H)", track2.get("M2a_hard")),
        ("M2b (H)", track2.get("M2b_hard")),
        ("M3-Amort", track2.get("M3-Amort_hard")),
        ("M3 (H)", track2.get("M3_hard")),
        ("M4 (H)", track2.get("M4-EYaad_hard")),
        ("M2b (S)", track2.get("M2b_soft")),
        ("M4 (S)", track2.get("M4-EYaad_soft")),
    ]
    cols = ["XY", "B1 k=4", "B1 k=6", "B2 Comp", "B3 L=150", "C2a", "C2b", "B4 Str", "B4 Bnd"]
    rows, data_mat = [], []
    for lbl, entry in hm_models:
        if not entry:
            continue
        ev = entry.get("eval", {})
        sa = ev.get("suite_a", {})
        sb = ev.get("suite_b", {})
        sc = ev.get("suite_c", {})
        row_vals = [
            sa.get("ood_xy_combined", {}).get("exact_frame", np.nan) * 100.0,
            sb.get("b1_interp_k4", {}).get("exact_frame", np.nan) * 100.0,
            sb.get("b1_extrap_k6", {}).get("exact_frame", np.nan) * 100.0,
            sb.get("b2_comp_xy", {}).get("exact_frame", np.nan) * 100.0,
            sb.get("b3_len_150", {}).get("exact_frame", np.nan) * 100.0,
            sc.get("c2a_glitch", {}).get("exact_frame", np.nan) * 100.0,
            sc.get("c2b_jump", {}).get("exact_frame", np.nan) * 100.0,
            sb.get("b4_stride", {}).get("post_shift_acc", np.nan) * 100.0,
            sb.get("b4_boundary", {}).get("post_shift_acc", np.nan) * 100.0,
        ]
        rows.append(lbl)
        data_mat.append(row_vals)

    if rows:
        mat = np.array(data_mat, dtype=float)
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=100.0)
        ax.grid(False)
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(cols, rotation=32, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows, fontsize=8.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isfinite(val):
                    txt_color = "white" if val > 60 else "black"
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Exact-Frame Acc (%)")
    ax.set_title("C. Track 2 Full OOD & Stress-Test Matrix (%)")

    fig.suptitle("DynString-100: C1 Quirk Leakage, Latent-Rule Diagnostics & Full OOD Matrix", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(metrics_path: str | Path, out_dir: str | Path) -> list[Path]:
    _setup_style()
    metrics_path = Path(metrics_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    out_files = [
        out_dir / "fig1_bitter_lesson_ood.png",
        out_dir / "fig2_c2_vs_b4_pareto.png",
        out_dir / "fig3_diagnostics_and_c1.png",
    ]
    plot_fig1_bitter_lesson(metrics, out_files[0])
    plot_fig2_c2_vs_b4_pareto(metrics, out_files[1])
    plot_fig3_diagnostics_and_c1(metrics, out_files[2])
    return out_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot DynString-100 experiment figures.")
    parser.add_argument("--metrics", type=str, default="results/metrics.json")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()
    paths = generate_all_plots(args.metrics, args.out_dir)
    for p in paths:
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
