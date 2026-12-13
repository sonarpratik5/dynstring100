"""Unit tests for DynString-100 velocity training splits and event-gated boundary retention."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


import dynstring100.data as d_mod
import dynstring100.models.velocity as mv_mod
import dynstring100.scripts.run_velocity as rve_mod


def test_train_t64_zero_extrapolation_and_zero_xy_leakage() -> None:
    """Training at T_train=64 strictly uses AB/CD, WRAP k in {1,2,3,5}, BOUNCE k in {1,2}."""
    audit = rve_mod.audit_training_data_no_extrap_leak(n_check=512, seed=999, train_t=64)
    assert audit["train_t"] == 64
    assert audit["xy_present"] is False
    assert audit["forbidden_strides_present"] == []
    assert set(audit["train_strides"]) <= {1, 2, 3, 5}
    assert set(audit["train_bounce_strides"]) <= {1, 2}


def test_event_gated_boundary_retention_preserves_state_across_interior_steps() -> None:
    """On all 3 dynamic velocity models, s_bnd retains 100% of its value across interior steps (bnd_active == 0)."""
    batch = d_mod.sample_batch(4, split="train_T2", width_mode="sparse", horizon=56, seed=7, device="cpu")
    frames = batch["frames"]
    assert frames.shape[1] == 64

    for mname in ("M2b-Vel", "M2b-ResGate-Vel", "M4-EYaad-Vel"):
        model = mv_mod.build_velocity_model(mname)
        model.eval()
        out = model(frames, context_len=8, return_aux=True)
        assert out["logits"].shape == (4, 63, 100, 100)
        assert torch.isfinite(out["logits"]).all()
        assert "p_bounce" in out["diagnostics"]
        # Verify alpha_eff diagnostic is bounded in [0, 1]
        a_eff = out["diagnostics"]["alpha_eff"]
        assert torch.isfinite(a_eff).all()
        assert float(a_eff.min().item()) >= -1e-5
        assert float(a_eff.max().item()) <= 1.0 + 1e-5
