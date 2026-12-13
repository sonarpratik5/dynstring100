"""Unit tests for DynString-100 data generation, bounce physics, and split isolation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import dynstring100.data as data
from dynstring100.data import (
    A2,
    OOD_XY,
    QUIRK_ALPHABET,
    QUIRK_DST_POS,
    QUIRK_SRC_POS,
    T1,
    T2,
    T3,
    VOCAB_SIZE,
    make_alphabet_twins,
    render_frame,
    sample_batch,
    step_bounce,
    step_state,
    step_wrap,
)

ALL_SPLITS = [
    "train_T1",
    "train_T2",
    "train_T3",
    "train_T1_c1",
    "train_T2_c1",
    "train_T3_c1",
    "id_AB",
    "ood_XY",
    "role_BA",
    "B1_interp",
    "B1_extrap",
    "B2_comp_XY",
    "B3_len_150",
    "B4_stride",
    "B4_boundary",
    "C1_quirk_AB",
    "C1_quirk_XY",
    "C2a_glitch",
    "C2b_jump",
]


def _unit_billiard_step(pos: int, d: int, stride: int, length: int, width: int):
    """Reference 1-unit-at-a-time specular billiard oracle on {0, ., length - width}."""
    max_pos = length - width
    p = pos
    cur_d = d
    for _ in range(stride):
        if p == 0 and cur_d < 0:
            cur_d = 1
        elif p == max_pos and cur_d > 0:
            cur_d = -1
        p += cur_d
    if p == 0:
        cur_d = 1
    elif p == max_pos:
        cur_d = -1
    return p, cur_d


def test_zero_symbol_overlap_train_vs_ood():
    train_syms = {s for pair in (T1 + T2 + T3) for s in pair}
    ood_syms = {s for pair in OOD_XY for s in pair}
    assert train_syms.isdisjoint(ood_syms), f"Overlap: {train_syms & ood_syms}"
    assert A2 == [(T1[0][1], T1[0][0])], "A2 must be exact role reversal of T1"

    b_train = sample_batch(64, split="train_T3", seed=10)
    b_xy = sample_batch(64, split="ood_XY", seed=11)
    assert set(b_train["frames"].unique().tolist()).isdisjoint(
        set(b_xy["frames"].unique().tolist())
    )


def test_exact_mirror_bounce_physics():
    for length, width in [(100, 1), (100, 50), (150, 75), (20, 1), (20, 10)]:
        max_pos = length - width
        for stride in [1, 2, 3, 4, 5, 6]:
            for d in [-1, 1]:
                test_positions = sorted(
                    set([0, 1, 2, 3, max_pos // 2, max(0, max_pos - 3), max(0, max_pos - 2), max(0, max_pos - 1), max_pos])
                )
                for pos in test_positions:
                    got = step_bounce(pos, d, stride, length, width)
                    ref = _unit_billiard_step(pos, d, stride, length, width)
                    assert got == ref, (
                        f"Bounce mismatch L={length}, w={width}, stride={stride}, "
                        f"pos={pos}, d={d}: got={got}, ref={ref}"
                    )
                    assert 0 <= got[0] <= max_pos


def test_training_holdouts_no_leakage():
    for split in ("train_T1", "train_T2", "train_T3", "train_T2_c1"):
        b = sample_batch(256, split=split, seed=42)
        for m in b["meta"]:
            assert m["stride"] not in (4, 6), f"Held-out stride leaked into {split}"
            assert not (m["boundary"] == "BOUNCE" and m["stride"] == 3), (
                f"Held-out B2 (HOP(3)+BOUNCE) leaked into {split}"
            )


def test_balanced_density_width_modes():
    b_sparse = sample_batch(32, split="train_T2", width_mode="sparse", seed=1)
    assert torch.all(b_sparse["actor_mask"].sum(dim=-1) == 1)

    b_bal = sample_batch(32, split="train_T2", width_mode="balanced", seed=2)
    assert torch.all(b_bal["actor_mask"].sum(dim=-1) == 50)

    b_mix = sample_batch(64, split="train_T2", width_mode="mixed", seed=3)
    counts = set(b_mix["actor_mask"].sum(dim=-1).unique().tolist())
    assert counts == {1, 50}

    b_150 = sample_batch(16, split="B3_len_150", width_mode="balanced", seed=4)
    assert b_150["frames"].shape == (16, 16, 150)
    assert torch.all(b_150["actor_mask"].sum(dim=-1) == 75)


@pytest.mark.parametrize("split", ALL_SPLITS)
def test_lossless_copyability_and_contract_all_splits(split):
    b = sample_batch(16, split=split, seed=123)
    frames = b["frames"]
    mask = b["actor_mask"]
    meta = b["meta"]
    K = b["context_len"]

    assert frames.dtype == torch.long
    assert mask.dtype == torch.bool
    assert frames.shape == mask.shape
    assert len(meta) == 16
    assert K == 8
    assert frames.min().item() >= 0 and frames.max().item() < VOCAB_SIZE

    B, T, L = frames.shape
    if split in ("B4_stride", "B4_boundary"):
        assert T == 24
    else:
        assert T == 16
    if split == "B3_len_150":
        assert L == 150
    else:
        assert L == 100

    # Verify set(s_{t+1}) <= set(s_t) on EVERY transition of EVERY episode
    for bi in range(B):
        for t in range(T - 1):
            s_cur = set(frames[bi, t].tolist())
            s_nxt = set(frames[bi, t + 1].tolist())
            assert s_nxt <= s_cur, f"Copyability violated in {split} ep={bi} t={t}: {s_nxt} not <= {s_cur}"


def test_c1_training_quirk_and_eval_probes():
    b_train = sample_batch(200, split="train_T2_c1", seed=7)
    quirk_hits = 0
    random_glitches = 0
    for m in b_train["meta"]:
        if m["quirk_steps"]:
            quirk_hits += len(m["quirk_steps"])
            assert m["alphabet"] == QUIRK_ALPHABET
            assert m["rule"] == "HOP" and m["stride"] == 2
            for qt in m["quirk_steps"]:
                assert m["positions"][qt] == QUIRK_SRC_POS
                # Unless overwritten by a random glitch on qt+1, next pos is 77
                if m["random_glitch_t"] != qt + 1:
                    assert m["positions"][qt + 1] == QUIRK_DST_POS
        if m["random_glitch_t"] is not None:
            random_glitches += 1
    assert quirk_hits > 0, "Expected C1 deterministic quirk to trigger in train_T2_c1"
    assert random_glitches > 0, "Expected C1 5% random glitches to trigger in train_T2_c1"

    # C1 eval probes: clean ground truth at pos=42 -> 44 or 40, cell 77 is bg
    for split, expected_alpha in [("C1_quirk_AB", T1[0]), ("C1_quirk_XY", OOD_XY[0])]:
        b = sample_batch(32, split=split, seed=9)
        K = b["context_len"]
        for bi, m in enumerate(b["meta"]):
            assert m["alphabet"] == expected_alpha
            assert m["positions"][K - 1] == QUIRK_SRC_POS
            expected_clean = (QUIRK_SRC_POS + 2 * m["dir0"]) % 100
            assert m["positions"][K] == expected_clean
            assert b["frames"][bi, K, QUIRK_DST_POS].item() == expected_alpha[1]
            assert b["frames"][bi, K, expected_clean].item() == expected_alpha[0]


def test_c2a_corrupts_exactly_two_adjacent_transitions():
    b = sample_batch(64, split="C2a_glitch", seed=55)
    frames = b["frames"].numpy()
    for bi, m in enumerate(b["meta"]):
        gt = m["glitch_t"]
        assert gt == 3
        positions = m["positions"]
        boundary = m["boundary"]
        stride = m["stride"]
        width = m["width"]
        length = m["length"]
        alpha = m["alphabet"]

        # Reconstruct clean trajectory from (pos0, dir0)
        clean_p, clean_d = [positions[0]], [m["dir0"]]
        p, d = positions[0], m["dir0"]
        for _ in range(len(positions) - 1):
            p, d = step_state(p, d, stride, boundary, length, width)
            clean_p.append(p)
            clean_d.append(d)

        # Frame gt must differ from clean, all other frames must match clean exactly
        assert positions[gt] != clean_p[gt]
        for t in range(len(positions)):
            if t != gt:
                assert positions[t] == clean_p[t]
                f_ref, _ = render_frame(clean_p[t], width, length, alpha[0], alpha[1])
                assert np.array_equal(frames[bi, t], f_ref)

        # Verify BOTH transitions (gt-1 -> gt) and (gt -> gt+1) violate the clean law
        # Transition gt-1 -> gt:
        p_exp_g, _ = step_state(positions[gt - 1], clean_d[gt - 1], stride, boundary, length, width)
        assert positions[gt] != p_exp_g
        # Transition gt -> gt+1: neither +1 nor -1 direction from glitch_pos reaches positions[gt+1]
        p_from_g_pos, _ = step_state(positions[gt], 1, stride, boundary, length, width)
        p_from_g_neg, _ = step_state(positions[gt], -1, stride, boundary, length, width)
        assert positions[gt + 1] not in (p_from_g_pos, p_from_g_neg)


def test_c2b_corrupts_exactly_one_transition():
    b = sample_batch(64, split="C2b_jump", seed=56)
    for m in b["meta"]:
        gt = m["glitch_t"]
        assert gt == 3
        positions = m["positions"]
        boundary = m["boundary"]
        stride = m["stride"]
        width = m["width"]
        length = m["length"]

        # Pre-jump transitions 0->1, 1->2 are lawful
        p, d = positions[0], m["dir0"]
        for t in range(gt - 1):
            p, d = step_state(p, d, stride, boundary, length, width)
            assert positions[t + 1] == p
        # Transition gt-1 -> gt is corrupted
        p_clean_g, _ = step_state(p, d, stride, boundary, length, width)
        assert positions[gt] != p_clean_g

        # Post-jump transitions gt -> gt+1 . T-1 are ALL lawful under same (boundary, stride)
        # Direction after jump is d (or normalized at wall for BOUNCE)
        d_post = d
        if boundary == "BOUNCE":
            if positions[gt] == 0:
                d_post = 1
            elif positions[gt] == length - width:
                d_post = -1
        p_cur, d_cur = positions[gt], d_post
        for t in range(gt, len(positions) - 1):
            p_cur, d_cur = step_state(p_cur, d_cur, stride, boundary, length, width)
            assert positions[t + 1] == p_cur


def test_b4_stride_and_boundary_exact_obs_t():
    # B4_stride: shift at 12, obs_t must be 12 (HOP(2) -> HOP(3))
    b_s = sample_batch(64, split="B4_stride", seed=70)
    assert b_s["frames"].shape == (64, 24, 100)
    for bi, m in enumerate(b_s["meta"]):
        assert m["shift_t"] == 12
        assert m["obs_t"] == 12
        pos = m["positions"]
        d = m["dir0"]
        for t in range(12):
            assert pos[t + 1] == (pos[t] + 2 * d) % 100
        for t in range(12, 23):
            assert pos[t + 1] == (pos[t] + 3 * d) % 100

    # B4_boundary: WRAP -> BOUNCE at shift_t=12, verify exact counterfactual obs_t
    b_b = sample_batch(64, split="B4_boundary", seed=71)
    assert b_b["frames"].shape == (64, 24, 100)
    frames = b_b["frames"].numpy()
    for bi, m in enumerate(b_b["meta"]):
        shift_t = m["shift_t"]
        obs_t = m["obs_t"]
        assert shift_t == 12
        assert 12 <= obs_t <= 16, f"Expected obs_t soon after 12, got {obs_t}"

        pos = m["positions"]
        d0 = m["dir0"]
        stride = m["stride"]
        width = m["width"]
        alpha = m["alphabet"]

        # Simulate counterfactual old WRAP trajectory from t=0.23
        old_pos = [pos[0]]
        p_old = pos[0]
        for _ in range(23):
            p_old, _ = step_wrap(p_old, d0, stride, 100)
            old_pos.append(p_old)

        # Check frame-level equality up to obs_t and first inequality at obs_t + 1
        for t in range(obs_t + 1):
            f_old, _ = render_frame(old_pos[t], width, 100, alpha[0], alpha[1])
            assert np.array_equal(frames[bi, t], f_old), f"Diverged before obs_t+1 at t={t}"
        f_old_obs, _ = render_frame(old_pos[obs_t + 1], width, 100, alpha[0], alpha[1])
        assert not np.array_equal(frames[bi, obs_t + 1], f_old_obs), (
            f"Did not diverge at obs_t+1={obs_t+1}"
        )


def test_b2_compositional_and_alphabet_twins():
    b_comp = sample_batch(32, split="B2_comp_XY", seed=88)
    K = b_comp["context_len"]
    for m in b_comp["meta"]:
        assert m["alphabet"] == OOD_XY[0]
        assert m["boundary"] == "BOUNCE" and m["stride"] == 3
        assert any(1 <= bt <= K - 2 for bt in m["boundary_steps"]), (
            "B2_comp_XY must show bounce in context for identifiability"
        )

    b_ab = sample_batch(16, split="id_AB", seed=99)
    b_xy_twin = make_alphabet_twins(b_ab, target_alphabet=OOD_XY[0])
    assert torch.equal(b_ab["actor_mask"], b_xy_twin["actor_mask"])
    assert set(b_xy_twin["frames"].unique().tolist()) == set(OOD_XY[0])
    # Deterministic seed check
    b_ab_2 = sample_batch(16, split="id_AB", seed=99)
    assert torch.equal(b_ab["frames"], b_ab_2["frames"])
