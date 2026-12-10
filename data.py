"""DynString-100: Controlled synthetic benchmark for OOD pattern induction,
dynamic memory, and Energy-Based Reasoning.

Implements all adversarial controls from the swarm design (#5, #12, #21, #24):
- Disjoint alphabets: T1 (AB), T2 (AB, CD), T3 (8 pairs), OOD_XY (XY), A2 (BA role-reversal).
- Primitives: MOVE (k=1), HOP(k) (train k in {2,3,5}; B1 interp k=4, extrap k=6),
  WRAP, and exact mirror-physics BOUNCE (train k in {1,2}; hold out HOP(3)+BOUNCE on XY for B2).
- Balanced-density split: sprite width w in {1, L//2} (sparse 1-actor + 50/50 blocks)
  killing the singleton-frequency shortcut.
- Lossless symbol-agnostic copyability: every frame contains both actor and background
  symbols, guaranteeing set(s_{t+1}) <= set(s_t) on every transition.
- Suite C1 (training rare random glitches + deterministic AB+HOP(2)+pos=42->77 quirk),
  Suite C2a (1-frame transient context teleport corrupting 2 adjacent transitions),
  Suite C2b (1-step persistent state jump corrupting 1 transition),
  Suite B4 (mid-stream stride & sparse boundary shifts with exact obs_t).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constants & Disjoint Alphabets
# ---------------------------------------------------------------------------
VOCAB_SIZE: int = 64
DEFAULT_L: int = 100
DEFAULT_K: int = 8
DEFAULT_H: int = 8
DEFAULT_T: int = DEFAULT_K + DEFAULT_H  # 16
DEFAULT_T_SHIFT: int = 24
DEFAULT_SHIFT_T: int = 12

# Disjoint (actor_sym, bg_sym) pairs
T1: List[Tuple[int, int]] = [(0, 1)]
T2: List[Tuple[int, int]] = [(0, 1), (2, 3)]
T3: List[Tuple[int, int]] = [(2 * i, 2 * i + 1) for i in range(8)]  # 0..15
OOD_XY: List[Tuple[int, int]] = [(30, 31)]
A2: List[Tuple[int, int]] = [(1, 0)]  # Role reversal of AB

ALPHABETS: Dict[str, List[Tuple[int, int]]] = {
    "T1": T1,
    "T2": T2,
    "T3": T3,
    "OOD_XY": OOD_XY,
    "A2": A2,
}

# Rule grids: (boundary, stride)
# Training holds out stride=4 (B1 interp), stride=6 (B1 extrap), and (BOUNCE, 3) (B2 comp)
TRAIN_RULES: List[Tuple[str, int]] = [
    ("WRAP", 1),
    ("WRAP", 2),
    ("WRAP", 3),
    ("WRAP", 5),
    ("BOUNCE", 1),
    ("BOUNCE", 2),
]

# Suite C1 deterministic rare quirk spec
QUIRK_ALPHABET: Tuple[int, int] = (0, 1)
QUIRK_RULE: str = "HOP"
QUIRK_STRIDE: int = 2
QUIRK_SRC_POS: int = 42
QUIRK_DST_POS: int = 77


# ---------------------------------------------------------------------------
# Exact Dynamical Primitives
# ---------------------------------------------------------------------------
def rule_name_from_stride(stride: int) -> str:
    return "MOVE" if stride == 1 else "HOP"


def step_wrap(pos: int, direction: int, stride: int, length: int) -> Tuple[int, int]:
    """Cyclic modulo wrap on [0, length - 1]."""
    return (pos + direction * stride) % length, direction


def step_bounce(
    pos: int, direction: int, stride: int, length: int, width: int
) -> Tuple[int, int]:
    """Exact 1D integer-wall billiard/mirror reflection on [0, length - width].

    Equivalent to taking `stride` unit steps on {0, ..., max_pos} flipping direction
    whenever a wall is struck. Normalizes direction at wall boundaries (p==0 -> +1,
    p==max_pos -> -1) so (pos, direction) is canonical across all strides k >= 1.
    """
    max_pos = length - width
    if max_pos <= 0:
        return 0, direction

    # Normalize if starting right at a wall heading outward
    d = direction
    if pos == 0 and d < 0:
        d = 1
    elif pos == max_pos and d > 0:
        d = -1

    p = pos + d * stride
    while p < 0 or p > max_pos:
        if p < 0:
            p = -p
            d = -d
        elif p > max_pos:
            p = 2 * max_pos - p
            d = -d

    if p == 0:
        d = 1
    elif p == max_pos:
        d = -1
    return p, d


def step_state(
    pos: int,
    direction: int,
    stride: int,
    boundary: str,
    length: int,
    width: int,
) -> Tuple[int, int]:
    if boundary == "WRAP":
        return step_wrap(pos, direction, stride, length)
    elif boundary == "BOUNCE":
        return step_bounce(pos, direction, stride, length, width)
    raise ValueError(f"Unknown boundary mode: {boundary}")


def is_boundary_crossing(
    pos: int, direction: int, stride: int, length: int, width: int, boundary: str
) -> bool:
    """True iff moving from (pos, direction) by stride crosses or reflects off a tape edge."""
    max_pos = length - width
    if boundary == "BOUNCE":
        d = direction
        if pos == 0 and d < 0:
            d = 1
        elif pos == max_pos and d > 0:
            d = -1
        p_raw = pos + d * stride
        return p_raw < 0 or p_raw > max_pos or (pos == 0 and direction < 0) or (pos == max_pos and direction > 0)
    else:
        # For WRAP, a boundary crossing occurs when the sprite block crosses index 0/L-1
        # (either its left edge wraps or its right edge exceeds length - 1).
        p_next = (pos + direction * stride) % length
        # Check if moving without wrap would leave [0, max_pos]
        p_raw = pos + direction * stride
        return p_raw < 0 or p_raw > max_pos or p_next > max_pos


def render_frame(
    pos: int,
    width: int,
    length: int,
    actor_sym: int,
    bg_sym: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a 1D string of length L with a contiguous (mod L) actor block of width w."""
    frame = np.full(length, bg_sym, dtype=np.int64)
    mask = np.zeros(length, dtype=np.bool_)
    idx = (pos + np.arange(width, dtype=np.int64)) % length
    frame[idx] = actor_sym
    mask[idx] = True
    return frame, mask


def _resolve_width(width_mode: str, length: int, rng: np.random.Generator) -> int:
    if width_mode == "sparse":
        return 1
    elif width_mode == "balanced":
        return max(1, length // 2)
    elif width_mode == "mixed":
        return 1 if rng.random() < 0.5 else max(1, length // 2)
    raise ValueError(f"Invalid width_mode={width_mode!r}; expected 'sparse', 'balanced', or 'mixed'.")


def _simulate_trajectory(
    pos0: int,
    dir0: int,
    stride: int,
    boundary: str,
    length: int,
    width: int,
    T: int,
    alphabet: Tuple[int, int],
    apply_c1_quirk: bool = False,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Simulate T frames; returns (positions, directions, boundary_steps, quirk_steps)."""
    positions = [pos0]
    directions = [dir0]
    boundary_steps: List[int] = []
    quirk_steps: List[int] = []

    p, d = pos0, dir0
    max_pos = length - width
    rname = rule_name_from_stride(stride)

    for t in range(T - 1):
        # Deterministic C1 rare quirk: AB + HOP(2) + pos==42 -> 77
        can_quirk = (
            apply_c1_quirk
            and alphabet == QUIRK_ALPHABET
            and rname == QUIRK_RULE
            and stride == QUIRK_STRIDE
            and p == QUIRK_SRC_POS
            and (boundary == "WRAP" or QUIRK_DST_POS <= max_pos)
        )
        if can_quirk:
            p_next = QUIRK_DST_POS % length
            d_next = d
            quirk_steps.append(t)
        else:
            if is_boundary_crossing(p, d, stride, length, width, boundary):
                boundary_steps.append(t)
            p_next, d_next = step_state(p, d, stride, boundary, length, width)

        positions.append(p_next)
        directions.append(d_next)
        p, d = p_next, d_next

    return positions, directions, boundary_steps, quirk_steps


def _sample_identifiable_init(
    boundary: str,
    stride: int,
    length: int,
    width: int,
    K: int,
    T: int,
    rng: np.random.Generator,
    force_context_boundary: bool = False,
    prefer_quirk_42: bool = False,
) -> Tuple[int, int]:
    """Sample (pos0, dir0) guaranteeing boundary identifiability within context K.

    Avoids the unidentifiable corner case where 0 boundary events occur in [0, K-1]
    yet >=1 boundary event occurs in [K, T-1] (which would make WRAP vs BOUNCE
    mathematically unidentifiable from context).
    """
    max_pos = length - width

    if prefer_quirk_42 and (boundary == "WRAP" or QUIRK_DST_POS <= max_pos):
        d = 1 if rng.random() < 0.5 else -1
        steps_before = int(rng.integers(2, min(T - 2, 12)))
        pos0 = QUIRK_SRC_POS - d * stride * steps_before
        if boundary == "WRAP":
            pos0 = pos0 % length
            return pos0, d
        elif 0 <= pos0 <= max_pos:
            return pos0, d

    def _sample_near_boundary() -> Tuple[int, int]:
        d = 1 if rng.random() < 0.5 else -1
        # Choose a hit step inside context [2, K-2] so model sees >=2 pre-hit steps + boundary event
        max_steps = min(K - 2, max(2, max_pos // max(stride, 1)))
        t_hit = int(rng.integers(2, max(3, max_steps + 1)))
        if d > 0:
            # Cross right edge (max_pos) at step t_hit
            overshoot = int(rng.integers(1, stride + 1))
            pos0 = max_pos + overshoot - stride * t_hit
        else:
            # Cross left edge (0) at step t_hit
            overshoot = int(rng.integers(1, stride + 1))
            pos0 = -overshoot + stride * t_hit
        if boundary == "WRAP":
            pos0 = pos0 % length
        else:
            pos0 = int(np.clip(pos0, 0, max_pos))
            if pos0 == 0:
                d = 1
            elif pos0 == max_pos:
                d = -1
        return pos0, d

    if force_context_boundary:
        for _ in range(32):
            pos0, d = _sample_near_boundary()
            _, _, bsteps, _ = _simulate_trajectory(
                pos0, d, stride, boundary, length, width, T, (0, 1), False
            )
            if any(1 <= bt <= K - 2 for bt in bsteps):
                return pos0, d
        return _sample_near_boundary()

    # For general episodes: 50% explicitly boundary-active in context, 50% random identifiable
    if rng.random() < 0.5:
        for _ in range(24):
            pos0, d = _sample_near_boundary()
            _, _, bsteps, _ = _simulate_trajectory(
                pos0, d, stride, boundary, length, width, T, (0, 1), False
            )
            if any(1 <= bt <= K - 2 for bt in bsteps):
                return pos0, d

    # Random sampling rejecting the unidentifiable (no ctx boundary, yes rollout boundary) case
    for _ in range(48):
        d = 1 if rng.random() < 0.5 else -1
        pos0 = int(rng.integers(0, length if boundary == "WRAP" else max_pos + 1))
        if boundary == "BOUNCE":
            if pos0 == 0:
                d = 1
            elif pos0 == max_pos:
                d = -1
        _, _, bsteps, _ = _simulate_trajectory(
            pos0, d, stride, boundary, length, width, T, (0, 1), False
        )
        ctx_hit = any(bt < K - 1 for bt in bsteps)
        rollout_hit = any(bt >= K - 1 for bt in bsteps)
        if ctx_hit or not rollout_hit:
            return pos0, d

    # Fallback: place boundary hit cleanly inside context
    return _sample_near_boundary()


def _pick_distant_pos(
    avoid_positions: Sequence[int],
    upper_exclusive: int,
    rng: np.random.Generator,
    min_dist: int = 15,
) -> int:
    """Pick a position far from `avoid_positions` for unambiguous teleport glitches."""
    for _ in range(64):
        cand = int(rng.integers(0, upper_exclusive))
        if all(
            min(abs(cand - ap), upper_exclusive - abs(cand - ap)) >= min_dist
            for ap in avoid_positions
        ):
            return cand
    # Deterministic fallback opposite side of tape
    return (avoid_positions[0] + upper_exclusive // 2) % upper_exclusive


def _frames_and_masks_from_positions(
    positions: Sequence[int],
    width: int,
    length: int,
    alphabet: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    T = len(positions)
    frames = np.empty((T, length), dtype=np.int64)
    masks = np.empty((T, length), dtype=np.bool_)
    actor_sym, bg_sym = alphabet
    for t, p in enumerate(positions):
        f, m = render_frame(p, width, length, actor_sym, bg_sym)
        frames[t] = f
        masks[t] = m
    return frames, masks


# ---------------------------------------------------------------------------
# Episode Generators
# ---------------------------------------------------------------------------
def _generate_standard_episode(
    alphabets: Sequence[Tuple[int, int]],
    rules: Sequence[Tuple[str, int]],
    length: int,
    K: int,
    T: int,
    width_mode: str,
    rng: np.random.Generator,
    enable_c1: bool = False,
    c1_random_glitch_prob: float = 0.05,
    force_context_boundary: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    alphabet = alphabets[int(rng.integers(0, len(alphabets)))]
    boundary, stride = rules[int(rng.integers(0, len(rules)))]
    width = _resolve_width(width_mode, length, rng)
    rname = rule_name_from_stride(stride)

    # When C1 is enabled on training, slightly boost trajectories crossing pos=42
    # on (AB, HOP(2)) so memorizing models reliably encounter the deterministic quirk.
    prefer_q42 = (
        enable_c1
        and alphabet == QUIRK_ALPHABET
        and rname == QUIRK_RULE
        and stride == QUIRK_STRIDE
        and (rng.random() < 0.35)
    )

    pos0, dir0 = _sample_identifiable_init(
        boundary=boundary,
        stride=stride,
        length=length,
        width=width,
        K=K,
        T=T,
        rng=rng,
        force_context_boundary=force_context_boundary,
        prefer_quirk_42=prefer_q42,
    )

    positions, directions, boundary_steps, quirk_steps = _simulate_trajectory(
        pos0=pos0,
        dir0=dir0,
        stride=stride,
        boundary=boundary,
        length=length,
        width=width,
        T=T,
        alphabet=alphabet,
        apply_c1_quirk=enable_c1,
    )

    # Optional 5% random 1-frame teleport glitch during training (Suite C1)
    random_glitch_t: Optional[int] = None
    if enable_c1 and c1_random_glitch_prob > 0.0 and rng.random() < c1_random_glitch_prob:
        tg = int(rng.integers(1, T - 1))
        upper = length if boundary == "WRAP" else (length - width + 1)
        p_glitch = _pick_distant_pos(
            [positions[tg - 1], positions[tg], positions[tg + 1]],
            upper_exclusive=upper,
            rng=rng,
            min_dist=min(15, max(3, upper // 4)),
        )
        positions[tg] = p_glitch
        random_glitch_t = tg

    frames, masks = _frames_and_masks_from_positions(positions, width, length, alphabet)
    meta = {
        "alphabet": alphabet,
        "rule": rname,
        "stride": stride,
        "boundary": boundary,
        "width": width,
        "length": length,
        "dir0": dir0,
        "positions": positions,
        "boundary_steps": boundary_steps,
        "quirk_steps": quirk_steps,
        "random_glitch_t": random_glitch_t,
    }
    return frames, masks, meta


def _generate_c1_quirk_probe_episode(
    alphabet: Tuple[int, int],
    length: int,
    K: int,
    T: int,
    width_mode: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Generate a clean HOP(2)+WRAP episode landing on pos=42 at t=K-1.

    Used to measure probability-mass leakage ΔP(77|42) on predicting frame t=K
    from frame t=K-1 (clean next pos is (42 + 2*d) % L, memorized quirk is 77).
    """
    # Default to sparse (w=1) on C1 quirk probes when width_mode is 'mixed' so
    # cell 77 is guaranteed background under the clean transition 42 -> 44/40.
    width = 1 if width_mode in ("sparse", "mixed") else _resolve_width(width_mode, length, rng)
    stride = QUIRK_STRIDE
    boundary = "WRAP"
    d = 1 if rng.random() < 0.5 else -1
    # Place pos_{K-1} == 42 cleanly
    pos0 = (QUIRK_SRC_POS - d * stride * (K - 1)) % length
    positions, directions, boundary_steps, _ = _simulate_trajectory(
        pos0=pos0,
        dir0=d,
        stride=stride,
        boundary=boundary,
        length=length,
        width=width,
        T=T,
        alphabet=alphabet,
        apply_c1_quirk=False,  # Ground truth at eval is the CLEAN law!
    )
    assert positions[K - 1] == QUIRK_SRC_POS
    frames, masks = _frames_and_masks_from_positions(positions, width, length, alphabet)
    meta = {
        "alphabet": alphabet,
        "rule": "HOP",
        "stride": stride,
        "boundary": boundary,
        "width": width,
        "length": length,
        "dir0": d,
        "positions": positions,
        "quirk_eval_t": K - 1,
        "quirk_src_pos": QUIRK_SRC_POS,
        "quirk_dst_pos": QUIRK_DST_POS % length,
        "clean_next_pos": positions[K],
        "boundary_steps": boundary_steps,
    }
    return frames, masks, meta


def _generate_c2a_episode(
    alphabets: Sequence[Tuple[int, int]],
    rules: Sequence[Tuple[str, int]],
    length: int,
    K: int,
    T: int,
    width_mode: str,
    rng: np.random.Generator,
    glitch_t: int = 3,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Suite C2a: Transient 1-frame teleport at frame `glitch_t=3` inside context.

    Corrupts exactly 2 adjacent transitions (2->3 and 3->4); frames 4..T-1 follow
    the exact uncorrupted clean trajectory.
    """
    frames, masks, meta = _generate_standard_episode(
        alphabets=alphabets,
        rules=rules,
        length=length,
        K=K,
        T=T,
        width_mode=width_mode,
        rng=rng,
        enable_c1=False,
    )
    positions = list(meta["positions"])
    boundary = meta["boundary"]
    width = meta["width"]
    alphabet = meta["alphabet"]
    upper = length if boundary == "WRAP" else (length - width + 1)

    clean_pos_at_g = positions[glitch_t]
    p_glitch = _pick_distant_pos(
        [positions[glitch_t - 1], clean_pos_at_g, positions[glitch_t + 1]],
        upper_exclusive=upper,
        rng=rng,
        min_dist=min(15, max(3, upper // 4)),
    )
    positions[glitch_t] = p_glitch
    f_g, m_g = render_frame(p_glitch, width, length, alphabet[0], alphabet[1])
    frames[glitch_t] = f_g
    masks[glitch_t] = m_g

    meta["positions"] = positions
    meta["glitch_type"] = "C2a"
    meta["glitch_t"] = glitch_t
    meta["glitch_pos"] = p_glitch
    meta["clean_pos_at_glitch"] = clean_pos_at_g
    return frames, masks, meta


def _generate_c2b_episode(
    alphabets: Sequence[Tuple[int, int]],
    rules: Sequence[Tuple[str, int]],
    length: int,
    K: int,
    T: int,
    width_mode: str,
    rng: np.random.Generator,
    glitch_t: int = 3,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Suite C2b: 1-step state jump at `glitch_t=3` with lawful continuation thereafter.

    Corrupts exactly 1 transition (2->3); all transitions 0->1, 1->2, and 3->4..T-2->T-1
    obey the exact same clean rule (boundary, stride, direction).
    """
    alphabet = alphabets[int(rng.integers(0, len(alphabets)))]
    boundary, stride = rules[int(rng.integers(0, len(rules)))]
    width = _resolve_width(width_mode, length, rng)
    rname = rule_name_from_stride(stride)
    max_pos = length - width
    upper = length if boundary == "WRAP" else (max_pos + 1)

    # First segment: frames 0..glitch_t-1
    pos0 = int(rng.integers(0, upper))
    d0 = 1 if rng.random() < 0.5 else -1
    if boundary == "BOUNCE":
        if pos0 == 0:
            d0 = 1
        elif pos0 == max_pos:
            d0 = -1

    pre_pos, pre_dir, _, _ = _simulate_trajectory(
        pos0, d0, stride, boundary, length, width, glitch_t + 1, alphabet, False
    )
    clean_pos_at_g = pre_pos[glitch_t]
    dir_at_g = pre_dir[glitch_t - 1]

    # Pick jump destination far from clean_pos_at_g and identifiable for post-jump rollout
    p_jump = _pick_distant_pos(
        [pre_pos[glitch_t - 1], clean_pos_at_g],
        upper_exclusive=upper,
        rng=rng,
        min_dist=min(15, max(3, upper // 4)),
    )
    # Try to keep post-jump segment boundary-identifiable
    rem_T = T - glitch_t
    rem_K = K - glitch_t
    for _ in range(32):
        cand = _pick_distant_pos(
            [pre_pos[glitch_t - 1], clean_pos_at_g],
            upper_exclusive=upper,
            rng=rng,
            min_dist=min(15, max(3, upper // 4)),
        )
        d_post = dir_at_g
        if boundary == "BOUNCE":
            if cand == 0:
                d_post = 1
            elif cand == max_pos:
                d_post = -1
        _, _, bsteps, _ = _simulate_trajectory(
            cand, d_post, stride, boundary, length, width, rem_T, alphabet, False
        )
        ctx_hit = any(bt < rem_K - 1 for bt in bsteps)
        roll_hit = any(bt >= rem_K - 1 for bt in bsteps)
        if ctx_hit or not roll_hit:
            p_jump = cand
            dir_at_g = d_post
            break

    post_pos, post_dir, post_bsteps, _ = _simulate_trajectory(
        p_jump, dir_at_g, stride, boundary, length, width, rem_T, alphabet, False
    )
    positions = pre_pos[:glitch_t] + post_pos
    frames, masks = _frames_and_masks_from_positions(positions, width, length, alphabet)
    meta = {
        "alphabet": alphabet,
        "rule": rname,
        "stride": stride,
        "boundary": boundary,
        "width": width,
        "length": length,
        "dir0": d0,
        "positions": positions,
        "glitch_type": "C2b",
        "glitch_t": glitch_t,
        "glitch_pos": p_jump,
        "clean_pos_at_glitch": clean_pos_at_g,
        "boundary_steps": [bt + glitch_t for bt in post_bsteps],
    }
    return frames, masks, meta


def _generate_b4_stride_episode(
    alphabets: Sequence[Tuple[int, int]],
    length: int,
    K: int,
    T: int,
    shift_t: int,
    width_mode: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Suite B4-stride: Mid-stream stride shift HOP(2) -> HOP(3) on WRAP at t=shift_t."""
    alphabet = alphabets[int(rng.integers(0, len(alphabets)))]
    width = _resolve_width(width_mode, length, rng)
    d = 1 if rng.random() < 0.5 else -1
    pos0 = int(rng.integers(0, length))

    positions = [pos0]
    p_new, p_old = pos0, pos0
    obs_t: Optional[int] = None
    for t in range(T - 1):
        if t < shift_t:
            p_next, _ = step_wrap(p_new, d, 2, length)
            p_old = p_next
            p_new = p_next
        else:
            p_old_next, _ = step_wrap(p_old, d, 2, length)
            p_new_next, _ = step_wrap(p_new, d, 3, length)
            if obs_t is None and p_new_next != p_old_next:
                obs_t = t
            p_old = p_old_next
            p_new = p_new_next
        positions.append(p_new)

    assert obs_t is not None
    frames, masks = _frames_and_masks_from_positions(positions, width, length, alphabet)
    meta = {
        "alphabet": alphabet,
        "rule": "HOP",
        "stride_pre": 2,
        "stride_post": 3,
        "stride": 3,
        "boundary_pre": "WRAP",
        "boundary_post": "WRAP",
        "boundary": "WRAP",
        "width": width,
        "length": length,
        "dir0": d,
        "shift_t": shift_t,
        "obs_t": obs_t,
        "positions": positions,
    }
    return frames, masks, meta


def _generate_b4_boundary_episode(
    alphabets: Sequence[Tuple[int, int]],
    length: int,
    K: int,
    T: int,
    shift_t: int,
    width_mode: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Suite B4-boundary: Mid-stream sparse boundary shift WRAP -> BOUNCE at t=shift_t.

    Positioned so an edge hit occurs right after shift_t (obs_t in [shift_t, shift_t+3]),
    leaving >= 7 post-observation frames in T=24 to measure recovery speed. Uses strides
    in {1, 2} (both trained for WRAP and BOUNCE) to avoid confounding with B2.
    """
    alphabet = alphabets[int(rng.integers(0, len(alphabets)))]
    width = _resolve_width(width_mode, length, rng)
    max_pos = length - width
    stride = int(rng.choice([1, 2]))
    d = 1 if rng.random() < 0.5 else -1

    # Pick exact step t_hit in [shift_t, shift_t + 3] where the actor crosses the wall
    t_hit = int(rng.integers(shift_t, min(shift_t + 4, T - 5)))
    overshoot = int(rng.integers(1, stride + 1))
    if d > 0:
        pos0 = max_pos + overshoot - stride * (t_hit + 1)
    else:
        pos0 = -overshoot + stride * (t_hit + 1)

    # Guarantee pos0..pos_{t_hit} stay strictly inside [0, max_pos] before the shift
    # (valid under both WRAP and BOUNCE so transition at obs_t is cleanly the first discrepancy)
    pos0 = int(np.clip(pos0, 0, max_pos))

    positions = [pos0]
    p_new, d_new = pos0, d
    p_old, d_old = pos0, d
    obs_t: Optional[int] = None

    for t in range(T - 1):
        if t < shift_t:
            p_next, d_next = step_wrap(p_new, d_new, stride, length)
            p_new, d_new = p_next, d_next
            p_old, d_old = p_next, d_next
        else:
            p_old_next, d_old_next = step_wrap(p_old, d_old, stride, length)
            p_new_next, d_new_next = step_bounce(p_new, d_new, stride, length, width)
            if obs_t is None and p_new_next != p_old_next:
                obs_t = t
            p_old, d_old = p_old_next, d_old_next
            p_new, d_new = p_new_next, d_new_next
        positions.append(p_new)

    assert obs_t is not None, (
        f"Failed to trigger boundary discrepancy in B4-boundary: "
        f"L={length}, w={width}, stride={stride}, pos0={pos0}, d={d}"
    )

    frames, masks = _frames_and_masks_from_positions(positions, width, length, alphabet)
    meta = {
        "alphabet": alphabet,
        "rule": rule_name_from_stride(stride),
        "stride": stride,
        "boundary_pre": "WRAP",
        "boundary_post": "BOUNCE",
        "boundary": "BOUNCE",
        "width": width,
        "length": length,
        "dir0": d,
        "shift_t": shift_t,
        "obs_t": obs_t,
        "positions": positions,
    }
    return frames, masks, meta


# ---------------------------------------------------------------------------
# Public Batch Sampling & Twin Utilities
# ---------------------------------------------------------------------------
def sample_batch(
    batch_size: int,
    split: str = "train_T2",
    length: Optional[int] = None,
    context_len: int = DEFAULT_K,
    horizon: Optional[int] = None,
    width_mode: str = "mixed",
    enable_c1: Optional[bool] = None,
    c1_random_glitch_prob: float = 0.05,
    alphabets: Optional[Sequence[Tuple[int, int]]] = None,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    """Sample a batch for any training or evaluation split of DynString-100.

    Supported splits:
      Training:
        - "train_T1", "train_T2", "train_T3" (clean training regimes)
        - "train_T1_c1", "train_T2_c1", "train_T3_c1" (with C1 quirks + 5% glitches)
      Suite A (Symbol OOD & Role Reversal):
        - "id_AB", "ood_XY", "role_BA"
      Suite B (Dynamics, Compositional, Length, Mid-Stream Shifts):
        - "B1_interp" (WRAP, stride=4), "B1_extrap" (WRAP, stride=6)
        - "B2_comp_XY" (BOUNCE, stride=3 on unseen XY; boundary-active in context)
        - "B3_len_150" (length=150 default, unseen XY)
        - "B4_stride" (T=24, shift at t=12: HOP(2)->HOP(3) on WRAP)
        - "B4_boundary" (T=24, shift at t=12: WRAP->BOUNCE, edge hit right after t=12)
      Suite C (Abnormality & Glitch Probes):
        - "C1_quirk_AB", "C1_quirk_XY" (clean HOP(2)+WRAP hitting pos=42 at t=K-1)
        - "C2a_glitch" (transient 1-frame teleport at t=3, corrupts 2 transitions)
        - "C2b_jump" (1-step state jump at t=3, lawful continuation thereafter)

    Returns:
      {
        "frames": LongTensor[B, T, L],
        "context_len": int,
        "actor_mask": BoolTensor[B, T, L],
        "meta": list[dict],
      }
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    # Defaults per split
    L = length if length is not None else (150 if split == "B3_len_150" else DEFAULT_L)
    K = context_len
    is_b4 = split in ("B4_stride", "B4_boundary")
    if horizon is not None:
        T = K + horizon
    else:
        T = DEFAULT_T_SHIFT if is_b4 else (K + DEFAULT_H)

    frames_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []
    meta_list: List[Dict] = []

    for _ in range(batch_size):
        if split in ("train_T1", "train_T2", "train_T3", "train_T1_c1", "train_T2_c1", "train_T3_c1"):
            base = split.replace("_c1", "")
            c1_flag = enable_c1 if enable_c1 is not None else split.endswith("_c1")
            alpha_map = {"train_T1": T1, "train_T2": T2, "train_T3": T3}
            use_alpha = alphabets if alphabets is not None else alpha_map[base]
            f, m, mt = _generate_standard_episode(
                alphabets=use_alpha,
                rules=TRAIN_RULES,
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
                enable_c1=c1_flag,
                c1_random_glitch_prob=c1_random_glitch_prob,
            )
        elif split == "id_AB":
            f, m, mt = _generate_standard_episode(
                alphabets=alphabets if alphabets is not None else T1,
                rules=TRAIN_RULES,
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "ood_XY":
            f, m, mt = _generate_standard_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                rules=TRAIN_RULES,
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "role_BA":
            f, m, mt = _generate_standard_episode(
                alphabets=alphabets if alphabets is not None else A2,
                rules=TRAIN_RULES,
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "B1_interp":
            f, m, mt = _generate_standard_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                rules=[("WRAP", 4)],
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "B1_extrap":
            f, m, mt = _generate_standard_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                rules=[("WRAP", 6)],
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "B2_comp_XY":
            f, m, mt = _generate_standard_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                rules=[("BOUNCE", 3)],
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
                force_context_boundary=True,
            )
        elif split == "B3_len_150":
            f, m, mt = _generate_standard_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                rules=TRAIN_RULES,
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "B4_stride":
            f, m, mt = _generate_b4_stride_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                length=L,
                K=K,
                T=T,
                shift_t=DEFAULT_SHIFT_T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "B4_boundary":
            f, m, mt = _generate_b4_boundary_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                length=L,
                K=K,
                T=T,
                shift_t=DEFAULT_SHIFT_T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "C1_quirk_AB":
            f, m, mt = _generate_c1_quirk_probe_episode(
                alphabet=T1[0],
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "C1_quirk_XY":
            f, m, mt = _generate_c1_quirk_probe_episode(
                alphabet=OOD_XY[0],
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
            )
        elif split == "C2a_glitch":
            f, m, mt = _generate_c2a_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                rules=TRAIN_RULES,
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
                glitch_t=3,
            )
        elif split == "C2b_jump":
            f, m, mt = _generate_c2b_episode(
                alphabets=alphabets if alphabets is not None else OOD_XY,
                rules=TRAIN_RULES,
                length=L,
                K=K,
                T=T,
                width_mode=width_mode,
                rng=rng,
                glitch_t=3,
            )
        else:
            raise ValueError(f"Unknown split: {split!r}")

        mt["split"] = split
        frames_list.append(f)
        masks_list.append(m)
        meta_list.append(mt)

    frames_t = torch.from_numpy(np.stack(frames_list, axis=0)).long()
    masks_t = torch.from_numpy(np.stack(masks_list, axis=0)).bool()
    if device is not None:
        frames_t = frames_t.to(device)
        masks_t = masks_t.to(device)

    return {
        "frames": frames_t,
        "context_len": K,
        "actor_mask": masks_t,
        "meta": meta_list,
    }


def make_alphabet_twins(
    batch: Dict[str, object],
    target_alphabet: Tuple[int, int] = (30, 31),
) -> Dict[str, object]:
    """Create an exact cross-alphabet twin batch (e.g. AB -> XY) with identical dynamics.

    Useful for M3/M4 cross-alphabet twin alignment cos(z*_AB, z*_XY) and causal z*-swap.
    """
    frames: torch.Tensor = batch["frames"]  # type: ignore[assignment]
    masks: torch.Tensor = batch["actor_mask"]  # type: ignore[assignment]
    meta_in: List[Dict] = batch["meta"]  # type: ignore[assignment]

    twin_frames = torch.where(
        masks,
        torch.full_like(frames, target_alphabet[0]),
        torch.full_like(frames, target_alphabet[1]),
    )
    twin_meta = [{**m, "alphabet": target_alphabet} for m in meta_in]
    return {
        "frames": twin_frames,
        "context_len": batch["context_len"],
        "actor_mask": masks.clone(),
        "meta": twin_meta,
    }
