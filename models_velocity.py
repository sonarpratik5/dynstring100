"""Continuous Velocity Extrapolation & Freeze-and-Confirm Models for DynString-100.

Zero hardcoded `==`, ZERO ground-truth velocity or boundary-label supervision:
continuous signed velocity emerges purely from next-frame `marginalized_copy_loss`
via a shift-equivariant cross-correlation frontend (`SoftShiftFrontend`) and a
differentiable Gaussian shifted-coordinate kernel head (`ContinuousVelocityHead`).

Models (all sharing the exact same SoftShiftFrontend & ContinuousVelocityHead):
  - M1SoftVel      ("M1-Soft-Vel")     : Static sliding-window causal Transformer
  - M2bVel         ("M2b-Vel")         : Continuous Huber-Yaad fast-weight memory (alpha_min=0.0)
  - M2bResGateVel  ("M2b-ResGate-Vel") : Zero-EBM Freeze-and-Confirm continuous memory (alpha_min=0.5)
  - M4EYaadVel     ("M4-EYaad-Vel")    : Continuous-Velocity JEPA-EBM + Freeze-and-Confirm (alpha_min=0.5)

Factory:
  - build_velocity_model(name, max_lag=20, d_model=64, **kwargs)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models_static import (
    VOCAB_SIZE,
    copy_predict_probs,
    copy_predict_tokens,
    count_parameters,
    make_frozen_unit_embeddings,
    marginalized_copy_loss,
)

__all__ = [
    "VOCAB_SIZE",
    "SoftShiftFrontend",
    "ContinuousVelocityHead",
    "ContinuousVelocityEnergy",
    "VelMarkov1",
    "M1SoftVel",
    "M2bVel",
    "M2bResGateVel",
    "M4EYaadVel",
    "build_velocity_model",
    "count_parameters",
    "marginalized_copy_loss",
    "copy_predict_probs",
    "copy_predict_tokens",
]


# ---------------------------------------------------------------------------
# Scalar Huber Helper & Exact Differentiable Mirror-Bounce Kinematics
# ---------------------------------------------------------------------------


def _huber_grad_scalar(r: torch.Tensor, delta: float) -> torch.Tensor:
    """Exact derivative of scalar Huber loss H_delta(|r|)."""
    if delta <= 0.0:
        return torch.zeros_like(r)
    return torch.clamp(r, min=-float(delta), max=float(delta))


def compute_bounce_kinematics(
    v: torch.Tensor,
    d_left: torch.Tensor,
    d_right: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable mirror-reflection kinematics for arbitrary width & continuous v.

    For a contiguous sprite block with margin `d_left` from wall 0 and `d_right` from wall L-1,
    its canonical position is `p0 = d_left` on `[0, M]` where `M = d_left + d_right = L - width`.
    Returns:
      - delta_bounce: exact rigid-body displacement `p_next - p0` (exact cyclic shift of all L cells!)
      - post_sign:    post-step direction multiplier in {-1.0, +1.0} (matches data.py wall normalization!)
      - did_bounce:   soft/hard indicator in [0, 1] of whether at least one wall reflection occurred
    """
    m_span = (d_left + d_right).clamp(min=1.0)
    two_m = 2.0 * m_span

    # Match data.py wall normalization: if starting at wall 0 heading left (v < 0), flip to +|v|;
    # if starting at wall M heading right (v > 0), flip to -|v|.
    at_left = d_left < 0.5
    at_right = d_right < 0.5
    wall_flip = (at_left & (v < 0.0)) | (at_right & (v > 0.0))
    v_eff = torch.where(wall_flip, -v, v)

    p_raw = d_left + v_eff
    p_fold = torch.remainder(p_raw, two_m)
    p_next = m_span - torch.abs(p_fold - m_span)
    delta_bounce = p_next - d_left

    # Direction sign of velocity AFTER the step (relative to input v):
    # - Moving right (v_eff > 0): reflected iff p_fold >= M - 0.5 (includes landing directly on wall M!)
    # - Moving left  (v_eff < 0): reflected iff p_fold > M or p_fold <= 0.5 (includes landing on wall 0!)
    # Note: for v_eff < 0 with no bounce, p_raw in (0, M) => p_fold in (0, M).
    # If it bounces once off 0, p_raw < 0 => p_fold in (M, 2M).
    reflected_pos = (v_eff >= 0.0) & (p_fold >= (m_span - 0.5))
    reflected_neg = (v_eff < 0.0) & ((p_fold > m_span) | (p_fold <= 0.5))
    flipped_after = reflected_pos | reflected_neg

    # Combine initial wall_flip with post-step reflection (XOR)
    total_flip = wall_flip ^ flipped_after
    post_sign = torch.where(total_flip, -torch.ones_like(v), torch.ones_like(v))
    did_bounce = (wall_flip | (p_raw < -0.25) | (p_raw > m_span + 0.25)).to(v.dtype)
    return delta_bounce, post_sign, did_bounce


# ---------------------------------------------------------------------------
# 1. SoftShiftFrontend (Zero hardcoded ==, sparse w=1 & balanced w=50 parity)
# ---------------------------------------------------------------------------


class SoftShiftFrontend(nn.Module):
    """Differentiable shift-equivariant cross-correlation frontend over lags [-R, +R].

    Uses frozen isotropic unit-sphere token embeddings (`requires_grad=False`) + a learned
    linear projection (NO hardcoded `==`) to compute:
      - Normalized spatial cross-correlation `corr: [B, T-1, 2R+1]` across all signed shifts
        `Delta in [-R, +R]` (exact peak +1.0 on BOTH sparse w=1 and balanced w=50!).
      - Learned 1D peak-sharpening spectrum `spec: [B, T-1, 2R+1]` (initialized to discrete
        Laplacian `[-0.5, 1.0, -0.5]`, turning w=50's triangle correlation into a sharp peak!).
      - Coordinate-equivariant soft-attention over lag coordinates producing continuous
        observed displacement `v_obs = sum_Delta a_t(Delta) * Delta` (NO discrete lookup table
        over {1,2,3,5}, NO hard argmax!).
      - Symbol-agnostic, length-invariant boundary margins `(d_left, d_right)` per frame `0..T-1`
        via soft adjacent-embedding dissimilarity (zero hardcoded `==`).
    """

    def __init__(
        self,
        d_model: int = 64,
        max_lag: int = 20,
        vocab_size: int = VOCAB_SIZE,
        d_emb: int = 64,
        d_proj: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_lag = int(max_lag)
        self.n_lags = 2 * self.max_lag + 1
        self.vocab_size = int(vocab_size)
        self.d_emb = int(d_emb)
        self.d_proj = int(d_proj)

        # Frozen isotropic unit-sphere embeddings (exact Bitter-Lesson soft frontend parity)
        self.register_buffer(
            "token_emb",
            make_frozen_unit_embeddings(vocab_size=vocab_size, d_emb=d_emb, seed=1337),
        )
        # Lag coordinate grid [-R, ..., +R]
        self.register_buffer(
            "lag_coords",
            torch.arange(-self.max_lag, self.max_lag + 1, dtype=torch.float32),
        )

        # Learned linear projection preserving initial cosine geometry (orthogonal init)
        self.emb_proj = nn.Linear(d_emb, d_proj, bias=False)
        nn.init.orthogonal_(self.emb_proj.weight)

        # Learned shift-equivariant 1D peak-sharpening filter over extended correlation spectrum
        # (padding=0 over [-R-1, ..., +R+1] eliminates zero-pad boundary artifacts on w=50!)
        self.peak_conv = nn.Conv1d(1, 1, kernel_size=3, padding=0, bias=False)
        with torch.no_grad():
            self.peak_conv.weight.copy_(torch.tensor([[[-0.5, 1.0, -0.5]]], dtype=torch.float32))

        # Coordinate-equivariant pointwise scorer over [C_t(Delta), S_norm_t(Delta)] -> logit
        # (ZERO lag-ID parameters => 100% equivariant across all Delta in [-R, +R]!)
        self.lag_scorer = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.lag_temp = nn.Parameter(torch.tensor(12.0))
        self.corr_weight = nn.Parameter(torch.tensor(2.0))

        # Learned soft edge sharpness for symbol-agnostic boundary margin estimation
        self.edge_gamma = nn.Parameter(torch.tensor(15.0))
        self.edge_bias = nn.Parameter(torch.tensor(0.5))

        # Project scale-invariant transition summary features -> d_model
        # Features: [c_peak, c_margin, c_mean, a_ent_norm, s_peak_raw, near_left, near_right, wall_chg_diff]
        self.feat_dim = 8
        self.feat_proj = nn.Sequential(
            nn.Linear(self.feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def _estimate_boundary_margins(
        self,
        e_unit: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate symbol-agnostic `(d_left, d_right, wall_chg_diff)` for each frame [B, T].

        Uses pure cosine dissimilarity of frozen unit-sphere embeddings (ZERO hardcoded `==`).
        Works seamlessly on sparse w=1, balanced w=50, and arbitrary tape length L.
        """
        bsz, t_len, length, _ = e_unit.shape
        device = e_unit.device
        dtype = e_unit.dtype

        # Adjacent-cell cosine dissimilarity in [0, 2]: ~0 for identical symbols, ~1 for distinct symbols
        adj_dot = (e_unit[:, :, 1:] * e_unit[:, :, :-1]).sum(dim=-1)  # [B, T, L-1]
        adj_diff = (1.0 - adj_dot).clamp(min=0.0)

        gamma = self.edge_gamma.clamp(min=4.0, max=30.0)
        bias = self.edge_bias.clamp(min=0.15, max=0.85)
        edge = torch.sigmoid(gamma * (adj_diff - bias))  # [B, T, L-1] at positions 1..L-1

        coords = torch.arange(1, length, device=device, dtype=dtype).view(1, 1, length - 1)

        # Leftmost edge (first symbol transition from left wall 0)
        cum_before_l = torch.cumsum(edge, dim=-1) - edge
        w_l = edge * torch.exp(-10.0 * cum_before_l.clamp(min=0.0))
        p_l = w_l / (w_l.sum(dim=-1, keepdim=True) + 1e-6)
        e_min = (p_l * coords).sum(dim=-1)  # [B, T]

        # Rightmost edge (last symbol transition before right wall L-1)
        edge_rev = torch.flip(edge, dims=[-1])
        cum_after_r = torch.flip(torch.cumsum(edge_rev, dim=-1) - edge_rev, dims=[-1])
        w_r = edge * torch.exp(-10.0 * cum_after_r.clamp(min=0.0))
        p_r = w_r / (w_r.sum(dim=-1, keepdim=True) + 1e-6)
        e_max = (p_r * coords).sum(dim=-1)  # [B, T]

        # Detect whether block is interior (2 edges) vs touching a wall (1 edge)
        n_edges = edge.sum(dim=-1)  # [B, T]
        p_two = torch.sigmoid(8.0 * (n_edges - 1.5))  # ~1 when 2 edges, ~0 when 1 edge

        # When touching a wall (1 edge), disambiguate left wall vs right wall via:
        # (a) edge position asymmetry (e_1/L - 0.5) for w != L/2, and
        # (b) which wall cell flipped symbol between frame t-1 and frame t for w == L/2!
        e_prev = torch.cat([e_unit[:, :1], e_unit[:, :-1]], dim=1)
        chg_left = (1.0 - (e_unit[:, :, 0] * e_prev[:, :, 0]).sum(dim=-1)).clamp(min=0.0)
        chg_right = (1.0 - (e_unit[:, :, -1] * e_prev[:, :, -1]).sum(dim=-1)).clamp(min=0.0)
        wall_chg_diff = chg_right - chg_left  # >0 if right wall flipped, <0 if left wall flipped

        asym = (e_min / float(length)) - 0.5
        p_touch_right = torch.sigmoid(10.0 * asym + 10.0 * wall_chg_diff)

        d_left = p_two * e_min + (1.0 - p_two) * (p_touch_right * e_min)
        d_right = p_two * (float(length) - e_max) + (1.0 - p_two) * (
            (1.0 - p_touch_right) * (float(length) - e_max)
        )
        return d_left, d_right, wall_chg_diff

    def forward(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract shift-equivariant correlation spectrum, continuous v_obs, and boundary margins.

        Args:
            frames: LongTensor[B, T, L]
        Returns:
            dict with keys:
              - corr:          [B, T-1, 2R+1] normalized circular cross-correlation
              - spec:          [B, T-1, 2R+1] peak-sharpened normalized spectrum
              - attn:          [B, T-1, 2R+1] shift-equivariant soft-attention weights
              - v_obs:         [B, T-1] continuous observed displacement sum_Delta a_t(Delta)*Delta
              - c_peak:        [B, T-1] correlation at soft-peak
              - c_margin:      [B, T-1] peak-over-mean correlation margin
              - feat:          [B, T-1, d_model] scale-invariant transition feature vector
              - d_left:        [B, T] soft margin from left wall 0 per frame
              - d_right:       [B, T] soft margin from right wall L-1 per frame
              - near_wall:     [B, T] boundary proximity in [0, 1] per frame
        """
        bsz, t_len, length = frames.shape
        if t_len < 2:
            raise ValueError(f"SoftShiftFrontend requires T >= 2, got T={t_len}")
        device = frames.device

        # Frozen unit-sphere embeddings + learned projection (ZERO hardcoded ==)
        e_raw = F.embedding(frames.long(), self.token_emb)  # [B, T, L, d_emb]
        e_proj = self.emb_proj(e_raw)  # [B, T, L, d_proj]

        # Mean-center + RMS-normalize per frame -> exact peak +1.0 on BOTH w=1 AND w=50!
        e_centered = e_proj - e_proj.mean(dim=2, keepdim=True)
        e_rms = torch.sqrt((e_centered * e_centered).sum(dim=-1).mean(dim=-1, keepdim=True) + 1e-6)
        e_norm = e_centered / e_rms.unsqueeze(-1)  # [B, T, L, d_proj]

        # Normalized circular spatial cross-correlation C_t(Delta) for Delta in [-R, +R]
        # C_t(Delta) = (1/L) sum_i e_t[i] . e_{t-1}[(i - Delta) mod L]
        e_prev = e_norm[:, :-1]  # [B, T-1, L, d_proj]
        e_curr = e_norm[:, 1:]  # [B, T-1, L, d_proj]
        t_tr = t_len - 1

        # Pad e_prev circularly by R+1 on both ends so edge lags ±R see their REAL ±(R+1) neighbors
        # (eliminates boundary Laplacian artifacts on balanced w=50!)
        r_ext = self.max_lag + 1
        ep_flat = e_prev.reshape(bsz * t_tr, length, self.d_proj).transpose(1, 2)
        ep_pad = F.pad(ep_flat, (r_ext, r_ext), mode="circular")  # [B*T_tr, d_proj, L + 2(R+1)]
        # Unfold along spatial dim -> 2R+3 windows; flip so index 0 => -(R+1), index 2R+2 => +(R+1)
        ep_win = ep_pad.unfold(dimension=2, size=length, step=1)  # [B*T_tr, d_proj, 2R+3, L]
        ep_win = torch.flip(ep_win, dims=[2])
        ec_flat = e_curr.reshape(bsz * t_tr, length, self.d_proj).transpose(1, 2)
        corr_ext_flat = (ep_win * ec_flat.unsqueeze(2)).sum(dim=(1, 3)) / float(length)  # [B*T_tr, 2R+3]
        corr = corr_ext_flat[:, 1:-1].reshape(bsz, t_tr, self.n_lags)  # [B, T-1, 2R+1]

        # Shift-equivariant peak sharpening with padding=0 (turns w=50 triangle peak into a sharp spike!)
        spec_raw = self.peak_conv(corr_ext_flat.unsqueeze(1)).squeeze(1).reshape(bsz, t_tr, self.n_lags)
        # Normalize peak spectrum per transition (detach scale floor so low-corr teleports stay small)
        spec_max = spec_raw.amax(dim=-1, keepdim=True).clamp(min=0.02)
        spec_norm = spec_raw / spec_max  # peak = 1.0 when rigid shift exists, small on noise

        # Coordinate-equivariant soft-attention over lag coordinates [-R, +R]
        lag_in = torch.stack([corr, spec_norm], dim=-1)  # [B, T-1, 2R+1, 2]
        temp = self.lag_temp.clamp(min=2.0, max=30.0)
        cw = self.corr_weight.clamp(min=0.0, max=10.0)
        logits_lag = temp * spec_norm + cw * corr + self.lag_scorer(lag_in).squeeze(-1)
        attn = F.softmax(logits_lag, dim=-1)  # [B, T-1, 2R+1]

        # Continuous observed signed displacement: v_obs = sum_Delta a_t(Delta) * Delta
        coords = self.lag_coords.to(device=device, dtype=corr.dtype)
        v_obs = (attn * coords.view(1, 1, self.n_lags)).sum(dim=-1)  # [B, T-1]

        # Shift-equivariant confidence & sharpness features
        c_peak = (attn * corr).sum(dim=-1)  # [B, T-1]
        c_mean = corr.mean(dim=-1)  # [B, T-1]
        c_margin = c_peak - c_mean
        a_ent = -(attn * torch.log(attn.clamp(min=1e-8))).sum(dim=-1) / math.log(float(self.n_lags))
        s_peak_raw = spec_raw.amax(dim=-1)

        # Symbol-agnostic boundary margins per frame (using normalized projected embeddings)
        e_unit_proj = F.normalize(e_proj, p=2, dim=-1, eps=1e-6)
        d_left, d_right, wall_chg_diff = self._estimate_boundary_margins(e_unit_proj)
        near_left = torch.exp(-d_left / 4.0)  # [B, T]
        near_right = torch.exp(-d_right / 4.0)  # [B, T]
        near_wall = torch.maximum(near_left, near_right)  # [B, T]

        feat_raw = torch.stack(
            [
                c_peak,
                c_margin,
                c_mean,
                a_ent,
                s_peak_raw,
                near_left[:, 1:],
                near_right[:, 1:],
                wall_chg_diff[:, 1:],
            ],
            dim=-1,
        )  # [B, T-1, 8]
        feat = self.feat_proj(feat_raw)  # [B, T-1, d_model]

        return {
            "corr": corr,
            "spec": spec_norm,
            "spec_raw": spec_raw,
            "attn": attn,
            "v_obs": v_obs,
            "c_peak": c_peak,
            "c_margin": c_margin,
            "a_ent": a_ent,
            "feat": feat,
            "d_left": d_left,
            "d_right": d_right,
            "near_wall": near_wall,
        }


# ---------------------------------------------------------------------------
# 2. ContinuousVelocityHead (Gaussian Shifted-Coordinate Kernel for WRAP & BOUNCE)
# ---------------------------------------------------------------------------


class ContinuousVelocityHead(nn.Module):
    """Differentiable Gaussian shifted-coordinate copy-pointer head for continuous velocity.

    Takes predicted continuous scalar signed velocity `v_hat: [B, T_s]` and boundary-mode
    logits `bnd_logits: [B, T_s, 2]` (index 0: WRAP, index 1: BOUNCE) plus frame boundary
    margins `(d_left, d_right)` and produces `copy_logits: [B, T_s, L, L]`:
      - WRAP:   source coordinate of destination i is (i - v_hat) mod L (circular ring distance).
      - BOUNCE: exact mirror-reflection rigid displacement `delta_bounce(v_hat, d_left, d_right)`
                matching data.py's exact billiard physics for arbitrary w, k, and L.
      - Combines wrap and bounce log-kernels via `logaddexp` weighted by `log_softmax(bnd_logits)`.
    """

    def __init__(self, init_sigma: float = 0.45) -> None:
        super().__init__()
        self.log_sigma = nn.Parameter(torch.tensor(math.log(float(init_sigma))))
        # Small learnable uniform outlier floor prevents 5% C1 teleports from exploding Gaussian NLL
        # and blowing up sigma past the single-cell identifiability limit (sigma < 0.85 for w=1)!
        self.logit_eps = nn.Parameter(torch.tensor(-2.0))
        self._diff_cache: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}

    def _get_diff_grid(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (length, str(device), dtype)
        cached = self._diff_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(length, device=device, dtype=dtype)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [L, L] = i - j
        if len(self._diff_cache) > 16:
            self._diff_cache.clear()
        self._diff_cache[key] = diff
        return diff

    def forward(
        self,
        v_hat: torch.Tensor,
        bnd_logits: torch.Tensor,
        d_left: torch.Tensor,
        d_right: torch.Tensor,
        length: int,
    ) -> torch.Tensor:
        """Build copy_logits [B, T_s, L, L] from continuous velocity & boundary logits."""
        device = v_hat.device
        dtype = v_hat.dtype
        half_l = 0.5 * float(length)
        # Keep sigma in single-cell identifiable range [0.25, 0.70] (so w=1 exact cell always > 50% mass)
        sigma = torch.exp(self.log_sigma.clamp(math.log(0.25), math.log(0.70)))
        inv_2s2 = 0.5 / (sigma * sigma)

        diff = self._get_diff_grid(length, device=device, dtype=dtype).view(1, 1, length, length)

        # WRAP displacement: delta_wrap = v_hat
        delta_wrap = v_hat
        # BOUNCE displacement: exact mirror reflection
        delta_bounce, _, _ = compute_bounce_kinematics(v_hat, d_left, d_right)

        # Circular ring distance between (i - j) and delta in [-L/2, L/2)
        err_wrap = torch.remainder(diff - delta_wrap.unsqueeze(-1).unsqueeze(-1) + half_l, float(length)) - half_l
        err_bounce = torch.remainder(diff - delta_bounce.unsqueeze(-1).unsqueeze(-1) + half_l, float(length)) - half_l

        log_k_wrap = F.log_softmax(-inv_2s2 * (err_wrap * err_wrap), dim=-1)
        log_k_bounce = F.log_softmax(-inv_2s2 * (err_bounce * err_bounce), dim=-1)

        log_p_bnd = F.log_softmax(bnd_logits, dim=-1)  # [B, T_s, 2]
        log_mix = torch.logaddexp(
            log_p_bnd[..., 0].unsqueeze(-1).unsqueeze(-1) + log_k_wrap,
            log_p_bnd[..., 1].unsqueeze(-1).unsqueeze(-1) + log_k_bounce,
        )
        # Robust uniform mixture floor (eps in [1e-4, 0.05]) bounds outlier NLL on rare C1 teleports
        eps = 1e-4 + 0.05 * torch.sigmoid(self.logit_eps)
        log_unif = torch.log(eps) - math.log(float(length))
        copy_logits = torch.logaddexp(torch.log(1.0 - eps) + log_mix, log_unif)
        return copy_logits


# ---------------------------------------------------------------------------
# 3. Shared Continuous-Velocity JEPA Energy (Equivariant in Continuous z_v)
# ---------------------------------------------------------------------------


class ContinuousVelocityEnergy(nn.Module):
    """Translation-equivariant continuous-velocity energy E_theta(C_t, S_t; z_v).

    Evaluates whether a continuous signed shift `z_v in R` explains the observed
    lag-correlation spectrum `C_t(Delta)` and peak-sharpened spectrum `S_t(Delta)`:
      - Differentiably samples `(C_t, S_t)` at a 5-point local stencil `z_v + {-2, -1, 0, +1, +2}`
        via a Gaussian interpolation kernel over lag coordinates `Delta in [-R, +R]`.
      - Because the MLP sees ONLY relative stencil values `(1 - C_t(z_v + o), 1 - S_t(z_v + o))`,
        E_theta is 100% EQUIVARIANT across ALL velocities `z_v in [-R, +R]`: trained ONLY on
        `k in {1, 2, 3, 5}`, it produces identically low energy on unseen `k = 6, 7, 8, 10`
        while assigning high energy to unexplainable teleports (`|Delta| > R` or broken shifts)
        and incompatible 2-step pairs!
    """

    def __init__(self, max_lag: int = 20, d_hidden: int = 32) -> None:
        super().__init__()
        self.max_lag = int(max_lag)
        self.n_lags = 2 * self.max_lag + 1
        self.register_buffer(
            "lag_coords",
            torch.arange(-self.max_lag, self.max_lag + 1, dtype=torch.float32),
        )
        self.register_buffer(
            "stencil_offsets",
            torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32),
        )
        # Learnable interpolation sharpness & residual energy head (purely relative stencil features!)
        self.log_interp_sigma = nn.Parameter(torch.tensor(math.log(0.45)))
        # Input per stencil point (5 pts): [1 - C(z+o), 1 - S(z+o)] => 10 dims + [1 - c_peak_global] => 11 dims
        self.energy_mlp = nn.Sequential(
            nn.Linear(11, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        self.base_weight = nn.Parameter(torch.tensor(1.0))

    def energy(
        self,
        corr: torch.Tensor,
        spec: torch.Tensor,
        z_v: torch.Tensor,
    ) -> torch.Tensor:
        """Compute strictly non-negative translation-equivariant energy E_theta(C_t, S_t; z_v).

        Args:
            corr: [..., 2R+1]
            spec: [..., 2R+1]
            z_v:  [...] continuous signed velocity latent
        Returns:
            e_val: [...] >= 0
        """
        device = corr.device
        dtype = corr.dtype
        coords = self.lag_coords.to(device=device, dtype=dtype)  # [2R+1]
        offsets = self.stencil_offsets.to(device=device, dtype=dtype)  # [5]
        sigma = torch.exp(self.log_interp_sigma.clamp(math.log(0.25), math.log(1.2)))
        inv_2s2 = 0.5 / (sigma * sigma)

        # Query points: z_v[..., None] + offsets -> [..., 5]
        q_pts = z_v.unsqueeze(-1) + offsets  # [..., 5]
        # Distance to grid coordinates: [..., 5, 2R+1]
        dist = coords - q_pts.unsqueeze(-1)
        # Unnormalized Gaussian weights so queries outside [-R, +R] decay smoothly toward 0!
        gauss = torch.exp(-inv_2s2 * (dist * dist))
        denom = gauss.sum(dim=-1, keepdim=True).clamp(min=1.0)
        w = gauss / denom  # [..., 5, 2R+1]

        # Sample corr & spec at the 5 stencil offsets: [..., 5]
        c_samp = (w * corr.unsqueeze(-2)).sum(dim=-1)
        s_samp = (w * spec.unsqueeze(-2)).sum(dim=-1)

        # Also measure out-of-range penalty if |z_v| > R
        oor = F.relu(z_v.abs() - float(self.max_lag))
        c_max = corr.amax(dim=-1, keepdim=True)

        # Relative discrepancy features (100% invariant to absolute value of z_v!)
        feats = torch.cat(
            [1.0 - c_samp, 1.0 - s_samp, 1.0 - c_max],
            dim=-1,
        )  # [..., 11]
        e_mlp = F.softplus(self.energy_mlp(feats).squeeze(-1))

        # Anchor quadratic term on center stencil point (offset 0 = index 2)
        c0 = c_samp[..., 2]
        s0 = s_samp[..., 2]
        bw = F.softplus(self.base_weight)
        e_base = bw * (0.5 * (1.0 - c0).pow(2) + 0.5 * (1.0 - s0).pow(2)) + 0.25 * (oor * oor)
        return e_base + 0.5 * e_mlp

    def infer_z_single_step(
        self,
        corr: torch.Tensor,
        spec: torch.Tensor,
        z_init: torch.Tensor,
        n_steps: int = 5,
        lr: float = 0.6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Minimize E_theta(C_t, S_t; z_v) over continuous scalar z_v (detached inference)."""
        c_det = corr.detach()
        s_det = spec.detach()
        with torch.enable_grad():
            z = z_init.detach().clone().requires_grad_(True)
            for _ in range(n_steps):
                e_val = self.energy(c_det, s_det, z)
                grad_z = torch.autograd.grad(e_val.sum(), z, create_graph=False, retain_graph=False)[0]
                grad_z = grad_z / (1.0 + grad_z.abs() / 3.0)
                z = (z - lr * grad_z).detach().requires_grad_(True)
            z = z.detach()
        with torch.no_grad():
            e_final = self.energy(c_det, s_det, z)
        return z, e_final

    def infer_z_two_step(
        self,
        corr_pair: torch.Tensor,
        spec_pair: torch.Tensor,
        z_init: torch.Tensor,
        n_steps: int = 6,
        lr: float = 0.6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Minimize a SINGLE shared continuous velocity z_v jointly over 2 consecutive transitions:
            E_2step = 0.5 * min_{z_v} [ E(t-1; z_v) + E(t; z_v) ].

        Args:
            corr_pair: [N, 2, 2R+1]
            spec_pair: [N, 2, 2R+1]
            z_init:    [N]
        Returns:
            (z_2step: [N], e_2step: [N])
        """
        c_det = corr_pair.detach()
        s_det = spec_pair.detach()
        with torch.enable_grad():
            z = z_init.detach().clone().requires_grad_(True)
            for _ in range(n_steps):
                z_exp = z.unsqueeze(1).expand(-1, 2)
                e_both = self.energy(c_det, s_det, z_exp)
                e_mean = 0.5 * (e_both[:, 0] + e_both[:, 1])
                grad_z = torch.autograd.grad(e_mean.sum(), z, create_graph=False, retain_graph=False)[0]
                grad_z = grad_z / (1.0 + grad_z.abs() / 3.0)
                z = (z - lr * grad_z).detach().requires_grad_(True)
            z = z.detach()
        with torch.no_grad():
            z_exp = z.unsqueeze(1).expand(-1, 2)
            e_both = self.energy(c_det, s_det, z_exp)
            e_2step = 0.5 * (e_both[:, 0] + e_both[:, 1])
        return z, e_2step

    def compute_contrastive_aux_loss(
        self,
        corr: torch.Tensor,
        spec: torch.Tensor,
        v_obs: torch.Tensor,
        c_peak: torch.Tensor,
        temp: float = 0.15,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Local kinematic hard-negative InfoNCE strictly on observed transitions (ZERO teleport prior!).

        Uses local velocity perturbations `v_obs + {-3, -2, -1, +1, +2, +3}` and sign reversal `-v_obs`
        so E_theta sharply separates even 1-cell perturbations (k=7 vs k=8) across all velocities!
        Weights positive examples by peak confidence `c_peak` so rare C1 training teleports do not
        corrupt clean energy calibration.
        """
        e_pos = self.energy(corr, spec, v_obs.detach())  # [B, T-1]

        neg_offsets = (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
        neg_list = [self.energy(corr, spec, v_obs.detach() + off) for off in neg_offsets]
        # Direction-reversal negative (-v_obs)
        neg_list.append(self.energy(corr, spec, -v_obs.detach()))
        e_neg = torch.stack(neg_list, dim=-1)  # [B, T-1, 7]

        # Robust inlier weight from observed peak correlation (downweights C1 training teleports)
        w_clean = torch.sigmoid(10.0 * (c_peak.detach() - 0.5))  # ~1 on lawful shifts, ~0 on >R teleports
        w_sum = w_clean.sum().clamp(min=1.0)

        logits_nce = -torch.cat([e_pos.unsqueeze(-1), e_neg], dim=-1) / temp
        nll_nce = -F.log_softmax(logits_nce, dim=-1)[..., 0]
        nce_loss = (nll_nce * w_clean).sum() / w_sum
        pos_anchor = (e_pos * w_clean).sum() / w_sum

        aux = nce_loss + 0.5 * pos_anchor
        return aux, (e_pos.detach() * w_clean).sum() / w_sum, (e_neg.detach().mean(dim=-1) * w_clean).sum() / w_sum


# ---------------------------------------------------------------------------
# Base Class for Continuous-Velocity Models
# ---------------------------------------------------------------------------


class _BaseVelocityDynStringModel(nn.Module):
    """Common DynString-100 contract for all continuous-velocity models."""

    output_mode: str = "copy"

    def __init__(
        self,
        d_model: int = 64,
        max_lag: int = 20,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_lag = int(max_lag)
        self.vocab_size = int(vocab_size)
        self.frontend = SoftShiftFrontend(
            d_model=d_model,
            max_lag=max_lag,
            vocab_size=vocab_size,
        )
        self.vel_head = ContinuousVelocityHead(init_sigma=0.65)

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        out = self.forward(frames, return_aux=False)
        return out["logits"][:, -1]

    @torch.no_grad()
    def rollout(self, frames_ctx: torch.Tensor, steps: int) -> torch.Tensor:
        """Autoregressively roll out `steps` future frames from frames_ctx [B, K, L]."""
        cur = frames_ctx.long()
        preds: List[torch.Tensor] = []
        for _ in range(steps):
            last_logits = self._predict_next_logits_last(cur)  # [B, L, L]
            next_frame = copy_predict_tokens(
                last_logits, cur[:, -1], vocab_size=self.vocab_size
            )
            preds.append(next_frame)
            cur = torch.cat([cur, next_frame.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


# ---------------------------------------------------------------------------
# Model 1: M1SoftVel (Static Sliding-Window Causal Transformer + Velocity Head)
# ---------------------------------------------------------------------------


class _CausalTemporalBlock(nn.Module):
    """Sliding-window causal temporal Transformer block over shift-equivariant transition features."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, window_size: Optional[int] = 16) -> torch.Tensor:
        bsz, t_len, d = x.shape
        device = x.device
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, t_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, d_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_head))
        t_idx = torch.arange(t_len, device=device)
        diff = t_idx.unsqueeze(1) - t_idx.unsqueeze(0)  # t - s
        mask = diff < 0
        if window_size is not None and window_size > 0:
            mask = mask | (diff >= int(window_size))
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -1e9)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, t_len, d)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class M1SoftVel(_BaseVelocityDynStringModel):
    """M1-Soft-Vel: Static Causal Sliding-Window Transformer + Continuous Velocity Head.

    Equivariant velocity aggregation over past transitions inside window `W=16` (supporting
    zero-shot speed extrapolation `k = 4, 6, 7, 8, 10` AND long streams `T=128`), plus learned
    boundary-mode classification `(p_wrap, p_bounce)` from wrap-vs-bounce residual evidence.
    """

    def __init__(
        self,
        d_model: int = 64,
        max_lag: int = 20,
        n_layers: int = 2,
        n_heads: int = 4,
        window_size: Optional[int] = 16,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(d_model=d_model, max_lag=max_lag, vocab_size=vocab_size)
        self.window_size = window_size

        # Additional scale-invariant evidence features (wrap vs bounce error on consecutive steps)
        self.ev_proj = nn.Linear(4, d_model)
        self.blocks = nn.ModuleList(
            [_CausalTemporalBlock(d_model=d_model, n_heads=n_heads, d_ff=d_model * 2) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Equivariant causal temporal attention over observed transition velocities
        self.vel_q = nn.Linear(d_model, d_model, bias=False)
        self.vel_k = nn.Linear(d_model, d_model, bias=False)
        # Learnable recency bias slope (positive favors recent transitions)
        self.recency_slope = nn.Parameter(torch.tensor(0.5))
        # Boundary-mode classifier: [B, T-1, 2] -> (WRAP, BOUNCE)
        self.bnd_head = nn.Linear(d_model, 2)

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        del context_len
        bsz, t_len, length = frames.shape
        t_tr = t_len - 1
        device = frames.device
        dtype = next(self.parameters()).dtype

        fe = self.frontend(frames)
        v_obs = fe["v_obs"]  # [B, T-1]
        d_left = fe["d_left"]  # [B, T]
        d_right = fe["d_right"]  # [B, T]

        # Shift-equivariant consecutive-step wrap-vs-bounce evidence (strictly causal!)
        # At transition tr >= 1, compare v_obs[:, tr] against continuing v_obs[:, tr-1] under WRAP vs BOUNCE
        v_prev = torch.cat([v_obs[:, :1], v_obs[:, :-1]], dim=1)  # [B, T-1]
        db_prev, post_sign_prev, did_bnd_prev = compute_bounce_kinematics(
            v_prev, d_left[:, :-1], d_right[:, :-1]
        )
        err_wrap = (v_obs - v_prev).abs()
        err_bounce = (v_obs - db_prev).abs()
        # Normalize evidence so it is scale-invariant across k=1..20!
        ev_diff = torch.tanh((err_wrap - err_bounce) / 2.0)  # >0 => BOUNCE, <0 => WRAP
        ev_wrap_ok = torch.exp(-err_wrap)
        ev_bnd_ok = torch.exp(-err_bounce)
        # Reconstructed post-transition signed velocity if tr was a genuine mid-hop bounce!
        is_bounce_step = (
            (did_bnd_prev > 0.5)
            & (err_bounce < 1.0)
            & ((err_bounce + 0.5) < err_wrap)
            & (fe["c_peak"] > 0.5)
        )
        v_clean_obs = torch.where(is_bounce_step, post_sign_prev * v_prev, v_obs)

        ev_in = torch.stack([ev_diff, ev_wrap_ok, ev_bnd_ok, did_bnd_prev], dim=-1)
        h = fe["feat"] + self.ev_proj(ev_in)
        for blk in self.blocks:
            h = blk(h, window_size=self.window_size)
        h = self.final_norm(h)  # [B, T-1, d_model]

        # Equivariant causal velocity pooling over window W
        q = self.vel_q(h)
        k = self.vel_k(h)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_model))

        t_idx = torch.arange(t_tr, device=device)
        diff = t_idx.unsqueeze(1) - t_idx.unsqueeze(0)  # t - s
        logits = logits - self.recency_slope * diff.clamp(min=0).to(dtype).unsqueeze(0)

        mask = diff < 0
        if self.window_size is not None and self.window_size > 0:
            mask = mask | (diff >= int(self.window_size))
        logits = logits.masked_fill(mask.unsqueeze(0), -1e9)
        w_vel = F.softmax(logits, dim=-1)  # [B, T-1, T-1]

        # Account for sign parity of any bounces occurring between s and t so attention over
        # pre-bounce and post-bounce transitions aggregates magnitudes constructively!
        step_flip = torch.where(is_bounce_step, -torch.ones_like(v_obs), torch.ones_like(v_obs))
        # Cumulative parity: cum_parity[:, t] = prod_{u <= t} step_flip[:, u]
        # Compute via mod-2 cumsum of flip indicators (exact & MPS/CUDA-safe)
        flip_cnt = torch.cumsum((step_flip < 0).long(), dim=1)  # [B, T-1]
        # Pairwise relative sign between s and t: (-1)^(flip_cnt[t] - flip_cnt[s])
        rel_par = ((flip_cnt.unsqueeze(2) - flip_cnt.unsqueeze(1)) % 2 == 0).to(dtype) * 2.0 - 1.0
        v_aligned = v_clean_obs.unsqueeze(1) * rel_par  # [B, T-1 (t), T-1 (s)]
        v_hat_rest = (w_vel * v_aligned).sum(dim=-1)  # [B, T-1] predicts next step from t=1..T-1!

        # Frame t=0 has no prior transition => neutral v_hat=0, bnd=0
        v_zero = torch.zeros((bsz, 1), device=device, dtype=dtype)
        bnd_zero = torch.zeros((bsz, 1, 2), device=device, dtype=dtype)
        bnd_rest = self.bnd_head(h)  # [B, T-1, 2]

        # Align for predicting frames 1..T-1 from frames 0..T-2 (and last step T-1 -> T for rollout)
        # Note: all_v[:, t] uses transitions 0..t-1 (strictly causal!) to predict frame t+1 from frame t!
        all_v = torch.cat([v_zero, v_hat_rest], dim=1)  # [B, T]
        all_bnd = torch.cat([bnd_zero, bnd_rest], dim=1)  # [B, T, 2]

        # Decode logits for transitions 0..T-2 (predicting frame t+1 from frame t)
        logits_seq = self.vel_head(
            v_hat=all_v[:, :-1],
            bnd_logits=all_bnd[:, :-1],
            d_left=d_left[:, :-1],
            d_right=d_right[:, :-1],
            length=length,
        )  # [B, T-1, L, L]

        # Also cache last step prediction for fast rollout via _predict_next_logits_last
        self._last_v_and_bnd = (all_v[:, -1:], all_bnd[:, -1:], d_left[:, -1:], d_right[:, -1:], length)

        diag: Dict[str, Any] = {}
        if return_aux:
            diag["v_obs"] = v_obs.detach()
            diag["c_peak"] = fe["c_peak"].detach()
            diag["v_pred"] = all_v[:, 1:].detach()
            diag["p_bounce"] = F.softmax(all_bnd[:, 1:], dim=-1)[..., 1].detach()
        return {
            "logits": logits_seq,
            "aux_loss": logits_seq.new_zeros(()),
            "diagnostics": diag,
        }

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        self.forward(frames, return_aux=False)
        v_last, bnd_last, dl_last, dr_last, length = self._last_v_and_bnd
        return self.vel_head(v_last, bnd_last, dl_last, dr_last, length=length)[:, 0]


# ---------------------------------------------------------------------------
# Model 2: M2bVel (Continuous Huber-Yaad Fast-Weight Memory, alpha_min=0.0)
# ---------------------------------------------------------------------------


class M2bVel(_BaseVelocityDynStringModel):
    """M2b-Vel: Continuous Huber-Yaad Dynamic Memory + Continuous Velocity Head.

    Maintains a per-episode continuous dynamic rule state:
      - `v_mem` (scalar signed velocity): updated online via retention-gated Huber-Yaad rule
            v_pred = alpha_t * v_mem_expected
            v_mem  = v_pred + beta_t * huber_grad(v_obs_eff - v_pred, delta)
        with optional sliding-window omega-rule refinement.
      - `s_bnd` (boundary-law fast-weight vector in R^{d_bnd}): updated online from shift-equivariant
        wrap-vs-bounce evidence so the model learns WRAP vs BOUNCE purely from copy loss!
    """

    def __init__(
        self,
        d_model: int = 64,
        max_lag: int = 20,
        d_bnd: int = 16,
        alpha_min: float = 0.0,
        delta: float = 1.5,
        omega_weight: float = 0.15,
        window_size: int = 4,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(d_model=d_model, max_lag=max_lag, vocab_size=vocab_size)
        self.d_bnd = int(d_bnd)
        self.alpha_min = float(alpha_min)
        self.delta = float(delta)
        self.omega_weight = float(omega_weight)
        self.window_size = int(window_size)

        # Learned gates from scale-invariant transition features + wrap-vs-bounce evidence
        gate_in = d_model + 5
        self.alpha_gate = nn.Linear(gate_in, 1)
        self.beta_gate = nn.Linear(gate_in, 1)
        nn.init.zeros_(self.alpha_gate.weight)
        nn.init.constant_(self.alpha_gate.bias, 2.0)
        nn.init.zeros_(self.beta_gate.weight)
        nn.init.constant_(self.beta_gate.bias, 0.0)

        # Boundary-law fast-weight encoder & readout (from wrap-vs-bounce evidence!)
        self.bnd_ev_enc = nn.Sequential(
            nn.Linear(d_model + 5, d_bnd),
            nn.LayerNorm(d_bnd),
            nn.GELU(),
            nn.Linear(d_bnd, d_bnd),
        )
        self.bnd_alpha_gate = nn.Linear(d_model + 5, 1)
        self.bnd_beta_gate = nn.Linear(d_model + 5, 1)
        nn.init.zeros_(self.bnd_alpha_gate.weight)
        nn.init.constant_(self.bnd_alpha_gate.bias, 3.0)  # high retention for sparse boundary events!
        nn.init.zeros_(self.bnd_beta_gate.weight)
        nn.init.constant_(self.bnd_beta_gate.bias, -0.5)
        self.bnd_head = nn.Linear(d_bnd, 2)

    def _run_scan(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        bsz, t_len, _ = frames.shape
        t_tr = t_len - 1
        device = frames.device
        dtype = next(self.parameters()).dtype

        fe = self.frontend(frames)
        v_obs = fe["v_obs"]  # [B, T-1]
        c_peak = fe["c_peak"]  # [B, T-1]
        d_left = fe["d_left"]  # [B, T]
        d_right = fe["d_right"]  # [B, T]
        feat = fe["feat"]  # [B, T-1, d_model]

        v_mem = torch.zeros(bsz, device=device, dtype=dtype)
        s_bnd = torch.zeros((bsz, self.d_bnd), device=device, dtype=dtype)

        v_hist: List[torch.Tensor] = [v_mem]
        bnd_hist: List[torch.Tensor] = [self.bnd_head(s_bnd)]
        v_obs_eff_hist: List[torch.Tensor] = []
        alpha_hist: List[torch.Tensor] = []
        r_hist: List[torch.Tensor] = []

        for tr in range(t_tr):
            vo_t = v_obs[:, tr]  # [B]
            dl_prev = d_left[:, tr]
            dr_prev = d_right[:, tr]

            if tr == 0:
                # First transition initializes velocity directly
                v_mem = vo_t
                ev_wrap = torch.zeros(bsz, device=device, dtype=dtype)
                ev_bnd = torch.zeros(bsz, device=device, dtype=dtype)
                ev_diff = torch.zeros(bsz, device=device, dtype=dtype)
                did_b = torch.zeros(bsz, device=device, dtype=dtype)
                r_mag = torch.zeros(bsz, device=device, dtype=dtype)
                gate_in = torch.cat(
                    [feat[:, tr], torch.stack([ev_diff, ev_wrap, ev_bnd, did_b, r_mag], dim=-1)],
                    dim=-1,
                )
                a_t = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(
                    self.alpha_gate(gate_in)
                ).squeeze(-1)
                v_obs_eff_hist.append(vo_t)
                alpha_hist.append(a_t.detach())
                r_hist.append(r_mag.detach())
            else:
                # Compare observed displacement against WRAP vs BOUNCE prediction of v_mem
                db_pred, post_sign, did_b = compute_bounce_kinematics(v_mem, dl_prev, dr_prev)
                err_wrap = (vo_t - v_mem).abs()
                err_bounce = (vo_t - db_pred).abs()
                ev_diff = torch.tanh((err_wrap - err_bounce) / 2.0)
                ev_wrap = torch.exp(-err_wrap)
                ev_bnd = torch.exp(-err_bounce)

                # Current boundary belief p_bounce from s_bnd
                p_bnd_cur = F.softmax(self.bnd_head(s_bnd), dim=-1)[:, 1]
                # Genuine bounce requires valid correlation peak AND close match to delta_bounce
                is_bounce_hit = (
                    (did_b > 0.5)
                    & (err_bounce < 1.0)
                    & ((err_bounce + 0.5) < err_wrap)
                    & (c_peak[:, tr] > 0.5)
                )
                v_expected_disp = torch.where(
                    p_bnd_cur > 0.5, db_pred, v_mem
                )
                r_raw = vo_t - v_expected_disp
                r_mag = torch.tanh(r_raw.abs() / 3.0)

                # If a bounce hit occurred, reflect velocity memory AND interpret mid-hop bounce cleanly
                v_post_prior = torch.where(is_bounce_hit, post_sign * v_mem, v_mem)
                vo_eff = torch.where(is_bounce_hit, post_sign * v_mem, vo_t)

                gate_in = torch.cat(
                    [feat[:, tr], torch.stack([ev_diff, ev_wrap, ev_bnd, did_b, r_mag], dim=-1)],
                    dim=-1,
                )
                a_t = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(
                    self.alpha_gate(gate_in)
                ).squeeze(-1)
                b_t = torch.sigmoid(self.beta_gate(gate_in)).squeeze(-1)

                # Huber-clipped velocity update around reflected prior
                # Keep scale-equivariant retention: v_pred = v_post_prior * a_t + (1 - a_t) * vo_eff?
                # No — standard Huber-Yaad delta rule on velocity residual:
                # v_new = v_post_prior + beta_eff * huber(vo_eff - v_post_prior, delta)
                # where retention factor alpha_t controls persistence vs overwrite:
                # (1 - alpha_t) blends toward vo_eff, bounded by Huber clipping!
                eff_step = (1.0 - a_t * (1.0 - b_t)).clamp(0.0, 1.0)
                r_vel = vo_eff - v_post_prior
                g_vel = _huber_grad_scalar(r_vel, delta=self.delta)
                v_mem = v_post_prior + eff_step * g_vel

                # Sliding-window Huber omega-rule refinement over recent aligned velocity observations
                v_obs_eff_hist.append(vo_eff)
                if self.window_size > 1 and self.omega_weight > 0.0 and len(v_obs_eff_hist) >= 2:
                    w_start = max(0, len(v_obs_eff_hist) - self.window_size)
                    # Only refine if no bounce flip inside the window (otherwise signs differ)
                    if not bool(is_bounce_hit.any().item()):
                        v_win = torch.stack(v_obs_eff_hist[w_start:], dim=-1)  # [B, W]
                        g_win = _huber_grad_scalar(v_win - v_mem.unsqueeze(-1), delta=self.delta).mean(dim=-1)
                        v_mem = v_mem + (self.omega_weight * b_t) * g_win

                # Update boundary-law fast-weight state only on valid (non-teleport) wall encounters
                valid_bnd_ev = (c_peak[:, tr] > 0.5) & (torch.minimum(err_wrap, err_bounce) < 1.0)
                bnd_active = ((did_b > 0.5) & valid_bnd_ev).to(dtype)
                ba_t = torch.sigmoid(self.bnd_alpha_gate(gate_in))  # [B, 1]
                bb_t = torch.sigmoid(self.bnd_beta_gate(gate_in)) * bnd_active.unsqueeze(-1)
                s_bnd_pred = ba_t * s_bnd
                v_bnd = self.bnd_ev_enc(gate_in)
                s_bnd = s_bnd_pred + bb_t * (v_bnd - s_bnd_pred)

                alpha_hist.append(a_t.detach())
                r_hist.append(r_raw.abs().detach())

            v_hist.append(v_mem)
            bnd_hist.append(self.bnd_head(s_bnd))

        all_v = torch.stack(v_hist, dim=1)  # [B, T]
        all_bnd = torch.stack(bnd_hist, dim=1)  # [B, T, 2]
        diag: Dict[str, Any] = {
            "v_obs": v_obs.detach(),
            "c_peak": fe["c_peak"].detach(),
            "v_pred": all_v[:, 1:].detach(),
            "p_bounce": F.softmax(all_bnd[:, 1:], dim=-1)[..., 1].detach(),
            "alpha_eff": torch.stack(alpha_hist, dim=1),
            "r_cur": torch.stack(r_hist, dim=1),
            "d_left": d_left,
            "d_right": d_right,
        }
        return all_v, all_bnd, diag

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        del context_len
        length = frames.shape[-1]
        all_v, all_bnd, diag = self._run_scan(frames)
        d_left, d_right = diag.pop("d_left"), diag.pop("d_right")

        logits_seq = self.vel_head(
            v_hat=all_v[:, :-1],
            bnd_logits=all_bnd[:, :-1],
            d_left=d_left[:, :-1],
            d_right=d_right[:, :-1],
            length=length,
        )
        self._last_v_and_bnd = (all_v[:, -1:], all_bnd[:, -1:], d_left[:, -1:], d_right[:, -1:], length)

        return {
            "logits": logits_seq,
            "aux_loss": logits_seq.new_zeros(()),
            "diagnostics": diag if return_aux else {},
        }

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        self.forward(frames, return_aux=False)
        v_last, bnd_last, dl_last, dr_last, length = self._last_v_and_bnd
        return self.vel_head(v_last, bnd_last, dl_last, dr_last, length=length)[:, 0]


# ---------------------------------------------------------------------------
# Model 3: M2bResGateVel (Zero-EBM Freeze-and-Confirm Continuous Memory)
# ---------------------------------------------------------------------------


class M2bResGateVel(M2bVel):
    """M2b-ResGate-Vel: Zero-EBM Freeze-and-Confirm Continuous Velocity Memory (alpha_min=0.5).

    Same SoftShiftFrontend & ContinuousVelocityHead as M2b-Vel (ZERO EBM, ZERO InfoNCE!),
    adding:
      1. Retention floor `alpha_min=0.5`, bounded normal write rate `beta_max=0.5`.
      2. Cauchy residual-norm freeze on velocity prediction residual:
             r_t = |v_obs_t - v_expected_t|  (detached, identical in train & eval)
             w_t = c_r^2 / (c_r^2 + max(0, r_t - r_base)^2)
         As w_t -> 0, memory freezes (`eff_step -> 0`) preserving stored velocity across glitches!
      3. 2-step consistent-residual release (NO EBM):
             When r_{t-1} > tau_r AND r_t > tau_r AND |v_obs_t - v_obs_{t-1}| < tau_cons:
             fire surgical flush (`v_mem -> v_obs_t` immediately!).
      4. Leak-free train-alphabet (`AB/CD`) calibration via `calibrate_thresholds_from_loader`.
    """

    def __init__(
        self,
        d_model: int = 64,
        max_lag: int = 20,
        d_bnd: int = 16,
        alpha_min: float = 0.5,
        beta_max: float = 0.5,
        delta: float = 1.5,
        r_base: float = 0.10,
        c_r: float = 0.30,
        tau_r: float = 0.55,
        tau_cons: float = 0.45,
        tau_conf: float = 0.50,
        use_cauchy: bool = True,
        use_2step: bool = True,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(
            d_model=d_model,
            max_lag=max_lag,
            d_bnd=d_bnd,
            alpha_min=alpha_min,
            delta=delta,
            omega_weight=0.0,
            window_size=1,
            vocab_size=vocab_size,
        )
        self.beta_max = float(beta_max)
        self.r_base = float(r_base)
        self.c_r = float(c_r)
        self.tau_r = float(tau_r)
        self.tau_cons = float(tau_cons)
        self.tau_conf = float(tau_conf)
        self.use_cauchy = bool(use_cauchy)
        self.use_2step = bool(use_2step)
        self.is_calibrated: bool = False

    def set_gate_mode(
        self,
        use_cauchy: Optional[bool] = None,
        use_2step: Optional[bool] = None,
    ) -> None:
        if use_cauchy is not None:
            self.use_cauchy = bool(use_cauchy)
        if use_2step is not None:
            self.use_2step = bool(use_2step)

    def set_pareto_params(
        self,
        r_base: Optional[float] = None,
        c_r: Optional[float] = None,
        tau_r: Optional[float] = None,
        tau_cons: Optional[float] = None,
    ) -> None:
        if r_base is not None:
            self.r_base = float(r_base)
        if c_r is not None:
            self.c_r = float(c_r)
        if tau_r is not None:
            self.tau_r = float(tau_r)
        if tau_cons is not None:
            self.tau_cons = float(tau_cons)
        if any(v is not None for v in (r_base, c_r, tau_r, tau_cons)):
            self.is_calibrated = True

    def calibrate_thresholds_from_loader(
        self,
        batches: List[Any],
        q_clean_r: float = 0.92,
        q_clean_cons: float = 0.90,
    ) -> Dict[str, Any]:
        """Calibrate (r_base, c_r, tau_r, tau_cons) strictly on held-out AB/CD train batches."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        r_clean_all: List[torch.Tensor] = []
        r_shift_all: List[torch.Tensor] = []
        d_clean_all: List[torch.Tensor] = []
        d_incompat_all: List[torch.Tensor] = []
        c_peak_clean_all: List[torch.Tensor] = []

        with torch.no_grad():
            for item in batches:
                frames = item["frames"] if isinstance(item, dict) else item
                frames = frames.to(device).long()
                if frames.shape[1] < 4:
                    continue
                fe = self.frontend(frames)
                v_obs = fe["v_obs"]  # [B, T-1]
                c_peak_clean_all.append(fe["c_peak"].reshape(-1).cpu())
                # Consecutive interior same-rule velocity discrepancies
                d_c = (v_obs[:, 1:] - v_obs[:, :-1]).abs()  # [B, T-2]
                r_clean_all.append(d_c.reshape(-1).cpu())
                d_clean_all.append(d_c.reshape(-1).cpu())

                # Synthetic local ±1 stride shifts on the exact same AB/CD batch (ZERO XY data!)
                f_p1 = frames.clone()
                f_m1 = frames.clone()
                # Shift every odd target frame by ±1 to measure observed ±1 velocity shift
                bsz, t_len, length = frames.shape
                src = frames[:, :-1]
                tgt_p1 = torch.roll(frames[:, 1:], shifts=1, dims=-1)
                tgt_m1 = torch.roll(frames[:, 1:], shifts=-1, dims=-1)
                pairs_p1 = torch.stack([src, tgt_p1], dim=2).reshape(bsz * (t_len - 1), 2, length)
                pairs_m1 = torch.stack([src, tgt_m1], dim=2).reshape(bsz * (t_len - 1), 2, length)
                v_p1 = self.frontend(pairs_p1)["v_obs"].reshape(bsz, t_len - 1)
                v_m1 = self.frontend(pairs_m1)["v_obs"].reshape(bsz, t_len - 1)

                r_sh_p1 = (v_p1[:, 1:] - v_obs[:, :-1]).abs()
                r_sh_m1 = (v_m1[:, 1:] - v_obs[:, :-1]).abs()
                r_shift_all.append(torch.cat([r_sh_p1.reshape(-1), r_sh_m1.reshape(-1)]).cpu())

                # Incompatible (+1, -1) consecutive pair discrepancy
                d_inc_1 = (v_m1[:, 1:] - v_p1[:, :-1]).abs()
                d_inc_2 = (v_p1[:, 1:] - v_m1[:, :-1]).abs()
                d_incompat_all.append(torch.cat([d_inc_1.reshape(-1), d_inc_2.reshape(-1)]).cpu())

        r_c = torch.cat(r_clean_all).float()
        r_s = torch.cat(r_shift_all).float()
        d_c = torch.cat(d_clean_all).float()
        d_inc = torch.cat(d_incompat_all).float()

        r_inlier = r_c[r_c <= torch.quantile(r_c, 0.90)]
        d_inlier = d_c[d_c <= torch.quantile(d_c, 0.90)]

        r_base = float(torch.quantile(r_inlier, 0.50).item())
        r_q_hi = float(torch.quantile(r_inlier, q_clean_r).item())
        r_sh_q25 = float(torch.quantile(r_s, 0.25).item())
        r_sh_q50 = float(torch.quantile(r_s, 0.50).item())

        if r_sh_q25 > r_q_hi:
            tau_r = 0.5 * (r_q_hi + r_sh_q25)
        else:
            tau_r = 0.5 * (r_q_hi + max(r_q_hi + 0.25, r_sh_q50))
        c_r = max(0.15, 0.60 * max(tau_r - r_base, 0.25))

        d_q_hi = float(torch.quantile(d_inlier, q_clean_cons).item())
        d_inc_q25 = float(torch.quantile(d_inc, 0.25).item())
        d_inc_q50 = float(torch.quantile(d_inc, 0.50).item())
        if d_inc_q25 > d_q_hi:
            tau_cons = 0.5 * (d_q_hi + d_inc_q25)
        else:
            tau_cons = 0.5 * (d_q_hi + max(d_q_hi + 0.25, d_inc_q50))

        c_pk_c = torch.cat(c_peak_clean_all).float()
        tau_conf = float(min(0.65, max(0.35, 0.65 * float(torch.quantile(c_pk_c, 0.10).item()))))

        self.r_base = float(round(r_base, 4))
        self.c_r = float(round(c_r, 4))
        self.tau_r = float(round(tau_r, 4))
        self.tau_cons = float(round(tau_cons, 4))
        self.tau_conf = float(round(tau_conf, 4))
        self.is_calibrated = True

        if was_training:
            self.train()

        return {
            "r_base": self.r_base,
            "c_r": self.c_r,
            "tau_r": self.tau_r,
            "tau_cons": self.tau_cons,
            "tau_conf": self.tau_conf,
            "stats": {
                "r_clean_q50": r_base,
                "r_clean_inlier_q92": r_q_hi,
                "r_local_shift_q25": r_sh_q25,
                "r_local_shift_q50": r_sh_q50,
                "r_separable": bool(r_sh_q25 > r_q_hi),
                "d_clean_inlier_q90": d_q_hi,
                "d_incompat_q25": d_inc_q25,
                "d_incompat_q50": d_inc_q50,
                "d_separable": bool(d_inc_q25 > d_q_hi),
                "c_peak_clean_q10": float(torch.quantile(c_pk_c, 0.10).item()),
            },
        }

    def _run_scan(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        bsz, t_len, _ = frames.shape
        t_tr = t_len - 1
        device = frames.device
        dtype = next(self.parameters()).dtype

        fe = self.frontend(frames)
        v_obs = fe["v_obs"]  # [B, T-1]
        c_peak = fe["c_peak"]  # [B, T-1]
        d_left = fe["d_left"]  # [B, T]
        d_right = fe["d_right"]  # [B, T]
        feat = fe["feat"]  # [B, T-1, d_model]

        r_base = float(self.r_base)
        c_r = max(0.05, float(self.c_r))
        c2 = c_r * c_r
        tau_r = float(self.tau_r)
        tau_cons = float(self.tau_cons)
        tau_conf = float(self.tau_conf)

        v_mem = torch.zeros(bsz, device=device, dtype=dtype)
        s_bnd = torch.zeros((bsz, self.d_bnd), device=device, dtype=dtype)
        prev_v_obs = torch.zeros(bsz, device=device, dtype=dtype)
        prev_conf_ok = torch.zeros(bsz, device=device, dtype=torch.bool)
        prev_high_r = torch.zeros(bsz, device=device, dtype=torch.bool)
        has_prev_step = torch.zeros(bsz, device=device, dtype=torch.bool)

        v_hist: List[torch.Tensor] = [v_mem]
        bnd_hist: List[torch.Tensor] = [self.bnd_head(s_bnd)]
        r_cur_list: List[torch.Tensor] = []
        d_2step_list: List[torch.Tensor] = []
        w_list: List[torch.Tensor] = []
        flush_list: List[torch.Tensor] = []
        alpha_eff_list: List[torch.Tensor] = []
        alpha_raw_list: List[torch.Tensor] = []

        for tr in range(t_tr):
            vo_t = v_obs[:, tr]
            dl_prev = d_left[:, tr]
            dr_prev = d_right[:, tr]

            if tr == 0:
                v_mem = vo_t
                r_cur = torch.zeros(bsz, device=device, dtype=dtype)
                d_2step = torch.zeros(bsz, device=device, dtype=dtype)
                w_t = torch.ones(bsz, device=device, dtype=dtype)
                flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)
                high_r = torch.zeros(bsz, device=device, dtype=torch.bool)
                a_raw = torch.full((bsz,), max(0.85, self.alpha_min), device=device, dtype=dtype)
                alpha_eff = a_raw
            else:
                db_pred, post_sign, did_b = compute_bounce_kinematics(v_mem, dl_prev, dr_prev)
                err_wrap = (vo_t - v_mem).abs()
                err_bounce = (vo_t - db_pred).abs()
                ev_diff = torch.tanh((err_wrap - err_bounce) / 2.0)
                ev_wrap = torch.exp(-err_wrap)
                ev_bnd = torch.exp(-err_bounce)

                p_bnd_cur = F.softmax(self.bnd_head(s_bnd), dim=-1)[:, 1]
                is_bounce_hit = (
                    (did_b > 0.5)
                    & (err_bounce < 1.0)
                    & ((err_bounce + 0.5) < err_wrap)
                    & (c_peak[:, tr] > 0.5)
                )

                # Velocity prediction residual (detached, identical in train & eval!)
                v_exp_disp = torch.where(p_bnd_cur > 0.5, db_pred, v_mem)
                # If a lawful bounce occurred under bounce mode, residual is err_bounce (~0)
                r_cur = torch.where(
                    is_bounce_hit & (p_bnd_cur > 0.5), err_bounce.detach(), (vo_t - v_exp_disp).abs().detach()
                )
                # If a lawful boundary bounce occurred while currently in WRAP mode (B4-Boundary!),
                # err_bounce < tau_r while err_wrap > tau_r -> still counts as boundary evidence!
                d_2step = (vo_t.detach() - prev_v_obs).abs()

                if self.use_cauchy:
                    dr = F.relu(r_cur - r_base)
                    w_t = (c2 / (c2 + dr * dr)).clamp(min=0.0, max=1.0)
                else:
                    w_t = torch.ones(bsz, device=device, dtype=dtype)

                conf_ok_t = c_peak[:, tr].detach() > tau_conf
                high_r = (r_cur > tau_r) | (~conf_ok_t)
                if self.use_2step:
                    # Require BOTH transitions to have valid correlation peaks (prevents ill-defined v_obs~0
                    # on >R teleports from falsely satisfying |v_obs_t - v_obs_{t-1}| < tau_cons!)
                    flush_t = (
                        prev_high_r
                        & high_r
                        & has_prev_step
                        & prev_conf_ok
                        & conf_ok_t
                        & (d_2step < tau_cons)
                    )
                else:
                    flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)

                # Reflect velocity prior on bounce hit
                v_post_prior = torch.where(is_bounce_hit, post_sign * v_mem, v_mem)
                vo_eff = torch.where(is_bounce_hit, post_sign * v_mem, vo_t)

                r_mag = torch.tanh(r_cur / 3.0)
                gate_in = torch.cat(
                    [feat[:, tr], torch.stack([ev_diff, ev_wrap, ev_bnd, did_b, r_mag], dim=-1)],
                    dim=-1,
                )
                a_raw = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(
                    self.alpha_gate(gate_in)
                ).squeeze(-1)
                b_raw = self.beta_max * torch.sigmoid(self.beta_gate(gate_in)).squeeze(-1)

                # Smooth outlier freeze: w_t -> 0 => (alpha_eff -> 1, beta_eff -> 0) preserves v_mem!
                # Confirmed 2-step flush overrides to alpha_eff=0.05, beta_eff=1.0 (instant adapt!)
                alpha_def = 1.0 - w_t * (1.0 - a_raw)
                beta_def = w_t * b_raw
                alpha_eff = torch.where(flush_t, torch.full_like(a_raw, 0.05), alpha_def)
                beta_eff = torch.where(flush_t, torch.ones_like(b_raw), beta_def)

                eff_step = torch.where(flush_t, torch.ones_like(b_raw), beta_eff)
                r_vel = vo_eff - v_post_prior
                g_vel = torch.where(flush_t, r_vel, _huber_grad_scalar(r_vel, delta=self.delta))
                v_mem = v_post_prior + eff_step * g_vel

                # Update boundary fast-weight state only on valid (non-teleport) wall encounters
                valid_bnd_ev = (c_peak[:, tr] > 0.5) & (torch.minimum(err_wrap, err_bounce) < 1.0)
                bnd_active = ((did_b > 0.5) & valid_bnd_ev).to(dtype)
                ba_t = torch.sigmoid(self.bnd_alpha_gate(gate_in))
                bb_t = torch.sigmoid(self.bnd_beta_gate(gate_in)) * bnd_active.unsqueeze(-1)
                s_bnd_pred = ba_t * s_bnd
                v_bnd = self.bnd_ev_enc(gate_in)
                s_bnd = s_bnd_pred + bb_t * (v_bnd - s_bnd_pred)

            prev_v_obs = vo_t.detach()
            prev_conf_ok = c_peak[:, tr].detach() > tau_conf
            prev_high_r = high_r & (~flush_t)
            has_prev_step = ~flush_t

            v_hist.append(v_mem)
            bnd_hist.append(self.bnd_head(s_bnd))
            r_cur_list.append(r_cur.detach())
            d_2step_list.append(d_2step.detach())
            w_list.append(w_t.detach())
            flush_list.append(flush_t.float())
            alpha_eff_list.append(alpha_eff.detach())
            alpha_raw_list.append(a_raw.detach())

        all_v = torch.stack(v_hist, dim=1)
        all_bnd = torch.stack(bnd_hist, dim=1)
        flush_seq = torch.stack(flush_list, dim=1)
        w_seq = torch.stack(w_list, dim=1)
        diag: Dict[str, Any] = {
            "v_obs": v_obs.detach(),
            "c_peak": c_peak.detach(),
            "v_pred": all_v[:, 1:].detach(),
            "p_bounce": F.softmax(all_bnd[:, 1:], dim=-1)[..., 1].detach(),
            "r_cur": torch.stack(r_cur_list, dim=1),
            "d_2step": torch.stack(d_2step_list, dim=1),
            "w_t": w_seq,
            "w_cauchy": w_seq,
            "flush_2step": flush_seq,
            "flush_mask": flush_seq,
            "flush_rate": flush_seq.mean(),
            "alpha_eff": torch.stack(alpha_eff_list, dim=1),
            "alpha_raw": torch.stack(alpha_raw_list, dim=1),
            "d_left": d_left,
            "d_right": d_right,
        }
        return all_v, all_bnd, diag


# ---------------------------------------------------------------------------
# Model 4: M4EYaadVel (Continuous-Velocity JEPA-EBM + Freeze-and-Confirm)
# ---------------------------------------------------------------------------


class M4EYaadVel(M2bVel):
    """M4-EYaad-Vel: Continuous-Velocity Translation-Equivariant JEPA-EBM + Freeze-and-Confirm.

    Combines continuous fast-weight velocity memory (`alpha_min=0.5`, `beta_max=0.5`) with
    `ContinuousVelocityEnergy` E_theta(C_t, S_t; z_v):
      - `E_cur(t) = E_theta(C_t, S_t; v_expected_t)` measures surprise directly on the
        lag-correlation spectrum -> baseline-shifted Cauchy freeze (`w_t -> 0` freezes memory).
      - `E_2step(t) = 0.5 * min_{z_v} [ E(t-1; z_v) + E(t; z_v) ]` verifies whether a SINGLE
        continuous velocity `z_v in [-R, +R]` reconstructs BOTH consecutive correlation spectra:
          * Unseen-speed shift (`HOP(2)->HOP(7)->HOP(7)` or `k=7->k=8->k=8`): LOW E_2step => FLUSH!
          * Matched-displacement glitch (`k=7->k=8->k=6`): HIGH E_2step => FROZEN!
          * OOD teleport glitch (`>20` cells or opposing jumps): HIGH E_2step (and HIGH E_law!) => FROZEN!
      - Optional boundary-proximal 1-step `E_law_1(t) = min_{z_v} E(t; z_v)` catches sparse
        WRAP->BOUNCE shifts in 1 step while ignoring interior glitches.
      - Calibrated strictly on held-out `AB/CD` training batches (`k in {1,2,3,5}`).
    """

    def __init__(
        self,
        d_model: int = 64,
        max_lag: int = 20,
        d_bnd: int = 16,
        alpha_min: float = 0.5,
        beta_max: float = 0.5,
        delta: float = 1.5,
        n_law_steps: int = 5,
        z_lr: float = 0.6,
        e_base: float = 0.10,
        c_scale: float = 0.25,
        tau_cur: float = 0.50,
        tau_law: float = 0.30,
        tau_2step: float = 0.35,
        use_elaw1: bool = True,
        use_e2step: bool = True,
        use_cauchy: bool = True,
        elaw1_boundary_only: bool = True,
        boundary_thresh: float = 0.30,
        aux_weight: float = 0.20,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(
            d_model=d_model,
            max_lag=max_lag,
            d_bnd=d_bnd,
            alpha_min=alpha_min,
            delta=delta,
            omega_weight=0.0,
            window_size=1,
            vocab_size=vocab_size,
        )
        self.beta_max = float(beta_max)
        self.n_law_steps = int(n_law_steps)
        self.z_lr = float(z_lr)
        self.aux_weight = float(aux_weight)

        self.e_base = float(e_base)
        self.c_scale = float(c_scale)
        self.tau_cur = float(tau_cur)
        self.tau_law = float(tau_law)
        self.tau_2step = float(tau_2step)
        self.use_elaw1 = bool(use_elaw1)
        self.use_e2step = bool(use_e2step)
        self.use_cauchy = bool(use_cauchy)
        self.elaw1_boundary_only = bool(elaw1_boundary_only)
        self.boundary_thresh = float(boundary_thresh)

        self.register_buffer("ema_e_clean", torch.tensor(float(e_base)))
        self.register_buffer("ema_e_mad", torch.tensor(float(c_scale)))
        self.is_calibrated: bool = False

        self.energy = ContinuousVelocityEnergy(max_lag=max_lag, d_hidden=32)

    def set_gate_mode(
        self,
        use_elaw1: Optional[bool] = None,
        use_e2step: Optional[bool] = None,
        use_cauchy: Optional[bool] = None,
        elaw1_boundary_only: Optional[bool] = None,
    ) -> None:
        if use_elaw1 is not None:
            self.use_elaw1 = bool(use_elaw1)
        if use_e2step is not None:
            self.use_e2step = bool(use_e2step)
        if use_cauchy is not None:
            self.use_cauchy = bool(use_cauchy)
        if elaw1_boundary_only is not None:
            self.elaw1_boundary_only = bool(elaw1_boundary_only)

    def set_pareto_params(
        self,
        tau_cur: Optional[float] = None,
        tau_law: Optional[float] = None,
        tau_2step: Optional[float] = None,
        c_scale: Optional[float] = None,
        e_base: Optional[float] = None,
    ) -> None:
        if tau_cur is not None:
            self.tau_cur = float(tau_cur)
        if tau_law is not None:
            self.tau_law = float(tau_law)
        if tau_2step is not None:
            self.tau_2step = float(tau_2step)
        if c_scale is not None:
            self.c_scale = float(c_scale)
        if e_base is not None:
            self.e_base = float(e_base)
        if any(v is not None for v in (tau_cur, tau_law, tau_2step, c_scale, e_base)):
            self.is_calibrated = True

    def calibrate_thresholds_from_loader(
        self,
        batches: List[Any],
        q_clean_cur: float = 0.92,
        q_clean_law: float = 0.92,
        q_clean_2step: float = 0.90,
    ) -> Dict[str, Any]:
        """Calibrate (e_base, c_scale, tau_cur, tau_law, tau_2step) strictly from AB/CD train batches."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        e_law_all: List[torch.Tensor] = []
        e_cur_clean_all: List[torch.Tensor] = []
        e_cur_shift_all: List[torch.Tensor] = []
        e_2_clean_all: List[torch.Tensor] = []
        e_2_incompat_all: List[torch.Tensor] = []

        for item in batches:
            frames = item["frames"] if isinstance(item, dict) else item
            frames = frames.to(device).long()
            bsz, t_len, _ = frames.shape
            t_tr = t_len - 1
            if t_tr < 3:
                continue

            with torch.no_grad():
                fe = self.frontend(frames)
                corr = fe["corr"]  # [B, T-1, 2R+1]
                spec = fe["spec"]
                v_obs = fe["v_obs"]

            # 1-step lawful energies
            _, e_law_flat = self.energy.infer_z_single_step(
                corr.reshape(bsz * t_tr, -1),
                spec.reshape(bsz * t_tr, -1),
                v_obs.reshape(bsz * t_tr),
                n_steps=self.n_law_steps,
                lr=self.z_lr,
            )
            e_law_all.append(e_law_flat.detach().cpu())

            with torch.no_grad():
                # Clean E_cur: score transition tr using v_obs[tr-1]
                e_cur_c = self.energy.energy(corr[:, 1:], spec[:, 1:], v_obs[:, :-1])
                e_cur_clean_all.append(e_cur_c.reshape(-1).cpu())

                # Local ±1 velocity mismatch on the exact same AB/CD transitions
                e_sh_p1 = self.energy.energy(corr, spec, v_obs + 1.0)
                e_sh_m1 = self.energy.energy(corr, spec, v_obs - 1.0)
                e_cur_shift_all.append(torch.cat([e_sh_p1.reshape(-1), e_sh_m1.reshape(-1)]).cpu())

            # Subsample 4 consecutive pairs per episode for clean vs incompatible (+1, -1) E_2step
            pair_ts = torch.linspace(1, t_tr - 1, steps=min(4, t_tr - 1), device=device).long()
            for tr_i in pair_ts.tolist():
                c_pair = corr[:, tr_i - 1 : tr_i + 1]  # [B, 2, 2R+1]
                s_pair = spec[:, tr_i - 1 : tr_i + 1]
                z_i = 0.5 * (v_obs[:, tr_i - 1] + v_obs[:, tr_i])
                _, e2_c = self.energy.infer_z_two_step(
                    c_pair, s_pair, z_i, n_steps=self.n_law_steps, lr=self.z_lr
                )
                e_2_clean_all.append(e2_c.detach().cpu())

                # Synthetic incompatible (+1, -1) pair by shifting spectrum by +1 and -1 lags!
                c_inc = torch.stack(
                    [torch.roll(corr[:, tr_i - 1], shifts=1, dims=-1),
                     torch.roll(corr[:, tr_i], shifts=-1, dims=-1)],
                    dim=1,
                )
                s_inc = torch.stack(
                    [torch.roll(spec[:, tr_i - 1], shifts=1, dims=-1),
                     torch.roll(spec[:, tr_i], shifts=-1, dims=-1)],
                    dim=1,
                )
                _, e2_inc = self.energy.infer_z_two_step(
                    c_inc, s_inc, z_i, n_steps=self.n_law_steps, lr=self.z_lr
                )
                e_2_incompat_all.append(e2_inc.detach().cpu())

        e_law_c = torch.cat(e_law_all).float()
        e_cur_c = torch.cat(e_cur_clean_all).float()
        e_cur_s = torch.cat(e_cur_shift_all).float()
        e_2_c = torch.cat(e_2_clean_all).float()
        e_2_inc = torch.cat(e_2_incompat_all).float()

        e_cur_inlier = e_cur_c[e_cur_c <= torch.quantile(e_cur_c, 0.90)]
        e_2_inlier = e_2_c[e_2_c <= torch.quantile(e_2_c, 0.90)]

        e_base = float(torch.quantile(e_cur_inlier, 0.50).item())
        cur_q_hi = float(torch.quantile(e_cur_inlier, q_clean_cur).item())
        sh_q25 = float(torch.quantile(e_cur_s, 0.25).item())
        sh_q50 = float(torch.quantile(e_cur_s, 0.50).item())

        if sh_q25 > cur_q_hi:
            tau_cur = 0.5 * (cur_q_hi + sh_q25)
        elif sh_q50 > cur_q_hi:
            tau_cur = 0.5 * (cur_q_hi + sh_q50)
        else:
            tau_cur = max(cur_q_hi, e_base + 0.15)

        c_scale = max(0.10, 0.70 * max(tau_cur - e_base, 0.15))

        law_q_hi = float(torch.quantile(e_law_c, q_clean_law).item())
        tau_law = max(law_q_hi, e_base + 0.05)

        e2_q_hi = float(torch.quantile(e_2_inlier, q_clean_2step).item())
        inc_q25 = float(torch.quantile(e_2_inc, 0.25).item())
        inc_q50 = float(torch.quantile(e_2_inc, 0.50).item())
        if inc_q25 > e2_q_hi:
            tau_2step = 0.5 * (e2_q_hi + inc_q25)
        else:
            tau_2step = 0.5 * (e2_q_hi + max(e2_q_hi + 0.10, inc_q50))

        self.e_base = float(round(e_base, 4))
        self.c_scale = float(round(c_scale, 4))
        self.tau_cur = float(round(tau_cur, 4))
        self.tau_law = float(round(tau_law, 4))
        self.tau_2step = float(round(tau_2step, 4))
        self.ema_e_clean.fill_(self.e_base)
        self.ema_e_mad.fill_(self.c_scale)
        self.is_calibrated = True

        if was_training:
            self.train()

        return {
            "e_base": self.e_base,
            "c_scale": self.c_scale,
            "tau_cur": self.tau_cur,
            "tau_law": self.tau_law,
            "tau_2step": self.tau_2step,
            "stats": {
                "e_law_q50": float(torch.quantile(e_law_c, 0.50).item()),
                "e_law_q92": law_q_hi,
                "e_cur_inlier_q50": e_base,
                "e_cur_inlier_q92": cur_q_hi,
                "e_cur_local_shift_q25": sh_q25,
                "e_cur_local_shift_q50": sh_q50,
                "e_cur_separable": bool(sh_q25 > cur_q_hi),
                "e_2step_clean_q90": e2_q_hi,
                "e_2step_incompat_q25": inc_q25,
                "e_2step_incompat_q50": inc_q50,
                "e_2step_separable": bool(inc_q25 > e2_q_hi),
            },
        }

    def _run_scan(
        self,
        frames: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        bsz, t_len, _ = frames.shape
        t_tr = t_len - 1
        device = frames.device
        dtype = next(self.parameters()).dtype

        fe = self.frontend(frames)
        corr = fe["corr"]  # [B, T-1, 2R+1]
        spec = fe["spec"]  # [B, T-1, 2R+1]
        v_obs = fe["v_obs"]  # [B, T-1]
        c_peak = fe["c_peak"]  # [B, T-1]
        d_left = fe["d_left"]  # [B, T]
        d_right = fe["d_right"]  # [B, T]
        near_wall = fe["near_wall"]  # [B, T]
        feat = fe["feat"]  # [B, T-1, d_model]

        # Vectorized 1-step lawfulness check E_law_1(t) = min_{z_v} E_theta(C_t, S_t; z_v)
        z_cand_flat, e_law_flat = self.energy.infer_z_single_step(
            corr.reshape(bsz * t_tr, -1),
            spec.reshape(bsz * t_tr, -1),
            v_obs.reshape(bsz * t_tr),
            n_steps=self.n_law_steps,
            lr=self.z_lr,
        )
        z_cand = z_cand_flat.reshape(bsz, t_tr)
        e_law = e_law_flat.reshape(bsz, t_tr)

        # Update online clean-energy EMA during uncalibrated training
        if self.training and (not self.is_calibrated):
            with torch.no_grad():
                el_flat = e_law.detach().reshape(-1)
                med_e = torch.median(el_flat)
                mad_e = torch.median((el_flat - med_e).abs()).clamp(min=0.05) * 1.4826
                self.ema_e_clean.mul_(0.95).add_(med_e, alpha=0.05)
                self.ema_e_mad.mul_(0.95).add_(mad_e, alpha=0.05)

        if self.is_calibrated:
            e_base = float(self.e_base)
            c_sc = max(0.05, float(self.c_scale))
            tau_cur = float(self.tau_cur)
            tau_law = float(self.tau_law)
            tau_2step = float(self.tau_2step)
        else:
            e_base = float(self.ema_e_clean.item())
            mad_now = max(0.05, float(self.ema_e_mad.item()))
            c_sc = max(0.10, 1.5 * mad_now)
            tau_cur = e_base + 3.0 * mad_now
            tau_law = e_base + 1.5 * mad_now
            tau_2step = e_base + 2.0 * mad_now
        c2 = c_sc * c_sc

        near_bnd = torch.maximum(near_wall[:, :-1], near_wall[:, 1:]) >= float(self.boundary_thresh)

        v_mem = torch.zeros(bsz, device=device, dtype=dtype)
        s_bnd = torch.zeros((bsz, self.d_bnd), device=device, dtype=dtype)
        prev_high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
        has_prev_step = torch.zeros(bsz, device=device, dtype=torch.bool)

        v_hist: List[torch.Tensor] = [v_mem]
        bnd_hist: List[torch.Tensor] = [self.bnd_head(s_bnd)]
        e_cur_list: List[torch.Tensor] = []
        e_2step_list: List[torch.Tensor] = []
        e2_eval_list: List[torch.Tensor] = []
        trig_1_list: List[torch.Tensor] = []
        trig_2_list: List[torch.Tensor] = []
        flush_list: List[torch.Tensor] = []
        w_list: List[torch.Tensor] = []
        alpha_eff_list: List[torch.Tensor] = []
        alpha_raw_list: List[torch.Tensor] = []

        for tr in range(t_tr):
            vo_t = v_obs[:, tr]
            dl_prev = d_left[:, tr]
            dr_prev = d_right[:, tr]
            el_t = e_law[:, tr].detach()
            z_c = z_cand[:, tr]

            trig_1 = torch.zeros(bsz, device=device, dtype=torch.bool)
            trig_2 = torch.zeros(bsz, device=device, dtype=torch.bool)
            e2_eval_t = torch.zeros(bsz, device=device, dtype=torch.bool)
            v_flush_target = z_c

            if tr == 0:
                v_mem = vo_t
                e_cur_t = el_t
                e2_t = el_t
                w_t = torch.ones(bsz, device=device, dtype=dtype)
                flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)
                high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
                a_raw = torch.full((bsz,), max(0.85, self.alpha_min), device=device, dtype=dtype)
                alpha_eff = a_raw
            else:
                db_pred, post_sign, did_b = compute_bounce_kinematics(v_mem, dl_prev, dr_prev)
                err_wrap = (vo_t - v_mem).abs()
                err_bounce = (vo_t - db_pred).abs()
                ev_diff = torch.tanh((err_wrap - err_bounce) / 2.0)
                ev_wrap = torch.exp(-err_wrap)
                ev_bnd = torch.exp(-err_bounce)

                p_bnd_cur = F.softmax(self.bnd_head(s_bnd), dim=-1)[:, 1]
                is_bounce_hit = (
                    (did_b > 0.5)
                    & (err_bounce < 1.0)
                    & ((err_bounce + 0.5) < err_wrap)
                    & (c_peak[:, tr] > 0.5)
                )

                # Evaluate surprise directly on correlation spectrum C_t under expected displacement!
                v_exp_disp = torch.where(p_bnd_cur > 0.5, db_pred, v_mem)
                with torch.no_grad():
                    e_cur_t = self.energy.energy(corr[:, tr], spec[:, tr], v_exp_disp.detach())
                e2_t = e_cur_t

                if self.use_cauchy:
                    de_cur = F.relu(e_cur_t - e_base)
                    w_t = (c2 / (c2 + de_cur * de_cur)).clamp(min=0.0, max=1.0)
                else:
                    w_t = torch.ones(bsz, device=device, dtype=dtype)

                high_cur = e_cur_t > tau_cur

                # Criterion (a): Optional boundary-proximal 1-step lawful shift (WRAP->BOUNCE in 1 step)
                if self.use_elaw1:
                    trig_1 = high_cur & (el_t < tau_law)
                    if self.elaw1_boundary_only:
                        trig_1 = trig_1 & near_bnd[:, tr] & is_bounce_hit

                # Criterion (b): True 2-step shared-latent continuous-velocity consistency E_2step
                if self.use_e2step:
                    cand_2 = prev_high_cur & high_cur & has_prev_step & (~trig_1)
                    if cand_2.any():
                        idx = cand_2.nonzero(as_tuple=False).squeeze(-1)
                        e2_eval_t[idx] = True
                        c_pair = corr[idx, tr - 1 : tr + 1]
                        s_pair = spec[idx, tr - 1 : tr + 1]
                        z_i2 = 0.5 * (v_obs[idx, tr - 1] + v_obs[idx, tr])
                        z_2, e_2 = self.energy.infer_z_two_step(
                            c_pair, s_pair, z_i2, n_steps=self.n_law_steps, lr=self.z_lr
                        )
                        e2_t = e2_t.clone()
                        e2_t[idx] = e_2
                        fired_2 = e_2 < tau_2step
                        trig_2[idx] = fired_2
                        if fired_2.any():
                            v_flush_target = v_flush_target.clone()
                            v_flush_target[idx[fired_2]] = z_2[fired_2].to(v_flush_target.dtype)

                flush_t = trig_1 | trig_2

                # Reflect velocity prior on bounce hit; on boundary 1-step flush preserve bounce speed!
                v_post_prior = torch.where(is_bounce_hit, post_sign * v_mem, v_mem)
                vo_eff = torch.where(is_bounce_hit, post_sign * v_mem, vo_t)
                v_target_flush = torch.where(trig_1 & is_bounce_hit, post_sign * v_mem, v_flush_target)

                r_mag = torch.tanh(e_cur_t / 2.0)
                gate_in = torch.cat(
                    [feat[:, tr], torch.stack([ev_diff, ev_wrap, ev_bnd, did_b, r_mag], dim=-1)],
                    dim=-1,
                )
                a_raw = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(
                    self.alpha_gate(gate_in)
                ).squeeze(-1)
                b_raw = self.beta_max * torch.sigmoid(self.beta_gate(gate_in)).squeeze(-1)

                alpha_def = 1.0 - w_t * (1.0 - a_raw)
                beta_def = w_t * b_raw
                alpha_eff = torch.where(flush_t, torch.full_like(a_raw, 0.05), alpha_def)
                beta_eff = torch.where(flush_t, torch.ones_like(b_raw), beta_def)

                # Smooth Cauchy-frozen update; instant jump to v_target_flush on confirmed flush!
                r_vel = vo_eff - v_post_prior
                v_normal = v_post_prior + beta_eff * _huber_grad_scalar(r_vel, delta=self.delta)
                v_mem = torch.where(flush_t, v_target_flush, v_normal)

                # Update boundary fast-weight state only on valid (non-teleport) wall encounters
                valid_bnd_ev = (c_peak[:, tr] > 0.5) & (torch.minimum(err_wrap, err_bounce) < 1.0)
                bnd_active = ((did_b > 0.5) & valid_bnd_ev).to(dtype)
                ba_t = torch.sigmoid(self.bnd_alpha_gate(gate_in))
                bb_t = torch.sigmoid(self.bnd_beta_gate(gate_in)) * bnd_active.unsqueeze(-1)
                s_bnd_pred = ba_t * s_bnd
                v_bnd = self.bnd_ev_enc(gate_in)
                s_bnd = s_bnd_pred + bb_t * (v_bnd - s_bnd_pred)

            prev_high_cur = high_cur & (~flush_t)
            has_prev_step = ~flush_t

            v_hist.append(v_mem)
            bnd_hist.append(self.bnd_head(s_bnd))
            e_cur_list.append(e_cur_t.detach())
            e_2step_list.append(e2_t.detach())
            e2_eval_list.append(e2_eval_t.float())
            trig_1_list.append(trig_1.float())
            trig_2_list.append(trig_2.float())
            flush_list.append(flush_t.float())
            w_list.append(w_t.detach())
            alpha_eff_list.append(alpha_eff.detach())
            alpha_raw_list.append(a_raw.detach())

        all_v = torch.stack(v_hist, dim=1)
        all_bnd = torch.stack(bnd_hist, dim=1)
        flush_seq = torch.stack(flush_list, dim=1)
        w_seq = torch.stack(w_list, dim=1)
        diag: Dict[str, Any] = {
            "v_obs": v_obs.detach(),
            "c_peak": c_peak.detach(),
            "v_pred": all_v[:, 1:].detach(),
            "p_bounce": F.softmax(all_bnd[:, 1:], dim=-1)[..., 1].detach(),
            "e_cur": torch.stack(e_cur_list, dim=1),
            "e_law": e_law.detach(),
            "e_2step": torch.stack(e_2step_list, dim=1),
            "e2step_eval_mask": torch.stack(e2_eval_list, dim=1),
            "trig_elaw1": torch.stack(trig_1_list, dim=1),
            "trig_e2step": torch.stack(trig_2_list, dim=1),
            "near_boundary": near_bnd.float(),
            "w_t": w_seq,
            "w_cauchy": w_seq,
            "flush_mask": flush_seq,
            "flush_rate": flush_seq.mean(),
            "alpha_eff": torch.stack(alpha_eff_list, dim=1),
            "alpha_raw": torch.stack(alpha_raw_list, dim=1),
            "d_left": d_left,
            "d_right": d_right,
            "_corr": corr,
            "_spec": spec,
            "_v_obs_grad": v_obs,
            "_c_peak": c_peak,
        }
        return all_v, all_bnd, diag

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        del context_len
        length = frames.shape[-1]
        all_v, all_bnd, diag = self._run_scan(frames)
        d_left = diag.pop("d_left")
        d_right = diag.pop("d_right")
        corr = diag.pop("_corr")
        spec = diag.pop("_spec")
        v_obs = diag.pop("_v_obs_grad")
        c_peak = diag.pop("_c_peak")

        logits_seq = self.vel_head(
            v_hat=all_v[:, :-1],
            bnd_logits=all_bnd[:, :-1],
            d_left=d_left[:, :-1],
            d_right=d_right[:, :-1],
            length=length,
        )
        self._last_v_and_bnd = (all_v[:, -1:], all_bnd[:, -1:], d_left[:, -1:], d_right[:, -1:], length)

        if self.training or return_aux:
            aux_raw, e_pos_m, e_neg_m = self.energy.compute_contrastive_aux_loss(
                corr=corr, spec=spec, v_obs=v_obs, c_peak=c_peak
            )
            aux_loss = self.aux_weight * aux_raw
        else:
            aux_loss = logits_seq.new_zeros(())
            e_pos_m = diag["e_law"].mean()
            e_neg_m = logits_seq.new_zeros(())

        if return_aux:
            diag["e_pos"] = e_pos_m.detach()
            diag["e_neg"] = e_neg_m.detach()
        else:
            diag = {}

        return {
            "logits": logits_seq,
            "aux_loss": aux_loss,
            "diagnostics": diag,
        }


# ---------------------------------------------------------------------------
# Model 0: VelMarkov1 (Zero-Learning Markov-1 Velocity Head Baseline per #95)
# ---------------------------------------------------------------------------


class VelMarkov1(_BaseVelocityDynStringModel):
    """Vel-Markov1: Minimal Markov-1 baseline (copies last observed v_obs directly).

    Isolates what `SoftShiftFrontend + ContinuousVelocityHead` provides with zero
    temporal memory (only `vel_head.log_sigma` and a global 2-logit `bnd_bias` are
    trainable; frontend stays frozen). Extrapolates cleanly on V1 (`k=6..10` WRAP)
    while collapsing on Lag-0 glitches (`g6-OOD`, `MD-Glitch-OOD`) and mid-hop bounces!
    """

    def __init__(
        self,
        d_model: int = 64,
        max_lag: int = 20,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(d_model=d_model, max_lag=max_lag, vocab_size=vocab_size)
        for p in self.frontend.parameters():
            p.requires_grad_(False)
        self.bnd_bias = nn.Parameter(torch.tensor([1.0, -1.0]))

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        del context_len
        bsz, t_len, length = frames.shape
        device = frames.device
        dtype = self.bnd_bias.dtype

        with torch.no_grad():
            fe = self.frontend(frames)
        v_obs = fe["v_obs"].detach()  # [B, T-1]
        d_left = fe["d_left"].detach()
        d_right = fe["d_right"].detach()

        v_zero = torch.zeros((bsz, 1), device=device, dtype=dtype)
        all_v = torch.cat([v_zero, v_obs], dim=1)  # [B, T]
        all_bnd = self.bnd_bias.view(1, 1, 2).expand(bsz, t_len, 2)

        logits_seq = self.vel_head(
            v_hat=all_v[:, :-1],
            bnd_logits=all_bnd[:, :-1],
            d_left=d_left[:, :-1],
            d_right=d_right[:, :-1],
            length=length,
        )
        self._last_v_and_bnd = (all_v[:, -1:], all_bnd[:, -1:], d_left[:, -1:], d_right[:, -1:], length)

        diag: Dict[str, Any] = {}
        if return_aux:
            diag["v_obs"] = v_obs
            diag["c_peak"] = fe["c_peak"].detach()
            diag["v_pred"] = all_v[:, 1:].detach()
            diag["p_bounce"] = F.softmax(all_bnd[:, 1:], dim=-1)[..., 1].detach()
        return {
            "logits": logits_seq,
            "aux_loss": logits_seq.new_zeros(()),
            "diagnostics": diag,
        }

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        self.forward(frames, return_aux=False)
        v_last, bnd_last, dl_last, dr_last, length = self._last_v_and_bnd
        return self.vel_head(v_last, bnd_last, dl_last, dr_last, length=length)[:, 0]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_velocity_model(
    name: str,
    max_lag: int = 20,
    d_model: int = 64,
    **kwargs: Any,
) -> _BaseVelocityDynStringModel:
    """Build one of the continuous-velocity extrapolation models.

    Supported names:
      - "Vel-Markov1"
      - "M1-Soft-Vel"
      - "M2b-Vel"
      - "M2b-ResGate-Vel"
      - "M4-EYaad-Vel"
    """
    key = name.strip().lower().replace("_", "-")
    if key in ("vel-markov1", "markov1-vel", "markov1"):
        return VelMarkov1(d_model=d_model, max_lag=max_lag, **kwargs)
    if key in ("m1-soft-vel", "m1-vel"):
        return M1SoftVel(d_model=d_model, max_lag=max_lag, **kwargs)
    if key in ("m2b-vel",):
        return M2bVel(d_model=d_model, max_lag=max_lag, **kwargs)
    if key in ("m2b-resgate-vel", "m2b-resgate"):
        return M2bResGateVel(d_model=d_model, max_lag=max_lag, **kwargs)
    if key in ("m4-eyaad-vel", "m4-vel"):
        return M4EYaadVel(d_model=d_model, max_lag=max_lag, **kwargs)
    raise ValueError(
        f"Unknown velocity model {name!r}. Expected one of "
        "['Vel-Markov1', 'M1-Soft-Vel', 'M2b-Vel', 'M2b-ResGate-Vel', 'M4-EYaad-Vel']."
    )
