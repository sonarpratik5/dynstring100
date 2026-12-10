"""Dynamic Memory, COMET JEPA-EBM, and Hybrid E-Yaad models for DynString-100.

Reuses the exact AdjacentRelationalFrontend, CopyPointerHead, marginalized_copy_loss,
copy_predict_probs, and copy_predict_tokens from models_static.py for confound-free
Bitter-Lesson parity across both frontend_mode="hard" and frontend_mode="soft".

Models:
- M2aGatedDeltaNet: Algebraically corrected Gated DeltaNet (Yang et al., ICLR 2025)
- M2bHuberYaad: Huber-clipped MIRAS/Yaad + sliding-window omega-rule refinement
  (tunable `delta`, `alpha_scale` for C2-vs-B4 Pareto frontier sweeps)
- M3CometJEPAEBM: COMET-factored 2-slot spatially local JEPA-EBM with EMA target,
  VICReg + 3-tier self-supervised IRED InfoNCE, residual-norm Barron GNC inference
  (Charbonnier -> Cauchy), optional pointer-space top-B energy reranking, and
  `n_inf_steps=0` M3-Amort ablation.
- M4EYaadHybrid: Dual-criterion energy-gated fast weights combining Cauchy-IRLS
  Huber-Yaad memory with COMET (E_cur, E_law) + gradient alignment fast-flush
  (tunable `tau_cur`, `tau_law`, `c_scale` for C2-vs-B4 Pareto sweeps).

Factory:
- build_dynamic_model(name, frontend_mode="hard", d_model=96, **kwargs)
  supporting ["M2a", "M2b", "M3", "M3-Amort", "M4-EYaad"].
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models_static import (
    VOCAB_SIZE,
    AdjacentRelationalFrontend,
    CopyPointerHead,
    _boundary_features,
    apply_rope_1d,
    copy_predict_probs,
    copy_predict_tokens,
    count_parameters,
    marginalized_copy_loss,
)

__all__ = [
    "VOCAB_SIZE",
    "huber_grad",
    "vicreg_loss",
    "SpatialConditionedBlock",
    "SpatialConditionedDecoder",
    "TransitionAttentionPool",
    "CometEnergyModule",
    "SignedCometEnergyModule",
    "M2aGatedDeltaNet",
    "M2bHuberYaad",
    "M2bResGate",
    "M3CometJEPAEBM",
    "M4EYaadHybrid",
    "M4EYaadV2",
    "build_dynamic_model",
    "count_parameters",
    "marginalized_copy_loss",
    "copy_predict_probs",
    "copy_predict_tokens",
]


# ---------------------------------------------------------------------------
# Mathematical Utilities (MPS-safe pure PyTorch)
# ---------------------------------------------------------------------------


def huber_grad(r: torch.Tensor, delta: float, eps: float = 1e-8) -> torch.Tensor:
    """Exact gradient of the vector Huber loss H_delta(||r||_2).

    Returns r when ||r||_2 <= delta and delta * r / ||r||_2 when ||r||_2 > delta.
    """
    if delta <= 0.0:
        return torch.zeros_like(r)
    norm = torch.sqrt((r * r).sum(dim=-1, keepdim=True) + eps)
    scale = torch.clamp(float(delta) / norm, max=1.0)
    return r * scale


def vicreg_loss(x: torch.Tensor, gamma: float = 1.0, cov_weight: float = 0.1) -> torch.Tensor:
    """VICReg variance + off-diagonal covariance anti-collapse loss (Bardes et al., ICLR 2022).

    Args:
        x: FloatTensor[..., D]
    """
    flat = x.reshape(-1, x.shape[-1]).float()
    n, d = flat.shape
    if n < 4 or d < 2:
        return flat.new_zeros(())

    # Variance hinge: encourage std >= gamma along every dimension
    std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()

    # Covariance penalty: decorrelate dimensions (including COMET slots)
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = torch.matmul(centered.transpose(0, 1), centered) / float(max(n - 1, 1))
    eye = torch.eye(d, device=flat.device, dtype=flat.dtype)
    off_diag = cov * (1.0 - eye)
    cov_loss = (off_diag * off_diag).sum() / float(d)
    return var_loss + cov_weight * cov_loss


def _masked_median(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MPS-safe exact median over valid entries along the last dimension.

    Args:
        values: [N, W]
        mask: BoolTensor[N, W] (at least 1 True per row)
    Returns:
        FloatTensor[N, 1]
    """
    large = torch.full_like(values, 1e9)
    masked = torch.where(mask, values, large)
    sorted_vals, _ = torch.sort(masked, dim=-1)
    n_valid = mask.long().sum(dim=-1).clamp(min=1)
    mid_idx = ((n_valid - 1) // 2).unsqueeze(-1)  # [N, 1]
    return torch.gather(sorted_vals, dim=-1, index=mid_idx)


def _compute_single_frame_state(
    frontend: AdjacentRelationalFrontend,
    frames: torch.Tensor,
) -> torch.Tensor:
    """Encode each frame independently via the shared AdjacentRelationalFrontend.

    Returns u: [B, T, L, d_model] with ZERO dependence on s_{t-1} (prevents
    decoder stride-copying shortcuts and ensures strict 2-frame Markov energies).
    """
    bsz, t_len, length = frames.shape
    flat = frames.reshape(bsz * t_len, 1, length)
    u_flat = frontend(flat)  # [B*T, 1, L, d_model]
    return u_flat.reshape(bsz, t_len, length, -1)


# ---------------------------------------------------------------------------
# Purely Spatial Conditioned Decoder & Transition Attention Pooler
# ---------------------------------------------------------------------------


class TransitionAttentionPool(nn.Module):
    """Length- & width-invariant motion-saliency attention pooler over spatial features.

    When optional single-frame reference `h_ref` (`u_single`) is passed, computes
    spatially-centered transition saliency `||(h - h_ref) - mean_i(h - h_ref)||_2`:
      - Subtracting `mean_i(h - h_ref)` cancels the uniform `has_prev` shift across all
        static background cells and static walls (bg_sal drops to ~0.05 on w=1).
      - On sparse w=1, isolates the exact arriving actor cell >50:1 over the departing
        BG cell (which lacks displacement features), placing >72% weight on the actor.
      - On balanced w=50, places top weights cleanly on the exact shifting block edges
        while remaining smooth enough for learned attention heads `score(hn)` to specialize.
    Zero hardcoded ==; works identically on hard & soft frontends, sparse & balanced, any L.
    """

    def __init__(self, d_model: int = 96, d_out: int = 96, n_pool_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_pool_heads = n_pool_heads
        self.norm = nn.LayerNorm(d_model)
        self.score = nn.Linear(d_model, n_pool_heads)
        self.val = nn.Linear(d_model, d_model)
        # Learnable saliency prior temperature (init 6.0 balances sparse focus & head plasticity)
        self.sal_temp = nn.Parameter(torch.full((1, 1, 1, n_pool_heads), 6.0))
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out),
        )

    def forward(self, h: torch.Tensor, h_ref: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pool [B, T, L, d_model] -> [B, T, d_out], optionally using centered diff h - h_ref."""
        bsz, t_len, length, d = h.shape
        hn = self.norm(h)

        if h_ref is not None:
            # Centered transition difference: cancels uniform has_prev shift on static BG & walls
            # while isolating the exact arriving actor (w=1) and shifting block edges (w=50).
            diff = h.detach() - h_ref.detach()
            diff_c = diff - diff.mean(dim=2, keepdim=True)
            sal = torch.sqrt((diff_c * diff_c).mean(dim=-1) + 1e-8)  # [B, T, L]
        else:
            dev = hn - hn.mean(dim=2, keepdim=True)
            sal = torch.sqrt((dev * dev).mean(dim=-1) + 1e-8)

        sal_norm = sal / (sal.amax(dim=2, keepdim=True) + 1e-5)  # [B, T, L] in [0, 1]
        logits = self.score(hn) + self.sal_temp * sal_norm.unsqueeze(-1)  # [B, T, L, H]
        weights = F.softmax(logits, dim=2)  # [B, T, L, H]

        v = self.val(hn).view(bsz, t_len, length, self.n_pool_heads, d // self.n_pool_heads)
        pooled_attn = (weights.unsqueeze(-1) * v).sum(dim=2).reshape(bsz, t_len, d)
        # Saliency-weighted feature summary (avoids static-wall max-pool distraction)
        w_mean = weights.mean(dim=-1, keepdim=True)  # [B, T, L, 1]
        pooled_sal = (w_mean * hn).sum(dim=2)
        return self.out_proj(torch.cat([pooled_attn, pooled_sal], dim=-1))


class SpatialConditionedBlock(nn.Module):
    """Purely within-frame spatial Transformer block conditioned via FiLM (NO temporal leak)."""

    def __init__(
        self,
        d_model: int = 96,
        n_heads: int = 4,
        d_cond: int = 96,
        d_ff: int = 192,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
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

        # FiLM modulation from global episode rule/memory vector cond
        self.film = nn.Linear(d_cond, 4 * d_model)
        nn.init.normal_(self.film.weight, mean=0.0, std=0.08)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Process x: [N, L, d_model] conditioned on cond: [N, d_cond]."""
        nb, length, d = x.shape
        device = x.device

        g1, b1, g2, b2 = self.film(cond).unsqueeze(1).chunk(4, dim=-1)  # each [N, 1, d]

        # 1. FiLM-modulated within-frame 1D-RoPE spatial self-attention
        h1 = self.norm1(x) * (1.0 + g1) + b1
        qkv = self.qkv(h1).view(nb, length, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [N, H, L, d_head]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos = torch.arange(length, device=device, dtype=torch.float32)
        q = apply_rope_1d(q, pos, base=500.0)
        k = apply_rope_1d(k, pos, base=500.0)

        attn_logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_head))
        attn_probs = F.softmax(attn_logits, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(nb, length, d)
        x = x + self.out_proj(attn_out)

        # 2. FiLM-modulated FFN
        h2 = self.norm2(x) * (1.0 + g2) + b2
        x = x + self.ffn(h2)
        return x


class SpatialConditionedDecoder(nn.Module):
    """Shared purely spatial predictor + CopyPointerHead for all dynamic/EBM models.

    Takes single-frame state u_t: [B, T_s, L, d_model] and learned conditioning
    vector cond: [B, T_s, d_cond] (fast-weight memory readout m_t, or M3's
    [z*, learned energy direction posterior]).
    Produces copy_logits: [B, T_s, L, L] via the shared CopyPointerHead.
    """

    def __init__(
        self,
        d_model: int = 96,
        d_cond: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 192,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.cond_proj = nn.Sequential(
            nn.Linear(d_cond, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [
                SpatialConditionedBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_cond=d_model,
                    d_ff=d_ff,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.pointer_head = CopyPointerHead(d_model=d_model, n_heads=n_heads)
        # Neutral/negative initial stay bias prevents random stay-in-place saddle traps on sparse w=1
        nn.init.zeros_(self.pointer_head.stay_gate.weight)
        nn.init.constant_(self.pointer_head.stay_gate.bias, -1.0)

    def forward(
        self,
        u: torch.Tensor,
        cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode copy_logits [B, T_s, L, L] and decoded spatial state [B, T_s, L, d_model]."""
        bsz, t_len, length, d = u.shape
        c_vec = self.cond_proj(cond)  # [B, T_s, d]

        # Direct additive conditioning + FiLM ensures strong step-0 gradient into memory/z*
        x = (u + c_vec.unsqueeze(2)).reshape(bsz * t_len, length, d)
        c_flat = c_vec.reshape(bsz * t_len, d)
        for blk in self.blocks:
            x = blk(x, c_flat)
        h_dec = self.final_norm(x).reshape(bsz, t_len, length, d)

        # Shared CopyPointerHead(h_dec) — exact parity with M1-Hard/M1-Soft
        copy_logits = self.pointer_head(h_dec)  # [B, T_s, L, L]
        return copy_logits, h_dec


# ---------------------------------------------------------------------------
# Base Class for Dynamic / EBM Models
# ---------------------------------------------------------------------------


class _BaseDynamicDynStringModel(nn.Module):
    """Common DynString-100 contract for M2a, M2b, M3, M3-Amort, and M4-EYaad."""

    output_mode: str = "copy"

    def __init__(
        self,
        frontend_mode: str = "hard",
        d_model: int = 96,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__()
        self.frontend_mode = frontend_mode
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.frontend = AdjacentRelationalFrontend(
            d_model=d_model,
            mode=frontend_mode,
            vocab_size=vocab_size,
        )

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        """Predict copy logits [B, L, L] for frame T (next step after frames[:, -1])."""
        raise NotImplementedError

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
# Model 1: M2aGatedDeltaNet (Algebraically Corrected L2 Fast-Weight Memory)
# ---------------------------------------------------------------------------


class M2aGatedDeltaNet(_BaseDynamicDynStringModel):
    """M2a: Naive L2 Fast-Weight Dynamic Memory with corrected Gated DeltaNet rule.

    Per-episode fast-weight matrix S_t in R^{d_k x d_v} (reset at t=0), updated online via
    the algebraically consistent Gated DeltaNet rule (Yang et al., ICLR 2025):
        S_t = alpha_t * S_{t-1} + beta_t * k_t @ (v_t - (alpha_t * S_{t-1})^T @ k_t)^T
    """

    def __init__(
        self,
        frontend_mode: str = "hard",
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_k: int = 32,
        d_v: int = 64,
        n_read_queries: int = 2,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(frontend_mode=frontend_mode, d_model=d_model, vocab_size=vocab_size)
        self.d_k = d_k
        self.d_v = d_v
        self.n_read_queries = n_read_queries

        self.trans_pool = TransitionAttentionPool(d_model=d_model, d_out=d_model, n_pool_heads=4)
        self.state_pool = TransitionAttentionPool(d_model=d_model, d_out=d_model, n_pool_heads=2)

        # Shared orthogonal slot-key prototype bank so write keys k_t and read queries q_t
        # align cleanly across sprite positions while supporting distinct interior/boundary slots.
        slot_init = torch.empty(n_read_queries, d_k)
        nn.init.orthogonal_(slot_init)
        self.slot_keys = nn.Parameter(F.normalize(slot_init, p=2, dim=-1))

        self.k_router = nn.Linear(d_model, n_read_queries)
        nn.init.zeros_(self.k_router.weight)
        # Slight initial preference for slot 0 so early episodes populate slot 0 cleanly
        bias_init = torch.zeros(n_read_queries)
        bias_init[0] = 1.0
        self.k_router.bias.data.copy_(bias_init)
        self.k_res = nn.Linear(d_model, d_k)
        nn.init.normal_(self.k_res.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.k_res.bias)

        self.v_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_v),
        )
        self.q_res = nn.Linear(d_model, n_read_queries * d_k)
        nn.init.normal_(self.q_res.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.q_res.bias)

        self.alpha_gate = nn.Linear(d_model, 1)
        self.beta_gate = nn.Linear(d_model, 1)
        # Initialize high retention (alpha ~ 0.92) and moderate write rate (beta ~ 0.5)
        nn.init.zeros_(self.alpha_gate.weight)
        nn.init.constant_(self.alpha_gate.bias, 2.5)
        nn.init.zeros_(self.beta_gate.weight)
        nn.init.constant_(self.beta_gate.bias, 0.0)

        self.mem_out_dim = n_read_queries * d_v
        self.mem_norm = nn.LayerNorm(self.mem_out_dim)
        self.decoder = SpatialConditionedDecoder(
            d_model=d_model,
            d_cond=self.mem_out_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_model * 2,
        )

    def _extract_memory_inputs(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (u_single, k_all, v_all, q_all, alpha_all, beta_all)."""
        bsz, t_len, _ = frames.shape
        h_trans = self.frontend(frames)  # [B, T, L, d]
        u_single = _compute_single_frame_state(self.frontend, frames)  # [B, T, L, d]

        x_trans = self.trans_pool(h_trans, h_ref=u_single)  # [B, T, d]
        x_state = self.state_pool(u_single)  # [B, T, d]

        # Shared slot-prototype key/query space (eliminates position-induced key-query scrambling)
        p_keys = F.normalize(self.slot_keys, p=2, dim=-1)  # [n_q, d_k]
        route_k = F.softmax(self.k_router(x_trans), dim=-1)  # [B, T, n_q]
        k_base = torch.matmul(route_k, p_keys)  # [B, T, d_k]
        # Unit-norm keys guarantee contractive stability: eigenvalues of (I - beta k k^T) in [0, 1]
        k_all = F.normalize(k_base + 0.1 * self.k_res(x_trans), p=2, dim=-1)

        # Scaled values (||v_t||_2 ~ O(1) without sphere projection collapse!) so clean
        # residuals ||r_t||_2 ~ 0.1-0.4 and glitches/shifts ~ 1.0-2.5 for Huber delta sweeps
        v_all = self.v_proj(x_trans) / math.sqrt(float(self.d_v))  # [B, T, d_v]

        q_delta = self.q_res(x_state).view(bsz, t_len, self.n_read_queries, self.d_k)
        q_all = F.normalize(p_keys.view(1, 1, self.n_read_queries, self.d_k) + 0.1 * q_delta, p=2, dim=-1)

        alpha_all = torch.sigmoid(self.alpha_gate(x_trans))  # [B, T, 1]
        beta_all = torch.sigmoid(self.beta_gate(x_trans))  # [B, T, 1]
        return u_single, k_all, v_all, q_all, alpha_all, beta_all

    def _run_memory_scan(
        self,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        q_all: torch.Tensor,
        alpha_all: torch.Tensor,
        beta_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run online corrected Gated DeltaNet scan across t=0..T-1."""
        bsz, t_len, _ = k_all.shape
        device = k_all.device
        dtype = k_all.dtype

        # Reset per-episode fast-weight matrix S_0 = 0
        s_mat = torch.zeros((bsz, self.d_k, self.d_v), device=device, dtype=dtype)
        mem_reads: List[torch.Tensor] = []
        res_norms: List[torch.Tensor] = []

        for t in range(t_len):
            if t >= 1:
                k_t = k_all[:, t]  # [B, d_k]
                v_t = v_all[:, t]  # [B, d_v]
                a_t = alpha_all[:, t].unsqueeze(-1)  # [B, 1, 1]
                b_t = beta_all[:, t].unsqueeze(-1)  # [B, 1, 1]

                # Algebraically corrected Gated DeltaNet (Yang et al., ICLR 2025):
                # S_pred = alpha_t * S_{t-1}
                # r_t = v_t - S_pred^T @ k_t
                # S_t = S_pred + beta_t * k_t @ r_t^T
                s_pred = a_t * s_mat
                v_pred = torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)  # [B, d_v]
                r_t = v_t - v_pred  # [B, d_v]
                res_norms.append(r_t.detach().norm(dim=-1))
                update = torch.bmm(k_t.unsqueeze(2), r_t.unsqueeze(1))  # [B, d_k, d_v]
                s_mat = s_pred + b_t * update

            # Read m_t = S_t^T @ q_t -> [B, n_q, d_v] -> [B, n_q * d_v]
            m_t = torch.bmm(q_all[:, t], s_mat).reshape(bsz, self.mem_out_dim)
            mem_reads.append(m_t)

        m_seq = torch.stack(mem_reads, dim=1)  # [B, T, mem_out_dim]
        diag: Dict[str, Any] = {}
        if res_norms:
            diag["residual_norm"] = torch.stack(res_norms, dim=1)  # [B, T-1]
        return m_seq, diag

    def _encode_all(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        u_single, k_all, v_all, q_all, alpha_all, beta_all = self._extract_memory_inputs(
            frames
        )
        m_seq, mem_diag = self._run_memory_scan(k_all, v_all, q_all, alpha_all, beta_all)
        all_logits, h_dec = self.decoder(u_single, self.mem_norm(m_seq))
        mem_diag["mem_read"] = m_seq.detach()
        return all_logits, h_dec, mem_diag

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        del context_len
        all_logits, h_dec, mem_diag = self._encode_all(frames)
        logits = all_logits[:, :-1]
        aux_loss = logits.new_zeros(())
        diagnostics: Dict[str, Any] = {}
        if return_aux:
            diagnostics["h_state"] = h_dec.detach()
            diagnostics.update(mem_diag)
        return {
            "logits": logits,
            "aux_loss": aux_loss,
            "diagnostics": diagnostics,
        }

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        all_logits, _, _ = self._encode_all(frames)
        return all_logits[:, -1]


# ---------------------------------------------------------------------------
# Model 2: M2bHuberYaad (Robust Huber-Yaad + Sliding-Window Omega-Rule)
# ---------------------------------------------------------------------------


class M2bHuberYaad(M2aGatedDeltaNet):
    """M2b: Robust Dynamic Memory (MIRAS/Yaad Huber attentional bias + sliding window).

    Same backbone and fast-weight capacity as M2aGatedDeltaNet, replacing L2 delta
    error with vector Huber-clipped residual `huber_grad(r_t, delta)` plus optional
    sliding-window omega-rule refinement and tunable retention scaling.

    Public eval-time Pareto sweep attributes:
        `delta` (float): Huber clipping threshold (tighter -> higher C2, slower B4).
        `alpha_scale` (float): Multiplier on forget gate alpha_t (lower -> faster B4, lower retention).
    """

    def __init__(
        self,
        frontend_mode: str = "hard",
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_k: int = 32,
        d_v: int = 64,
        n_read_queries: int = 2,
        delta: float = 0.5,
        alpha_scale: float = 1.0,
        alpha_min: float = 0.0,
        window_size: int = 4,
        omega_weight: float = 0.2,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(
            frontend_mode=frontend_mode,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_v,
            n_read_queries=n_read_queries,
            vocab_size=vocab_size,
        )
        # Tunable attributes for C2-vs-B4 Pareto frontier sweeps at eval time
        self.delta: float = float(delta)
        self.alpha_scale: float = float(alpha_scale)
        self.alpha_min: float = float(alpha_min)
        self.window_size: int = int(window_size)
        self.omega_weight: float = float(omega_weight)

    def set_pareto_params(
        self,
        delta: Optional[float] = None,
        alpha_scale: Optional[float] = None,
        alpha_min: Optional[float] = None,
    ) -> None:
        if delta is not None:
            self.delta = float(delta)
        if alpha_scale is not None:
            self.alpha_scale = float(alpha_scale)
        if alpha_min is not None:
            self.alpha_min = float(alpha_min)

    def _run_memory_scan(
        self,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        q_all: torch.Tensor,
        alpha_all: torch.Tensor,
        beta_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run online Huber-Yaad + sliding-window omega-rule fast-weight scan."""
        bsz, t_len, _ = k_all.shape
        device = k_all.device
        dtype = k_all.dtype

        s_mat = torch.zeros((bsz, self.d_k, self.d_v), device=device, dtype=dtype)
        mem_reads: List[torch.Tensor] = []
        res_norms: List[torch.Tensor] = []
        clip_ratios: List[torch.Tensor] = []
        alpha_hist: List[torch.Tensor] = []

        delta = float(self.delta)
        alpha_scale = float(self.alpha_scale)
        alpha_min = float(self.alpha_min)

        for t in range(t_len):
            if t >= 1:
                k_t = k_all[:, t]  # [B, d_k]
                v_t = v_all[:, t]  # [B, d_v]
                a_raw = alpha_all[:, t]
                if alpha_min > 0.0:
                    a_raw = alpha_min + (1.0 - alpha_min) * a_raw
                a_t = (a_raw * alpha_scale).clamp(0.0, 0.999).unsqueeze(-1)  # [B, 1, 1]
                alpha_hist.append(a_t.detach().squeeze(-1).squeeze(-1))
                b_t = beta_all[:, t].unsqueeze(-1)  # [B, 1, 1]

                # 1. Corrected Gated DeltaNet prediction with Huber-clipped Yaad residual
                s_pred = a_t * s_mat
                v_pred = torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
                r_t = v_t - v_pred
                r_norm = torch.sqrt((r_t * r_t).sum(dim=-1) + 1e-8)
                res_norms.append(r_norm.detach())
                clip_ratios.append((r_norm.detach() > delta).float())

                g_t = huber_grad(r_t, delta=delta)
                s_mat = s_pred + b_t * torch.bmm(k_t.unsqueeze(2), g_t.unsqueeze(1))

                # 2. Sliding-window robust omega-rule refinement (ATLAS/Yaad)
                if self.window_size > 1 and self.omega_weight > 0.0 and t >= 2:
                    w_start = max(1, t - self.window_size + 1)
                    k_win = k_all[:, w_start : t + 1]  # [B, W_eff, d_k]
                    v_win = v_all[:, w_start : t + 1]  # [B, W_eff, d_v]
                    v_win_pred = torch.bmm(k_win, s_mat)  # [B, W_eff, d_v]
                    r_win = v_win - v_win_pred
                    g_win = huber_grad(r_win, delta=delta)  # [B, W_eff, d_v]
                    w_eff = k_win.shape[1]
                    # Average outer product over sliding window
                    grad_s = torch.bmm(k_win.transpose(1, 2), g_win) / float(w_eff)
                    s_mat = s_mat + (self.omega_weight * b_t) * grad_s

            m_t = torch.bmm(q_all[:, t], s_mat).reshape(bsz, self.mem_out_dim)
            mem_reads.append(m_t)

        m_seq = torch.stack(mem_reads, dim=1)
        diag: Dict[str, Any] = {}
        if res_norms:
            diag["residual_norm"] = torch.stack(res_norms, dim=1)
            diag["clip_rate"] = torch.stack(clip_ratios, dim=1).mean()
            diag["alpha_eff"] = torch.stack(alpha_hist, dim=1)
        return m_seq, diag


class M2bResGate(M2aGatedDeltaNet):
    """M2b-ResGate: Zero-EBM Residual-Norm Cauchy Freeze + 2-Step Consistent-Residual Release.

    Apples-to-apples control for M4EYaadV2 testing whether the learned JEPA shared-latent
    energy is actually needed beyond a simpler residual-norm detector inside fast weights:
      - Exact same backbone, frontend, TransitionAttentionPool, fast-weight matrix S_t,
        alpha_min=0.5, beta_max=0.5, and CopyPointerHead as M2b (ZERO energy network,
        ZERO z, ZERO InfoNCE!).
      - Residual-Norm Cauchy Freeze:
            r_t = ||v_t - S_{t-1}^T k_t||_2  (detached; identical in train and eval)
            w_t = c_r^2 / (c_r^2 + max(0, r_t - r_base)^2)
            alpha_default = 1 - w_t * (1 - alpha_t),  beta_default = w_t * beta_t
      - 2-Step Consistent-Residual Release (NO EBM):
            When r_{t-1} > tau_r AND r_t > tau_r AND ||v_t - v_{t-1}||_2 < tau_cons:
            fire surgical flush (alpha_eff -> 0.05, beta_eff -> 1.0, unclipped write).
      - Leak-free train-alphabet calibration via `calibrate_thresholds_from_loader(batches)`
        using the exact same held-out AB/CD quantile protocol as M4EYaadV2.
    """

    def __init__(
        self,
        frontend_mode: str = "soft",
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_k: int = 32,
        d_v: int = 64,
        n_read_queries: int = 2,
        alpha_min: float = 0.5,
        beta_max: float = 0.5,
        delta: float = 0.5,
        r_base: float = 0.25,
        c_r: float = 0.20,
        tau_r: float = 0.60,
        tau_cons: float = 0.40,
        use_cauchy: bool = True,
        use_2step: bool = True,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(
            frontend_mode=frontend_mode,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_v,
            n_read_queries=n_read_queries,
            vocab_size=vocab_size,
        )
        # Match M4EYaadV2 initial retention bias (alpha ~ 0.91 with alpha_min=0.5)
        nn.init.constant_(self.alpha_gate.bias, 1.5)

        self.alpha_min: float = float(alpha_min)
        self.beta_max: float = float(beta_max)
        self.delta: float = float(delta)
        self.r_base: float = float(r_base)
        self.c_r: float = float(c_r)
        self.tau_r: float = float(tau_r)
        self.tau_cons: float = float(tau_cons)
        self.use_cauchy: bool = bool(use_cauchy)
        self.use_2step: bool = bool(use_2step)

        # Online clean-residual EMA buffers (self-calibrated during training; bypassed once calibrated)
        self.register_buffer("ema_r_clean", torch.tensor(float(r_base)))
        self.register_buffer("ema_r_mad", torch.tensor(float(c_r)))
        self.register_buffer("ema_d_clean", torch.tensor(float(tau_cons)))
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
        delta: Optional[float] = None,
        alpha_min: Optional[float] = None,
    ) -> None:
        if r_base is not None:
            self.r_base = float(r_base)
        if c_r is not None:
            self.c_r = float(c_r)
        if tau_r is not None:
            self.tau_r = float(tau_r)
        if tau_cons is not None:
            self.tau_cons = float(tau_cons)
        if delta is not None:
            self.delta = float(delta)
        if alpha_min is not None:
            self.alpha_min = float(alpha_min)
        if any(v is not None for v in (r_base, c_r, tau_r, tau_cons)):
            self.is_calibrated = True

    @torch.no_grad()
    def _encode_shifted_values(
        self,
        frames: torch.Tensor,
        shift: int,
    ) -> torch.Tensor:
        """Compute value vectors v_t [B, T-1, d_v] for transitions (s_{t-1} -> roll(s_t, shift))."""
        bsz, t_len, length = frames.shape
        t_tr = t_len - 1
        src = frames[:, :-1]  # [B, T-1, L]
        tgt = torch.roll(frames[:, 1:], shifts=shift, dims=-1)  # [B, T-1, L]
        pairs = torch.stack([src, tgt], dim=2).reshape(bsz * t_tr, 2, length)
        h_pair = self.frontend(pairs)  # [B*t_tr, 2, L, d]
        u_pair = _compute_single_frame_state(self.frontend, pairs)  # [B*t_tr, 2, L, d]
        x_pair = self.trans_pool(h_pair, h_ref=u_pair)[:, 1]  # [B*t_tr, d]
        v_shift = self.v_proj(x_pair) / math.sqrt(float(self.d_v))  # [B*t_tr, d_v]
        return v_shift.reshape(bsz, t_tr, self.d_v)

    def calibrate_thresholds_from_loader(
        self,
        batches: List[Any],
        q_clean_r: float = 0.92,
        q_clean_cons: float = 0.90,
    ) -> Dict[str, Any]:
        """Calibrate (r_base, c_r, tau_r, tau_cons) strictly from held-out train-alphabet batches.

        Exact apples-to-apples mirror of M4EYaadV2.calibrate_thresholds_from_loader:
        uses clean AB/CD residual & consecutive-value distributions plus synthetic local ±1
        shifts and (+1, -1) incompatible pairs on the exact same AB/CD batches (ZERO XY data!).
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        r_clean_all: List[torch.Tensor] = []
        r_shift_all: List[torch.Tensor] = []
        d_clean_all: List[torch.Tensor] = []
        d_incompat_all: List[torch.Tensor] = []

        with torch.no_grad():
            for item in batches:
                frames = item["frames"] if isinstance(item, dict) else item
                frames = frames.to(device).long()
                bsz, t_len, _ = frames.shape
                if t_len < 4:
                    continue

                _, k_all, v_all, _, alpha_all, beta_all = self._extract_memory_inputs(frames)
                alpha_raw = self.alpha_min + (1.0 - self.alpha_min) * alpha_all
                beta_raw = self.beta_max * beta_all

                # Run clean un-gated memory trajectory to record exact clean S_{t-1}^T k_t
                s_mat = torch.zeros((bsz, self.d_k, self.d_v), device=device, dtype=v_all.dtype)
                v_mem_list: List[torch.Tensor] = []
                r_c_list: List[torch.Tensor] = []

                for t in range(1, t_len):
                    k_t = k_all[:, t]
                    v_t = v_all[:, t]
                    a_t = alpha_raw[:, t]
                    b_t = beta_raw[:, t]
                    if t == 1:
                        s_pred = a_t.unsqueeze(-1) * s_mat
                        r_vec = v_t - torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
                        s_mat = s_pred + torch.bmm(k_t.unsqueeze(2), r_vec.unsqueeze(1))
                    else:
                        v_mem = torch.bmm(k_t.unsqueeze(1), s_mat).squeeze(1)
                        v_mem_n = F.normalize(v_mem, p=2, dim=-1, eps=1e-6)
                        v_t_n = F.normalize(v_t, p=2, dim=-1, eps=1e-6)
                        v_mem_list.append(v_mem_n)
                        r_c = torch.sqrt(((v_t_n - v_mem_n) ** 2).sum(dim=-1) + 1e-8)
                        r_c_list.append(r_c)
                        s_pred = a_t.unsqueeze(-1) * s_mat
                        v_pred = torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
                        r_vec = huber_grad(v_t - v_pred, delta=self.delta)
                        s_mat = s_pred + b_t.unsqueeze(-1) * torch.bmm(
                            k_t.unsqueeze(2), r_vec.unsqueeze(1)
                        )

                v_mem_seq = torch.stack(v_mem_list, dim=1)  # [B, T-2, d_v] (unit-norm)
                r_clean_all.append(torch.stack(r_c_list, dim=1).reshape(-1).cpu())

                # Clean consecutive same-rule consistency ||hat(v)_t - hat(v)_{t-1}||_2 for t=2..T-1
                v_all_n = F.normalize(v_all, p=2, dim=-1, eps=1e-6)
                d_c = torch.sqrt(((v_all_n[:, 2:] - v_all_n[:, 1:-1]) ** 2).sum(dim=-1) + 1e-8)
                d_clean_all.append(d_c.reshape(-1).cpu())

                # Synthetic local ±1 shifted transitions on the EXACT same AB/CD batch
                v_p1 = F.normalize(self._encode_shifted_values(frames, shift=1), p=2, dim=-1, eps=1e-6)
                v_m1 = F.normalize(self._encode_shifted_values(frames, shift=-1), p=2, dim=-1, eps=1e-6)

                # Local ±1 shift residual norms against clean hat(S_{t-1}^T k_t) (t=2..T-1 -> index 1..)
                r_sh_p1 = torch.sqrt(((v_p1[:, 1:] - v_mem_seq) ** 2).sum(dim=-1) + 1e-8)
                r_sh_m1 = torch.sqrt(((v_m1[:, 1:] - v_mem_seq) ** 2).sum(dim=-1) + 1e-8)
                r_shift_all.append(torch.cat([r_sh_p1.reshape(-1), r_sh_m1.reshape(-1)]).cpu())

                # Synthetic incompatible (+1, -1) pair consistency ||hat(v_m1)[t] - hat(v_p1)[t-1]||_2
                d_inc_1 = torch.sqrt(((v_m1[:, 1:] - v_p1[:, :-1]) ** 2).sum(dim=-1) + 1e-8)
                d_inc_2 = torch.sqrt(((v_p1[:, 1:] - v_m1[:, :-1]) ** 2).sum(dim=-1) + 1e-8)
                d_incompat_all.append(torch.cat([d_inc_1.reshape(-1), d_inc_2.reshape(-1)]).cpu())

        r_c = torch.cat(r_clean_all).float()
        r_s = torch.cat(r_shift_all).float()
        d_c = torch.cat(d_clean_all).float()
        d_inc = torch.cat(d_incompat_all).float()

        # Trim top 8% (natural bounces & C1 train glitches) for clean tail quantiles
        r_inlier = r_c[r_c <= torch.quantile(r_c, 0.92)]
        d_inlier = d_c[d_c <= torch.quantile(d_c, 0.92)]

        r_base = float(torch.quantile(r_c, 0.50).item())
        r_q_hi = float(torch.quantile(r_inlier, q_clean_r).item())
        r_sh_q25 = float(torch.quantile(r_s, 0.25).item())
        r_sh_q50 = float(torch.quantile(r_s, 0.50).item())

        if r_sh_q25 > r_q_hi:
            tau_r = 0.5 * (r_q_hi + r_sh_q25)
        elif r_sh_q50 > r_q_hi:
            tau_r = 0.5 * (r_q_hi + r_sh_q50)
        else:
            tau_r = max(r_q_hi, r_base + 0.15)

        c_r = max(0.10, 0.70 * max(tau_r - r_base, 0.15))

        d_q_hi = float(torch.quantile(d_inlier, q_clean_cons).item())
        d_inc_q25 = float(torch.quantile(d_inc, 0.25).item())
        d_inc_q50 = float(torch.quantile(d_inc, 0.50).item())

        if d_inc_q25 > d_q_hi:
            tau_cons = 0.5 * (d_q_hi + d_inc_q25)
        else:
            tau_cons = 0.5 * (d_q_hi + max(d_q_hi, d_inc_q50))

        self.r_base = float(round(r_base, 4))
        self.c_r = float(round(c_r, 4))
        self.tau_r = float(round(tau_r, 4))
        self.tau_cons = float(round(tau_cons, 4))
        self.ema_r_clean.fill_(self.r_base)
        self.ema_r_mad.fill_(self.c_r)
        self.ema_d_clean.fill_(self.tau_cons)
        self.is_calibrated = True

        if was_training:
            self.train()

        return {
            "r_base": self.r_base,
            "c_r": self.c_r,
            "tau_r": self.tau_r,
            "tau_cons": self.tau_cons,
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
            },
        }

    def _run_memory_scan(
        self,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        q_all: torch.Tensor,
        alpha_all: torch.Tensor,
        beta_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run online residual-norm Cauchy freeze + 2-step consistent-residual release scan."""
        bsz, t_len, _ = k_all.shape
        device = k_all.device
        dtype = k_all.dtype

        alpha_raw_all = self.alpha_min + (1.0 - self.alpha_min) * alpha_all
        beta_raw_all = self.beta_max * beta_all

        if self.is_calibrated:
            r_base = float(self.r_base)
            c_r = max(0.05, float(self.c_r))
            tau_r = float(self.tau_r)
            tau_cons = float(self.tau_cons)
        else:
            r_base = float(self.ema_r_clean.item())
            mad_now = max(0.05, float(self.ema_r_mad.item()))
            c_r = max(0.10, 1.5 * mad_now)
            tau_r = r_base + 3.0 * mad_now
            tau_cons = max(0.10, float(self.ema_d_clean.item()) + 2.0 * mad_now)
        c2 = c_r * c_r
        delta = float(self.delta)

        s_mat = torch.zeros((bsz, self.d_k, self.d_v), device=device, dtype=dtype)
        prev_v = torch.zeros((bsz, self.d_v), device=device, dtype=dtype)
        prev_high_r = torch.zeros(bsz, device=device, dtype=torch.bool)
        has_prev_step = torch.zeros(bsz, device=device, dtype=torch.bool)

        mem_reads: List[torch.Tensor] = [
            torch.bmm(q_all[:, 0], s_mat).reshape(bsz, self.mem_out_dim)
        ]
        r_cur_list: List[torch.Tensor] = []
        d_2step_list: List[torch.Tensor] = []
        w_list: List[torch.Tensor] = []
        flush_list: List[torch.Tensor] = []
        alpha_eff_list: List[torch.Tensor] = []
        beta_eff_list: List[torch.Tensor] = []

        for t in range(1, t_len):
            k_t = k_all[:, t]  # [B, d_k]
            v_t = v_all[:, t]  # [B, d_v]
            a_t = alpha_raw_all[:, t]  # [B, 1] in [alpha_min, 1]
            b_t = beta_raw_all[:, t]  # [B, 1] in [0, beta_max]

            if t == 1:
                r_cur = torch.zeros(bsz, device=device, dtype=dtype)
                d_2step = torch.zeros(bsz, device=device, dtype=dtype)
                w_t = torch.ones(bsz, device=device, dtype=dtype)
                flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)
                high_r = torch.zeros(bsz, device=device, dtype=torch.bool)
                alpha_eff = a_t
                beta_eff = torch.ones_like(b_t)
                s_pred = alpha_eff.unsqueeze(-1) * s_mat
                r_vec = v_t - torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
                s_mat = s_pred + beta_eff.unsqueeze(-1) * torch.bmm(
                    k_t.unsqueeze(2), r_vec.unsqueeze(1)
                )
            else:
                # Scale-invariant prediction residual norm under S_{t-1}:
                # r_t = ||hat(v_t) - hat(S_{t-1}^T k_t)||_2 (cancels radial decay bias from alpha/delta)
                v_mem = torch.bmm(k_t.unsqueeze(1), s_mat.detach()).squeeze(1)
                v_mem_n = F.normalize(v_mem, p=2, dim=-1, eps=1e-6)
                v_t_n = F.normalize(v_t.detach(), p=2, dim=-1, eps=1e-6)
                r_cur = torch.sqrt(((v_t_n - v_mem_n) ** 2).sum(dim=-1) + 1e-8)
                # 2-step value consistency: d_2step = ||hat(v_t) - hat(v_{t-1})||_2
                d_2step = torch.sqrt(((v_t_n - prev_v) ** 2).sum(dim=-1) + 1e-8)

                if self.use_cauchy:
                    dr = F.relu(r_cur - r_base)
                    w_t = (c2 / (c2 + dr * dr)).clamp(min=0.0, max=1.0)
                else:
                    w_t = torch.ones(bsz, device=device, dtype=dtype)

                high_r = r_cur > tau_r
                if self.use_2step:
                    flush_t = prev_high_r & high_r & has_prev_step & (d_2step < tau_cons)
                else:
                    flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)

                w_col = w_t.unsqueeze(-1)
                alpha_default = 1.0 - w_col * (1.0 - a_t)
                beta_default = b_t * w_col
                alpha_eff = torch.where(
                    flush_t.unsqueeze(-1), torch.full_like(a_t, 0.05), alpha_default
                )
                beta_eff = torch.where(
                    flush_t.unsqueeze(-1), torch.ones_like(b_t), beta_default
                )

                s_pred = alpha_eff.unsqueeze(-1) * s_mat
                v_pred = torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
                r_vec = v_t - v_pred
                r_clipped = huber_grad(r_vec, delta=delta)
                r_eff = torch.where(flush_t.unsqueeze(-1), r_vec, r_clipped)
                s_mat = s_pred + beta_eff.unsqueeze(-1) * torch.bmm(
                    k_t.unsqueeze(2), r_eff.unsqueeze(1)
                )

            prev_v = F.normalize(v_t.detach(), p=2, dim=-1, eps=1e-6)
            prev_high_r = high_r & (~flush_t)
            has_prev_step = ~flush_t

            r_cur_list.append(r_cur.detach())
            d_2step_list.append(d_2step.detach())
            w_list.append(w_t.detach())
            flush_list.append(flush_t.float())
            alpha_eff_list.append(alpha_eff.detach().squeeze(-1))
            beta_eff_list.append(beta_eff.detach().squeeze(-1))
            mem_reads.append(torch.bmm(q_all[:, t], s_mat).reshape(bsz, self.mem_out_dim))

        m_seq = torch.stack(mem_reads, dim=1)
        r_cur_seq = torch.stack(r_cur_list, dim=1)  # [B, T-1]
        d_2step_seq = torch.stack(d_2step_list, dim=1)  # [B, T-1]
        w_seq = torch.stack(w_list, dim=1)  # [B, T-1]
        flush_seq = torch.stack(flush_list, dim=1)  # [B, T-1]

        # Update online clean-residual EMA strictly during uncalibrated training
        if self.training and (not self.is_calibrated) and r_cur_seq.shape[1] > 1:
            with torch.no_grad():
                r_flat = r_cur_seq[:, 1:].reshape(-1)
                med_r = torch.median(r_flat)
                mad_r = torch.median((r_flat - med_r).abs()).clamp(min=0.05) * 1.4826
                d_flat = d_2step_seq[:, 1:].reshape(-1)
                med_d = torch.median(d_flat)
                self.ema_r_clean.mul_(0.95).add_(med_r, alpha=0.05)
                self.ema_r_mad.mul_(0.95).add_(mad_r, alpha=0.05)
                self.ema_d_clean.mul_(0.95).add_(med_d, alpha=0.05)

        diag: Dict[str, Any] = {
            "r_cur": r_cur_seq,
            "residual_norm": r_cur_seq,
            "d_2step": d_2step_seq,
            "w_t": w_seq,
            "w_cauchy": w_seq,
            "flush_2step": flush_seq,
            "flush_mask": flush_seq,
            "flush_rate": flush_seq.mean(),
            "alpha_eff": torch.stack(alpha_eff_list, dim=1),
            "alpha_raw": alpha_raw_all[:, 1:, 0].detach(),
            "beta_eff": torch.stack(beta_eff_list, dim=1),
        }
        return m_seq, diag


# ---------------------------------------------------------------------------
# Shared COMET-Factored Spatially Local Energy Module (for M3 and M4-EYaad)
# ---------------------------------------------------------------------------


class CometEnergyModule(nn.Module):
    """COMET-Factored Spatially Local JEPA Energy (M=2 slots, d_z=32, 16 dims/slot).

    Computes strictly 2-frame Markov additive Product-of-Experts energy:
        E(s_{t-1}, s_t; z) = min_{d in {-1,+1}} 0.5 * sum_{m=1}^M mean_i || P_m(u_{t-1}^{(i)}, z_m, d) - h_bar_t^{(m,i)} ||_2^2

    Taking min over d in {-1, +1} keeps the energy strictly 2-frame Markov
    (a 1-frame C2a glitch corrupts ONLY 2 transitions, never 3) while letting
    a single rule latent z=(stride, boundary) explain both pre- and post-bounce
    directions in BOUNCE episodes.

    All M slots and both directions are fused into single batched matmuls for
    fast Apple M5 MPS execution during inner GNC gradient descent.
    """

    def __init__(
        self,
        d_model: int = 96,
        n_slots: int = 2,
        d_z: int = 32,
        d_slot: int = 24,
        d_hidden: int = 32,
    ) -> None:
        super().__init__()
        if d_z % n_slots != 0:
            raise ValueError(f"d_z={d_z} must be divisible by n_slots={n_slots}")
        self.d_model = d_model
        self.n_slots = n_slots
        self.d_z = d_z
        self.d_z_slot = d_z // n_slots
        self.d_slot = d_slot
        self.d_hidden = d_hidden

        # Fused target projections for all M slots: [d_model -> M * d_slot]
        self.target_proj = nn.Linear(d_model, n_slots * d_slot, bias=False)
        self.ema_target_proj = copy.deepcopy(self.target_proj)
        for p in self.ema_target_proj.parameters():
            p.requires_grad_(False)

        # Fused online state encoder for all M slots: [d_model + 1 -> M * d_hidden]
        self.in_norm = nn.LayerNorm(d_model + 1)
        self.slot_in_enc = nn.Linear(d_model + 1, n_slots * d_hidden)

        # Per-slot FiLM modulation parameters: z_m [..., M, d_z_slot] -> [..., M, 2*d_hidden]
        self.film_w = nn.Parameter(
            torch.empty(n_slots, self.d_z_slot, 2 * d_hidden)
        )
        self.film_b = nn.Parameter(torch.zeros(n_slots, 2 * d_hidden))
        nn.init.normal_(self.film_w, mean=0.0, std=1.0 / math.sqrt(float(self.d_z_slot)))

        # Per-slot fused output projection: [..., M, L, d_hidden] -> [..., M, L, d_slot]
        self.out_w = nn.Parameter(torch.empty(n_slots, d_hidden, d_slot))
        self.out_b = nn.Parameter(torch.zeros(n_slots, d_slot))
        nn.init.normal_(self.out_w, mean=0.0, std=1.0 / math.sqrt(float(d_hidden)))

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.99) -> None:
        for p_ema, p_on in zip(self.ema_target_proj.parameters(), self.target_proj.parameters()):
            p_ema.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)

    def encode_targets(self, u_bar: torch.Tensor) -> torch.Tensor:
        """Project EMA target embeddings [..., L, d_model] -> [..., M, L, d_slot] (LayerNormed)."""
        lead = u_bar.shape[:-2]
        length = u_bar.shape[-2]
        proj = self.ema_target_proj(u_bar)  # [..., L, M * d_slot]
        proj = proj.reshape(*lead, length, self.n_slots, self.d_slot)
        proj = proj.movedim(-2, -3)  # [..., M, L, d_slot]
        return F.layer_norm(proj, (self.d_slot,))

    def precompute_source_features(self, u_prev: torch.Tensor) -> torch.Tensor:
        """Precompute fused slot features for both directions d in {+1, -1}.

        Args:
            u_prev: [..., L, d_model]
        Returns:
            phi_both: [..., 2, M, L, d_hidden]  (index 0: d=+1, index 1: d=-1)
        """
        lead = u_prev.shape[:-2]
        length = u_prev.shape[-2]
        ones = torch.ones_like(u_prev[..., :1])
        u_both = torch.stack(
            [torch.cat([u_prev, ones], dim=-1), torch.cat([u_prev, -ones], dim=-1)],
            dim=-3,
        )  # [..., 2, L, d_model + 1]
        h = self.slot_in_enc(self.in_norm(u_both))  # [..., 2, L, M * d_hidden]
        h = h.reshape(*lead, 2, length, self.n_slots, self.d_hidden)
        return h.movedim(-2, -3)  # [..., 2, M, L, d_hidden]

    def energy_from_precomputed_with_dir(
        self,
        phi_both: torch.Tensor,
        h_bar_slots: torch.Tensor,
        z: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly non-negative COMET energy and per-direction energies [..., 2].

        Args:
            phi_both: [..., 2, M, L, d_hidden]
            h_bar_slots: [..., M, L, d_slot]
            z: [..., d_z]
            h_bar_prev: Optional [..., M, L, d_slot] previous-frame target slots for
                pure motion-change saliency ||h_bar_t - h_bar_{t-1}||_2 (cancels static walls & BG).
        Returns:
            (e_min: [...], e_dir: [..., 2])
        """
        lead = phi_both.shape[:-4]
        z_slots = z.reshape(*lead, self.n_slots, self.d_z_slot)  # [..., M, d_z_slot]

        # Batched FiLM across slots: [..., M, 1, d_z_slot] @ [M, d_z_slot, 2*d_h]
        gb = torch.matmul(z_slots.unsqueeze(-2), self.film_w).squeeze(-2) + self.film_b
        gamma, beta = gb.chunk(2, dim=-1)  # each [..., M, d_hidden]
        gamma = gamma.unsqueeze(-3).unsqueeze(-2)  # [..., 1, M, 1, d_hidden]
        beta = beta.unsqueeze(-3).unsqueeze(-2)

        act = F.gelu(phi_both * (1.0 + gamma) + beta)  # [..., 2, M, L, d_hidden]
        # Fused output matmul over all slots & both directions:
        # [..., 2, M, L, d_hidden] @ [M, d_hidden, d_slot] -> [..., 2, M, L, d_slot]
        pred = torch.matmul(act, self.out_w) + self.out_b.unsqueeze(-2)

        diff = pred - h_bar_slots.unsqueeze(-4)  # [..., 2, M, L, d_slot]
        # Normalized per-cell squared error: [..., 2, M, L] (calibrated so e_pos ~ 0.5-1.2, e_neg ~ 2.5-3.5)
        e_cell = (diff * diff).mean(dim=-1)
        # Transition-change + spatial-deviation saliency on target h_bar_slots (detached):
        # static walls & BG cancel on moving frames, AND zero-motion negatives (s_t == s_{t-1})
        # still focus cleanly on the actor/edges via 0.15 * sal_dev (no 50x uniform dilution!).
        hb_dev = h_bar_slots.detach() - h_bar_slots.detach().mean(dim=-2, keepdim=True)
        sal_dev = torch.sqrt((hb_dev * hb_dev).mean(dim=-1) + 1e-8)  # [..., M, L]
        if h_bar_prev is not None:
            hb_chg = h_bar_slots.detach() - h_bar_prev.detach()
            sal_chg = torch.sqrt((hb_chg * hb_chg).mean(dim=-1) + 1e-8)
            hb_sal = sal_chg + 0.15 * sal_dev
        else:
            hb_sal = sal_dev
        hb_sal_norm = hb_sal / (hb_sal.amax(dim=-1, keepdim=True) + 1e-5)
        w_cell = F.softmax(8.0 * hb_sal_norm, dim=-1).unsqueeze(-3)  # [..., 1, M, L]
        # Smooth error-peak saliency catches false-positive predicted actor cells (C-inf for GNC)
        w_err = F.softmax(3.0 * e_cell.detach(), dim=-1)  # [..., 2, M, L]
        e_slot = (
            0.10 * e_cell.mean(dim=-1)
            + 0.70 * (w_cell * e_cell).sum(dim=-1)
            + 0.20 * (w_err * e_cell).sum(dim=-1)
        )  # [..., 2, M]
        e_dir = e_slot.sum(dim=-1)  # [..., 2]
        return torch.minimum(e_dir[..., 0], e_dir[..., 1]), e_dir

    def energy_from_precomputed(
        self,
        phi_both: torch.Tensor,
        h_bar_slots: torch.Tensor,
        z: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute strictly non-negative COMET energy in a single fused batched matmul."""
        e_min, _ = self.energy_from_precomputed_with_dir(
            phi_both, h_bar_slots, z, h_bar_prev=h_bar_prev
        )
        return e_min

    def energy_single_dir(
        self,
        u_prev: torch.Tensor,
        u_bar_next: torch.Tensor,
        z: torch.Tensor,
        dir_sign: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute COMET energy for a specific known direction sign (pointer reranking)."""
        bsz, length, _ = u_prev.shape
        h_bar_slots = self.encode_targets(u_bar_next)  # [B, M, L, d_slot]
        d_feat = dir_sign.view(bsz, 1, 1).expand(bsz, length, 1)
        u_in = torch.cat([u_prev, d_feat], dim=-1)
        phi = self.slot_in_enc(self.in_norm(u_in)).reshape(
            bsz, length, self.n_slots, self.d_hidden
        ).movedim(-2, -3)  # [B, M, L, d_hidden]

        z_slots = z.reshape(bsz, self.n_slots, self.d_z_slot)
        gb = torch.matmul(z_slots.unsqueeze(-2), self.film_w).squeeze(-2) + self.film_b
        gamma, beta = gb.chunk(2, dim=-1)  # [B, M, d_hidden]

        act = F.gelu(phi * (1.0 + gamma.unsqueeze(-2)) + beta.unsqueeze(-2))
        pred = torch.matmul(act, self.out_w) + self.out_b.unsqueeze(-2)
        diff = pred - h_bar_slots
        e_cell = (diff * diff).mean(dim=-1)  # [B, M, L]
        hb_dev = h_bar_slots.detach() - h_bar_slots.detach().mean(dim=-2, keepdim=True)
        sal_dev = torch.sqrt((hb_dev * hb_dev).mean(dim=-1) + 1e-8)
        if h_bar_prev is not None:
            hb_chg = h_bar_slots.detach() - h_bar_prev.detach()
            sal_chg = torch.sqrt((hb_chg * hb_chg).mean(dim=-1) + 1e-8)
            hb_sal = sal_chg + 0.15 * sal_dev
        else:
            hb_sal = sal_dev
        hb_sal_norm = hb_sal / (hb_sal.amax(dim=-1, keepdim=True) + 1e-5)
        w_cell = F.softmax(8.0 * hb_sal_norm, dim=-1)
        w_err = F.softmax(3.0 * e_cell.detach(), dim=-1)
        return (
            0.10 * e_cell.mean(dim=-1)
            + 0.70 * (w_cell * e_cell).sum(dim=-1)
            + 0.20 * (w_err * e_cell).sum(dim=-1)
        ).sum(dim=-1)

    def infer_z_single_step(
        self,
        phi_both: torch.Tensor,
        h_bar_slots: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
        n_steps: int = 3,
        lr: float = 0.35,
        z_reg: float = 1e-2,
        z_init: Optional[torch.Tensor] = None,
        create_graph_last: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized fast GD over z for single transitions: min_z E(s_{t-1}, s_t; z)."""
        n_items = phi_both.shape[0]
        device = phi_both.device
        dtype = phi_both.dtype

        with torch.enable_grad():
            if z_init is None:
                z = torch.zeros((n_items, self.d_z), device=device, dtype=dtype, requires_grad=True)
            else:
                z = z_init.detach().clone().requires_grad_(True)

            phi_det = phi_both.detach()
            hb_det = h_bar_slots.detach()
            hbp_det = h_bar_prev.detach() if h_bar_prev is not None else None

            for step in range(n_steps):
                is_last = step == (n_steps - 1)
                use_graph = create_graph_last and is_last
                pb = phi_both if use_graph else phi_det
                hb = h_bar_slots if use_graph else hb_det

                e_val = self.energy_from_precomputed(pb, hb, z, h_bar_prev=hbp_det)
                obj = e_val + 0.5 * z_reg * (z * z).sum(dim=-1)
                grad_z = torch.autograd.grad(
                    obj.sum(), z, create_graph=use_graph, retain_graph=use_graph
                )[0]
                g_norm = torch.sqrt((grad_z * grad_z).sum(dim=-1, keepdim=True) + 1e-8)
                grad_z = grad_z / (1.0 + g_norm / 5.0)
                if use_graph:
                    z = z - lr * grad_z
                else:
                    z = (z - lr * grad_z).detach().requires_grad_(True)

            if not create_graph_last:
                z = z.detach()

        e_final = self.energy_from_precomputed(phi_both, h_bar_slots, z, h_bar_prev=h_bar_prev)
        return z, e_final

    def infer_z_gnc_windowed(
        self,
        phi_both: torch.Tensor,
        h_bar_slots: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
        window_size: int = 6,
        n_inf_steps: int = 6,
        lr: float = 0.35,
        z_reg: float = 1e-2,
        c_min: float = 0.05,
        create_graph_last: bool = False,
        t_chunk: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal sliding-window Residual-Norm Barron GNC inference over z."""
        bsz, t_tr, _, m_slots, length, d_h = phi_both.shape
        device = phi_both.device
        dtype = phi_both.dtype
        w_cap = min(window_size, t_tr)
        charb_steps = n_inf_steps // 2

        t_idx = torch.arange(t_tr, device=device).unsqueeze(1)
        offsets = torch.arange(w_cap - 1, -1, -1, device=device).unsqueeze(0)
        raw_idx = t_idx - offsets
        valid_mask_all = raw_idx >= 0
        safe_idx_all = raw_idx.clamp(min=0)

        z_chunks: List[torch.Tensor] = []

        for t0 in range(0, t_tr, t_chunk):
            t1 = min(t_tr, t0 + t_chunk)
            tc = t1 - t0
            idx_c = safe_idx_all[t0:t1]  # [tc, W]
            mask_c = valid_mask_all[t0:t1].unsqueeze(0).expand(bsz, tc, w_cap)
            mask_flat = mask_c.reshape(bsz * tc, w_cap)
            n_val_f = mask_flat.float().sum(dim=-1).clamp(min=1.0)

            pb_w = phi_both[:, idx_c].reshape(bsz * tc, w_cap, 2, m_slots, length, d_h)
            hb_w = h_bar_slots[:, idx_c].reshape(bsz * tc, w_cap, m_slots, length, self.d_slot)
            hbp_w = (
                h_bar_prev[:, idx_c].reshape(bsz * tc, w_cap, m_slots, length, self.d_slot).detach()
                if h_bar_prev is not None
                else None
            )

            pb_w_det = pb_w.detach()
            hb_w_det = hb_w.detach()

            with torch.enable_grad():
                z = torch.zeros(
                    (bsz * tc, self.d_z), device=device, dtype=dtype, requires_grad=True
                )
                for step in range(n_inf_steps):
                    is_last = step == (n_inf_steps - 1)
                    use_graph = create_graph_last and is_last
                    pb = pb_w if use_graph else pb_w_det
                    hb = hb_w if use_graph else hb_w_det

                    z_exp = z.unsqueeze(1).expand(bsz * tc, w_cap, self.d_z)
                    e_win = self.energy_from_precomputed(pb, hb, z_exp, h_bar_prev=hbp_w)  # [B*tc, W]

                    r_win = torch.sqrt(2.0 * e_win.detach().clamp(min=0.0) + 1e-6)
                    med_r = _masked_median(r_win, mask_flat)
                    c_scale = torch.clamp(1.4826 * med_r, min=c_min).detach()
                    c2 = c_scale * c_scale

                    if step < charb_steps:
                        rho = c2 * (torch.sqrt(2.0 * e_win.clamp(min=0.0) / c2 + 1.0) - 1.0)
                    else:
                        rho = c2 * torch.log1p(e_win.clamp(min=0.0) / c2)

                    rho_masked = torch.where(mask_flat, rho, torch.zeros_like(rho))
                    obj = rho_masked.sum(dim=-1) / n_val_f + 0.5 * z_reg * (z * z).sum(dim=-1)

                    grad_z = torch.autograd.grad(
                        obj.sum(), z, create_graph=use_graph, retain_graph=use_graph
                    )[0]
                    g_norm = torch.sqrt((grad_z * grad_z).sum(dim=-1, keepdim=True) + 1e-8)
                    grad_z = grad_z / (1.0 + g_norm / 5.0)
                    if use_graph:
                        z = z - lr * grad_z
                    else:
                        z = (z - lr * grad_z).detach().requires_grad_(True)

                if not create_graph_last:
                    z = z.detach()

            z_chunks.append(z.reshape(bsz, tc, self.d_z))

        z_star = torch.cat(z_chunks, dim=1)
        e_pos = self.energy_from_precomputed(phi_both, h_bar_slots, z_star, h_bar_prev=h_bar_prev)
        return z_star, e_pos

    def compute_contrastive_aux_loss(
        self,
        frames: torch.Tensor,
        target_frontend: AdjacentRelationalFrontend,
        u_single: torch.Tensor,
        phi_both: torch.Tensor,
        h_bar_slots: torch.Tensor,
        z_star: torch.Tensor,
        e_pos: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
        temp: float = 0.25,
        n_sub_t: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute VICReg + 3-tier self-supervised IRED InfoNCE contrastive energy loss."""
        bsz, t_len, length = frames.shape
        device = frames.device
        tgt_frames = frames[:, 1:]  # [B, T-1, L]
        t_tr = t_len - 1

        if t_tr > n_sub_t:
            if self.training:
                sub_idx = torch.randperm(t_tr, device=device)[:n_sub_t]
            else:
                sub_idx = torch.linspace(0, t_tr - 1, steps=n_sub_t, device=device).long()
        else:
            sub_idx = torch.arange(t_tr, device=device)
        ts = sub_idx.numel()

        tgt_sub = tgt_frames[:, sub_idx]
        pb_sub = phi_both[:, sub_idx]
        hb_sub = h_bar_slots[:, sub_idx]
        hbp_sub = h_bar_prev[:, sub_idx] if h_bar_prev is not None else None
        z_sub = z_star[:, sub_idx]
        e_pos_sub = e_pos[:, sub_idx]

        neg_energies: List[torch.Tensor] = []

        with torch.no_grad():
            min_s = min(15, max(3, length // 4))
            max_s = max(min_s + 1, length - min_s)
            tele_shift = int(torch.randint(min_s, max_s, (1,)).item())
            all_shifts = (-2, -1, 1, 2, tele_shift)
            neg_frames_stack = torch.stack(
                [torch.roll(tgt_sub, shifts=s, dims=-1) for s in all_shifts],
                dim=0,
            )  # [5, B, ts, L]
            neg_u = _compute_single_frame_state(
                target_frontend, neg_frames_stack.reshape(5 * bsz, ts, length)
            )
            neg_hb = self.encode_targets(neg_u).reshape(
                5, bsz, ts, self.n_slots, length, self.d_slot
            )

        pb_rep = pb_sub.unsqueeze(0).expand(5, bsz, ts, 2, self.n_slots, length, self.d_hidden)
        z_rep = z_sub.unsqueeze(0).expand(5, bsz, ts, self.d_z)
        hbp_rep = (
            hbp_sub.unsqueeze(0).expand(5, bsz, ts, self.n_slots, length, self.d_slot)
            if hbp_sub is not None
            else None
        )
        e_spatial_neg = self.energy_from_precomputed(pb_rep, neg_hb, z_rep, h_bar_prev=hbp_rep)
        for k_idx in range(5):
            neg_energies.append(e_spatial_neg[k_idx])

        if bsz >= 2:
            z_wrong_1 = torch.roll(z_sub, shifts=1, dims=0)
            neg_energies.append(
                self.energy_from_precomputed(pb_sub, hb_sub, z_wrong_1, h_bar_prev=hbp_sub)
            )
            if bsz >= 3:
                z_wrong_2 = torch.roll(z_sub, shifts=2, dims=0)
                neg_energies.append(
                    self.energy_from_precomputed(pb_sub, hb_sub, z_wrong_2, h_bar_prev=hbp_sub)
                )

        e_neg_stack = torch.stack(neg_energies, dim=-1)  # [B, ts, K_neg]

        r_pos = torch.sqrt(2.0 * e_pos_sub.detach().clamp(min=0.0) + 1e-6)
        med_r = torch.median(r_pos.reshape(-1)).clamp(min=0.05)
        c2 = (1.4826 * med_r).clamp(min=0.05) ** 2
        w_robust = (c2 / (c2 + e_pos_sub.detach().clamp(min=0.0))).clamp(min=0.05, max=1.0)

        logits_nce = -torch.cat([e_pos_sub.unsqueeze(-1), e_neg_stack], dim=-1) / temp
        nll_nce = -F.log_softmax(logits_nce, dim=-1)[..., 0]
        nce_loss = (nll_nce * w_robust).sum() / w_robust.sum().clamp(min=1.0)

        pos_anchor = (e_pos_sub * w_robust).sum() / w_robust.sum().clamp(min=1.0)

        u_sub = u_single[:, :, ::4]
        vr_u = vicreg_loss(u_sub, gamma=1.0, cov_weight=0.1)
        vr_z = vicreg_loss(z_star, gamma=0.5, cov_weight=0.2)

        aux = nce_loss + 0.1 * pos_anchor + 0.1 * vr_u + 0.15 * vr_z
        return aux, e_pos_sub.detach().mean(), e_neg_stack.detach().mean()


# ---------------------------------------------------------------------------
# Model 3: M3CometJEPAEBM (and M3-Amort with n_inf_steps=0)
# ---------------------------------------------------------------------------


class M3CometJEPAEBM(_BaseDynamicDynStringModel):
    """M3: COMET-Factored Latent-Rule JEPA-EBM (with M3-Amort when n_inf_steps=0).

    Features:
    - Shared AdjacentRelationalFrontend + EMA target encoder (momentum=0.99, stop-grad).
    - COMET-factored 2-slot spatially local energy (d_z=32, 16 dims/slot).
    - Anti-collapse VICReg (on h_t & z*) + 3-tier self-supervised IRED InfoNCE.
    - Residual-norm Barron GNC causal sliding-window inference (W=6, N_inf=6:
      steps 1-3 Charbonnier -> steps 4-6 Cauchy, truncated backprop last 1 step).
    - Optional top-B (B=4) differentiable pointer-space candidate energy reranking.
    - Exposes `z_override` in forward() and `decode_from_z()` for causal z*-swap tests.
    """

    def __init__(
        self,
        frontend_mode: str = "hard",
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_z: int = 32,
        n_slots: int = 2,
        d_slot: int = 24,
        d_energy_hidden: int = 32,
        window_size: int = 6,
        n_inf_steps: int = 6,
        z_lr: float = 0.5,
        z_reg: float = 5e-3,
        ema_momentum: float = 0.99,
        rerank_beam: int = 4,
        use_rerank: bool = True,
        aux_weight: float = 0.15,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(frontend_mode=frontend_mode, d_model=d_model, vocab_size=vocab_size)
        self.d_z = d_z
        self.n_slots = n_slots
        self.window_size = int(window_size)
        self.n_inf_steps = int(n_inf_steps)
        self.z_lr = float(z_lr)
        self.z_reg = float(z_reg)
        self.ema_momentum = float(ema_momentum)
        self.rerank_beam = int(rerank_beam)
        self.use_rerank = bool(use_rerank)
        self.aux_weight = float(aux_weight)

        # EMA target frontend (stop-gradient, momentum 0.99)
        self.target_frontend = copy.deepcopy(self.frontend)
        for p in self.target_frontend.parameters():
            p.requires_grad_(False)

        self.energy = CometEnergyModule(
            d_model=d_model,
            n_slots=n_slots,
            d_z=d_z,
            d_slot=d_slot,
            d_hidden=d_energy_hidden,
        )

        # Feedforward amortized z encoder (used ONLY when n_inf_steps == 0 for M3-Amort)
        self.amort_pool = TransitionAttentionPool(d_model=d_model, d_out=d_model, n_pool_heads=4)
        self.amort_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_z),
        )

        self.decoder = SpatialConditionedDecoder(
            d_model=d_model,
            d_cond=d_z + 2,  # z* + learned EBM direction posterior softmax(-e_dir)
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_model * 2,
        )

    @torch.no_grad()
    def update_ema(self, momentum: Optional[float] = None) -> None:
        m = self.ema_momentum if momentum is None else float(momentum)
        for p_ema, p_on in zip(self.target_frontend.parameters(), self.frontend.parameters()):
            p_ema.data.mul_(m).add_(p_on.data, alpha=1.0 - m)
        self.energy.update_ema(momentum=m)

    def _infer_amortized_z(self, frames: torch.Tensor, u_single: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Causal sliding-window feedforward amortized z encoder (M3-Amort)."""
        h_trans = self.frontend(frames)  # [B, T, L, d]
        if u_single is None:
            u_single = _compute_single_frame_state(self.frontend, frames)
        x_trans = self.amort_pool(h_trans, h_ref=u_single)[:, 1:]  # [B, T-1, d]
        bsz, t_tr, d = x_trans.shape
        w = min(self.window_size, t_tr)
        # Causal sliding-window average of transition summaries
        pooled_win: List[torch.Tensor] = []
        for t in range(t_tr):
            w0 = max(0, t - w + 1)
            pooled_win.append(x_trans[:, w0 : t + 1].mean(dim=1))
        x_win = torch.stack(pooled_win, dim=1)  # [B, T-1, d]
        return self.amort_head(x_win)  # [B, T-1, d_z]

    def _rerank_last_step(
        self,
        copy_logits: torch.Tensor,
        u_last: torch.Tensor,
        u_bar_last: torch.Tensor,
        z_last: torch.Tensor,
        dir_last: torch.Tensor,
        margin: float = 0.05,
    ) -> torch.Tensor:
        """Top-B differentiable pointer-space candidate energy reranking via E_theta(u_t, Q @ u_bar_t; z*)."""
        if (not self.use_rerank) or self.rerank_beam <= 1 or self.n_inf_steps == 0:
            return copy_logits

        bsz, length, _ = copy_logits.shape
        # Construct B candidate soft copy matrices Q_b by local column shifts around base logits
        shifts = (0, -1, 1, 2)[: self.rerank_beam]
        cand_logits = [
            copy_logits if s == 0 else torch.roll(copy_logits, shifts=s, dims=-1)
            for s in shifts
        ]
        energies: List[torch.Tensor] = []
        with torch.no_grad():
            h_bar_prev_last = self.energy.encode_targets(u_bar_last)
            for clog in cand_logits:
                q_mat = F.softmax(clog.float(), dim=-1)  # [B, L, L]
                u_hat_next = torch.bmm(q_mat, u_bar_last)  # [B, L, d]
                e_cand = self.energy.energy_single_dir(
                    u_prev=u_last,
                    u_bar_next=u_hat_next,
                    z=z_last,
                    dir_sign=dir_last[:, :1],
                    h_bar_prev=h_bar_prev_last,
                )
                energies.append(e_cand)  # [B]

            e_stack = torch.stack(energies, dim=1)  # [B, B_beam]
            best_e, best_idx = e_stack.min(dim=1)  # [B]
            # Only switch from base candidate 0 if energy strictly improves by margin
            use_best = (e_stack[:, 0] - best_e) > margin
            chosen_idx = torch.where(use_best, best_idx, torch.zeros_like(best_idx))

            stacked_logits = torch.stack(cand_logits, dim=1)  # [B, B_beam, L, L]
            gather_idx = chosen_idx.view(bsz, 1, 1, 1).expand(bsz, 1, length, length)
            return torch.gather(stacked_logits, dim=1, index=gather_idx).squeeze(1)

    def decode_from_z(
        self,
        frames: torch.Tensor,
        z_override: torch.Tensor,
    ) -> torch.Tensor:
        """Decode copy_logits [B, T-1, L, L] directly from an externally supplied z* (causal z*-swap)."""
        out = self.forward(frames, return_aux=False, z_override=z_override)
        return out["logits"]

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
        z_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        del context_len
        bsz, t_len, _ = frames.shape

        if self.training:
            self.update_ema()

        u_single = _compute_single_frame_state(self.frontend, frames)  # [B, T, L, d]
        with torch.no_grad():
            u_bar = _compute_single_frame_state(self.target_frontend, frames)  # [B, T, L, d]

        # Precompute strictly 2-frame Markov COMET features for transitions 0..T-2 (s_{t-1} -> s_t)
        phi_both = self.energy.precompute_source_features(u_single[:, :-1])
        h_bar_all = self.energy.encode_targets(u_bar)
        h_bar_prev = h_bar_all[:, :-1]
        h_bar_slots = h_bar_all[:, 1:]

        if z_override is not None:
            if z_override.ndim == 2:
                z_star = z_override.unsqueeze(1).expand(bsz, t_len - 1, self.d_z)
            else:
                z_star = z_override[:, : t_len - 1]
            e_pos, e_dir = self.energy.energy_from_precomputed_with_dir(
                phi_both, h_bar_slots, z_star, h_bar_prev=h_bar_prev
            )
        elif self.n_inf_steps == 0:
            # M3-Amort ablation: feedforward amortized z encoder (0 GD steps)
            z_star = self._infer_amortized_z(frames, u_single=u_single)
            e_pos, e_dir = self.energy.energy_from_precomputed_with_dir(
                phi_both, h_bar_slots, z_star, h_bar_prev=h_bar_prev
            )
        else:
            # Residual-norm Barron GNC causal sliding-window inference
            create_graph_last = self.training and torch.is_grad_enabled()
            z_star, _ = self.energy.infer_z_gnc_windowed(
                phi_both=phi_both,
                h_bar_slots=h_bar_slots,
                h_bar_prev=h_bar_prev,
                window_size=self.window_size,
                n_inf_steps=self.n_inf_steps,
                lr=self.z_lr,
                z_reg=self.z_reg,
                create_graph_last=create_graph_last,
            )
            e_pos, e_dir = self.energy.energy_from_precomputed_with_dir(
                phi_both, h_bar_slots, z_star, h_bar_prev=h_bar_prev
            )

        # Learned EBM direction posterior p(d | s_{t-1}, s_t, z*) = softmax(-3 * e_dir) (zero oracle!)
        dir_post = F.softmax(-3.0 * e_dir, dim=-1)  # [B, T-1, 2]
        dir_zero = torch.full((bsz, 1, 2), 0.5, device=frames.device, dtype=z_star.dtype)
        dir_for_decode = torch.cat([dir_zero, dir_post], dim=1)  # [B, T, 2]

        # Pad z_0 = 0 for frame t=0; for t >= 1 use causal z_star[:, t-1] inferred from 1..t
        z_zero = torch.zeros((bsz, 1, self.d_z), device=frames.device, dtype=z_star.dtype)
        z_for_decode = torch.cat([z_zero, z_star], dim=1)  # [B, T, d_z]

        cond_decode = torch.cat([z_for_decode, dir_for_decode], dim=-1)  # [B, T, d_z + 2]
        all_logits, h_dec = self.decoder(u_single, cond_decode)
        logits = all_logits[:, :-1]  # [B, T-1, L, L]

        # Compute aux loss during training or whenever diagnostics are requested
        if self.training or return_aux:
            aux_raw, e_pos_mean, e_neg_mean = self.energy.compute_contrastive_aux_loss(
                frames=frames,
                target_frontend=self.target_frontend,
                u_single=u_single,
                phi_both=phi_both,
                h_bar_slots=h_bar_slots,
                z_star=z_star,
                e_pos=e_pos,
                h_bar_prev=h_bar_prev,
            )
            aux_loss = self.aux_weight * aux_raw
        else:
            aux_loss = logits.new_zeros(())
            e_pos_mean = e_pos.detach().mean()
            e_neg_mean = logits.new_zeros(())

        diagnostics: Dict[str, Any] = {}
        if return_aux:
            diagnostics["z_star"] = z_star.detach()  # [B, T-1, d_z]
            diagnostics["h_state"] = h_dec.detach()  # [B, T, L, d_model]
            diagnostics["e_pos"] = e_pos_mean.detach()
            diagnostics["e_neg"] = e_neg_mean.detach()
            diagnostics["e_per_step"] = e_pos.detach()

        return {
            "logits": logits,
            "aux_loss": aux_loss,
            "diagnostics": diagnostics,
        }

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = frames.shape
        u_single = _compute_single_frame_state(self.frontend, frames)
        u_bar = _compute_single_frame_state(self.target_frontend, frames)

        w_start = max(0, (t_len - 1) - self.window_size)
        u_prev_w = u_single[:, w_start : t_len - 1]  # [B, W_eff, L, d]
        hb_w_all = self.energy.encode_targets(u_bar[:, w_start:t_len])
        hbp = hb_w_all[:, :-1]
        hb = hb_w_all[:, 1:]
        phi_b = self.energy.precompute_source_features(u_prev_w)

        if self.n_inf_steps == 0:
            z_last = self._infer_amortized_z(frames, u_single=u_single)[:, -1]  # [B, d_z]
        else:
            z_win, _ = self.energy.infer_z_gnc_windowed(
                phi_both=phi_b,
                h_bar_slots=hb,
                h_bar_prev=hbp,
                window_size=self.window_size,
                n_inf_steps=self.n_inf_steps,
                lr=self.z_lr,
                z_reg=self.z_reg,
                create_graph_last=False,
            )
            z_last = z_win[:, -1]  # [B, d_z]

        # Learned EBM direction posterior from last transition (s_{T-2} -> s_{T-1})
        _, e_dir_last = self.energy.energy_from_precomputed_with_dir(
            phi_b[:, -1], hb[:, -1], z_last, h_bar_prev=hbp[:, -1]
        )
        dir_post_last = F.softmax(-3.0 * e_dir_last, dim=-1)  # [B, 2]
        cond_last = torch.cat([z_last, dir_post_last], dim=-1).unsqueeze(1)  # [B, 1, d_z + 2]

        logits_last, _ = self.decoder(u_single[:, -1:], cond_last)
        logits_last = logits_last[:, 0]  # [B, L, L]

        # Expected direction sign in [-1, 1] from learned energy posterior for pointer reranking
        dir_sign_last = dir_post_last[:, 0:1] - dir_post_last[:, 1:2]
        logits_last = self._rerank_last_step(
            copy_logits=logits_last,
            u_last=u_single[:, -1],
            u_bar_last=u_bar[:, -1],
            z_last=z_last,
            dir_last=dir_sign_last,
        )
        return logits_last


# ---------------------------------------------------------------------------
# Model 4: M4EYaadHybrid (Dual-Criterion Energy-Gated Fast Weights)
# ---------------------------------------------------------------------------


class M4EYaadHybrid(_BaseDynamicDynStringModel):
    """M4-EYaad: Dual-Criterion Energy-Gated Dynamic Fast Weights (#19).

    Combines corrected Gated DeltaNet / Huber-Yaad fast weights with M3's COMET
    energy scorer to break the C2a/C2b-vs-B4 Pareto frontier:
      - E_cur(t) = E_theta(s_{t-1}, s_t; z_{t-1})  (surprise under current rule)
      - E_law(t) = min_z E_theta(s_{t-1}, s_t; z)  (1-step lawfulness check)
      - cos(g_{t-1}, g_t)                          (directional gradient alignment)

    Default step uses Cauchy IRLS weight w_t = c^2 / (c^2 + E_cur(t)) to block
    C2a/C2b glitches. Fast-flush trigger (alpha_t -> 0.05, full write plasticity)
    fires iff:
      (a) 1-step lawful shift: E_cur(t) > tau_cur AND E_law(t) < tau_law
          (catches sparse B4-boundary shifts in 1 step while ignoring teleports), OR
      (b) 2-step aligned persistence: E_cur(t-1), E_cur(t) > tau_cur AND cos(g_{t-1}, g_t) > 0
          (catches B4-stride & unseen strides in 2 steps while rejecting C2a opposing glitches).

    Public eval-time Pareto sweep attributes:
        `tau_cur`, `tau_law`, `c_scale`, `delta`
    """

    def __init__(
        self,
        frontend_mode: str = "hard",
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_k: int = 32,
        d_v: int = 64,
        n_read_queries: int = 2,
        d_z: int = 32,
        n_slots: int = 2,
        d_slot: int = 24,
        d_energy_hidden: int = 32,
        n_law_steps: int = 3,
        z_lr: float = 0.5,
        z_reg: float = 5e-3,
        ema_momentum: float = 0.99,
        tau_cur: float = 1.6,
        tau_law: float = 1.0,
        c_scale: float = 1.0,
        delta: float = 0.5,
        aux_weight: float = 0.15,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(frontend_mode=frontend_mode, d_model=d_model, vocab_size=vocab_size)
        self.d_k = d_k
        self.d_v = d_v
        self.n_read_queries = n_read_queries
        self.d_z = d_z
        self.n_slots = n_slots
        self.n_law_steps = int(n_law_steps)
        self.z_lr = float(z_lr)
        self.z_reg = float(z_reg)
        self.ema_momentum = float(ema_momentum)
        self.aux_weight = float(aux_weight)

        # Tunable Pareto-frontier attributes for eval_suites.py sweeps
        self.tau_cur: float = float(tau_cur)
        self.tau_law: float = float(tau_law)
        self.c_scale: float = float(c_scale)
        self.delta: float = float(delta)

        # EMA target frontend
        self.target_frontend = copy.deepcopy(self.frontend)
        for p in self.target_frontend.parameters():
            p.requires_grad_(False)

        # Shared COMET energy scorer
        self.energy = CometEnergyModule(
            d_model=d_model,
            n_slots=n_slots,
            d_z=d_z,
            d_slot=d_slot,
            d_hidden=d_energy_hidden,
        )

        # Fast-weight memory projections (exact shared slot-prototype parity with M2a/M2b)
        self.trans_pool = TransitionAttentionPool(d_model=d_model, d_out=d_model, n_pool_heads=4)
        self.state_pool = TransitionAttentionPool(d_model=d_model, d_out=d_model, n_pool_heads=2)

        slot_init = torch.empty(n_read_queries, d_k)
        nn.init.orthogonal_(slot_init)
        self.slot_keys = nn.Parameter(F.normalize(slot_init, p=2, dim=-1))

        self.k_router = nn.Linear(d_model, n_read_queries)
        nn.init.zeros_(self.k_router.weight)
        bias_init = torch.zeros(n_read_queries)
        bias_init[0] = 1.0
        self.k_router.bias.data.copy_(bias_init)
        self.k_res = nn.Linear(d_model, d_k)
        nn.init.normal_(self.k_res.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.k_res.bias)

        self.v_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_v),
        )
        self.q_res = nn.Linear(d_model, n_read_queries * d_k)
        nn.init.normal_(self.q_res.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.q_res.bias)

        self.alpha_gate = nn.Linear(d_model, 1)
        self.beta_gate = nn.Linear(d_model, 1)
        nn.init.zeros_(self.alpha_gate.weight)
        nn.init.constant_(self.alpha_gate.bias, 2.5)
        nn.init.zeros_(self.beta_gate.weight)
        nn.init.constant_(self.beta_gate.bias, 0.0)

        self.mem_out_dim = n_read_queries * d_v
        self.mem_norm = nn.LayerNorm(self.mem_out_dim)
        self.z_norm = nn.LayerNorm(d_z)
        self.decoder = SpatialConditionedDecoder(
            d_model=d_model,
            d_cond=self.mem_out_dim + d_z,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_model * 2,
        )

    def set_pareto_params(
        self,
        tau_cur: Optional[float] = None,
        tau_law: Optional[float] = None,
        c_scale: Optional[float] = None,
        delta: Optional[float] = None,
    ) -> None:
        if tau_cur is not None:
            self.tau_cur = float(tau_cur)
        if tau_law is not None:
            self.tau_law = float(tau_law)
        if c_scale is not None:
            self.c_scale = float(c_scale)
        if delta is not None:
            self.delta = float(delta)

    @torch.no_grad()
    def update_ema(self, momentum: Optional[float] = None) -> None:
        m = self.ema_momentum if momentum is None else float(momentum)
        for p_ema, p_on in zip(self.target_frontend.parameters(), self.frontend.parameters()):
            p_ema.data.mul_(m).add_(p_on.data, alpha=1.0 - m)
        self.energy.update_ema(momentum=m)

    def _run_hybrid_scan(
        self,
        frames: torch.Tensor,
        z_override: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, Any],
    ]:
        """Run vectorized E_law + online dual-criterion E-Yaad fast-weight scan."""
        bsz, t_len, length = frames.shape
        t_tr = t_len - 1
        device = frames.device
        dtype = next(self.parameters()).dtype

        h_trans = self.frontend(frames)  # [B, T, L, d]
        u_single = _compute_single_frame_state(self.frontend, frames)  # [B, T, L, d]
        with torch.no_grad():
            u_bar = _compute_single_frame_state(self.target_frontend, frames)

        # Precompute COMET features for all T-1 transitions
        phi_both = self.energy.precompute_source_features(u_single[:, :-1])
        h_bar_all = self.energy.encode_targets(u_bar)
        h_bar_prev = h_bar_all[:, :-1]
        h_bar_slots = h_bar_all[:, 1:]

        # Step A: Vectorized 1-step lawfulness check across ALL (B, T-1) transitions in parallel!
        # E_law(t) = min_{z, d} E_theta(s_{t-1}, s_t; z, d)
        create_graph_last = self.training and torch.is_grad_enabled()
        n_all = bsz * t_tr
        z_cand_flat, _ = self.energy.infer_z_single_step(
            phi_both=phi_both.reshape(n_all, 2, self.n_slots, length, self.energy.d_hidden),
            h_bar_slots=h_bar_slots.reshape(n_all, self.n_slots, length, self.energy.d_slot),
            h_bar_prev=h_bar_prev.reshape(n_all, self.n_slots, length, self.energy.d_slot),
            n_steps=self.n_law_steps,
            lr=self.z_lr,
            z_reg=self.z_reg,
            create_graph_last=create_graph_last,
        )
        z_cand = z_cand_flat.reshape(bsz, t_tr, self.d_z)
        e_law, e_law_dir = self.energy.energy_from_precomputed_with_dir(
            phi_both, h_bar_slots, z_cand, h_bar_prev=h_bar_prev
        )  # e_law: [B, T-1], e_law_dir: [B, T-1, 2]
        d_cand_all = e_law_dir.detach().argmin(dim=-1)  # [B, T-1] in {0, 1}

        # Step B: Extract fast-weight keys/values/queries/gates (shared slot-key space)
        x_trans = self.trans_pool(h_trans, h_ref=u_single)
        x_state = self.state_pool(u_single)

        p_keys = F.normalize(self.slot_keys, p=2, dim=-1)  # [n_q, d_k]
        route_k = F.softmax(self.k_router(x_trans), dim=-1)  # [B, T, n_q]
        k_base = torch.matmul(route_k, p_keys)
        k_all = F.normalize(k_base + 0.1 * self.k_res(x_trans), p=2, dim=-1)
        v_all = self.v_proj(x_trans) / math.sqrt(float(self.d_v))
        q_delta = self.q_res(x_state).view(bsz, t_len, self.n_read_queries, self.d_k)
        q_all = F.normalize(
            p_keys.view(1, 1, self.n_read_queries, self.d_k) + 0.1 * q_delta, p=2, dim=-1
        )
        alpha_all = torch.sigmoid(self.alpha_gate(x_trans))  # [B, T, 1]
        beta_all = torch.sigmoid(self.beta_gate(x_trans))  # [B, T, 1]

        # Step C: Online dual-criterion energy-gated fast-weight scan
        s_mat = torch.zeros((bsz, self.d_k, self.d_v), device=device, dtype=dtype)
        z_cur = torch.zeros((bsz, self.d_z), device=device, dtype=dtype)
        d_prev = torch.zeros(bsz, device=device, dtype=torch.long)
        prev_v = torch.zeros((bsz, self.d_v), device=device, dtype=dtype)
        prev_high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
        has_prev_step = torch.zeros(bsz, device=device, dtype=torch.bool)

        c2 = max(0.05, float(self.c_scale)) ** 2
        tau_cur = float(self.tau_cur)
        tau_law = float(self.tau_law)
        delta = float(self.delta)

        mem_reads: List[torch.Tensor] = []
        z_hist: List[torch.Tensor] = [z_cur]
        e_cur_list: List[torch.Tensor] = []
        flush_list: List[torch.Tensor] = []
        w_list: List[torch.Tensor] = []

        # Frame t=0: read empty memory S_0=0
        mem_reads.append(torch.bmm(q_all[:, 0], s_mat).reshape(bsz, self.mem_out_dim))

        for t in range(1, t_len):
            tr = t - 1
            k_t = k_all[:, t]  # [B, d_k]
            v_t = v_all[:, t]  # [B, d_v]
            a_t = alpha_all[:, t]  # [B, 1]
            b_t = beta_all[:, t]  # [B, 1]
            z_c = z_cand[:, tr]  # [B, d_z]
            el_t = e_law[:, tr].detach()  # [B]
            d_c = d_cand_all[:, tr]  # [B]

            if t == 1:
                # First transition initializes active rule (z_1, d_1) and writes if lawful
                e_cur_t = el_t
                w_cauchy = (c2 / (c2 + e_cur_t.clamp(min=0.0))).clamp(min=0.05, max=1.0)
                w_write = w_cauchy.clamp(min=0.25) if self.training else w_cauchy
                flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)
                alpha_eff = a_t
                beta_eff = b_t * w_write.unsqueeze(-1)
                z_cur = z_c
                d_prev = d_c
                high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
            else:
                # Evaluate surprise under current rule z_{t-1} AND active direction d_{t-1}
                # (so a B4_boundary direction-flip bounce yields High E_cur + Low E_law!)
                with torch.no_grad():
                    _, e_cur_dir = self.energy.energy_from_precomputed_with_dir(
                        phi_both[:, tr], h_bar_slots[:, tr], z_cur, h_bar_prev=h_bar_prev[:, tr]
                    )  # [B, 2]
                    e_cur_t = torch.gather(e_cur_dir, 1, d_prev.unsqueeze(1)).squeeze(1)

                # Cauchy IRLS default weight (blocks C2a/C2b outlier glitches)
                w_cauchy = (c2 / (c2 + e_cur_t.clamp(min=0.0))).clamp(min=0.0, max=1.0)
                w_write = w_cauchy.clamp(min=0.25) if self.training else w_cauchy

                # Transition self-consistency cos(v_{t-1}, v_t) avoids the unit-sphere +0.5
                # cosine bias on g_t = v_t - v_pred: ~+0.95 on B4-stride, <=0 on C2a opposing jumps
                cos_v = F.cosine_similarity(prev_v, v_t.detach(), dim=-1, eps=1e-6)

                high_cur = e_cur_t > tau_cur
                # Criterion (a): 1-step lawful shift (catches B4-boundary & lawful B4-stride in 1 step!)
                trig_1step = high_cur & (el_t < tau_law)
                # Criterion (b): 2-step aligned persistence (catches B4-stride & OOD strides in 2 steps,
                # while rejecting C2a opposing jumps and C2b 1-step jumps!)
                trig_2step = prev_high_cur & high_cur & has_prev_step & (cos_v > 0.5)
                flush_t = trig_1step | trig_2step

                flush_f = flush_t.to(dtype).unsqueeze(-1)  # [B, 1]
                # On flush: spike forget gate alpha_t -> 0.05 and restore full write plasticity!
                alpha_eff = torch.where(
                    flush_t.unsqueeze(-1), torch.full_like(a_t, 0.05), a_t
                )
                beta_flush = torch.clamp(b_t, min=0.85)
                beta_default = b_t * w_write.unsqueeze(-1)
                beta_eff = torch.where(flush_t.unsqueeze(-1), beta_flush, beta_default)

                # Update active rule latent z_cur and active direction d_prev:
                # - On flush: jump immediately to (z_cand, d_cand)
                # - Default: Cauchy-weighted EMA on z_cur; update d_prev only on clean inliers
                eta_z = 0.25 * w_write.unsqueeze(-1)
                z_ema = (1.0 - eta_z) * z_cur + eta_z * z_c
                z_cur = flush_f * z_c + (1.0 - flush_f) * z_ema
                update_dir = flush_t | (~high_cur)
                d_prev = torch.where(update_dir, d_c, d_prev)

            # Fast-weight update (corrected Gated DeltaNet with Huber-clipped default, unclipped on flush)
            s_pred = alpha_eff.unsqueeze(-1) * s_mat
            v_pred = torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
            r_t = v_t - v_pred
            r_clipped = huber_grad(r_t, delta=delta)
            r_eff = torch.where(flush_t.unsqueeze(-1), r_t, r_clipped)
            s_mat = s_pred + beta_eff.unsqueeze(-1) * torch.bmm(k_t.unsqueeze(2), r_eff.unsqueeze(1))

            # Update persistence trackers (reset after flush so we don't double-flush)
            prev_v = v_t.detach()
            prev_high_cur = high_cur & (~flush_t)
            has_prev_step = ~flush_t

            e_cur_list.append(e_cur_t.detach())
            flush_list.append(flush_t.float())
            w_list.append(w_cauchy.detach())
            z_hist.append(z_cur)
            mem_reads.append(torch.bmm(q_all[:, t], s_mat).reshape(bsz, self.mem_out_dim))

        m_seq = torch.stack(mem_reads, dim=1)  # [B, T, mem_out_dim]
        z_seq = torch.stack(z_hist, dim=1)  # [B, T, d_z]
        z_star = z_seq[:, 1:]  # [B, T-1, d_z]

        if z_override is not None:
            if z_override.ndim == 2:
                z_for_dec = z_override.unsqueeze(1).expand(bsz, t_len, self.d_z)
            elif z_override.shape[1] == t_tr:
                z_for_dec = torch.cat([z_override[:, :1], z_override], dim=1)
            else:
                z_for_dec = z_override[:, :t_len]
        else:
            z_for_dec = z_seq

        e_pos = self.energy.energy_from_precomputed(
            phi_both, h_bar_slots, z_star, h_bar_prev=h_bar_prev
        )
        cond_seq = torch.cat([self.mem_norm(m_seq), self.z_norm(z_for_dec)], dim=-1)

        scan_diag: Dict[str, Any] = {
            "z_cur_seq": z_star.detach(),  # [B, T-1, d_z]
            "z_cand": z_cand.detach(),  # [B, T-1, d_z]
            "e_cur": torch.stack(e_cur_list, dim=1),  # [B, T-1]
            "e_law": e_law.detach(),  # [B, T-1]
            "flush_mask": torch.stack(flush_list, dim=1),  # [B, T-1]
            "flush_rate": torch.stack(flush_list, dim=1).mean(),
            "w_cauchy": torch.stack(w_list, dim=1),  # [B, T-1]
        }
        return (
            u_single,
            cond_seq,
            phi_both,
            h_bar_slots,
            h_bar_prev,
            z_star,
            e_pos,
            scan_diag,
        )

    def decode_from_z(
        self,
        frames: torch.Tensor,
        z_override: torch.Tensor,
    ) -> torch.Tensor:
        """Decode copy_logits [B, T-1, L, L] with externally supplied z* (causal z*-swap)."""
        out = self.forward(frames, return_aux=False, z_override=z_override)
        return out["logits"]

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
        z_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        del context_len
        if self.training:
            self.update_ema()

        (
            u_single,
            cond_seq,
            phi_both,
            h_bar_slots,
            h_bar_prev,
            z_star,
            e_pos,
            scan_diag,
        ) = self._run_hybrid_scan(frames, z_override=z_override)

        all_logits, h_dec = self.decoder(u_single, cond_seq)
        logits = all_logits[:, :-1]

        if self.training or return_aux:
            aux_raw, e_pos_mean, e_neg_mean = self.energy.compute_contrastive_aux_loss(
                frames=frames,
                target_frontend=self.target_frontend,
                u_single=u_single,
                phi_both=phi_both,
                h_bar_slots=h_bar_slots,
                z_star=z_star,
                e_pos=e_pos,
                h_bar_prev=h_bar_prev,
            )
            aux_loss = self.aux_weight * aux_raw
        else:
            aux_loss = logits.new_zeros(())
            e_pos_mean = e_pos.detach().mean()
            e_neg_mean = logits.new_zeros(())

        diagnostics: Dict[str, Any] = {}
        if return_aux:
            diagnostics["z_star"] = z_star.detach()
            diagnostics["h_state"] = h_dec.detach()
            diagnostics["e_pos"] = e_pos_mean.detach()
            diagnostics["e_neg"] = e_neg_mean.detach()
            diagnostics.update(scan_diag)

        return {
            "logits": logits,
            "aux_loss": aux_loss,
            "diagnostics": diagnostics,
        }

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        u_single, cond_seq, *_ = self._run_hybrid_scan(frames)
        logits_last, _ = self.decoder(u_single[:, -1:], cond_seq[:, -1:])
        return logits_last[:, 0]


# ---------------------------------------------------------------------------
# Model 5: M4EYaadV2 (Retention-Floored Dual-Energy + 2-Step Shared-Latent E-Yaad)
# ---------------------------------------------------------------------------


class SignedCometEnergyModule(nn.Module):
    """Signed COMET-Factored 2-Layer Spatially Local JEPA Energy for M4EYaadV2.

    Directly encodes signed kinematics (direction * stride, boundary) inside `z`,
    removing the unused `d_prev` direction channel from v1 while doubling throughput.
    Trained with strong local kinematic hard negatives (delta in {-3,-2,-1,+1,+2,+3},
    stay-in-place, direction reversal, and in-batch wrong-z — ZERO >=15-cell teleport
    prior!) so E(s_{t-1}, s_t; z) sharply separates even 1-cell stride perturbations
    (e.g., HOP(2) vs HOP(3)) and supports exact 2-step shared-latent consistency:
        E_2step(t) = 0.5 * min_z [ E(s_{t-2}, s_{t-1}; z) + E(s_{t-1}, s_t; z) ].
    """

    def __init__(
        self,
        d_model: int = 96,
        n_slots: int = 2,
        d_z: int = 32,
        d_slot: int = 24,
        d_hidden: int = 64,
    ) -> None:
        super().__init__()
        if d_z % n_slots != 0:
            raise ValueError(f"d_z={d_z} must be divisible by n_slots={n_slots}")
        self.d_model = d_model
        self.n_slots = n_slots
        self.d_z = d_z
        self.d_z_slot = d_z // n_slots
        self.d_slot = d_slot
        self.d_hidden = d_hidden

        # EMA target projection: [d_model -> M * d_slot]
        self.target_proj = nn.Linear(d_model, n_slots * d_slot, bias=False)
        self.ema_target_proj = copy.deepcopy(self.target_proj)
        for p in self.ema_target_proj.parameters():
            p.requires_grad_(False)

        # Online state encoder: [d_model -> M * d_hidden]
        self.in_norm = nn.LayerNorm(d_model)
        self.slot_in_enc = nn.Linear(d_model, n_slots * d_hidden)

        # 2-layer FiLM-modulated per-slot predictor
        self.film1_w = nn.Parameter(torch.empty(n_slots, self.d_z_slot, 2 * d_hidden))
        self.film1_b = nn.Parameter(torch.zeros(n_slots, 2 * d_hidden))
        nn.init.normal_(self.film1_w, mean=0.0, std=1.0 / math.sqrt(float(self.d_z_slot)))

        self.mid_w = nn.Parameter(torch.empty(n_slots, d_hidden, d_hidden))
        self.mid_b = nn.Parameter(torch.zeros(n_slots, d_hidden))
        nn.init.normal_(self.mid_w, mean=0.0, std=1.0 / math.sqrt(float(d_hidden)))

        self.film2_w = nn.Parameter(torch.empty(n_slots, self.d_z_slot, 2 * d_hidden))
        self.film2_b = nn.Parameter(torch.zeros(n_slots, 2 * d_hidden))
        nn.init.normal_(self.film2_w, mean=0.0, std=1.0 / math.sqrt(float(self.d_z_slot)))

        self.out_w = nn.Parameter(torch.empty(n_slots, d_hidden, d_slot))
        self.out_b = nn.Parameter(torch.zeros(n_slots, d_slot))
        nn.init.normal_(self.out_w, mean=0.0, std=1.0 / math.sqrt(float(d_hidden)))

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.99) -> None:
        for p_ema, p_on in zip(self.ema_target_proj.parameters(), self.target_proj.parameters()):
            p_ema.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)

    def encode_targets(self, u_bar: torch.Tensor) -> torch.Tensor:
        """Project EMA target embeddings [..., L, d_model] -> [..., M, L, d_slot] (LayerNormed)."""
        lead = u_bar.shape[:-2]
        length = u_bar.shape[-2]
        proj = self.ema_target_proj(u_bar)
        proj = proj.reshape(*lead, length, self.n_slots, self.d_slot)
        proj = proj.movedim(-2, -3)
        return F.layer_norm(proj, (self.d_slot,))

    def precompute_source_features(self, u_prev: torch.Tensor) -> torch.Tensor:
        """Precompute slot features [..., M, L, d_hidden] from single-frame u_prev [..., L, d_model]."""
        lead = u_prev.shape[:-2]
        length = u_prev.shape[-2]
        h = self.slot_in_enc(self.in_norm(u_prev))  # [..., L, M * d_hidden]
        h = h.reshape(*lead, length, self.n_slots, self.d_hidden)
        return h.movedim(-2, -3)  # [..., M, L, d_hidden]

    @staticmethod
    def compute_cell_saliency(
        h_bar_slots: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute detached saliency weights [..., M, L] focused on active/changed cells."""
        hb_dev = h_bar_slots.detach() - h_bar_slots.detach().mean(dim=-2, keepdim=True)
        sal_dev = torch.sqrt((hb_dev * hb_dev).mean(dim=-1) + 1e-8)
        if h_bar_prev is not None:
            hb_chg = h_bar_slots.detach() - h_bar_prev.detach()
            sal_chg = torch.sqrt((hb_chg * hb_chg).mean(dim=-1) + 1e-8)
            hb_sal = sal_chg + 0.15 * sal_dev
        else:
            hb_sal = sal_dev
        hb_sal_norm = hb_sal / (hb_sal.amax(dim=-1, keepdim=True) + 1e-5)
        return F.softmax(8.0 * hb_sal_norm, dim=-1)  # [..., M, L]

    def energy_from_precomputed(
        self,
        phi: torch.Tensor,
        h_bar_slots: torch.Tensor,
        z: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute strictly non-negative signed COMET energy [...].

        Args:
            phi: [..., M, L, d_hidden]
            h_bar_slots: [..., M, L, d_slot]
            z: [..., d_z]
            h_bar_prev: Optional [..., M, L, d_slot]
        """
        lead = phi.shape[:-3]
        z_slots = z.reshape(*lead, self.n_slots, self.d_z_slot)  # [..., M, d_z_slot]

        gb1 = torch.matmul(z_slots.unsqueeze(-2), self.film1_w).squeeze(-2) + self.film1_b
        g1, b1 = gb1.chunk(2, dim=-1)  # [..., M, d_hidden]
        h1 = F.gelu(phi * (1.0 + g1.unsqueeze(-2)) + b1.unsqueeze(-2))

        h2_lin = torch.matmul(h1, self.mid_w) + self.mid_b.unsqueeze(-2)
        gb2 = torch.matmul(z_slots.unsqueeze(-2), self.film2_w).squeeze(-2) + self.film2_b
        g2, b2 = gb2.chunk(2, dim=-1)
        h2 = F.gelu(h2_lin * (1.0 + g2.unsqueeze(-2)) + b2.unsqueeze(-2))

        pred = torch.matmul(h2, self.out_w) + self.out_b.unsqueeze(-2)  # [..., M, L, d_slot]

        diff = pred - h_bar_slots
        e_cell = (diff * diff).mean(dim=-1)  # [..., M, L]
        w_cell = self.compute_cell_saliency(h_bar_slots, h_bar_prev=h_bar_prev)
        w_err = F.softmax(3.0 * e_cell.detach(), dim=-1)
        e_slot = (
            0.10 * e_cell.mean(dim=-1)
            + 0.70 * (w_cell * e_cell).sum(dim=-1)
            + 0.20 * (w_err * e_cell).sum(dim=-1)
        )  # [..., M]
        return e_slot.sum(dim=-1)

    def infer_z_single_step(
        self,
        phi: torch.Tensor,
        h_bar_slots: torch.Tensor,
        h_bar_prev: Optional[torch.Tensor] = None,
        z_init: Optional[torch.Tensor] = None,
        n_steps: int = 4,
        lr: float = 0.45,
        z_reg: float = 5e-3,
        create_graph_last: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized fast GD over z for single transitions: min_z E(s_{t-1}, s_t; z)."""
        n_items = phi.shape[0]
        device = phi.device
        dtype = phi.dtype

        with torch.enable_grad():
            if z_init is None:
                z = torch.zeros((n_items, self.d_z), device=device, dtype=dtype, requires_grad=True)
            else:
                z = z_init.detach().clone().requires_grad_(True)

            phi_det = phi.detach()
            hb_det = h_bar_slots.detach()
            hbp_det = h_bar_prev.detach() if h_bar_prev is not None else None

            for step in range(n_steps):
                is_last = step == (n_steps - 1)
                use_graph = create_graph_last and is_last
                pb = phi if use_graph else phi_det
                hb = h_bar_slots if use_graph else hb_det

                e_val = self.energy_from_precomputed(pb, hb, z, h_bar_prev=hbp_det)
                obj = e_val + 0.5 * z_reg * (z * z).sum(dim=-1)
                grad_z = torch.autograd.grad(
                    obj.sum(), z, create_graph=use_graph, retain_graph=use_graph
                )[0]
                g_norm = torch.sqrt((grad_z * grad_z).sum(dim=-1, keepdim=True) + 1e-8)
                grad_z = grad_z / (1.0 + g_norm / 5.0)
                if use_graph:
                    z = z - lr * grad_z
                else:
                    z = (z - lr * grad_z).detach().requires_grad_(True)

            if not create_graph_last:
                z = z.detach()

        e_final = self.energy_from_precomputed(phi, h_bar_slots, z, h_bar_prev=h_bar_prev)
        return z, e_final

    def infer_z_two_step(
        self,
        phi_pair: torch.Tensor,
        hb_pair: torch.Tensor,
        hbp_pair: Optional[torch.Tensor] = None,
        z_init: Optional[torch.Tensor] = None,
        n_steps: int = 4,
        lr: float = 0.45,
        z_reg: float = 5e-3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Minimize a SINGLE shared latent z jointly over 2 consecutive transitions:
            E_2step = 0.5 * min_z [ E(t-1; z) + E(t; z) ].

        Args:
            phi_pair: [N, 2, M, L, d_hidden]
            hb_pair:  [N, 2, M, L, d_slot]
            hbp_pair: Optional [N, 2, M, L, d_slot]
            z_init:   Optional [N, d_z]
        Returns:
            (z_2step: [N, d_z], e_2step: [N]) — detached (strictly inference-time gate).
        """
        n_items = phi_pair.shape[0]
        device = phi_pair.device
        dtype = phi_pair.dtype

        phi_det = phi_pair.detach()
        hb_det = hb_pair.detach()
        hbp_det = hbp_pair.detach() if hbp_pair is not None else None

        with torch.enable_grad():
            if z_init is None:
                z = torch.zeros((n_items, self.d_z), device=device, dtype=dtype, requires_grad=True)
            else:
                z = z_init.detach().clone().requires_grad_(True)

            for _ in range(n_steps):
                z_exp = z.unsqueeze(1).expand(n_items, 2, self.d_z)
                e_both = self.energy_from_precomputed(phi_det, hb_det, z_exp, h_bar_prev=hbp_det)
                e_mean = 0.5 * (e_both[:, 0] + e_both[:, 1])
                obj = e_mean + 0.5 * z_reg * (z * z).sum(dim=-1)
                grad_z = torch.autograd.grad(obj.sum(), z, create_graph=False, retain_graph=False)[0]
                g_norm = torch.sqrt((grad_z * grad_z).sum(dim=-1, keepdim=True) + 1e-8)
                grad_z = grad_z / (1.0 + g_norm / 5.0)
                z = (z - lr * grad_z).detach().requires_grad_(True)

            z = z.detach()

        with torch.no_grad():
            z_exp = z.unsqueeze(1).expand(n_items, 2, self.d_z)
            e_both = self.energy_from_precomputed(phi_det, hb_det, z_exp, h_bar_prev=hbp_det)
            e_2step = 0.5 * (e_both[:, 0] + e_both[:, 1])
        return z, e_2step

    def compute_contrastive_aux_loss(
        self,
        frames: torch.Tensor,
        target_frontend: AdjacentRelationalFrontend,
        u_single: torch.Tensor,
        phi_all: torch.Tensor,
        h_bar_slots: torch.Tensor,
        h_bar_prev: torch.Tensor,
        z_cand: torch.Tensor,
        e_law: torch.Tensor,
        z_prop: torch.Tensor,
        temp: float = 0.15,
        n_sub_t: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Local kinematic hard-negative InfoNCE + pos-anchor + VICReg + amortized distillation.

        Uses strictly local kinematic shifts (-3, -2, -1, +1, +2, +3), stay-in-place (s_{t-1}),
        direction reversal (s_t -> s_{t-1}), and in-batch wrong-z mismatches — ZERO >=15-cell
        synthetic teleport prior!
        """
        bsz, t_len, length = frames.shape
        device = frames.device
        tgt_frames = frames[:, 1:]  # [B, T-1, L]
        t_tr = t_len - 1

        if t_tr > n_sub_t:
            if self.training:
                sub_idx = torch.randperm(t_tr, device=device)[:n_sub_t]
            else:
                sub_idx = torch.linspace(0, t_tr - 1, steps=n_sub_t, device=device).long()
        else:
            sub_idx = torch.arange(t_tr, device=device)
        ts = sub_idx.numel()

        tgt_sub = tgt_frames[:, sub_idx]  # [B, ts, L]
        phi_sub = phi_all[:, sub_idx]  # [B, ts, M, L, d_h]
        hb_sub = h_bar_slots[:, sub_idx]  # [B, ts, M, L, d_slot]
        hbp_sub = h_bar_prev[:, sub_idx]  # [B, ts, M, L, d_slot]
        z_sub = z_cand[:, sub_idx]  # [B, ts, d_z]
        e_pos_sub = e_law[:, sub_idx]  # [B, ts]

        neg_energies: List[torch.Tensor] = []

        # 1. Local kinematic hard negatives: shifts in (-3, -2, -1, +1, +2, +3)
        local_shifts = (-3, -2, -1, 1, 2, 3)
        k_loc = len(local_shifts)
        with torch.no_grad():
            neg_frames_stack = torch.stack(
                [torch.roll(tgt_sub, shifts=s, dims=-1) for s in local_shifts],
                dim=0,
            )  # [k_loc, B, ts, L]
            neg_u = _compute_single_frame_state(
                target_frontend, neg_frames_stack.reshape(k_loc * bsz, ts, length)
            )
            neg_hb = self.encode_targets(neg_u).reshape(
                k_loc, bsz, ts, self.n_slots, length, self.d_slot
            )

        phi_rep = phi_sub.unsqueeze(0).expand(k_loc, bsz, ts, self.n_slots, length, self.d_hidden)
        z_rep = z_sub.unsqueeze(0).expand(k_loc, bsz, ts, self.d_z)
        hbp_rep = hbp_sub.unsqueeze(0).expand(k_loc, bsz, ts, self.n_slots, length, self.d_slot)
        e_loc_neg = self.energy_from_precomputed(phi_rep, neg_hb, z_rep, h_bar_prev=hbp_rep)
        for k_idx in range(k_loc):
            neg_energies.append(e_loc_neg[k_idx])

        # 2. Stay-in-place negative: target = s_{t-1}
        neg_energies.append(
            self.energy_from_precomputed(phi_sub, hbp_sub, z_sub, h_bar_prev=hbp_sub)
        )

        # 3. Direction-reversal negative: reversed transition (s_t -> s_{t-1}) under current z
        phi_rev = self.precompute_source_features(u_single[:, 1:][:, sub_idx])
        neg_energies.append(
            self.energy_from_precomputed(phi_rev, hbp_sub, z_sub, h_bar_prev=hb_sub)
        )

        # 4. In-batch wrong-rule z mismatches
        if bsz >= 2:
            z_wrong_1 = torch.roll(z_sub, shifts=1, dims=0)
            neg_energies.append(
                self.energy_from_precomputed(phi_sub, hb_sub, z_wrong_1, h_bar_prev=hbp_sub)
            )
            if bsz >= 3:
                z_wrong_2 = torch.roll(z_sub, shifts=2, dims=0)
                neg_energies.append(
                    self.energy_from_precomputed(phi_sub, hb_sub, z_wrong_2, h_bar_prev=hbp_sub)
                )

        e_neg_stack = torch.stack(neg_energies, dim=-1)  # [B, ts, K_neg]

        # Robust Cauchy weighting on positive energy (protects energy training from C1 quirks)
        r_pos = torch.sqrt(2.0 * e_pos_sub.detach().clamp(min=0.0) + 1e-6)
        med_r = torch.median(r_pos.reshape(-1)).clamp(min=0.05)
        c2 = (1.4826 * med_r).clamp(min=0.05) ** 2
        w_robust = (c2 / (c2 + e_pos_sub.detach().clamp(min=0.0))).clamp(min=0.05, max=1.0)

        logits_nce = -torch.cat([e_pos_sub.unsqueeze(-1), e_neg_stack], dim=-1) / temp
        nll_nce = -F.log_softmax(logits_nce, dim=-1)[..., 0]
        nce_loss = (nll_nce * w_robust).sum() / w_robust.sum().clamp(min=1.0)

        # Strong positive anchor pulls clean e_pos low (~0.15-0.35) for sharp Cauchy separation
        pos_anchor = (e_pos_sub * w_robust).sum() / w_robust.sum().clamp(min=1.0)

        # Amortized warm-start distillation: z_prop tracks refined energy minimum z_cand
        amort_distill = F.mse_loss(z_prop, z_cand.detach())

        u_sub = u_single[:, :, ::4]
        vr_u = vicreg_loss(u_sub, gamma=1.0, cov_weight=0.1)
        vr_z = vicreg_loss(z_cand, gamma=0.5, cov_weight=0.2)

        aux = nce_loss + 0.5 * pos_anchor + 0.25 * amort_distill + 0.1 * vr_u + 0.15 * vr_z
        return aux, e_pos_sub.detach().mean(), e_neg_stack.detach().mean()


class M4EYaadV2(_BaseDynamicDynStringModel):
    """M4-EYaad-v2: Retention-Floored Dual-Energy + 2-Step Shared-Latent Consistency Hybrid.

    Surgically fixes every verified failure mode of v1 (#58, #63, #64):
      1. Retention floor `alpha_min=0.5` + bounded normal write rate `beta_max=0.5` prevent
         fast-weight memory from collapsing to a 1-step memoryless register during training.
      2. Baseline-shifted Cauchy IRLS (`w_t = c^2 / (c^2 + max(0, E_cur - e_base)^2)`) gives
         `w_t ~ 1.0` on clean inliers and `w_t -> 0` on outliers (with identical train/eval
         gating — ZERO train-only `w_write` floor mismatch) and freezes memory on rejected
         outliers (`alpha_default = 1 - w_t * (1 - alpha_t)`).
      3. Deletes broken `cos_v > 0.5` completely and replaces it with exact 2-step shared-latent
         energy consistency:
             E_2step(t) = 0.5 * min_z [ E(s_{t-2}, s_{t-1}; z) + E(s_{t-1}, s_t; z) ]
         which rejects BOTH opposing teleports AND 1-frame matched-displacement perturbations
         (`HOP(2)->HOP(3)->HOP(1)->HOP(2)`) while catching persistent shifts at lag 2.
      4. Boundary-proximal 1-step `E_law_1(t) = min_z E(s_{t-1}, s_t; z)` (optional toggle
         `use_elaw1`, `elaw1_boundary_only`) catches sparse WRAP->BOUNCE shifts in 1 step
         without falsely firing on interior matched-displacement glitches.
      5. Signed 2-layer COMET energy trained strictly with local kinematic hard negatives
         (ZERO >=15-cell teleport prior) + `calibrate_thresholds_from_loader(batches)` for
         100% leak-free train-alphabet (`AB/CD`) quantile calibration.
    """

    def __init__(
        self,
        frontend_mode: str = "soft",
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_k: int = 32,
        d_v: int = 64,
        n_read_queries: int = 2,
        d_z: int = 32,
        n_slots: int = 2,
        d_slot: int = 24,
        d_energy_hidden: int = 64,
        n_law_steps: int = 4,
        z_lr: float = 0.45,
        z_reg: float = 5e-3,
        ema_momentum: float = 0.99,
        alpha_min: float = 0.5,
        beta_max: float = 0.5,
        e_base: float = 0.35,
        c_scale: float = 0.25,
        tau_cur: float = 0.85,
        tau_law: float = 0.55,
        tau_2step: float = 0.65,
        delta: float = 0.5,
        use_elaw1: bool = True,
        use_e2step: bool = True,
        use_cauchy: bool = True,
        elaw1_boundary_only: bool = True,
        boundary_thresh: float = 0.30,
        aux_weight: float = 0.20,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__(frontend_mode=frontend_mode, d_model=d_model, vocab_size=vocab_size)
        self.d_k = d_k
        self.d_v = d_v
        self.n_read_queries = n_read_queries
        self.d_z = d_z
        self.n_slots = n_slots
        self.n_law_steps = int(n_law_steps)
        self.z_lr = float(z_lr)
        self.z_reg = float(z_reg)
        self.ema_momentum = float(ema_momentum)
        self.alpha_min = float(alpha_min)
        self.beta_max = float(beta_max)
        self.aux_weight = float(aux_weight)

        # Thresholds & ablation toggles (calibrated post-training via calibrate_thresholds_from_loader)
        self.e_base: float = float(e_base)
        self.c_scale: float = float(c_scale)
        self.tau_cur: float = float(tau_cur)
        self.tau_law: float = float(tau_law)
        self.tau_2step: float = float(tau_2step)
        self.delta: float = float(delta)
        self.use_elaw1: bool = bool(use_elaw1)
        self.use_e2step: bool = bool(use_e2step)
        self.use_cauchy: bool = bool(use_cauchy)
        self.elaw1_boundary_only: bool = bool(elaw1_boundary_only)
        self.boundary_thresh: float = float(boundary_thresh)

        # Online clean-energy EMA buffers (keep Cauchy gating self-calibrated during training;
        # bypassed once calibrate_thresholds_from_loader() or set_pareto_params() is called)
        self.register_buffer("ema_e_clean", torch.tensor(float(e_base)))
        self.register_buffer("ema_e_mad", torch.tensor(float(c_scale)))
        self.is_calibrated: bool = False

        # EMA target frontend
        self.target_frontend = copy.deepcopy(self.frontend)
        for p in self.target_frontend.parameters():
            p.requires_grad_(False)

        # Signed 2-layer COMET energy scorer
        self.energy = SignedCometEnergyModule(
            d_model=d_model,
            n_slots=n_slots,
            d_z=d_z,
            d_slot=d_slot,
            d_hidden=d_energy_hidden,
        )

        # Transition & state pooling (same length/width-invariant pooler as M2a/M2b)
        self.trans_pool = TransitionAttentionPool(d_model=d_model, d_out=d_model, n_pool_heads=4)
        self.state_pool = TransitionAttentionPool(d_model=d_model, d_out=d_model, n_pool_heads=2)

        # Amortized warm-start proposal for z_cand and z_2step
        self.z_prop_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_z),
        )

        # Shared orthogonal slot-key prototype bank (same fast-weight capacity as M2a/M2b)
        slot_init = torch.empty(n_read_queries, d_k)
        nn.init.orthogonal_(slot_init)
        self.slot_keys = nn.Parameter(F.normalize(slot_init, p=2, dim=-1))

        self.k_router = nn.Linear(d_model, n_read_queries)
        nn.init.zeros_(self.k_router.weight)
        bias_init = torch.zeros(n_read_queries)
        bias_init[0] = 1.0
        self.k_router.bias.data.copy_(bias_init)
        self.k_res = nn.Linear(d_model, d_k)
        nn.init.normal_(self.k_res.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.k_res.bias)

        self.v_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_v),
        )
        self.q_res = nn.Linear(d_model, n_read_queries * d_k)
        nn.init.normal_(self.q_res.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.q_res.bias)

        self.alpha_gate = nn.Linear(d_model, 1)
        self.beta_gate = nn.Linear(d_model, 1)
        # High initial retention (alpha ~ 0.91 with alpha_min=0.5) and moderate write rate
        nn.init.zeros_(self.alpha_gate.weight)
        nn.init.constant_(self.alpha_gate.bias, 1.5)
        nn.init.zeros_(self.beta_gate.weight)
        nn.init.constant_(self.beta_gate.bias, 0.0)

        self.mem_out_dim = n_read_queries * d_v
        self.mem_norm = nn.LayerNorm(self.mem_out_dim)
        self.z_norm = nn.LayerNorm(d_z)
        self.decoder = SpatialConditionedDecoder(
            d_model=d_model,
            d_cond=self.mem_out_dim + d_z,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_model * 2,
        )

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
        delta: Optional[float] = None,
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
        if delta is not None:
            self.delta = float(delta)
        if any(v is not None for v in (tau_cur, tau_law, tau_2step, c_scale, e_base)):
            self.is_calibrated = True

    @torch.no_grad()
    def update_ema(self, momentum: Optional[float] = None) -> None:
        m = self.ema_momentum if momentum is None else float(momentum)
        for p_ema, p_on in zip(self.target_frontend.parameters(), self.frontend.parameters()):
            p_ema.data.mul_(m).add_(p_on.data, alpha=1.0 - m)
        self.energy.update_ema(momentum=m)

    def _compute_boundary_proximity(
        self,
        h_bar_slots: torch.Tensor,
        h_bar_prev: torch.Tensor,
    ) -> torch.Tensor:
        """Symbol-agnostic, length-invariant boundary proximity [B, T-1] of moving cells."""
        length = h_bar_slots.shape[-2]
        device = h_bar_slots.device
        dtype = h_bar_slots.dtype
        bnd = _boundary_features(length, device=device, dtype=dtype)  # [L, 4]
        prox = torch.maximum(bnd[:, 2], bnd[:, 3])  # [L] = max(exp(-i/4), exp(-(L-1-i)/4))
        w_cell = self.energy.compute_cell_saliency(h_bar_slots, h_bar_prev=h_bar_prev)  # [B, T-1, M, L]
        w_spatial = w_cell.mean(dim=-2)  # [B, T-1, L]
        return (w_spatial * prox.view(1, 1, length)).sum(dim=-1)  # [B, T-1]

    def calibrate_thresholds_from_loader(
        self,
        batches: List[Any],
        q_clean_cur: float = 0.92,
        q_clean_law: float = 0.92,
        q_clean_2step: float = 0.90,
    ) -> Dict[str, Any]:
        """Calibrate (e_base, c_scale, tau_cur, tau_law, tau_2step) strictly from train-alphabet batches.

        Accepts a list of batch dicts (with key `'frames'`) or raw `LongTensor[B, T, L]` tensors.
        Uses ZERO test-alphabet (`XY`) or test-suite data: computes clean in-distribution quantiles
        and local `±1` kinematic mismatch quantiles directly on the supplied train-alphabet episodes.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        e_law_clean_all: List[torch.Tensor] = []
        e_cur_clean_all: List[torch.Tensor] = []
        e_cur_shift_all: List[torch.Tensor] = []
        e_2step_clean_all: List[torch.Tensor] = []
        e_2step_incompat_all: List[torch.Tensor] = []

        for item in batches:
            frames = item["frames"] if isinstance(item, dict) else item
            frames = frames.to(device).long()
            bsz, t_len, length = frames.shape
            t_tr = t_len - 1
            if t_tr < 3:
                continue

            with torch.no_grad():
                h_trans = self.frontend(frames)
                u_single = _compute_single_frame_state(self.frontend, frames)
                u_bar = _compute_single_frame_state(self.target_frontend, frames)
                phi_all = self.energy.precompute_source_features(u_single[:, :-1])
                h_bar_all = self.energy.encode_targets(u_bar)
                h_bar_prev = h_bar_all[:, :-1]
                h_bar_slots = h_bar_all[:, 1:]
                x_trans = self.trans_pool(h_trans, h_ref=u_single)
                z_prop_all = self.z_prop_head(x_trans[:, 1:])

            # 1-step lawful energies
            n_all = bsz * t_tr
            z_cand_flat, e_law_flat = self.energy.infer_z_single_step(
                phi=phi_all.reshape(n_all, self.n_slots, length, self.energy.d_hidden),
                h_bar_slots=h_bar_slots.reshape(n_all, self.n_slots, length, self.energy.d_slot),
                h_bar_prev=h_bar_prev.reshape(n_all, self.n_slots, length, self.energy.d_slot),
                z_init=z_prop_all.reshape(n_all, self.d_z),
                n_steps=self.n_law_steps,
                lr=self.z_lr,
                z_reg=self.z_reg,
                create_graph_last=False,
            )
            z_cand = z_cand_flat.reshape(bsz, t_tr, self.d_z).detach()
            e_law = e_law_flat.reshape(bsz, t_tr).detach()
            e_law_clean_all.append(e_law.reshape(-1).cpu())

            # Consecutive same-episode clean E_cur: score transition tr using z_cand[tr-1]
            with torch.no_grad():
                e_cur_c = self.energy.energy_from_precomputed(
                    phi_all[:, 1:], h_bar_slots[:, 1:], z_cand[:, :-1], h_bar_prev=h_bar_prev[:, 1:]
                )
                # Exclude rare boundary reversals/quirks (top 15%) when estimating interior clean E_cur
                e_cur_clean_all.append(e_cur_c.reshape(-1).cpu())

                # Synthetic local ±1 stride mismatch on the SAME train-alphabet batch
                tgt_p1 = torch.roll(frames[:, 1:], shifts=1, dims=-1)
                tgt_m1 = torch.roll(frames[:, 1:], shifts=-1, dims=-1)
                hb_p1 = self.energy.encode_targets(
                    _compute_single_frame_state(self.target_frontend, tgt_p1)
                )
                hb_m1 = self.energy.encode_targets(
                    _compute_single_frame_state(self.target_frontend, tgt_m1)
                )
                e_sh_p1 = self.energy.energy_from_precomputed(
                    phi_all, hb_p1, z_cand, h_bar_prev=h_bar_prev
                )
                e_sh_m1 = self.energy.energy_from_precomputed(
                    phi_all, hb_m1, z_cand, h_bar_prev=h_bar_prev
                )
                e_cur_shift_all.append(torch.cat([e_sh_p1.reshape(-1), e_sh_m1.reshape(-1)]).cpu())

            # Subsample 4 consecutive pairs per episode for clean vs incompatible 2-step E_2step
            pair_ts = torch.linspace(1, t_tr - 1, steps=min(4, t_tr - 1), device=device).long()
            for tr_i in pair_ts.tolist():
                phi_p = phi_all[:, tr_i - 1 : tr_i + 1]  # [B, 2, M, L, d_h]
                hb_p = h_bar_slots[:, tr_i - 1 : tr_i + 1]
                hbp_p = h_bar_prev[:, tr_i - 1 : tr_i + 1]
                z_i2 = 0.5 * (z_prop_all[:, tr_i - 1] + z_prop_all[:, tr_i])
                _, e2_c = self.energy.infer_z_two_step(
                    phi_p, hb_p, hbp_p, z_init=z_i2, n_steps=self.n_law_steps, lr=self.z_lr, z_reg=self.z_reg
                )
                e_2step_clean_all.append(e2_c.detach().cpu())

                # Synthetic incompatible matched-displacement pair: (+1 shift on step 0, -1 shift on step 1)
                hb_inc = torch.stack([hb_p1[:, tr_i - 1], hb_m1[:, tr_i]], dim=1)
                _, e2_inc = self.energy.infer_z_two_step(
                    phi_p, hb_inc, hbp_p, z_init=z_i2, n_steps=self.n_law_steps, lr=self.z_lr, z_reg=self.z_reg
                )
                e_2step_incompat_all.append(e2_inc.detach().cpu())

        e_law_c = torch.cat(e_law_clean_all).float()
        e_cur_c = torch.cat(e_cur_clean_all).float()
        e_cur_s = torch.cat(e_cur_shift_all).float()
        e_2_c = torch.cat(e_2step_clean_all).float()
        e_2_inc = torch.cat(e_2step_incompat_all).float()

        # Trim top 8% of e_cur_c / e_2_c (natural bounces & C1 train glitches) for tail quantiles
        e_cur_inlier = e_cur_c[e_cur_c <= torch.quantile(e_cur_c, 0.92)]
        e_2_inlier = e_2_c[e_2_c <= torch.quantile(e_2_c, 0.92)]

        # Use true untrimmed median for e_base so clean inliers have w_cauchy ~ 0.80-1.00
        e_base = float(torch.quantile(e_cur_c, 0.50).item())
        cur_q_hi = float(torch.quantile(e_cur_inlier, q_clean_cur).item())
        shift_q25 = float(torch.quantile(e_cur_s, 0.25).item())
        shift_q50 = float(torch.quantile(e_cur_s, 0.50).item())

        # Place tau_cur cleanly between clean inlier tail and local ±1 stride shift
        if shift_q25 > cur_q_hi:
            tau_cur = 0.5 * (cur_q_hi + shift_q25)
        elif shift_q50 > cur_q_hi:
            tau_cur = 0.5 * (cur_q_hi + shift_q50)
        else:
            tau_cur = max(cur_q_hi, e_base + 0.15)

        # c_scale calibrated so clean median -> w=1.0, clean mean ~ 0.82, tau_cur -> w~0.33, 2x outlier -> w~0.11
        c_scale = max(0.15, 0.70 * max(tau_cur - e_base, 0.20))

        # tau_law: passes >= q_clean_law of lawful 1-step transitions
        law_q_hi = float(torch.quantile(e_law_c, q_clean_law).item())
        tau_law = max(law_q_hi, e_base + 0.05)

        # tau_2step: midpoint between clean 2-step tail and incompatible matched-displacement pair
        e2_q_hi = float(torch.quantile(e_2_inlier, q_clean_2step).item())
        inc_q25 = float(torch.quantile(e_2_inc, 0.25).item())
        inc_q50 = float(torch.quantile(e_2_inc, 0.50).item())
        if inc_q25 > e2_q_hi:
            tau_2step = 0.5 * (e2_q_hi + inc_q25)
        else:
            tau_2step = 0.5 * (e2_q_hi + max(e2_q_hi, inc_q50))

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
                "e_cur_local_shift_q25": shift_q25,
                "e_cur_local_shift_q50": shift_q50,
                "e_2step_clean_q90": e2_q_hi,
                "e_2step_incompat_q25": inc_q25,
                "e_2step_incompat_q50": inc_q50,
            },
        }

    def _run_v2_scan(
        self,
        frames: torch.Tensor,
        z_override: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, Any],
    ]:
        """Run retention-floored dual-energy + 2-step shared-latent consistency scan."""
        bsz, t_len, length = frames.shape
        t_tr = t_len - 1
        device = frames.device
        dtype = next(self.parameters()).dtype

        h_trans = self.frontend(frames)  # [B, T, L, d]
        u_single = _compute_single_frame_state(self.frontend, frames)  # [B, T, L, d]
        with torch.no_grad():
            u_bar = _compute_single_frame_state(self.target_frontend, frames)

        phi_all = self.energy.precompute_source_features(u_single[:, :-1])  # [B, T-1, M, L, d_h]
        h_bar_all = self.energy.encode_targets(u_bar)  # [B, T, M, L, d_slot]
        h_bar_prev = h_bar_all[:, :-1]
        h_bar_slots = h_bar_all[:, 1:]

        # Transition & state pooling
        x_trans = self.trans_pool(h_trans, h_ref=u_single)  # [B, T, d]
        x_state = self.state_pool(u_single)  # [B, T, d]

        # Amortized warm-start z_prop for transitions 0..T-2
        z_prop_all = self.z_prop_head(x_trans[:, 1:])  # [B, T-1, d_z]

        # Step A: Vectorized 1-step lawfulness check E_law_1(t) = min_z E(s_{t-1}, s_t; z)
        create_graph_last = self.training and torch.is_grad_enabled()
        n_all = bsz * t_tr
        z_cand_flat, e_law_flat = self.energy.infer_z_single_step(
            phi=phi_all.reshape(n_all, self.n_slots, length, self.energy.d_hidden),
            h_bar_slots=h_bar_slots.reshape(n_all, self.n_slots, length, self.energy.d_slot),
            h_bar_prev=h_bar_prev.reshape(n_all, self.n_slots, length, self.energy.d_slot),
            z_init=z_prop_all.reshape(n_all, self.d_z),
            n_steps=self.n_law_steps,
            lr=self.z_lr,
            z_reg=self.z_reg,
            create_graph_last=create_graph_last,
        )
        z_cand = z_cand_flat.reshape(bsz, t_tr, self.d_z)
        e_law = e_law_flat.reshape(bsz, t_tr)

        # Update online clean-energy EMA during training so Cauchy gating tracks true e_pos scale
        if self.training and (not self.is_calibrated):
            with torch.no_grad():
                el_flat = e_law.detach().reshape(-1)
                med_e = torch.median(el_flat)
                mad_e = torch.median((el_flat - med_e).abs()).clamp(min=0.05) * 1.4826
                self.ema_e_clean.mul_(0.95).add_(med_e, alpha=0.05)
                self.ema_e_mad.mul_(0.95).add_(mad_e, alpha=0.05)

        # Symbol-agnostic boundary proximity of moving cells [B, T-1]
        bnd_prox = self._compute_boundary_proximity(h_bar_slots, h_bar_prev)
        near_bnd = bnd_prox >= float(self.boundary_thresh)

        # Step B: Extract fast-weight keys/values/queries/gates (shared slot-key space)
        p_keys = F.normalize(self.slot_keys, p=2, dim=-1)  # [n_q, d_k]
        route_k = F.softmax(self.k_router(x_trans), dim=-1)  # [B, T, n_q]
        k_base = torch.matmul(route_k, p_keys)
        k_all = F.normalize(k_base + 0.1 * self.k_res(x_trans), p=2, dim=-1)
        v_all = self.v_proj(x_trans) / math.sqrt(float(self.d_v))
        q_delta = self.q_res(x_state).view(bsz, t_len, self.n_read_queries, self.d_k)
        q_all = F.normalize(
            p_keys.view(1, 1, self.n_read_queries, self.d_k) + 0.1 * q_delta, p=2, dim=-1
        )
        # Retention floor alpha_min & bounded normal write rate beta_max
        alpha_raw_all = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(self.alpha_gate(x_trans))
        beta_raw_all = self.beta_max * torch.sigmoid(self.beta_gate(x_trans))

        # Active gating thresholds (identical logic in train & eval — zero train-only w_write hack!)
        if self.is_calibrated:
            e_base = float(self.e_base)
            c_sc = max(0.05, float(self.c_scale))
            tau_cur = float(self.tau_cur)
            tau_law = float(self.tau_law)
            tau_2step = float(self.tau_2step)
        else:
            e_base = float(self.ema_e_clean.item())
            mad_now = max(0.08, float(self.ema_e_mad.item()))
            c_sc = max(0.10, 1.5 * mad_now)
            tau_cur = e_base + 3.0 * mad_now
            tau_law = e_base + 1.5 * mad_now
            tau_2step = e_base + 2.0 * mad_now
        c2 = c_sc * c_sc
        delta = float(self.delta)

        # Step C: Online retention-floored dual-energy + 2-step shared-latent consistency scan
        s_mat = torch.zeros((bsz, self.d_k, self.d_v), device=device, dtype=dtype)
        z_cur = torch.zeros((bsz, self.d_z), device=device, dtype=dtype)
        prev_high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
        has_prev_step = torch.zeros(bsz, device=device, dtype=torch.bool)

        mem_reads: List[torch.Tensor] = [
            torch.bmm(q_all[:, 0], s_mat).reshape(bsz, self.mem_out_dim)
        ]
        z_hist: List[torch.Tensor] = [z_cur]
        e_cur_list: List[torch.Tensor] = []
        e_2step_list: List[torch.Tensor] = []
        e2_eval_list: List[torch.Tensor] = []
        trig_elaw1_list: List[torch.Tensor] = []
        trig_e2step_list: List[torch.Tensor] = []
        flush_list: List[torch.Tensor] = []
        w_list: List[torch.Tensor] = []
        alpha_eff_list: List[torch.Tensor] = []
        beta_eff_list: List[torch.Tensor] = []

        for t in range(1, t_len):
            tr = t - 1
            k_t = k_all[:, t]  # [B, d_k]
            v_t = v_all[:, t]  # [B, d_v]
            a_t = alpha_raw_all[:, t]  # [B, 1] in [alpha_min, 1]
            b_t = beta_raw_all[:, t]  # [B, 1] in [0, beta_max]
            z_c = z_cand[:, tr]  # [B, d_z]
            el_t = e_law[:, tr].detach()  # [B]

            trig_1 = torch.zeros(bsz, device=device, dtype=torch.bool)
            trig_2 = torch.zeros(bsz, device=device, dtype=torch.bool)
            e2_eval_t = torch.zeros(bsz, device=device, dtype=torch.bool)
            z_flush_target = z_c

            if t == 1:
                # First transition initializes active rule and populates memory
                e_cur_t = el_t
                e2_t = el_t
                if self.use_cauchy:
                    de_cur = F.relu(e_cur_t - e_base)
                    w_cauchy = (c2 / (c2 + de_cur * de_cur)).clamp(min=0.0, max=1.0)
                else:
                    w_cauchy = torch.ones(bsz, device=device, dtype=dtype)
                flush_t = torch.zeros(bsz, device=device, dtype=torch.bool)
                alpha_eff = a_t
                beta_eff = torch.clamp(b_t, min=0.5) * w_cauchy.unsqueeze(-1)
                z_cur = z_c
                high_cur = torch.zeros(bsz, device=device, dtype=torch.bool)
            else:
                # Evaluate surprise under current active rule z_{t-1}
                with torch.no_grad():
                    e_cur_t = self.energy.energy_from_precomputed(
                        phi_all[:, tr], h_bar_slots[:, tr], z_cur, h_bar_prev=h_bar_prev[:, tr]
                    )
                e2_t = e_cur_t

                if self.use_cauchy:
                    de_cur = F.relu(e_cur_t - e_base)
                    w_cauchy = (c2 / (c2 + de_cur * de_cur)).clamp(min=0.0, max=1.0)
                else:
                    w_cauchy = torch.ones(bsz, device=device, dtype=dtype)

                high_cur = e_cur_t > tau_cur

                # Criterion (a): Optional boundary-aware 1-step lawful shift (catches WRAP->BOUNCE in 1 step)
                if self.use_elaw1:
                    trig_1 = high_cur & (el_t < tau_law)
                    if self.elaw1_boundary_only:
                        trig_1 = trig_1 & near_bnd[:, tr]

                # Criterion (b): True 2-step shared-latent consistency E_2step (replaces broken cos_v!)
                if self.use_e2step:
                    cand_2 = prev_high_cur & high_cur & has_prev_step & (~trig_1)
                    if cand_2.any():
                        idx = cand_2.nonzero(as_tuple=False).squeeze(-1)
                        e2_eval_t[idx] = True
                        phi_p = phi_all[idx, tr - 1 : tr + 1]
                        hb_p = h_bar_slots[idx, tr - 1 : tr + 1]
                        hbp_p = h_bar_prev[idx, tr - 1 : tr + 1]
                        z_i2 = 0.5 * (z_prop_all[idx, tr - 1] + z_prop_all[idx, tr])
                        z_2, e_2 = self.energy.infer_z_two_step(
                            phi_p,
                            hb_p,
                            hbp_p,
                            z_init=z_i2,
                            n_steps=self.n_law_steps,
                            lr=self.z_lr,
                            z_reg=self.z_reg,
                        )
                        e2_t = e2_t.clone()
                        e2_t[idx] = e_2
                        fired_2 = e_2 < tau_2step
                        trig_2[idx] = fired_2
                        if fired_2.any():
                            z_flush_target = z_flush_target.clone()
                            z_flush_target[idx[fired_2]] = z_2[fired_2].to(z_flush_target.dtype)

                flush_t = trig_1 | trig_2
                flush_f = flush_t.to(dtype).unsqueeze(-1)  # [B, 1]
                w_col = w_cauchy.unsqueeze(-1)

                # Smooth outlier freeze: w_t->0 => (alpha_def->1, beta_def->0) preserves S_{t-1} exactly;
                # w_t->1 => (alpha_def->a_t >= alpha_min, beta_def->b_t <= beta_max).
                # Flush overrides retention to 0.05 and write rate to 0.95 for instant shift adaptation!
                alpha_default = 1.0 - w_col * (1.0 - a_t)
                beta_default = b_t * w_col
                alpha_eff = torch.where(
                    flush_t.unsqueeze(-1), torch.full_like(a_t, 0.05), alpha_default
                )
                beta_eff = torch.where(
                    flush_t.unsqueeze(-1), torch.full_like(b_t, 0.95), beta_default
                )

                # Update active rule latent z_cur: jump to z_flush_target on flush, Cauchy-EMA otherwise
                eta_z = 0.25 * w_col
                z_ema = (1.0 - eta_z) * z_cur + eta_z * z_c
                z_cur = flush_f * z_flush_target + (1.0 - flush_f) * z_ema

            # Corrected Gated DeltaNet + Huber-Yaad update (unclipped on flush)
            s_pred = alpha_eff.unsqueeze(-1) * s_mat
            v_pred = torch.bmm(k_t.unsqueeze(1), s_pred).squeeze(1)
            r_t = v_t - v_pred
            r_clipped = huber_grad(r_t, delta=delta)
            r_eff = torch.where(flush_t.unsqueeze(-1), r_t, r_clipped)
            s_mat = s_pred + beta_eff.unsqueeze(-1) * torch.bmm(k_t.unsqueeze(2), r_eff.unsqueeze(1))

            # Reset persistence trackers after flush so we never double-flush
            prev_high_cur = high_cur & (~flush_t)
            has_prev_step = ~flush_t

            e_cur_list.append(e_cur_t.detach())
            e_2step_list.append(e2_t.detach())
            e2_eval_list.append(e2_eval_t.float())
            trig_elaw1_list.append(trig_1.float())
            trig_e2step_list.append(trig_2.float())
            flush_list.append(flush_t.float())
            w_list.append(w_cauchy.detach())
            alpha_eff_list.append(alpha_eff.detach().squeeze(-1))
            beta_eff_list.append(beta_eff.detach().squeeze(-1))
            z_hist.append(z_cur)
            mem_reads.append(torch.bmm(q_all[:, t], s_mat).reshape(bsz, self.mem_out_dim))

        m_seq = torch.stack(mem_reads, dim=1)  # [B, T, mem_out_dim]
        z_seq = torch.stack(z_hist, dim=1)  # [B, T, d_z]
        z_star = z_seq[:, 1:]  # [B, T-1, d_z]

        if z_override is not None:
            if z_override.ndim == 2:
                z_for_dec = z_override.unsqueeze(1).expand(bsz, t_len, self.d_z)
            elif z_override.shape[1] == t_tr:
                z_for_dec = torch.cat([z_override[:, :1], z_override], dim=1)
            else:
                z_for_dec = z_override[:, :t_len]
        else:
            z_for_dec = z_seq

        cond_seq = torch.cat([self.mem_norm(m_seq), self.z_norm(z_for_dec)], dim=-1)

        scan_diag: Dict[str, Any] = {
            "z_cur_seq": z_star.detach(),  # [B, T-1, d_z]
            "z_cand": z_cand.detach(),  # [B, T-1, d_z]
            "e_cur": torch.stack(e_cur_list, dim=1),  # [B, T-1]
            "e_law": e_law.detach(),  # [B, T-1]
            "e_2step": torch.stack(e_2step_list, dim=1),  # [B, T-1]
            "e2step_eval_mask": torch.stack(e2_eval_list, dim=1),  # [B, T-1]
            "trig_elaw1": torch.stack(trig_elaw1_list, dim=1),  # [B, T-1]
            "trig_e2step": torch.stack(trig_e2step_list, dim=1),  # [B, T-1]
            "near_boundary": near_bnd.float(),  # [B, T-1]
            "flush_mask": torch.stack(flush_list, dim=1),  # [B, T-1]
            "flush_rate": torch.stack(flush_list, dim=1).mean(),
            "w_cauchy": torch.stack(w_list, dim=1),  # [B, T-1]
            "alpha_eff": torch.stack(alpha_eff_list, dim=1),  # [B, T-1]
            "alpha_raw": alpha_raw_all[:, 1:, 0].detach(),  # [B, T-1]
            "beta_eff": torch.stack(beta_eff_list, dim=1),  # [B, T-1]
        }
        return (
            u_single,
            cond_seq,
            phi_all,
            h_bar_slots,
            h_bar_prev,
            z_cand,
            e_law,
            z_prop_all,
            scan_diag,
        )

    def decode_from_z(
        self,
        frames: torch.Tensor,
        z_override: torch.Tensor,
    ) -> torch.Tensor:
        """Decode copy_logits [B, T-1, L, L] with externally supplied z* (causal z*-swap)."""
        out = self.forward(frames, return_aux=False, z_override=z_override)
        return out["logits"]

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
        z_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        del context_len
        if self.training:
            self.update_ema()

        (
            u_single,
            cond_seq,
            phi_all,
            h_bar_slots,
            h_bar_prev,
            z_cand,
            e_law,
            z_prop_all,
            scan_diag,
        ) = self._run_v2_scan(frames, z_override=z_override)

        all_logits, h_dec = self.decoder(u_single, cond_seq)
        logits = all_logits[:, :-1]

        if self.training or return_aux:
            aux_raw, e_pos_mean, e_neg_mean = self.energy.compute_contrastive_aux_loss(
                frames=frames,
                target_frontend=self.target_frontend,
                u_single=u_single,
                phi_all=phi_all,
                h_bar_slots=h_bar_slots,
                h_bar_prev=h_bar_prev,
                z_cand=z_cand,
                e_law=e_law,
                z_prop=z_prop_all,
            )
            aux_loss = self.aux_weight * aux_raw
        else:
            aux_loss = logits.new_zeros(())
            e_pos_mean = e_law.detach().mean()
            e_neg_mean = logits.new_zeros(())

        diagnostics: Dict[str, Any] = {}
        if return_aux:
            diagnostics["z_star"] = scan_diag["z_cur_seq"]
            diagnostics["h_state"] = h_dec.detach()
            diagnostics["e_pos"] = e_pos_mean.detach()
            diagnostics["e_neg"] = e_neg_mean.detach()
            diagnostics.update(scan_diag)

        return {
            "logits": logits,
            "aux_loss": aux_loss,
            "diagnostics": diagnostics,
        }

    def _predict_next_logits_last(self, frames: torch.Tensor) -> torch.Tensor:
        u_single, cond_seq, *_ = self._run_v2_scan(frames)
        logits_last, _ = self.decoder(u_single[:, -1:], cond_seq[:, -1:])
        return logits_last[:, 0]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_dynamic_model(
    name: str,
    frontend_mode: str = "hard",
    d_model: int = 96,
    **kwargs: Any,
) -> _BaseDynamicDynStringModel:
    """Build one of the dynamic memory / JEPA-EBM / hybrid models.

    Supported names: ["M2a", "M2b", "M2b-floor", "M2b-resgate", "M3", "M3-Amort", "M4-EYaad", "M4-EYaad-v2"].
    """
    key = name.strip()
    if key == "M2a":
        return M2aGatedDeltaNet(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    if key == "M2b":
        return M2bHuberYaad(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    if key in ("M2b-floor", "M2b_floor"):
        kwargs.setdefault("alpha_min", 0.5)
        return M2bHuberYaad(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    if key in ("M2b-resgate", "M2b_resgate"):
        return M2bResGate(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    if key == "M3":
        return M3CometJEPAEBM(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    if key == "M3-Amort":
        kwargs.setdefault("n_inf_steps", 0)
        kwargs.setdefault("use_rerank", False)
        return M3CometJEPAEBM(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    if key in ("M4-EYaad", "M4", "E-Yaad"):
        return M4EYaadHybrid(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    if key in ("M4-EYaad-v2", "M4-v2", "M4EYaadV2"):
        return M4EYaadV2(frontend_mode=frontend_mode, d_model=d_model, **kwargs)
    raise ValueError(
        f"Unknown dynamic model {name!r}. Expected one of "
        "['M2a', 'M2b', 'M2b-floor', 'M2b-resgate', 'M3', 'M3-Amort', 'M4-EYaad', 'M4-EYaad-v2']."
    )
