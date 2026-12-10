"""Static Bitter-Lesson Ladder models and shared symbol-agnostic utilities for DynString-100.

Exports:
- Constants: VOCAB_SIZE
- Losses & Copy/Pointer Decoding:
    marginalized_copy_loss, vocab_loss, copy_predict_probs, copy_predict_tokens
- Shared Relational / Pointer / Backbone Components (reused by models_dynamic.py):
    make_frozen_unit_embeddings, apply_rope_1d, AdjacentRelationalFrontend,
    CopyPointerHead, AxialTransformerBlock, CausalSpatiotemporalBackbone
- Static Models:
    M0aVocabTransformer, M0bFrozenPointerTransformer, M0cBoixAdseraTransformer,
    M1SoftAbstractor, M1HardRelational
- Factory:
    build_static_model, count_parameters
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE: int = 64

__all__ = [
    "VOCAB_SIZE",
    "marginalized_copy_loss",
    "vocab_loss",
    "copy_predict_probs",
    "copy_predict_tokens",
    "make_frozen_unit_embeddings",
    "apply_rope_1d",
    "AdjacentRelationalFrontend",
    "CopyPointerHead",
    "AxialTransformerBlock",
    "CausalSpatiotemporalBackbone",
    "M0aVocabTransformer",
    "M0bFrozenPointerTransformer",
    "M0cBoixAdseraTransformer",
    "M1SoftAbstractor",
    "M1HardRelational",
    "build_static_model",
    "count_parameters",
]


# ---------------------------------------------------------------------------
# Symbol-Agnostic Copy/Pointer Loss & Decoding Utilities
# ---------------------------------------------------------------------------


def marginalized_copy_loss(
    copy_logits: torch.Tensor,
    frames: torch.Tensor,
    start_t: int = 0,
) -> torch.Tensor:
    """Exact marginalized negative log-likelihood over all valid source cells.

    For each target cell (b, t, i) predicting frames[b, t+1, i] from frames[b, t, :]:
        P(s_{t+1}[i] | s_t) = sum_{j : s_t[j] == s_{t+1}[i]} softmax(copy_logits[b, t, i, :])[j]
    Computed in log-space via numerically stable logsumexp so both sparse (w=1)
    and balanced (w=50) blocks have exact, ambiguity-free gradients.

    Args:
        copy_logits: FloatTensor[B, T-1, L, L]
        frames: LongTensor[B, T, L]
        start_t: First transition index t to include in loss (0 <= start_t < T-1).
                 Transition t predicts frames[:, t+1] from frames[:, t].

    Returns:
        Scalar mean NLL loss tensor.
    """
    if copy_logits.ndim != 4:
        raise ValueError(f"Expected copy_logits [B, T-1, L, L], got {tuple(copy_logits.shape)}")
    if frames.ndim != 3:
        raise ValueError(f"Expected frames [B, T, L], got {tuple(frames.shape)}")

    t_steps = copy_logits.shape[1]
    if start_t < 0 or start_t >= t_steps:
        raise ValueError(f"start_t={start_t} out of bounds for T-1={t_steps}")

    logits_slice = copy_logits[:, start_t:].float()  # [B, T_eff, L, L]
    src = frames[:, start_t : start_t + logits_slice.shape[1]]  # [B, T_eff, L]
    tgt = frames[:, start_t + 1 : start_t + 1 + logits_slice.shape[1]]  # [B, T_eff, L]

    # valid[b, t, i, j] is True iff frames[b, t, j] == frames[b, t+1, i]
    valid = tgt.unsqueeze(-1) == src.unsqueeze(-2)  # [B, T_eff, L, L]
    has_valid = valid.any(dim=-1)  # [B, T_eff, L]

    log_probs = F.log_softmax(logits_slice, dim=-1)
    # Use finite -1e9 mask (MPS-safe in backward; exp(-1e9) == 0 in fp32).
    masked_lp = log_probs.masked_fill(~valid, -1e9)
    marginal_log_p = torch.logsumexp(masked_lp, dim=-1)  # [B, T_eff, L]
    nll = -marginal_log_p

    valid_f = has_valid.to(nll.dtype)
    denom = valid_f.sum().clamp(min=1.0)
    return (nll * valid_f).sum() / denom


def vocab_loss(
    vocab_logits: torch.Tensor,
    frames: torch.Tensor,
    start_t: int = 0,
) -> torch.Tensor:
    """Standard cross-entropy loss for fixed-vocabulary models (M0a).

    Args:
        vocab_logits: FloatTensor[B, T-1, L, vocab_size]
        frames: LongTensor[B, T, L]
        start_t: First transition index t to include in loss.
    """
    logits_slice = vocab_logits[:, start_t:].float()
    tgt = frames[:, start_t + 1 : start_t + 1 + logits_slice.shape[1]]
    return F.cross_entropy(logits_slice.reshape(-1, logits_slice.shape[-1]), tgt.reshape(-1))


def copy_predict_probs(
    copy_logits: torch.Tensor,
    frames_t: torch.Tensor,
    vocab_size: int = VOCAB_SIZE,
) -> torch.Tensor:
    """Scatter copy-pointer probabilities onto symbol identities at frame t.

    Supports both single-step inputs:
        copy_logits: [B, L, L], frames_t: [B, L] -> returns [B, L, vocab_size]
    and multi-step sequence inputs:
        copy_logits: [B, T_s, L, L], frames_t: [B, T_s, L] -> returns [B, T_s, L, vocab_size]
    """
    probs_j = F.softmax(copy_logits.float(), dim=-1)  # [..., L_tgt, L_src]
    l_tgt = copy_logits.shape[-2]
    l_src = copy_logits.shape[-1]
    lead_shape = copy_logits.shape[:-2]

    if frames_t.shape != (*lead_shape, l_src):
        raise ValueError(
            f"Shape mismatch: copy_logits={tuple(copy_logits.shape)}, "
            f"frames_t={tuple(frames_t.shape)}"
        )

    # Flatten to 2D for universally fast, MPS-safe scatter_add_.
    idx = frames_t.long().unsqueeze(-2).expand(*lead_shape, l_tgt, l_src)
    idx_flat = idx.reshape(-1, l_src)
    probs_flat = probs_j.reshape(-1, l_src)

    out_flat = torch.zeros(
        (idx_flat.shape[0], vocab_size),
        device=copy_logits.device,
        dtype=probs_j.dtype,
    )
    out_flat.scatter_add_(1, idx_flat, probs_flat)
    return out_flat.reshape(*lead_shape, l_tgt, vocab_size)


def copy_predict_tokens(
    copy_logits: torch.Tensor,
    frames_t: torch.Tensor,
    vocab_size: int = VOCAB_SIZE,
) -> torch.Tensor:
    """Predict next-frame symbol IDs by maximizing marginalized symbol probability.

    Supports [B, L, L] + [B, L] -> [B, L] and [B, T_s, L, L] + [B, T_s, L] -> [B, T_s, L].
    """
    symbol_probs = copy_predict_probs(copy_logits, frames_t, vocab_size=vocab_size)
    return symbol_probs.argmax(dim=-1)


# ---------------------------------------------------------------------------
# Geometry, Frozen Unit-Sphere Embeddings, and 1D RoPE (MPS-safe real ops)
# ---------------------------------------------------------------------------


def make_frozen_unit_embeddings(
    vocab_size: int = VOCAB_SIZE,
    d_emb: int = 64,
    seed: int = 1337,
) -> torch.Tensor:
    """Create deterministic frozen isotropic unit-sphere embeddings [vocab_size, d_emb]."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn((vocab_size, d_emb), generator=gen, dtype=torch.float32)
    return F.normalize(raw, p=2, dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).reshape_as(x)


def apply_rope_1d(
    x: torch.Tensor,
    positions: torch.Tensor,
    base: float = 500.0,
) -> torch.Tensor:
    """Apply real-valued 1D Rotary Position Embedding (MPS-safe, no complex64).

    Args:
        x: FloatTensor[..., N, d_head] with even d_head.
        positions: FloatTensor[N] of 1D coordinates.
        base: Geometric frequency base.
    """
    d_head = x.shape[-1]
    if d_head % 2 != 0:
        raise ValueError(f"RoPE requires even head dimension, got {d_head}")

    half = d_head // 2
    idx = torch.arange(0, half, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (idx / float(half)))  # [half]

    angles = positions.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cos(angles).repeat_interleave(2, dim=-1).to(x.dtype)  # [N, d_head]
    sin = torch.sin(angles).repeat_interleave(2, dim=-1).to(x.dtype)  # [N, d_head]

    # Broadcast over leading batch/head dims
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return (x * cos) + (_rotate_half(x) * sin)


def _boundary_features(length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Length-invariant local boundary features [L, 4]."""
    pos = torch.arange(length, device=device, dtype=torch.float32)
    dist_left = pos
    dist_right = float(length - 1) - pos
    is_left = (pos == 0).float()
    is_right = (pos == (length - 1)).float()
    prox_left = torch.exp(-dist_left / 4.0)
    prox_right = torch.exp(-dist_right / 4.0)
    return torch.stack([is_left, is_right, prox_left, prox_right], dim=-1).to(dtype)


# ---------------------------------------------------------------------------
# Shared O(T L^2) Adjacent-Frame Relational Frontend
# ---------------------------------------------------------------------------


class AdjacentRelationalFrontend(nn.Module):
    """O(T L^2) adjacent-frame symbol-invariant relational frontend.

    Supports two modes for Bitter-Lesson ladder parity:
      - mode="hard": Exact within-frame equality I[s_t[i] == s_t[j]] and
        cross-frame equality I[s_t[i] == s_{t-1}[j]] (exact S_|Sigma| symmetry oracle).
      - mode="soft": Abstractor / Relational Cross-Attention (Altabaa et al., ICLR 2024)
        using frozen isotropic unit-sphere token embeddings + learned soft bilinear
        similarity (NO hardcoded ==) over translation-equivariant abstract relational
        basis vectors S(i - j).

    Outputs h: FloatTensor[B, T, L, d_model] for arbitrary spatial length L.
    """

    # Relative basis constants
    _FREQS: Tuple[float, ...] = (0.05, 0.15, 0.40, 1.00)
    _RBF_CENTERS: Tuple[float, ...] = (-7.0, -5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 7.0)
    _RBF_SIGMA: float = 0.85

    def __init__(
        self,
        d_model: int = 96,
        mode: str = "hard",
        vocab_size: int = VOCAB_SIZE,
        d_emb: int = 64,
        d_rk: int = 16,
    ) -> None:
        super().__init__()
        if mode not in ("hard", "soft"):
            raise ValueError(f"AdjacentRelationalFrontend mode must be 'hard' or 'soft', got {mode!r}")

        self.d_model = d_model
        self.mode = mode
        self.vocab_size = vocab_size
        self.d_emb = d_emb
        self.d_rk = d_rk

        # Non-persistent per-(L, device, dtype) cache so checkpoints load at any L.
        self._basis_cache: Dict[Tuple[int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

        if mode == "soft":
            self.register_buffer(
                "token_emb",
                make_frozen_unit_embeddings(vocab_size=vocab_size, d_emb=d_emb, seed=1337),
            )
            # Learned soft similarity parameters (no hardcoded ==):
            # sim(x_i, x_j) = gamma * (x_i^T x_j) + (W_q x_i)^T (W_k x_j) / sqrt(d_rk) + bias
            self.w_q = nn.Linear(d_emb, d_rk, bias=False)
            self.w_k = nn.Linear(d_emb, d_rk, bias=False)
            nn.init.normal_(self.w_q.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.w_k.weight, mean=0.0, std=0.02)

            self.gamma_same = nn.Parameter(torch.tensor(4.0))
            self.bias_same = nn.Parameter(torch.tensor(-2.0))
            self.gamma_prev = nn.Parameter(torch.tensor(4.0))
            self.bias_prev = nn.Parameter(torch.tensor(-2.0))

            # Learned RCA softmax temperature for global abstract-symbol cross-attention
            self.rca_temp_same = nn.Parameter(torch.tensor(4.0))
            self.rca_temp_prev = nn.Parameter(torch.tensor(4.0))

        # Feature dimension:
        # Global basis: 4*2 (lin sin/cos) + 4*2 (circ sin/cos) + 2 (clamped disp) + 1 (wrap flag) = 19
        # Local basis:  11 (lin RBF) + 11 (circ RBF) = 22
        # Same + Prev:  2 * (19 + 22) = 82
        # Scalars:      self_prev_match(1) + density_same(1) + density_prev(1) + has_prev(1) = 4
        # Boundary:     4
        # Total = 90
        self.c_global = 4 * len(self._FREQS) + 3
        self.c_local = 2 * len(self._RBF_CENTERS)
        in_dim = 2 * (self.c_global + self.c_local) + 4 + 4

        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def _get_rel_bases(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build/cache [L, L, C_global] and [L, L, C_local] translation-equivariant bases."""
        key = (length, str(device), dtype)
        cached = self._basis_cache.get(key)
        if cached is not None:
            return cached

        idx = torch.arange(length, device=device, dtype=torch.float32)
        delta_lin = idx.unsqueeze(1) - idx.unsqueeze(0)  # [L, L] = i - j
        half = float(length // 2)
        delta_circ = torch.remainder(delta_lin + half, float(length)) - half  # [L, L]

        # Global smooth basis (for normalized attention / displacement readout)
        g_feats = []
        for w in self._FREQS:
            g_feats.append(torch.sin(w * delta_lin))
            g_feats.append(torch.cos(w * delta_lin))
            g_feats.append(torch.sin(w * delta_circ))
            g_feats.append(torch.cos(w * delta_circ))
        g_feats.append(torch.clamp(delta_lin / 10.0, -1.0, 1.0))
        g_feats.append(torch.clamp(delta_circ / 10.0, -1.0, 1.0))
        g_feats.append((delta_lin != delta_circ).float())
        b_global = torch.stack(g_feats, dim=-1).to(dtype)  # [L, L, C_global]

        # Local overlapping RBF basis (constant interior normalization -> length-invariant)
        centers = torch.tensor(self._RBF_CENTERS, device=device, dtype=torch.float32)
        sigma = self._RBF_SIGMA
        z_norm = math.sqrt(2.0 * math.pi) * sigma
        rbf_lin = torch.exp(-0.5 * ((delta_lin.unsqueeze(-1) - centers) / sigma) ** 2) / z_norm
        rbf_circ = torch.exp(-0.5 * ((delta_circ.unsqueeze(-1) - centers) / sigma) ** 2) / z_norm
        b_local = torch.cat([rbf_lin, rbf_circ], dim=-1).to(dtype)  # [L, L, C_local]

        # Keep cache bounded across length sweeps
        if len(self._basis_cache) > 16:
            self._basis_cache.clear()
        self._basis_cache[key] = (b_global, b_local)
        return b_global, b_local

    @staticmethod
    def _pool_with_basis(mat: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """Compute out[b, t, i, c] = sum_j mat[b, t, i, j] * basis[i, j, c] via batched GEMM.

        Zero [B, T, L, L, C] allocation; purely O(B*T*L*L*C) Metal/MPS bmm.
        """
        bsz, t_len, length, _ = mat.shape
        c_dim = basis.shape[-1]
        # [B, T, L_i, L_j] -> [L_i, B*T, L_j]
        mat_perm = mat.permute(2, 0, 1, 3).reshape(length, bsz * t_len, length)
        # [L_i, B*T, L_j] @ [L_i, L_j, C] -> [L_i, B*T, C]
        out = torch.bmm(mat_perm, basis)
        return out.reshape(length, bsz, t_len, c_dim).permute(1, 2, 0, 3).contiguous()

    def _compute_relations(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (E_same, E_prev, A_same, A_prev), each [B, T, L, L]."""
        frames_prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=1)  # [B, T, L]

        if self.mode == "hard":
            e_same = (frames.unsqueeze(-1) == frames.unsqueeze(-2)).float()
            e_prev = (frames.unsqueeze(-1) == frames_prev.unsqueeze(-2)).float()
            a_same = e_same / (e_same.sum(dim=-1, keepdim=True) + 1e-6)
            a_prev = e_prev / (e_prev.sum(dim=-1, keepdim=True) + 1e-6)
            return e_same, e_prev, a_same, a_prev

        # mode == "soft": Abstractor / Relational Cross-Attention (Altabaa et al., ICLR 2024)
        x = F.embedding(frames.long(), self.token_emb)  # [B, T, L, d_emb]
        x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)

        dot_same = torch.matmul(x, x.transpose(-1, -2))  # [B, T, L, L]
        dot_prev = torch.matmul(x, x_prev.transpose(-1, -2))

        qx = self.w_q(x)
        kx = self.w_k(x)
        kx_prev = torch.cat([kx[:, :1], kx[:, :-1]], dim=1)
        scale = 1.0 / math.sqrt(float(self.d_rk))
        bilin_same = torch.matmul(qx, kx.transpose(-1, -2)) * scale
        bilin_prev = torch.matmul(qx, kx_prev.transpose(-1, -2)) * scale

        sim_same = self.gamma_same * dot_same + bilin_same + self.bias_same
        sim_prev = self.gamma_prev * dot_prev + bilin_prev + self.bias_prev
        e_same = torch.sigmoid(sim_same)
        e_prev = torch.sigmoid(sim_prev)

        # RCA softmax relational attention over abstract spatial basis S(i - j)
        a_same = F.softmax(self.rca_temp_same * dot_same + bilin_same, dim=-1)
        a_prev = F.softmax(self.rca_temp_prev * dot_prev + bilin_prev, dim=-1)
        return e_same, e_prev, a_same, a_prev

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode frames [B, T, L] into relational embeddings [B, T, L, d_model]."""
        bsz, t_len, length = frames.shape
        e_same, e_prev, a_same, a_prev = self._compute_relations(frames)
        dtype = e_same.dtype
        device = e_same.device

        b_global, b_local = self._get_rel_bases(length, device=device, dtype=dtype)

        f_glob_same = self._pool_with_basis(a_same, b_global)  # [B, T, L, C_global]
        f_glob_prev = self._pool_with_basis(a_prev, b_global)
        f_loc_same = self._pool_with_basis(e_same, b_local)  # [B, T, L, C_local]
        f_loc_prev = self._pool_with_basis(e_prev, b_local)

        # Diagonal self-match across adjacent frames: e_prev[:, :, i, i]
        diag_idx = torch.arange(length, device=device)
        self_prev = e_prev[:, :, diag_idx, diag_idx].unsqueeze(-1)  # [B, T, L, 1]
        dens_same = e_same.mean(dim=-1, keepdim=True)  # [B, T, L, 1]
        dens_prev = e_prev.mean(dim=-1, keepdim=True)  # [B, T, L, 1]

        has_prev = torch.ones((bsz, t_len, length, 1), device=device, dtype=dtype)
        has_prev[:, 0] = 0.0

        bnd = _boundary_features(length, device=device, dtype=dtype)  # [L, 4]
        bnd = bnd.view(1, 1, length, 4).expand(bsz, t_len, length, 4)

        feats = torch.cat(
            [
                f_glob_same,
                f_glob_prev,
                f_loc_same,
                f_loc_prev,
                self_prev,
                dens_same,
                dens_prev,
                has_prev,
                bnd,
            ],
            dim=-1,
        )
        return self.proj(feats)


# ---------------------------------------------------------------------------
# Shared Translation-Equivariant Copy/Pointer Head
# ---------------------------------------------------------------------------


class CopyPointerHead(nn.Module):
    """Multi-head RoPE bilinear pointer head producing copy logits [..., L, L].

    Half the heads use linear 1D RoPE (exact translation equivariance for MOVE,
    HOP, BOUNCE, STOP) and half use exact circular-offset RoPE via a 3-shift trick
    (length-invariant WRAP at arbitrary L=50, 100, 150, 200 without LxLxd memory).
    Accepts 4D [B, T_s, L, d_model] or 3D [B, L, d_model] inputs, and optional
    separate key representation h_k for dynamic-memory/EBM conditioning.
    """

    def __init__(self, d_model: int = 96, n_heads: int = 4) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        d_head = d_model // n_heads
        if d_head % 2 != 0:
            raise ValueError(f"d_head={d_head} must be even for RoPE")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.n_lin = n_heads // 2
        self.n_circ = n_heads - self.n_lin

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_k = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.head_mix = nn.Linear(d_model, n_heads)
        self.stay_gate = nn.Linear(d_model, 1)
        self.log_scale = nn.Parameter(torch.tensor(0.0))

        self._circ_mask_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_circ_masks(self, length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (length, str(device))
        cached = self._circ_mask_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(length, device=device, dtype=torch.float32)
        delta_lin = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        half = float(length) / 2.0
        use_plus = delta_lin > half
        use_minus = delta_lin < -half
        if len(self._circ_mask_cache) > 16:
            self._circ_mask_cache.clear()
        self._circ_mask_cache[key] = (use_plus, use_minus)
        return use_plus, use_minus

    def forward(
        self,
        h_q: torch.Tensor,
        h_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute copy logits [B, (T_s,) L, L] where [..., i, j] scores copying j -> i."""
        squeeze_t = False
        if h_q.ndim == 3:
            h_q = h_q.unsqueeze(1)
            if h_k is not None:
                h_k = h_k.unsqueeze(1)
            squeeze_t = True
        elif h_q.ndim != 4:
            raise ValueError(f"CopyPointerHead expects 3D or 4D input, got {tuple(h_q.shape)}")

        if h_k is None:
            h_k = h_q

        bsz, t_len, length, _ = h_q.shape
        device = h_q.device

        hq_n = self.norm_q(h_q)
        hk_n = self.norm_k(h_k)

        q = self.w_q(hq_n).view(bsz, t_len, length, self.n_heads, self.d_head).transpose(2, 3)
        k = self.w_k(hk_n).view(bsz, t_len, length, self.n_heads, self.d_head).transpose(2, 3)
        # q, k: [B, T, H, L, d_head]

        pos = torch.arange(length, device=device, dtype=torch.float32)
        scale = 1.0 / math.sqrt(float(self.d_head))
        head_scores = []

        if self.n_lin > 0:
            q_lin = apply_rope_1d(q[:, :, : self.n_lin], pos, base=500.0)
            k_lin = apply_rope_1d(k[:, :, : self.n_lin], pos, base=500.0)
            s_lin = torch.matmul(q_lin, k_lin.transpose(-1, -2)) * scale  # [B, T, H_lin, L, L]
            head_scores.append(s_lin)

        if self.n_circ > 0:
            qc_raw = q[:, :, self.n_lin :]
            kc_raw = k[:, :, self.n_lin :]
            qc = apply_rope_1d(qc_raw, pos, base=500.0)
            kc_0 = apply_rope_1d(kc_raw, pos, base=500.0)
            kc_plus = apply_rope_1d(kc_raw, pos + float(length), base=500.0)
            kc_minus = apply_rope_1d(kc_raw, pos - float(length), base=500.0)

            s_0 = torch.matmul(qc, kc_0.transpose(-1, -2)) * scale
            s_plus = torch.matmul(qc, kc_plus.transpose(-1, -2)) * scale
            s_minus = torch.matmul(qc, kc_minus.transpose(-1, -2)) * scale

            use_plus, use_minus = self._get_circ_masks(length, device=device)
            s_circ = torch.where(use_plus, s_plus, torch.where(use_minus, s_minus, s_0))
            head_scores.append(s_circ)

        scores = torch.cat(head_scores, dim=2)  # [B, T, H, L, L]

        # Context-conditioned head mixture per target cell i
        weights = F.softmax(self.head_mix(hq_n), dim=-1)  # [B, T, L, H]
        weights = weights.permute(0, 1, 3, 2).unsqueeze(-1)  # [B, T, H, L, 1]
        logit_scale = torch.exp(self.log_scale.clamp(-2.0, 3.0))
        logits = (scores * weights).sum(dim=2) * logit_scale  # [B, T, L, L]

        # Context-gated stay-in-place diagonal bias (length-invariant, symbol-agnostic)
        stay = self.stay_gate(hq_n)  # [B, T, L, 1]
        eye = torch.eye(length, device=device, dtype=logits.dtype).view(1, 1, length, length)
        logits = logits + stay * eye

        if squeeze_t:
            logits = logits.squeeze(1)
        return logits


# ---------------------------------------------------------------------------
# Factorized Axial Spatiotemporal Transformer Backbone (Causal Temporal -> Spatial)
# ---------------------------------------------------------------------------


class _MultiHeadRoPEAttention(nn.Module):
    """Multi-head self-attention with 1D RoPE and optional Boix-Adsera 2-param template."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rope_base: float,
        causal: bool = False,
        dropout: float = 0.0,
        boix_adsera: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.rope_base = rope_base
        self.causal = causal
        self.boix_adsera = boix_adsera

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        if boix_adsera:
            # Boix-Adsera et al. (ICLR 2024): 2 trainable diagonal/identity scalar params per head.
            # Initialized to 0 so M0c starts identically to M0b and must learn symbol matching.
            self.id_emb_scale = nn.Parameter(torch.zeros(n_heads))
            self.id_hid_scale = nn.Parameter(torch.zeros(n_heads))

    def forward(
        self,
        x: torch.Tensor,
        raw_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run attention on x: [N_batch, Seq, d_model], optional raw_emb: [N_batch, Seq, d_emb]."""
        nb, seq_len, _ = x.shape
        device = x.device

        qkv = self.qkv(x).view(nb, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [nb, H, Seq, d_head]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        q = apply_rope_1d(q, pos, base=self.rope_base)
        k = apply_rope_1d(k, pos, base=self.rope_base)

        attn_logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_head))

        if self.boix_adsera:
            if raw_emb is not None:
                # raw_emb already unit-norm -> dot product in [-1, 1]
                emb_sim = torch.matmul(raw_emb, raw_emb.transpose(-1, -2)).unsqueeze(1)  # [nb, 1, S, S]
                attn_logits = attn_logits + self.id_emb_scale.view(1, self.n_heads, 1, 1) * emb_sim
            x_u = F.normalize(x, p=2, dim=-1)
            hid_sim = torch.matmul(x_u, x_u.transpose(-1, -2)).unsqueeze(1)
            attn_logits = attn_logits + self.id_hid_scale.view(1, self.n_heads, 1, 1) * hid_sim

        if self.causal:
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
                diagonal=1,
            )
            attn_logits = attn_logits.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), -1e9)

        attn_probs = F.softmax(attn_logits, dim=-1)
        attn_probs = self.dropout(attn_probs)
        out = torch.matmul(attn_probs, v)  # [nb, H, Seq, d_head]
        out = out.transpose(1, 2).contiguous().view(nb, seq_len, self.d_model)
        return self.out_proj(out)


class AxialTransformerBlock(nn.Module):
    """Pre-LN Axial Spatiotemporal Transformer block: Causal Temporal -> Spatial -> FFN.

    Strictly causal: output at frame t depends ONLY on frames 0..t.
    """

    def __init__(
        self,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.0,
        boix_adsera: bool = False,
    ) -> None:
        super().__init__()
        self.norm_t = nn.LayerNorm(d_model)
        self.attn_t = _MultiHeadRoPEAttention(
            d_model=d_model,
            n_heads=n_heads,
            rope_base=100.0,
            causal=True,
            dropout=dropout,
            boix_adsera=boix_adsera,
        )
        self.norm_s = nn.LayerNorm(d_model)
        self.attn_s = _MultiHeadRoPEAttention(
            d_model=d_model,
            n_heads=n_heads,
            rope_base=500.0,
            causal=False,
            dropout=dropout,
            boix_adsera=boix_adsera,
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        raw_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process h: [B, T, L, d_model] (and optional raw_emb: [B, T, L, d_emb])."""
        bsz, t_len, length, d_model = h.shape

        # 1. Causal Temporal Attention per spatial position i: [B*L, T, d_model]
        ht_in = self.norm_t(h).permute(0, 2, 1, 3).reshape(bsz * length, t_len, d_model)
        emb_t = (
            raw_emb.permute(0, 2, 1, 3).reshape(bsz * length, t_len, raw_emb.shape[-1])
            if raw_emb is not None
            else None
        )
        ht_out = self.attn_t(ht_in, raw_emb=emb_t)
        h = h + ht_out.reshape(bsz, length, t_len, d_model).permute(0, 2, 1, 3)

        # 2. Spatial Attention within each frame t: [B*T, L, d_model]
        hs_in = self.norm_s(h).reshape(bsz * t_len, length, d_model)
        emb_s = (
            raw_emb.reshape(bsz * t_len, length, raw_emb.shape[-1])
            if raw_emb is not None
            else None
        )
        hs_out = self.attn_s(hs_in, raw_emb=emb_s)
        h = h + hs_out.reshape(bsz, t_len, length, d_model)

        # 3. Pointwise FFN
        h = h + self.ffn(self.norm_ff(h))
        return h


class CausalSpatiotemporalBackbone(nn.Module):
    """Stack of AxialTransformerBlocks with final LayerNorm."""

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.0,
        boix_adsera: bool = False,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                AxialTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    boix_adsera=boix_adsera,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        h: torch.Tensor,
        raw_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h, raw_emb=raw_emb)
        return self.final_norm(h)


# ---------------------------------------------------------------------------
# Base Class & The 5 Static Bitter-Lesson Ladder Models
# ---------------------------------------------------------------------------


class _BaseStaticDynStringModel(nn.Module):
    """Common interface for DynString-100 static models."""

    output_mode: str = "copy"

    def __init__(self, d_model: int = 96, vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

    def _encode_and_predict_all(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (all_logits, h_state) for every frame t in 0..T-1."""
        raise NotImplementedError

    def forward(
        self,
        frames: torch.Tensor,
        context_len: int = 8,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        """Causal next-frame prediction on frames: LongTensor[B, T, L].

        Returns:
            {
                "logits": FloatTensor[B, T-1, L, V] (M0a) or [B, T-1, L, L] (copy models),
                "aux_loss": scalar zero tensor,
                "diagnostics": dict (empty unless return_aux=True),
            }
        """
        del context_len  # Static causal models condition on full prefix 0..t
        all_logits, h_state = self._encode_and_predict_all(frames)
        logits = all_logits[:, :-1]
        aux_loss = logits.new_zeros(())
        diagnostics: Dict[str, Any] = {}
        if return_aux:
            diagnostics["h_state"] = h_state.detach()
        return {
            "logits": logits,
            "aux_loss": aux_loss,
            "diagnostics": diagnostics,
        }

    @torch.no_grad()
    def rollout(self, frames_ctx: torch.Tensor, steps: int) -> torch.Tensor:
        """Autoregressively roll out `steps` future frames from frames_ctx [B, K, L].

        Returns:
            LongTensor[B, steps, L]
        """
        cur = frames_ctx.long()
        preds = []
        for _ in range(steps):
            all_logits, _ = self._encode_and_predict_all(cur)
            last_logits = all_logits[:, -1]  # [B, L, V] or [B, L, L]
            if self.output_mode == "vocab":
                next_frame = last_logits.argmax(dim=-1)
            else:
                next_frame = copy_predict_tokens(
                    last_logits, cur[:, -1], vocab_size=self.vocab_size
                )
            preds.append(next_frame)
            cur = torch.cat([cur, next_frame.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


class M0aVocabTransformer(_BaseStaticDynStringModel):
    """M0a: Causal spatiotemporal Transformer + fixed-vocab linear head (negative control)."""

    output_mode: str = "vocab"

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        vocab_size: int = VOCAB_SIZE,
        d_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(d_model=d_model, vocab_size=vocab_size)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.in_proj = nn.Linear(d_model + 4, d_model)
        self.backbone = CausalSpatiotemporalBackbone(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            boix_adsera=False,
        )
        self.vocab_head = nn.Linear(d_model, vocab_size)

    def _encode_and_predict_all(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, t_len, length = frames.shape
        x = self.tok_emb(frames.long())  # [B, T, L, d_model]
        bnd = _boundary_features(length, device=x.device, dtype=x.dtype)
        bnd = bnd.view(1, 1, length, 4).expand(bsz, t_len, length, 4)
        h = self.in_proj(torch.cat([x, bnd], dim=-1))
        h = self.backbone(h)
        logits = self.vocab_head(h)  # [B, T, L, vocab_size]
        return logits, h


class M0bFrozenPointerTransformer(_BaseStaticDynStringModel):
    """M0b: Causal Transformer + frozen isotropic unit-sphere embeddings + CopyPointerHead."""

    output_mode: str = "copy"

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        vocab_size: int = VOCAB_SIZE,
        d_emb: int = 64,
        d_ff: int = 256,
        dropout: float = 0.0,
        boix_adsera: bool = False,
    ) -> None:
        super().__init__(d_model=d_model, vocab_size=vocab_size)
        self.d_emb = d_emb
        self.register_buffer(
            "token_emb",
            make_frozen_unit_embeddings(vocab_size=vocab_size, d_emb=d_emb, seed=1337),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(d_emb + 4, d_model),
            nn.LayerNorm(d_model),
        )
        self.backbone = CausalSpatiotemporalBackbone(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            boix_adsera=boix_adsera,
        )
        self.pointer_head = CopyPointerHead(d_model=d_model, n_heads=n_heads)
        self._pass_raw_emb = boix_adsera

    def _encode_and_predict_all(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, t_len, length = frames.shape
        raw_emb = F.embedding(frames.long(), self.token_emb)  # [B, T, L, d_emb]
        bnd = _boundary_features(length, device=raw_emb.device, dtype=raw_emb.dtype)
        bnd = bnd.view(1, 1, length, 4).expand(bsz, t_len, length, 4)
        h = self.in_proj(torch.cat([raw_emb, bnd], dim=-1))
        h = self.backbone(h, raw_emb=raw_emb if self._pass_raw_emb else None)
        logits = self.pointer_head(h)  # [B, T, L, L]
        return logits, h


class M0cBoixAdseraTransformer(M0bFrozenPointerTransformer):
    """M0c: M0b + Boix-Adsera (ICLR 2024) 2 trainable diagonal/identity scalars per head."""

    output_mode: str = "copy"

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        vocab_size: int = VOCAB_SIZE,
        d_emb: int = 64,
        d_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            vocab_size=vocab_size,
            d_emb=d_emb,
            d_ff=d_ff,
            dropout=dropout,
            boix_adsera=True,
        )


class _RelationalStaticTransformer(_BaseStaticDynStringModel):
    """Shared base for M1-Soft (Abstractor/RCA) and M1-Hard (exact-symmetry oracle)."""

    output_mode: str = "copy"

    def __init__(
        self,
        frontend_mode: str,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        vocab_size: int = VOCAB_SIZE,
        d_emb: int = 64,
        d_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(d_model=d_model, vocab_size=vocab_size)
        self.frontend_mode = frontend_mode
        self.frontend = AdjacentRelationalFrontend(
            d_model=d_model,
            mode=frontend_mode,
            vocab_size=vocab_size,
            d_emb=d_emb,
        )
        self.backbone = CausalSpatiotemporalBackbone(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            boix_adsera=False,
        )
        self.pointer_head = CopyPointerHead(d_model=d_model, n_heads=n_heads)

    def _encode_and_predict_all(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.frontend(frames)
        h = self.backbone(h)
        logits = self.pointer_head(h)  # [B, T, L, L]
        return logits, h


class M1SoftAbstractor(_RelationalStaticTransformer):
    """M1-Soft: Abstractor / RCA soft relational frontend + causal backbone + pointer head."""

    output_mode: str = "copy"

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        vocab_size: int = VOCAB_SIZE,
        d_emb: int = 64,
        d_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            frontend_mode="soft",
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            vocab_size=vocab_size,
            d_emb=d_emb,
            d_ff=d_ff,
            dropout=dropout,
        )


class M1HardRelational(_RelationalStaticTransformer):
    """M1-Hard: Exact-symmetry binary equality frontend + causal backbone + pointer head."""

    output_mode: str = "copy"

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        vocab_size: int = VOCAB_SIZE,
        d_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            frontend_mode="hard",
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            vocab_size=vocab_size,
            d_ff=d_ff,
            dropout=dropout,
        )


# ---------------------------------------------------------------------------
# Factory & Parameter Counter
# ---------------------------------------------------------------------------


def build_static_model(
    name: str,
    d_model: int = 96,
    n_layers: int = 3,
    n_heads: int = 4,
    vocab_size: int = VOCAB_SIZE,
) -> _BaseStaticDynStringModel:
    """Build one of the 5 Bitter-Lesson static models.

    Supported names: ["M0a", "M0b", "M0c", "M1-Soft", "M1-Hard"].
    """
    key = name.strip()
    if key == "M0a":
        return M0aVocabTransformer(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, vocab_size=vocab_size
        )
    if key == "M0b":
        return M0bFrozenPointerTransformer(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, vocab_size=vocab_size
        )
    if key == "M0c":
        return M0cBoixAdseraTransformer(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, vocab_size=vocab_size
        )
    if key == "M1-Soft":
        return M1SoftAbstractor(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, vocab_size=vocab_size
        )
    if key == "M1-Hard":
        return M1HardRelational(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, vocab_size=vocab_size
        )
    raise ValueError(
        f"Unknown static model {name!r}. Expected one of "
        "['M0a', 'M0b', 'M0c', 'M1-Soft', 'M1-Hard']."
    )


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
