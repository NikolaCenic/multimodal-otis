# Copyright (c) Oezguen Turgut.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm:     https://github.com/huggingface/pytorch-image-models
# DyT:      https://github.com/jiachenzhu/DyT
# RoFormer: https://arxiv.org/abs/2104.09864                    (Su et al., RoPE)
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sdpa_mask_with_sink(attn_mask, sink_logit, B, num_heads, N_real, ref):
    """
    Build an SDPA float attention mask that combines (optional) padding and an
    (optional) per-head sink column.

    Returns a float mask of shape (B, num_heads, 1, N_real [+ 1]) or None.
    Sink K/V are appended as zero rows by the caller; the sink-column score is
    set to `sink_logit[h]` via this float mask (additive on logits before
    softmax). Real-key columns get 0 on valid positions and -inf on masked.

    Float masks force SDPA off the bool-mask Flash path, but Flash bf16 with
    additive bias is still used on recent PyTorch.
    """
    has_sink = sink_logit is not None
    has_pad = attn_mask is not None
    if not has_sink and not has_pad:
        return None
    if has_pad:
        real = ref.new_zeros(B, 1, 1, N_real).masked_fill(
            (~attn_mask.bool()).view(B, 1, 1, N_real), float('-inf'),
        ).expand(B, num_heads, 1, N_real)
    else:
        real = ref.new_zeros(B, num_heads, 1, N_real)
    if has_sink:
        sink_col = sink_logit.view(1, num_heads, 1, 1).expand(B, -1, 1, 1)
        return torch.cat([real, sink_col], dim=-1)
    return real


def _append_sink_kv(k, v):
    """Append a single zero-row to K and V along the sequence axis (per head)."""
    sink = k.new_zeros(k.size(0), k.size(1), 1, k.size(3))
    return torch.cat([k, sink], dim=-2), torch.cat([v, sink], dim=-2)


class Attention(nn.Module):
    """Single-projection multi-head self-attention via PyTorch's fused SDPA kernel."""
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,
                 qk_norm=False, attention_sink=False):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.attention_sink = attention_sink
        self.scale = 1.0 if qk_norm else self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        if self.qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)

        if self.attention_sink:
            self.sink_logit = nn.Parameter(torch.zeros(num_heads))

        self.attn_map = None

    def forward(self, x, attn_mask=None):
        B, N, D = x.shape  # D = embed_dim
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (B, num_heads, N, head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.attention_sink:
            k, v = _append_sink_kv(k, v)
            sdpa_mask = _sdpa_mask_with_sink(
                attn_mask, self.sink_logit, B, self.num_heads, N, q,
            )
        elif attn_mask is not None:
            sdpa_mask = attn_mask.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N) True = attend
        else:
            sdpa_mask = None

        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale,
        )

        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = self.proj(attn)
        x = self.proj_drop(x)
        return x


class AxialRoPEAttention(nn.Module):
    """
    Apply RoPE positional embeddings along both temporal and variate dimensions (axial RoPE).
    Supports arbitrary sequence lengths during inference through dynamic frequency computation.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0., rope_theta=10000.0,
                 num_special_tokens=1, qk_norm=True, attention_sink=False):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.attention_sink = attention_sink
        # When qk_norm is on, RMSNorm bounds the attention logits and the
        # 1/sqrt(d) softmax scale becomes redundant.
        self.scale = 1.0 if qk_norm else self.head_dim ** -0.5
        self.rope_theta = rope_theta
        # Number of leading non-patch tokens (CLS + register tokens) skipped by RoPE.
        self.num_special_tokens = num_special_tokens

        # Each axis gets half of the head dimension
        assert self.head_dim % 2 == 0, 'head_dim must be divisible by 2 for axial RoPE'
        self.axial_dim = self.head_dim // 2  # dimension per axis

        # Compute frequency bases (these are independent of sequence length)
        self.register_buffer('inv_freq_v', self._compute_inv_freq())
        self.register_buffer('inv_freq_t', self._compute_inv_freq())

        # Cache for frequencies (will be computed on-demand)
        self._freqs_v_cache = {}
        self._freqs_t_cache = {}

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        if self.attention_sink:
            self.sink_logit = nn.Parameter(torch.zeros(num_heads))

        # Diagnostic: when ``collect_attn`` is True, the SDPA call is replaced
        # with a manual softmax so attention rows for the leading
        # ``num_special_tokens`` queries (CLS + register) can be returned.
        # Default off — has zero overhead on the regular training path.
        self.collect_attn = False
        self.attn_map = None

    def _compute_inv_freq(self):
        """Compute inverse frequency bases for RoPE."""
        # θ_i = 10000^(-2i/d) for i = 0, 1, ..., d/2-1
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.axial_dim, 2).float() / self.axial_dim))
        return inv_freq

    def _get_freqs(self, seq_len, inv_freq, cache):
        """
        Get or compute frequency matrix for given sequence length.
        Uses caching for efficiency but supports arbitrary lengths.
        """
        if seq_len not in cache:
            # Compute frequencies for this sequence length
            position = torch.arange(seq_len, device=inv_freq.device, dtype=inv_freq.dtype)
            freqs = torch.einsum('i,j->ij', position, inv_freq)  # (seq_len, axial_dim // 2)
            cache[seq_len] = freqs
        return cache[seq_len]

    def _apply_rotary_emb(self, x, freqs):
        """
        Apply rotary embeddings to x using precomputed frequency angles.
        x:     (B, num_heads, N, axial_dim)
        freqs: (N, axial_dim // 2)          – shared across batch
           or  (B, N, axial_dim // 2)       – per-sample (masked sequences)
        """
        x_rot = x[..., ::2]   # (B, num_heads, N, axial_dim // 2)
        x_im  = x[..., 1::2]  # (B, num_heads, N, axial_dim // 2)

        cos = freqs.cos()
        sin = freqs.sin()

        if cos.ndim == 2:
            # (N, d) -> (1, 1, N, d) for broadcasting with (B, num_heads, N, d)
            cos = cos.unsqueeze(0).unsqueeze(0)
            sin = sin.unsqueeze(0).unsqueeze(0)
        elif cos.ndim == 3:
            # (B, N, d) -> (B, 1, N, d) for broadcasting with (B, num_heads, N, d)
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)

        x_rotated = torch.cat([
            x_rot * cos - x_im * sin,
            x_rot * sin + x_im * cos,
        ], dim=-1)

        return x_rotated

    def forward(self, x, attn_mask=None, V=None, T=None, v_pos=None, t_pos=None):
        """
        x: (B, S+N, D) with S leading special tokens (CLS + register) + N patches
        attn_mask: (B, S+N) attention mask
        V: number of variates (used to generate frequency table)
        T: number of temporal patches (used to generate frequency table)
        v_pos: (B, N) variate position index for each patch [optional]
        t_pos: (B, N) temporal position index for each patch [optional]
              If v_pos/t_pos are None, dense row-major grid order is assumed.
        """
        B, N_total, D = x.shape
        S = self.num_special_tokens

        # Generate QKV
        qkv = self.qkv(x).reshape(B, N_total, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # Each (B, num_heads, N_total, head_dim)

        # Apply axial RoPE to patches (skip the S leading special tokens)
        if V is not None and T is not None:
            # Split q and k into special tokens and patches
            q_special = q[:, :, :S]  # (B, num_heads, S, head_dim)
            k_special = k[:, :, :S]
            q_patches = q[:, :, S:]  # (B, num_heads, N, head_dim)
            k_patches = k[:, :, S:]

            N = q_patches.shape[2]

            # Determine position indices
            if v_pos is None or t_pos is None:
                # Dense row-major grid (no masking or patches already in original order)
                v_pos_idx = torch.arange(V, device=x.device).unsqueeze(1).expand(V, T).reshape(-1)[:N]
                t_pos_idx = torch.arange(T, device=x.device).unsqueeze(0).expand(V, T).reshape(-1)[:N]
            else:
                # Explicit per-patch positions (e.g. after masking + shuffling)
                v_pos_idx = v_pos  # (B, N) or (N,)
                t_pos_idx = t_pos

            # Split head_dim into two halves for the two axes
            q_v, q_t = q_patches.split(self.axial_dim, dim=-1)  # (B, num_heads, N, axial_dim)
            k_v, k_t = k_patches.split(self.axial_dim, dim=-1)

            # Get frequency tables for each axis
            freqs_v = self._get_freqs(V, self.inv_freq_v, self._freqs_v_cache)  # (V, axial_dim // 2)
            freqs_t = self._get_freqs(T, self.inv_freq_t, self._freqs_t_cache)  # (T, axial_dim // 2)

            # Select frequencies for each patch
            freqs_v_sel = freqs_v[v_pos_idx]  # (B, N, axial_dim//2) or (N, axial_dim//2)
            freqs_t_sel = freqs_t[t_pos_idx]

            # Apply RoPE per axis
            q_v = self._apply_rotary_emb(q_v, freqs_v_sel)
            k_v = self._apply_rotary_emb(k_v, freqs_v_sel)
            q_t = self._apply_rotary_emb(q_t, freqs_t_sel)
            k_t = self._apply_rotary_emb(k_t, freqs_t_sel)

            # Recombine
            q_patches = torch.cat([q_v, q_t], dim=-1)  # (B, num_heads, N, head_dim)
            k_patches = torch.cat([k_v, k_t], dim=-1)

            q = torch.cat([q_special, q_patches], dim=2)
            k = torch.cat([k_special, k_patches], dim=2)

        # Optional QK-norm: RMS-normalise Q and K after RoPE to bound attention logits.
        if self.qk_norm:
            q = F.rms_norm(q, (q.size(-1),))
            k = F.rms_norm(k, (k.size(-1),))

        # Fused scaled-dot-product attention (Flash / mem-efficient kernels).
        # When qk_norm is on, self.scale=1.0; otherwise the standard 1/sqrt(d).
        if self.attention_sink and attn_mask is None and not self.collect_attn:
            # Same scores as with the sink mask below, but without a mask: its gradient is materialised as a full
            # (B, num_heads, N_total, N_total + 1) tensor, and it rules out the Flash kernel. The sink score goes
            # into an extra dimension instead: q = 1, k = 0 for real tokens and sink_logit / scale for the sink.
            k, v = _append_sink_kv(k, v)
            sink = (self.sink_logit.to(k.dtype) / self.scale).view(1, -1, 1, 1).expand(B, -1, 1, 1)
            q = torch.cat([q, q.new_ones(B, self.num_heads, N_total, 1)], dim=-1)
            k = torch.cat([k, torch.cat([k.new_zeros(B, self.num_heads, N_total, 1), sink], dim=2)], dim=-1)
            v = F.pad(v, (0, 1))
            sdpa_mask = None
        elif self.attention_sink:
            k, v = _append_sink_kv(k, v)
            sdpa_mask = _sdpa_mask_with_sink(
                attn_mask, self.sink_logit, B, self.num_heads, N_total, q,
            )
        elif attn_mask is not None:
            # (B, N_total) with 1=attend, 0=mask → boolean (B, 1, 1, N_total) for SDPA
            sdpa_mask = attn_mask.bool().unsqueeze(1).unsqueeze(2)
        else:
            sdpa_mask = None

        dropout_p = self.attn_drop.p if self.training else 0.0
        if self.collect_attn:
            # Manual softmax path: cheap diagnostic-only branch, no Flash kernel.
            # Stores the full attention tensor so callers can pick any query
            # rows (special tokens and / or specific patches).
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N_total, K)
            if sdpa_mask is not None:
                if sdpa_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~sdpa_mask, float("-inf"))
                else:
                    scores = scores + sdpa_mask
            attn = F.softmax(scores.float(), dim=-1).to(scores.dtype)
            self.attn_map = attn.detach()  # (B, H, N_total, K)
            attn = self.attn_drop(attn) if dropout_p > 0 else attn
            out = torch.matmul(attn, v)  # (B, H, N_total, head_dim)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=sdpa_mask,
                dropout_p=dropout_p,
                scale=self.scale,
            )  # (B, num_heads, N_total, head_dim)
            out = out[..., :self.head_dim]  # drop the extra sink dimension, if any
            # SDPA does not return attention weights; leave attn_map unset.
            self.attn_map = None

        out = out.transpose(1, 2)  # (B, N_total, num_heads, head_dim)
        out = out.reshape(B, N_total, D)

        out = self.proj(out)
        out = self.proj_drop(out)

        return out


class SparseAxialRoPEAttention(nn.Module):
    """
    Axial-T sparse attention for the V × T patch grid. For each query patch,
    attention is restricted to:

        (top-k compressed time blocks across all variates)
      ∪ (sliding window of full-resolution patches in the same variate)
      ∪ (all S special tokens).

    Compression is performed along T per variate: every `block_size` consecutive
    time-patches are pooled into one entry. Pooling weights are channel-wise
    softmax over a learned linear projection of x plus an intra-block bias
    B ∈ ℝ^{H × m × d_h} (per head, per intra-block T offset, per channel). The
    same weights compress K and V.

    The 2D-aware positional bias on compressed entries is applied via axial RoPE
    on K_comp at the block centroid (v_block, t_block_center) — variate index
    from the block's row, time from the block's float-valued center index. The
    V-stream is never rotated, preserving output position-equivariance (no
    partial-RoPE counter-rotation needed; K and V are independent tensors).

    Special-token queries take a separate dense attention pass over (special +
    patches), since they have no spatial position on the V × T grid.

    Assumes a regular V × T grid (row-major, v-major: index = v · T + t). For
    fine-tuning, linear probing, and forecasting where the encoder sees the
    full grid, this is the right path. For MAE pre-training with high mask
    ratios, blocks become too sparse to compress meaningfully — use
    AxialRoPEAttention there.
    """
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        attn_drop=0.,
        proj_drop=0.,
        rope_theta=10000.0,
        num_special_tokens=1,
        qk_norm=False,
        block_size=8,
        top_k=32,
        window_size=8,
        attention_sink=False,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim % 2 == 0, 'head_dim must be divisible by 2 for axial RoPE'
        self.axial_dim = self.head_dim // 2
        self.qk_norm = qk_norm
        self.attention_sink = attention_sink
        self.scale = 1.0 if qk_norm else self.head_dim ** -0.5
        self.rope_theta = rope_theta
        self.num_special_tokens = num_special_tokens

        self.block_size = block_size
        self.top_k = top_k
        self.w = window_size

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        # Compression-weight projection (kept independent of K so that the
        # selector is not coupled to the value of K).
        self.W_Z = nn.Linear(dim, dim, bias=False)
        # Intra-block positional bias: per head, per intra-block T offset.
        self.B = nn.Parameter(torch.zeros(num_heads, block_size, self.head_dim))

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)
            self.kc_norm = nn.RMSNorm(self.head_dim)

        if self.attention_sink:
            self.sink_logit = nn.Parameter(torch.zeros(num_heads))

        self.register_buffer('inv_freq_v', self._compute_inv_freq())
        self.register_buffer('inv_freq_t', self._compute_inv_freq())
        self._freqs_v_cache = {}
        self._freqs_t_cache = {}

        self.attn_map = None

    def _compute_inv_freq(self):
        return 1.0 / (self.rope_theta ** (torch.arange(0, self.axial_dim, 2).float() / self.axial_dim))

    def _get_freqs(self, seq_len, inv_freq, cache):
        if seq_len not in cache:
            position = torch.arange(seq_len, device=inv_freq.device, dtype=inv_freq.dtype)
            cache[seq_len] = torch.einsum('i,j->ij', position, inv_freq)  # (seq_len, axial_dim/2)
        return cache[seq_len]

    @staticmethod
    def _rotate(x, cos, sin):
        # x:   (..., axial_dim);  cos, sin: broadcastable to (..., axial_dim/2).
        x_re = x[..., 0::2]
        x_im = x[..., 1::2]
        return torch.cat([x_re * cos - x_im * sin, x_re * sin + x_im * cos], dim=-1)

    def forward(self, x, attn_mask=None, V=None, T=None, v_pos=None, t_pos=None):
        B, N_total, D = x.shape
        S = self.num_special_tokens
        H = self.num_heads
        d_h = self.head_dim
        m = self.block_size

        assert V is not None and T is not None, 'V and T are required'
        N = N_total - S
        assert N == V * T, f'expected N={V * T} (V*T) patches, got N={N}'
        assert v_pos is None and t_pos is None, (
            'SparseAxialRoPEAttention assumes a regular V × T grid; '
            'shuffled v_pos/t_pos (e.g. random masking) is not supported.'
        )

        # ---- 1. QKV ----
        qkv = self.qkv(x).reshape(B, N_total, 3, H, d_h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (B, H, N_total, d_h)
        q_special, q_p = q[:, :, :S], q[:, :, S:]
        k_special, k_p = k[:, :, :S], k[:, :, S:]
        v_special, v_p = v[:, :, :S], v[:, :, S:]

        # ---- 2. Axial RoPE on full-resolution Q, K patches (row-major v-major) ----
        freqs_v_table = self._get_freqs(V, self.inv_freq_v, self._freqs_v_cache)  # (V, d/2)
        freqs_t_table = self._get_freqs(T, self.inv_freq_t, self._freqs_t_cache)  # (T, d/2)
        fv = freqs_v_table.unsqueeze(1).expand(V, T, -1).reshape(V * T, -1)        # (N, d/2)
        ft = freqs_t_table.unsqueeze(0).expand(V, T, -1).reshape(V * T, -1)        # (N, d/2)
        cos_v = fv.cos()[None, None]; sin_v = fv.sin()[None, None]
        cos_t = ft.cos()[None, None]; sin_t = ft.sin()[None, None]

        q_vh, q_th = q_p.split(self.axial_dim, dim=-1)
        k_vh, k_th = k_p.split(self.axial_dim, dim=-1)
        q_p = torch.cat([self._rotate(q_vh, cos_v, sin_v),
                         self._rotate(q_th, cos_t, sin_t)], dim=-1)
        k_p = torch.cat([self._rotate(k_vh, cos_v, sin_v),
                         self._rotate(k_th, cos_t, sin_t)], dim=-1)

        if self.qk_norm:
            q_p = self.q_norm(q_p); k_p = self.k_norm(k_p)
            q_special = self.q_norm(q_special); k_special = self.k_norm(k_special)

        # ---- 3. Compression: K_comp, V_comp along T per variate ----
        T_pad = m * ((T + m - 1) // m)
        pad_t = T_pad - T
        n_blocks = T_pad // m

        k_p_grid = k_p.view(B, H, V, T, d_h)
        v_p_grid = v_p.view(B, H, V, T, d_h)
        if pad_t:
            k_p_pad = F.pad(k_p_grid, (0, 0, 0, pad_t))
            v_p_pad = F.pad(v_p_grid, (0, 0, 0, pad_t))
        else:
            k_p_pad, v_p_pad = k_p_grid, v_p_grid

        z = self.W_Z(x[:, S:]).view(B, V, T, H, d_h).permute(0, 3, 1, 2, 4).contiguous()  # (B,H,V,T,d)
        if pad_t:
            z = F.pad(z, (0, 0, 0, pad_t), value=0.0)

        # Patch validity (real T positions + attn_mask): (B, V, T_pad)
        if attn_mask is not None:
            patch_valid = attn_mask[:, S:].bool().view(B, V, T)
        else:
            patch_valid = torch.ones(B, V, T, dtype=torch.bool, device=x.device)
        if pad_t:
            patch_valid = F.pad(patch_valid, (0, pad_t), value=False)

        # Block-shaped intra-block softmax. Mask invalid positions with -inf.
        z_b = z.view(B, H, V, n_blocks, m, d_h) + self.B[None, :, None, None, :, :]   # (B,H,V,nb,m,d)
        valid_b = patch_valid.view(B, 1, V, n_blocks, m, 1)
        all_invalid = (~valid_b).all(dim=-2, keepdim=True)                              # (B,1,V,nb,1,1)
        z_b = z_b.masked_fill(~valid_b, float('-inf'))
        # For fully-empty blocks, replace -inf rows with 0 so softmax does not NaN; we
        # also zero out the resulting weights via the all_invalid gate below.
        z_b_safe = z_b.masked_fill(all_invalid.expand_as(z_b), 0.0)
        s_w = F.softmax(z_b_safe, dim=-2)
        s_w = s_w * (~all_invalid).to(s_w.dtype)

        k_b = k_p_pad.view(B, H, V, n_blocks, m, d_h)
        v_b = v_p_pad.view(B, H, V, n_blocks, m, d_h)
        K_comp = (s_w * k_b).sum(dim=-2)  # (B, H, V, n_blocks, d_h)
        V_comp = (s_w * v_b).sum(dim=-2)
        block_valid = (~all_invalid).view(B, V, n_blocks)  # (B, V, n_blocks)

        # ---- 4. Axial RoPE at block centroid (v_block, t_block_center) on K_comp ----
        t_centers = torch.arange(n_blocks, device=x.device, dtype=self.inv_freq_t.dtype) * m \
                    + (m - 1) * 0.5
        freqs_tb = t_centers.unsqueeze(-1) * self.inv_freq_t    # (n_blocks, d/2)
        # V freqs reuse the patch table (block lives at integer v).
        freqs_vb = freqs_v_table                                # (V, d/2)

        kc_vh, kc_th = K_comp.split(self.axial_dim, dim=-1)     # (B,H,V,nb,d/2) each
        cos_vb = freqs_vb.cos()[None, None, :, None]; sin_vb = freqs_vb.sin()[None, None, :, None]
        cos_tb = freqs_tb.cos()[None, None, None, :]; sin_tb = freqs_tb.sin()[None, None, None, :]
        kc_vh = self._rotate(kc_vh, cos_vb, sin_vb)
        kc_th = self._rotate(kc_th, cos_tb, sin_tb)
        K_comp = torch.cat([kc_vh, kc_th], dim=-1)

        if self.qk_norm:
            K_comp = self.kc_norm(K_comp)

        n_pool = V * n_blocks
        K_comp_flat = K_comp.reshape(B, H, n_pool, d_h)
        V_comp_flat = V_comp.reshape(B, H, n_pool, d_h)
        block_valid_flat = block_valid.reshape(B, n_pool)

        # ---- 5. Top-k block selection per query ----
        N_q = V * T
        sel_scores = torch.einsum('bhqd,bhkd->bhqk', q_p, K_comp_flat) * self.scale  # (B,H,N_q,n_pool)
        sel_scores = sel_scores.masked_fill(~block_valid_flat[:, None, None, :], float('-inf'))
        k_eff = min(self.top_k, n_pool)
        _, top_idx = sel_scores.topk(k_eff, dim=-1)                      # (B,H,N_q,k_eff)
        # Gather without materialising the (B,H,N_q,n_pool,d_h) intermediate: use a view-expand,
        # which gives torch.gather a strided input rather than a materialised tensor.
        K_top = K_comp_flat.unsqueeze(2).expand(-1, -1, N_q, -1, -1).gather(
            dim=3, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, -1, d_h),
        )  # (B,H,N_q,k_eff,d_h)
        V_top = V_comp_flat.unsqueeze(2).expand(-1, -1, N_q, -1, -1).gather(
            dim=3, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, -1, d_h),
        )
        top_valid = block_valid_flat.unsqueeze(1).unsqueeze(2).expand(-1, H, N_q, -1).gather(
            dim=3, index=top_idx,
        )  # (B,H,N_q,k_eff)

        # ---- 6. Sliding window: same variate, ±w along T ----
        w = self.w
        n_w = 2 * w + 1
        offsets = torch.arange(-w, w + 1, device=x.device)
        t_q_grid = torch.arange(T, device=x.device).unsqueeze(1)            # (T, 1)
        t_target = t_q_grid + offsets.unsqueeze(0)                          # (T, n_w)
        win_clamp_valid = (t_target >= 0) & (t_target < T)                  # (T, n_w)
        t_target = t_target.clamp(0, T - 1)                                 # (T, n_w)

        gather_idx = (t_target.view(1, 1, 1, T * n_w, 1)
                              .expand(B, H, V, T * n_w, d_h))
        K_win = k_p_grid.gather(dim=3, index=gather_idx).view(B, H, V, T, n_w, d_h) \
                        .reshape(B, H, N_q, n_w, d_h)
        V_win = v_p_grid.gather(dim=3, index=gather_idx).view(B, H, V, T, n_w, d_h) \
                        .reshape(B, H, N_q, n_w, d_h)

        win_valid = win_clamp_valid.unsqueeze(0).expand(V, -1, -1).reshape(N_q, n_w)  # (N_q, n_w)
        win_valid = win_valid.unsqueeze(0).expand(B, -1, -1)                          # (B, N_q, n_w)
        if attn_mask is not None:
            patch_valid_full = attn_mask[:, S:].bool().view(B, V, T)
            tgt_idx = t_target.view(1, 1, T, n_w).expand(B, V, T, n_w).reshape(B, V, T * n_w)
            tgt_valid = patch_valid_full.gather(dim=2, index=tgt_idx).view(B, V, T, n_w) \
                                        .reshape(B, N_q, n_w)
            win_valid = win_valid & tgt_valid
        win_valid = win_valid.unsqueeze(1).expand(-1, H, -1, -1)                       # (B,H,N_q,n_w)

        # ---- 7. Special tokens (every patch query attends to all S) ----
        K_spec = k_special.unsqueeze(2).expand(-1, -1, N_q, -1, -1)                    # (B,H,N_q,S,d_h)
        V_spec = v_special.unsqueeze(2).expand(-1, -1, N_q, -1, -1)
        if attn_mask is not None and S > 0:
            spec_valid = attn_mask[:, :S].bool().view(B, 1, 1, S).expand(B, H, N_q, S)
        else:
            spec_valid = torch.ones(B, H, N_q, S, dtype=torch.bool, device=x.device)

        # ---- 8. Concatenate and attend (patch queries) ----
        K_q = torch.cat([K_spec, K_win, K_top], dim=3)
        V_q = torch.cat([V_spec, V_win, V_top], dim=3)
        valid_q = torch.cat([spec_valid, win_valid, top_valid], dim=3)

        scores = torch.einsum('bhqd,bhqkd->bhqk', q_p, K_q) * self.scale
        scores = scores.masked_fill(~valid_q, float('-inf'))
        if self.attention_sink:
            # Append a sink column with score = sink_logit[h], always valid. Drop it
            # before mixing so the sink contributes 0 to outputs but soaks softmax mass.
            sink_score = self.sink_logit.view(1, H, 1, 1).expand(B, H, N_q, 1)
            scores = torch.cat([scores, sink_score], dim=-1)
            attn = F.softmax(scores, dim=-1)
            attn = attn[..., :-1]
        else:
            attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)  # safeguard for any all-invalid query
        attn = self.attn_drop(attn)
        out_p = torch.einsum('bhqk,bhqkd->bhqd', attn, V_q)                            # (B,H,N_q,d_h)

        # ---- 9. Special-token queries: dense attention over (special + patches) ----
        if S > 0:
            K_all = torch.cat([k_special, k_p], dim=2)
            V_all = torch.cat([v_special, v_p], dim=2)
            if self.attention_sink:
                K_all, V_all = _append_sink_kv(K_all, V_all)
                sdpa_mask = _sdpa_mask_with_sink(
                    attn_mask, self.sink_logit, B, H, N_total, q_special,
                )
            elif attn_mask is not None:
                sdpa_mask = attn_mask.bool().view(B, 1, 1, N_total)
            else:
                sdpa_mask = None
            out_s = F.scaled_dot_product_attention(
                q_special, K_all, V_all,
                attn_mask=sdpa_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                scale=self.scale,
            )
            out = torch.cat([out_s, out_p], dim=2)
        else:
            out = out_p

        out = out.transpose(1, 2).reshape(B, N_total, D)
        out = self.proj(out)
        out = self.proj_drop(out)
        self.attn_map = None
        return out


class DyT(nn.Module):
    def __init__(self, num_features, alpha_init_value=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        return x * self.weight + self.bias