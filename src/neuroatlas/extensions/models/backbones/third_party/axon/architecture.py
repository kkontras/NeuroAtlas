# Authors: Mahir Jain (mahir@mannas.ai)
# License: Apache-2.0 (see LICENSE).
# Adapted from braindecode/models/axon.py; see NOTICE for source and changes.
"""AXON encoder, with the released Braindecode checkpoint parameter names."""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


class AXONEncoder(nn.Module):
    """Encode normalized EEG and head-frame positions into a token grid.

    Parameters match the architecture fields of the released checkpoint.
    ``forward`` takes EEG of shape ``(B, C, T)`` and positions of shape
    ``(C, 3)`` in centimetres, returning ``(B, C, P, embed_dim)``. The
    benchmark adapter handles channel placement, resampling and z-scoring.
    State-dict keys match the checkpoint after removing ``encoder.``.
    """

    def __init__(
        self,
        patch_size: int = 200,
        patch_stride: int = 180,
        embed_dim: int = 512,
        depth: int = 22,
        num_heads: int = 8,
        ffn_expansion: int = 4,
        temporal_window: int = 5,
        gate_reduction: int = 4,
        att_drop_prob: float = 0.0,
    ):
        super().__init__()
        if min(patch_size, patch_stride, embed_dim, depth, num_heads,
               ffn_expansion, gate_reduction) <= 0:
            raise ValueError("AXON architecture dimensions must be positive")
        if embed_dim % num_heads or embed_dim % 2:
            raise ValueError("embed_dim must be even and divisible by num_heads")
        if temporal_window < 0 or not 0 <= att_drop_prob <= 1:
            raise ValueError("AXON requires a nonnegative window and dropout in [0, 1]")
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.embed_dim = embed_dim
        self.temporal_window = temporal_window
        self.patch_embed = nn.Linear(patch_size, embed_dim, bias=False)
        self.spatial_pos_embed = nn.Sequential(
            nn.Linear(3, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                _AXONBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ffn_expansion=ffn_expansion,
                    gate_reduction=gate_reduction,
                    activation=nn.GELU,
                    att_drop_prob=att_drop_prob,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.RMSNorm(embed_dim, eps=1e-8)

    def forward(self, x: torch.Tensor, positions_cm: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] < self.patch_size:
            raise ValueError("AXON expects (batch, channels, time), with at least one patch")
        if positions_cm.shape != (x.shape[1], 3):
            raise ValueError("AXON needs one 3D position per input channel")
        patches = x.unfold(-1, self.patch_size, self.patch_stride)
        tokens = self.patch_embed(patches)
        n_patches = tokens.shape[2]
        spatial = self.spatial_pos_embed(positions_cm)
        # Compute angles in at least float32, including under mixed precision.
        table_dtype = torch.promote_types(spatial.dtype, torch.float32)
        temporal = _sinusoidal_positions(
            n_patches, self.embed_dim, tokens.device, table_dtype
        ).to(spatial.dtype)
        position = spatial.unsqueeze(1) + temporal.unsqueeze(0)
        tokens = tokens + position.unsqueeze(0).to(tokens.dtype)
        band: Optional[torch.Tensor] = None
        if n_patches > self.temporal_window + 1:
            index = torch.arange(n_patches, device=tokens.device)
            band = (index[None] - index[:, None]).abs() <= self.temporal_window
        for block in self.blocks:
            tokens = block(tokens, band)
        return self.final_norm(tokens)


def _sinusoidal_positions(n_positions, dim, device, dtype):
    """Standard sine/cosine table; adapted from Braindecode (BSD-3-Clause)."""
    # Authors: Robin Schirrmeister, Bruno Aristimunha, Sarthak Tayal.
    # See LICENSE-BSD for this helper's license.
    position = torch.arange(n_positions, device=device).unsqueeze(1).to(dtype)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device).to(dtype)
        * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(n_positions, dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class _TokenGate(nn.Module):
    """Per-token softmax gate over the paths, read through a stop-gradient.

    One path per entry of ``init_bias``, the initial bias of the gate logits.
    """

    def __init__(
        self,
        embed_dim: int,
        reduction: int,
        activation: type[nn.Module],
        init_bias: tuple[float, ...],
    ):
        super().__init__()
        hidden = max(16, embed_dim // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            activation(),
            nn.Linear(hidden, len(init_bias)),
        )
        self._init_bias = tuple(init_bias)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize this block's weights."""
        nn.init.zeros_(self.mlp[-1].weight)
        with torch.no_grad():
            self.mlp[-1].bias.copy_(torch.tensor(self._init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The gate reads the token but sends no gradient back into the encoder.
        return torch.softmax(self.mlp(x.detach()), dim=-1)


class _GatedFeedForward(nn.Module):
    """Feed-forward block ``out(a * (swish(g) + gelu_tanh(g)))`` with ``[a, g] = in(x)``."""

    def __init__(self, embed_dim: int, expansion: int):
        super().__init__()
        hidden = expansion * embed_dim
        self.in_proj = nn.Linear(embed_dim, 2 * hidden)
        self.out_proj = nn.Linear(hidden, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.in_proj(x).chunk(2, dim=-1)
        gate = gate * torch.sigmoid(gate) + F.gelu(gate, approximate="tanh")
        return self.out_proj(value * gate)


class _AxisAttention(nn.Module):
    """Temporal and spatial attention paths mixed by a per-token gate.

    Input and output have shape (B, C, P, D).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        gate_reduction: int,
        activation: type[nn.Module],
        att_drop_prob: float,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.att_drop_prob = att_drop_prob

        self.temporal_qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.temporal_out = nn.Linear(embed_dim, embed_dim)
        self.spatial_qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.spatial_out = nn.Linear(embed_dim, embed_dim)
        # Axis gate: [temporal, spatial]; initialised to lean slightly temporal.
        self.axis_gate = _TokenGate(
            embed_dim, gate_reduction, activation, init_bias=(0.5, 0.0)
        )
        # Scale gate: [restricted window, full window]; initialised to favour full.
        self.scale_gate = _TokenGate(
            embed_dim, gate_reduction, activation, init_bias=(0.0, 1.0)
        )

    def _attend(
        self, projected: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Multi-head attention within each sequence; ``projected`` is (N, L, 3D)."""
        n_seq, length, _ = projected.shape
        # (N, L, 3, H, Dh) -> 3 x (N, H, L, Dh)
        query, key, value = (
            projected.reshape(n_seq, length, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        drop = self.att_drop_prob if self.training else 0.0
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=drop
        )
        return attended.transpose(1, 2).reshape(n_seq, length, -1)

    def _attend_two_scales(
        self, projected: torch.Tensor, band: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Banded and full attention from one score matrix, mixed per query.

        ``weights`` (N, L, 2) are the scale-gate weights. Both softmaxes share
        the scores and one product with the values serves the mixture.
        """
        n_seq, length, _ = projected.shape
        query, key, value = (
            projected.reshape(n_seq, length, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.head_dim**-0.5
        weights = weights.reshape(n_seq, 1, length, 2)
        probs = weights[..., 0:1] * scores.masked_fill(~band, float("-inf")).softmax(
            -1
        ) + weights[..., 1:2] * scores.softmax(-1)
        attended = torch.matmul(probs, value)
        return attended.transpose(1, 2).reshape(n_seq, length, -1)

    def forward(self, x: torch.Tensor, band: Optional[torch.Tensor]) -> torch.Tensor:
        batch, n_chans, n_patches, dim = x.shape
        axis_weights = self.axis_gate(x)  # (B, C, P, 2)
        scale_weights = self.scale_gate(x)  # (B, C, P, 2)

        # Temporal path: one sequence of P tokens per electrode. Without a band
        # the restricted branch is the full one; attend once unless the two
        # branches draw their own attention dropout.
        per_channel = self.temporal_qkv(x.reshape(batch * n_chans, n_patches, dim))
        dropout = self.training and self.att_drop_prob > 0
        if band is not None and not dropout:
            # The scale-gate weights sum to one, so the two branches share the
            # scores, the product with the values and temporal_out.
            attended = self._attend_two_scales(per_channel, band, scale_weights)
            temporal = self.temporal_out(attended).reshape(
                batch, n_chans, n_patches, dim
            )
        else:
            restricted = self.temporal_out(self._attend(per_channel, band)).reshape(
                batch, n_chans, n_patches, dim
            )
            full = restricted
            if dropout:
                full = self.temporal_out(self._attend(per_channel, None)).reshape(
                    batch, n_chans, n_patches, dim
                )
            temporal = (
                scale_weights[..., 0:1] * restricted + scale_weights[..., 1:2] * full
            )

        # Spatial path: one sequence of C tokens per time step.
        per_step = self.spatial_qkv(
            x.transpose(1, 2).reshape(batch * n_patches, n_chans, dim)
        )
        spatial = (
            self.spatial_out(self._attend(per_step, None))
            .reshape(batch, n_patches, n_chans, dim)
            .transpose(1, 2)
        )
        return axis_weights[..., 0:1] * temporal + axis_weights[..., 1:2] * spatial


class _AXONBlock(nn.Module):
    """Pre-norm block: axis attention then gated feed-forward, both residual."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_expansion: int,
        gate_reduction: int,
        activation: type[nn.Module],
        att_drop_prob: float,
    ):
        super().__init__()
        self.norm_attn = nn.RMSNorm(embed_dim, eps=1e-8)
        self.attn = _AxisAttention(
            embed_dim, num_heads, gate_reduction, activation, att_drop_prob
        )
        self.norm_ffn = nn.RMSNorm(embed_dim, eps=1e-8)
        self.ffn = _GatedFeedForward(embed_dim, ffn_expansion)

    def forward(self, x: torch.Tensor, band: Optional[torch.Tensor]) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x), band)
        return x + self.ffn(self.norm_ffn(x))
