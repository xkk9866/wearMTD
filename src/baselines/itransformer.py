"""
iTransformer baseline (Liu et al., ICLR 2024).

Inverts the conventional Transformer-for-time-series:
    - tokens are *variates* (channels), not patches over time;
    - self-attention learns multivariate correlations across channels;
    - a feed-forward block is applied independently to each channel-token;
    - representation is averaged across channel tokens for classification.

This is one of the strongest 2024-era multivariate time-series classifiers
and is a fair "modern Transformer" comparator for the WESAD blind-LOSO
table.  Reference: https://arxiv.org/abs/2310.06625 (ICLR 2024).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class _Inverted_AttnBlock(nn.Module):
    """Inverted attention: tokens correspond to channels."""

    def __init__(self, dim: int, heads: int, ff_mult: int = 2,
                 drop: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: Tensor) -> Tensor:
        y = self.norm1(x)
        a, _ = self.attn(y, y, y, need_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class iTransformer(nn.Module):
    """iTransformer for multivariate physiological windows.

    Parameters
    ----------
    d           : number of channels
    num_classes : output classes
    seq_len     : nominal window length (used to size the variate embedder)
    dim         : hidden dim of variate tokens
    heads       : number of attention heads
    depth       : number of inverted attention blocks
    ff_mult     : feed-forward expansion ratio
    dropout     : dropout in MLP and attention
    """

    def __init__(
        self,
        d: int,
        num_classes: int,
        seq_len: int = 3840,    # 60 s @ 64 Hz
        dim: int = 128,
        heads: int = 4,
        depth: int = 3,
        ff_mult: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.dim = dim
        # Variate-token embedder: each *channel's* whole sequence is mapped
        # to a single token.  We adapt-pool the time axis to a fixed size
        # so the embedder is invariant to the actual window length.
        self.target_T = 256
        self.embed = nn.Sequential(
            nn.Linear(self.target_T, dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            _Inverted_AttnBlock(dim, heads, ff_mult, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def features(self, x: Tensor) -> Tensor:
        # x: (B, T, d) -> tokens (B, d, target_T)
        z = x.transpose(1, 2)
        # adaptive average pooling along time axis (B, d, target_T)
        z = nn.functional.adaptive_avg_pool1d(z, self.target_T)
        z = self.embed(z)                                     # (B, d, dim)
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z)
        return z.mean(dim=1)                                  # (B, dim)

    def forward(self, x: Tensor, x_baseline: Tensor | None = None) -> Tensor:
        return self.head(self.features(x))


__all__ = ["iTransformer"]
