"""
TransformerBaseline
-------------------
1-D patch Transformer for physiological time series, following the
architecture of Oliver and Dakshit 2025 (arXiv:2502.18733): patchify,
positional encoding, multi-head self-attention, GAP, MLP head.

This is our single strongest LOSO competitor. Kept lean (few params) because
WESAD is small.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class _MHSABlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_mult: int, drop: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop,
                                          batch_first=True)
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


class TransformerBaseline(nn.Module):
    def __init__(
        self,
        d: int,
        num_classes: int,
        patch_size: int = 32,
        dim: int = 64,
        heads: int = 4,
        depth: int = 4,
        ff_mult: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.patch = patch_size
        self.proj = nn.Linear(patch_size * d, dim)
        self.pos = nn.Parameter(torch.zeros(1, 4096 // patch_size + 16, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [_MHSABlock(dim, heads, ff_mult, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: Tensor, x_baseline: Tensor | None = None) -> Tensor:
        # x : (B, T, d)
        B, T, d = x.shape
        P = self.patch
        T_cropped = (T // P) * P
        x = x[:, :T_cropped]
        patches = x.reshape(B, T_cropped // P, P * d)
        tokens = self.proj(patches)
        tokens = tokens + self.pos[:, : tokens.shape[1]]
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        rep = tokens.mean(dim=1)
        return self.head(rep)
