"""PatchTST-style baseline for long physiological windows.

PatchTST ("A Time Series is Worth 64 Words", ICLR 2023) represents each
channel as a sequence of patch tokens and shares the Transformer encoder across
channels.  This compact classification adaptation keeps the two design ideas
that matter for WESAD-style windows: local patch semantics and channel
independence.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class PatchTSTBaseline(nn.Module):
    """Channel-independent patch Transformer for classification.

    Parameters are intentionally modest because WESAD has only 15 subjects.
    Input shape is ``(B, T, d)`` and output shape is ``(B, num_classes)``.
    """

    def __init__(
        self,
        d: int,
        num_classes: int,
        patch_len: int = 64,
        stride: int = 32,
        embed_dim: int = 96,
        depth: int = 3,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.15,
        max_patches: int = 256,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.embed_dim = int(embed_dim)
        self.max_patches = int(max_patches)

        self.patch_embed = nn.Linear(self.patch_len, self.embed_dim)
        self.pos = nn.Parameter(torch.zeros(1, self.max_patches, self.embed_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=n_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.channel_gate = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim // 2),
            nn.GELU(),
            nn.Linear(self.embed_dim // 2, 1),
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, num_classes),
        )
        nn.init.trunc_normal_(self.pos, std=0.02)

    def _patchify(self, x: Tensor) -> Tensor:
        # x: (B, T, d) -> patches: (B*d, P, patch_len)
        b, t, d = x.shape
        if t < self.patch_len:
            pad = self.patch_len - t
            x = torch.nn.functional.pad(x.transpose(1, 2), (0, pad)).transpose(1, 2)
            t = self.patch_len
        # unfold over time after moving channels next to batch.
        x_cd = x.permute(0, 2, 1).reshape(b * d, 1, t)
        patches = x_cd.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patches = patches.squeeze(1)  # (B*d, P, patch_len)
        if patches.shape[1] > self.max_patches:
            patches = patches[:, : self.max_patches]
        return patches

    def features(self, x: Tensor) -> Tensor:
        b, _t, d = x.shape
        patches = self._patchify(x)
        z = self.patch_embed(patches)
        z = z + self.pos[:, : z.shape[1], :]
        h = self.encoder(z).mean(dim=1)          # (B*d, E)
        h = h.reshape(b, d, self.embed_dim)

        # Learn a small cross-channel pooling gate after independent encoding.
        gate_logits = self.channel_gate(h).squeeze(-1)
        gate = torch.softmax(gate_logits / math.sqrt(self.embed_dim), dim=1)
        pooled = (h * gate.unsqueeze(-1)).sum(dim=1)
        return self.norm(pooled)

    def forward(self, x: Tensor, x_baseline: Tensor | None = None) -> Tensor:
        return self.head(self.features(x))
