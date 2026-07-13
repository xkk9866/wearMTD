"""Temporal Convolutional Network baseline.

TCN is a standard strong baseline for sequence classification: dilated causal
convolutions give a large receptive field without recurrence, and the residual
blocks keep optimisation stable on long physiological windows.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class _Chomp1d(nn.Module):
    def __init__(self, chomp: int) -> None:
        super().__init__()
        self.chomp = int(chomp)

    def forward(self, x: Tensor) -> Tensor:
        if self.chomp <= 0:
            return x
        return x[:, :, :-self.chomp].contiguous()


class _TemporalBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel_size, padding=pad,
                      dilation=dilation, bias=False),
            _Chomp1d(pad),
            nn.BatchNorm1d(out_c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_c, out_c, kernel_size, padding=pad,
                      dilation=dilation, bias=False),
            _Chomp1d(pad),
            nn.BatchNorm1d(out_c),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.downsample = (
            nn.Conv1d(in_c, out_c, 1, bias=False)
            if in_c != out_c else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.net(x) + self.downsample(x))


class TCNBaseline(nn.Module):
    """Dilated TCN baseline for WESAD-style windows.

    The signature matches the other neural baselines:
    ``forward(x, x_baseline=None)`` with ``x`` shaped ``(B, T, d)``.
    """

    def __init__(
        self,
        d: int,
        num_classes: int,
        channels: tuple[int, ...] = (64, 96, 128, 128),
        kernel_size: int = 7,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        blocks = []
        in_c = d
        for i, out_c in enumerate(channels):
            blocks.append(_TemporalBlock(
                in_c, out_c, kernel_size=kernel_size,
                dilation=2 ** i, dropout=dropout,
            ))
            in_c = out_c
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.LayerNorm(in_c),
            nn.Dropout(dropout),
            nn.Linear(in_c, num_classes),
        )

    def features(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        h = self.encoder(x)
        return h.mean(dim=-1)

    def forward(self, x: Tensor, x_baseline: Tensor | None = None) -> Tensor:
        return self.head(self.features(x))
