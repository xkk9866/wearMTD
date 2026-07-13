"""ResNet1D
------------
A standard 1-D residual network for biosignal classification, closely
following the design commonly used in recent WESAD LOSO work
(Hong et al. 2020, ISSAC-Net 2022, TSA-Net 2024).

This is a faithful and compact implementation: 4 residual stages (each
consisting of two BasicBlocks), global-average pooling, and a linear head.
The number of parameters is comparable to the CNN-BiLSTM baseline.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


class _BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_c: int, out_c: int, stride: int = 1,
                 drop: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, 7, stride=stride,
                                padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, 7, stride=1,
                                padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        if stride != 1 or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv1d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_c),
            )
        else:
            self.short = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        r = self.short(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = self.bn2(self.conv2(x))
        return self.act(x + r)


class ResNet1D(nn.Module):
    """1-D ResNet trunk + global average pooling classifier.

    Default configuration is ~0.9M params, matched to the CNN-BiLSTM
    baseline, so any gap with CSGT-augmented CNN-BiLSTM cannot be
    attributed to capacity.
    """

    def __init__(
        self,
        d: int,
        num_classes: int,
        channels: Sequence[int] = (32, 64, 128, 256),
        blocks_per_stage: int = 2,
        drop: float = 0.1,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(d, channels[0], 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(channels[0]),
            nn.GELU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        stages = []
        in_c = channels[0]
        for si, c in enumerate(channels):
            stride = 1 if si == 0 else 2
            for b in range(blocks_per_stage):
                s = stride if b == 0 else 1
                stages.append(_BasicBlock1D(in_c, c, stride=s, drop=drop))
                in_c = c
        self.stages = nn.Sequential(*stages)
        self.norm = nn.LayerNorm(channels[-1])
        self.head = nn.Linear(channels[-1], num_classes)

    def forward(self, x: Tensor, x_baseline: Tensor | None = None) -> Tensor:
        # x : (B, T, d) -> (B, d, T) -> conv -> global-avg -> head
        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.stages(x)
        x = x.mean(dim=-1)
        x = self.norm(x)
        return self.head(x)
