"""InceptionTime baseline for physiological time-series classification."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class _InceptionBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernels: tuple[int, int, int] = (9, 19, 39),
        bottleneck: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        mid = min(bottleneck, in_c) if in_c > 1 else in_c
        self.bottleneck = nn.Conv1d(in_c, mid, 1, bias=False)
        branch_c = out_c // 4
        self.branches = nn.ModuleList([
            nn.Conv1d(mid, branch_c, k, padding=k // 2, bias=False)
            for k in kernels
        ])
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_c, branch_c, 1, bias=False),
        )
        actual_c = branch_c * 4
        self.bn = nn.BatchNorm1d(actual_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_c, actual_c, 1, bias=False),
                          nn.BatchNorm1d(actual_c))
            if in_c != actual_c else nn.Identity()
        )
        self.out_c = actual_c

    def forward(self, x: Tensor) -> Tensor:
        z = self.bottleneck(x)
        parts = [branch(z) for branch in self.branches]
        parts.append(self.pool_branch(x))
        y = self.drop(self.act(self.bn(torch.cat(parts, dim=1))))
        return self.act(y + self.shortcut(x))


class InceptionTimeBaseline(nn.Module):
    """Compact InceptionTime baseline.

    Uses multi-scale temporal filters and global average pooling.  This is a
    literature-style comparator, not part of the proposed method.
    """

    def __init__(
        self,
        d: int,
        num_classes: int,
        depth: int = 5,
        channels: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        blocks = []
        in_c = d
        for _ in range(depth):
            block = _InceptionBlock(in_c, channels, dropout=dropout)
            blocks.append(block)
            in_c = block.out_c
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
