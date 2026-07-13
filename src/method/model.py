"""
CSST-Net: the single proposed architecture of this paper.

CSST-Net is an enhanced 1-D CNN-BiLSTM with Squeeze-and-Excitation channel
attention and residual connections.  It takes raw physiological windows
(shape (B, T, d)) and outputs class logits.

No signature branch, no QPS, no FiLM -- the paper's contribution is
concentrated in *training* (CSST augmentation + SIR regularizer + DR-CSST
aggregator), not in a complex multi-branch architecture.  This keeps the
model small (<= 3M params) and strictly faster than the plain CNN-BiLSTM of
Malviya 2022 while improving LOSO accuracy.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor, nn


class _SE1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1-D conv features."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        s = x.mean(dim=-1)
        s = self.fc(s).unsqueeze(-1)
        return x * s


class _ResBlock(nn.Module):
    """Two-conv residual block with SE attention + BN + GELU + Dropout."""

    def __init__(self, in_c: int, out_c: int, ks: int = 7, stride: int = 2,
                 drop: float = 0.1, use_se: bool = True):
        super().__init__()
        pad = ks // 2
        self.conv1 = nn.Conv1d(in_c, out_c, ks, stride=stride, padding=pad,
                               bias=False)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, ks, stride=1, padding=pad,
                               bias=False)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.se = _SE1D(out_c) if use_se else nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        r = self.shortcut(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = self.bn2(self.conv2(x))
        x = self.se(x)
        return self.act(x + r)


class CSSTNet(nn.Module):
    """The proposed CSST-Net architecture.

    Signature: forward(x, x_baseline=None) -> logits  (ignores baseline --
    baseline statistics are used inside the CSST *augmentation*, not the
    architecture, which keeps the model baseline-invariant by design).

    Parameters
    ----------
    d               : number of physiological channels (3 for ECG+EDA+Resp)
    num_classes     : 3 for (baseline, stress, amusement) or 2 for stress-vs-rest
    conv_channels   : width schedule for residual conv blocks
    lstm_hidden     : hidden size of BiLSTM (doubled by bidirectionality)
    lstm_layers     : number of stacked BiLSTM layers
    dropout         : dropout probability in conv blocks and head
    use_se          : enable Squeeze-and-Excitation attention
    """

    def __init__(
        self,
        d: int,
        num_classes: int,
        conv_channels: Sequence[int] = (64, 128, 256),
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.2,
        use_se: bool = True,
    ):
        super().__init__()
        blocks = []
        in_c = d
        for oc in conv_channels:
            blocks.append(_ResBlock(in_c, oc, drop=dropout, use_se=use_se))
            in_c = oc
        self.convs = nn.Sequential(*blocks)
        self.lstm = nn.LSTM(
            input_size=in_c,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )
        feat_dim = 2 * lstm_hidden
        self.norm = nn.LayerNorm(feat_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self.feat_dim = feat_dim

    def features(self, x: Tensor) -> Tensor:
        """Return the (B, feat_dim) pooled feature representation."""
        x = x.transpose(1, 2)
        x = self.convs(x).transpose(1, 2)
        out, _ = self.lstm(x)
        rep = out.mean(dim=1)
        return self.norm(rep)

    def forward(self, x: Tensor, x_baseline: Optional[Tensor] = None) -> Tensor:
        return self.head(self.features(x))
