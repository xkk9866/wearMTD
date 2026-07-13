"""
CNN-BiLSTM baseline (Malviya & Mal 2022, IEEE SPECT).

A small hybrid temporal encoder: a stack of 1-D convolutions extracts local
features; a bidirectional LSTM aggregates them across time.  Used as one of
the literature baselines for WESAD LOSO.
"""
from __future__ import annotations

from torch import Tensor, nn


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, ks: int = 7, stride: int = 2,
                 drop: float = 0.1):
        super().__init__()
        pad = ks // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_c, out_c, ks, stride=stride, padding=pad),
            nn.BatchNorm1d(out_c),
            nn.GELU(),
            nn.Dropout(drop),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class CNNBiLSTM(nn.Module):
    """Malviya & Mal 2022 CNN-BiLSTM baseline (default hyper-parameters)."""

    def __init__(
        self,
        d: int,
        num_classes: int,
        conv_channels: tuple[int, ...] = (32, 64, 128),
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        convs = []
        in_c = d
        for oc in conv_channels:
            convs.append(_ConvBlock(in_c, oc, drop=dropout))
            in_c = oc
        self.convs = nn.Sequential(*convs)
        self.lstm = nn.LSTM(
            input_size=in_c,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * lstm_hidden),
            nn.Linear(2 * lstm_hidden, num_classes),
        )

    def forward(self, x: Tensor, x_baseline: Tensor | None = None) -> Tensor:
        x = x.transpose(1, 2)
        x = self.convs(x).transpose(1, 2)
        out, _ = self.lstm(x)
        rep = out.mean(dim=1)
        return self.head(rep)
