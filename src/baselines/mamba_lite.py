"""
MambaLite
---------
A lightweight implementation of a selective state-space block in the spirit
of Mamba (Gu and Dao 2023) / ASSM (Adaptive State-Space Mamba, 2025).

This is NOT a faithful reproduction of the CUDA-optimised Mamba kernel; it
captures the key idea (input-dependent A_t, B_t, C_t evolving a hidden state
through a linear recurrence) in pure PyTorch so that it runs on any hardware
without third-party deps.  For our comparison this is a perfectly adequate
representative of the state-space family of baselines.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class _SSMBlock(nn.Module):
    def __init__(self, dim: int, state: int = 16, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.state = state
        # input-dependent parameters
        self.param_proj = nn.Linear(dim, 2 * state + dim)     # B, C, dt_bias
        self.delta = nn.Linear(dim, dim)                      # per-channel dt
        self.norm = nn.LayerNorm(dim)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, state + 1, dtype=torch.float32))
            .unsqueeze(0).repeat(dim, 1)
        )
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x : (B, T, D)
        B, T, D = x.shape
        S = self.state
        xn = self.norm(x)
        proj = self.param_proj(xn)
        Bp = proj[..., :S]                                    # (B, T, S)
        Cp = proj[..., S : 2 * S]                             # (B, T, S)
        dt = torch.nn.functional.softplus(self.delta(xn))     # (B, T, D)

        # A : (D, S) -- negative real
        A = -self.A_log.exp()                                 # (D, S)
        # discretise: dA = exp(A * dt), dB = dt * B
        dA = torch.exp(A.unsqueeze(0).unsqueeze(0) * dt.unsqueeze(-1))
        dB = dt.unsqueeze(-1) * Bp.unsqueeze(2)               # (B, T, D, S)

        h = x.new_zeros(B, D, S)
        ys = []
        for t in range(T):
            u = xn[:, t].unsqueeze(-1)                        # (B, D, 1)
            h = dA[:, t] * h + dB[:, t] * u                   # (B, D, S)
            y = (h * Cp[:, t].unsqueeze(1)).sum(-1)           # (B, D)
            ys.append(y)
        y = torch.stack(ys, dim=1)                            # (B, T, D)
        return x + self.drop(self.out(y))


class MambaLite(nn.Module):
    def __init__(
        self,
        d: int,
        num_classes: int,
        dim: int = 64,
        depth: int = 2,
        state: int = 16,
        dropout: float = 0.1,
        stride: int = 64,
    ):
        """Pure-PyTorch approximation of Mamba (Gu and Dao, ICML 2024).

        A larger patch stride (16 instead of 4) is used so that the Python
        loop over time steps terminates in reasonable wall-clock time; for
        the 60-s windows at 64 Hz the resulting sequence length is 240.
        """
        super().__init__()
        self.stem = nn.Conv1d(d, dim, kernel_size=stride * 2,
                              stride=stride, padding=stride // 2)
        self.blocks = nn.ModuleList(
            [_SSMBlock(dim, state=state, dropout=dropout)
             for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: Tensor, x_baseline: Tensor | None = None) -> Tensor:
        x = x.transpose(1, 2)
        x = self.stem(x).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.head(x.mean(dim=1))
