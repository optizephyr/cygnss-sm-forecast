"""Core baseline 2-layer LSTM (Stage 1) and Encoder-Decoder LSTM (Stage 2/3).

Tensor contract:
  - Stage 1 (`DirectLSTM`):
      x_hist: (B, T_in, C_hist), x_static: (B, C_static=9) -> (B, T_out)
  - Stage 2/3 (`EncDecLSTM`):
      x_hist: (B, T_in, C_hist), x_fut: (B, T_out, C_fut), x_static: (B, 9 or 12) -> (B, T_out)
"""

from __future__ import annotations

import torch
from torch import nn


class DirectLSTM(nn.Module):
    """2-layer direct multi-step LSTM for Stage 1 (no future meteorology)."""

    def __init__(
        self,
        c_hist: int,
        c_static: int,
        t_out: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=c_hist + c_static,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, t_out),
        )

    def forward(self, x_hist: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        t_in = x_hist.shape[1]
        s_rep = x_static.unsqueeze(1).expand(-1, t_in, -1)
        out, _ = self.lstm(torch.cat([x_hist, s_rep], dim=-1))
        return self.head(out[:, -1, :])


class EncDecLSTM(nn.Module):
    """2-layer Encoder-Decoder LSTM for Stage 2/3 with daily future meteorological forcing."""

    def __init__(
        self,
        c_hist: int,
        c_fut: int,
        c_static: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        lead0: bool = False,
    ) -> None:
        super().__init__()
        self.lead0 = lead0
        self.encoder = nn.LSTM(
            input_size=c_hist + c_static,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=c_fut + c_static,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        x_hist: torch.Tensor,
        x_fut: torch.Tensor,
        x_static: torch.Tensor,
    ) -> torch.Tensor:
        if self.lead0:
            x_fut = torch.zeros_like(x_fut[:, :1])
        s_enc = x_static.unsqueeze(1).expand(-1, x_hist.shape[1], -1)
        _, state = self.encoder(torch.cat([x_hist, s_enc], dim=-1))

        s_dec = x_static.unsqueeze(1).expand(-1, x_fut.shape[1], -1)
        dec_out, _ = self.decoder(torch.cat([x_fut, s_dec], dim=-1), state)
        return self.head(dec_out).squeeze(-1)
