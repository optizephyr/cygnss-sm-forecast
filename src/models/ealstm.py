"""Entity-Aware LSTM (EA-LSTM) with optional multi-quantile probabilistic head (Pinball / CRPS)."""

from __future__ import annotations

import torch
from torch import nn

from configs.constants import QUANTILES


class EALSTMCell(nn.Module):
    """Kratzert et al. Entity-Aware LSTM cell: static attributes drive the input gate."""

    def __init__(self, c_dyn: int, c_static: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.static_input_gate = nn.Linear(c_static, hidden_size)
        self.dyn_gates = nn.Linear(c_dyn + hidden_size, 3 * hidden_size)

    def forward(
        self,
        x_t: torch.Tensor,
        i_gate: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        f_g, g_g, o_g = self.dyn_gates(torch.cat([x_t, h], dim=-1)).chunk(3, dim=-1)
        c_next = torch.sigmoid(f_g) * c + i_gate * torch.tanh(g_g)
        h_next = torch.sigmoid(o_g) * torch.tanh(c_next)
        return h_next, c_next


class EALSTMForecaster(nn.Module):
    """Upgrade model supporting both deterministic `(B, T_out)` and 7-quantile `(B, T_out, 7)` heads."""

    def __init__(
        self,
        c_hist: int,
        c_static: int,
        t_out: int,
        hidden_size: int = 128,
        dropout: float = 0.2,
        probabilistic: bool = False,
        quantiles: tuple[float, ...] = QUANTILES,
    ) -> None:
        super().__init__()
        self.t_out = t_out
        self.probabilistic = probabilistic
        self.quantiles = quantiles
        self.cell = EALSTMCell(c_hist, c_static, hidden_size)
        self.drop = nn.Dropout(dropout)
        out_dim = t_out * len(quantiles) if probabilistic else t_out
        self.head = nn.Linear(hidden_size, out_dim)

    def forward(self, x_hist: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        batch, t_in, _ = x_hist.shape
        device = x_hist.device
        h = torch.zeros(batch, self.cell.hidden_size, device=device)
        c = torch.zeros(batch, self.cell.hidden_size, device=device)
        i_gate = torch.sigmoid(self.cell.static_input_gate(x_static))
        for t in range(t_in):
            h, c = self.cell(x_hist[:, t, :], i_gate, h, c)
        out = self.head(self.drop(h))
        if self.probabilistic:
            return out.view(batch, self.t_out, len(self.quantiles))
        return out
