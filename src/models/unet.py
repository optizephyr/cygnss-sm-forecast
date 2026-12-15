"""Minimal 2D U-Net spatial cross-paradigm baseline (< 400k parameters).

Architecture: 3 downsamplings (32 -> 16 -> 8 -> 4).
Input : x_patch (B, C_in, 32, 32)
Output: (B, T_out, 32, 32); sliding-window inference keeps center 16x16 with stride 16.
"""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.GELU(),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.GELU(),
    )


class MinimalUNet2D(nn.Module):
    """Lightweight 3-level 2D U-Net sized strictly under 400k parameters."""

    def __init__(self, c_in: int, t_out: int, base_ch: int = 24) -> None:
        super().__init__()
        self.enc1 = _conv_block(c_in, base_ch)
        self.enc2 = _conv_block(base_ch, base_ch * 2)
        self.enc3 = _conv_block(base_ch * 2, base_ch * 4)
        self.bottleneck = _conv_block(base_ch * 4, base_ch * 4)

        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = _conv_block(base_ch * 8, base_ch * 2)
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = _conv_block(base_ch * 4, base_ch)
        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=2, stride=2)
        self.dec1 = _conv_block(base_ch * 2, base_ch)
        self.out_conv = nn.Conv2d(base_ch, t_out, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)
