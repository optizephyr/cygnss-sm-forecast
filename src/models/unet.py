"""Minimal 2D U-Net spatial cross-paradigm baseline (< 400k parameters).

Architecture: 3 downsamplings (32 -> 16 -> 8 -> 4), default `base_ch = 16` (243.7k - 271.6k params).
Input : x_patch (B, C_in, 32, 32)
Output: (B, T_out, 32, 32); sliding-window inference keeps center 16x16 with stride 16 and aligns
        the final window flush with right/bottom ROI edges (averaging overlaps) for 100% coverage.
"""

from __future__ import annotations

from configs.constants import UNET_BASE_CH, UNET_CENTER_SIZE, UNET_STRIDE


def count_unet_params_analytical(c_in: int, t_out: int, base_ch: int = UNET_BASE_CH) -> int:
    """Exact trainable parameter count of MinimalUNet2D (works without importing torch)."""
    def _conv_block(ci: int, co: int) -> int:
        # 2x (Conv2d 3x3 bias=False + BatchNorm2d weight & bias)
        return (ci * co * 9 + 2 * co) + (co * co * 9 + 2 * co)

    def _conv_t(ci: int, co: int) -> int:
        # ConvTranspose2d 2x2 bias=True
        return ci * co * 4 + co

    total = 0
    total += _conv_block(c_in, base_ch)
    total += _conv_block(base_ch, base_ch * 2)
    total += _conv_block(base_ch * 2, base_ch * 4)
    total += _conv_block(base_ch * 4, base_ch * 4)
    total += _conv_t(base_ch * 4, base_ch * 4)
    total += _conv_block(base_ch * 8, base_ch * 2)
    total += _conv_t(base_ch * 2, base_ch * 2)
    total += _conv_block(base_ch * 4, base_ch)
    total += _conv_t(base_ch, base_ch)
    total += _conv_block(base_ch * 2, base_ch)
    total += base_ch * t_out + t_out  # 1x1 out_conv with bias
    return total


def sliding_window_tile_coords(
    h_roi: int,
    w_roi: int,
    center_size: int = UNET_CENTER_SIZE,
    stride: int = UNET_STRIDE,
) -> list[tuple[int, int]]:
    """Return top-left (r0, c0) coordinates of 16x16 center tiles in ROI space guaranteeing 100% coverage.

    Because R1 (39x130), R2 (86x117), and R3 (62x57) are not divisible by 16, the final tile along
    each axis is shifted inward flush with (h_roi - center_size, w_roi - center_size); overlapping
    center regions are averaged during mosaic reconstruction.
    """
    if h_roi < center_size or w_roi < center_size:
        raise ValueError(f"ROI shape {(h_roi, w_roi)} smaller than center_size={center_size}")

    def _axis_starts(length: int) -> list[int]:
        starts = list(range(0, length - center_size + 1, stride))
        last = length - center_size
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    r_starts = _axis_starts(h_roi)
    c_starts = _axis_starts(w_roi)
    return [(r, c) for r in r_starts for c in c_starts]


try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - allows contract tests without torch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if nn is not None:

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
        """Lightweight 3-level 2D U-Net sized strictly under 400k parameters (base_ch=16)."""

        def __init__(self, c_in: int, t_out: int, base_ch: int = UNET_BASE_CH) -> None:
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
