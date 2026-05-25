"""
models/unet.py
U-Net encoder/decoder — spatial backbone of the fire spread model.

The encoder extracts multi-scale fire/fuel/terrain features from the
22-channel input tensor.  The decoder reconstructs a per-cell spread
probability map at the original resolution.

Architecture:
    Encoder: 4 downsampling blocks  (22 → 64 → 128 → 256 → 512 channels)
    Bottleneck: 512 → 1024 channels
    Decoder: 4 upsampling blocks with skip connections (1024 → 512 → 256 → 128 → 64)
    Head: 1×1 conv → output channels (1 for spread probability)

Skip connections carry spatial context from encoder to decoder, which is
critical for precise fire perimeter localisation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two consecutive Conv→BN→ReLU blocks (the canonical U-Net unit)."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int | None = None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """MaxPool → DoubleConv (spatial downsampling ×2)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    """
    Bilinear upsample + DoubleConv with skip connection.

    We use bilinear upsampling rather than transposed convolution to avoid
    checkerboard artifacts in the predicted fire perimeter.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor
    ) -> torch.Tensor:
        x = self.up(x)

        # Pad if spatial dims don't match exactly (odd input sizes)
        dh = skip.size(-2) - x.size(-2)
        dw = skip.size(-1) - x.size(-1)
        if dh != 0 or dw != 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])

        return self.conv(torch.cat([skip, x], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# U-Net
# ─────────────────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """
    U-Net for single-timestep spatial feature extraction.

    Used as the *spatial encoder* stage of FireSpreadModel.
    Can also be used standalone as a single-frame fire spread predictor
    (set return_bottleneck=False, out_channels=1).

    Args:
        in_channels:       Number of input feature channels (22).
        out_channels:      Number of output channels.  Use 1 for spread prob.
        base_features:     Feature count at the first encoder level (default 64).
        return_bottleneck: If True, return the bottleneck feature map
                           (for use by ConvLSTM) instead of the decoder output.
        dropout:           Dropout probability in the bottleneck (0 = off).
    """

    def __init__(
        self,
        in_channels:       int   = 22,
        out_channels:      int   = 1,
        base_features:     int   = 64,
        return_bottleneck: bool  = False,
        dropout:           float = 0.0,
    ):
        super().__init__()
        F = base_features                  # shorthand
        self.return_bottleneck = return_bottleneck

        # ── Encoder ────────────────────────────────────────────────────
        self.inc   = DoubleConv(in_channels, F)      # 22→F,   same res
        self.down1 = Down(F,     F * 2)              # F→2F,   /2
        self.down2 = Down(F * 2, F * 4)              # 2F→4F,  /4
        self.down3 = Down(F * 4, F * 8)              # 4F→8F,  /8

        # ── Bottleneck ──────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(F * 8, F * 16),               # 8F→16F, /16
            nn.Dropout2d(dropout),
        )
        self.bottleneck_channels = F * 16

        # ── Decoder (only built if not returning bottleneck) ────────────
        if not return_bottleneck:
            self.up1 = Up(F * 16, F * 8,  F * 8)
            self.up2 = Up(F * 8,  F * 4,  F * 4)
            self.up3 = Up(F * 4,  F * 2,  F * 2)
            self.up4 = Up(F * 2,  F,      F)
            self.head = nn.Conv2d(F, out_channels, kernel_size=1)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_channels, H, W)
        Returns:
            If return_bottleneck=True:  (B, base_features*16, H/16, W/16)
            Else:                       (B, out_channels, H, W) — raw logits
        """
        # Encoder with skip connections
        s1 = self.inc(x)          # (B, F,    H,    W)
        s2 = self.down1(s1)       # (B, 2F,   H/2,  W/2)
        s3 = self.down2(s2)       # (B, 4F,   H/4,  W/4)
        s4 = self.down3(s3)       # (B, 8F,   H/8,  W/8)

        bn = self.bottleneck(s4)  # (B, 16F,  H/16, W/16)

        if self.return_bottleneck:
            return bn

        # Decoder
        x = self.up1(bn, s4)      # (B, 8F,   H/8,  W/8)
        x = self.up2(x,  s3)      # (B, 4F,   H/4,  W/4)
        x = self.up3(x,  s2)      # (B, 2F,   H/2,  W/2)
        x = self.up4(x,  s1)      # (B, F,    H,    W)
        return self.head(x)       # (B, out,  H,    W)  ← raw logits

    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list]:
        """
        Encoder-only forward pass — returns (bottleneck, skip_list).
        Used when ConvLSTM processes the bottleneck across time steps
        and the decoder runs only once on the final hidden state.
        """
        s1 = self.inc(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        bn = self.bottleneck(s4)
        return bn, [s1, s2, s3, s4]

    def decode(
        self, bn: torch.Tensor, skips: list[torch.Tensor]
    ) -> torch.Tensor:
        """Decoder-only — takes bottleneck + skip list, returns logits."""
        s1, s2, s3, s4 = skips
        x = self.up1(bn, s4)
        x = self.up2(x,  s3)
        x = self.up3(x,  s2)
        x = self.up4(x,  s1)
        return self.head(x)
