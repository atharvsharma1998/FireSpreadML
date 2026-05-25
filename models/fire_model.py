"""
models/fire_model.py
FireSpreadModel — the full architecture.

┌──────────────────────────────────────────────────────────────────┐
│  Input sequence  (B, T, N_CHANNELS, H, W)                                │
│         │                                                        │
│  ┌──────▼───────┐  ← shared weights, applied to each time step  │
│  │  U-Net Enc.  │  encodes spatial fire/fuel/terrain features    │
│  └──────┬───────┘  → bottleneck (B, T, 1024, H/16, W/16)        │
│         │                                                        │
│  ┌──────▼───────┐                                                │
│  │   ConvLSTM   │  temporal integration across T steps           │
│  └──────┬───────┘  → final hidden (B, 512, H/16, W/16)          │
│         │                                                        │
│  ┌──────▼───────┐                                                │
│  │  U-Net Dec.  │  reconstruct to full resolution                │
│  └──────┬───────┘  → logits (B, 1, H, W)                        │
│         │                                                        │
│  Output: spread probability map  (B, 1, H, W)  [after sigmoid]  │
└──────────────────────────────────────────────────────────────────┘

Two usage patterns
──────────────────
1. Single-frame (T=1) — fastest, suitable for live inference:
       model(x.unsqueeze(1))   # x: (B,N_CHANNELS,H,W) → (B,1,H,W)

2. Multi-frame sequence (T>1) — best accuracy, used during training
   and Lahaina validation:
       model(seq)              # seq: (B,T,N_CHANNELS,H,W) → (B,1,H,W)
       The model predicts the spread mask at t = T+1.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from unet import UNet
from convlstm import ConvLSTM


class FireSpreadModel(nn.Module):
    """
    Args:
        in_channels:        Number of input feature channels (use N_CHANNELS from config).
        base_features:      Base feature count for U-Net (64 default).
        lstm_hidden_dims:   Hidden channel counts for each ConvLSTM layer.
        dropout:            Dropout probability in U-Net bottleneck.
        context_steps:      Expected number of input time steps (informational).
    """

    def __init__(
        self,
        in_channels:      int       = 27,
        base_features:    int       = 64,
        lstm_hidden_dims: list[int] = None,
        dropout:          float     = 0.1,
        context_steps:    int       = 6,
    ):
        super().__init__()
        self.context_steps = context_steps
        lstm_hidden_dims = lstm_hidden_dims or [512, 512]

        F = base_features
        bottleneck_ch = F * 16   # U-Net bottleneck channels (1024 for F=64)

        # ── Spatial encoder (shared weights across all time steps) ───────
        self.encoder = UNet(
            in_channels       = in_channels,
            return_bottleneck = True,
            base_features     = F,
            dropout           = dropout,
        )

        # ── Temporal module ───────────────────────────────────────────────
        self.convlstm = ConvLSTM(
            input_dim   = bottleneck_ch,
            hidden_dims = lstm_hidden_dims,
        )

        # ── Projection: LSTM output → U-Net bottleneck channels ──────────
        # ConvLSTM output may differ from bottleneck_ch; align them here
        lstm_out_ch = lstm_hidden_dims[-1]
        if lstm_out_ch != bottleneck_ch:
            self.project = nn.Sequential(
                nn.Conv2d(lstm_out_ch, bottleneck_ch, 1, bias=False),
                nn.BatchNorm2d(bottleneck_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.project = nn.Identity()

        # ── Spatial decoder ───────────────────────────────────────────────
        # We reuse the U-Net decoder by encoding a dummy frame to get skips,
        # then decoding from the LSTM output. The decoder is a separate UNet
        # instance (encoder weights are NOT shared with the decoder's up-blocks).
        self.decoder_unet = UNet(
            in_channels   = in_channels,
            out_channels  = 1,
            base_features = F,
            dropout       = dropout,
        )

        # Disable the decoder_unet's encoder — we only use its decode() path
        # (It is still called during the forward pass to get fresh skip connections
        #  from the last timestep's input frame, which is the most recent context.)

        self._init_weights()

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C, H, W)  — sequence of T feature tensors.
               If T=1, the ConvLSTM degenerates to a single step.

        Returns:
            logits: (B, 1, H, W) — raw spread probability logits.
                    Apply torch.sigmoid() for probabilities.
        """
        B, T, C, H, W = x.shape

        # ── Encode each time step with the shared U-Net encoder ──────────
        bottleneck_seq = []
        skips_last = None

        for t in range(T):
            frame_t = x[:, t]                     # (B, C, H, W)
            bn, skips = self.encoder.encode(frame_t)
            bottleneck_seq.append(bn)
            if t == T - 1:
                skips_last = skips              # keep skips from last frame

        # (B, T, bottleneck_ch, H/16, W/16)
        bn_seq = torch.stack(bottleneck_seq, dim=1)

        # ── Temporal integration ──────────────────────────────────────────
        # ConvLSTM returns the final hidden state: (B, lstm_hidden[-1], H/16, W/16)
        temporal_feat, _ = self.convlstm(bn_seq)

        # ── Project to decoder bottleneck channels ────────────────────────
        bn_out = self.project(temporal_feat)     # (B, bottleneck_ch, H/16, W/16)

        # ── Decode back to full resolution using last-frame skip connections
        logits = self.decoder_unet.decode(bn_out, skips_last)   # (B, 1, H, W)

        return logits

    # ------------------------------------------------------------------
    def predict(
        self,
        x:         torch.Tensor,
        threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience wrapper for inference.

        Args:
            x:         (B, T, C, H, W) or (B, C, H, W) for single frame.
            threshold: Decision threshold for binary spread mask.

        Returns:
            prob:  (B, 1, H, W) spread probability in [0, 1]
            mask:  (B, 1, H, W) binary mask (1 = predicted to burn)
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)     # add time dimension

        with torch.no_grad():
            logits = self(x)

        prob = torch.sigmoid(logits)
        mask = (prob >= threshold).float()
        return prob, mask

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """
        Kaiming He init for Conv2d, constant 1 for BN, zero for LSTM bias.
        The bias of the final head Conv2d is initialised to log(π/(1-π))
        where π = 0.02 (fire is rare — avoids outputting 50% everywhere).
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # Prior bias: fire occupies ~2% of cells
        import math
        prior = 0.02
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.out_channels == 1:
                if m.bias is not None:
                    nn.init.constant_(m.bias, math.log(prior / (1 - prior)))

    # ------------------------------------------------------------------
    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
