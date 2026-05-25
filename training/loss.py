"""
training/loss.py
Composite loss function for fire spread prediction.

    L_total = α·BCE + β·Dice + γ·Physics + δ·Tversky

Components:
─────────────────────────────────────────────────────────────────────
  BCE       Binary cross-entropy with logits.  Pixel-wise; fast convergence.

  Dice      Soft Dice loss.  Penalises perimeter shape mismatch rather than
            individual pixel errors.  Crucial for class imbalance (fire is rare).

  Physics   Rothermel rate-of-spread residual.  Encodes the physics prior that
            predicted spread should be consistent with surface fire spread rate
            given wind speed and slope.  Computed at fire-front cells only.

  Tversky   Tversky loss (α=0.3, β=0.7).  Penalises false negatives more
            strongly than false positives — better to over-predict fire extent
            than to miss burning cells.  Used as a training aid alongside Dice.

All components operate on raw logits (before sigmoid) for numerical stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CH, CHANNEL_STATS


# ─────────────────────────────────────────────────────────────────────────────
# Individual loss components
# ─────────────────────────────────────────────────────────────────────────────

def bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Binary cross-entropy with logits, mean-reduced over all pixels."""
    pw = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pw, reduction="mean"
    )


def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1.0,
) -> torch.Tensor:
    """
    Soft Dice loss.

    Dice = 1 - (2·|P∩T| + ε) / (|P| + |T| + ε)

    'Soft' because it operates on sigmoid probabilities rather than hard
    binary decisions — this keeps the loss differentiable everywhere.
    """
    probs   = torch.sigmoid(logits)
    targets = targets.float()

    # Flatten spatial dims: (B, 1, H, W) → (B, H*W)
    probs_f   = probs.view(probs.size(0), -1)
    targets_f = targets.view(targets.size(0), -1)

    intersection = (probs_f * targets_f).sum(dim=1)
    dice = (2.0 * intersection + smooth) / (
        probs_f.sum(dim=1) + targets_f.sum(dim=1) + smooth
    )
    return 1.0 - dice.mean()


def tversky_loss(
    logits:  torch.Tensor,
    targets: torch.Tensor,
    alpha:   float = 0.3,   # FP weight
    beta:    float = 0.7,   # FN weight (higher → penalise missed fire more)
    smooth:  float = 1.0,
) -> torch.Tensor:
    """
    Tversky loss — generalisation of Dice with asymmetric FP/FN weighting.

    For fire spread, missing actual fire cells (false negatives) is more
    costly than over-predicting, so β > α.
    """
    probs   = torch.sigmoid(logits)
    targets = targets.float()

    p_f = probs.view(probs.size(0), -1)
    t_f = targets.view(targets.size(0), -1)

    tp = (p_f * t_f).sum(dim=1)
    fp = (p_f * (1 - t_f)).sum(dim=1)
    fn = ((1 - p_f) * t_f).sum(dim=1)

    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return 1.0 - tversky.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Rothermel physics residual
# ─────────────────────────────────────────────────────────────────────────────

def rothermel_ros(
    wind_speed: torch.Tensor,   # (B, H, W) in m/s
    slope_deg:  torch.Tensor,   # (B, H, W) in degrees
    fuel_model: torch.Tensor,   # (B, H, W) FBFM40 code 0–39
) -> torch.Tensor:
    """
    Simplified Rothermel (1972) surface fire rate-of-spread (m/min).

    This is a physics-informed approximation — not the full Rothermel model
    (which requires 13+ fuel parameters per class) but captures the dominant
    sensitivities: wind and slope are the primary spread accelerators.

    ROS = ROS_0 · (1 + φ_w + φ_s)

    where:
        ROS_0    ≈ fuel-class base spread rate (m/min)
        φ_w      = wind coefficient   ∝ wind_speed^1.8
        φ_s      = slope coefficient  ∝ tan(slope)^2

    Args:
        wind_speed: 10-m wind speed (m/s).  (B, H, W)
        slope_deg:  Terrain slope (degrees). (B, H, W)
        fuel_model: FBFM40 fuel class.       (B, H, W)

    Returns:
        Predicted ROS in m/min.  (B, H, W)
    """
    # ── Fuel-class lookup: base ROS (m/min) at zero wind/slope
    # Approximate values from Scott & Burgan (2005) FBFM40 descriptions.
    # Key classes: GR1–GR9 (grasses), SH1–SH9 (shrub), TU1–TU5 (timber-understory)
    # For a complete lookup table, replace this with the actual fuel parameter CSV.
    #
    # Map FBFM40 index → approximate base ROS (m/min)
    # Indices 0–9 ≈ grass types (fast), 10–19 ≈ shrub (moderate), 20+ ≈ timber (slow)
    ros0_table = torch.tensor([
        # GR1–9 (grasses, fast)
        0.5, 1.5, 3.0, 2.0, 4.5, 3.5, 5.0, 6.0, 8.0,
        # GS1–4 (grass-shrub)
        1.0, 1.5, 2.5, 3.5,
        # SH1–9 (shrub, moderate)
        0.8, 1.2, 1.5, 2.0, 0.6, 2.5, 0.9, 1.4, 1.8,
        # TU1–5 (timber understory)
        0.4, 0.6, 0.8, 0.3, 0.5,
        # TL1–9 (timber litter, slow)
        0.2, 0.3, 0.3, 0.2, 0.2, 0.4, 0.3, 0.3, 0.3,
        # SB1–4 (slash-blowdown)
        0.3, 0.4, 0.5, 0.4,
        # NB1–2 (non-burnable)
        0.0, 0.0,
    ], device=wind_speed.device)

    # Clamp fuel index to table bounds
    idx = fuel_model.long().clamp(0, len(ros0_table) - 1)
    ros0 = ros0_table[idx]                           # (B, H, W)

    # Wind coefficient  φ_w  (Rothermel eq. 47, simplified)
    # φ_w = C · (3.281 · U)^B  where C, B are fuel-class constants
    # Simplified: use mean C=7.47, B=0.566 (grass typical)
    U_ftmin = wind_speed * 196.85     # m/s → ft/min
    phi_w = 7.47 * (U_ftmin.clamp(0) ** 0.566)

    # Slope coefficient  φ_s  (Rothermel eq. 51)
    slope_rad = torch.deg2rad(slope_deg.clamp(0, 80))
    phi_s = 5.275 * torch.tan(slope_rad) ** 2

    ros = ros0 * (1.0 + phi_w + phi_s)
    return ros.clamp(0.0, 500.0)     # cap at 500 m/min


def physics_loss(
    logits:     torch.Tensor,   # (B, 1, H, W)
    targets:    torch.Tensor,   # (B, 1, H, W)
    features:   torch.Tensor,   # (B, T, N_CHANNELS, H, W) input sequence
) -> torch.Tensor:
    """
    Rothermel physics residual loss.

    Computes the ROS predicted by Rothermel from the input weather/terrain
    features, then computes the ROS implied by the model's predicted spread
    mask, and penalises the discrepancy at fire-front cells.

    The idea: near the fire front, model predictions should be geometrically
    consistent with the physics-based spread rate.  Far from the front (or
    in non-burnable cells), this loss has no effect.

    Args:
        logits:   Raw model output (B, 1, H, W).
        targets:  Ground-truth spread mask (B, 1, H, W).
        features: Input feature sequence (B, T, 22, H, W).
                  We use the last time step's features for ROS computation.

    Returns:
        Scalar physics residual loss.
    """
    last = features[:, -1]    # (B, N_CHANNELS, H, W) — use most recent conditions

    def _denorm(tensor: torch.Tensor, ch: str) -> torch.Tensor:
        """Undo z-score normalization to recover physical units."""
        mean, std = CHANNEL_STATS[ch]
        return tensor * std + mean

    wind_speed = _denorm(last[:, CH["wind_speed"]], "wind_speed")  # (B, H, W) m/s
    slope      = _denorm(last[:, CH["slope"]],      "slope")       # (B, H, W) degrees
    fuel       = _denorm(last[:, CH["fuel_model"]], "fuel_model")  # (B, H, W) FBFM40

    # Physics-predicted ROS (m/min)
    ros_phys = rothermel_ros(wind_speed, slope, fuel)  # (B, H, W)

    # Model-implied spread: regions with high probability near the current fire front
    probs = torch.sigmoid(logits).squeeze(1)           # (B, H, W)
    fire_mask = last[:, CH["fire_mask_t0"]]            # (B, H, W)

    # Focus loss on fire-front cells (transition zone: currently burning or nearby)
    front_weight = (probs * (1 - fire_mask) + fire_mask * (1 - probs)).detach()
    front_weight = front_weight.clamp(0, 1)

    # Implied ROS: high probability + high ROS should co-occur at the fire front
    # Penalise when model predicts high spread in low-ROS areas and vice versa
    ros_norm = ros_phys / (ros_phys.max().clamp(min=1.0))  # normalise to [0,1]
    phys_residual = F.mse_loss(
        probs  * front_weight,
        ros_norm * front_weight,
        reduction="mean",
    )
    return phys_residual


# ─────────────────────────────────────────────────────────────────────────────
# Combined loss
# ─────────────────────────────────────────────────────────────────────────────

class FireSpreadLoss(nn.Module):
    """
    Weighted combination of BCE, Dice, Tversky, and Rothermel physics loss.

    Recommended starting weights:
        alpha=1.0   (BCE)
        beta=1.0    (Dice)
        gamma=0.3   (Physics — up-weight after initial training)
        delta=0.5   (Tversky)

    The physics weight γ is typically ramped up during training:
    start at 0 for the first few epochs to let the model learn from data,
    then gradually increase to 0.3–0.5.

    Args:
        alpha:  Weight for BCE loss.
        beta:   Weight for Dice loss.
        gamma:  Weight for physics (Rothermel) residual.
        delta:  Weight for Tversky loss.
        tversky_alpha:  FP weight in Tversky (default 0.3).
        tversky_beta:   FN weight in Tversky (default 0.7).
    """

    def __init__(
        self,
        alpha:        float = 1.0,
        beta:         float = 1.0,
        gamma:        float = 0.0,    # physics — start at 0
        delta:        float = 0.5,
        tversky_alpha:float = 0.3,
        tversky_beta: float = 0.7,
        pos_weight:   float = 50.0,   # upweight fire pixels (~0.4% of all pixels)
    ):
        super().__init__()
        self.alpha         = alpha
        self.beta          = beta
        self.gamma         = gamma
        self.delta         = delta
        self.tversky_alpha = tversky_alpha
        self.tversky_beta  = tversky_beta
        self.pos_weight    = pos_weight

    # ------------------------------------------------------------------
    def forward(
        self,
        logits:   torch.Tensor,         # (B, 1, H, W)
        targets:  torch.Tensor,         # (B, 1, H, W) binary
        features: torch.Tensor | None = None,  # (B, T, N_CHANNELS, H, W) for physics
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Returns:
            total_loss:  Scalar tensor (backward-compatible).
            breakdown:   Dict of individual loss values (for logging).
        """
        targets = targets.float()

        l_bce     = bce_loss(logits, targets, self.pos_weight)
        l_dice    = soft_dice_loss(logits, targets)
        l_tversky = tversky_loss(
            logits, targets, self.tversky_alpha, self.tversky_beta
        )

        total = (
            self.alpha * l_bce
            + self.beta  * l_dice
            + self.delta * l_tversky
        )

        # Physics loss — only if features are provided and γ > 0
        l_phys = torch.tensor(0.0, device=logits.device)
        if self.gamma > 0 and features is not None:
            l_phys = physics_loss(logits, targets, features)
            total  = total + self.gamma * l_phys

        breakdown = {
            "bce":     l_bce.item(),
            "dice":    l_dice.item(),
            "tversky": l_tversky.item(),
            "physics": l_phys.item(),
            "total":   total.item(),
        }
        return total, breakdown

    def set_physics_weight(self, gamma: float) -> None:
        """Ramp up physics weight during training."""
        self.gamma = gamma
