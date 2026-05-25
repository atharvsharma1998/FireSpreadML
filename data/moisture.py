"""
data/moisture.py
Physics-based fuel moisture and drought index computations.
All functions operate on NumPy arrays (vectorised over the spatial grid).

References:
  Nelson (2000)    — 1-hr dead fuel moisture from T and RH
  Keetch & Byram (1968), Crane (1982) — KBDI drought index
  Yebra et al. (2013) — live fuel moisture from remote sensing
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Dead fuel moisture
# ---------------------------------------------------------------------------

def dead_fuel_moisture_1h(
    temp_c: np.ndarray,
    rh: np.ndarray,
) -> np.ndarray:
    """
    1-hour timelag dead fuel moisture content (%).

    Fine fuels (grass, needles, twigs < 0.6 cm) equilibrate with ambient
    temperature and humidity in roughly one hour — hence '1-hr timelag'.

    Uses the Nelson (2000) piecewise equilibrium moisture content (EMC) model.
    Below 10% RH:   EMC = 0.03229 + 0.281073·RH − 0.000578·T·RH
    10–50% RH:      EMC = 2.22749 + 0.160107·RH − 0.014784·T
    Above 50% RH:   EMC = 21.0606 + 0.005565·RH² − 0.00035·RH·T − 0.483199·RH

    Args:
        temp_c: Air temperature in Celsius  (H, W)
        rh:     Relative humidity in %      (H, W)
    Returns:
        1-hr fuel moisture (%)              (H, W)  float32
    """
    rh   = np.clip(rh,   0.0, 100.0)
    temp = np.clip(temp_c, -40.0, 60.0)

    emc = np.where(
        rh < 10.0,
        0.03229 + 0.281073 * rh - 0.000578 * temp * rh,
        np.where(
            rh < 50.0,
            2.22749 + 0.160107 * rh - 0.014784 * temp,
            21.0606 + 0.005565 * rh**2 - 0.000350 * rh * temp - 0.483199 * rh,
        ),
    )
    return np.clip(emc, 0.0, 100.0).astype(np.float32)


# ---------------------------------------------------------------------------
# KBDI drought index
# ---------------------------------------------------------------------------

def kbdi_step(
    precip_mm: np.ndarray,
    max_temp_c: np.ndarray,
    prev_kbdi: np.ndarray,
    mean_annual_precip_mm: float = 900.0,
) -> np.ndarray:
    """
    One daily step of the Keetch-Byram Drought Index (0–800).

    KBDI measures the moisture deficit in the top 200 mm of soil.
    Higher value → drier conditions → higher fire danger.
    Typical thresholds:
        0–200   low fire danger
        200–400 moderate
        400–600 high
        600–800 extreme / critical (Lahaina was ~700 on Aug 8 2023)

    Original formula from Keetch & Byram (1968), corrected by Crane (1982).

    Args:
        precip_mm:             24-h precipitation (mm)        (H, W)
        max_temp_c:            Maximum daily temperature (°C) (H, W)
        prev_kbdi:             Previous day's KBDI            (H, W)
        mean_annual_precip_mm: Climatological MAP (mm/year)   scalar
    Returns:
        Updated KBDI                                          (H, W) float32

    Note: For single-snapshot use (i.e., no daily loop), initialise
    prev_kbdi from historical data or use the default of 400 as a
    neutral prior.  For the Lahaina validation, use the KBDI estimate
    from Hawaii DLNR fire danger reports for Aug 7 2023 (~680–700).
    """
    # Net effective rainfall (first 5 mm is canopy interception)
    net_rain = np.maximum(precip_mm - 5.0, 0.0)

    # Convert temperature and MAP to imperial units (original formula uses °F, inches)
    temp_f = max_temp_c * 9.0 / 5.0 + 32.0
    r_in   = mean_annual_precip_mm / 25.4     # mm → inches

    # Daily evapotranspiration potential increment
    dq = (
        (800.0 - prev_kbdi)
        * (0.968 * np.exp(0.0875 * temp_f + 1.5552) - 8.30)
        / (1.0 + 10.88 * np.exp(-0.001736 * r_in))
        * 0.001
    )
    dq = np.maximum(dq, 0.0)

    # Rain reduces KBDI; ETP increases it
    kbdi = prev_kbdi - net_rain * 100.0 / 25.4 + dq
    return np.clip(kbdi, 0.0, 800.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Live fuel moisture (from remote sensing)
# ---------------------------------------------------------------------------

def live_fuel_moisture(
    ndvi: np.ndarray,
    precip_30d_mm: np.ndarray,
    temp_c: np.ndarray,
) -> np.ndarray:
    """
    Empirical live fuel moisture content (LFM, %).

    Approximates the Yebra et al. (2013) global retrieval algorithm using
    readily-available GEE variables.  Not as accurate as their full RTM
    inversion, but sufficient for use as a model feature.

    Interpretation:
        < 30%    critically dry (unusual, sub-senescent)
        30–80%   dry — elevated fire risk
        80–120%  moderate
        > 120%   green — low spread risk
        > 200%   very green (e.g., tropical vegetation)

    Args:
        ndvi:          NDVI (−1 to 1)                      (H, W)
        precip_30d_mm: Accumulated precipitation, 30 d (mm)(H, W)
        temp_c:        Mean air temperature (°C)            (H, W)
    Returns:
        Estimated LFM (%)                                   (H, W) float32
    """
    ndvi_clamp   = np.clip(ndvi, -0.2, 1.0)
    precip_clamp = np.clip(precip_30d_mm, 0.0, 300.0)
    temp_clamp   = np.clip(temp_c, -20.0, 50.0)

    lfm = (
        30.0
        + ndvi_clamp   * 150.0                            # vegetation greenness
        + np.log1p(precip_clamp) * 12.0                  # recent rainfall
        - temp_clamp   * 0.5                              # temperature drying effect
    )
    return np.clip(lfm, 10.0, 350.0).astype(np.float32)
