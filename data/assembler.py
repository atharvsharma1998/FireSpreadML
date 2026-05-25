"""
data/assembler.py
FeatureAssembler — the single choke-point between raw data sources and the model.

Key guarantee: get_tensor(timestamp) always returns a (N_CHANNELS, H, W) float32 tensor
regardless of RunMode, regardless of which sources are available.

Design principles:
  - Sources are polled in order; later sources can override earlier ones.
  - Missing channels are filled with the channel mean (safe for inference).
  - NaN-filling happens after all sources have contributed.
  - Normalisation is applied last, before returning to the Dataset.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import torch

from config import (
    BBox, GridConfig, RunMode,
    CHANNEL_NAMES, CHANNEL_STATS, N_CHANNELS, CH,
)
from data.base import DataSource

logger = logging.getLogger(__name__)


class FeatureAssembler:
    """
    Orchestrate all DataSource objects and produce the standardised feature tensor.

    Usage — identical for all three modes::

        # Build (do once per mode / bbox)
        assembler = FeatureAssembler(
            sources=[hrrr_source, static_source, firms_source, gee_source],
            mode=RunMode.VALIDATE,
            bbox=LAHAINA_BBOX,
        )

        # Fetch features at any timestamp — same call, same output shape
        tensor = assembler.get_tensor(datetime(2023, 8, 8, 16, 30))  # (N_CHANNELS, H, W)
        tensor = assembler.get_tensor(datetime.utcnow())              # (N_CHANNELS, H, W)

    Args:
        sources:      Ordered list of DataSource objects.
        mode:         RunMode.TRAIN / VALIDATE / LIVE.
        bbox:         (min_lon, min_lat, max_lon, max_lat).
        grid_config:  Spatial resolution. Default = 0.005° ≈ 500 m.
        normalize:    Apply per-channel z-score normalization.
    """

    def __init__(
        self,
        sources: list[DataSource],
        mode: RunMode,
        bbox: BBox,
        grid_config: Optional[GridConfig] = None,
        normalize: bool = True,
    ):
        self.sources     = sources
        self.mode        = mode
        self.bbox        = bbox
        self.grid_config = grid_config or GridConfig()
        self.normalize   = normalize

        min_lon, min_lat, max_lon, max_lat = bbox
        res = self.grid_config.resolution_deg

        self.target_lats = np.arange(min_lat,  max_lat,  res, dtype=np.float64)
        self.target_lons = np.arange(min_lon,  max_lon,  res, dtype=np.float64)
        self.H = len(self.target_lats)
        self.W = len(self.target_lons)

        logger.info(
            f"FeatureAssembler | mode={mode.value} | "
            f"grid={self.H}×{self.W} ({res}°) | bbox={bbox}"
        )

    # ------------------------------------------------------------------
    def get_tensor(self, timestamp: datetime) -> torch.Tensor:
        """
        Fetch all features for `timestamp` and return a (N_CHANNELS, H, W) float32 tensor.

        The tensor is always the same shape and channel order regardless of mode.
        Any missing data is filled with the channel's climatological mean before
        the tensor is returned — the model never sees NaN.
        """
        raw: dict[str, np.ndarray] = {}

        # ── Poll every source ────────────────────────────────────────────
        for source in self.sources:
            try:
                fetched = source.fetch(
                    bbox=self.bbox,
                    timestamp=timestamp,
                    target_lats=self.target_lats,
                    target_lons=self.target_lons,
                )
                for k, v in fetched.items():
                    if not isinstance(v, np.ndarray) or v.shape != (self.H, self.W):
                        logger.warning(
                            f"{type(source).__name__}: channel '{k}' has unexpected "
                            f"shape {getattr(v, 'shape', '?')}, skipping."
                        )
                        continue
                    raw[k] = v.astype(np.float32)
            except Exception as exc:
                logger.error(f"{type(source).__name__} raised: {exc}", exc_info=True)
                for ch in source.provides:
                    if ch not in raw:
                        raw[ch] = self._channel_fill(ch)

        # ── Derived channels (computed from other channels) ──────────────
        raw = self._compute_derived(raw)

        # ── Stack into canonical order ────────────────────────────────────
        planes: list[np.ndarray] = []
        for name in CHANNEL_NAMES:
            if name in raw:
                plane = raw[name]
            else:
                logger.debug(f"Channel '{name}' not provided by any source — using mean fill.")
                plane = self._channel_fill(name)
            planes.append(plane)

        tensor = np.stack(planes, axis=0)   # (N_CHANNELS=27, H, W)

        # ── Replace remaining NaNs with channel means ─────────────────────
        for i, name in enumerate(CHANNEL_NAMES):
            nan_mask = ~np.isfinite(tensor[i])
            if nan_mask.any():
                tensor[i][nan_mask] = CHANNEL_STATS[name][0]

        # ── Normalise ────────────────────────────────────────────────────
        if self.normalize:
            tensor = self._normalize(tensor)

        return torch.from_numpy(tensor).float()

    # ------------------------------------------------------------------
    def _compute_derived(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """
        Compute channels that are functions of other already-fetched channels.
        These are not served by any single DataSource — they depend on combining
        outputs from HRRR + GEE.
        """
        from data.moisture import dead_fuel_moisture_1h, kbdi_step, live_fuel_moisture

        H, W = self.H, self.W

        # ── 1-hr dead fuel moisture  (temp + RH → EMC) ──────────────────
        if "dead_fuel_1h" not in raw and "temp_2m" in raw and "rh_2m" in raw:
            temp_c = raw["temp_2m"] - 273.15
            raw["dead_fuel_1h"] = dead_fuel_moisture_1h(temp_c, raw["rh_2m"])

        # ── KBDI  (one-step approximation without full daily loop) ───────
        if "kbdi" not in raw and "temp_2m" in raw and "precip_24h" in raw:
            temp_c   = raw["temp_2m"] - 273.15
            prev_kbdi = np.full((H, W), 400.0, dtype=np.float32)
            raw["kbdi"] = kbdi_step(raw["precip_24h"], temp_c, prev_kbdi)

        # ── Live fuel moisture  (NDVI + precip + temp) ───────────────────
        if "live_fuel_moisture" not in raw and "ndvi" in raw and "precip_24h" in raw and "temp_2m" in raw:
            temp_c = raw["temp_2m"] - 273.15
            raw["live_fuel_moisture"] = live_fuel_moisture(
                raw["ndvi"], raw["precip_24h"], temp_c
            )

        return raw

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(tensor: np.ndarray) -> np.ndarray:
        """Per-channel z-score normalization using precomputed stats."""
        for i, name in enumerate(CHANNEL_NAMES):
            mean, std = CHANNEL_STATS[name]
            tensor[i] = (tensor[i] - mean) / (std if std > 0 else 1.0)
        return tensor

    def _channel_fill(self, name: str) -> np.ndarray:
        """Return a (H, W) array filled with the channel's climatological mean."""
        mean = CHANNEL_STATS.get(name, (0.0, 1.0))[0]
        return np.full((self.H, self.W), mean, dtype=np.float32)

    # ------------------------------------------------------------------
    @property
    def grid_lats(self) -> np.ndarray:
        return self.target_lats

    @property
    def grid_lons(self) -> np.ndarray:
        return self.target_lons
