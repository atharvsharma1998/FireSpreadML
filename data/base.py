"""
data/base.py
Abstract base class every data source must implement.

The key contract:
  fetch(bbox, timestamp, target_lats, target_lons) -> dict[channel_name, 2D_array]

All arrays returned MUST:
  - Have shape (len(target_lats), len(target_lons))
  - Be float32
  - Use np.nan for missing/unavailable cells (never raise on missing data)
  - Be on the WGS-84 geographic grid defined by target_lats / target_lons
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np

from config import BBox, RunMode


class DataSource(ABC):

    def __init__(self, mode: RunMode):
        self.mode = mode

    @abstractmethod
    def fetch(
        self,
        bbox: BBox,
        timestamp: datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """
        Return a dict of {channel_name: 2D float32 array (H, W)}.
        Missing channels should be filled with np.nan, not raise.
        """
        ...

    @property
    @abstractmethod
    def provides(self) -> list[str]:
        """List of channel names this source can produce."""
        ...

    # ------------------------------------------------------------------
    # Shared helpers available to all subclasses
    # ------------------------------------------------------------------

    @staticmethod
    def _empty(H: int, W: int) -> np.ndarray:
        """Return a (H, W) float32 array of NaN (missing / unavailable channel).
        The assembler fills NaN with the channel mean before normalization."""
        return np.full((H, W), np.nan, dtype=np.float32)

    @staticmethod
    def _regrid_unstructured(
        src_lons: np.ndarray,
        src_lats: np.ndarray,
        src_vals: np.ndarray,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> np.ndarray:
        """
        Interpolate from an unstructured (scattered) source grid
        to a regular (target_lats × target_lons) grid using scipy griddata.

        Used by HRRR (Lambert Conformal native grid → lat/lon).
        """
        from scipy.interpolate import griddata

        finite = np.isfinite(src_vals.ravel())
        lon_grid, lat_grid = np.meshgrid(target_lons, target_lats)

        result = griddata(
            points=(src_lons.ravel()[finite], src_lats.ravel()[finite]),
            values=src_vals.ravel()[finite],
            xi=(lon_grid, lat_grid),
            method="linear",
            fill_value=np.nan,
        )
        return result.astype(np.float32)

    @staticmethod
    def _regrid_regular(
        src_lats: np.ndarray,
        src_lons: np.ndarray,
        src_vals: np.ndarray,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> np.ndarray:
        """
        Bilinear interpolation from one regular grid to another.
        src_lats must be 1-D and monotonically increasing.
        """
        from scipy.interpolate import RegularGridInterpolator

        # Ensure ascending lat order
        if src_lats[0] > src_lats[-1]:
            src_lats = src_lats[::-1]
            src_vals = src_vals[::-1, :]

        interp = RegularGridInterpolator(
            (src_lats, src_lons),
            src_vals.astype(np.float64),
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        lon_grid, lat_grid = np.meshgrid(target_lons, target_lats)
        return interp((lat_grid, lon_grid)).astype(np.float32)
