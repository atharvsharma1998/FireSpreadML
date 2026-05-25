"""
data/firms.py
NASA FIRMS (Fire Information for Resource Management System) data source.

Free MAP_KEY required — register at:
  https://firms.modaps.eosdis.nasa.gov/api/map_key/

Mode behavior (identical API endpoint, different date parameter):
  TRAIN / VALIDATE  →  FIRMS archive (VIIRS_SNPP_SP, any historical date)
  LIVE              →  FIRMS NRT     (VIIRS_SNPP_NRT, last 24 h, ~3 hr latency)

For Lahaina validation: pass timestamp=datetime(2023, 8, 8, 16, 30, UTC).
FIRMS archive will return VIIRS detections for Aug 8 2023.

Provides channels:
  fire_mask_t0   binary 0/1 raster of active fire cells
  fire_age       hours since first detection per cell (0 = unburned)
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import BBox, RunMode
from data.base import DataSource

logger = logging.getLogger(__name__)

# FIRMS REST API endpoints
_ARCHIVE_URL = (
    "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
    "/{key}/{source}/{bbox}/{days}/{date}"
)
_NRT_URL = (
    "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
    "/{key}/{source}/{bbox}/1"
)

_ARCHIVE_SOURCE = "VIIRS_SNPP_SP"   # standard processing (archive)
_NRT_SOURCE     = "VIIRS_SNPP_NRT"  # near-real-time (last 7 days)


class FIRMSDataSource(DataSource):
    """
    Rasterize VIIRS active fire point detections onto the target grid.

    Args:
        mode:                  RunMode
        map_key:               NASA FIRMS MAP_KEY (free registration)
        lookback_hours:        How many hours back to collect detections.
                               12 h is a good default for capturing the current fire front.
        confidence_threshold:  Minimum VIIRS confidence — 'low', 'nominal', or 'high'.
                               Use 'nominal' for most cases.
        cache_dir:             CSV response cache directory.
    """

    def __init__(
        self,
        mode: RunMode,
        map_key: str,
        lookback_hours: int = 48,
        confidence_threshold: str = "nominal",
        cache_dir: str = "cache/firms",
    ):
        super().__init__(mode)
        key = (map_key or "").strip()
        if not key or len(key) > 64 or ".." in key or "/" in key:
            raise ValueError(
                "Invalid FIRMS MAP key — expected ~32-character hex from "
                "https://firms.modaps.eosdis.nasa.gov/api/map_key/ "
                "(not an Earthdata token). Save it to firms_key.txt."
            )
        self.map_key = key
        self.lookback_hours = lookback_hours
        self.confidence_threshold = confidence_threshold
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def provides(self) -> list[str]:
        return ["fire_mask_t0", "fire_age"]

    # ------------------------------------------------------------------
    def fetch(
        self,
        bbox: BBox,
        timestamp: datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> dict[str, np.ndarray]:

        H, W = len(target_lats), len(target_lons)
        empty = {
            "fire_mask_t0": np.zeros((H, W), dtype=np.float32),
            "fire_age":     np.zeros((H, W), dtype=np.float32),
        }

        try:
            df = self._get_detections(bbox, timestamp)
        except Exception as exc:
            logger.error(f"FIRMS fetch failed: {exc}")
            return empty

        if df.empty:
            logger.info(f"No FIRMS detections for {bbox} around {timestamp}")
            return empty

        fire_mask = self._rasterize_mask(df, target_lats, target_lons, H, W)
        fire_age  = self._rasterize_age(df, timestamp, target_lats, target_lons, H, W)

        return {"fire_mask_t0": fire_mask, "fire_age": fire_age}

    # ------------------------------------------------------------------
    def _get_detections(self, bbox: BBox, timestamp: datetime) -> pd.DataFrame:
        """Fetch detection CSV from FIRMS API with local file cache."""
        min_lon, min_lat, max_lon, max_lat = bbox
        bbox_str = f"{min_lon:.4f},{min_lat:.4f},{max_lon:.4f},{max_lat:.4f}"
        date_str = timestamp.strftime("%Y-%m-%d")

        now_utc  = datetime.utcnow()
        age_days = (now_utc - timestamp).days
        days_key = 1 if age_days < 7 else min(max(1, self.lookback_hours // 24 + 1), 7)

        cache_file = (
            self.cache_dir
            / f"firms_{date_str}_d{days_key}_{bbox_str.replace(',', '_').replace('.', 'd')}.csv"
        )

        if cache_file.exists():
            logger.debug(f"FIRMS cache hit: {cache_file.name}")
            df = pd.read_csv(cache_file)
            return self._parse_and_filter(df, timestamp)

        if age_days < 7:
            url = _NRT_URL.format(
                key=self.map_key,
                source=_NRT_SOURCE,
                bbox=bbox_str,
            )
        else:
            # Archive request: fetch up to lookback_hours worth of days
            url = _ARCHIVE_URL.format(
                key=self.map_key,
                source=_ARCHIVE_SOURCE,
                bbox=bbox_str,
                days=days_key,
                date=date_str,
            )

        logger.info(f"Fetching FIRMS: {url}")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        text = resp.text.strip()
        if not text or text.startswith("<!") or "error" in text[:100].lower():
            logger.warning(f"FIRMS returned no valid data: {text[:200]}")
            return pd.DataFrame()

        df = pd.read_csv(StringIO(text))
        df = self._parse_and_filter(df, timestamp)

        if not df.empty:
            df.to_csv(cache_file, index=False)
        return df

    # ------------------------------------------------------------------
    def _parse_and_filter(self, df: pd.DataFrame, timestamp: datetime) -> pd.DataFrame:
        """Parse datetime column and filter by confidence + lookback window."""
        if df.empty or "latitude" not in df.columns:
            return pd.DataFrame()

        # Build datetime column
        if "acq_date" in df.columns and "acq_time" in df.columns:
            time_str = (
                df["acq_date"].astype(str) + " "
                + df["acq_time"].astype(str).str.zfill(4).apply(
                    lambda t: f"{t[:2]}:{t[2:]}"
                )
            )
            df["acq_datetime"] = pd.to_datetime(time_str, errors="coerce")
        else:
            df["acq_datetime"] = pd.NaT

        # Confidence filter
        if "confidence" in df.columns:
            conf_rank = {"low": 0, "nominal": 1, "high": 2, "l": 0, "n": 1, "h": 2}
            threshold = {"low": 0, "nominal": 1, "high": 2}.get(
                self.confidence_threshold, 1
            )
            df = df[
                df["confidence"].astype(str).str.lower().map(
                    lambda c: conf_rank.get(c, 1) >= threshold
                )
            ]

        # Time window filter — keep only detections in [cutoff, timestamp]
        # Upper bound prevents future satellite passes from leaking into past states.
        cutoff = timestamp - timedelta(hours=self.lookback_hours)
        if df["acq_datetime"].notna().any():
            df = df[
                df["acq_datetime"].isna() | (
                    (df["acq_datetime"] >= cutoff) &
                    (df["acq_datetime"] <= timestamp)
                )
            ]

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    def _rasterize_mask(
        self,
        df: pd.DataFrame,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> np.ndarray:
        """Convert point detections to binary 0/1 raster."""
        mask = np.zeros((H, W), dtype=np.float32)
        cell_h = abs(target_lats[1] - target_lats[0]) if H > 1 else 0.005
        cell_w = abs(target_lons[1] - target_lons[0]) if W > 1 else 0.005

        # VIIRS pixel ≈ 375 m — mark the detection cell and its immediate neighbours
        # to account for sub-pixel geolocation uncertainty
        radius = max(1, int(round(0.00375 / cell_h)))  # ≈375m radius in cells

        for _, row in df.iterrows():
            try:
                lat, lon = float(row["latitude"]), float(row["longitude"])
            except (ValueError, KeyError):
                continue

            ri = int(np.argmin(np.abs(target_lats - lat)))
            ci = int(np.argmin(np.abs(target_lons - lon)))

            r0, r1 = max(0, ri - radius), min(H, ri + radius + 1)
            c0, c1 = max(0, ci - radius), min(W, ci + radius + 1)
            mask[r0:r1, c0:c1] = 1.0

        return mask

    # ------------------------------------------------------------------
    def _rasterize_age(
        self,
        df: pd.DataFrame,
        timestamp: datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> np.ndarray:
        """
        Fire age in hours: how long ago was each cell first detected burning.
        Cells with no detection remain 0.
        """
        age = np.zeros((H, W), dtype=np.float32)

        if "acq_datetime" not in df.columns:
            return age

        for _, row in df.iterrows():
            try:
                lat, lon = float(row["latitude"]), float(row["longitude"])
                dt = row["acq_datetime"]
                if pd.isnull(dt):
                    continue
                dt = pd.Timestamp(dt).to_pydatetime()
            except (ValueError, KeyError, TypeError):
                continue

            hours_ago = max(0.0, (timestamp - dt).total_seconds() / 3600.0)

            ri = int(np.argmin(np.abs(target_lats - lat)))
            ci = int(np.argmin(np.abs(target_lons - lon)))

            r0, r1 = max(0, ri - 1), min(H, ri + 2)
            c0, c1 = max(0, ci - 1), min(W, ci + 2)

            existing = age[r0:r1, c0:c1]
            # Keep the earliest (largest age) detection per cell
            age[r0:r1, c0:c1] = np.where(
                existing > 0,
                np.maximum(existing, hours_ago),
                hours_ago,
            )

        return age
