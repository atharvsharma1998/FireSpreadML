"""
config.py
Central configuration for the fire spread ML pipeline.
All channel ordering, normalization stats, and scenario definitions live here.
The model is completely agnostic to RunMode — it only sees the tensor defined here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Tuple

# (min_lon, min_lat, max_lon, max_lat) in WGS-84
BBox = Tuple[float, float, float, float]


class RunMode(str, Enum):
    TRAIN    = "train"
    VALIDATE = "validate"   # historical reconstruction (e.g. Lahaina)
    LIVE     = "live"       # real-time inference


# ---------------------------------------------------------------------------
# Target grid
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GridConfig:
    """
    Defines the spatial resolution of the output feature tensor.
    0.005° ≈ 500 m at mid-latitudes — fine enough to resolve WUI structure
    without overwhelming memory on a single GPU.
    """
    resolution_deg: float = 0.005

    def shape(self, bbox: BBox) -> Tuple[int, int]:
        min_lon, min_lat, max_lon, max_lat = bbox
        nrows = max(1, int(round((max_lat - min_lat) / self.resolution_deg)))
        ncols = max(1, int(round((max_lon - min_lon) / self.resolution_deg)))
        return nrows, ncols


# ---------------------------------------------------------------------------
# Validation scenarios
# ---------------------------------------------------------------------------

# Lahaina / West Maui — August 8–9 2023 (multiple episodes on one day)
LAHAINA_BBOX: BBox = (-156.72, 20.83, -156.58, 20.96)   # downtown / WUI

# Morning upslope brush fire (Lahainaluna / Kuʻialua) — body cam ~06:39 HST
LAHAINA_UPSLOPE_BBOX: BBox = (-156.75, 20.86, -156.62, 20.96)
LAHAINA_IGNITION_UTC = datetime(2023, 8, 8, 16, 30)   # 06:30 HST Aug 8
LAHAINA_IGNITION_HST = datetime(2023, 8, 8, 6, 30)

# Town catastrophe — HI AG / FSRI investigation window (2:55 PM HST Aug 8 → 8:30 AM HST Aug 9)
LAHAINA_TOWN_IGNITION_UTC = datetime(2023, 8, 9, 0, 55)    # 14:55 HST Aug 8
LAHAINA_TOWN_END_UTC      = datetime(2023, 8, 9, 18, 30)   # 08:30 HST Aug 9

# Kula / Upcountry Maui fire — same day, different fuel/terrain
KULA_BBOX: BBox = (-156.40, 20.70, -156.28, 20.82)
KULA_IGNITION_UTC = datetime(2023, 8, 8, 10, 22)   # ~00:22 HST Aug 8 per FSRI timeline


def is_hawaii_bbox(bbox: BBox) -> bool:
    """True if bbox centroid falls within the Hawaiian islands."""
    min_lon, min_lat, max_lon, max_lat = bbox
    clat = (min_lat + max_lat) / 2
    clon = (min_lon + max_lon) / 2
    return 18.0 <= clat <= 23.5 and -162.0 <= clon <= -154.0


# ---------------------------------------------------------------------------
# Feature channels — ORDER IS SACRED
# The model, assembler, and dataset all share this exact ordering.
# Never add/remove channels without retraining from scratch.
# ---------------------------------------------------------------------------

CHANNEL_NAMES: list[str] = [
    # ── Weather (dynamic, from HRRR) ──────────────────────────  7 channels
    "wind_u",             # 0  u-component of wind at 10 m (m/s, positive = eastward)
    "wind_v",             # 1  v-component of wind at 10 m (m/s, positive = northward)
    "wind_speed",         # 2  |wind| = sqrt(u²+v²) (m/s)
    "temp_2m",            # 3  air temperature at 2 m (Kelvin)
    "rh_2m",              # 4  relative humidity at 2 m (%)
    "precip_24h",         # 5  accumulated precip last 24 h (mm)
    "vpd",                # 6  vapor pressure deficit (kPa)

    # ── Vegetation / fuel (semi-dynamic, from GEE + LANDFIRE) ─  4 channels
    "ndvi",               # 7  NDVI from Sentinel-2 or MODIS, −1 to 1
    "fuel_model",         # 8  LANDFIRE FBFM40 fuel class (0–40, encoded as float)
    "canopy_cover",       # 9  fractional canopy cover (0–1)
    "canopy_height",      # 10 canopy height (m)

    # ── Terrain (static, from SRTM) ───────────────────────────  3 channels
    "elevation",          # 11 elevation above sea level (m)
    "slope",              # 12 terrain slope (degrees, 0=flat)
    "aspect",             # 13 slope aspect (degrees, 0=N, 90=E, 180=S, 270=W)

    # ── Fire state (dynamic, from FIRMS/VIIRS) ────────────────  2 channels
    "fire_mask_t0",       # 14 current burn perimeter (binary 0/1)
    "fire_age",           # 15 hours since first detection per cell (0 = unburned)

    # ── Built environment (static, from OSM / MS Footprints) ──  3 channels
    "building_density",   # 16 fraction of cell covered by building footprints
    "road_density",       # 17 fraction of cell covered by roads
    "population",         # 18 persons per km²

    # ── Drought / fuel moisture (computed) ────────────────────  3 channels
    "kbdi",               # 19 Keetch-Byram Drought Index (0–800)
    "dead_fuel_1h",       # 20 1-hr timelag dead fuel moisture (%)
    "live_fuel_moisture", # 21 live fuel moisture content (%)

    # ── Extended weather (HRRR) ────────────────────────────────  2 channels
    "wind_gust",          # 22 surface wind gust (m/s) — key fire blow-up predictor
    "mixing_height",      # 23 planetary boundary layer height (m) — smoke/fire column

    # ── GOES geostationary fire detection ─────────────────────  2 channels
    "goes_fire_mask",     # 24 GOES-18/19 ABI FDC fire detection (binary 0/1, 5-min)
    "goes_fire_power",    # 25 GOES FDC Fire Radiative Power (MW, 0=no fire)

    # ── Official fire perimeter (WFIGS/NIFC) ──────────────────  1 channel
    "wfigs_perimeter",    # 26 current interagency fire perimeter (binary 0/1)
]

N_CHANNELS: int = len(CHANNEL_NAMES)   # 27


# ---------------------------------------------------------------------------
# Per-channel normalization stats (mean, std)
# Derived from CONUS fire events 2010–2022.
# Update these after computing from your actual training set.
# ---------------------------------------------------------------------------

CHANNEL_STATS: dict[str, Tuple[float, float]] = {
    "wind_u":             (   1.195,    2.533),
    "wind_v":             (  -0.113,    2.395),
    "wind_speed":         (   3.609,    1.836),
    "temp_2m":            ( 283.751,   16.174),
    "rh_2m":              (  49.376,   19.660),
    "precip_24h":         (   0.228,    0.420),
    "vpd":                (   1.092,    1.114),
    "ndvi":               (   0.300,    0.000),
    "fuel_model":         (  55.907,   62.661),
    "canopy_cover":       (  47.026,   34.132),
    "canopy_height":      (   9.143,    7.093),
    "elevation":          ( 768.746,  720.188),
    "slope":              (   4.903,    4.793),
    "aspect":             ( 180.717,  105.314),
    "fire_mask_t0":       (   0.000,    1.000),
    "fire_age":           (   0.000,    0.000),
    "building_density":   (   0.030,    0.172),
    "road_density":       (   0.081,    0.273),
    "population":         (  10.000,    1.000),   # std≠0 so z-score works when flat
    "kbdi":               ( 437.917,  128.482),
    "dead_fuel_1h":       (  10.014,    4.460),
    "live_fuel_moisture": (  75.378,   11.042),
    # Extended HRRR channels — estimated stats (update after compute_norm_stats)
    "wind_gust":          (   6.200,    3.500),
    "mixing_height":      (1250.000,  850.000),
    # GOES FDC — same sparsity as FIRMS fire_mask (~0.4% pixels active)
    "goes_fire_mask":     (   0.000,    1.000),
    "goes_fire_power":    (   0.000,    0.100),
    # WFIGS perimeter — larger fires, slightly more pixels than point detections
    "wfigs_perimeter":    (   0.000,    1.000),
}

# Channel index lookup (convenience)
CH: dict[str, int] = {name: i for i, name in enumerate(CHANNEL_NAMES)}
