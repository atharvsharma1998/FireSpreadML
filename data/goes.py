"""
data/goes.py
GOES ABI L2 Fire Detection & Characterization (FDCC) data source.

Downloads GOES-18 (West) or GOES-19 (East) ABI L2 FDCC (CONUS, 5-min cadence)
data from the NOAA public AWS S3 buckets — no authentication required.

Satellite selection is based on bbox center longitude:
  center_lon < -100  →  GOES-18 (West,  lon_origin = -137.0)
  center_lon >= -100 →  GOES-19 (East,  lon_origin = -75.0)

S3 paths:
  s3://noaa-goes18/ABI-L2-FDCC/{YYYY}/{DDD}/{HH}/
  s3://noaa-goes19/ABI-L2-FDCC/{YYYY}/{DDD}/{HH}/

Provides channels:
  goes_fire_mask   binary 0/1 float32 raster of active fire cells
  goes_fire_power  Fire Radiative Power in MW (0 where no fire)
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np

from config import BBox, RunMode
from data.base import DataSource

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Satellite configuration
# ---------------------------------------------------------------------------

# All GOES-R series satellites that carry ABI FDCC
_SAT_CFGS = {
    16: {"bucket": "noaa-goes16", "lon_origin": -75.2},
    17: {"bucket": "noaa-goes17", "lon_origin": -137.0},
    18: {"bucket": "noaa-goes18", "lon_origin": -137.0},
    19: {"bucket": "noaa-goes19", "lon_origin": -75.2},
}

# GOES ABI product path prefix inside the bucket
_PRODUCT = "ABI-L2-FDCC"

# Regex to extract the 's' (start) timestamp from a GOES FDCC filename.
# Example: OR_ABI-L2-FDCC-M6_G18_s20232200651171_e20232200653544_c20232200654040.nc
_FNAME_RE = re.compile(
    r"OR_ABI-L2-FDCC-M\d_G(\d+)_s(\d{11})\d+_e\d+_c\d+\.nc$"
)


class GOESFDCSource(DataSource):
    """
    Rasterize GOES ABI L2 FDCC fire detections and FRP onto the target grid.

    The source finds the GOES file whose start timestamp is closest to the
    requested UTC timestamp, downloads it (with local caching), transforms the
    geostationary scan-angle grid to lat/lon, and nearest-neighbour assigns
    fire pixels to the output grid.

    Args:
        mode:           RunMode (same logic for TRAIN / VALIDATE / LIVE)
        cache_dir:      Local cache directory for downloaded NetCDF files.
                        Files are stored as cache_dir/{YYYY}/{DDD}/{HH}/{fname}.
        search_window_hours:
                        Hours on each side of the target timestamp to search
                        for a matching GOES file.  Default 1.0 covers at most
                        12 5-minute scans per side, which is plenty.
        bbox_buffer_deg:
                        Degrees of padding added around the bbox when clipping
                        GOES pixels before rasterisation.
    """

    def __init__(
        self,
        mode: RunMode,
        cache_dir: str = "cache/goes",
        search_window_hours: float = 1.0,
        bbox_buffer_deg: float = 0.1,
    ):
        super().__init__(mode)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.search_window_hours = search_window_hours
        self.bbox_buffer = bbox_buffer_deg

    # ------------------------------------------------------------------
    @property
    def provides(self) -> list[str]:
        return ["goes_fire_mask", "goes_fire_power"]

    # ------------------------------------------------------------------
    def fetch(
        self,
        bbox: BBox,
        timestamp: datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> dict[str, np.ndarray]:
        H, W = len(target_lats), len(target_lons)
        zeros = {
            "goes_fire_mask":  np.zeros((H, W), dtype=np.float32),
            "goes_fire_power": np.zeros((H, W), dtype=np.float32),
        }

        sat_cfg = self._select_satellite(bbox, timestamp)

        try:
            nc_path = self._get_nc_file(sat_cfg, timestamp)
        except Exception as exc:
            logger.warning(
                f"GOESFDCSource: could not retrieve GOES file for "
                f"{timestamp} — {exc}"
            )
            return zeros

        if nc_path is None:
            logger.warning(
                f"GOESFDCSource: no GOES FDCC file found near {timestamp} "
                f"in bucket {sat_cfg['bucket']}"
            )
            return zeros

        try:
            fire_mask, fire_power = self._parse_nc(
                nc_path, sat_cfg["lon_origin"], bbox, target_lats, target_lons, H, W
            )
        except Exception as exc:
            logger.warning(
                f"GOESFDCSource: failed to parse {nc_path.name} — {exc}"
            )
            return zeros

        return {"goes_fire_mask": fire_mask, "goes_fire_power": fire_power}

    # ------------------------------------------------------------------
    # Satellite selection
    # ------------------------------------------------------------------

    @staticmethod
    def _select_satellite(bbox: BBox, timestamp: datetime) -> dict:
        """
        Return the correct GOES satellite config for a location and time.

        GOES-East:  GOES-16 (Dec 2017 → Apr 2025),  GOES-19 (Apr 2025 →)
        GOES-West:  GOES-17 (Feb 2019 → Jan 2023),  GOES-18 (Jan 2023 →)
                    2018 western events fall back to GOES-16 (GOES-17 not
                    yet launched).
        """
        min_lon, min_lat, max_lon, max_lat = bbox
        center_lon = (min_lon + max_lon) / 2.0
        is_west = center_lon < -100.0

        if is_west:
            if timestamp >= datetime(2023, 1, 10):
                sat = 18
            elif timestamp >= datetime(2019, 2, 12):
                sat = 17
            else:
                sat = 16          # GOES-17 not yet operational; use GOES-16 East
        else:
            sat = 19 if timestamp >= datetime(2025, 4, 4) else 16

        cfg = dict(_SAT_CFGS[sat])
        cfg["satellite"] = str(sat)
        logger.debug(f"center_lon={center_lon:.1f}  t={timestamp.date()} → GOES-{sat}")
        return cfg

    # ------------------------------------------------------------------
    # S3 file discovery and download
    # ------------------------------------------------------------------

    def _get_nc_file(self, sat_cfg: dict, timestamp: datetime) -> Optional[Path]:
        """
        Locate and cache the GOES FDCC file whose start time is closest to
        *timestamp*.  Searches the S3 directory for the hour of *timestamp*
        and, if needed, the adjacent hours within *search_window_hours*.

        Returns the local Path to the cached file, or None if not found.
        """
        import s3fs

        fs = s3fs.S3FileSystem(anon=True)

        # Build list of (YYYY, DDD, HH) tuples to search
        half_window = timedelta(hours=self.search_window_hours)
        hours_to_search: list[datetime] = []
        t = timestamp - half_window
        end_t = timestamp + half_window
        # Collect each unique hour within the window
        seen: set[tuple] = set()
        while t <= end_t:
            key = (t.year, t.timetuple().tm_yday, t.hour)
            if key not in seen:
                seen.add(key)
                hours_to_search.append(t.replace(minute=0, second=0, microsecond=0))
            t += timedelta(hours=1)

        bucket = sat_cfg["bucket"]
        candidates: list[tuple[float, str]] = []  # (abs_delta_seconds, s3_path)

        for hour_dt in hours_to_search:
            doy = hour_dt.timetuple().tm_yday
            prefix = (
                f"{bucket}/{_PRODUCT}/"
                f"{hour_dt.year}/{doy:03d}/{hour_dt.hour:02d}/"
            )
            try:
                files = fs.ls(prefix, detail=False)
            except Exception as exc:
                logger.debug(f"GOESFDCSource: ls failed for {prefix}: {exc}")
                continue

            for fpath in files:
                fname = fpath.split("/")[-1]
                delta = self._parse_start_delta(fname, timestamp)
                if delta is not None:
                    candidates.append((delta, fpath))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0])
        best_s3_path = candidates[0][1]
        fname = best_s3_path.split("/")[-1]
        logger.info(
            f"GOESFDCSource: best match {fname} "
            f"(Δt = {candidates[0][0]:.0f}s from target)"
        )

        return self._download_file(fs, best_s3_path, fname, timestamp)

    def _parse_start_delta(self, fname: str, timestamp: datetime) -> Optional[float]:
        """
        Parse the 's' (start) timestamp from a GOES FDCC filename and return
        the absolute difference in seconds from *timestamp*.  Returns None if
        the filename does not match the expected pattern.

        The 's' field in the filename is formatted as: YYYYDDDHHMMSSd
        where DDD = day-of-year, and the last digit ('d') is a sub-second
        indicator that we ignore.  We use the first 13 characters.
        """
        m = _FNAME_RE.search(fname)
        if m is None:
            return None
        s_field = m.group(2)  # 11-char string: YYYYDDDHHMMSS (first 11 chars)
        try:
            year    = int(s_field[0:4])
            doy     = int(s_field[4:7])
            hour    = int(s_field[7:9])
            minute  = int(s_field[9:11])
            # second is beyond 11 chars — not captured in group(2); treat as 0
            file_dt = datetime(year, 1, 1) + timedelta(
                days=doy - 1, hours=hour, minutes=minute
            )
            return abs((file_dt - timestamp).total_seconds())
        except (ValueError, OverflowError):
            return None

    def _download_file(
        self, fs, s3_path: str, fname: str, timestamp: datetime
    ) -> Path:
        """
        Download *s3_path* to the local cache (if not already present) and
        return the local Path.

        Cache layout: cache_dir/{YYYY}/{DDD}/{HH}/{fname}
        """
        # Derive YYYY/DDD/HH from the filename s-field so the directory
        # structure reflects the file's own scan time, not just the query time.
        m = _FNAME_RE.search(fname)
        if m:
            s_field = m.group(2)
            try:
                year = int(s_field[0:4])
                doy  = int(s_field[4:7])
                hour = int(s_field[7:9])
            except ValueError:
                year, doy, hour = (
                    timestamp.year,
                    timestamp.timetuple().tm_yday,
                    timestamp.hour,
                )
        else:
            year, doy, hour = (
                timestamp.year,
                timestamp.timetuple().tm_yday,
                timestamp.hour,
            )

        # Check flat cache first (files downloaded by build_goes_pairs.py)
        flat_path = self.cache_dir / fname
        if flat_path.exists() and flat_path.stat().st_size > 50_000:
            logger.debug(f"GOESFDCSource: flat cache hit {flat_path}")
            return flat_path

        # Fall back to subdirectory layout cache_dir/{YYYY}/{DDD}/{HH}/
        local_dir = self.cache_dir / str(year) / f"{doy:03d}" / f"{hour:02d}"
        local_dir.mkdir(parents=True, exist_ok=True)
        local_path = local_dir / fname

        if local_path.exists():
            logger.debug(f"GOESFDCSource: cache hit {local_path}")
            return local_path

        logger.info(f"GOESFDCSource: downloading s3://{s3_path} → {local_path}")
        fs.get(s3_path, str(local_path))
        return local_path

    # ------------------------------------------------------------------
    # NetCDF parsing and rasterization
    # ------------------------------------------------------------------

    def _parse_nc(
        self,
        nc_path: Path,
        lon_origin: float,
        bbox: BBox,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Read GOES FDCC with h5py, transform scan-angle grid to lat/lon,
        and nearest-neighbour rasterize onto the (H, W) target grid.

        Uses a fast two-step approach to avoid transforming the full 1500×2500
        CONUS grid: first maps bbox corners to geostationary scan-angle space
        to find the pixel sub-window, then only transforms that small region.

        Returns (fire_mask, fire_power) both float32 (H, W).
        """
        import h5py
        from pyproj import CRS, Transformer

        zeros = (np.zeros((H, W), dtype=np.float32),
                 np.zeros((H, W), dtype=np.float32))

        with h5py.File(str(nc_path), "r") as f:
            h_sat = float(f["goes_imager_projection"].attrs[
                "perspective_point_height"])

            # x/y packed as int16; apply scale_factor + add_offset → radians
            x_raw = f["x"][:]
            y_raw = f["y"][:]
            x_sf  = float(f["x"].attrs.get("scale_factor", [1.0])[0])
            x_off = float(f["x"].attrs.get("add_offset",   [0.0])[0])
            y_sf  = float(f["y"].attrs.get("scale_factor", [1.0])[0])
            y_off = float(f["y"].attrs.get("add_offset",   [0.0])[0])
            x_rad = x_raw.astype(np.float64) * x_sf + x_off   # (nx,) radians
            y_rad = y_raw.astype(np.float64) * y_sf + y_off   # (ny,) radians

            mask_full  = f["Mask"][:].squeeze().astype(np.int16)
            power_full = f["Power"][:].squeeze().astype(np.float32)
            power_fill = float(f["Power"].attrs.get("_FillValue", [-9.0])[0])

        crs_goes = CRS.from_cf({
            "grid_mapping_name":               "geostationary",
            "longitude_of_projection_origin":  lon_origin,
            "perspective_point_height":        h_sat,
            "sweep_angle_axis":                "x",
            "semi_major_axis":                 6378137.0,
            "semi_minor_axis":                 6356752.31414,
        })
        crs_wgs = CRS.from_epsg(4326)

        # Step 1 — forward transform: bbox corners WGS84 → geostationary metres
        # (lets us find the pixel sub-window without scanning the whole grid)
        min_lon, min_lat, max_lon, max_lat = bbox
        buf = self.bbox_buffer
        tf_fwd = Transformer.from_crs(crs_wgs, crs_goes, always_xy=True)
        geo_x, geo_y = tf_fwd.transform(
            [min_lon - buf, min_lon - buf, max_lon + buf, max_lon + buf],
            [min_lat - buf, max_lat + buf, min_lat - buf, max_lat + buf],
        )
        xr_lo = np.array(geo_x).min() / h_sat - 0.001
        xr_hi = np.array(geo_x).max() / h_sat + 0.001
        yr_lo = np.array(geo_y).min() / h_sat - 0.001
        yr_hi = np.array(geo_y).max() / h_sat + 0.001

        ix = np.where((x_rad >= xr_lo) & (x_rad <= xr_hi))[0]
        iy = np.where((y_rad >= yr_lo) & (y_rad <= yr_hi))[0]
        if len(ix) == 0 or len(iy) == 0:
            logger.debug("GOESFDCSource: bbox outside GOES CONUS domain")
            return zeros

        # Extract sub-window
        sub_mask  = mask_full [iy[0]:iy[-1]+1, ix[0]:ix[-1]+1]
        sub_power = power_full[iy[0]:iy[-1]+1, ix[0]:ix[-1]+1]
        sub_x     = x_rad[ix[0]:ix[-1]+1]
        sub_y     = y_rad[iy[0]:iy[-1]+1]

        # Step 2 — exact lat/lon transform on sub-window only
        tf_inv = Transformer.from_crs(crs_goes, crs_wgs, always_xy=True)
        xx, yy = np.meshgrid(sub_x * h_sat, sub_y * h_sat)
        lon2d, lat2d = tf_inv.transform(xx, yy)

        in_bbox = (
            (lat2d >= min_lat - buf) & (lat2d <= max_lat + buf) &
            (lon2d >= min_lon - buf) & (lon2d <= max_lon + buf) &
            np.isfinite(lat2d) & np.isfinite(lon2d)
        )
        if not in_bbox.any():
            return zeros

        # All fire values including temporally filtered (10-35)
        is_fire = np.isin(sub_mask, [10, 11, 12, 13, 14, 15,
                                      30, 31, 32, 33, 34, 35])

        pix_lats  = lat2d[in_bbox]
        pix_lons  = lon2d[in_bbox]
        pix_mask  = sub_mask[in_bbox]
        pix_power = sub_power[in_bbox]
        pix_fire  = is_fire[in_bbox]

        # Clean up Power fill values
        pix_power = np.where(
            ~np.isfinite(pix_power) | (pix_power == power_fill) | ~pix_fire,
            0.0, pix_power,
        )

        fire_mask  = np.zeros((H, W), dtype=np.float32)
        fire_power = np.zeros((H, W), dtype=np.float32)

        if pix_fire.any():
            fire_lats = pix_lats[pix_fire]
            fire_lons = pix_lons[pix_fire]
            fire_pow  = pix_power[pix_fire]

            row_idx = np.argmin(
                np.abs(fire_lats[:, None] - target_lats[None, :]), axis=1
            )
            col_idx = np.argmin(
                np.abs(fire_lons[:, None] - target_lons[None, :]), axis=1
            )
            np.add.at(fire_mask,  (row_idx, col_idx), 1.0)
            np.add.at(fire_power, (row_idx, col_idx), fire_pow)
            fire_mask = np.clip(fire_mask, 0.0, 1.0)

        return fire_mask, fire_power
