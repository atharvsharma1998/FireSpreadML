"""
data/hrrr.py
NOAA weather data source — auto-routes to the right model per region.

  CONUS (contiguous US) → HRRR  3 km  (AWS archive back to 2014)
  Hawaii                → NAM Hawaii nest  3 km  (AWS archive)
  Alaska                → HRRR-AK  3 km  (AWS archive)
  Anywhere else         → GFS  0.25°  (global fallback)

Uses the `herbie` library which transparently handles archive vs live.
Same code path for TRAIN, VALIDATE (Lahaina Aug-8-2023), and LIVE.

Provides channels:
  wind_u, wind_v, wind_speed, temp_2m, rh_2m, precip_24h, vpd
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from config import BBox, RunMode
from data.base import DataSource

logger = logging.getLogger(__name__)

# GRIB2 search strings for HRRR surface product
_HRRR_SEARCHES: dict[str, str] = {
    "wind_u":      ":UGRD:10 m above ground:",
    "wind_v":      ":VGRD:10 m above ground:",
    "temp_2m":     ":TMP:2 m above ground:",
    "rh_2m":       ":RH:2 m above ground:",
    "precip_24h":  ":APCP:surface:",
    "wind_gust":   ":GUST:surface:",
    "mixing_height": ":HPBL:surface:",
}

# cfgrib filters for NAM Hawaii nest (full-file read; avoids broken Herbie subsets)
_NAM_CFGRIB: dict[str, dict] = {
    "wind_u":        {"typeOfLevel": "heightAboveGround", "shortName": "10u"},
    "wind_v":        {"typeOfLevel": "heightAboveGround", "shortName": "10v"},
    "temp_2m":       {"typeOfLevel": "heightAboveGround", "shortName": "2t"},
    "rh_2m":         {"typeOfLevel": "heightAboveGround", "shortName": "2r"},
    "precip_24h":    {"typeOfLevel": "surface", "shortName": "tp", "stepType": "accum"},
    "wind_gust":     {"typeOfLevel": "surface", "shortName": "gust", "stepType": "instant"},
    "mixing_height": {"typeOfLevel": "planetaryBoundaryLayer", "shortName": "gh"},
}



class HRRRDataSource(DataSource):
    """
    Fetch HRRR analysis fields (fxx=0, no forecast lead) for a given UTC timestamp.

    For Lahaina validation pass timestamp=datetime(2023, 8, 8, 16, 30) — Herbie
    will automatically retrieve from the AWS public archive. For live inference
    pass datetime.utcnow() — Herbie fetches from the NCEP operational server.
    No code change required between modes.

    Args:
        mode:       RunMode (TRAIN / VALIDATE / LIVE)
        cache_dir:  Local directory for GRIB2 cache (Herbie handles this)
        bbox_buffer_deg: Extra degrees around bbox when cropping HRRR data
    """

    def __init__(
        self,
        mode: RunMode,
        cache_dir: str = "cache/hrrr",
        bbox_buffer_deg: float = 0.5,
    ):
        super().__init__(mode)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bbox_buffer = bbox_buffer_deg
        # Disk-based failure cache: timestamps where both HRRR and GFS failed.
        # Workers read this at __init__ time so subsequent epochs skip retrying.
        self._fail_cache_path = self.cache_dir / "failed_hours.txt"
        self._failed_hours: set[str] = self._load_fail_cache()
        self._check_herbie()

    def _load_fail_cache(self) -> set[str]:
        if self._fail_cache_path.exists():
            return set(self._fail_cache_path.read_text().splitlines())
        return set()

    def _mark_failed(self, hour_key: str) -> None:
        self._failed_hours.add(hour_key)
        with open(self._fail_cache_path, "a") as f:
            f.write(hour_key + "\n")

    def _check_herbie(self) -> None:
        try:
            import herbie  # noqa: F401
        except ImportError:
            raise ImportError(
                "herbie-data is required.  Install with:\n"
                "  pip install herbie-data"
            )

    @property
    def provides(self) -> list[str]:
        return [
            "wind_u", "wind_v", "wind_speed",
            "temp_2m", "rh_2m", "precip_24h", "vpd",
            "wind_gust", "mixing_height",
        ]

    # ------------------------------------------------------------------
    def fetch(
        self,
        bbox: BBox,
        timestamp: datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> dict[str, np.ndarray]:

        H, W = len(target_lats), len(target_lons)
        utc = self._ensure_utc(timestamp)

        raw: dict[str, np.ndarray] = {}

        for channel, search in _HRRR_SEARCHES.items():
            arr = self._fetch_one_channel(channel, search, utc, bbox, target_lats, target_lons)
            raw[channel] = arr

        # ── Derived channels ────────────────────────────────────────────
        if "wind_u" in raw and "wind_v" in raw:
            raw["wind_speed"] = np.sqrt(raw["wind_u"] ** 2 + raw["wind_v"] ** 2)
        else:
            raw["wind_speed"] = self._empty(H, W)

        if "temp_2m" in raw and "rh_2m" in raw:
            raw["vpd"] = self._compute_vpd(raw["temp_2m"], raw["rh_2m"])
        else:
            raw["vpd"] = self._empty(H, W)

        # wind_gust and mixing_height are fetched directly; ensure they exist
        for ch in ("wind_gust", "mixing_height"):
            if ch not in raw:
                raw[ch] = self._empty(H, W)

        return raw

    # ------------------------------------------------------------------
    @staticmethod
    def _get_model_config(bbox: BBox) -> dict:
        """
        Choose the best NOAA model for a given bbox.

        HRRR only covers CONUS — Hawaii and Alaska need different models.
        The Lahaina bbox is in Hawaii so this fix is critical for that
        validation scenario.

        Returns a dict of kwargs for herbie.Herbie(...)
        """
        min_lon, min_lat, max_lon, max_lat = bbox
        clat = (min_lat  + max_lat)  / 2
        clon = (min_lon  + max_lon) / 2

        # Hawaii: roughly lat 18–23, lon –162 to –154
        if 18.0 <= clat <= 23.5 and -162.0 <= clon <= -154.0:
            logger.info("Bbox is in Hawaii — using NAM Hawaii nest (3 km)")
            return {"model": "nam", "product": "hawaiinest.hiresf"}

        # Alaska: lat > 50, lon < –130
        if clat >= 50.0 and clon <= -130.0:
            logger.info("Bbox is in Alaska — using HRRR-AK")
            return {"model": "hrrrak", "product": "sfc"}

        # CONUS default
        return {"model": "hrrr", "product": "sfc"}

    @staticmethod
    def _synoptic_cycle(valid: datetime, step_h: int = 6) -> tuple[datetime, int]:
        """Map any UTC hour to (cycle_start, forecast_hour) for 6-hourly models."""
        cycle_h = (valid.hour // step_h) * step_h
        cycle = valid.replace(hour=cycle_h, minute=0, second=0, microsecond=0)
        fxx = int((valid - cycle).total_seconds() // 3600)
        return cycle, fxx

    # ------------------------------------------------------------------
    def _fetch_nam_hawaii(
        self,
        channel: str,
        valid: datetime,
        bbox: BBox,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        product: str,
    ) -> np.ndarray:
        """
        NAM Hawaii nest via full GRIB download + cfgrib.

        Herbie subset downloads for this product often reference missing
        ``subset_*`` files; reading the full local GRIB avoids that failure.
        """
        import cfgrib
        from herbie import Herbie

        H, W = len(target_lats), len(target_lons)
        filt = _NAM_CFGRIB.get(channel)
        if filt is None:
            return self._empty(H, W)

        cycle, fxx = self._synoptic_cycle(valid, step_h=6)
        if channel == "precip_24h" and fxx < 6:
            # APCP at f000 is zero — use at least f06 from the same cycle
            fxx = 6

        H_obj = Herbie(
            cycle.strftime("%Y-%m-%d %H:%M"),
            model="nam",
            product=product,
            fxx=fxx,
            save_dir=str(self.cache_dir),
            verbose=False,
            priority=["aws", "google", "nomads"],
        )
        if H_obj.grib is None:
            raise RuntimeError(f"NAM Hawaii GRIB not found for {cycle} f{fxx:02d}")

        grib_path = Path(H_obj.download())
        if not grib_path.exists():
            raise FileNotFoundError(f"NAM download missing: {grib_path}")

        ds = cfgrib.open_dataset(
            str(grib_path),
            filter_by_keys=filt,
            backend_kwargs={"indexpath": ""},
        )
        var = next(iter(ds.data_vars))
        da = ds[var]
        lats = ds["latitude"].values
        lons = ds["longitude"].values
        vals = da.values
        if vals.ndim == 3:
            vals = vals[0]

        lons = np.where(lons > 180, lons - 360, lons)
        buf = self.bbox_buffer
        min_lon, min_lat, max_lon, max_lat = bbox
        in_region = (
            (lats >= min_lat - buf) & (lats <= max_lat + buf) &
            (lons >= min_lon - buf) & (lons <= max_lon + buf)
        )
        if not in_region.any():
            raise RuntimeError(f"NAM Hawaii has no grid points in {bbox}")

        return self._regrid_unstructured(
            src_lons=lons[in_region],
            src_lats=lats[in_region],
            src_vals=vals[in_region],
            target_lats=target_lats,
            target_lons=target_lons,
        )

    # ------------------------------------------------------------------
    def _fetch_one_channel(
        self,
        channel: str,
        search: str,
        utc: datetime,
        bbox: BBox,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> np.ndarray:
        H, W = len(target_lats), len(target_lons)

        # Round down to nearest hour for analysis field
        model_hour = utc.replace(minute=0, second=0, microsecond=0)
        hour_key = model_hour.strftime("%Y%m%d%H")

        # Skip network entirely for timestamps that have failed before
        if hour_key in self._failed_hours:
            return self._empty(H, W)

        model_cfg = self._get_model_config(bbox)

        if model_cfg.get("model") == "nam":
            try:
                return self._fetch_nam_hawaii(
                    channel,
                    model_hour,
                    bbox,
                    target_lats,
                    target_lons,
                    model_cfg["product"],
                )
            except Exception as exc:
                logger.warning(
                    f"NAM {channel} @ {model_hour}: {exc} — trying GFS fallback"
                )
                return self._fetch_gfs_fallback(
                    channel, search, model_hour, bbox, target_lats, target_lons
                )

        try:
            from herbie import Herbie

            H_obj = Herbie(
                model_hour.strftime("%Y-%m-%d %H:%M"),
                fxx=0,
                save_dir=str(self.cache_dir),
                verbose=False,
                priority=["aws", "google", "nomads"],
                **model_cfg,
            )

            ds  = H_obj.xarray(search, remove_grib=False)
            var = next(iter(ds.data_vars))
            da  = ds[var]

            hrrr_lats = ds["latitude"].values
            hrrr_lons = ds["longitude"].values
            vals      = da.values
            if vals.ndim == 3:
                vals = vals[0]

            # HRRR GRIB stores lons as 0–360; normalise to -180–180
            hrrr_lons = np.where(hrrr_lons > 180, hrrr_lons - 360, hrrr_lons)

            buf = self.bbox_buffer
            min_lon, min_lat, max_lon, max_lat = bbox
            in_region = (
                (hrrr_lats >= min_lat - buf) & (hrrr_lats <= max_lat + buf) &
                (hrrr_lons >= min_lon - buf) & (hrrr_lons <= max_lon + buf)
            )

            if not in_region.any():
                logger.warning(
                    f"No {model_cfg['model'].upper()} data within bbox "
                    f"{bbox} for {channel} — trying GFS fallback"
                )
                return self._fetch_gfs_fallback(
                    channel, search, model_hour, bbox, target_lats, target_lons
                )

            return self._regrid_unstructured(
                src_lons=hrrr_lons[in_region],
                src_lats=hrrr_lats[in_region],
                src_vals=vals[in_region],
                target_lats=target_lats,
                target_lons=target_lons,
            )

        except Exception as exc:
            logger.warning(
                f"{model_cfg['model'].upper()} {channel} @ {model_hour}: {exc} "
                "— trying GFS fallback"
            )
            return self._fetch_gfs_fallback(
                channel, search, model_hour, bbox, target_lats, target_lons
            )

    # ------------------------------------------------------------------
    def _fetch_gfs_fallback(
        self,
        channel: str,
        search: str,
        model_hour: datetime,
        bbox: BBox,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> np.ndarray:
        """
        GFS fallback — 0.25° global coverage.
        Used when regional model (HRRR / NAM Hawaii) is unavailable.
        GFS cycles are 00/06/12/18z — round down to the nearest cycle.
        """
        H, W = len(target_lats), len(target_lons)
        try:
            from herbie import Herbie

            # GFS only runs at 00/06/12/18z — round down to nearest cycle
            gfs_hour = (model_hour.hour // 6) * 6
            gfs_time = model_hour.replace(hour=gfs_hour, minute=0, second=0, microsecond=0)

            # precip_24h (APCP) is always 0 at f000 analysis — use f006 instead
            fxx = 6 if channel == "precip_24h" else 0

            # Herbie's GFS product name changed across archive versions;
            # try in order until one resolves to a real file.
            gfs = None
            for gfs_product in ["pgrb2.0p25", "0p25", "0.5-degree"]:
                try:
                    candidate = Herbie(
                        gfs_time.strftime("%Y-%m-%d %H:%M"),
                        model="gfs",
                        product=gfs_product,
                        fxx=fxx,
                        save_dir=str(self.cache_dir),
                        verbose=False,
                        priority=["aws", "nomads"],
                    )
                    if candidate.grib is not None:
                        gfs = candidate
                        break
                except Exception:
                    continue
            if gfs is None:
                raise RuntimeError("GFS: no valid product found for this date")

            ds  = gfs.xarray(search, remove_grib=False)
            var = next(iter(ds.data_vars))
            da  = ds[var]

            lats = ds["latitude"].values
            lons = ds["longitude"].values
            vals = da.values
            if vals.ndim == 3:
                vals = vals[0]

            # GFS is a regular lat/lon grid: lat (721,) × lon (1440,) → need meshgrid.
            # HRRR/NAM are already 2D matching arrays — detect by shape mismatch.
            if lats.ndim == 1 and lons.ndim == 1 and lats.shape != lons.shape:
                lon2d, lat2d = np.meshgrid(lons, lats)
                lats = lat2d.ravel()
                lons = lon2d.ravel()
                vals = vals.ravel()

            buf = self.bbox_buffer
            min_lon, min_lat, max_lon, max_lat = bbox
            # GFS longitudes are 0–360; normalise if needed
            lons = np.where(lons > 180, lons - 360, lons)

            in_region = (
                (lats >= min_lat - buf) & (lats <= max_lat + buf) &
                (lons >= min_lon - buf) & (lons <= max_lon + buf)
            )

            if not in_region.any():
                logger.debug(f"GFS fallback also found no data for {channel}")
                self._mark_failed(model_hour.strftime("%Y%m%d%H"))
                return self._empty(H, W)

            return self._regrid_unstructured(
                src_lons=lons[in_region],
                src_lats=lats[in_region],
                src_vals=vals[in_region],
                target_lats=target_lats,
                target_lons=target_lons,
            )

        except Exception as exc:
            logger.debug(f"GFS fallback failed for {channel}: {exc}")
            self._mark_failed(model_hour.strftime("%Y%m%d%H"))
            return self._empty(H, W)

    # ------------------------------------------------------------------
    @staticmethod
    def _compute_vpd(temp_k: np.ndarray, rh: np.ndarray) -> np.ndarray:
        """
        Vapor Pressure Deficit (kPa) using the Tetens / Magnus formula.
            es  = 0.6108 * exp(17.27 * T_C / (T_C + 237.3))   [kPa]
            VPD = es * (1 - RH/100)
        """
        temp_c = temp_k - 273.15
        # Clamp temp to avoid extreme exp values
        temp_c = np.clip(temp_c, -40, 60)
        es = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
        vpd = es * (1.0 - np.clip(rh, 0.0, 100.0) / 100.0)
        return np.clip(vpd, 0.0, None).astype(np.float32)

    @staticmethod
    def _ensure_utc(dt: datetime) -> datetime:
        """Strip timezone info and return naive UTC datetime."""
        if dt.tzinfo is not None:
            import pytz
            return dt.astimezone(pytz.utc).replace(tzinfo=None)
        return dt