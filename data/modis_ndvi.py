"""
data/modis_ndvi.py
NDVI source using Microsoft Planetary Computer (MODIS MOD13Q1).

Why this instead of Google Earth Engine:
  - Zero registration / no cloud project required
  - Free public STAC API — sign-in handled automatically by planetary_computer
  - Same MODIS MOD13Q1 16-day composites GEE served
  - Works immediately: pip install planetary-computer pystac-client rioxarray

Provides channels:
  ndvi  — MODIS MOD13Q1 250m NDVI, scaled to [-1.0, 1.0]

The source fetches the nearest available 16-day composite to the requested
timestamp, caches it locally as .npy, and regrids to the assembler's target
lat/lon grid via bilinear interpolation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from config import BBox, RunMode
from data.base import DataSource

logger = logging.getLogger(__name__)

# MODIS raw integer range: -2000 to 10000 → multiply by 0.0001 to get [-0.2, 1.0]
MODIS_SCALE = 0.0001
MODIS_NODATA = -28672   # fill value used by the MOD13Q1 product


class MODISNDVISource(DataSource):
    """
    Fetch NDVI from Microsoft Planetary Computer (MODIS MOD13Q1 v061).

    No authentication needed — planetary_computer.sign_inplace() handles
    token signing automatically with a public anonymous token.

    Args:
        mode:            RunMode (TRAIN / VALIDATE / LIVE — behaviour identical)
        cache_dir:       Local directory for .npy cache files
        search_window:   Days to search either side of the requested timestamp
                         when looking for available composites (default 16 —
                         matches the MOD13Q1 16-day repeat cycle)
    """

    STAC_URL    = "https://planetarycomputer.microsoft.com/api/stac/v1"
    COLLECTION  = "modis-13Q1-061"
    ASSET_KEY   = "250m_16_days_NDVI"

    def __init__(
        self,
        mode:          RunMode,
        cache_dir:     str = "cache/ndvi",
        search_window: int = 16,
        fetch_remote:  bool = False,
    ):
        super().__init__(mode)
        self.cache_dir     = Path(cache_dir)
        self.search_window = search_window
        self.fetch_remote  = fetch_remote
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    @property
    def provides(self) -> list[str]:
        return ["ndvi"]

    # ------------------------------------------------------------------
    def fetch(
        self,
        bbox:        BBox,
        timestamp:   datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> dict[str, np.ndarray]:
        H, W       = len(target_lats), len(target_lons)
        cache_file = self._cache_path(bbox, timestamp, H, W)

        # ── Cache hit ────────────────────────────────────────────────
        if cache_file.exists():
            ndvi = np.load(str(cache_file))
            logger.debug(f"NDVI cache hit: {cache_file.name}")
            return {"ndvi": ndvi}

        # ── Offline / safe mode ──────────────────────────────────────
        # Remote GeoTIFF reads can segfault depending on GDAL/PROJ builds.
        # When fetch_remote=False, we return a neutral NDVI without fetching.
        if not self.fetch_remote:
            return {"ndvi": np.full((H, W), 0.3, dtype=np.float32)}

        # ── Fetch from Planetary Computer ────────────────────────────
        try:
            ndvi = self._fetch_ndvi(bbox, timestamp, target_lats, target_lons)
            np.save(str(cache_file), ndvi)
            logger.info(
                f"NDVI fetched from Planetary Computer "
                f"({timestamp.date()}, bbox={bbox})"
            )
            return {"ndvi": ndvi}

        except Exception as exc:
            logger.error(f"MODIS NDVI fetch failed: {exc}", exc_info=True)
            # Return a neutral NDVI (0.3 ≈ sparse shrubland) rather than NaN
            return {"ndvi": np.full((H, W), 0.3, dtype=np.float32)}

    # ------------------------------------------------------------------
    def _fetch_ndvi(
        self,
        bbox:        BBox,
        timestamp:   datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> np.ndarray:
        try:
            import planetary_computer
            import pystac_client
            import rioxarray  # noqa: F401 — registers the .rio accessor on xarray
            import rasterio
            from rasterio.enums import Resampling
        except ImportError as e:
            raise ImportError(
                f"Missing dependency: {e}\n"
                "Run: pip install planetary-computer pystac-client rioxarray rasterio"
            )

        min_lon, min_lat, max_lon, max_lat = bbox

        # ── Search for nearest composite ─────────────────────────────
        start = (timestamp - timedelta(days=self.search_window)).strftime("%Y-%m-%d")
        end   = (timestamp + timedelta(days=self.search_window)).strftime("%Y-%m-%d")

        catalog = pystac_client.Client.open(
            self.STAC_URL,
            modifier=planetary_computer.sign_inplace,
        )

        search = catalog.search(
            collections = [self.COLLECTION],
            bbox        = [min_lon, min_lat, max_lon, max_lat],
            datetime    = f"{start}/{end}",
            max_items   = 5,
        )

        items = list(search.get_all_items())
        if not items:
            raise ValueError(
                f"No MOD13Q1 items found for bbox={bbox}, "
                f"window={start}..{end}"
            )

        def _item_datetime(it) -> datetime | None:
            """
            STAC items may omit `datetime` and instead provide `start_datetime`
            / `end_datetime` (interval). Prefer the midpoint of the interval.
            """
            if getattr(it, "datetime", None) is not None:
                return it.datetime
            props = getattr(it, "properties", {}) or {}
            start_s = props.get("start_datetime")
            end_s = props.get("end_datetime")
            try:
                if start_s and end_s:
                    start_dt = datetime.fromisoformat(str(start_s).replace("Z", "+00:00"))
                    end_dt = datetime.fromisoformat(str(end_s).replace("Z", "+00:00"))
                    return start_dt + (end_dt - start_dt) / 2
                if start_s:
                    return datetime.fromisoformat(str(start_s).replace("Z", "+00:00"))
                if end_s:
                    return datetime.fromisoformat(str(end_s).replace("Z", "+00:00"))
            except Exception:
                return None
            return None

        # Pick the item closest to the requested timestamp (skip items with no time)
        ts = timestamp.replace(tzinfo=None)
        dated_items = [(it, _item_datetime(it)) for it in items]
        dated_items = [(it, dt) for (it, dt) in dated_items if dt is not None]
        if dated_items:
            item, item_dt = min(
                dated_items,
                key=lambda pair: abs((pair[1].replace(tzinfo=None) - ts).total_seconds()),
            )
        else:
            item = items[0]
            item_dt = None

        logger.debug(
            f"Using MODIS composite: {item.id} "
            f"({item_dt.strftime('%Y-%m-%d') if item_dt else 'n/a'})"
        )

        # ── Load the NDVI asset ───────────────────────────────────────
        # Download via requests instead of rasterio.open(href) to avoid
        # GDAL's curl path, which segfaults when bundled curl ABI mismatches.
        import requests
        from rasterio.io import MemoryFile

        asset_href = item.assets[self.ASSET_KEY].href
        resp = requests.get(asset_href, timeout=180)
        resp.raise_for_status()

        with MemoryFile(resp.content) as memfile, memfile.open() as src:
            from rasterio.warp import transform_bounds
            from rasterio.windows import from_bounds as window_from_bounds, Window
            from pyproj import Transformer

            dst_crs = src.crs

            # transform_bounds handles non-standard CRS (e.g. MODIS sinusoidal)
            # better than pyproj Transformer directly.
            x_min, y_min, x_max, y_max = transform_bounds(
                "EPSG:4326", dst_crs, min_lon, min_lat, max_lon, max_lat
            )

            window = window_from_bounds(x_min, y_min, x_max, y_max, src.transform)
            # Clamp to the actual tile extent; edge bboxes can produce empty windows.
            try:
                window = window.intersection(Window(0, 0, src.width, src.height))
            except Exception:
                raise ValueError(f"MODIS tile does not overlap bbox={bbox}")

            data = src.read(1, window=window)
            win_transform = src.window_transform(window)

            # Pixel-centre coordinate arrays in source CRS
            n_rows, n_cols = data.shape
            src_xs = win_transform.c + (np.arange(n_cols) + 0.5) * win_transform.a
            src_ys = win_transform.f + (np.arange(n_rows) + 0.5) * win_transform.e

        # ── Scale raw integers → float NDVI ──────────────────────────
        data = data.astype(np.float32)
        data[data == MODIS_NODATA] = np.nan
        data[data < -2000]         = np.nan   # catch any other fill values
        data *= MODIS_SCALE                   # → [-0.2, 1.0]
        data = np.clip(data, -1.0, 1.0)

        # ── Reproject source (x, y) coordinates back to WGS-84 lat/lon ──
        if dst_crs.to_epsg() != 4326:
            t_back = Transformer.from_crs(
                dst_crs, "EPSG:4326", always_xy=True
            )
            # Build a 2-D meshgrid of source coords
            xs_2d, ys_2d = np.meshgrid(src_xs, src_ys)
            lons_2d, lats_2d = t_back.transform(xs_2d.ravel(), ys_2d.ravel())
            lons_2d = lons_2d.reshape(xs_2d.shape)
            lats_2d = lats_2d.reshape(ys_2d.shape)

            # Use row/col mean as representative 1-D arrays for the regridder
            src_lats_1d = lats_2d[:, lats_2d.shape[1] // 2]
            src_lons_1d = lons_2d[lons_2d.shape[0] // 2, :]
        else:
            src_lats_1d = src_ys
            src_lons_1d = src_xs

        # ── Regrid to target lat/lon grid ────────────────────────────
        return self._regrid_regular(
            src_lats_1d, src_lons_1d, data, target_lats, target_lons
        )

    # ------------------------------------------------------------------
    def _cache_path(
        self, bbox: BBox, timestamp: datetime, H: int, W: int
    ) -> Path:
        min_lon, min_lat, max_lon, max_lat = bbox
        key = (
            f"ndvi_{timestamp.strftime('%Y%m%d')}"
            f"_{min_lon:.3f}_{min_lat:.3f}_{max_lon:.3f}_{max_lat:.3f}"
            f"_{H}x{W}"
        )
        return self.cache_dir / f"{key}.npy"