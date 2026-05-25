"""
data/static.py
Static layer source with on-demand per-event fetching and local disk cache.

Lookup order for each event bbox:
  1. cache/static/{bbox_key}/{channel}.tif  — per-event disk cache (instant after first fetch)
  2. data/static/ pre-downloaded rasters    — valid for known bboxes (e.g. Lahaina validation)
  3. Live API fetch → saved to per-event cache:
       DEM:        USGS 3DEP National Map (REST, no auth)
       Fuel:       ESA WorldCover via Planetary Computer → FBFM40/CC/CH mapping
       Buildings:  OpenStreetMap Overpass API
       Roads:      OpenStreetMap Overpass API
       Population: GPW v4 via Planetary Computer, then constant fallback

Provides channels:
  elevation, slope, aspect, fuel_model, canopy_cover, canopy_height,
  building_density, road_density, population
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from config import BBox, RunMode
from data.base import DataSource

logger = logging.getLogger(__name__)

# ESA WorldCover land cover class → FBFM40 fuel model / canopy cover % / canopy height m
_ESA_TO_FBFM40: dict[int, int] = {
    10: 165,  # Tree cover     → TU5 (timber understory)
    20: 142,  # Shrubland      → SH2 (moderate shrub)
    30: 107,  # Grassland      → GR7 (invasive grass — Hawaii-like)
    40: 101,  # Cropland       → GR1 (low grass)
    50:   0,  # Built-up       → NB
    60:   0,  # Bare/sparse    → NB
    70:   0,  # Snow/ice       → NB
    80:   0,  # Water          → NB
    90: 101,  # Wetland        → GR1
    95: 101,  # Mangrove       → GR1
    100:  0,  # Moss/lichen    → NB
}
_ESA_TO_CC: dict[int, float] = {10: 75, 20: 30, 30: 5,  40: 5,  50: 0}
_ESA_TO_CH: dict[int, float] = {10: 15.0, 20: 2.0, 30: 0.5, 40: 0.3, 50: 0.0}


class StaticLayerSource(DataSource):
    """
    Load static terrain, fuel, and built-environment layers per event bbox.

    Args:
        mode:             RunMode (same behaviour for all three modes)
        data_dir:         Pre-downloaded static GeoTIFF root (kept for Lahaina fast path)
        cache_dir:        Per-event on-demand cache root
        use_hawaii_fuel:  Override fuel_model with HIGAP Hawaii map (Lahaina validation)
        hawaii_fuel_path: Path to the Hawaii custom fuel GeoTIFF
    """

    _FILE_MAP: dict[str, str] = {
        "fuel_model":       "landfire/FBFM40.tif",
        "canopy_cover":     "landfire/CC.tif",
        "canopy_height":    "landfire/CH.tif",
        "elevation":        "srtm/elevation.tif",
        "building_density": "built/buildings.tif",
        "road_density":     "built/roads.tif",
        "population":       "built/population.tif",
    }

    def __init__(
        self,
        mode: RunMode,
        data_dir: str = "data/static",
        cache_dir: str = "cache/static",
        use_hawaii_fuel: bool = False,
        hawaii_fuel_path: str = "data/static/higap/hawaii_fuel.tif",
    ):
        super().__init__(mode)
        self.data_dir        = Path(data_dir)
        self.cache_dir       = Path(cache_dir)
        self.use_hawaii_fuel = use_hawaii_fuel
        self.hawaii_fuel_path = Path(hawaii_fuel_path)

    @property
    def provides(self) -> list[str]:
        return [
            "elevation", "slope", "aspect",
            "fuel_model", "canopy_cover", "canopy_height",
            "building_density", "road_density", "population",
        ]

    # ── Main entry point ──────────────────────────────────────────────────────

    def fetch(
        self,
        bbox: BBox,
        timestamp: datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> dict[str, np.ndarray]:
        H, W = len(target_lats), len(target_lons)
        result: dict[str, np.ndarray] = {}

        for channel in self._FILE_MAP:
            if channel == "fuel_model" and self.use_hawaii_fuel:
                result[channel] = self._read_tif(
                    self.hawaii_fuel_path, bbox, target_lats, target_lons, H, W
                )
            else:
                result[channel] = self._get_layer(
                    channel, bbox, target_lats, target_lons, H, W
                )

        elev = result.get("elevation", self._empty(H, W))
        if np.any(np.isfinite(elev) & (elev != 0)):
            result["slope"], result["aspect"] = self._slope_aspect(
                elev, target_lats, target_lons
            )
        else:
            result["slope"]  = self._empty(H, W)
            result["aspect"] = self._empty(H, W)

        return result

    # ── Layer lookup: cache → predownload → API ───────────────────────────────

    def _get_layer(
        self,
        channel: str,
        bbox: BBox,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> np.ndarray:
        # 1. Per-event disk cache
        cache_f = self._cache_file(channel, bbox)
        if cache_f.exists() and cache_f.stat().st_size > 0:
            return self._read_tif(cache_f, bbox, target_lats, target_lons, H, W)

        # 2. Pre-downloaded raster (works when event bbox overlaps the downloaded extent)
        rel = self._FILE_MAP.get(channel)
        if rel:
            predown = self.data_dir / rel
            if predown.exists():
                data = self._read_tif(predown, bbox, target_lats, target_lons, H, W)
                if np.any(np.isfinite(data) & (data != 0)):
                    return data

        # 3. On-demand API fetch → save to cache
        arr = self._api_fetch(channel, bbox, H, W)
        if arr is not None:
            self._save_to_cache(cache_f, arr, bbox)
            return self._read_tif(cache_f, bbox, target_lats, target_lons, H, W)

        return self._empty(H, W)

    def _api_fetch(
        self, channel: str, bbox: BBox, H: int, W: int
    ) -> Optional[np.ndarray]:
        """Dispatch to the right API; fuel channels are fetched together."""
        if channel == "elevation":
            return self._fetch_dem(bbox, H, W)

        if channel in ("fuel_model", "canopy_cover", "canopy_height"):
            self._fetch_and_cache_fuel(bbox, H, W)
            # Result was written to cache — caller will read it
            return None

        if channel == "building_density":
            return self._fetch_osm_polygons(bbox, H, W, tag="building")

        if channel == "road_density":
            return self._fetch_osm_lines(bbox, H, W)

        if channel == "population":
            return self._fetch_population(bbox, H, W)

        return None

    # ── API: DEM ──────────────────────────────────────────────────────────────

    def _fetch_dem(self, bbox: BBox, H: int, W: int) -> Optional[np.ndarray]:
        """USGS 3DEP National Map — works for small event bboxes in seconds."""
        min_lon, min_lat, max_lon, max_lat = bbox
        try:
            import rasterio
            from io import BytesIO

            resp = requests.get(
                "https://elevation.nationalmap.gov/arcgis/rest/services"
                "/3DEPElevation/ImageServer/exportImage",
                params={
                    "bbox":    f"{min_lon},{min_lat},{max_lon},{max_lat}",
                    "bboxSR":  "4326",
                    "imageSR": "4326",
                    "size":    f"{W},{H}",
                    "format":  "tiff",
                    "f":       "image",
                },
                timeout=60,
            )
            resp.raise_for_status()
            with rasterio.open(BytesIO(resp.content)) as src:
                data = src.read(1).astype(np.float32)
                if src.nodata is not None:
                    data[data == src.nodata] = np.nan
            result = np.nan_to_num(data, nan=0.0)
            logger.info(f"  3DEP DEM fetched for {bbox}")
            return result
        except Exception as e:
            logger.warning(f"  3DEP DEM failed for {bbox}: {e}")
            return None

    # ── API: Fuel (ESA WorldCover → FBFM40/CC/CH) ────────────────────────────

    def _fetch_and_cache_fuel(self, bbox: BBox, H: int, W: int) -> None:
        """
        Fetch ESA WorldCover tiles for the bbox, merge them, and write all three
        fuel channels (fuel_model, canopy_cover, canopy_height) to the cache.
        Fetches all tiles at once to avoid redundant Planetary Computer queries.
        """
        fuel_channels = ("fuel_model", "canopy_cover", "canopy_height")
        if all(self._cache_file(ch, bbox).exists() for ch in fuel_channels):
            return

        min_lon, min_lat, max_lon, max_lat = bbox
        fbfm40 = cc = ch_arr = None

        try:
            import planetary_computer
            import pystac_client
            import rasterio
            from rasterio.warp import reproject, Resampling
            from rasterio.transform import from_bounds

            catalog = pystac_client.Client.open(
                "https://planetarycomputer.microsoft.com/api/stac/v1",
                modifier=planetary_computer.sign_inplace,
            )
            items = list(catalog.search(
                collections=["esa-worldcover"],
                bbox=[min_lon, min_lat, max_lon, max_lat],
                datetime="2021-01-01/2021-12-31",
            ).item_collection())

            if not items:
                raise ValueError("No ESA WorldCover tiles found")

            # Download tiles via requests (bypasses GDAL/curl VSICURL issues),
            # cache each tile locally so repeated bbox queries skip re-download.
            tile_cache_dir = self.cache_dir / "_esa_tiles"
            tile_cache_dir.mkdir(parents=True, exist_ok=True)

            # Reproject each tile to EPSG:4326 at target H×W resolution and mosaic
            dst_transform = from_bounds(min_lon, min_lat, max_lon, max_lat, W, H)
            mosaic = np.zeros((H, W), dtype=np.uint8)

            for item in items:
                tile_id = item.id.replace("/", "_")
                local_tile = tile_cache_dir / f"{tile_id}.tif"

                if not local_tile.exists():
                    href = item.assets["map"].href
                    logger.info(f"  Downloading ESA WorldCover tile {tile_id} ...")
                    tile_resp = requests.get(href, stream=True, timeout=300)
                    tile_resp.raise_for_status()
                    with open(local_tile, "wb") as fh:
                        for chunk in tile_resp.iter_content(chunk_size=65536):
                            fh.write(chunk)

                tile_data = np.zeros((H, W), dtype=np.uint8)
                with rasterio.open(local_tile) as src:
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=tile_data,
                        src_crs=src.crs,
                        dst_crs="EPSG:4326",
                        dst_transform=dst_transform,
                        dst_nodata=0,
                        resampling=Resampling.nearest,
                    )
                # Non-zero pixels overwrite zeros (first non-zero wins)
                mosaic = np.where(mosaic == 0, tile_data, mosaic)

            if mosaic.max() == 0:
                raise ValueError("ESA WorldCover mosaic is empty")

            fbfm40 = np.vectorize(_ESA_TO_FBFM40.get)(mosaic, 0).astype(np.float32)
            cc     = np.vectorize(_ESA_TO_CC.get)(mosaic, 0.0).astype(np.float32)
            ch_arr = np.vectorize(_ESA_TO_CH.get)(mosaic, 0.0).astype(np.float32)

            n_grass = int((fbfm40 == 107).sum())
            logger.info(
                f"  ESA WorldCover ({len(items)} tile(s)) fetched for {bbox}. "
                f"GR7 cells: {n_grass} ({100*n_grass/max(fbfm40.size,1):.1f}%)"
            )

        except Exception as e:
            logger.warning(
                f"  ESA WorldCover failed for {bbox}: {e} — caching GR1 constants"
            )
            fbfm40 = np.full((H, W), 101.0, dtype=np.float32)
            cc     = np.full((H, W),  10.0, dtype=np.float32)
            ch_arr = np.full((H, W),   0.5, dtype=np.float32)

        self._save_to_cache(self._cache_file("fuel_model",    bbox), fbfm40, bbox)
        self._save_to_cache(self._cache_file("canopy_cover",  bbox), cc,     bbox)
        self._save_to_cache(self._cache_file("canopy_height", bbox), ch_arr, bbox)

    # ── API: Buildings (OSM Overpass) ─────────────────────────────────────────

    def _fetch_osm_polygons(
        self, bbox: BBox, H: int, W: int, tag: str
    ) -> np.ndarray:
        min_lon, min_lat, max_lon, max_lat = bbox
        query = (
            f"[out:json][timeout:60];\n"
            f'(way["{tag}"]({min_lat},{min_lon},{max_lat},{max_lon});\n'
            f' relation["{tag}"]["type"="multipolygon"]'
            f"({min_lat},{min_lon},{max_lat},{max_lon}););\nout geom;"
        )
        try:
            resp = requests.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": query},
                headers={"User-Agent": "FireSpreadML/1.0 fire-research"},
                timeout=75,
            )
            resp.raise_for_status()
            from shapely.geometry import Polygon
            from rasterio.features import rasterize
            from rasterio.transform import from_bounds
            polys = []
            for el in resp.json().get("elements", []):
                if el["type"] == "way" and "geometry" in el:
                    coords = [(p["lon"], p["lat"]) for p in el["geometry"]]
                    if len(coords) >= 3:
                        try:
                            polys.append(Polygon(coords))
                        except Exception:
                            pass
            if polys:
                transform = from_bounds(min_lon, min_lat, max_lon, max_lat, W, H)
                return rasterize(
                    [(p, 1) for p in polys],
                    out_shape=(H, W), transform=transform,
                    fill=0, all_touched=True, dtype=np.float32,
                )
        except Exception as e:
            logger.debug(f"  OSM {tag} fetch failed for {bbox}: {e}")
        return np.zeros((H, W), dtype=np.float32)

    # ── API: Roads (OSM Overpass) ─────────────────────────────────────────────

    def _fetch_osm_lines(self, bbox: BBox, H: int, W: int) -> np.ndarray:
        min_lon, min_lat, max_lon, max_lat = bbox
        query = (
            f"[out:json][timeout:45];\n"
            "(way[\"highway\"~\"motorway|trunk|primary|secondary|tertiary|residential\"]"
            f"({min_lat},{min_lon},{max_lat},{max_lon}););\nout geom;"
        )
        try:
            resp = requests.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": query},
                headers={"User-Agent": "FireSpreadML/1.0 fire-research"},
                timeout=60,
            )
            resp.raise_for_status()
            from shapely.geometry import LineString
            from rasterio.features import rasterize
            from rasterio.transform import from_bounds
            lines = []
            for el in resp.json().get("elements", []):
                if el["type"] == "way" and "geometry" in el:
                    coords = [(p["lon"], p["lat"]) for p in el["geometry"]]
                    if len(coords) >= 2:
                        lines.append(LineString(coords))
            if lines:
                transform = from_bounds(min_lon, min_lat, max_lon, max_lat, W, H)
                return rasterize(
                    [(line, 1) for line in lines],
                    out_shape=(H, W), transform=transform,
                    fill=0, all_touched=True, dtype=np.float32,
                )
        except Exception as e:
            logger.debug(f"  OSM roads fetch failed for {bbox}: {e}")
        return np.zeros((H, W), dtype=np.float32)

    # ── API: Population (GPW v4 via Planetary Computer) ───────────────────────

    def _fetch_population(self, bbox: BBox, H: int, W: int) -> np.ndarray:
        # GPW v4 is accessed via GDAL VSICURL which requires libcurl ≥ 7.68.
        # The bundled rasterio may conflict with the system libcurl, causing
        # a segfault via curl_multi_poll().  Use a constant proxy until the
        # environment's curl is updated.  Wildland fire areas are typically
        # low-density, so 10 people/km² is a reasonable prior.
        return np.full((H, W), 10.0, dtype=np.float32)

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _bbox_key(self, bbox: BBox) -> str:
        return "{:.3f}_{:.3f}_{:.3f}_{:.3f}".format(*bbox)

    def _cache_file(self, channel: str, bbox: BBox) -> Path:
        return self.cache_dir / self._bbox_key(bbox) / f"{channel}.tif"

    def _save_to_cache(self, path: Path, data: np.ndarray, bbox: BBox) -> None:
        import os
        import rasterio
        from rasterio.transform import from_bounds
        path.parent.mkdir(parents=True, exist_ok=True)
        min_lon, min_lat, max_lon, max_lat = bbox
        transform = from_bounds(
            min_lon, min_lat, max_lon, max_lat, data.shape[1], data.shape[0]
        )
        # Use PID in tmp name to avoid DataLoader worker races on the same file.
        tmp = path.with_name(f"{path.stem}_tmp_{os.getpid()}.tif")
        with rasterio.open(
            tmp, "w", driver="GTiff",
            height=data.shape[0], width=data.shape[1],
            count=1, dtype="float32", crs="EPSG:4326",
            transform=transform, compress="lzw",
        ) as dst:
            dst.write(data.astype(np.float32), 1)
        os.replace(tmp, path)   # atomic on Linux — last writer wins, file always complete

    # ── Raster I/O ────────────────────────────────────────────────────────────

    def _read_tif(
        self,
        path: Path,
        bbox: BBox,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> np.ndarray:
        if not path.exists():
            return self._empty(H, W)
        try:
            import rasterio
            from rasterio.enums import Resampling
            from rasterio.windows import from_bounds

            min_lon, min_lat, max_lon, max_lat = bbox
            with rasterio.open(path) as src:
                window = from_bounds(
                    min_lon, min_lat, max_lon, max_lat, transform=src.transform
                )
                data = src.read(
                    1, window=window, boundless=True,
                    out_shape=(H, W),
                    resampling=Resampling.bilinear,
                    out_dtype="float32", fill_value=0.0,
                )
                if src.nodata is not None:
                    data[data == src.nodata] = np.nan
            return np.nan_to_num(data, nan=0.0)
        except Exception as exc:
            logger.error(f"Failed to read {path}: {exc}")
            return self._empty(H, W)

    # ── Terrain derivatives ───────────────────────────────────────────────────

    @staticmethod
    def _slope_aspect(
        elevation: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        lat_res = abs(np.mean(np.diff(lats)))
        lon_res = abs(np.mean(np.diff(lons)))
        mean_lat_rad = np.radians(np.mean(lats))
        dy = lat_res * 111_320.0
        dx = lon_res * 111_320.0 * np.cos(mean_lat_rad)
        dz_row, dz_col = np.gradient(elevation, dy, dx)
        slope = np.degrees(np.arctan(np.sqrt(dz_col ** 2 + dz_row ** 2)))
        aspect = np.degrees(np.arctan2(-dz_col, dz_row))
        aspect = (aspect + 360.0) % 360.0
        return slope.astype(np.float32), aspect.astype(np.float32)
