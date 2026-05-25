"""
data/wfigs.py
WFIGS / NIFC Interagency Fire Perimeter data source.

Queries the NIFC WFIGS ArcGIS REST API for *current* wildland fire perimeters
and rasterizes matching polygons onto the target grid.

API endpoint (public, no authentication required):
  https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/
  Current_WildlandFire_Perimeters/FeatureServer/0/query

Important limitation — WFIGS only carries *current* fire perimeters. For
historical timestamps used in TRAIN mode the endpoint will almost always
return an empty feature set. This is expected and by design: FIRMS/VIIRS
(fire_mask_t0, fire_age) is the authoritative source for historical fire
state during training. WFIGSPerimeterSource therefore returns a zero array
silently when no perimeters are returned, and callers should treat
wfigs_perimeter as a supplementary live-mode channel.

Mode behavior:
  LIVE / VALIDATE  →  query the live endpoint; results are useful
  TRAIN            →  query the live endpoint; returns zeros (expected)

Rasterization:
  Uses shapely.geometry.Polygon for point-in-polygon tests when shapely is
  installed. Falls back to a pure-NumPy ray-casting implementation otherwise.

Caching:
  API responses are cached as JSON under cache/wfigs/<date>_<bbox>.json.
  The WFIGS endpoint refreshes every ~5 minutes; daily caching is sufficient
  for training and retrospective validation purposes.

Provides channel:
  wfigs_perimeter  —  binary 0/1 float32 array (H, W)
                      1 = grid cell centre is inside a mapped fire perimeter
                      0 = outside all perimeters (or no perimeters returned)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests

from config import BBox, RunMode
from data.base import DataSource

logger = logging.getLogger(__name__)

_WFIGS_URL = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services"
    "/Current_WildlandFire_Perimeters/FeatureServer/0/query"
)

# Try to import shapely once at module load; the flag is used in rasterization.
try:
    from shapely.geometry import Point, shape as shapely_shape
    _SHAPELY_AVAILABLE = True
except ImportError:
    _SHAPELY_AVAILABLE = False


class WFIGSPerimeterSource(DataSource):
    """
    Rasterize NIFC WFIGS current fire perimeter polygons onto the target grid.

    Args:
        mode:       RunMode (LIVE / VALIDATE / TRAIN).
        cache_dir:  Directory for JSON response cache files.
                    Defaults to ``cache/wfigs``.
        timeout:    HTTP request timeout in seconds. Defaults to 60.
    """

    def __init__(
        self,
        mode: RunMode,
        cache_dir: str = "cache/wfigs",
        timeout: int = 60,
    ):
        super().__init__(mode)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    @property
    def provides(self) -> list[str]:
        return ["wfigs_perimeter"]

    # ------------------------------------------------------------------
    def fetch(
        self,
        bbox: BBox,
        timestamp: datetime,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> dict[str, np.ndarray]:

        H, W = len(target_lats), len(target_lons)
        zeros: dict[str, np.ndarray] = {
            "wfigs_perimeter": np.zeros((H, W), dtype=np.float32)
        }

        try:
            features = self._get_features(bbox, timestamp)
        except Exception as exc:
            logger.warning(
                f"WFIGS fetch failed for {bbox} at {timestamp}: {exc}. "
                "Returning zero perimeter array."
            )
            return zeros

        if not features:
            logger.info(
                f"WFIGS returned no perimeters for {bbox} at {timestamp}. "
                "This is expected for historical (TRAIN) timestamps."
            )
            return zeros

        perimeter = self._rasterize(features, target_lats, target_lons, H, W)
        logger.info(
            f"WFIGS rasterized {len(features)} perimeter(s); "
            f"{int(perimeter.sum())} cells marked inside a perimeter."
        )
        return {"wfigs_perimeter": perimeter}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_features(
        self, bbox: BBox, timestamp: datetime
    ) -> list[dict[str, Any]]:
        """
        Return a list of GeoJSON Feature dicts from the WFIGS API.

        Checks the daily cache first; on miss, queries the live endpoint and
        writes the result to cache.
        """
        min_lon, min_lat, max_lon, max_lat = bbox
        bbox_str = (
            f"{min_lon:.4f}_{min_lat:.4f}_{max_lon:.4f}_{max_lat:.4f}"
            .replace(".", "d").replace("-", "n")
        )
        date_str = timestamp.strftime("%Y-%m-%d")
        cache_file = self.cache_dir / f"{date_str}_{bbox_str}.json"

        if cache_file.exists():
            logger.debug(f"WFIGS cache hit: {cache_file.name}")
            with cache_file.open() as fh:
                return json.load(fh)

        features = self._query_api(min_lon, min_lat, max_lon, max_lat)
        with cache_file.open("w") as fh:
            json.dump(features, fh)

        return features

    def _query_api(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
    ) -> list[dict[str, Any]]:
        """Issue one query to the WFIGS FeatureServer and return features."""
        params: dict[str, Any] = {
            "where": "1=1",
            "geometry": f"{min_lon},{min_lat},{max_lon},{max_lat}",
            "geometryType": "esriGeometryEnvelope",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": (
                "poly_IncidentName,poly_CreateDate,"
                "poly_DateCurrent,poly_Acres"
            ),
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
        }

        logger.info(f"Querying WFIGS for bbox=({min_lon},{min_lat},{max_lon},{max_lat})")
        resp = requests.get(_WFIGS_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()

        data = resp.json()
        if "features" not in data:
            logger.warning(f"WFIGS response missing 'features' key: {str(data)[:200]}")
            return []

        features: list[dict[str, Any]] = data["features"]
        logger.debug(f"WFIGS returned {len(features)} feature(s).")
        return features

    # ------------------------------------------------------------------
    # Rasterization
    # ------------------------------------------------------------------

    def _rasterize(
        self,
        features: list[dict[str, Any]],
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> np.ndarray:
        """
        Mark each (H, W) grid cell as 1.0 if its centre falls inside any
        returned perimeter polygon.
        """
        mask = np.zeros((H, W), dtype=np.float32)

        # Build a flat list of (exterior_ring, optional_holes) tuples.
        # A "ring" is a list of (lon, lat) coordinate pairs.
        polygons: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
        for feat in features:
            geom = feat.get("geometry")
            if geom is None:
                continue
            geom_type = geom.get("type", "")
            coords = geom.get("coordinates", [])
            if geom_type == "Polygon":
                polygons.extend(self._parse_polygon_coords(coords))
            elif geom_type == "MultiPolygon":
                for poly_coords in coords:
                    polygons.extend(self._parse_polygon_coords(poly_coords))

        if not polygons:
            return mask

        if _SHAPELY_AVAILABLE:
            return self._rasterize_shapely(polygons, target_lats, target_lons, H, W)
        return self._rasterize_raycasting(polygons, target_lats, target_lons, H, W)

    @staticmethod
    def _parse_polygon_coords(
        coords: list,
    ) -> list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]]:
        """
        Convert a GeoJSON Polygon coordinate array into a list of
        (exterior_ring, holes) tuples.  Returns an empty list if coords are
        malformed.
        """
        if not coords or not isinstance(coords, list):
            return []
        exterior: list[tuple[float, float]] = [
            (float(p[0]), float(p[1])) for p in coords[0]
        ]
        holes: list[list[tuple[float, float]]] = [
            [(float(p[0]), float(p[1])) for p in ring]
            for ring in coords[1:]
        ]
        if len(exterior) < 3:
            return []
        return [(exterior, holes)]

    # ------------------------------------------------------------------
    # Shapely-based rasterization (preferred)
    # ------------------------------------------------------------------

    def _rasterize_shapely(
        self,
        polygons: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]],
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> np.ndarray:
        """Use shapely for point-in-polygon tests (vectorised per polygon)."""
        from shapely.geometry import MultiPolygon
        from shapely.geometry import Polygon as ShapelyPolygon
        from shapely.vectorized import contains  # shapely ≥ 1.6

        mask = np.zeros((H, W), dtype=np.float32)
        lon_grid, lat_grid = np.meshgrid(target_lons, target_lats)

        for exterior, holes in polygons:
            try:
                poly = ShapelyPolygon(exterior, holes)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                inside = contains(poly, lon_grid.ravel(), lat_grid.ravel())
                mask += inside.reshape(H, W).astype(np.float32)
            except Exception as exc:
                logger.debug(f"shapely rasterization error for one polygon: {exc}")
                continue

        return np.clip(mask, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Pure-NumPy ray-casting fallback
    # ------------------------------------------------------------------

    def _rasterize_raycasting(
        self,
        polygons: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]],
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        H: int,
        W: int,
    ) -> np.ndarray:
        """
        Ray-casting point-in-polygon test implemented with NumPy broadcasting.

        For each polygon, casts a horizontal ray rightward from every grid cell
        centre and counts edge crossings. Odd count → inside. Holes are
        handled by subtracting their contribution.
        """
        mask = np.zeros((H, W), dtype=np.float32)
        lon_grid, lat_grid = np.meshgrid(target_lons, target_lats)

        for exterior, holes in polygons:
            inside = self._ray_cast_ring(exterior, lon_grid, lat_grid)
            for hole in holes:
                inside = inside & ~self._ray_cast_ring(hole, lon_grid, lat_grid)
            mask += inside.astype(np.float32)

        return np.clip(mask, 0.0, 1.0)

    @staticmethod
    def _ray_cast_ring(
        ring: list[tuple[float, float]],
        lon_grid: np.ndarray,
        lat_grid: np.ndarray,
    ) -> np.ndarray:
        """
        Vectorised even-odd ray-cast for a single ring (exterior or hole).

        Parameters
        ----------
        ring:     list of (lon, lat) coordinate pairs (closed or open ring)
        lon_grid: (H, W) array of point longitudes
        lat_grid: (H, W) array of point latitudes

        Returns
        -------
        Boolean (H, W) array — True where the point is inside the ring.
        """
        n = len(ring)
        # Ensure the ring is closed
        if ring[0] != ring[-1]:
            ring = ring + [ring[0]]
            n += 1

        xs = np.array([p[0] for p in ring], dtype=np.float64)  # longitudes
        ys = np.array([p[1] for p in ring], dtype=np.float64)  # latitudes

        inside = np.zeros(lon_grid.shape, dtype=bool)

        # Iterate over each edge of the ring.  For a polygon with many
        # vertices this is O(V) loops of vectorised (H*W) operations —
        # far cheaper than looping over every grid cell.
        for i in range(n - 1):
            x1, y1 = xs[i],     ys[i]
            x2, y2 = xs[i + 1], ys[i + 1]

            # Does the horizontal ray from (px, py) rightward cross this edge?
            # Condition 1: py is strictly between y1 and y2
            cond_y = ((y1 > lat_grid) != (y2 > lat_grid))

            # x-coordinate of the edge at py
            # (avoid division by zero when y1 == y2 — cond_y already False)
            dy = y2 - y1
            with np.errstate(divide="ignore", invalid="ignore"):
                x_intersect = x1 + (lat_grid - y1) * (x2 - x1) / dy

            # Condition 2: the intersection is to the right of px
            cond_x = lon_grid < x_intersect

            inside ^= cond_y & cond_x

        return inside
