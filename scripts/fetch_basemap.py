"""
scripts/fetch_basemap.py
Fetch and stitch satellite imagery tiles from ESRI World Imagery for a given bbox.
"""

from __future__ import annotations

import math
import logging
from pathlib import Path
import requests
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0 * n)
    return xtile, ytile


def tile_to_latlon(xtile: int, ytile: int, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def fetch_basemap_image(
    bbox: tuple[float, float, float, float],
    zoom: int = 14,
    cache_dir: str = "cache/static",
    out_name: str = "lahaina_satellite.png",
) -> Path:
    """
    Fetch satellite tiles, stitch them, crop to bbox, and save to cache_dir.
    bbox: (min_lon, min_lat, max_lon, max_lat)
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    out_path = cache_path / out_name

    logger.info(f"Fetching satellite tiles for bbox={bbox} at zoom={zoom}...")

    # Find tile bounds (note that ytile decreases as lat increases)
    x0, y0 = latlon_to_tile(max_lat, min_lon, zoom)
    x1, y1 = latlon_to_tile(min_lat, max_lon, zoom)

    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)

    # Add a 1-tile buffer to ensure complete coverage of cropped region
    xmin, xmax = xmin - 1, xmax + 1
    ymin, ymax = ymin - 1, ymax + 1

    tile_w, tile_h = 256, 256
    canvas_w = (xmax - xmin + 1) * tile_w
    canvas_h = (ymax - ymin + 1) * tile_h
    canvas = Image.new("RGB", (canvas_w, canvas_h))

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    for x in range(xmin, xmax + 1):
        for y in range(ymin, ymax + 1):
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
            try:
                resp = requests.get(url, headers=headers, timeout=15)
                if resp.status_code == 200:
                    tile_img = Image.open(io.BytesIO(resp.content) if 'io' in globals() else __import__('io').BytesIO(resp.content))
                    px = (x - xmin) * tile_w
                    py = (y - ymin) * tile_h
                    canvas.paste(tile_img, (px, py))
                else:
                    logger.warning(f"Failed to fetch tile {x},{y} at zoom {zoom} (HTTP {resp.status_code})")
            except Exception as e:
                logger.error(f"Error fetching tile {x},{y}: {e}")

    # Lat/Lon bounding box of the entire stitched canvas
    c_lat_max, c_lon_min = tile_to_latlon(xmin, ymin, zoom)
    c_lat_min, c_lon_max = tile_to_latlon(xmax + 1, ymax + 1, zoom)

    # Linear interpolation to find crop boundaries inside the stitched canvas
    def get_pixel_coords(lon, lat):
        px = int((lon - c_lon_min) / (c_lon_max - c_lon_min) * canvas_w)
        # y starts from the top in image coordinates, but lat increases upward
        py = int((c_lat_max - lat) / (c_lat_max - c_lat_min) * canvas_h)
        return px, py

    crop_x0, crop_y1 = get_pixel_coords(min_lon, min_lat)
    crop_x1, crop_y0 = get_pixel_coords(max_lon, max_lat)

    # Ensure coordinates are within image bounds
    crop_x0 = max(0, min(crop_x0, canvas_w))
    crop_x1 = max(0, min(crop_x1, canvas_w))
    crop_y0 = max(0, min(crop_y0, canvas_h))
    crop_y1 = max(0, min(crop_y1, canvas_h))

    # Crop to exact bounding box
    cropped = canvas.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    cropped.save(out_path)
    logger.info(f"Stitched basemap saved successfully → {out_path} ({cropped.size[0]}x{cropped.size[1]})")
    return out_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--bbox", default="-156.72,20.83,-156.58,20.96")
    p.add_argument("--zoom", type=int, default=14)
    p.add_argument("--out", default="lahaina_satellite.png")
    args = p.parse_args()
    
    bbox = tuple(float(v) for v in args.bbox.split(","))
    fetch_basemap_image(bbox, args.zoom, out_name=args.out)
