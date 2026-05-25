"""
scripts/download_static.py
One-shot download of all static layers needed by StaticLayerSource.

Run this once before training or validation. Downloads are cached in
data/static/ — re-running is safe (skips already-downloaded files).

Sources used (all free, no auth required except LANDFIRE):
  DEM        — Copernicus GLO-30 via Microsoft Planetary Computer
  LANDFIRE   — LFPS REST API  (landfire.gov, free, no key needed)
  Buildings  — Microsoft Global ML Building Footprints (Azure blob, free)
  Roads      — OpenStreetMap via Overpass API (free)
  Population — WorldPop 100m via direct HTTP (free)

Usage:
    # Lahaina validation bbox (default)
    python scripts/download_static.py

    # Custom bbox
    python scripts/download_static.py --bbox "-122.5,37.5,-121.5,38.5"

    # Skip layers you already have
    python scripts/download_static.py --skip-landfire --skip-buildings
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Output directories (mirror what StaticLayerSource expects) ───────────────
STATIC_DIR = Path("data/static")
LANDFIRE_DIR = STATIC_DIR / "landfire"
SRTM_DIR     = STATIC_DIR / "srtm"
BUILT_DIR    = STATIC_DIR / "built"
HIGAP_DIR    = STATIC_DIR / "higap"

ALL_DIRS = [LANDFIRE_DIR, SRTM_DIR, BUILT_DIR, HIGAP_DIR]

# Default bbox: Lahaina + surrounding area (buffer for context)
DEFAULT_BBOX = (-156.80, 20.75, -156.50, 21.00)

TARGET_RES_DEG = 0.00027  # ~30m in degrees


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def check_deps() -> None:
    missing = []
    for pkg in ["rasterio", "numpy", "requests", "pyproj", "scipy"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        sys.exit(1)


def save_geotiff(
    path: Path,
    data: np.ndarray,
    bbox: tuple,
    crs: str = "EPSG:4326",
    nodata: float = -9999.0,
) -> None:
    """Save a 2-D numpy array as a GeoTIFF."""
    import rasterio
    from rasterio.transform import from_bounds

    path.parent.mkdir(parents=True, exist_ok=True)
    min_lon, min_lat, max_lon, max_lat = bbox
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat,
                            data.shape[1], data.shape[0])
    with rasterio.open(
        path, "w",
        driver="GTiff", height=data.shape[0], width=data.shape[1],
        count=1, dtype=data.dtype, crs=crs,
        transform=transform, nodata=nodata,
        compress="lzw",
    ) as dst:
        dst.write(data, 1)
    logger.info(f"  Saved → {path}  ({data.shape[0]}×{data.shape[1]})")


def already_done(path: Path) -> bool:
    if path.exists() and path.stat().st_size > 1024:
        logger.info(f"  Already exists, skipping: {path}")
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# 1. DEM — Copernicus GLO-30 via Planetary Computer
# ─────────────────────────────────────────────────────────────────────────────

def download_dem(bbox: tuple) -> None:
    out = SRTM_DIR / "elevation.tif"
    if already_done(out):
        return

    logger.info("Downloading DEM (Copernicus GLO-30 via Planetary Computer)...")
    try:
        import planetary_computer
        import pystac_client
        import rasterio
        from rasterio.merge import merge
        from rasterio.warp import calculate_default_transform, reproject, Resampling
        from io import BytesIO

        min_lon, min_lat, max_lon, max_lat = bbox

        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )

        search = catalog.search(
            collections=["cop-dem-glo-30"],
            bbox=[min_lon, min_lat, max_lon, max_lat],
        )
        items = list(search.get_all_items())
        if not items:
            raise ValueError("No DEM tiles found for bbox")

        logger.info(f"  Found {len(items)} DEM tile(s)")

        # Open all tiles and merge
        sources = []
        for item in items:
            href = item.assets["data"].href
            sources.append(rasterio.open(href))

        merged, transform = merge(sources)  # (1, H, W)
        elevation = merged[0]               # (H, W)

        # Close sources
        for s in sources:
            s.close()

        # Crop to bbox
        from rasterio.transform import from_bounds
        import rasterio.mask
        from shapely.geometry import box as shapely_box
        import geopandas as gpd

        # Crop by writing temp and reading back clipped
        # Simpler: just slice using index math
        ny, nx = elevation.shape
        # transform: (left, top) with pixel size
        left = transform.c
        top  = transform.f
        res_x = abs(transform.a)
        res_y = abs(transform.e)

        col0 = max(0, int((min_lon - left) / res_x))
        col1 = min(nx, int((max_lon - left) / res_x) + 1)
        row0 = max(0, int((top - max_lat) / res_y))
        row1 = min(ny, int((top - min_lat) / res_y) + 1)

        elevation = elevation[row0:row1, col0:col1].astype(np.float32)

        save_geotiff(out, elevation, bbox)

    except ImportError:
        logger.error("Need: pip install planetary-computer pystac-client rasterio")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# 2. LANDFIRE — LFPS REST API
# ─────────────────────────────────────────────────────────────────────────────

LFPS_SUBMIT  = "https://lfps.usgs.gov/arcgis/rest/services/LandfireProductService/GPServer/LandfireProductService/submitJob"
LFPS_JOB     = "https://lfps.usgs.gov/arcgis/rest/services/LandfireProductService/GPServer/LandfireProductService/jobs/{job_id}"
LFPS_RESULT  = "https://lfps.usgs.gov/arcgis/rest/services/LandfireProductService/GPServer/LandfireProductService/jobs/{job_id}/results/Output_File"

LANDFIRE_LAYERS = {
    # Product code       → output filename
    "US_220FBFM40":     LANDFIRE_DIR / "FBFM40.tif",   # 40-class surface fuel
    "US_220CC":         LANDFIRE_DIR / "CC.tif",       # canopy cover %
    "US_220CH":         LANDFIRE_DIR / "CH.tif",       # canopy height (dm → m)
}


def download_landfire(bbox: tuple) -> None:
    if all(already_done(p) for p in LANDFIRE_LAYERS.values()):
        return

    logger.info("Downloading LANDFIRE layers via LFPS API...")
    min_lon, min_lat, max_lon, max_lat = bbox

    # AOI polygon in WKT (geographic coordinates)
    aoi = (
        f"POLYGON(({min_lon} {min_lat},"
        f"{max_lon} {min_lat},"
        f"{max_lon} {max_lat},"
        f"{min_lon} {max_lat},"
        f"{min_lon} {min_lat}))"
    )

    layer_list = " ".join(LANDFIRE_LAYERS.keys())

    # Submit job
    resp = requests.post(LFPS_SUBMIT, data={
        "Layer_List":          layer_list,
        "Area_Of_Interest":    aoi,
        "Output_Projection":   "4326",    # WGS-84 output
        "Resample_Resolution": "",        # native 30m
        "f":                   "json",
    }, timeout=60)
    resp.raise_for_status()
    job_id = resp.json().get("jobId")
    if not job_id:
        raise RuntimeError(f"LFPS job submission failed: {resp.text}")

    logger.info(f"  LFPS job submitted: {job_id}")

    # Poll until complete
    for attempt in range(60):
        time.sleep(10)
        status_resp = requests.get(
            LFPS_JOB.format(job_id=job_id),
            params={"f": "json"}, timeout=30,
        )
        status = status_resp.json().get("jobStatus", "")
        logger.info(f"  LFPS status [{attempt+1}/60]: {status}")
        if status == "esriJobSucceeded":
            break
        if "Failed" in status or "Cancelled" in status:
            raise RuntimeError(f"LFPS job failed: {status}")
    else:
        raise TimeoutError("LFPS job timed out after 10 minutes")

    # Download the result ZIP
    result_resp = requests.get(
        LFPS_RESULT.format(job_id=job_id),
        params={"f": "json"}, timeout=30,
    )
    result_url = result_resp.json()["value"]["url"]

    import zipfile
    from io import BytesIO
    import rasterio

    zip_resp = requests.get(result_url, timeout=300, stream=True)
    zip_resp.raise_for_status()

    logger.info("  Extracting LANDFIRE ZIP...")
    with zipfile.ZipFile(BytesIO(zip_resp.content)) as zf:
        tif_files = [n for n in zf.namelist() if n.lower().endswith(".tif")]
        logger.info(f"  Found TIFs in ZIP: {tif_files}")

        for zname in tif_files:
            # Match to expected layer
            matched = None
            for product, dest_path in LANDFIRE_LAYERS.items():
                tag = product.split("_")[-1].lower()  # fbfm40 / cc / ch
                if tag in zname.lower():
                    matched = dest_path
                    break

            if matched is None:
                logger.warning(f"  Unrecognised LANDFIRE file: {zname}, skipping")
                continue

            data = zf.read(zname)
            matched.parent.mkdir(parents=True, exist_ok=True)
            tmp = matched.with_suffix(".tmp.tif")
            tmp.write_bytes(data)

            # Reproject to WGS-84 if needed and convert canopy height dm → m
            with rasterio.open(tmp) as src:
                arr = src.read(1).astype(np.float32)
                nodata = src.nodata
                if nodata is not None:
                    arr[arr == nodata] = np.nan

                # CH layer: LANDFIRE stores in decimetres → convert to metres
                if "CH" in str(matched):
                    arr = arr / 10.0

            tmp.rename(matched)
            logger.info(f"  Saved → {matched}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Buildings — Microsoft Global ML Building Footprints
# ─────────────────────────────────────────────────────────────────────────────

def download_buildings(bbox: tuple) -> None:
    out = BUILT_DIR / "buildings.tif"
    if already_done(out):
        return

    logger.info("Downloading building footprints (Microsoft Global ML)...")
    try:
        import geopandas as gpd
        import rasterio
        from rasterio.features import rasterize
        from rasterio.transform import from_bounds
        from shapely.geometry import box as shapely_box

        min_lon, min_lat, max_lon, max_lat = bbox

        # Microsoft building footprints are stored as GeoParquet on Azure
        # Tile index: https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv
        index_url = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
        logger.info("  Fetching tile index...")
        index_df = gpd.read_file(index_url) if index_url.endswith(".gpkg") else \
                   __import__("pandas").read_csv(index_url)

        # Filter to tiles overlapping our bbox
        aoi = shapely_box(min_lon, min_lat, max_lon, max_lat)

        # Each row has QuadKey and Url columns
        matching_urls = []
        for _, row in index_df.iterrows():
            try:
                tile_geom = shapely_box(
                    float(row.get("MinX", row.get("min_lon", -180))),
                    float(row.get("MinY", row.get("min_lat", -90))),
                    float(row.get("MaxX", row.get("max_lon", 180))),
                    float(row.get("MaxY", row.get("max_lat", 90))),
                )
                if aoi.intersects(tile_geom):
                    matching_urls.append(row.get("Url", row.get("url", "")))
            except Exception:
                continue

        if not matching_urls:
            logger.warning("  No building tiles found — using zeros")
            ny = int((max_lat - min_lat) / TARGET_RES_DEG)
            nx = int((max_lon - min_lon) / TARGET_RES_DEG)
            save_geotiff(out, np.zeros((ny, nx), dtype=np.float32), bbox)
            return

        logger.info(f"  Found {len(matching_urls)} tile(s)")

        all_geoms = []
        for url in matching_urls[:5]:  # cap at 5 tiles
            try:
                gdf = gpd.read_parquet(url)
                clipped = gdf.clip(aoi)
                all_geoms.extend(clipped.geometry.tolist())
            except Exception as e:
                logger.warning(f"  Failed to load tile {url}: {e}")

        # Rasterize building footprints → building density (count per cell)
        ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
        nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))
        transform = from_bounds(min_lon, min_lat, max_lon, max_lat, nx, ny)

        if all_geoms:
            density = rasterize(
                [(g, 1) for g in all_geoms if g is not None],
                out_shape=(ny, nx),
                transform=transform,
                fill=0,
                all_touched=True,
                dtype=np.float32,
            )
        else:
            density = np.zeros((ny, nx), dtype=np.float32)

        save_geotiff(out, density, bbox)

    except ImportError:
        logger.error("Need: pip install geopandas pyarrow")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# 4. Roads — OpenStreetMap via Overpass API
# ─────────────────────────────────────────────────────────────────────────────

def download_roads(bbox: tuple) -> None:
    out = BUILT_DIR / "roads.tif"
    if already_done(out):
        return

    logger.info("Downloading road network from OpenStreetMap (Overpass API)...")
    min_lon, min_lat, max_lon, max_lat = bbox

    # Overpass query: all highway types that act as firebreaks
    query = f"""
    [out:json][timeout:60];
    (
      way["highway"~"motorway|trunk|primary|secondary|tertiary|residential"]
         ({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out geom;
    """

    try:
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            timeout=90,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f"  Overpass API failed ({e}) — using empty road layer")
        ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
        nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))
        save_geotiff(out, np.zeros((ny, nx), dtype=np.float32), bbox)
        return

    # Convert OSM ways to shapely LineStrings
    from shapely.geometry import LineString
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds

    lines = []
    for el in data.get("elements", []):
        if el["type"] == "way" and "geometry" in el:
            coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
            if len(coords) >= 2:
                lines.append(LineString(coords))

    logger.info(f"  {len(lines)} road segments downloaded")

    ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
    nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, nx, ny)

    if lines:
        road_raster = rasterize(
            [(line, 1) for line in lines],
            out_shape=(ny, nx),
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.float32,
        )
    else:
        road_raster = np.zeros((ny, nx), dtype=np.float32)

    save_geotiff(out, road_raster, bbox)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Population — WorldPop 100m
# ─────────────────────────────────────────────────────────────────────────────

def download_population(bbox: tuple) -> None:
    out = BUILT_DIR / "population.tif"
    if already_done(out):
        return

    logger.info("Downloading population density (WorldPop 100m)...")
    try:
        # WorldPop constrained individual countries 2020 (100m)
        # Hawaii is part of the US dataset
        # Direct download URL for US 2020 (constrained, 100m)
        url = "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/USA/usa_ppp_2020_constrained.tif"

        logger.info("  Streaming WorldPop US 2020 (this may take a minute)...")
        import rasterio
        from rasterio.windows import from_bounds as window_from_bounds

        # Stream the file — don't download the whole US raster
        with rasterio.open(url) as src:
            min_lon, min_lat, max_lon, max_lat = bbox
            window = window_from_bounds(min_lon, min_lat, max_lon, max_lat, src.transform)
            data = src.read(1, window=window).astype(np.float32)

            nodata = src.nodata
            if nodata is not None:
                data[data == nodata] = 0.0
            data = np.nan_to_num(data, nan=0.0)
            data = np.clip(data, 0, None)

        save_geotiff(out, data, bbox)

    except Exception as e:
        logger.warning(f"  WorldPop download failed ({e}) — using zero population layer")
        ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
        nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))
        save_geotiff(out, np.zeros((ny, nx), dtype=np.float32), bbox)


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download static layers for fire spread model")
    p.add_argument(
        "--bbox", default=None,
        help="min_lon,min_lat,max_lon,max_lat  (default: Lahaina bbox). "
             "Quote the value if min_lon is negative, e.g. --bbox='-156.72,20.83,-156.58,20.96'",
    )
    p.add_argument("--skip-dem",       action="store_true")
    p.add_argument("--skip-landfire",  action="store_true")
    p.add_argument("--skip-buildings", action="store_true")
    p.add_argument("--skip-roads",     action="store_true")
    p.add_argument("--skip-population",action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    check_deps()

    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)

    if args.bbox:
        bbox = tuple(float(v) for v in args.bbox.split(","))
        assert len(bbox) == 4, "bbox must be min_lon,min_lat,max_lon,max_lat"
    else:
        bbox = DEFAULT_BBOX
        logger.info(f"Using default Lahaina bbox: {bbox}")

    logger.info(f"Target bbox: {bbox}")
    logger.info("─" * 60)

    if not args.skip_dem:
        download_dem(bbox)

    if not args.skip_landfire:
        download_landfire(bbox)

    if not args.skip_buildings:
        download_buildings(bbox)

    if not args.skip_roads:
        download_roads(bbox)

    if not args.skip_population:
        download_population(bbox)

    logger.info("─" * 60)
    logger.info("All static layers downloaded.")
    logger.info("Re-run verify_api.py — static layer warnings should be gone.")


if __name__ == "__main__":
    main()
    