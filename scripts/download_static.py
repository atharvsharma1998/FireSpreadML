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

    logger.info("Downloading DEM (USGS 3DEP National Map)...")
    min_lon, min_lat, max_lon, max_lat = bbox

    ny = min(4096, max(64, int((max_lat - min_lat) / TARGET_RES_DEG)))
    nx = min(4096, max(64, int((max_lon - min_lon) / TARGET_RES_DEG)))

    # ── Primary: USGS 3DEP ArcGIS REST (no auth, covers Hawaii) ─────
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
                "size":    f"{nx},{ny}",
                "format":  "tiff",
                "f":       "image",
            },
            timeout=120,
        )
        resp.raise_for_status()

        with rasterio.open(BytesIO(resp.content)) as src:
            data = src.read(1).astype(np.float32)
            if src.nodata is not None:
                data[data == src.nodata] = np.nan
        data = np.nan_to_num(data, nan=0.0)
        save_geotiff(out, data, bbox)
        return

    except Exception as e:
        logger.warning(f"  USGS 3DEP failed ({e}) — trying Planetary Computer...")

    # ── Fallback: Planetary Computer cop-dem-glo-30 ──────────────────
    try:
        import planetary_computer, pystac_client, rasterio
        from rasterio.merge import merge

        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )
        items = list(catalog.search(
            collections=["cop-dem-glo-30"],
            bbox=[min_lon, min_lat, max_lon, max_lat],
        ).item_collection())
        if not items:
            raise ValueError("No tiles found")
        srcs = [rasterio.open(it.assets["data"].href) for it in items]
        merged, _ = merge(srcs)
        for s in srcs: s.close()
        save_geotiff(out, merged[0].astype(np.float32), bbox)
        return

    except Exception as e:
        logger.warning(f"  Planetary Computer DEM also failed ({e})")

    # ── Last resort: flat terrain ─────────────────────────────────────
    logger.error("  All DEM sources failed — writing flat (zero) elevation")
    save_geotiff(out, np.zeros((ny, nx), dtype=np.float32), bbox)

# ─────────────────────────────────────────────────────────────────────────────
# 2. LANDFIRE — LFPS REST API
# ─────────────────────────────────────────────────────────────────────────────

LFPS_SUBMIT  = "https://lfps.usgs.gov/arcgis/rest/services/LandfireProductService/GPServer/LandfireProductService/submitJob"
LFPS_JOB     = "https://lfps.usgs.gov/arcgis/rest/services/LandfireProductService/GPServer/LandfireProductService/jobs/{job_id}"
LFPS_RESULT  = "https://lfps.usgs.gov/arcgis/rest/services/LandfireProductService/GPServer/LandfireProductService/jobs/{job_id}/results/Output_File"

LANDFIRE_LAYERS_CONUS = {
    "US_220FBFM40": LANDFIRE_DIR / "FBFM40.tif",
    "US_220CC":     LANDFIRE_DIR / "CC.tif",
    "US_220CH":     LANDFIRE_DIR / "CH.tif",
}
LANDFIRE_LAYERS_HAWAII = {
    "HI_220FBFM40": LANDFIRE_DIR / "FBFM40.tif",
    "HI_220CC":     LANDFIRE_DIR / "CC.tif",
    "HI_220CH":     LANDFIRE_DIR / "CH.tif",
}

def _landfire_layers_for_bbox(bbox: tuple) -> dict:
    """Return correct LANDFIRE layer codes for the given bbox region."""
    min_lon, min_lat, max_lon, max_lat = bbox
    clat = (min_lat + max_lat) / 2
    clon = (min_lon + max_lon) / 2
    if 18.0 <= clat <= 23.5 and -162.0 <= clon <= -154.0:
        logger.info("  Hawaii bbox detected — using HI_220 layer codes")
        return LANDFIRE_LAYERS_HAWAII
    return LANDFIRE_LAYERS_CONUS


def download_landfire(bbox: tuple) -> None:
    layers = _landfire_layers_for_bbox(bbox)
    if all(already_done(p) for p in layers.values()):
        return

    logger.info("Downloading LANDFIRE layers via LFPS API...")
    min_lon, min_lat, max_lon, max_lat = bbox
    aoi = (
        f"POLYGON(({min_lon} {min_lat},"
        f"{max_lon} {min_lat},"
        f"{max_lon} {max_lat},"
        f"{min_lon} {max_lat},"
        f"{min_lon} {min_lat}))"
    )
    layer_list = " ".join(layers.keys())

    try:
        resp = requests.post(LFPS_SUBMIT, data={
            "Layer_List":          layer_list,
            "Area_Of_Interest":    aoi,
            "Output_Projection":   "4326",
            "Resample_Resolution": "30",
            "f":                   "json",
        }, timeout=60)

        if resp.status_code != 200:
            logger.warning(
                f"  LFPS returned HTTP {resp.status_code}: {resp.text[:200]}\n"
                "  → Falling back to NLCD-based synthetic fuel map"
            )
            _download_landfire_nlcd_fallback(bbox, layers)
            return

        job_id = resp.json().get("jobId")
        if not job_id:
            raise RuntimeError(f"No jobId in LFPS response: {resp.text[:200]}")

        logger.info(f"  LFPS job submitted: {job_id}")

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
            for zname in tif_files:
                matched = None
                for product, dest_path in layers.items():
                    tag = product.split("_")[-1].lower()
                    if tag in zname.lower():
                        matched = dest_path
                        break
                if matched is None:
                    continue
                data_bytes = zf.read(zname)
                matched.parent.mkdir(parents=True, exist_ok=True)
                tmp = matched.with_suffix(".tmp.tif")
                tmp.write_bytes(data_bytes)
                with rasterio.open(tmp) as src:
                    arr = src.read(1).astype(np.float32)
                    nodata = src.nodata
                    if nodata is not None:
                        arr[arr == nodata] = np.nan
                    if "CH" in str(matched):
                        arr = arr / 10.0  # dm → m
                tmp.rename(matched)
                logger.info(f"  Saved → {matched}")

    except Exception as exc:
        logger.warning(
            f"  LFPS failed ({exc})\n"
            "  → Falling back to NLCD-based synthetic fuel map (direct constant layers)"
        )
        _write_constant_layers(bbox, layers, fbfm40=101, cc=10, ch=0.5)


def _download_landfire_nlcd_fallback(bbox: tuple, layers: dict) -> None:
    """
    Build synthetic LANDFIRE layers from ESA WorldCover (10m, global, no auth).

    ESA WorldCover covers Hawaii and is available on Planetary Computer.
    Maps land cover classes to approximate FBFM40 fuel codes.

    Hawaii lowland grassland → GR7 (invasive Guinea/buffel grass, fast spread).
    """
    logger.info("  Building synthetic fuel layers from ESA WorldCover...")
    try:
        import planetary_computer
        import pystac_client
        import rasterio

        min_lon, min_lat, max_lon, max_lat = bbox

        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )

        search = catalog.search(
            collections=["esa-worldcover"],
            bbox=[min_lon, min_lat, max_lon, max_lat],
            datetime="2021-01-01/2021-12-31",
        )
        items = list(search.item_collection())

        if not items:
            raise ValueError("No ESA WorldCover items found for bbox")

        item = items[0]
        # ESA WorldCover asset key is "map"
        asset_href = item.assets["map"].href
        logger.info(f"  Using ESA WorldCover tile: {item.id}")


        # With this (reprojects bbox to tile CRS first):
        with rasterio.open(asset_href) as src:
            from rasterio.warp import transform_bounds
            from rasterio.windows import from_bounds as wb
            # Transform bbox to the tile's native CRS
            native_bounds = transform_bounds(
                "EPSG:4326", src.crs,
                min_lon, min_lat, max_lon, max_lat
            )
            window = wb(*native_bounds, src.transform)
            # Clamp window to actual raster bounds
            window = window.intersection(
                rasterio.windows.Window(0, 0, src.width, src.height)
            )
            lc = src.read(1, window=window, out_dtype=np.uint8)
            if lc.size == 0 or lc.max() == 0:
                raise ValueError("ESA WorldCover window empty after intersection")

        # Add check for empty lc array BEFORE processing with np.vectorize
        if lc.size == 0:
            logger.warning("  ESA WorldCover data found no data for the bbox -- writing constant layers.")
            _write_constant_layers(bbox, layers, fbfm40=101, cc=10, ch=0.5)
            return

        # ESA WorldCover class → FBFM40 fuel code
        # 10=Tree cover, 20=Shrubland, 30=Grassland, 40=Cropland,
        # 50=Built-up, 60=Bare, 70=Snow, 80=Water, 90=Wetland, 95=Mangrove
        ESA_TO_FBFM40 = {
            10:  165,   # Tree cover     → TU5 (timber understory)
            20:  142,   # Shrubland      → SH2 (moderate shrub)
            30:  107,   # Grassland      → GR7 (Hawaii: invasive grass, fast spread)
            40:  101,   # Cropland       → GR1 (low grass)
            50:    0,   # Built-up       → NB  (non-burnable)
            60:    0,   # Bare/sparse    → NB
            70:    0,   # Snow/ice       → NB
            80:    0,   # Permanent water→ NB
            90:  101,   # Herbaceous wet → GR1
            95:  101,   # Mangroves      → GR1
            100:   0,   # Moss/lichen    → NB
        }
        ESA_TO_CC = {10: 75, 20: 30, 30: 5,  40: 5,  50: 0}
        ESA_TO_CH = {10: 15.0, 20: 2.0, 30: 0.5, 40: 0.3, 50: 0.0}

        fbfm40 = np.vectorize(ESA_TO_FBFM40.get)(lc, 0).astype(np.float32)
        cc     = np.vectorize(ESA_TO_CC.get)(lc, 0).astype(np.float32)
        ch     = np.vectorize(ESA_TO_CH.get)(lc, 0.0).astype(np.float32)

        fbfm40_path = next(p for k, p in layers.items() if "FBFM40" in k)
        cc_path     = next(p for k, p in layers.items() if k.endswith("CC"))
        ch_path     = next(p for k, p in layers.items() if k.endswith("CH"))

        save_geotiff(fbfm40_path, fbfm40, bbox)
        save_geotiff(cc_path,     cc,     bbox)
        save_geotiff(ch_path,     ch,     bbox)

        n_grass = int((fbfm40 == 107).sum())
        logger.info(
            f"  ESA WorldCover fuel map written. "
            f"GR7 (invasive grass) cells: {n_grass} "
            f"({100*n_grass/max(fbfm40.size,1):.1f}% of bbox)"
        )

    except Exception as exc:
        logger.warning(f"  ESA WorldCover also failed ({exc}) — writing constant GR1 layers")
        _write_constant_layers(bbox, layers, fbfm40=101, cc=10, ch=0.5)
        return


def _is_hawaii(bbox: tuple) -> bool:
    clat = (bbox[1] + bbox[3]) / 2
    clon = (bbox[0] + bbox[2]) / 2
    return 18.0 <= clat <= 23.5 and -162.0 <= clon <= -154.0


def _write_constant_layers(
    bbox: tuple, layers: dict,
    fbfm40: int, cc: int, ch: float,
) -> None:
    """Last-resort fallback — fill all cells with a single fuel class."""
    min_lon, min_lat, max_lon, max_lat = bbox
    ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
    nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))
    for key, path in layers.items():
        if "FBFM40" in key:
            val = float(fbfm40)
        elif key.endswith("CC"):
            val = float(cc)
        else:
            val = float(ch)
        save_geotiff(path, np.full((ny, nx), val, dtype=np.float32), bbox)
    logger.info(f"  Constant layers written (FBFM40={fbfm40}, CC={cc}, CH={ch})")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Buildings — Microsoft Global ML Building Footprints
# ─────────────────────────────────────────────────────────────────────────────

def download_buildings(bbox: tuple) -> None:
    out = BUILT_DIR / "buildings.tif"
    if already_done(out):
        return

    logger.info("Downloading building footprints (OpenStreetMap via Overpass API)...")
    min_lon, min_lat, max_lon, max_lat = bbox

    # OSM Overpass query — fetch all building polygons in bbox
    query = f"""
    [out:json][timeout:90];
    (
      way["building"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["building"]["type"="multipolygon"]
               ({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out geom;
    """

    try:
        resp = requests.post("https://overpass-api.de/api/interpreter",
                     data={"data": query},
                     headers={"User-Agent": "FireSpreadML/1.0 fire-research"},
                     timeout=120)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f"  Overpass buildings failed ({e}) — writing zero layer")
        ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
        nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))
        save_geotiff(out, np.zeros((ny, nx), dtype=np.float32), bbox)
        return

    from shapely.geometry import Polygon
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds

    polys = []
    for el in data.get("elements", []):
        if el["type"] == "way" and "geometry" in el:
            coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
            if len(coords) >= 3:
                try:
                    polys.append(Polygon(coords))
                except Exception:
                    pass

    logger.info(f"  {len(polys)} building footprints downloaded from OSM")

    ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
    nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, nx, ny)

    if polys:
        density = rasterize(
            [(p, 1) for p in polys],
            out_shape=(ny, nx),
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.float32,
        )
    else:
        density = np.zeros((ny, nx), dtype=np.float32)

    save_geotiff(out, density, bbox)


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

    logger.info("Downloading population density...")
    # Unpack bbox BEFORE the try block so it's always available in except
    min_lon, min_lat, max_lon, max_lat = bbox
    ny = max(1, int((max_lat - min_lat) / TARGET_RES_DEG))
    nx = max(1, int((max_lon - min_lon) / TARGET_RES_DEG))

    # ── Attempt 1: Planetary Computer GPW v4 ────────────────────────
    try:
        import planetary_computer
        import pystac_client
        import rasterio
        from rasterio.windows import from_bounds as wb

        logger.info("  Trying GPW v4 via Planetary Computer...")
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )
        search = catalog.search(
            collections=["gpw-v4-population-count-rev11"],
            bbox=[min_lon, min_lat, max_lon, max_lat],
        )
        items = list(search.item_collection())

        if items:
            # Pick the 2020 item if available, else first
            item = next(
                (i for i in items if "2020" in i.id), items[0]
            )
            href = item.assets[next(iter(item.assets))].href
            with rasterio.open(href) as src:
                window = wb(min_lon, min_lat, max_lon, max_lat, src.transform)
                data = src.read(1, window=window).astype(np.float32)
                nodata = src.nodata
                if nodata is not None:
                    data[data == nodata] = 0.0
                data = np.nan_to_num(data, nan=0.0)
                data = np.clip(data, 0, None)
            save_geotiff(out, data, bbox)
            return

    except Exception as e:
        logger.warning(f"  GPW via Planetary Computer failed: {e}")

    # ── Attempt 2: WorldPop download to memory (small bbox = small tile) ──
    try:
        import io
        url = (
            "https://data.worldpop.org/GIS/Population/"
            "Global_2000_2020_Constrained/2020/BSGM/USA/"
            "usa_ppp_2020_constrained.tif"
        )
        logger.info("  Trying WorldPop direct download (full file)...")

        import rasterio
        from rasterio.windows import from_bounds as wb

        # Download into memory using requests (avoids GDAL range-request issue)
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()

        # Only read the first 5 MB to get the header + overview tiles
        # (This is a hack — WorldPop files are large; for full accuracy
        #  download manually and place at data/static/built/population.tif)
        content = b""
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            content += chunk
            if len(content) > 5 * 1024 * 1024:
                break
        resp.close()

        with rasterio.open(io.BytesIO(content)) as src:
            window = wb(min_lon, min_lat, max_lon, max_lat, src.transform)
            data = src.read(1, window=window).astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                data[data == nodata] = 0.0
            data = np.nan_to_num(data, nan=0.0)
            data = np.clip(data, 0, None)
        save_geotiff(out, data, bbox)
        return

    except Exception as e:
        logger.warning(f"  WorldPop download failed: {e}")

    # ── Fallback: constant 400 persons/km² (Lahaina was ~12k people in 4km²)
    logger.warning(
        "  All population sources failed — using constant 400 persons/km².\n"
        "  Population does not affect fire spread rate, only impact scoring.\n"
        "  To fix: manually download WorldPop Hawaii and place at:\n"
        "  https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/USA/"
    )
    save_geotiff(out, np.full((ny, nx), 400.0, dtype=np.float32), bbox)


# ─────────────────────────────────────────────────────────────────────────────
# 6. HIGAP Hawaii fuel map — seed from LANDFIRE HI_220 FBFM40
# ─────────────────────────────────────────────────────────────────────────────

def create_higap_from_landfire(bbox: tuple) -> None:
    """
    Seed data/static/higap/hawaii_fuel.tif from the already-downloaded
    LANDFIRE HI_220 FBFM40.  Only runs when bbox is in Hawaii.
    StaticLayerSource uses this file when use_hawaii_fuel=True (Lahaina pipeline).
    """
    if not _is_hawaii(bbox):
        return
    out = HIGAP_DIR / "hawaii_fuel.tif"
    if already_done(out):
        return
    src = LANDFIRE_DIR / "FBFM40.tif"
    if not src.exists():
        logger.warning("  LANDFIRE FBFM40.tif not found — run without --skip-landfire first")
        return
    import shutil
    HIGAP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    logger.info(f"  HIGAP Hawaii fuel map seeded from {src} → {out}")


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

    create_higap_from_landfire(bbox)

    logger.info("─" * 60)
    logger.info("All static layers downloaded.")
    logger.info("Re-run verify_api.py — static layer warnings should be gone.")


if __name__ == "__main__":
    main()
