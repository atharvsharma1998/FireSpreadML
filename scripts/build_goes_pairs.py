"""
scripts/build_goes_pairs.py
Build a training events CSV from GOES-18/19 ABI FDC consecutive scan pairs.

Uses goes2go for efficient GOES file discovery (single catalog query per event
instead of 72 per-hour S3 listings). Only processes events that already have
FIRMS fire detections (from the prefetch report) to avoid wasting time on
events with no fire data.

Strategy per fire event:
  1. Find FIRMS detection timestamps (from cache) — these tell us WHEN fire
     was burning. GOES files are fetched around those timestamps.
  2. Use goes2go.timerange() to list all FDCC files in the fire window.
  3. Download only files near detection times (not all files).
  4. For each downloaded file, count fire pixels in the event bbox.
  5. Pair consecutive GOES scans that both have fire pixels.

Usage
-----
    python scripts/build_goes_pairs.py \\
        --events-csv     data/events/train_events.csv \\
        --prefetch-report data/events/train_events_prefetch_report.csv \\
        --out            data/events/goes_pairs_train.csv \\
        --min-year       2018 \\
        --lookback-days  3 \\
        --workers        4
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Silence noisy libraries
for _n in ("botocore", "boto3", "urllib3", "s3fs", "fsspec",
           "goes2go", "herbie", "aiobotocore"):
    logging.getLogger(_n).setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

CACHE_DIR = Path("cache/goes")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--events-csv",      required=True)
    p.add_argument("--prefetch-report", default=None,
                   help="CSV from prefetch_training_data.py — limits to events with known fire")
    p.add_argument("--out",             required=True)
    p.add_argument("--min-year",        type=int,   default=2018)
    p.add_argument("--lookback-days",   type=int,   default=3,
                   help="Days around ignition time to search for GOES fire scans")
    p.add_argument("--min-gap-min",     type=float, default=20,
                   help="Min minutes between paired scans (default 20)")
    p.add_argument("--max-gap-min",     type=float, default=90,
                   help="Max minutes between paired scans (default 90)")
    p.add_argument("--min-fire-pixels", type=int,   default=2,
                   help="Min GOES fire pixels in bbox for both t0 and t_label")
    p.add_argument("--workers",         type=int,   default=4)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
def load_events(events_csv: str, prefetch_report: str | None, min_year: int) -> list[dict]:
    """Load and filter events. If prefetch_report given, keep only fire events."""
    raw = pd.read_csv(events_csv)
    raw = raw.rename(columns={
        "start_utc": "ignition_time", "bbox_w": "min_lon",
        "bbox_s": "min_lat", "bbox_e": "max_lon", "bbox_n": "max_lat",
    })

    # Filter to fire events if prefetch report is available
    if prefetch_report and Path(prefetch_report).exists():
        report = pd.read_csv(prefetch_report)
        fire_ids = set(
            report.loc[report["fire_px_t0"] > 0, "fire_id"].astype(str)
        )
        raw["fire_id_str"] = raw["fire_id"].astype(str)
        raw = raw[raw["fire_id_str"].isin(fire_ids)]
        logger.info(f"Prefetch filter: {len(raw)} events with known FIRMS fire detections")

    events = []
    for _, row in raw.iterrows():
        try:
            t = datetime.fromisoformat(
                str(row["ignition_time"]).replace("Z", "+00:00")
            ).replace(tzinfo=None)
        except Exception:
            continue
        if t.year < min_year:
            continue
        events.append({
            "fire_id": str(row.get("fire_id", "?")),
            "bbox": (
                float(row["min_lon"]), float(row["min_lat"]),
                float(row["max_lon"]), float(row["max_lat"]),
            ),
            "t_input": t,
        })
    return events


# ─────────────────────────────────────────────────────────────────────────────
def _goes_satellite(center_lon: float, t: datetime) -> int:
    """
    Return the correct GOES satellite number for a location and time.

    GOES-East timeline:
      GOES-16: Dec 2017 → Apr 2025
      GOES-19: Apr 2025 →

    GOES-West timeline:
      GOES-17: Feb 2019 → Jan 2023   (ABI cooling anomaly but FDC still works)
      GOES-18: Jan 2023 →
      (GOES-15 pre-2019 is a different format — skip)
    """
    is_west = center_lon < -100

    if is_west:
        if t >= datetime(2023, 1, 10):
            return 18
        if t >= datetime(2019, 2, 12):
            return 17
        # 2018 western events: GOES-17 not yet launched; use GOES-16 (East)
        return 16
    else:
        # GOES-East
        if t >= datetime(2025, 4, 4):
            return 19
        return 16


def _parse_scan_time(fname: str) -> datetime | None:
    """Parse scan start time from GOES ABI filename."""
    try:
        s_idx = fname.index("_s") + 2
        ts = fname[s_idx: s_idx + 13]
        year = int(ts[0:4])
        doy  = int(ts[4:7])
        hh   = int(ts[7:9])
        mm   = int(ts[9:11])
        ss   = int(ts[11:13])
        return (datetime(year, 1, 1) + timedelta(days=doy - 1)
                ).replace(hour=hh, minute=mm, second=ss)
    except (ValueError, IndexError):
        return None


def list_goes_files_timerange(
    t_start: datetime,
    t_end: datetime,
    center_lon: float,
    subsample_minutes: int = 30,
) -> list[tuple[datetime, Path]]:
    """
    List and download GOES FDCC files for a time window.

    Uses goes2go to enumerate S3 paths, then downloads only files not already
    in the local cache via s3fs.  Subsamples the filelist to one file per
    `subsample_minutes` to avoid downloading all 5-min scans (default: 30 min).

    Returns list of (scan_time, local_path) tuples.
    """
    satellite = _goes_satellite(center_lon, t_start)

    try:
        import s3fs
        from goes2go import GOES

        G = GOES(satellite=satellite, product="ABI-L2-FDCC", domain="C")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = G.timerange(
                start=pd.Timestamp(t_start),
                end=pd.Timestamp(t_end),
                return_as="filelist",
                download=False,     # list only; we download subsampled files via s3fs
                verbose=False,
            )

        if df is None or len(df) == 0:
            return []

        # Subsample using the DataFrame's parsed 'start' column (faster than
        # parsing filenames).  Keep one file per subsample_minutes window.
        df = df.sort_values("start").reset_index(drop=True)
        sampled_rows = []
        last_t: pd.Timestamp | None = None
        for _, row in df.iterrows():
            t = pd.Timestamp(row["start"])
            if last_t is None or (t - last_t).total_seconds() >= subsample_minutes * 60:
                sampled_rows.append(row)
                last_t = t

        if not sampled_rows:
            return []

        # Download missing files.  Check goes2go's own cache first
        # (~/.herbie/data or ~/data/{s3_path}) before falling back to s3fs.
        _goes2go_data = Path.home() / "data"
        fs = s3fs.S3FileSystem(anon=True)
        results: list[tuple[datetime, Path]] = []

        for row in sampled_rows:
            s3p   = row["file"]          # e.g. "noaa-goes18/ABI-L2-FDCC/.../file.nc"
            fname = Path(s3p).name
            local = CACHE_DIR / fname

            if not local.exists():
                # Check goes2go's default download location first
                goes2go_local = _goes2go_data / s3p
                if goes2go_local.exists() and goes2go_local.stat().st_size > 50_000:
                    local = goes2go_local
                else:
                    try:
                        fs.get(s3p, str(local))
                    except Exception as exc:
                        logger.debug(f"S3 download failed {fname}: {exc}")
                        continue

            if not local.exists() or local.stat().st_size < 50_000:
                local.unlink(missing_ok=True)
                continue

            t = _parse_scan_time(fname)
            if t is not None:
                results.append((t, local))

        return results

    except Exception as exc:
        logger.debug(f"goes2go timerange failed: {exc}")
        return []


def count_fire_pixels(nc_path: Path, bbox: tuple) -> int:
    """
    Count GOES FDC fire pixels within bbox using h5py.

    Uses a fast two-step approach:
      1. Map the bbox corners from WGS-84 → geostationary to find the pixel
         sub-window (avoids transforming the full ~3000×5000 CONUS grid).
      2. Transform only that small sub-window to confirm lat/lon membership.

    Returns 0 on any error.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    try:
        import h5py
        from pyproj import CRS, Transformer

        with h5py.File(str(nc_path), "r") as f:
            attrs  = f["goes_imager_projection"].attrs
            lon0   = float(attrs["longitude_of_projection_origin"])
            h_sat  = float(attrs["perspective_point_height"])

            # x/y are packed int16: apply scale_factor + add_offset to get radians
            x_raw = f["x"][:]
            y_raw = f["y"][:]
            x_sf  = float(f["x"].attrs.get("scale_factor", [1.0])[0])
            x_off = float(f["x"].attrs.get("add_offset",   [0.0])[0])
            y_sf  = float(f["y"].attrs.get("scale_factor", [1.0])[0])
            y_off = float(f["y"].attrs.get("add_offset",   [0.0])[0])
            x_rad = x_raw.astype(np.float32) * x_sf + x_off
            y_rad = y_raw.astype(np.float32) * y_sf + y_off

            mask_full = f["Mask"][:].squeeze().astype(np.int16)

        crs_g = CRS.from_cf({
            "grid_mapping_name":               "geostationary",
            "longitude_of_projection_origin":  lon0,
            "perspective_point_height":        h_sat,
            "sweep_angle_axis":                "x",
            "semi_major_axis":                 6378137.0,
            "semi_minor_axis":                 6356752.31414,
        })
        crs_wgs = CRS.from_epsg(4326)

        # Step 1 — forward transform: bbox corners WGS84 → geostationary metres
        tf_fwd = Transformer.from_crs(crs_wgs, crs_g, always_xy=True)
        geo_x, geo_y = tf_fwd.transform(
            [min_lon, min_lon, max_lon, max_lon],
            [min_lat, max_lat, min_lat, max_lat],
        )
        # Convert to scan-angle radians with a small buffer
        buf = 0.002
        xr_lo, xr_hi = np.array(geo_x).min() / h_sat - buf, np.array(geo_x).max() / h_sat + buf
        yr_lo, yr_hi = np.array(geo_y).min() / h_sat - buf, np.array(geo_y).max() / h_sat + buf

        ix = np.where((x_rad >= xr_lo) & (x_rad <= xr_hi))[0]
        iy = np.where((y_rad >= yr_lo) & (y_rad <= yr_hi))[0]
        if len(ix) == 0 or len(iy) == 0:
            return 0

        # Step 2 — check fire pixels in subgrid only
        sub_mask = mask_full[iy[0]:iy[-1]+1, ix[0]:ix[-1]+1]
        # 10-15: active fire; 30-35: temporally filtered (same categories)
        is_fire  = np.isin(sub_mask, [10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 34, 35])
        if not is_fire.any():
            return 0

        # Exact lat/lon check on the (small) subgrid
        tf_inv = Transformer.from_crs(crs_g, crs_wgs, always_xy=True)
        xx, yy  = np.meshgrid(x_rad[ix[0]:ix[-1]+1] * h_sat,
                               y_rad[iy[0]:iy[-1]+1] * h_sat)
        lon_g, lat_g = tf_inv.transform(xx, yy)

        in_box = (
            (lon_g >= min_lon) & (lon_g <= max_lon) &
            (lat_g >= min_lat) & (lat_g <= max_lat)
        )
        return int((in_box & is_fire).sum())

    except Exception:
        return 0


# ─────────────────────────────────────────────────────────────────────────────
def process_event(
    event: dict,
    lookback_days: int,
    min_gap_min: float,
    max_gap_min: float,
    min_fire_px: int,
) -> list[dict]:
    """Find GOES scan pairs with fire for one fire event."""
    bbox    = event["bbox"]
    t_ign   = event["t_input"]
    fire_id = event["fire_id"]
    min_lon, min_lat, max_lon, max_lat = bbox
    center_lon = (min_lon + max_lon) / 2

    t_start = t_ign - timedelta(days=1)        # start 1 day before ignition
    t_end   = t_ign + timedelta(days=lookback_days)

    # Get GOES files for the whole window (goes2go downloads them too)
    file_list = list_goes_files_timerange(t_start, t_end, center_lon)
    if not file_list:
        return []

    # Count fire pixels per scan
    fire_scans: list[tuple[datetime, int]] = []
    for scan_time, nc_path in file_list:
        n_px = count_fire_pixels(nc_path, bbox)
        if n_px >= min_fire_px:
            fire_scans.append((scan_time, n_px))

    if len(fire_scans) < 2:
        return []

    fire_scans.sort(key=lambda x: x[0])

    pairs = []
    for i in range(len(fire_scans) - 1):
        t0,   px0  = fire_scans[i]
        t_lb, px_l = fire_scans[i + 1]
        gap_min = (t_lb - t0).total_seconds() / 60
        if not (min_gap_min <= gap_min <= max_gap_min):
            continue
        pairs.append({
            "fire_id":       f"{fire_id}_g{i}",
            "bbox_w":        min_lon,
            "bbox_s":        min_lat,
            "bbox_e":        max_lon,
            "bbox_n":        max_lat,
            "start_utc":     t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_utc":       t_lb.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gap_minutes":   round(gap_min, 1),
            "fire_px_t0":    px0,
            "fire_px_label": px_l,
        })
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    events = load_events(args.events_csv, args.prefetch_report, args.min_year)
    logger.info(f"Processing {len(events)} events (year ≥ {args.min_year}) ...")

    all_pairs: list[dict] = []
    n_done = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                process_event, ev,
                args.lookback_days, args.min_gap_min,
                args.max_gap_min, args.min_fire_pixels,
            ): ev
            for ev in events
        }
        for fut in as_completed(futures):
            pairs = fut.result()
            all_pairs.extend(pairs)
            n_done += 1
            if n_done % 10 == 0 or n_done == len(events):
                logger.info(
                    f"  {n_done}/{len(events)} events | "
                    f"{len(all_pairs)} GOES pairs found"
                )

    if not all_pairs:
        logger.error(
            "No valid GOES pairs found.\n"
            "  - Try --min-fire-pixels 1\n"
            "  - Try --lookback-days 5\n"
            "  - Verify deps: pip install goes2go s3fs h5py pyproj\n"
            "  - Test S3: python -c \"import s3fs; "
            "print(s3fs.S3FileSystem(anon=True).ls('noaa-goes18/ABI-L2-FDCC/2023/220/18/'))\"\n"
            "  - Check cache dir for partial downloads: ls -lh cache/goes/"
        )
        return

    df_out = pd.DataFrame(all_pairs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)

    print(f"\n{'='*60}")
    print(f"GOES SCAN PAIR SUMMARY")
    print(f"{'='*60}")
    print(f"  Events processed         : {len(events)}")
    print(f"  Valid training pairs     : {len(df_out)}")
    n_fire_events = df_out["fire_id"].str.rsplit("_g", n=1).str[0].nunique()
    print(f"  Unique fire events w/data: {n_fire_events}")
    print(f"  Avg pairs per fire event : {len(df_out)/max(n_fire_events,1):.1f}")
    print(f"  Median gap (min)         : {df_out['gap_minutes'].median():.1f}")
    print(f"  Median fire px at t0     : {df_out['fire_px_t0'].median():.0f}")
    print(f"  Median fire px at label  : {df_out['fire_px_label'].median():.0f}")
    print(f"  Output saved to          : {args.out}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
