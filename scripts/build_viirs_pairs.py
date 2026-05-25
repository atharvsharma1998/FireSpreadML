"""
scripts/build_viirs_pairs.py
Build a training events CSV directly from FIRMS VIIRS overpass pairs.

Instead of using MTBS ignition timestamps (which don't align with satellite passes),
this script:
  1. Takes a list of fire bboxes + approximate burn windows (from MTBS or NIFC)
  2. Downloads all VIIRS detections over the burn window
  3. Groups detections by overpass time (VIIRS passes ~every 12h per location)
  4. Creates consecutive overpass pairs: (T_morning, T_evening) or (T_day1, T_day2)
  5. Each pair is one training sample: t0=first pass, t_label=next pass (~12h later)

This gives:
  - Real timestamps aligned with actual satellite detections
  - Guaranteed non-zero fire masks for BOTH input AND label
  - Multiple training samples per fire event (one per consecutive overpass pair)
  - Realistic ~12h prediction horizon matching real operational use

Usage
-----
    cd /media/atharv/T7\ Shield1/fire_spread_ml
    source /home/atharv/fire/venv/bin/activate

    # Build from existing events CSV (uses bbox + ignition as burn window start)
    python scripts/build_viirs_pairs.py \\
        --events-csv     data/events/train_events.csv \\
        --firms-key      YOUR_KEY \\
        --out            data/events/viirs_pairs_train.csv \\
        --lookback-days  7 \\
        --min-year       2018 \\
        --min-gap-hours  6 \\
        --max-gap-hours  20

Output CSV columns (compatible with FireDataset):
    fire_id, bbox_w, bbox_s, bbox_e, bbox_n, start_utc, end_utc
    where start_utc = t0 overpass, end_utc = t_label overpass
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


_ARCHIVE_URL = (
    "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
    "/{key}/VIIRS_SNPP_SP/{bbox}/{days}/{date}"
)
# Use both VIIRS satellites for denser temporal coverage
_ARCHIVE_URL_J1 = (
    "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
    "/{key}/VIIRS_NOAA20_SP/{bbox}/{days}/{date}"
)

CACHE_DIR = Path("cache/firms_viirs_pairs")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--events-csv",     required=True)
    p.add_argument("--firms-key",      required=True)
    p.add_argument("--out",            required=True)
    p.add_argument("--lookback-days",  type=int,   default=7,
                   help="Days of FIRMS data to fetch per event (max 7)")
    p.add_argument("--min-year",       type=int,   default=2018)
    p.add_argument("--min-gap-hours",  type=float, default=6,
                   help="Minimum hours between paired overpasses (default 6)")
    p.add_argument("--max-gap-hours",  type=float, default=20,
                   help="Maximum hours between paired overpasses (default 20)")
    p.add_argument("--min-fire-pixels",type=int,   default=5,
                   help="Minimum fire pixels in BOTH t0 and t_label to keep a pair")
    p.add_argument("--workers",        type=int,   default=4)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
def fetch_firms_archive(
    bbox_str: str,
    date_str: str,
    days: int,
    firms_key: str,
    satellite: str = "VIIRS_SNPP_SP",
) -> pd.DataFrame:
    """Fetch FIRMS archive CSV with local cache."""
    cache_key = f"{satellite}_{date_str}_d{days}_{bbox_str.replace(',','_').replace('.','d')}.csv"
    cache_file = CACHE_DIR / cache_key

    if cache_file.exists():
        try:
            return pd.read_csv(cache_file)
        except Exception:
            pass

    url_tmpl = (
        "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
        f"/{{key}}/{satellite}/{{bbox}}/{{days}}/{{date}}"
    )
    url = url_tmpl.format(key=firms_key, bbox=bbox_str, days=days, date=date_str)

    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        text = resp.text.strip()
        if not text or text.startswith("<!") or "error" in text[:80].lower():
            return pd.DataFrame()
        df = pd.read_csv(StringIO(text))
        if not df.empty:
            df.to_csv(cache_file, index=False)
        return df
    except Exception as exc:
        logger.warning(f"FIRMS fetch failed ({satellite} {date_str} {bbox_str[:20]}): {exc}")
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
def parse_detections(df: pd.DataFrame) -> pd.DataFrame:
    """Add datetime column and filter to nominal/high confidence."""
    if df.empty or "latitude" not in df.columns:
        return pd.DataFrame()

    if "acq_date" in df.columns and "acq_time" in df.columns:
        df = df.copy()
        df["acq_time_str"] = df["acq_time"].astype(str).str.zfill(4)
        df["acq_datetime"] = pd.to_datetime(
            df["acq_date"].astype(str) + " "
            + df["acq_time_str"].str[:2] + ":" + df["acq_time_str"].str[2:],
            errors="coerce",
        )
    else:
        return pd.DataFrame()

    if "confidence" in df.columns:
        conf_map = {"low": 0, "nominal": 1, "high": 2, "l": 0, "n": 1, "h": 2}
        df = df[df["confidence"].astype(str).str.lower().map(
            lambda c: conf_map.get(c, 1) >= 1
        )]

    return df[df["acq_datetime"].notna()].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
def group_into_overpasses(
    df: pd.DataFrame,
    gap_minutes: float = 30,
) -> list[pd.Timestamp]:
    """
    Group individual VIIRS detections into distinct overpasses.

    VIIRS scans a ~3000 km swath in one pass. For a given bbox, all
    detections within ~30 minutes belong to the same overpass.
    Returns the median timestamp per overpass.
    """
    if df.empty:
        return []

    times = df["acq_datetime"].sort_values().values
    overpasses = []
    group = [times[0]]

    for t in times[1:]:
        gap = (pd.Timestamp(t) - pd.Timestamp(group[-1])).total_seconds() / 60
        if gap < gap_minutes:
            group.append(t)
        else:
            overpasses.append(pd.Timestamp(np.median([pd.Timestamp(x).value for x in group])))
            group = [t]
    overpasses.append(pd.Timestamp(np.median([pd.Timestamp(x).value for x in group])))

    return overpasses


# ─────────────────────────────────────────────────────────────────────────────
def count_fire_pixels_at_pass(
    df: pd.DataFrame,
    pass_time: pd.Timestamp,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    window_minutes: float = 30,
    cell_deg: float = 0.005,
) -> int:
    """Count grid cells with fire detections within window_minutes of pass_time."""
    cutoff_lo = pass_time - pd.Timedelta(minutes=window_minutes)
    cutoff_hi = pass_time + pd.Timedelta(minutes=window_minutes)
    sub = df[(df["acq_datetime"] >= cutoff_lo) & (df["acq_datetime"] <= cutoff_hi)]
    if sub.empty:
        return 0

    H, W = len(target_lats), len(target_lons)
    mask = np.zeros((H, W), bool)
    radius = max(1, int(round(0.00375 / cell_deg)))

    for _, row in sub.iterrows():
        try:
            lat, lon = float(row["latitude"]), float(row["longitude"])
        except (ValueError, KeyError):
            continue
        ri = int(np.argmin(np.abs(target_lats - lat)))
        ci = int(np.argmin(np.abs(target_lons - lon)))
        r0, r1 = max(0, ri - radius), min(H, ri + radius + 1)
        c0, c1 = max(0, ci - radius), min(W, ci + radius + 1)
        mask[r0:r1, c0:c1] = True

    return int(mask.sum())


# ─────────────────────────────────────────────────────────────────────────────
def process_event(
    event: dict,
    firms_key: str,
    lookback_days: int,
    min_gap_h: float,
    max_gap_h: float,
    min_fire_px: int,
) -> list[dict]:
    """
    For one fire event, fetch FIRMS data and extract overpass pairs.
    Returns list of training pair dicts.
    """
    bbox  = event["bbox"]
    t_ign = event["t_input"]
    fire_id = event["fire_id"]

    min_lon, min_lat, max_lon, max_lat = bbox
    bbox_str = f"{min_lon:.4f},{min_lat:.4f},{max_lon:.4f},{max_lat:.4f}"
    date_str = t_ign.strftime("%Y-%m-%d")
    days = min(lookback_days, 7)

    # Build target grid for pixel counting
    res = 0.005
    lats = np.arange(min_lat, max_lat, res)
    lons = np.arange(min_lon, max_lon, res)

    # Fetch from both VIIRS satellites for denser temporal coverage
    dfs = []
    for sat in ["VIIRS_SNPP_SP", "VIIRS_NOAA20_SP"]:
        df = fetch_firms_archive(bbox_str, date_str, days, firms_key, sat)
        df = parse_detections(df)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        return []

    all_detections = pd.concat(dfs, ignore_index=True).drop_duplicates(
        subset=["latitude", "longitude", "acq_date", "acq_time"]
    )

    overpasses = group_into_overpasses(all_detections)
    if len(overpasses) < 2:
        return []

    pairs = []
    for i in range(len(overpasses) - 1):
        t0    = overpasses[i]
        t_lbl = overpasses[i + 1]
        gap_h = (t_lbl - t0).total_seconds() / 3600

        if not (min_gap_h <= gap_h <= max_gap_h):
            continue

        px_t0  = count_fire_pixels_at_pass(all_detections, t0,    lats, lons)
        px_lbl = count_fire_pixels_at_pass(all_detections, t_lbl, lats, lons)

        if px_t0 < min_fire_px or px_lbl < min_fire_px:
            continue

        pairs.append({
            "fire_id":   f"{fire_id}_p{i}",
            "bbox_w":    min_lon,
            "bbox_s":    min_lat,
            "bbox_e":    max_lon,
            "bbox_n":    max_lat,
            "start_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_utc":   t_lbl.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gap_hours": round(gap_h, 1),
            "fire_px_t0":    px_t0,
            "fire_px_label": px_lbl,
        })

    return pairs


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # Load events (re-use existing events CSV for bboxes — ignore ignition times)
    raw = pd.read_csv(args.events_csv)
    raw = raw.rename(columns={
        "start_utc": "ignition_time", "bbox_w": "min_lon",
        "bbox_s": "min_lat", "bbox_e": "max_lon", "bbox_n": "max_lat",
    })

    events = []
    for _, row in raw.iterrows():
        try:
            t = datetime.fromisoformat(
                str(row["ignition_time"]).replace("Z", "+00:00")
            ).replace(tzinfo=None)
        except Exception:
            continue
        if t.year < args.min_year:
            continue
        events.append({
            "fire_id": str(row.get("fire_id", "?")),
            "bbox": (
                float(row["min_lon"]), float(row["min_lat"]),
                float(row["max_lon"]), float(row["max_lat"]),
            ),
            "t_input": t,
        })

    logger.info(f"Processing {len(events)} events (year ≥ {args.min_year}) ...")

    all_pairs = []
    n_done = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                process_event, ev, args.firms_key,
                args.lookback_days, args.min_gap_hours,
                args.max_gap_hours, args.min_fire_pixels,
            ): ev
            for ev in events
        }
        for fut in as_completed(futures):
            pairs = fut.result()
            all_pairs.extend(pairs)
            n_done += 1
            if n_done % 100 == 0 or n_done == len(events):
                logger.info(
                    f"  {n_done}/{len(events)} events | "
                    f"{len(all_pairs)} valid pairs so far"
                )

    if not all_pairs:
        logger.error("No valid overpass pairs found. Try increasing --lookback-days.")
        return

    df_out = pd.DataFrame(all_pairs)
    df_out.to_csv(args.out, index=False)

    print(f"\n{'='*55}")
    print(f"VIIRS OVERPASS PAIRS SUMMARY")
    print(f"{'='*55}")
    print(f"  Events processed       : {len(events)}")
    print(f"  Valid training pairs   : {len(df_out)}")
    print(f"  Avg pairs per event    : {len(df_out)/len(events):.1f}")
    print(f"  Median fire px at t0   : {df_out['fire_px_t0'].median():.0f}")
    print(f"  Median fire px at label: {df_out['fire_px_label'].median():.0f}")
    print(f"  Gap hours (median)     : {df_out['gap_hours'].median():.1f} h")
    print(f"  Output saved to        : {args.out}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
