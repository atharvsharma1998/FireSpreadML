"""
scripts/prefetch_dataset.py
Pre-download all HRRR weather and static layer data for training/validation
samples so training never blocks on a network fetch.

Run once before training:
    python scripts/prefetch_dataset.py --firms-key YOUR_KEY

After completion, every training epoch reads purely from local cache.
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import BBox, GridConfig, RunMode

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Suppress noisy sub-libraries
for _noisy in ("herbie", "urllib3", "requests", "cfgrib", "eccodes"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _grid(bbox: BBox) -> tuple[np.ndarray, np.ndarray]:
    res = GridConfig().resolution_deg
    lats = np.arange(bbox[1], bbox[3], res)
    lons = np.arange(bbox[0], bbox[2], res)
    return lats, lons


def _fetch_hrrr(ts: datetime, bbox: BBox, cache_dir: str) -> str:
    """Fetch all HRRR channels for one (timestamp, bbox). Returns 'ok' or error."""
    try:
        from data.hrrr import HRRRDataSource
        src = HRRRDataSource(mode=RunMode.TRAIN, cache_dir=cache_dir)
        lats, lons = _grid(bbox)
        src.fetch(bbox, ts, lats, lons)
        return "ok"
    except Exception as e:
        return f"error: {e}"


def _fetch_static(bbox: BBox, static_dir: str, use_hawaii: bool = False) -> str:
    """Generate and cache static layers for one bbox. Returns 'ok' or error."""
    try:
        from data.static import StaticLayerSource
        src = StaticLayerSource(
            mode=RunMode.TRAIN,
            data_dir=static_dir,
            use_hawaii_fuel=use_hawaii,
        )
        lats, lons = _grid(bbox)
        src.fetch(bbox, datetime(2020, 1, 1), lats, lons)
        return "ok"
    except Exception as e:
        return f"error: {e}"


def _fetch_firms(ts: datetime, bbox: BBox, firms_key: str) -> str:
    """Prefetch FIRMS fire detection for one (timestamp, bbox). Returns 'ok' or error."""
    try:
        from data.firms import FIRMSDataSource
        src = FIRMSDataSource(mode=RunMode.TRAIN, map_key=firms_key)
        lats, lons = _grid(bbox)
        src.fetch(bbox, ts, lats, lons)
        return "ok"
    except Exception as e:
        return f"error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def load_samples(csvs: list[str]) -> pd.DataFrame:
    dfs = []
    for path in csvs:
        df = pd.read_csv(path)
        df["_src"] = Path(path).name
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df["start_utc"] = pd.to_datetime(df["start_utc"].str.replace("Z", "+00:00"), utc=True).dt.tz_localize(None)
    df["end_utc"]   = pd.to_datetime(df["end_utc"].str.replace("Z", "+00:00"),   utc=True).dt.tz_localize(None)
    return df


def print_inventory(df: pd.DataFrame) -> None:
    logger.info("=" * 55)
    logger.info("DATASET INVENTORY")
    logger.info("=" * 55)
    logger.info(f"  Total samples  : {len(df):,}")
    logger.info(f"  Unique fires   : {df['fire_id'].nunique():,}")
    logger.info(f"  Unique bboxes  : {df[['bbox_w','bbox_s','bbox_e','bbox_n']].drop_duplicates().shape[0]:,}")

    df["hh_t0"]  = df["start_utc"].dt.floor("h")
    df["hh_lbl"] = df["end_utc"].dt.floor("h")
    unique_hrs = pd.concat([df["hh_t0"], df["hh_lbl"]]).nunique()
    logger.info(f"  Unique HRRR hours : {unique_hrs:,}")

    logger.info(f"  Year breakdown :")
    for yr, cnt in sorted(df.groupby(df["start_utc"].dt.year).size().items()):
        logger.info(f"    {yr}: {cnt:,} samples")

    df["gap_min"] = (df["end_utc"] - df["start_utc"]).dt.total_seconds() / 60
    logger.info(f"  Gap (min): min={df['gap_min'].min():.0f}  "
                f"median={df['gap_min'].median():.0f}  max={df['gap_min'].max():.0f}")

    df["px_w"] = ((df["bbox_e"] - df["bbox_w"]) / 0.005).astype(int)
    df["px_h"] = ((df["bbox_n"] - df["bbox_s"]) / 0.005).astype(int)
    logger.info(f"  Grid size (px): median={df['px_w'].median():.0f}×{df['px_h'].median():.0f}  "
                f"max={df['px_w'].max():.0f}×{df['px_h'].max():.0f}")
    logger.info("=" * 55)


def run_parallel(tasks: list, fn, workers: int, desc: str) -> dict[str, int]:
    ok = err = skip = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, *t): t for t in tasks}
        total = len(futures)
        done = 0
        for future in as_completed(futures):
            result = future.result()
            done += 1
            if result == "ok":
                ok += 1
            elif result == "skip":
                skip += 1
            else:
                err += 1
            if done % max(1, total // 20) == 0 or done == total:
                logger.info(f"  {desc}: {done}/{total}  ok={ok}  skip={skip}  err={err}")
    return {"ok": ok, "skip": skip, "err": err}


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-download all training data")
    p.add_argument("--firms-key",       required=True)
    p.add_argument("--train-csv",       default="data/events/goes_pairs_train_split.csv")
    p.add_argument("--val-csv",         default="data/events/goes_pairs_val_split.csv")
    p.add_argument("--hrrr-cache-dir",  default="cache/hrrr")
    p.add_argument("--static-data-dir", default="data/static")
    p.add_argument("--workers",         type=int, default=6,
                   help="Parallel download workers (default 6, increase if bandwidth allows)")
    p.add_argument("--skip-hrrr",       action="store_true")
    p.add_argument("--skip-static",     action="store_true")
    p.add_argument("--skip-firms",      action="store_true")
    args = p.parse_args()

    df = load_samples([args.train_csv, args.val_csv])
    print_inventory(df)

    # ── HRRR ─────────────────────────────────────────────────────────────────
    if not args.skip_hrrr:
        # One representative bbox per unique hour (HRRR is global, bbox only
        # affects the crop region — the GRIB download is shared)
        df["hh_t0"]  = df["start_utc"].dt.floor("h")
        df["hh_lbl"] = df["end_utc"].dt.floor("h")

        hrrr_tasks = set()
        for _, row in df.iterrows():
            bbox = (float(row["bbox_w"]), float(row["bbox_s"]),
                    float(row["bbox_e"]), float(row["bbox_n"]))
            hrrr_tasks.add((row["hh_t0"].to_pydatetime(), bbox))
            hrrr_tasks.add((row["hh_lbl"].to_pydatetime(), bbox))

        hrrr_list = [(ts, bbox, args.hrrr_cache_dir) for ts, bbox in sorted(hrrr_tasks)]
        logger.info(f"\nHRRR: {len(hrrr_list):,} (timestamp, bbox) pairs to fetch")
        stats = run_parallel(hrrr_list, _fetch_hrrr, args.workers, "HRRR")
        logger.info(f"HRRR done — ok={stats['ok']}  err={stats['err']}")

    # ── Static layers ─────────────────────────────────────────────────────────
    if not args.skip_static:
        unique_bboxes = df[["bbox_w", "bbox_s", "bbox_e", "bbox_n"]].drop_duplicates()
        static_tasks = [
            ((float(r.bbox_w), float(r.bbox_s), float(r.bbox_e), float(r.bbox_n)),
             args.static_data_dir, False)
            for r in unique_bboxes.itertuples()
        ]
        logger.info(f"\nStatic layers: {len(static_tasks):,} unique bboxes to generate")
        stats = run_parallel(static_tasks, _fetch_static, args.workers, "Static")
        logger.info(f"Static done — ok={stats['ok']}  err={stats['err']}")

    # ── FIRMS ─────────────────────────────────────────────────────────────────
    if not args.skip_firms:
        firms_tasks = [
            (row["start_utc"].to_pydatetime(),
             (float(row["bbox_w"]), float(row["bbox_s"]),
              float(row["bbox_e"]), float(row["bbox_n"])),
             args.firms_key)
            for _, row in df.iterrows()
        ]
        logger.info(f"\nFIRMS: {len(firms_tasks):,} samples to fetch")
        stats = run_parallel(firms_tasks, _fetch_firms, args.workers, "FIRMS")
        logger.info(f"FIRMS done — ok={stats['ok']}  err={stats['err']}")

    logger.info("\nPrefetch complete. Re-run to fill any errors.")


if __name__ == "__main__":
    main()
