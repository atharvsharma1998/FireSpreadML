"""
scripts/prefetch_training_data.py
Pre-download and cache all data needed for training before the training loop runs.

This script iterates through every event in an events CSV and fetches:
  - FIRMS archive detections  (cache/firms/)
  - HRRR weather              (herbie's own cache)
  - 3DEP DEM                  (cache/static/)
  - ESA WorldCover            (cache/static/_esa_tiles/)

At the end it prints a quality report:
  - How many events have at least one fire pixel at t0
  - How many events have at least one fire pixel in the label (t_label)
  - Events with no fire data at all (safe to remove from training CSV)

Usage
-----
    cd /media/atharv/T7\ Shield1/fire_spread_ml
    python scripts/prefetch_training_data.py \\
        --events-csv   data/events/train_events.csv \\
        --firms-key    YOUR_KEY \\
        --workers      4 \\
        --horizon-hours 1

    # Dry-run to just print stats without fetching:
    python scripts/prefetch_training_data.py \\
        --events-csv   data/events/train_events.csv \\
        --firms-key    YOUR_KEY \\
        --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

from config import BBox, RunMode, CH, CHANNEL_STATS
from pipeline_factory import build_live_assembler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Silence noisy sub-loggers
for _n in ("data.hrrr", "data.static", "data.firms", "data.assembler",
           "data.ndvi", "herbie", "urllib3", "requests"):
    logging.getLogger(_n).setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--events-csv",    required=True)
    p.add_argument("--firms-key",     required=True)
    p.add_argument("--horizon-hours", type=int,   default=1)
    p.add_argument("--workers",       type=int,   default=4,
                   help="Parallel fetch threads")
    p.add_argument("--static-data-dir", default="data/static")
    p.add_argument("--min-year",      type=int, default=2018,
                   help="Skip events before this year (HRRR archive starts ~2018, default: 2018)")
    p.add_argument("--max-year",      type=int, default=9999)
    p.add_argument("--dry-run",       action="store_true",
                   help="Parse CSV and report without fetching any data")
    p.add_argument("--report-only",   action="store_true",
                   help="Read existing cache only — no new downloads")
    return p.parse_args()


# ---------------------------------------------------------------------------
def load_events(csv_path: str, horizon_hours: int) -> list[dict]:
    """Parse the events CSV into dicts with bbox, t_input, t_label."""
    df = pd.read_csv(csv_path)
    df = df.rename(columns={
        "start_utc":  "ignition_time",
        "end_utc":    "end_time",
        "bbox_w":     "min_lon",
        "bbox_s":     "min_lat",
        "bbox_e":     "max_lon",
        "bbox_n":     "max_lat",
    })

    events = []
    for _, row in df.iterrows():
        try:
            bbox: BBox = (
                float(row["min_lon"]), float(row["min_lat"]),
                float(row["max_lon"]), float(row["max_lat"]),
            )
            t_input = datetime.fromisoformat(
                str(row["ignition_time"]).replace("Z", "+00:00")
            ).replace(tzinfo=None)
        except Exception as exc:
            logger.warning(f"Skipping {row.get('fire_id', '?')}: {exc}")
            continue

        events.append({
            "fire_id": str(row.get("fire_id", "?")),
            "bbox":    bbox,
            "t_input": t_input,
            "t_label": t_input + timedelta(hours=horizon_hours),
        })

    return events


# ---------------------------------------------------------------------------
def fetch_event(
    event: dict,
    firms_key: str,
    static_data_dir: str,
) -> dict:
    """
    Fetch t_input and t_label tensors for one event.
    Returns a result dict with fire pixel counts and any error message.
    """
    result = {
        "fire_id":     event["fire_id"],
        "bbox":        event["bbox"],
        "t_input":     event["t_input"],
        "t_label":     event["t_label"],
        "fire_px_t0":  0,
        "fire_px_tlabel": 0,
        "error":       None,
    }

    try:
        # normalize=False → raw values; fire_mask is already binary 0/1
        asm = build_live_assembler(
            bbox            = event["bbox"],
            firms_map_key   = firms_key,
            static_data_dir = static_data_dir,
            normalize       = False,
        )

        fire_ch = CH["fire_mask_t0"]

        x = asm.get_tensor(event["t_input"]).numpy()
        result["fire_px_t0"] = int((x[fire_ch] > 0.5).sum())

        y = asm.get_tensor(event["t_label"]).numpy()
        result["fire_px_tlabel"] = int((y[fire_ch] > 0.5).sum())

    except Exception as exc:
        result["error"] = str(exc)
        logger.error(
            f"  FAILED {event['fire_id']} "
            f"({event['t_input'].date()} bbox={event['bbox']}): {exc}"
        )

    return result


# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    logger.info(f"Loading events from {args.events_csv} ...")
    events = load_events(args.events_csv, args.horizon_hours)
    logger.info(f"Found {len(events)} events (horizon={args.horizon_hours}h)")

    # Filter by year range (HRRR archive starts ~2018)
    before = len(events)
    events = [
        e for e in events
        if args.min_year <= e["t_input"].year <= args.max_year
    ]
    if len(events) < before:
        logger.info(
            f"Year filter [{args.min_year}–{args.max_year}]: "
            f"kept {len(events)}/{before} events "
            f"(dropped {before - len(events)} with no HRRR data)"
        )

    if args.dry_run:
        logger.info("--dry-run: no data will be fetched. Exiting.")
        return

    results = []
    n_done  = 0
    n_total = len(events)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                fetch_event, ev, args.firms_key, args.static_data_dir
            ): ev
            for ev in events
        }

        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            n_done += 1

            if n_done % 50 == 0 or n_done == n_total:
                n_with_fire = sum(1 for x in results if x["fire_px_t0"] > 0)
                logger.info(
                    f"  Progress {n_done}/{n_total} | "
                    f"events_with_fire_t0={n_with_fire} ({100*n_with_fire/n_done:.1f}%)"
                )
            if r["error"]:
                logger.warning(f"  ERROR {r['fire_id']}: {r['error']}")

    # ── Quality report ────────────────────────────────────────────────────
    total         = len(results)
    with_fire_t0  = sum(1 for r in results if r["fire_px_t0"] > 0)
    with_fire_lbl = sum(1 for r in results if r["fire_px_tlabel"] > 0)
    with_any_fire = sum(1 for r in results if r["fire_px_t0"] > 0 or r["fire_px_tlabel"] > 0)
    errors        = sum(1 for r in results if r["error"])
    empty         = sum(1 for r in results if r["fire_px_t0"] == 0 and r["fire_px_tlabel"] == 0 and not r["error"])

    print("\n" + "="*60)
    print("PREFETCH QUALITY REPORT")
    print("="*60)
    print(f"  Total events             : {total}")
    print(f"  Events with fire at t0   : {with_fire_t0:5d}  ({100*with_fire_t0/total:.1f}%)")
    print(f"  Events with fire at label: {with_fire_lbl:5d}  ({100*with_fire_lbl/total:.1f}%)")
    print(f"  Events with ANY fire     : {with_any_fire:5d}  ({100*with_any_fire/total:.1f}%)")
    print(f"  Empty events (no fire)   : {empty:5d}  ({100*empty/total:.1f}%)")
    print(f"  Errors during fetch      : {errors:5d}")
    print("="*60)

    if empty > 0:
        print(f"\n  TIP: {empty} events have zero fire pixels in both t0 and label.")
        print(f"  These contribute no learning signal. Consider filtering them:")
        print(f"  Run: python scripts/filter_empty_events.py --events-csv {args.events_csv}")

    # Save results CSV for inspection
    out_path = Path(args.events_csv).parent / (
        Path(args.events_csv).stem + "_prefetch_report.csv"
    )
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"\n  Full report saved to: {out_path}")


if __name__ == "__main__":
    main()
