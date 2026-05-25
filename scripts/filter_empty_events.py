"""
scripts/filter_empty_events.py
Remove events with no fire data from a training CSV using the prefetch report.

Usage
-----
    python scripts/filter_empty_events.py \\
        --events-csv     data/events/train_events.csv \\
        --prefetch-report data/events/train_events_prefetch_report.csv \\
        --out            data/events/train_events_filtered.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--events-csv",     required=True)
    p.add_argument("--prefetch-report", required=True,
                   help="CSV output from prefetch_training_data.py")
    p.add_argument("--out",            required=True)
    p.add_argument("--require",        choices=["any", "t0", "label"], default="any",
                   help="Keep events that have fire at: 'any' timestamp (default), 't0' only, or 'label' only")
    args = p.parse_args()

    events = pd.read_csv(args.events_csv)
    report = pd.read_csv(args.prefetch_report)

    # Normalize fire_id types
    events["fire_id"] = events["fire_id"].astype(str)
    report["fire_id"] = report["fire_id"].astype(str)

    if args.require == "any":
        keep_ids = set(report.loc[
            (report["fire_px_t0"] > 0) | (report["fire_px_tlabel"] > 0),
            "fire_id"
        ])
    elif args.require == "t0":
        keep_ids = set(report.loc[report["fire_px_t0"] > 0, "fire_id"])
    else:  # label
        keep_ids = set(report.loc[report["fire_px_tlabel"] > 0, "fire_id"])

    original = len(events)
    filtered = events[events["fire_id"].isin(keep_ids)]
    removed  = original - len(filtered)

    filtered.to_csv(args.out, index=False)
    print(f"Original: {original} events")
    print(f"Removed:  {removed} empty events ({100*removed/original:.1f}%)")
    print(f"Kept:     {len(filtered)} events with fire data")
    print(f"Saved to: {args.out}")


if __name__ == "__main__":
    main()
