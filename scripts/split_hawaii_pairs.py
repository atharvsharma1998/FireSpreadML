"""
scripts/split_hawaii_pairs.py
Split a Hawaii GOES pairs CSV into train vs Lahaina-town holdout validation.

Usage:
    python scripts/split_hawaii_pairs.py \\
        --pairs data/events/hawaii_goes_pairs.csv \\
        --holdout-fire-id lahaina_town_2023
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--holdout-fire-id", default="lahaina_town_2023",
                   help="fire_id prefix to reserve for validation")
    p.add_argument("--out-train", default="data/events/hawaii_goes_pairs_train.csv")
    p.add_argument("--out-val", default="data/events/lahaina_goes_pairs_val.csv")
    args = p.parse_args()

    df = pd.read_csv(args.pairs)
    if "fire_id" not in df.columns:
        raise SystemExit("pairs CSV must have fire_id column")

    holdout = df["fire_id"].astype(str).str.startswith(args.holdout_fire_id)
    train = df[~holdout]
    val = df[holdout]

    Path(args.out_train).parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.out_train, index=False)
    val.to_csv(args.out_val, index=False)
    print(f"Train: {len(train)} pairs → {args.out_train}")
    print(f"Val (holdout): {len(val)} pairs → {args.out_val}")


if __name__ == "__main__":
    main()
