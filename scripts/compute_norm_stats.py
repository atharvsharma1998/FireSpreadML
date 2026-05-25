"""
scripts/compute_norm_stats.py
Sample N fire events from train_events.csv, fetch the feature tensor at
each event's ignition time, and compute per-channel (mean, std) using
Welford's online algorithm.

Saves results to:
  data/norm_stats.npz          — machine-readable (load in training loop)
  data/norm_stats_summary.txt  — human-readable for auditing / config.py update

Usage
-----
  cd "/media/atharv/T7 Shield1/fire_spread_ml"
  source /home/atharv/fire/venv/bin/activate
  python scripts/compute_norm_stats.py \\
      --events-csv data/events/train_events.csv \\
      --firms-key  196cea365180b347e7a75588bb154ae0 \\
      --n-events   200
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "models"))

from config import CHANNEL_NAMES, N_CHANNELS, RunMode
from pipeline_factory import build_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Welford's online mean / variance accumulator
# ---------------------------------------------------------------------------

class WelfordAccumulator:
    """Per-channel online mean and variance using Welford's algorithm."""

    def __init__(self, n_channels: int):
        self.n      = np.zeros(n_channels, dtype=np.float64)
        self.mean   = np.zeros(n_channels, dtype=np.float64)
        self.M2     = np.zeros(n_channels, dtype=np.float64)

    def update(self, tensor: np.ndarray) -> None:
        """
        Update accumulators with a (C, H, W) float32 array.
        Each pixel in every channel is treated as an independent observation.
        """
        C, H, W = tensor.shape
        for c in range(C):
            flat = tensor[c].ravel().astype(np.float64)
            flat = flat[np.isfinite(flat)]   # skip NaNs/infs
            if flat.size == 0:
                continue
            # Batch update (Chan et al. parallel Welford)
            n_b    = flat.size
            mean_b = flat.mean()
            m2_b   = flat.var() * n_b

            n_a    = self.n[c]
            mean_a = self.mean[c]
            m2_a   = self.M2[c]

            combined_n    = n_a + n_b
            delta         = mean_b - mean_a
            combined_mean = (n_a * mean_a + n_b * mean_b) / combined_n
            combined_m2   = m2_a + m2_b + delta ** 2 * n_a * n_b / combined_n

            self.n[c]    = combined_n
            self.mean[c] = combined_mean
            self.M2[c]   = combined_m2

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) arrays, shape (C,)."""
        variance = np.where(self.n > 1, self.M2 / (self.n - 1), 1.0)
        std = np.sqrt(np.maximum(variance, 1e-8))
        return self.mean.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Compute per-channel normalization stats")
    p.add_argument("--events-csv",   required=True,
                   help="Path to train_events.csv")
    p.add_argument("--firms-key",    required=True,
                   help="NASA FIRMS MAP_KEY")
    p.add_argument("--n-events",     type=int, default=200,
                   help="Number of events to sample (default: 200)")
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--out-dir",      default="data",
                   help="Output directory for norm_stats.npz (default: data)")
    p.add_argument("--static-dir",   default="data/static")
    p.add_argument("--delay",        type=float, default=0.5,
                   help="Seconds to sleep between API calls (default: 0.5)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load events CSV ────────────────────────────────────────────────
    df = pd.read_csv(args.events_csv)
    # Normalise column names from build_events_csv.py output format
    df = df.rename(columns={
        "bbox_w": "min_lon", "bbox_s": "min_lat",
        "bbox_e": "max_lon", "bbox_n": "max_lat",
        "start_utc": "ignition_time",
    })
    required = {"fire_id", "min_lon", "min_lat", "max_lon", "max_lat", "ignition_time"}
    if not required.issubset(df.columns):
        raise ValueError(f"events CSV missing columns: {required - set(df.columns)}")

    rng = np.random.default_rng(args.seed)
    n   = min(args.n_events, len(df))
    df_sample = df.sample(n=n, random_state=int(args.seed)).reset_index(drop=True)
    logger.info(f"Sampling {n} / {len(df)} events from {args.events_csv}")

    acc = WelfordAccumulator(N_CHANNELS)
    n_ok, n_err = 0, 0

    for i, row in df_sample.iterrows():
        bbox = (
            float(row["min_lon"]),
            float(row["min_lat"]),
            float(row["max_lon"]),
            float(row["max_lat"]),
        )
        try:
            t_ignition = datetime.fromisoformat(str(row["ignition_time"]).replace("Z", "+00:00")).replace(tzinfo=None)
        except Exception as exc:
            logger.warning(f"Row {i}: bad ignition_time '{row['ignition_time']}': {exc}")
            n_err += 1
            continue

        logger.info(
            f"[{i+1:3d}/{n}] {row['fire_id']} | "
            f"bbox={[round(x,2) for x in bbox]} | {t_ignition:%Y-%m-%d %H:%M}"
        )

        try:
            assembler, _ = build_pipeline(
                mode            = RunMode.LIVE,   # no dataset needed for stats
                bbox            = bbox,
                firms_map_key   = args.firms_key,
                normalize       = False,   # raw values for stats
                static_data_dir = args.static_dir,
            )
            tensor = assembler.get_tensor(t_ignition)   # (22, H, W)
            acc.update(tensor.numpy())
            n_ok += 1
        except Exception as exc:
            logger.warning(f"Row {i}: pipeline error: {exc}")
            n_err += 1

        if args.delay > 0:
            time.sleep(args.delay)

    if n_ok == 0:
        logger.error("No events succeeded — cannot compute stats.")
        sys.exit(1)

    logger.info(f"\nSucceeded: {n_ok}   Failed: {n_err}")

    means, stds = acc.result()

    # ── Save NPZ ────────────────────────────────────────────────────────
    npz_path = out_dir / "norm_stats.npz"
    np.savez(npz_path, channel_names=CHANNEL_NAMES, mean=means, std=stds)
    logger.info(f"Saved → {npz_path}")

    # ── Save human-readable summary ────────────────────────────────────
    txt_path = out_dir / "norm_stats_summary.txt"
    lines = [
        f"# Per-channel normalization statistics",
        f"# Computed from {n_ok} fire events (seed={args.seed})",
        f"# Source: {args.events_csv}",
        f"# Generated: {datetime.utcnow():%Y-%m-%d %H:%M UTC}",
        f"#",
        f"# Paste the dict below into config.py → CHANNEL_STATS",
        "",
        "CHANNEL_STATS = {",
    ]
    for name, mu, sigma in zip(CHANNEL_NAMES, means, stds):
        lines.append(f'    "{name}":{" " * (22 - len(name))}({mu:8.3f}, {sigma:8.3f}),')
    lines.append("}")

    txt_path.write_text("\n".join(lines))
    logger.info(f"Saved → {txt_path}")

    # ── Print table ────────────────────────────────────────────────────
    logger.info("\nChannel statistics:")
    logger.info(f"{'Channel':<24} {'Mean':>10} {'Std':>10}")
    logger.info("-" * 48)
    for name, mu, sigma in zip(CHANNEL_NAMES, means, stds):
        logger.info(f"  {name:<22} {mu:10.3f} {sigma:10.3f}")

    logger.info(
        f"\nDone. Update config.py CHANNEL_STATS from:\n  {txt_path}"
    )


if __name__ == "__main__":
    main()
