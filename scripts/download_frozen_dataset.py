"""
download_frozen_dataset.py
──────────────────────────
Download *all* raw artifacts needed to build training tensors into a single
frozen directory tree (default: ``dataset/frozen/``).  Training then uses
``--frozen-data-root`` so nothing is written under ``cache/*``.

Layout created::

    dataset/frozen/
      dataset_meta.json
      hrrr/          # Herbie GRIB cache
      static/        # per-bbox GeoTIFFs (ESA tiles, fuel, DEM, …)
      firms/         # FIRMS CSV cache
      ndvi/          # MODIS NDVI .npy cache
      goes/          # GOES FDCC NetCDF cache
      wfigs/         # WFIGS JSON cache

The script walks every row of the pairs (or events) CSV and runs the same
``FireDataset.__getitem__`` path as training, which calls ``get_tensor`` at
``t0`` and ``t_label`` so every data source is exercised and files land under
the frozen tree.

Usage::

    cd /path/to/fire_spread_ml
    python scripts/download_frozen_dataset.py \\
        --firms-key YOUR_FIRMS_KEY \\
        --pairs-csv data/events/goes_pairs_train_split.csv \\
        --val-pairs-csv data/events/goes_pairs_val_split.csv \\
        --out-root dataset/frozen

    # Smoke test (first 5 samples of train split only):
    python scripts/download_frozen_dataset.py --firms-key KEY \\
        --pairs-csv data/events/goes_pairs_train_split.csv --max-samples 5

Then train with::

    python training/train.py ... --frozen-data-root dataset/frozen

NDVI is fetched from Planetary Computer by default during download.  Pass
``--no-ndvi-fetch-remote`` to skip that (neutral NDVI until you add .npy files
manually).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import RunMode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

for _noisy in ("herbie", "urllib3", "requests", "cfgrib", "eccodes"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)


def _ensure_layout(out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    for sub in ("hrrr", "static", "firms", "ndvi", "goes", "wfigs"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)


def _write_meta(
    out_root: Path,
    *,
    pairs_csv: str | None,
    val_pairs_csv: str | None,
    events_csv: str | None,
    static_data_dir: str,
    spatial_size: int,
    ndvi_fetch_remote: bool,
    failures: list[dict],
) -> None:
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "out_root": str(out_root.resolve()),
        "pairs_csv": pairs_csv,
        "val_pairs_csv": val_pairs_csv,
        "events_csv": events_csv,
        "static_data_dir": static_data_dir,
        "spatial_size": spatial_size,
        "ndvi_fetch_remote": ndvi_fetch_remote,
        "n_failures": len(failures),
        "failures": failures[:500],
    }
    (out_root / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _run_split(
    *,
    tag: str,
    pairs_csv: str | None,
    events_csv: str | None,
    firms_key: str,
    out_root: Path,
    static_data_dir: str,
    spatial_size: int,
    horizon_hours: int,
    sample_stride_hours: int,
    max_samples: int | None,
    ndvi_fetch_remote: bool,
) -> list[dict]:
    from dataset import FireDataset

    if pairs_csv is None and events_csv is None:
        return []

    ds = FireDataset(
        assembler=None,
        mode=RunMode.TRAIN,
        pairs_csv=pairs_csv,
        events_csv=events_csv,
        firms_map_key=firms_key,
        static_data_dir=static_data_dir,
        normalize=True,
        horizon_hours=horizon_hours,
        sample_stride_hours=sample_stride_hours,
        augment=False,
        spatial_size=spatial_size,
        frozen_data_root=str(out_root),
        ndvi_fetch_remote=ndvi_fetch_remote,
    )

    n = len(ds)
    limit = min(n, max_samples) if max_samples is not None else n
    logger.info("Split %s | samples=%d | fetching=%d", tag, n, limit)

    failures: list[dict] = []
    try:
        from tqdm import tqdm
        it = tqdm(range(limit), desc=tag)
    except ImportError:
        it = range(limit)

    for i in it:
        try:
            _ = ds[i]
        except Exception as exc:
            failures.append(
                {
                    "split": tag,
                    "index": i,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            logger.warning("  [%s] idx=%d failed: %s", tag, i, exc)

    return failures


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download all training inputs into dataset/frozen (no cache/*).",
    )
    p.add_argument("--firms-key", required=True)
    p.add_argument(
        "--out-root",
        default="dataset/frozen",
        help="Directory that will hold hrrr/, static/, firms/, … (created if missing).",
    )
    p.add_argument("--pairs-csv", default=None, help="GOES/VIIRS pairs CSV (train)")
    p.add_argument("--val-pairs-csv", default=None, help="GOES/VIIRS pairs CSV (val)")
    p.add_argument("--events-csv", default=None, help="Legacy events CSV (train)")
    p.add_argument("--val-events-csv", default=None, help="Legacy events CSV (val)")
    p.add_argument("--static-data-dir", default="data/static")
    p.add_argument("--spatial-size", type=int, default=64)
    p.add_argument("--horizon-hours", type=int, default=1)
    p.add_argument("--sample-stride-hours", type=int, default=1)
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap per split (for debugging).  Default: all rows.",
    )
    p.add_argument(
        "--no-ndvi-fetch-remote",
        action="store_true",
        help="Skip MODIS NDVI download (uses neutral NDVI until .npy exists).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.no_ndvi_fetch_remote:
        logger.info(
            "NDVI remote fetch is ON (Planetary Computer → rioxarray/GDAL).  "
            "If the process dies with 'Segmentation fault' after a GDAL/curl "
            "version warning, that is a known binary mismatch on some Linux pip "
            "installs — re-run with --no-ndvi-fetch-remote, or use conda-forge "
            "for gdal/rasterio/curl (e.g. conda install -c conda-forge gdal rasterio)."
        )
    out_root = Path(args.out_root).resolve()
    _ensure_layout(out_root)

    if not args.pairs_csv and not args.events_csv:
        raise SystemExit(
            "Provide at least one of --pairs-csv or --events-csv (train side)."
        )

    all_failures: list[dict] = []

    if args.pairs_csv:
        all_failures += _run_split(
            tag="train_pairs",
            pairs_csv=args.pairs_csv,
            events_csv=None,
            firms_key=args.firms_key,
            out_root=out_root,
            static_data_dir=args.static_data_dir,
            spatial_size=args.spatial_size,
            horizon_hours=args.horizon_hours,
            sample_stride_hours=args.sample_stride_hours,
            max_samples=args.max_samples,
            ndvi_fetch_remote=not args.no_ndvi_fetch_remote,
        )
    elif args.events_csv:
        all_failures += _run_split(
            tag="train_events",
            pairs_csv=None,
            events_csv=args.events_csv,
            firms_key=args.firms_key,
            out_root=out_root,
            static_data_dir=args.static_data_dir,
            spatial_size=args.spatial_size,
            horizon_hours=args.horizon_hours,
            sample_stride_hours=args.sample_stride_hours,
            max_samples=args.max_samples,
            ndvi_fetch_remote=not args.no_ndvi_fetch_remote,
        )

    if args.val_pairs_csv:
        all_failures += _run_split(
            tag="val_pairs",
            pairs_csv=args.val_pairs_csv,
            events_csv=None,
            firms_key=args.firms_key,
            out_root=out_root,
            static_data_dir=args.static_data_dir,
            spatial_size=args.spatial_size,
            horizon_hours=args.horizon_hours,
            sample_stride_hours=args.sample_stride_hours,
            max_samples=args.max_samples,
            ndvi_fetch_remote=not args.no_ndvi_fetch_remote,
        )
    elif args.val_events_csv:
        all_failures += _run_split(
            tag="val_events",
            pairs_csv=None,
            events_csv=args.val_events_csv,
            firms_key=args.firms_key,
            out_root=out_root,
            static_data_dir=args.static_data_dir,
            spatial_size=args.spatial_size,
            horizon_hours=args.horizon_hours,
            sample_stride_hours=args.sample_stride_hours,
            max_samples=args.max_samples,
            ndvi_fetch_remote=not args.no_ndvi_fetch_remote,
        )

    _write_meta(
        out_root,
        pairs_csv=args.pairs_csv,
        val_pairs_csv=args.val_pairs_csv,
        events_csv=args.events_csv,
        static_data_dir=args.static_data_dir,
        spatial_size=args.spatial_size,
        ndvi_fetch_remote=not args.no_ndvi_fetch_remote,
        failures=all_failures,
    )

    logger.info("Done.  Frozen root: %s", out_root)
    logger.info("Failures: %d (see dataset_meta.json)", len(all_failures))
    if all_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
