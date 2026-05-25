#!/usr/bin/env python3
"""
Audit frozen Hawaii cache + assembled tensors for corruption / train–val mismatch.

Usage:
  python scripts/audit_frozen_hawaii.py --frozen-root dataset/frozen_hawaii
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "models"))

from config import CH, CHANNEL_NAMES, LAHAINA_BBOX, LAHAINA_TOWN_IGNITION_UTC, RunMode
from pipeline_factory import build_pipeline


def _channel_report(x: torch.Tensor, name: str) -> dict:
    arr = x.detach().cpu().numpy()
    finite = np.isfinite(arr)
    return {
        "channel": name,
        "min": float(np.nanmin(arr)) if finite.any() else float("nan"),
        "max": float(np.nanmax(arr)) if finite.any() else float("nan"),
        "mean": float(np.nanmean(arr)) if finite.any() else float("nan"),
        "std": float(np.nanstd(arr)) if finite.any() else float("nan"),
        "nan_frac": float((~finite).mean()),
        "const": bool(finite.any() and np.nanmax(arr) - np.nanmin(arr) < 1e-9),
    }


def audit_tensor(x: torch.Tensor, y: torch.Tensor | None, tag: str) -> None:
    print(f"\n{'=' * 60}\n  {tag}\n{'=' * 60}")
    print(f"  x shape: {tuple(x.shape)}  y shape: {tuple(y.shape) if y is not None else None}")
    bad = []
    for name in CHANNEL_NAMES:
        r = _channel_report(x[CH[name]], name)
        flag = []
        if r["nan_frac"] > 0:
            flag.append(f"nan={r['nan_frac']:.1%}")
        if r["const"]:
            flag.append("CONSTANT")
        if name in ("fire_mask_t0", "goes_fire_mask") and r["max"] > 0.5:
            n_fire = int((x[CH[name]] > 0.5).sum().item())
            flag.append(f"fire_px={n_fire}")
        if flag:
            bad.append((name, flag, r))
    print(f"  Channels with issues ({len(bad)}/{len(CHANNEL_NAMES)}):")
    for name, flag, r in bad[:20]:
        print(f"    {name:22s}  min={r['min']:+.4f} max={r['max']:+.4f} mean={r['mean']:+.4f}  {' '.join(flag)}")
    if len(bad) > 20:
        print(f"    ... +{len(bad) - 20} more")
    if y is not None:
        yf = y.squeeze().numpy()
        print(f"  label fire px (>0.5): {(yf > 0.5).sum()}  / {yf.size}")


def audit_files(frozen_root: Path) -> None:
    print(f"\n{'#' * 60}\n  FILE INVENTORY: {frozen_root}\n{'#' * 60}")
    for sub in ("hrrr", "goes", "firms", "static", "ndvi", "wfigs"):
        d = frozen_root / sub
        if not d.exists():
            print(f"  {sub:8s}  MISSING")
            continue
        files = list(d.rglob("*"))
        n_files = sum(1 for f in files if f.is_file())
        size_mb = sum(f.stat().st_size for f in files if f.is_file()) / 1e6
        print(f"  {sub:8s}  {n_files:5d} files  {size_mb:.1f} MB")

    goes = list((frozen_root / "goes").rglob("*.nc")) if (frozen_root / "goes").exists() else []
    nam = list((frozen_root / "hrrr" / "nam").rglob("*.grib2")) if (frozen_root / "hrrr" / "nam").exists() else []
    firms = list((frozen_root / "firms").glob("*.csv")) if (frozen_root / "firms").exists() else []
    print(f"\n  GOES .nc files: {len(goes)}")
    print(f"  NAM .grib2:     {len(nam)}")
    print(f"  FIRMS CSV:      {len(firms)}")
    for f in firms:
        df = pd.read_csv(f)
        print(f"    {f.name}: {len(df)} rows")

    town_firms = frozen_root / "firms/firms_2023-08-09_d3_-156d7200_20d8300_-156d5800_20d9600.csv"
    if town_firms.exists():
        df = pd.read_csv(town_firms)
        print(f"\n  Lahaina town FIRMS ({town_firms.name}):")
        print(f"    rows={len(df)}  cols={list(df.columns)[:8]}...")
        if len(df) and "latitude" in df.columns:
            print(f"    lat [{df.latitude.min():.3f}, {df.latitude.max():.3f}]  "
                  f"lon [{df.longitude.min():.3f}, {df.longitude.max():.3f}]")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="dataset/frozen_hawaii")
    p.add_argument("--firms-key-file", default="firms_key.txt")
    p.add_argument("--train-pairs", default="data/events/hawaii_goes_pairs_train.csv")
    p.add_argument("--val-pairs", default="data/events/lahaina_goes_pairs_val.csv")
    args = p.parse_args()

    frozen_root = Path(args.frozen_root)
    key = Path(args.firms_key_file).read_text().strip()

    audit_files(frozen_root)

    # ── Train pairs (same path as finetune) ─────────────────────────────
    pairs = pd.read_csv(args.train_pairs)
    print(f"\n  Train pairs: {len(pairs)}  Val pairs: {len(pd.read_csv(args.val_pairs))}")

    _, train_ds = build_pipeline(
        mode=RunMode.TRAIN,
        pairs_csv=args.train_pairs,
        firms_map_key=key,
        frozen_data_root=str(frozen_root),
        use_hawaii_fuel=True,
        spatial_size=64,
        ndvi_fetch_remote=False,
    )
    for idx in [0, len(train_ds) // 2, len(train_ds) - 1]:
        x, y = train_ds[idx]
        row = pairs.iloc[idx]
        audit_tensor(x, y, f"TRAIN pair[{idx}] {row['fire_id']} t0={row['start_utc']}")

    # ── Validate hourly (Lahaina town) ────────────────────────────────
    assembler, val_ds = build_pipeline(
        mode=RunMode.VALIDATE,
        bbox=LAHAINA_BBOX,
        firms_map_key=key,
        frozen_data_root=str(frozen_root),
        use_hawaii_fuel=True,
        validate_start=LAHAINA_TOWN_IGNITION_UTC,
        validate_steps=18,
        spatial_size=64,
    )
    for step in [0, 1, 8, 17]:
        x, y = val_ds[step]
        t = LAHAINA_TOWN_IGNITION_UTC + timedelta(hours=step)
        audit_tensor(x, y, f"VALIDATE step={step} t_input={t} UTC")

    # ── Val pairs directly (what training reported 0.88 IoU on) ─────────
    val_pairs = pd.read_csv(args.val_pairs)
    _, val_pair_ds = build_pipeline(
        mode=RunMode.TRAIN,
        pairs_csv=args.val_pairs,
        firms_map_key=key,
        frozen_data_root=str(frozen_root),
        use_hawaii_fuel=True,
        spatial_size=64,
    )
    for idx in [0, len(val_pair_ds) - 1]:
        x, y = val_pair_ds[idx]
        row = val_pairs.iloc[idx]
        audit_tensor(x, y, f"VAL-PAIR[{idx}] {row['fire_id']} t0={row['start_utc']}")

    # ── Cross-check: same timestamp train vs validate assembler ───────
    t_check = datetime(2023, 8, 9, 8, 1, 17)  # val pair g7 t0
    x_asm = assembler.get_tensor(t_check)
    print(f"\n{'=' * 60}\n  RAW assembler (no resize) @ {t_check} UTC\n{'=' * 60}")
    print(f"  shape {tuple(x_asm.shape)}  goes fire px: {(x_asm[CH['goes_fire_mask']] > 0.5).sum().item()}")
    print(f"  firms fire px: {(x_asm[CH['fire_mask_t0']] > 0.5).sum().item()}")
    wu = x_asm[CH["wind_u"]]
    print(f"  wind_u: min={wu.min():.3f} max={wu.max():.3f} mean={wu.mean():.3f}")

    print("\nDone.")

if __name__ == "__main__":
    main()
