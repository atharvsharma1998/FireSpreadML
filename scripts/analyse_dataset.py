"""
scripts/analyse_dataset.py
Analyse the prefetched training data to determine if it is good enough for training.

Checks:
  1. Fire pixel distribution — are detections meaningful or just noise?
  2. Temporal coverage — which years/months have fire data?
  3. Geographic coverage — which regions?
  4. Fire spread signal — does fire_px_tlabel differ from fire_px_t0?
  5. Bbox size distribution — are grids too small / too large?
  6. Sample diversity — do we have enough distinct fire sizes & locations?

Usage
-----
    cd /media/atharv/T7\ Shield1/fire_spread_ml
    source /home/atharv/fire/venv/bin/activate
    python scripts/analyse_dataset.py \\
        --report data/events/train_events_prefetch_report.csv \\
        --events data/events/train_events.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))


# ─────────────────────────────────────────────────────────────────────────────
def parse_bbox(s) -> tuple | None:
    try:
        s = str(s).strip().strip("()")
        vals = [float(x) for x in s.split(",")]
        return tuple(vals)  # (min_lon, min_lat, max_lon, max_lat)
    except Exception:
        return None


def bbox_size_km(bbox) -> tuple[float, float]:
    """Approximate width/height in km (flat-earth OK for small bboxes)."""
    min_lon, min_lat, max_lon, max_lat = bbox
    lat_deg_km = 111.0
    lon_deg_km = 111.0 * np.cos(np.radians((min_lat + max_lat) / 2))
    h = (max_lat - min_lat) * lat_deg_km
    w = (max_lon - min_lon) * lon_deg_km
    return w, h


def state_from_lon_lat(lon: float, lat: float) -> str:
    """Very rough US region label from centroid."""
    if lon < -115:
        if lat > 42: return "Pacific NW"
        if lat > 35: return "California"
        return "Southwest"
    if lon < -100:
        if lat > 42: return "Northern Rockies"
        if lat > 35: return "Southern Rockies"
        return "TX/OK/NM"
    if lon < -85:
        if lat > 40: return "Midwest"
        return "SE/South-Central"
    return "Eastern US"


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--report", required=True, help="prefetch_report.csv")
    p.add_argument("--events", required=True, help="original events CSV")
    args = p.parse_args()

    report = pd.read_csv(args.report)
    events = pd.read_csv(args.events)

    # Normalise column names in events CSV
    events = events.rename(columns={
        "start_utc": "ignition_time", "bbox_w": "min_lon",
        "bbox_s": "min_lat", "bbox_e": "max_lon", "bbox_n": "max_lat",
    })

    report["t_input"]  = pd.to_datetime(report["t_input"],  errors="coerce")
    report["t_label"]  = pd.to_datetime(report["t_label"],  errors="coerce")
    report["year"]     = report["t_input"].dt.year
    report["month"]    = report["t_input"].dt.month
    report["has_fire"] = report["fire_px_t0"] > 0
    report["bbox_parsed"] = report["bbox"].apply(parse_bbox)

    fire   = report[report["has_fire"]].copy()
    nofire = report[~report["has_fire"] & report["error"].isna()]

    sep = "=" * 60

    # ── 1. Overview ──────────────────────────────────────────────
    print(f"\n{sep}")
    print("1. OVERVIEW")
    print(sep)
    print(f"  Total events in report      : {len(report)}")
    print(f"  Events with fire pixels     : {len(fire)}  ({100*len(fire)/len(report):.1f}%)")
    print(f"  Events with zero fire pixels: {len(nofire)}  ({100*len(nofire)/len(report):.1f}%)")
    print(f"  Errors during prefetch      : {report['error'].notna().sum()}")

    # ── 2. Fire pixel distribution ────────────────────────────────
    print(f"\n{sep}")
    print("2. FIRE PIXEL COUNT DISTRIBUTION (events WITH fire only)")
    print(sep)
    px = fire["fire_px_t0"]
    print(f"  Min    : {px.min():.0f} px")
    print(f"  Median : {px.median():.0f} px")
    print(f"  Mean   : {px.mean():.1f} px")
    print(f"  Max    : {px.max():.0f} px")
    print(f"  P25    : {px.quantile(0.25):.0f} px")
    print(f"  P75    : {px.quantile(0.75):.0f} px")
    print(f"  P90    : {px.quantile(0.90):.0f} px")
    bins = [0,1,5,10,50,100,500,99999]
    labels = ["1","2-5","6-10","11-50","51-100","101-500",">500"]
    cuts = pd.cut(px, bins=bins, labels=labels, right=True)
    dist = cuts.value_counts().sort_index()
    print(f"\n  Fire pixel count buckets:")
    for lbl, cnt in dist.items():
        bar = "█" * min(40, int(cnt / max(dist) * 40))
        print(f"    {lbl:>8} px : {cnt:4d}  {bar}")

    tiny = (px <= 3).sum()
    print(f"\n  WARNING: {tiny} events ({100*tiny/len(fire):.0f}%) have ≤3 fire pixels — likely noise/edge detections")

    # ── 3. Fire spread signal ─────────────────────────────────────
    print(f"\n{sep}")
    print("3. FIRE SPREAD SIGNAL (t0 → t_label)")
    print(sep)
    fire["px_change"] = fire["fire_px_tlabel"] - fire["fire_px_t0"]
    same    = (fire["px_change"] == 0).sum()
    grew    = (fire["px_change"] > 0).sum()
    shrunk  = (fire["px_change"] < 0).sum()
    print(f"  Same fire extent (px_label == px_t0)  : {same}  ({100*same/len(fire):.0f}%)")
    print(f"  Fire grew   (px_label > px_t0)        : {grew}  ({100*grew/len(fire):.0f}%)")
    print(f"  Fire shrunk (px_label < px_t0)        : {shrunk}  ({100*shrunk/len(fire):.0f}%)")
    print(f"\n  Note: Same extent is expected — t0 and t_label share the same")
    print(f"  FIRMS daily cache file (1-day archive returns day-total detections,")
    print(f"  not hourly snapshots). The fire mask represents the full day's extent.")

    # ── 4. Temporal coverage ──────────────────────────────────────
    print(f"\n{sep}")
    print("4. TEMPORAL COVERAGE")
    print(sep)
    print(f"\n  Events WITH fire by year:")
    yr = fire.groupby("year").size()
    for y, n in yr.items():
        bar = "█" * min(40, int(n / yr.max() * 40))
        print(f"    {int(y)} : {n:4d}  {bar}")

    print(f"\n  Events WITH fire by month (fire season check):")
    mo_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    mo = fire.groupby("month").size()
    for m, n in mo.items():
        bar = "█" * min(40, int(n / mo.max() * 40))
        print(f"    {mo_names.get(int(m),str(m)):3s} : {n:4d}  {bar}")

    # ── 5. Geographic coverage ────────────────────────────────────
    print(f"\n{sep}")
    print("5. GEOGRAPHIC COVERAGE")
    print(sep)
    regions = []
    for _, row in fire.iterrows():
        bp = row["bbox_parsed"]
        if bp:
            clon = (bp[0] + bp[2]) / 2
            clat = (bp[1] + bp[3]) / 2
            regions.append(state_from_lon_lat(clon, clat))
        else:
            regions.append("Unknown")
    fire["region"] = regions
    reg = fire["region"].value_counts()
    print(f"\n  Fire events by region:")
    for r, n in reg.items():
        bar = "█" * min(40, int(n / reg.max() * 40))
        print(f"    {r:<20} : {n:4d}  {bar}")

    # ── 6. Bbox size analysis ─────────────────────────────────────
    print(f"\n{sep}")
    print("6. BBOX SIZE (area each event covers)")
    print(sep)
    widths, heights, areas = [], [], []
    for bp in fire["bbox_parsed"]:
        if bp:
            w, h = bbox_size_km(bp)
            widths.append(w)
            heights.append(h)
            areas.append(w * h)
    if areas:
        areas = np.array(areas)
        print(f"  Median area  : {np.median(areas):.0f} km²")
        print(f"  Mean area    : {np.mean(areas):.0f} km²")
        print(f"  Min area     : {np.min(areas):.0f} km²")
        print(f"  Max area     : {np.max(areas):.0f} km²")
        too_small = (areas < 100).sum()
        too_large = (areas > 5000).sum()
        print(f"  < 100 km²    : {too_small} events  (may have too few pixels at 0.005°)")
        print(f"  > 5000 km²   : {too_large} events  (will be downsampled heavily to 64×64)")

    # ── 7. Training readiness verdict ─────────────────────────────
    print(f"\n{sep}")
    print("7. TRAINING READINESS VERDICT")
    print(sep)

    n_fire        = len(fire)
    n_meaningful  = (fire["fire_px_t0"] >= 10).sum()
    pct_seasonal  = 100 * fire["month"].isin([6,7,8,9,10]).sum() / max(n_fire, 1)

    issues = []
    if n_fire < 100:
        issues.append(f"  ✗ Only {n_fire} events with fire — dataset is too small for reliable training")
    elif n_fire < 300:
        issues.append(f"  ⚠ {n_fire} events with fire — small dataset, expect overfitting; use heavy augmentation")
    else:
        issues.append(f"  ✓ {n_fire} events with fire — reasonable starting size")

    if n_meaningful < 50:
        issues.append(f"  ✗ Only {n_meaningful} events have ≥10 fire pixels — most detections are single pixels (noise)")
    elif n_meaningful < n_fire * 0.5:
        issues.append(f"  ⚠ {n_meaningful}/{n_fire} events have ≥10 fire pixels — many are very small detections")
    else:
        issues.append(f"  ✓ {n_meaningful}/{n_fire} events have ≥10 meaningful fire pixels")

    if pct_seasonal < 60:
        issues.append(f"  ⚠ Only {pct_seasonal:.0f}% of fire events are in fire season (Jun–Oct)")
    else:
        issues.append(f"  ✓ {pct_seasonal:.0f}% of events in fire season (Jun–Oct) — good seasonal signal")

    yr_count = fire["year"].nunique()
    if yr_count < 3:
        issues.append(f"  ✗ Only {yr_count} distinct years — poor temporal diversity")
    else:
        issues.append(f"  ✓ {yr_count} distinct years — good temporal diversity")

    reg_count = fire["region"].nunique() if "region" in fire.columns else 0
    if reg_count < 3:
        issues.append(f"  ⚠ Only {reg_count} geographic regions — limited spatial diversity")
    else:
        issues.append(f"  ✓ {reg_count} geographic regions — good spatial coverage")

    for line in issues:
        print(f"  {line}")

    print(f"\n  BOTTOM LINE:")
    critical = sum(1 for i in issues if "✗" in i)
    warnings = sum(1 for i in issues if "⚠" in i)
    if critical > 0:
        print(f"  NOT READY — {critical} critical issues. Fix data before training.")
    elif warnings > 0:
        print(f"  PROCEED WITH CAUTION — {warnings} warnings. Training will work but results may be limited.")
        print(f"  Recommend: filter to ≥10 fire pixels, use heavy augmentation, train 200+ epochs.")
    else:
        print(f"  READY — dataset looks good for training.")

    print(f"\n{sep}\n")


if __name__ == "__main__":
    main()
