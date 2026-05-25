"""
scripts/build_hawaii_events.py
Build data/events/hawaii_events.csv from NIFC historical perimeters + manual Maui 2023 rows.

Usage:
    python scripts/build_hawaii_events.py \\
        --manual data/events/lahaina_2023_events.csv \\
        --out data/events/hawaii_events.csv \\
        --min-acres 10
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_HIST_URL = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services"
    "/InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0/query"
)
_PAGE = 1000


def _parse_date(val) -> str | None:
    if not val:
        return None
    s = str(int(val))
    try:
        return datetime(
            int(s[0:4]), int(s[4:6]), int(s[6:8]), tzinfo=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def _is_hawaii_bbox(bbox_w, bbox_s, bbox_e, bbox_n) -> bool:
    clat = (bbox_s + bbox_n) / 2
    clon = (bbox_w + bbox_e) / 2
    return 18.0 <= clat <= 23.5 and -162.0 <= clon <= -154.0


def fetch_hawaii_fires(years: list[int], min_acres: float) -> list[dict]:
    rows: list[dict] = []
    for year in years:
        where = f"FIRE_YEAR = {year} AND GIS_ACRES >= {min_acres}"
        offset = 0
        while True:
            params = {
                "where": where,
                "outFields": "UNQE_FIRE_ID,INCIDENT,UNIT_ID,GIS_ACRES,DATE_CUR,FIRE_YEAR",
                "returnGeometry": "true",
                "geometryPrecision": 4,
                "outSR": "4326",
                "resultOffset": offset,
                "resultRecordCount": _PAGE,
                "f": "json",
            }
            for attempt in range(3):
                try:
                    resp = requests.get(_HIST_URL, params=params, timeout=90)
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise
                    logger.warning("Retry %s: %s", year, exc)
                    time.sleep(5)
            else:
                break

            feats = data.get("features", [])
            if not feats:
                break

            for feat in feats:
                p = feat.get("attributes", {})
                geom = feat.get("geometry", {})
                rings = geom.get("rings", [])
                if not rings:
                    continue
                lons = [pt[0] for r in rings for pt in r]
                lats = [pt[1] for r in rings for pt in r]
                if not lons:
                    continue
                bbox_w, bbox_e = min(lons), max(lons)
                bbox_s, bbox_n = min(lats), max(lats)
                if not _is_hawaii_bbox(bbox_w, bbox_s, bbox_e, bbox_n):
                    continue
                if bbox_e - bbox_w > 5 or bbox_n - bbox_s > 5:
                    continue
                buf = 0.05
                start_utc = _parse_date(p.get("DATE_CUR")) or f"{year}-01-01T00:00:00Z"
                rows.append({
                    "fire_id": p.get("UNQE_FIRE_ID") or f"NIFC_HI_{year}_{len(rows)}",
                    "bbox_w": round(bbox_w - buf, 4),
                    "bbox_s": round(bbox_s - buf, 4),
                    "bbox_e": round(bbox_e + buf, 4),
                    "bbox_n": round(bbox_n + buf, 4),
                    "start_utc": start_utc,
                    "end_utc": "",
                    "notes": f"NIFC {p.get('INCIDENT', '')} ({p.get('GIS_ACRES', 0)} ac)",
                })

            if not data.get("exceededTransferLimit", False):
                break
            offset += _PAGE
        logger.info("Year %d: %d Hawaii rows so far", year, len(rows))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--years", nargs="+", type=int, default=list(range(2015, 2024)))
    p.add_argument("--min-acres", type=float, default=10.0)
    p.add_argument("--manual", default="data/events/lahaina_2023_events.csv")
    p.add_argument("--out", default="data/events/hawaii_events.csv")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = fetch_hawaii_fires(args.years, args.min_acres)
    logger.info("NIFC Hawaii: %d events", len(rows))

    if Path(args.manual).exists():
        manual = pd.read_csv(args.manual)
        for _, r in manual.iterrows():
            rows.append({
                "fire_id": r["fire_id"],
                "bbox_w": r["bbox_w"],
                "bbox_s": r["bbox_s"],
                "bbox_e": r["bbox_e"],
                "bbox_n": r["bbox_n"],
                "start_utc": r["start_utc"],
                "end_utc": r.get("end_utc", ""),
                "notes": r.get("notes", "manual"),
            })
        logger.info("Merged manual events from %s", args.manual)

    df = pd.DataFrame(rows).drop_duplicates(subset=["fire_id"], keep="last")
    cols = ["fire_id", "bbox_w", "bbox_s", "bbox_e", "bbox_n", "start_utc", "end_utc", "notes"]
    df[cols].to_csv(out, index=False)
    logger.info("Wrote %d events → %s", len(df), out)


if __name__ == "__main__":
    main()
