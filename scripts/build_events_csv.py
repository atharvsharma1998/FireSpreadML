"""
scripts/build_events_csv.py
Build training events CSV from NIFC InterAgencyFirePerimeterHistory.
Field names verified from live API response.
"""

import argparse, logging, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

_HIST_URL = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services"
    "/InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0/query"
)
_FIELDS = "UNQE_FIRE_ID,INCIDENT,UNIT_ID,GIS_ACRES,DATE_CUR,FIRE_YEAR"
PAGE_SIZE   = 1000
MAX_RETRIES = 3
RETRY_DELAY = 8


def _query_page(where, offset):
    params = {
        "where":             where,
        "outFields":         _FIELDS,
        "returnGeometry":    "true",
        "geometryPrecision": 4,
        "outSR":             "4326",
        "resultOffset":      offset,
        "resultRecordCount": PAGE_SIZE,
        "f":                 "json",
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(_HIST_URL, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise RuntimeError("ArcGIS error: " + str(data["error"]))
            return data
        except Exception as exc:
            logger.warning("Attempt %d/%d failed: %s", attempt, MAX_RETRIES, exc)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
    raise RuntimeError("All %d attempts failed" % MAX_RETRIES)


def _parse_date(val):
    """Parse DATE_CUR format: 20140201000000 -> ISO UTC string."""
    if not val:
        return None
    s = str(int(val))
    try:
        return datetime(
            int(s[0:4]), int(s[4:6]), int(s[6:8]),
            tzinfo=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def fetch_year(year, min_acres):
    # Use FIRE_YEAR integer field — DATE_CUR is not reliable for filtering
    where = "FIRE_YEAR = %d AND GIS_ACRES >= %s" % (year, min_acres)
    logger.info("NIFC history %d: querying (min_acres=%s)...", year, min_acres)

    rows, offset = [], 0
    while True:
        data  = _query_page(where, offset)
        feats = data.get("features", [])
        if not feats:
            break

        for feat in feats:
            p    = feat.get("attributes", {})
            geom = feat.get("geometry", {})
            rings = geom.get("rings", [])
            if not rings:
                continue

            all_lons = [pt[0] for r in rings for pt in r]
            all_lats = [pt[1] for r in rings for pt in r]
            if not all_lons:
                continue

            bbox_w, bbox_e = min(all_lons), max(all_lons)
            bbox_s, bbox_n = min(all_lats), max(all_lats)

            # Skip implausible or non-CONUS geometries
            if bbox_e - bbox_w > 10 or bbox_n - bbox_s > 10:
                continue
            if bbox_w < -180 or bbox_e > -50 or bbox_s < 15 or bbox_n > 72:
                continue

            buf = 0.05
            start_utc = _parse_date(p.get("DATE_CUR"))
            if not start_utc:
                # Fall back to Jan 1 of fire year if no date available
                start_utc = "%d-01-01T00:00:00Z" % year

            rows.append({
                "fire_id":   p.get("UNQE_FIRE_ID") or
                             "NIFC_%d_%04d" % (year, len(rows)),
                "name":      p.get("INCIDENT", "UNKNOWN"),
                "unit_id":   p.get("UNIT_ID", ""),
                "bbox_w":    round(bbox_w - buf, 4),
                "bbox_s":    round(bbox_s - buf, 4),
                "bbox_e":    round(bbox_e + buf, 4),
                "bbox_n":    round(bbox_n + buf, 4),
                "start_utc": start_utc,
                "end_utc":   "",
                "acres":     round(float(p.get("GIS_ACRES") or 0), 1),
            })

        if not data.get("exceededTransferLimit", False):
            break
        offset += PAGE_SIZE
        logger.info("  ... %d fetched so far", offset)

    logger.info("  %d: %d fires", year, len(rows))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--years",     nargs="+", type=int,
                   default=list(range(2015, 2023)))
    p.add_argument("--min-acres", type=float, default=1000.0)
    p.add_argument("--val-year",  type=int,   default=2022)
    p.add_argument("--out-dir",   default="data/events")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for yr in args.years:
        try:
            all_rows.extend(fetch_year(yr, args.min_acres))
        except Exception as e:
            logger.error("  Year %d failed: %s -- skipping", yr, e)

    if not all_rows:
        logger.error("No events fetched")
        return

    df = pd.DataFrame(all_rows)
    logger.info("Total: %d events", len(df))

    val_mask = df["start_utc"].str.startswith(str(args.val_year))
    train_df = df[~val_mask].reset_index(drop=True)
    val_df   = df[ val_mask].reset_index(drop=True)
    cols = ["fire_id","bbox_w","bbox_s","bbox_e","bbox_n","start_utc","end_utc"]

    train_df[cols].to_csv(out_dir / "train_events.csv", index=False)
    val_df[cols].to_csv(  out_dir / "val_events.csv",   index=False)
    logger.info("Train: %d  Val: %d", len(train_df), len(val_df))
    logger.info(
        "Top units:\n%s",
        df.groupby("unit_id")["fire_id"].count()
          .sort_values(ascending=False).head(8).to_string()
    )

if __name__ == "__main__":
    main()
