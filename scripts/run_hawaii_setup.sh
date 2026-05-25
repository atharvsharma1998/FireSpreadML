#!/usr/bin/env bash
# Hawaii training pipeline — run from project root.
# Venv: /home/atharv/fire

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/home/atharv/fire/venv/bin/python}"

if [[ ! -x "$PY" ]]; then
  echo "Python not found at $PY — set PY= to your venv python"
  exit 1
fi

if [[ -n "${FIRMS_KEY:-}" ]]; then
  :
elif [[ -f firms_key.txt ]]; then
  FIRMS_KEY="$(tr -d '[:space:]' < firms_key.txt)"
elif [[ -f key.txt ]] && [[ $(wc -c < key.txt) -lt 64 ]]; then
  FIRMS_KEY="$(tr -d '[:space:]' < key.txt)"
else
  echo "Set FIRMS_KEY or save your FIRMS MAP key (32-char hex) to firms_key.txt"
  echo "  (key.txt looks like an Earthdata token — use firms_key.txt for FIRMS)"
  exit 1
fi

echo "=== Step 1: Hawaii event index (NIFC + manual Maui 2023) ==="
"$PY" scripts/build_hawaii_events.py \
  --manual data/events/lahaina_2023_events.csv \
  --out data/events/hawaii_events.csv

echo ""
echo "=== Step 2: Static layers for Lahaina bbox (HIGAP fuel, DEM, etc.) ==="
if [[ ! -f data/static/higap/hawaii_fuel.tif ]]; then
  "$PY" scripts/download_static.py \
    --bbox='-156.72,20.83,-156.58,20.96'
else
  echo "  data/static/higap/hawaii_fuel.tif exists — skipping download_static"
fi

echo ""
echo "=== Step 3: Build GOES training pairs (slow — hours; uses network) ==="
echo "  This scans GOES FDC around each Hawaii event. Re-run if interrupted."
if [[ ! -f data/events/hawaii_goes_pairs.csv ]]; then
  "$PY" scripts/build_goes_pairs.py \
    --events-csv data/events/hawaii_events.csv \
    --out data/events/hawaii_goes_pairs.csv \
    --min-year 2018 \
    --lookback-days 2 \
    --workers 4
else
  echo "  data/events/hawaii_goes_pairs.csv exists — skip (delete to rebuild)"
fi

echo ""
echo "=== Step 4: Train/val split (hold out Lahaina town catastrophe) ==="
if [[ -f data/events/hawaii_goes_pairs.csv ]]; then
  "$PY" scripts/split_hawaii_pairs.py \
    --pairs data/events/hawaii_goes_pairs.csv \
    --holdout-fire-id lahaina_town_2023
fi

echo ""
echo "=== Step 5: Prefetch offline training cache (required before train) ==="
echo "  bash scripts/prefetch_hawaii_frozen.sh"

echo ""
echo "=== Step 6: Fine-tune from CONUS checkpoint (offline) ==="
echo "  $PY training/train.py \\"
echo "    --firms-key \$FIRMS_KEY \\"
echo "    --pairs-csv data/events/hawaii_goes_pairs_train.csv \\"
echo "    --val-pairs-csv data/events/lahaina_goes_pairs_val.csv \\"
echo "    --finetune checkpoints/best_model.pt \\"
echo "    --checkpoint-dir checkpoints/hawaii_ft \\"
echo "    --frozen-data-root dataset/frozen_hawaii \\"
echo "    --epochs 10 --lr 5e-5 --batch-size 4 --num-workers 0"

echo ""
echo "=== Step 7: Validate Lahaina town (AG window, 18 hours) ==="
echo "  $PY validate_lahaina.py \\"
echo "    --firms-key \$FIRMS_KEY \\"
echo "    --checkpoint checkpoints/hawaii_ft/best_model.pt \\"
echo "    --scenario town --steps 18"

echo ""
echo "Done. Run steps 3–7 manually or re-run this script after deleting cached CSVs to rebuild."
