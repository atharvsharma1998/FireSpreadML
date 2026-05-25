#!/usr/bin/env bash
# Download all raw inputs for Hawaii fine-tuning into dataset/frozen_hawaii/
# Run once (network required). Training afterward should use --frozen-data-root.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/home/atharv/fire/venv/bin/python}"
OUT="${OUT:-dataset/frozen_hawaii}"

# FIRMS MAP key (~32 hex chars) — NOT the Earthdata token in key.txt
if [[ -n "${FIRMS_KEY:-}" ]]; then
  :
elif [[ -f firms_key.txt ]]; then
  FIRMS_KEY="$(tr -d '[:space:]' < firms_key.txt)"
elif [[ -f key.txt ]] && [[ $(wc -c < key.txt) -lt 64 ]]; then
  FIRMS_KEY="$(tr -d '[:space:]' < key.txt)"
else
  echo "ERROR: Need a FIRMS MAP key (32-char hex from https://firms.modaps.eosdis.nasa.gov/api/map_key/)"
  echo "  Save it to firms_key.txt or:  export FIRMS_KEY=your_key_here"
  echo "  key.txt appears to be an Earthdata token — that will NOT work for FIRMS."
  exit 1
fi

echo "=== Prefetch Hawaii training data → ${OUT}/ ==="
echo "    FIRMS key length: ${#FIRMS_KEY} chars"

"$PY" scripts/download_frozen_dataset.py \
  --firms-key "$FIRMS_KEY" \
  --out-root "$OUT" \
  --pairs-csv data/events/hawaii_goes_pairs_train.csv \
  --val-pairs-csv data/events/lahaina_goes_pairs_val.csv \
  --static-data-dir data/static \
  --spatial-size 64 \
  --no-ndvi-fetch-remote

echo ""
echo "=== Offline fine-tune (no live API pulls) ==="
echo "  export PY=$PY"
echo "  export FIRMS_KEY=\$FIRMS_KEY   # still passed but cache hits avoid network"
echo "  \$PY training/train.py \\"
echo "    --firms-key \"\$FIRMS_KEY\" \\"
echo "    --pairs-csv data/events/hawaii_goes_pairs_train.csv \\"
echo "    --val-pairs-csv data/events/lahaina_goes_pairs_val.csv \\"
echo "    --finetune checkpoints/best_model.pt \\"
echo "    --checkpoint-dir checkpoints/hawaii_ft \\"
echo "    --frozen-data-root $OUT \\"
echo "    --epochs 10 --lr 5e-5 --batch-size 4 --num-workers 0"
