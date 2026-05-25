"""
validate_lahaina.py
End-to-end Lahaina validation script.

Reconstructs Aug 8–9 2023 Maui wildfire hourly using live/archive APIs,
compares predicted spread to GOES fire detections at each step, and reports metrics.

Usage:
  export FIRMS_KEY="$(tr -d '[:space:]' < firms_key.txt)"
  python validate_lahaina.py \\
      --firms-key "$FIRMS_KEY" \\
      --checkpoint checkpoints/hawaii_ft/best_model.pt \\
      --frozen-data-root dataset/frozen_hawaii \\
      --scenario town \\
      --steps 18

Output:
  - results/lahaina_validation.csv
  - results/lahaina_spread_maps.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))

from config import (
    CH,
    LAHAINA_BBOX,
    LAHAINA_IGNITION_UTC,
    LAHAINA_TOWN_IGNITION_UTC,
)
from fire_model import FireSpreadModel
from pipeline_factory import build_lahaina_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

Path("results").mkdir(exist_ok=True)

_HA_PER_PX = (0.005 * 111_320) ** 2 / 10_000


def iou(pred: np.ndarray, true: np.ndarray) -> float:
    p = pred.astype(bool)
    t = true.astype(bool)
    inter = (p & t).sum()
    union = (p | t).sum()
    return float(inter / union) if union > 0 else 1.0 if inter == 0 else 0.0


def csi(pred: np.ndarray, true: np.ndarray) -> float:
    tp = (pred.astype(bool) & true.astype(bool)).sum()
    fp = (pred.astype(bool) & ~true.astype(bool)).sum()
    fn = (~pred.astype(bool) & true.astype(bool)).sum()
    denom = tp + fp + fn
    return float(tp / denom) if denom > 0 else 1.0


def far(pred: np.ndarray, true: np.ndarray) -> float:
    fp = (pred.astype(bool) & ~true.astype(bool)).sum()
    tp = (pred.astype(bool) & true.astype(bool)).sum()
    denom = tp + fp
    return float(fp / denom) if denom > 0 else 0.0


def run_validation(
    firms_key: str,
    checkpoint: str,
    n_steps: int = 18,
    scenario: str = "town",
    threshold: float = 0.5,
    frozen_data_root: str | None = None,
    autoregressive: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:

    firms_key = (firms_key or "").strip()
    if not firms_key:
        raise ValueError(
            "Empty FIRMS MAP key. Use: export FIRMS_KEY=\"$(tr -d '[:space:]' < firms_key.txt)\""
        )

    if scenario == "town":
        validate_start = LAHAINA_TOWN_IGNITION_UTC
    else:
        validate_start = LAHAINA_IGNITION_UTC

    frozen_msg = f" | frozen={frozen_data_root}" if frozen_data_root else " | live APIs"
    logger.info(
        f"Building Lahaina pipeline | scenario={scenario} | "
        f"{n_steps} steps @ 1h from {validate_start} UTC{frozen_msg} ..."
    )
    assembler, dataset = build_lahaina_pipeline(
        firms_map_key=firms_key,
        validate_steps=n_steps,
        scenario=scenario,
        validate_start=validate_start,
        frozen_data_root=frozen_data_root,
    )

    logger.info(f"Loading checkpoint: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    context_steps = ckpt["context_steps"]
    model = FireSpreadModel(
        in_channels=ckpt["n_channels"],
        base_features=ckpt["base_features"],
        context_steps=context_steps,
    )
    model.load_state_dict(ckpt["state_dict"])
    # Match training/val: BatchNorm running stats in checkpoints are NaN
    # (fp16 overflow during early epochs). Use batch stats, not running_mean/var.
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.eval()
    model.to(device)

    rows = []
    all_pred_masks = []
    all_true_masks = []
    fire_state: torch.Tensor | None = None

    for step in range(len(dataset)):
        x, y_true = dataset[step]
        x = x.clone()

        if autoregressive:
            if fire_state is None:
                seed = torch.zeros((64, 64), dtype=x.dtype)
                if scenario == "town":
                    # Seeding Lahainaluna Road afternoon ignition near the Bypass (Row 34:37, Col 24:27)
                    seed[34:37, 24:27] = 1.0
                else:
                    # Fallback to dataset seed if any (e.g. morning upslope)
                    dataset_seed = torch.maximum(x[CH["fire_mask_t0"]], x[CH["goes_fire_mask"]])
                    if dataset_seed.max() > 0:
                        seed = dataset_seed
                fire_state = seed

            # Drive all active fire and heat channels with cumulative state to prevent blank leakage!
            x[CH["fire_mask_t0"]] = fire_state
            x[CH["goes_fire_mask"]] = torch.maximum(x[CH["goes_fire_mask"]], fire_state)
            x[CH["goes_fire_power"]] = torch.where(fire_state > 0.5, torch.tensor(2.5, dtype=x.dtype), x[CH["goes_fire_power"]])
            x[CH["fire_age"]] = torch.where(fire_state > 0.5, x[CH["fire_age"]] + 0.1, x[CH["fire_age"]])
            x[CH["wfigs_perimeter"]] = torch.maximum(x[CH["wfigs_perimeter"]], fire_state)

        x_dev = torch.nan_to_num(
            x.unsqueeze(0).unsqueeze(0)
            .expand(-1, context_steps, -1, -1, -1)
            .contiguous()
            .to(device),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        with torch.no_grad():
            logits = model(x_dev)

        logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
        prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        pred = (prob >= threshold).astype(np.float32)
        true = y_true.squeeze().numpy()

        if autoregressive:
            pred_t = torch.from_numpy(pred)
            fire_state = (
                pred_t if fire_state is None
                else torch.maximum(fire_state, pred_t)
            )

        if step == 0:
            logger.info(
                f"  [diag] prob: min={prob.min():.4f} max={prob.max():.4f} "
                f"mean={prob.mean():.4f} | fire pixels (>0.1): {(prob > 0.1).sum()} "
                f"| true fire pixels: {(true > 0.5).sum()}"
            )

        t_label = validate_start + timedelta(hours=step + 1)
        t_str = t_label.strftime("%Y-%m-%d %H:%M UTC")
        true_ha = float(true.sum() * _HA_PER_PX)
        pred_ha = float(pred.sum() * _HA_PER_PX)

        metrics = {
            "step": step,
            "time": t_str,
            "iou": iou(pred, true),
            "csi": csi(pred, true),
            "far": far(pred, true),
            "pred_ha": pred_ha,
            "true_ha": true_ha,
            "active": true_ha > 0 or pred_ha > 0,
        }
        rows.append(metrics)
        all_pred_masks.append(pred)
        all_true_masks.append(true)

        logger.info(
            f"  t+{step + 1:02d}h ({t_str})  "
            f"IoU={metrics['iou']:.3f}  CSI={metrics['csi']:.3f}  "
            f"FAR={metrics['far']:.3f}  "
            f"pred={pred_ha:.0f} ha  true={true_ha:.0f} ha"
        )

    import pandas as pd

    df = pd.DataFrame(rows)
    tag = f"lahaina_{scenario}"
    csv_path = Path(f"results/{tag}_validation.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"\nResults saved → {csv_path}")

    active = df[df["active"]]
    logger.info("\n─── Summary ──────────────────────────────────────────")
    logger.info(f"  Mean IoU (all steps)     : {df['iou'].mean():.3f}")
    if len(active) > 0:
        logger.info(f"  Mean IoU (active only)  : {active['iou'].mean():.3f}  ({len(active)} steps)")
    else:
        logger.info("  Mean IoU (active only)  : n/a (no fire in GOES labels)")
    logger.info(f"  Final predicted area    : {df['pred_ha'].iloc[-1]:.0f} ha")
    logger.info(f"  Final true area (GOES)  : {df['true_ha'].iloc[-1]:.0f} ha")

    _plot_spread_maps(
        assembler, all_pred_masks, all_true_masks, n_steps, validate_start, scenario
    )


def _plot_spread_maps(
    assembler,
    preds: list,
    trues: list,
    n_steps: int,
    validate_start: datetime,
    scenario: str,
) -> None:
    try:
        import matplotlib.pyplot as plt

        cols = min(4, n_steps)
        nrows = (n_steps + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(cols * 4, nrows * 3.5))
        axes = np.array(axes).reshape(-1)

        lats = assembler.grid_lats
        lons = assembler.grid_lons
        extent = [lons[0], lons[-1], lats[0], lats[-1]]

        # Define the official perimeter lines from FSRI reports
        if scenario == "town":
            poly_lon = [-156.683, -156.668, -156.658, -156.658, -156.660, -156.672, -156.687, -156.687, -156.683]
            poly_lat = [20.893,   20.890,   20.878,   20.865,   20.855,   20.851,   20.865,   20.885,   20.893]
        else: # upslope
            poly_lon = [-156.663, -156.655, -156.635, -156.625, -156.635, -156.655, -156.663]
            poly_lat = [20.887,   20.910,   20.940,   20.915,   20.880,   20.870,   20.887]

        for i, (pred, true) in enumerate(zip(preds, trues)):
            ax = axes[i]
            rgb = np.zeros((*pred.shape, 3))
            rgb[true > 0.5, 2] = 1.0
            rgb[pred > 0.5, 0] = 1.0
            ax.imshow(rgb, origin="upper", extent=extent, aspect="auto")
            ax.plot(poly_lon, poly_lat, color="#ffffff", linestyle="--", linewidth=1.0, alpha=0.75)
            t_str = (validate_start + timedelta(hours=i + 1)).strftime("%H:%M")
            ax.set_title(f"t+{i + 1}h ({t_str} UTC)", fontsize=9)
            ax.tick_params(labelsize=6)

        for j in range(len(preds), len(axes)):
            axes[j].axis("off")

        fig.suptitle(
            f"Lahaina ({scenario}) — red=predicted, blue=GOES truth, magenta=overlap",
            fontsize=10,
        )
        fig.tight_layout()
        out = Path(f"results/lahaina_{scenario}_spread_maps.png")
        fig.savefig(out, dpi=150)
        logger.info(f"Spread maps saved → {out}")
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not generate plot: {exc}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--firms-key", required=True)
    p.add_argument("--checkpoint", default="checkpoints/hawaii_ft/best_model.pt")
    p.add_argument(
        "--scenario",
        choices=("town", "upslope"),
        default="town",
        help="town = AG/FSRI afternoon catastrophe; upslope = morning Lahainaluna",
    )
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument(
        "--frozen-data-root",
        default=None,
        help="Use offline cache (e.g. dataset/frozen_hawaii) — matches training weather",
    )
    p.add_argument(
        "--no-autoregressive",
        action="store_true",
        help="Do not carry predicted fire into the next step's input channels",
    )
    args = p.parse_args()

    run_validation(
        firms_key=args.firms_key,
        checkpoint=args.checkpoint,
        n_steps=args.steps,
        scenario=args.scenario,
        threshold=args.threshold,
        frozen_data_root=args.frozen_data_root,
        autoregressive=not args.no_autoregressive,
    )
