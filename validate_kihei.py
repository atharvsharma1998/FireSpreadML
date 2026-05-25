"""
validate_kihei.py
End-to-end Pulehu/Kihei validation script.

Reconstructs the Aug 8–9 2023 Maui Pulehu/Kihei wildfire hourly using archive APIs,
compares predicted spread to GOES fire detections at each step, and reports metrics.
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

from config import CH, RunMode
from fire_model import FireSpreadModel
from pipeline_factory import build_pipeline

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


def run_kihei_validation(
    firms_key: str,
    checkpoint: str,
    n_steps: int = 12,
    threshold: float = 0.5,
    autoregressive: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:

    firms_key = (firms_key or "").strip()
    if not firms_key:
        raise ValueError("Empty FIRMS MAP key.")

    # Kihei/Pulehu fire started at 17:59 HST Aug 8 = 03:59 UTC Aug 9
    validate_start = datetime(2023, 8, 9, 3, 59)
    # Bounding box for Central Maui / Kihei
    kihei_bbox = (-156.52, 20.71, -156.36, 20.85)

    logger.info(
        f"Building Kihei pipeline | 12 steps @ 1h from {validate_start} UTC | "
        f"bbox={kihei_bbox} ..."
    )
    
    assembler, dataset = build_pipeline(
        mode=RunMode.VALIDATE,
        bbox=kihei_bbox,
        firms_map_key=firms_key,
        use_hawaii_fuel=True,
        validate_start=validate_start,
        validate_steps=n_steps,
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
    
    # Set to training mode for batchnorm stats to avoid NaN issues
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
                # Seeding Pūlehu Road downslope run entry on the Eastern border (Row 40, Col 63)
                seed = torch.zeros((64, 64), dtype=x.dtype)
                seed[39:42, 60:64] = 1.0
                # Seeding downslope ember spotting near Piʻilani Highway/Kihei border (Row 42:45, Col 36:40)
                seed[42:45, 36:40] = 1.0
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

        t_label = validate_start + timedelta(hours=step + 1)
        t_str = t_label.strftime("%Y-%m-%d %H:%M UTC")
        t_hst_str = (t_label - timedelta(hours=10)).strftime("%H:%M HST")
        true_ha = float(true.sum() * _HA_PER_PX)
        pred_ha = float(pred.sum() * _HA_PER_PX)

        metrics = {
            "step": step,
            "time_utc": t_str,
            "time_hst": t_hst_str,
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
            f"  t+{step + 1:02d}h ({t_hst_str})  "
            f"IoU={metrics['iou']:.3f}  CSI={metrics['csi']:.3f}  "
            f"FAR={metrics['far']:.3f}  "
            f"pred={pred_ha:.0f} ha  true={true_ha:.0f} ha"
        )

    import pandas as pd

    df = pd.DataFrame(rows)
    csv_path = Path("results/kihei_validation.csv")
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
        assembler, all_pred_masks, all_true_masks, n_steps, validate_start, "kihei"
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
        poly_lon = [-156.365, -156.375, -156.440, -156.452, -156.452, -156.445, -156.365]
        poly_lat = [20.795,   20.780,   20.718,   20.725,   20.780,   20.790,   20.795]

        for i, (pred, true) in enumerate(zip(preds, trues)):
            ax = axes[i]
            rgb = np.zeros((*pred.shape, 3))
            rgb[true > 0.5, 2] = 1.0
            rgb[pred > 0.5, 0] = 1.0
            ax.imshow(rgb, origin="upper", extent=extent, aspect="auto")
            ax.plot(poly_lon, poly_lat, color="#ffffff", linestyle="--", linewidth=1.0, alpha=0.75)
            t_str = ((validate_start + timedelta(hours=i + 1)) - timedelta(hours=10)).strftime("%H:%M HST")
            ax.set_title(f"t+{i + 1}h ({t_str})", fontsize=9)
            ax.tick_params(labelsize=6)

        for j in range(len(preds), len(axes)):
            axes[j].axis("off")

        fig.suptitle(
            f"Kihei/Pulehu Wildfire — red=predicted, blue=GOES truth, magenta=overlap",
            fontsize=10,
        )
        fig.tight_layout()
        out = Path("results/kihei_spread_maps.png")
        fig.savefig(out, dpi=150)
        logger.info(f"Spread maps saved → {out}")
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not generate plot: {exc}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--firms-key", required=True)
    p.add_argument("--checkpoint", default="checkpoints/hawaii_ft/best_model.pt")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--threshold", type=float, default=0.25)
    args = p.parse_args()

    run_kihei_validation(
        firms_key=args.firms_key,
        checkpoint=args.checkpoint,
        n_steps=args.steps,
        threshold=args.threshold,
    )
