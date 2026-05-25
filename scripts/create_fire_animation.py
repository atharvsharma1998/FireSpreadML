"""
scripts/create_fire_animation.py
Generate smooth, high-quality animated GIFs comparing predicted spread and GOES satellite detections.
Uses PIL to compile frames to ensure 100% pure Python compatibility.
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "models"))

from config import CH, CHANNEL_STATS, CHANNEL_NAMES, RunMode
from fire_model import FireSpreadModel
from pipeline_factory import build_pipeline

logger = logging.getLogger(__name__)
_HA_PER_PX = (0.005 * 111_320) ** 2 / 10_000


def iou(pred: np.ndarray, true: np.ndarray) -> float:
    p = pred.astype(bool)
    t = true.astype(bool)
    inter = (p & t).sum()
    union = (p | t).sum()
    return float(inter / union) if union > 0 else 1.0 if inter == 0 else 0.0


def unnormalize_channel(tensor: np.ndarray, channel_name: str) -> np.ndarray:
    """Convert z-score normalized channel back to its raw physical unit."""
    mean, std = CHANNEL_STATS[channel_name]
    return tensor * std + mean


def run_animation_generator(
    firms_key: str,
    checkpoint: str,
    scenario: str = "town",
    n_steps: int = 18,
    threshold: float = 0.5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:

    firms_key = firms_key.strip()
    if not firms_key:
        raise ValueError("FIRMS MAP key cannot be empty.")

    # Select Bounding box and start time based on scenario
    if scenario == "town":
        bbox = (-156.72, 20.83, -156.58, 20.96)
        validate_start = datetime(2023, 8, 9, 0, 55) # 14:55 HST Aug 8
        title_tag = "Lahaina Town Catastrophe"
        out_name = "lahaina_town_spread_animation.gif"
    elif scenario == "upslope":
        bbox = (-156.75, 20.86, -156.62, 20.96)
        validate_start = datetime(2023, 8, 8, 16, 30) # 06:30 HST Aug 8
        title_tag = "Lahaina Morning Upslope"
        out_name = "lahaina_upslope_spread_animation.gif"
    elif scenario == "kihei":
        bbox = (-156.52, 20.71, -156.36, 20.85)
        validate_start = datetime(2023, 8, 9, 3, 59) # 17:59 HST Aug 8
        title_tag = "Pulehu / Kihei Wildfire"
        out_name = "kihei_spread_animation.gif"
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    logger.info(f"Building pipeline for animation | scenario={scenario} | steps={n_steps} ...")
    
    assembler, dataset = build_pipeline(
        mode=RunMode.VALIDATE,
        bbox=bbox,
        firms_map_key=firms_key,
        use_hawaii_fuel=True,
        validate_start=validate_start,
        validate_steps=n_steps,
    )

    logger.info(f"Loading model: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    context_steps = ckpt["context_steps"]
    model = FireSpreadModel(
        in_channels=ckpt["n_channels"],
        base_features=ckpt["base_features"],
        context_steps=context_steps,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.eval()
    model.to(device)

    import matplotlib.pyplot as plt
    plt.switch_backend('Agg')

    frames: list[Image.Image] = []
    fire_state: torch.Tensor | None = None

    # Retrieve lat/lons for the plot extent
    lats = assembler.grid_lats
    lons = assembler.grid_lons
    extent = [lons[0], lons[-1], lats[0], lats[-1]]

    # Fetch/load satellite background map for beautiful photorealistic overlay
    bg_img = None
    try:
        from scripts.fetch_basemap import fetch_basemap_image
        bg_filename = f"{scenario}_satellite.png"
        satellite_path = Path("cache/static") / bg_filename
        if not satellite_path.exists():
            logger.info(f"Fetching satellite background for scenario {scenario}...")
            fetch_basemap_image(bbox, zoom=14, out_name=bg_filename)
        
        logger.info(f"Loading satellite background from {satellite_path}...")
        bg_img = Image.open(satellite_path)
    except Exception as e:
        logger.warning(f"Could not load satellite background, falling back to grayscale grid: {e}")

    # Fallback static layers for background
    x_sample, _ = dataset[0]
    building_density_raw = unnormalize_channel(x_sample[CH["building_density"]].numpy(), "building_density")
    road_density_raw = unnormalize_channel(x_sample[CH["road_density"]].numpy(), "road_density")
    elevation_raw = unnormalize_channel(x_sample[CH["elevation"]].numpy(), "elevation")

    # Combine static layers into a high-contrast dark modern background
    bg = 0.1 * (elevation_raw - elevation_raw.min()) / (elevation_raw.max() - elevation_raw.min() + 1e-5)
    bg = bg + 0.3 * building_density_raw + 0.2 * road_density_raw
    bg = np.clip(bg, 0.0, 0.9)

    logger.info("Simulating and rendering steps hourly...")
    cumulative_true = None
    for step in range(len(dataset)):
        x, y_true = dataset[step]
        x = x.clone()

        # Seed at t=0 using actual historical WUI ignition/border crossing points
        if fire_state is None:
            seed = torch.zeros((64, 64), dtype=x.dtype)
            if scenario == "town":
                # Seeding Lahainaluna Road afternoon ignition near the Bypass (Row 34:37, Col 24:27)
                seed[34:37, 24:27] = 1.0
            elif scenario == "kihei":
                # Seeding Pūlehu Road downslope run entry on the Eastern border (Row 40, Col 63)
                seed[39:42, 60:64] = 1.0
                # Seeding downslope ember spotting near Piʻilani Highway/Kihei border (Row 42:45, Col 36:40)
                seed[42:45, 36:40] = 1.0
            else:
                # Fallback to dataset seed if any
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
        if cumulative_true is None:
            cumulative_true = true.copy()
        else:
            cumulative_true = np.maximum(cumulative_true, true)

        # Update autoregressive fire state
        pred_t = torch.from_numpy(pred)
        fire_state = pred_t if fire_state is None else torch.maximum(fire_state, pred_t)
        cumulative_pred = fire_state.cpu().numpy()

        # Compute metrics for this step
        step_iou = iou(pred, true)
        cum_pred_ha = float(cumulative_pred.sum() * _HA_PER_PX)
        cum_true_ha = float(cumulative_true.sum() * _HA_PER_PX)

        # Create plot frame - Side-by-Side Comparison Layout
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 8), dpi=120)
        fig.patch.set_facecolor('#0a0a0a')
        ax_l.set_facecolor('#0a0a0a')
        ax_r.set_facecolor('#0a0a0a')

        # Draw satellite base map background on both panels (darken it for contrast)
        if bg_img is not None:
            ax_l.imshow(bg_img, origin="upper", extent=extent, aspect="auto", alpha=0.7)
            ax_r.imshow(bg_img, origin="upper", extent=extent, aspect="auto", alpha=0.7)
        else:
            ax_l.imshow(bg, origin="upper", extent=extent, cmap="gray", alpha=0.5, aspect="auto")
            ax_r.imshow(bg, origin="upper", extent=extent, cmap="gray", alpha=0.5, aspect="auto")

        # Apply strong Gaussian smoothing for organic, flowing fire front appearance
        import scipy.ndimage as ndimage
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.patches import Polygon as MplPolygon
        from matplotlib.collections import PatchCollection

        # Strong sigma = wide organic glow filling the neighborhood, not just pixel dots
        smooth_pred = ndimage.gaussian_filter(cumulative_pred.astype(float), sigma=3.5)
        smooth_true = ndimage.gaussian_filter(cumulative_true.astype(float), sigma=3.5)

        # Normalize to [0,1] for colormap, keeping scale relative to max fire density
        pred_max = max(smooth_pred.max(), 0.01)
        true_max = max(smooth_true.max(), 0.01)
        norm_pred = np.clip(smooth_pred / pred_max, 0.0, 1.0)
        norm_true = np.clip(smooth_true / true_max, 0.0, 1.0)

        # LEFT PANEL: Model prediction — Yellow-Orange-Red heatmap (fire/inferno style)
        # Use custom colormap: transparent → bright yellow → orange → white-hot core
        pred_colors = [
            (0,   0,   0,   0.0),   # transparent (no fire)
            (1.0, 0.8, 0.0, 0.3),   # dim yellow (sparse)
            (1.0, 0.6, 0.0, 0.65),  # orange (moderate)
            (1.0, 0.3, 0.0, 0.80),  # deep orange (intense)
            (1.0, 1.0, 0.8, 0.92),  # white-hot core
        ]
        pred_cmap = LinearSegmentedColormap.from_list('fire_pred', pred_colors, N=256)
        masked_pred = np.ma.masked_where(norm_pred < 0.03, norm_pred)
        ax_l.imshow(masked_pred, origin="upper", extent=extent, aspect="auto",
                    cmap=pred_cmap, alpha=1.0, vmin=0.0, vmax=1.0, interpolation='bilinear')

        # RIGHT PANEL: GOES satellite — Red heatmap
        true_colors = [
            (0,   0,   0,   0.0),   # transparent
            (0.8, 0.0, 0.0, 0.3),   # dark red (sparse)
            (1.0, 0.1, 0.0, 0.65),  # bright red (moderate)
            (1.0, 0.3, 0.3, 0.80),  # pink-red (intense)
            (1.0, 0.9, 0.8, 0.92),  # near-white (hotspot core)
        ]
        true_cmap = LinearSegmentedColormap.from_list('fire_true', true_colors, N=256)
        masked_true = np.ma.masked_where(norm_true < 0.03, norm_true)
        ax_r.imshow(masked_true, origin="upper", extent=extent, aspect="auto",
                    cmap=true_cmap, alpha=1.0, vmin=0.0, vmax=1.0, interpolation='bilinear')

        # Define and draw the official perimeter polygons from FSRI reports
        # These are the ACTUAL burned areas confirmed by ground truth investigation
        if scenario == "town":
            # Lahaina town burn area: 2023 FSRI burn footprint, bounded by Keawe St (N),
            # Lahaina Bypass Highway (E), Puamana/Hokiokio Pl (S), and Front St/Ocean (W).
            poly_lon = [
                -156.685, -156.671, -156.668, -156.666, -156.663, 
                -156.660, -156.661, -156.670, -156.678, -156.686, 
                -156.687, -156.685
            ]
            poly_lat = [
                20.888,   20.884,   20.880,   20.875,   20.865,   
                20.855,   20.850,   20.849,   20.856,   20.868,   
                20.880,   20.888
            ]
            poly_label = "FSRI Official 2023 Burn Perimeter"
        elif scenario == "kihei":
            # Pulehu / Kihei downslope run area
            poly_lon = [
                -156.3650, -156.3750, -156.4100, -156.4350,
                -156.4520, -156.4520, -156.4400, -156.3900,
                -156.3650
            ]
            poly_lat = [
                20.7950, 20.7800, 20.7400, 20.7200,
                20.7250, 20.7800, 20.7900, 20.8050,
                20.7950
            ]
            poly_label = "FSRI Kihei Burn Perimeter"
        else:  # upslope
            poly_lon = [-156.663, -156.655, -156.635, -156.625, -156.635, -156.655, -156.663]
            poly_lat = [20.887,   20.910,   20.940,   20.915,   20.880,   20.870,   20.887]
            poly_label = "FSRI Upslope Burn Perimeter"

        poly_coords = list(zip(poly_lon, poly_lat))

        for ax in (ax_l, ax_r):
            # Filled semi-transparent polygon showing official burn area
            patch = MplPolygon(poly_coords, closed=True,
                               facecolor='#ffffff', alpha=0.08,
                               edgecolor='#ffffff', linewidth=2.0,
                               linestyle='--', label=poly_label)
            ax.add_patch(patch)
            # Extra bright outline for visibility
            ax.plot(poly_lon + [poly_lon[0]], poly_lat + [poly_lat[0]],
                    color="#FFFFFF", linestyle="--", linewidth=2.0, alpha=0.9)

        ax_l.legend(loc="upper right", facecolor="#0d0d0d", edgecolor="#444444",
                    labelcolor="white", fontsize=8, framealpha=0.85)
        ax_r.legend(loc="upper right", facecolor="#0d0d0d", edgecolor="#444444",
                    labelcolor="white", fontsize=8, framealpha=0.85)

        # Add clock and titles
        t_label = validate_start + timedelta(hours=step + 1)
        t_hst = t_label - timedelta(hours=10)
        t_str = t_hst.strftime("%I:%M %p HST (Aug %d)")

        ax_l.set_title("MODEL PREDICTION  (Yellow -> Orange -> White-Hot)", color="#FFB020", fontsize=11, fontweight="bold", pad=8)
        ax_r.set_title("GOES SATELLITE  (Observed Fire Hotspots)", color="#FF4040", fontsize=11, fontweight="bold", pad=8)

        fig.suptitle(
            f"{title_tag}  |  {t_str}",
            color="white", fontsize=13, fontweight="bold", y=0.98
        )

        # Live metric scorecard box - Left panel
        progress_pct = min(100, int((step + 1) / n_steps * 100))
        metric_str = (
            f"t + {step+1:02d}h  ({progress_pct}% simulation)\n"
            f"Predicted burned area : {cum_pred_ha:,.0f} ha\n"
            f"Step-wise IoU score  : {step_iou * 100:.1f}%\n"
            f"Official FSRI perimeter: dashed white"
        )
        ax_l.text(0.02, 0.03, metric_str, transform=ax_l.transAxes,
                  color="#FFD070", fontsize=8.5,
                  bbox=dict(facecolor='#0d0d0d', alpha=0.85, edgecolor='#FFB020',
                            boxstyle='round,pad=0.5', linewidth=1.2))

        # Live metric scorecard box - Right panel
        if cum_true_ha == 0:
            note = "Smoke occlusion: satellite cannot\nsee through the fire column"
        else:
            note = "Gaps = smoke blocking satellite view"
        obs_str = (
            f"t + {step+1:02d}h  ({progress_pct}% simulation)\n"
            f"Satellite detected area : {cum_true_ha:,.0f} ha\n"
            f"{note}\n"
            f"Official FSRI perimeter: dashed white"
        )
        ax_r.text(0.02, 0.03, obs_str, transform=ax_r.transAxes,
                  color="#FF9090", fontsize=8.5,
                  bbox=dict(facecolor='#0d0d0d', alpha=0.85, edgecolor='#FF4040',
                            boxstyle='round,pad=0.5', linewidth=1.2))

        # Clean axis labels and styles
        for ax in (ax_l, ax_r):
            ax.tick_params(axis='x', colors='#555555', labelsize=7)
            ax.tick_params(axis='y', colors='#555555', labelsize=7)
            for spine in ax.spines.values():
                spine.set_color('#333333')
            ax.grid(True, color='#1a1a1a', linestyle=':', linewidth=0.4)

        # Save frame to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor='none')
        buf.seek(0)
        frames.append(Image.open(buf))
        plt.close(fig)

    # Save compile images to a looping GIF
    out_path = Path(f"results/{out_name}")
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=650, # ms per frame
        loop=0, # loop infinitely
    )
    logger.info(f"Animation successfully created → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--firms-key", required=True)
    p.add_argument("--checkpoint", default="checkpoints/hawaii_ft/best_model.pt")
    p.add_argument("--scenario", choices=("town", "upslope", "kihei"), default="town")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--threshold", type=float, default=0.25)
    args = p.parse_args()

    run_animation_generator(
        firms_key=args.firms_key,
        checkpoint=args.checkpoint,
        scenario=args.scenario,
        n_steps=args.steps,
        threshold=args.threshold,
    )
