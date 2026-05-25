"""
pipeline_factory.py
Factory functions that wire up the full pipeline for each RunMode.

This is the file you edit when adding/removing data sources or changing bbox.
Everything downstream (dataset, training loop, validation, live inference)
receives the same FeatureAssembler interface.

Quick start
-----------
    from pipeline_factory import build_pipeline, build_lahaina_pipeline

    # Training pipeline (CONUS bbox, reads from static files + APIs)
    assembler, dataset = build_pipeline(
        mode=RunMode.TRAIN,
        bbox=(-122.5, 39.7, -121.8, 40.2),   # example: Camp Fire area
        events_csv="data/events/train_events.csv",
        firms_map_key="YOUR_FIRMS_KEY",
    )

    # Lahaina validation — same function, different mode
    assembler, dataset = build_lahaina_pipeline(
        firms_map_key="YOUR_FIRMS_KEY",
    )

    # Live inference — no dataset, just get a tensor
    assembler = build_live_assembler(
        bbox=current_fire_bbox,
        firms_map_key="YOUR_FIRMS_KEY",
    )
    tensor = assembler.get_tensor(datetime.utcnow())  # (N_CHANNELS, H, W)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from config import (
    BBox, GridConfig, RunMode,
    LAHAINA_BBOX, LAHAINA_IGNITION_UTC,
    LAHAINA_TOWN_IGNITION_UTC, LAHAINA_UPSLOPE_BBOX,
)
from data import (
    HRRRDataSource,
    StaticLayerSource,
    FIRMSDataSource,
    MODISNDVISource,
    GOESFDCSource,
    WFIGSPerimeterSource,
    FeatureAssembler,
)
from dataset import FireDataset


def _frozen_subdirs(frozen_data_root: str) -> dict[str, str]:
    """Canonical layout under ``dataset/frozen`` (or any root)."""
    root = Path(frozen_data_root)
    return {
        "hrrr":   str(root / "hrrr"),
        "static": str(root / "static"),
        "firms":  str(root / "firms"),
        "ndvi":   str(root / "ndvi"),
        "goes":   str(root / "goes"),
        "wfigs":  str(root / "wfigs"),
    }


# ---------------------------------------------------------------------------
def build_pipeline(
    mode: RunMode,
    bbox: Optional[BBox] = None,
    firms_map_key: str = "",
    events_csv: Optional[str] = None,
    pairs_csv: Optional[str] = None,
    horizon_hours: int = 12,
    validate_steps: int = 12,
    validate_start: Optional[datetime] = None,
    use_hawaii_fuel: bool = False,
    normalize: bool = True,
    augment: bool = False,
    static_data_dir: str = "data/static",
    ndvi_cache_dir: str = "cache/ndvi",
    spatial_size: int = 64,
    frozen_data_root: Optional[str] = None,
    ndvi_fetch_remote: bool = False,
) -> tuple[Optional[FeatureAssembler], Optional[FireDataset]]:
    """
    Build a FeatureAssembler and an optional FireDataset for the given mode.

    Returns (assembler, dataset).

    LIVE/VALIDATE: bbox is required; assembler is returned.
    TRAIN:         bbox is ignored; per-event assemblers are created lazily
                   inside FireDataset._get_assembler(bbox).  assembler=None.

    ``frozen_data_root``:
        If set, all source download caches use subfolders under this path
        (``hrrr/``, ``static/``, …) instead of ``cache/*``.  Pair with
        ``scripts/download_frozen_dataset.py`` then ``--frozen-data-root`` in
        training.  ``ndvi_fetch_remote`` should be True only while populating
        NDVI .npy files; keep False during training to read cached arrays.
    """
    def _make_sources(m: RunMode) -> list:
        if frozen_data_root:
            d = _frozen_subdirs(frozen_data_root)
            hrrr_cd = d["hrrr"]
            static_cd = d["static"]
            firms_cd = d["firms"]
            ndvi_cd = d["ndvi"]
            goes_cd = d["goes"]
            wfigs_cd = d["wfigs"]
        else:
            hrrr_cd = "cache/hrrr"
            static_cd = "cache/static"
            firms_cd = "cache/firms"
            ndvi_cd = ndvi_cache_dir
            goes_cd = "cache/goes"
            wfigs_cd = "cache/wfigs"

        return [
            HRRRDataSource(mode=m, cache_dir=hrrr_cd),
            StaticLayerSource(
                mode=m,
                data_dir=static_data_dir,
                use_hawaii_fuel=use_hawaii_fuel,
                cache_dir=static_cd,
            ),
            FIRMSDataSource(mode=m, map_key=firms_map_key, cache_dir=firms_cd),
            MODISNDVISource(
                mode=m,
                cache_dir=ndvi_cd,
                fetch_remote=ndvi_fetch_remote,
            ),
            GOESFDCSource(mode=m, cache_dir=goes_cd),
            WFIGSPerimeterSource(mode=m, cache_dir=wfigs_cd),
        ]

    if mode == RunMode.TRAIN:
        # No single assembler — each event uses its own bbox via _get_assembler()
        dataset = FireDataset(
            assembler=None,
            mode=mode,
            pairs_csv=pairs_csv,
            events_csv=events_csv,
            firms_map_key=firms_map_key,
            static_data_dir=static_data_dir,
            normalize=normalize,
            horizon_hours=horizon_hours,
            augment=augment,
            spatial_size=spatial_size,
            frozen_data_root=frozen_data_root,
            ndvi_fetch_remote=ndvi_fetch_remote,
        )
        return None, dataset

    # VALIDATE / LIVE — single fixed bbox
    if bbox is None:
        raise ValueError("bbox is required for VALIDATE and LIVE modes.")

    assembler = FeatureAssembler(
        sources=_make_sources(mode),
        mode=mode,
        bbox=bbox,
        normalize=normalize,
    )

    if mode == RunMode.LIVE:
        return assembler, None

    # VALIDATE
    dataset = FireDataset(
        assembler=assembler,
        mode=mode,
        events_csv=events_csv,
        horizon_hours=horizon_hours,
        validate_start=validate_start or LAHAINA_IGNITION_UTC,
        validate_steps=validate_steps,
        augment=augment,
    )
    return assembler, dataset


# ---------------------------------------------------------------------------
def build_lahaina_pipeline(
    firms_map_key: str,
    validate_steps: int = 12,
    scenario: str = "town",
    **kwargs,
) -> tuple[FeatureAssembler, FireDataset]:
    """
    Convenience wrapper for the Lahaina Aug 8–9 2023 validation scenario.

    scenario:
      ``town``    — HI AG investigation window (14:55 HST Aug 8 → 08:30 HST Aug 9)
      ``upslope`` — morning Lahainaluna brush fire (~06:30 HST Aug 8)
    """
    if scenario == "upslope":
        bbox = LAHAINA_UPSLOPE_BBOX
        start = LAHAINA_IGNITION_UTC
    else:
        bbox = LAHAINA_BBOX
        start = LAHAINA_TOWN_IGNITION_UTC

    assembler, dataset = build_pipeline(
        mode=RunMode.VALIDATE,
        bbox=bbox,
        firms_map_key=firms_map_key,
        use_hawaii_fuel=True,
        validate_start=kwargs.pop("validate_start", start),
        validate_steps=validate_steps,
        **kwargs,
    )
    return assembler, dataset


# ---------------------------------------------------------------------------
def build_live_assembler(
    bbox: BBox,
    firms_map_key: str,
    **kwargs,
) -> FeatureAssembler:
    """
    Return a ready-to-use FeatureAssembler for live inference.
    Call assembler.get_tensor(datetime.utcnow()) to get the current tensor.
    """
    assembler, _ = build_pipeline(
        mode=RunMode.LIVE,
        bbox=bbox,
        firms_map_key=firms_map_key,
        **kwargs,
    )
    return assembler