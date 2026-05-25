"""
dataset.py
FireDataset — PyTorch Dataset wrapping FeatureAssembler.

Each sample is  (x, y)  where:
  x : (N_CHANNELS, H, W) float32 — feature tensor at time t0
  y : (1, H, W)          float32 — binary spread mask at t_label
                                    (1 = fire detected, 0 = no fire)

In LIVE mode, only x is returned (no ground-truth label exists yet).

--- GOES pairs CSV (preferred, from build_goes_pairs.py) ---
  fire_id, bbox_w, bbox_s, bbox_e, bbox_n, start_utc, end_utc, gap_minutes, ...
  Each row is ONE training sample.  start_utc=t0, end_utc=t_label.
  Label is extracted from the goes_fire_mask channel at t_label.
  Pass this path as `pairs_csv`.

--- Legacy events CSV (one row per fire event) ---
  fire_id, bbox_w, bbox_s, bbox_e, bbox_n, start_utc, end_utc
  Column aliases: min_lon/lat/max_lon/lat, ignition_time, end_time.
  Generates strided (t, t+horizon_h) samples over the burn window.
  Pass this path as `events_csv`.

In TRAIN mode each sample carries its own bbox and gets a dedicated
FeatureAssembler created lazily and cached for re-use within the worker.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import (
    BBox, GridConfig, RunMode,
    LAHAINA_BBOX, LAHAINA_IGNITION_UTC,
    CH, CHANNEL_STATS, is_hawaii_bbox,
)
from data.assembler import FeatureAssembler

logger = logging.getLogger(__name__)


class FireDataset(Dataset):
    """
    Wraps FeatureAssembler to produce (x, y) PyTorch tensors.

    TRAIN mode
    ----------
    Each event in `events_csv` has its own bbox — a FeatureAssembler is
    created lazily per unique bbox and cached within the worker process.
    Requires `firms_map_key`.

    VALIDATE mode (Lahaina replay)
    ------------------------------
    Produces `validate_steps` hourly samples starting from `validate_start`.
    Default covers Aug 8 2023 06:30–18:30 HST (12 h of fire spread).

    LIVE mode
    ---------
    Returns a single x tensor (no y).  Use `assembler.get_tensor(datetime.utcnow())`.
    """

    def __init__(
        self,
        assembler: Optional[FeatureAssembler],
        mode: RunMode,
        events_csv: Optional[str] = None,
        pairs_csv: Optional[str] = None,
        firms_map_key: Optional[str] = None,
        static_data_dir: str = "data/static",
        normalize: bool = True,
        horizon_hours: int = 1,
        sample_stride_hours: int = 1,
        validate_start: datetime = LAHAINA_IGNITION_UTC,
        validate_steps: int = 12,
        augment: bool = False,
        spatial_size: int = 64,
        frozen_data_root: Optional[str] = None,
        ndvi_fetch_remote: bool = False,
    ):
        self.assembler       = assembler   # fixed assembler for VALIDATE/LIVE
        self.mode            = mode
        self.spatial_size    = spatial_size
        self.horizon         = horizon_hours
        self.augment         = augment and (mode == RunMode.TRAIN)
        self._firms_map_key  = firms_map_key
        self._static_dir     = static_data_dir
        self._normalize      = normalize
        self._frozen_root     = frozen_data_root
        self._ndvi_remote    = ndvi_fetch_remote
        self._assemblers: dict[BBox, FeatureAssembler] = {}

        if mode == RunMode.TRAIN:
            if pairs_csv is None and events_csv is None:
                raise ValueError("pairs_csv or events_csv is required for TRAIN mode.")
            if firms_map_key is None:
                raise ValueError("firms_map_key is required for TRAIN mode.")
            if pairs_csv is not None:
                self.samples = self._build_pairs_samples(pairs_csv)
                self._label_channel = "goes_fire_mask"
            else:
                self.samples = self._build_train_samples(
                    events_csv, sample_stride_hours, horizon_hours
                )
                self._label_channel = "fire_mask_t0"

        elif mode == RunMode.VALIDATE:
            self.samples = self._build_validate_samples(validate_start, validate_steps)
            # Training used goes_fire_mask (from pairs_csv). Match it here so
            # the validation target is consistent with what the model learned.
            self._label_channel = "goes_fire_mask"

        else:  # LIVE
            self.samples = [(datetime.utcnow(), None)]
            self._label_channel = "fire_mask_t0"

        logger.info(
            f"FireDataset | mode={mode.value} | "
            f"samples={len(self.samples)} | horizon={horizon_hours}h"
        )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> Union[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:

        sample = self.samples[idx]
        if len(sample) == 3:
            t_input, t_label, bbox = sample
            assembler = self._get_assembler(bbox)
        else:
            t_input, t_label = sample
            assembler = self.assembler

        x = assembler.get_tensor(t_input)

        if t_label is None:
            return x   # LIVE mode — no label

        y_full = assembler.get_tensor(t_label)

        # Extract the label channel and de-normalise to {0, 1}
        ch = self._label_channel
        y = y_full[CH[ch]:CH[ch] + 1, :, :]          # (1, H, W)
        mean, std = CHANNEL_STATS[ch]
        y_denorm = y * std + mean
        y = (y_denorm > 0.5).float()

        if self.augment:
            x, y = self._augment(x, y)

        x, y = self._resize(x, y, self.spatial_size)
        return x, y

    def _resize(
        self, x: torch.Tensor, y: torch.Tensor, size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resize (C,H,W) tensors to (C,size,size) so batches can be stacked."""
        import torch.nn.functional as F
        if x.shape[-2] == size and x.shape[-1] == size:
            return x, y
        x = F.interpolate(x.unsqueeze(0), size=(size, size), mode="bilinear",
                          align_corners=False).squeeze(0)
        y = F.interpolate(y.unsqueeze(0), size=(size, size), mode="nearest"
                          ).squeeze(0)
        return x, y

    # ------------------------------------------------------------------
    def _get_assembler(self, bbox: BBox) -> FeatureAssembler:
        """Return (or lazily create) an assembler for the given bbox."""
        if bbox not in self._assemblers:
            from pipeline_factory import build_pipeline
            asm, _ = build_pipeline(
                mode           = RunMode.LIVE,
                bbox           = bbox,
                firms_map_key  = self._firms_map_key,
                normalize      = self._normalize,
                static_data_dir= self._static_dir,
                frozen_data_root=self._frozen_root,
                ndvi_fetch_remote=self._ndvi_remote,
                use_hawaii_fuel=is_hawaii_bbox(bbox),
            )
            self._assemblers[bbox] = asm
        return self._assemblers[bbox]

    # ------------------------------------------------------------------
    @staticmethod
    def _build_pairs_samples(
        pairs_csv: str,
    ) -> list[tuple[datetime, datetime, BBox]]:
        """
        Read a GOES/VIIRS pairs CSV (from build_goes_pairs.py or
        build_viirs_pairs.py) and return one (t0, t_label, bbox) triple
        per row.  No striding — each row is already a complete sample.

        Required columns: bbox_w, bbox_s, bbox_e, bbox_n, start_utc, end_utc
        """
        df = pd.read_csv(pairs_csv)
        samples: list[tuple[datetime, datetime, BBox]] = []

        for _, row in df.iterrows():
            try:
                t0 = datetime.fromisoformat(
                    str(row["start_utc"]).replace("Z", "+00:00")
                ).replace(tzinfo=None)
                t_lbl = datetime.fromisoformat(
                    str(row["end_utc"]).replace("Z", "+00:00")
                ).replace(tzinfo=None)
            except Exception as exc:
                logger.warning(f"Skipping row {row.get('fire_id', '?')}: bad time: {exc}")
                continue

            bbox = (
                float(row["bbox_w"]), float(row["bbox_s"]),
                float(row["bbox_e"]), float(row["bbox_n"]),
            )
            samples.append((t0, t_lbl, bbox))

        logger.info(f"Built {len(samples)} samples from GOES/VIIRS pairs CSV ({pairs_csv})")
        return samples

    # ------------------------------------------------------------------
    @staticmethod
    def _build_train_samples(
        events_csv: str, stride_h: int, horizon_h: int
    ) -> list[tuple[datetime, Optional[datetime], BBox]]:
        """
        Parse events CSV → list of (t_input, t_label, bbox) triples.

        Accepts column aliases:
          start_utc / ignition_time  → ignition timestamp
          end_utc   / end_time       → fire end timestamp (optional)
          bbox_w/s/e/n or min_lon/lat/max_lon/lat → bounding box
        """
        df = pd.read_csv(events_csv)
        df = df.rename(columns={
            "start_utc":  "ignition_time",
            "end_utc":    "end_time",
            "bbox_w":     "min_lon",
            "bbox_s":     "min_lat",
            "bbox_e":     "max_lon",
            "bbox_n":     "max_lat",
        })
        required = {"min_lon", "min_lat", "max_lon", "max_lat", "ignition_time"}
        if not required.issubset(df.columns):
            raise ValueError(f"events_csv missing columns: {required - set(df.columns)}")

        samples: list[tuple[datetime, Optional[datetime], BBox]] = []
        for _, row in df.iterrows():
            bbox = (
                float(row["min_lon"]), float(row["min_lat"]),
                float(row["max_lon"]), float(row["max_lat"]),
            )
            try:
                t_start = datetime.fromisoformat(
                    str(row["ignition_time"]).replace("Z", "+00:00")
                ).replace(tzinfo=None)
            except Exception as exc:
                logger.warning(f"Skipping row {row.get('fire_id', '?')}: bad ignition_time: {exc}")
                continue

            end_raw = row.get("end_time", "")
            has_end = (
                end_raw is not None
                and str(end_raw).strip() not in ("", "nan", "NaT", "None")
            )

            if has_end:
                try:
                    t_end = datetime.fromisoformat(
                        str(end_raw).replace("Z", "+00:00")
                    ).replace(tzinfo=None)
                    t = t_start
                    while t + timedelta(hours=horizon_h) <= t_end:
                        samples.append((t, t + timedelta(hours=horizon_h), bbox))
                        t += timedelta(hours=stride_h)
                    continue
                except Exception:
                    pass

            # No end time — one sample per event (ignition → ignition + horizon)
            samples.append((t_start, t_start + timedelta(hours=horizon_h), bbox))

        logger.info(
            f"Built {len(samples)} samples from {len(df)} events "
            f"(stride={stride_h}h)"
        )
        return samples

    @staticmethod
    def _build_validate_samples(
        start: datetime, n_steps: int
    ) -> list[tuple[datetime, Optional[datetime]]]:
        """Build hourly (t, t+1h) pairs for the Lahaina event replay."""
        return [
            (start + timedelta(hours=i), start + timedelta(hours=i + 1))
            for i in range(n_steps)
        ]

    # ------------------------------------------------------------------
    @staticmethod
    def _augment(
        x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Horizontal flip augmentation — ONLY.

        Do NOT apply random rotation here: wind direction channels (wind_u,
        wind_v at indices 0 and 1) are vector components.  A naive spatial
        rotation would invalidate them unless we also rotate the vectors.
        A horizontal flip only negates wind_u (east–west component), which
        is straightforward to correct.
        """
        if torch.rand(1).item() > 0.5:
            x = torch.flip(x, dims=[-1])         # flip W dimension
            y = torch.flip(y, dims=[-1])
            x[CH["wind_u"]] = -x[CH["wind_u"]]   # u negated under LR flip
        return x, y
