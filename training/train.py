"""
training/train.py
Training loop for FireSpreadModel.

Features:
  - Mixed precision (torch.amp) for faster training on NVIDIA GPUs
  - Physics weight ramp: γ increases linearly from 0 → target over N epochs
  - Early stopping on validation IoU
  - TensorBoard logging of all loss components and metrics
  - Automatic checkpoint saving (best + last)
  - Gradient clipping to prevent LSTM exploding gradients

Usage:
    python training/train.py \\
        --firms-key YOUR_KEY \\
        --pairs-csv     data/events/goes_pairs_train.csv \\
        --val-pairs-csv data/events/goes_pairs_val.csv \\
        --epochs 50 \\
        --batch-size 4 \\
        --lr 3e-4 \\
        --checkpoint-dir checkpoints/
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

# Make project root and models/ importable when run as python training/train.py
_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "models"))

import math

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from config import RunMode, N_CHANNELS
from fire_model import FireSpreadModel
from loss import FireSpreadLoss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _add_file_logger(log_path: str) -> None:
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S"
    ))
    logging.getLogger().addHandler(fh)
    logger.info(f"Logging to file: {log_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    probs:     np.ndarray,   # (H, W) float [0,1]
    targets:   np.ndarray,   # (H, W) binary
    threshold: float = 0.5,
) -> dict[str, float]:
    pred = (probs >= threshold).astype(bool)
    true = targets.astype(bool)

    tp = (pred & true).sum()
    fp = (pred & ~true).sum()
    fn = (~pred & true).sum()
    tn = (~pred & ~true).sum()

    iou  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    csi  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0   # same as IoU
    far  = fp / (tp + fp)      if (tp + fp) > 0      else 0.0
    pod  = tp / (tp + fn)      if (tp + fn) > 0      else 1.0    # recall
    prec = tp / (tp + fp)      if (tp + fp) > 0      else 1.0

    return {
        "iou":  float(iou),
        "csi":  float(csi),
        "far":  float(far),
        "pod":  float(pod),
        "prec": float(prec),
        "f1":   2 * float(prec) * float(pod) / (float(prec) + float(pod) + 1e-8),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sequence collation
# ─────────────────────────────────────────────────────────────────────────────

def make_sequence_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    context_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Collate individual (x, y) samples into a sequence batch.

    The Dataset returns single time-step (x, y) pairs. Here we stack
    `context_steps` consecutive x frames per sample to create
    (B, T, C, H, W) sequences for the ConvLSTM.

    For simplicity in the default training loop, we use the same x
    duplicated T times (single-timestep warm-start). Multi-step sequence
    training requires a SequenceFireDataset (future extension).

    Args:
        batch:         List of (x, y) tuples.
        context_steps: Number of time steps T.

    Returns:
        x_seq: (B, T, C, H, W)
        y:     (B, 1, H, W)
    """
    # DataLoader already collated: batch = (x_batch, y_batch)
    x_stack, y_stack = batch   # (B, C, H, W), (B, 1, H, W)

    # Expand to sequence: duplicate the same frame T times
    x_seq = x_stack.unsqueeze(1).expand(-1, context_steps, -1, -1, -1)
    return x_seq.contiguous(), y_stack


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:

    def __init__(
        self,
        model:           FireSpreadModel,
        criterion:       FireSpreadLoss,
        train_loader:    DataLoader,
        val_loader:      DataLoader,
        optimizer:       AdamW,
        scheduler:       CosineAnnealingLR,
        device:          torch.device,
        checkpoint_dir:  str = "checkpoints",
        context_steps:   int = 6,
        physics_ramp_epochs: int = 10,
        physics_max_weight:  float = 0.3,
        clip_grad_norm:  float = 1.0,
        use_amp:         bool = True,
        patience:        int = 10,
    ):
        self.model           = model
        self.criterion       = criterion
        self.train_loader    = train_loader
        self.val_loader      = val_loader
        self.optimizer       = optimizer
        self.scheduler       = scheduler
        self.device          = device
        self.ckpt_dir        = Path(checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.context_steps   = context_steps
        self.physics_ramp_ep = physics_ramp_epochs
        self.physics_max_w   = physics_max_weight
        self.clip_grad        = clip_grad_norm
        self.use_amp          = use_amp and device.type == "cuda"
        self.patience         = patience

        self.scaler = GradScaler(enabled=self.use_amp)

        # Attempt to import TensorBoard (optional)
        try:
            from torch.utils.tensorboard import SummaryWriter
            run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.writer = SummaryWriter(log_dir=f"runs/fire_{run_tag}")
        except ImportError:
            self.writer = None
            logger.info("TensorBoard not available — logging to console only.")

        self.best_val_iou   = -1.0
        self.start_epoch    = 1
        self.patience_count = 0

    # ------------------------------------------------------------------
    def train(self, n_epochs: int) -> None:
        logger.info(
            f"Training for {n_epochs} epochs | "
            f"device={self.device} | AMP={self.use_amp} | "
            f"params={self.model.n_parameters:,}"
        )

        for epoch in range(self.start_epoch, n_epochs + 1):
            # Ramp up physics weight linearly
            phys_w = min(
                self.physics_max_w,
                self.physics_max_w * epoch / max(self.physics_ramp_ep, 1),
            )
            self.criterion.set_physics_weight(phys_w)

            # ── Training pass ────────────────────────────────────────
            t0 = time.time()
            train_metrics = self._train_epoch(epoch)
            train_time = time.time() - t0

            # ── Validation pass ──────────────────────────────────────
            val_metrics = self._val_epoch(epoch)

            # ── Logging ──────────────────────────────────────────────
            self._log_epoch(epoch, train_metrics, val_metrics, train_time, phys_w)

            # ── Scheduler step ────────────────────────────────────────
            self.scheduler.step()

            # ── Checkpoint ───────────────────────────────────────────
            val_iou = val_metrics.get("iou", 0.0)
            self._save_checkpoint(epoch, val_iou)

            # ── Early stopping ────────────────────────────────────────
            if val_iou <= self.best_val_iou:
                self.patience_count += 1
                if self.patience_count >= self.patience:
                    logger.info(
                        f"Early stopping at epoch {epoch} "
                        f"(no improvement for {self.patience} epochs)"
                    )
                    break
            else:
                self.patience_count = 0
                self.best_val_iou = val_iou

        if self.writer:
            self.writer.close()

        logger.info(f"Training complete. Best val IoU = {self.best_val_iou:.4f}")

    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss_accum: dict[str, float] = {}
        n_batches = 0
        n_total = len(self.train_loader)

        for batch in self.train_loader:
            x_seq, y = make_sequence_batch(batch, self.context_steps)
            x_seq = torch.nan_to_num(x_seq.to(self.device, non_blocking=True), nan=0.0)
            y     = y.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_amp):
                logits = self.model(x_seq)             # (B, 1, H, W)
                loss, breakdown = self.criterion(
                    logits, y, features=x_seq
                )

            # Guard BEFORE backward so NaN loss never corrupts gradients or BN stats
            if math.isnan(breakdown.get("total", 0.0)) or math.isinf(breakdown.get("total", 0.0)):
                logger.warning(f"  Epoch {epoch:03d} | batch {n_batches + 1} | NaN/Inf loss — skipping backward")
                n_batches += 1
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            for k, v in breakdown.items():
                total_loss_accum[k] = total_loss_accum.get(k, 0.0) + v
            n_batches += 1

            if n_batches % 10 == 0 or n_batches == 1:
                avg_loss = total_loss_accum.get("total", 0.0) / n_batches
                logger.info(
                    f"  Epoch {epoch:03d} | batch {n_batches:4d}/{n_total} | "
                    f"loss={avg_loss:.4f}"
                )

        denom = max(n_batches, 1)
        return {k: v / denom for k, v in total_loss_accum.items()}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> dict[str, float]:
        # Use train mode so BatchNorm uses current batch stats instead of potentially
        # corrupted running stats (float16 overflow during training can poison running_mean/var).
        # Disable dropout explicitly so predictions are deterministic.
        self.model.train()
        for m in self.model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.eval()

        all_probs, all_targets = [], []
        loss_accum: dict[str, float] = {}
        n_batches = 0
        n_nan_batches = 0

        for batch in self.val_loader:
            x_seq, y = make_sequence_batch(batch, self.context_steps)
            x_seq = torch.nan_to_num(x_seq.to(self.device), nan=0.0)
            y     = y.to(self.device)

            with autocast(enabled=False):   # always fp32 — no float16 overflow risk
                logits = self.model(x_seq)
                _, breakdown = self.criterion(logits, y, features=x_seq)

            if math.isnan(breakdown.get("total", 0.0)) or math.isinf(breakdown.get("total", 0.0)):
                n_nan_batches += 1
            else:
                for k, v in breakdown.items():
                    loss_accum[k] = loss_accum.get(k, 0.0) + v
            n_batches += 1

            probs   = torch.sigmoid(logits).squeeze(1).cpu().numpy()  # (B,H,W)
            targets = y.squeeze(1).cpu().numpy()                      # (B,H,W)
            probs   = np.nan_to_num(probs, nan=0.0)                   # NaN → 0 so metrics aren't poisoned
            all_probs.append(probs)
            all_targets.append(targets)

        if n_nan_batches > 0:
            logger.warning(f"  Val epoch {epoch}: {n_nan_batches}/{n_batches} batches had NaN/Inf loss")

        denom     = max(n_batches, 1)
        avg_losses = {k: v / denom for k, v in loss_accum.items()}

        # Aggregate spatial metrics across all validation samples
        all_probs   = np.concatenate(all_probs,   axis=0)   # (N, H, W)
        all_targets = np.concatenate(all_targets, axis=0)   # (N, H, W)
        spatial_metrics = compute_metrics(
            all_probs.reshape(-1),
            all_targets.reshape(-1),
        )

        return {**avg_losses, **spatial_metrics}

    # ------------------------------------------------------------------
    def _log_epoch(
        self,
        epoch:        int,
        train_m:      dict[str, float],
        val_m:        dict[str, float],
        train_time:   float,
        phys_w:       float,
    ) -> None:
        iou  = val_m.get("iou",  0.0)
        csi  = val_m.get("csi",  0.0)
        far  = val_m.get("far",  0.0)
        t_loss = train_m.get("total", 0.0)
        v_loss = val_m.get("total",   0.0)

        logger.info(
            f"Epoch {epoch:03d} | "
            f"train_loss={t_loss:.4f}  val_loss={v_loss:.4f} | "
            f"val_IoU={iou:.4f}  CSI={csi:.4f}  FAR={far:.4f} | "
            f"phys_w={phys_w:.3f} | {train_time:.0f}s"
        )

        if self.writer:
            for k, v in train_m.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)
            for k, v in val_m.items():
                self.writer.add_scalar(f"val/{k}",   v, epoch)
            self.writer.add_scalar("hp/physics_weight", phys_w, epoch)
            self.writer.add_scalar("hp/lr", self.optimizer.param_groups[0]["lr"], epoch)

    # ------------------------------------------------------------------
    def _save_checkpoint(self, epoch: int, val_iou: float) -> None:
        import subprocess, sys
        try:
            git_hash = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            ).decode().strip()
        except Exception:
            git_hash = "unknown"
        ckpt = {
            "epoch":         epoch,
            "state_dict":    self.model.state_dict(),
            "optimizer":     self.optimizer.state_dict(),
            "val_iou":       val_iou,
            "n_channels":    self.model.encoder.inc.block[0].weight.shape[1],
            "base_features": self.model.encoder.inc.block[0].weight.shape[0],
            "context_steps": self.context_steps,
            "git_hash":      git_hash,
            "python":        sys.version,
        }

        # Always save the last checkpoint
        torch.save(ckpt, self.ckpt_dir / "last_checkpoint.pt")

        # Save the best checkpoint (state_dict + metadata, not the whole module object)
        if val_iou > self.best_val_iou:
            torch.save(ckpt, self.ckpt_dir / "best_model.pt")
            logger.info(
                f"  ↑ New best val IoU: {val_iou:.4f} → saved best_model.pt"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FireSpreadModel")
    p.add_argument("--firms-key",      required=True)
    p.add_argument("--pairs-csv",      default=None,
                   help="GOES/VIIRS pairs CSV (preferred); each row = one training sample")
    p.add_argument("--val-pairs-csv",  default=None,
                   help="GOES/VIIRS pairs CSV for validation")
    p.add_argument("--events-csv",     default=None,
                   help="Legacy events CSV (used only if --pairs-csv not given)")
    p.add_argument("--val-events-csv", default=None,
                   help="Legacy events CSV for validation")
    p.add_argument("--bbox",           default=None,
                   help="min_lon,min_lat,max_lon,max_lat (ignored for TRAIN, bbox comes from events CSV)")
    p.add_argument("--epochs",         type=int,   default=50)
    p.add_argument("--batch-size",     type=int,   default=4)
    p.add_argument("--lr",             type=float, default=3e-4)
    p.add_argument("--weight-decay",   type=float, default=1e-4)
    p.add_argument("--base-features",  type=int,   default=64)
    p.add_argument("--context-steps",  type=int,   default=6)
    p.add_argument("--physics-ramp",   type=int,   default=10,
                   help="Epochs over which to ramp physics weight from 0 → max")
    p.add_argument("--physics-max",    type=float, default=0.3)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--static-data-dir",default="data/static")
    p.add_argument("--num-workers",    type=int, default=4)
    p.add_argument("--spatial-size",   type=int, default=64,
                   help="Resize all event grids to this square size for batching (default: 64)")
    p.add_argument("--no-amp",         action="store_true")
    p.add_argument("--resume",         default=None,
                   help="Resume full training state (weights + optimizer + epoch counter)")
    p.add_argument("--finetune",       default=None,
                   help="Load model weights only and train from epoch 1 (domain fine-tuning). "
                        "Does not restore optimizer or epoch from the source checkpoint.")
    p.add_argument(
        "--frozen-data-root",
        default=None,
        help="Use this directory instead of cache/* for HRRR/FIRMS/static/NDVI/GOES/WFIGS "
             "artifacts (populate first with scripts/download_frozen_dataset.py).",
    )
    p.add_argument(
        "--horizon-hours",
        type=int,
        default=12,
        help="Prediction horizon in hours (default: 12). Match this with prefetch horizon.",
    )
    return p.parse_args()


def _worker_init(worker_id: int) -> None:
    """Suppress noisy loggers inside each DataLoader worker subprocess."""
    import logging as _logging
    for _name in ("data.hrrr", "data.static", "data.firms", "data.assembler",
                  "data.ndvi", "data.goes", "data.wfigs",
                  "herbie", "urllib3", "requests"):
        _logging.getLogger(_name).setLevel(_logging.ERROR)


def main() -> None:
    args = parse_args()

    # Log to file alongside checkpoints
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    _add_file_logger(str(Path(args.checkpoint_dir) / "train.log"))

    # Suppress noisy data-pipeline loggers in the main process too
    for noisy in ("data.hrrr", "data.static", "data.firms", "data.assembler",
                  "data.ndvi", "data.goes", "data.wfigs", "data.firms",
                  "herbie", "urllib3", "requests"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ── Build pipeline ────────────────────────────────────────────────
    from pipeline_factory import build_pipeline

    frozen_root = args.frozen_data_root
    if frozen_root:
        logger.info(f"Frozen dataset root: {frozen_root} (no cache/* for raw pulls)")

    _, dataset_tr = build_pipeline(
        mode           = RunMode.TRAIN,
        firms_map_key  = args.firms_key,
        pairs_csv      = args.pairs_csv,
        events_csv     = args.events_csv,
        static_data_dir= args.static_data_dir,
        augment        = True,
        spatial_size   = args.spatial_size,
        frozen_data_root=frozen_root,
        ndvi_fetch_remote=False,
        horizon_hours  = args.horizon_hours,
    )
    _, dataset_val = build_pipeline(
        mode           = RunMode.TRAIN,
        firms_map_key  = args.firms_key,
        pairs_csv      = args.val_pairs_csv,
        events_csv     = args.val_events_csv,
        static_data_dir= args.static_data_dir,
        augment        = False,
        normalize      = True,
        spatial_size   = args.spatial_size,
        frozen_data_root=frozen_root,
        ndvi_fetch_remote=False,
        horizon_hours  = args.horizon_hours,
    )

    train_loader = DataLoader(
        dataset_tr,
        batch_size      = args.batch_size,
        shuffle         = True,
        num_workers     = args.num_workers,
        pin_memory      = device.type == "cuda",
        drop_last       = True,
        worker_init_fn  = _worker_init,
    )
    val_loader = DataLoader(
        dataset_val,
        batch_size      = args.batch_size * 2,
        shuffle         = False,
        num_workers     = args.num_workers,
        pin_memory      = device.type == "cuda",
        worker_init_fn  = _worker_init,
    )

    # ── Model ─────────────────────────────────────────────────────────
    model = FireSpreadModel(
        in_channels    = N_CHANNELS,
        base_features  = args.base_features,
        context_steps  = args.context_steps,
    ).to(device)
    logger.info(f"Model parameters: {model.n_parameters:,}")

    # ── Optimiser + scheduler ─────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr           = args.lr,
        weight_decay = args.weight_decay,
        betas        = (0.9, 0.999),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Loss ──────────────────────────────────────────────────────────
    criterion = FireSpreadLoss(
        alpha=1.0,
        beta =1.0,
        gamma=0.0,   # starts at 0, ramped by Trainer
        delta=0.5,
    )

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = Trainer(
        model               = model,
        criterion           = criterion,
        train_loader        = train_loader,
        val_loader          = val_loader,
        optimizer           = optimizer,
        scheduler           = scheduler,
        device              = device,
        checkpoint_dir      = args.checkpoint_dir,
        context_steps       = args.context_steps,
        physics_ramp_epochs = args.physics_ramp,
        physics_max_weight  = args.physics_max,
        use_amp             = not args.no_amp,
    )

    weights_path = args.finetune or args.resume
    if weights_path:
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        trainer.model.load_state_dict(ckpt["state_dict"])
        if args.finetune:
            logger.info(
                f"Fine-tuning from {weights_path} "
                f"(source epoch {ckpt.get('epoch', '?')}, "
                f"source val IoU {ckpt.get('val_iou', float('nan')):.4f}) — "
                f"optimizer/epoch reset"
            )
        else:
            trainer.optimizer.load_state_dict(ckpt["optimizer"])
            resumed_epoch = ckpt.get("epoch", 0)
            trainer.start_epoch  = resumed_epoch + 1
            trainer.best_val_iou = ckpt.get("val_iou", -1.0)
            logger.info(
                f"Resumed from epoch {resumed_epoch} "
                f"(best val IoU = {trainer.best_val_iou:.4f})"
            )
            for _ in range(resumed_epoch):
                trainer.scheduler.step()

    trainer.train(n_epochs=args.epochs)


if __name__ == "__main__":
    main()
