"""
Trainer: unified training loop for supervised, teacher, and harmonized training.

Supports:
  - Single-source or mixed-source training.
  - AMP mixed precision.
  - Gradient accumulation.
  - Label harmonization.
  - Teacher EMA updates.
  - Checkpoint save / resume.
  - Wandb logging.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import HarmonizedLoss
from .metrics import compute_metrics
from .harmonization import LabelHarmonizer
from ..utils.checkpoint import save_checkpoint, load_checkpoint
from ..utils.logger import get_logger
from ..utils.visualization import plot_slice, make_wandb_image
from ..utils.wandb_logger import WandbLogger


class Trainer:
    """Training engine for HarmoPE.

    Args:
        model: The model (UNet2p5D or TeacherStudentWrapper).
        cfg: Full project config dict.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        wandb_logger: Optional WandbLogger instance.
        resume_from: Optional path to a checkpoint to resume from.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: dict,
        train_loader: DataLoader,
        val_loader: DataLoader,
        wandb_logger: Optional[WandbLogger] = None,
        resume_from: Optional[str] = None,
    ):
        self.cfg = cfg
        self.device = cfg.get("device", "cuda")
        self.model = model.to(self.device)

        tcfg = cfg.get("training", {})
        self.epochs = tcfg.get("epochs", 60)
        self.amp_enabled = tcfg.get("amp", True)
        self.grad_accum = tcfg.get("grad_accumulation_steps", 1)
        self.val_interval = tcfg.get("val_interval", 1)
        self.patience = tcfg.get("early_stopping_patience", 15)

        self.train_loader = train_loader
        self.val_loader = val_loader

        # Loss
        self.criterion = HarmonizedLoss(cfg).to(self.device)
        self.harmonizer = LabelHarmonizer(cfg)

        # Optimizer
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.scaler = GradScaler(enabled=self.amp_enabled)

        # Logging
        save_dir = Path(cfg.get("data", {}).get("save_dir", "outputs"))
        self.save_dir = save_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("HarmoPE", log_file=str(save_dir / "train.log"))
        self.wandb = wandb_logger

        # History
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "val_dice": [], "val_iou": [],
            "strong_loss": [], "box_loss": [], "weak_loss": [],
        }
        self.best_dice = 0.0
        self.start_epoch = 0
        self.no_improve_count = 0

        # Teacher model reference (if TeacherStudentWrapper)
        self._has_teacher = hasattr(model, "teacher") and model.teacher is not None

        # Resume
        if resume_from:
            self._resume(resume_from)

        # Watch model
        if self.wandb:
            self.wandb.watch_model(self.model)

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def _build_optimizer(self) -> torch.optim.Optimizer:
        tcfg = self.cfg.get("training", {})
        opt_name = tcfg.get("optimizer", "adamw").lower()
        lr = tcfg.get("lr", 1e-4)
        wd = tcfg.get("weight_decay", 1e-4)
        params = filter(lambda p: p.requires_grad, self.model.parameters())
        if opt_name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        elif opt_name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=wd)
        else:
            return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)

    def _build_scheduler(self):
        tcfg = self.cfg.get("training", {})
        name = tcfg.get("scheduler", "cosine")
        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs, eta_min=1e-7
            )
        elif name == "step":
            return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.5)
        return None

    def _resume(self, path: str) -> None:
        self.logger.info(f"Resuming from {path}")
        ckpt = load_checkpoint(path, self.model, self.optimizer, self.scheduler, self.scaler)
        self.start_epoch = ckpt.get("epoch", 0) + 1
        self.best_dice = ckpt.get("best_metric", 0.0)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def fit(self) -> Dict[str, List[float]]:
        """Run the full training loop.

        Returns:
            Training history dict.
        """
        self.logger.info(f"Starting training for {self.epochs} epochs")

        for epoch in range(self.start_epoch, self.epochs):
            t0 = time.time()
            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate_epoch(epoch)

            lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                self.scheduler.step()

            # Record history
            self.history["train_loss"].append(train_metrics["total"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_dice"].append(val_metrics["dice"])
            self.history["val_iou"].append(val_metrics["iou"])
            self.history["strong_loss"].append(train_metrics.get("strong_loss", 0))
            self.history["box_loss"].append(train_metrics.get("box_loss", 0))
            self.history["weak_loss"].append(train_metrics.get("weak_loss", 0))

            # Log
            elapsed = time.time() - t0
            self.logger.info(
                f"Epoch {epoch}/{self.epochs-1} | "
                f"train_loss={train_metrics['total']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_dice={val_metrics['dice']:.4f} | "
                f"val_iou={val_metrics['iou']:.4f} | "
                f"lr={lr:.2e} | {elapsed:.1f}s"
            )

            # Wandb
            if self.wandb:
                self.wandb.log_epoch(
                    epoch=epoch,
                    train_loss=train_metrics["total"],
                    val_loss=val_metrics["loss"],
                    val_metrics={"dice": val_metrics["dice"], "iou": val_metrics["iou"],
                                 "sensitivity": val_metrics.get("sensitivity", 0),
                                 "precision": val_metrics.get("precision", 0)},
                    lr=lr,
                    source_losses={
                        "strong_loss": train_metrics.get("strong_loss", 0),
                        "box_loss": train_metrics.get("box_loss", 0),
                        "weak_loss": train_metrics.get("weak_loss", 0),
                    },
                )

            # Checkpoint: save last
            save_checkpoint(
                str(self.save_dir / "last.pt"),
                self.model, self.optimizer, self.scheduler, self.scaler,
                epoch=epoch, best_metric=self.best_dice,
            )

            # Checkpoint: save best
            if val_metrics["dice"] > self.best_dice:
                self.best_dice = val_metrics["dice"]
                self.no_improve_count = 0
                save_checkpoint(
                    str(self.save_dir / "best.pt"),
                    self.model, self.optimizer, self.scheduler, self.scaler,
                    epoch=epoch, best_metric=self.best_dice,
                )
                self.logger.info(f"  ★ New best Dice: {self.best_dice:.4f}")
                if self.wandb:
                    self.wandb.log_best_metric("dice", self.best_dice, epoch)
            else:
                self.no_improve_count += 1

            # Early stopping
            if self.patience > 0 and self.no_improve_count >= self.patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break

        # Final visualisation
        self._save_vis(epoch)

        return self.history

    # ------------------------------------------------------------------
    # Train one epoch
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        running = {"total": 0.0, "strong_loss": 0.0, "box_loss": 0.0, "weak_loss": 0.0, "count": 0}

        self.optimizer.zero_grad()
        pbar = tqdm(self.train_loader, desc=f"Train {epoch}", leave=False)

        for step, batch in enumerate(pbar):
            images = batch["image"].to(self.device)
            targets = batch["target"].to(self.device)
            weights = batch["target_weight"].to(self.device)
            sample_w = batch["sample_weight"].to(self.device)
            supervisions = batch["supervision"]

            # Harmonize
            targets, weights = self.harmonizer.harmonize_batch(targets, weights, supervisions)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits = self.model(images) if not self._has_teacher else self.model.student(images)

                teacher_logits = None
                if self._has_teacher:
                    teacher_logits = self.model.teacher_forward(images)

                loss_dict = self.criterion(
                    logits, targets, weights, sample_w, supervisions, teacher_logits
                )
                loss = loss_dict["total"] / self.grad_accum

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                # EMA teacher update
                if self._has_teacher:
                    self.model.update_teacher()

            running["total"] += loss_dict["total"].item()
            running["strong_loss"] += loss_dict["strong_loss"].item()
            running["box_loss"] += loss_dict["box_loss"].item()
            running["weak_loss"] += loss_dict["weak_loss"].item()
            running["count"] += 1

            pbar.set_postfix(loss=f"{loss_dict['total'].item():.4f}")

        n = max(running["count"], 1)
        return {k: running[k] / n for k in ("total", "strong_loss", "box_loss", "weak_loss")}

    # ------------------------------------------------------------------
    # Validate one epoch
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _validate_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_metrics = {"dice": [], "iou": [], "sensitivity": [], "precision": []}
        count = 0

        for batch in tqdm(self.val_loader, desc=f"Val {epoch}", leave=False):
            images = batch["image"].to(self.device)
            targets = batch["target"].to(self.device)
            weights = batch["target_weight"].to(self.device)
            sample_w = batch["sample_weight"].to(self.device)
            supervisions = batch["supervision"]

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                if self._has_teacher:
                    logits = self.model.student(images)
                else:
                    logits = self.model(images)

                loss_dict = self.criterion(logits, targets, weights, sample_w, supervisions)
                total_loss += loss_dict["total"].item()

            probs = torch.sigmoid(logits).cpu().numpy()
            tgt_np = targets.cpu().numpy()

            for i in range(probs.shape[0]):
                # Only evaluate strong samples (have real masks)
                if supervisions[i] != "strong":
                    continue
                m = compute_metrics(probs[i, 0], tgt_np[i, 0])
                for k in all_metrics:
                    all_metrics[k].append(m[k])

            count += 1

        n = max(count, 1)
        result = {"loss": total_loss / n}
        for k in all_metrics:
            result[k] = float(np.mean(all_metrics[k])) if all_metrics[k] else 0.0

        return result

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def _save_vis(self, epoch: int) -> None:
        """Save a few sample visualisations."""
        try:
            from ..utils.visualization import plot_training_curves
            plot_training_curves(self.history, str(self.save_dir / "training_curves.png"))
        except Exception:
            pass

        # Save sample predictions
        self.model.eval()
        vis_dir = self.save_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)

        try:
            batch = next(iter(self.val_loader))
            images = batch["image"].to(self.device)
            with torch.no_grad():
                if self._has_teacher:
                    logits = self.model.student(images)
                else:
                    logits = self.model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            targets = batch["target"].cpu().numpy()

            for i in range(min(4, images.size(0))):
                center = images.size(1) // 2
                img_np = images[i, center].cpu().numpy()
                fig = plot_slice(
                    img_np, mask=targets[i, 0], pred=probs[i, 0],
                    title=f"Sample {i}",
                    save_path=str(vis_dir / f"sample_{i}.png"),
                )
                if self.wandb and self.cfg.get("wandb", {}).get("log_images", True):
                    self.wandb.log_image(f"vis/sample_{i}", fig, caption=f"Epoch {epoch}")
        except Exception:
            pass
