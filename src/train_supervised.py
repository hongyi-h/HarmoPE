#!/usr/bin/env python3
"""
train_supervised.py
===================
Stage 1: Train a supervised baseline / teacher model using only
FUMPE + CAD-PE pixel-level data.

Usage:
    python -m src.train_supervised --config configs/supervised_only.yaml
    python -m src.train_supervised --config configs/default.yaml --override training.epochs=30
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.utils.wandb_logger import WandbLogger
from src.models.unet_2p5d import build_model
from src.datasets.manifests import build_all_manifests
from src.datasets.mixed_dataset import build_mixed_dataloader
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train supervised PE segmentation model")
    parser.add_argument("--config", type=str, default="configs/supervised_only.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Config overrides as key=value pairs")
    return parser.parse_args()


def main():
    args = parse_args()

    # Parse overrides
    overrides = {}
    for o in args.override:
        k, v = o.split("=", 1)
        # Try to parse numeric values
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        overrides[k] = v

    cfg = load_config(args.config, overrides)

    # Force supervised-only settings
    cfg.setdefault("supervision", {})
    cfg["supervision"]["use_aug_rspect"] = False
    cfg["supervision"]["use_rspect_weak"] = False
    cfg.setdefault("method", {})
    cfg["method"]["use_pseudo_labels"] = False
    cfg["method"]["use_box_supervision"] = False

    set_seed(cfg.get("seed", 42))
    logger = get_logger("HarmoPE")

    # Build manifest
    logger.info("Building manifests...")
    manifest = build_all_manifests(cfg, save=True)
    logger.info(f"Manifest: {len(manifest)} entries")

    # Build dataloaders
    logger.info("Building dataloaders...")
    train_loader = build_mixed_dataloader(manifest, cfg, split="train")
    val_loader = build_mixed_dataloader(manifest, cfg, split="val")
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Build model
    model = build_model(cfg)
    logger.info(f"Model: {sum(p.numel() for p in model.parameters()):,} params")

    # Wandb
    wb = WandbLogger(cfg, enabled=cfg.get("wandb", {}).get("use_wandb", True))

    # Train
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        wandb_logger=wb,
        resume_from=args.resume,
    )
    history = trainer.fit()

    wb.finish()
    logger.info(f"Training complete. Best Dice: {trainer.best_dice:.4f}")


if __name__ == "__main__":
    main()
