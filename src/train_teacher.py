#!/usr/bin/env python3
"""
train_teacher.py
================
Train a teacher model on strong supervision data (identical to
train_supervised, but named separately for clarity in the pipeline).

Usage:
    python -m src.train_teacher --config configs/supervised_only.yaml
"""

import argparse
import sys
from pathlib import Path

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
    parser = argparse.ArgumentParser(description="Train teacher model for pseudo label generation")
    parser.add_argument("--config", type=str, default="configs/supervised_only.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--override", nargs="*", default=[])
    return parser.parse_args()


def main():
    args = parse_args()

    overrides = {}
    for o in args.override:
        k, v = o.split("=", 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        overrides[k] = v

    cfg = load_config(args.config, overrides)

    # Teacher trains on strong data only
    cfg.setdefault("supervision", {})
    cfg["supervision"]["use_aug_rspect"] = False
    cfg["supervision"]["use_rspect_weak"] = False
    cfg.setdefault("method", {})
    cfg["method"]["use_pseudo_labels"] = False
    cfg["method"]["use_box_supervision"] = False

    # Use a distinct save dir
    cfg.setdefault("data", {})
    cfg["data"]["save_dir"] = cfg["data"].get("save_dir", "outputs") + "/teacher"

    set_seed(cfg.get("seed", 42))
    logger = get_logger("HarmoPE")

    manifest = build_all_manifests(cfg, save=True)
    logger.info(f"Manifest: {len(manifest)} entries")

    train_loader = build_mixed_dataloader(manifest, cfg, split="train")
    val_loader = build_mixed_dataloader(manifest, cfg, split="val")

    model = build_model(cfg)
    logger.info(f"Teacher model: {sum(p.numel() for p in model.parameters()):,} params")

    wcfg = cfg.get("wandb", {})
    wcfg["run_name"] = wcfg.get("run_name", "teacher_training")
    wb = WandbLogger(cfg, enabled=wcfg.get("use_wandb", True))

    trainer = Trainer(
        model=model, cfg=cfg,
        train_loader=train_loader, val_loader=val_loader,
        wandb_logger=wb, resume_from=args.resume,
    )
    trainer.fit()

    wb.finish()
    logger.info(f"Teacher training complete. Best Dice: {trainer.best_dice:.4f}")
    logger.info(f"Teacher checkpoint: {cfg['data']['save_dir']}/best.pt")


if __name__ == "__main__":
    main()
