#!/usr/bin/env python3
"""
train_harmonized.py
===================
Stage 3: Train the student model with full label harmonization using
FUMPE/CAD-PE (strong) + Augmented RSPECT (box) + RSPECT (weak) data.

Usage:
    python -m src.train_harmonized --config configs/harmonized.yaml
    python -m src.train_harmonized --config configs/harmonized.yaml --teacher_ckpt outputs/teacher/best.pt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.utils.wandb_logger import WandbLogger
from src.models.teacher_student import TeacherStudentWrapper
from src.datasets.manifests import build_all_manifests
from src.datasets.mixed_dataset import build_mixed_dataloader
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train harmonized student model")
    parser.add_argument("--config", type=str, default="configs/harmonized.yaml")
    parser.add_argument("--teacher_ckpt", type=str, default=None,
                        help="Path to teacher checkpoint for initialisation")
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

    # Ensure save dir is distinct
    cfg.setdefault("data", {})
    if "harmonized" not in cfg["data"].get("save_dir", ""):
        cfg["data"]["save_dir"] = cfg["data"].get("save_dir", "outputs") + "/harmonized"

    set_seed(cfg.get("seed", 42))
    logger = get_logger("HarmoPE")

    # Build manifest
    manifest = build_all_manifests(cfg, save=True)
    logger.info(f"Manifest: {len(manifest)} entries")
    for stype in ("strong", "box", "weak"):
        n = len(manifest[manifest["supervision_type"] == stype])
        logger.info(f"  {stype}: {n} entries")

    # Build dataloaders
    train_loader = build_mixed_dataloader(manifest, cfg, split="train")
    val_loader = build_mixed_dataloader(manifest, cfg, split="val")
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Build teacher-student model
    model = TeacherStudentWrapper(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Student + Teacher params: {total_params:,}")

    # Load teacher weights if provided
    if args.teacher_ckpt:
        logger.info(f"Loading teacher from {args.teacher_ckpt}")
        model.load_teacher_from_checkpoint(args.teacher_ckpt)

    # Wandb
    wcfg = cfg.get("wandb", {})
    wb = WandbLogger(cfg, enabled=wcfg.get("use_wandb", True))

    # Train
    trainer = Trainer(
        model=model, cfg=cfg,
        train_loader=train_loader, val_loader=val_loader,
        wandb_logger=wb, resume_from=args.resume,
    )
    history = trainer.fit()

    wb.finish()
    logger.info(f"Harmonized training complete. Best Dice: {trainer.best_dice:.4f}")


if __name__ == "__main__":
    main()
