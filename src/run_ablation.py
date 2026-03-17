#!/usr/bin/env python3
"""
run_ablation.py
===============
Run multiple ablation experiments defined in configs/ablation.yaml.

Usage:
    python -m src.run_ablation --config configs/ablation.yaml
    python -m src.run_ablation --config configs/ablation.yaml --only supervised_fumpe strong_plus_box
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
from src.models.teacher_student import TeacherStudentWrapper
from src.datasets.manifests import build_all_manifests
from src.datasets.mixed_dataset import build_mixed_dataloader
from src.training.trainer import Trainer
from src.training.ablation import iter_ablations


def parse_args():
    parser = argparse.ArgumentParser(description="Run ablation experiments")
    parser.add_argument("--config", type=str, default="configs/ablation.yaml")
    parser.add_argument("--only", nargs="*", default=None,
                        help="Run only these named ablations")
    return parser.parse_args()


def main():
    args = parse_args()
    logger = get_logger("HarmoPE")

    results = {}

    for run_name, cfg in iter_ablations(args.config):
        if args.only and run_name not in args.only:
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"ABLATION: {run_name}")
        logger.info(f"{'='*60}")

        set_seed(cfg.get("seed", 42))

        # Save dir per ablation
        cfg.setdefault("data", {})
        cfg["data"]["save_dir"] = f"outputs/ablation/{run_name}"

        # Wandb
        wcfg = cfg.get("wandb", {})
        wcfg["run_name"] = run_name
        wcfg["group"] = wcfg.get("group", "ablation")
        wcfg.setdefault("tags", []).append("ablation")
        cfg["wandb"] = wcfg

        try:
            # Build manifest & loaders
            manifest = build_all_manifests(cfg, save=True)
            if len(manifest) == 0:
                logger.warning(f"  No data for {run_name}, skipping")
                continue

            train_loader = build_mixed_dataloader(manifest, cfg, split="train")
            val_loader = build_mixed_dataloader(manifest, cfg, split="val")

            # Decide model type
            mcfg = cfg.get("method", {})
            tcfg = cfg.get("teacher", {})
            if tcfg.get("use_teacher_student", False) and mcfg.get("use_consistency_loss", False):
                model = TeacherStudentWrapper(cfg)
            else:
                model = build_model(cfg)

            wb = WandbLogger(cfg, enabled=wcfg.get("use_wandb", True))

            trainer = Trainer(
                model=model, cfg=cfg,
                train_loader=train_loader, val_loader=val_loader,
                wandb_logger=wb,
            )
            history = trainer.fit()
            wb.finish()

            results[run_name] = {
                "best_dice": trainer.best_dice,
                "final_train_loss": history["train_loss"][-1] if history["train_loss"] else 0,
                "final_val_dice": history["val_dice"][-1] if history["val_dice"] else 0,
            }
            logger.info(f"  {run_name} → Best Dice: {trainer.best_dice:.4f}")

        except Exception as e:
            logger.error(f"  {run_name} FAILED: {e}")
            results[run_name] = {"error": str(e)}

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("ABLATION SUMMARY")
    logger.info(f"{'='*60}")
    for name, r in results.items():
        if "error" in r:
            logger.info(f"  {name}: ERROR - {r['error']}")
        else:
            logger.info(f"  {name}: Dice={r['best_dice']:.4f}")


if __name__ == "__main__":
    main()
