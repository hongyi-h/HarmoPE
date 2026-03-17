#!/usr/bin/env python3
"""
validate.py
===========
Evaluate a trained model on the validation split.

Usage:
    python -m src.validate --config configs/default.yaml --checkpoint outputs/best.pt
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.models.unet_2p5d import build_model
from src.datasets.manifests import build_all_manifests
from src.datasets.mixed_dataset import build_mixed_dataloader
from src.training.metrics import compute_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Validate PE segmentation model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save_results", type=str, default=None,
                        help="Path to save metrics JSON")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    logger = get_logger("HarmoPE")
    device = cfg.get("device", "cuda")

    # Build data
    manifest = build_all_manifests(cfg, save=False)
    val_loader = build_mixed_dataloader(manifest, cfg, split=args.split)

    # Load model
    model = build_model(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    logger.info(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # Evaluate
    all_metrics = {"dice": [], "iou": [], "sensitivity": [], "precision": [], "hd95": []}

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating"):
            images = batch["image"].to(device)
            targets = batch["target"].cpu().numpy()
            supervisions = batch["supervision"]

            with torch.amp.autocast("cuda", enabled=cfg.get("training", {}).get("amp", True)):
                logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()

            for i in range(probs.shape[0]):
                if supervisions[i] != "strong":
                    continue
                m = compute_metrics(probs[i, 0], targets[i, 0], threshold=args.threshold)
                for k in all_metrics:
                    all_metrics[k].append(m[k])

    # Aggregate
    results = {}
    for k, vals in all_metrics.items():
        if vals:
            results[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
            }
            logger.info(f"  {k}: {results[k]['mean']:.4f} ± {results[k]['std']:.4f}")
        else:
            results[k] = {"mean": 0.0, "std": 0.0, "median": 0.0}
            logger.info(f"  {k}: no strong samples evaluated")

    if args.save_results:
        Path(args.save_results).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_results, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.save_results}")


if __name__ == "__main__":
    main()
