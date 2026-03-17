#!/usr/bin/env python3
"""
generate_pseudo_labels.py
=========================
Stage 2: Use a trained teacher model to generate pseudo masks for
weakly-labelled RSPECT data.

Usage:
    python -m src.generate_pseudo_labels \
        --config configs/default.yaml \
        --teacher_ckpt outputs/teacher/best.pt \
        --output_dir pseudo_labels
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.models.unet_2p5d import build_model
from src.datasets.manifests import build_rspect_weak_manifest
from src.datasets.rspect_weak_dataset import RSPECTWeakDataset
from src.datasets.mixed_dataset import pe_collate_fn
from src.datasets.transforms import get_val_transforms
from src.training.pseudo_label import generate_pseudo_labels


def parse_args():
    parser = argparse.ArgumentParser(description="Generate pseudo labels using teacher model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--teacher_ckpt", type=str, required=True,
                        help="Path to trained teacher checkpoint (best.pt)")
    parser.add_argument("--output_dir", type=str, default="pseudo_labels")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override pseudo label threshold")
    parser.add_argument("--soft", action="store_true",
                        help="Save soft (probability) pseudo labels")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    logger = get_logger("HarmoPE")

    device = cfg.get("device", "cuda")
    pcfg = cfg.get("pseudo_label", {})
    threshold = args.threshold or pcfg.get("threshold", 0.5)
    use_soft = args.soft or pcfg.get("use_soft", False)

    # Build model and load teacher weights
    model = build_model(cfg)
    logger.info("Loading teacher checkpoint...")
    ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Build weak dataset (entire RSPECT for pseudo label generation)
    dcfg = cfg.get("data", {})
    rspect_dir = dcfg.get("rspect_dir", "../data/RSPECT_Tiny")
    manifest = build_rspect_weak_manifest(rspect_dir, train_ratio=1.0, seed=cfg.get("seed", 42))

    img_size = cfg.get("image_size", 256)
    num_slices = cfg.get("num_input_slices", 5)

    dataset = RSPECTWeakDataset(
        manifest=manifest,
        split="train",
        image_size=img_size,
        num_slices=num_slices,
        window_center=cfg.get("ct_window_center", 250),
        window_width=cfg.get("ct_window_width", 700),
        transform=get_val_transforms(img_size),
        use_pseudo_labels=False,  # We are generating, not loading
    )

    if len(dataset) == 0:
        logger.warning("No RSPECT weak samples found. Check data paths.")
        return

    loader = DataLoader(
        dataset, batch_size=cfg.get("training", {}).get("batch_size", 8),
        shuffle=False, num_workers=2, collate_fn=pe_collate_fn,
    )

    logger.info(f"Generating pseudo labels for {len(dataset)} slices...")
    count = generate_pseudo_labels(
        model=model,
        dataloader=loader,
        output_dir=args.output_dir,
        threshold=threshold,
        use_soft=use_soft,
        negative_as_bg=pcfg.get("negative_as_background", True),
        connected_component_filter=pcfg.get("connected_component_filter", True),
        min_component_size=pcfg.get("min_component_size", 10),
        device=device,
    )
    logger.info(f"Saved {count} pseudo labels to {args.output_dir}")


if __name__ == "__main__":
    main()
