#!/usr/bin/env python3
"""
infer.py
========
Run inference on a single CT study or individual slices and visualise output.

Usage:
    python -m src.infer --checkpoint outputs/best.pt --input path/to/dicom_dir --output results/
    python -m src.infer --checkpoint outputs/best.pt --input path/to/slice.dcm --output results/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.utils.io import load_image, load_dicom_series, save_numpy
from src.utils.preprocess import apply_ct_window, build_2p5d_input
from src.utils.visualization import plot_slice
from src.models.unet_2p5d import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Inference on PE CT data")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True,
                        help="Path to a DICOM directory, single file, or NRRD volume")
    parser.add_argument("--output", type=str, default="results/")
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    logger = get_logger("HarmoPE")
    device = cfg.get("device", "cuda")
    img_size = cfg.get("image_size", 256)
    num_slices = cfg.get("num_input_slices", 5)
    wc = cfg.get("ct_window_center", 250)
    ww = cfg.get("ct_window_width", 700)

    # Load model
    model = build_model(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    logger.info("Model loaded")

    inp = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load volume
    if inp.is_dir():
        logger.info(f"Loading DICOM series from {inp}")
        volume, uids = load_dicom_series(str(inp))
    else:
        logger.info(f"Loading volume from {inp}")
        volume = load_image(str(inp))
        if volume.ndim == 3 and volume.shape[2] < volume.shape[0]:
            volume = volume.transpose(2, 0, 1)
        uids = [f"{i:04d}" for i in range(volume.shape[0])]

    D = volume.shape[0]
    logger.info(f"Volume shape: {volume.shape}, {D} slices")

    # Run inference slice by slice
    all_preds = []
    with torch.no_grad():
        for s in range(D):
            inp_arr = build_2p5d_input(
                volume, s, num_slices=num_slices,
                image_size=(img_size, img_size),
                window_center=wc, window_width=ww,
            )
            inp_t = torch.from_numpy(inp_arr).unsqueeze(0).float().to(device)

            with torch.amp.autocast("cuda", enabled=cfg.get("training", {}).get("amp", True)):
                logits = model(inp_t)
            prob = torch.sigmoid(logits).cpu().numpy()[0, 0]
            all_preds.append(prob)

            # Visualise every 20th slice
            if s % 20 == 0:
                center_slice = apply_ct_window(volume[s], wc, ww)
                from src.utils.preprocess import resize_image
                center_slice = resize_image(center_slice, (img_size, img_size))
                pred_bin = (prob > args.threshold).astype(np.float32)
                plot_slice(
                    center_slice, pred=pred_bin,
                    title=f"Slice {s}",
                    save_path=str(out_dir / f"slice_{s:04d}.png"),
                )

    # Save prediction volume
    pred_vol = np.stack(all_preds, axis=0)
    save_numpy(str(out_dir / "prediction_volume.npy"), pred_vol)
    logger.info(f"Prediction volume saved to {out_dir / 'prediction_volume.npy'}")

    # Summary
    pos_slices = (pred_vol.max(axis=(1, 2)) > args.threshold).sum()
    logger.info(f"PE-positive slices: {pos_slices}/{D}")


if __name__ == "__main__":
    main()
