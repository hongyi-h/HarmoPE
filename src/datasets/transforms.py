"""
Data transforms with albumentations.
Handles joint image + mask + bounding-box augmentation.
"""

from typing import Dict, Optional, Tuple

import albumentations as A
import cv2
import numpy as np


def get_train_transforms(image_size: int = 256) -> A.Compose:
    """Training augmentations applied to (image, mask) pairs.

    Bounding boxes are passed via ``additional_targets`` in the dataset,
    not through albumentations bbox support, to keep things simple and
    to allow soft box targets.

    Returns:
        albumentations.Compose pipeline.
    """
    return A.Compose([
        A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5,
                           border_mode=cv2.BORDER_CONSTANT, value=0),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
    ], additional_targets={"mask": "mask"})


def get_val_transforms(image_size: int = 256) -> A.Compose:
    """Validation transforms (resize only)."""
    return A.Compose([
        A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR),
    ], additional_targets={"mask": "mask"})


def apply_transform_with_box(
    image: np.ndarray,
    mask: np.ndarray,
    box: Optional[np.ndarray],
    transform: A.Compose,
    original_hw: Tuple[int, int],
    target_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Apply albumentations transform and rescale bounding box accordingly.

    For 2.5D inputs the transform is applied to the central slice to get
    the random parameters, then all slices are replayed with the same params.
    This function handles a single 2-D slice; the dataset class handles
    multi-slice replay.

    Args:
        image: (H, W) float32 image.
        mask: (H, W) float32 mask.
        box: Optional [x1, y1, x2, y2] in original pixel coords, or None.
        transform: albumentations Compose.
        original_hw: (H, W) of the original image before transform.
        target_hw: (H, W) after resize.

    Returns:
        Transformed image, mask, and rescaled box (or None).
    """
    aug = transform(image=image, mask=mask)
    img_out = aug["image"]
    mask_out = aug["mask"]

    box_out = None
    if box is not None:
        # Scale box proportionally
        sy = target_hw[0] / original_hw[0]
        sx = target_hw[1] / original_hw[1]
        box_out = box.copy().astype(np.float32)
        box_out[0] *= sx
        box_out[1] *= sy
        box_out[2] *= sx
        box_out[3] *= sy
        # clip to image bounds
        box_out[0] = np.clip(box_out[0], 0, target_hw[1] - 1)
        box_out[1] = np.clip(box_out[1], 0, target_hw[0] - 1)
        box_out[2] = np.clip(box_out[2], 0, target_hw[1] - 1)
        box_out[3] = np.clip(box_out[3], 0, target_hw[0] - 1)

    return img_out, mask_out, box_out
