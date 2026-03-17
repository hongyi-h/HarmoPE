"""
Preprocessing utility: CT windowing, normalisation, resizing, 2.5D stacking.
"""

from typing import Optional, Tuple

import cv2
import numpy as np


def apply_ct_window(image: np.ndarray, center: float = 250.0, width: float = 700.0) -> np.ndarray:
    """Apply CT windowing and normalise to [0, 1].

    Args:
        image: HU-valued array.
        center: Window centre in HU.
        width: Window width in HU.

    Returns:
        Array clipped and scaled to [0, 1].
    """
    lower = center - width / 2.0
    upper = center + width / 2.0
    img = np.clip(image, lower, upper)
    img = (img - lower) / (upper - lower + 1e-8)
    return img.astype(np.float32)


def resize_image(image: np.ndarray, size: Tuple[int, int], interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Resize a 2-D image to (H, W) = size."""
    return cv2.resize(image, (size[1], size[0]), interpolation=interpolation)


def resize_mask(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a 2-D mask with nearest-neighbour interpolation."""
    return cv2.resize(mask, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)


def build_2p5d_input(
    volume: np.ndarray,
    center_idx: int,
    num_slices: int = 5,
    image_size: Optional[Tuple[int, int]] = None,
    window_center: float = 250.0,
    window_width: float = 700.0,
    already_windowed: bool = False,
) -> np.ndarray:
    """Build a 2.5D input by stacking adjacent slices around *center_idx*.

    Args:
        volume: (D, H, W) 3-D volume (HU values or already windowed).
        center_idx: Index of the central slice.
        num_slices: Total number of slices to stack (must be odd).
        image_size: If given, resize each slice to this (H, W).
        window_center: CT window centre.
        window_width: CT window width.
        already_windowed: If True, skip windowing.

    Returns:
        (num_slices, H, W) float32 array.
    """
    D = volume.shape[0]
    half = num_slices // 2
    slices = []
    for offset in range(-half, half + 1):
        idx = center_idx + offset
        idx = max(0, min(D - 1, idx))  # replicate-pad at boundaries
        s = volume[idx].astype(np.float32)
        if not already_windowed:
            s = apply_ct_window(s, window_center, window_width)
        if image_size is not None:
            s = resize_image(s, image_size)
        slices.append(s)
    return np.stack(slices, axis=0)  # (k, H, W)
