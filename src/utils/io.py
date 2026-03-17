"""
IO utility: unified image and mask loading for DICOM, NRRD, NIfTI,
numpy, and common image formats (png/jpg).
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def load_image(path: str, dtype: np.dtype = np.float32) -> np.ndarray:
    """Load a single 2-D or 3-D medical image from various formats.

    Supported: .dcm, .nrrd, .nii/.nii.gz, .npy, .npz, .png/.jpg/.jpeg, .mat

    Returns:
        numpy array (H, W) or (D, H, W).
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".dcm":
        import pydicom
        ds = pydicom.dcmread(str(p))
        arr = ds.pixel_array.astype(dtype)
        # apply RescaleSlope / RescaleIntercept if present
        slope = float(getattr(ds, "RescaleSlope", 1))
        intercept = float(getattr(ds, "RescaleIntercept", 0))
        arr = arr * slope + intercept
        return arr

    if suffix == ".nrrd":
        import nrrd
        data, _ = nrrd.read(str(p))
        return data.astype(dtype)

    if suffix in (".nii", ".gz"):
        import nibabel as nib
        img = nib.load(str(p))
        return np.asarray(img.dataobj, dtype=dtype)

    if suffix == ".npy":
        return np.load(str(p)).astype(dtype)

    if suffix == ".npz":
        f = np.load(str(p))
        # return the first array
        key = list(f.keys())[0]
        return f[key].astype(dtype)

    if suffix == ".mat":
        from scipy.io import loadmat
        mat = loadmat(str(p))
        # heuristic: pick the largest non-meta array
        candidates = {k: v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray)}
        key = max(candidates, key=lambda k: candidates[k].size)
        return candidates[key].astype(dtype)

    if suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        import cv2
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {p}")
        return img.astype(dtype)

    raise ValueError(f"Unsupported file format: {suffix}")


def load_dicom_series(directory: str, dtype: np.dtype = np.float32) -> Tuple[np.ndarray, list]:
    """Load a DICOM series from a directory and return a sorted 3-D volume.

    Returns:
        volume: (D, H, W) array sorted by InstanceNumber / SliceLocation.
        slice_uids: list of SOPInstanceUID strings in sorted order.
    """
    import pydicom

    dcm_dir = Path(directory)
    dcm_files = sorted(dcm_dir.glob("*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"No DICOM files in {directory}")

    slices = []
    for fp in dcm_files:
        ds = pydicom.dcmread(str(fp))
        slices.append(ds)

    # sort by InstanceNumber or SliceLocation
    if hasattr(slices[0], "InstanceNumber"):
        slices.sort(key=lambda s: int(s.InstanceNumber))
    elif hasattr(slices[0], "SliceLocation"):
        slices.sort(key=lambda s: float(s.SliceLocation))

    slope = float(getattr(slices[0], "RescaleSlope", 1))
    intercept = float(getattr(slices[0], "RescaleIntercept", 0))

    volume = np.stack([s.pixel_array.astype(dtype) * slope + intercept for s in slices], axis=0)
    uids = [str(s.SOPInstanceUID) for s in slices]
    return volume, uids


def save_numpy(path: str, arr: np.ndarray) -> None:
    """Save a numpy array to .npy with parent directory creation."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(p), arr)
