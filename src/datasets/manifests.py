"""
Manifest builder: generate unified CSV manifests from raw data directories.

Each manifest row has:
    dataset_name, case_id, slice_idx, image_path, mask_path,
    box_x1, box_y1, box_x2, box_y2, pe_present, supervision_type, split
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


MANIFEST_COLUMNS = [
    "dataset_name",
    "case_id",
    "slice_idx",
    "image_path",
    "mask_path",
    "box_x1",
    "box_y1",
    "box_x2",
    "box_y2",
    "pe_present",
    "supervision_type",
    "split",
]


# ------------------------------------------------------------------
# FUMPE
# ------------------------------------------------------------------

def build_fumpe_manifest(
    fumpe_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    """Build manifest for FUMPE dataset.

    FUMPE layout:
        CT_scans/PATxxx/D0001.dcm …
        GroundTruth/PATxxx.mat
    """
    fumpe = Path(fumpe_dir)
    ct_root = fumpe / "CT_scans"
    gt_root = fumpe / "GroundTruth"

    patients = sorted([d.name for d in ct_root.iterdir() if d.is_dir() and d.name.startswith("PAT")])
    train_pats, val_pats = train_test_split(patients, train_size=train_ratio, random_state=seed)

    rows: List[Dict] = []
    for pat in patients:
        split = "train" if pat in train_pats else "val"
        dcm_dir = ct_root / pat
        mat_path = gt_root / f"{pat}.mat"
        dcm_files = sorted(dcm_dir.glob("*.dcm"))

        for idx, dcm_fp in enumerate(dcm_files):
            rows.append({
                "dataset_name": "FUMPE",
                "case_id": pat,
                "slice_idx": idx,
                "image_path": str(dcm_fp),
                "mask_path": str(mat_path),   # 3-D mask; loader extracts slice
                "box_x1": np.nan,
                "box_y1": np.nan,
                "box_x2": np.nan,
                "box_y2": np.nan,
                "pe_present": np.nan,         # determined from mask at load time
                "supervision_type": "strong",
                "split": split,
            })

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# ------------------------------------------------------------------
# CAD-PE
# ------------------------------------------------------------------

def build_cadpe_manifest(
    cadpe_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    """Build manifest for CAD-PE dataset.

    CAD-PE layout:
        images/001.nrrd … e0833.nrrd  (3-D volumes)
        rs/0001RefStd.nrrd …           (3-D masks)

    Naming convention mapping:
        images/001.nrrd  ->  rs/0001RefStd.nrrd
        images/e0032.nrrd -> rs/e0032RefStd.nrrd  (for 'e' prefix cases)
    """
    cadpe = Path(cadpe_dir)
    img_root = cadpe / "images"
    rs_root = cadpe / "rs"

    img_files = sorted(img_root.glob("*.nrrd"))
    cases = [f.stem for f in img_files]

    # Build mapping to reference standard
    def _refstd_path(stem: str) -> Path:
        if stem.startswith("e"):
            return rs_root / f"{stem}RefStd.nrrd"
        else:
            padded = stem.zfill(4)
            return rs_root / f"{padded}RefStd.nrrd"

    # filter to cases that have a matching refstd
    valid_cases = [c for c in cases if _refstd_path(c).exists()]

    train_cases, val_cases = train_test_split(valid_cases, train_size=train_ratio, random_state=seed)

    rows: List[Dict] = []
    for case in valid_cases:
        split = "train" if case in train_cases else "val"
        img_path = img_root / f"{case}.nrrd"
        mask_path = _refstd_path(case)
        # We store volume-level info; the dataset class will expand to slices
        rows.append({
            "dataset_name": "CAD-PE",
            "case_id": case,
            "slice_idx": -1,              # -1 means whole volume
            "image_path": str(img_path),
            "mask_path": str(mask_path),
            "box_x1": np.nan,
            "box_y1": np.nan,
            "box_x2": np.nan,
            "box_y2": np.nan,
            "pe_present": np.nan,
            "supervision_type": "strong",
            "split": split,
        })

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# ------------------------------------------------------------------
# RSPECT (box-level from augmented_rspect.csv)
# ------------------------------------------------------------------

def build_rspect_box_manifest(
    rspect_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    """Build manifest for Augmented RSPECT box-level data.

    augmented_rspect.csv columns:
        StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID,
        Artery, x, y, width, height
    """
    rspect = Path(rspect_dir)
    aug_csv = rspect / "augmented_rspect.csv"
    if not aug_csv.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    df = pd.read_csv(aug_csv)

    # Resolve DICOM path: train/<StudyUID>/<SeriesUID>/<SOPUID>.dcm
    def _resolve_dcm(row: pd.Series) -> Optional[str]:
        for sub in ("train", "test"):
            p = rspect / sub / row["StudyInstanceUID"] / row["SeriesInstanceUID"] / f"{row['SOPInstanceUID']}.dcm"
            if p.exists():
                return str(p)
        return None

    df["dcm_path"] = df.apply(_resolve_dcm, axis=1)
    df = df.dropna(subset=["dcm_path"])

    studies = df["StudyInstanceUID"].unique().tolist()
    if len(studies) > 1:
        train_studies, val_studies = train_test_split(studies, train_size=train_ratio, random_state=seed)
    else:
        train_studies, val_studies = studies, []

    rows: List[Dict] = []
    for _, r in df.iterrows():
        split = "train" if r["StudyInstanceUID"] in train_studies else "val"
        x1 = float(r["x"])
        y1 = float(r["y"])
        x2 = x1 + float(r["width"])
        y2 = y1 + float(r["height"])
        rows.append({
            "dataset_name": "AugRSPECT",
            "case_id": r["StudyInstanceUID"],
            "slice_idx": 0,              # single slice
            "image_path": r["dcm_path"],
            "mask_path": "",
            "box_x1": x1,
            "box_y1": y1,
            "box_x2": x2,
            "box_y2": y2,
            "pe_present": 1,
            "supervision_type": "box",
            "split": split,
        })

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# ------------------------------------------------------------------
# RSPECT weak (slice-level labels from train.csv)
# ------------------------------------------------------------------

def build_rspect_weak_manifest(
    rspect_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    """Build manifest for RSPECT weak (image-level) supervision.

    train.csv columns include pe_present_on_image among many others.
    """
    rspect = Path(rspect_dir)
    csv_path = rspect / "train.csv"
    if not csv_path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    df = pd.read_csv(csv_path)

    def _resolve_dcm(row: pd.Series) -> Optional[str]:
        for sub in ("train", "test"):
            p = rspect / sub / row["StudyInstanceUID"] / row["SeriesInstanceUID"] / f"{row['SOPInstanceUID']}.dcm"
            if p.exists():
                return str(p)
        return None

    df["dcm_path"] = df.apply(_resolve_dcm, axis=1)
    df = df.dropna(subset=["dcm_path"])

    studies = df["StudyInstanceUID"].unique().tolist()
    if len(studies) > 1:
        train_studies, val_studies = train_test_split(studies, train_size=train_ratio, random_state=seed)
    else:
        train_studies, val_studies = studies, []

    rows: List[Dict] = []
    for _, r in df.iterrows():
        split = "train" if r["StudyInstanceUID"] in train_studies else "val"
        pe = int(r.get("pe_present_on_image", 0))
        rows.append({
            "dataset_name": "RSPECT",
            "case_id": r["StudyInstanceUID"],
            "slice_idx": 0,
            "image_path": r["dcm_path"],
            "mask_path": "",
            "box_x1": np.nan,
            "box_y1": np.nan,
            "box_x2": np.nan,
            "box_y2": np.nan,
            "pe_present": pe,
            "supervision_type": "weak",
            "split": split,
        })

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# ------------------------------------------------------------------
# Combined
# ------------------------------------------------------------------

def build_all_manifests(
    cfg: dict,
    save: bool = True,
) -> pd.DataFrame:
    """Build and optionally save a combined manifest for all enabled datasets.

    Args:
        cfg: Project config dict.
        save: If True, write CSV to ``cfg.data.manifest_dir``.

    Returns:
        Combined DataFrame.
    """
    parts: List[pd.DataFrame] = []
    split_cfg = cfg.get("split", {})
    train_ratio = split_cfg.get("train_ratio", 0.8)
    seed = cfg.get("seed", 42)
    dcfg = cfg.get("data", {})
    sup = cfg.get("supervision", {})

    if sup.get("use_fumpe", True):
        parts.append(build_fumpe_manifest(dcfg["fumpe_dir"], train_ratio, seed))

    if sup.get("use_cadpe", True):
        parts.append(build_cadpe_manifest(dcfg["cadpe_dir"], train_ratio, seed))

    if sup.get("use_aug_rspect", True):
        parts.append(build_rspect_box_manifest(dcfg["rspect_dir"], train_ratio, seed))

    if sup.get("use_rspect_weak", True):
        parts.append(build_rspect_weak_manifest(dcfg["rspect_dir"], train_ratio, seed))

    if not parts:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    manifest = pd.concat(parts, ignore_index=True)

    if save:
        out_dir = Path(dcfg.get("manifest_dir", "manifests"))
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(out_dir / "manifest.csv", index=False)

    return manifest
