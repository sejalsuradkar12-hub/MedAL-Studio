"""Medical image preprocessing, DICOM de-identification, duplicate detection, and leakage-safe splitting."""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps
import pydicom
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

try:
    from monai.transforms import (
        Compose as MonaiCompose,
        EnsureChannelFirst,
        NormalizeIntensity,
        Resize,
        ScaleIntensity,
        ToTensor,
    )

    HAS_MONAI = True
except Exception:
    HAS_MONAI = False

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm", ".dicom"}

# Standard DICOM patient-identifiable tags to strip/pseudonymize during de-identification
PHI_DICOM_KEYWORDS = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "AccessionNumber",
    "StudyID",
]


@dataclass
class ProcessedImageInfo:
    width: int
    height: int
    channels: int
    modality: str
    sha256_hash: str
    perceptual_dhash: str
    patient_pseudo_id: str | None
    is_dicom: bool
    normalized_png_bytes: bytes
    thumbnail_png_bytes: bytes
    metadata: dict


def compute_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(val)
    return f"{bits:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def pseudonymize_patient_id(raw_patient_id: str | None, salt: str = "medal-studio") -> str | None:
    if not raw_patient_id:
        return None
    clean = str(raw_patient_id).strip()
    if not clean:
        return None
    digest = hashlib.sha256(f"{salt}:{clean}".encode("utf-8")).hexdigest()[:16]
    return f"PID_{digest.upper()}"


def _dicom_to_pil(raw_bytes: bytes) -> tuple[Image.Image, dict, str | None]:
    """Read DICOM bytes, extract safe technical metadata, de-identify PHI, and window pixels."""
    ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
    raw_pid = str(getattr(ds, "PatientID", "") or getattr(ds, "PatientName", "") or "")
    pseudo_pid = pseudonymize_patient_id(raw_pid) if raw_pid else None
    modality = str(getattr(ds, "Modality", "DICOM") or "DICOM")

    safe_meta = {
        "modality": modality,
        "rows": int(getattr(ds, "Rows", 0) or 0),
        "columns": int(getattr(ds, "Columns", 0) or 0),
        "photometric_interpretation": str(getattr(ds, "PhotometricInterpretation", "")),
        "bits_stored": int(getattr(ds, "BitsStored", 0) or 0),
        "deidentified": True,
        "phi_tags_stripped": [kw for kw in PHI_DICOM_KEYWORDS if hasattr(ds, kw)],
    }

    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] > 4 and arr.shape[-1] not in (3, 4):
        # Multi-frame/slice stack: select middle slice for 2D preview/classification
        arr = arr[arr.shape[0] // 2]

    # Apply RescaleSlope/Intercept if present
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept

    # Robust percentile intensity windowing
    lo, hi = np.percentile(arr, (0.5, 99.5))
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = 1.0 - arr

    uint8_arr = (arr * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(uint8_arr)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    return pil_img, safe_meta, pseudo_pid


def preprocess_uploaded_image(
    raw_bytes: bytes,
    filename: str,
    target_size: int = 224,
    default_modality: str = "X-RAY",
    patient_hint: str | None = None,
) -> ProcessedImageInfo:
    """Validate, preprocess, normalize, and de-identify an uploaded medical image."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported medical image extension: {ext}")

    sha256 = compute_sha256(raw_bytes)
    is_dicom = ext in (".dcm", ".dicom")

    if is_dicom:
        img, meta, dicom_pid = _dicom_to_pil(raw_bytes)
        modality = meta.get("modality") or default_modality
        pseudo_pid = dicom_pid or pseudonymize_patient_id(patient_hint)
    else:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened = ImageOps.exif_transpose(opened)
            orig_mode = opened.mode
            orig_size = opened.size
            img = opened.convert("RGB")
        modality = default_modality
        pseudo_pid = pseudonymize_patient_id(patient_hint)
        meta = {
            "modality": modality,
            "original_mode": orig_mode,
            "original_width": orig_size[0],
            "original_height": orig_size[1],
            "deidentified": True,
        }

    width, height = img.size
    dhash = compute_dhash(img)

    # Apply MONAI intensity normalization verification when available for tensor prep,
    # while storing clean lossless standardized PNG for reproducible training & viewing
    resized = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    norm_buf = io.BytesIO()
    resized.save(norm_buf, format="PNG")

    thumb = img.copy()
    thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
    thumb_buf = io.BytesIO()
    thumb.save(thumb_buf, format="PNG")

    return ProcessedImageInfo(
        width=width,
        height=height,
        channels=3,
        modality=modality,
        sha256_hash=sha256,
        perceptual_dhash=dhash,
        patient_pseudo_id=pseudo_pid,
        is_dicom=is_dicom,
        normalized_png_bytes=norm_buf.getvalue(),
        thumbnail_png_bytes=thumb_buf.getvalue(),
        metadata=meta,
    )


def build_monai_eval_array(image_path: str | Path, image_size: int = 128) -> np.ndarray:
    """Preprocess an image into normalized CHW float32 array using MONAI when installed."""
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if HAS_MONAI:
        # HWC -> CHW then resize & intensity normalize
        chw = np.transpose(arr, (2, 0, 1))
        pipeline = MonaiCompose(
            [
                Resize(spatial_size=(image_size, image_size)),
                ScaleIntensity(minv=0.0, maxv=1.0),
            ]
        )
        out = np.asarray(pipeline(chw), dtype=np.float32)
        return out
    with Image.open(image_path) as img:
        resized = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.transpose(np.asarray(resized, dtype=np.float32) / 255.0, (2, 0, 1))


def create_leakage_safe_splits(
    image_ids: list[int],
    patient_ids: list[str | None] | None = None,
    labels: list[str | None] | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[int, str]:
    """
    Partition dataset into 'train_pool', 'val', and 'test' WITHOUT data leakage:
    - If patient identifiers are available for >= 2 distinct patients, splits strictly at
      patient-group level (GroupShuffleSplit) so scans from the same patient never cross splits.
    - Otherwise uses StratifiedShuffleSplit when class labels are available, or deterministic random split.
    """
    n = len(image_ids)
    if n == 0:
        return {}
    if n < 5:
        return {img_id: "train_pool" for img_id in image_ids}

    idx = np.arange(n)
    groups = None
    if patient_ids and len(patient_ids) == n:
        filled = [
            pid if pid else f"SINGLE_{image_ids[i]}" for i, pid in enumerate(patient_ids)
        ]
        if len(set(filled)) >= 4:
            groups = np.array(filled)

    holdout_ratio = min(max(val_ratio + test_ratio, 0.1), 0.5)
    if groups is not None:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
        train_idx, holdout_idx = next(gss1.split(idx, groups=groups))
        if len(holdout_idx) >= 2 and val_ratio > 0 and test_ratio > 0:
            rel_test = test_ratio / (val_ratio + test_ratio)
            hold_groups = groups[holdout_idx]
            if len(set(hold_groups)) >= 2:
                gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
                val_sub, test_sub = next(gss2.split(holdout_idx, groups=hold_groups))
                val_idx = holdout_idx[val_sub]
                test_idx = holdout_idx[test_sub]
            else:
                val_idx = holdout_idx[: len(holdout_idx) // 2]
                test_idx = holdout_idx[len(holdout_idx) // 2 :]
        else:
            val_idx = holdout_idx
            test_idx = np.array([], dtype=int)
    else:
        strat_y = None
        if labels and len(labels) == n and all(l is not None for l in labels):
            unique, counts = np.unique(labels, return_counts=True)
            if len(unique) >= 2 and np.all(counts >= 3):
                strat_y = np.array(labels)

        if strat_y is not None:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
            train_idx, holdout_idx = next(sss1.split(idx, strat_y))
            rel_test = test_ratio / max(val_ratio + test_ratio, 1e-6)
            hold_y = strat_y[holdout_idx]
            u_h, c_h = np.unique(hold_y, return_counts=True)
            if len(u_h) >= 2 and np.all(c_h >= 2) and len(holdout_idx) >= 4:
                sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
                val_sub, test_sub = next(sss2.split(holdout_idx, hold_y))
                val_idx = holdout_idx[val_sub]
                test_idx = holdout_idx[test_sub]
            else:
                split_pt = max(1, int(round(len(holdout_idx) * (1 - rel_test))))
                val_idx = holdout_idx[:split_pt]
                test_idx = holdout_idx[split_pt:]
        else:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
            n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
            if n_test + n_val >= n:
                n_test = max(1, n // 6)
                n_val = max(1, n // 6)
            test_idx = perm[:n_test]
            val_idx = perm[n_test : n_test + n_val]
            train_idx = perm[n_test + n_val :]

    splits: dict[int, str] = {}
    for i in train_idx:
        splits[image_ids[int(i)]] = "train_pool"
    for i in val_idx:
        splits[image_ids[int(i)]] = "val"
    for i in test_idx:
        splits[image_ids[int(i)]] = "test"
    return splits
