"""Prepare locally stored, de-identified medical images & benchmark ZIP archives."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import socket
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from skimage import data as sk_data

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "frontend" / "public" / "assets" / "medical"
SAMPLES_DIR = ROOT / "storage" / "sample_datasets"
CACHE_DIR = ROOT / ".medmnist_cache"


def _save_pil(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="PNG")


def export_brain_phantom_slices() -> list[Path]:
    """Export local Shepp-Logan / anatomical axial brain slices using bundled scikit-image data."""
    base = sk_data.shepp_logan_phantom().astype(np.float32)  # (400, 400) built-in
    base = np.clip(base, 0.0, 1.0)
    saved = []
    for idx, scale in ((1, 0.85), (3, 1.0), (5, 0.92)):
        sl = np.clip(base * scale, 0.0, 1.0)
        img = Image.fromarray((sl * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.BILINEAR)
        out = ASSETS_DIR / f"brain_mri_slice_{idx}.png"
        _save_pil(img, out)
        saved.append(out)
    return saved


def _generate_fallback_medical_sample_zips() -> None:
    """Create crisp local synthetic medical imaging benchmarks if external download is unavailable."""
    rng = np.random.default_rng(42)

    # 1. Chest X-ray style sample (Normal vs Pneumonia opacity)
    chest_zip_path = SAMPLES_DIR / "chest_xray_sample.zip"
    with zipfile.ZipFile(chest_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest_buf = io.StringIO()
        writer = csv.writer(manifest_buf)
        writer.writerow(["filename", "label", "patient_id"])
        for cls_name in ("Normal", "Pneumonia"):
            for i in range(45):
                arr = np.zeros((128, 128), dtype=np.float32)
                yy, xx = np.mgrid[0:128, 0:128]
                # Thorax & lung fields
                left_lung = ((xx - 42) / 22.0) ** 2 + ((yy - 64) / 38.0) ** 2 < 1.0
                right_lung = ((xx - 86) / 22.0) ** 2 + ((yy - 64) / 38.0) ** 2 < 1.0
                thorax = ((xx - 64) / 52.0) ** 2 + ((yy - 64) / 56.0) ** 2 < 1.0
                arr[thorax] = 0.55
                arr[left_lung | right_lung] = 0.18
                # Ribs
                for ry in range(28, 100, 12):
                    rib = np.exp(-((yy - ry - 0.15 * np.abs(xx - 64)) ** 2) / 6.0)
                    arr[thorax] += 0.14 * rib[thorax]
                if cls_name == "Pneumonia":
                    cx = rng.integers(32, 96)
                    cy = rng.integers(48, 92)
                    infiltrate = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 180.0))
                    arr += 0.42 * infiltrate
                arr += rng.normal(0.0, 0.025, size=arr.shape)
                arr = np.clip(arr, 0.0, 1.0)
                img = Image.fromarray((arr * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
                if i < 2:
                    _save_pil(img, ASSETS_DIR / f"chest_xray_{cls_name.lower()}_{i+1}.png")
                fname = f"cxr_{cls_name.lower()}_{i:03d}.png"
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                zf.writestr(f"{cls_name}/{fname}", buf.getvalue())
                writer.writerow([fname, cls_name, f"CXR_PAT_{cls_name[0]}_{i // 2}"])
        zf.writestr("manifest.csv", manifest_buf.getvalue())

    # 2. CT Multi-Organ sample
    ct_zip_path = SAMPLES_DIR / "ct_organ_sample.zip"
    phantom = sk_data.shepp_logan_phantom().astype(np.float32)
    with zipfile.ZipFile(ct_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest_buf = io.StringIO()
        writer = csv.writer(manifest_buf)
        writer.writerow(["filename", "label", "patient_id"])
        for cls_idx, cls_name in enumerate(["CT_Liver", "CT_Kidney", "CT_Spleen"]):
            for i in range(30):
                base = Image.fromarray((np.clip(phantom, 0, 1) * 255).astype(np.uint8)).resize((128, 128))
                base = base.rotate(cls_idx * 35 + float(rng.uniform(-6, 6)))
                arr = np.asarray(base, dtype=np.float32) / 255.0
                yy, xx = np.mgrid[0:128, 0:128]
                cx, cy = 42 + cls_idx * 22, 60 + (cls_idx % 2) * 18
                lesion = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 110.0))
                arr = np.clip(arr + 0.35 * lesion + rng.normal(0, 0.02, arr.shape), 0, 1)
                img = Image.fromarray((arr * 255).astype(np.uint8))
                if i == 0:
                    _save_pil(img, ASSETS_DIR / f"{cls_name.lower()}_slice.png")
                fname = f"{cls_name.lower()}_{i:03d}.png"
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                zf.writestr(f"{cls_name}/{fname}", buf.getvalue())
                writer.writerow([fname, cls_name, f"CT_PAT_{cls_idx}_{i // 2}"])
        zf.writestr("manifest.csv", manifest_buf.getvalue())


def build_medmnist_assets_and_zips() -> str:
    import medmnist

    socket.setdefaulttimeout(20)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. PneumoniaMNIST (Real De-identified Chest X-Rays, CC-BY 4.0)
    pneu_ds = medmnist.PneumoniaMNIST(split="train", size=128, download=True, root=str(CACHE_DIR))
    normal_imgs, pneu_imgs = [], []
    for idx in range(len(pneu_ds)):
        img, lbl = pneu_ds[idx]
        lbl_int = int(np.asarray(lbl).ravel()[0])
        if lbl_int == 0 and len(normal_imgs) < 55:
            normal_imgs.append(img)
        elif lbl_int == 1 and len(pneu_imgs) < 55:
            pneu_imgs.append(img)
        if len(normal_imgs) >= 55 and len(pneu_imgs) >= 55:
            break

    _save_pil(normal_imgs[0], ASSETS_DIR / "chest_xray_normal_1.png")
    _save_pil(normal_imgs[1], ASSETS_DIR / "chest_xray_normal_2.png")
    _save_pil(pneu_imgs[0], ASSETS_DIR / "chest_xray_pneumonia_1.png")
    _save_pil(pneu_imgs[1], ASSETS_DIR / "chest_xray_pneumonia_2.png")

    chest_zip_path = SAMPLES_DIR / "chest_xray_sample.zip"
    with zipfile.ZipFile(chest_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest_buf = io.StringIO()
        writer = csv.writer(manifest_buf)
        writer.writerow(["filename", "label", "patient_id"])
        for i, img in enumerate(normal_imgs):
            fname = f"cxr_normal_{i:03d}.png"
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            zf.writestr(f"Normal/{fname}", buf.getvalue())
            writer.writerow([fname, "Normal", f"CXR_PAT_{1000 + i // 2}"])
        for i, img in enumerate(pneu_imgs):
            fname = f"cxr_pneumonia_{i:03d}.png"
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            zf.writestr(f"Pneumonia/{fname}", buf.getvalue())
            writer.writerow([fname, "Pneumonia", f"CXR_PAT_{2000 + i // 2}"])
        zf.writestr("manifest.csv", manifest_buf.getvalue())

    # 2. OrganAMNIST (Real De-identified Abdominal CT Slices, CC-BY 4.0, 64px resized to 128px)
    organ_ds = medmnist.OrganAMNIST(split="train", size=64, download=True, root=str(CACHE_DIR))
    target_classes = {6: "CT_Liver", 4: "CT_Kidney", 10: "CT_Spleen"}
    collected: dict[int, list] = {k: [] for k in target_classes}
    for idx in range(len(organ_ds)):
        img, lbl = organ_ds[idx]
        lbl_int = int(np.asarray(lbl).ravel()[0])
        if lbl_int in collected and len(collected[lbl_int]) < 35:
            collected[lbl_int].append(img.resize((128, 128), Image.Resampling.BILINEAR))
        if all(len(v) >= 35 for v in collected.values()):
            break

    _save_pil(collected[6][0], ASSETS_DIR / "ct_liver_slice.png")
    _save_pil(collected[4][0], ASSETS_DIR / "ct_kidney_slice.png")
    _save_pil(collected[10][0], ASSETS_DIR / "ct_spleen_slice.png")

    ct_zip_path = SAMPLES_DIR / "ct_organ_sample.zip"
    with zipfile.ZipFile(ct_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest_buf = io.StringIO()
        writer = csv.writer(manifest_buf)
        writer.writerow(["filename", "label", "patient_id"])
        for cls_id, cls_name in target_classes.items():
            for i, img in enumerate(collected[cls_id]):
                fname = f"{cls_name.lower()}_{i:03d}.png"
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                zf.writestr(f"{cls_name}/{fname}", buf.getvalue())
                writer.writerow([fname, cls_name, f"CT_PAT_{cls_id}_{i // 2}"])
        zf.writestr("manifest.csv", manifest_buf.getvalue())

    return "MedMNIST v2 (PneumoniaMNIST & OrganAMNIST, CC BY 4.0)"


if __name__ == "__main__":
    export_brain_phantom_slices()
    try:
        source_note = build_medmnist_assets_and_zips()
    except Exception as exc:
        print(f"MedMNIST download skipped ({exc}); using local phantom sample generator.")
        _generate_fallback_medical_sample_zips()
        source_note = "Local Shepp-Logan & synthetic thoracic phantom samples"

    (ASSETS_DIR / "ATTRIBUTION.md").write_text(
        f"""# Medical Sample Image Licensing & Attribution

All sample images bundled in `frontend/public/assets/medical/` and `storage/sample_datasets/`
are de-identified research assets containing zero patient-identifiable information (PHI).

- **Brain/Head CT & MRI Phantom Slices (`brain_mri_slice_*.png`)**: Built-in `scikit-image` `shepp_logan_phantom()` (BSD-3-Clause open scientific phantom).
- **Benchmark Samples (`chest_xray_sample.zip`, `ct_organ_sample.zip`)**: {source_note}.
""",
        encoding="utf-8",
    )
    print("Medical sample assets ready in", ASSETS_DIR, "and", SAMPLES_DIR)
