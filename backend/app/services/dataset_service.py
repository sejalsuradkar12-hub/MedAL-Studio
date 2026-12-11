"""Dataset ingestion, ZIP extraction, DICOM handling, dedup, and leakage-safe partitioning."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import zipfile

from sqlalchemy.orm import Session

from app.core.audit import record_audit_event
from app.core.storage import storage_manager
from app.models.entities import (
    Dataset,
    ImageRecord,
    LabelClass,
    PatientMetadata,
    Project,
)
from ml_engine.preprocessing.pipeline import (
    ALLOWED_IMAGE_EXTENSIONS,
    create_leakage_safe_splits,
    hamming_distance_hex,
    preprocess_uploaded_image,
)

PALETTE = ["#10b981", "#ef4444", "#0ea5e9", "#f59e0b", "#8b5cf6", "#ec4899"]


def _infer_label_from_archive_path(member_path: str) -> str | None:
    parts = [p for p in Path(member_path).parts if p not in ("", ".", "__MACOSX")]
    if len(parts) >= 2:
        parent = parts[-2].strip()
        if parent.lower() not in ("images", "data", "dataset", "train", "val", "test", "scans", "root"):
            return parent.replace("_", " ").title()
    return None


def _parse_manifest_csv(csv_bytes: bytes) -> dict[str, dict[str, str]]:
    text = csv_bytes.decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    mapping: dict[str, dict[str, str]] = {}
    for row in reader:
        fname = (row.get("filename") or row.get("file") or row.get("image") or "").strip()
        if not fname:
            continue
        mapping[Path(fname).name] = {
            "label": (row.get("label") or row.get("class") or row.get("diagnosis") or "").strip(),
            "patient_id": (row.get("patient_id") or row.get("patient") or row.get("subject_id") or "").strip(),
        }
    return mapping


def ingest_dataset_files(
    db: Session,
    project: Project,
    dataset_name: str,
    description: str,
    modality: str,
    preprocess_size: int,
    files: list[tuple[str, bytes]],
    user_id: int,
    source_type: str = "batch",
    auto_discover_classes: bool = True,
) -> Dataset:
    """
    Validate, de-identify, deduplicate (exact SHA-256 + near-duplicate dHash),
    store preprocessed PNG & thumbnails, and apply patient-level leakage-safe train/val/test split.
    """
    dataset = Dataset(
        project_id=project.id,
        name=dataset_name,
        description=description,
        source_type=source_type,
        modality=modality,
        status="processing",
        preprocess_size=preprocess_size,
        created_by_id=user_id,
    )
    db.add(dataset)
    db.flush()

    expanded_items: list[tuple[str, bytes, str | None, str | None]] = []
    manifest: dict[str, dict[str, str]] = {}

    for orig_name, content in files:
        lower = orig_name.lower()
        if lower.endswith(".zip"):
            source_type = "zip"
            dataset.source_type = "zip"
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                # First parse optional manifest.csv / labels.csv
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if Path(info.filename).name.lower() in ("manifest.csv", "labels.csv", "metadata.csv"):
                        manifest.update(_parse_manifest_csv(zf.read(info.filename)))
                for info in zf.infolist():
                    if info.is_dir() or "__MACOSX" in info.filename:
                        continue
                    ext = Path(info.filename).suffix.lower()
                    if ext not in ALLOWED_IMAGE_EXTENSIONS:
                        if not info.filename.lower().endswith(".csv"):
                            dataset.invalid_count += 1
                        continue
                    base_name = Path(info.filename).name
                    m_row = manifest.get(base_name, {})
                    lbl_hint = m_row.get("label") or _infer_label_from_archive_path(info.filename)
                    pid_hint = m_row.get("patient_id") or None
                    expanded_items.append((base_name, zf.read(info.filename), lbl_hint, pid_hint))
        elif lower.endswith(".csv"):
            manifest.update(_parse_manifest_csv(content))
        else:
            expanded_items.append((Path(orig_name).name, content, None, None))

    dataset.total_files = len(expanded_items) + dataset.invalid_count

    existing_sha = {
        row[0]
        for row in db.query(ImageRecord.sha256_hash)
        .filter(ImageRecord.project_id == project.id)
        .all()
    }
    existing_dhash = [
        row[0]
        for row in db.query(ImageRecord.perceptual_dhash)
        .filter(ImageRecord.project_id == project.id)
        .all()
    ]
    pseudo_patient_cache: dict[str, PatientMetadata] = {}
    created_records: list[tuple[ImageRecord, str | None, str | None]] = []

    for idx, (fname, raw_bytes, lbl_hint, pid_hint) in enumerate(expanded_items):
        m_row = manifest.get(fname, {})
        lbl_hint = lbl_hint or (m_row.get("label") or None)
        pid_hint = pid_hint or (m_row.get("patient_id") or None)

        try:
            proc = preprocess_uploaded_image(
                raw_bytes=raw_bytes,
                filename=fname,
                target_size=preprocess_size,
                default_modality=modality,
                patient_hint=pid_hint,
            )
        except Exception:
            dataset.invalid_count += 1
            continue

        # Duplicate detection: exact SHA-256 or near-exact dHash (Hamming <= 2)
        if proc.sha256_hash in existing_sha or any(
            hamming_distance_hex(proc.perceptual_dhash, h) <= 2 for h in existing_dhash
        ):
            dataset.duplicate_count += 1
            continue

        existing_sha.add(proc.sha256_hash)
        existing_dhash.append(proc.perceptual_dhash)

        patient_meta_id = None
        if proc.patient_pseudo_id:
            pm = pseudo_patient_cache.get(proc.patient_pseudo_id)
            if pm is None:
                pm = PatientMetadata(
                    dataset_id=dataset.id,
                    pseudo_patient_id=proc.patient_pseudo_id,
                    modality=proc.modality,
                )
                db.add(pm)
                db.flush()
                pseudo_patient_cache[proc.patient_pseudo_id] = pm
            patient_meta_id = pm.id

        rel_img = f"projects/{project.id}/datasets/{dataset.id}/images/{idx:05d}_{Path(fname).stem}.png"
        rel_thumb = f"projects/{project.id}/datasets/{dataset.id}/thumbs/{idx:05d}_{Path(fname).stem}.png"
        img_path = storage_manager.save_bytes(rel_img, proc.normalized_png_bytes)
        thumb_path = storage_manager.save_bytes(rel_thumb, proc.thumbnail_png_bytes)

        rec = ImageRecord(
            dataset_id=dataset.id,
            project_id=project.id,
            patient_meta_id=patient_meta_id,
            filename=fname,
            storage_path=img_path,
            thumbnail_path=thumb_path,
            width=proc.width,
            height=proc.height,
            channels=proc.channels,
            modality=proc.modality,
            is_dicom=proc.is_dicom,
            sha256_hash=proc.sha256_hash,
            perceptual_dhash=proc.perceptual_dhash,
            split_group="train_pool",
            annotation_status="unlabeled",
            ground_truth_hint=lbl_hint,
            metadata_json=proc.metadata,
        )
        db.add(rec)
        db.flush()
        created_records.append((rec, proc.patient_pseudo_id, lbl_hint))

    # Optionally sync discovered benchmark class names into project label classes
    if auto_discover_classes:
        discovered = sorted({lbl for _, _, lbl in created_records if lbl})
        if discovered:
            existing_classes = {
                c.name.lower(): c
                for c in db.query(LabelClass).filter(LabelClass.project_id == project.id).all()
            }
            # Replace placeholder Normal/Abnormal only if project has zero images prior to this upload
            prior_images = (
                db.query(ImageRecord)
                .filter(ImageRecord.project_id == project.id, ImageRecord.dataset_id != dataset.id)
                .count()
            )
            if prior_images == 0 and set(existing_classes.keys()) == {"normal", "abnormal"} and not set(
                d.lower() for d in discovered
            ).issubset({"normal", "abnormal"}):
                db.query(LabelClass).filter(LabelClass.project_id == project.id).delete()
                db.flush()
                existing_classes = {}

            next_order = len(existing_classes)
            for cls_name in discovered:
                if cls_name.lower() not in existing_classes:
                    db.add(
                        LabelClass(
                            project_id=project.id,
                            name=cls_name,
                            color_hex=PALETTE[next_order % len(PALETTE)],
                            sort_order=next_order,
                        )
                    )
                    next_order += 1
            db.flush()

    # Leakage-safe train_pool / val / test split (patient-level when patient IDs exist)
    if created_records:
        split_map = create_leakage_safe_splits(
            image_ids=[r.id for r, _, _ in created_records],
            patient_ids=[pid for _, pid, _ in created_records],
            labels=[lbl for _, _, lbl in created_records],
            val_ratio=project.val_split_ratio,
            test_ratio=project.test_split_ratio,
            seed=42 + dataset.id,
        )
        for rec, _, _ in created_records:
            rec.split_group = split_map.get(rec.id, "train_pool")

    dataset.accepted_images = len(created_records)
    dataset.status = "ready" if created_records else "failed"

    record_audit_event(
        db,
        user_id=user_id,
        action="dataset_uploaded",
        resource_type="dataset",
        resource_id=dataset.id,
        details={
            "project_id": project.id,
            "accepted": dataset.accepted_images,
            "duplicates_rejected": dataset.duplicate_count,
            "invalid": dataset.invalid_count,
        },
    )
    db.commit()
    db.refresh(dataset)
    return dataset
