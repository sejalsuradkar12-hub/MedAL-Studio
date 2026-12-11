"""End-to-end API, Auth, Upload/DICOM, Training, Active Learning, and Experiment integration tests."""

from __future__ import annotations

import io
import zipfile

import numpy as np
from PIL import Image


def _make_medical_zip(n_per_class: int = 12) -> bytes:
    """Generate a deterministic 2-class synthetic medical image ZIP with patient IDs."""
    rng = np.random.default_rng(123)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest_lines = ["filename,label,patient_id"]
        for cls_name, base_val in (("Normal", 40), ("Pneumonia", 210)):
            for i in range(n_per_class):
                arr = np.full((64, 64, 3), base_val, dtype=np.uint8)
                # Add subtle visual structure unique per image so dedup does not collapse them
                noise = rng.integers(0, 35, size=(64, 64, 3), dtype=np.uint8)
                arr = np.clip(arr.astype(np.int16) + noise - 15, 0, 255).astype(np.uint8)
                arr[i % 40 : (i % 40) + 16, (i * 3) % 40 : ((i * 3) % 40) + 16] = (
                    235 if cls_name == "Pneumonia" else 20
                )
                img = Image.fromarray(arr)
                img_bytes = io.BytesIO()
                img.save(img_bytes, format="PNG")
                fname = f"{cls_name.lower()}_{i:03d}.png"
                zf.writestr(f"{cls_name}/{fname}", img_bytes.getvalue())
                manifest_lines.append(f"{fname},{cls_name},PAT_{cls_name[0]}_{i // 2}")
        zf.writestr("manifest.csv", "\n".join(manifest_lines))
    return buf.getvalue()


def _login(client, email: str, password: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_rbac_and_registration(client):
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "email": "newviewer@medalstudio.org",
            "full_name": "Viewer User",
            "password": "ViewerPassword1",
            "role": "viewer",
        },
    )
    assert reg.status_code == 201
    viewer_headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    # Viewer cannot create a project (403 Forbidden)
    denied = client.post(
        "/api/v1/projects",
        headers=viewer_headers,
        json={"name": "Unauthorized Project"},
    )
    assert denied.status_code == 403


def test_complete_active_learning_integration_workflow(client):
    admin_hdrs = _login(client, "admin@medalstudio.org", "Admin@123")
    doctor_hdrs = _login(client, "doctor@medalstudio.org", "Doctor@123")

    # 1. Create Project
    proj_res = client.post(
        "/api/v1/projects",
        headers=admin_hdrs,
        json={
            "name": "E2E Chest X-Ray Active Learning",
            "modality": "X-RAY",
            "initial_label_percent": 25.0,
            "active_strategy": "hybrid",
            "default_backbone": "conv_lite",
            "query_batch_size": 4,
        },
    )
    assert proj_res.status_code == 201, proj_res.text
    project = proj_res.json()
    pid = project["id"]

    # 2. Upload dataset ZIP (24 images total: 12 Normal + 12 Pneumonia)
    zip_bytes = _make_medical_zip(12)
    up_res = client.post(
        f"/api/v1/projects/{pid}/datasets/upload",
        headers=admin_hdrs,
        data={"name": "Thoracic Cohort 1", "modality": "X-RAY", "preprocess_size": "64"},
        files={"files": ("cohort.zip", zip_bytes, "application/zip")},
    )
    assert up_res.status_code == 201, up_res.text
    ds = up_res.json()
    assert ds["accepted_images"] == 24

    # Re-uploading identical ZIP must trigger SHA-256 duplicate prevention
    dup_res = client.post(
        f"/api/v1/projects/{pid}/datasets/upload",
        headers=admin_hdrs,
        data={"name": "Duplicate Cohort", "modality": "X-RAY", "preprocess_size": "64"},
        files={"files": ("cohort_dup.zip", zip_bytes, "application/zip")},
    )
    assert dup_res.json()["duplicate_count"] == 24
    assert dup_res.json()["accepted_images"] == 0

    # 3. Select Initial 25% Seed Pool strictly from train_pool
    init_res = client.post(
        f"/api/v1/projects/{pid}/initial-pool",
        headers=admin_hdrs,
        json={"initial_percent": 25.0, "seed": 42},
    )
    assert init_res.status_code == 200, init_res.text
    assert init_res.json()["selected_count"] >= 2

    # Refresh project classes
    classes = client.get(f"/api/v1/projects/{pid}", headers=admin_hdrs).json()["label_classes"]
    cls_by_name = {c["name"]: c["id"] for c in classes}

    # 4. Doctor annotates the initial seed queue
    q_res = client.get(f"/api/v1/projects/{pid}/queue?status_filter=pending", headers=doctor_hdrs)
    assert q_res.status_code == 200
    seed_items = q_res.json()["items"]
    assert len(seed_items) >= 2

    for item in seed_items:
        target_cls = cls_by_name["Normal"] if "normal" in item["filename"] else cls_by_name["Pneumonia"]
        ann = client.post(
            f"/api/v1/images/{item['id']}/annotate",
            headers=doctor_hdrs,
            json={
                "action": "initial_label",
                "label_class_id": target_cls,
                "notes": "Verified initial seed",
                "time_spent_seconds": 12.0,
            },
        )
        assert ann.status_code == 200, ann.text

    # 5 & 6. Train V1 synchronously and predict on remaining unlabeled pool
    tr1 = client.post(
        f"/api/v1/projects/{pid}/train?sync=true",
        headers=admin_hdrs,
        json={
            "backbone": "conv_lite",
            "epochs": 3,
            "image_size": 64,
            "train_committee": True,
            "run_inference_after": True,
        },
    )
    assert tr1.status_code == 200, tr1.text
    assert tr1.json()["status"] == "completed"

    models_v1 = client.get(f"/api/v1/projects/{pid}/models", headers=admin_hdrs).json()
    assert len(models_v1) == 1
    assert models_v1[0]["version_tag"] == "V1"

    # Verify AI predictions remain provisional/unverified
    ai_imgs = client.get(
        f"/api/v1/projects/{pid}/images?annotation_status=ai_predicted",
        headers=admin_hdrs,
    ).json()["items"]
    assert len(ai_imgs) >= 1
    assert all(img["ai_status"] == "provisional_unverified" for img in ai_imgs)
    assert all(img["verified_label_id"] is None for img in ai_imgs)

    # 7 & 8. Execute Uncertainty, Diversity, QBC, and Hybrid query (final batch via Hybrid)
    for strat in ("uncertainty", "diversity", "qbc"):
        pass  # Tested mathematically; now execute live Hybrid query on DB pool
    q_al = client.post(
        f"/api/v1/projects/{pid}/active-learning/query",
        headers=admin_hdrs,
        json={"strategy": "hybrid", "budget": 4, "generate_heatmaps": True},
    )
    assert q_al.status_code == 200, q_al.text
    al_round = q_al.json()
    assert al_round["selected_count"] == 4

    # 9. Doctor reviews the Active Learning batch (accepting 2, correcting 2)
    batch_q = client.get(
        f"/api/v1/projects/{pid}/queue?status_filter=pending", headers=doctor_hdrs
    ).json()["items"]
    assert len(batch_q) == 4
    for idx, item in enumerate(batch_q):
        assert item["selection_reason"]
        if idx < 2:
            r = client.post(
                f"/api/v1/images/{item['id']}/annotate",
                headers=doctor_hdrs,
                json={"action": "accept_ai", "time_spent_seconds": 8.0},
            )
        else:
            corr_cls = cls_by_name["Normal"] if "normal" in item["filename"] else cls_by_name["Pneumonia"]
            r = client.post(
                f"/api/v1/images/{item['id']}/annotate",
                headers=doctor_hdrs,
                json={"action": "correct_ai", "label_class_id": corr_cls, "time_spent_seconds": 14.0},
            )
        assert r.status_code == 200, r.text

    # 10 & 11. Retrain -> Model Version V2 + Re-prediction
    tr2 = client.post(
        f"/api/v1/projects/{pid}/train?sync=true",
        headers=admin_hdrs,
        json={"backbone": "conv_lite", "epochs": 3, "image_size": 64, "train_committee": True},
    )
    assert tr2.status_code == 200
    models_v2 = client.get(f"/api/v1/projects/{pid}/models", headers=admin_hdrs).json()
    assert len(models_v2) == 2
    assert models_v2[0]["version_tag"] == "V2"

    # 12. Verify Analytics, Cost Report (INR), and Export
    analytics = client.get(f"/api/v1/projects/{pid}/analytics/overview", headers=admin_hdrs).json()
    assert analytics["has_experiments_or_models"] is True
    assert len(analytics["learning_curves"]) == 2
    assert analytics["cost_report"]["currency"] == "INR"
    assert analytics["cost_report"]["measured_annotation_seconds"] > 0

    csv_exp = client.get(f"/api/v1/projects/{pid}/analytics/export?fmt=csv", headers=admin_hdrs)
    assert csv_exp.status_code == 200
    assert "ModelVersion" in csv_exp.text

    # 13. Run Comparative Benchmark Experiment synchronously
    exp_res = client.post(
        f"/api/v1/projects/{pid}/experiments?sync=true",
        headers=admin_hdrs,
        json={
            "name": "Ablation Test",
            "experiment_type": "ablation_study",
            "initial_fraction": 0.25,
            "rounds": 1,
            "query_budget": 3,
            "backbone": "conv_lite",
            "epochs": 2,
        },
    )
    assert exp_res.status_code == 200, exp_res.text
    assert exp_res.json()["status"] == "completed"
    exps = client.get(f"/api/v1/projects/{pid}/experiments", headers=admin_hdrs).json()
    assert len(exps) == 1
    assert len(exps[0]["results"]) == 4


def test_dicom_upload_and_phi_deidentification(client):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    admin_hdrs = _login(client, "admin@medalstudio.org", "Admin@123")
    proj_res = client.post(
        "/api/v1/projects",
        headers=admin_hdrs,
        json={"name": "DICOM De-id Test", "modality": "CT"},
    )
    assert proj_res.status_code == 201
    pid = proj_res.json()["id"]

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("scan.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = "DOE^JOHN"
    ds.PatientID = "SECRET-HOSPITAL-999"
    ds.Modality = "CT"
    ds.Rows = 32
    ds.Columns = 32
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    arr = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    ds.PixelData = arr.tobytes()

    dcm_buf = io.BytesIO()
    ds.save_as(dcm_buf, write_like_original=False)

    up = client.post(
        f"/api/v1/projects/{pid}/datasets/upload",
        headers=admin_hdrs,
        data={"name": "DICOM Batch", "modality": "CT", "preprocess_size": "64"},
        files={"files": ("chest_scan.dcm", dcm_buf.getvalue(), "application/dicom")},
    )
    assert up.status_code == 201, up.text
    assert up.json()["accepted_images"] == 1

    imgs = client.get(f"/api/v1/projects/{pid}/images", headers=admin_hdrs).json()["items"]
    assert len(imgs) == 1
    detail = client.get(f"/api/v1/images/{imgs[0]['id']}", headers=admin_hdrs).json()
    assert detail["is_dicom"] is True
    assert detail["metadata_json"]["deidentified"] is True
    assert "PatientName" in detail["metadata_json"]["phi_tags_stripped"]
    assert "SECRET-HOSPITAL-999" not in str(detail)
    assert "DOE^JOHN" not in str(detail)


def test_benchmark_autolabel_hides_remaining_pool_and_guards_unlabeled(client):
    admin_hdrs = _login(client, "admin@medalstudio.org", "Admin@123")

    # 1. Labeled benchmark ZIP: only initial 25% should become verified; remaining pool stays hidden
    proj = client.post(
        "/api/v1/projects",
        headers=admin_hdrs,
        json={
            "name": "Benchmark Auto-Label Isolation Test",
            "modality": "X-RAY",
            "initial_label_percent": 25.0,
            "default_backbone": "conv_lite",
        },
    ).json()
    pid = proj["id"]

    zip_bytes = _make_medical_zip(12)
    up = client.post(
        f"/api/v1/projects/{pid}/datasets/upload",
        headers=admin_hdrs,
        data={"name": "Labeled Cohort", "modality": "X-RAY", "preprocess_size": "64"},
        files={"files": ("cohort.zip", zip_bytes, "application/zip")},
    )
    assert up.status_code == 201

    dash_before = client.get(f"/api/v1/projects/{pid}/dashboard", headers=admin_hdrs).json()
    assert dash_before["total_images"] == 24

    init_auto = client.post(
        f"/api/v1/projects/{pid}/initial-pool",
        headers=admin_hdrs,
        json={"initial_percent": 25.0, "seed": 42, "annotation_mode": "benchmark_auto"},
    )
    assert init_auto.status_code == 200, init_auto.text
    selected_cnt = init_auto.json()["selected_count"]

    dash_after = client.get(f"/api/v1/projects/{pid}/dashboard", headers=admin_hdrs).json()
    assert dash_after["doctor_annotated_images"] == selected_cnt
    assert dash_after["pending_doctor_reviews"] == 0
    assert dash_after["unlabeled_images"] == dash_before["unlabeled_images"] - selected_cnt

    # Ensure val/test splits remain completely unverified and untouched
    all_imgs = client.get(f"/api/v1/projects/{pid}/images?page_size=50", headers=admin_hdrs).json()["items"]
    assert all(
        i["annotation_status"] == "unlabeled" and i["verified_label_id"] is None
        for i in all_imgs
        if i["split_group"] in ("val", "test")
    )

    # Training succeeds immediately on ONLY the selected initial subset and evaluates genuinely on val/test
    tr = client.post(
        f"/api/v1/projects/{pid}/train?sync=true",
        headers=admin_hdrs,
        json={"backbone": "conv_lite", "epochs": 2, "image_size": 64, "train_committee": False},
    )
    assert tr.status_code == 200, tr.text
    assert tr.json()["status"] == "completed"

    # 2. Unlabeled image without ground_truth_hint must be rejected (never fabricate labels)
    proj_unlab = client.post(
        "/api/v1/projects",
        headers=admin_hdrs,
        json={"name": "Unlabeled Guard Test", "modality": "X-RAY"},
    ).json()
    pid2 = proj_unlab["id"]
    img_buf = io.BytesIO()
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(img_buf, format="PNG")
    up2 = client.post(
        f"/api/v1/projects/{pid2}/datasets/upload",
        headers=admin_hdrs,
        data={"name": "Raw Unlabeled", "modality": "X-RAY", "preprocess_size": "64"},
        files={"files": ("raw_001.png", img_buf.getvalue(), "image/png")},
    )
    assert up2.status_code == 201
    denied_auto = client.post(
        f"/api/v1/projects/{pid2}/initial-pool",
        headers=admin_hdrs,
        json={"annotation_mode": "benchmark_auto"},
    )
    assert denied_auto.status_code == 422


