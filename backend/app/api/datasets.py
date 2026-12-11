"""Dataset management, upload/ZIP extraction, statistics, and medical image gallery/file APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
import jwt
from sqlalchemy.orm import Session, joinedload

from app.core.audit import record_audit_event
from app.core.config import get_settings
from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.entities import (
    AIPrediction,
    CommitteePrediction,
    Dataset,
    ImageRecord,
    MultiAnnotatorVote,
    Project,
    SamplingScore,
    User,
)
from app.schemas.schemas import DatasetOut, DatasetStatsOut, ImageDetailOut, ImageSummaryOut
from app.services.dataset_service import ingest_dataset_files
from ml_engine.extensions.multi_annotator import evaluate_multi_annotator_votes
from ml_engine.extensions.region_selection import propose_informative_regions

router = APIRouter(tags=["Datasets & Images"])


def _resolve_user_from_token_or_header(token: str | None, db: Session) -> User | None:
    if not token:
        return None
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        uid = int(payload.get("sub", ""))
        return db.query(User).options(joinedload(User.role)).filter(User.id == uid).first()
    except Exception:
        return None


def _build_image_summary(
    img: ImageRecord,
    latest_pred: AIPrediction | None,
    latest_score: SamplingScore | None,
) -> ImageSummaryOut:
    return ImageSummaryOut(
        id=img.id,
        dataset_id=img.dataset_id,
        project_id=img.project_id,
        filename=img.filename,
        width=img.width,
        height=img.height,
        modality=img.modality,
        is_dicom=img.is_dicom,
        split_group=img.split_group,
        annotation_status=img.annotation_status,
        verified_label_id=img.verified_label_id,
        verified_label_name=img.verified_label.name if img.verified_label else None,
        ai_predicted_label_name=(
            latest_pred.predicted_class.name if latest_pred and latest_pred.predicted_class else None
        ),
        ai_confidence=latest_pred.confidence if latest_pred else None,
        ai_status=latest_pred.status if latest_pred else None,
        uncertainty_score=latest_score.norm_uncertainty if latest_score else None,
        diversity_score=latest_score.norm_diversity if latest_score else None,
        qbc_score=latest_score.norm_qbc if latest_score else None,
        hybrid_score=latest_score.hybrid_score if latest_score else None,
        selection_reason=latest_score.selection_reason if latest_score else None,
        has_heatmap=bool(img.heatmap_path and Path(img.heatmap_path).exists()),
        created_at=img.created_at,
    )


@router.post("/projects/{project_id}/datasets/upload", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    project_id: int,
    name: str = Form(...),
    description: str = Form(""),
    modality: str = Form("X-RAY"),
    preprocess_size: int = Form(224),
    auto_discover_classes: bool = Form(True),
    files: list[UploadFile] = File(...),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    if not files:
        raise HTTPException(status_code=400, detail="At least one file or ZIP archive is required.")

    raw_files: list[tuple[str, bytes]] = []
    for f in files:
        content = await f.read()
        raw_files.append((f.filename or "upload.png", content))

    dataset = ingest_dataset_files(
        db=db,
        project=project,
        dataset_name=name.strip(),
        description=description.strip(),
        modality=modality,
        preprocess_size=max(64, min(512, preprocess_size)),
        files=raw_files,
        user_id=admin.id,
        auto_discover_classes=auto_discover_classes,
    )
    return dataset


@router.post("/projects/{project_id}/datasets/load-sample", response_model=DatasetOut, status_code=201)
def load_sample_medical_dataset(
    project_id: int,
    preset: str = Query("chest_xray_sample", description="chest_xray_sample or brain_mri_sample"),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    """Ingest a clean, locally bundled de-identified sample medical benchmark ZIP into the project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    sample_dir = Path(__file__).resolve().parents[3] / "storage" / "sample_datasets"
    zip_name = "chest_xray_sample.zip" if "chest" in preset else "ct_organ_sample.zip"
    zip_path = sample_dir / zip_name
    if not zip_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Sample dataset archive not found at {zip_path}. Run scripts/prepare_sample_assets.py first.",
        )

    dataset = ingest_dataset_files(
        db=db,
        project=project,
        dataset_name="Chest X-Ray Benchmark (Sample)" if "chest" in preset else "Abdominal CT Multi-Organ Benchmark (Sample)",
        description="Locally bundled de-identified open-licensed (CC BY 4.0) medical imaging sample benchmark.",
        modality="X-RAY" if "chest" in preset else "CT",
        preprocess_size=128,
        files=[(zip_name, zip_path.read_bytes())],
        user_id=admin.id,
        source_type="sample",
        auto_discover_classes=True,
    )
    return dataset


@router.get("/projects/{project_id}/datasets", response_model=list[DatasetOut])
def list_datasets(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(Dataset)
        .filter(Dataset.project_id == project_id)
        .order_by(Dataset.id.desc())
        .all()
    )


@router.get("/datasets/{dataset_id}/stats", response_model=DatasetStatsOut)
def get_dataset_stats(
    dataset_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    images = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(ImageRecord.dataset_id == dataset_id)
        .all()
    )
    split_counts: dict[str, int] = {}
    status_counts: dict[str, int] = {}
    class_dist: dict[str, int] = {}
    mod_counts: dict[str, int] = {}

    for img in images:
        split_counts[img.split_group] = split_counts.get(img.split_group, 0) + 1
        status_counts[img.annotation_status] = status_counts.get(img.annotation_status, 0) + 1
        mod_counts[img.modality] = mod_counts.get(img.modality, 0) + 1
        if img.verified_label is not None:
            cname = img.verified_label.name
            class_dist[cname] = class_dist.get(cname, 0) + 1

    avg_w = round(sum(i.width for i in images) / float(len(images)), 1) if images else 0.0
    avg_h = round(sum(i.height for i in images) / float(len(images)), 1) if images else 0.0

    return DatasetStatsOut(
        dataset_id=dataset_id,
        total_images=len(images),
        split_counts=split_counts,
        status_counts=status_counts,
        verified_class_distribution=class_dist,
        modality_counts=mod_counts,
        avg_dimensions={"width": avg_w, "height": avg_h},
    )


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(
    dataset_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    db.delete(ds)
    record_audit_event(
        db,
        user_id=admin.id,
        action="dataset_deleted",
        resource_type="dataset",
        resource_id=dataset_id,
    )
    db.commit()


@router.get("/projects/{project_id}/images")
def list_project_images(
    project_id: int,
    dataset_id: int | None = None,
    split_group: str | None = None,
    annotation_status: str | None = None,
    search: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(24, ge=1, le=200),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(ImageRecord.project_id == project_id)
    )
    if dataset_id is not None:
        query = query.filter(ImageRecord.dataset_id == dataset_id)
    if split_group:
        query = query.filter(ImageRecord.split_group == split_group)
    if annotation_status:
        query = query.filter(ImageRecord.annotation_status == annotation_status)
    if search:
        query = query.filter(ImageRecord.filename.ilike(f"%{search.strip()}%"))

    total = query.count()
    items = (
        query.order_by(ImageRecord.id.asc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    img_ids = [i.id for i in items]

    pred_map: dict[int, AIPrediction] = {}
    score_map: dict[int, SamplingScore] = {}
    if img_ids:
        preds = (
            db.query(AIPrediction)
            .options(joinedload(AIPrediction.predicted_class))
            .filter(AIPrediction.image_id.in_(img_ids), AIPrediction.is_latest.is_(True))
            .all()
        )
        for pr in preds:
            pred_map[pr.image_id] = pr

        scores = (
            db.query(SamplingScore)
            .filter(SamplingScore.image_id.in_(img_ids))
            .order_by(SamplingScore.id.asc())
            .all()
        )
        for sc in scores:
            score_map[sc.image_id] = sc

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [
            _build_image_summary(i, pred_map.get(i.id), score_map.get(i.id)).model_dump()
            for i in items
        ],
    }


@router.get("/images/{image_id}", response_model=ImageDetailOut)
def get_image_detail(
    image_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    img = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(ImageRecord.id == image_id)
        .first()
    )
    if img is None:
        raise HTTPException(status_code=404, detail="Image not found.")

    latest_pred = (
        db.query(AIPrediction)
        .options(joinedload(AIPrediction.predicted_class))
        .filter(AIPrediction.image_id == image_id, AIPrediction.is_latest.is_(True))
        .first()
    )
    latest_score = (
        db.query(SamplingScore)
        .filter(SamplingScore.image_id == image_id)
        .order_by(SamplingScore.id.desc())
        .first()
    )
    summary = _build_image_summary(img, latest_pred, latest_score)

    committee_votes = []
    if latest_pred is not None:
        c_rows = (
            db.query(CommitteePrediction)
            .filter(
                CommitteePrediction.image_id == image_id,
                CommitteePrediction.model_version_id == latest_pred.model_version_id,
            )
            .order_by(CommitteePrediction.member_index.asc())
            .all()
        )
        for c in c_rows:
            committee_votes.append(
                {
                    "member_index": c.member_index,
                    "backbone": c.member_backbone,
                    "probabilities": c.probabilities_json,
                }
            )

    votes = db.query(MultiAnnotatorVote).filter(MultiAnnotatorVote.image_id == image_id).all()
    multi_summary = None
    if votes:
        from app.models.entities import LabelClass

        cls_names = {c.id: c.name for c in db.query(LabelClass).filter(LabelClass.project_id == img.project_id).all()}
        res = evaluate_multi_annotator_votes(
            [cls_names.get(v.label_class_id, str(v.label_class_id)) for v in votes]
        )
        multi_summary = {
            "annotator_count": len(votes),
            "has_conflict": res.has_conflict,
            "consensus_label": res.consensus_label,
            "agreement_ratio": res.agreement_ratio,
            "vote_counts": res.vote_counts,
            "requires_adjudication": res.requires_adjudication,
        }

    region_proposals: list[dict] = []
    if img.heatmap_path and Path(img.heatmap_path).exists():
        try:
            import numpy as np
            from PIL import Image

            with Image.open(img.heatmap_path) as hm_img:
                arr = np.asarray(hm_img.convert("RGB"), dtype=np.float32)
                # Red channel prominence proxy from JET overlay for ROI coordinates
                sal = np.clip((arr[:, :, 0] - arr[:, :, 2]) / 255.0, 0.0, 1.0)
                props = propose_informative_regions(sal, top_k=3)
                region_proposals = [
                    {
                        "x": p.x,
                        "y": p.y,
                        "width": p.width,
                        "height": p.height,
                        "importance_score": p.importance_score,
                    }
                    for p in props
                ]
        except Exception:
            region_proposals = []

    return ImageDetailOut(
        **summary.model_dump(),
        probabilities=latest_pred.probabilities_json if latest_pred else {},
        committee_votes=committee_votes,
        metadata_json=img.metadata_json or {},
        multi_annotator_summary=multi_summary,
        region_proposals=region_proposals,
    )


@router.get("/images/{image_id}/file")
def serve_image_file(
    image_id: int,
    thumb: bool = Query(False),
    heatmap: bool = Query(False),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    """Serve stored PNG, thumbnail, or Grad-CAM heatmap overlay with Bearer/token auth."""
    raw_token = token
    if not raw_token and authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization.split(" ", 1)[1].strip()
    user = _resolve_user_from_token_or_header(raw_token, db)
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="Authentication required to access medical scan files.")
    img = db.query(ImageRecord).filter(ImageRecord.id == image_id).first()
    if img is None:
        raise HTTPException(status_code=404, detail="Image not found.")

    if heatmap and img.heatmap_path and Path(img.heatmap_path).exists():
        target = Path(img.heatmap_path)
    elif thumb and Path(img.thumbnail_path).exists():
        target = Path(img.thumbnail_path)
    else:
        target = Path(img.storage_path)

    if not target.exists():
        raise HTTPException(status_code=404, detail="Image file missing on storage.")
    return FileResponse(path=str(target), media_type="image/png")
