"""Doctor Annotation Queue, Feedback Submission, and Audit History API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.entities import (
    AIPrediction,
    ActiveLearningRound,
    Annotation,
    AnnotationHistory,
    ImageRecord,
    SamplingScore,
    SelectedBatchItem,
    User,
)
from app.schemas.schemas import (
    AnnotationHistoryOut,
    AnnotationOut,
    AnnotationSubmitRequest,
)
from app.services.workflow_service import submit_doctor_annotation

router = APIRouter(tags=["Doctor Annotations"])


@router.get("/projects/{project_id}/queue")
def get_annotation_queue(
    project_id: int,
    status_filter: str = Query("pending", description="pending | all_unverified | completed"),
    page: int = Query(1, ge=1),
    page_size: int = Query(30, ge=1, le=200),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return prioritized Active Learning review queue for doctors with selection reasons & scores."""
    if status_filter == "pending":
        statuses = ["awaiting_initial_label", "awaiting_review"]
    elif status_filter == "all_unverified":
        statuses = [
            "awaiting_initial_label",
            "awaiting_review",
            "ai_predicted",
            "unlabeled",
            "pseudo_label",
            "propagated_unverified",
        ]
    else:
        statuses = ["doctor_verified", "doctor_corrected", "rejected"]

    query = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(
            ImageRecord.project_id == project_id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.annotation_status.in_(statuses),
        )
    )
    total = query.count()
    images = query.order_by(ImageRecord.id.asc()).all()

    img_ids = [i.id for i in images]
    pred_map: dict[int, AIPrediction] = {}
    score_map: dict[int, SamplingScore] = {}
    batch_rank_map: dict[int, tuple[int, int]] = {}

    if img_ids:
        for p in (
            db.query(AIPrediction)
            .options(joinedload(AIPrediction.predicted_class))
            .filter(AIPrediction.image_id.in_(img_ids), AIPrediction.is_latest.is_(True))
            .all()
        ):
            pred_map[p.image_id] = p

        for s in (
            db.query(SamplingScore)
            .filter(SamplingScore.image_id.in_(img_ids))
            .order_by(SamplingScore.id.asc())
            .all()
        ):
            score_map[s.image_id] = s

        for b in (
            db.query(SelectedBatchItem)
            .join(ActiveLearningRound, SelectedBatchItem.round_id == ActiveLearningRound.id)
            .filter(
                SelectedBatchItem.image_id.in_(img_ids),
                SelectedBatchItem.status == "pending_review",
            )
            .all()
        ):
            batch_rank_map[b.image_id] = (b.round_id, b.rank)

    # Sort queue: pending AL rank first, then hybrid_score descending, then ID
    def sort_key(img: ImageRecord):
        sc = score_map.get(img.id)
        br = batch_rank_map.get(img.id)
        return (
            0 if br else 1,
            br[1] if br else 999999,
            -(sc.hybrid_score if sc else 0.0),
            img.id,
        )

    ordered = sorted(images, key=sort_key)
    start = (page - 1) * page_size
    page_slice = ordered[start : start + page_size]

    items = []
    for img in page_slice:
        pr = pred_map.get(img.id)
        sc = score_map.get(img.id)
        items.append(
            {
                "id": img.id,
                "dataset_id": img.dataset_id,
                "project_id": img.project_id,
                "filename": img.filename,
                "modality": img.modality,
                "width": img.width,
                "height": img.height,
                "annotation_status": img.annotation_status,
                "verified_label_id": img.verified_label_id,
                "verified_label_name": img.verified_label.name if img.verified_label else None,
                "ai_predicted_label_id": pr.predicted_class_id if pr else None,
                "ai_predicted_label_name": pr.predicted_class.name if pr and pr.predicted_class else None,
                "ai_confidence": pr.confidence if pr else None,
                "ai_status": pr.status if pr else None,
                "probabilities": pr.probabilities_json if pr else {},
                "uncertainty_score": sc.norm_uncertainty if sc else None,
                "diversity_score": sc.norm_diversity if sc else None,
                "qbc_score": sc.norm_qbc if sc else None,
                "hybrid_score": sc.hybrid_score if sc else None,
                "dominant_factor": sc.dominant_factor if sc else None,
                "selection_reason": sc.selection_reason if sc else None,
                "has_heatmap": bool(img.heatmap_path),
            }
        )

    return {"total": total, "page": page, "page_size": page_size, "items": items}


@router.post("/images/{image_id}/annotate", response_model=AnnotationOut)
def annotate_image(
    image_id: int,
    payload: AnnotationSubmitRequest,
    doctor: User = Depends(require_roles("doctor", "admin")),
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
    try:
        ann = submit_doctor_annotation(db, img, doctor, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    ann = (
        db.query(Annotation)
        .options(joinedload(Annotation.label_class), joinedload(Annotation.annotator))
        .filter(Annotation.id == ann.id)
        .first()
    )
    return AnnotationOut(
        id=ann.id,
        image_id=ann.image_id,
        project_id=ann.project_id,
        label_class_id=ann.label_class_id,
        label_name=ann.label_class.name if ann.label_class else None,
        annotator_id=ann.annotator_id,
        annotator_name=ann.annotator.full_name if ann.annotator else None,
        action=ann.action,
        is_verified=ann.is_verified,
        notes=ann.notes,
        time_spent_seconds=ann.time_spent_seconds,
        created_at=ann.created_at,
    )


@router.get("/images/{image_id}/history", response_model=list[AnnotationHistoryOut])
def get_image_history(
    image_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(AnnotationHistory)
        .filter(AnnotationHistory.image_id == image_id)
        .order_by(AnnotationHistory.id.desc())
        .all()
    )
    user_map = {u.id: u.full_name for u in db.query(User).all()}
    return [
        AnnotationHistoryOut(
            id=r.id,
            image_id=r.image_id,
            actor_type=r.actor_type,
            actor_name=user_map.get(r.actor_id) if r.actor_id else None,
            previous_status=r.previous_status,
            new_status=r.new_status,
            previous_label=r.previous_label,
            new_label=r.new_label,
            notes=r.notes,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/projects/{project_id}/annotations/history", response_model=list[AnnotationOut])
def list_project_annotations(
    project_id: int,
    mine_only: bool = Query(False),
    limit: int = Query(100, ge=1, le=500),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = (
        db.query(Annotation)
        .options(joinedload(Annotation.label_class), joinedload(Annotation.annotator))
        .filter(Annotation.project_id == project_id)
    )
    if mine_only:
        q = q.filter(Annotation.annotator_id == current_user.id)
    rows = q.order_by(Annotation.id.desc()).limit(limit).all()
    return [
        AnnotationOut(
            id=a.id,
            image_id=a.image_id,
            project_id=a.project_id,
            label_class_id=a.label_class_id,
            label_name=a.label_class.name if a.label_class else None,
            annotator_id=a.annotator_id,
            annotator_name=a.annotator.full_name if a.annotator else None,
            action=a.action,
            is_verified=a.is_verified,
            notes=a.notes,
            time_spent_seconds=a.time_spent_seconds,
            created_at=a.created_at,
        )
        for a in rows
    ]
