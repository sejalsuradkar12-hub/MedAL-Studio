"""Model Training, Versioning, Active Learning Selection, and Research Extensions API."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.entities import (
    ActiveLearningRound,
    ModelVersion,
    Project,
    SamplingScore,
    TrainingRun,
    User,
)
from app.schemas.schemas import (
    ActiveLearningRoundOut,
    GraphPropagationRequest,
    InitialPoolRequest,
    ModelVersionOut,
    PseudoLabelRequest,
    QuerySelectionRequest,
    TrainStartRequest,
    TrainingRunOut,
)
from app.services.workflow_service import (
    apply_graph_label_propagation,
    apply_semi_supervised_pseudo_labels,
    auto_label_pending_queue_benchmark,
    execute_active_learning_selection,
    run_inference_on_unlabeled_pool,
    select_initial_annotation_pool,
)
from app.workers.job_runner import dispatch_training_job

router = APIRouter(tags=["Training & Active Learning"])


@router.post("/projects/{project_id}/initial-pool", response_model=ActiveLearningRoundOut)
def create_initial_pool(
    project_id: int,
    payload: InitialPoolRequest = InitialPoolRequest(),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    try:
        return select_initial_annotation_pool(
            db,
            project,
            user_id=admin.id,
            initial_percent=payload.initial_percent,
            seed=payload.seed,
            annotation_mode=payload.annotation_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/projects/{project_id}/queue/auto-label-benchmark")
def auto_label_queue_benchmark(
    project_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    try:
        count = auto_label_pending_queue_benchmark(db, project, user_id=admin.id)
        return {"labeled_count": count, "mode": "benchmark_auto"}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/projects/{project_id}/train")
def start_training(
    project_id: int,
    payload: TrainStartRequest = TrainStartRequest(),
    sync: bool = Query(False, description="Run synchronously for tests/CLI if true"),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    tr, job = dispatch_training_job(db, project, payload, user_id=admin.id, run_inline=sync)
    if sync and tr.status == "failed":
        raise HTTPException(status_code=422, detail=tr.error_message or "Training failed.")
    return {
        "training_run_id": tr.id,
        "job_uuid": job.job_uuid,
        "status": tr.status,
        "model_version_id": tr.model_version_id,
    }


@router.get("/projects/{project_id}/training-runs", response_model=list[TrainingRunOut])
def list_training_runs(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(TrainingRun)
        .filter(TrainingRun.project_id == project_id)
        .order_by(TrainingRun.id.desc())
        .all()
    )


@router.get("/projects/{project_id}/models", response_model=list[ModelVersionOut])
def list_model_versions(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project_id)
        .order_by(ModelVersion.id.desc())
        .all()
    )


@router.post("/projects/{project_id}/models/{model_id}/activate", response_model=ModelVersionOut)
def activate_model_version(
    project_id: int,
    model_id: int,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    mv = (
        db.query(ModelVersion)
        .filter(ModelVersion.id == model_id, ModelVersion.project_id == project_id)
        .first()
    )
    if mv is None:
        raise HTTPException(status_code=404, detail="Model version not found.")
    db.query(ModelVersion).filter(ModelVersion.project_id == project_id).update(
        {"is_active": False}, synchronize_session=False
    )
    mv.is_active = True
    db.commit()
    db.refresh(mv)
    return mv


@router.post("/projects/{project_id}/predict")
def predict_unlabeled_pool(
    project_id: int,
    mc_passes: int = Query(0, ge=0, le=20),
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    active_model = (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project_id, ModelVersion.is_active.is_(True))
        .first()
    )
    if active_model is None:
        raise HTTPException(status_code=422, detail="No active model version available.")

    count = run_inference_on_unlabeled_pool(
        db=db, project=project, model_version=active_model, mc_passes=mc_passes
    )
    return {
        "model_version_tag": active_model.version_tag,
        "predicted_count": count,
        "status": "provisional_unverified",
    }


@router.post("/projects/{project_id}/active-learning/query", response_model=ActiveLearningRoundOut)
def run_active_learning_query(
    project_id: int,
    payload: QuerySelectionRequest = QuerySelectionRequest(),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    try:
        return execute_active_learning_selection(db, project, payload, user_id=admin.id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/projects/{project_id}/active-learning/rounds", response_model=list[ActiveLearningRoundOut])
def list_al_rounds(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(ActiveLearningRound)
        .filter(ActiveLearningRound.project_id == project_id)
        .order_by(ActiveLearningRound.round_number.desc(), ActiveLearningRound.id.desc())
        .all()
    )


@router.get("/active-learning/rounds/{round_id}/scores")
def get_round_scores(
    round_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(SamplingScore)
        .filter(SamplingScore.round_id == round_id)
        .order_by(SamplingScore.hybrid_score.desc())
        .all()
    )
    return [
        {
            "image_id": r.image_id,
            "raw_uncertainty": r.raw_uncertainty,
            "raw_diversity": r.raw_diversity,
            "raw_qbc": r.raw_qbc,
            "norm_uncertainty": r.norm_uncertainty,
            "norm_diversity": r.norm_diversity,
            "norm_qbc": r.norm_qbc,
            "hybrid_score": r.hybrid_score,
            "dominant_factor": r.dominant_factor,
            "selection_reason": r.selection_reason,
            "is_selected": r.is_selected,
            "selection_rank": r.selection_rank,
        }
        for r in rows
    ]


@router.post("/projects/{project_id}/extensions/pseudo-label")
def run_pseudo_labeling(
    project_id: int,
    payload: PseudoLabelRequest = PseudoLabelRequest(),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    try:
        return apply_semi_supervised_pseudo_labels(
            db, project, payload.confidence_threshold, payload.max_candidates, admin.id
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/projects/{project_id}/extensions/graph-propagate")
def run_graph_propagation(
    project_id: int,
    payload: GraphPropagationRequest = GraphPropagationRequest(),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    try:
        return apply_graph_label_propagation(
            db, project, payload.k_neighbors, payload.min_similarity, payload.min_agreement, admin.id
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
