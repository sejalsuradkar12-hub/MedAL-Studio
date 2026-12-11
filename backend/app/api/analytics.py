"""Research Analytics, Cost Estimation, Comparative Benchmarks, Export, Jobs, and Audit APIs."""

from __future__ import annotations

import csv
import io
import json

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, joinedload

from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.entities import (
    ActiveLearningRound,
    Annotation,
    AuditLog,
    BackgroundJob,
    ExperimentConfig,
    ImageRecord,
    ModelVersion,
    Project,
    SamplingScore,
    User,
)
from app.schemas.schemas import (
    BackgroundJobOut,
    CostConfigInput,
    ExperimentOut,
    ExperimentResultOut,
    ExperimentRunRequest,
)
from app.services.workflow_service import compute_project_cost_report
from app.workers.job_runner import dispatch_experiment_job
from ml_engine.evaluation.metrics import AnnotationCostInput, calculate_annotation_cost_report

router = APIRouter(tags=["Research Analytics & Jobs"])


@router.get("/projects/{project_id}/analytics/overview")
def get_research_analytics(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = (
        db.query(Project)
        .options(joinedload(Project.label_classes))
        .filter(Project.id == project_id)
        .first()
    )
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    models = (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project_id)
        .order_by(ModelVersion.id.asc())
        .all()
    )
    rounds = (
        db.query(ActiveLearningRound)
        .filter(ActiveLearningRound.project_id == project_id)
        .order_by(ActiveLearningRound.round_number.asc())
        .all()
    )
    images = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(ImageRecord.project_id == project_id)
        .all()
    )

    learning_curves = [
        {
            "version_tag": m.version_tag,
            "backbone": m.backbone,
            "training_samples": m.training_samples_count,
            "val_accuracy": m.val_accuracy,
            "val_macro_f1": m.val_macro_f1,
            "val_auroc": m.val_auroc,
            "test_accuracy": m.test_accuracy,
            "test_macro_f1": m.test_macro_f1,
            "test_auroc": m.test_auroc,
            "metrics": m.metrics_json,
        }
        for m in models
    ]

    workload_by_round = []
    for r in rounds:
        anns_in_round = db.query(Annotation).filter(Annotation.round_id == r.id).count()
        workload_by_round.append(
            {
                "round_number": r.round_number,
                "round_type": r.round_type,
                "strategy": r.strategy_used,
                "selected_count": r.selected_count,
                "completed_count": anns_in_round,
                "alpha": r.alpha_weight,
                "beta": r.beta_weight,
                "gamma": r.gamma_weight,
            }
        )

    # Latest round score distributions (uncertainty & hybrid histograms)
    score_hist = []
    if rounds:
        latest_round = rounds[-1]
        scores = (
            db.query(SamplingScore)
            .filter(SamplingScore.round_id == latest_round.id)
            .all()
        )
        if scores:
            bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
            for b_i in range(len(bins) - 1):
                lo, hi = bins[b_i], bins[b_i + 1]
                u_cnt = sum(1 for s in scores if lo <= s.norm_uncertainty < hi)
                h_cnt = sum(1 for s in scores if lo <= s.hybrid_score < hi)
                d_cnt = sum(1 for s in scores if lo <= s.norm_diversity < hi)
                q_cnt = sum(1 for s in scores if lo <= s.norm_qbc < hi)
                score_hist.append(
                    {
                        "bucket": f"{lo:.1f}-{min(1.0, hi):.1f}",
                        "uncertainty": u_cnt,
                        "diversity": d_cnt,
                        "qbc": q_cnt,
                        "hybrid": h_cnt,
                    }
                )

    class_dist: dict[str, int] = {c.name: 0 for c in project.label_classes}
    status_dist: dict[str, int] = {}
    for img in images:
        status_dist[img.annotation_status] = status_dist.get(img.annotation_status, 0) + 1
        if img.verified_label is not None:
            cname = img.verified_label.name
            class_dist[cname] = class_dist.get(cname, 0) + 1

    cost_report = compute_project_cost_report(db, project)
    active_model = models[-1] if models else None

    return {
        "project_id": project_id,
        "has_experiments_or_models": bool(models),
        "learning_curves": learning_curves,
        "workload_by_round": workload_by_round,
        "score_distribution": score_hist,
        "verified_class_distribution": [
            {"class_name": k, "count": v} for k, v in class_dist.items()
        ],
        "status_distribution": [{"status": k, "count": v} for k, v in status_dist.items()],
        "latest_model_metrics": active_model.metrics_json if active_model else None,
        "cost_report": cost_report,
    }


@router.get("/projects/{project_id}/analytics/cost")
def get_cost_report(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return compute_project_cost_report(db, project)


@router.post("/projects/{project_id}/analytics/cost/estimate")
def estimate_custom_cost(
    project_id: int,
    payload: CostConfigInput,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    base = compute_project_cost_report(db, project)
    return calculate_annotation_cost_report(
        AnnotationCostInput(
            total_eligible_images=base["total_eligible_images"],
            doctor_annotated_images=base["doctor_annotated_images"],
            ai_accepted_images=base["ai_accepted_images"],
            doctor_corrected_images=base["doctor_corrected_images"],
            observed_total_annotation_seconds=base["measured_annotation_seconds"],
            total_compute_seconds=0.0,
            doctor_hourly_rate=payload.doctor_hourly_rate_inr or project.doctor_hourly_rate_inr,
            assumed_manual_seconds_per_image=(
                payload.assumed_manual_sec_per_img or project.assumed_manual_sec_per_img
            ),
            compute_cost_per_hour=(
                payload.compute_cost_per_hour_inr
                if payload.compute_cost_per_hour_inr is not None
                else project.compute_cost_per_hour_inr
            ),
            currency=project.currency,
        )
    )


@router.get("/projects/{project_id}/analytics/export")
def export_research_report(
    project_id: int,
    fmt: str = Query("json", description="json or csv"),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    analytics = get_research_analytics(project_id, _user, db)
    if fmt.lower() == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "ModelVersion",
                "Backbone",
                "TrainingSamples",
                "ValAccuracy",
                "ValMacroF1",
                "ValAUROC",
                "TestAccuracy",
                "TestMacroF1",
                "TestAUROC",
            ]
        )
        for row in analytics["learning_curves"]:
            writer.writerow(
                [
                    row["version_tag"],
                    row["backbone"],
                    row["training_samples"],
                    row["val_accuracy"],
                    row["val_macro_f1"],
                    row["val_auroc"],
                    row["test_accuracy"],
                    row["test_macro_f1"],
                    row["test_auroc"],
                ]
            )
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=medal_project_{project_id}_report.csv"},
        )

    return StreamingResponse(
        iter([json.dumps(analytics, indent=2, default=str)]),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename=medal_project_{project_id}_report.json"},
    )


@router.post("/projects/{project_id}/experiments")
def start_experiment(
    project_id: int,
    payload: ExperimentRunRequest,
    sync: bool = Query(False),
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    exp, job = dispatch_experiment_job(db, project, payload, user_id=admin.id, run_inline=sync)
    return {
        "experiment_id": exp.id,
        "job_uuid": job.job_uuid,
        "status": exp.status,
    }


@router.get("/projects/{project_id}/experiments", response_model=list[ExperimentOut])
def list_experiments(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exps = (
        db.query(ExperimentConfig)
        .options(joinedload(ExperimentConfig.results))
        .filter(ExperimentConfig.project_id == project_id)
        .order_by(ExperimentConfig.id.desc())
        .all()
    )
    return [
        ExperimentOut(
            id=e.id,
            project_id=e.project_id,
            name=e.name,
            experiment_type=e.experiment_type,
            initial_fraction=e.initial_fraction,
            rounds=e.rounds,
            query_budget=e.query_budget,
            backbone=e.backbone,
            epochs=e.epochs,
            status=e.status,
            created_at=e.created_at,
            results=[
                ExperimentResultOut(
                    id=r.id,
                    strategy_label=r.strategy_label,
                    strategy=r.strategy,
                    alpha=r.alpha,
                    beta=r.beta,
                    gamma=r.gamma,
                    curve_json=r.curve_json,
                    final_accuracy=r.final_accuracy,
                    final_macro_f1=r.final_macro_f1,
                )
                for r in e.results
            ],
        )
        for e in exps
    ]


@router.get("/jobs/{job_uuid}", response_model=BackgroundJobOut)
def get_job_status(
    job_uuid: str,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = db.query(BackgroundJob).filter(BackgroundJob.job_uuid == job_uuid).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Background job not found.")
    return job


@router.get("/projects/{project_id}/jobs", response_model=list[BackgroundJobOut])
def list_project_jobs(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(BackgroundJob)
        .filter(BackgroundJob.project_id == project_id)
        .order_by(BackgroundJob.id.desc())
        .limit(30)
        .all()
    )


@router.get("/audit-logs")
def list_audit_logs(
    limit: int = Query(50, ge=1, le=200),
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "action": r.action,
            "resource_type": r.resource_type,
            "resource_id": r.resource_id,
            "details": r.details_json,
            "created_at": r.created_at,
        }
        for r in rows
    ]
