"""Async Background Job Runner supporting Celery+Redis (prod) and ThreadPoolExecutor (local)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import traceback
from typing import Any
import uuid

from celery import Celery

from app.core.config import get_settings
from app.database.session import SessionLocal
from app.models.entities import (
    BackgroundJob,
    ExperimentConfig,
    ExperimentResult,
    ImageRecord,
    LabelClass,
    Project,
    TrainingRun,
)
from app.schemas.schemas import ExperimentRunRequest, TrainStartRequest
from app.services.workflow_service import execute_training_run, _resolve_eval_samples
from ml_engine.experiments.runner import (
    DEFAULT_ABLATION_SPECS,
    DEFAULT_COMPARISON_SPECS,
    run_comparative_benchmark,
)

settings = get_settings()

celery_app = Celery(
    "medal_studio",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="medal-worker")


def _update_job(
    job_uuid: str,
    status: str | None = None,
    progress: float | None = None,
    step: str | None = None,
    result: dict | None = None,
    error: str | None = None,
) -> None:
    db = SessionLocal()
    try:
        job = db.query(BackgroundJob).filter(BackgroundJob.job_uuid == job_uuid).first()
        if job is None:
            return
        if status is not None:
            job.status = status
        if progress is not None:
            job.progress_percent = round(float(progress), 1)
        if step is not None:
            job.current_step = step[:250]
        if result is not None:
            job.result_json = result
        if error is not None:
            job.error_message = error
        job.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


def _run_training_task_sync(
    job_uuid: str,
    project_id: int,
    training_run_id: int,
    req_data: dict[str, Any],
    user_id: int,
) -> None:
    db = SessionLocal()
    try:
        _update_job(job_uuid, status="running", progress=5.0, step="Preparing verified dataset...")
        project = db.query(Project).filter(Project.id == project_id).first()
        training_run = db.query(TrainingRun).filter(TrainingRun.id == training_run_id).first()
        if project is None or training_run is None:
            raise ValueError("Project or training run not found.")
        req = TrainStartRequest(**req_data)

        def on_prog(pct: float, msg: str) -> None:
            _update_job(job_uuid, progress=pct, step=msg)

        mv = execute_training_run(
            db=db,
            project=project,
            training_run=training_run,
            req=req,
            user_id=user_id,
            progress_cb=on_prog,
        )
        _update_job(
            job_uuid,
            status="completed",
            progress=100.0,
            step=f"Model {mv.version_tag} ready.",
            result={
                "model_version_id": mv.id,
                "version_tag": mv.version_tag,
                "val_macro_f1": mv.val_macro_f1,
                "test_macro_f1": mv.test_macro_f1,
            },
        )
    except Exception as exc:
        tr = db.query(TrainingRun).filter(TrainingRun.id == training_run_id).first()
        if tr is not None:
            tr.status = "failed"
            tr.error_message = str(exc)
            tr.logs_text = (tr.logs_text or "") + "\nERROR: " + traceback.format_exc()
            db.commit()
        _update_job(job_uuid, status="failed", step="Training failed", error=str(exc))
    finally:
        db.close()


def _run_experiment_task_sync(
    job_uuid: str,
    project_id: int,
    experiment_id: int,
    req_data: dict[str, Any],
) -> None:
    db = SessionLocal()
    try:
        _update_job(job_uuid, status="running", progress=5.0, step="Preparing benchmark pools...")
        project = db.query(Project).filter(Project.id == project_id).first()
        exp = db.query(ExperimentConfig).filter(ExperimentConfig.id == experiment_id).first()
        if project is None or exp is None:
            raise ValueError("Project or experiment config not found.")

        exp.status = "running"
        db.commit()

        classes = (
            db.query(LabelClass)
            .filter(LabelClass.project_id == project.id)
            .order_by(LabelClass.sort_order.asc())
            .all()
        )
        class_names = [c.name for c in classes]
        cls_to_idx = {c.name.lower(): i for i, c in enumerate(classes)}

        imgs = db.query(ImageRecord).filter(ImageRecord.project_id == project.id).all()
        train_pool = []
        val_imgs = []
        test_imgs = []
        for img in imgs:
            lbl_name = img.verified_label.name if img.verified_label else img.ground_truth_hint
            if img.split_group == "train_pool" and lbl_name and lbl_name.lower() in cls_to_idx:
                train_pool.append((img.id, img.storage_path, cls_to_idx[lbl_name.lower()]))
            elif img.split_group == "val":
                val_imgs.append(img)
            elif img.split_group == "test":
                test_imgs.append(img)

        val_samples = _resolve_eval_samples(val_imgs, cls_to_idx, allow_benchmark_hint=True)
        test_samples = _resolve_eval_samples(test_imgs, cls_to_idx, allow_benchmark_hint=True)

        req = ExperimentRunRequest(**req_data)
        specs = (
            DEFAULT_ABLATION_SPECS
            if req.experiment_type == "ablation_study"
            else DEFAULT_COMPARISON_SPECS
        )

        def on_prog(strategy_name: str, done: int, total: int) -> None:
            pct = 10.0 + 85.0 * (done / float(max(1, total)))
            _update_job(job_uuid, progress=pct, step=f"Benchmarking {strategy_name} ({done}/{total})")

        work_dir = settings.storage_root / "experiments" / f"exp_{exp.id}"
        results = run_comparative_benchmark(
            train_pool=train_pool,
            val_samples=val_samples,
            test_samples=test_samples,
            class_names=class_names,
            work_dir=work_dir,
            initial_fraction=req.initial_fraction,
            rounds=req.rounds,
            query_budget_per_round=req.query_budget,
            backbone=req.backbone,
            epochs=req.epochs,
            specs=specs,
            progress_cb=on_prog,
        )

        for r in results:
            db.add(
                ExperimentResult(
                    experiment_config_id=exp.id,
                    strategy_label=r["strategy_label"],
                    strategy=r["strategy"],
                    alpha=r["weights"]["alpha"],
                    beta=r["weights"]["beta"],
                    gamma=r["weights"]["gamma"],
                    curve_json=r["curve"],
                    final_accuracy=r["final_accuracy"],
                    final_macro_f1=r["final_macro_f1"],
                )
            )
        exp.status = "completed"
        db.commit()
        _update_job(
            job_uuid,
            status="completed",
            progress=100.0,
            step="Comparative benchmark complete.",
            result={"experiment_id": exp.id, "strategies_evaluated": len(results)},
        )
    except Exception as exc:
        exp = db.query(ExperimentConfig).filter(ExperimentConfig.id == experiment_id).first()
        if exp is not None:
            exp.status = "failed"
            db.commit()
        _update_job(job_uuid, status="failed", step="Experiment failed", error=str(exc))
    finally:
        db.close()


@celery_app.task(name="medal.train_model")
def celery_train_task(
    job_uuid: str, project_id: int, training_run_id: int, req_data: dict, user_id: int
) -> None:
    _run_training_task_sync(job_uuid, project_id, training_run_id, req_data, user_id)


@celery_app.task(name="medal.run_experiment")
def celery_experiment_task(
    job_uuid: str, project_id: int, experiment_id: int, req_data: dict
) -> None:
    _run_experiment_task_sync(job_uuid, project_id, experiment_id, req_data)


def dispatch_training_job(
    db: Session,
    project: Project,
    req: TrainStartRequest,
    user_id: int,
    run_inline: bool = False,
) -> tuple[TrainingRun, BackgroundJob]:
    backbone = req.backbone or project.default_backbone
    tr = TrainingRun(
        project_id=project.id,
        status="queued",
        backbone=backbone,
        epochs=req.epochs,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        image_size=req.image_size,
        use_class_weights=req.use_class_weights,
        train_committee=req.train_committee,
    )
    db.add(tr)
    db.flush()

    job_uuid = uuid.uuid4().hex
    job = BackgroundJob(
        job_uuid=job_uuid,
        project_id=project.id,
        job_type="model_training",
        status="pending",
        progress_percent=0.0,
        current_step="Queued for training",
        payload_json=req.model_dump(),
        created_by_id=user_id,
    )
    db.add(job)
    db.commit()
    db.refresh(tr)
    db.refresh(job)

    if run_inline:
        _run_training_task_sync(job_uuid, project.id, tr.id, req.model_dump(), user_id)
        db.refresh(tr)
        db.refresh(job)
    elif settings.REDIS_ENABLED:
        celery_train_task.delay(job_uuid, project.id, tr.id, req.model_dump(), user_id)
    else:
        _executor.submit(
            _run_training_task_sync, job_uuid, project.id, tr.id, req.model_dump(), user_id
        )
    return tr, job


def dispatch_experiment_job(
    db: Session,
    project: Project,
    req: ExperimentRunRequest,
    user_id: int,
    run_inline: bool = False,
) -> tuple[ExperimentConfig, BackgroundJob]:
    exp = ExperimentConfig(
        project_id=project.id,
        name=req.name,
        experiment_type=req.experiment_type,
        initial_fraction=req.initial_fraction,
        rounds=req.rounds,
        query_budget=req.query_budget,
        backbone=req.backbone,
        epochs=req.epochs,
        strategies_json=(
            [s.name for s in DEFAULT_ABLATION_SPECS]
            if req.experiment_type == "ablation_study"
            else [s.name for s in DEFAULT_COMPARISON_SPECS]
        ),
        status="pending",
        created_by_id=user_id,
    )
    db.add(exp)
    db.flush()

    job_uuid = uuid.uuid4().hex
    job = BackgroundJob(
        job_uuid=job_uuid,
        project_id=project.id,
        job_type="benchmark_experiment",
        status="pending",
        progress_percent=0.0,
        current_step="Queued comparative benchmark",
        payload_json=req.model_dump(),
        created_by_id=user_id,
    )
    db.add(job)
    db.commit()
    db.refresh(exp)
    db.refresh(job)

    if run_inline:
        _run_experiment_task_sync(job_uuid, project.id, exp.id, req.model_dump())
        db.refresh(exp)
        db.refresh(job)
    elif settings.REDIS_ENABLED:
        celery_experiment_task.delay(job_uuid, project.id, exp.id, req.model_dump())
    else:
        _executor.submit(
            _run_experiment_task_sync, job_uuid, project.id, exp.id, req.model_dump()
        )
    return exp, job
