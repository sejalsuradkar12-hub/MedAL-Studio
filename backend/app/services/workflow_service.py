"""End-to-end Active Learning, Annotation, Model Training, Inference, and Extension services."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sqlalchemy.orm import Session, joinedload

from app.core.audit import record_audit_event
from app.core.config import get_settings
from app.models.entities import (
    AIPrediction,
    ActiveLearningRound,
    Annotation,
    AnnotationHistory,
    CommitteePrediction,
    ImageRecord,
    LabelClass,
    ModelVersion,
    MultiAnnotatorVote,
    Project,
    SamplingScore,
    SelectedBatchItem,
    TrainingRun,
    User,
)
from app.schemas.schemas import (
    AnnotationSubmitRequest,
    QuerySelectionRequest,
    TrainStartRequest,
)
from ml_engine.evaluation.metrics import AnnotationCostInput, calculate_annotation_cost_report
from ml_engine.extensions.adaptive_weights import compute_adaptive_weights
from ml_engine.extensions.graph_propagation import propagate_labels_knn
from ml_engine.extensions.multi_annotator import evaluate_multi_annotator_votes
from ml_engine.extensions.region_selection import propose_informative_regions
from ml_engine.extensions.semi_supervised import select_high_confidence_pseudo_labels
from ml_engine.hybrid.selector import HybridAcquisitionConfig, HybridSelector
from ml_engine.inference.predictor import (
    generate_gradient_uncertainty_heatmap,
    predict_batch,
    predict_committee,
)
from ml_engine.training.trainer import TrainingConfig, train_medical_model


def _resolve_benchmark_classes(
    db: Session,
    project_id: int,
    images: list[ImageRecord],
) -> list[tuple[ImageRecord, LabelClass]]:
    """Resolve hidden benchmark ground_truth_hint onto project LabelClass without leaking unqueried pool."""
    classes = (
        db.query(LabelClass)
        .filter(LabelClass.project_id == project_id)
        .order_by(LabelClass.sort_order.asc())
        .all()
    )
    cls_by_name = {c.name.lower(): c for c in classes}
    resolved: list[tuple[ImageRecord, LabelClass]] = []
    missing = 0
    for img in images:
        hint = (img.ground_truth_hint or "").strip().lower()
        cls = cls_by_name.get(hint)
        if cls is None:
            missing += 1
        else:
            resolved.append((img, cls))
    if not resolved or missing > 0:
        raise ValueError(
            "Benchmark Auto-Label requires dataset ground-truth labels (folder names or manifest.csv) "
            "for the selected scans. Use Doctor Annotation for unlabeled datasets."
        )
    return resolved


def _apply_benchmark_oracle_labels(
    db: Session,
    project: Project,
    resolved_pairs: list[tuple[ImageRecord, LabelClass]],
    user_id: int,
    round_id: int | None,
    stage_label: str,
) -> int:
    """Verify ONLY the explicitly selected/queried images using benchmark hints; remaining pool stays hidden."""
    now = datetime.now(timezone.utc)
    for img, cls in resolved_pairs:
        prev_status = img.annotation_status
        img.annotation_status = "doctor_verified"
        img.verified_label_id = cls.id
        img.verified_by_id = user_id
        img.verified_at = now

        open_batch = (
            db.query(SelectedBatchItem)
            .filter(SelectedBatchItem.image_id == img.id, SelectedBatchItem.status == "pending_review")
            .order_by(SelectedBatchItem.id.desc())
            .first()
        )
        item_round_id = round_id
        if open_batch is not None:
            open_batch.status = "completed"
            open_batch.assigned_doctor_id = user_id
            if item_round_id is None:
                item_round_id = open_batch.round_id

        db.add(
            Annotation(
                image_id=img.id,
                project_id=project.id,
                label_class_id=cls.id,
                annotator_id=user_id,
                action="initial_label",
                is_verified=True,
                task_type=project.task_type,
                notes=f"Benchmark Auto-Label ({stage_label}); remaining unlabeled pool kept hidden.",
                time_spent_seconds=0.0,
                round_id=item_round_id,
            )
        )
        db.add(
            AnnotationHistory(
                image_id=img.id,
                actor_type="benchmark_oracle",
                actor_id=user_id,
                previous_status=prev_status,
                new_status="doctor_verified",
                new_label=cls.name,
                notes=f"Auto-labeled in {stage_label} benchmark mode (remaining pool hidden).",
            )
        )
    return len(resolved_pairs)


def select_initial_annotation_pool(
    db: Session,
    project: Project,
    user_id: int,
    initial_percent: float | None = None,
    seed: int = 42,
    annotation_mode: str = "doctor",
) -> ActiveLearningRound:
    """
    Step 3 of Workflow: Select configured initial percentage (default 20%) strictly from
    eligible train_pool unlabeled images (NEVER from val or untouched test splits).
    In 'doctor' mode, queues them for manual annotation; in 'benchmark_auto' mode,
    auto-labels ONLY that initial subset from benchmark hints while keeping the rest hidden.
    """
    pct = initial_percent if initial_percent is not None else project.initial_label_percent
    eligible = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.annotation_status == "unlabeled",
            ImageRecord.verified_label_id.is_(None),
        )
        .order_by(ImageRecord.id.asc())
        .all()
    )
    if not eligible:
        raise ValueError("No unlabeled images available in the eligible training pool.")

    n_select = max(1, min(len(eligible), int(round(len(eligible) * (pct / 100.0)))))
    rng = np.random.default_rng(seed)

    # Encourage class representation when benchmark hints exist so initial seed covers classes
    if annotation_mode == "benchmark_auto":
        by_hint: dict[str, list[int]] = {}
        for idx, img in enumerate(eligible):
            if img.ground_truth_hint:
                by_hint.setdefault(img.ground_truth_hint.strip().lower(), []).append(idx)
        chosen_list: list[int] = []
        for idxs in by_hint.values():
            if len(chosen_list) < n_select:
                chosen_list.append(int(rng.choice(idxs)))
        remaining = [i for i in range(len(eligible)) if i not in set(chosen_list)]
        if len(chosen_list) < n_select and remaining:
            extra = rng.choice(remaining, size=min(len(remaining), n_select - len(chosen_list)), replace=False)
            chosen_list.extend(int(i) for i in extra)
        chosen_indices = sorted(chosen_list)
    else:
        chosen_indices = sorted(int(i) for i in rng.choice(len(eligible), size=n_select, replace=False))

    selected_imgs = [eligible[i] for i in chosen_indices]
    resolved_pairs = (
        _resolve_benchmark_classes(db, project.id, selected_imgs)
        if annotation_mode == "benchmark_auto"
        else []
    )

    last_round = (
        db.query(ActiveLearningRound)
        .filter(ActiveLearningRound.project_id == project.id)
        .order_by(ActiveLearningRound.round_number.desc())
        .first()
    )
    round_num = 0 if last_round is None else last_round.round_number + 1

    is_auto = annotation_mode == "benchmark_auto"
    al_round = ActiveLearningRound(
        project_id=project.id,
        round_number=round_num,
        round_type="initial_seed",
        strategy_used="initial_pool_sampling",
        uncertainty_method=project.uncertainty_method,
        diversity_metric=project.diversity_metric,
        qbc_method=project.qbc_method,
        alpha_weight=0.0,
        beta_weight=0.0,
        gamma_weight=0.0,
        budget_requested=n_select,
        selected_count=len(selected_imgs),
        status="completed" if is_auto else "open",
        notes=(
            f"Initial {pct:.1f}% pool ({len(selected_imgs)}/{len(eligible)} eligible train_pool images) "
            + (
                "auto-labeled via Benchmark Oracle; remaining pool and val/test splits remain hidden."
                if is_auto
                else "queued for doctor verification. Held-out validation/test sets untouched."
            )
        ),
    )
    db.add(al_round)
    db.flush()

    for rank, img in enumerate(selected_imgs, start=1):
        prev_status = img.annotation_status
        img.annotation_status = "awaiting_initial_label"
        db.add(
            SelectedBatchItem(
                round_id=al_round.id,
                image_id=img.id,
                rank=rank,
                status="pending_review",
            )
        )
        db.add(
            SamplingScore(
                round_id=al_round.id,
                image_id=img.id,
                hybrid_score=1.0,
                dominant_factor="initial_seed",
                selection_reason=f"Selected in initial {pct:.1f}% seed batch from eligible training pool.",
                is_selected=True,
                selection_rank=rank,
            )
        )
        db.add(
            AnnotationHistory(
                image_id=img.id,
                actor_type="system",
                actor_id=user_id,
                previous_status=prev_status,
                new_status="awaiting_initial_label",
                notes=f"Queued in Initial Seed Round #{round_num}",
            )
        )

    if is_auto:
        _apply_benchmark_oracle_labels(
            db,
            project,
            resolved_pairs,
            user_id=user_id,
            round_id=al_round.id,
            stage_label=f"Initial {pct:.1f}% Seed",
        )

    record_audit_event(
        db,
        user_id=user_id,
        action="initial_pool_selected",
        resource_type="project",
        resource_id=project.id,
        details={
            "round_id": al_round.id,
            "selected_count": len(selected_imgs),
            "percent": pct,
            "annotation_mode": annotation_mode,
        },
    )
    db.commit()
    db.refresh(al_round)
    return al_round


def auto_label_pending_queue_benchmark(
    db: Session,
    project: Project,
    user_id: int,
) -> int:
    """Auto-label ONLY currently queued train_pool images from benchmark hints; remaining pool stays hidden."""
    pending_imgs = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.verified_label_id.is_(None),
            ImageRecord.annotation_status.in_(["awaiting_initial_label", "awaiting_review"]),
        )
        .order_by(ImageRecord.id.asc())
        .all()
    )
    if not pending_imgs:
        raise ValueError("No pending queued images to auto-label.")

    resolved_pairs = _resolve_benchmark_classes(db, project.id, pending_imgs)
    count = _apply_benchmark_oracle_labels(
        db,
        project,
        resolved_pairs,
        user_id=user_id,
        round_id=None,
        stage_label="Queued Batch",
    )
    record_audit_event(
        db,
        user_id=user_id,
        action="queue_benchmark_autolabeled",
        resource_type="project",
        resource_id=project.id,
        details={"labeled_count": count},
    )
    db.commit()
    return count


def submit_doctor_annotation(
    db: Session,
    image: ImageRecord,
    doctor: User,
    req: AnnotationSubmitRequest,
) -> Annotation:
    """
    Step 4 & Step 9: Record verified human annotation, preserve AI prediction history separately,
    record multi-annotator votes, and remove verified image from unlabeled query pool.
    """
    latest_pred = (
        db.query(AIPrediction)
        .options(joinedload(AIPrediction.predicted_class))
        .filter(AIPrediction.image_id == image.id, AIPrediction.is_latest.is_(True))
        .first()
    )
    prev_status = image.annotation_status
    prev_label = image.verified_label.name if image.verified_label else (
        latest_pred.predicted_class.name if latest_pred else None
    )

    resolved_class: LabelClass | None = None
    if req.action == "accept_ai":
        if latest_pred is None:
            raise ValueError("Cannot accept AI prediction: no AI prediction exists for this image.")
        resolved_class = latest_pred.predicted_class
        new_status = "doctor_verified"
        is_verified = True
        latest_pred.status = "confirmed_by_doctor"
    elif req.action in ("initial_label", "correct_ai"):
        if req.label_class_id is None:
            raise ValueError("label_class_id is required when labeling or correcting.")
        resolved_class = (
            db.query(LabelClass)
            .filter(LabelClass.id == req.label_class_id, LabelClass.project_id == image.project_id)
            .first()
        )
        if resolved_class is None:
            raise ValueError("Invalid label_class_id for this project.")
        new_status = "doctor_corrected" if req.action == "correct_ai" else "doctor_verified"
        is_verified = True
        if latest_pred is not None:
            latest_pred.status = (
                "corrected_by_doctor"
                if resolved_class.id != latest_pred.predicted_class_id
                else "confirmed_by_doctor"
            )
    elif req.action == "reject_ai":
        new_status = "rejected"
        is_verified = False
        if latest_pred is not None:
            latest_pred.status = "rejected_by_doctor"
    else:
        raise ValueError(f"Unsupported action: {req.action}")

    image.annotation_status = new_status
    if is_verified and resolved_class is not None:
        image.verified_label_id = resolved_class.id
        image.verified_by_id = doctor.id
        image.verified_at = datetime.now(timezone.utc)

        # Upsert multi-annotator vote
        existing_vote = (
            db.query(MultiAnnotatorVote)
            .filter(MultiAnnotatorVote.image_id == image.id, MultiAnnotatorVote.doctor_id == doctor.id)
            .first()
        )
        if existing_vote:
            existing_vote.label_class_id = resolved_class.id
            existing_vote.time_spent_seconds = req.time_spent_seconds
            existing_vote.confidence_note = req.notes[:250]
        else:
            db.add(
                MultiAnnotatorVote(
                    image_id=image.id,
                    doctor_id=doctor.id,
                    label_class_id=resolved_class.id,
                    confidence_note=req.notes[:250],
                    time_spent_seconds=req.time_spent_seconds,
                )
            )
    elif req.action == "reject_ai":
        image.verified_label_id = None

    # Find active batch item if any
    open_batch = (
        db.query(SelectedBatchItem)
        .filter(SelectedBatchItem.image_id == image.id, SelectedBatchItem.status == "pending_review")
        .order_by(SelectedBatchItem.id.desc())
        .first()
    )
    round_id = None
    if open_batch is not None:
        open_batch.status = "completed"
        open_batch.assigned_doctor_id = doctor.id
        round_id = open_batch.round_id

    ann = Annotation(
        image_id=image.id,
        project_id=image.project_id,
        label_class_id=resolved_class.id if resolved_class else None,
        annotator_id=doctor.id,
        action=req.action,
        is_verified=is_verified,
        task_type=req.task_type,
        region_payload_json=req.region_payload_json,
        notes=req.notes,
        time_spent_seconds=req.time_spent_seconds,
        round_id=round_id,
    )
    db.add(ann)
    db.flush()

    db.add(
        AnnotationHistory(
            image_id=image.id,
            actor_type="doctor",
            actor_id=doctor.id,
            model_version_id=latest_pred.model_version_id if latest_pred else None,
            previous_status=prev_status,
            new_status=new_status,
            previous_label=prev_label,
            new_label=resolved_class.name if resolved_class else "REJECTED",
            notes=req.notes or f"Action: {req.action}",
        )
    )

    record_audit_event(
        db,
        user_id=doctor.id,
        action="annotation_submitted",
        resource_type="image",
        resource_id=image.id,
        details={"action": req.action, "new_status": new_status, "time_spent_s": req.time_spent_seconds},
    )
    db.commit()
    db.refresh(ann)
    return ann


def _resolve_eval_samples(
    images: list[ImageRecord],
    class_name_to_idx: dict[str, int],
    allow_benchmark_hint: bool,
) -> list[tuple[str, int]]:
    samples: list[tuple[str, int]] = []
    for img in images:
        if img.verified_label is not None:
            idx = class_name_to_idx.get(img.verified_label.name.lower())
            if idx is not None:
                samples.append((img.storage_path, idx))
                continue
        if allow_benchmark_hint and img.ground_truth_hint:
            idx = class_name_to_idx.get(img.ground_truth_hint.lower())
            if idx is not None:
                samples.append((img.storage_path, idx))
    return samples


def execute_training_run(
    db: Session,
    project: Project,
    training_run: TrainingRun,
    req: TrainStartRequest,
    user_id: int,
    progress_cb: Callable[[float, str], None] | None = None,
) -> ModelVersion:
    """
    Step 5 & Step 10: Train/retrain PyTorch classifier on doctor-verified train_pool images,
    save ModelVersion V1/V2..., and run provisional unverified inference on remaining pool.
    """
    settings = get_settings()
    classes = (
        db.query(LabelClass)
        .filter(LabelClass.project_id == project.id)
        .order_by(LabelClass.sort_order.asc())
        .all()
    )
    if len(classes) < 2:
        raise ValueError("Project requires at least 2 label classes before training.")

    class_names = [c.name for c in classes]
    class_name_to_idx = {c.name.lower(): idx for idx, c in enumerate(classes)}

    train_imgs = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.annotation_status.in_(["doctor_verified", "doctor_corrected"]),
            ImageRecord.verified_label_id.is_not(None),
        )
        .all()
    )
    train_samples: list[tuple[str, int]] = []
    for img in train_imgs:
        if img.verified_label is not None:
            idx = class_name_to_idx.get(img.verified_label.name.lower())
            if idx is not None:
                train_samples.append((img.storage_path, idx))

    if len(train_samples) < 2:
        raise ValueError(
            f"Need at least 2 doctor-verified images in train_pool to train (currently {len(train_samples)})."
        )

    val_imgs = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(ImageRecord.project_id == project.id, ImageRecord.split_group == "val")
        .all()
    )
    test_imgs = (
        db.query(ImageRecord)
        .options(joinedload(ImageRecord.verified_label))
        .filter(ImageRecord.project_id == project.id, ImageRecord.split_group == "test")
        .all()
    )

    val_samples = _resolve_eval_samples(
        val_imgs, class_name_to_idx, allow_benchmark_hint=req.bootstrap_benchmark_val_test
    )
    test_samples = _resolve_eval_samples(
        test_imgs, class_name_to_idx, allow_benchmark_hint=req.bootstrap_benchmark_val_test
    )

    training_run.status = "running"
    training_run.started_at = datetime.now(timezone.utc)
    db.commit()

    prev_versions = (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project.id)
        .order_by(ModelVersion.id.asc())
        .all()
    )
    ver_num = len(prev_versions) + 1
    version_tag = f"V{ver_num}"
    out_dir = settings.storage_root / "models" / f"project_{project.id}" / version_tag

    def on_epoch(ep: int, total_ep: int, ep_stats: dict) -> None:
        training_run.epochs_completed = ep
        db.commit()
        if progress_cb:
            progress_cb(
                10.0 + 70.0 * (ep / float(max(1, total_ep))),
                f"Training {version_tag} epoch {ep}/{total_ep} (val_f1={ep_stats.get('val_f1', 0):.3f})",
            )

    cfg = TrainingConfig(
        backbone=training_run.backbone,
        pretrained=req.pretrained,
        image_size=req.image_size,
        epochs=req.epochs,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        use_class_weights=req.use_class_weights,
        device_pref=settings.ML_DEVICE,
        seed=42 + ver_num,
        train_committee=req.train_committee,
        committee_size=3 if req.train_committee else 0,
        committee_epochs=max(2, req.epochs - 1),
    )

    res = train_medical_model(
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        class_names=class_names,
        output_dir=out_dir,
        config=cfg,
        progress_callback=on_epoch,
    )

    for pv in prev_versions:
        pv.is_active = False

    mv = ModelVersion(
        project_id=project.id,
        version_tag=version_tag,
        backbone=training_run.backbone,
        checkpoint_path=res.checkpoint_path,
        committee_paths_json=res.committee_paths,
        is_active=True,
        val_accuracy=res.val_metrics.get("accuracy"),
        val_macro_f1=res.val_metrics.get("macro_f1"),
        val_auroc=res.val_metrics.get("auroc"),
        test_accuracy=res.test_metrics.get("accuracy") if res.test_metrics else None,
        test_macro_f1=res.test_metrics.get("macro_f1") if res.test_metrics else None,
        test_auroc=res.test_metrics.get("auroc") if res.test_metrics else None,
        metrics_json={
            "val": res.val_metrics,
            "test": res.test_metrics,
        },
        training_samples_count=len(train_samples),
    )
    db.add(mv)
    db.flush()

    training_run.model_version_id = mv.id
    training_run.status = "completed"
    training_run.epochs_completed = res.epochs_completed
    training_run.device_used = res.device_used
    training_run.duration_seconds = res.duration_seconds
    training_run.history_json = {
        "train_losses": res.train_losses,
        "val_losses": res.val_losses,
        "val_accuracies": res.val_accuracies,
    }
    training_run.logs_text = "\n".join(res.logs)
    training_run.completed_at = datetime.now(timezone.utc)
    db.commit()

    # Step 6 / Step 11: Predict on remaining unlabeled train_pool images
    if req.run_inference_after:
        if progress_cb:
            progress_cb(85.0, f"Running {version_tag} inference on unlabeled training pool...")
        run_inference_on_unlabeled_pool(
            db=db,
            project=project,
            model_version=mv,
            classes=classes,
            mc_passes=req.mc_dropout_passes,
        )

    record_audit_event(
        db,
        user_id=user_id,
        action="model_trained",
        resource_type="model_version",
        resource_id=mv.id,
        details={
            "project_id": project.id,
            "version_tag": version_tag,
            "backbone": training_run.backbone,
            "val_f1": mv.val_macro_f1,
            "test_f1": mv.test_macro_f1,
        },
    )
    db.commit()
    db.refresh(mv)
    return mv


def run_inference_on_unlabeled_pool(
    db: Session,
    project: Project,
    model_version: ModelVersion,
    classes: list[LabelClass] | None = None,
    mc_passes: int = 0,
) -> int:
    """
    Generate provisional unverified AI predictions on remaining unverified train_pool images.
    Explicitly preserves older prediction versions (is_latest=False, status='superseded')
    and never marks AI predictions as doctor-verified.
    """
    settings = get_settings()
    if classes is None:
        classes = (
            db.query(LabelClass)
            .filter(LabelClass.project_id == project.id)
            .order_by(LabelClass.sort_order.asc())
            .all()
        )
    unlabeled_imgs = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.verified_label_id.is_(None),
            ImageRecord.annotation_status.in_(
                ["unlabeled", "ai_predicted", "awaiting_review", "pseudo_label", "propagated_unverified"]
            ),
        )
        .order_by(ImageRecord.id.asc())
        .all()
    )
    if not unlabeled_imgs:
        return 0

    img_ids = [img.id for img in unlabeled_imgs]
    img_paths = [img.storage_path for img in unlabeled_imgs]
    inf = predict_batch(
        checkpoint_path=model_version.checkpoint_path,
        image_paths=img_paths,
        image_ids=img_ids,
        mc_passes=mc_passes,
        device_pref=settings.ML_DEVICE,
    )

    # Mark older predictions as superseded
    db.query(AIPrediction).filter(
        AIPrediction.image_id.in_(img_ids), AIPrediction.is_latest.is_(True)
    ).update({"is_latest": False, "status": "superseded"}, synchronize_session=False)

    for row_idx, img in enumerate(unlabeled_imgs):
        probs = inf.probs[row_idx]
        pred_idx = int(np.argmax(probs))
        pred_cls = classes[pred_idx]
        conf = float(probs[pred_idx])
        prob_dict = {classes[c_i].name: round(float(probs[c_i]), 4) for c_i in range(len(classes))}

        db.add(
            AIPrediction(
                image_id=img.id,
                model_version_id=model_version.id,
                predicted_class_id=pred_cls.id,
                confidence=round(conf, 4),
                probabilities_json=prob_dict,
                status="provisional_unverified",
                is_latest=True,
            )
        )
        if img.annotation_status == "unlabeled":
            img.annotation_status = "ai_predicted"

    # Store committee predictions if committee checkpoints exist
    if model_version.committee_paths_json:
        c_probs = predict_committee(
            committee_paths=model_version.committee_paths_json,
            image_paths=img_paths,
            image_ids=img_ids,
            device_pref=settings.ML_DEVICE,
        )
        if c_probs is not None:
            for m_idx in range(c_probs.shape[0]):
                for row_idx, img in enumerate(unlabeled_imgs):
                    m_p = c_probs[m_idx, row_idx]
                    m_cls = classes[int(np.argmax(m_p))]
                    db.add(
                        CommitteePrediction(
                            image_id=img.id,
                            model_version_id=model_version.id,
                            member_index=m_idx,
                            member_backbone=model_version.backbone,
                            predicted_class_id=m_cls.id,
                            probabilities_json={
                                classes[c_i].name: round(float(m_p[c_i]), 4)
                                for c_i in range(len(classes))
                            },
                        )
                    )

    db.commit()
    return len(unlabeled_imgs)


def execute_active_learning_selection(
    db: Session,
    project: Project,
    req: QuerySelectionRequest,
    user_id: int,
) -> ActiveLearningRound:
    """
    Step 7 & Step 8: Run Uncertainty, Diversity, QBC, or Hybrid acquisition on unlabeled pool,
    store all candidate scores, create SelectedBatchItem review queue with selection reasons,
    and generate Grad-CAM uncertainty heatmaps for top selected scans.
    """
    settings = get_settings()
    active_model = (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project.id, ModelVersion.is_active.is_(True))
        .order_by(ModelVersion.id.desc())
        .first()
    )
    if active_model is None:
        raise ValueError("No trained model version found. Train an initial model first.")

    classes = (
        db.query(LabelClass)
        .filter(LabelClass.project_id == project.id)
        .order_by(LabelClass.sort_order.asc())
        .all()
    )
    class_id_to_idx = {c.id: idx for idx, c in enumerate(classes)}

    # Exclude already verified images AND already queued pending_review images
    already_queued_ids = {
        row[0]
        for row in db.query(SelectedBatchItem.image_id)
        .join(ActiveLearningRound, SelectedBatchItem.round_id == ActiveLearningRound.id)
        .filter(
            ActiveLearningRound.project_id == project.id,
            SelectedBatchItem.status == "pending_review",
        )
        .all()
    }

    candidates = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.verified_label_id.is_(None),
            ImageRecord.annotation_status.in_(
                ["unlabeled", "ai_predicted", "pseudo_label", "propagated_unverified"]
            ),
        )
        .order_by(ImageRecord.id.asc())
        .all()
    )
    candidates = [img for img in candidates if img.id not in already_queued_ids]
    if not candidates:
        raise ValueError("No eligible unlabeled images remain in the training pool.")

    labeled_imgs = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.verified_label_id.is_not(None),
        )
        .all()
    )
    labeled_class_counts: dict[int, int] = {}
    for li in labeled_imgs:
        if li.verified_label_id in class_id_to_idx:
            c_idx = class_id_to_idx[li.verified_label_id]
            labeled_class_counts[c_idx] = labeled_class_counts.get(c_idx, 0) + 1

    cand_ids = [c.id for c in candidates]
    cand_paths = [c.storage_path for c in candidates]
    strategy = req.strategy or project.active_strategy
    u_method = req.uncertainty_method or project.uncertainty_method
    d_metric = req.diversity_metric or project.diversity_metric
    q_method = req.qbc_method or project.qbc_method
    mc_passes = 6 if u_method == "mc_dropout" else 0

    cand_inf = predict_batch(
        active_model.checkpoint_path,
        cand_paths,
        cand_ids,
        mc_passes=mc_passes,
        device_pref=settings.ML_DEVICE,
    )
    labeled_embs = None
    if labeled_imgs:
        lab_inf = predict_batch(
            active_model.checkpoint_path,
            [l.storage_path for l in labeled_imgs],
            [l.id for l in labeled_imgs],
            device_pref=settings.ML_DEVICE,
        )
        labeled_embs = lab_inf.embeddings

    committee_probs = None
    if active_model.committee_paths_json:
        committee_probs = predict_committee(
            active_model.committee_paths_json,
            cand_paths,
            cand_ids,
            device_pref=settings.ML_DEVICE,
        )

    last_round = (
        db.query(ActiveLearningRound)
        .filter(ActiveLearningRound.project_id == project.id)
        .order_by(ActiveLearningRound.round_number.desc())
        .first()
    )
    round_num = 1 if last_round is None else last_round.round_number + 1

    alpha = req.alpha if req.alpha is not None else project.weight_alpha
    beta = req.beta if req.beta is not None else project.weight_beta
    gamma = req.gamma if req.gamma is not None else project.weight_gamma
    notes = ""

    if strategy == "adaptive_hybrid" or (strategy == "hybrid" and project.adaptive_weights_enabled):
        recent_models = (
            db.query(ModelVersion)
            .filter(ModelVersion.project_id == project.id)
            .order_by(ModelVersion.id.desc())
            .limit(2)
            .all()
        )
        curr_f1 = recent_models[0].val_macro_f1 if len(recent_models) >= 1 else None
        prev_f1 = recent_models[1].val_macro_f1 if len(recent_models) >= 2 else None
        upd = compute_adaptive_weights(
            round_number=round_num,
            prev_val_f1=prev_f1,
            curr_val_f1=curr_f1,
            base_alpha=alpha,
            base_beta=beta,
            base_gamma=gamma,
        )
        alpha, beta, gamma = upd.alpha, upd.beta, upd.gamma
        notes = f"[Experimental Adaptive Weights] {upd.rationale}"

    budget = req.budget or project.query_batch_size
    selector = HybridSelector(
        HybridAcquisitionConfig(
            strategy=strategy,  # type: ignore[arg-type]
            uncertainty_method=u_method,
            diversity_metric=d_metric,
            qbc_method=q_method,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            seed=42 + round_num,
        )
    )
    sel_out = selector.select(
        candidate_ids=cand_ids,
        probs=cand_inf.probs,
        budget=budget,
        unlabeled_embeddings=cand_inf.embeddings,
        labeled_embeddings=labeled_embs,
        committee_probs=committee_probs,
        mc_probs=cand_inf.mc_probs,
        labeled_class_counts=labeled_class_counts,
    )

    eff_a, eff_b, eff_g = sel_out.effective_weights
    al_round = ActiveLearningRound(
        project_id=project.id,
        round_number=round_num,
        round_type="active_query",
        strategy_used=strategy,
        uncertainty_method=u_method,
        diversity_metric=d_metric,
        qbc_method=q_method,
        alpha_weight=eff_a,
        beta_weight=eff_b,
        gamma_weight=eff_g,
        budget_requested=budget,
        selected_count=len(sel_out.selected_items),
        model_version_id=active_model.id,
        status="open",
        notes=notes or f"Active Learning query round #{round_num} using {strategy}.",
    )
    db.add(al_round)
    db.flush()

    selected_by_id = {item.image_id: item for item in sel_out.selected_items}
    img_by_id = {img.id: img for img in candidates}

    # Persist scores for ALL evaluated candidates (enables score distributions!)
    for img_id, sc in sel_out.all_scores.items():
        sel_item = selected_by_id.get(img_id)
        db.add(
            SamplingScore(
                round_id=al_round.id,
                image_id=img_id,
                raw_uncertainty=sc["raw_uncertainty"],
                raw_diversity=sc["raw_diversity"],
                raw_qbc=sc["raw_qbc"],
                norm_uncertainty=sc["norm_uncertainty"],
                norm_diversity=sc["norm_diversity"],
                norm_qbc=sc["norm_qbc"],
                hybrid_score=sc["hybrid_score"],
                dominant_factor=sel_item.dominant_factor if sel_item else "scored",
                selection_reason=sel_item.selection_reason if sel_item else "",
                is_selected=sel_item is not None,
                selection_rank=sel_item.rank if sel_item else None,
            )
        )

    for item in sel_out.selected_items:
        img = img_by_id[item.image_id]
        prev_status = img.annotation_status
        img.annotation_status = "awaiting_review"
        db.add(
            SelectedBatchItem(
                round_id=al_round.id,
                image_id=img.id,
                rank=item.rank,
                status="pending_review",
            )
        )
        db.add(
            AnnotationHistory(
                image_id=img.id,
                actor_type="active_learning",
                actor_id=user_id,
                model_version_id=active_model.id,
                previous_status=prev_status,
                new_status="awaiting_review",
                notes=item.selection_reason,
            )
        )
        if req.generate_heatmaps:
            try:
                hm_path = (
                    settings.storage_root
                    / "heatmaps"
                    / f"project_{project.id}"
                    / f"round_{al_round.round_number}_img_{img.id}.png"
                )
                generate_gradient_uncertainty_heatmap(
                    active_model.checkpoint_path, img.storage_path, hm_path, settings.ML_DEVICE
                )
                img.heatmap_path = str(hm_path)
            except Exception:
                pass

    if req.annotation_mode == "benchmark_auto":
        selected_imgs = [img_by_id[item.image_id] for item in sel_out.selected_items]
        resolved_pairs = _resolve_benchmark_classes(db, project.id, selected_imgs)
        _apply_benchmark_oracle_labels(
            db,
            project,
            resolved_pairs,
            user_id=user_id,
            round_id=al_round.id,
            stage_label=f"AL Round #{round_num}",
        )
        al_round.status = "completed"

    record_audit_event(
        db,
        user_id=user_id,
        action="active_learning_query",
        resource_type="active_learning_round",
        resource_id=al_round.id,
        details={
            "project_id": project.id,
            "strategy": strategy,
            "selected": len(sel_out.selected_items),
            "annotation_mode": req.annotation_mode,
        },
    )
    db.commit()
    db.refresh(al_round)
    return al_round


def compute_project_cost_report(db: Session, project: Project) -> dict[str, Any]:
    total_eligible = (
        db.query(ImageRecord)
        .filter(ImageRecord.project_id == project.id, ImageRecord.split_group == "train_pool")
        .count()
    )
    doctor_annotated = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.annotation_status.in_(["doctor_verified", "doctor_corrected"]),
        )
        .count()
    )
    ai_accepted = (
        db.query(Annotation)
        .filter(Annotation.project_id == project.id, Annotation.action == "accept_ai")
        .count()
    )
    doctor_corrected = (
        db.query(Annotation)
        .filter(Annotation.project_id == project.id, Annotation.action == "correct_ai")
        .count()
    )
    ann_times = [
        row[0]
        for row in db.query(Annotation.time_spent_seconds)
        .filter(Annotation.project_id == project.id)
        .all()
    ]
    compute_times = [
        row[0]
        for row in db.query(TrainingRun.duration_seconds)
        .filter(TrainingRun.project_id == project.id)
        .all()
    ]
    return calculate_annotation_cost_report(
        AnnotationCostInput(
            total_eligible_images=total_eligible,
            doctor_annotated_images=doctor_annotated,
            ai_accepted_images=ai_accepted,
            doctor_corrected_images=doctor_corrected,
            observed_total_annotation_seconds=float(sum(ann_times)),
            total_compute_seconds=float(sum(compute_times)),
            doctor_hourly_rate=project.doctor_hourly_rate_inr,
            assumed_manual_seconds_per_image=project.assumed_manual_sec_per_img,
            compute_cost_per_hour=project.compute_cost_per_hour_inr,
            currency=project.currency,
        )
    )


def apply_semi_supervised_pseudo_labels(
    db: Session, project: Project, confidence_threshold: float, max_candidates: int, user_id: int
) -> dict[str, Any]:
    """Experimental extension: mark high-confidence unlabeled images as provisional pseudo_label."""
    active_model = (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project.id, ModelVersion.is_active.is_(True))
        .first()
    )
    if active_model is None:
        raise ValueError("Train a model version before running pseudo-labeling.")
    classes = (
        db.query(LabelClass)
        .filter(LabelClass.project_id == project.id)
        .order_by(LabelClass.sort_order.asc())
        .all()
    )
    unlabeled = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.verified_label_id.is_(None),
            ImageRecord.annotation_status.in_(["unlabeled", "ai_predicted"]),
        )
        .all()
    )
    if not unlabeled:
        return {"created": 0, "items": []}

    inf = predict_batch(
        active_model.checkpoint_path,
        [u.storage_path for u in unlabeled],
        [u.id for u in unlabeled],
    )
    cands = select_high_confidence_pseudo_labels(
        [u.id for u in unlabeled],
        inf.probs,
        confidence_threshold=confidence_threshold,
        max_candidates=max_candidates,
    )
    img_map = {u.id: u for u in unlabeled}
    created_items = []
    for c in cands:
        img = img_map[c.image_id]
        cls = classes[c.predicted_class_idx]
        prev = img.annotation_status
        img.annotation_status = "pseudo_label"
        db.add(
            AnnotationHistory(
                image_id=img.id,
                actor_type="pseudo_labeler",
                actor_id=user_id,
                model_version_id=active_model.id,
                previous_status=prev,
                new_status="pseudo_label",
                new_label=cls.name,
                notes=f"Experimental provisional pseudo-label (conf={c.confidence:.3f} >= {confidence_threshold}). NOT doctor verified.",
            )
        )
        created_items.append({"image_id": img.id, "label": cls.name, "confidence": c.confidence})
    db.commit()
    return {"created": len(created_items), "items": created_items}


def apply_graph_label_propagation(
    db: Session,
    project: Project,
    k_neighbors: int,
    min_similarity: float,
    min_agreement: float,
    user_id: int,
) -> dict[str, Any]:
    """Experimental extension: FAISS k-NN label propagation from verified scans (strictly unverified)."""
    active_model = (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project.id, ModelVersion.is_active.is_(True))
        .first()
    )
    if active_model is None:
        raise ValueError("Train a model version before running graph propagation.")
    classes = (
        db.query(LabelClass)
        .filter(LabelClass.project_id == project.id)
        .order_by(LabelClass.sort_order.asc())
        .all()
    )
    cls_to_idx = {c.id: i for i, c in enumerate(classes)}

    labeled = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.verified_label_id.is_not(None),
        )
        .all()
    )
    unlabeled = (
        db.query(ImageRecord)
        .filter(
            ImageRecord.project_id == project.id,
            ImageRecord.split_group == "train_pool",
            ImageRecord.verified_label_id.is_(None),
            ImageRecord.annotation_status.in_(["unlabeled", "ai_predicted"]),
        )
        .all()
    )
    if not labeled or not unlabeled:
        return {"propagated": 0, "items": []}

    l_inf = predict_batch(active_model.checkpoint_path, [x.storage_path for x in labeled], [x.id for x in labeled])
    u_inf = predict_batch(active_model.checkpoint_path, [x.storage_path for x in unlabeled], [x.id for x in unlabeled])

    l_indices = [cls_to_idx[x.verified_label_id] for x in labeled if x.verified_label_id in cls_to_idx]
    props = propagate_labels_knn(
        labeled_embeddings=l_inf.embeddings,
        labeled_class_indices=l_indices,
        unlabeled_embeddings=u_inf.embeddings,
        unlabeled_ids=[x.id for x in unlabeled],
        num_classes=len(classes),
        k=k_neighbors,
        min_similarity=min_similarity,
        min_agreement=min_agreement,
    )
    img_map = {u.id: u for u in unlabeled}
    out_items = []
    for p in props:
        img = img_map[p.image_id]
        cls = classes[p.proposed_class_idx]
        prev = img.annotation_status
        img.annotation_status = "propagated_unverified"
        db.add(
            AnnotationHistory(
                image_id=img.id,
                actor_type="graph_propagator",
                actor_id=user_id,
                model_version_id=active_model.id,
                previous_status=prev,
                new_status="propagated_unverified",
                new_label=cls.name,
                notes=f"Experimental FAISS k-NN propagation (sim={p.support_similarity:.3f}, agr={p.neighbor_agreement:.3f}). Unverified.",
            )
        )
        out_items.append(
            {
                "image_id": img.id,
                "label": cls.name,
                "similarity": p.support_similarity,
                "agreement": p.neighbor_agreement,
            }
        )
    db.commit()
    return {"propagated": len(out_items), "items": out_items}
