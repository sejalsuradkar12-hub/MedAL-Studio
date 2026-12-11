"""SQLAlchemy ORM models matching Alembic migration e86b6e6a5d66_initial_schema."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Role(Base):
    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    description: Mapped[str] = mapped_column(String(255), default="", nullable=False)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role_id: Mapped[int] = mapped_column(ForeignKey("roles.id"), nullable=False)
    specialty: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    role: Mapped[Role] = relationship("Role")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True
    )
    action: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    resource_type: Mapped[str] = mapped_column(String(48), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True, nullable=False
    )


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), index=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    modality: Mapped[str] = mapped_column(String(48), default="X-RAY", nullable=False)
    task_type: Mapped[str] = mapped_column(String(32), default="classification", nullable=False)
    initial_label_percent: Mapped[float] = mapped_column(Float, default=20.0, nullable=False)
    val_split_ratio: Mapped[float] = mapped_column(Float, default=0.15, nullable=False)
    test_split_ratio: Mapped[float] = mapped_column(Float, default=0.15, nullable=False)
    active_strategy: Mapped[str] = mapped_column(String(32), default="hybrid", nullable=False)
    uncertainty_method: Mapped[str] = mapped_column(String(32), default="entropy", nullable=False)
    diversity_metric: Mapped[str] = mapped_column(String(24), default="euclidean", nullable=False)
    qbc_method: Mapped[str] = mapped_column(String(32), default="kl_divergence", nullable=False)
    weight_alpha: Mapped[float] = mapped_column(Float, default=0.40, nullable=False)
    weight_beta: Mapped[float] = mapped_column(Float, default=0.30, nullable=False)
    weight_gamma: Mapped[float] = mapped_column(Float, default=0.30, nullable=False)
    adaptive_weights_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    default_backbone: Mapped[str] = mapped_column(String(48), default="resnet18", nullable=False)
    query_batch_size: Mapped[int] = mapped_column(Integer, default=20, nullable=False)
    annotation_budget: Mapped[int] = mapped_column(Integer, default=200, nullable=False)
    target_val_f1: Mapped[float] = mapped_column(Float, default=0.92, nullable=False)
    doctor_hourly_rate_inr: Mapped[float] = mapped_column(Float, default=2500.0, nullable=False)
    assumed_manual_sec_per_img: Mapped[float] = mapped_column(Float, default=45.0, nullable=False)
    compute_cost_per_hour_inr: Mapped[float] = mapped_column(Float, default=120.0, nullable=False)
    currency: Mapped[str] = mapped_column(String(12), default="INR", nullable=False)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    label_classes: Mapped[list["LabelClass"]] = relationship(
        "LabelClass",
        order_by="LabelClass.sort_order.asc()",
        cascade="all, delete-orphan",
    )


class BackgroundJob(Base):
    __tablename__ = "background_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_uuid: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=True
    )
    job_type: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(24), index=True, default="pending", nullable=False)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    current_step: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    result_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="batch", nullable=False)
    modality: Mapped[str] = mapped_column(String(48), default="X-RAY", nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, default="processing", nullable=False)
    total_files: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    accepted_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duplicate_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    invalid_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    preprocess_size: Mapped[int] = mapped_column(Integer, default=128, nullable=False)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ExperimentConfig(Base):
    __tablename__ = "experiment_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    experiment_type: Mapped[str] = mapped_column(String(48), nullable=False)
    initial_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    rounds: Mapped[int] = mapped_column(Integer, nullable=False)
    query_budget: Mapped[int] = mapped_column(Integer, nullable=False)
    backbone: Mapped[str] = mapped_column(String(48), nullable=False)
    epochs: Mapped[int] = mapped_column(Integer, nullable=False)
    strategies_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="pending", nullable=False)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    results: Mapped[list["ExperimentResult"]] = relationship(
        "ExperimentResult",
        order_by="ExperimentResult.id.asc()",
        cascade="all, delete-orphan",
    )


class LabelClass(Base):
    __tablename__ = "label_classes"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_project_class_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    color_hex: Mapped[str] = mapped_column(String(16), default="#0ea5e9", nullable=False)
    description: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    sort_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    version_tag: Mapped[str] = mapped_column(String(24), nullable=False)
    backbone: Mapped[str] = mapped_column(String(48), nullable=False)
    checkpoint_path: Mapped[str] = mapped_column(String(512), nullable=False)
    committee_paths_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    val_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_auroc: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_auroc: Mapped[float | None] = mapped_column(Float, nullable=True)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    training_samples_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ReviewAssignment(Base):
    __tablename__ = "review_assignments"
    __table_args__ = (UniqueConstraint("project_id", "doctor_id", name="uq_project_doctor"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    doctor_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    assigned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    doctor: Mapped[User] = relationship("User")


class ActiveLearningRound(Base):
    __tablename__ = "active_learning_rounds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    round_number: Mapped[int] = mapped_column(Integer, nullable=False)
    round_type: Mapped[str] = mapped_column(String(32), nullable=False)
    strategy_used: Mapped[str] = mapped_column(String(32), nullable=False)
    uncertainty_method: Mapped[str] = mapped_column(String(32), nullable=False)
    diversity_metric: Mapped[str] = mapped_column(String(24), nullable=False)
    qbc_method: Mapped[str] = mapped_column(String(32), nullable=False)
    alpha_weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    beta_weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    gamma_weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    budget_requested: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    selected_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(24), default="open", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ExperimentResult(Base):
    __tablename__ = "experiment_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_config_id: Mapped[int] = mapped_column(
        ForeignKey("experiment_configs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    strategy_label: Mapped[str] = mapped_column(String(80), nullable=False)
    strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    alpha: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    beta: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    gamma: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    curve_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    final_accuracy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    final_macro_f1: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class PatientMetadata(Base):
    __tablename__ = "patient_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False
    )
    pseudo_patient_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    modality: Mapped[str] = mapped_column(String(48), default="X-RAY", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ImageRecord(Base):
    __tablename__ = "images"
    __table_args__ = (
        Index("ix_images_project_status_split", "project_id", "annotation_status", "split_group"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False
    )
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    patient_meta_id: Mapped[int | None] = mapped_column(
        ForeignKey("patient_metadata.id", ondelete="SET NULL"), nullable=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    thumbnail_path: Mapped[str] = mapped_column(String(512), nullable=False)
    heatmap_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    channels: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    modality: Mapped[str] = mapped_column(String(48), default="X-RAY", nullable=False)
    is_dicom: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    perceptual_dhash: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    split_group: Mapped[str] = mapped_column(String(24), index=True, default="train_pool", nullable=False)
    annotation_status: Mapped[str] = mapped_column(
        String(32), index=True, default="unlabeled", nullable=False
    )
    ground_truth_hint: Mapped[str | None] = mapped_column(String(80), nullable=True)
    verified_label_id: Mapped[int | None] = mapped_column(
        ForeignKey("label_classes.id", ondelete="SET NULL"), nullable=True
    )
    verified_by_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    verified_label: Mapped[LabelClass | None] = relationship("LabelClass")


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    round_id: Mapped[int | None] = mapped_column(
        ForeignKey("active_learning_rounds.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(24), index=True, default="queued", nullable=False)
    backbone: Mapped[str] = mapped_column(String(48), nullable=False)
    epochs: Mapped[int] = mapped_column(Integer, nullable=False)
    epochs_completed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    batch_size: Mapped[int] = mapped_column(Integer, nullable=False)
    learning_rate: Mapped[float] = mapped_column(Float, nullable=False)
    image_size: Mapped[int] = mapped_column(Integer, nullable=False)
    use_class_weights: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    train_committee: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    device_used: Mapped[str] = mapped_column(String(32), default="cpu", nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    history_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    logs_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class AIPrediction(Base):
    __tablename__ = "ai_predictions"
    __table_args__ = (Index("ix_pred_image_latest", "image_id", "is_latest"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    predicted_class_id: Mapped[int] = mapped_column(
        ForeignKey("label_classes.id", ondelete="CASCADE"), nullable=False
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    probabilities_json: Mapped[dict[str, float]] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="provisional_unverified", nullable=False)
    is_latest: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    predicted_class: Mapped[LabelClass] = relationship("LabelClass")


class AnnotationHistory(Base):
    __tablename__ = "annotation_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    actor_type: Mapped[str] = mapped_column(String(32), nullable=False)
    actor_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    previous_status: Mapped[str] = mapped_column(String(32), nullable=False)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    new_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Annotation(Base):
    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    label_class_id: Mapped[int | None] = mapped_column(
        ForeignKey("label_classes.id", ondelete="SET NULL"), nullable=True
    )
    annotator_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    task_type: Mapped[str] = mapped_column(String(32), default="classification", nullable=False)
    region_payload_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    time_spent_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    round_id: Mapped[int | None] = mapped_column(
        ForeignKey("active_learning_rounds.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    label_class: Mapped[LabelClass | None] = relationship("LabelClass")
    annotator: Mapped[User] = relationship("User")


class CommitteePrediction(Base):
    __tablename__ = "committee_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    member_index: Mapped[int] = mapped_column(Integer, nullable=False)
    member_backbone: Mapped[str] = mapped_column(String(48), nullable=False)
    predicted_class_id: Mapped[int] = mapped_column(
        ForeignKey("label_classes.id", ondelete="CASCADE"), nullable=False
    )
    probabilities_json: Mapped[dict[str, float]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class MultiAnnotatorVote(Base):
    __tablename__ = "multi_annotator_votes"
    __table_args__ = (UniqueConstraint("image_id", "doctor_id", name="uq_image_doctor_vote"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    doctor_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    label_class_id: Mapped[int] = mapped_column(
        ForeignKey("label_classes.id", ondelete="CASCADE"), nullable=False
    )
    confidence_note: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    time_spent_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class SamplingScore(Base):
    __tablename__ = "sampling_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    round_id: Mapped[int] = mapped_column(
        ForeignKey("active_learning_rounds.id", ondelete="CASCADE"), index=True, nullable=False
    )
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    raw_uncertainty: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    raw_diversity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    raw_qbc: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    norm_uncertainty: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    norm_diversity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    norm_qbc: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    hybrid_score: Mapped[float] = mapped_column(Float, index=True, default=0.0, nullable=False)
    dominant_factor: Mapped[str] = mapped_column(String(32), default="scored", nullable=False)
    selection_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_selected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    selection_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class SelectedBatchItem(Base):
    __tablename__ = "selected_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    round_id: Mapped[int] = mapped_column(
        ForeignKey("active_learning_rounds.id", ondelete="CASCADE"), index=True, nullable=False
    )
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), index=True, default="pending_review", nullable=False)
    assigned_doctor_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
