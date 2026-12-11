"""Pydantic v2 request and response schemas for MedAL Studio API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, model_validator


# --- Auth & Users ---
class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)
    role: Literal["admin", "doctor", "viewer"] = "doctor"
    specialty: str | None = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    specialty: str | None = None
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class UserUpdateRequest(BaseModel):
    full_name: str | None = None
    specialty: str | None = None
    role: Literal["admin", "doctor", "viewer"] | None = None
    is_active: bool | None = None


# --- Projects ---
class LabelClassIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    color_hex: str = "#0ea5e9"
    description: str = ""


class LabelClassOut(BaseModel):
    id: int
    name: str
    color_hex: str
    description: str
    sort_order: int


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    description: str = ""
    modality: str = "X-RAY"
    task_type: Literal["classification", "detection", "segmentation"] = "classification"
    initial_label_percent: float = Field(default=20.0, ge=5.0, le=80.0)
    val_split_ratio: float = Field(default=0.15, ge=0.05, le=0.35)
    test_split_ratio: float = Field(default=0.15, ge=0.05, le=0.35)
    active_strategy: Literal[
        "random", "uncertainty", "diversity", "qbc", "hybrid", "adaptive_hybrid"
    ] = "hybrid"
    uncertainty_method: Literal["least_confidence", "margin", "entropy", "mc_dropout"] = "entropy"
    diversity_metric: Literal["euclidean", "cosine"] = "euclidean"
    qbc_method: Literal["vote_entropy", "kl_divergence", "jensen_shannon"] = "kl_divergence"
    weight_alpha: float = Field(default=0.40, ge=0.0, le=1.0)
    weight_beta: float = Field(default=0.30, ge=0.0, le=1.0)
    weight_gamma: float = Field(default=0.30, ge=0.0, le=1.0)
    adaptive_weights_enabled: bool = False
    default_backbone: Literal["resnet18", "resnet50", "efficientnet_b0", "conv_lite"] = "resnet18"
    query_batch_size: int = Field(default=20, ge=1, le=500)
    annotation_budget: int = Field(default=200, ge=1, le=50000)
    target_val_f1: float = Field(default=0.92, ge=0.1, le=1.0)
    doctor_hourly_rate_inr: float = Field(default=2500.0, ge=1.0)
    assumed_manual_sec_per_img: float = Field(default=45.0, ge=1.0)
    compute_cost_per_hour_inr: float = Field(default=120.0, ge=0.0)
    classes: list[LabelClassIn] = Field(
        default_factory=lambda: [
            LabelClassIn(name="Normal", color_hex="#10b981"),
            LabelClassIn(name="Abnormal", color_hex="#ef4444"),
        ]
    )

    @model_validator(mode="after")
    def validate_weights(self) -> "ProjectCreate":
        if self.active_strategy in ("hybrid", "adaptive_hybrid"):
            total = self.weight_alpha + self.weight_beta + self.weight_gamma
            if abs(total - 1.0) > 1e-2:
                raise ValueError("weight_alpha + weight_beta + weight_gamma must equal 1.0")
        return self


class ProjectUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    modality: str | None = None
    initial_label_percent: float | None = Field(default=None, ge=5.0, le=80.0)
    active_strategy: Literal[
        "random", "uncertainty", "diversity", "qbc", "hybrid", "adaptive_hybrid"
    ] | None = None
    uncertainty_method: Literal["least_confidence", "margin", "entropy", "mc_dropout"] | None = None
    diversity_metric: Literal["euclidean", "cosine"] | None = None
    qbc_method: Literal["vote_entropy", "kl_divergence", "jensen_shannon"] | None = None
    weight_alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    weight_beta: float | None = Field(default=None, ge=0.0, le=1.0)
    weight_gamma: float | None = Field(default=None, ge=0.0, le=1.0)
    adaptive_weights_enabled: bool | None = None
    default_backbone: Literal["resnet18", "resnet50", "efficientnet_b0", "conv_lite"] | None = None
    query_batch_size: int | None = Field(default=None, ge=1, le=500)
    annotation_budget: int | None = Field(default=None, ge=1, le=50000)
    target_val_f1: float | None = Field(default=None, ge=0.1, le=1.0)
    doctor_hourly_rate_inr: float | None = Field(default=None, ge=1.0)
    assumed_manual_sec_per_img: float | None = Field(default=None, ge=1.0)
    compute_cost_per_hour_inr: float | None = Field(default=None, ge=0.0)


class ProjectOut(BaseModel):
    id: int
    name: str
    description: str
    modality: str
    task_type: str
    initial_label_percent: float
    val_split_ratio: float
    test_split_ratio: float
    active_strategy: str
    uncertainty_method: str
    diversity_metric: str
    qbc_method: str
    weight_alpha: float
    weight_beta: float
    weight_gamma: float
    adaptive_weights_enabled: bool
    default_backbone: str
    query_batch_size: int
    annotation_budget: int
    target_val_f1: float
    doctor_hourly_rate_inr: float
    assumed_manual_sec_per_img: float
    compute_cost_per_hour_inr: float
    currency: str
    created_by_id: int
    created_at: datetime
    label_classes: list[LabelClassOut] = []


# --- Datasets & Images ---
class DatasetOut(BaseModel):
    id: int
    project_id: int
    name: str
    description: str
    source_type: str
    modality: str
    status: str
    total_files: int
    accepted_images: int
    duplicate_count: int
    invalid_count: int
    preprocess_size: int
    created_at: datetime


class DatasetStatsOut(BaseModel):
    dataset_id: int
    total_images: int
    split_counts: dict[str, int]
    status_counts: dict[str, int]
    verified_class_distribution: dict[str, int]
    modality_counts: dict[str, int]
    avg_dimensions: dict[str, float]


class ImageSummaryOut(BaseModel):
    id: int
    dataset_id: int
    project_id: int
    filename: str
    width: int
    height: int
    modality: str
    is_dicom: bool
    split_group: str
    annotation_status: str
    verified_label_id: int | None = None
    verified_label_name: str | None = None
    ai_predicted_label_name: str | None = None
    ai_confidence: float | None = None
    ai_status: str | None = None
    uncertainty_score: float | None = None
    diversity_score: float | None = None
    qbc_score: float | None = None
    hybrid_score: float | None = None
    selection_reason: str | None = None
    has_heatmap: bool = False
    created_at: datetime


class ImageDetailOut(ImageSummaryOut):
    probabilities: dict[str, float] = {}
    committee_votes: list[dict[str, Any]] = []
    metadata_json: dict[str, Any] = {}
    multi_annotator_summary: dict[str, Any] | None = None
    region_proposals: list[dict[str, Any]] = []


# --- Annotations ---
class AnnotationSubmitRequest(BaseModel):
    action: Literal["initial_label", "accept_ai", "correct_ai", "reject_ai"]
    label_class_id: int | None = None
    notes: str = ""
    time_spent_seconds: float = Field(default=15.0, ge=0.0, le=7200.0)
    region_payload_json: dict[str, Any] | None = None
    task_type: Literal["classification", "detection", "segmentation"] = "classification"


class AnnotationOut(BaseModel):
    id: int
    image_id: int
    project_id: int
    label_class_id: int | None
    label_name: str | None = None
    annotator_id: int
    annotator_name: str | None = None
    action: str
    is_verified: bool
    notes: str
    time_spent_seconds: float
    created_at: datetime


class AnnotationHistoryOut(BaseModel):
    id: int
    image_id: int
    actor_type: str
    actor_name: str | None = None
    previous_status: str
    new_status: str
    previous_label: str | None = None
    new_label: str | None = None
    notes: str
    created_at: datetime


# --- Training & Models ---
class TrainStartRequest(BaseModel):
    backbone: Literal["resnet18", "resnet50", "efficientnet_b0", "conv_lite"] | None = None
    epochs: int = Field(default=6, ge=1, le=100)
    batch_size: int = Field(default=16, ge=2, le=128)
    learning_rate: float = Field(default=3e-4, gt=0.0, le=0.1)
    image_size: int = Field(default=128, ge=32, le=512)
    use_class_weights: bool = True
    train_committee: bool = True
    pretrained: bool = False
    run_inference_after: bool = True
    mc_dropout_passes: int = Field(default=0, ge=0, le=20)
    bootstrap_benchmark_val_test: bool = True


class TrainingRunOut(BaseModel):
    id: int
    project_id: int
    model_version_id: int | None
    status: str
    backbone: str
    epochs: int
    epochs_completed: int
    batch_size: int
    learning_rate: float
    image_size: int
    use_class_weights: bool
    train_committee: bool
    device_used: str
    duration_seconds: float
    history_json: dict[str, Any]
    logs_text: str
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class ModelVersionOut(BaseModel):
    id: int
    project_id: int
    version_tag: str
    backbone: str
    is_active: bool
    val_accuracy: float | None = None
    val_macro_f1: float | None = None
    val_auroc: float | None = None
    test_accuracy: float | None = None
    test_macro_f1: float | None = None
    test_auroc: float | None = None
    metrics_json: dict[str, Any] = {}
    training_samples_count: int
    created_at: datetime


# --- Active Learning ---
class QuerySelectionRequest(BaseModel):
    strategy: Literal[
        "random", "uncertainty", "diversity", "qbc", "hybrid", "adaptive_hybrid"
    ] | None = None
    uncertainty_method: Literal["least_confidence", "margin", "entropy", "mc_dropout"] | None = None
    diversity_metric: Literal["euclidean", "cosine"] | None = None
    qbc_method: Literal["vote_entropy", "kl_divergence", "jensen_shannon"] | None = None
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    beta: float | None = Field(default=None, ge=0.0, le=1.0)
    gamma: float | None = Field(default=None, ge=0.0, le=1.0)
    budget: int | None = Field(default=None, ge=1, le=1000)
    generate_heatmaps: bool = True
    annotation_mode: Literal["doctor", "benchmark_auto"] = "doctor"


class InitialPoolRequest(BaseModel):
    initial_percent: float | None = Field(default=None, ge=5.0, le=80.0)
    seed: int = 42
    annotation_mode: Literal["doctor", "benchmark_auto"] = "doctor"


class ActiveLearningRoundOut(BaseModel):
    id: int
    project_id: int
    round_number: int
    round_type: str
    strategy_used: str
    uncertainty_method: str
    diversity_metric: str
    qbc_method: str
    alpha_weight: float
    beta_weight: float
    gamma_weight: float
    budget_requested: int
    selected_count: int
    model_version_id: int | None
    status: str
    notes: str
    created_at: datetime


# --- Research Experiments & Cost ---
class ExperimentRunRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    experiment_type: Literal["strategy_comparison", "ablation_study"] = "strategy_comparison"
    initial_fraction: float = Field(default=0.20, ge=0.05, le=0.50)
    rounds: int = Field(default=3, ge=1, le=10)
    query_budget: int = Field(default=8, ge=1, le=200)
    backbone: Literal["resnet18", "conv_lite", "efficientnet_b0"] = "conv_lite"
    epochs: int = Field(default=5, ge=1, le=30)


class ExperimentResultOut(BaseModel):
    id: int
    strategy_label: str
    strategy: str
    alpha: float
    beta: float
    gamma: float
    curve_json: list[dict[str, Any]]
    final_accuracy: float
    final_macro_f1: float


class ExperimentOut(BaseModel):
    id: int
    project_id: int
    name: str
    experiment_type: str
    initial_fraction: float
    rounds: int
    query_budget: int
    backbone: str
    epochs: int
    status: str
    created_at: datetime
    results: list[ExperimentResultOut] = []


class CostConfigInput(BaseModel):
    doctor_hourly_rate_inr: float | None = Field(default=None, ge=1.0)
    assumed_manual_sec_per_img: float | None = Field(default=None, ge=1.0)
    compute_cost_per_hour_inr: float | None = Field(default=None, ge=0.0)


# --- Jobs & Extensions ---
class BackgroundJobOut(BaseModel):
    id: int
    job_uuid: str
    project_id: int | None
    job_type: str
    status: str
    progress_percent: float
    current_step: str
    result_json: dict[str, Any]
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class PseudoLabelRequest(BaseModel):
    confidence_threshold: float = Field(default=0.90, ge=0.5, le=0.999)
    max_candidates: int = Field(default=100, ge=1, le=2000)


class GraphPropagationRequest(BaseModel):
    k_neighbors: int = Field(default=5, ge=1, le=25)
    min_similarity: float = Field(default=0.75, ge=0.1, le=0.99)
    min_agreement: float = Field(default=0.70, ge=0.5, le=1.0)
