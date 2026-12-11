export type RoleName = 'admin' | 'doctor' | 'viewer';

export interface User {
  id: number;
  email: string;
  full_name: string;
  role: RoleName;
  specialty?: string | null;
  is_active: boolean;
  created_at: string;
}

export interface LabelClass {
  id: number;
  name: string;
  color_hex: string;
  description: string;
  sort_order: number;
}

export interface Project {
  id: number;
  name: string;
  description: string;
  modality: string;
  task_type: string;
  initial_label_percent: number;
  val_split_ratio: number;
  test_split_ratio: number;
  active_strategy: string;
  uncertainty_method: string;
  diversity_metric: string;
  qbc_method: string;
  weight_alpha: number;
  weight_beta: number;
  weight_gamma: number;
  adaptive_weights_enabled: boolean;
  default_backbone: string;
  query_batch_size: number;
  annotation_budget: number;
  target_val_f1: number;
  doctor_hourly_rate_inr: number;
  assumed_manual_sec_per_img: number;
  compute_cost_per_hour_inr: number;
  currency: string;
  created_by_id: number;
  created_at: string;
  label_classes: LabelClass[];
}

export interface Dataset {
  id: number;
  project_id: number;
  name: string;
  description: string;
  source_type: string;
  modality: string;
  status: string;
  total_files: number;
  accepted_images: number;
  duplicate_count: number;
  invalid_count: number;
  preprocess_size: number;
  created_at: string;
}

export interface ImageSummary {
  id: number;
  dataset_id: number;
  project_id: number;
  filename: string;
  width: number;
  height: number;
  modality: string;
  is_dicom: boolean;
  split_group: string;
  annotation_status: string;
  verified_label_id: number | null;
  verified_label_name: string | null;
  ai_predicted_label_id?: number | null;
  ai_predicted_label_name: string | null;
  ai_confidence: number | null;
  ai_status: string | null;
  probabilities?: Record<string, number>;
  uncertainty_score: number | null;
  diversity_score: number | null;
  qbc_score: number | null;
  hybrid_score: number | null;
  dominant_factor?: string | null;
  selection_reason: string | null;
  has_heatmap: boolean;
  created_at?: string;
}

export interface ImageDetail extends ImageSummary {
  probabilities: Record<string, number>;
  committee_votes: Array<{
    member_index: number;
    backbone: string;
    probabilities: Record<string, number>;
  }>;
  metadata_json: Record<string, unknown>;
  multi_annotator_summary: {
    annotator_count: number;
    has_conflict: boolean;
    consensus_label: string | null;
    agreement_ratio: number;
    vote_counts: Record<string, number>;
    requires_adjudication: boolean;
  } | null;
  region_proposals: Array<{
    x: number;
    y: number;
    width: number;
    height: number;
    importance_score: number;
  }>;
}

export interface ModelMetricsDetail {
  accuracy: number;
  precision: number;
  recall: number;
  macro_f1: number;
  balanced_accuracy: number;
  auroc: number | null;
  sensitivity: number;
  specificity: number;
  ece: number;
  class_wise_f1: Record<string, number>;
  confusion_matrix: number[][];
}

export interface ModelVersion {
  id: number;
  project_id: number;
  version_tag: string;
  backbone: string;
  is_active: boolean;
  val_accuracy: number | null;
  val_macro_f1: number | null;
  val_auroc: number | null;
  test_accuracy: number | null;
  test_macro_f1: number | null;
  test_auroc: number | null;
  metrics_json: {
    val?: ModelMetricsDetail;
    test?: ModelMetricsDetail | null;
  };
  training_samples_count: number;
  created_at: string;
}

export interface TrainingRun {
  id: number;
  project_id: number;
  model_version_id: number | null;
  status: string;
  backbone: string;
  epochs: number;
  epochs_completed: number;
  batch_size: number;
  learning_rate: number;
  image_size: number;
  use_class_weights: boolean;
  train_committee: boolean;
  device_used: string;
  duration_seconds: number;
  history_json: {
    train_losses?: number[];
    val_losses?: number[];
    val_accuracies?: number[];
  };
  logs_text: string;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface ActiveLearningRound {
  id: number;
  project_id: number;
  round_number: number;
  round_type: string;
  strategy_used: string;
  uncertainty_method: string;
  diversity_metric: string;
  qbc_method: string;
  alpha_weight: number;
  beta_weight: number;
  gamma_weight: number;
  budget_requested: number;
  selected_count: number;
  model_version_id: number | null;
  status: string;
  notes: string;
  created_at: string;
}

export interface CostReport {
  currency: string;
  total_eligible_images: number;
  doctor_annotated_images: number;
  ai_accepted_images: number;
  doctor_corrected_images: number;
  measured_annotation_seconds: number;
  avg_annotation_seconds_per_image: number;
  time_measurement_basis: string;
  assumptions: {
    doctor_hourly_rate: number;
    assumed_manual_seconds_per_image: number;
    compute_cost_per_hour: number;
  };
  baseline_manual_hours: number;
  baseline_manual_cost: number;
  actual_doctor_hours: number;
  actual_doctor_cost: number;
  actual_compute_cost: number;
  total_actual_cost: number;
  estimated_cost_savings: number;
  estimated_cost_savings_percent: number;
  labeling_effort_reduction_percent: number;
}

export interface Experiment {
  id: number;
  project_id: number;
  name: string;
  experiment_type: string;
  initial_fraction: number;
  rounds: number;
  query_budget: number;
  backbone: string;
  epochs: number;
  status: string;
  created_at: string;
  results: Array<{
    id: number;
    strategy_label: string;
    strategy: string;
    alpha: number;
    beta: number;
    gamma: number;
    curve_json: Array<{
      round: number;
      labeled_count: number;
      labeled_percent: number;
      accuracy: number;
      macro_f1: number;
      auroc: number | null;
      balanced_accuracy: number;
      ece: number;
    }>;
    final_accuracy: number;
    final_macro_f1: number;
  }>;
}

export interface BackgroundJob {
  id: number;
  job_uuid: string;
  project_id: number | null;
  job_type: string;
  status: string;
  progress_percent: number;
  current_step: string;
  result_json: Record<string, unknown>;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}
