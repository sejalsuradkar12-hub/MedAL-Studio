"""Comprehensive evaluation metrics, ECE, segmentation metrics, and INR annotation cost estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over predicted confidence bins."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """
    Compute complete clinical research classification metrics:
    Accuracy, Precision, Recall, Macro F1, Class-wise F1, AUROC,
    Sensitivity, Specificity, Balanced Accuracy, Confusion Matrix, ECE.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    if len(yt) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "macro_f1": 0.0,
            "balanced_accuracy": 0.0,
            "auroc": None,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "ece": 0.0,
            "class_wise_f1": {name: 0.0 for name in class_names},
            "confusion_matrix": [[0] * n_classes for _ in range(n_classes)],
        }

    preds = np.argmax(pr, axis=1)
    acc = float(accuracy_score(yt, preds))
    prec = float(precision_score(yt, preds, labels=labels, average="macro", zero_division=0))
    rec = float(recall_score(yt, preds, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(yt, preds, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt, preds)) if len(np.unique(yt)) > 1 else acc

    per_class_f1 = f1_score(yt, preds, labels=labels, average=None, zero_division=0)
    class_wise_f1 = {
        class_names[i]: round(float(per_class_f1[i]), 4) for i in range(n_classes)
    }

    cm = confusion_matrix(yt, preds, labels=labels)
    # Macro sensitivity (recall) and macro specificity across classes
    sensitivities = []
    specificities = []
    total = float(np.sum(cm))
    for i in range(n_classes):
        tp = float(cm[i, i])
        fn = float(np.sum(cm[i, :]) - tp)
        fp = float(np.sum(cm[:, i]) - tp)
        tn = max(0.0, total - tp - fn - fp)
        sensitivities.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

    auroc: float | None = None
    try:
        present = np.unique(yt)
        if len(present) == 2 and n_classes == 2:
            auroc = float(roc_auc_score(yt, pr[:, 1]))
        elif len(present) >= 2 and len(present) == n_classes:
            auroc = float(roc_auc_score(yt, pr, multi_class="ovr", average="macro"))
    except Exception:
        auroc = None

    ece = compute_ece(yt, pr)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "sensitivity": round(float(np.mean(sensitivities)), 4),
        "specificity": round(float(np.mean(specificities)), 4),
        "ece": round(ece, 4),
        "class_wise_f1": class_wise_f1,
        "confusion_matrix": cm.tolist(),
    }


def compute_segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """
    Future segmentation support: Dice Similarity Coefficient (DSC), IoU, and boundary HD95.
    """
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    inter = float(np.sum(p & g))
    union = float(np.sum(p | g))
    denom = float(np.sum(p) + np.sum(g))
    dsc = (2.0 * inter / denom) if denom > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0

    # Approximate 95th-percentile Hausdorff distance on boundary coordinates
    hd95 = 0.0
    if np.any(p) and np.any(g):
        p_pts = np.argwhere(p)
        g_pts = np.argwhere(g)
        if len(p_pts) > 500:
            p_pts = p_pts[np.linspace(0, len(p_pts) - 1, 500, dtype=int)]
        if len(g_pts) > 500:
            g_pts = g_pts[np.linspace(0, len(g_pts) - 1, 500, dtype=int)]
        dmat = np.linalg.norm(p_pts[:, None, :] - g_pts[None, :, :], axis=2)
        d1 = np.min(dmat, axis=1)
        d2 = np.min(dmat, axis=0)
        hd95 = float(np.percentile(np.concatenate([d1, d2]), 95))
    elif np.any(p) != np.any(g):
        hd95 = float(max(p.shape))

    return {"dice": round(dsc, 4), "iou": round(iou, 4), "hd95": round(hd95, 4)}


@dataclass
class AnnotationCostInput:
    total_eligible_images: int
    doctor_annotated_images: int
    ai_accepted_images: int
    doctor_corrected_images: int
    observed_total_annotation_seconds: float
    total_compute_seconds: float
    doctor_hourly_rate: float = 2500.0
    assumed_manual_seconds_per_image: float = 45.0
    compute_cost_per_hour: float = 120.0
    currency: str = "INR"


def calculate_annotation_cost_report(inp: AnnotationCostInput) -> dict[str, Any]:
    """
    Transparent cost calculation separating measured observations from baseline assumptions:
    - Manual baseline = total_eligible_images * assumed_manual_seconds_per_image / 3600 * doctor_hourly_rate
    - Actual doctor cost = measured annotation time (or fallback if 0) / 3600 * doctor_hourly_rate
    - Actual compute cost = measured GPU/CPU training & inference seconds / 3600 * compute_cost_per_hour
    """
    n_elig = max(0, int(inp.total_eligible_images))
    n_doc = max(0, int(inp.doctor_annotated_images))

    manual_total_hours = (n_elig * inp.assumed_manual_seconds_per_image) / 3600.0
    manual_cost = manual_total_hours * inp.doctor_hourly_rate

    measured_seconds = max(0.0, float(inp.observed_total_annotation_seconds))
    used_measured_time = measured_seconds > 0.0 and n_doc > 0
    if used_measured_time:
        avg_sec_per_img = measured_seconds / float(n_doc)
        actual_doc_hours = measured_seconds / 3600.0
    else:
        avg_sec_per_img = inp.assumed_manual_seconds_per_image
        actual_doc_hours = (n_doc * avg_sec_per_img) / 3600.0

    actual_doctor_cost = actual_doc_hours * inp.doctor_hourly_rate
    compute_hours = max(0.0, float(inp.total_compute_seconds)) / 3600.0
    actual_compute_cost = compute_hours * inp.compute_cost_per_hour
    total_actual_cost = actual_doctor_cost + actual_compute_cost

    estimated_savings = max(0.0, manual_cost - total_actual_cost)
    savings_pct = (estimated_savings / manual_cost * 100.0) if manual_cost > 0 else 0.0
    effort_reduction_pct = (
        ((n_elig - n_doc) / float(n_elig) * 100.0) if n_elig > 0 else 0.0
    )

    return {
        "currency": inp.currency,
        "total_eligible_images": n_elig,
        "doctor_annotated_images": n_doc,
        "ai_accepted_images": int(inp.ai_accepted_images),
        "doctor_corrected_images": int(inp.doctor_corrected_images),
        "measured_annotation_seconds": round(measured_seconds, 2),
        "avg_annotation_seconds_per_image": round(avg_sec_per_img, 2),
        "time_measurement_basis": "measured" if used_measured_time else "assumed_rate",
        "assumptions": {
            "doctor_hourly_rate": inp.doctor_hourly_rate,
            "assumed_manual_seconds_per_image": inp.assumed_manual_seconds_per_image,
            "compute_cost_per_hour": inp.compute_cost_per_hour,
        },
        "baseline_manual_hours": round(manual_total_hours, 3),
        "baseline_manual_cost": round(manual_cost, 2),
        "actual_doctor_hours": round(actual_doc_hours, 3),
        "actual_doctor_cost": round(actual_doctor_cost, 2),
        "actual_compute_cost": round(actual_compute_cost, 2),
        "total_actual_cost": round(total_actual_cost, 2),
        "estimated_cost_savings": round(estimated_savings, 2),
        "estimated_cost_savings_percent": round(savings_pct, 2),
        "labeling_effort_reduction_percent": round(effort_reduction_pct, 2),
    }
