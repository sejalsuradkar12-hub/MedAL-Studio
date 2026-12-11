"""Confidence-thresholded Semi-Supervised Pseudo-Labeling (FixMatch / Mean-Teacher inspired)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PseudoLabelCandidate:
    image_id: int
    predicted_class_idx: int
    confidence: float
    status: str = "pseudo_label"  # NEVER 'doctor_verified'


def select_high_confidence_pseudo_labels(
    image_ids: list[int],
    probs: np.ndarray,
    confidence_threshold: float = 0.92,
    max_candidates: int = 100,
    excluded_ids: set[int] | None = None,
) -> list[PseudoLabelCandidate]:
    """
    Identify high-confidence unlabeled samples for optional semi-supervised consistency training.
    Strictly preserves provisional status ('pseudo_label') and never promotes to verified ground truth.
    """
    excluded = excluded_ids or set()
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or len(image_ids) == 0:
        return []

    max_probs = np.max(p, axis=1)
    pred_classes = np.argmax(p, axis=1)

    candidates: list[PseudoLabelCandidate] = []
    order = np.argsort(-max_probs)
    for idx in order:
        img_id = int(image_ids[int(idx)])
        if img_id in excluded:
            continue
        conf = float(max_probs[int(idx)])
        if conf < confidence_threshold:
            break
        candidates.append(
            PseudoLabelCandidate(
                image_id=img_id,
                predicted_class_idx=int(pred_classes[int(idx)]),
                confidence=round(conf, 4),
                status="pseudo_label",
            )
        )
        if len(candidates) >= max_candidates:
            break
    return candidates
