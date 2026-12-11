"""Experimental Adaptive Hybrid Weight Optimization (IEEE.pdf Section V & VI)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AdaptiveWeightUpdate:
    alpha: float
    beta: float
    gamma: float
    rationale: str


def compute_adaptive_weights(
    round_number: int,
    prev_val_f1: float | None,
    curr_val_f1: float | None,
    base_alpha: float = 0.40,
    base_beta: float = 0.30,
    base_gamma: float = 0.30,
) -> AdaptiveWeightUpdate:
    """
    Experimental adaptive weight rule:
    - Early cycle (round <= 1): favor feature-space exploration (higher beta & gamma).
    - Positive validation progress (>= +0.02 F1): maintain balanced exploitation (base weights).
    - Plateau or drop (< +0.005 F1): shift weight toward Uncertainty + Committee boundary refinement
      or boost diversity if round_number is even to escape local clusters.
    Note: Marked experimental; outcomes are empirically logged per experiment.
    """
    if round_number <= 1:
        a, b, g = 0.30, 0.40, 0.30
        reason = "Early AL round: elevated diversity weight (0.40) for broad feature-space coverage."
    elif prev_val_f1 is not None and curr_val_f1 is not None:
        delta = curr_val_f1 - prev_val_f1
        if delta < 0.005:
            if round_number % 2 == 0:
                a, b, g = 0.25, 0.45, 0.30
                reason = f"Validation F1 plateau (delta={delta:+.4f}): boosting diversity (0.45) to escape redundant clusters."
            else:
                a, b, g = 0.50, 0.20, 0.30
                reason = f"Validation F1 plateau (delta={delta:+.4f}): boosting uncertainty (0.50) to refine decision boundary."
        elif delta >= 0.03:
            a, b, g = 0.45, 0.25, 0.30
            reason = f"Strong F1 gain (delta={delta:+.4f}): prioritizing boundary uncertainty (0.45) and QBC (0.30)."
        else:
            a, b, g = base_alpha, base_beta, base_gamma
            reason = f"Steady F1 progress (delta={delta:+.4f}): retaining configured balanced weights."
    else:
        a, b, g = base_alpha, base_beta, base_gamma
        reason = "Baseline round: using configured hybrid weights."

    total = a + b + g
    return AdaptiveWeightUpdate(
        alpha=round(a / total, 4),
        beta=round(b / total, 4),
        gamma=round(g / total, 4),
        rationale=reason,
    )
