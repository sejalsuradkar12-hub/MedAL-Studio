"""Uncertainty-based Active Learning sampling strategies (IEEE.pdf Section III-A)."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _validate_and_clean_probs(probs: np.ndarray) -> np.ndarray:
    """Validate class probability matrix of shape (N, C) and ensure numerical stability."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability array (N, C), got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr
    if arr.shape[1] < 1:
        raise ValueError("Probability array must have at least 1 class.")
    arr = np.clip(arr, EPS, 1.0)
    row_sums = arr.sum(axis=1, keepdims=True)
    return arr / np.where(row_sums > 0, row_sums, 1.0)


def least_confidence(probs: np.ndarray) -> np.ndarray:
    """
    Least Confidence Sampling (Eq. 1):
        U_LC(x) = 1 - max_c P(y_c | x)
    Higher score indicates lower peak confidence and higher annotation priority.
    Normalized to [0, 1] relative to theoretical range [0, 1 - 1/C] when C > 1?
    Wait: raw formula is 1 - max(P), which lies in [0, 1 - 1/C]. We return raw 1 - max(P)
    matching Eq. 1 directly (always in [0, 1)).
    """
    p = _validate_and_clean_probs(probs)
    if p.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return 1.0 - np.max(p, axis=1)


def margin_sampling(probs: np.ndarray) -> np.ndarray:
    """
    Margin Sampling (Eq. 2):
        margin(x) = P(y_1 | x) - P(y_2 | x)
        U_Margin(x) = 1 - (p_1 - p_2)
    where p_1 and p_2 are the top-1 and top-2 predicted class probabilities.
    Higher U_Margin indicates smaller margin and higher ambiguity.
    """
    p = _validate_and_clean_probs(probs)
    if p.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if p.shape[1] == 1:
        return np.zeros(p.shape[0], dtype=np.float64)
    sorted_p = np.sort(p, axis=1)
    p1 = sorted_p[:, -1]
    p2 = sorted_p[:, -2]
    return np.clip(1.0 - (p1 - p2), 0.0, 1.0)


def entropy_sampling(probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Shannon Entropy Sampling (Eq. 3):
        H(x) = -sum_{c=1}^C P(y_c | x) * log(P(y_c | x))
    Normalized by log(C) when normalize=True so scores lie in [0, 1] across tasks.
    """
    p = _validate_and_clean_probs(probs)
    if p.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    num_classes = p.shape[1]
    if num_classes <= 1:
        return np.zeros(p.shape[0], dtype=np.float64)
    entropy = -np.sum(p * np.log(p), axis=1)
    if normalize:
        entropy = entropy / np.log(float(num_classes))
    return np.clip(entropy, 0.0, 1.0 if normalize else np.inf)


def mc_dropout_uncertainty(mc_probs: np.ndarray) -> dict[str, np.ndarray]:
    """
    Monte Carlo Dropout Bayesian Uncertainty Estimation (Gal & Ghahramani [3]):
    mc_probs has shape (T, N, C) across T stochastic forward passes.
    Returns normalized predictive_entropy, bald_mutual_info, and mean_variance.
    """
    arr = np.asarray(mc_probs, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (T, N, C), got shape {arr.shape}")
    t_passes, n_samples, num_classes = arr.shape
    if n_samples == 0:
        empty = np.empty(0, dtype=np.float64)
        return {
            "predictive_entropy": empty,
            "bald_mutual_info": empty,
            "mean_variance": empty,
        }
    arr = np.clip(arr, EPS, 1.0)
    arr = arr / arr.sum(axis=2, keepdims=True)

    mean_probs = np.mean(arr, axis=0)  # (N, C)
    pred_entropy = entropy_sampling(mean_probs, normalize=True)

    per_pass_entropy = np.mean(
        [entropy_sampling(arr[t], normalize=True) for t in range(t_passes)], axis=0
    )
    bald = np.clip(pred_entropy - per_pass_entropy, 0.0, 1.0)
    mean_var = np.mean(np.var(arr, axis=0), axis=1)
    return {
        "predictive_entropy": pred_entropy,
        "bald_mutual_info": bald,
        "mean_variance": mean_var,
    }


def compute_uncertainty_scores(
    probs: np.ndarray,
    method: str = "entropy",
    mc_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Dispatch uncertainty computation by method name."""
    key = method.lower().strip()
    if key in ("least_confidence", "lc"):
        return least_confidence(probs)
    if key in ("margin", "margin_sampling"):
        return margin_sampling(probs)
    if key in ("entropy", "shannon_entropy"):
        return entropy_sampling(probs, normalize=True)
    if key in ("mc_dropout", "bald"):
        if mc_probs is not None:
            res = mc_dropout_uncertainty(mc_probs)
            return res["bald_mutual_info"] if key == "bald" else res["predictive_entropy"]
        return entropy_sampling(probs, normalize=True)
    raise ValueError(f"Unknown uncertainty method: {method}")
