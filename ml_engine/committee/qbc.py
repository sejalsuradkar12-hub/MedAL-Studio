"""Query-by-Committee (QBC) Active Learning disagreement measures (IEEE.pdf Section III-C)."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _validate_committee_probs(committee_probs: np.ndarray) -> np.ndarray:
    """Validate 3D committee probability tensor of shape (M, N, C)."""
    arr = np.asarray(committee_probs, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D committee_probs (M, N, C), got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("Query-by-Committee requires at least 2 committee models (recommended >= 3).")
    if arr.shape[1] == 0:
        return arr
    arr = np.clip(arr, EPS, 1.0)
    return arr / arr.sum(axis=2, keepdims=True)


def vote_entropy(committee_probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Vote Entropy (Eq. 5):
        V(x) = -sum_{c=1}^C (V_c / |C|) * log(V_c / |C|)
    where V_c is the number of committee members predicting class c.
    Normalized by log(min(|C|, C)) when normalize=True so scores lie in [0, 1].
    """
    arr = _validate_committee_probs(committee_probs)
    m_models, n_samples, num_classes = arr.shape
    if n_samples == 0:
        return np.empty(0, dtype=np.float64)
    if num_classes <= 1:
        return np.zeros(n_samples, dtype=np.float64)

    votes = np.argmax(arr, axis=2)  # (M, N)
    scores = np.zeros(n_samples, dtype=np.float64)
    for c in range(num_classes):
        frac = np.sum(votes == c, axis=0) / float(m_models)
        mask = frac > 0
        scores[mask] -= frac[mask] * np.log(frac[mask])

    if normalize:
        max_ent = np.log(float(min(m_models, num_classes)))
        if max_ent > 0:
            scores = scores / max_ent
    return np.clip(scores, 0.0, 1.0 if normalize else np.inf)


def kl_divergence_qbc(committee_probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Average KL Divergence from Committee Consensus (Eq. 6):
        Q_KL(x) = (1 / |C|) * sum_{m=1}^{|C|} D_KL(P_m || P_bar)
    where P_bar = (1 / |C|) * sum_m P_m is the consensus distribution.
    Mathematically equivalent to Jensen-Shannon Divergence and bounded by log(C).
    """
    arr = _validate_committee_probs(committee_probs)
    m_models, n_samples, num_classes = arr.shape
    if n_samples == 0:
        return np.empty(0, dtype=np.float64)
    if num_classes <= 1:
        return np.zeros(n_samples, dtype=np.float64)

    consensus = np.mean(arr, axis=0)  # (N, C)
    consensus = np.clip(consensus, EPS, 1.0)
    # (M, N, C): sum over C then mean over M
    kl_per_model = np.sum(arr * (np.log(arr) - np.log(consensus[None, :, :])), axis=2)
    scores = np.mean(kl_per_model, axis=0)

    if normalize:
        scores = scores / np.log(float(num_classes))
    return np.clip(scores, 0.0, 1.0 if normalize else np.inf)


def jensen_shannon_divergence(committee_probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Jensen-Shannon Divergence across committee models:
        JSD(P_1, ..., P_M) = H(P_bar) - (1/M) * sum_{m=1}^M H(P_m)
    """
    arr = _validate_committee_probs(committee_probs)
    m_models, n_samples, num_classes = arr.shape
    if n_samples == 0:
        return np.empty(0, dtype=np.float64)
    if num_classes <= 1:
        return np.zeros(n_samples, dtype=np.float64)

    consensus = np.clip(np.mean(arr, axis=0), EPS, 1.0)
    h_consensus = -np.sum(consensus * np.log(consensus), axis=1)
    h_members = -np.sum(arr * np.log(arr), axis=2)
    jsd = np.maximum(h_consensus - np.mean(h_members, axis=0), 0.0)
    if normalize:
        jsd = jsd / np.log(float(num_classes))
    return np.clip(jsd, 0.0, 1.0 if normalize else np.inf)


def compute_qbc_scores(
    committee_probs: np.ndarray,
    method: str = "kl_divergence",
) -> np.ndarray:
    """Dispatch QBC disagreement metric."""
    key = method.lower().strip()
    if key in ("vote_entropy", "ve"):
        return vote_entropy(committee_probs, normalize=True)
    if key in ("kl", "kl_divergence", "kl_div"):
        return kl_divergence_qbc(committee_probs, normalize=True)
    if key in ("jsd", "jensen_shannon", "js_divergence"):
        return jensen_shannon_divergence(committee_probs, normalize=True)
    raise ValueError(f"Unknown QBC disagreement method: {method}")
