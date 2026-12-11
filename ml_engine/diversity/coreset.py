"""Diversity-based Core-Set / K-Center Greedy Active Learning (IEEE.pdf Section III-B)."""

from __future__ import annotations

import numpy as np

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:
    HAS_FAISS = False


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms > 1e-12, norms, 1.0)


def compute_min_distances(
    unlabeled_embeddings: np.ndarray,
    labeled_embeddings: np.ndarray | None,
    metric: str = "euclidean",
    use_faiss: bool = True,
) -> np.ndarray:
    """
    Compute distance from each unlabeled sample x_i in U to its nearest labeled sample x_j in L:
        d_min(x_i) = min_{x_j in L} d(phi(x_i), phi(x_j))
    If L is empty, measures distance from the unlabeled centroid so scoring remains defined.
    """
    u = np.asarray(unlabeled_embeddings, dtype=np.float32)
    if u.ndim != 2:
        raise ValueError(f"unlabeled_embeddings must be 2D, got {u.shape}")
    if u.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    metric = metric.lower().strip()
    if metric not in ("euclidean", "cosine"):
        raise ValueError(f"Unsupported diversity distance metric: {metric}")

    if labeled_embeddings is None or len(labeled_embeddings) == 0:
        if metric == "cosine":
            u_norm = _l2_normalize(u)
            centroid = _l2_normalize(np.mean(u_norm, axis=0, keepdims=True))
            sims = np.clip(u_norm @ centroid.T, -1.0, 1.0).ravel()
            return (1.0 - sims).astype(np.float64)
        centroid = np.mean(u, axis=0, keepdims=True)
        return np.linalg.norm(u - centroid, axis=1).astype(np.float64)

    l = np.asarray(labeled_embeddings, dtype=np.float32)
    if l.ndim != 2 or l.shape[1] != u.shape[1]:
        raise ValueError(f"Embedding dimension mismatch: U={u.shape}, L={l.shape}")

    if metric == "cosine":
        u_proc = np.ascontiguousarray(_l2_normalize(u), dtype=np.float32)
        l_proc = np.ascontiguousarray(_l2_normalize(l), dtype=np.float32)
        if use_faiss and HAS_FAISS and l_proc.shape[0] >= 1:
            index = faiss.IndexFlatIP(l_proc.shape[1])
            index.add(l_proc)
            sims, _ = index.search(u_proc, 1)
            return np.clip(1.0 - sims[:, 0], 0.0, 2.0).astype(np.float64)
        sims = u_proc @ l_proc.T
        return np.clip(1.0 - np.max(sims, axis=1), 0.0, 2.0).astype(np.float64)

    # Euclidean distance
    u_proc = np.ascontiguousarray(u, dtype=np.float32)
    l_proc = np.ascontiguousarray(l, dtype=np.float32)
    if use_faiss and HAS_FAISS and l_proc.shape[0] >= 1:
        index = faiss.IndexFlatL2(l_proc.shape[1])
        index.add(l_proc)
        sq_dists, _ = index.search(u_proc, 1)
        return np.sqrt(np.maximum(sq_dists[:, 0], 0.0)).astype(np.float64)

    # Chunked exact Euclidean calculation to prevent memory spikes
    n_u = u_proc.shape[0]
    min_dists = np.full(n_u, np.inf, dtype=np.float64)
    l_sq = np.sum(l_proc**2, axis=1)
    chunk_size = 512
    for start in range(0, n_u, chunk_size):
        end = min(start + chunk_size, n_u)
        chunk = u_proc[start:end]
        u_sq = np.sum(chunk**2, axis=1, keepdims=True)
        sq_dist = np.maximum(u_sq + l_sq[None, :] - 2.0 * (chunk @ l_proc.T), 0.0)
        min_dists[start:end] = np.sqrt(np.min(sq_dist, axis=1))
    return min_dists


def k_center_greedy_select(
    unlabeled_embeddings: np.ndarray,
    labeled_embeddings: np.ndarray | None,
    budget: int,
    metric: str = "euclidean",
    use_faiss: bool = True,
) -> tuple[list[int], np.ndarray]:
    """
    Core-Set / K-Center Greedy Selection (Eq. 4, Sener & Savarese [4]):
    Iteratively picks x* = argmax_{x_i in U} min_{x_j in L union S} d(phi(x_i), phi(x_j)),
    updating min distances after each batch pick so selected items cover distinct regions
    of feature space without redundant near-duplicates.

    Returns:
        selected_indices: ordered list of local indices into unlabeled_embeddings
        initial_min_distances: initial min distance from each unlabeled point to L
    """
    u = np.asarray(unlabeled_embeddings, dtype=np.float32)
    n_u = u.shape[0]
    if n_u == 0 or budget <= 0:
        return [], compute_min_distances(u, labeled_embeddings, metric=metric, use_faiss=use_faiss)

    budget = min(budget, n_u)
    initial_min_dists = compute_min_distances(
        u, labeled_embeddings, metric=metric, use_faiss=use_faiss
    )
    running_min_dists = initial_min_dists.copy()

    metric_norm = metric.lower().strip()
    u_proc = _l2_normalize(u) if metric_norm == "cosine" else u

    selected: list[int] = []
    selected_mask = np.zeros(n_u, dtype=bool)

    for _ in range(budget):
        masked_dists = np.where(selected_mask, -np.inf, running_min_dists)
        next_idx = int(np.argmax(masked_dists))
        selected.append(next_idx)
        selected_mask[next_idx] = True

        # Update running min distances against newly selected center
        anchor = u_proc[next_idx : next_idx + 1]
        if metric_norm == "cosine":
            new_dists = np.clip(1.0 - (u_proc @ anchor.T).ravel(), 0.0, 2.0)
        else:
            new_dists = np.linalg.norm(u_proc - anchor, axis=1)
        running_min_dists = np.minimum(running_min_dists, new_dists)

    return selected, initial_min_dists
