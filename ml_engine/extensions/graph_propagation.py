"""FAISS k-NN Graph-Based Label Propagation (IEEE.pdf Section V & VII)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:
    HAS_FAISS = False


@dataclass
class PropagatedLabelProposal:
    image_id: int
    proposed_class_idx: int
    support_similarity: float
    neighbor_agreement: float
    status: str = "propagated_unverified"


def propagate_labels_knn(
    labeled_embeddings: np.ndarray,
    labeled_class_indices: list[int],
    unlabeled_embeddings: np.ndarray,
    unlabeled_ids: list[int],
    num_classes: int,
    k: int = 5,
    min_similarity: float = 0.80,
    min_agreement: float = 0.75,
) -> list[PropagatedLabelProposal]:
    """
    Construct a similarity graph between verified labeled nodes and unlabeled nodes via FAISS,
    proposing provisional labels only when nearest verified neighbors agree above thresholds.
    """
    if (
        len(labeled_embeddings) == 0
        or len(unlabeled_embeddings) == 0
        or len(unlabeled_ids) == 0
    ):
        return []

    l_emb = np.asarray(labeled_embeddings, dtype=np.float32)
    u_emb = np.asarray(unlabeled_embeddings, dtype=np.float32)
    l_norm = l_emb / np.where(np.linalg.norm(l_emb, axis=1, keepdims=True) > 1e-12, np.linalg.norm(l_emb, axis=1, keepdims=True), 1.0)
    u_norm = u_emb / np.where(np.linalg.norm(u_emb, axis=1, keepdims=True) > 1e-12, np.linalg.norm(u_emb, axis=1, keepdims=True), 1.0)

    k_eff = min(k, len(l_norm))
    if HAS_FAISS:
        index = faiss.IndexFlatIP(l_norm.shape[1])
        index.add(np.ascontiguousarray(l_norm))
        sims, idxs = index.search(np.ascontiguousarray(u_norm), k_eff)
    else:
        mat = u_norm @ l_norm.T
        idxs = np.argsort(-mat, axis=1)[:, :k_eff]
        sims = np.take_along_axis(mat, idxs, axis=1)

    proposals: list[PropagatedLabelProposal] = []
    l_labels = np.asarray(labeled_class_indices, dtype=np.int64)
    for row_i, img_id in enumerate(unlabeled_ids):
        nbr_sims = np.clip(sims[row_i], 0.0, 1.0)
        nbr_lbls = l_labels[idxs[row_i]]
        mean_sim = float(np.mean(nbr_sims))
        if mean_sim < min_similarity:
            continue

        votes = np.zeros(num_classes, dtype=np.float64)
        for s_val, lbl in zip(nbr_sims, nbr_lbls):
            if 0 <= int(lbl) < num_classes:
                votes[int(lbl)] += float(s_val)
        total_w = float(np.sum(votes))
        if total_w <= 1e-12:
            continue
        best_cls = int(np.argmax(votes))
        agreement = float(votes[best_cls] / total_w)
        if agreement >= min_agreement:
            proposals.append(
                PropagatedLabelProposal(
                    image_id=int(img_id),
                    proposed_class_idx=best_cls,
                    support_similarity=round(mean_sim, 4),
                    neighbor_agreement=round(agreement, 4),
                    status="propagated_unverified",
                )
            )
    return proposals
