"""Hybrid Multi-Strategy Active Learning Acquisition Engine (IEEE.pdf Section III & V)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ml_engine.committee.qbc import compute_qbc_scores
from ml_engine.diversity.coreset import compute_min_distances, k_center_greedy_select
from ml_engine.uncertainty.strategies import compute_uncertainty_scores

StrategyName = Literal[
    "random",
    "uncertainty",
    "diversity",
    "qbc",
    "hybrid",
    "adaptive_hybrid",
]
NormMethod = Literal["percentile_rank", "minmax", "none"]


def normalize_scores(scores: np.ndarray, method: NormMethod = "percentile_rank") -> np.ndarray:
    """
    Robustly normalize component acquisition scores to [0, 1].
    - percentile_rank: maps ties to average rank in [0, 1], preventing outlier domination.
    - minmax: linear (x - min) / (max - min), returning 0.5 when scores are constant.
    """
    arr = np.asarray(scores, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr
    if method == "none":
        return np.clip(arr, 0.0, 1.0)

    if np.allclose(arr, arr[0], atol=1e-12):
        return np.zeros(n, dtype=np.float64)

    if method == "minmax":
        lo, hi = float(np.min(arr)), float(np.max(arr))
        denom = hi - lo
        if denom <= 1e-12:
            return np.zeros(n, dtype=np.float64)
        return np.clip((arr - lo) / denom, 0.0, 1.0)

    if method == "percentile_rank":
        if n == 1:
            return np.array([1.0], dtype=np.float64)
        # Average rank for ties
        order = np.argsort(arr, kind="mergesort")
        sorted_vals = arr[order]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and np.isclose(sorted_vals[j], sorted_vals[i], atol=1e-12):
                j += 1
            avg_rank = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks / float(n - 1)

    raise ValueError(f"Unknown normalization method: {method}")


@dataclass
class HybridAcquisitionConfig:
    strategy: StrategyName = "hybrid"
    uncertainty_method: str = "entropy"
    diversity_metric: str = "euclidean"
    qbc_method: str = "kl_divergence"
    alpha: float = 0.40  # Uncertainty weight
    beta: float = 0.30   # Diversity weight
    gamma: float = 0.30  # Query-by-Committee weight
    normalization: NormMethod = "percentile_rank"
    batch_aware_diversity: bool = True
    class_balance_boost: bool = True
    seed: int = 42

    def validate(self) -> None:
        if any(w < 0.0 for w in (self.alpha, self.beta, self.gamma)):
            raise ValueError("Hybrid weights alpha, beta, gamma must be non-negative.")
        if self.strategy in ("hybrid", "adaptive_hybrid"):
            total = self.alpha + self.beta + self.gamma
            if not np.isclose(total, 1.0, atol=1e-3):
                raise ValueError(
                    f"Hybrid weights alpha + beta + gamma must sum to 1.0 (got {total:.4f})."
                )


@dataclass
class SelectionItem:
    image_id: int
    rank: int
    raw_uncertainty: float
    raw_diversity: float
    raw_qbc: float
    norm_uncertainty: float
    norm_diversity: float
    norm_qbc: float
    hybrid_score: float
    dominant_factor: str
    selection_reason: str


@dataclass
class SelectionOutput:
    strategy: str
    effective_weights: tuple[float, float, float]
    selected_items: list[SelectionItem]
    all_scores: dict[int, dict[str, float]]


class HybridSelector:
    """
    Unified Multi-Strategy Active Learning Selector combining:
      - Uncertainty Sampling (Least Confidence / Margin / Shannon Entropy / MC Dropout)
      - Diversity Sampling (Core-Set / K-Center Greedy on deep embeddings)
      - Query-by-Committee (Vote Entropy / KL Divergence / JSD)
      - Hybrid Acquisition: H(x) = alpha * U(x) + beta * D(x) + gamma * Q(x)
    """

    def __init__(self, config: HybridAcquisitionConfig | None = None) -> None:
        self.config = config or HybridAcquisitionConfig()
        self.config.validate()

    def _resolve_weights(
        self,
        has_qbc: bool,
        has_embeddings: bool,
    ) -> tuple[float, float, float]:
        strat = self.config.strategy
        if strat == "random":
            return (0.0, 0.0, 0.0)
        if strat == "uncertainty":
            return (1.0, 0.0, 0.0)
        if strat == "diversity":
            return (0.0, 1.0, 0.0)
        if strat == "qbc":
            return (0.0, 0.0, 1.0) if has_qbc else (1.0, 0.0, 0.0)

        a, b, g = self.config.alpha, self.config.beta, self.config.gamma
        if not has_qbc and g > 0:
            # Re-normalize remaining weights if committee predictions are absent
            rem = a + b
            if rem > 0:
                a, b, g = a / rem, b / rem, 0.0
            else:
                a, b, g = 1.0, 0.0, 0.0
        if not has_embeddings and b > 0:
            rem = a + g
            if rem > 0:
                a, b, g = a / rem, 0.0, g / rem
            else:
                a, b, g = 1.0, 0.0, 0.0
        return (round(a, 4), round(b, 4), round(g, 4))

    def select(
        self,
        candidate_ids: list[int],
        probs: np.ndarray,
        budget: int,
        unlabeled_embeddings: np.ndarray | None = None,
        labeled_embeddings: np.ndarray | None = None,
        committee_probs: np.ndarray | None = None,
        mc_probs: np.ndarray | None = None,
        already_verified_ids: set[int] | None = None,
        labeled_class_counts: dict[int, int] | None = None,
    ) -> SelectionOutput:
        """
        Rank unlabeled candidate images and pick an informative, non-duplicate batch
        respecting the configured annotation budget and verified-image exclusions.
        """
        verified = already_verified_ids or set()
        keep_positions = [i for i, img_id in enumerate(candidate_ids) if img_id not in verified]
        if not keep_positions or budget <= 0:
            return SelectionOutput(
                strategy=self.config.strategy,
                effective_weights=(self.config.alpha, self.config.beta, self.config.gamma),
                selected_items=[],
                all_scores={},
            )

        # Deduplicate candidate_ids preserving first occurrence
        seen_ids: set[int] = set()
        dedup_positions: list[int] = []
        for pos in keep_positions:
            cid = candidate_ids[pos]
            if cid not in seen_ids:
                seen_ids.add(cid)
                dedup_positions.append(pos)

        ids = [candidate_ids[p] for p in dedup_positions]
        p = np.asarray(probs, dtype=np.float64)[dedup_positions]
        u_emb = (
            np.asarray(unlabeled_embeddings, dtype=np.float32)[dedup_positions]
            if unlabeled_embeddings is not None
            else None
        )
        c_probs = (
            np.asarray(committee_probs, dtype=np.float64)[:, dedup_positions, :]
            if committee_probs is not None
            else None
        )
        mc_p = (
            np.asarray(mc_probs, dtype=np.float64)[:, dedup_positions, :]
            if mc_probs is not None
            else None
        )

        n_cand = len(ids)
        eff_budget = min(int(budget), n_cand)

        raw_u = compute_uncertainty_scores(p, method=self.config.uncertainty_method, mc_probs=mc_p)
        if u_emb is not None and u_emb.shape[0] > 0:
            raw_d = compute_min_distances(
                u_emb, labeled_embeddings, metric=self.config.diversity_metric
            )
        else:
            raw_d = np.zeros(n_cand, dtype=np.float64)

        if c_probs is not None and c_probs.shape[0] >= 2:
            raw_q = compute_qbc_scores(c_probs, method=self.config.qbc_method)
        else:
            raw_q = np.zeros(n_cand, dtype=np.float64)

        norm_u = normalize_scores(raw_u, self.config.normalization)
        norm_d = normalize_scores(raw_d, self.config.normalization)
        norm_q = normalize_scores(raw_q, self.config.normalization)

        alpha, beta, gamma = self._resolve_weights(
            has_qbc=(c_probs is not None and c_probs.shape[0] >= 2),
            has_embeddings=(u_emb is not None),
        )

        # Optional mild minority-class prioritization bonus (up to +10%) for medical class imbalance
        class_boost = np.zeros(n_cand, dtype=np.float64)
        if self.config.class_balance_boost and labeled_class_counts:
            pred_cls = np.argmax(p, axis=1)
            max_cnt = max(labeled_class_counts.values(), default=1)
            if max_cnt > 0:
                for idx, cls_idx in enumerate(pred_cls):
                    cnt = labeled_class_counts.get(int(cls_idx), 0)
                    rarity = 1.0 - (cnt / float(max_cnt))
                    class_boost[idx] = 0.08 * rarity

        if self.config.strategy == "random":
            rng = np.random.default_rng(self.config.seed)
            rand_scores = rng.random(n_cand)
            selected_local = list(np.argsort(-rand_scores)[:eff_budget])
            hybrid_scores = rand_scores
        elif self.config.strategy == "diversity" and u_emb is not None:
            selected_local, _ = k_center_greedy_select(
                u_emb,
                labeled_embeddings,
                budget=eff_budget,
                metric=self.config.diversity_metric,
            )
            hybrid_scores = norm_d
        elif (
            self.config.strategy in ("hybrid", "adaptive_hybrid")
            and self.config.batch_aware_diversity
            and u_emb is not None
            and beta > 0.0
        ):
            # Batch-aware Hybrid selection: sequentially updates diversity distances
            # as items enter the batch, preventing near-duplicate clusters in one batch.
            selected_local = []
            selected_mask = np.zeros(n_cand, dtype=bool)
            running_raw_d = raw_d.copy()
            metric_norm = self.config.diversity_metric.lower().strip()
            if metric_norm == "cosine":
                norms = np.linalg.norm(u_emb, axis=1, keepdims=True)
                u_proc = u_emb / np.where(norms > 1e-12, norms, 1.0)
            else:
                u_proc = u_emb

            hybrid_scores = alpha * norm_u + beta * norm_d + gamma * norm_q + class_boost
            for step_i in range(eff_budget):
                step_norm_d = normalize_scores(running_raw_d, self.config.normalization)
                step_hybrid = alpha * norm_u + beta * step_norm_d + gamma * norm_q + class_boost
                if step_i == 0:
                    hybrid_scores = step_hybrid.copy()
                masked = np.where(selected_mask, -np.inf, step_hybrid)
                pick = int(np.argmax(masked))
                selected_local.append(pick)
                selected_mask[pick] = True
                anchor = u_proc[pick : pick + 1]
                if metric_norm == "cosine":
                    new_dists = np.clip(1.0 - (u_proc @ anchor.T).ravel(), 0.0, 2.0)
                else:
                    new_dists = np.linalg.norm(u_proc - anchor, axis=1)
                running_raw_d = np.minimum(running_raw_d, new_dists)
        else:
            hybrid_scores = alpha * norm_u + beta * norm_d + gamma * norm_q
            if self.config.strategy in ("hybrid", "adaptive_hybrid"):
                hybrid_scores = hybrid_scores + class_boost
            selected_local = list(np.argsort(-hybrid_scores)[:eff_budget])

        all_scores: dict[int, dict[str, float]] = {}
        for i, img_id in enumerate(ids):
            all_scores[img_id] = {
                "raw_uncertainty": float(raw_u[i]),
                "raw_diversity": float(raw_d[i]),
                "raw_qbc": float(raw_q[i]),
                "norm_uncertainty": float(norm_u[i]),
                "norm_diversity": float(norm_d[i]),
                "norm_qbc": float(norm_q[i]),
                "hybrid_score": float(hybrid_scores[i]),
            }

        selected_items: list[SelectionItem] = []
        for rank_idx, loc in enumerate(selected_local, start=1):
            img_id = ids[loc]
            contrib_u = alpha * float(norm_u[loc])
            contrib_d = beta * float(norm_d[loc])
            contrib_q = gamma * float(norm_q[loc])
            dom_map = {
                "uncertainty": contrib_u,
                "diversity": contrib_d,
                "committee": contrib_q,
            }
            if self.config.strategy == "random":
                dominant = "random"
                reason = "Randomly sampled baseline candidate from eligible unlabeled pool."
            else:
                dominant = max(dom_map, key=lambda k: dom_map[k])
                parts = []
                if alpha > 0:
                    parts.append(f"uncertainty={norm_u[loc]:.2f} ({self.config.uncertainty_method})")
                if beta > 0:
                    parts.append(f"feature novelty={norm_d[loc]:.2f} (Core-Set)")
                if gamma > 0:
                    parts.append(f"committee disagreement={norm_q[loc]:.2f} ({self.config.qbc_method})")
                if class_boost[loc] > 0.02:
                    parts.append("predicted rare/underrepresented class")
                reason = (
                    f"Prioritized via {self.config.strategy.replace('_', ' ')} "
                    f"(primary driver: {dominant}): " + ", ".join(parts) + "."
                )
            selected_items.append(
                SelectionItem(
                    image_id=img_id,
                    rank=rank_idx,
                    raw_uncertainty=float(raw_u[loc]),
                    raw_diversity=float(raw_d[loc]),
                    raw_qbc=float(raw_q[loc]),
                    norm_uncertainty=float(norm_u[loc]),
                    norm_diversity=float(norm_d[loc]),
                    norm_qbc=float(norm_q[loc]),
                    hybrid_score=float(hybrid_scores[loc]),
                    dominant_factor=dominant,
                    selection_reason=reason,
                )
            )

        return SelectionOutput(
            strategy=self.config.strategy,
            effective_weights=(alpha, beta, gamma),
            selected_items=selected_items,
            all_scores=all_scores,
        )
