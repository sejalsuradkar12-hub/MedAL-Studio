"""Reproducible comparative benchmark and ablation runner for Active Learning strategies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ml_engine.hybrid.selector import HybridAcquisitionConfig, HybridSelector
from ml_engine.inference.predictor import predict_batch, predict_committee
from ml_engine.training.trainer import TrainingConfig, train_medical_model


@dataclass(frozen=True)
class StrategySpec:
    name: str
    strategy: str
    alpha: float
    beta: float
    gamma: float


DEFAULT_COMPARISON_SPECS: list[StrategySpec] = [
    StrategySpec("Random", "random", 0.0, 0.0, 0.0),
    StrategySpec("Uncertainty", "uncertainty", 1.0, 0.0, 0.0),
    StrategySpec("Diversity (Core-Set)", "diversity", 0.0, 1.0, 0.0),
    StrategySpec("Query-by-Committee", "qbc", 0.0, 0.0, 1.0),
    StrategySpec("Hybrid (U+D+QBC)", "hybrid", 0.40, 0.30, 0.30),
]

DEFAULT_ABLATION_SPECS: list[StrategySpec] = [
    StrategySpec("Complete Hybrid (0.40/0.30/0.30)", "hybrid", 0.40, 0.30, 0.30),
    StrategySpec("w/o Uncertainty (0.00/0.50/0.50)", "hybrid", 0.00, 0.50, 0.50),
    StrategySpec("w/o Diversity (0.50/0.00/0.50)", "hybrid", 0.50, 0.00, 0.50),
    StrategySpec("w/o QBC (0.55/0.45/0.00)", "hybrid", 0.55, 0.45, 0.00),
]


def run_comparative_benchmark(
    train_pool: list[tuple[int, str, int]],
    val_samples: list[tuple[str, int]],
    test_samples: list[tuple[str, int]],
    class_names: list[str],
    work_dir: str | Path,
    initial_fraction: float = 0.20,
    rounds: int = 3,
    query_budget_per_round: int = 8,
    backbone: str = "conv_lite",
    epochs: int = 4,
    specs: list[StrategySpec] | None = None,
    progress_cb: Callable[[str, int, int], None] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Evaluate multiple active learning strategies from the exact same initial labeled subset
    and identical held-out validation/test splits.
    """
    if len(train_pool) < 4:
        raise ValueError("Need at least 4 labeled/benchmarkable images in train_pool to run benchmarks.")

    active_specs = specs or DEFAULT_COMPARISON_SPECS
    work_root = Path(work_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    n_total = len(train_pool)
    n_init = max(2, min(n_total - 1, int(round(n_total * initial_fraction))))
    rng = np.random.default_rng(seed)

    # Ensure at least 2 distinct classes in initial seed if possible
    by_cls: dict[int, list[int]] = {}
    for idx, (_img_id, _path, lbl) in enumerate(train_pool):
        by_cls.setdefault(lbl, []).append(idx)

    init_indices: list[int] = []
    for cls_indices in by_cls.values():
        if cls_indices and len(init_indices) < n_init:
            pick = int(rng.choice(cls_indices))
            init_indices.append(pick)
    remaining = [i for i in range(n_total) if i not in set(init_indices)]
    if len(init_indices) < n_init and remaining:
        extra = rng.choice(remaining, size=min(len(remaining), n_init - len(init_indices)), replace=False)
        init_indices.extend(int(i) for i in extra)
    init_set = sorted(init_indices)

    id_to_item = {img_id: (path, lbl) for img_id, path, lbl in train_pool}
    total_steps = len(active_specs)
    results: list[dict[str, Any]] = []

    for s_idx, spec in enumerate(active_specs, start=1):
        if progress_cb is not None:
            progress_cb(spec.name, s_idx - 1, total_steps)

        labeled_indices = list(init_set)
        labeled_id_set = {train_pool[i][0] for i in labeled_indices}
        curve: list[dict[str, Any]] = []
        use_qbc = spec.strategy in ("qbc", "hybrid", "adaptive_hybrid") and spec.gamma > 0.0

        for r_idx in range(rounds + 1):
            train_samples = [(train_pool[i][1], train_pool[i][2]) for i in labeled_indices]
            round_dir = work_root / f"spec_{s_idx}_round_{r_idx}"
            tr_res = train_medical_model(
                train_samples=train_samples,
                val_samples=val_samples,
                test_samples=test_samples if test_samples else None,
                class_names=class_names,
                output_dir=round_dir,
                config=TrainingConfig(
                    backbone=backbone,
                    pretrained=False,
                    image_size=64 if backbone == "conv_lite" else 128,
                    epochs=epochs,
                    batch_size=min(16, max(2, len(train_samples))),
                    seed=seed + r_idx,
                    train_committee=use_qbc,
                    committee_size=3 if use_qbc else 0,
                    committee_epochs=max(2, epochs - 1),
                ),
            )
            eval_metrics = tr_res.test_metrics or tr_res.val_metrics or {}
            acc = float(eval_metrics.get("accuracy", 0.0))
            f1 = float(eval_metrics.get("macro_f1", 0.0))
            curve.append(
                {
                    "round": r_idx,
                    "labeled_count": len(labeled_indices),
                    "labeled_percent": round(100.0 * len(labeled_indices) / float(n_total), 1),
                    "accuracy": round(acc, 4),
                    "macro_f1": round(f1, 4),
                }
            )

            if r_idx == rounds:
                break

            unlabeled_items = [
                (i, item[0], item[1])
                for i, item in enumerate(train_pool)
                if item[0] not in labeled_id_set
            ]
            if not unlabeled_items:
                break

            u_ids = [x[1] for x in unlabeled_items]
            u_paths = [x[2] for x in unlabeled_items]
            u_inf = predict_batch(tr_res.checkpoint_path, u_paths, u_ids)

            l_paths = [id_to_item[iid][0] for iid in labeled_id_set]
            l_ids = list(labeled_id_set)
            l_inf = predict_batch(tr_res.checkpoint_path, l_paths, l_ids) if l_paths else None

            c_probs = None
            if use_qbc and tr_res.committee_paths:
                c_probs = predict_committee(tr_res.committee_paths, u_paths, u_ids)

            selector = HybridSelector(
                HybridAcquisitionConfig(
                    strategy=spec.strategy,  # type: ignore[arg-type]
                    alpha=spec.alpha,
                    beta=spec.beta,
                    gamma=spec.gamma,
                    seed=seed + r_idx,
                )
            )
            sel = selector.select(
                candidate_ids=u_ids,
                probs=u_inf.probs,
                budget=query_budget_per_round,
                unlabeled_embeddings=u_inf.embeddings,
                labeled_embeddings=l_inf.embeddings if l_inf is not None else None,
                committee_probs=c_probs,
            )
            id_to_pool_idx = {train_pool[i][0]: i for i, _, _ in unlabeled_items}
            for item in sel.selected_items:
                if item.image_id not in labeled_id_set:
                    labeled_id_set.add(item.image_id)
                    labeled_indices.append(id_to_pool_idx[item.image_id])

        final_pt = curve[-1] if curve else {"accuracy": 0.0, "macro_f1": 0.0}
        results.append(
            {
                "strategy_label": spec.name,
                "strategy": spec.strategy,
                "weights": {"alpha": spec.alpha, "beta": spec.beta, "gamma": spec.gamma},
                "curve": curve,
                "final_accuracy": float(final_pt["accuracy"]),
                "final_macro_f1": float(final_pt["macro_f1"]),
            }
        )
        if progress_cb is not None:
            progress_cb(spec.name, s_idx, total_steps)

    return results
