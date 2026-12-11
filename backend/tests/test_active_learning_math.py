"""Unit & invariant tests for Uncertainty, Diversity, QBC, Hybrid, and Research Extensions."""

from __future__ import annotations

import numpy as np
import pytest

from ml_engine.committee.qbc import kl_divergence_qbc, vote_entropy
from ml_engine.diversity.coreset import compute_min_distances, k_center_greedy_select
from ml_engine.evaluation.metrics import (
    AnnotationCostInput,
    calculate_annotation_cost_report,
    compute_classification_metrics,
    compute_segmentation_metrics,
)
from ml_engine.extensions.graph_propagation import propagate_labels_knn
from ml_engine.extensions.multi_annotator import evaluate_multi_annotator_votes
from ml_engine.extensions.region_selection import propose_informative_regions
from ml_engine.extensions.semi_supervised import select_high_confidence_pseudo_labels
from ml_engine.hybrid.selector import HybridAcquisitionConfig, HybridSelector
from ml_engine.uncertainty.strategies import (
    entropy_sampling,
    least_confidence,
    margin_sampling,
    mc_dropout_uncertainty,
)


def test_uncertainty_strategies_invariants():
    # Confident vs moderate vs near-uniform distributions (including exact 0.0)
    probs = np.array(
        [
            [0.98, 0.02, 0.00],  # Very confident
            [0.55, 0.40, 0.05],  # Small margin between top 2
            [0.34, 0.33, 0.33],  # Maximum entropy
        ],
        dtype=np.float64,
    )

    lc = least_confidence(probs)
    margin = margin_sampling(probs)
    ent = entropy_sampling(probs, normalize=True)

    assert not np.any(np.isnan(lc))
    assert not np.any(np.isnan(ent))
    assert lc[2] > lc[1] > lc[0]
    assert ent[2] > ent[1] > ent[0]
    assert 0.0 <= ent[0] < ent[2] <= 1.0
    # Margin prioritizes smallest gap (0.34 - 0.33 = 0.01 < 0.55 - 0.40 = 0.15)
    assert margin[2] > margin[1] > margin[0]


def test_mc_dropout_uncertainty():
    # T=4 passes, N=2 samples, C=2 classes
    mc_probs = np.array(
        [
            [[0.95, 0.05], [0.80, 0.20]],
            [[0.94, 0.06], [0.20, 0.80]],
            [[0.96, 0.04], [0.75, 0.25]],
            [[0.95, 0.05], [0.25, 0.75]],
        ]
    )
    res = mc_dropout_uncertainty(mc_probs)
    assert res["bald_mutual_info"][1] > res["bald_mutual_info"][0]
    assert res["mean_variance"][1] > res["mean_variance"][0]


def test_qbc_disagreement_measures():
    # 3 committee models, 2 samples, 3 classes
    # Sample 0: all models agree on class 0
    # Sample 1: models strongly disagree (votes split across classes 0, 1, 2)
    committee_probs = np.array(
        [
            [[0.90, 0.05, 0.05], [0.85, 0.10, 0.05]],
            [[0.92, 0.04, 0.04], [0.05, 0.85, 0.10]],
            [[0.88, 0.07, 0.05], [0.10, 0.05, 0.85]],
        ]
    )
    ve = vote_entropy(committee_probs, normalize=True)
    kl = kl_divergence_qbc(committee_probs, normalize=True)

    assert ve[0] == pytest.approx(0.0, abs=1e-6)
    assert ve[1] == pytest.approx(1.0, abs=1e-6)
    assert kl[1] > kl[0]


def test_coreset_k_center_promotes_coverage():
    labeled = np.array([[0.0, 0.0]], dtype=np.float32)
    unlabeled = np.array(
        [
            [0.1, 0.1],    # Near labeled
            [10.0, 0.0],   # Cluster A1
            [10.05, 0.0],  # Cluster A2 (near duplicate of A1)
            [0.0, 10.0],   # Cluster B (far from both labeled and Cluster A)
        ],
        dtype=np.float32,
    )
    selected, min_dists = k_center_greedy_select(unlabeled, labeled, budget=2, metric="euclidean")
    assert len(selected) == 2
    assert len(set(selected)) == 2
    # Must pick one from Cluster A AND Cluster B (index 3), avoiding picking both A1 & A2!
    assert 3 in selected
    assert min_dists[1] > min_dists[0]


def test_hybrid_selector_weights_and_verified_exclusion():
    ids = [101, 102, 103, 104]
    probs = np.array(
        [
            [0.50, 0.50],  # 101: highest uncertainty (but let's mark it verified!)
            [0.51, 0.49],  # 102: very uncertain
            [0.95, 0.05],  # 103: confident
            [0.60, 0.40],  # 104: moderate uncertainty
        ]
    )
    u_emb = np.array([[1, 0], [0, 1], [5, 5], [2, 2]], dtype=np.float32)
    l_emb = np.array([[0, 0]], dtype=np.float32)
    c_probs = np.array(
        [
            [[0.5, 0.5], [0.9, 0.1], [0.95, 0.05], [0.55, 0.45]],
            [[0.5, 0.5], [0.1, 0.9], [0.96, 0.04], [0.60, 0.40]],
            [[0.5, 0.5], [0.8, 0.2], [0.94, 0.06], [0.58, 0.42]],
        ]
    )

    selector = HybridSelector(
        HybridAcquisitionConfig(strategy="hybrid", alpha=0.4, beta=0.3, gamma=0.3)
    )
    out = selector.select(
        candidate_ids=ids,
        probs=probs,
        budget=2,
        unlabeled_embeddings=u_emb,
        labeled_embeddings=l_emb,
        committee_probs=c_probs,
        already_verified_ids={101},
    )
    selected_ids = [item.image_id for item in out.selected_items]
    assert 101 not in selected_ids  # Verified scan never queried again
    assert len(selected_ids) == 2
    assert len(set(selected_ids)) == 2
    assert all(item.selection_reason for item in out.selected_items)

    with pytest.raises(ValueError):
        HybridAcquisitionConfig(strategy="hybrid", alpha=0.5, beta=0.5, gamma=0.5).validate()


def test_cost_calculation_and_metrics():
    rep = calculate_annotation_cost_report(
        AnnotationCostInput(
            total_eligible_images=100,
            doctor_annotated_images=30,
            ai_accepted_images=20,
            doctor_corrected_images=10,
            observed_total_annotation_seconds=900.0,  # 15 min
            total_compute_seconds=360.0,
            doctor_hourly_rate=2500.0,
            assumed_manual_seconds_per_image=45.0,
            compute_cost_per_hour=120.0,
            currency="INR",
        )
    )
    assert rep["currency"] == "INR"
    assert rep["time_measurement_basis"] == "measured"
    assert rep["baseline_manual_cost"] > rep["total_actual_cost"]
    assert rep["estimated_cost_savings"] > 0
    assert rep["labeling_effort_reduction_percent"] == pytest.approx(70.0)

    cm_res = compute_classification_metrics(
        y_true=[0, 0, 1, 1],
        probs=np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]),
        class_names=["Normal", "Pneumonia"],
    )
    assert cm_res["accuracy"] == 1.0
    assert cm_res["macro_f1"] == 1.0
    assert cm_res["auroc"] == 1.0

    seg = compute_segmentation_metrics(
        np.array([[1, 1], [0, 0]]), np.array([[1, 1], [0, 0]])
    )
    assert seg["dice"] == 1.0


def test_research_extensions_preserve_unverified_status():
    pseudo = select_high_confidence_pseudo_labels(
        [1, 2], np.array([[0.96, 0.04], [0.60, 0.40]]), confidence_threshold=0.90
    )
    assert len(pseudo) == 1
    assert pseudo[0].image_id == 1
    assert pseudo[0].status == "pseudo_label"

    prop = propagate_labels_knn(
        labeled_embeddings=np.array([[1.0, 0.0], [0.99, 0.05]], dtype=np.float32),
        labeled_class_indices=[0, 0],
        unlabeled_embeddings=np.array([[0.98, 0.02]], dtype=np.float32),
        unlabeled_ids=[99],
        num_classes=2,
        k=2,
        min_similarity=0.80,
        min_agreement=0.75,
    )
    assert len(prop) == 1
    assert prop[0].status == "propagated_unverified"

    multi = evaluate_multi_annotator_votes(["Normal", "Pneumonia", "Normal"])
    assert multi.has_conflict is True
    assert multi.consensus_label == "Normal"

    rois = propose_informative_regions(np.ones((32, 32), dtype=np.float32), top_k=2)
    assert len(rois) == 2
