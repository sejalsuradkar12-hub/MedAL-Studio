"""Multi-annotator consensus, disagreement scoring, and conflict flagging."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass
class MultiAnnotatorResolution:
    has_conflict: bool
    consensus_label: str | None
    agreement_ratio: float
    vote_counts: dict[str, int]
    requires_adjudication: bool


def evaluate_multi_annotator_votes(
    labels: list[str],
    min_agreement_threshold: float = 0.67,
) -> MultiAnnotatorResolution:
    """Evaluate inter-rater agreement across multiple doctors annotating the same scan."""
    if not labels:
        return MultiAnnotatorResolution(
            has_conflict=False,
            consensus_label=None,
            agreement_ratio=0.0,
            vote_counts={},
            requires_adjudication=False,
        )

    counts = Counter(labels)
    total = len(labels)
    ordered = counts.most_common()
    top_label, top_count = ordered[0]
    ratio = top_count / float(total)
    has_tie = len(ordered) > 1 and ordered[1][1] == top_count
    has_conflict = len(counts) > 1

    needs_review = has_tie or (ratio < min_agreement_threshold)
    return MultiAnnotatorResolution(
        has_conflict=has_conflict,
        consensus_label=None if has_tie else top_label,
        agreement_ratio=round(ratio, 4),
        vote_counts=dict(counts),
        requires_adjudication=needs_review,
    )
