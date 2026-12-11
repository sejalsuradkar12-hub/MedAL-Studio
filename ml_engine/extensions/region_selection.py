"""Gradient-weighted region-of-interest selection for future segmentation / ROI workflows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RegionProposal:
    x: int
    y: int
    width: int
    height: int
    importance_score: float


def propose_informative_regions(
    saliency_map: np.ndarray,
    grid_rows: int = 4,
    grid_cols: int = 4,
    top_k: int = 3,
) -> list[RegionProposal]:
    """
    Partition a normalized gradient-weighted uncertainty/saliency map (H, W) into
    spatial tiles and return the top_k highest-scoring normalized regions for expert inspection.
    """
    arr = np.asarray(saliency_map, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return []
    h, w = arr.shape
    tile_h = max(1, h // grid_rows)
    tile_w = max(1, w // grid_cols)
    proposals: list[RegionProposal] = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            y0 = r * tile_h
            x0 = c * tile_w
            y1 = h if r == grid_rows - 1 else min(h, (r + 1) * tile_h)
            x1 = w if c == grid_cols - 1 else min(w, (c + 1) * tile_w)
            patch = arr[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            score = float(0.6 * np.mean(patch) + 0.4 * np.max(patch))
            proposals.append(
                RegionProposal(
                    x=x0,
                    y=y0,
                    width=x1 - x0,
                    height=y1 - y0,
                    importance_score=round(score, 4),
                )
            )
    proposals.sort(key=lambda p: p.importance_score, reverse=True)
    return proposals[:top_k]
