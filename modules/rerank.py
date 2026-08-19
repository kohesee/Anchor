"""Physics-consistency re-ranking for satellite image retrieval.

This module adjusts raw similarity scores by penalising candidates whose
vegetation signature (NDVI) diverges from the query image.  The penalty is
proportional to the absolute NDVI difference, scaled by a tunable weight
``alpha``.

Only Sentinel-2 multispectral images carry the spectral bands needed to
compute NDVI; for all other modalities the re-ranking step is gracefully
skipped and results are returned in their original similarity order.

Dependencies
------------
* numpy
* dataclasses  (stdlib)

Example
-------
>>> import numpy as np
>>> scores = np.array([0.95, 0.90, 0.85])
>>> indices = np.array([10, 42, 7])
>>> ndvis = np.array([0.35, 0.80, 0.37])
>>> results = physics_rerank(query_ndvi=0.36, candidate_scores=scores,
...                          candidate_indices=indices,
...                          candidate_ndvis=ndvis, alpha=0.15, top_k=3)
>>> results[0].adjusted_score  # candidate 10 or 7 should rank higher
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

__all__ = [
    "RerankedResult",
    "physics_rerank",
    "compute_ndvi",
    "get_rerank_explanation",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RerankedResult:
    """A single retrieval result after optional physics-based re-ranking.

    Attributes
    ----------
    original_idx : int
        Index of the candidate in the original gallery / FAISS index.
    original_score : float
        Raw cosine or inner-product similarity score returned by the
        vector search engine.
    adjusted_score : float
        Score after the NDVI-based physics penalty has been applied.
        Equal to ``original_score`` when re-ranking is skipped.
    ndvi_penalty : float
        The absolute penalty subtracted from ``original_score``
        (always ≥ 0).  Zero when re-ranking is not applied.
    rerank_applied : bool
        ``True`` if physics re-ranking was actually applied to this
        result, ``False`` otherwise (e.g. NDVI unavailable).
    """

    original_idx: int
    original_score: float
    adjusted_score: float
    ndvi_penalty: float
    rerank_applied: bool


# ---------------------------------------------------------------------------
# Core re-ranking
# ---------------------------------------------------------------------------

def physics_rerank(
    query_ndvi: Optional[float],
    candidate_scores: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_ndvis: Optional[np.ndarray],
    alpha: float = 0.15,
    top_k: int = 10,
) -> List[RerankedResult]:
    """Re-rank retrieval results using NDVI-based physics consistency.

    The adjusted score is computed as::

        adjusted = original_score − α · |NDVI_query − NDVI_candidate|

    Candidates are then sorted by ``adjusted_score`` in descending order.

    Parameters
    ----------
    query_ndvi : float or None
        Mean NDVI of the query image.  If ``None``, re-ranking is
        skipped.
    candidate_scores : np.ndarray
        1-D array of raw similarity scores for each candidate, shape
        ``(N,)``.
    candidate_indices : np.ndarray
        1-D array of gallery indices corresponding to each score,
        shape ``(N,)``.
    candidate_ndvis : np.ndarray or None
        1-D array of pre-computed mean NDVI values for each candidate,
        shape ``(N,)``.  If ``None``, re-ranking is skipped.
    alpha : float, optional
        Weight controlling the NDVI penalty strength.  Default ``0.15``.
    top_k : int, optional
        Number of results to return.  Default ``10``.

    Returns
    -------
    list[RerankedResult]
        Top-*k* results sorted by (adjusted) score descending.

    Raises
    ------
    ValueError
        If ``candidate_scores`` and ``candidate_indices`` have
        different lengths, or if ``candidate_ndvis`` is provided but
        has a mismatched length.
    """
    # --- Input validation ------------------------------------------------
    candidate_scores = np.asarray(candidate_scores, dtype=np.float64).ravel()
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64).ravel()

    if candidate_scores.shape[0] != candidate_indices.shape[0]:
        raise ValueError(
            f"candidate_scores length ({candidate_scores.shape[0]}) must "
            f"match candidate_indices length ({candidate_indices.shape[0]})"
        )

    n_candidates = candidate_scores.shape[0]

    if candidate_ndvis is not None:
        candidate_ndvis = np.asarray(candidate_ndvis, dtype=np.float64).ravel()
        if candidate_ndvis.shape[0] != n_candidates:
            raise ValueError(
                f"candidate_ndvis length ({candidate_ndvis.shape[0]}) must "
                f"match candidate_scores length ({n_candidates})"
            )

    # --- Decide whether to apply re-ranking ------------------------------
    apply = query_ndvi is not None and candidate_ndvis is not None

    if apply:
        ndvi_diffs = np.abs(query_ndvi - candidate_ndvis)  # type: ignore[operator]
        penalties = alpha * ndvi_diffs
        adjusted = candidate_scores - penalties
    else:
        penalties = np.zeros(n_candidates, dtype=np.float64)
        adjusted = candidate_scores.copy()

    # --- Sort by adjusted score descending and take top-k ----------------
    sort_order = np.argsort(-adjusted)
    k = min(top_k, n_candidates)
    top_indices = sort_order[:k]

    results: List[RerankedResult] = []
    for i in top_indices:
        results.append(
            RerankedResult(
                original_idx=int(candidate_indices[i]),
                original_score=float(candidate_scores[i]),
                adjusted_score=float(adjusted[i]),
                ndvi_penalty=float(penalties[i]),
                rerank_applied=apply,
            )
        )

    return results


# ---------------------------------------------------------------------------
# NDVI computation
# ---------------------------------------------------------------------------

def compute_ndvi(image: np.ndarray, modality: str) -> Optional[float]:
    """Compute the mean Normalised Difference Vegetation Index (NDVI).

    NDVI is defined as::

        NDVI = (B8_NIR − B4_RED) / (B8_NIR + B4_RED + ε)

    and is only meaningful for Sentinel-2 multispectral images where
    bands B4 (Red, index 3) and B8 (NIR, index 7) are available.

    Parameters
    ----------
    image : np.ndarray
        Image tensor of shape ``(C, H, W)`` or ``(H, W, C)`` where
        *C* is the number of spectral bands.  For S2 data, *C* ≥ 8.
        The function auto-detects channel-first vs. channel-last layout
        by checking whether the smallest dimension is first or last.
    modality : str
        Modality identifier.  NDVI is computed only when ``modality``
        (case-insensitive) is one of ``{"s2", "sentinel-2", "S2",
        "multispectral"}``.  All other modalities return ``None``.

    Returns
    -------
    float or None
        Mean NDVI across all spatial pixels, clipped to [-1, 1].
        ``None`` if the modality does not support NDVI computation or
        the image has too few bands.
    """
    _S2_MODALITIES = {"s2", "sentinel-2", "multispectral"}

    if modality.lower() not in _S2_MODALITIES:
        return None

    image = np.asarray(image, dtype=np.float64)

    if image.ndim != 3:
        return None

    # Auto-detect layout: assume the smallest axis is channels.
    if image.shape[0] < image.shape[-1]:
        # Channel-first: (C, H, W)
        c_axis = 0
    else:
        # Channel-last: (H, W, C)
        c_axis = 2

    n_bands = image.shape[c_axis]
    if n_bands < 8:
        return None  # not enough bands for B8

    # Extract B4 (Red, index 3) and B8 (NIR, index 7)
    if c_axis == 0:
        b4_red = image[3, :, :]
        b8_nir = image[7, :, :]
    else:
        b4_red = image[:, :, 3]
        b8_nir = image[:, :, 7]

    eps = 1e-8
    ndvi = (b8_nir - b4_red) / (b8_nir + b4_red + eps)

    # Clip to valid range and compute spatial mean
    ndvi = np.clip(ndvi, -1.0, 1.0)
    mean_ndvi: float = float(np.mean(ndvi))

    # Final safety clip (mean should already be in range, but guard
    # against floating-point edge cases)
    mean_ndvi = max(-1.0, min(1.0, mean_ndvi))

    return mean_ndvi


# ---------------------------------------------------------------------------
# Human-readable explanation
# ---------------------------------------------------------------------------

def get_rerank_explanation(result: RerankedResult) -> str:
    """Return a human-readable explanation of the re-ranking decision.

    Parameters
    ----------
    result : RerankedResult
        A single re-ranked retrieval result.

    Returns
    -------
    str
        One-line explanation string suitable for display in a
        Streamlit UI or command-line summary.
    """
    if not result.rerank_applied:
        return (
            "Physics re-ranking: N/A "
            "(NDVI not available for this modality)"
        )

    penalty = result.ndvi_penalty

    if penalty < 0.01:
        return "Physics re-ranking: \u2713 Consistent vegetation signature"

    if penalty < 0.05:
        return (
            f"Physics re-ranking: ~Moderate vegetation difference "
            f"(penalty: -{penalty:.2f})"
        )

    return (
        f"Physics re-ranking: \u26a0 Large vegetation mismatch "
        f"(penalty: -{penalty:.2f})"
    )
