"""
explain.py â€” Human-readable explanations and confidence assessments for
ANCHOR retrieval results.

This module turns raw similarity scores and label metadata into structured
``Explanation`` objects that the Streamlit UI can render directly.  It
supports both multi-label semantics (BEN-14K) and single-label semantics
(DSRSID).

Dependencies: standard library only (``dataclasses``, ``enum``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Union


# ---------------------------------------------------------------------------
# Confidence level enum
# ---------------------------------------------------------------------------

class ConfidenceLevel(Enum):
    """Discretised confidence bucket derived from a similarity score."""

    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


# Colour mapping ----------------------------------------------------------

_CONFIDENCE_COLORS: dict[ConfidenceLevel, str] = {
    ConfidenceLevel.HIGH: "#22c55e",   # green
    ConfidenceLevel.MEDIUM: "#f59e0b", # amber
    ConfidenceLevel.LOW: "#ef4444",    # red
}


# ---------------------------------------------------------------------------
# Explanation dataclass
# ---------------------------------------------------------------------------

@dataclass
class Explanation:
    """Complete explanation payload for a single query â†” candidate pair.

    Attributes
    ----------
    similarity_score:
        Raw cosine-similarity score in [0, 1].
    confidence:
        Bucketed confidence level (HIGH / MEDIUM / LOW).
    confidence_color:
        Hex colour string corresponding to the confidence level.
    overlapping_labels:
        Labels present in **both** query and candidate (BEN multi-label).
    matched_class:
        The class name when the single-label class matches (DSRSID),
        otherwise ``None``.
    is_class_match:
        ``True`` when the candidate class equals the query class.
    summary_line:
        One-line human-readable explanation for compact display.
    detail_lines:
        Additional detail lines for an expanded / tooltip view.
    """

    similarity_score: float
    confidence: ConfidenceLevel
    confidence_color: str
    overlapping_labels: List[str] = field(default_factory=list)
    matched_class: Optional[str] = None
    is_class_match: bool = False
    summary_line: str = ""
    detail_lines: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_confidence(score: float) -> ConfidenceLevel:
    """Map a similarity score to a confidence bucket.

    Parameters
    ----------
    score:
        Similarity score in [0, 1].

    Returns
    -------
    ConfidenceLevel
        HIGH if *score* â‰¥ 0.85, MEDIUM if â‰¥ 0.65, else LOW.
    """
    if score >= 0.85:
        return ConfidenceLevel.HIGH
    if score >= 0.65:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


def _explain_ben(
    query_labels: Sequence[str],
    candidate_labels: Sequence[str],
    score: float,
    confidence: ConfidenceLevel,
) -> Explanation:
    """Build an ``Explanation`` for a BEN-14K (multi-label) pair.

    Parameters
    ----------
    query_labels:
        Iterable of label strings for the query image.
    candidate_labels:
        Iterable of label strings for the candidate image.
    score:
        Similarity score in [0, 1].
    confidence:
        Pre-computed confidence bucket.

    Returns
    -------
    Explanation
    """
    q_set = set(query_labels)
    c_set = set(candidate_labels)
    overlap = sorted(q_set & c_set)
    total_query = len(q_set)

    # --- summary line ---
    if len(overlap) == 0:
        summary = "No label overlap â€” cross-modal structural match"
    elif len(overlap) == total_query:
        summary = (
            f"Matches on: {', '.join(overlap)} "
            f"({len(overlap)}/{total_query} labels)"
        )
    else:
        summary = (
            f"Partial match: {', '.join(overlap)} "
            f"({len(overlap)}/{total_query} labels)"
        )

    # --- detail lines ---
    details: list[str] = [
        f"Similarity: {score:.4f}",
        f"Confidence: {confidence.value}",
        f"Query labels: {', '.join(query_labels)}",
        f"Candidate labels: {', '.join(candidate_labels)}",
        f"Overlapping labels ({len(overlap)}): {', '.join(overlap) if overlap else 'â€”'}",
    ]

    return Explanation(
        similarity_score=score,
        confidence=confidence,
        confidence_color=_CONFIDENCE_COLORS[confidence],
        overlapping_labels=overlap,
        matched_class=None,
        is_class_match=len(overlap) > 0,
        summary_line=summary,
        detail_lines=details,
    )


def _explain_dsrsid(
    query_label: str,
    candidate_label: str,
    score: float,
    confidence: ConfidenceLevel,
) -> Explanation:
    """Build an ``Explanation`` for a DSRSID (single-label) pair.

    Parameters
    ----------
    query_label:
        Class label of the query image.
    candidate_label:
        Class label of the candidate image.
    score:
        Similarity score in [0, 1].
    confidence:
        Pre-computed confidence bucket.

    Returns
    -------
    Explanation
    """
    is_match = query_label.strip().lower() == candidate_label.strip().lower()
    matched_class = candidate_label if is_match else None

    if is_match:
        summary = f"Matched class: {candidate_label} âœ“"
    else:
        summary = f"Different class: query={query_label}, result={candidate_label}"

    details: list[str] = [
        f"Similarity: {score:.4f}",
        f"Confidence: {confidence.value}",
        f"Query class: {query_label}",
        f"Candidate class: {candidate_label}",
        f"Class match: {'Yes âœ“' if is_match else 'No âœ—'}",
    ]

    return Explanation(
        similarity_score=score,
        confidence=confidence,
        confidence_color=_CONFIDENCE_COLORS[confidence],
        overlapping_labels=[],
        matched_class=matched_class,
        is_class_match=is_match,
        summary_line=summary,
        detail_lines=details,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def explain_match(
    query_labels: Union[str, Sequence[str]],
    candidate_labels: Union[str, Sequence[str]],
    similarity_score: float,
    dataset: str = "ben",
) -> Explanation:
    """Generate a human-readable explanation for a single retrieval result.

    Parameters
    ----------
    query_labels:
        Labels for the query image.  For BEN this should be a *list* of
        strings; for DSRSID a single *string*.
    candidate_labels:
        Labels for the candidate image (same convention as *query_labels*).
    similarity_score:
        Cosine-similarity score in [0, 1].
    dataset:
        ``'ben'`` for multi-label BEN-14K semantics, ``'dsrsid'`` for
        single-label DSRSID semantics.

    Returns
    -------
    Explanation
        Fully populated explanation dataclass.

    Raises
    ------
    ValueError
        If *dataset* is not one of the recognised values.

    Examples
    --------
    >>> exp = explain_match(
    ...     ['Broad-leaved forest', 'Pastures', 'Urban fabric'],
    ...     ['Broad-leaved forest', 'Pastures'],
    ...     0.91,
    ...     dataset='ben',
    ... )
    >>> exp.summary_line
    'Matches on: Broad-leaved forest, Pastures (2/3 labels)'

    >>> exp = explain_match('Forest', 'Forest', 0.88, dataset='dsrsid')
    >>> exp.summary_line
    'Matched class: Forest âœ“'
    """
    # Clamp score to [0, 1] for safety
    score = max(0.0, min(1.0, float(similarity_score)))
    confidence = _resolve_confidence(score)

    dataset_key = dataset.strip().lower()

    if dataset_key == "ben":
        q = list(query_labels) if not isinstance(query_labels, str) else [query_labels]
        c = list(candidate_labels) if not isinstance(candidate_labels, str) else [candidate_labels]
        return _explain_ben(q, c, score, confidence)

    if dataset_key == "dsrsid":
        q_str = query_labels if isinstance(query_labels, str) else (query_labels[0] if query_labels else "")
        c_str = candidate_labels if isinstance(candidate_labels, str) else (candidate_labels[0] if candidate_labels else "")
        return _explain_dsrsid(q_str, c_str, score, confidence)

    raise ValueError(
        f"Unknown dataset '{dataset}'. Expected 'ben' or 'dsrsid'."
    )


def explain_batch(
    query_labels: Union[str, Sequence[str]],
    candidate_labels_list: List[Union[str, Sequence[str]]],
    scores: List[float],
    dataset: str = "ben",
) -> List[Explanation]:
    """Explain a batch of retrieval results.

    This is a thin convenience wrapper around :func:`explain_match` that
    iterates over parallel lists of candidate labels and scores.

    Parameters
    ----------
    query_labels:
        Labels of the query image (shared across the batch).
    candidate_labels_list:
        One entry per candidate â€” each element follows the same convention
        as *candidate_labels* in :func:`explain_match`.
    scores:
        Similarity scores corresponding to each candidate.
    dataset:
        ``'ben'`` or ``'dsrsid'``.

    Returns
    -------
    list[Explanation]
        One ``Explanation`` per candidate, in the same order.

    Raises
    ------
    ValueError
        If *candidate_labels_list* and *scores* differ in length.
    """
    if len(candidate_labels_list) != len(scores):
        raise ValueError(
            f"Length mismatch: {len(candidate_labels_list)} candidate label "
            f"entries vs {len(scores)} scores."
        )

    return [
        explain_match(query_labels, cand, s, dataset=dataset)
        for cand, s in zip(candidate_labels_list, scores)
    ]


def format_confidence_badge(confidence: ConfidenceLevel) -> str:
    """Return an HTML badge string suitable for ``st.markdown(â€¦, unsafe_allow_html=True)``.

    Parameters
    ----------
    confidence:
        The confidence level to render.

    Returns
    -------
    str
        An inline ``<span>`` element styled as a coloured pill badge.

    Examples
    --------
    >>> badge = format_confidence_badge(ConfidenceLevel.HIGH)
    >>> 'High' in badge and '#22c55e' in badge
    True
    """
    value = confidence.value if isinstance(confidence, ConfidenceLevel) else getattr(confidence, "value", str(confidence))
    level = value if isinstance(value, ConfidenceLevel) else ConfidenceLevel(str(value))
    color = _CONFIDENCE_COLORS[level]
    return (
        f'<span style="background-color: {color}; color: white; '
        f'padding: 2px 8px; border-radius: 12px; font-size: 0.8em; '
        f'font-weight: 600;">{level.value}</span>'
    )


