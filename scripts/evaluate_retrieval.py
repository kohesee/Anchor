"""Reproducible retrieval evaluation for exported ANCHOR galleries.

Writes metrics.json next to this script. Metrics are calculated directly from
precomputed test embeddings and matching FAISS indexes; model inference is not
included in the latency measurement.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
from typing import Any

import numpy as np

from modules.loader import get_system

INDEX_KEY = {"s1": "sar", "s2": "ms", "optical": "optical", "pan": "pan", "ms": "ms"}
ROUTES = {
    "ben": (("s1", "s1"), ("s1", "s2"), ("s1", "optical"), ("s2", "s2"), ("s2", "s1"), ("s2", "optical"), ("optical", "optical"), ("optical", "s1"), ("optical", "s2")),
    "dsrsid": (("pan", "pan"), ("pan", "ms"), ("ms", "ms"), ("ms", "pan")),
}


def ben_relevant(query: list[str], candidate: list[str]) -> bool:
    union = set(query) | set(candidate)
    return bool(union) and len(set(query) & set(candidate)) / len(union) >= 0.5


def evaluate_ben(gallery: dict[str, Any], source: str, target: str, k: int) -> dict[str, float]:
    queries = gallery["embeddings_by_modality"][INDEX_KEY[source]]
    index = gallery["faiss_indices"][INDEX_KEY[target]]
    labels = gallery["labels"]
    all_classes = sorted({label for row in labels for label in row})
    class_index = {label: idx for idx, label in enumerate(all_classes)}
    matrix = np.zeros((len(labels), len(all_classes)), dtype=np.uint8)
    for row_idx, row in enumerate(labels):
        matrix[row_idx, [class_index[label] for label in row]] = 1
    intersections = matrix @ matrix.T
    sizes = matrix.sum(axis=1)
    relevance = intersections / np.maximum(sizes[:, None] + sizes[None, :] - intersections, 1) >= 0.5
    totals = relevance.sum(axis=1)
    fetch = min(len(labels), k + 1 if source == target else k)
    started = time.perf_counter()
    _, found = index.search(np.ascontiguousarray(queries, dtype=np.float32), fetch)
    elapsed = (time.perf_counter() - started) * 1000 / len(queries)
    values = []
    for query_idx, row in enumerate(found):
        ranked = [int(idx) for idx in row if not (source == target and idx == query_idx)][:k]
        hits = relevance[query_idx, ranked].sum()
        precision = hits / k
        recall = hits / min(k, totals[query_idx]) if totals[query_idx] else 0.0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"f1": round(float(np.mean(values)), 4), "latency_ms": round(float(elapsed), 4)}

def evaluate_dsrsid(gallery: dict[str, Any], source: str, target: str, k: int) -> dict[str, float]:
    queries = gallery["embeddings_by_modality"][INDEX_KEY[source]]
    index = gallery["faiss_indices"][INDEX_KEY[target]]
    labels = gallery["labels"]
    fetch = min(len(labels), k + 1 if source == target else k)
    started = time.perf_counter()
    _, found = index.search(np.ascontiguousarray(queries, dtype=np.float32), fetch)
    elapsed = (time.perf_counter() - started) * 1000 / len(queries)
    precisions, aps = [], []
    for query_idx, row in enumerate(found):
        ranked = [int(idx) for idx in row if not (source == target and idx == query_idx)][:k]
        relevant = np.array([labels[idx] == labels[query_idx] for idx in ranked], dtype=np.float32)
        precisions.append(float(relevant.mean()))
        hit_positions = np.flatnonzero(relevant) + 1
        aps.append(float(np.mean(np.arange(1, len(hit_positions) + 1) / hit_positions)) if len(hit_positions) else 0.0)
    return {"p_at_k": round(float(np.mean(precisions)), 4), "map_at_k": round(float(np.mean(aps)), 4), "latency_ms": round(float(elapsed), 4)}


def main() -> None:
    state = get_system()
    if state.using_mock_data:
        raise RuntimeError("Real assets are required for evaluation.")
    output: dict[str, Any] = {"ben": {}, "dsrsid": {}, "notes": ["BEN relevance: Jaccard label overlap >= 0.5; recall denominator capped at k.", "DSRSID mAP is calculated at k from exact class matches.", "Physics re-ranking excluded: no exported per-row NDVI metadata."]}
    for dataset, gallery in (("ben", state.ben_gallery), ("dsrsid", state.dsrsid_gallery)):
        for source, target in ROUTES[dataset]:
            name = f"{source}_to_{target}"
            output[dataset][name] = {
                "at_5": evaluate_ben(gallery, source, target, 5) if dataset == "ben" else evaluate_dsrsid(gallery, source, target, 5),
                "at_10": evaluate_ben(gallery, source, target, 10) if dataset == "ben" else evaluate_dsrsid(gallery, source, target, 10),
            }
            print(dataset, name, output[dataset][name])
    path = Path(__file__).resolve().parent / "metrics.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

