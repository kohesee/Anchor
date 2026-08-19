"""Unified retrieval gateway for ANCHOR's BEN-14K and DSRSID pipelines."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from modules.explain import ConfidenceLevel, Explanation, explain_match
from modules.loader import SystemState
from modules.rerank import compute_ndvi, get_rerank_explanation, physics_rerank
from modules.preprocess import preprocess
from modules.router import ModalityInfo, ModalityRouter

logger = logging.getLogger(__name__)

# Router keys differ from exported FAISS/embedding keys for BEN.
_INDEX_KEY = {"s1": "sar", "s2": "ms", "optical": "optical", "pan": "pan", "ms": "ms"}


@dataclass
class RetrievalResult:
    query_modality: str
    query_pipeline: str
    query_display_name: str
    retrieval_mode: str
    target_modalities: List[str]
    results: List[Dict[str, Any]]
    latency_ms: float
    num_results: int
    using_mock_data: bool


class ANCHORGateway:
    """Routes a valid query to the correct trained model and FAISS index."""

    def __init__(self, system_state: SystemState):
        self.system = system_state
        self.router = ModalityRouter()

    def _gallery(self, pipeline: str) -> Dict[str, Any]:
        gallery = self.system.ben_gallery if pipeline == "ben" else self.system.dsrsid_gallery
        if not gallery:
            raise RuntimeError(f"{pipeline.upper()} gallery is unavailable.")
        return gallery

    def _prepare_image(self, image: np.ndarray, channels: int) -> np.ndarray:
        """Validate already-preprocessed CHW model input."""
        img = np.asarray(image, dtype=np.float32)
        if img.ndim != 3 or img.shape[0] != channels:
            raise ValueError(f"Expected preprocessed CHW input with {channels} channels, got {img.shape}.")
        return img[None, ...]
    @staticmethod
    def _unknown_explanation(score: float) -> Explanation:
        score = max(0.0, min(1.0, float(score)))
        confidence = (ConfidenceLevel.HIGH if score >= 0.85 else
                      ConfidenceLevel.MEDIUM if score >= 0.65 else ConfidenceLevel.LOW)
        return Explanation(
            similarity_score=score,
            confidence=confidence,
            confidence_color={ConfidenceLevel.HIGH: "#22c55e", ConfidenceLevel.MEDIUM: "#f59e0b", ConfidenceLevel.LOW: "#ef4444"}[confidence],
            detail_lines=[f"Similarity: {score:.4f}"],
        )

    def _search(
        self,
        query_embedding: np.ndarray,
        query_info: ModalityInfo,
        target_modality: str,
        top_k: int,
        query_labels: Any = None,
        query_ndvi: Optional[float] = None,
    ) -> RetrievalResult:
        start = time.perf_counter()
        if self.router.get_pipeline(target_modality) != query_info.pipeline:
            raise ValueError("Choose query and gallery modalities from the same dataset pipeline.")
        gallery = self._gallery(query_info.pipeline)
        target_key = _INDEX_KEY[target_modality]
        index = gallery.get("faiss_indices", {}).get(target_key)
        if index is None:
            raise RuntimeError(f"FAISS index for {target_modality} is unavailable.")

        target_images = gallery.get("images_by_modality", {}).get(target_key, gallery.get("images", []))
        # Search full index, then keep only rows with a real preview for the
        # selected modality. Sparse BEN preview exports must not become blanks
        # or accidentally display another sensor's image.
        fetch_k = len(gallery["labels"])
        scores, indices = index.search(np.ascontiguousarray(query_embedding, dtype=np.float32), fetch_k)
        valid = [
            pos for pos, row_id in enumerate(indices[0])
            if 0 <= int(row_id) < len(target_images) and target_images[int(row_id)] is not None
        ]
        valid = valid[:max(top_k * 2, top_k)]
        candidate_indices = indices[0][valid]
        candidate_scores = scores[0][valid]
        candidate_ndvis = None
        if query_ndvi is not None and "ndvi" in gallery:
            candidate_ndvis = gallery["ndvi"][candidate_indices]
        reranked = physics_rerank(query_ndvi, candidate_scores, candidate_indices, candidate_ndvis, top_k=top_k)

        target_images = gallery.get("images_by_modality", {}).get(target_key, gallery.get("images", []))
        results: List[Dict[str, Any]] = []
        for rank, item in enumerate(reranked, start=1):
            idx = item.original_idx
            label = gallery["labels"][idx]
            explanation = (explain_match(query_labels, label, item.adjusted_score, dataset=query_info.pipeline)
                           if query_labels is not None else self._unknown_explanation(item.adjusted_score))
            results.append({
                "rank": rank,
                "gallery_idx": idx,
                "original_score": item.original_score,
                "adjusted_score": item.adjusted_score,
                "image": target_images[idx] if idx < len(target_images) else None,
                "labels": label,
                "explanation": explanation,
                "rerank_explanation": get_rerank_explanation(item),
            })

        return RetrievalResult(
            query_modality=query_info.modality,
            query_pipeline=query_info.pipeline,
            query_display_name=query_info.display_name,
            retrieval_mode="same_modal" if query_info.modality == target_modality else "cross_modal",
            target_modalities=[target_modality],
            results=results,
            latency_ms=(time.perf_counter() - start) * 1000,
            num_results=len(results),
            using_mock_data=self.system.using_mock_data,
        )

    def query_from_gallery(
        self, query_modality: str, target_modality: str, query_index: int, top_k: int = 10
    ) -> RetrievalResult:
        """Search a precomputed gallery query. Used for repeatable demo runs."""
        query_info = self.router.get_modality_info(query_modality)
        gallery = self._gallery(query_info.pipeline)
        query_key = _INDEX_KEY[query_modality]
        embeddings = gallery.get("embeddings_by_modality", {}).get(query_key)
        if embeddings is None:
            raise RuntimeError(f"Precomputed embeddings for {query_modality} are unavailable.")
        if not 0 <= query_index < len(embeddings):
            raise IndexError(f"Query index {query_index} is outside gallery range.")
        return self._search(
            embeddings[query_index:query_index + 1], query_info, target_modality, top_k,
            query_labels=gallery["labels"][query_index],
        )

    def query(
        self, image: np.ndarray, query_modality: str, target_modality: str, top_k: int = 10
    ) -> RetrievalResult:
        """Encode a validated arbitrary upload then search a selected gallery modality."""
        query_info = self.router.get_modality_info(query_modality)
        model = self.system.ben_model if query_info.pipeline == "ben" else self.system.dsrsid_model
        if model is None:
            raise RuntimeError(f"{query_info.pipeline.upper()} model is unavailable.")
        channels = model.MODALITY_CHANNELS[query_modality]
        prepared = self._prepare_image(preprocess(image, query_modality), channels)
        embedding = model.encode_numpy(prepared, query_modality, device=self.system.device)
        ndvi = compute_ndvi(prepared[0], query_modality)
        return self._search(embedding, query_info, target_modality, top_k, query_ndvi=ndvi)

    def prepare_query_image(self, image: np.ndarray, mod_info: ModalityInfo) -> np.ndarray:
        return self._prepare_image(image, mod_info.channels)


