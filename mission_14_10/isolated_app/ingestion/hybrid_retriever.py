
import re
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from ingestion.embedder import load_embedding_model


def _tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """Reusable hybrid retriever combining FAISS and BM25."""

    def __init__(
        self,
        index,
        embedded_chunks: list[dict],
    ):
        if index.ntotal != len(embedded_chunks):
            raise ValueError(
                "FAISS index and embedded chunks do not match."
            )

        self.index = index
        self.embedded_chunks = embedded_chunks

        # Reuse the shared embedding model.
        self.model = load_embedding_model()

        # Build BM25 only once during initialization.
        tokenized_corpus = [
            _tokenize(chunk["text"])
            for chunk in embedded_chunks
        ]

        self.bm25 = (
            BM25Okapi(tokenized_corpus)
            if tokenized_corpus
            else None
        )

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        candidate_k: int = 30,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 2.0,
        diagnostic_callback: Callable[[str, dict], None] | None = None,
    ) -> list[dict]:

        def emit(stage: str, status: str, *, candidates=(), error_type=None, **extra) -> None:
            if diagnostic_callback is None:
                return
            payload = {"stage": stage, "status": status,
                       "candidate_count": len(candidates),
                       "candidates": list(candidates), **extra}
            if error_type is not None:
                payload["error_type"] = error_type
            diagnostic_callback("retrieval_diagnostics", payload)

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        for name, value in {
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
        }.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        for name, value in {
            "dense_weight": dense_weight,
            "bm25_weight": bm25_weight,
        }.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive finite number."
                )

        if self.index.ntotal == 0:
            emit("dense", "SKIPPED", reason_code="EMPTY_INDEX")
            emit("bm25", "SKIPPED", reason_code="EMPTY_INDEX")
            emit("rrf", "SKIPPED", reason_code="EMPTY_INDEX",
                 config={"candidate_k": candidate_k, "rrf_k": rrf_k,
                         "dense_weight": dense_weight, "bm25_weight": bm25_weight})
            return []

        query_tokens = _tokenize(question)

        if not query_tokens:
            emit("dense", "SKIPPED", reason_code="NO_QUERY_TOKENS")
            emit("bm25", "SKIPPED", reason_code="NO_QUERY_TOKENS")
            emit("rrf", "SKIPPED", reason_code="NO_QUERY_TOKENS",
                 config={"candidate_k": candidate_k, "rrf_k": rrf_k,
                         "dense_weight": dense_weight, "bm25_weight": bm25_weight})
            return []

        candidate_count = min(
            candidate_k,
            self.index.ntotal,
            len(self.embedded_chunks),
        )

        # 1. Dense semantic retrieval.
        try:
            query_embedding = self.model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            query_embedding = np.asarray(
                query_embedding,
                dtype=np.float32,
            )

            if query_embedding.shape != (1, self.index.d):
                raise ValueError(
                    "Query embedding dimension does not match FAISS index."
                )

            dense_scores, semantic_indices = self.index.search(
                query_embedding,
                candidate_count,
            )
        except Exception as exc:
            emit("dense", "ERROR", error_type=type(exc).__name__)
            raise

        dense_diagnostics = []
        for rank, raw_index in enumerate(semantic_indices[0], start=1):
            idx = int(raw_index)
            if idx < 0:
                continue
            chunk = self.embedded_chunks[idx]
            metadata = chunk.get("metadata", {})
            dense_diagnostics.append({"rank": rank, "chunk_index": idx,
                "chunk_id": metadata.get("chunk_id"), "page": metadata.get("page"),
                "score": float(dense_scores[0][rank - 1])})
        emit("dense", "OK", candidates=dense_diagnostics,
             candidate_limit=candidate_count)

        # 2. Sparse keyword retrieval.
        try:
            keyword_scores = (self.bm25.get_scores(query_tokens) if self.bm25 is not None
                              else np.zeros(len(self.embedded_chunks), dtype=np.float32))
        except Exception as exc:
            emit("bm25", "ERROR", error_type=type(exc).__name__)
            raise

        matching_indices = np.flatnonzero(keyword_scores != 0)

        keyword_indices = matching_indices[
            np.argsort(keyword_scores[matching_indices])[::-1]
        ][:candidate_count]

        bm25_diagnostics = []
        for rank, raw_index in enumerate(keyword_indices, start=1):
            idx = int(raw_index)
            metadata = self.embedded_chunks[idx].get("metadata", {})
            bm25_diagnostics.append({"rank": rank, "chunk_index": idx,
                "chunk_id": metadata.get("chunk_id"), "page": metadata.get("page"),
                "score": float(keyword_scores[idx])})
        emit("bm25", "OK", candidates=bm25_diagnostics,
             nonzero_count=int(len(matching_indices)), candidate_limit=candidate_count)

        # 3. Weighted Reciprocal Rank Fusion.
        try:
            fused_scores = {}

            for rank, idx in enumerate(semantic_indices[0], start=1):
                if idx == -1:
                    continue
                idx = int(idx)
                fused_scores[idx] = (fused_scores.get(idx, 0.0)
                                     + dense_weight / (rrf_k + rank))

            for rank, idx in enumerate(keyword_indices, start=1):
                idx = int(idx)
                fused_scores[idx] = (fused_scores.get(idx, 0.0)
                                     + bm25_weight / (rrf_k + rank))

            dense_ranks = {int(idx): rank for rank, idx in
                           enumerate(semantic_indices[0], start=1) if int(idx) >= 0}
            bm25_ranks = {int(idx): rank for rank, idx in
                          enumerate(keyword_indices, start=1)}
            rrf_indices = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
            fused_diagnostics = []
            for rank, idx in enumerate(rrf_indices, start=1):
                metadata = self.embedded_chunks[idx].get("metadata", {})
                fused_diagnostics.append({"rank": rank, "chunk_index": int(idx),
                    "chunk_id": metadata.get("chunk_id"), "page": metadata.get("page"),
                    "score": float(fused_scores[idx]),
                    "dense_rank": dense_ranks.get(idx), "bm25_rank": bm25_ranks.get(idx)})
        except Exception as exc:
            emit("rrf", "ERROR", error_type=type(exc).__name__)
            raise
        emit("rrf", "OK", candidates=fused_diagnostics,
             config={"candidate_k": candidate_k, "rrf_k": rrf_k,
                     "dense_weight": dense_weight, "bm25_weight": bm25_weight,
                     "top_k": top_k})

        # 4. Return the highest-ranked passages.
        ranked_indices = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )[:top_k]

        results = []

        for idx in ranked_indices:
            chunk = self.embedded_chunks[idx]

            results.append({
                "chunk_index": int(idx),
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": float(fused_scores[idx]),
            })

        return results
