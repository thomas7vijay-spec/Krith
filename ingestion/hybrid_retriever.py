
import re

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
    ) -> list[dict]:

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
            return []

        query_tokens = _tokenize(question)

        if not query_tokens:
            return []

        candidate_count = min(
            candidate_k,
            self.index.ntotal,
            len(self.embedded_chunks),
        )

        # 1. Dense semantic retrieval.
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

        _, semantic_indices = self.index.search(
            query_embedding,
            candidate_count,
        )

        # 2. Sparse keyword retrieval.
        keyword_scores = self.bm25.get_scores(query_tokens)

        matching_indices = np.flatnonzero(keyword_scores != 0)

        keyword_indices = matching_indices[
            np.argsort(keyword_scores[matching_indices])[::-1]
        ][:candidate_count]

        # 3. Weighted Reciprocal Rank Fusion.
        fused_scores = {}

        for rank, idx in enumerate(semantic_indices[0], start=1):
            if idx == -1:
                continue

            idx = int(idx)

            fused_scores[idx] = (
                fused_scores.get(idx, 0.0)
                + dense_weight / (rrf_k + rank)
            )

        for rank, idx in enumerate(keyword_indices, start=1):
            idx = int(idx)

            fused_scores[idx] = (
                fused_scores.get(idx, 0.0)
                + bm25_weight / (rrf_k + rank)
            )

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
