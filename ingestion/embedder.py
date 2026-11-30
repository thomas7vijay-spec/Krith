
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """Load and cache the embedding model."""
    return SentenceTransformer(MODEL_NAME)


def embed_chunks(
    chunks: list[dict],
    model: SentenceTransformer | None = None,
) -> list[dict]:
    """
    Generate normalized embeddings for document chunks.
    """

    if not chunks:
        return []

    if model is None:
        model = load_embedding_model()

    texts = []

    for position, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise TypeError(
                f"Chunk at position {position} must be a dictionary."
            )

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Chunk at position {position} has missing or empty text."
            )

        texts.append(text)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    expected_shape = (len(chunks), EMBEDDING_DIMENSION)

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Expected embedding shape {expected_shape}, "
            f"but received {embeddings.shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    # Validate unit-length vectors.
    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError(
            "Embeddings are not properly normalized."
        )

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append({
            **chunk,
            "embedding": embedding,
        })

    return embedded_chunks
