"""Mission 14.8 isolated, pinned local embedding loader."""
from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((EXPERIMENT_ROOT / "run_config.json").read_text(encoding="utf-8-sig"))
MODEL_NAME = CONFIG["embedding_model"]
MODEL_PATH = Path(CONFIG["embedding_path"]).resolve(strict=True)
MODEL_REVISION = CONFIG["embedding_snapshot"]
BATCH_SIZE = 32
EMBEDDING_DIMENSION = int(CONFIG["expected_embedding_dimension"])


def _validated_model_directory() -> Path:
    if MODEL_PATH.name != MODEL_REVISION or not MODEL_PATH.is_dir():
        raise RuntimeError("Pinned local embedding snapshot is missing or mismatched.")
    required = ("modules.json", "config.json", "model.safetensors", "tokenizer.json")
    missing = [name for name in required if not (MODEL_PATH / name).is_file()]
    if missing:
        raise RuntimeError(f"Pinned local embedding snapshot is incomplete: {missing}")
    return MODEL_PATH


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """Load only from the frozen local snapshot; remote resolution is disabled."""
    local_path = _validated_model_directory()
    return SentenceTransformer(str(local_path), local_files_only=True)


def embed_chunks(chunks: list[dict], model: SentenceTransformer | None = None) -> list[dict]:
    if not chunks:
        return []
    if model is None:
        model = load_embedding_model()
    texts = []
    for position, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise TypeError(f"Chunk at position {position} must be a dictionary.")
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Chunk at position {position} has missing or empty text.")
        texts.append(text)
    embeddings = model.encode(texts, batch_size=BATCH_SIZE, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    expected_shape = (len(chunks), EMBEDDING_DIMENSION)
    if embeddings.shape != expected_shape:
        raise ValueError(f"Expected embedding shape {expected_shape}, received {embeddings.shape}.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not properly normalized.")
    return [{**chunk, "embedding": embedding} for chunk, embedding in zip(chunks, embeddings)]
