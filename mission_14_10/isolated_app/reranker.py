"""Mission 14.8 isolated reranker pinned to a local cached snapshot."""
from __future__ import annotations
import json
from pathlib import Path
from sentence_transformers import CrossEncoder

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((EXPERIMENT_ROOT / "run_config.json").read_text(encoding="utf-8-sig"))
MODEL_NAME = CONFIG["reranker_model"]
MODEL_PATH = Path(CONFIG["reranker_path"]).resolve(strict=True)
MODEL_REVISION = CONFIG["reranker_snapshot"]
if MODEL_PATH.name != MODEL_REVISION or not MODEL_PATH.is_dir():
    raise RuntimeError("Pinned local reranker snapshot is missing or mismatched.")
for required in ("config.json", "model.safetensors", "tokenizer.json"):
    if not (MODEL_PATH / required).is_file():
        raise RuntimeError(f"Pinned local reranker snapshot is incomplete: {required}")

reranker = CrossEncoder(str(MODEL_PATH), local_files_only=True)


def rerank_chunks(question: str, chunks: list[dict], top_k: int = 3) -> list[dict]:
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if not chunks:
        return []
    scores = reranker.predict([(question, chunk["text"]) for chunk in chunks])
    ranked = []
    for chunk, score in zip(chunks, scores):
        item = chunk.copy()
        item["rerank_score"] = float(score)
        ranked.append(item)
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_k]
