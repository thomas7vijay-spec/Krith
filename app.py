
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from audited_generator import generate_audited_answer
from generator import assess_pdf_evidence
from ingestion.hybrid_retriever import HybridRetriever
from ingestion.vector_store import load_vector_store
from reranker import rerank_chunks


_INTERNAL_EVIDENCE_ID_PATTERN = re.compile(
    r"\[E\d+(?:\s*,\s*E\d+)*\]"
)


def _contains_internal_evidence_ids(value: Any) -> bool:
    """Detect internal evidence IDs in nested response data."""

    if isinstance(value, str):
        return bool(_INTERNAL_EVIDENCE_ID_PATTERN.search(value))

    if isinstance(value, dict):
        return any(
            _contains_internal_evidence_ids(key)
            or _contains_internal_evidence_ids(item)
            for key, item in value.items()
        )

    if isinstance(value, (list, tuple)):
        return any(
            _contains_internal_evidence_ids(item)
            for item in value
        )

    return False


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_DIR / "data" / "index"


# --------------------------------------------------
# 2. APPLICATION STATE
# --------------------------------------------------

STATE: dict[str, Any] = {
    "index": None,
    "embedded_chunks": None,
    "retriever": None,
}


# --------------------------------------------------
# 3. APPLICATION LIFECYCLE
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the vector store and initialize the hybrid
    retriever once when the application starts.
    """

    try:
        # Load FAISS index and embedded chunks.
        index, embedded_chunks = load_vector_store(
            load_dir=str(INDEX_DIR)
        )

        # Validate vector-store consistency.
        if index.ntotal != len(embedded_chunks):
            raise RuntimeError(
                "FAISS index size does not match "
                "embedded chunk count."
            )

        # Initialize hybrid retriever once.
        retriever = HybridRetriever(
            index=index,
            embedded_chunks=embedded_chunks,
        )

        # Store application resources.
        STATE["index"] = index
        STATE["embedded_chunks"] = embedded_chunks
        STATE["retriever"] = retriever

        print(
            f"Krith loaded {index.ntotal} indexed passages."
        )

        print(
            "Krith hybrid retriever initialized successfully."
        )

        yield

    finally:
        # Release application references during shutdown.
        STATE["index"] = None
        STATE["embedded_chunks"] = None
        STATE["retriever"] = None

        print("Krith application resources released.")


# --------------------------------------------------
# 4. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Krith API",
    description=(
        "A PDF-grounded AI companion with evidence "
        "assessment and audited answer generation."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# 5. REQUEST SCHEMA
# --------------------------------------------------

class AskRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question to ask Krith.",
    )


# --------------------------------------------------
# 6. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    """
    Report API and vector-store readiness.
    """

    index = STATE["index"]
    embedded_chunks = STATE["embedded_chunks"]
    retriever = STATE["retriever"]

    ready = (
        index is not None
        and embedded_chunks is not None
        and retriever is not None
    )

    return {
        "status": "ok" if ready else "not_ready",
        "service": "krith",
        "vector_store_loaded": ready,
        "indexed_passages": (
            index.ntotal if ready else 0
        ),
        "retriever_initialized": (
            retriever is not None
        ),
    }


# --------------------------------------------------
# 7. MAIN QUESTION-ANSWERING ENDPOINT
# --------------------------------------------------

@app.post("/ask")
def ask_krith(request: AskRequest):
    """
    Retrieve PDF evidence, rerank passages,
    assess evidence sufficiency, and generate
    an audited answer.
    """

    question = request.question.strip()

    # Validate question.
    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    # Retrieve initialized hybrid retriever.
    retriever = STATE["retriever"]

    if retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Krith's retriever is not ready.",
        )

    try:

        # ------------------------------------------
        # STEP 1: HYBRID RETRIEVAL
        # ------------------------------------------

        candidates = retriever.retrieve(
            question=question,
            top_k=30,
            candidate_k=30,
            rrf_k=60,
            dense_weight=1.0,
            bm25_weight=2.0,
        )

        # ------------------------------------------
        # STEP 2: CROSS-ENCODER RERANKING
        # ------------------------------------------

        retrieved_chunks = rerank_chunks(
            question=question,
            chunks=candidates,
            top_k=5,
        )

        # ------------------------------------------
        # STEP 3: PDF EVIDENCE ASSESSMENT
        # ------------------------------------------

        pdf_evidence_sufficient = assess_pdf_evidence(
            question,
            retrieved_chunks,
        )

        # ------------------------------------------
        # STEP 4: AUDITED ANSWER GENERATION
        # ------------------------------------------

        result = generate_audited_answer(
            question,
            retrieved_chunks,
            pdf_evidence_sufficient=pdf_evidence_sufficient,
        )

        # ------------------------------------------
        # API RESPONSE SAFETY VALIDATION
        # ------------------------------------------

        if (
            _contains_internal_evidence_ids(result.get("answer"))
            or _contains_internal_evidence_ids(result.get("audit"))
        ):
            print(
                "[SECURITY] Internal evidence ID detected "
                "in generated response."
            )
            raise HTTPException(
                status_code=500,
                detail="Krith could not process the question.",
            )

        # ------------------------------------------
        # STEP 5: SOURCE PREPARATION
        # ------------------------------------------

        sources = []

        for chunk in retrieved_chunks:

            metadata = chunk.get("metadata") or {}

            sources.append(
                {
                    "text": chunk.get("text", ""),
                    "source": metadata.get(
                        "source",
                        metadata.get("filename"),
                    ),
                    "page": metadata.get("page"),
                    "retrieval_score": chunk.get("score"),
                    "rerank_score": chunk.get("rerank_score"),
                }
            )

        # ------------------------------------------
        # STEP 6: API RESPONSE
        # ------------------------------------------

        return {
            "question": question,
            "pdf_evidence_sufficient": pdf_evidence_sufficient,
            "answer": result.get("answer", ""),
            "accepted": result.get("accepted", False),
            "status": result.get("status", "UNKNOWN"),
            "generation_mode": result.get("generation_mode"),
            "audit": result.get("audit"),
            "pdf_sources": sources,
            "web_research": result.get("web_research"),
        }

    except HTTPException:
        raise

    except Exception as exc:

        # Log internal errors locally.
        print(
            f"[ERROR] Krith request failed: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Krith could not process the question.",
        ) from exc
