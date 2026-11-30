from __future__ import annotations

from dataclasses import replace
import re
import threading
from typing import Callable, Protocol

from mission_14_31.core.evidence import (INSUFFICIENT, SUPPORTED, SYSTEM_ERROR,
                                          UNAVAILABLE, validate_citations, validate_evidence)
from mission_14_31.backend.generation import EvidenceAwareDemoGenerator

from .approval import SessionApprovalRegistry
from .config import InferenceSettings
from .contracts import (DETERMINISTIC_DEMO, GENERATION_VALIDATION_FAILED,
                        INFERENCE_APPROVAL_REQUIRED, INSUFFICIENT_EVIDENCE,
                        MODEL_UNAVAILABLE, SYSTEM_ERROR as OUTER_SYSTEM_ERROR,
                        SUPPORTED_GENERATED, VALIDATION_UNAVAILABLE,
                        EvidencePackage, PipelineResponse)
from .evidence_package import EvidencePackageError, make_evidence_package
from .ollama import GenerationCancelled, LocalOllamaClient, ModelUnavailable
from .structured_output import OutputValidationError, parse_proposed_answer, validate_structured_answer
from mission_14_12.d817.security_gate import PhaseBAdmission


class ClaimVerifier(Protocol):
    def verify(self, claim: str, exact_quotes: tuple[str, ...], *, question: str) -> str: ...


class ExactQuoteClaimVerifier:
    """Conservative verifier: only a literal complete-claim substring can pass."""
    def verify(self, claim: str, exact_quotes: tuple[str, ...], *, question: str) -> str:
        return "SUPPORTED" if any(claim in quote for quote in exact_quotes) else "UNKNOWN"


class Retriever(Protocol):
    def query(self, document_id: str, question: str) -> list[dict]: ...
    def document(self, document_id: str) -> dict: ...


class PDFLibraryAdapter:
    """Read-only adapter over the existing M14.30 PDFLibrary retrieval/index."""
    def __init__(self, library):
        self.library = library

    def query(self, document_id: str, question: str) -> list[dict]:
        return self.library.query(document_id, question, rerank=True)

    def document(self, document_id: str) -> dict:
        record = self.library._records.get(document_id)
        if record is None:
            raise KeyError(document_id)
        return {"document_id": document_id, "page_count": record.metadata["page_count"],
                "source_sha256": record.metadata["sha256"], "file_name": record.metadata["file_name"]}

    def list_documents(self) -> dict:
        return self.library.list_documents()

    def import_pdf(self, data: bytes, filename: str) -> tuple[dict, bool]:
        return self.library.import_bytes(data, filename)

    def remove_document(self, document_id: str) -> bool:
        return self.library.remove(document_id)


class ReadOnlyPDFLibraryAdapter:
    """Expose only retrieval and document metadata for a shared persisted library."""
    def __init__(self, library):
        self.library = library

    def query(self, document_id: str, question: str) -> list[dict]:
        return self.library.query(document_id, question, rerank=True)

    def query_with_diagnostics(self, document_id: str, question: str, *, observer) -> list[dict]:
        """Emit evaluation-only stage diagnostics while preserving retrieval results."""
        def emit(_event_name: str, payload: dict) -> None:
            observer(payload)
        return self.library.query(document_id, question, rerank=True,
                                  diagnostic_callback=emit)

    def document(self, document_id: str) -> dict:
        record = self.library._records.get(document_id)
        if record is None:
            raise KeyError(document_id)
        return {"document_id": document_id, "page_count": record.metadata["page_count"],
                "source_sha256": record.metadata["sha256"], "file_name": record.metadata["file_name"]}

    def list_documents(self) -> list[dict]:
        return self.library.list_documents()


class GroundedAnswerPipeline:
    def __init__(self, *, retriever: Retriever, settings: InferenceSettings,
                 approval_registry: SessionApprovalRegistry,
                 ollama: LocalOllamaClient | None = None,
                 claim_verifier: ClaimVerifier | None = None,
                 demo_generator: EvidenceAwareDemoGenerator | None = None,
                 evaluation_runs=None,
                 phase_b_admission: PhaseBAdmission | None = None):
        settings.validate()
        self.retriever = retriever
        self.settings = settings
        self.approval_registry = approval_registry
        self.ollama = ollama or LocalOllamaClient(settings, approval_registry=approval_registry,
                                                  evaluation_runs=evaluation_runs)
        if evaluation_runs is not None and not isinstance(self.ollama, LocalOllamaClient):
            raise RuntimeError("Evaluation runs require the budget-enforcing local Ollama adapter.")
        if isinstance(self.ollama, LocalOllamaClient):
            self.ollama.phase_b_admission = phase_b_admission
        if ollama is not None and evaluation_runs is not None:
            self.ollama.evaluation_runs = evaluation_runs
        self.claim_verifier = claim_verifier or ExactQuoteClaimVerifier()
        self.demo_generator = demo_generator or EvidenceAwareDemoGenerator()
        self._slots = threading.BoundedSemaphore(settings.max_concurrent_requests)

    def run(self, *, question: str, document_id: str, mode: str = "demo",
            session_id: str = "", approval_token: str | None = None,
            cancelled: threading.Event | None = None,
            capture_observer: Callable[[str, dict], None] | None = None,
            evaluation_run_id: str | None = None,
            evaluation_case_id: str | None = None,
            evaluation_request_id: str | None = None,
            evaluation_runs=None) -> PipelineResponse:
        try:
            doc = self.retriever.document(document_id)
            diagnostic_query = getattr(self.retriever, "query_with_diagnostics", None)
            if capture_observer is not None and callable(diagnostic_query):
                passages = diagnostic_query(document_id, question,
                    observer=lambda payload: capture_observer("retrieval_diagnostics", payload))
            else:
                passages = self.retriever.query(document_id, question)
        except KeyError:
            return self._response(SYSTEM_ERROR, "Selected document was not found.", document_id)
        except Exception as exc:
            return self._response(OUTER_SYSTEM_ERROR, f"Retrieval failed safely ({type(exc).__name__}).", document_id)
        if capture_observer is not None:
            capture_observer("retrieved", {"passages": passages})
        validation_passages = _normalize_intra_sentence_linebreaks(passages)
        evidence = validate_evidence(question, validation_passages, selected_document_id=document_id,
                                     page_count=doc["page_count"])
        if capture_observer is not None:
            capture_observer("evidence_validation", evidence)
        if evidence.status == INSUFFICIENT:
            return self._response(INSUFFICIENT_EVIDENCE,
                "The selected document does not provide sufficient evidence to answer this question.", document_id,
                audit={"evidence_reason": evidence.reason, "model_calls": 0})
        if evidence.status == SYSTEM_ERROR:
            return self._response(OUTER_SYSTEM_ERROR, "Evidence provenance validation failed.", document_id,
                                  audit={"evidence_reason": evidence.reason, "model_calls": 0})
        if evidence.status == UNAVAILABLE:
            return self._response(VALIDATION_UNAVAILABLE,
                "Krith could not reliably verify whether the retrieved evidence answers this question.", document_id,
                audit={"evidence_reason": evidence.reason, "model_calls": 0})
        evidence = _restore_exact_linewrapped_support_quotes(evidence, passages, validation_passages)
        if capture_observer is not None:
            capture_observer("approved_evidence", evidence)
        incomplete_quotes = [item["text"] for item in evidence.supporting_quotes
                             if not _ends_at_sentence_boundary(item.get("text", ""))]
        if incomplete_quotes:
            # Retrieved chunks/pages can end mid-sentence. Do not present an
            # unterminated tail as a complete quotation or send it to a model.
            return self._response(VALIDATION_UNAVAILABLE,
                "Retrieved evidence ended before a complete sentence boundary; no quotation was presented.",
                document_id, audit={"reason": "unterminated_supporting_quote", "model_calls": 0})
        try:
            approved_by_chunk: dict[str, list[str]] = {}
            for quote in evidence.supporting_quotes:
                approved_by_chunk.setdefault(quote["chunk_id"], []).append(quote["text"])
            package = make_evidence_package(question, document_id, list(evidence.supporting_chunks),
                    max_items=self.settings.max_evidence_items, max_chars=self.settings.max_evidence_chars,
                    approved_quotes_by_chunk={k: tuple(v) for k, v in approved_by_chunk.items()})
        except EvidencePackageError as exc:
            return self._response(OUTER_SYSTEM_ERROR, "Retrieved evidence could not be packaged safely.", document_id,
                                  audit={"package_error": str(exc), "model_calls": 0})
        if mode == "demo":
            return self._demo(question, passages, document_id, doc["page_count"], evidence)
        if mode != "ai":
            return self._response(OUTER_SYSTEM_ERROR, "Unknown answer mode.", document_id,
                                  audit={"model_calls": 0})
        if not self.settings.enabled:
            return self._preview_state(MODEL_UNAVAILABLE,
                "Local AI answers are disabled in this profile.", question, passages, document_id,
                doc["page_count"], evidence, {"model_calls": 0, "model": self.settings.model_name})
        if not self.approval_registry.allows(session_id, approval_token, model_name=self.settings.model_name):
            return self._preview_state(INFERENCE_APPROVAL_REQUIRED,
                f"A local inference call to {self.settings.model_name} requires explicit session approval.",
                question, passages, document_id, doc["page_count"], evidence,
                {"model_calls": 0, "deterministic_preview_available": True})
        if cancelled is not None and cancelled.is_set():
            return self._response(GENERATION_VALIDATION_FAILED, "Generation was cancelled before dispatch.",
                                  document_id, audit={"model_calls": 0, "cancelled": True,
                                                      "reason": "cancelled"})
        if not self._slots.acquire(blocking=False):
            return self._response(MODEL_UNAVAILABLE, "The local inference concurrency limit is busy.", document_id,
                                  audit={"model_calls": 0})
        try:
            generation_options = {"session_id": session_id,
                                  "approval_token": approval_token,
                                  "cancelled": cancelled}
            if evaluation_run_id is not None:
                generation_options.update(evaluation_run_id=evaluation_run_id,
                    evaluation_case_id=evaluation_case_id,
                    evaluation_request_id=evaluation_request_id,
                    evaluation_runs=evaluation_runs)
            raw = self.ollama.generate(package, **generation_options)
            proposed = parse_proposed_answer(raw)
            if proposed.uncertainty and proposed.uncertainty.strip():
                return self._generation_failed(question, passages, document_id, doc["page_count"], evidence,
                    "model_reported_uncertainty", raw_present=True)
            claims, reason = validate_structured_answer(proposed, package)
            if reason:
                return self._generation_failed(question, passages, document_id, doc["page_count"], evidence,
                    reason, raw_present=True)
            required_ids = {chunk.get("metadata", {}).get("chunk_id")
                            for chunk in evidence.supporting_chunks}
            referenced_ids = {item.get("evidence_id") for claim in claims for item in claim.get("evidence", [])}
            if required_ids - referenced_ids:
                return self._generation_failed(question, passages, document_id, doc["page_count"], evidence,
                    "answer_omits_a_required_evidence_component", raw_present=True)
            verified_claims = []
            for claim, checked in zip(proposed.claims, claims):
                verdict = self.claim_verifier.verify(claim.text,
                    tuple(item["quote"] for item in checked["evidence"]), question=question)
                if verdict != "SUPPORTED":
                    return self._generation_failed(question, passages, document_id, doc["page_count"], evidence,
                        "claim_support_not_established", raw_present=True,
                        claim_verdict=verdict)
                verified_claims.append(checked)
            # Revocation can race with an already-dispatched synchronous local
            # request. The transport cannot forcibly stop that HTTP operation;
            # however, neither a revoked grant nor a cancellation may yield a
            # verified answer after the response returns.
            if ((cancelled is not None and cancelled.is_set())
                    or not self.approval_registry.allows(
                        session_id, approval_token, model_name=self.settings.model_name)):
                return self._generation_failed(
                    question, passages, document_id, doc["page_count"], evidence,
                    "consent_or_cancellation_changed_during_generation", raw_present=True)
            citations = self._citations(verified_claims)
            return PipelineResponse(SUPPORTED_GENERATED, proposed.answer, True, document_id,
                tuple(citations), tuple(verified_claims),
                {"evidence_reason": evidence.reason, "claim_verification": "EXACT_QUOTE_ONLY",
                 "semantic_entailment_verified": False, "model_calls": 1,
                 "model_name": self.settings.model_name, "model_digest_pinned": self.settings.expected_digest},
                "LOCAL_OLLAMA_STRUCTURED_OUTPUT")
        except GenerationCancelled:
            return self._generation_failed(question, passages, document_id, doc["page_count"], evidence,
                                           "cancelled", raw_present=False)
        except OutputValidationError as exc:
            return self._generation_failed(question, passages, document_id, doc["page_count"], evidence,
                                           str(exc), raw_present=True,
                                           pipeline_failure_reason="structured_output_invalid")
        except ModelUnavailable as exc:
            return self._preview_state(MODEL_UNAVAILABLE,
                "The configured local model is unavailable or failed its identity check.",
                question, passages, document_id, doc["page_count"], evidence,
                {"error": str(exc), "ollama_metadata_calls": 1,
                 "model_calls": int(exc.generation_attempted)})
        except Exception as exc:
            return self._response(OUTER_SYSTEM_ERROR,
                f"The local generation pipeline failed safely ({type(exc).__name__}).", document_id,
                audit={"model_calls": 1})
        finally:
            self._slots.release()

    def _demo(self, question, passages, document_id, page_count, evidence):
        # Use the already-validated result. Re-running the validator against raw
        # line-wrapped text here would recreate a clipped quote after repair.
        if evidence.status != SUPPORTED:
            return self._response(INSUFFICIENT_EVIDENCE if evidence.status == INSUFFICIENT else VALIDATION_UNAVAILABLE,
                evidence.message, document_id, audit={"evidence_reason": evidence.reason,
                "semantic_entailment_verified": False, "model_calls": 0})
        citations, citation_error = validate_citations(evidence, selected_document_id=document_id,
                                                        page_count=page_count, retrieved=passages)
        quotes = [item.get("text", "") for item in evidence.supporting_quotes]
        if citation_error or not quotes or any(not _ends_at_sentence_boundary(q) for q in quotes):
            return self._response(VALIDATION_UNAVAILABLE,
                "Krith could not reliably verify whether the retrieved evidence answers this question.",
                document_id, audit={"evidence_reason": evidence.reason,
                "citation_error": citation_error, "model_calls": 0})
        answer = "DETERMINISTIC EVIDENCE DEMO — not an AI-generated answer\n\n" + "\n\n".join(
            f'“{quote}”' for quote in quotes)
        return PipelineResponse(DETERMINISTIC_DEMO, answer, True, document_id,
            tuple(citations), (), {"evidence_reason": evidence.reason,
            "semantic_entailment_verified": False, "model_calls": 0}, DETERMINISTIC_DEMO)

    def _preview_state(self, status, message, question, passages, document_id, page_count, evidence, audit):
        demo = self._demo(question, passages, document_id, page_count, evidence)
        preview = demo.answer if demo.status == DETERMINISTIC_DEMO else "No deterministic evidence preview is available."
        return PipelineResponse(status, message + "\n\nDeterministic evidence preview (not an AI answer):\n" + preview,
            False, document_id, tuple(demo.citations) if demo.status == DETERMINISTIC_DEMO else (), (),
            {"evidence_reason": evidence.reason, "semantic_entailment_verified": False,
             "fallback_mode": DETERMINISTIC_DEMO, **audit}, DETERMINISTIC_DEMO)

    def _generation_failed(self, question, passages, document_id, page_count, evidence, reason,
                           *, raw_present: bool, claim_verdict: str | None = None,
                           pipeline_failure_reason: str | None = None):
        demo = self._demo(question, passages, document_id, page_count, evidence)
        audit = {"reason": reason, "raw_response_preserved_in_memory": raw_present,
                 "claim_verdict": claim_verdict, "semantic_entailment_verified": False,
                 "fallback_mode": DETERMINISTIC_DEMO, "model_calls": 1}
        if pipeline_failure_reason is not None:
            audit["pipeline_failure_reason"] = pipeline_failure_reason
        return PipelineResponse(GENERATION_VALIDATION_FAILED,
            "Generated answer could not be fully verified. " + demo.answer, False, document_id,
            tuple(demo.citations) if demo.status == DETERMINISTIC_DEMO else (), (),
            audit,
            "LOCAL_OLLAMA_STRUCTURED_OUTPUT")

    @staticmethod
    def _citations(claims):
        seen = set(); out = []
        for claim in claims:
            for item in claim["evidence"]:
                key = (item["document_id"], item["evidence_id"])
                if key not in seen:
                    out.append({"source": item["source"], "document_id": item["document_id"],
                                "chunk_id": item["evidence_id"], "page": item["page"]})
                    seen.add(key)
        return out

    @staticmethod
    def _response(status, answer, document_id, *, citations=(), audit=None):
        return PipelineResponse(status, answer, status in {INSUFFICIENT_EVIDENCE, DETERMINISTIC_DEMO},
                                document_id, tuple(citations), (), audit or {}, DETERMINISTIC_DEMO)


def _ends_at_sentence_boundary(text: str) -> bool:
    """Require visible terminal punctuation before quoting a retrieved sentence."""
    if not isinstance(text, str):
        return False
    value = text.rstrip()
    if not value or value.endswith(("...", "…")):
        return False
    while value and value[-1] in {'"', "'", "”", "’", ")", "]", "}"}:
        value = value[:-1].rstrip()
    return bool(value) and value[-1] in ".!?"


_LINEBREAK_BETWEEN_LOWERCASE = re.compile(r"(?<=[a-z])\r?\n(?=[a-z])")


def _normalize_intra_sentence_linebreaks(passages):
    """Normalize a narrow PDF visual line wrap for analysis only.

    Only a single newline between lowercase letters with no intervening
    punctuation is treated as whitespace. Output quotations are mapped back to
    the original retrieved passage before citation or display.
    """
    normalized = []
    for passage in passages:
        if not isinstance(passage, dict) or not isinstance(passage.get("text"), str):
            normalized.append(passage)
            continue
        text = _LINEBREAK_BETWEEN_LOWERCASE.sub(" ", passage["text"])
        normalized.append({**passage, "text": text})
    return normalized


def _restore_exact_linewrapped_support_quotes(evidence, passages, validation_passages=None):
    """Restore exact source quotes and chunk records after whitespace analysis."""
    original_by_chunk = {}
    analysis_by_chunk = {}
    for passage in passages:
        metadata = passage.get("metadata", {}) if isinstance(passage, dict) else {}
        chunk_id = metadata.get("chunk_id") if isinstance(metadata, dict) else None
        if isinstance(chunk_id, str):
            original_by_chunk.setdefault(chunk_id, passage)
    for passage in validation_passages or passages:
        metadata = passage.get("metadata", {}) if isinstance(passage, dict) else {}
        chunk_id = metadata.get("chunk_id") if isinstance(metadata, dict) else None
        if isinstance(chunk_id, str):
            analysis_by_chunk.setdefault(chunk_id, passage)

    changed = False
    restored_quotes = []
    for item in evidence.supporting_quotes:
        quote = item.get("text", "") if isinstance(item, dict) else ""
        chunk_id = item.get("chunk_id") if isinstance(item, dict) else None
        original = original_by_chunk.get(chunk_id)
        analysis = analysis_by_chunk.get(chunk_id)
        source_text = original.get("text") if isinstance(original, dict) else None
        analysis_text = analysis.get("text") if isinstance(analysis, dict) else None
        restored = _map_analysis_quote_to_source(quote, analysis_text, source_text) \
            if isinstance(analysis_text, str) and isinstance(source_text, str) else quote
        changed = changed or restored != quote
        restored_quotes.append({**item, "text": restored} if isinstance(item, dict) else item)

    restored_chunks = []
    for chunk in evidence.supporting_chunks:
        metadata = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
        chunk_id = metadata.get("chunk_id") if isinstance(metadata, dict) else None
        restored_chunks.append(original_by_chunk.get(chunk_id, chunk))
        changed = changed or original_by_chunk.get(chunk_id, chunk) is not chunk

    if not changed:
        return evidence
    return replace(evidence, supporting_chunks=tuple(restored_chunks),
                   supporting_quotes=tuple(restored_quotes))


def _map_analysis_quote_to_source(quote: str, analysis_text: str, source_text: str) -> str:
    """Map a unique whitespace-normalized quote to an exact source substring."""
    if not quote or not analysis_text or not source_text:
        return quote
    analysis_matches = list(re.finditer(re.escape(quote), analysis_text))
    if len(analysis_matches) != 1:
        return quote
    tokens = [token for token in re.split(r"\s+", quote.strip()) if token]
    if not tokens:
        return quote
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    source_matches = list(re.finditer(pattern, source_text))
    if len(source_matches) != 1:
        return quote
    exact = source_matches[0].group(0)
    # Reject a mapping that differs by anything beyond the approved line-wrap
    # normalization. This keeps provenance checks exact and fail-closed.
    if _LINEBREAK_BETWEEN_LOWERCASE.sub(" ", exact) != quote:
        return quote
    return exact
