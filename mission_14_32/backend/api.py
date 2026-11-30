from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
import os
import sys
import threading
import time
from typing import Callable
import uuid

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from mission_14_30.core.pdf_library import PDFLimits, load_local_components
from ..core.approval import SessionApprovalRegistry
from ..core.config import InferenceSettings
from ..core.contracts import GENERATION_VALIDATION_FAILED, PipelineResponse, SUPPORTED_GENERATED
from ..core.ollama import LocalOllamaClient
from ..core.pipeline import GroundedAnswerPipeline, ReadOnlyPDFLibraryAdapter
from ..core.storage import document_store_path, load_document_library_read_only
from mission_14_34B.capture import CaptureError, EvaluationCapture
from mission_14_12.d817.security_gate import PhaseBAdmission, require_phase_b_admission


PUBLIC_API_DESCRIPTION = """\
Krith local PDF RAG API. The `/ask` authorization boundary is a linearization
checkpoint. If consent revocation or cancellation wins before the checkpoint,
the answer is redacted and successful response capture is suppressed. If the
checkpoint wins, acceptance is irrevocable for that request: durable capture
finishes outside authorization locks, and the already accepted response may
arrive after revocation completes. API consumers must treat that response as
authorized at checkpoint time; revocation does not retroactively invalidate a
request that already crossed the checkpoint. The desktop separately suppresses
stale queued results after revoke, cancel, or close. This contract applies to
generated answers and zero-call previews for evaluation requests.
"""


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_id: str = Field(min_length=20, max_length=20)
    mode: str = "demo"
    session_id: str = ""
    approval_token: str | None = None
    request_id: str = ""
    evaluation_case_id: str | None = Field(default=None, max_length=64)
    evaluation_run_id: str | None = Field(default=None, max_length=128)


def create_app(*, pipeline: GroundedAnswerPipeline | None = None,
               settings: InferenceSettings | None = None,
               library_factory: Callable | None = None,
               evaluation_capture: EvaluationCapture | None = None,
               evaluation_run_registry=None,
               phase_b_admission: PhaseBAdmission | None = None) -> FastAPI:
    settings = settings or InferenceSettings.from_environment()
    settings.validate()
    eval_enabled = os.environ.get("KRITH_M1433_EVALUATION_ENABLED") == "1"
    capture_enabled = os.environ.get("KRITH_M1434B_CAPTURE_ENABLED") == "1"
    injected_pipeline_registry = (getattr(pipeline, "evaluation_runs", None)
        or getattr(getattr(pipeline, "ollama", None), "evaluation_runs", None)
        if pipeline is not None else None)
    if evaluation_run_registry is None:
        evaluation_run_registry = injected_pipeline_registry
    elif injected_pipeline_registry is not None and injected_pipeline_registry is not evaluation_run_registry:
        raise RuntimeError("Injected pipeline and app evaluation registries must be the same instance.")
    injected_eval_registry = evaluation_run_registry is not None
    injected_pipeline_eval = any(getattr(obj, "evaluation_runs", None) is not None
        for obj in (pipeline, getattr(pipeline, "ollama", None)) if obj is not None)
    evaluation_requested = (eval_enabled or capture_enabled or injected_eval_registry
                            or injected_pipeline_eval)
    if evaluation_requested:
        try:
            require_phase_b_admission(phase_b_admission)
        except PermissionError as exc:
            # This check precedes capture setup, ledger construction, and
            # injection of an evaluation registry into any pipeline.
            raise RuntimeError("Phase B evaluation is blocked before side effects: "
                               "authenticated admission is required.") from exc
        if os.environ.get("KRITH_NETWORK_POLICY") != "PDF_ONLY" or not settings.enabled:
            raise RuntimeError("Phase B requires PDF_ONLY and explicitly enabled local inference.")
        from mission_14_10A1.evaluation_safety import PINNED_MODEL_DIGEST, PINNED_MODEL_NAME
        if settings.model_name != PINNED_MODEL_NAME or settings.expected_digest != PINNED_MODEL_DIGEST:
            raise RuntimeError("Phase B model identity differs from the frozen local model pin.")
        if evaluation_run_registry is not None:
            budget = getattr(evaluation_run_registry, "budget", None)
            budget_admission = getattr(budget, "phase_b_admission", None)
            registry_admission = getattr(evaluation_run_registry, "phase_b_admission", None)
            if (registry_admission is not phase_b_admission
                    or (budget is not None and budget_admission is not phase_b_admission)):
                raise RuntimeError("Injected evaluation registry is not bound to this Phase B admission.")
    if evaluation_capture is None and os.environ.get("KRITH_M1434B_CAPTURE_ENABLED") == "1":
        from mission_14_34A.evaluation_harness import load_frozen_cases
        repository_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        frozen_case_ids = {case["id"] for case in load_frozen_cases(repository_root)}
        evaluation_capture = EvaluationCapture.from_environment(frozen_case_ids)
    # Keep an injected grounded pipeline and the desktop consent controller on
    # the same in-memory authority. Pipelines created during lifespan receive
    # this registry below; injected pipelines already own their registry.
    approvals = (getattr(pipeline, "approval_registry", None)
                 or SessionApprovalRegistry())
    if evaluation_run_registry is None and os.environ.get("KRITH_M1433_EVALUATION_ENABLED") == "1":
        if (os.environ.get("KRITH_NETWORK_POLICY") != "PDF_ONLY"
                or not settings.enabled or evaluation_capture is None):
            raise RuntimeError("Evaluation mode requires PDF_ONLY, enabled local inference, and encrypted capture.")
        from mission_14_10A1.evaluation_safety import (
            DATASET_SHA256, PINNED_MODEL_DIGEST, PINNED_MODEL_NAME,
            EvaluationRunRegistry, PersistentGenerationBudget,
            load_verified_evaluation_cases,
        )
        repository_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        cases = load_verified_evaluation_cases(repository_root)
        local_data = os.environ.get("LOCALAPPDATA")
        if not local_data:
            raise RuntimeError("LOCALAPPDATA is required for the durable evaluation budget.")
        budget = PersistentGenerationBudget(
            os.path.join(local_data, "Krith", "Mission14_33", "generation_budget.sqlite3"),
            phase_b_admission=phase_b_admission)
        evaluation_run_registry = EvaluationRunRegistry(budget, approvals,
            dataset_sha256=DATASET_SHA256,
            case_ids=(case["id"] for case in cases),
            case_questions={case["id"]: case["question"] for case in cases},
            model_name=settings.model_name,
            model_digest=settings.expected_digest,
            document_id=getattr(evaluation_capture, "document_id", ""))
    state = {"pipeline": pipeline, "ready": pipeline is not None, "startup_error": None,
             "cancellations": {}, "cancel_lock": threading.RLock(),
             "evaluation_capture": evaluation_capture,
             "evaluation_runs": evaluation_run_registry,
             "phase_b_admission": phase_b_admission}
    if pipeline is not None and evaluation_run_registry is not None:
        ollama = getattr(pipeline, "ollama", None)
        if not isinstance(ollama, LocalOllamaClient):
            raise RuntimeError("Evaluation runs require the shared budget-enforcing local Ollama adapter.")
        ollama.evaluation_runs = evaluation_run_registry
        ollama.phase_b_admission = phase_b_admission

    @asynccontextmanager
    async def lifespan(app):
        if os.environ.get("KRITH_NETWORK_POLICY") != "PDF_ONLY":
            raise RuntimeError("KRITH_NETWORK_POLICY must be PDF_ONLY before Mission 14.32 startup.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        if state["pipeline"] is None:
            try:
                root = document_store_path()
                factory = library_factory or (lambda: load_document_library_read_only(
                    root, components=load_local_components(), limits=PDFLimits()))
                library = factory()
                state["pipeline"] = GroundedAnswerPipeline(
                    retriever=ReadOnlyPDFLibraryAdapter(library), settings=settings,
                    approval_registry=approvals,
                    evaluation_runs=state["evaluation_runs"],
                    phase_b_admission=state["phase_b_admission"])
            except Exception as exc:
                state["startup_error"] = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(
                    f"Mission 14.32 PDF library initialization failed ({state['startup_error']})."
                ) from exc
        state["ready"] = True
        try:
            yield
        finally:
            state["ready"] = False
            with state["cancel_lock"]:
                for event in state["cancellations"].values():
                    event.set()
            if state["phase_b_admission"] is not None:
                state["phase_b_admission"].revoke()

    app = FastAPI(title="Krith Mission 14.32 Grounded Local Answer Candidate", version="14.32",
                  description=PUBLIC_API_DESCRIPTION, lifespan=lifespan)
    app.state.mission14_32 = state
    app.state.approvals = approvals
    app.state.evaluation_runs = evaluation_run_registry

    @app.get("/health")
    def health():
        # Health checks intentionally never inspect Ollama metadata or load a model.
        return {"service": "krith-mission-14-32", "live": True,
                "ready": bool(state["ready"]), "network_policy": "PDF_ONLY",
                "generation_mode": "DETERMINISTIC_EVIDENCE_DEMO",
                "ollama_enabled": bool(settings.enabled), "model_name": settings.model_name,
                "inference_requires_session_approval": True}

    @app.get("/documents")
    def documents():
        try:
            return {"documents": state["pipeline"].retriever.list_documents()}
        except AttributeError:
            return {"documents": []}

    @app.post("/documents/import")
    async def import_pdf(filename: str, request: Request):
        retriever = state["pipeline"].retriever
        library = getattr(retriever, "library", None)
        if library is None or not callable(getattr(retriever, "import_pdf", None)):
            raise HTTPException(503, "This shared PDF library is read-only; PDF import is disabled.")
        payload = bytearray()
        async for block in request.stream():
            payload.extend(block)
            if len(payload) > library.limits.max_bytes:
                raise HTTPException(413, "PDF exceeds the configured file-size limit.")
        try:
            metadata, duplicate = retriever.import_pdf(bytes(payload), filename)
            return {"document": metadata, "duplicate": duplicate}
        except (ValueError, OSError) as exc:
            raise HTTPException(422, "PDF could not be imported safely.") from exc

    @app.delete("/documents/{document_id}")
    def remove_document(document_id: str):
        retriever = state["pipeline"].retriever
        if not hasattr(retriever, "remove_document"):
            raise HTTPException(503, "Document removal is unavailable in the injected retriever.")
        if not retriever.remove_document(document_id):
            raise HTTPException(404, "Document not found.")
        return {"removed": True, "document_id": document_id}

    @app.post("/session/approve")
    def approve():
        raise HTTPException(410, "HTTP approval grants are disabled; approve through the desktop consent flow.")

    @app.post("/session/revoke")
    def revoke():
        raise HTTPException(410, "HTTP approval revocation is disabled; revoke through the desktop consent flow.")

    @app.post("/cancel/{request_id}")
    def cancel(request_id: str):
        with state["cancel_lock"]:
            event = state["cancellations"].get(request_id)
            if event is None:
                return {"cancelled": False, "reason": "request_not_active"}
            event.set()
        return {"cancelled": True}

    @app.post("/ask")
    def ask(body: AskRequest, request: Request):
        if not state["ready"] or state["pipeline"] is None:
            raise HTTPException(503, "PDF retrieval pipeline is not ready.")
        runs = state["evaluation_runs"]
        is_eval_session = (runs is not None and runs.is_evaluation_session(body.session_id))
        has_eval_context = body.evaluation_run_id is not None and body.evaluation_case_id is not None
        has_partial_eval_context = (body.evaluation_run_id is None) != (body.evaluation_case_id is None)
        if runs is not None and body.mode == "ai":
            if has_partial_eval_context or not has_eval_context:
                raise HTTPException(403, "Evaluation-enabled sessions require a complete authorized case context.")
            try:
                require_phase_b_admission(state["phase_b_admission"])
            except PermissionError as exc:
                raise HTTPException(403, "Authenticated Phase B admission is missing or expired.") from exc
        if body.evaluation_run_id is not None or body.evaluation_case_id is not None or is_eval_session:
            try:
                require_phase_b_admission(state["phase_b_admission"])
            except PermissionError as exc:
                raise HTTPException(403, "Authenticated Phase B admission is missing or expired.") from exc
        if (body.mode == "ai" and runs is not None
                and body.evaluation_run_id is None and runs.is_evaluation_session(body.session_id)):
            raise HTTPException(403, "Evaluation-scoped approval requires its active run context.")
        request_id = body.request_id or uuid.uuid4().hex
        if len(request_id) > 128 or any(c not in "0123456789abcdef-" for c in request_id.casefold()):
            raise HTTPException(422, "Invalid request ID.")
        capture_session = None
        evaluation_started = False
        evaluation_success = False
        capture_completion_sha256 = None
        budget_audit_written = False
        if body.evaluation_run_id is not None or body.evaluation_case_id is not None:
            runs = state["evaluation_runs"]
            if (runs is None or body.mode != "ai" or not body.evaluation_run_id
                    or not body.evaluation_case_id):
                raise HTTPException(403, "A desktop-authorized evaluation run is required.")
            try:
                runs.begin_request(run_id=body.evaluation_run_id, case_id=body.evaluation_case_id,
                    request_id=request_id, session_id=body.session_id,
                    approval_token=body.approval_token, document_id=body.document_id,
                    model_name=settings.model_name, question=body.question)
                evaluation_started = True
            except Exception as exc:
                raise HTTPException(403, "Evaluation run authorization or durable budget check failed.") from exc
        cancel_event = threading.Event()
        with state["cancel_lock"]:
            if request_id in state["cancellations"]:
                raise HTTPException(409, "Request ID is already active.")
            state["cancellations"][request_id] = cancel_event
        started_at = time.perf_counter()

        def evaluation_checkpoint() -> bool:
            """Linearize authorization without holding its locks over storage I/O."""
            if not evaluation_started:
                return True
            try:
                with state["cancel_lock"]:
                    if cancel_event.is_set():
                        return False

                    def check_admission():
                        with state["phase_b_admission"].authorized_operation():
                            return True

                    allowed, admitted = approvals.run_if_allowed(
                        body.session_id, body.approval_token,
                        model_name=settings.model_name, operation=check_admission)
                    return bool(allowed and admitted)
            except PermissionError:
                if not state["phase_b_admission"].is_valid():
                    return False
                raise

        def observe_capture(stage, value):
            """Authorize an observation briefly, then durably write it unlocked.

            Authorization of the observation linearizes at the checkpoint. A
            later revoke prevents subsequent observations/finalization, but it
            does not roll back an already-authorized event whose fsync is still
            in progress. This keeps storage latency out of revocation locks.
            """
            if capture_session is None or not evaluation_started:
                return False
            if not evaluation_checkpoint():
                return False
            capture_session.observe(stage, value)
            return True

        def observe_generation_budget():
            """Snapshot outside locks; gate the observation, then fsync unlocked."""
            if capture_session is None or not evaluation_started:
                return False
            snapshot = state["evaluation_runs"].case_dispatch_snapshot(
                run_id=body.evaluation_run_id, case_id=body.evaluation_case_id,
                request_id=request_id)
            if not evaluation_checkpoint():
                return False
            capture_session.observe("generation_budget", snapshot)
            return True

        try:
            if body.evaluation_case_id is not None:
                capture = state["evaluation_capture"]
                if capture is None:
                    raise HTTPException(403, "Evaluation capture is disabled.")
                try:
                    if not evaluation_checkpoint():
                        raise HTTPException(403, "Desktop consent was revoked before capture start.")
                    # File creation, encryption, flush and fsync happen after
                    # the short authorization decision, never under its locks.
                    capture_session = capture.begin(request_id=request_id,
                        case_id=body.evaluation_case_id, question=body.question,
                        document_id=body.document_id,
                        token=request.headers.get("x-krith-evaluation-token"))
                    if not observe_capture("consent_status", {"status": "GRANT_VALIDATED",
                        "validation_stage": "evaluation_request_admission",
                        "run_id": body.evaluation_run_id, "model_name": settings.model_name}):
                        capture_session.fail(PermissionError("Authorization changed during capture start."),
                            latency_ms=(time.perf_counter() - started_at) * 1000)
                        raise HTTPException(403, "Desktop consent was revoked before pipeline execution.")
                    # Capture persistence above is outside authorization locks.
                    # Recheck before entering retrieval so revocation during a
                    # slow initial fsync prevents the expensive pipeline work.
                    if not evaluation_checkpoint():
                        capture_session.fail(PermissionError("Authorization changed before pipeline execution."),
                            latency_ms=(time.perf_counter() - started_at) * 1000)
                        raise HTTPException(403, "Desktop consent was revoked before pipeline execution.")
                    if capture_session is not None and not evaluation_started:
                        raise HTTPException(403, "Evaluation capture requires an admitted evaluation case.")
                except CaptureError as exc:
                    raise HTTPException(403, "Evaluation capture authorization failed.") from exc
                except PermissionError as exc:
                    raise HTTPException(403, "Authenticated Phase B admission expired or was revoked.") from exc
            result = state["pipeline"].run(question=body.question, document_id=body.document_id,
                mode=body.mode, session_id=body.session_id, approval_token=body.approval_token,
                cancelled=cancel_event,
                capture_observer=observe_capture if capture_session is not None else None,
                evaluation_run_id=body.evaluation_run_id,
                evaluation_case_id=body.evaluation_case_id,
                evaluation_request_id=request_id,
                evaluation_runs=state["evaluation_runs"] if evaluation_started else None)
            if capture_session is not None and evaluation_started:
                budget_audit_written = observe_generation_budget()
            if evaluation_started:
                def finalize_evaluation_result():
                    # This is the finalization linearization point. Capture
                    # serialization/fsync is deliberately performed after the
                    # authorization locks are released. If this check wins,
                    # the result is committed for durable capture; a later
                    # revoke cannot retroactively cancel that accepted result.
                    with state["phase_b_admission"].authorized_operation():
                        return _serialize(body.question, result, request_id)

                try:
                    with state["cancel_lock"]:
                        if cancel_event.is_set():
                            result_authorized, serialized = False, None
                        else:
                            result_authorized, serialized = approvals.run_if_allowed(
                                body.session_id, body.approval_token,
                                model_name=settings.model_name,
                                operation=finalize_evaluation_result)
                except PermissionError:
                    if state["phase_b_admission"].is_valid():
                        raise
                    result_authorized, serialized = False, None
                if result_authorized:
                    # Durable capture still completes before response return;
                    # slow flush/fsync no longer delays cancel/revoke callers.
                    if capture_session is not None:
                        capture_completion_sha256 = capture_session.finish(result,
                            latency_ms=(time.perf_counter() - started_at) * 1000)
                        if (not isinstance(capture_completion_sha256, str)
                                or len(capture_completion_sha256) != 64
                                or any(c not in "0123456789abcdef" for c in capture_completion_sha256)):
                            raise CaptureError("Successful capture did not produce a durable SHA-256 receipt.")
                    else:
                        raise CaptureError("Evaluation response cannot complete without durable capture.")
                    evaluation_success = True
                    return serialized

                # A generated result or deterministic preview that lost the
                # acceptance race must never be returned or captured as success.
                evaluation_success = False
                result = _redact_unaccepted_ai_response(result)
                if capture_session is not None:
                    # This terminal event stores only the safe exception type
                    # and latency (CaptureSession.fail contract), never answer,
                    # citations, claims, or passages. It closes the session.
                    capture_session.fail(PermissionError("Evaluation authorization changed before acceptance."),
                        latency_ms=(time.perf_counter() - started_at) * 1000)
                return _serialize(body.question, result, request_id)

            post_dispatch_ai_result = (body.mode == "ai"
                and _generation_call_count(result) > 0)
            if post_dispatch_ai_result:
                def commit_post_dispatch_result():
                    # Evaluation requests have already returned through their
                    # dedicated branch above. Keep this ordinary-AI boundary
                    # in-memory; capture persistence follows after unlock.
                    return _serialize(body.question, result, request_id)

                # Finalize every post-dispatch AI result (accepted or rejected)
                # under both revocation/cancellation synchronization boundaries.
                # Failed results may contain a deterministic preview/citations,
                # so they also must not be captured if authorization went stale.
                try:
                    with state["cancel_lock"]:
                        if cancel_event.is_set():
                            still_authorized, serialized = False, None
                        else:
                            still_authorized, serialized = approvals.run_if_allowed(
                                body.session_id, body.approval_token,
                                model_name=settings.model_name,
                                operation=commit_post_dispatch_result)
                except PermissionError:
                    if state["phase_b_admission"].is_valid():
                        raise
                    still_authorized, serialized = False, None
                if not still_authorized:
                    result = _redact_unaccepted_ai_response(result)
                    if capture_session is not None:
                        # This non-evaluation path is after the evaluation
                        # branch's return; capture is still performed outside
                        # approval/cancellation locks.
                        capture_session.finish(result,
                            latency_ms=(time.perf_counter() - started_at) * 1000)
                    serialized = _serialize(body.question, result, request_id)
                elif capture_session is not None:
                    capture_session.finish(result,
                        latency_ms=(time.perf_counter() - started_at) * 1000)
            else:
                if capture_session is not None:
                    capture_session.finish(result,
                        latency_ms=(time.perf_counter() - started_at) * 1000)
                serialized = _serialize(body.question, result, request_id)
            if not evaluation_started:
                evaluation_success = True
            return serialized
        except Exception as exc:
            if capture_session is not None:
                if evaluation_started and not budget_audit_written:
                    try:
                        budget_audit_written = observe_generation_budget()
                    except Exception:
                        # Missing diagnostics remain fail-closed; only the safe
                        # terminal request_error may be written below.
                        pass
                try:
                    capture_session.fail(exc, latency_ms=(time.perf_counter() - started_at) * 1000)
                except Exception as capture_error:
                    try:
                        capture_session.close()
                    except Exception as close_error:
                        capture_error.add_note(
                            f"Capture close also failed ({type(close_error).__name__}).")
                    exc.add_note(f"Failure capture did not complete ({type(capture_error).__name__}).")
            raise
        finally:
            # Preserve the primary request exception when possible, while always
            # attempting ledger finalization and cancellation-map removal.
            active_error = sys.exc_info()[1]
            capture_close_error = None
            ledger_finish_error = None
            try:
                if capture_session is not None:
                    capture_session.close()
            except Exception as exc:
                capture_close_error = exc
            finally:
                try:
                    if evaluation_started:
                        state["evaluation_runs"].finish_request(run_id=body.evaluation_run_id,
                            case_id=body.evaluation_case_id, success=evaluation_success,
                            capture_sha256=capture_completion_sha256 if evaluation_success else None)
                except Exception as exc:
                    ledger_finish_error = exc
                finally:
                    with state["cancel_lock"]:
                        state["cancellations"].pop(request_id, None)
            if ledger_finish_error is not None:
                # The dispatch reservation is durable and is never refunded here.
                error = HTTPException(503, "Evaluation ledger could not record the case outcome.")
                if active_error is not None:
                    active_error.add_note("Evaluation-ledger finalization also failed.")
                if capture_close_error is not None:
                    ledger_finish_error.add_note(
                        f"Capture close also failed ({type(capture_close_error).__name__}).")
                raise error from ledger_finish_error
            if capture_close_error is not None:
                if active_error is not None:
                    active_error.add_note(
                        f"Capture close also failed ({type(capture_close_error).__name__}).")
                else:
                    raise HTTPException(503, "Evaluation capture could not close safely.") from capture_close_error

    return app


def _generation_call_count(response: PipelineResponse) -> int:
    """Return the auditable number of generation dispatches, failing closed."""
    audit = response.audit if isinstance(response.audit, dict) else {}
    value = audit.get("model_calls", 0)
    return value if type(value) is int and value > 0 else 0


def _redact_unaccepted_ai_response(response: PipelineResponse) -> PipelineResponse:
    """Remove generated or preview content when evaluation authorization is lost."""
    audit = response.audit if isinstance(response.audit, dict) else {}
    safe_keys = {"evidence_reason", "semantic_entailment_verified", "model_calls",
        "claim_verification", "model_name", "model_digest_pinned", "claim_verdict",
        "fallback_mode", "ollama_metadata_calls"}
    safe_audit = {key: value for key, value in audit.items()
        if key in safe_keys and (type(value) in {str, int, bool} or value is None)}
    original_reason = audit.get("reason")
    if isinstance(original_reason, str) and original_reason:
        original_reason = original_reason[:160]
    pipeline_failure_reason = audit.get("pipeline_failure_reason")
    if not isinstance(pipeline_failure_reason, str) or not pipeline_failure_reason:
        pipeline_failure_reason = original_reason
    if isinstance(pipeline_failure_reason, str) and pipeline_failure_reason:
        pipeline_failure_reason = pipeline_failure_reason[:160]
        safe_audit["pipeline_failure_reason"] = pipeline_failure_reason
    safe_audit.update({
        # Preserve a safe pipeline failure classification when present; the
        # separate disposition records why the API redacted the response.
        "reason": original_reason or "consent_or_cancellation_changed_before_api_acceptance",
        "response_disposition": "REDACTED_AFTER_EVALUATION_AUTHORIZATION_CHANGE",
        "model_calls": _generation_call_count(response),
    })
    calls = _generation_call_count(response)
    status = (GENERATION_VALIDATION_FAILED
        if calls > 0 and response.status == SUPPORTED_GENERATED else response.status)
    return replace(response, status=status, answer="", accepted=False,
        citations=(), claims=(), audit=safe_audit)


def _redact_post_dispatch_response(response: PipelineResponse) -> PipelineResponse:
    """Compatibility alias retained for existing focused audit tests/callers."""
    return _redact_unaccepted_ai_response(response)


def _serialize(question: str, result: PipelineResponse, request_id: str) -> dict:
    return {"question": question, "document_id": result.document_id,
            "pdf_evidence_sufficient": result.status not in {"INSUFFICIENT_EVIDENCE", "VALIDATION_UNAVAILABLE", "SYSTEM_ERROR"},
            "answer": result.answer, "accepted": result.accepted,
            "status": result.status, "evidence_status": result.status,
            "generation_mode": result.generation_mode,
            "audit": result.audit, "claims": list(result.claims),
            "pdf_sources": list(result.citations), "web_research": None,
            "selected_document_id": result.document_id, "request_id": request_id}

