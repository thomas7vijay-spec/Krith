from __future__ import annotations

import json
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import uuid
from dataclasses import dataclass, field

from mission_14_30.app.ui import KrithDesktop
from mission_14_32.app.approval import InferenceApprovalController
from mission_14_32.core.config import InferenceSettings
from mission_14_10A1.desktop_controller import DesktopEvaluationController
from mission_14_32.core.contracts import (DETERMINISTIC_DEMO, GENERATION_VALIDATION_FAILED,
    INFERENCE_APPROVAL_REQUIRED, INSUFFICIENT_EVIDENCE, MODEL_UNAVAILABLE,
    SUPPORTED_GENERATED, SYSTEM_ERROR, VALIDATION_UNAVAILABLE)


@dataclass(frozen=True)
class _AskResponseBinding:
    """In-memory identity for one answer; token is deliberately hidden from repr."""
    request_id: str
    approval_epoch: int
    session_id: str
    approval_token: str | None = field(repr=False)


class GroundedAIDesktop(KrithDesktop):
    """M14.30 UI shell with an explicit per-session local-inference consent step."""
    def __init__(self, root: tk.Tk, *, settings: InferenceSettings | None = None,
                 approval_authority=None, evaluation_run_registry=None, **kwargs):
        self.settings = settings or InferenceSettings.from_environment()
        self.approval = InferenceApprovalController(approval_authority=approval_authority,
                                                    model_name=self.settings.model_name,
                                                    expected_digest=self.settings.expected_digest)
        self._active_request_id = None
        self._active_response_binding = None
        self._approval_epoch = 0
        self._evaluation_run_registry = evaluation_run_registry
        self._evaluation_controller = None
        self._evaluation_authorization = None
        self._evaluation_cancel = None
        self._read_only_store = True
        super().__init__(root, **kwargs)
        self.add_button.configure(state="disabled")
        self.remove_button.configure(state="disabled")
        root.title("Krith — Grounded Local PDF Assistant")
        controls = ttk.Frame(root, padding=(14, 0, 14, 4)); controls.pack(fill="x")
        self.ai_mode = tk.StringVar(value="AI available; approval required" if self.settings.enabled
                                    else "AI disabled; deterministic excerpts only")
        ttk.Label(controls, textvariable=self.ai_mode).pack(side="left")
        self.revoke_button = ttk.Button(controls, text="Revoke AI session approval", command=self.revoke_approval)
        self.revoke_button.pack(side="right", padx=4)
        self.cancel_button = ttk.Button(controls, text="Cancel current request", command=self.cancel_current)
        self.cancel_button.pack(side="right")
        self.cancel_button.configure(state="disabled")
        if evaluation_run_registry is not None:
            from pathlib import Path
            self._evaluation_controller = DesktopEvaluationController(
                run_registry=evaluation_run_registry, settings=self.settings,
                repository_root=Path(__file__).resolve().parents[2])
            self.evaluation_button = ttk.Button(controls,
                text="Run frozen 8-case local evaluation", command=self.start_evaluation)
            self.evaluation_button.pack(side="right", padx=4)
            if not self.settings.enabled:
                self.evaluation_button.configure(state="disabled")

    def _finish(self, status, text):
        super()._finish(status, text)
        if self._read_only_store and not self._closing:
            self.add_button.configure(state="disabled")
            self.remove_button.configure(state="disabled")
        if (getattr(self, "_evaluation_controller", None) is not None
                and not self._closing and getattr(self, "_evaluation_authorization", None) is None):
            self.evaluation_button.configure(state="normal" if self.settings.enabled else "disabled")

    def _invalidate_pending_responses(self):
        # getattr keeps the lifecycle methods safe for partial/test-created UI
        # objects as well as fully initialized desktop instances.
        self._approval_epoch = getattr(self, "_approval_epoch", 0) + 1

    def start_evaluation(self):
        if (self._evaluation_controller is None or not self.settings.enabled
                or self._busy or self._closing):
            return
        document = self._selected()
        if not document:
            self.status.set("Select the frozen evaluation PDF first.")
            return
        details_text = (
            f"Model: {self.settings.model_name}\nVerified digest required: {self.settings.expected_digest}\n"
            f"Cases: 8 frozen M14.33 cases\nSelected PDF: {document.get('file_name')}\n"
            "Policy: PDF_ONLY; application transport is loopback-only\n"
            "Evidence capture: enabled for this run and DPAPI encrypted\n\n"
            "Approval starts the bounded evaluation. Cancel/revoke stops later cases. Continue?")
        try:
            authorization = self._evaluation_controller.prepare(
                parent=self.root, document_id=document["document_id"],
                confirm_evaluation=lambda _details: messagebox.askyesno(
                    "M14.33 eight-case evaluation", details_text, parent=self.root),
                confirm_model_inference=messagebox.askyesno,
                prompt_capture_token=lambda: simpledialog.askstring(
                    "Evaluation capture authorization",
                    "Enter the configured capture token (input hidden):",
                    show="*", parent=self.root))
        except Exception as exc:
            self.status.set(f"Evaluation preparation failed safely: {type(exc).__name__}")
            return
        if authorization is None:
            self.status.set("Evaluation declined; no cases were dispatched.")
            return
        self._evaluation_authorization = authorization
        self._evaluation_cancel = threading.Event()
        self.evaluation_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self._start_worker(self._run_evaluation, authorization, self._evaluation_cancel)
        if not self._busy:
            # The base launcher reports thread-creation failures through its
            # status label rather than raising; close the already authorized run.
            try:
                self._evaluation_controller.finish(authorization, success=False)
            except Exception as exc:
                self.status.set(f"Evaluation worker failed to start: {type(exc).__name__}; run was closed safely.")
            self._evaluation_authorization = None
            self._evaluation_cancel = None
            self.evaluation_button.configure(state="normal" if self.settings.enabled else "disabled")
            self.cancel_button.configure(state="disabled")

    def _run_evaluation(self, authorization, cancelled):
        successful = False
        status = "Evaluation stopped safely."
        try:
            results = self._evaluation_controller.run(authorization, cancelled=cancelled)
            summary = self._evaluation_run_registry.budget.summary(authorization.run_id)
            successful = len(results) == 8 and not cancelled.is_set()
            status = (f"Evaluation completed: {len(results)}/8 cases; "
                      f"generation dispatch reservations: {summary['dispatch_attempts']}.")
            if not successful:
                status = f"Evaluation incomplete: {len(results)}/8 cases; no further cases started."
        except Exception as exc:
            status = f"Evaluation failed safely: {type(exc).__name__}; no retry was attempted."
        finally:
            try:
                self._evaluation_controller.finish(authorization, success=successful)
            except Exception as exc:
                status = f"Evaluation cleanup failed safely: {type(exc).__name__}; approval was revoked in memory."
            finally:
                self._queue.put((self._evaluation_finished, (status,)))

    def _evaluation_finished(self, status):
        self._evaluation_authorization = None
        self._evaluation_cancel = None
        self.cancel_button.configure(state="disabled")
        self._finish(status, "")

    def _refresh_documents(self):
        try:
            health = self._call("/health", timeout=5)
            if (health.get("ready") is not True or health.get("network_policy") != "PDF_ONLY"
                    or health.get("inference_requires_session_approval") is not True
                    or health.get("model_name") != self.settings.model_name):
                raise RuntimeError("Local service profile is not the reviewed Mission 14.32 profile.")
            docs = self._call("/documents", timeout=10)
            from mission_14_30.app.ui import validate_documents
            docs = validate_documents(docs)
            self._queue.put((self._render_documents, (docs, "Local backend ready | PDF_ONLY",
                "AI inference disabled by default; evidence demo remains available")))
        except Exception as exc:
            self._queue.put((self._finish, (f"Backend unavailable: {type(exc).__name__}", "")))

    def ask(self):
        question = self.question.get("1.0", "end").strip(); doc = self._selected()
        if self._busy or self._closing:
            return
        if not question:
            self.status.set("Enter a question about the selected PDF."); return
        if not doc:
            self.status.set("Add or select an indexed PDF first."); return
        mode, token = "demo", None
        if self.settings.enabled:
            if self.approval.approval_token is None:
                try:
                    approved = self.approval.request_approval(self.root)
                except Exception as exc:
                    self.status.set(f"Local inference approval failed: {type(exc).__name__}")
                    return
                if approved:
                    # Every newly issued approval belongs to a new epoch. Any
                    # callback queued under a prior grant stays stale forever.
                    self._invalidate_pending_responses()
                    self.ai_mode.set(f"Session approved: {self.settings.model_name} (local only)")
            if self.approval.approval_token:
                mode, token = "ai", self.approval.approval_token
        request_id = uuid.uuid4().hex
        self._active_request_id = request_id
        binding = _AskResponseBinding(request_id=request_id,
            approval_epoch=self._approval_epoch, session_id=self.approval.session_id,
            approval_token=token)
        self._active_response_binding = binding
        self.cancel_button.configure(state="normal")
        self._start_worker(self._ask_request, question, doc["document_id"], mode, token,
                           request_id, binding)

    def _ask_request(self, question, doc_id, mode="demo", approval_token=None, request_id=None,
                     binding=None):
        try:
            payload = self._call("/ask", method="POST", data=json.dumps({
                "question": question, "document_id": doc_id, "mode": mode,
                "session_id": self.approval.session_id,
                "approval_token": approval_token, "request_id": request_id,
            }).encode("utf-8"))
            self._queue.put((self._render_bound_grounded_answer, (payload, binding)))
        except Exception as exc:
            self._queue.put((self._render_bound_request_error,
                             (binding, f"Question failed safely: {type(exc).__name__}")))
        finally:
            self._queue.put((self._request_finished, (request_id,)))

    def _binding_is_current(self, binding, payload=None):
        if binding is None or self._closing:
            return False
        if (self._active_request_id != binding.request_id
                or self._active_response_binding != binding
                or getattr(self, "_approval_epoch", None) != binding.approval_epoch
                or self.approval.session_id != binding.session_id
                or self.approval.approval_token != binding.approval_token):
            return False
        return payload is None or payload.get("request_id") == binding.request_id

    def _discard_bound_response(self, binding):
        # Do not let an old request alter the UI if a newer request owns it.
        if (not self._closing and binding is not None
                and self._active_request_id == binding.request_id):
            self._finish("Request canceled or approval changed; response discarded.", "")

    def _render_bound_grounded_answer(self, payload, binding):
        if not self._binding_is_current(binding, payload):
            self._discard_bound_response(binding)
            return
        self._render_grounded_answer(payload)

    def _render_bound_request_error(self, binding, message):
        if not self._binding_is_current(binding):
            self._discard_bound_response(binding)
            return
        self._finish(message, "")

    def _render_grounded_answer(self, payload):
        status = payload.get("status")
        answer = payload.get("answer", "")
        citations = payload.get("pdf_sources", [])
        labels = {
            DETERMINISTIC_DEMO: "Deterministic evidence excerpt — not AI generated",
            SUPPORTED_GENERATED: "Local AI answer — structured, exact-quote checks passed; review citations",
            INFERENCE_APPROVAL_REQUIRED: "Inference approval required — deterministic preview shown",
            INSUFFICIENT_EVIDENCE: "Insufficient PDF evidence",
            VALIDATION_UNAVAILABLE: "Evidence validation unavailable",
            GENERATION_VALIDATION_FAILED: "Generated answer failed validation — deterministic preview shown",
            MODEL_UNAVAILABLE: "Local model unavailable — deterministic preview shown",
            SYSTEM_ERROR: "Local system error",
        }
        visible_citations = "\n\nCitations:\n" + "\n".join(
            f"• {x.get('source')}, page {x.get('page')}" for x in citations) if citations else ""
        rendered_answer = answer + visible_citations
        if status == GENERATION_VALIDATION_FAILED:
            audit = payload.get("audit")
            audit = audit if isinstance(audit, dict) else {}
            reason_labels = {
                "claim_support_not_established":
                    "A generated claim could not be verified against its cited passage.",
                "answer_omits_a_required_evidence_component":
                    "The generated answer omitted evidence required to answer the question.",
                "model_reported_uncertainty":
                    "The model reported that it could not answer with confidence.",
                "consent_or_cancellation_changed_during_generation":
                    "Generation stopped because approval changed or the request was canceled.",
                "cancelled": "Generation was canceled before a verified answer was produced.",
                "answer_contains_unmapped_or_unlisted_claims":
                    "The answer included a sentence without a matching validated claim.",
                "answer_embeds_unverified_source_or_page_metadata":
                    "The answer included source or page details that could not be verified.",
                "claim_repeats_untrusted_document_instruction":
                    "A claim repeated instruction-like text found in the document.",
                "unknown_or_cross_document_evidence_id":
                    "A cited evidence ID was unknown or outside the selected document.",
                "quotation_not_exact_substring_of_source":
                    "The quoted text could not be matched exactly in the cited passage.",
                "quoted_text_contains_untrusted_instruction":
                    "The cited quotation contains instruction-like text from the document.",
                "claim_has_no_evidence":
                    "A generated claim did not include supporting evidence.",
                "claim_contains_unsupported_numeric_value_or_unit":
                    "A claim contains a number or unit not found in its cited text.",
                "claim_not_complete_exact_validator_approved_quote":
                    "A claim was not a complete approved quotation from its cited passage.",
                "evidence_quote_not_complete_validator_approved_quote":
                    "The cited quotation was not complete among the passages approved for that evidence ID.",
                "claim_text_not_exact_validator_approved_quote":
                    "The claim text did not exactly match a complete approved quotation for its evidence ID.",
                "structured_output_invalid":
                    "The model response did not match the required structured-answer format.",
            }
            reason = next((reason_labels[audit[key]] for key in
                           ("pipeline_failure_reason", "reason")
                           if isinstance(audit.get(key), str)
                           and audit[key] in reason_labels), None)
            rendered_answer += "\n\n" + (f"Reason: {reason}" if reason else "Reason unavailable.")
        self._finish(labels.get(status, "Krith rejected this response; answer hidden."), rendered_answer)

    def _request_finished(self, request_id):
        if self._active_request_id == request_id:
            self._active_request_id = None
            self._active_response_binding = None
            self.cancel_button.configure(state="disabled")

    def cancel_current(self):
        evaluation_cancel = getattr(self, "_evaluation_cancel", None)
        if evaluation_cancel is not None:
            evaluation_cancel.set()
            authorization = getattr(self, "_evaluation_authorization", None)
            if authorization is not None:
                try:
                    self._evaluation_run_registry.revoke(authorization.run_id)
                except Exception as exc:
                    self.status.set(f"Cancellation ledger error: {type(exc).__name__}; grant revoked in memory.")
                finally:
                    authorization.approval_controller.decline()
            else:
                self.status.set("Evaluation cancellation requested; no subsequent case will start.")
            return
        request_id = self._active_request_id
        if not request_id:
            return
        # Cancellation invalidates already-queued UI responses synchronously,
        # even if the backend request is still in flight.
        self._invalidate_pending_responses()
        try:
            self._call("/cancel/" + request_id, method="POST", data=b"{}", timeout=3)
            self.status.set("Cancellation requested; any active local request will stop at its next safe checkpoint.")
        except Exception as exc:
            self.status.set(f"Cancellation request failed: {type(exc).__name__}")

    def revoke_approval(self):
        self._invalidate_pending_responses()
        self.approval.decline()
        if (getattr(self, "_evaluation_authorization", None) is not None
                or getattr(self, "_active_request_id", None) is not None):
            self.cancel_current()
        self.ai_mode.set("Session approval revoked")

    def close(self):
        # Revoke the in-memory session grant before the desktop/API lifecycle ends.
        self._invalidate_pending_responses()
        self.approval.decline()
        evaluation_cancel = getattr(self, "_evaluation_cancel", None)
        authorization = getattr(self, "_evaluation_authorization", None)
        try:
            if evaluation_cancel is not None:
                evaluation_cancel.set()
                if authorization is not None:
                    try:
                        self._evaluation_run_registry.revoke(authorization.run_id)
                    finally:
                        authorization.approval_controller.decline()
            elif getattr(self, "_active_request_id", None) is not None:
                # Notify the API's per-request cancellation event after the
                # desktop grant has been revoked. Any already-running local
                # generation may finish at its bounded transport timeout, but
                # the backend must discard its response before returning it.
                self.cancel_current()
        finally:
            super().close()

