"""Desktop-owned consent handoff for the frozen eight-case evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import uuid

from mission_14_32.app.approval import InferenceApprovalController
from mission_14_34C.evaluation_client import (
    DATASET_SHA256, DOCUMENT_ID, EvaluationClient, LocalhostAskTransport,
    EvaluationClientError,
)


@dataclass
class AuthorizedEvaluation:
    run_id: str
    document_id: str
    session_id: str
    approval_token: str
    capture_token: str
    approval_controller: InferenceApprovalController

    def clear_secrets(self):
        self.approval_token = ""
        self.capture_token = ""
        self.approval_controller.decline()


class DesktopEvaluationController:
    """Only the desktop calls prepare(); no HTTP route can mint this run grant."""

    def __init__(self, *, run_registry, settings, repository_root, client_factory=None):
        self.run_registry = run_registry
        self.settings = settings
        self.repository_root = repository_root
        self.client_factory = client_factory or self._client

    @staticmethod
    def _client(root):
        transport = LocalhostAskTransport("http://127.0.0.1:8001", enabled=True,
                                          timeout_seconds=180)
        return EvaluationClient(root, transport=transport)

    def prepare(self, *, parent=None, document_id: str, confirm_evaluation,
                confirm_model_inference, prompt_capture_token) -> AuthorizedEvaluation | None:
        if not self.settings.enabled:
            raise EvaluationClientError("AI inference is disabled in this desktop session.")
        if document_id != DOCUMENT_ID:
            raise EvaluationClientError("The frozen evaluation is scoped to its pinned PDF document.")
        details = {
            "model_name": self.settings.model_name,
            "model_digest": self.settings.expected_digest,
            "case_count": 8,
            "document_id": document_id,
            "network_policy": "PDF_ONLY; localhost Ollama only at application level",
            "capture": "enabled only for this run; DPAPI encrypted",
        }
        if confirm_evaluation(details) is not True:
            return None
        approval = InferenceApprovalController(
            approval_authority=self.run_registry.approvals,
            ask_yes_no=confirm_model_inference,
            model_name=self.settings.model_name,
            expected_digest=self.settings.expected_digest)
        if not approval.request_approval(parent):
            return None
        run_id = uuid.uuid4().hex
        try:
            capture_token = prompt_capture_token()
            if not isinstance(capture_token, str) or len(capture_token) < 32:
                raise EvaluationClientError("Evaluation capture authorization was not supplied.")
            self.run_registry.create_authorized_run(run_id=run_id,
                session_id=approval.session_id, approval_token=approval.approval_token)
            return AuthorizedEvaluation(run_id, document_id, approval.session_id,
                approval.approval_token, capture_token, approval)
        except Exception:
            approval.decline()
            raise

    def run(self, authorization: AuthorizedEvaluation, *, cancelled,
            on_case_completed=None):
        client = self.client_factory(self.repository_root)
        return client.run_all(capture_token=authorization.capture_token, mode="ai",
            session_id=authorization.session_id,
            approval_token=authorization.approval_token,
            inference_authorized=True, evaluation_run_id=authorization.run_id,
            cancelled=cancelled, on_case_completed=on_case_completed)

    def finish(self, authorization: AuthorizedEvaluation, *, success: bool):
        try:
            if success:
                self.run_registry.complete(authorization.run_id)
            else:
                self.run_registry.revoke(authorization.run_id)
        finally:
            authorization.clear_secrets()
