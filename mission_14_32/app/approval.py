from __future__ import annotations

import uuid
from tkinter import messagebox
from typing import Protocol


class InProcessApprovalAuthority(Protocol):
    def issue_after_confirmation(self, session_id: str, *, model_name: str) -> str: ...
    def revoke(self, session_id: str) -> None: ...


class InferenceApprovalController:
    """UI consent boundary. No token is requested until the user accepts the model-specific prompt."""
    def __init__(self, *, approval_authority: InProcessApprovalAuthority | None = None,
                 ask_yes_no=None, model_name: str = "llama3.1:latest", expected_digest: str = ""):
        self.approval_authority = approval_authority
        self.ask_yes_no = ask_yes_no or messagebox.askyesno
        self.model_name = model_name
        self.expected_digest = expected_digest
        self.session_id = uuid.uuid4().hex
        self.approval_token: str | None = None

    def request_approval(self, parent) -> bool:
        confirmed = bool(self.ask_yes_no("Local AI inference approval",
            f"Krith will send a question and selected PDF evidence to the local Ollama model "
            f"{self.model_name} (expected digest {self.expected_digest}) at 127.0.0.1:11434. "
            "This runs a local model inference call. "
            "No external service is intended. Continue?", parent=parent))
        if not confirmed:
            self.decline()
            return False
        authority = self.approval_authority
        if authority is None:
            self.approval_token = None
            raise RuntimeError("Trusted in-process inference approval is unavailable.")
        token = authority.issue_after_confirmation(self.session_id, model_name=self.model_name)
        if not isinstance(token, str) or not token:
            self.approval_token = None
            raise RuntimeError("In-process approval authority did not issue a valid session grant.")
        self.approval_token = token
        return True

    def decline(self):
        self.approval_token = None
        authority = self.approval_authority
        if authority is not None:
            authority.revoke(self.session_id)

