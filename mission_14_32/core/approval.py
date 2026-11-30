from __future__ import annotations

from dataclasses import dataclass
import secrets
import threading
import time


@dataclass(frozen=True)
class Approval:
    session_id: str
    token: str
    model_name: str
    expires_at: float


class SessionApprovalRegistry:
    """In-memory, expiring session grants; only an affirmative UI decision mints one."""
    def __init__(self, *, ttl_seconds: int = 1800):
        if type(ttl_seconds) is not int or ttl_seconds < 1:
            raise ValueError("Approval TTL must be a positive integer.")
        self.ttl_seconds = ttl_seconds
        self._entries: dict[str, Approval] = {}
        self._lock = threading.RLock()

    def issue_after_confirmation(self, session_id: str, *, model_name: str) -> str:
        """Mint an in-memory grant for a trusted in-process desktop caller.

        Human confirmation is performed by InferenceApprovalController before
        this method is called. This method is deliberately not exposed over HTTP
        and accepts no caller-provided confirmation flag.
        """
        if not isinstance(session_id, str) or not session_id.strip() or not model_name:
            raise ValueError("Session and model identity are required.")
        grant = Approval(session_id, secrets.token_urlsafe(32), model_name,
                         time.monotonic() + self.ttl_seconds)
        with self._lock:
            self._entries[session_id] = grant
        return grant.token

    def allows(self, session_id: str, token: str | None, *, model_name: str) -> bool:
        if not isinstance(token, str) or not token:
            return False
        with self._lock:
            return self._allows_locked(session_id, token, model_name=model_name)

    def run_if_allowed(self, session_id: str, token: str | None, *, model_name: str,
                       operation):
        """Linearize a short acceptance/persistence operation against revoke().

        The operation runs while the registry lock is held. Callers should use
        this only for bounded final acceptance work, never model/network calls.
        Revocation either wins first and rejects the operation, or waits until
        the accepted operation has completed.
        """
        if not callable(operation) or not isinstance(token, str) or not token:
            return False, None
        with self._lock:
            if not self._allows_locked(session_id, token, model_name=model_name):
                return False, None
            return True, operation()

    def _allows_locked(self, session_id: str, token: str, *, model_name: str) -> bool:
        grant = self._entries.get(session_id)
        if grant is None:
            return False
        if time.monotonic() >= grant.expires_at:
            self._entries.pop(session_id, None)
            return False
        return (grant.model_name == model_name
                and secrets.compare_digest(grant.token, token))

    def revoke(self, session_id: str) -> None:
        with self._lock:
            self._entries.pop(session_id, None)

