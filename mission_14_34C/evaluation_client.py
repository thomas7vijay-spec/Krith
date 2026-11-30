"""Isolated client for the frozen M14.33 evaluation cases.

No request is dispatched unless an explicit transport is supplied. The
optional HTTP transport is loopback-only, disabled by default, has no proxy,
redirect, retry, or fallback behavior, and is not used by this module's tests.
"""
from __future__ import annotations

from dataclasses import dataclass
import getpass
import http.client
import json
import os
from pathlib import Path
import secrets
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

from mission_14_34A.evaluation_harness import (
    EvaluationLedger, EvaluationInputError, load_frozen_cases,
)
from mission_14_34B.capture import CaptureError, read_capture_file


DATASET_SHA256 = "bbfd23e2808e8f1aa1cdcefc02899738c74a4ef9e2584f70b6dcab071ca84aaa"
DOCUMENT_ID = "11a32f59adc1a1da95e4"
CAPTURE_HEADER = "X-Krith-Evaluation-Token"
_PRIVATE_BODY_KEYS = {"retrieved_passages", "passage_text", "evidence_text", "raw_evidence"}


class EvaluationClientError(RuntimeError):
    """A fail-closed client, response-contract, or capture-integrity failure."""


def prompt_for_capture_token() -> str:
    """Read the capture secret without echoing it or placing it in shell history."""
    token = getpass.getpass("Evaluation capture token (input hidden): ")
    if len(token) < 32:
        raise EvaluationClientError("Capture token must contain at least 32 characters.")
    return token


def new_capture_token() -> str:
    """Generate an operator token; callers must deliver it out-of-band."""
    return secrets.token_urlsafe(48)


def _contains_private_passage_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any((str(key).casefold() in _PRIVATE_BODY_KEYS)
                   or _contains_private_passage_key(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_contains_private_passage_key(item) for item in value)
    return False


class LocalhostAskTransport:
    """One-shot direct HTTP POST to a specifically configured loopback /ask.

    This class rejects non-loopback URLs, does not inherit proxy settings, does
    not follow redirects, and is inert unless constructed with enabled=True.
    It must only be enabled during a separately approved live evaluation.
    """

    def __init__(self, base_url: str, *, enabled: bool = False,
                 timeout_seconds: float = 130.0):
        parsed = urlsplit(base_url)
        if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
                or parsed.port != 8001 or parsed.username or parsed.password
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
            raise EvaluationClientError("Only http://127.0.0.1:8001 is an allowed evaluation endpoint.")
        if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 180:
            raise EvaluationClientError("Timeout must be positive and no greater than 180 seconds.")
        self.enabled = enabled is True
        self.timeout_seconds = float(timeout_seconds)

    def __call__(self, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        if not self.enabled:
            raise EvaluationClientError("Live HTTP transport is disabled; explicit authorization is required.")
        connection = http.client.HTTPConnection("127.0.0.1", 8001, timeout=self.timeout_seconds)
        try:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            connection.request("POST", "/ask", body=body, headers={
                "Content-Type": "application/json", "Accept": "application/json", **headers,
            })
            response = connection.getresponse()
            response_body = response.read(2 * 1024 * 1024 + 1)
            if len(response_body) > 2 * 1024 * 1024:
                raise EvaluationClientError("Backend response exceeded the client size limit.")
            if response.status != 200:
                # Do not surface backend bodies; they could contain private data.
                raise EvaluationClientError(f"Local /ask returned HTTP {response.status}.")
            try:
                decoded = json.loads(response_body.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise EvaluationClientError("Local /ask returned invalid JSON.") from exc
            if not isinstance(decoded, dict):
                raise EvaluationClientError("Local /ask response must be a JSON object.")
            return decoded
        except (OSError, http.client.HTTPException) as exc:
            raise EvaluationClientError(f"Local /ask transport failed ({type(exc).__name__}).") from exc
        finally:
            connection.close()


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    expected: str
    category: str
    request_id: str
    response: dict[str, Any]
    ledger_record: dict[str, Any]


class EvaluationClient:
    def __init__(self, repository_root: str | Path, *, document_id: str = DOCUMENT_ID,
                 capture_root: str | Path | None = None, transport: Callable | None = None,
                 ledger: EvaluationLedger | None = None,
                 completion_ledger_path: str | Path | None = None,
                 completion_run_id: str | None = None, unprotect_event=None):
        self.root = Path(repository_root).resolve()
        self.cases = load_frozen_cases(self.root)
        if self.cases and len(self.cases) != 8:
            raise EvaluationClientError("Expected the frozen eight-case evaluation set.")
        if document_id != DOCUMENT_ID:
            raise EvaluationClientError("Evaluation document ID does not match the frozen setup.")
        self.document_id = document_id
        local = os.environ.get("LOCALAPPDATA")
        if capture_root is None:
            if not local:
                raise EvaluationClientError("LOCALAPPDATA is required for encrypted capture records.")
            capture_root = Path(local) / "Krith" / "Mission14_34B" / "captures"
        self.capture_root = Path(capture_root).expanduser().resolve()
        if completion_ledger_path is None and local:
            completion_ledger_path = Path(local) / "Krith" / "Mission14_33" / "generation_budget.sqlite3"
        self.completion_ledger_path = (Path(completion_ledger_path).expanduser().resolve()
            if completion_ledger_path is not None else None)
        self.completion_run_id = completion_run_id
        if local:
            try:
                self.capture_root.relative_to(Path(local).expanduser().resolve())
            except ValueError as exc:
                raise EvaluationClientError("Capture records must remain below LOCALAPPDATA.") from exc
        self.transport = transport
        self.ledger = ledger or EvaluationLedger(self.cases)
        self._unprotect_event = unprotect_event

    def run_case(self, case_id: str, *, capture_token: str, mode: str = "demo",
                 session_id: str = "", approval_token: str | None = None,
                 inference_authorized: bool = False,
                 evaluation_run_id: str | None = None) -> CaseResult:
        if self.transport is None:
            raise EvaluationClientError("No transport is configured; no request was dispatched.")
        case = next((item for item in self.cases if item["id"] == case_id), None)
        if case is None:
            raise EvaluationClientError("Case ID is not in the frozen evaluation dataset.")
        if not isinstance(capture_token, str) or len(capture_token) < 32:
            raise EvaluationClientError("Capture authorization token is missing or invalid.")
        if mode not in {"demo", "ai"}:
            raise EvaluationClientError("Unsupported request mode.")
        if mode == "ai" and (inference_authorized is not True or not session_id or not approval_token
                              or not evaluation_run_id):
            raise EvaluationClientError("AI mode requires separate explicit inference authorization.")
        if mode == "demo" and evaluation_run_id is not None:
            raise EvaluationClientError("A generation evaluation run cannot be attached to demo mode.")

        request_id = uuid.uuid4().hex
        payload = {"question": case["question"], "document_id": self.document_id,
                   "mode": mode, "request_id": request_id, "evaluation_case_id": case_id}
        if mode == "ai":
            payload.update(session_id=session_id, approval_token=approval_token,
                           evaluation_run_id=evaluation_run_id)
        headers = {CAPTURE_HEADER: capture_token}
        response = self.transport(payload, headers)
        if not isinstance(response, dict) or response.get("request_id") != request_id:
            raise EvaluationClientError("API response request ID does not match the submitted request.")
        if _contains_private_passage_key(response):
            raise EvaluationClientError("Ordinary /ask response exposed a passage-body field.")

        capture_path = self.capture_root / f"{request_id}.jsonl"
        if not capture_path.is_file():
            raise EvaluationClientError("Same-request encrypted capture is missing; case is not scoreable.")
        try:
            events = read_capture_file(capture_path, unprotect_event=self._unprotect_event)
        except (CaptureError, OSError, ValueError) as exc:
            raise EvaluationClientError("Same-request encrypted capture cannot be verified.") from exc
        started = [event for event in events if event.get("event") == "request_started"]
        retrieved = [event for event in events if event.get("event") == "retrieved_passages"]
        validations = [event for event in events if event.get("event") == "evidence_validation"]
        retrieval_diagnostics = [event for event in events if event.get("event") == "retrieval_diagnostics"]
        consent_status = [event for event in events if event.get("event") == "consent_status"]
        generation_budget = [event for event in events if event.get("event") == "generation_budget"]
        terminal = [event for event in events if event.get("event") == "pipeline_response"]
        if len(started) != 1 or len(retrieved) != 1 or len(validations) != 1 or len(terminal) != 1:
            raise EvaluationClientError("Capture is missing a unique request, retrieval, evidence, or terminal event.")
        if (started[0].get("question") != case["question"]
                or started[0].get("selected_document_id") != self.document_id):
            raise EvaluationClientError("Capture question/document does not match the frozen request.")
        if mode == "ai":
            stages = [event.get("stage") for event in retrieval_diagnostics]
            if (len(retrieval_diagnostics) != 4 or set(stages) != {"dense", "bm25", "rrf", "reranker"}
                    or len(set(stages)) != 4):
                raise EvaluationClientError("Same-request capture lacks unique retrieval-stage diagnostics.")
            if (len(consent_status) != 1 or consent_status[0].get("status") != "GRANT_VALIDATED"
                    or consent_status[0].get("run_id") != evaluation_run_id):
                raise EvaluationClientError("Same-request capture lacks validated consent status.")
            if (len(generation_budget) != 1 or generation_budget[0].get("status") != "VERIFIED"
                    or generation_budget[0].get("run_id") != evaluation_run_id
                    or generation_budget[0].get("case_id") != case_id
                    or generation_budget[0].get("request_id") != request_id):
                raise EvaluationClientError("Same-request capture lacks a matching durable budget record.")
            attempts = generation_budget[0].get("dispatch_attempt_count")
            model_calls = terminal[0].get("audit", {}).get("model_calls") if terminal else None
            if type(attempts) is not int or model_calls != attempts:
                raise EvaluationClientError("Durable budget attempts disagree with the pipeline model-call audit.")
        captured_response = terminal[0]
        if captured_response.get("request_id") != request_id or captured_response.get("case_id") != case_id:
            raise EvaluationClientError("Terminal capture identity does not match this request.")
        response_fields = {"status": "status", "answer": "answer", "accepted": "accepted",
                           "document_id": "document_id", "generation_mode": "generation_mode",
                           "pdf_sources": "citations"}
        for response_field, captured_field in response_fields.items():
            if captured_response.get(captured_field, []) != response.get(response_field, []):
                raise EvaluationClientError(f"API response and same-request capture disagree on {response_field}.")
        try:
            completion_run_id = evaluation_run_id or self.completion_run_id
            if self.completion_ledger_path is None or not completion_run_id:
                raise EvaluationClientError("A durable successful-completion ledger is required before scoring capture.")
            record = self.ledger.add_capture_file(capture_path,
                completion_ledger_path=self.completion_ledger_path,
                run_id=completion_run_id, unprotect_event=self._unprotect_event)
        except (EvaluationInputError, OSError) as exc:
            raise EvaluationClientError("Same-request capture is incomplete or invalid.") from exc
        if record.get("request_id") != request_id or record.get("case_id") != case_id:
            raise EvaluationClientError("Capture request/case association does not match the API response.")
        return CaseResult(case_id, case["expected"], case["category"], request_id,
                          response, record)

    def run_all(self, *, capture_token: str, mode: str = "demo", cancelled=None,
                on_case_completed=None, **authorization) -> list[CaseResult]:
        """Run each frozen case once, sequentially; abort at first error; never retry."""
        if self.transport is None:
            raise EvaluationClientError("No transport is configured; no request was dispatched.")
        results = []
        for case in self.cases:
            if cancelled is not None and cancelled.is_set():
                raise EvaluationClientError("Evaluation cancelled before the next case; no retry was attempted.")
            result = self.run_case(case["id"], capture_token=capture_token, mode=mode,
                                   **authorization)
            results.append(result)
            if on_case_completed is not None:
                on_case_completed(result)
        return results
