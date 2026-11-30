"""Pure offline policy checks for D8.17 evidence; never reads or mutates host state."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import hmac
import json
import re
import threading
from types import MappingProxyType
from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SYSTEM_SID = "S-1-5-18"
_PINNED_MODEL_DIGEST = "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"
_PINNED_DATASET_HASHES = {
    "cases_sha256": "bbfd23e2808e8f1aa1cdcefc02899738c74a4ef9e2584f70b6dcab071ca84aaa",
    "manifest_sha256": "bb9f872f15687c252245a86d817f23ed70e6dbbd4b2477587430ec7a350c5235",
}
_REQUIRED_PINNED_SOURCE_PATHS = {
    "reports/d817_b4_preflight_wrapper.ps1",
    "reports/d810_b1_target_user_preflight.ps1",
    "mission_14_34C/dpapi_roundtrip.py",
    "mission_14_34C/verify_pdf_record.py",
    "mission_14_34B/capture.py",
}
_LEDGER_OBJECTS = {
    "generation_budget.sqlite3", "generation_budget.sqlite3.initialized",
    "generation_budget.sqlite3-journal", "generation_budget.sqlite3-wal",
    "generation_budget.sqlite3-shm",
}


@dataclass(frozen=True)
class GateResult:
    status: str
    reason: str
    details: Mapping[str, object]


def verify_protected_snapshot(snapshot_bytes: bytes, *, trusted_sha256: str | None,
                              current_hashes: Mapping[str, str] | None = None,
                              unreadable_paths: Iterable[str] = (),
                              expected_entries: int = 50) -> GateResult:
    """Compare snapshot bytes to an independent digest, then compare file hashes.

    Without an independently supplied digest, matching the snapshot's own entries
    is diagnostic only and can never yield PASS.
    """
    try:
        document = json.loads(snapshot_bytes.decode("utf-8"))
        rows = document["files"]
        if not isinstance(rows, list) or len(rows) != expected_entries:
            raise ValueError("snapshot entry count/schema mismatch")
        entries: dict[str, str] = {}
        for row in rows:
            path, digest = row["path"], row["sha256"]
            if (not isinstance(path, str) or not path or path in entries
                    or not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
                raise ValueError("snapshot path/hash schema or uniqueness failure")
            entries[path] = digest
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return GateResult("FAIL", "snapshot_structure_invalid", {"error_type": type(exc).__name__})

    if not isinstance(trusted_sha256, str) or not _SHA256.fullmatch(trusted_sha256.casefold()):
        return GateResult("UNVERIFIED", "independent_snapshot_trust_anchor_missing",
                          {"entries": len(entries)})
    observed = hashlib.sha256(snapshot_bytes).hexdigest()
    if observed != trusted_sha256.casefold():
        return GateResult("FAIL", "snapshot_bytes_do_not_match_trusted_digest",
                          {"entries": len(entries)})

    current = {str(path): str(digest).casefold() for path, digest in (current_hashes or {}).items()}
    unreadable = set(unreadable_paths)
    missing = set(entries) - current.keys() - unreadable
    mismatched = {path for path, digest in entries.items()
                  if path in current and current[path] != digest}
    if mismatched:
        return GateResult("FAIL", "protected_file_hash_mismatch",
                          {"entries": len(entries), "mismatched": len(mismatched),
                           "missing": len(missing), "unreadable": len(unreadable & entries.keys())})
    if missing or unreadable & entries.keys():
        return GateResult("UNVERIFIED", "one_or_more_protected_files_unavailable",
                          {"entries": len(entries), "missing": len(missing),
                           "unreadable": len(unreadable & entries.keys())})
    return GateResult("PASS", "trusted_snapshot_and_all_protected_files_match",
                      {"entries": len(entries), "matched": len(entries)})


def evaluate_ledger_acl(*, directory_exists: bool, owner_sid: str | None,
                        expected_user_sid: str | None, dacl_protected: bool | None,
                        directory_aces: Iterable[Mapping] = (),
                        related_file_aces: Mapping[str, Iterable[Mapping]] | None = None,
                        sidecars_enumerated: bool = False) -> GateResult:
    """Evaluate normalized ACL evidence; does not call Windows APIs or change ACLs.

    Directory ACL must be protected, owned by the intended account, and grant
    only that SID and LocalSystem FULL_CONTROL with child inheritance. Existing
    SQLite/marker/sidecar files must have only the same two principals.
    """
    if not isinstance(directory_exists, bool):
        return GateResult("UNVERIFIED", "ledger_directory_existence_not_verified", {})
    if not directory_exists:
        return GateResult("UNVERIFIED", "ledger_directory_missing_not_created_by_checker", {})
    if not owner_sid or not expected_user_sid or dacl_protected is None:
        return GateResult("UNVERIFIED", "ledger_acl_evidence_incomplete", {})
    if owner_sid != expected_user_sid:
        return GateResult("FAIL", "ledger_directory_owner_mismatch", {})
    if dacl_protected is not True:
        return GateResult("FAIL", "ledger_directory_dacl_is_not_protected", {})
    if (not isinstance(related_file_aces, Mapping)
            or sidecars_enumerated is not True):
        return GateResult("UNVERIFIED", "ledger_files_or_sidecars_not_fully_enumerated", {})
    required_files = {"generation_budget.sqlite3", "generation_budget.sqlite3.initialized"}
    if not required_files.issubset(related_file_aces):
        return GateResult("UNVERIFIED", "ledger_database_or_initialized_marker_unverified", {
            "missing_required_files": len(required_files - set(related_file_aces))})

    expected = {expected_user_sid, _SYSTEM_SID}

    def principals_are_exact(aces, *, require_child_inheritance: bool) -> bool:
        try:
            parsed = list(aces)
        except (TypeError, ValueError):
            return False
        if any(not isinstance(ace, Mapping) for ace in parsed):
            return False
        if {ace.get("sid") for ace in parsed} != expected or len(parsed) != len(expected):
            return False
        for ace in parsed:
            if ace.get("allow") is not True or ace.get("rights") != "FULL_CONTROL":
                return False
            if require_child_inheritance and ace.get("inherit_children") is not True:
                return False
        return True

    if not principals_are_exact(directory_aces, require_child_inheritance=True):
        return GateResult("FAIL", "ledger_directory_acl_is_not_least_privilege", {})
    for filename, aces in (related_file_aces or {}).items():
        if filename not in _LEDGER_OBJECTS:
            return GateResult("FAIL", "unexpected_file_in_ledger_acl_scope", {})
        if not principals_are_exact(aces, require_child_inheritance=False):
            return GateResult("FAIL", "ledger_database_or_sidecar_acl_is_not_least_privilege", {})
    return GateResult("PASS", "ledger_directory_and_existing_files_match_policy",
                      {"existing_database_or_sidecar_files": len(related_file_aces),
                       "sidecars_enumerated": True})


def require_ledger_acl(result: GateResult) -> None:
    """Block ledger initialization/use unless ACL evidence is explicitly PASS."""
    if result.status != "PASS":
        raise PermissionError("Ledger access blocked: ACL state is not verified PASS.")


REQUIRED_PHASE_B_GATES = (
    "target_host_preflight", "interactive_identity", "non_elevated_session", "source_integrity",
    "python_runtime", "ollama_model_identity", "dpapi", "pdf_index_integrity",
    "snapshot_trust_anchor", "ledger_acl", "os_egress_isolation", "frozen_dataset",
)


def phase_b_decision(checks: Mapping[str, GateResult]) -> GateResult:
    """Status-only helper; status labels alone can never authorize Phase B.

    Use evaluate_phase_b_evidence for a release decision. This compatibility
    helper can report an observed FAIL, but returns UNVERIFIED for all-pass
    status maps because they contain no freshness, provenance, or host binding.
    """
    if not isinstance(checks, Mapping):
        return GateResult("UNVERIFIED", "phase_b_status_mapping_invalid", {})
    missing = [name for name in REQUIRED_PHASE_B_GATES if name not in checks]
    unknown = [name for name in checks if name not in REQUIRED_PHASE_B_GATES]
    failed = [name for name in REQUIRED_PHASE_B_GATES
              if name in checks and getattr(checks[name], "status", None) == "FAIL"]
    malformed = [name for name in REQUIRED_PHASE_B_GATES
                 if name in checks and (not isinstance(getattr(checks[name], "status", None), str)
                 or getattr(checks[name], "status", None) not in {"PASS", "FAIL", "UNVERIFIED"})]
    unresolved = [name for name in REQUIRED_PHASE_B_GATES
                  if name not in checks or getattr(checks[name], "status", None) != "PASS"]
    if failed:
        return GateResult("FAIL", "required_phase_b_gate_failed",
                          {"failed": len(failed), "unresolved": len(unresolved)})
    if unknown:
        return GateResult("FAIL", "unknown_phase_b_gate_names",
                          {"unknown": len(unknown), "unresolved": len(unresolved)})
    return GateResult("UNVERIFIED", "status_only_or_incomplete_evidence_not_authorizing",
                      {"missing": len(missing), "malformed": len(malformed),
                       "unresolved": len(unresolved), "required": len(REQUIRED_PHASE_B_GATES)})


_ACCEPTANCE_SCHEMA = "krith.d817.acceptance.v1"
_RECEIPT_SCHEMA = "krith.d817.receipt-manifest.v1"
_HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_EGRESS_FLAGS = (
    "os_enforced", "loopback_verified", "non_loopback_block_verified",
    "ipv4_covered", "ipv6_covered", "dns_covered", "proxy_covered",
    "subprocesses_covered",
)
_AUTHENTICATED_MANIFEST_TOKEN = object()
_PHASE_B_ADMISSION_TOKEN = object()


@dataclass(frozen=True, init=False)
class AuthenticatedEvidenceManifest:
    """A receipt manifest constructed only after detached MAC verification."""
    key_id: str
    run_id: str
    host_id: str
    environment_id: str
    issued_at_utc: str
    record_hashes: Mapping[str, str]

    def __init__(self, *, key_id: str, run_id: str, host_id: str,
                 environment_id: str, issued_at_utc: str,
                 record_hashes: Mapping[str, str], _token: object):
        if _token is not _AUTHENTICATED_MANIFEST_TOKEN:
            raise TypeError("AuthenticatedEvidenceManifest must come from receipt verification.")
        object.__setattr__(self, "key_id", key_id)
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "host_id", host_id)
        object.__setattr__(self, "environment_id", environment_id)
        object.__setattr__(self, "issued_at_utc", issued_at_utc)
        object.__setattr__(self, "record_hashes", MappingProxyType(dict(record_hashes)))


@dataclass(frozen=True, init=False)
class PhaseBAdmission:
    """Short-lived in-process capability derived from a fully passing evidence gate."""
    run_id: str
    host_id: str
    environment_id: str
    expires_at_utc: datetime
    _revocation: threading.Event
    _lock: threading.RLock

    def __init__(self, *, run_id: str, host_id: str, environment_id: str,
                 expires_at_utc: datetime, _token: object):
        if _token is not _PHASE_B_ADMISSION_TOKEN:
            raise TypeError("PhaseBAdmission can only be issued by the authenticated evidence gate.")
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "host_id", host_id)
        object.__setattr__(self, "environment_id", environment_id)
        object.__setattr__(self, "expires_at_utc", expires_at_utc)
        object.__setattr__(self, "_revocation", threading.Event())
        object.__setattr__(self, "_lock", threading.RLock())

    def is_valid(self, *, now_utc: datetime | None = None) -> bool:
        now = now_utc or datetime.now(timezone.utc)
        with self._lock:
            return (not self._revocation.is_set() and isinstance(now, datetime)
                    and now.tzinfo is not None and now.utcoffset() is not None
                    and now.astimezone(timezone.utc) < self.expires_at_utc)

    @contextmanager
    def authorized_operation(self):
        """Linearize a bounded authorized operation against revocation.

        The admission lock is held through the operation. If this operation
        acquires the lock first, it completes successfully before revocation
        takes effect. If revoke() acquires it first, this operation is denied
        before its side effect. Callers must not hold this boundary across a
        potentially long model/network request.
        """
        with self._lock:
            if not self.is_valid():
                raise PermissionError("Phase B is blocked: admission expired or was revoked.")
            yield self

    def revoke(self) -> None:
        with self._lock:
            # This assignment is the revocation linearization point. Any
            # operation already holding the lock completes first; later
            # operations observe the revoked event and fail before side effects.
            self._revocation.set()


def require_phase_b_admission(admission: object, *, run_id: str | None = None) -> PhaseBAdmission:
    """Fail closed unless a current authenticated evidence capability is present."""
    if (not isinstance(admission, PhaseBAdmission) or not admission.is_valid()
            or (run_id is not None and admission.run_id != run_id)):
        raise PermissionError("Phase B is blocked: authenticated admission is missing, expired, or mismatched.")
    return admission


def _reject_duplicate_json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def authenticate_evidence_manifest(
    manifest_bytes: bytes,
    receipt_mac_hex: str,
    *,
    trusted_hmac_key: bytes | None,
    expected_key_id: str | None,
) -> tuple[AuthenticatedEvidenceManifest | None, GateResult]:
    """Verify a detached HMAC receipt using trust material supplied out-of-band.

    Never obtain trusted_hmac_key or expected_key_id from the evidence report,
    manifest, or same mutable workspace. This verifies integrity/authenticity
    relative to a separately provisioned shared secret; it is not a signature
    system or a proof of who ran a host check absent key custody controls.
    """
    if (not isinstance(trusted_hmac_key, bytes) or len(trusted_hmac_key) < 32
            or not isinstance(expected_key_id, str) or not expected_key_id.strip()):
        return None, GateResult("UNVERIFIED", "independent_receipt_trust_key_missing", {})
    if not isinstance(manifest_bytes, bytes) or not manifest_bytes or len(manifest_bytes) > 65536:
        return None, GateResult("FAIL", "receipt_manifest_bytes_invalid", {})
    if not isinstance(receipt_mac_hex, str) or not _HEX_DIGEST.fullmatch(receipt_mac_hex.casefold()):
        return None, GateResult("FAIL", "receipt_mac_format_invalid", {})
    actual_mac = hmac.new(trusted_hmac_key, manifest_bytes, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(actual_mac, receipt_mac_hex.casefold()):
        return None, GateResult("FAIL", "receipt_mac_authentication_failed", {})
    try:
        document = json.loads(manifest_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_json_pairs)
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, allow_nan=False).encode("utf-8")
        if canonical != manifest_bytes:
            raise ValueError("manifest_not_canonical")
        required = {"schema", "key_id", "run_id", "host_id", "environment_id",
                    "issued_at_utc", "record_hashes"}
        if not isinstance(document, dict) or set(document) != required:
            raise ValueError("manifest_schema_invalid")
        if document["schema"] != _RECEIPT_SCHEMA or document["key_id"] != expected_key_id:
            return None, GateResult("FAIL", "receipt_key_or_schema_mismatch", {})
        if any(not isinstance(document.get(key), str) or not document[key].strip()
               for key in ("run_id", "host_id", "environment_id", "issued_at_utc")):
            raise ValueError("manifest_context_invalid")
        hashes = document["record_hashes"]
        if (not isinstance(hashes, dict) or set(hashes) != set(REQUIRED_PHASE_B_GATES)
                or any(not isinstance(value, str) or not _HEX_DIGEST.fullmatch(value)
                       for value in hashes.values())):
            raise ValueError("record_hash_set_invalid")
        if _utc_timestamp(document["issued_at_utc"]) is None:
            raise ValueError("manifest_timestamp_invalid")
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return None, GateResult("FAIL", "receipt_manifest_structure_invalid", {})
    verified = AuthenticatedEvidenceManifest(
        key_id=document["key_id"], run_id=document["run_id"],
        host_id=document["host_id"], environment_id=document["environment_id"],
        issued_at_utc=document["issued_at_utc"], record_hashes=hashes,
        _token=_AUTHENTICATED_MANIFEST_TOKEN)
    return verified, GateResult("PASS", "detached_receipt_mac_verified", {
        "gate_records": len(hashes), "authenticator": "HMAC-SHA256"})


def _utc_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _canonical_record_hash(record: Mapping) -> str | None:
    try:
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded).hexdigest()


def evaluate_phase_b_evidence(
    report: Mapping,
    *,
    expected_host_id: str | None,
    expected_environment_id: str | None,
    expected_user_sid: str | None,
    expected_python_path: str | None,
    expected_source_hashes: Mapping[str, str] | None,
    authenticated_manifest: AuthenticatedEvidenceManifest | None,
    expected_model_digest: str | None,
    expected_dataset_hashes: Mapping[str, str] | None,
    trusted_snapshot_sha256: str | None,
    now_utc: datetime | None = None,
    max_age: timedelta = timedelta(minutes=15),
) -> GateResult:
    """Validate a signed/trusted host evidence payload without reading host state.

    Receipt hashes are accepted only through a detached MAC-verified manifest.
    The HMAC key ID/key itself must be provisioned outside this report/workspace;
    the verifier does not trust a hash map computed from the report alone.
    """
    if not isinstance(report, Mapping) or report.get("schema") != _ACCEPTANCE_SCHEMA:
        return GateResult("FAIL", "acceptance_report_schema_invalid", {})
    if not expected_host_id or not expected_environment_id or not expected_user_sid:
        return GateResult("UNVERIFIED", "trusted_host_or_operator_context_missing", {})
    if (not isinstance(expected_source_hashes, Mapping) or not expected_source_hashes
            or not isinstance(expected_dataset_hashes, Mapping) or not expected_dataset_hashes
            or not isinstance(authenticated_manifest, AuthenticatedEvidenceManifest)
            or not expected_model_digest
            or not expected_python_path):
        return GateResult("UNVERIFIED", "independent_expected_artifact_hashes_missing", {})
    report_run_id = report.get("run_id")
    if (not isinstance(report_run_id, str) or not report_run_id.strip()
            or report.get("host_id") != expected_host_id
            or report.get("environment_id") != expected_environment_id):
        return GateResult("FAIL", "acceptance_report_context_mismatch", {})
    report_timestamp = _utc_timestamp(report.get("created_at_utc"))
    if report_timestamp is None:
        return GateResult("UNVERIFIED", "acceptance_report_timestamp_missing_or_invalid", {})
    now = now_utc or datetime.now(timezone.utc)
    if (not isinstance(now, datetime) or not isinstance(max_age, timedelta)
            or now.tzinfo is None or now.utcoffset() is None or max_age.total_seconds() <= 0):
        return GateResult("UNVERIFIED", "evaluation_clock_or_freshness_policy_invalid", {})
    now = now.astimezone(timezone.utc)
    if report_timestamp > now + timedelta(minutes=5) or now - report_timestamp > max_age:
        return GateResult("UNVERIFIED", "acceptance_report_stale_or_future_dated", {})
    receipt_timestamp = _utc_timestamp(authenticated_manifest.issued_at_utc)
    if (receipt_timestamp is None or receipt_timestamp > now + timedelta(minutes=5)
            or now - receipt_timestamp > max_age):
        return GateResult("UNVERIFIED", "authenticated_receipt_stale_or_future_dated", {})
    if (authenticated_manifest.run_id != report_run_id
            or authenticated_manifest.host_id != expected_host_id
            or authenticated_manifest.environment_id != expected_environment_id):
        return GateResult("FAIL", "authenticated_receipt_context_mismatch", {})
    expected_source_hashes = {str(k): str(v).casefold() for k, v in expected_source_hashes.items()}
    if (not _REQUIRED_PINNED_SOURCE_PATHS.issubset(expected_source_hashes)
            or any(not _HEX_DIGEST.fullmatch(value) for value in expected_source_hashes.values())):
        return GateResult("UNVERIFIED", "trusted_source_hash_anchor_invalid", {})
    if set(expected_dataset_hashes) != {"cases_sha256", "manifest_sha256"} or any(
            not isinstance(value, str) or not _HEX_DIGEST.fullmatch(value.casefold())
            for value in expected_dataset_hashes.values()):
        return GateResult("UNVERIFIED", "trusted_dataset_hash_anchors_invalid", {})
    if ({key: value.casefold() for key, value in expected_dataset_hashes.items()}
            != _PINNED_DATASET_HASHES):
        return GateResult("FAIL", "trusted_dataset_hashes_do_not_match_frozen_values", {})
    if (not isinstance(expected_model_digest, str)
            or expected_model_digest.casefold() != _PINNED_MODEL_DIGEST):
        return GateResult("UNVERIFIED", "trusted_model_digest_invalid", {})
    if not isinstance(report.get("evidence"), list):
        return GateResult("FAIL", "acceptance_evidence_list_invalid", {})

    records: dict[str, Mapping] = {}
    duplicate_names: set[str] = set()
    unknown_names: set[str] = set()
    for record in report["evidence"]:
        if not isinstance(record, Mapping) or not isinstance(record.get("gate"), str):
            return GateResult("FAIL", "acceptance_evidence_record_invalid", {})
        gate = record["gate"]
        if gate not in REQUIRED_PHASE_B_GATES:
            unknown_names.add(gate)
        if gate in records:
            duplicate_names.add(gate)
        records[gate] = record
    if duplicate_names or unknown_names:
        return GateResult("FAIL", "duplicate_or_unknown_gate_records",
                          {"duplicates": len(duplicate_names), "unknown": len(unknown_names)})

    missing = [name for name in REQUIRED_PHASE_B_GATES if name not in records]
    if missing:
        return GateResult("UNVERIFIED", "required_gate_evidence_missing", {"missing": len(missing)})

    unresolved: set[str] = set()
    failures: set[str] = set()
    integrity_mismatches: set[str] = set()
    for gate in REQUIRED_PHASE_B_GATES:
        record = records[gate]
        record_hash = _canonical_record_hash(record)
        trusted_hash = authenticated_manifest.record_hashes.get(gate)
        if not isinstance(trusted_hash, str) or not _HEX_DIGEST.fullmatch(trusted_hash.casefold()):
            unresolved.add(gate)
            continue
        if record_hash != trusted_hash.casefold():
            failures.add(gate)
            integrity_mismatches.add(gate)
            continue

        status = record.get("status")
        if status == "FAIL":
            failures.add(gate)
            continue
        if status != "PASS":
            unresolved.add(gate)
            continue
        observed = _utc_timestamp(record.get("observed_at_utc"))
        if observed is None or observed > now + timedelta(minutes=5) or now - observed > max_age:
            unresolved.add(gate)
            continue
        if (record.get("host_id") != expected_host_id
                or record.get("environment_id") != expected_environment_id
                or record.get("run_id") != report_run_id):
            failures.add(gate)
            continue
        if not isinstance(record.get("evidence_id"), str) or not record["evidence_id"].strip():
            unresolved.add(gate)
            continue
        details = record.get("details")
        if not isinstance(details, Mapping):
            unresolved.add(gate)
            continue

        if gate == "target_host_preflight" and (
                details.get("preflight_status") != "PASS"
                or type(details.get("exit_code")) is not int
                or details.get("exit_code") != 0):
            failures.add(gate)
        elif gate == "interactive_identity" and (
                details.get("user_sid") != expected_user_sid
                or details.get("interactive") is not True):
            failures.add(gate)
        elif gate == "non_elevated_session" and details.get("elevated") is not False:
            failures.add(gate)
        elif gate == "source_integrity":
            expected = details.get("expected_sha256")
            observed_hashes = details.get("observed_sha256")
            if expected != dict(expected_source_hashes) or observed_hashes != dict(expected_source_hashes):
                failures.add(gate)
        elif gate == "python_runtime":
            if (details.get("version") != "3.11.15"
                    or details.get("executable_path") != expected_python_path):
                failures.add(gate)
        elif gate == "ollama_model_identity":
            if (details.get("model_name") != "llama3.1:latest"
                    or details.get("digest") != expected_model_digest):
                failures.add(gate)
        elif gate == "dpapi" and (
                details.get("scope") != "CURRENT_USER"
                or details.get("roundtrip_verified") is not True):
            failures.add(gate)
        elif gate == "pdf_index_integrity":
            if (details.get("integrity_verified") is not True
                    or details.get("document_id") != "11a32f59adc1a1da95e4"
                    or details.get("source_sha256") != "11a32f59adc1a1da95e49cb473259671f4626f2f246434c57e579d23e52645f7"
                    or details.get("chunk_count") != 63
                    or details.get("vector_count") != 63
                    or details.get("dimensions") != 384):
                failures.add(gate)
        elif gate == "snapshot_trust_anchor":
            if (not trusted_snapshot_sha256
                    or details.get("anchor_sha256") != trusted_snapshot_sha256
                    or details.get("anchor_independent") is not True
                    or not details.get("anchor_provenance_id")):
                unresolved.add(gate)
        elif gate == "ledger_acl":
            owner_sid = details.get("owner_sid")
            if not isinstance(owner_sid, str) or not owner_sid.strip():
                unresolved.add(gate)
            elif owner_sid != expected_user_sid:
                failures.add(gate)
            elif details.get("effective_access_verified") is False:
                failures.add(gate)
            elif (details.get("effective_access_verified") is not True
                    or details.get("scope_complete") is not True):
                unresolved.add(gate)
        elif gate == "os_egress_isolation":
            values = [details.get(flag) for flag in _REQUIRED_EGRESS_FLAGS]
            if any(value is False for value in values):
                failures.add(gate)
            elif any(value is not True for value in values):
                unresolved.add(gate)
        elif gate == "frozen_dataset":
            if (details.get("cases_sha256") != expected_dataset_hashes.get("cases_sha256")
                    or details.get("manifest_sha256") != expected_dataset_hashes.get("manifest_sha256")):
                failures.add(gate)

    if (trusted_snapshot_sha256 is not None
            and (not isinstance(trusted_snapshot_sha256, str)
                 or not _HEX_DIGEST.fullmatch(trusted_snapshot_sha256.casefold()))):
        return GateResult("UNVERIFIED", "trusted_snapshot_anchor_invalid", {})

    if integrity_mismatches:
        return GateResult("FAIL", "acceptance_record_integrity_mismatch",
                          {"integrity_mismatches": len(integrity_mismatches),
                           "failed": len(failures), "unresolved": len(unresolved)})
    if failures:
        return GateResult("FAIL", "host_acceptance_evidence_failed_or_inconsistent",
                          {"failed": len(failures), "unresolved": len(unresolved)})
    if unresolved:
        return GateResult("UNVERIFIED", "host_acceptance_evidence_missing_stale_or_untrusted",
                          {"unresolved": len(unresolved)})
    return GateResult("PASS", "all_fresh_independently_anchored_host_gates_pass",
                      {"required": len(REQUIRED_PHASE_B_GATES)})


def issue_phase_b_admission(
    report: Mapping,
    manifest_bytes: bytes,
    receipt_mac_hex: str,
    *,
    trusted_hmac_key: bytes | None,
    expected_key_id: str | None,
    **expected_evidence_context,
) -> tuple[PhaseBAdmission | None, GateResult]:
    """Authenticate detached receipt then mint a short-lived in-process admission.

    The HMAC key/key ID must be independently provisioned by an operator or
    trusted verifier. Never read them from the report, project environment, or
    the same mutable workspace. No admission is minted for FAIL/UNVERIFIED.
    """
    manifest, receipt_result = authenticate_evidence_manifest(
        manifest_bytes, receipt_mac_hex, trusted_hmac_key=trusted_hmac_key,
        expected_key_id=expected_key_id)
    if receipt_result.status != "PASS" or manifest is None:
        return None, receipt_result
    result = evaluate_phase_b_evidence(
        report, authenticated_manifest=manifest, **expected_evidence_context)
    if result.status != "PASS":
        return None, result
    report_time = _utc_timestamp(report.get("created_at_utc"))
    receipt_time = _utc_timestamp(manifest.issued_at_utc)
    max_age = expected_evidence_context.get("max_age", timedelta(minutes=15))
    if report_time is None or receipt_time is None or not isinstance(max_age, timedelta):
        return None, GateResult("UNVERIFIED", "admission_expiry_context_invalid", {})
    expires = min(report_time, receipt_time) + max_age
    now = expected_evidence_context.get("now_utc") or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None or now.astimezone(timezone.utc) >= expires:
        return None, GateResult("UNVERIFIED", "admission_expired_before_issue", {})
    admission = PhaseBAdmission(
        run_id=manifest.run_id, host_id=manifest.host_id,
        environment_id=manifest.environment_id, expires_at_utc=expires,
        _token=_PHASE_B_ADMISSION_TOKEN)
    return admission, result


def machine_readable_acceptance_report(report: Mapping, decision: GateResult) -> dict:
    """Serialize a non-sensitive decision summary; omit raw evidence details."""
    records = report.get("evidence", []) if isinstance(report, Mapping) else []
    rows = []
    if isinstance(records, list):
        for record in records:
            if not isinstance(record, Mapping):
                continue
            gate = record.get("gate")
            status = record.get("status")
            if isinstance(gate, str) and re.fullmatch(r"[a-zA-Z0-9_]{1,80}", gate):
                evidence_id = record.get("evidence_id")
                timestamp = record.get("observed_at_utc")
                evidence_ref = (hashlib.sha256(evidence_id.encode("utf-8")).hexdigest()
                                if isinstance(evidence_id, str) and evidence_id else None)
                rows.append({"gate": gate,
                             "status": status if isinstance(status, str) and status in {"PASS", "FAIL", "UNVERIFIED"} else "UNVERIFIED",
                             "evidence_ref_sha256": evidence_ref,
                             "observed_at_utc": timestamp if _utc_timestamp(timestamp) is not None else None})
    safe_status = (decision.status if isinstance(decision.status, str)
                   and decision.status in {"PASS", "FAIL", "UNVERIFIED"} else "UNVERIFIED")
    safe_reason = (decision.reason if isinstance(decision.reason, str)
                   and re.fullmatch(r"[a-z0-9_]{1,120}", decision.reason) else "detail_redacted")
    return {"schema": _ACCEPTANCE_SCHEMA, "overall_status": safe_status,
            "reason": safe_reason, "gates": rows}


def redacted_acceptance_rows(checks: Mapping[str, GateResult]) -> list[dict[str, str]]:
    """Return a shareable matrix with status/reason only, never values or secrets."""
    rows = []
    for name, result in sorted(checks.items()):
        safe_check = name if re.fullmatch(r"[a-zA-Z0-9_]{1,80}", name) else "unclassified_check"
        safe_status = result.status if result.status in {"PASS", "FAIL", "UNVERIFIED"} else "UNVERIFIED"
        safe_reason = result.reason if re.fullmatch(r"[a-z0-9_]{1,120}", result.reason) else "detail_redacted"
        rows.append({"check": safe_check, "status": safe_status, "reason": safe_reason})
    return rows
