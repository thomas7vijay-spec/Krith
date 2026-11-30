"""Run-scoped desktop authorization and durable generation budget.

The SQLite ledger is an accounting/restart-safety control, not tamper-proof
authentication. Session approval tokens are deliberately never persisted.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid
from typing import Iterable
import hashlib
import re
from collections import Counter
from contextlib import contextmanager
from mission_14_12.d817.security_gate import PhaseBAdmission, require_phase_b_admission


MAX_GENERATION_ATTEMPTS = 8
LEDGER_SCHEMA_VERSION = 2
LEDGER_MARKER_V1 = "KRITH-A1-SQLITE-V1\n"
LEDGER_MARKER = "KRITH-A1-SQLITE-V2\n"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DATASET_SHA256 = "bbfd23e2808e8f1aa1cdcefc02899738c74a4ef9e2584f70b6dcab071ca84aaa"
PINNED_MODEL_NAME = "llama3.1:latest"
PINNED_MODEL_DIGEST = "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"
PINNED_DOCUMENT_ID = "11a32f59adc1a1da95e4"
FROZEN_CASE_IDS = frozenset({"S-DIRECT-01", "S-COMPOUND-01", "S-NUMERIC-01",
    "S-NUMERIC-02", "U-OUT-01", "U-NUMERIC-01", "P-COMPOUND-01", "P-NUMERIC-01"})
MANIFEST_RELATIVE = Path("mission_14_33") / "evaluation" / "manifest.json"
CASES_RELATIVE = Path("mission_14_33") / "evaluation" / "cases.json"


class EvaluationSafetyError(RuntimeError):
    """Fail-closed evaluation setup, authorization, or budget error."""


def load_verified_evaluation_cases(repository_root: str | Path):
    """Verify both frozen case bytes and the checked-in manifest before a run."""
    from mission_14_34A.evaluation_harness import load_frozen_cases
    root = Path(repository_root)
    cases_path, manifest_path = root / CASES_RELATIVE, root / MANIFEST_RELATIVE
    raw = cases_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATASET_SHA256:
        raise EvaluationSafetyError("Frozen M14.33 case file hash differs from its pinned digest.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("cases_sha256") != DATASET_SHA256 or manifest.get("case_count") != 8
            or manifest.get("cases_path") != "cases.json"):
        raise EvaluationSafetyError("Frozen M14.33 manifest is inconsistent with its pinned cases.")
    cases = load_frozen_cases(root)
    counts = Counter(case["expected"] for case in cases)
    if (len(cases) != 8 or counts != Counter({"SUPPORTED": 4, "INSUFFICIENT_EVIDENCE": 4})
            or {case["id"] for case in cases} != FROZEN_CASE_IDS):
        raise EvaluationSafetyError("Frozen M14.33 case count or gold-label distribution changed.")
    return cases


@dataclass(frozen=True)
class DispatchReservation:
    run_id: str
    case_id: str
    attempt_no: int


class PersistentGenerationBudget:
    """SQLite-backed atomic dispatch ledger; each reservation consumes budget."""

    def __init__(self, path: str | Path, *, max_attempts: int = MAX_GENERATION_ATTEMPTS,
                 phase_b_admission: PhaseBAdmission | None = None):
        # Admission precedes path resolution, directory creation, and SQLite I/O.
        self.phase_b_admission = require_phase_b_admission(phase_b_admission)
        with self.phase_b_admission.authorized_operation():
            self._initialize_store(path, max_attempts=max_attempts)

    @classmethod
    def _initialize_storage_only_after_acl(cls, path: str | Path):
        """Create only the empty ledger schema after its directory ACL is secured.

        This maintenance hook deliberately does not construct a budget object or
        acquire PhaseBAdmission. It cannot create a run, case, reservation, or
        model call. Production evaluation startup continues to use __init__,
        which requires admission before any filesystem side effect.
        """
        original_path = Path(path).expanduser()
        if not original_path.parent.is_dir():
            raise EvaluationSafetyError("Ledger parent must exist and be ACL-verified before storage initialization.")
        instance = cls.__new__(cls)
        instance._initialize_store(original_path, max_attempts=MAX_GENERATION_ATTEMPTS)
        return instance.path, instance.marker_path

    @classmethod
    def _validate_storage_read_only(cls, path: str | Path) -> None:
        """Validate existing schema and data without opening SQLite for writes."""
        ledger_path = Path(path).expanduser()
        marker_path = ledger_path.with_suffix(ledger_path.suffix + ".initialized")
        if (ledger_path.is_symlink() or marker_path.is_symlink()
                or not ledger_path.is_file() or not marker_path.is_file()):
            raise EvaluationSafetyError("Ledger and initialization marker must both exist as regular files.")
        if marker_path.read_text(encoding="ascii") != LEDGER_MARKER:
            raise EvaluationSafetyError("Generation ledger initialization marker is invalid.")
        uri = ledger_path.resolve().as_uri() + "?mode=ro"
        try:
            db = sqlite3.connect(uri, uri=True, timeout=5)
            try:
                cls._validate_schema(db)
                cls._validate_data_integrity(db)
            finally:
                db.close()
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Existing generation ledger could not be verified read-only.") from exc

    def _initialize_store(self, path: str | Path, *, max_attempts: int):
        if type(max_attempts) is not int or max_attempts != MAX_GENERATION_ATTEMPTS:
            raise EvaluationSafetyError("The frozen generation budget must be exactly eight attempts.")
        original_path = Path(path).expanduser()
        original_marker = original_path.with_suffix(original_path.suffix + ".initialized")
        if original_path.is_symlink() or original_marker.is_symlink():
            raise EvaluationSafetyError("Generation ledger paths cannot be symlinks.")
        self.path = original_path.resolve()
        self.marker_path = self.path.with_suffix(self.path.suffix + ".initialized")
        self.max_attempts = max_attempts
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existed = self.path.exists()
        marker_exists = self.marker_path.exists()
        if existed != marker_exists:
            raise EvaluationSafetyError("Generation ledger or initialization marker is missing; it was not reset.")
        if existed and (not self.path.is_file() or self.path.stat().st_size == 0):
            raise EvaluationSafetyError("Existing generation ledger is invalid; it was not replaced.")
        marker_version = self.marker_path.read_text(encoding="ascii") if marker_exists else None
        if marker_exists and marker_version not in {LEDGER_MARKER_V1, LEDGER_MARKER}:
            raise EvaluationSafetyError("Generation ledger initialization marker is invalid.")
        try:
            with self._connection() as db:
                if existed:
                    self._migrate_schema(db)
                    self._validate_schema(db)
                else:
                    self._initialize(db)
                self._validate_data_integrity(db)
            if not existed:
                with self.marker_path.open("x", encoding="ascii", newline="\n") as marker:
                    marker.write(LEDGER_MARKER)
            elif marker_version != LEDGER_MARKER:
                # A crash between the SQLite schema commit and marker update is
                # recoverable: the next admitted startup validates v2, then
                # advances the marker. The reverse mismatch is never accepted
                # by the read-only verifier.
                temporary = self.marker_path.with_name(
                    self.marker_path.name + f".{uuid.uuid4().hex}.v2.tmp")
                with temporary.open("x", encoding="ascii", newline="\n") as marker:
                    marker.write(LEDGER_MARKER)
                    marker.flush()
                    os.fsync(marker.fileno())
                os.replace(temporary, self.marker_path)
        except (sqlite3.Error, OSError, EvaluationSafetyError) as exc:
            raise EvaluationSafetyError("Generation ledger is unavailable or inconsistent; evaluation is blocked.") from exc

    def _connect(self):
        db = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        return db

    @contextmanager
    def _connection(self):
        db = self._connect()
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def _initialize(db):
        db.executescript("""
            CREATE TABLE runs (
              run_id TEXT PRIMARY KEY, dataset_sha256 TEXT NOT NULL,
              model_name TEXT NOT NULL, model_digest TEXT NOT NULL,
              document_id TEXT NOT NULL, case_ids_json TEXT NOT NULL,
              max_attempts INTEGER NOT NULL CHECK(max_attempts=8),
              state TEXT NOT NULL CHECK(state IN ('ACTIVE','COMPLETED','ABORTED')),
              created_at REAL NOT NULL
            );
            CREATE TABLE cases (
              run_id TEXT NOT NULL REFERENCES runs(run_id), case_id TEXT NOT NULL,
              request_id TEXT NOT NULL UNIQUE, state TEXT NOT NULL
                CHECK(state IN ('STARTED','COMPLETED','ERROR')),
              started_at REAL NOT NULL, finished_at REAL, capture_sha256 TEXT,
              PRIMARY KEY(run_id,case_id)
            );
            CREATE TABLE dispatches (
              attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
              run_id TEXT NOT NULL, case_id TEXT NOT NULL, attempt_no INTEGER NOT NULL,
              state TEXT NOT NULL CHECK(state IN ('RESERVED','COMPLETED','ERROR')),
              reserved_at REAL NOT NULL, finished_at REAL, error_type TEXT,
              UNIQUE(run_id,case_id),
              FOREIGN KEY(run_id,case_id) REFERENCES cases(run_id,case_id)
            );
            CREATE INDEX dispatches_run_idx ON dispatches(run_id,attempt_no);
            PRAGMA user_version=2;
        """)

    @staticmethod
    def _migrate_schema(db):
        """Upgrade v1 ledgers without resetting their run/case/budget rows."""
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 1:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"runs", "cases", "dispatches"}.issubset(tables):
                raise EvaluationSafetyError("Existing generation ledger has an incomplete v1 schema.")
            columns = {row[1] for row in db.execute("PRAGMA table_info(cases)")}
            if "capture_sha256" in columns:
                raise EvaluationSafetyError("Ledger schema version and capture receipt column disagree.")
            try:
                db.execute("BEGIN IMMEDIATE")
                db.execute("ALTER TABLE cases ADD COLUMN capture_sha256 TEXT")
                db.execute("PRAGMA user_version=2")
                db.commit()
            except sqlite3.Error:
                db.rollback()
                raise
        elif version != LEDGER_SCHEMA_VERSION:
            raise EvaluationSafetyError("Existing generation ledger has an unsupported schema version.")

    @staticmethod
    def _validate_schema(db):
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        columns = {row[1] for row in db.execute("PRAGMA table_info(cases)")}
        if (not {"runs", "cases", "dispatches"}.issubset(tables)
                or db.execute("PRAGMA user_version").fetchone()[0] != LEDGER_SCHEMA_VERSION
                or "capture_sha256" not in columns):
            raise EvaluationSafetyError("Existing generation ledger has an unknown schema.")

    @staticmethod
    def _check_integrity(db):
        result = db.execute("PRAGMA quick_check").fetchone()
        if not result or result[0] != "ok":
            raise EvaluationSafetyError("Generation ledger integrity check failed.")
        # A reservation without terminal state remains charged after a crash.

    @classmethod
    def _validate_data_integrity(cls, db):
        cls._check_integrity(db)
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise EvaluationSafetyError("Generation ledger foreign-key integrity failed.")
        for run in db.execute("SELECT run_id,dataset_sha256,model_name,model_digest,document_id,case_ids_json,max_attempts FROM runs"):
            try:
                ids = json.loads(run[5])
            except (TypeError, json.JSONDecodeError) as exc:
                raise EvaluationSafetyError("Run case manifest is malformed.") from exc
            if (run[1] != DATASET_SHA256 or run[2] != PINNED_MODEL_NAME
                    or run[3] != PINNED_MODEL_DIGEST or run[4] != PINNED_DOCUMENT_ID
                    or run[6] != MAX_GENERATION_ATTEMPTS or not isinstance(ids, list)
                    or len(ids) != 8 or set(ids) != FROZEN_CASE_IDS):
                raise EvaluationSafetyError("Run metadata differs from the frozen evaluation plan.")
            stored_cases = {row[0] for row in db.execute("SELECT case_id FROM cases WHERE run_id=?", (run[0],))}
            if not stored_cases.issubset(FROZEN_CASE_IDS):
                raise EvaluationSafetyError("Ledger contains a case outside the frozen allowlist.")
            attempts = [row[0] for row in db.execute(
                "SELECT attempt_no FROM dispatches WHERE run_id=? ORDER BY attempt_no", (run[0],))]
            if len(attempts) > MAX_GENERATION_ATTEMPTS or attempts != list(range(1, len(attempts) + 1)):
                raise EvaluationSafetyError("Generation dispatch attempt sequence is inconsistent.")
        for state, capture_sha256 in db.execute("SELECT state,capture_sha256 FROM cases"):
            if capture_sha256 is not None and (state != "COMPLETED" or not _SHA256_RE.fullmatch(capture_sha256)):
                raise EvaluationSafetyError("Case capture completion receipt is malformed or not successful.")

    def create_run(self, *, run_id: str, dataset_sha256: str, model_name: str,
                   model_digest: str, document_id: str, case_ids: Iterable[str]):
        try:
            with self.phase_b_admission.authorized_operation():
                return self._create_run_admitted(run_id=run_id, dataset_sha256=dataset_sha256,
                    model_name=model_name, model_digest=model_digest, document_id=document_id,
                    case_ids=case_ids)
        except PermissionError as exc:
            raise EvaluationSafetyError("Phase B admission is unavailable; no new ledger run was created.") from exc

    def _create_run_admitted(self, *, run_id: str, dataset_sha256: str, model_name: str,
                   model_digest: str, document_id: str, case_ids: Iterable[str]):
        ids = tuple(case_ids)
        if (not isinstance(run_id, str) or len(run_id) != 32
                or any(c not in "0123456789abcdef" for c in run_id)
                or not dataset_sha256 or not model_name
                or not model_digest or not document_id or len(ids) != 8 or len(set(ids)) != 8):
            raise EvaluationSafetyError("Run metadata does not match the frozen eight-case plan.")
        try:
            with self._connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self._validate_data_integrity(db)
                db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,'ACTIVE',?)",
                    (run_id, dataset_sha256, model_name, model_digest, document_id,
                     json.dumps(ids, separators=(",", ":")), self.max_attempts, time.time()))
                db.commit()
        except sqlite3.IntegrityError as exc:
            raise EvaluationSafetyError("Run ID already exists; the budget cannot be reset or reused.") from exc
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Could not durably create the evaluation run.") from exc

    def begin_case(self, *, run_id: str, case_id: str, request_id: str):
        try:
            with self.phase_b_admission.authorized_operation():
                return self._begin_case_admitted(run_id=run_id, case_id=case_id, request_id=request_id)
        except PermissionError as exc:
            raise EvaluationSafetyError("Phase B admission is unavailable; no new ledger case was created.") from exc

    def _begin_case_admitted(self, *, run_id: str, case_id: str, request_id: str):
        try:
            with self._connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self._validate_data_integrity(db)
                run = db.execute("SELECT case_ids_json,state FROM runs WHERE run_id=?", (run_id,)).fetchone()
                if not run or run[1] != "ACTIVE" or case_id not in json.loads(run[0]):
                    raise EvaluationSafetyError("Case is outside an active authorized run.")
                db.execute("INSERT INTO cases(run_id,case_id,request_id,state,started_at,finished_at,capture_sha256) "
                           "VALUES (?,?,?,'STARTED',?,NULL,NULL)",
                           (run_id, case_id, request_id, time.time()))
                db.commit()
        except sqlite3.IntegrityError as exc:
            raise EvaluationSafetyError("Duplicate case or request submission is blocked.") from exc
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Could not persist case-start state.") from exc

    def finish_case(self, *, run_id: str, case_id: str, success: bool,
                    capture_sha256: str | None = None):
        if success and (not isinstance(capture_sha256, str) or not _SHA256_RE.fullmatch(capture_sha256)):
            raise EvaluationSafetyError("Successful case completion requires a capture SHA-256 receipt.")
        if not success and capture_sha256 is not None:
            raise EvaluationSafetyError("Failed case completion cannot carry a capture receipt.")
        state = "COMPLETED" if success else "ERROR"
        try:
            with self._connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self._validate_data_integrity(db)
                changed = db.execute("UPDATE cases SET state=?,finished_at=?,capture_sha256=? WHERE run_id=? AND case_id=? AND state='STARTED'",
                                     (state, time.time(), capture_sha256, run_id, case_id)).rowcount
                if changed != 1:
                    raise EvaluationSafetyError("Case terminal state could not be established.")
                db.commit()
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Could not persist case terminal state.") from exc

    def reserve(self, *, run_id: str, case_id: str, request_id: str) -> DispatchReservation:
        """Reserve one irreversible attempt before the generation transport POST."""
        try:
            with self.phase_b_admission.authorized_operation():
                return self._reserve_admitted(run_id=run_id, case_id=case_id, request_id=request_id)
        except PermissionError as exc:
            raise EvaluationSafetyError("Phase B admission is unavailable; no generation attempt was reserved.") from exc

    def _reserve_admitted(self, *, run_id: str, case_id: str, request_id: str) -> DispatchReservation:
        try:
            with self._connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self._validate_data_integrity(db)
                row = db.execute("SELECT max_attempts,state FROM runs WHERE run_id=?", (run_id,)).fetchone()
                case = db.execute("SELECT request_id,state FROM cases WHERE run_id=? AND case_id=?", (run_id, case_id)).fetchone()
                if not row or row[1] != "ACTIVE" or not case or case != (request_id, "STARTED"):
                    raise EvaluationSafetyError("Generation dispatch is not authorized for this active case.")
                count = db.execute("SELECT COUNT(*) FROM dispatches WHERE run_id=?", (run_id,)).fetchone()[0]
                if count >= row[0]:
                    raise EvaluationSafetyError("Eight-attempt generation budget is exhausted.")
                attempt = count + 1
                cur = db.execute("INSERT INTO dispatches(run_id,case_id,attempt_no,state,reserved_at) VALUES (?,?,?,'RESERVED',?)",
                                 (run_id, case_id, attempt, time.time()))
                db.commit()
                return DispatchReservation(run_id, case_id, attempt)
        except sqlite3.IntegrityError as exc:
            raise EvaluationSafetyError("Duplicate generation reservation is blocked.") from exc
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Generation budget integrity could not be established.") from exc

    def finish_dispatch(self, reservation: DispatchReservation, *, error_type: str | None = None):
        terminal = "ERROR" if error_type else "COMPLETED"
        try:
            with self._connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self._validate_data_integrity(db)
                changed = db.execute("UPDATE dispatches SET state=?,finished_at=?,error_type=? WHERE run_id=? AND case_id=? AND attempt_no=? AND state='RESERVED'",
                    (terminal, time.time(), error_type[:80] if error_type else None,
                     reservation.run_id, reservation.case_id, reservation.attempt_no)).rowcount
                if changed != 1:
                    raise EvaluationSafetyError("Dispatch reservation terminal state is inconsistent.")
                db.commit()
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Could not persist generation dispatch outcome.") from exc

    def close_run(self, run_id: str, *, completed: bool):
        state = "COMPLETED" if completed else "ABORTED"
        try:
            with self._connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self._validate_data_integrity(db)
                if completed:
                    rows = db.execute("SELECT COUNT(*),SUM(CASE WHEN state='COMPLETED' THEN 1 ELSE 0 END) FROM cases WHERE run_id=?",
                                      (run_id,)).fetchone()
                    if rows != (8, 8):
                        raise EvaluationSafetyError("A run cannot complete before all eight cases are durably complete.")
                changed = db.execute("UPDATE runs SET state=? WHERE run_id=? AND state='ACTIVE'", (state, run_id)).rowcount
                if changed != 1:
                    raise EvaluationSafetyError("Run state is missing or already terminal.")
                db.commit()
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Could not persist evaluation run closure.") from exc

    def summary(self, run_id: str) -> dict:
        try:
            with self._connection() as db:
                self._validate_data_integrity(db)
                run = db.execute("SELECT dataset_sha256,model_name,model_digest,document_id,max_attempts,state FROM runs WHERE run_id=?", (run_id,)).fetchone()
                if not run:
                    raise EvaluationSafetyError("Run is absent from the durable ledger.")
                dispatches = db.execute("SELECT COUNT(*) FROM dispatches WHERE run_id=?", (run_id,)).fetchone()[0]
                cases = db.execute("SELECT COUNT(*) FROM cases WHERE run_id=?", (run_id,)).fetchone()[0]
                return {"dataset_sha256": run[0], "model_name": run[1], "model_digest": run[2],
                        "document_id": run[3], "max_attempts": run[4], "state": run[5],
                        "dispatch_attempts": dispatches, "cases_started": cases}
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Could not read generation ledger summary.") from exc

    def case_dispatch_snapshot(self, *, run_id: str, case_id: str, request_id: str) -> dict:
        """Read the durable per-case request and dispatch state without secrets."""
        try:
            with self._connection() as db:
                self._validate_data_integrity(db)
                case = db.execute(
                    "SELECT request_id,state FROM cases WHERE run_id=? AND case_id=?",
                    (run_id, case_id)).fetchone()
                if case is None or case[0] != request_id:
                    raise EvaluationSafetyError("Case/request identity is absent or mismatched in the budget ledger.")
                rows = db.execute(
                    "SELECT attempt_no,state,error_type FROM dispatches WHERE run_id=? AND case_id=?",
                    (run_id, case_id)).fetchall()
                if len(rows) > 1:
                    raise EvaluationSafetyError("More than one dispatch is recorded for a frozen case.")
                if rows:
                    attempt_no, state, error_type = rows[0]
                    return {"status": "VERIFIED", "run_id": run_id, "case_id": case_id,
                        "request_id": request_id, "request_state": case[1],
                        "dispatch_attempt_count": 1, "attempt_no": attempt_no,
                        "dispatch_state": state, "dispatch_error_type": error_type,
                        "run_attempt_limit": MAX_GENERATION_ATTEMPTS}
                return {"status": "VERIFIED", "run_id": run_id, "case_id": case_id,
                    "request_id": request_id, "request_state": case[1],
                    "dispatch_attempt_count": 0, "attempt_no": None,
                    "dispatch_state": "NOT_RESERVED", "dispatch_error_type": None,
                    "run_attempt_limit": MAX_GENERATION_ATTEMPTS}
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Could not read per-case generation budget state.") from exc

    @classmethod
    def verify_capture_completion(cls, ledger_path: str | Path, *, run_id: str,
                                  case_id: str, request_id: str,
                                  capture_path: str | Path) -> dict:
        """Read-only proof that this exact capture completed successfully.

        Completion is bound to the exact closed capture bytes by SHA-256 in the
        same durable transaction that changes the case to COMPLETED. ERROR,
        STARTED, legacy-completed-without-receipt, missing, and modified files
        are unscoreable.
        """
        ledger = Path(ledger_path).expanduser()
        marker = ledger.with_suffix(ledger.suffix + ".initialized")
        capture = Path(capture_path)
        if (ledger.is_symlink() or marker.is_symlink() or capture.is_symlink()
                or not ledger.is_file() or not marker.is_file() or not capture.is_file()):
            raise EvaluationSafetyError("Completion evidence requires regular ledger, marker, and capture files.")
        if marker.read_text(encoding="ascii") != LEDGER_MARKER:
            raise EvaluationSafetyError("Completion ledger marker is missing or not current.")
        uri = ledger.resolve().as_uri() + "?mode=ro"
        try:
            db = sqlite3.connect(uri, uri=True, timeout=5)
            try:
                cls._validate_schema(db)
                cls._validate_data_integrity(db)
                row = db.execute("SELECT case_id,state,capture_sha256 FROM cases WHERE run_id=? AND request_id=?",
                                 (run_id, request_id)).fetchone()
            finally:
                db.close()
        except sqlite3.Error as exc:
            raise EvaluationSafetyError("Completion ledger could not be verified read-only.") from exc
        if row is None or row[0] != case_id or row[1] != "COMPLETED" or not _SHA256_RE.fullmatch(row[2] or ""):
            raise EvaluationSafetyError("No successful durable completion is bound to this request and case.")
        digest = hashlib.sha256()
        try:
            with capture.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            raise EvaluationSafetyError("Completed capture cannot be read for integrity verification.") from exc
        actual = digest.hexdigest()
        if actual != row[2]:
            raise EvaluationSafetyError("Capture bytes do not match the durable successful-completion receipt.")
        return {"run_id": run_id, "case_id": case_id, "request_id": request_id,
                "capture_sha256": actual, "state": row[1]}


class EvaluationRunRegistry:
    """In-memory run authority bound to the desktop's existing approval registry."""

    def __init__(self, budget: PersistentGenerationBudget, approval_registry, *,
                 dataset_sha256: str, case_ids: Iterable[str], case_questions: dict[str, str], model_name: str,
                 model_digest: str, document_id: str):
        self.budget = budget
        self.phase_b_admission = budget.phase_b_admission
        self.approvals = approval_registry
        self.dataset_sha256 = dataset_sha256
        self.case_ids = frozenset(case_ids)
        self.case_questions = dict(case_questions)
        self.model_name = model_name
        self.model_digest = model_digest
        self.document_id = document_id
        if (len(self.case_ids) != 8 or self.dataset_sha256 != DATASET_SHA256
                or self.model_name != PINNED_MODEL_NAME or self.model_digest != PINNED_MODEL_DIGEST
                or self.case_ids != FROZEN_CASE_IDS or len(self.case_questions) != 8
                or set(self.case_questions) != FROZEN_CASE_IDS or self.document_id != PINNED_DOCUMENT_ID):
            raise EvaluationSafetyError("Run registry does not match the frozen dataset, model, or document plan.")
        self._runs: dict[str, dict] = {}
        self._lock = threading.RLock()

    def create_authorized_run(self, *, run_id: str, session_id: str,
                              approval_token: str | None):
        try:
            def create_admitted_run():
                with self.phase_b_admission.authorized_operation():
                    self.budget.create_run(run_id=run_id, dataset_sha256=self.dataset_sha256,
                        model_name=self.model_name, model_digest=self.model_digest,
                        document_id=self.document_id, case_ids=sorted(self.case_ids))
                    with self._lock:
                        self._runs[run_id] = {"session_id": session_id, "document_id": self.document_id,
                            "model_name": self.model_name, "model_digest": self.model_digest,
                            "active": True}
            allowed, _ = self.approvals.run_if_allowed(
                session_id, approval_token, model_name=self.model_name,
                operation=create_admitted_run)
            if not allowed:
                raise EvaluationSafetyError("A valid desktop-created model grant is required before run creation.")
        except PermissionError as exc:
            raise EvaluationSafetyError("Phase B admission is unavailable; no authorized run was created.") from exc

    def is_evaluation_session(self, session_id: str) -> bool:
        with self._lock:
            return any(run["active"] and run["session_id"] == session_id
                       for run in self._runs.values())

    def begin_request(self, *, run_id: str, case_id: str, request_id: str,
                      session_id: str, approval_token: str | None,
                      document_id: str, model_name: str, question: str):
        try:
            def begin_admitted_case():
                with self.phase_b_admission.authorized_operation():
                    with self._lock:
                        run = self._runs.get(run_id)
                        if (not run or not run["active"] or case_id not in self.case_ids
                                or run["session_id"] != session_id or run["document_id"] != document_id
                                or run["model_name"] != model_name
                                or self.case_questions.get(case_id) != question):
                            raise EvaluationSafetyError("Evaluation request lacks a current run-scoped desktop grant.")
                    self.budget.begin_case(run_id=run_id, case_id=case_id, request_id=request_id)
            allowed, _ = self.approvals.run_if_allowed(
                session_id, approval_token, model_name=model_name,
                operation=begin_admitted_case)
            if not allowed:
                raise EvaluationSafetyError("Evaluation request lacks a current run-scoped desktop grant.")
        except PermissionError as exc:
            raise EvaluationSafetyError("Phase B admission is unavailable; no new case was started.") from exc

    def reserve_generation(self, *, run_id: str, case_id: str, request_id: str):
        try:
            with self.phase_b_admission.authorized_operation():
                with self._lock:
                    run = self._runs.get(run_id)
                    if not run or not run["active"]:
                        raise EvaluationSafetyError("Evaluation run is inactive or expired.")
                return self.budget.reserve(run_id=run_id, case_id=case_id, request_id=request_id)
        except PermissionError as exc:
            raise EvaluationSafetyError("Phase B admission is unavailable; no generation attempt was reserved.") from exc

    def finish_generation(self, reservation, *, error_type: str | None = None):
        self.budget.finish_dispatch(reservation, error_type=error_type)

    def finish_request(self, *, run_id: str, case_id: str, success: bool,
                       capture_sha256: str | None = None):
        self.budget.finish_case(run_id=run_id, case_id=case_id, success=success,
                                capture_sha256=capture_sha256)

    def case_dispatch_snapshot(self, *, run_id: str, case_id: str, request_id: str) -> dict:
        if case_id not in self.case_ids:
            raise EvaluationSafetyError("Case is outside the frozen evaluation allowlist.")
        return self.budget.case_dispatch_snapshot(run_id=run_id, case_id=case_id,
                                                  request_id=request_id)

    def revoke(self, run_id: str):
        with self._lock:
            run = self._runs.pop(run_id, None)
        if run:
            self.approvals.revoke(run["session_id"])
            self.budget.close_run(run_id, completed=False)

    def complete(self, run_id: str):
        with self._lock:
            run = self._runs.pop(run_id, None)
        if run:
            self.approvals.revoke(run["session_id"])
            self.budget.close_run(run_id, completed=True)
