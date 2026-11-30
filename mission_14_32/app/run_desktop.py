from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import threading
import time
import tkinter as tk

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(REPO) not in os.sys.path:
    os.sys.path.insert(0, str(REPO))

from mission_14_32.backend.api import create_app
from mission_14_32.app.ui import GroundedAIDesktop
from mission_14_32.core.config import InferenceSettings


def _run_server(server, listener, failures):
    try:
        server.run(sockets=[listener])
    except Exception as exc:
        failures.append(exc)


def wait_for_backend_startup(server, worker, app_state, failures, *,
                             timeout_seconds: float = 30.0,
                             poll_interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        if server.started:
            return
        startup_error = app_state.get("startup_error")
        if startup_error:
            raise RuntimeError(f"Local API lifespan failed: {startup_error}")
        if failures:
            error = failures[0]
            raise RuntimeError(f"Local API thread failed: {type(error).__name__}: {error}") from error
        if not worker.is_alive():
            raise RuntimeError("Local API exited before reporting readiness; inspect the lifespan error above.")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Local API did not report readiness within {timeout_seconds:g} seconds.")
        time.sleep(poll_interval)


def main() -> int:
    os.environ["KRITH_NETWORK_POLICY"] = "PDF_ONLY"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("KRITH_M1432_DATA", str(Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Krith" / "Mission14_31"))
    settings = InferenceSettings.from_environment()
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
    listener.bind(("127.0.0.1", 8001)); listener.listen(128); listener.setblocking(False)
    api_app = create_app(settings=settings)
    app_state = api_app.state.mission14_32
    server = uvicorn.Server(uvicorn.Config(api_app, host="127.0.0.1", port=8001,
                                            log_level="warning", access_log=False))
    failures = []
    worker = threading.Thread(target=_run_server, args=(server, listener, failures), daemon=True)
    worker.start()
    root = None
    try:
        wait_for_backend_startup(server, worker, app_state, failures)
        root = tk.Tk()
        GroundedAIDesktop(root, settings=settings, approval_authority=api_app.state.approvals,
                          evaluation_run_registry=api_app.state.evaluation_runs)
        root.mainloop()
    finally:
        server.should_exit = True
        worker.join(timeout=30)
        listener.close()
        if worker.is_alive():
            raise RuntimeError("Local API did not stop cleanly.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Mission 14.32 startup failed safely: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)

