"""Read-only location and recovery helpers for the existing M14.31 PDF library."""
from __future__ import annotations

import os
from pathlib import Path
import re
import threading
from typing import Mapping

from mission_14_30.core.pdf_library import PDFImportError, PDFLibrary, PDFLimits, load_local_components

_DOCUMENT_ID = re.compile(r"^[0-9a-f]{20}$")


def document_store_path(environ: Mapping[str, str] | None = None) -> Path:
    """Resolve M14.32's document store without creating or modifying it.

    KRITH_M1432_DATA keeps its existing meaning as the parent data directory.
    With no override, reuse the existing M14.31 library instead of silently
    pointing at a new empty Mission14_32 store.
    """
    env = os.environ if environ is None else environ
    configured = env.get("KRITH_M1432_DATA")
    if configured:
        return Path(configured).expanduser() / "documents"
    local = env.get("LOCALAPPDATA")
    if not local:
        local = str(Path.home() / "AppData" / "Local")
    return Path(local) / "Krith" / "Mission14_31" / "documents"


def load_document_library_read_only(
    root: str | Path,
    *,
    components=None,
    limits: PDFLimits = PDFLimits(),
) -> PDFLibrary:
    """Recover complete records in memory without mkdir, cleanup, import or deletion.

    M14.30's normal PDFLibrary constructor creates its root and removes stale
    private staging directories. This loader deliberately avoids that
    constructor and invokes only the existing validated, read-only record
    recovery routine. Rebuilt FAISS/BM25 objects live in memory; vectors are
    loaded from the persisted JSON and are not re-embedded.
    """
    path = Path(root).expanduser()
    if path.is_symlink():
        raise PDFImportError("Read-only document-store root cannot be a symlink.")
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(str(path))

    library = PDFLibrary.__new__(PDFLibrary)
    library.root = path
    library.limits = limits
    library.components = components or load_local_components()
    library._records = {}
    library._lock = threading.RLock()

    for entry in path.iterdir():
        if entry.is_symlink():
            raise PDFImportError("Read-only document store contains a symlink.")
        if not entry.is_dir():
            continue
        # Never delete or recover unpublished staging data in read-only mode.
        if entry.name.startswith(".import-"):
            continue
        if _DOCUMENT_ID.fullmatch(entry.name):
            library._load_record(entry)

    if not library._records:
        raise FileNotFoundError("No complete persisted PDF records were found in the configured store.")
    return library
