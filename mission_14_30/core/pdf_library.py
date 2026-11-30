"""Persistent, document-scoped PDF import and local retrieval.

The production components are loaded lazily from the unchanged Mission 14.10
isolated application. Tests inject deterministic components and never load
embedding/reranker models.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import ctypes
import re
import shutil
import sys
import tempfile
import threading
from typing import Callable

import numpy as np


_ID_RE = re.compile(r"^[0-9a-f]{20}$")
_SCHEMA = 1


@dataclass(frozen=True)
class PDFLimits:
    max_bytes: int = 25 * 1024 * 1024
    max_pages: int = 500
    chunk_size: int = 500
    overlap: int = 100
    max_extracted_chars: int = 10_000_000
    max_chunks: int = 25_000


@dataclass
class Components:
    inspect_pdf: Callable
    extract_pdf: Callable
    chunk_documents: Callable
    embed_chunks: Callable
    build_index: Callable
    retriever_factory: Callable
    rerank: Callable


@dataclass
class DocumentRecord:
    document_id: str
    metadata: dict
    chunks: list[dict]
    retriever: object
    index: object


class PDFImportError(ValueError):
    pass


def load_local_components() -> Components:
    """Use the pinned local M14.10 components; imports do not resolve models remotely."""
    app_root = (Path(__file__).resolve().parents[2] / "mission_14_10" / "isolated_app").resolve()
    if str(app_root) not in sys.path:
        sys.path.insert(0, str(app_root))
    import pymupdf
    from ingestion.loader import load_pdf
    from ingestion.chunker import chunk_documents
    from ingestion.embedder import embed_chunks
    from ingestion.vector_store import build_vector_index
    from ingestion.hybrid_retriever import HybridRetriever

    def inspect(path: Path) -> tuple[int, bool]:
        try:
            with pymupdf.open(path) as pdf:
                return len(pdf), bool(pdf.is_encrypted)
        except Exception as exc:
            raise PDFImportError("PDF could not be parsed safely.") from exc

    # Import lazily at first query. The pinned reranker module validates its local
    # snapshot and never resolves a remote model identifier.
    def rerank(question: str, chunks: list[dict], top_k: int = 7) -> list[dict]:
        from reranker import rerank_chunks
        return rerank_chunks(question, chunks, top_k=top_k)

    return Components(inspect, lambda path: load_pdf(str(path)), chunk_documents,
                      embed_chunks, build_vector_index,
                      lambda index, chunks: HybridRetriever(index, chunks), rerank)


class PDFLibrary:
    def __init__(self, storage_root: str | Path, *, components: Components,
                 limits: PDFLimits = PDFLimits()):
        self.root = Path(storage_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.limits = limits
        self.components = components
        self._records: dict[str, DocumentRecord] = {}
        self._lock = threading.RLock()
        self._load_existing()

    @staticmethod
    def _sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _durable_write(path: Path, data: bytes) -> None:
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _publish_directory(stage: Path, final_dir: Path) -> None:
        if os.name == "nt":
            flags = 0x8  # MOVEFILE_WRITE_THROUGH; never replace an existing document directory
            ok = ctypes.windll.kernel32.MoveFileExW(str(stage), str(final_dir), flags)
            if not ok:
                code = ctypes.get_last_error()
                if code in {80, 183}:
                    raise FileExistsError(code, "Document directory already exists", str(final_dir))
                raise OSError(code, "Atomic document publication failed")
        else:
            os.rename(stage, final_dir)
            fd = os.open(final_dir.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _check_bytes(self, data: bytes, filename: str) -> str:
        if not isinstance(data, bytes) or not data:
            raise PDFImportError("Selected file is empty.")
        if len(data) > self.limits.max_bytes:
            raise PDFImportError("PDF exceeds the configured file-size limit.")
        if (not isinstance(filename, str) or not filename.strip() or Path(filename).name != filename
                or "/" in filename or "\\" in filename or "\x00" in filename or ":" in filename):
            raise PDFImportError("Invalid PDF filename.")
        if Path(filename).suffix.casefold() != ".pdf":
            raise PDFImportError("Only PDF documents are supported.")
        if not data.startswith(b"%PDF-"):
            raise PDFImportError("File content is not a PDF.")
        return self._sha(data)

    def import_bytes(self, data: bytes, filename: str) -> tuple[dict, bool]:
        file_hash = self._check_bytes(data, filename)
        document_id = file_hash[:20]
        with self._lock:
            if document_id in self._records:
                if self._records[document_id].metadata.get("sha256") != file_hash:
                    raise PDFImportError("Document ID collision detected; refusing to merge files.")
                return self._records[document_id].metadata.copy(), True
            final_dir = self.root / document_id
            if final_dir.exists():
                self._load_record(final_dir)
                if self._records[document_id].metadata.get("sha256") != file_hash:
                    raise PDFImportError("Document ID collision detected; refusing to merge files.")
                return self._records[document_id].metadata.copy(), True
            stage = Path(tempfile.mkdtemp(prefix=".import-", dir=self.root))
            try:
                source = stage / "source.pdf"
                self._durable_write(source, data)
                page_count, encrypted = self.components.inspect_pdf(source)
                if encrypted:
                    raise PDFImportError("Encrypted PDFs are not supported.")
                if page_count < 1 or page_count > self.limits.max_pages:
                    raise PDFImportError("PDF page count is outside configured limits.")
                pages = self.components.extract_pdf(source)
                if not pages:
                    raise PDFImportError("PDF has no extractable text; scanned PDFs are not supported yet.")
                if (not isinstance(pages,list) or any(not isinstance(page,dict) or not isinstance(page.get("text"),str) for page in pages)
                        or sum(len(page["text"]) for page in pages)>self.limits.max_extracted_chars):
                    raise PDFImportError("PDF extracted text exceeds configured processing limits.")
                chunks = self.components.chunk_documents(pages, chunk_size=self.limits.chunk_size,
                                                         overlap=self.limits.overlap)
                if not chunks or len(chunks)>self.limits.max_chunks:
                    raise PDFImportError("PDF extraction produced no indexable passages.")
                for chunk in chunks:
                    metadata = chunk.setdefault("metadata", {})
                    metadata.update({"document_id": document_id, "source": filename})
                    base = f"{document_id}:{metadata.get('page')}:{metadata.get('chunk_start')}:{metadata.get('chunk_end')}:{chunk['text']}"
                    metadata["chunk_id"] = hashlib.sha256(base.encode("utf-8")).hexdigest()[:24]
                embedded = self.components.embed_chunks(chunks)
                vectors = []
                safe_chunks = []
                for item in embedded:
                    vector = np.asarray(item.get("embedding"), dtype=np.float32)
                    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
                        raise PDFImportError("Embedding component returned invalid vectors.")
                    norm = float(np.linalg.norm(vector))
                    if not np.isclose(norm, 1.0, atol=1e-4):
                        raise PDFImportError("Embedding component returned non-normalized vectors.")
                    vectors.append(vector.tolist())
                    safe_chunks.append({"text": item["text"], "metadata": item["metadata"]})
                dimensions = len(vectors[0])
                if any(len(vector) != dimensions for vector in vectors):
                    raise PDFImportError("Embedding dimensions are inconsistent.")
                chunk_payload = json.dumps({"schema": _SCHEMA, "dimensions": dimensions,
                                            "vectors": vectors, "chunks": safe_chunks},
                                           ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                metadata = {"schema": _SCHEMA, "document_id": document_id, "file_name": filename,
                            "sha256": file_hash, "size_bytes": len(data), "page_count": page_count,
                            "chunk_count": len(safe_chunks), "indexed": True}
                metadata_bytes = json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode("utf-8")
                self._durable_write(stage / "chunks.json", chunk_payload)
                self._durable_write(stage / "metadata.json", metadata_bytes)
                manifest = {"schema": _SCHEMA, "files": {
                    "source.pdf": self._sha(data), "chunks.json": self._sha(chunk_payload),
                    "metadata.json": self._sha(metadata_bytes)}}
                self._durable_write(stage / "manifest.json", json.dumps(manifest, sort_keys=True).encode("utf-8"))
                record = self._build_record(metadata, safe_chunks, vectors)
                try:
                    self._publish_directory(stage, final_dir)
                except FileExistsError:
                    shutil.rmtree(stage, ignore_errors=True)
                    self._load_record(final_dir)
                    if self._records[document_id].metadata.get("sha256") != file_hash:
                        raise PDFImportError("Document ID collision detected; refusing to merge files.")
                    return self._records[document_id].metadata.copy(), True
                self._records[document_id] = record
                return metadata.copy(), False
            except Exception:
                if stage.exists():
                    shutil.rmtree(stage, ignore_errors=True)
                raise

    def _load_record(self, directory: Path) -> None:
        if directory.is_symlink() or directory.resolve().parent != self.root:
            raise PDFImportError("Document storage path is invalid.")
        try:
            manifest_path=directory/"manifest.json"
            if manifest_path.is_symlink() or manifest_path.resolve().parent!=directory.resolve():
                raise PDFImportError("Stored document manifest path is unsafe.")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            required_files = {"source.pdf", "chunks.json", "metadata.json"}
            if manifest.get("schema") != _SCHEMA or set(manifest.get("files", {})) != required_files:
                raise PDFImportError("Stored document manifest is invalid.")
            for name, digest in manifest["files"].items():
                path = directory / name
                if path.is_symlink() or path.resolve().parent != directory.resolve():
                    raise PDFImportError("Stored document contains an unsafe path.")
                max_size=(self.limits.max_bytes if name=="source.pdf" else 256*1024*1024 if name=="chunks.json" else 1024*1024 if name=="metadata.json" else 16*1024)
                if path.stat().st_size>max_size:
                    raise PDFImportError("Stored document artifact exceeds configured recovery limits.")
                if (not isinstance(digest, str) or len(digest)!=64
                        or not all(char in "0123456789abcdef" for char in digest)):
                    raise PDFImportError("Stored document hash manifest is invalid.")
                if self._sha(path.read_bytes()) != digest:
                    raise PDFImportError("Stored document integrity check failed.")
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            payload = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
            if (metadata.get("schema") != _SCHEMA or payload.get("schema") != _SCHEMA
                    or metadata.get("document_id") != directory.name
                    or not _ID_RE.fullmatch(directory.name)
                    or not isinstance(metadata.get("sha256"),str)
                    or not re.fullmatch(r"[0-9a-f]{64}",metadata["sha256"])
                    or directory.name != metadata["sha256"][:20]
                    or not isinstance(payload.get("dimensions"),int)
                    or isinstance(payload.get("dimensions"),bool)
                    or payload["dimensions"]<=0):
                raise PDFImportError("Stored document metadata is invalid.")
            if (not isinstance(payload.get("chunks"),list) or not isinstance(payload.get("vectors"),list)
                    or len(payload["chunks"])>self.limits.max_chunks):
                raise PDFImportError("Stored document exceeds configured recovery limits.")
            if self._sha((directory / "source.pdf").read_bytes()) != metadata.get("sha256"):
                raise PDFImportError("Stored source PDF hash does not match metadata.")
            if not payload["vectors"] or payload["dimensions"]!=len(payload["vectors"][0]):
                raise PDFImportError("Stored vector dimensions do not match metadata.")
            record = self._build_record(metadata, payload["chunks"], payload["vectors"])
            self._records[record.document_id] = record
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise PDFImportError("Stored document could not be recovered safely.") from exc

    def _build_record(self, metadata: dict, chunks: list[dict], vectors: list[list[float]]) -> DocumentRecord:
        if len(chunks) != len(vectors) or len(chunks) != metadata.get("chunk_count") or not chunks:
            raise PDFImportError("Stored document chunk/vector counts are inconsistent.")
        embedded = []
        dimensions = len(vectors[0]) if vectors and isinstance(vectors[0], list) else 0
        if dimensions == 0:
            raise PDFImportError("Stored embedding dimensions are invalid.")
        for chunk, vector in zip(chunks, vectors):
            vector = np.asarray(vector, dtype=np.float32)
            if (vector.ndim != 1 or vector.size != dimensions or not np.isfinite(vector).all()
                    or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4)):
                raise PDFImportError("Stored embedding vector is invalid.")
            if (not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str)
                    or not chunk["text"].strip() or not isinstance(chunk.get("metadata"), dict)
                    or chunk["metadata"].get("document_id") != metadata["document_id"]):
                raise PDFImportError("Stored chunk metadata is invalid.")
            embedded.append({**chunk, "embedding": vector})
        index = self.components.build_index(embedded)
        retriever = self.components.retriever_factory(index, embedded)
        return DocumentRecord(metadata["document_id"], metadata, embedded, retriever, index)

    def _load_existing(self) -> None:
        for directory in self.root.iterdir():
            if directory.is_dir() and directory.name.startswith(".import-") and not directory.is_symlink():
                # A crash before publication leaves only a private staging directory.
                if directory.resolve().parent == self.root:
                    shutil.rmtree(directory)
                continue
            if directory.is_dir() and _ID_RE.fullmatch(directory.name):
                self._load_record(directory)

    def list_documents(self) -> list[dict]:
        with self._lock:
            return [record.metadata.copy() for record in sorted(self._records.values(), key=lambda r: r.metadata["file_name"].casefold())]

    def query(self, document_id: str, question: str, *, rerank: bool = True,
              diagnostic_callback: Callable[[str, dict], None] | None = None) -> list[dict]:
        if not _ID_RE.fullmatch(document_id):
            raise KeyError("Unknown document.")
        with self._lock:
            record = self._records.get(document_id)
        if record is None:
            raise KeyError("Unknown document.")
        retrieval_options = {"top_k": 30, "candidate_k": 30, "rrf_k": 60,
            "dense_weight": 1.0, "bm25_weight": 2.0}
        if diagnostic_callback is not None:
            retrieval_options["diagnostic_callback"] = diagnostic_callback
        candidates = record.retriever.retrieve(question, **retrieval_options)
        if any((item.get("metadata") or {}).get("document_id") != document_id for item in candidates):
            if diagnostic_callback is not None:
                diagnostic_callback("retrieval_diagnostics", {"stage": "rrf", "status": "ERROR",
                    "candidate_count": 0, "candidates": [], "error_type": "PDFImportError",
                    "reason_code": "CROSS_DOCUMENT_CANDIDATE"})
            raise PDFImportError("Retriever returned evidence outside the selected document.")
        try:
            if rerank:
                results=self.components.rerank(question, candidates, top_k=7)
            else:
                results=candidates[:7]
        except Exception as exc:
            if diagnostic_callback is not None:
                diagnostic_callback("retrieval_diagnostics", {"stage": "reranker", "status": "ERROR",
                    "candidate_count": len(candidates), "candidates": [], "error_type": type(exc).__name__})
            raise
        if any((item.get("metadata") or {}).get("document_id") != document_id for item in results):
            if diagnostic_callback is not None:
                diagnostic_callback("retrieval_diagnostics", {"stage": "reranker", "status": "ERROR",
                    "candidate_count": 0, "candidates": [], "error_type": "PDFImportError",
                    "reason_code": "CROSS_DOCUMENT_RESULT"})
            raise PDFImportError("Reranker returned evidence outside the selected document.")
        if diagnostic_callback is not None:
            reranked = []
            for rank, item in enumerate(results, start=1):
                metadata = item.get("metadata") or {}
                score = item.get("rerank_score")
                reranked.append({"rank": rank, "chunk_id": metadata.get("chunk_id"),
                    "page": metadata.get("page"),
                    "score": float(score) if isinstance(score, (int, float)) else None})
            diagnostic_callback("retrieval_diagnostics", {"stage": "reranker", "status": "OK",
                "candidate_count": len(results), "candidates": reranked,
                "input_candidate_count": len(candidates), "top_k": 7 if rerank else None})
        return results

    def remove(self, document_id: str) -> bool:
        if not _ID_RE.fullmatch(document_id):
            return False
        with self._lock:
            path = self.root / document_id
            if path.is_symlink() or path.resolve().parent != self.root or document_id not in self._records:
                return False
            shutil.rmtree(path)
            del self._records[document_id]
            return True
