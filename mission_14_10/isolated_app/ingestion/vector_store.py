
from pathlib import Path
import hashlib
import hmac
import json
import pickle

import faiss
import numpy as np


TRUSTED_MANIFEST_PATH = Path(__file__).with_name(
    "trusted_vector_store_manifest.json"
)
# This pin is part of the trusted application source. Updating the vector
# artifacts requires a reviewed manifest update and a corresponding new pin.
TRUSTED_MANIFEST_SHA256 = (
    "de8bf75543582bd470a68342644b4f36aa484694b105024a1a04c32569c1416b"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_vector_store_integrity(
    directory: Path,
    index_path: Path,
    chunks_path: Path,
) -> None:
    """Verify a code-pinned manifest and artifact hashes before deserialization."""
    manifest_path = Path(TRUSTED_MANIFEST_PATH)
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("Trusted vector-store manifest is missing or unsafe.")

    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise RuntimeError("Trusted vector-store manifest cannot be read.") from exc
    if not hmac.compare_digest(
        hashlib.sha256(manifest_bytes).hexdigest(), TRUSTED_MANIFEST_SHA256
    ):
        raise RuntimeError("Trusted vector-store manifest integrity check failed.")

    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Trusted vector-store manifest is invalid.") from exc
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"schema_version", "artifacts"}
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("artifacts"), dict)
        or set(manifest["artifacts"]) != {"krith.faiss", "embedded_chunks.pkl"}
    ):
        raise RuntimeError("Trusted vector-store manifest has an invalid schema.")

    expected_directory = directory.resolve()
    for path, name in (
        (index_path, "krith.faiss"),
        (chunks_path, "embedded_chunks.pkl"),
    ):
        if (
            path.is_symlink()
            or not path.is_file()
            or path.resolve().parent != expected_directory
        ):
            raise RuntimeError("Vector-store artifact path is missing or unsafe.")
        expected_hash = manifest["artifacts"].get(name)
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or not all(character in "0123456789abcdef" for character in expected_hash)
            or not hmac.compare_digest(_sha256_file(path), expected_hash)
        ):
            raise RuntimeError("Vector-store artifact integrity check failed.")


def build_vector_index(embedded_chunks: list[dict]):
    """
    Build a FAISS inner-product index from normalized embeddings.
    """

    if not embedded_chunks:
        raise ValueError("No embedded chunks provided.")

    try:
        embeddings = np.asarray(
            [chunk["embedding"] for chunk in embedded_chunks],
            dtype=np.float32,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Invalid or inconsistent chunk embeddings."
        ) from exc

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be a two-dimensional matrix."
        )

    if embeddings.shape[1] == 0:
        raise ValueError("Embedding dimension cannot be zero.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    # Verify unit-length vectors for cosine similarity.
    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError(
            "Embeddings must be normalized before indexing."
        )

    dimensions = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimensions)
    index.add(embeddings)

    if index.ntotal != len(embedded_chunks):
        raise RuntimeError(
            "FAISS index size does not match the chunk count."
        )

    return index


def save_vector_store(
    index,
    embedded_chunks: list[dict],
    save_dir: str = "data/index",
):
    """
    Save the FAISS index and its associated chunks.
    """

    if index.ntotal != len(embedded_chunks):
        raise ValueError(
            "FAISS index size and chunk count do not match."
        )

    directory = Path(save_dir)
    directory.mkdir(parents=True, exist_ok=True)

    index_path = directory / "krith.faiss"
    chunks_path = directory / "embedded_chunks.pkl"

    faiss.write_index(index, str(index_path))

    with open(chunks_path, "wb") as file:
        pickle.dump(embedded_chunks, file)

    print("Vector store saved successfully!")
    print("Vectors:", index.ntotal)
    print("Dimensions:", index.d)
    print("Index:", index_path)
    print("Chunks:", chunks_path)


def load_vector_store(
    load_dir: str = "data/index",
):
    """
    Load and validate the FAISS index and associated chunks.

    Only load pickle files generated by trusted sources.
    """

    directory = Path(load_dir)

    index_path = directory / "krith.faiss"
    chunks_path = directory / "embedded_chunks.pkl"

    if not index_path.is_file() or not chunks_path.is_file():
        raise FileNotFoundError(
            "Saved vector store files were not found."
        )

    # Neither FAISS deserialization nor pickle deserialization is allowed
    # until both files match a manifest whose own hash is pinned in code.
    _verify_vector_store_integrity(directory, index_path, chunks_path)

    index = faiss.read_index(str(index_path))

    with open(chunks_path, "rb") as file:
        embedded_chunks = pickle.load(file)

    if index.ntotal != len(embedded_chunks):
        raise ValueError(
            f"Index contains {index.ntotal} vectors, "
            f"but {len(embedded_chunks)} chunks were loaded."
        )

    if index.d == 0:
        raise ValueError("Loaded FAISS index has invalid dimensions.")

    return index, embedded_chunks
