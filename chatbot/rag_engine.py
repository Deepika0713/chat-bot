"""Local campus-document retrieval using Ollama embeddings and NumPy."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import numpy as np
import ollama


ROOT_DIR = Path(__file__).resolve().parents[1]
HANDBOOK_PATH = ROOT_DIR / "knowledge" / "campus_handbook.txt"
DOCS_DIR = ROOT_DIR / "docs"
CACHE_PATH = ROOT_DIR / ".cache" / "rag_cache.npz"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 180


def _read_sources() -> list[tuple[str, str]]:
    """Read the handbook and supported documents in the optional docs folder."""
    source_paths = [HANDBOOK_PATH]
    if DOCS_DIR.is_dir():
        source_paths.extend(
            path
            for path in DOCS_DIR.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".txt", ".pdf"}
        )

    documents: list[tuple[str, str]] = []
    for path in sorted(set(source_paths), key=lambda item: str(item).casefold()):
        if path.suffix.casefold() == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                warnings.warn(
                    f"Skipping {path.name}: install pypdf to read PDF documents.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            text = path.read_text(encoding="utf-8")
        if text.strip():
            documents.append((str(path.relative_to(ROOT_DIR)), text))
    return documents


def _split_into_chunks(text: str) -> list[str]:
    """Split text into overlapping, whitespace-trimmed character chunks."""
    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + CHUNK_SIZE, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def _fingerprint(documents: list[tuple[str, str]], chunks: list[str]) -> str:
    """Create a stable key that invalidates the cache when documents change."""
    digest = hashlib.sha256(EMBED_MODEL.encode("utf-8"))
    for name, text in documents:
        digest.update(name.encode("utf-8"))
        digest.update(text.encode("utf-8"))
    for chunk in chunks:
        digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


def _load_cached_embeddings(fingerprint: str, chunks: list[str]) -> np.ndarray | None:
    """Return cached vectors when they match the current document collection."""
    if not CACHE_PATH.is_file():
        return None
    try:
        with np.load(CACHE_PATH, allow_pickle=False) as cache:
            cached_fingerprint = str(cache["fingerprint"].item())
            cached_chunks = cache["chunks"].tolist()
            embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
    except (OSError, ValueError, KeyError) as exc:
        warnings.warn(f"Ignoring unreadable RAG cache: {exc}", RuntimeWarning, stacklevel=2)
        return None

    if (
        cached_fingerprint != fingerprint
        or cached_chunks != chunks
        or embeddings.ndim != 2
        or embeddings.shape[0] != len(chunks)
    ):
        return None
    return embeddings


def _build_embeddings(chunks: list[str], fingerprint: str) -> np.ndarray:
    """Generate vectors with Ollama and persist them for subsequent launches."""
    vectors: list[list[float]] = []
    for chunk in chunks:
        result = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)
        vector = result.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise RuntimeError("Ollama returned an empty or invalid embedding.")
        vectors.append(vector)
    embeddings = np.asarray(vectors, dtype=np.float32)
    if embeddings.ndim != 2:
        raise RuntimeError("Ollama returned embeddings with inconsistent dimensions.")
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        fingerprint=np.asarray(fingerprint),
        chunks=np.asarray(chunks, dtype=np.str_),
        embeddings=embeddings,
    )
    return embeddings


def search_campus_docs(query: str, top_k: int = 3) -> str:
    """Retrieve the most relevant handbook and supplemental document passages."""
    if not query.strip():
        return "Please provide a campus policy question to search."
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    documents = _read_sources()
    chunks = [
        chunk
        for _, text in documents
        for chunk in _split_into_chunks(text)
    ]
    if not chunks:
        return "No campus documents are available to search."

    fingerprint = _fingerprint(documents, chunks)
    embeddings = _load_cached_embeddings(fingerprint, chunks)
    if embeddings is None:
        embeddings = _build_embeddings(chunks, fingerprint)

    query_result = ollama.embeddings(model=EMBED_MODEL, prompt=query)
    query_vector = np.asarray(query_result.get("embedding"), dtype=np.float32)
    if query_vector.ndim != 1 or query_vector.size != embeddings.shape[1]:
        raise RuntimeError("Ollama returned a query embedding with an unexpected shape.")

    denominators = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vector)
    similarities = np.divide(
        embeddings @ query_vector,
        denominators,
        out=np.zeros(len(chunks), dtype=np.float32),
        where=denominators != 0,
    )
    best_indices = np.argsort(similarities)[::-1][:top_k]
    return "\n\n".join(
        f"[{position}. Relevance: {similarities[index]:.3f}]\n{chunks[index]}"
        for position, index in enumerate(best_indices, start=1)
    )
