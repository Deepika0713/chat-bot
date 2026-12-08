"""Local PDF retrieval with embedded-image OCR and Ollama embeddings."""

from __future__ import annotations

import hashlib
import importlib
import io
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import ollama
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader


ROOT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIRECTORY_PDF = ROOT_DIR / "student_directory_records.pdf"
EXISTING_DIRECTORY_PDF = Path(__file__).with_name("Student Directory Records.pdf")
DOCS_DIR = ROOT_DIR / "docs"
HANDBOOK_PATH = ROOT_DIR / "knowledge" / "campus_handbook.txt"
CACHE_PATH = ROOT_DIR / "multimodal_vector_cache.npz"

EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_IMAGE_WIDTH = 100
MIN_IMAGE_HEIGHT = 100
CACHE_FORMAT_VERSION = 4
OCR_PIPELINE_VERSION = "rapidocr-onnxruntime-easyocr-fallback-v1"

_OCR_ENGINE: Any | None = None
_OCR_ENGINE_NAME = "not used"


@dataclass(frozen=True)
class IndexChunk:
    text: str
    source_file: str
    page_number: str
    content_type: str


@dataclass
class VectorIndex:
    chunks: list[IndexChunk]
    embeddings: np.ndarray
    file_paths: list[str]
    file_hashes: list[str]
    skipped_images: int = 0
    ocr_engine: str = "not used"


@dataclass(frozen=True)
class DirectoryRecord:
    rollno: int
    name: str
    fname: str
    gender: str
    age: int
    branch: str
    source_file: str


def _source_paths() -> list[Path]:
    """Find the requested directory PDF and all supported local reference files."""
    candidates = [
        ROOT_DIRECTORY_PDF,
        EXISTING_DIRECTORY_PDF,
        HANDBOOK_PATH,
    ]

    paths: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved_path = path.resolve()
        if path.is_file() and resolved_path not in seen:
            paths.append(path)
            seen.add(resolved_path)
    if DOCS_DIR.is_dir():
        for path in sorted(DOCS_DIR.rglob("*"), key=lambda item: str(item).casefold()):
            resolved_path = path.resolve()
            if (
                path.is_file()
                and path.suffix.casefold() in {".pdf", ".txt"}
                and resolved_path not in seen
            ):
                paths.append(path)
                seen.add(resolved_path)
    return paths


def _source_files() -> list[tuple[Path, bytes, str]]:
    """Read each source once and return its bytes and SHA-256 digest."""
    sources = []
    for path in _source_paths():
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        sources.append((path, content, digest))
    return sources


def _index_fingerprint(
    file_paths: list[str],
    file_hashes: list[str],
) -> str:
    """Include source hashes and all model/chunk settings in the cache key."""
    digest = hashlib.sha256()
    values = (
        str(CACHE_FORMAT_VERSION),
        EMBED_MODEL,
        OCR_PIPELINE_VERSION,
        str(CHUNK_SIZE),
        str(CHUNK_OVERLAP),
        str(MIN_IMAGE_WIDTH),
        str(MIN_IMAGE_HEIGHT),
    )
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    for path, file_hash in zip(file_paths, file_hashes):
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _split_into_chunks(text: str) -> list[str]:
    """Split normalized text into overlapping, whitespace-cleaned chunks."""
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


def _relative_source(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def _get_ocr_engine() -> tuple[Any, str]:
    """Load RapidOCR once, with a CPU-only EasyOCR fallback."""
    global _OCR_ENGINE, _OCR_ENGINE_NAME
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE, _OCR_ENGINE_NAME

    rapid_error: Exception | None = None
    try:
        rapidocr_module = importlib.import_module("rapidocr_onnxruntime")
        _OCR_ENGINE = rapidocr_module.RapidOCR()
        _OCR_ENGINE_NAME = "RapidOCR"
        return _OCR_ENGINE, _OCR_ENGINE_NAME
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        rapid_error = exc

    try:
        easyocr_module = importlib.import_module("easyocr")
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        raise RuntimeError(
            "Embedded-image OCR is unavailable. Install "
            "`rapidocr-onnxruntime` or the optional `easyocr` fallback. "
            f"RapidOCR initialization failed: {rapid_error}; EasyOCR: {exc}"
        ) from exc

    warnings.warn(
        f"RapidOCR could not be initialized ({rapid_error}); using EasyOCR on CPU.",
        RuntimeWarning,
        stacklevel=2,
    )
    try:
        _OCR_ENGINE = easyocr_module.Reader(["en"], gpu=False)
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        raise RuntimeError(
            f"RapidOCR initialization failed ({rapid_error}) and EasyOCR "
            f"could not be initialized: {exc}"
        ) from exc
    _OCR_ENGINE_NAME = "EasyOCR"
    return _OCR_ENGINE, _OCR_ENGINE_NAME


def _extract_ocr_text(image_array: np.ndarray) -> str:
    """Run the active local OCR engine and keep lines with confidence >= 0.5."""
    engine, engine_name = _get_ocr_engine()
    if engine_name == "RapidOCR":
        results = engine(image_array)
        if isinstance(results, tuple):
            results = results[0]
    else:
        results = engine.readtext(image_array)

    lines: list[str] = []
    for result in results or []:
        if not isinstance(result, (tuple, list)) or len(result) < 3:
            continue
        text = result[1]
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            confidence = float(result[2])
        except (TypeError, ValueError):
            continue
        if confidence >= 0.5:
            lines.append(" ".join(text.split()))
    return "\n".join(lines)


def _extract_pdf_chunks(
    path: Path,
    pdf_bytes: bytes,
    seen_image_hashes: set[str],
) -> tuple[list[IndexChunk], int, str]:
    """Extract selectable text and unique, sufficiently large embedded images."""
    source_file = _relative_source(path)
    chunks: list[IndexChunk] = []
    skipped_images = 0
    reader = PdfReader(io.BytesIO(pdf_bytes))
    used_ocr = False

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for chunk_number, text_chunk in enumerate(_split_into_chunks(page_text), start=1):
            chunks.append(
                IndexChunk(
                    text=text_chunk,
                    source_file=source_file,
                    page_number=f"{page_number} (chunk {chunk_number})",
                    content_type="TEXT",
                )
            )

        for image_file in page.images:
            image_bytes = image_file.data
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            if image_hash in seen_image_hashes:
                continue
            try:
                with Image.open(io.BytesIO(image_bytes)) as image:
                    width, height = image.size
                    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                        skipped_images += 1
                        continue
                    image_array = np.array(image.convert("RGB"))
            except (
                UnidentifiedImageError,
                Image.DecompressionBombError,
                OSError,
                ValueError,
            ) as exc:
                warnings.warn(
                    f"Skipping unreadable embedded image {image_file.name!r} "
                    f"in {source_file}, page {page_number}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            seen_image_hashes.add(image_hash)
            ocr_text = _extract_ocr_text(image_array)
            used_ocr = True
            orientation = (
                "landscape"
                if width > height
                else "portrait"
                if height > width
                else "square"
            )
            filename = path.name
            if ocr_text:
                image_context = (
                    f"[Embedded Image OCR on {filename} Page {page_number} "
                    f"({orientation}, {width}x{height})]: {ocr_text}"
                )
            else:
                image_context = (
                    f"[Embedded Image on {filename} Page {page_number} "
                    f"({orientation}, {width}x{height})]: "
                    "Campus/academic visual graphic (no embedded text detected)"
                )

            chunks.append(
                IndexChunk(
                    text=image_context,
                    source_file=source_file,
                    page_number=str(page_number),
                    content_type="IMAGE",
                )
            )

    return chunks, skipped_images, _OCR_ENGINE_NAME if used_ocr else "not used"


def _extract_text_chunks(path: Path, text: str) -> list[IndexChunk]:
    """Create labeled text chunks for a plain-text reference file."""
    source_file = _relative_source(path)
    return [
        IndexChunk(
            text=chunk,
            source_file=source_file,
            page_number=f"chunk {number}",
            content_type="TEXT",
        )
        for number, chunk in enumerate(_split_into_chunks(text), start=1)
    ]


def _extract_all_chunks(
    sources: list[tuple[Path, bytes, str]],
) -> tuple[list[IndexChunk], int, str]:
    chunks: list[IndexChunk] = []
    seen_image_hashes: set[str] = set()
    skipped_images = 0
    ocr_engines: list[str] = []

    for path, content, _ in sources:
        if path.suffix.casefold() == ".pdf":
            file_chunks, skipped, ocr_engine = _extract_pdf_chunks(
                path,
                content,
                seen_image_hashes,
            )
            chunks.extend(file_chunks)
            skipped_images += skipped
            if ocr_engine != "not used" and ocr_engine not in ocr_engines:
                ocr_engines.append(ocr_engine)
        elif path.suffix.casefold() == ".txt":
            chunks.extend(_extract_text_chunks(path, content.decode("utf-8-sig")))
    return chunks, skipped_images, ", ".join(ocr_engines) or "not used"


def _load_cached_index(
    fingerprint: str,
    file_paths: list[str],
    file_hashes: list[str],
) -> VectorIndex | None:
    if not CACHE_PATH.is_file():
        return None
    try:
        with np.load(CACHE_PATH, allow_pickle=False) as cache:
            if (
                int(cache["format_version"].item()) != CACHE_FORMAT_VERSION
                or str(cache["fingerprint"].item()) != fingerprint
            ):
                return None
            cached_paths = cache["file_paths"].tolist()
            cached_hashes = cache["file_hashes"].tolist()
            texts = cache["chunks"].tolist()
            source_files = cache["source_files"].tolist()
            page_numbers = cache["page_numbers"].tolist()
            content_types = cache["content_types"].tolist()
            embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
            skipped_images = int(cache["skipped_images"].item())
            ocr_engine = str(cache["ocr_engine"].item())
    except (OSError, ValueError, KeyError) as exc:
        warnings.warn(
            f"Ignoring unreadable multimodal vector cache: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    count = len(texts)
    if (
        cached_paths != file_paths
        or cached_hashes != file_hashes
        or embeddings.ndim != 2
        or not (
            len(source_files)
            == len(page_numbers)
            == len(content_types)
            == count
            == embeddings.shape[0]
        )
        or any(kind not in {"TEXT", "IMAGE"} for kind in content_types)
    ):
        return None

    chunks = [
        IndexChunk(text, source, page, content_type)
        for text, source, page, content_type in zip(
            texts,
            source_files,
            page_numbers,
            content_types,
        )
    ]
    return VectorIndex(
        chunks=chunks,
        embeddings=embeddings,
        file_paths=file_paths,
        file_hashes=file_hashes,
        skipped_images=skipped_images,
        ocr_engine=ocr_engine,
    )


def _embed(text: str) -> np.ndarray:
    result = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    vector = result.get("embedding")
    if not isinstance(vector, list) or not vector:
        raise RuntimeError("Ollama returned an empty or invalid embedding.")
    return np.asarray(vector, dtype=np.float32)


def _save_index(fingerprint: str, index: VectorIndex) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = CACHE_PATH.with_name(f"{CACHE_PATH.name}.tmp")
    try:
        with temporary_path.open("wb") as cache_file:
            np.savez_compressed(
                cache_file,
                format_version=np.asarray(CACHE_FORMAT_VERSION),
                fingerprint=np.asarray(fingerprint),
                file_paths=np.asarray(index.file_paths, dtype=np.str_),
                file_hashes=np.asarray(index.file_hashes, dtype=np.str_),
                chunks=np.asarray([chunk.text for chunk in index.chunks], dtype=np.str_),
                source_files=np.asarray(
                    [chunk.source_file for chunk in index.chunks],
                    dtype=np.str_,
                ),
                page_numbers=np.asarray(
                    [chunk.page_number for chunk in index.chunks],
                    dtype=np.str_,
                ),
                content_types=np.asarray(
                    [chunk.content_type for chunk in index.chunks],
                    dtype=np.str_,
                ),
                embeddings=index.embeddings,
                skipped_images=np.asarray(index.skipped_images),
                ocr_engine=np.asarray(index.ocr_engine),
            )
        temporary_path.replace(CACHE_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _build_index(
    sources: list[tuple[Path, bytes, str]],
    file_paths: list[str],
    file_hashes: list[str],
    fingerprint: str,
) -> VectorIndex:
    chunks, skipped_images, ocr_engine = _extract_all_chunks(sources)
    vectors = [_embed(chunk.text) for chunk in chunks]
    if vectors:
        if any(
            vector.ndim != 1 or vector.size != vectors[0].size
            for vector in vectors
        ):
            raise RuntimeError("Ollama returned embeddings with inconsistent dimensions.")
        embeddings = np.stack(vectors).astype(np.float32, copy=False)
    else:
        embeddings = np.empty((0, 0), dtype=np.float32)

    index = VectorIndex(
        chunks=chunks,
        embeddings=embeddings,
        file_paths=file_paths,
        file_hashes=file_hashes,
        skipped_images=skipped_images,
        ocr_engine=ocr_engine,
    )
    _save_index(fingerprint, index)
    return index


def _index_status(index: VectorIndex, loaded: bool) -> str:
    text_count = sum(chunk.content_type == "TEXT" for chunk in index.chunks)
    image_count = sum(chunk.content_type == "IMAGE" for chunk in index.chunks)
    action = "Loaded" if loaded else "Indexed"
    status = (
        f"{action} {text_count} text chunks and "
        f"{image_count} embedded image OCR/context chunks "
        f"(OCR engine: {index.ocr_engine})."
    )
    if index.skipped_images:
        status += (
            f" Skipped {index.skipped_images} tiny or unreadable image(s)."
        )
    return status


def _get_or_build_index(force_rebuild: bool = False) -> tuple[VectorIndex, bool]:
    sources = _source_files()
    file_paths = [_relative_source(path) for path, _, _ in sources]
    file_hashes = [file_hash for _, _, file_hash in sources]
    fingerprint = _index_fingerprint(file_paths, file_hashes)

    if not force_rebuild:
        cached_index = _load_cached_index(fingerprint, file_paths, file_hashes)
        if cached_index is not None:
            return cached_index, True
    return _build_index(sources, file_paths, file_hashes, fingerprint), False


def build_or_load_index(force_rebuild: bool = False) -> str:
    """Build the multimodal index or load its cache and return an index summary."""
    index, loaded = _get_or_build_index(force_rebuild=force_rebuild)
    return _index_status(index, loaded)


def rebuild_multimodal_index() -> str:
    """Force re-extraction and re-embedding of all supported local documents."""
    return build_or_load_index(force_rebuild=True)


def search_multimodal_docs_with_meta(
    query: str,
    top_k: int = 4,
) -> dict[str, Any]:
    """Return formatted passages and structured retrieval provenance."""
    if not query.strip():
        return {
            "formatted_text": "Please provide a question to search.",
            "chunks_matched": 0,
            "total_chunks": 0,
            "sources": [],
            "avg_relevance_pct": 0.0,
            "top_relevance_pct": 0.0,
        }
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    index, _ = _get_or_build_index()
    if not index.chunks:
        return {
            "formatted_text": (
                "No selectable text or supported embedded images were found to search."
            ),
            "chunks_matched": 0,
            "total_chunks": 0,
            "sources": [],
            "avg_relevance_pct": 0.0,
            "top_relevance_pct": 0.0,
        }

    query_vector = _embed(query)
    if query_vector.ndim != 1 or query_vector.size != index.embeddings.shape[1]:
        raise RuntimeError("Ollama returned a query embedding with an unexpected shape.")

    denominators = (
        np.linalg.norm(index.embeddings, axis=1) * np.linalg.norm(query_vector)
    )
    similarities = np.divide(
        index.embeddings @ query_vector,
        denominators,
        out=np.zeros(len(index.chunks), dtype=np.float32),
        where=denominators != 0,
    )
    best_indices = np.argsort(similarities)[::-1][:top_k]
    selected_scores = [
        min(1.0, max(0.0, float(similarities[index])))
        for index in best_indices
    ]
    total_score = sum(selected_scores)
    sources: list[dict[str, Any]] = []
    formatted_results: list[str] = []
    for position, chunk_index in enumerate(best_indices, start=1):
        chunk = index.chunks[chunk_index]
        similarity = float(similarities[chunk_index])
        score = min(1.0, max(0.0, similarity))
        bounded_relevance = round(score * 100.0, 1)
        share_pct = (
            round(score / total_score * 100.0, 1)
            if total_score
            else 0.0
        )
        kind = "RAG-IMAGE" if chunk.content_type == "IMAGE" else "RAG-TEXT"
        sources.append(
            {
                "source": chunk.source_file,
                "page": chunk.page_number,
                "kind": kind,
                "similarity": similarity,
                "score": score,
                "share_pct": share_pct,
                "relevance_pct": round(bounded_relevance, 1),
                "preview": chunk.text[:240],
            }
        )
        formatted_results.append(
            f"[{position}. Score: {similarity:.3f} | "
            f"Source: {chunk.source_file} | Page: {chunk.page_number} | "
            f"Type: {chunk.content_type}]\n{chunk.text}"
        )
    relevance_values = [source["relevance_pct"] for source in sources]
    return {
        "formatted_text": "\n\n".join(formatted_results),
        "chunks_matched": len(sources),
        "total_chunks": len(index.chunks),
        "sources": sources,
        "avg_relevance_pct": round(
            sum(relevance_values) / len(relevance_values),
            1,
        ),
        "top_relevance_pct": round(max(relevance_values, default=0.0), 1),
    }


def search_multimodal_docs(query: str, top_k: int = 4) -> str:
    """Return the most similar text/image passages with source and page metadata."""
    return search_multimodal_docs_with_meta(query, top_k)["formatted_text"]


def answer_pdf_image_query_with_meta(query: str) -> dict[str, Any] | None:
    """Return a direct image answer with the exact indexed chunks it used."""
    if not re.search(
        r"\b(images?|photos?|pictures?|photographs?|graphics?|visuals?|ocr)\b"
        r"|image\s*#?\s*\d+|\b[\w.-]+\.(?:png|jpe?g|gif|webp)\b",
        query,
        flags=re.IGNORECASE,
    ):
        return None

    index, _ = _get_or_build_index()
    image_chunks = [
        chunk for chunk in index.chunks if chunk.content_type == "IMAGE"
    ]
    if not image_chunks:
        if index.skipped_images:
            answer = "Embedded PDF images were skipped because they were tiny or unreadable."
        else:
            answer = "No embedded PDF images were found in the index."
        return {
            "answer": answer,
            "chunks_matched": 0,
            "total_chunks": len(index.chunks),
            "sources": [],
            "avg_relevance_pct": 0.0,
            "top_relevance_pct": 0.0,
        }

    image_indices = [
        position
        for position, chunk in enumerate(index.chunks)
        if chunk.content_type == "IMAGE"
    ]
    selected_index: int | None = None
    for position in image_indices:
        chunk = index.chunks[position]
        image_label = Path(chunk.source_file).name
        if image_label.casefold() in query.casefold():
            selected_index = position
            break

    if selected_index is None:
        ordinal_patterns = (
            (
                r"\b(?:first|1st)\s+(?:embedded\s+)?(?:image|photo|picture)\b"
                r"|\bimage\s*#?\s*1\b|\bimage1\b",
                0,
            ),
            (
                r"\b(?:second|2nd)\s+(?:embedded\s+)?(?:image|photo|picture)\b"
                r"|\bimage\s*#?\s*2\b|\bimage2\b",
                1,
            ),
            (
                r"\b(?:third|3rd)\s+(?:embedded\s+)?(?:image|photo|picture)\b"
                r"|\bimage\s*#?\s*3\b|\bimage3\b",
                2,
            ),
        )
        for pattern, position in ordinal_patterns:
            if re.search(pattern, query, flags=re.IGNORECASE):
                if position < len(image_indices):
                    selected_index = image_indices[position]
                break

    if selected_index is not None:
        selected_indices = [selected_index]
    else:
        selected_indices = image_indices
    selected_chunks = [index.chunks[position] for position in selected_indices]

    query_vector = _embed(query)
    if query_vector.ndim != 1 or query_vector.size != index.embeddings.shape[1]:
        raise RuntimeError("Ollama returned a query embedding with an unexpected shape.")
    selected_embeddings = index.embeddings[selected_indices]
    denominators = (
        np.linalg.norm(selected_embeddings, axis=1) * np.linalg.norm(query_vector)
    )
    similarities = np.divide(
        selected_embeddings @ query_vector,
        denominators,
        out=np.zeros(len(selected_indices), dtype=np.float32),
        where=denominators != 0,
    )
    scores = [min(1.0, max(0.0, float(value))) for value in similarities]
    total_score = sum(scores)
    relevance_values = [round(score * 100.0, 1) for score in scores]

    heading = "Extracted text and image context from embedded PDF image(s):\n\n"
    return {
        "answer": heading + "\n\n".join(chunk.text for chunk in selected_chunks),
        "chunks_matched": len(selected_chunks),
        "total_chunks": len(index.chunks),
        "sources": [
            {
                "source": chunk.source_file,
                "page": chunk.page_number,
                "kind": "RAG-IMAGE",
                "similarity": float(similarities[position]),
                "score": scores[position],
                "share_pct": (
                    round(scores[position] / total_score * 100.0, 1)
                    if total_score
                    else 0.0
                ),
                "relevance_pct": relevance_values[position],
                "preview": chunk.text[:240],
            }
            for position, chunk in enumerate(selected_chunks)
        ],
        "avg_relevance_pct": round(
            sum(relevance_values) / len(relevance_values),
            1,
        ),
        "top_relevance_pct": round(max(relevance_values, default=0.0), 1),
    }


def answer_pdf_image_query(query: str) -> str | None:
    """Return indexed image OCR/descriptions directly for image-focused questions."""
    result = answer_pdf_image_query_with_meta(query)
    return str(result["answer"]) if result is not None else None


def _directory_pdf_paths() -> list[Path]:
    return [
        path
        for path in _source_paths()
        if path.suffix.casefold() == ".pdf"
    ]


def _extract_table_records(path: Path) -> list[DirectoryRecord]:
    """Extract rows from PDF tables with the expected student-directory columns."""
    records: list[DirectoryRecord] = []
    source_file = _relative_source(path)
    for page in PdfReader(path).pages:
        rows: dict[float, list[tuple[float, str]]] = {}

        def collect_text(text, current_matrix, text_matrix, font_dict, font_size):
            cleaned = " ".join(text.split())
            if cleaned:
                x_position = float(text_matrix[4])
                y_position = round(float(text_matrix[5]), 1)
                rows.setdefault(y_position, []).append((x_position, cleaned))

        page.extract_text(visitor_text=collect_text)
        header_y: float | None = None
        columns: dict[str, float] = {}
        for y_position, cells in rows.items():
            found_columns: dict[str, float] = {}
            for x_position, text in cells:
                label = re.sub(r"[^a-z]+", " ", text.casefold()).strip()
                if "roll" in label:
                    found_columns["rollno"] = x_position
                elif "student" in label and "name" in label:
                    found_columns["name"] = x_position
                elif "father" in label and "name" in label:
                    found_columns["fname"] = x_position
                elif "gender" in label:
                    found_columns["gender"] = x_position
                elif "age" in label:
                    found_columns["age"] = x_position
                elif "branch" in label:
                    found_columns["branch"] = x_position
            if len(found_columns) == 6:
                header_y = y_position
                columns = found_columns
                break
        if header_y is None:
            continue

        for y_position, cells in rows.items():
            if y_position == header_y:
                continue
            values: dict[str, list[str]] = {column: [] for column in columns}
            for x_position, text in sorted(cells):
                column = min(columns, key=lambda key: abs(columns[key] - x_position))
                values[column].append(text)
            fields = {
                column: " ".join(parts).strip()
                for column, parts in values.items()
            }
            if not re.fullmatch(r"\d+", fields["rollno"]):
                continue
            gender = fields["gender"].casefold()
            if gender not in {"male", "female"}:
                continue
            if not fields["age"].isdigit() or not fields["name"] or not fields["fname"]:
                continue
            records.append(
                DirectoryRecord(
                    rollno=int(fields["rollno"]),
                    name=fields["name"],
                    fname=fields["fname"],
                    gender=gender.title(),
                    age=int(fields["age"]),
                    branch=fields["branch"],
                    source_file=source_file,
                )
            )
    return records


def _directory_records() -> list[DirectoryRecord]:
    records: list[DirectoryRecord] = []
    seen: set[tuple[int, str, str, str, int, str]] = set()
    for path in _directory_pdf_paths():
        for record in _extract_table_records(path):
            key = (
                record.rollno,
                record.name,
                record.fname,
                record.gender,
                record.age,
                record.branch,
            )
            if key not in seen:
                records.append(record)
                seen.add(key)
    return records


def answer_directory_record_query(query: str) -> str | None:
    """Answer common roster/count questions directly from parsed PDF table rows."""
    normalized_query = query.casefold()
    if re.search(
        r"\b(register|registration|fastapi|api|live api|student api)\b",
        normalized_query,
    ):
        return None
    if not re.search(
        r"\b(girls?|females?|women|woman|boys?|males?|men|man|students?|members?|"
        r"directory|roster|enrolled|records?|branch|roll(?:no| number)?|age|father)\b",
        normalized_query,
    ):
        return None

    records = _directory_records()
    if not records:
        return None

    gender: str | None = None
    if re.search(r"\b(girls?|females?|women|woman)\b", normalized_query):
        gender = "Female"
    elif re.search(r"\b(boys?|males?|men|man)\b", normalized_query):
        gender = "Male"

    branch = next(
        (
            value
            for value in dict.fromkeys(record.branch for record in records)
            if re.search(rf"\b{re.escape(value.casefold())}\b", normalized_query)
        ),
        None,
    )
    roll_match = re.search(
        r"\b(?:roll(?:\s*(?:no|number))?|rollno)\s*[:#-]?\s*(\d+)\b",
        normalized_query,
    )
    age_match = re.search(r"\bage\s*(\d{1,2})\b", normalized_query)
    roster_action = re.search(
        r"\b(how many|count|number|who|list|show|give|find|present|currently|total)\b",
        normalized_query,
    )
    roster_subject = re.search(
        r"\b(directory|roster|enrolled|students?|members?|records?)\b",
        normalized_query,
    )
    asks_about_roster = bool(
        gender or branch or roll_match or age_match or (roster_action and roster_subject)
    )
    if not asks_about_roster:
        return None

    matches = records
    if gender:
        matches = [record for record in matches if record.gender == gender]
    if branch:
        matches = [
            record
            for record in matches
            if record.branch.casefold() == branch.casefold()
        ]
    if roll_match:
        rollno = int(roll_match.group(1))
        matches = [record for record in matches if record.rollno == rollno]
    if age_match:
        age = int(age_match.group(1))
        matches = [record for record in matches if record.age == age]

    if gender:
        category = "female" if gender == "Female" else "male"
        heading = f"The PDF directory lists {len(matches)} {category} students."
    elif branch:
        heading = f"The PDF directory lists {len(matches)} students in {branch}."
    elif roll_match:
        heading = f"PDF directory record for roll number {roll_match.group(1)}:"
    elif age_match:
        heading = f"The PDF directory lists {len(matches)} students aged {age_match.group(1)}."
    else:
        heading = f"The PDF directory lists {len(matches)} enrolled students."

    if not matches:
        return f"{heading}\nNo matching student records were found."
    details = [
        (
            f"- {record.name} (rollno {record.rollno}; {record.gender}; "
            f"age {record.age}; branch {record.branch}; father: {record.fname})"
        )
        for record in matches
    ]
    sources = ", ".join(dict.fromkeys(record.source_file for record in matches))
    return (
        f"{heading}\n{chr(10).join(details)}"
        f"\n\n> **Source:** `{sources}`"
    )


def search_directory_vectors(
    query: str,
    top_k: int = 4,
    rebuild_index: bool = False,
) -> str:
    """Backward-compatible alias for multimodal document search."""
    if rebuild_index:
        build_or_load_index(force_rebuild=True)
    return search_multimodal_docs(query, top_k)


def search_campus_docs(query: str, top_k: int = 3) -> str:
    """Backward-compatible campus-document search alias."""
    return search_multimodal_docs(query, top_k)
