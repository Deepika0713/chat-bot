"""Local multimodal PDF retrieval using Ollama, pypdf, Pillow, and NumPy."""

from __future__ import annotations

import base64
import hashlib
import io
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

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
VISION_MODEL = "qwen2.5vl:3b"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_IMAGE_WIDTH = 100
MIN_IMAGE_HEIGHT = 100
CACHE_FORMAT_VERSION = 3
VISION_PROMPT = (
    "Return exactly two sections. First, 'Visible text (OCR):' followed by "
    "the readable words from the image, each distinct word or phrase listed "
    "once, preserving spelling and punctuation; do not repeat words to fill "
    "space. If none are readable, write 'None'. Second, 'Visual description:' "
    "followed by 2 concise factual sentences describing only what is visibly "
    "shown. Never guess unreadable text."
)
MAX_IMAGE_OCR_CHARS = 2400
MAX_IMAGE_DESCRIPTION_CHARS = 900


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
    vision_warning: str = ""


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
        VISION_MODEL,
        str(CHUNK_SIZE),
        str(CHUNK_OVERLAP),
        str(MIN_IMAGE_WIDTH),
        str(MIN_IMAGE_HEIGHT),
        VISION_PROMPT,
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


def _vision_model_missing(error: ollama.ResponseError) -> bool:
    message = str(error).casefold()
    return getattr(error, "status_code", None) == 404 or (
        "model" in message and "not found" in message
    )


def _unique_ocr_lines(text: str, max_chars: int) -> str:
    lines: list[str] = []
    seen: set[str] = set()
    char_count = 0
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        key = line.casefold()
        if not line or key in seen:
            continue
        if char_count + len(line) > max_chars:
            lines.append("[OCR output truncated]")
            break
        lines.append(line)
        seen.add(key)
        char_count += len(line)
    return "\n".join(lines) or "None"


def _clean_vision_output(text: str) -> str:
    """Keep OCR readable and prevent repeated vision-model output from flooding chat."""
    ocr_match = re.search(
        r"Visible\s+text\s*\(OCR\)\s*:\s*(.*?)(?=Visual\s+description\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    description_match = re.search(
        r"Visual\s+description\s*:\s*(.*)$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not ocr_match and not description_match:
        return _unique_ocr_lines(text, MAX_IMAGE_OCR_CHARS)

    ocr_text = _unique_ocr_lines(
        ocr_match.group(1).strip() if ocr_match else "None",
        MAX_IMAGE_OCR_CHARS,
    )
    description = (
        " ".join(description_match.group(1).split())[:MAX_IMAGE_DESCRIPTION_CHARS]
        if description_match
        else "No visual description was returned."
    )
    return (
        f"Visible text (OCR):\n{ocr_text}\n\n"
        f"Visual description:\n{description}"
    )


def _describe_image(image_bytes: bytes) -> str:
    """Use the local vision model to transcribe and describe a PDF image."""
    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    response = ollama.chat(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": VISION_PROMPT,
                "images": [encoded_image],
            }
        ],
        options={"num_predict": 384, "temperature": 0},
    )
    description = getattr(response.message, "content", "")
    if not isinstance(description, str) or not description.strip():
        raise RuntimeError(f"Ollama vision model {VISION_MODEL} returned no description.")
    return _clean_vision_output(description.strip())


def _extract_pdf_chunks(
    path: Path,
    pdf_bytes: bytes,
    seen_image_hashes: set[str],
    vision_available: bool,
) -> tuple[list[IndexChunk], int, str, bool]:
    """Extract selectable text and unique, sufficiently large embedded images."""
    source_file = _relative_source(path)
    chunks: list[IndexChunk] = []
    skipped_images = 0
    vision_warning = ""
    reader = PdfReader(io.BytesIO(pdf_bytes))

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
                    image.verify()
            except (UnidentifiedImageError, OSError) as exc:
                warnings.warn(
                    f"Skipping unreadable embedded image {image_file.name!r} "
                    f"in {source_file}, page {page_number}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                continue
            seen_image_hashes.add(image_hash)

            if not vision_available:
                skipped_images += 1
                continue
            try:
                description = _describe_image(image_bytes)
            except ollama.ResponseError as exc:
                if not _vision_model_missing(exc):
                    raise
                vision_available = False
                skipped_images += 1
                vision_warning = (
                    f"Vision model {VISION_MODEL} is not available locally; "
                    "embedded image OCR/descriptions were skipped. "
                    f"Pull it with `ollama pull {VISION_MODEL}` and rebuild the index."
                )
                continue

            chunks.append(
                IndexChunk(
                    text=(
                        f"[Image on {path.name} Page {page_number} - "
                        f"{image_file.name}]: {description}"
                    ),
                    source_file=source_file,
                    page_number=str(page_number),
                    content_type="IMAGE",
                )
            )

    return chunks, skipped_images, vision_warning, vision_available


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
    vision_warning = ""
    vision_available = True

    for path, content, _ in sources:
        if path.suffix.casefold() == ".pdf":
            file_chunks, skipped, warning, vision_available = _extract_pdf_chunks(
                path,
                content,
                seen_image_hashes,
                vision_available,
            )
            chunks.extend(file_chunks)
            skipped_images += skipped
            if warning and not vision_warning:
                vision_warning = warning
        elif path.suffix.casefold() == ".txt":
            chunks.extend(_extract_text_chunks(path, content.decode("utf-8-sig")))
    return chunks, skipped_images, vision_warning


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
            vision_warning = str(cache["vision_warning"].item())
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
        vision_warning=vision_warning,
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
                vision_warning=np.asarray(index.vision_warning),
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
    chunks, skipped_images, vision_warning = _extract_all_chunks(sources)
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
        vision_warning=vision_warning,
    )
    _save_index(fingerprint, index)
    return index


def _index_status(index: VectorIndex, loaded: bool) -> str:
    text_count = sum(chunk.content_type == "TEXT" for chunk in index.chunks)
    image_count = sum(chunk.content_type == "IMAGE" for chunk in index.chunks)
    action = "Loaded" if loaded else "Indexed"
    status = (
        f"{action} {text_count} text chunks and "
        f"{image_count} embedded image descriptions."
    )
    if index.skipped_images:
        status += f" Skipped {index.skipped_images} image(s)."
    if index.vision_warning:
        status += f" {index.vision_warning}"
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


def search_multimodal_docs(query: str, top_k: int = 4) -> str:
    """Return the most similar text/image passages with source and page metadata."""
    if not query.strip():
        return "Please provide a question to search."
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    index, _ = _get_or_build_index()
    if not index.chunks:
        return "No selectable text or supported embedded images were found to search."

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
    results = []
    for position, chunk_index in enumerate(best_indices, start=1):
        chunk = index.chunks[chunk_index]
        results.append(
            f"[{position}. Score: {similarities[chunk_index]:.3f} | "
            f"Source: {chunk.source_file} | Page: {chunk.page_number} | "
            f"Type: {chunk.content_type}]\n{chunk.text}"
        )
    return "\n\n".join(results)


def answer_pdf_image_query(query: str) -> str | None:
    """Return indexed image OCR/descriptions directly for image-focused questions."""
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
            return (
                "The PDF contains embedded images, but their OCR/descriptions are not "
                f"indexed. Install `{VISION_MODEL}` with `ollama pull {VISION_MODEL}`, "
                "then click **Rebuild Multimodal PDF Index**."
            )
        return "No embedded PDF images with OCR/descriptions were found in the index."

    selected_chunk: IndexChunk | None = None
    for chunk in image_chunks:
        image_label = chunk.text.partition("]:")[0].rsplit(" - ", 1)[-1]
        if image_label.casefold() in query.casefold():
            selected_chunk = chunk
            break

    if selected_chunk is None:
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
                if position < len(image_chunks):
                    selected_chunk = image_chunks[position]
                break

    if selected_chunk is not None:
        selected_chunks = [selected_chunk]
    else:
        selected_chunks = image_chunks
    heading = (
        "Extracted OCR text and visual description from the PDF image(s):\n\n"
    )
    return heading + "\n\n".join(chunk.text for chunk in selected_chunks)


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
    return f"{heading}\n{chr(10).join(details)}\nSource: {sources}"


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
