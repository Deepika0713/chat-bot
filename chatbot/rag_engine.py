"""Local document retrieval using Ollama embeddings and a persistent NumPy index."""

from __future__ import annotations

import hashlib
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ollama
from pypdf import PdfReader


ROOT_DIR = Path(__file__).resolve().parents[1]
HANDBOOK_PATH = ROOT_DIR / "knowledge" / "campus_handbook.txt"
ROOT_DIRECTORY_PDF = ROOT_DIR / "student_directory_records.pdf"
EXISTING_DIRECTORY_PDF = Path(__file__).with_name("Student Directory Records.pdf")
DOCS_DIR = ROOT_DIR / "docs"
CACHE_PATH = ROOT_DIR / "vector_store_cache.npz"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


@dataclass
class VectorIndex:
    chunks: list[str]
    source_files: list[str]
    page_or_chunks: list[str]
    embeddings: np.ndarray


@dataclass(frozen=True)
class DirectoryRecord:
    rollno: int
    name: str
    fname: str
    gender: str
    age: int
    branch: str
    source_file: str


def _read_sources() -> list[tuple[str, str, str]]:
    """Return each readable text source unit with its source and page label."""
    source_paths = [HANDBOOK_PATH, ROOT_DIRECTORY_PDF, EXISTING_DIRECTORY_PDF]
    if DOCS_DIR.is_dir():
        source_paths.extend(
            path
            for path in DOCS_DIR.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".txt", ".pdf"}
        )

    documents: list[tuple[str, str, str]] = []
    seen_paths: set[Path] = set()
    for path in sorted(source_paths, key=lambda item: str(item).casefold()):
        resolved_path = path.resolve()
        if resolved_path in seen_paths or not path.is_file():
            continue
        seen_paths.add(resolved_path)
        source_file = str(path.relative_to(ROOT_DIR))
        if path.suffix.casefold() == ".pdf":
            for page_number, page in enumerate(PdfReader(path).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append((source_file, f"page {page_number}", text))
        else:
            text = path.read_text(encoding="utf-8")
            if text.strip():
                documents.append((source_file, "text", text))
    return documents


def _directory_pdf_paths() -> list[Path]:
    candidates = [ROOT_DIRECTORY_PDF, EXISTING_DIRECTORY_PDF]
    if DOCS_DIR.is_dir():
        candidates.extend(
            path
            for path in DOCS_DIR.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".pdf"
        )
    paths: list[Path] = []
    seen: set[Path] = set()
    for path in sorted(candidates, key=lambda item: str(item).casefold()):
        resolved = path.resolve()
        if path.is_file() and resolved not in seen:
            paths.append(path)
            seen.add(resolved)
    return paths


def _extract_table_records(path: Path) -> list[DirectoryRecord]:
    """Extract rows from PDF tables with the expected student-directory columns."""
    records: list[DirectoryRecord] = []
    source_file = str(path.relative_to(ROOT_DIR))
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


def _split_into_chunks(text: str) -> list[str]:
    """Split text into whitespace-cleaned, overlapping character chunks."""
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


def _make_chunks(
    documents: list[tuple[str, str, str]],
) -> tuple[list[str], list[str], list[str]]:
    chunks: list[str] = []
    source_files: list[str] = []
    page_or_chunks: list[str] = []
    for source_file, page_label, text in documents:
        for chunk_number, chunk in enumerate(_split_into_chunks(text), start=1):
            chunks.append(chunk)
            source_files.append(source_file)
            if page_label == "text":
                page_or_chunks.append(f"chunk {chunk_number}")
            else:
                page_or_chunks.append(f"{page_label}, chunk {chunk_number}")
    return chunks, source_files, page_or_chunks


def _fingerprint(
    documents: list[tuple[str, str, str]],
    chunks: list[str],
) -> str:
    """Invalidate the cache when source content, chunking, or model changes."""
    digest = hashlib.sha256()
    digest.update(EMBED_MODEL.encode("utf-8"))
    digest.update(f"{CHUNK_SIZE}:{CHUNK_OVERLAP}".encode("ascii"))
    source_bytes: dict[str, bytes] = {}
    for source_file, page_label, text in documents:
        for value in (source_file, page_label, text):
            digest.update(value.encode("utf-8"))
            digest.update(b"\0")
        if source_file not in source_bytes:
            source_bytes[source_file] = (ROOT_DIR / source_file).read_bytes()
        digest.update(source_bytes[source_file])
        digest.update(b"\0")
    for chunk in chunks:
        digest.update(chunk.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _load_cached_index(
    fingerprint: str,
    chunks: list[str],
    source_files: list[str],
    page_or_chunks: list[str],
) -> VectorIndex | None:
    """Load a compatible local index, or ignore an invalid/stale cache."""
    if not CACHE_PATH.is_file():
        return None
    try:
        with np.load(CACHE_PATH, allow_pickle=False) as cache:
            cached_fingerprint = str(cache["fingerprint"].item())
            cached_chunks = cache["chunks"].tolist()
            cached_sources = cache["source_file"].tolist()
            cached_pages = cache["page_or_chunk"].tolist()
            embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
    except (OSError, ValueError, KeyError) as exc:
        warnings.warn(f"Ignoring unreadable vector index cache: {exc}", RuntimeWarning)
        return None

    if (
        cached_fingerprint != fingerprint
        or cached_chunks != chunks
        or cached_sources != source_files
        or cached_pages != page_or_chunks
        or embeddings.ndim != 2
        or embeddings.shape[0] != len(chunks)
    ):
        return None
    return VectorIndex(chunks, source_files, page_or_chunks, embeddings)


def _embed(text: str) -> np.ndarray:
    result = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    vector = result.get("embedding")
    if not isinstance(vector, list) or not vector:
        raise RuntimeError("Ollama returned an empty or invalid embedding.")
    return np.asarray(vector, dtype=np.float32)


def _build_index(
    fingerprint: str,
    chunks: list[str],
    source_files: list[str],
    page_or_chunks: list[str],
) -> VectorIndex:
    """Compute chunk embeddings and persist the full index in one compressed file."""
    vectors = [_embed(chunk) for chunk in chunks]
    if any(
        vector.ndim != 1 or vector.size != vectors[0].size
        for vector in vectors
    ):
        raise RuntimeError("Ollama returned embeddings with inconsistent dimensions.")
    embeddings = np.stack(vectors).astype(np.float32, copy=False)

    np.savez_compressed(
        CACHE_PATH,
        fingerprint=np.asarray(fingerprint),
        chunks=np.asarray(chunks, dtype=np.str_),
        source_file=np.asarray(source_files, dtype=np.str_),
        page_or_chunk=np.asarray(page_or_chunks, dtype=np.str_),
        embeddings=embeddings,
    )
    return VectorIndex(chunks, source_files, page_or_chunks, embeddings)


def _get_index(rebuild_index: bool = False) -> VectorIndex | None:
    documents = _read_sources()
    chunks, source_files, page_or_chunks = _make_chunks(documents)
    if not chunks:
        return None

    fingerprint = _fingerprint(documents, chunks)
    if not rebuild_index:
        cached_index = _load_cached_index(
            fingerprint,
            chunks,
            source_files,
            page_or_chunks,
        )
        if cached_index is not None:
            return cached_index
    return _build_index(fingerprint, chunks, source_files, page_or_chunks)


def rebuild_directory_vector_index() -> str:
    """Force an embedding refresh and report the resulting passage count."""
    index = _get_index(rebuild_index=True)
    if index is None:
        return "No supported PDF or TXT documents were found to index."
    return f"Vector index rebuilt with {len(index.chunks)} passages."


def _search(query: str, top_k: int, rebuild_index: bool) -> str:
    if not query.strip():
        return "Please provide a question to search."
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    vector_index = _get_index(rebuild_index=rebuild_index)
    if vector_index is None:
        return "No campus or directory documents are available to search."

    query_vector = _embed(query)
    if query_vector.ndim != 1 or query_vector.size != vector_index.embeddings.shape[1]:
        raise RuntimeError("Ollama returned a query embedding with an unexpected shape.")

    denominators = (
        np.linalg.norm(vector_index.embeddings, axis=1) * np.linalg.norm(query_vector)
    )
    similarities = np.divide(
        vector_index.embeddings @ query_vector,
        denominators,
        out=np.zeros(len(vector_index.chunks), dtype=np.float32),
        where=denominators != 0,
    )
    best_indices = np.argsort(similarities)[::-1][:top_k]
    return "\n\n".join(
        (
            f"[{position}. Score: {similarities[chunk_index]:.3f} | "
            f"Source: {vector_index.source_files[chunk_index]} | "
            f"Page/Chunk: {vector_index.page_or_chunks[chunk_index]}]\n"
            f"{vector_index.chunks[chunk_index]}"
        )
        for position, chunk_index in enumerate(best_indices, start=1)
    )


def search_directory_vectors(
    query: str,
    top_k: int = 4,
    rebuild_index: bool = False,
) -> str:
    """Return the most relevant directory and campus passages with provenance."""
    return _search(query, top_k, rebuild_index)


def search_campus_docs(query: str, top_k: int = 3) -> str:
    """Retrieve relevant passages from the locally indexed campus documents."""
    return _search(query, top_k, rebuild_index=False)
