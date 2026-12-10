"""Local PDF retrieval with embedded-image OCR and Ollama embeddings."""

from __future__ import annotations

import csv
import hashlib
import importlib
import io
import json
import os
import re
import threading
import warnings
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from xml.etree import ElementTree

import chromadb
import numpy as np
import ollama
import pdfplumber
from docx import Document
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader


ROOT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIRECTORY_PDF = ROOT_DIR / "student_directory_records.pdf"
EXISTING_DIRECTORY_PDF = Path(__file__).with_name("Student Directory Records.pdf")
DOCS_DIR = ROOT_DIR / "docs"
CHATBOT_DIR = Path(__file__).resolve().parent
HANDBOOK_PATH = ROOT_DIR / "knowledge" / "campus_handbook.txt"
UPLOADED_DIR = ROOT_DIR / "uploaded_docs"
CHROMA_STORAGE_PATH = "./chroma_db"
CHROMA_COLLECTION_NAME = "campus_multimodal_rag"
MANIFEST_COLLECTION_NAME = "file_manifest"
SYNC_STATE_ID = "__last_sync__"

EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_IMAGE_WIDTH = 80
MIN_IMAGE_HEIGHT = 80
OCR_PIPELINE_VERSION = "rapidocr-onnxruntime-easyocr-fallback-v1"
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".csv",
    ".txt",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}

_OCR_ENGINE: Any | None = None
_OCR_ENGINE_NAME = "not used"
_INDEX_LOCK = threading.RLock()
client = chromadb.PersistentClient(path=CHROMA_STORAGE_PATH)
collection = client.get_or_create_collection(
    name=CHROMA_COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
    embedding_function=None,
)
file_manifest = client.get_or_create_collection(
    name=MANIFEST_COLLECTION_NAME,
    embedding_function=None,
)


@dataclass(frozen=True)
class IndexChunk:
    text: str
    source_file: str
    page_number: str
    content_type: str
    chunk_id: str = ""


@dataclass
class VectorIndex:
    chunks: list[IndexChunk]
    embeddings: np.ndarray
    file_paths: list[str]
    file_hashes: list[str]
    skipped_images: int = 0
    ocr_engine: str = "not used"
    file_records: list[dict[str, Any]] | None = None
    last_embeddings_computed: int = 0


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
    """Find all supported sources, including legacy reference locations."""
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

    for directory in (DOCS_DIR, UPLOADED_DIR, CHATBOT_DIR):
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*"), key=lambda item: str(item).casefold()):
            resolved_path = path.resolve()
            if (
                path.is_file()
                and path.suffix.casefold() in SUPPORTED_EXTENSIONS
                and resolved_path not in seen
            ):
                paths.append(path)
                seen.add(resolved_path)
    return paths


def _source_files() -> list[tuple[Path, bytes, str]]:
    """Read tracked sources once and compute their content hashes."""
    sources: list[tuple[Path, bytes, str]] = []
    for path in _source_paths():
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        sources.append((path, content, digest))
    return sources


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


def _new_chunk(
    path: Path,
    text: str,
    page_number: str,
    content_type: str = "TEXT",
) -> IndexChunk:
    return IndexChunk(
        text=text,
        source_file=_relative_source(path),
        page_number=page_number,
        content_type=content_type,
    )


def _clean_table_cell(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("|", "\\|").split())


def _render_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(row[: len(headers)]) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line, *body_lines])


def _table_chunks(
    path: Path,
    headers: list[Any],
    rows: list[tuple[int, list[Any]]],
    label_for_range: Callable[[int, int], str],
    content_type: str = "TABLE",
) -> list[IndexChunk]:
    """Split tables by rows, repeating headers and source labels per chunk."""
    column_count = max(
        len(headers),
        max((len(row) for _, row in rows), default=0),
    )
    if not column_count:
        return []
    clean_headers = [
        _clean_table_cell(cell) or f"Column {number}"
        for number, cell in enumerate(headers, start=1)
    ]
    clean_headers.extend(
        f"Column {number}"
        for number in range(len(clean_headers) + 1, column_count + 1)
    )
    clean_rows = [
        [
            _clean_table_cell(cell)
            for cell in row + [""] * (column_count - len(row))
        ]
        for _, row in rows
    ]
    if not rows:
        label = label_for_range(1, 1)
        text = f"{label}\n{_render_table(clean_headers, [])}\nNo data rows."
        return [_new_chunk(path, text, label, content_type)]

    chunks: list[IndexChunk] = []
    row_index = 0
    while row_index < len(rows):
        first_row_number = rows[row_index][0]
        selected: list[list[str]] = []
        end_index = row_index
        while end_index < len(rows):
            candidate = selected + [clean_rows[end_index]]
            last_row_number = rows[end_index][0]
            label = label_for_range(first_row_number, last_row_number)
            candidate_text = (
                f"{label}\n{_render_table(clean_headers, candidate)}"
            )
            if selected and len(candidate_text) > CHUNK_SIZE:
                break
            selected = candidate
            end_index += 1
        last_row_number = rows[end_index - 1][0]
        label = label_for_range(first_row_number, last_row_number)
        chunks.append(
            _new_chunk(
                path,
                f"{label}\n{_render_table(clean_headers, selected)}",
                label,
                content_type,
            )
        )
        row_index = end_index
    return chunks


def _looks_like_chart_visual(text: str) -> bool:
    if not text:
        return False
    chart_terms = re.search(
        r"\b(chart|graph|plot|legend|x[- ]axis|y[- ]axis|axis|trend|series|"
        r"percentage|percent|data points?)\b",
        text,
        flags=re.IGNORECASE,
    )
    percentage = re.search(r"\b\d+(?:[.,]\d+)?\s*%", text)
    numeric_values = re.findall(r"\b\d+(?:[.,]\d+)?\b", text)
    return bool(chart_terms or percentage or len(numeric_values) >= 5)


def _extract_image_chunk(
    path: Path,
    image_bytes: bytes,
    location: str,
    label: str,
    seen_image_hashes: set[str],
) -> tuple[IndexChunk | None, bool, bool]:
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    if image_hash in seen_image_hashes:
        return None, False, False
    seen_image_hashes.add(image_hash)
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            width, height = image.size
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                return None, True, False
            image_array = np.array(image.convert("RGB"))
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ) as exc:
        warnings.warn(
            f"Skipping unreadable image in {_relative_source(path)} "
            f"({location}): {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None, True, False

    ocr_text = _extract_ocr_text(image_array)
    content_type = "CHART" if _looks_like_chart_visual(ocr_text) else "IMAGE"
    cue = (
        "Visual / Chart / Embedded Image"
        if label == "PDF" or content_type == "CHART"
        else "Image"
    )
    image_text = (
        f"[{label} {cue} | {path.name} | {location} "
        f"| {width}x{height}]"
    )
    if ocr_text:
        image_text += f"\nOCR text: {ocr_text}"
    else:
        image_text += "\nNo readable text detected; visual object indexed."
    return _new_chunk(path, image_text, location, content_type), False, True


def _chart_reference(reference: Any) -> str | None:
    if reference is None:
        return None
    formula = getattr(reference, "f", None)
    return str(formula) if formula else None


def _chart_reference_values(reference: Any, workbook: Any) -> str | None:
    formula = _chart_reference(reference)
    if formula is None:
        return None
    match = re.fullmatch(
        r"=?'?(.*?)'?!\$?([A-Z]+\$?\d+(?::\$?[A-Z]+\$?\d+)?)",
        formula,
    )
    if not match:
        return formula
    sheet_name, cell_range = match.groups()
    worksheet = workbook[sheet_name] if sheet_name in workbook.sheetnames else None
    if worksheet is None:
        return formula
    min_col, min_row, max_col, max_row = range_boundaries(cell_range)
    values = [
        cell
        for row in worksheet.iter_rows(
            min_col=min_col,
            min_row=min_row,
            max_col=max_col,
            max_row=max_row,
            values_only=True,
        )
        for cell in row
    ]
    rendered = ", ".join(str(value) for value in values[:100] if value is not None)
    if len(values) > 100:
        rendered += ", ..."
    return f"{formula} (values: {rendered or 'empty'})"


def _spreadsheet_chart_text(
    chart: Any,
    worksheet: Any,
    number: int,
) -> str:
    sheet_name = worksheet.title
    chart_type = type(chart).__name__
    title = ""
    title_text = getattr(getattr(getattr(chart, "title", None), "tx", None), "rich", None)
    if title_text is not None:
        title = " ".join(
            run.t
            for paragraph in getattr(title_text, "p", [])
            for run in getattr(paragraph, "r", [])
            if isinstance(getattr(run, "t", None), str)
        )
    series_lines = []
    for series_number, series in enumerate(getattr(chart, "ser", []), start=1):
        title_data = getattr(series, "tx", None)
        series_title = getattr(title_data, "v", None)
        if not series_title:
            series_title = _chart_reference(
                getattr(title_data, "strRef", None)
            )
        category = getattr(series, "cat", None)
        values = getattr(series, "val", None)
        category_ref = (
            _chart_reference_values(getattr(category, "strRef", None), worksheet.parent)
            or _chart_reference_values(
                getattr(category, "numRef", None),
                worksheet.parent,
            )
        )
        value_ref = (
            _chart_reference_values(getattr(values, "numRef", None), worksheet.parent)
            or _chart_reference_values(
                getattr(values, "strRef", None),
                worksheet.parent,
            )
        )
        series_lines.append(
            f"Series {series_number}: {series_title or 'unnamed'}; "
            f"categories: {category_ref or 'not available'}; "
            f"values: {value_ref or 'not available'}"
        )
    return "\n".join(
        [
            f"[XLSX Chart | {sheet_name} | Chart {number}]",
            f"Type: {chart_type}",
            f"Title: {title or 'Untitled chart'}",
            *series_lines,
        ]
    )


def _extract_pdf_chunks(
    path: Path,
    pdf_bytes: bytes,
) -> tuple[list[IndexChunk], int, bool]:
    """Extract PDF page text, structured tables, and OCR from embedded images."""
    chunks: list[IndexChunk] = []
    skipped_images = 0
    used_ocr = False
    image_hashes: set[str] = set()
    reader = PdfReader(io.BytesIO(pdf_bytes))
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as plumber_pdf:
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for number, text_chunk in enumerate(_split_into_chunks(page_text), start=1):
                chunks.append(
                    _new_chunk(
                        path,
                        text_chunk,
                        f"{page_number} (chunk {number})",
                    )
                )

            if page_number <= len(plumber_pdf.pages):
                table_page = plumber_pdf.pages[page_number - 1]
                for table_number, table in enumerate(
                    table_page.extract_tables() or [],
                    start=1,
                ):
                    if not table:
                        continue
                    headers = table[0] or []
                    rows = [
                        (row_number, row or [])
                        for row_number, row in enumerate(table[1:], start=2)
                    ]
                    label = f"[PDF Table | {path.name} | Page {page_number}]"
                    chunks.extend(
                        _table_chunks(
                            path,
                            headers,
                            rows,
                            lambda _start, _end, text=label: text,
                        )
                    )

            for image_file in page.images:
                chunk, skipped, used = _extract_image_chunk(
                    path,
                    image_file.data,
                    f"Page {page_number}",
                    "PDF",
                    image_hashes,
                )
                skipped_images += int(skipped)
                used_ocr |= used
                if chunk is not None:
                    chunks.append(chunk)
    return chunks, skipped_images, used_ocr


def _extract_docx_chunks(path: Path, content: bytes) -> tuple[list[IndexChunk], int, bool]:
    document = Document(io.BytesIO(content))
    chunks: list[IndexChunk] = []
    prose = []
    for paragraph in document.paragraphs:
        text = " ".join(paragraph.text.split())
        if not text:
            continue
        style = getattr(paragraph.style, "name", "")
        prose.append(f"[{style}] {text}" if style.startswith("Heading") else text)
    for number, text_chunk in enumerate(
        _split_into_chunks("\n".join(prose)),
        start=1,
    ):
        chunks.append(_new_chunk(path, text_chunk, f"document chunk {number}"))

    for table_number, table in enumerate(document.tables, start=1):
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        if rows:
            chunks.extend(
                _table_chunks(
                    path,
                    rows[0],
                    [
                        (row_number, row)
                        for row_number, row in enumerate(rows[1:], start=2)
                    ],
                    lambda start, end, number=table_number: (
                        f"[DOCX Table {number} | Rows {start}-{end}]"
                    ),
                )
            )

    skipped_images = 0
    used_ocr = False
    image_hashes: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        media_files = sorted(
            name for name in archive.namelist()
            if name.startswith("word/media/")
        )
        for number, member in enumerate(media_files, start=1):
            chunk, skipped, used = _extract_image_chunk(
                path,
                archive.read(member),
                f"Embedded object {number}",
                "DOCX Embedded",
                image_hashes,
            )
            skipped_images += int(skipped)
            used_ocr |= used
            if chunk is not None:
                chunks.append(chunk)

        chart_files = sorted(
            name for name in archive.namelist()
            if re.fullmatch(r"word/charts/chart\d+\.xml", name)
        )
        for number, member in enumerate(chart_files, start=1):
            root = ElementTree.fromstring(archive.read(member))
            values = [
                element.text.strip()
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] in {"t", "v"}
                and element.text
                and element.text.strip()
            ]
            chart_text = (
                f"[DOCX Chart | {path.name} | Chart {number}]\n"
                + "Chart labels and values: "
                + ", ".join(dict.fromkeys(values))
            )
            chunks.append(
                _new_chunk(path, chart_text, f"chart {number}", "CHART")
            )
    return chunks, skipped_images, used_ocr


def _extract_xlsx_chunks(
    path: Path,
    content: bytes,
) -> tuple[list[IndexChunk], int, bool]:
    workbook = load_workbook(io.BytesIO(content), data_only=False)
    chunks: list[IndexChunk] = []
    skipped_images = 0
    used_ocr = False
    image_hashes: set[str] = set()
    for worksheet in workbook.worksheets:
        nonempty_rows = [
            (row_number, list(row))
            for row_number, row in enumerate(
                worksheet.iter_rows(values_only=True),
                start=1,
            )
            if any(cell is not None for cell in row)
        ]
        if nonempty_rows:
            headers = nonempty_rows[0][1]
            chunks.extend(
                _table_chunks(
                    path,
                    headers,
                    nonempty_rows[1:],
                    lambda start, end, name=worksheet.title: (
                        f"[Table/Sheet {name} | Rows {start}-{end}]"
                    ),
                )
            )

        for chart_number, chart in enumerate(
            getattr(worksheet, "_charts", []),
            start=1,
        ):
            chunks.append(
                _new_chunk(
                    path,
                    _spreadsheet_chart_text(chart, worksheet, chart_number),
                    f"{worksheet.title} chart {chart_number}",
                    "CHART",
                )
            )

        for image_number, image in enumerate(
            getattr(worksheet, "_images", []),
            start=1,
        ):
            chunk, skipped, used = _extract_image_chunk(
                path,
                image._data(),
                f"Sheet {worksheet.title}, image {image_number}",
                "XLSX Embedded",
                image_hashes,
            )
            skipped_images += int(skipped)
            used_ocr |= used
            if chunk is not None:
                chunks.append(chunk)
    workbook.close()
    return chunks, skipped_images, used_ocr


def _extract_csv_chunks(path: Path, content: bytes) -> list[IndexChunk]:
    text = content.decode("utf-8-sig")
    table = list(csv.reader(io.StringIO(text)))
    if not table:
        return []
    return _table_chunks(
        path,
        table[0],
        [
            (row_number, row)
            for row_number, row in enumerate(table[1:], start=2)
        ],
        lambda start, end: f"[Table/Sheet {path.name} | Rows {start}-{end}]",
    )


def _extract_file_chunks(
    path: Path,
    content: bytes,
) -> tuple[list[IndexChunk], int, bool]:
    extension = path.suffix.casefold()
    if extension == ".pdf":
        return _extract_pdf_chunks(path, content)
    if extension == ".docx":
        return _extract_docx_chunks(path, content)
    if extension == ".xlsx":
        return _extract_xlsx_chunks(path, content)
    if extension == ".csv":
        return _extract_csv_chunks(path, content), 0, False
    if extension in {".txt", ".md"}:
        text = content.decode("utf-8-sig")
        return [
            _new_chunk(path, chunk, f"chunk {number}")
            for number, chunk in enumerate(_split_into_chunks(text), start=1)
        ], 0, False
    if extension in {".png", ".jpg", ".jpeg", ".webp"}:
        chunk, skipped, used = _extract_image_chunk(
            path,
            content,
            "standalone image",
            "Standalone",
            set(),
        )
        return ([chunk] if chunk is not None else []), int(skipped), used
    raise ValueError(f"Unsupported indexed file type: {path.suffix}")


def _embed(text: str) -> np.ndarray:
    result = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    vector = result.get("embedding")
    if not isinstance(vector, list) or not vector:
        raise RuntimeError("Ollama returned an empty or invalid embedding.")
    return np.asarray(vector, dtype=np.float32)


def _absolute_source(path: Path) -> str:
    return os.path.normpath(os.path.abspath(os.fspath(path)))


def _chunk_id(file_path: str, file_hash: str, position: int) -> str:
    path_hash = hashlib.sha256(file_path.encode("utf-8")).hexdigest()
    return f"{path_hash}_{file_hash}_{position}"


def _manifest_records() -> dict[str, dict[str, Any]]:
    stored = file_manifest.get(
        where={"record_type": "file"},
        include=["metadatas"],
    )
    ids = stored.get("ids", [])
    metadatas = stored.get("metadatas") or []
    return {
        file_path: {**metadata, "file_path": file_path}
        for file_path, metadata in zip(ids, metadatas)
        if metadata is not None
    }


def _last_sync_state() -> dict[str, Any]:
    stored = file_manifest.get(ids=[SYNC_STATE_ID], include=["metadatas"])
    metadatas = stored.get("metadatas") or []
    if not metadatas or metadatas[0] is None:
        return {}
    metadata = metadatas[0]
    report_json = metadata.get("last_sync_report")
    report = json.loads(report_json) if isinstance(report_json, str) else {}
    return {
        "last_embeddings_computed": int(
            metadata.get("last_embeddings_computed", 0)
        ),
        "last_sync_report": report,
    }


def _save_file_manifest(file_path: str, record: dict[str, Any]) -> None:
    metadata = {
        "record_type": "file",
        "file_path": file_path,
        "filename": str(record["filename"]),
        "file_type": str(record["file_type"]),
        "sha256": str(record["sha256"]),
        "indexed_at": str(record["indexed_at"]),
        "chunk_count": int(record["chunk_count"]),
        "skipped_images": int(record["skipped_images"]),
        "ocr_engine": str(record["ocr_engine"]),
    }
    file_manifest.upsert(
        ids=[file_path],
        embeddings=[[0.0]],
        documents=[file_path],
        metadatas=[metadata],
    )


def _save_sync_state(report: dict[str, Any]) -> None:
    state = {
        "record_type": "sync_state",
        "last_embeddings_computed": int(report["embeddings_computed_count"]),
        "last_sync_report": json.dumps(report, ensure_ascii=False),
    }
    file_manifest.upsert(
        ids=[SYNC_STATE_ID],
        embeddings=[[0.0]],
        documents=["Last RAG file sync report"],
        metadatas=[state],
    )


@contextmanager
def _process_index_lock():
    lock_path = Path(CHROMA_STORAGE_PATH) / "index.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0, 2)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _content_type(kind: str) -> str:
    return {
        "RAG-IMAGE": "IMAGE",
        "RAG-CHART": "CHART",
        "RAG-TABLE": "TABLE",
    }.get(kind, "TEXT")


def _index_from_collection() -> VectorIndex:
    stored = collection.get(
        include=["documents", "metadatas", "embeddings"],
    )
    ids = stored.get("ids", [])
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    raw_embeddings = stored.get("embeddings")
    chunks: list[IndexChunk] = []
    for position, metadata in enumerate(metadatas):
        if metadata is None:
            continue
        chunks.append(
            IndexChunk(
                text=str(documents[position] or ""),
                source_file=str(metadata.get("source_label", metadata["source_file"])),
                page_number=str(metadata.get("page_or_section", "")),
                content_type=_content_type(str(metadata.get("kind", "RAG-TEXT"))),
                chunk_id=ids[position],
            )
        )
    embeddings = (
        np.asarray(raw_embeddings, dtype=np.float32)
        if raw_embeddings is not None and len(raw_embeddings)
        else np.empty((0, 0), dtype=np.float32)
    )
    manifest = _manifest_records()
    state = _last_sync_state()
    file_records: list[dict[str, Any]] = []
    for file_path, record in manifest.items():
        file_chunks = collection.get(
            where={"source_path": file_path},
            include=[],
        )
        file_records.append(
            {
                **record,
                "chunk_ids": file_chunks.get("ids", []),
            }
        )
    engines = list(
        dict.fromkeys(
            record["ocr_engine"]
            for record in manifest.values()
            if record.get("ocr_engine") != "not used"
        )
    )
    return VectorIndex(
        chunks=chunks,
        embeddings=embeddings,
        file_paths=list(manifest),
        file_hashes=[record["sha256"] for record in manifest.values()],
        skipped_images=sum(
            int(record.get("skipped_images", 0)) for record in manifest.values()
        ),
        ocr_engine=", ".join(engines) or "not used",
        file_records=file_records,
        last_embeddings_computed=state.get("last_embeddings_computed", 0),
    )


def _sync_and_load(
    force_full_rebuild: bool = False,
    persist_noop_report: bool = False,
) -> tuple[VectorIndex, dict[str, Any]]:
    with _INDEX_LOCK, _process_index_lock():
        sources = _source_files()
        source_by_path = {
            _absolute_source(path): (path, content, digest)
            for path, content, digest in sources
        }
        previous_files = _manifest_records()
        newly_embedded: list[str] = []
        reembedded_modified: list[str] = []
        skipped_unchanged: list[str] = []
        statuses: list[dict[str, Any]] = []
        embeddings_computed = 0

        for file_path, (path, content, digest) in source_by_path.items():
            previous = previous_files.get(file_path)
            unchanged = (
                previous is not None
                and previous.get("sha256") == digest
                and not force_full_rebuild
            )
            if unchanged:
                record = previous
                skipped_unchanged.append(file_path)
                status = "skipped unchanged"
            else:
                extracted, skipped_images, used_ocr = _extract_file_chunks(
                    path,
                    content,
                )
                chunk_ids: list[str] = []
                vectors: list[list[float]] = []
                metadatas: list[dict[str, Any]] = []
                documents: list[str] = []
                kind_by_content_type = {
                    "IMAGE": "RAG-IMAGE",
                    "CHART": "RAG-CHART",
                    "TABLE": "RAG-TABLE",
                }
                for position, chunk in enumerate(extracted, start=1):
                    vector = _embed(chunk.text)
                    chunk_ids.append(_chunk_id(file_path, digest, position))
                    vectors.append(vector.astype(float).tolist())
                    documents.append(chunk.text)
                    metadatas.append(
                        {
                            "source_file": path.name,
                            "source_label": _relative_source(path),
                            "source_path": file_path,
                            "file_type": path.suffix.casefold(),
                            "page_or_section": chunk.page_number,
                            "kind": kind_by_content_type.get(
                                chunk.content_type,
                                "RAG-TEXT",
                            ),
                            "sha256": digest,
                        }
                    )

                if vectors and len({len(vector) for vector in vectors}) != 1:
                    raise RuntimeError(
                        f"Ollama returned inconsistent embeddings for {file_path}."
                    )

                collection.delete(where={"source_path": file_path})
                if chunk_ids:
                    collection.upsert(
                        ids=chunk_ids,
                        embeddings=vectors,
                        documents=documents,
                        metadatas=metadatas,
                    )
                record = {
                    "filename": path.name,
                    "file_type": path.suffix.casefold(),
                    "sha256": digest,
                    "indexed_at": datetime.now(timezone.utc).isoformat(),
                    "chunk_count": len(chunk_ids),
                    "skipped_images": skipped_images,
                    "ocr_engine": _OCR_ENGINE_NAME if used_ocr else "not used",
                }
                _save_file_manifest(file_path, record)
                embeddings_computed += len(chunk_ids)
                if previous is None:
                    newly_embedded.append(file_path)
                    status = "embedded new"
                else:
                    reembedded_modified.append(file_path)
                    status = (
                        "re-embedded (full)"
                        if force_full_rebuild
                        else "re-embedded modified"
                    )

            statuses.append(
                {
                    "file_path": file_path,
                    "filename": record["filename"],
                    "status": status,
                    "chunk_count": int(record["chunk_count"]),
                    "sha256": record["sha256"],
                }
            )

        deleted_paths = sorted(set(previous_files) - set(source_by_path))
        for file_path in deleted_paths:
            record = previous_files[file_path]
            collection.delete(where={"source_path": file_path})
            file_manifest.delete(ids=[file_path])
            statuses.append(
                {
                    "file_path": file_path,
                    "filename": record.get("filename", Path(file_path).name),
                    "status": "removed deleted",
                    "chunk_count": int(record.get("chunk_count", 0)),
                    "sha256": record.get("sha256", ""),
                }
            )

        report = {
            "newly_embedded_files": newly_embedded,
            "reembedded_modified_files": reembedded_modified,
            "skipped_unchanged_files": skipped_unchanged,
            "removed_deleted_files": deleted_paths,
            "embeddings_computed_count": embeddings_computed,
            "file_statuses": statuses,
            "force_full_rebuild": force_full_rebuild,
            "synced_at": datetime.now(timezone.utc).isoformat(),
        }
        files_changed = bool(
            newly_embedded or reembedded_modified or deleted_paths
        )
        state = _last_sync_state()
        if files_changed or force_full_rebuild or persist_noop_report or not state:
            _save_sync_state(report)

        return _index_from_collection(), report


def sync_and_index_files(force_full_rebuild: bool = False) -> dict[str, Any]:
    """Incrementally sync tracked files and report exactly which files changed."""
    _, report = _sync_and_load(
        force_full_rebuild=force_full_rebuild,
        persist_noop_report=True,
    )
    return report


def _get_or_build_index(force_rebuild: bool = False) -> tuple[VectorIndex, bool]:
    index, report = _sync_and_load(force_full_rebuild=force_rebuild)
    loaded = report["embeddings_computed_count"] == 0
    return index, loaded


def build_or_load_index(force_rebuild: bool = False) -> str:
    """Sync the supported source set and return a detailed JSON summary."""
    report = sync_and_index_files(force_full_rebuild=force_rebuild)
    return json.dumps(report, ensure_ascii=False, indent=2)


def get_index_stats() -> dict[str, Any]:
    """Return live Chroma counts, per-file hashes, and the last delta report."""
    _get_or_build_index()
    stored = collection.get(include=["metadatas"])
    metadatas = stored.get("metadatas") or []
    kind_counts: dict[str, int] = {}
    for metadata in metadatas:
        if metadata is not None:
            kind = str(metadata.get("kind", "unknown"))
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
    manifest = _manifest_records()
    state = _last_sync_state()
    chunk_ids_by_path: dict[str, list[str]] = {}
    for file_path in manifest:
        result = collection.get(
            where={"source_path": file_path},
            include=[],
        )
        chunk_ids_by_path[file_path] = result.get("ids", [])
    files = [
        {
            "file_path": file_path,
            "filename": record["filename"],
            "file_type": record["file_type"],
            "sha256": record["sha256"],
            "indexed_at": record["indexed_at"],
            "chunk_count": int(record["chunk_count"]),
            "chunk_ids": chunk_ids_by_path[file_path],
        }
        for file_path, record in manifest.items()
    ]
    return {
        "total_chunks": collection.count(),
        "total_indexed_text_chunks": kind_counts.get("RAG-TEXT", 0)
        + kind_counts.get("RAG-TABLE", 0),
        "embedded_image_chunks": kind_counts.get("RAG-IMAGE", 0)
        + kind_counts.get("RAG-CHART", 0),
        "chunks_by_kind": kind_counts,
        "cached_files": list(manifest),
        "cached_file_count": len(manifest),
        "files": files,
        "last_embeddings_computed": state.get("last_embeddings_computed", 0),
        "last_delta_sync_stats": state.get("last_sync_report", {}),
        "storage_path": CHROMA_STORAGE_PATH,
        "collection_name": CHROMA_COLLECTION_NAME,
        "embedding_model": EMBED_MODEL,
    }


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

    _get_or_build_index()
    total_count = collection.count()
    if not total_count:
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
    result = collection.query(
        query_embeddings=[query_vector.astype(float).tolist()],
        n_results=min(top_k, total_count),
        include=["documents", "metadatas", "distances"],
    )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    matches = [
        (document, metadata, float(distance))
        for document, metadata, distance in zip(documents, metadatas, distances)
        if metadata is not None
    ]
    similarities = [
        max(0.0, min(1.0, 1.0 - distance))
        for _, _, distance in matches
    ]
    total_similarity = sum(similarities)
    sources: list[dict[str, Any]] = []
    formatted_results: list[str] = []
    for position, ((document, metadata, distance), similarity) in enumerate(
        zip(matches, similarities),
        start=1,
    ):
        source = str(metadata.get("source_label", metadata["source_file"]))
        page = str(metadata.get("page_or_section", ""))
        kind = str(metadata.get("kind", "RAG-TEXT"))
        source_data = {
            "source": source,
            "page": page,
            "kind": kind,
            "similarity": similarity,
            "score": similarity,
            "share_pct": (
                round(similarity / total_similarity * 100.0, 1)
                if total_similarity
                else 0.0
            ),
            "relevance_pct": round(similarity * 100.0, 1),
            "preview": str(document)[:240],
        }
        sources.append(source_data)
        formatted_results.append(
            f"[{position}. Score: {similarity:.3f} | "
            f"Source: {source} | Page: {page} | Type: {kind}]\n{document}"
        )
    relevance_values = [source["relevance_pct"] for source in sources]
    return {
        "formatted_text": "\n\n".join(formatted_results),
        "chunks_matched": len(sources),
        "total_chunks": total_count,
        "sources": sources,
        "avg_relevance_pct": round(
            sum(relevance_values) / len(relevance_values),
            1,
        )
        if relevance_values
        else 0.0,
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
        chunk
        for chunk in index.chunks
        if chunk.content_type in {"IMAGE", "CHART"}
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
        if chunk.content_type in {"IMAGE", "CHART"}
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
                "kind": (
                    "RAG-CHART"
                    if chunk.content_type == "CHART"
                    else "RAG-IMAGE"
                ),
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
