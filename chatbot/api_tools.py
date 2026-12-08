"""Typed HTTP tools for the local FastAPI student service."""

from typing import Any

import requests

from .rag_engine import (
    answer_directory_record_query,
    answer_pdf_image_query,
    search_multimodal_docs_with_meta,
)
from .telemetry import current_turn_telemetry


API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 10


def _record_fastapi_call(tool: str, endpoint: str) -> None:
    telemetry = current_turn_telemetry()
    if telemetry is None:
        return
    telemetry.add_source(endpoint, "FASTAPI")
    telemetry.record_tool_call(
        tool,
        endpoint,
        chunks_matched=telemetry.chunks_matched,
        total_index_chunks=telemetry.total_index_chunks,
    )


def search_pdf_records(query: str, top_k: int = 4) -> str:
    """Search PDF tables, campus images/OCR, and handbook details with multimodal RAG.

    qwen3:1.7b should call this for student-directory tables, campus images,
    text visible inside images, and campus handbook or other reference details.
    """
    metadata = search_multimodal_docs_with_meta(query, top_k)
    telemetry = current_turn_telemetry()
    if telemetry is not None:
        telemetry.add_rag_results(metadata)
        telemetry.record_tool_call(
            "search_pdf_records",
            "PDF/document multimodal retrieval",
            chunks_matched=int(metadata["chunks_matched"]),
            total_index_chunks=int(metadata["total_chunks"]),
        )
    image_answer = answer_pdf_image_query(query)
    if image_answer is not None:
        return image_answer
    directory_answer = answer_directory_record_query(query)
    if directory_answer is not None:
        return directory_answer
    return str(metadata["formatted_text"])


def _request_error(exc: requests.RequestException) -> dict[str, str]:
    """Return a clear error when the local student API cannot be reached."""
    return {
        "error": (
            f"Student API is unavailable at {API_BASE_URL}. "
            "Start it with 'uvicorn api.main:app --reload'. "
            f"Details: {exc}"
        )
    }


def check_roll_exists(rollno: int) -> dict[str, Any]:
    """Check a roll number before collecting or submitting registration details."""
    _record_fastapi_call("check_roll_exists", "GET /students/{rollno}")
    try:
        response = requests.get(
            f"{API_BASE_URL}/students/{rollno}",
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return _request_error(exc)

    if response.status_code == 200:
        return {"exists": True, "student": response.json()}
    if response.status_code == 404:
        return {"exists": False}
    return {
        "error": f"Student API returned HTTP {response.status_code}.",
        "detail": response.text,
    }


def register_student(
    rollno: int,
    name: str,
    fname: str,
    gender: str,
    age: int | None = None,
    branch: str | None = None,
) -> dict[str, Any]:
    """Create a student after required details and user confirmation are collected."""
    payload = {
        "rollno": rollno,
        "name": name,
        "fname": fname,
        "gender": gender,
        "age": age,
        "branch": branch,
    }
    _record_fastapi_call("register_student", "POST /students")
    try:
        response = requests.post(
            f"{API_BASE_URL}/students",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return _request_error(exc)

    if response.status_code == 201:
        return {"status": "created", "student": response.json()}
    return {
        "status": "error",
        "http_status": response.status_code,
        "detail": response.text,
    }


def lookup_students(
    rollno: int | None = None,
    gender: str | None = None,
    branch: str | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Find one student by roll number or list records with optional filters."""
    path = f"{API_BASE_URL}/students"
    params: dict[str, int | str] = {}
    if rollno is not None:
        path = f"{path}/{rollno}"
    else:
        if gender is not None:
            params["gender"] = gender
        if branch is not None:
            params["branch"] = branch

    endpoint = (
        "GET /students/{rollno}"
        if rollno is not None
        else "GET /students"
    )
    _record_fastapi_call("lookup_students", endpoint)
    try:
        response = requests.get(path, params=params, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        return _request_error(exc)

    if response.status_code == 200:
        result = response.json()
        if isinstance(result, (dict, list)):
            return result
        return {"error": "Student API returned an unexpected response."}
    if response.status_code == 404:
        return {"error": f"No student found with roll number {rollno}."}
    return {
        "error": f"Student API returned HTTP {response.status_code}.",
        "detail": response.text,
    }
