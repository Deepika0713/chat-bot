"""Standalone FastMCP gateway for campus RAG and student API services."""

from __future__ import annotations

import json
from typing import Any

import requests
from fastmcp import FastMCP

from chatbot.rag_engine import (
    build_or_load_index,
    get_index_stats as _get_index_stats,
    search_multimodal_docs_with_meta,
    sync_and_index_files,
)


API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 10
rag_mcp = FastMCP("PDF-RAG-Server")
api_mcp = FastMCP("Student-API-Server")
gateway = FastMCP("Campus-FastMCP-Gateway")


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _api_error(exc: requests.RequestException) -> dict[str, str]:
    return {
        "error": (
            f"Student API is unavailable at {API_BASE_URL}. "
            "Start it with 'uvicorn api.main:app --reload'. "
            f"Details: {exc}"
        )
    }


@rag_mcp.tool()
def search_pdf_records(query: str, top_k: int = 4) -> str:
    """Search indexed campus PDFs and documents with multimodal RAG."""
    metadata = search_multimodal_docs_with_meta(query, top_k)
    return _json_text(
        {
            "formatted_text": metadata["formatted_text"],
            "chunks_matched": metadata["chunks_matched"],
            "total_chunks": metadata["total_chunks"],
            "sources": metadata["sources"],
            "avg_relevance_pct": metadata["avg_relevance_pct"],
            "top_relevance_pct": metadata["top_relevance_pct"],
        }
    )


@rag_mcp.tool()
def rebuild_pdf_index() -> str:
    """Force a complete PDF/document re-index and return its chunk summary."""
    return build_or_load_index(force_rebuild=True)


@rag_mcp.tool()
def sync_rag_files(force_full_rebuild: bool = False) -> str:
    """Incrementally sync tracked sources or force all embeddings to be rebuilt."""
    return json.dumps(
        sync_and_index_files(force_full_rebuild=force_full_rebuild),
        ensure_ascii=False,
        indent=2,
    )


@rag_mcp.resource("rag://index/stats")
def get_index_stats() -> str:
    """Return live Chroma counts, file hashes, delta stats, and embedding model."""
    return _json_text(_get_index_stats())


@api_mcp.tool()
def check_roll_exists(rollno: int) -> str:
    """Check whether a roll number exists in the live student API."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/students/{rollno}",
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return _json_text(_api_error(exc))
    if response.status_code == 200:
        return _json_text({"exists": True, "student": response.json()})
    if response.status_code == 404:
        return _json_text({"exists": False})
    return _json_text(
        {
            "error": f"Student API returned HTTP {response.status_code}.",
            "detail": response.text,
        }
    )


@api_mcp.tool()
def register_student(
    rollno: int,
    name: str,
    fname: str,
    gender: str,
    age: int | None = None,
    branch: str | None = None,
) -> str:
    """Register a student through the live student API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/students",
            json={
                "rollno": rollno,
                "name": name,
                "fname": fname,
                "gender": gender,
                "age": age,
                "branch": branch,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return _json_text(_api_error(exc))
    if response.status_code == 201:
        return _json_text({"status": "created", "student": response.json()})
    return _json_text(
        {
            "status": "error",
            "http_status": response.status_code,
            "detail": response.text,
        }
    )


@api_mcp.tool()
def lookup_students(
    rollno: int | None = None,
    gender: str | None = None,
    branch: str | None = None,
) -> str:
    """List live API students, optionally filtering by roll number or details."""
    params: dict[str, int | str] = {}
    if rollno is not None:
        params["rollno"] = rollno
    if gender is not None:
        params["gender"] = gender
    if branch is not None:
        params["branch"] = branch
    try:
        response = requests.get(
            f"{API_BASE_URL}/students",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return _json_text(_api_error(exc))
    if response.status_code == 200:
        return _json_text(response.json())
    return _json_text(
        {
            "error": f"Student API returned HTTP {response.status_code}.",
            "detail": response.text,
        }
    )


@api_mcp.resource("students://directory/live")
def get_live_student_directory() -> str:
    """Fetch the live student directory, reporting API outages as JSON."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/students",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return _json_text(
            {
                "status": "offline",
                "students": [],
                "error": _api_error(exc)["error"],
            }
        )
    return _json_text(response.json())


gateway.mount(
    rag_mcp,
    tool_names={
        "search_pdf_records": "rag_search_pdf_records",
        "rebuild_pdf_index": "rag_rebuild_pdf_index",
        "sync_rag_files": "rag_sync_rag_files",
    },
)
gateway.mount(
    api_mcp,
    tool_names={
        "check_roll_exists": "api_check_roll_exists",
        "register_student": "api_register_student",
        "lookup_students": "api_lookup_students",
    },
)


if __name__ == "__main__":
    gateway.run()
