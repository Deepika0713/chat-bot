"""Per-turn telemetry and provenance for the local campus chatbot."""

from __future__ import annotations

import html
from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass, field
from typing import Any


BACKEND_STACK = {
    "Chat & Tool Router": "qwen3:1.7b (Ollama) via FastMCP",
    "Vector DB & Metadata Store": (
        "ChromaDB PersistentClient (./chroma_db, cosine)"
    ),
    "Embeddings": "nomic-embed-text (Ollama)",
    "Embedded Image / Chart OCR": "RapidOCR (ONNX Runtime, local CPU)",
    "MCP Tool Gateway": "FastMCP Gateway (stdio, mounted rag and api servers)",
    "Student Producer API": "FastAPI @ http://127.0.0.1:8000",
}


def estimate_tokens(text: str) -> int:
    """Estimate token count with a small non-zero floor."""
    return max(1, int(len(text.split()) * 1.3))


@dataclass
class TurnTelemetry:
    """Mutable details collected while processing one user message."""

    backend_stack: dict[str, str] = field(
        default_factory=lambda: dict(BACKEND_STACK)
    )
    chunks_matched: int = 0
    total_index_chunks: int = 0
    tokens: dict[str, int] = field(
        default_factory=lambda: {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    )
    estimated_tokens: dict[str, bool] = field(
        default_factory=lambda: {
            "prompt_tokens": False,
            "completion_tokens": False,
        }
    )
    sources: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieval_share_pct: list[float] = field(default_factory=list)
    avg_relevance_pct: float = 0.0
    top_relevance_pct: float = 0.0

    def add_token_usage(
        self,
        prompt_eval_count: int | None,
        eval_count: int | None,
        prompt_text: str,
        completion_text: str,
    ) -> None:
        """Accumulate Ollama counts, estimating only missing response values."""
        prompt_is_estimated = prompt_eval_count is None
        completion_is_estimated = eval_count is None
        prompt_tokens = (
            estimate_tokens(prompt_text)
            if prompt_is_estimated
            else max(0, int(prompt_eval_count))
        )
        completion_tokens = (
            estimate_tokens(completion_text)
            if completion_is_estimated
            else max(0, int(eval_count))
        )
        self.tokens["prompt_tokens"] += prompt_tokens
        self.tokens["completion_tokens"] += completion_tokens
        self.tokens["total_tokens"] = (
            self.tokens["prompt_tokens"] + self.tokens["completion_tokens"]
        )
        self.estimated_tokens["prompt_tokens"] |= prompt_is_estimated
        self.estimated_tokens["completion_tokens"] |= completion_is_estimated

    def add_rag_results(self, metadata: dict[str, Any]) -> None:
        """Merge one structured RAG search into the current turn."""
        matched = int(metadata.get("chunks_matched", 0))
        self.chunks_matched += matched
        self.total_index_chunks = max(
            self.total_index_chunks,
            int(metadata.get("total_chunks", 0)),
        )
        results = metadata.get("sources", [])
        if isinstance(results, list):
            self.sources.extend(
                dict(source) for source in results if isinstance(source, dict)
            )
        self.retrieval_share_pct = [
            float(source.get("share_pct", 0.0))
            for source in self.sources
            if (
                source.get("kind")
                in {"RAG-TEXT", "RAG-IMAGE", "RAG-TABLE", "RAG-CHART"}
                and source.get("share_pct") is not None
            )
        ]
        if matched:
            self.avg_relevance_pct = float(
                metadata.get("avg_relevance_pct", self.avg_relevance_pct)
            )
            self.top_relevance_pct = max(
                self.top_relevance_pct,
                float(metadata.get("top_relevance_pct", 0.0)),
            )

    def add_source(
        self,
        source: str,
        kind: str,
        *,
        score: float | None = None,
        share_pct: float | None = None,
        relevance_pct: float | None = None,
        page: str | None = None,
        preview: str | None = None,
    ) -> None:
        """Record a source that was used without inventing retrieval scores."""
        self.sources.append(
            {
                "source": source,
                "page": page,
                "kind": kind,
                "score": score,
                "share_pct": share_pct,
                "relevance_pct": relevance_pct,
                "preview": preview,
            }
        )

    def record_tool_call(
        self,
        tool: str,
        source: str,
        *,
        chunks_matched: int = 0,
        total_index_chunks: int = 0,
    ) -> None:
        """Record a completed or attempted tool call with turn-level stats."""
        self.tool_calls.append(
            {
                "tool": tool,
                "source": source,
                "chunks_matched": chunks_matched,
                "total_index_chunks": total_index_chunks,
                "prompt_tokens": self.tokens["prompt_tokens"],
                "completion_tokens": self.tokens["completion_tokens"],
                "total_tokens": self.tokens["total_tokens"],
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready snapshot of the turn."""
        return asdict(self)

    def to_display_markdown(self) -> str:
        """Render the turn as structured Markdown for the Gradio panel."""
        prompt_label = (
            "Prompt tokens (estimated)"
            if self.estimated_tokens["prompt_tokens"]
            else "Prompt tokens"
        )
        completion_label = (
            "Completion tokens (estimated)"
            if self.estimated_tokens["completion_tokens"]
            else "Completion tokens"
        )
        total_label = (
            "Total tokens (includes estimate)"
            if any(self.estimated_tokens.values())
            else "Total tokens"
        )
        has_rag_results = any(
            source.get("kind")
            in {"RAG-TEXT", "RAG-IMAGE", "RAG-TABLE", "RAG-CHART"}
            for source in self.sources
        )
        average_similarity = (
            f"{self.avg_relevance_pct:.1f}%" if has_rag_results else "N/A"
        )
        top_similarity = (
            f"{self.top_relevance_pct:.1f}%" if has_rag_results else "N/A"
        )
        lines = [
            "### Query retrieval",
            "| Chunks matched | Indexed chunks | Average similarity | Best-match similarity |",
            "| ---: | ---: | ---: | ---: |",
            f"| {self.chunks_matched} | {self.total_index_chunks} | "
            f"{average_similarity} | {top_similarity} |",
            "",
            "Similarity is cosine similarity scaled to 0-100% and clamped. "
            "Retrieval share is each result's portion of the total matched similarity.",
            "",
            "### Token usage",
            "| Prompt | Completion | Total |",
            "| ---: | ---: | ---: |",
            f"| {prompt_label}: {self.tokens['prompt_tokens']} | "
            f"{completion_label}: {self.tokens['completion_tokens']} | "
            f"{total_label}: {self.tokens['total_tokens']} |",
            "",
            "### Backend and models",
            "| Component | Active model or service |",
            "| --- | --- |",
        ]
        lines.extend(
            f"| {html.escape(name)} | {html.escape(backend)} |"
            for name, backend in self.backend_stack.items()
        )
        lines.extend(["", "### Retrieved sources"])
        if self.sources:
            for position, source in enumerate(self.sources, start=1):
                location = str(source.get("source", "Unknown source"))
                page = source.get("page")
                if page:
                    location += f" - {page}"
                location = html.escape(location).replace("|", "&#124;")
                kind = html.escape(str(source.get("kind", "UNKNOWN")))
                score = source.get("score")
                raw_similarity = source.get("similarity")
                relevance = source.get("relevance_pct")
                if relevance is None and score is not None:
                    relevance = max(0.0, min(1.0, float(score))) * 100.0
                if relevance is None and raw_similarity is not None:
                    relevance = max(
                        0.0, min(1.0, float(raw_similarity))
                    ) * 100.0
                share = source.get("share_pct")
                similarity_label = (
                    f"{float(relevance):.1f}%"
                    if relevance is not None
                    else "N/A"
                )
                cosine_label = (
                    f"{float(raw_similarity):.3f}"
                    if raw_similarity is not None
                    else f"{float(score):.3f}"
                    if score is not None
                    else "N/A"
                )
                share_label = (
                    f"{float(share):.1f}%" if share is not None else "N/A"
                )
                lines.append(
                    f"#### {position}. {location} · `{kind}`"
                )
                lines.extend(
                    [
                        "| Query similarity | Cosine score | Retrieval share |",
                        "| ---: | ---: | ---: |",
                        f"| **{similarity_label}** | {cosine_label} | "
                        f"{share_label} |",
                    ]
                )
                preview = source.get("preview")
                if preview:
                    safe_preview = html.escape(str(preview))
                    safe_preview = safe_preview.replace("|", "&#124;")
                    lines.append(f"> {safe_preview.replace(chr(10), ' ')}")
                lines.append("")
        else:
            lines.append("No document or API sources recorded.")

        lines.extend(
            [
                "",
                "### Tool calls",
                "| Tool | Source | Chunks | Tokens |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        if self.tool_calls:
            for call in self.tool_calls:
                lines.append(
                    f"| {html.escape(str(call['tool']))} | "
                    f"{html.escape(str(call['source']))} | "
                    f"{call['chunks_matched']}/{call['total_index_chunks']} | "
                    f"{call['total_tokens']} |"
                )
        else:
            lines.append("| None | No tools called | 0/0 | 0 |")
        return "\n".join(lines)


_CURRENT_TURN: ContextVar[TurnTelemetry | None] = ContextVar(
    "chatbot_turn_telemetry",
    default=None,
)


def current_turn_telemetry() -> TurnTelemetry | None:
    """Return telemetry for the active chat callback, if any."""
    return _CURRENT_TURN.get()


def set_current_turn_telemetry(telemetry: TurnTelemetry) -> Token:
    """Set the active telemetry object and return its context token."""
    return _CURRENT_TURN.set(telemetry)


def reset_current_turn_telemetry(token: Token) -> None:
    """Restore the previous telemetry context after a chat callback."""
    _CURRENT_TURN.reset(token)


def build_turn_telemetry() -> TurnTelemetry:
    """Create telemetry with the configured local backend stack."""
    return TurnTelemetry()
