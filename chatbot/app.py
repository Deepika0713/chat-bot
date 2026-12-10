# Setup and run from the project root:
#   ollama pull qwen3:1.7b
#   ollama pull nomic-embed-text
#   uvicorn api.main:app --reload
#   python -m chatbot.app
# If port 7860 is unavailable, set GRADIO_SERVER_PORT to another free port.

from __future__ import annotations

import asyncio
import html
import inspect
import json
import os
import re
import shutil
import socket
from pathlib import Path
from time import perf_counter
from typing import Any

import gradio as gr
import ollama
from fastmcp import Client
from fastmcp.exceptions import ClientError, FastMCPError
from mcp.shared.exceptions import MCPError

from .rag_engine import (
    SUPPORTED_EXTENSIONS,
    UPLOADED_DIR,
    answer_directory_record_query,
    answer_pdf_image_query_with_meta,
)
from .telemetry import (
    build_turn_telemetry,
    reset_current_turn_telemetry,
    set_current_turn_telemetry,
)


CHAT_MODEL = "qwen3:1.7b"
EMBED_MODEL = "nomic-embed-text"
GATEWAY_SCRIPT = Path(__file__).resolve().parents[1] / "mcp_gateway.py"
GRADIO_SERVER_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are the Campus Helpdesk. Be concise and use tools when needed.
Rules:
- Use the PDF directory as the source of truth for enrolled-student questions, including counts or lists by gender and branch. Do not substitute FastAPI sample records for PDF records, even when asked who is currently enrolled.
- Call rag_search_pdf_records for document prose, tables, charts, campus images or photos, OCR text inside images, and handbook/reference details. This tool searches all indexed supported formats.
- For image questions, reproduce the tool's extracted OCR text; do not guess at text that OCR did not detect.
- Use api_lookup_students or api_check_roll_exists only when the user explicitly asks for live FastAPI records.
- Before api_register_student, collect rollno, name, fname, and gender; never invent missing values.
- Check the roll number with api_check_roll_exists before registration. If already taken, do not register it.
- Once required details are known and the roll number is available, ask for confirmation before api_register_student.
- Answer from tool results and report API or search errors honestly."""

THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
APP_CSS = """
:root {
    color-scheme: light;
}

html,
body {
    min-width: 360px;
    min-height: 100%;
    margin: 0;
    color: #20283a;
    background: #f5f7fb !important;
}

.gradio-container {
    width: 100% !important;
    max-width: none !important;
    min-height: 100vh !important;
    padding: 14px 20px !important;
    color: #20283a !important;
    background:
        radial-gradient(ellipse at 9% 0%, rgba(196, 181, 253, 0.32), transparent 34%),
        radial-gradient(ellipse at 96% 4%, rgba(125, 211, 252, 0.26), transparent 31%),
        linear-gradient(145deg, #f8f9fd 0%, #f4f6fb 54%, #f1f8fb 100%) !important;
}

#app-shell {
    display: flex;
    width: calc(100% + 64px);
    height: calc(100vh - 28px);
    min-height: 0;
    margin-right: -32px;
    margin-left: -32px;
    gap: 14px !important;
    overflow: hidden;
}

#app-header {
    flex: 0 0 auto;
    align-items: center;
    padding: 14px 20px;
    border: 1px solid #e4e8f1;
    border-radius: 22px;
    background: linear-gradient(110deg, #ffffff 0%, #f8f7ff 58%, #eef9ff 100%);
    box-shadow: 0 10px 30px rgba(44, 58, 95, 0.08);
}

#hero-copy p,
#hero-copy h1 {
    margin: 0.2rem 0;
}

#hero-copy h1 {
    color: #202944;
    font-size: clamp(1.35rem, 2vw, 1.8rem);
    font-weight: 750;
    letter-spacing: -0.035em;
}

#hero-copy p {
    color: #667085;
    font-size: 0.95rem;
}

#rag-index-tab {
    box-sizing: border-box;
    height: calc(100vh - 190px);
    min-height: 0;
    overflow-x: auto !important;
    overflow-y: auto !important;
    overscroll-behavior: contain;
}

#workspace {
    flex: 1 1 auto;
    min-height: 0;
    align-items: stretch;
    gap: 16px !important;
    overflow: hidden;
}

#chat-column,
#telemetry-column {
    height: 100%;
    min-height: 0;
    min-width: 0;
    overflow-x: hidden;
    overflow-y: auto;
    border: 1px solid #e3e8f2;
    border-radius: 22px;
    color: #20283a !important;
    background: rgba(255, 255, 255, 0.94) !important;
    box-shadow: 0 12px 34px rgba(39, 50, 79, 0.08);
}

#chat-column {
    order: 1;
    padding: 10px 12px 12px;
}

#chat-column > .wrap,
#chat-column .chat-interface {
    height: 100%;
    min-height: 0;
}

#chat-window {
    height: calc(100vh - 300px) !important;
    min-height: 360px !important;
    max-height: calc(100vh - 300px) !important;
    border: 1px solid #e6eaf2 !important;
    border-radius: 18px !important;
    color: #263248 !important;
    background: linear-gradient(180deg, #ffffff 0%, #fcfcff 100%) !important;
}

#chat-column [data-testid="user"] .message-content {
    border: 1px solid #d8defb !important;
    border-radius: 18px !important;
    color: #252b48 !important;
    background: #edf0ff !important;
}

#chat-column [data-testid="bot"] .message-content {
    border: 1px solid #edf0f5 !important;
    border-radius: 18px !important;
    color: #263248 !important;
    background: #ffffff !important;
    box-shadow: 0 4px 14px rgba(34, 48, 77, 0.04);
}

#chat-column [data-testid="user"] .message-content p,
#chat-column [data-testid="user"] .message-content li,
#chat-column [data-testid="user"] .message-content strong {
    color: #252b48 !important;
}

#chat-column [data-testid="bot"] .message-content p,
#chat-column [data-testid="bot"] .message-content li,
#chat-column [data-testid="bot"] .message-content strong {
    color: #263248 !important;
}

#chat-column textarea {
    border: 1px solid #dfe5ef !important;
    border-radius: 24px !important;
    color: #20283a !important;
    background: #ffffff !important;
    box-shadow: 0 2px 8px rgba(39, 50, 79, 0.04);
}

#chat-column textarea::placeholder {
    color: #858fa1 !important;
    opacity: 1;
}

#chat-column button {
    border-radius: 14px;
}

#chat-column [role="list"] button {
    border: 1px solid #e2e7f2 !important;
    border-radius: 16px !important;
    color: #46516a !important;
    background: linear-gradient(135deg, #ffffff, #f6f7ff) !important;
    box-shadow: 0 3px 10px rgba(39, 50, 79, 0.04);
    font-weight: 500;
}

#chat-column [role="list"] button:hover {
    border-color: #c8d0f7 !important;
    color: #3730a3 !important;
    background: #f2f3ff !important;
}

#chat-column [data-testid="bot"] .message-content blockquote {
    margin: 0.8rem 0 0;
    padding: 0.55rem 0.85rem;
    border-left: 4px solid #7c6de8 !important;
    border-radius: 0 12px 12px 0;
    color: #373b66 !important;
    background: linear-gradient(90deg, #f0efff, #f2f8ff) !important;
}

#chat-column [data-testid="bot"] .message-content blockquote strong {
    color: #3730a3 !important;
}

#chat-column code {
    padding: 0.12rem 0.4rem;
    border-radius: 6px;
    color: #5142a8 !important;
    background: #ecebff !important;
}

#telemetry-column {
    order: 2;
    padding: 12px;
    overflow-y: auto;
    background: linear-gradient(160deg, #ffffff, #f8f8ff) !important;
}

#telemetry-panel {
    border: 1px solid #e5e8f1 !important;
    border-radius: 16px;
    background: #ffffff !important;
}

#telemetry-panel > div:first-child {
    color: #4338a5 !important;
    font-weight: 700;
}

#telemetry-column #telemetry-markdown {
    height: calc(100vh - 270px) !important;
    min-height: 260px !important;
    max-height: calc(100vh - 270px) !important;
    border: 1px solid #edf0f5 !important;
    border-radius: 12px !important;
    color: #344054 !important;
    background: #ffffff !important;
    font-size: 0.86rem;
    line-height: 1.55;
    overflow-y: auto;
    padding: 0 12px 12px;
}

#telemetry-column #telemetry-markdown h3 {
    margin: 0.9rem 0 0.5rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #eaecf3;
    color: #4338a5 !important;
    font-size: 0.98rem;
}

#telemetry-column #telemetry-markdown h4 {
    margin: 1rem 0 0.4rem;
    padding: 0.4rem 0.55rem;
    border-left: 3px solid #7c6de8;
    border-radius: 0 8px 8px 0;
    color: #373b66 !important;
    background: #f3f2ff !important;
    font-size: 0.85rem;
    overflow-wrap: anywhere;
}

#telemetry-column #telemetry-markdown table {
    width: 100%;
    color: #344054 !important;
    font-size: 0.77rem;
}

#telemetry-column #telemetry-markdown th {
    color: #3730a3 !important;
    background: #f2f3fb !important;
}

#telemetry-column #telemetry-markdown td,
#telemetry-column #telemetry-markdown th {
    padding: 0.35rem 0.4rem;
    border-color: #e6eaf2 !important;
    word-break: normal;
    overflow-wrap: anywhere;
}

#telemetry-column #telemetry-markdown blockquote {
    border-left: 3px solid #7c6de8;
    color: #475467 !important;
    background: #f6f7fb !important;
}

@media (max-width: 850px) {
    .gradio-container {
        padding: 10px !important;
        overflow-y: auto !important;
    }

    #app-shell {
        height: auto;
        min-height: calc(100vh - 20px);
        overflow: visible;
    }

    #app-header {
        flex-wrap: wrap;
        padding: 12px 14px;
    }

    #rag-index-tab {
        height: auto;
        max-height: none;
        overflow: visible !important;
    }

    #workspace {
        flex-direction: column !important;
        overflow: visible;
    }

    #chat-column,
    #telemetry-column {
        width: 100% !important;
        height: auto;
        min-height: 0;
        flex: 0 0 auto !important;
        overflow: visible;
    }

    #chat-window {
        height: 58vh !important;
        min-height: 340px !important;
        max-height: 70vh !important;
    }

    #telemetry-column {
        max-height: 45vh;
        overflow-y: auto;
    }

    #telemetry-column #telemetry-markdown {
        height: 34vh !important;
        min-height: 180px !important;
        max-height: 38vh !important;
    }
}

@media (max-height: 700px) and (min-width: 851px) {
    #chat-window {
        height: calc(100vh - 235px) !important;
        min-height: 280px !important;
        max-height: calc(100vh - 235px) !important;
    }

    #telemetry-column #telemetry-markdown {
        height: calc(100vh - 270px) !important;
        min-height: 180px !important;
        max-height: calc(100vh - 270px) !important;
    }
}
"""
APP_THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="violet",
    neutral_hue="slate",
    radius_size="lg",
    spacing_size="md",
)


def _plain_response(content: str | None) -> str:
    """Remove Qwen reasoning tags and return clean user-facing text."""
    cleaned = THINK_BLOCK_PATTERN.sub("", content or "").strip()
    return cleaned or "I couldn't form a response. Please try asking another way."


def _tool_data(arguments: Any) -> dict[str, Any]:
    """Normalize tool arguments supplied by Ollama into a dictionary."""
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    elif hasattr(arguments, "model_dump"):
        arguments = arguments.model_dump()
    elif hasattr(arguments, "dict"):
        arguments = arguments.dict()
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return arguments


def _message_content(message: Any) -> str:
    """Extract plain text from Gradio or Ollama message content."""
    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
        return "\n".join(text_parts)
    return ""


def _response_count(response: Any, name: str) -> int | None:
    value = response.get(name) if isinstance(response, dict) else getattr(
        response,
        name,
        None,
    )
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _tool_source_label(tool_name: str) -> str:
    base_name = tool_name.rsplit("_", 1)[-1]
    tool_suffix = tool_name.removeprefix("rag_").removeprefix("api_")
    return {
        "search_pdf_records": "PDF/document multimodal retrieval",
        "check_roll_exists": "GET /students/{rollno}",
        "register_student": "POST /students",
        "lookup_students": "GET /students",
    }.get(tool_suffix, f"Tool {base_name}")


def _tool_attribute(tool: Any, name: str, alias: str | None = None) -> Any:
    if isinstance(tool, dict):
        return tool.get(name, tool.get(alias) if alias else None)
    value = getattr(tool, name, None)
    return value if value is not None or alias is None else getattr(tool, alias, None)


def _ollama_tool_specs(tools: list[Any]) -> list[dict[str, Any]]:
    specs = []
    for tool in tools:
        schema = _tool_attribute(tool, "input_schema", "inputSchema") or {
            "type": "object",
            "properties": {},
        }
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": _tool_attribute(tool, "name"),
                    "description": _tool_attribute(tool, "description") or "",
                    "parameters": schema,
                },
            }
        )
    return specs


def _resource_uri(resource: Any) -> str:
    uri = _tool_attribute(resource, "uri")
    return str(uri)


def _mcp_result_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json", by_alias=True)
    if isinstance(result, dict):
        return result
    content = _tool_attribute(result, "content") or []
    structured = _tool_attribute(result, "structured_content", "structuredContent")
    result_payload: dict[str, Any] = {
        "content": [
            item.model_dump(mode="json", by_alias=True)
            if hasattr(item, "model_dump")
            else str(item)
            for item in content
        ],
        "isError": bool(_tool_attribute(result, "is_error", "isError")),
    }
    if structured is not None:
        result_payload["structuredContent"] = structured
    return result_payload


def _mcp_result_text(result: Any) -> str:
    data = _tool_attribute(result, "data")
    if data is not None:
        return (
            data
            if isinstance(data, str)
            else json.dumps(data, ensure_ascii=False, default=str)
        )
    structured = _tool_attribute(result, "structured_content", "structuredContent")
    if structured is not None:
        if isinstance(structured, dict) and isinstance(structured.get("result"), str):
            return structured["result"]
        return json.dumps(structured, ensure_ascii=False, default=str)
    content = _tool_attribute(result, "content") or []
    text_parts = []
    for item in content:
        text = _tool_attribute(item, "text")
        if isinstance(text, str):
            text_parts.append(text)
    if text_parts:
        return "\n".join(text_parts)
    return json.dumps(_mcp_result_dict(result), ensure_ascii=False, default=str)


def _mcp_tool_payload(result: Any) -> Any:
    text = _mcp_result_text(result)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _record_mcp_tool_call(tool_name: str, result: Any, telemetry: Any) -> None:
    tool_suffix = tool_name.removeprefix("rag_").removeprefix("api_")
    if tool_suffix == "search_pdf_records":
        payload = _mcp_tool_payload(result)
        if isinstance(payload, dict) and "chunks_matched" in payload:
            telemetry.add_rag_results(payload)
    elif tool_suffix in {"check_roll_exists", "register_student", "lookup_students"}:
        endpoint = _tool_source_label(tool_name)
        telemetry.add_source(endpoint, "FASTAPI")
    telemetry.record_tool_call(
        tool_name,
        _tool_source_label(tool_name),
        chunks_matched=telemetry.chunks_matched,
        total_index_chunks=telemetry.total_index_chunks,
    )


def _record_direct_sources(answer: str, telemetry: Any) -> None:
    """Attach source labels for the PDF fast paths that bypass tool routing."""
    source_match = re.search(
        r"^>?\s*\*\*Source:\*\*\s*`?(.+?)`?$",
        answer,
        flags=re.MULTILINE,
    )
    if source_match:
        for source in source_match.group(1).split(","):
            source = source.strip()
            if source:
                telemetry.add_source(
                    source,
                    "RAG-TEXT",
                    page="Student directory table",
                )


def _history_messages(history: list[Any] | None) -> list[dict[str, str]]:
    """Convert Gradio history variants to Ollama-compatible string messages."""
    messages = []
    for entry in history or []:
        if isinstance(entry, dict):
            entries = [entry]
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            entries = [
                {"role": "user", "content": entry[0]},
                {"role": "assistant", "content": entry[1]},
            ]
        else:
            continue

        for item in entries:
            role = item.get("role")
            content = _message_content(item)
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
    return messages


async def respond(
    message: str,
    history: list[Any] | None,
) -> tuple[str, str]:
    """Run one chat turn and return its reply plus structured telemetry."""
    telemetry = build_turn_telemetry()
    context_token = set_current_turn_telemetry(telemetry)
    try:
        try:
            image_result = answer_pdf_image_query_with_meta(message)
        except (ollama.ResponseError, ollama.RequestError, RuntimeError) as exc:
            error = f"Could not retrieve PDF image sources: {exc}"
            telemetry.add_token_usage(None, None, message, error)
            return _plain_response(error), telemetry.to_display_markdown()
        if image_result is not None:
            telemetry.add_rag_results(image_result)
            image_answer = str(image_result["answer"])
            telemetry.add_token_usage(None, None, message, image_answer)
            return _plain_response(image_answer), telemetry.to_display_markdown()

        directory_answer = answer_directory_record_query(message)
        if directory_answer is not None:
            _record_direct_sources(directory_answer, telemetry)
            telemetry.add_token_usage(None, None, message, directory_answer)
            return _plain_response(directory_answer), telemetry.to_display_markdown()

        try:
            async with Client(GATEWAY_SCRIPT) as client:
                tools = await client.list_tools()
                messages: list[Any] = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *_history_messages(history),
                    {"role": "user", "content": _message_content({"content": message})},
                ]
                model_tools = _ollama_tool_specs(tools)
                for _ in range(MAX_ITERATIONS):
                    prompt_text = "\n".join(
                        _message_content(item) for item in messages
                    )
                    try:
                        response = await asyncio.to_thread(
                            ollama.chat,
                            model=CHAT_MODEL,
                            messages=messages,
                            tools=model_tools,
                        )
                    except (ollama.ResponseError, ollama.RequestError) as exc:
                        error = (
                            f"Could not complete the request with Ollama: {exc}. "
                            f"Make sure Ollama is running and `{CHAT_MODEL}` is available."
                        )
                        telemetry.add_token_usage(None, None, prompt_text, error)
                        return _plain_response(error), telemetry.to_display_markdown()

                    assistant_message = response.message
                    raw_completion = _message_content(assistant_message)
                    tool_calls = getattr(assistant_message, "tool_calls", None) or []
                    if tool_calls:
                        raw_completion += json.dumps(
                            [
                                {
                                    "name": call.function.name,
                                    "arguments": str(call.function.arguments),
                                }
                                for call in tool_calls
                            ],
                            ensure_ascii=False,
                        )
                    telemetry.add_token_usage(
                        _response_count(response, "prompt_eval_count"),
                        _response_count(response, "eval_count"),
                        prompt_text,
                        raw_completion,
                    )
                    messages.append(assistant_message)
                    if not tool_calls:
                        return (
                            _plain_response(raw_completion),
                            telemetry.to_display_markdown(),
                        )

                    for tool_call in tool_calls:
                        function_call = tool_call.function
                        tool_name = function_call.name
                        try:
                            arguments = _tool_data(function_call.arguments)
                            result = await client.call_tool(tool_name, arguments)
                            _record_mcp_tool_call(tool_name, result, telemetry)
                            result_payload = _mcp_tool_payload(result)
                        except (
                            OSError,
                            RuntimeError,
                            TypeError,
                            ValueError,
                            ollama.ResponseError,
                            ollama.RequestError,
                            FastMCPError,
                            ClientError,
                            MCPError,
                        ) as exc:
                            result_payload = {"error": f"Tool {tool_name} failed: {exc}"}
                            telemetry.record_tool_call(
                                tool_name,
                                _tool_source_label(tool_name),
                                chunks_matched=telemetry.chunks_matched,
                                total_index_chunks=telemetry.total_index_chunks,
                            )
                        messages.append(
                            {
                                "role": "tool",
                                "content": json.dumps(
                                    result_payload,
                                    ensure_ascii=False,
                                    default=str,
                                ),
                            }
                        )

                response = (
                    "I couldn't complete that request within the tool-call limit. "
                    "Please try again."
                )
                return _plain_response(response), telemetry.to_display_markdown()
        except (
            OSError,
            RuntimeError,
            ValueError,
            FastMCPError,
            ClientError,
            MCPError,
        ) as exc:
            error = f"Could not connect to the FastMCP gateway: {exc}"
            telemetry.add_token_usage(None, None, message, error)
            return _plain_response(error), telemetry.to_display_markdown()
    finally:
        reset_current_turn_telemetry(context_token)


def _available_gradio_port(requested_port: int) -> int:
    """Use the requested port when bindable, otherwise ask Windows for a free one."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", requested_port))
            return int(probe.getsockname()[1])
        except OSError:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as fallback:
                fallback.bind(("127.0.0.1", 0))
                return int(fallback.getsockname()[1])


def _launch_gradio(interface: gr.Blocks) -> None:
    server_port = _available_gradio_port(GRADIO_SERVER_PORT)
    if server_port != GRADIO_SERVER_PORT:
        print(
            f"Port {GRADIO_SERVER_PORT} is unavailable; "
            f"using port {server_port} instead."
        )
    try:
        interface.launch(
            server_name="127.0.0.1",
            server_port=server_port,
            theme=APP_THEME,
            css=APP_CSS,
        )
    except OSError as exc:
        if "Cannot find empty port in range" not in str(exc):
            raise
        fallback_port = _available_gradio_port(0)
        print(
            f"Gradio could not use port {server_port}; "
            f"retrying with port {fallback_port}."
        )
        interface.launch(
            server_name="127.0.0.1",
            server_port=fallback_port,
            theme=APP_THEME,
            css=APP_CSS,
        )


def _registry_data(tools: list[Any], resources: list[Any]) -> dict[str, Any]:
    return {
        "gateway_status": "Connected via FastMCP Client",
        "mounted_servers": ["rag", "api"],
        "tools": [
            {
                "name": _tool_attribute(tool, "name"),
                "description": _tool_attribute(tool, "description") or "",
                "input_schema": _tool_attribute(
                    tool,
                    "input_schema",
                    "inputSchema",
                )
                or {},
            }
            for tool in tools
        ],
        "resources": [
            {
                "uri": _resource_uri(resource),
                "name": _tool_attribute(resource, "name") or "",
                "description": _tool_attribute(resource, "description") or "",
            }
            for resource in resources
        ],
    }


def _markdown_text(value: Any) -> str:
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ")


def _schema_argument_lines(schema: dict[str, Any]) -> list[str]:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict) or not properties:
        return ["- No arguments."]

    required = set(schema.get("required", []))
    lines = []
    for name, definition in properties.items():
        if not isinstance(definition, dict):
            definition = {}
        types = [definition["type"]] if isinstance(definition.get("type"), str) else []
        if isinstance(definition.get("anyOf"), list):
            types.extend(
                item["type"]
                for item in definition["anyOf"]
                if isinstance(item, dict) and isinstance(item.get("type"), str)
            )
        type_text = " or ".join(dict.fromkeys(types)) or "any"
        details = ["required" if name in required else "optional"]
        if "default" in definition:
            details.append(f"default: {_markdown_text(definition['default'])}")
        if definition.get("description"):
            details.append(_markdown_text(definition["description"]))
        lines.append(
            f"- **{_markdown_text(name)}** - *{_markdown_text(type_text)}* "
            f"({'; '.join(details)})."
        )
    return lines


def _format_registry_markdown(registry: dict[str, Any]) -> str:
    lines = [
        "### Gateway status",
        f"**{_markdown_text(registry['gateway_status'])}**",
        "",
        "**Mounted servers:** "
        + ", ".join(_markdown_text(name) for name in registry["mounted_servers"]),
        "",
        "### Discovered MCP tools",
    ]
    tools = registry.get("tools", [])
    if not tools:
        lines.append("No MCP tools were discovered.")
    for tool in tools:
        lines.extend(
            [
                "",
                f"#### {_markdown_text(tool['name'])}",
                _markdown_text(tool["description"]) or "No description provided.",
                "",
                "**Input arguments**",
                *_schema_argument_lines(tool.get("input_schema", {})),
            ]
        )

    lines.extend(["", "### Live MCP resources"])
    resources = registry.get("resources", [])
    if not resources:
        lines.append("No MCP resources were discovered.")
    for resource in resources:
        description = _markdown_text(resource["description"])
        suffix = f" — {description}" if description else ""
        lines.append(f"- **{_markdown_text(resource['uri'])}**{suffix}")
    return "\n".join(lines)


def _markdown_table(records: list[dict[str, Any]]) -> list[str]:
    columns = list(dict.fromkeys(key for record in records for key in record))
    if not columns:
        return ["No records."]
    lines = [
        "| " + " | ".join(_markdown_text(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for record in records:
        cells = []
        for column in columns:
            value = record.get(column, "")
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False, default=str)
            cells.append(_markdown_text(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _resource_value_markdown(value: Any) -> list[str]:
    if isinstance(value, dict):
        lines = []
        for key, child in value.items():
            label = _markdown_text(key)
            if isinstance(child, list) and all(
                isinstance(item, dict) for item in child
            ):
                lines.extend([f"**{label}**", *_markdown_table(child), ""])
            elif isinstance(child, (dict, list)):
                lines.extend(
                    [f"**{label}**", *_resource_value_markdown(child), ""]
                )
            else:
                lines.append(f"- **{label}:** {_markdown_text(child)}")
        return lines or ["No data."]
    if isinstance(value, list):
        if all(isinstance(item, dict) for item in value):
            return _markdown_table(value)
        return [f"- {_markdown_text(item)}" for item in value] or ["No items."]
    return [_markdown_text(value)]


async def refresh_gateway_registry() -> tuple[str, Any, Any]:
    """Discover the live gateway tools and resources for the inspector."""
    try:
        async with Client(GATEWAY_SCRIPT) as client:
            tools = await client.list_tools()
            resources = await client.list_resources()
        registry = _registry_data(tools, resources)
        tool_names = [str(_tool_attribute(tool, "name")) for tool in tools]
        resource_uris = [_resource_uri(resource) for resource in resources]
        registry_markdown = _format_registry_markdown(registry)
        return (
            registry_markdown,
            gr.update(choices=tool_names, value=tool_names[0] if tool_names else None),
            gr.update(
                choices=resource_uris,
                value=resource_uris[0] if resource_uris else None,
            ),
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        FastMCPError,
        ClientError,
        MCPError,
    ) as exc:
        error = {
            "gateway_status": "Disconnected",
            "error": f"Could not connect to the FastMCP gateway: {exc}",
            "mounted_servers": ["rag", "api"],
            "tools": [],
            "resources": [],
        }
        return (
            "### Gateway status\n\n"
            f"**{_markdown_text(error['gateway_status'])}**\n\n"
            f"{_markdown_text(error['error'])}",
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
        )


async def read_mcp_resource(uri: str | None) -> str:
    """Read a live MCP resource and render its contents as readable Markdown."""
    if not uri:
        return "**Select an MCP resource first.**"
    try:
        async with Client(GATEWAY_SCRIPT) as client:
            contents = await client.read_resource(uri)
        payload = []
        for item in contents:
            text = _tool_attribute(item, "text")
            if isinstance(text, str):
                try:
                    payload.append(json.loads(text))
                except json.JSONDecodeError:
                    payload.append(text)
            else:
                payload.append(
                    item.model_dump(mode="json", by_alias=True)
                    if hasattr(item, "model_dump")
                    else str(item)
                )
        if len(payload) == 1:
            payload = payload[0]
        return (
            f"### {_markdown_text(uri)}\n\n"
            + "\n".join(_resource_value_markdown(payload))
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        FastMCPError,
        ClientError,
        MCPError,
    ) as exc:
        return f"### Resource read failed\n\n{_markdown_text(exc)}"


async def run_mcp_tool(
    tool_name: str | None,
    arguments_text: str,
) -> tuple[str, str]:
    """Run a selected MCP tool with JSON arguments and report its latency."""
    if not tool_name:
        return json.dumps({"error": "Select an MCP tool first."}, indent=2), "N/A"
    try:
        arguments = json.loads(arguments_text or "{}")
    except json.JSONDecodeError as exc:
        return (
            json.dumps({"error": f"Invalid JSON arguments: {exc}."}, indent=2),
            "N/A",
        )
    if not isinstance(arguments, dict):
        return (
            json.dumps({"error": "Tool arguments must be a JSON object."}, indent=2),
            "N/A",
        )
    try:
        async with Client(GATEWAY_SCRIPT) as client:
            started_at = perf_counter()
            result = await client.call_tool(tool_name, arguments)
            elapsed_ms = (perf_counter() - started_at) * 1000
        return (
            json.dumps(_mcp_result_dict(result), ensure_ascii=False, indent=2, default=str),
            f"{elapsed_ms:.2f} ms",
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        FastMCPError,
        ClientError,
        MCPError,
    ) as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), "N/A"


async def rebuild_pdf_index_via_mcp() -> tuple[str, str]:
    """Invoke the mounted rebuild tool and return its raw response and latency."""
    try:
        async with Client(GATEWAY_SCRIPT) as client:
            tools = await client.list_tools()
            tool_name = next(
                (
                    str(_tool_attribute(tool, "name"))
                    for tool in tools
                    if str(_tool_attribute(tool, "name")).endswith(
                        "rebuild_pdf_index"
                    )
                ),
                None,
            )
            if tool_name is None:
                raise RuntimeError("The gateway did not expose rebuild_pdf_index.")
            started_at = perf_counter()
            result = await client.call_tool(tool_name, {})
            elapsed_ms = (perf_counter() - started_at) * 1000
        return (
            json.dumps(_mcp_result_dict(result), ensure_ascii=False, indent=2, default=str),
            f"{elapsed_ms:.2f} ms",
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        FastMCPError,
        ClientError,
        MCPError,
    ) as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), "N/A"


async def _call_rag_sync_tool(force_full_rebuild: bool) -> dict[str, Any]:
    async with Client(GATEWAY_SCRIPT) as client:
        tools = await client.list_tools()
        tool_name = next(
            (
                str(_tool_attribute(tool, "name"))
                for tool in tools
                if str(_tool_attribute(tool, "name")).endswith("sync_rag_files")
            ),
            None,
        )
        if tool_name is None:
            raise RuntimeError("The gateway did not expose sync_rag_files.")
        result = await client.call_tool(
            tool_name,
            {"force_full_rebuild": force_full_rebuild},
        )
    report = _mcp_tool_payload(result)
    if isinstance(report, str):
        report = json.loads(report)
    if not isinstance(report, dict) or "file_statuses" not in report:
        raise RuntimeError("The gateway returned an invalid RAG sync report.")
    return report


def _sync_report_outputs(
    report: dict[str, Any],
    note: str | None = None,
) -> tuple[str, list[list[Any]]]:
    newly_embedded = report.get("newly_embedded_files", [])
    reembedded = report.get("reembedded_modified_files", [])
    skipped = report.get("skipped_unchanged_files", [])
    removed = report.get("removed_deleted_files", [])
    lines = ["### RAG file sync complete"]
    if note:
        lines.extend(["", note])
    lines.extend(
        [
            "",
            f"- **New files embedded:** {len(newly_embedded)}",
            f"- **Modified files re-embedded:** {len(reembedded)}",
            f"- **Unchanged files skipped:** {len(skipped)}",
            f"- **Deleted files removed:** {len(removed)}",
            f"- **Embeddings computed:** "
            f"{int(report.get('embeddings_computed_count', 0))}",
        ]
    )
    if report.get("force_full_rebuild"):
        lines.append("- **Mode:** full re-embed")
    statuses = report.get("file_statuses", [])
    rows = [
        [
            str(item.get("file_path", "")),
            str(item.get("status", "")),
            int(item.get("chunk_count", 0)),
            str(item.get("sha256", "")),
        ]
        for item in statuses
    ]
    if not rows:
        lines.extend(["", "No supported source files were found."])
    return "\n".join(lines), rows


async def sync_rag_controls(
    force_full_rebuild: bool = False,
) -> tuple[str, list[list[Any]]]:
    """Run MCP indexing and return a readable summary plus per-file rows."""
    try:
        report = await _call_rag_sync_tool(force_full_rebuild)
        return _sync_report_outputs(report)
    except (
        OSError,
        RuntimeError,
        ValueError,
        FastMCPError,
        ClientError,
        MCPError,
    ) as exc:
        return (
            f"### RAG file sync failed\n\n{_markdown_text(exc)}",
            [["", "failed", 0, ""]],
        )


async def force_full_reembed_all() -> tuple[str, list[list[Any]]]:
    return await sync_rag_controls(force_full_rebuild=True)


async def sync_new_or_changed_files() -> tuple[str, list[list[Any]]]:
    return await sync_rag_controls(force_full_rebuild=False)


def _save_uploaded_files(uploaded_files: Any) -> list[str]:
    if not uploaded_files:
        raise ValueError("Select one or more files to upload.")
    files = uploaded_files if isinstance(uploaded_files, list) else [uploaded_files]
    resolved: list[Path] = []
    for uploaded in files:
        if isinstance(uploaded, (str, os.PathLike)):
            raw_path = uploaded
        elif isinstance(uploaded, dict):
            raw_path = uploaded.get("path")
        else:
            raw_path = getattr(uploaded, "path", None)
        if not raw_path:
            raise ValueError("Gradio did not provide a valid uploaded file path.")
        source = Path(raw_path)
        if not source.is_file():
            raise ValueError(f"Uploaded file does not exist: {source.name}")
        if source.suffix.casefold() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported uploaded file type: {source.suffix}")
        resolved.append(source)

    UPLOADED_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    names_in_batch: set[str] = set()
    for source in resolved:
        destination_name = source.name
        if destination_name.casefold() in names_in_batch:
            stem, suffix = source.stem, source.suffix
            number = 2
            while f"{stem} ({number}){suffix}".casefold() in names_in_batch:
                number += 1
            destination_name = f"{stem} ({number}){suffix}"
        names_in_batch.add(destination_name.casefold())
        destination = UPLOADED_DIR / destination_name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        saved_paths.append(destination_name)
    return saved_paths


async def upload_and_sync(uploaded_files: Any) -> tuple[str, list[list[Any]]]:
    """Save multi-format uploads and incrementally index only changed files."""
    try:
        saved_paths = _save_uploaded_files(uploaded_files)
    except (OSError, ValueError) as exc:
        return (
            f"### Upload failed\n\n{_markdown_text(exc)}",
            [["", "upload failed", 0, ""]],
        )
    note = "**Uploaded files:** " + ", ".join(
        _markdown_text(path) for path in saved_paths
    )
    try:
        report = await _call_rag_sync_tool(force_full_rebuild=False)
        return _sync_report_outputs(report, note=note)
    except (
        OSError,
        RuntimeError,
        ValueError,
        FastMCPError,
        ClientError,
        MCPError,
    ) as exc:
        return (
            f"### Upload saved; indexing failed\n\n{note}\n\n"
            f"{_markdown_text(exc)}",
            [["", "indexing failed", 0, ""]],
        )


def build_interface() -> gr.Blocks:
    """Create chat, RAG indexing, telemetry, and FastMCP inspector tabs."""
    with gr.Blocks(
        title="Campus Helpdesk",
        fill_height=True,
        fill_width=True,
    ) as interface:
        with gr.Column(elem_id="app-shell"):
            with gr.Row(elem_id="app-header"):
                with gr.Column(scale=4, elem_id="hero-copy"):
                    gr.Markdown(
                        "# Campus Helpdesk\n"
                        "Your campus assistant for documents and student services."
                    )

            with gr.Tabs():
                with gr.Tab("Campus Assistant Chat"):
                    with gr.Row(elem_id="workspace"):
                        with gr.Column(scale=1, elem_id="telemetry-column"):
                            with gr.Accordion(
                                "Query Telemetry, Backend Models & Sources",
                                open=True,
                                elem_id="telemetry-panel",
                            ):
                                telemetry_output = gr.Markdown(
                                    value=build_turn_telemetry().to_display_markdown(),
                                    elem_id="telemetry-markdown",
                                )
                        with gr.Column(scale=2, elem_id="chat-column"):
                            interface_options: dict[str, Any] = {
                                "fn": respond,
                                "additional_outputs": [telemetry_output],
                                "chatbot": gr.Chatbot(
                                    height="calc(100vh - 300px)",
                                    min_height=360,
                                    elem_id="chat-window",
                                    show_label=False,
                                    placeholder="Start a conversation with Campus Helpdesk.",
                                ),
                                "fill_height": True,
                                "fill_width": True,
                                "examples": [
                                    "What text is written on the campus photo in the PDF?",
                                    "Describe all the images included in student_directory_records.pdf",
                                    "List all CSE students from the PDF directory",
                                    "Register a new student in FastAPI",
                                ],
                            }
                            if "type" in inspect.signature(gr.ChatInterface).parameters:
                                interface_options["type"] = "messages"
                            gr.ChatInterface(**interface_options)

                with gr.Tab("RAG Index & File Sync", elem_id="rag-index-tab"):
                    gr.Markdown(
                        "### Add documents and update the retrieval index\n"
                        "Upload supported documents to save them in the project "
                        "and embed new or changed files. Unchanged files are "
                        "detected by content hash and skipped."
                    )
                    document_uploader = gr.File(
                        label="Upload PDF, DOCX, XLSX, CSV, TXT, MD, or image files",
                        file_count="multiple",
                        file_types=[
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
                        ],
                        type="filepath",
                    )
                    with gr.Row():
                        rebuild_button = gr.Button(
                            "Sync New/Changed Files (Incremental)",
                            variant="primary",
                        )
                        full_sync_button = gr.Button("Force Full Re-Embed All")
                    rebuild_status = gr.Markdown(
                        value=(
                            "Incremental sync embeds new and changed files, "
                            "skips unchanged files, and removes deleted files."
                        )
                    )
                    sync_file_table = gr.Dataframe(
                        headers=["File", "Status", "Chunks", "SHA-256"],
                        datatype=["str", "str", "number", "str"],
                        interactive=False,
                        wrap=True,
                        label="Per-file indexing status",
                    )
                    sync_outputs = [rebuild_status, sync_file_table]
                    document_uploader.upload(
                        fn=upload_and_sync,
                        inputs=document_uploader,
                        outputs=sync_outputs,
                    )
                    rebuild_button.click(
                        fn=sync_new_or_changed_files,
                        outputs=sync_outputs,
                    )
                    full_sync_button.click(
                        fn=force_full_reembed_all,
                        outputs=sync_outputs,
                    )

                with gr.Tab("FastMCP Gateway & Tool Playground"):
                    gr.Markdown(
                        "Inspect the live mounted servers, read MCP resources, "
                        "and run tools with JSON arguments."
                    )
                    refresh_button = gr.Button("Refresh MCP Registry")
                    gr.Markdown("### MCP Server Registry")
                    registry_output = gr.Markdown(
                        value=(
                            "**Connecting via FastMCP Client...**\n\n"
                            "**Mounted servers:** rag, api"
                        ),
                    )
                    tool_selector = gr.Dropdown(
                        label="MCP tool",
                        choices=[],
                        interactive=True,
                    )
                    resource_selector = gr.Dropdown(
                        label="MCP resource",
                        choices=[],
                        interactive=True,
                    )
                    refresh_outputs = [
                        registry_output,
                        tool_selector,
                        resource_selector,
                    ]
                    with gr.Row():
                        read_resource_button = gr.Button("Read MCP Resource")
                    resource_output = gr.Markdown(
                        value="Select a resource and click **Read MCP Resource**.",
                    )
                    read_resource_button.click(
                        fn=read_mcp_resource,
                        inputs=resource_selector,
                        outputs=resource_output,
                    )

                    gr.Markdown("### Interactive MCP Tool Tester")
                    tool_arguments = gr.Code(
                        label="JSON arguments",
                        language="json",
                        value="{}",
                        lines=8,
                    )
                    with gr.Row():
                        run_tool_button = gr.Button("Run MCP Tool", variant="primary")
                        rebuild_mcp_button = gr.Button("Rebuild PDF Index via MCP")
                        tool_latency = gr.Textbox(
                            label="Execution latency",
                            interactive=False,
                        )
                    tool_result = gr.Code(
                        label="Raw MCP JSON response",
                        language="json",
                        lines=14,
                    )
                    run_tool_button.click(
                        fn=run_mcp_tool,
                        inputs=[tool_selector, tool_arguments],
                        outputs=[tool_result, tool_latency],
                    )
                    rebuild_mcp_button.click(
                        fn=rebuild_pdf_index_via_mcp,
                        outputs=[tool_result, tool_latency],
                    )
                    refresh_button.click(
                        fn=refresh_gateway_registry,
                        outputs=refresh_outputs,
                    )
                    interface.load(
                        fn=refresh_gateway_registry,
                        outputs=refresh_outputs,
                    )

    return interface


if __name__ == "__main__":
    _launch_gradio(build_interface())
