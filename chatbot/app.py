# Setup and run from the project root:
#   ollama pull qwen3:1.7b
#   ollama pull nomic-embed-text
#   ollama pull qwen2.5vl:3b
#   uvicorn api.main:app --reload
#   python -m chatbot.app
# If port 7860 is unavailable, set GRADIO_SERVER_PORT to another free port.

from __future__ import annotations

import inspect
import json
import os
import re
import socket
from typing import Any, Callable

import gradio as gr
import ollama

from .api_tools import (
    check_roll_exists,
    lookup_students,
    register_student,
    search_pdf_records,
)
from .rag_engine import (
    answer_directory_record_query,
    answer_pdf_image_query,
    rebuild_multimodal_index,
)


CHAT_MODEL = "qwen3:1.7b"
EMBED_MODEL = "nomic-embed-text"
GRADIO_SERVER_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are the Campus Helpdesk. Be concise and use tools when needed.
Rules:
- Use the PDF directory as the source of truth for enrolled-student questions, including counts or lists by gender and branch. Do not substitute FastAPI sample records for PDF records, even when asked who is currently enrolled.
- Call search_pdf_records for student-directory tables, campus images or photos, OCR/text inside images, and handbook/reference details. This tool searches both selectable PDF text and vision-generated image descriptions.
- For image questions, reproduce the tool's extracted OCR text and description; do not guess or claim an image lacks a description when tool output contains one.
- Use lookup_students or check_roll_exists only when the user explicitly asks for live FastAPI records.
- Before register_student, collect rollno, name, fname, and gender; never invent missing values.
- Check the roll number with check_roll_exists before registration. If already taken, do not register it.
- Once required details are known and the roll number is available, ask for confirmation before register_student.
- Answer from tool results and report API or search errors honestly."""

TOOLS: list[Callable[..., Any]] = [
    search_pdf_records,
    check_roll_exists,
    register_student,
    lookup_students,
]
TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    function.__name__: function for function in TOOLS
}
THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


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


def respond(message: str, history: list[Any] | None) -> str:
    """Run a bounded Ollama tool-call loop and return a clean chat response."""
    image_answer = answer_pdf_image_query(message)
    if image_answer is not None:
        return image_answer

    directory_answer = answer_directory_record_query(message)
    if directory_answer is not None:
        return directory_answer

    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *_history_messages(history),
        {"role": "user", "content": _message_content({"content": message})},
    ]
    for _ in range(MAX_ITERATIONS):
        try:
            response = ollama.chat(
                model=CHAT_MODEL,
                messages=messages,
                tools=TOOLS,
            )
        except (ollama.ResponseError, ollama.RequestError) as exc:
            return (
                f"Could not complete the request with Ollama: {exc}. "
                f"Make sure Ollama is running and `{CHAT_MODEL}` is available."
            )

        assistant_message = response.message
        messages.append(assistant_message)
        tool_calls = getattr(assistant_message, "tool_calls", None) or []
        if not tool_calls:
            return _plain_response(_message_content(assistant_message))

        for tool_call in tool_calls:
            function_call = tool_call.function
            tool_name = function_call.name
            tool_function = TOOL_FUNCTIONS.get(tool_name)
            if tool_function is None:
                result: Any = {"error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    result = tool_function(**_tool_data(function_call.arguments))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    result = {"error": f"Invalid arguments for {tool_name}: {exc}"}
                except (ollama.ResponseError, ollama.RequestError) as exc:
                    result = {"error": f"Ollama tool {tool_name} failed: {exc}"}
            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return "I couldn't complete that request within the tool-call limit. Please try again."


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
        interface.launch(server_name="127.0.0.1", server_port=server_port)
    except OSError as exc:
        if "Cannot find empty port in range" not in str(exc):
            raise
        fallback_port = _available_gradio_port(0)
        print(
            f"Gradio could not use port {server_port}; "
            f"retrying with port {fallback_port}."
        )
        interface.launch(server_name="127.0.0.1", server_port=fallback_port)


if __name__ == "__main__":
    with gr.Blocks() as interface:
        gr.Markdown("# Campus Helpdesk: Hybrid RAG + Student API (Qwen3 1.7B)")
        rebuild_button = gr.Button("Rebuild Multimodal PDF Index")
        rebuild_status = gr.Textbox(label="Vector index status", interactive=False)
        rebuild_button.click(
            fn=rebuild_multimodal_index,
            outputs=rebuild_status,
        )

        interface_options: dict[str, Any] = {
            "fn": respond,
            "title": "Campus Helpdesk",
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

    _launch_gradio(interface)
