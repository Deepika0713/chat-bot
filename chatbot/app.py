"""Run Ollama and the two local services from the project directory.

Pull models:
  ollama pull qwen3:1.7b
  ollama pull nomic-embed-text

Terminal 1 - student API:
  uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

Terminal 2 - Gradio chatbot:
  python -m chatbot.app
"""

from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable

import gradio as gr
import ollama

from .api_tools import check_roll_exists, lookup_students, register_student
from .rag_engine import search_campus_docs


CHAT_MODEL = "qwen3:1.7b"
EMBED_MODEL = "nomic-embed-text"
MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are the Campus Helpdesk. Be concise and use tools when needed.
Rules:
- Use search_campus_docs for campus policy, fees, documents, hostel, or branch rules.
- Use lookup_students to find or filter existing student records.
- For registration, required fields are rollno, name, fname, and gender. Never invent missing fields.
- As soon as rollno is provided for registration, call check_roll_exists before asking for other fields.
- If the roll number is taken, do not register it. Ask for another.
- Once required fields are known and the roll number is available, summarize the details and ask for confirmation before register_student.
- Call register_student only after the user clearly confirms. Report API errors honestly.
- Answer from tool results; never claim an action succeeded unless its tool confirms it."""

TOOLS: list[Callable[..., Any]] = [
    search_campus_docs,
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


if __name__ == "__main__":
    interface_options: dict[str, Any] = {
        "fn": respond,
        "title": "Campus Helpdesk: Hybrid RAG + Student API (Qwen3 1.7B)",
        "examples": [
            "Which documents do I need to submit for admission?",
            "What is the semester tuition fee and are scholarships available?",
            "Show me the students currently enrolled in CSE.",
            "I want to register a student, roll number 104.",
        ],
    }
    if "type" in inspect.signature(gr.ChatInterface).parameters:
        interface_options["type"] = "messages"

    gr.ChatInterface(
        **interface_options,
    ).launch(server_name="127.0.0.1", server_port=7860)
