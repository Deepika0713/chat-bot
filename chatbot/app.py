# Setup and run from the project root:
#   ollama pull qwen3:1.7b
#   ollama pull nomic-embed-text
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
    answer_pdf_image_query_with_meta,
    rebuild_multimodal_index,
)
from .telemetry import (
    build_turn_telemetry,
    reset_current_turn_telemetry,
    set_current_turn_telemetry,
)


CHAT_MODEL = "qwen3:1.7b"
EMBED_MODEL = "nomic-embed-text"
GRADIO_SERVER_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are the Campus Helpdesk. Be concise and use tools when needed.
Rules:
- Use the PDF directory as the source of truth for enrolled-student questions, including counts or lists by gender and branch. Do not substitute FastAPI sample records for PDF records, even when asked who is currently enrolled.
- Call search_pdf_records for student-directory tables, campus images or photos, OCR text inside images, and handbook/reference details. This tool searches selectable PDF text and locally OCRed embedded images.
- For image questions, reproduce the tool's extracted OCR text; do not guess at text that OCR did not detect.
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

#index-controls label {
    color: #667085 !important;
    background: transparent !important;
    font-size: 0.78rem;
}

#index-controls {
    gap: 8px;
}

#index-controls button {
    min-height: 42px;
    border: 0 !important;
    border-radius: 999px !important;
    color: #ffffff !important;
    background: linear-gradient(105deg, #4f46e5 0%, #7169ee 56%, #37a8e8 100%) !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.2);
}

#index-controls button:hover {
    filter: brightness(1.04);
    box-shadow: 0 8px 20px rgba(79, 70, 229, 0.26);
}

#index-controls .wrap {
    border: 1px solid #e4e8f2 !important;
    border-radius: 13px !important;
    background: #ffffff !important;
}

#index-controls input {
    border-color: #e4e8f2 !important;
    border-radius: 10px !important;
    color: #344054 !important;
    background: #ffffff !important;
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
    overflow: hidden;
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
    return {
        "search_pdf_records": "PDF/document multimodal retrieval",
        "check_roll_exists": "GET /students/{rollno}",
        "register_student": "POST /students",
        "lookup_students": "GET /students",
    }.get(tool_name, f"Tool {tool_name}")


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


def respond(
    message: str,
    history: list[Any] | None,
) -> tuple[str, dict[str, Any]]:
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

        messages: list[Any] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *_history_messages(history),
            {"role": "user", "content": _message_content({"content": message})},
        ]
        for _ in range(MAX_ITERATIONS):
            prompt_text = "\n".join(_message_content(item) for item in messages)
            try:
                response = ollama.chat(
                    model=CHAT_MODEL,
                    messages=messages,
                    tools=TOOLS,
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
                tool_function = TOOL_FUNCTIONS.get(tool_name)
                prior_tool_count = len(telemetry.tool_calls)
                if tool_function is None:
                    result: Any = {"error": f"Unknown tool: {tool_name}"}
                else:
                    try:
                        result = tool_function(**_tool_data(function_call.arguments))
                    except (TypeError, ValueError, json.JSONDecodeError) as exc:
                        result = {"error": f"Invalid arguments for {tool_name}: {exc}"}
                    except (ollama.ResponseError, ollama.RequestError) as exc:
                        result = {"error": f"Ollama tool {tool_name} failed: {exc}"}
                    except RuntimeError as exc:
                        result = {"error": f"Tool {tool_name} failed: {exc}"}

                if len(telemetry.tool_calls) == prior_tool_count:
                    telemetry.record_tool_call(
                        tool_name,
                        _tool_source_label(tool_name),
                        chunks_matched=telemetry.chunks_matched,
                        total_index_chunks=telemetry.total_index_chunks,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        response = (
            "I couldn't complete that request within the tool-call limit. "
            "Please try again."
        )
        return _plain_response(response), telemetry.to_display_markdown()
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


def build_interface() -> gr.Blocks:
    """Create the responsive chat and telemetry layout."""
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
                with gr.Column(scale=2, elem_id="index-controls"):
                    rebuild_button = gr.Button(
                        "Rebuild PDF Index",
                        variant="primary",
                    )
                    rebuild_status = gr.Textbox(
                        label="Index status",
                        lines=1,
                        interactive=False,
                    )
                    rebuild_button.click(
                        fn=rebuild_multimodal_index,
                        outputs=rebuild_status,
                    )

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

    return interface


if __name__ == "__main__":
    _launch_gradio(build_interface())
