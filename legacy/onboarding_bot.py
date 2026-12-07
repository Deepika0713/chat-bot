# Install dependencies:
#   pip install fastapi uvicorn ollama requests gradio
#
# Pull the local model:
#   ollama pull qwen3:1.7b
#
# Terminal 1 - start the FastAPI student API:
#   uvicorn api.main:app --reload
#
# Terminal 2 - start this chatbot:
#   python -m legacy.onboarding_bot

import inspect
from typing import Any

import gradio as gr

from .chat_logic import chat


def build_interface() -> gr.ChatInterface:
    """Create the Gradio chat interface, supporting Gradio 5 and 6."""
    interface_options: dict[str, Any] = {
        "fn": chat,
        "title": "Campus Helpdesk & Student Onboarding Bot",
        "description": (
            "Local Ollama assistant connected to FastAPI. Enroll new students "
            "step-by-step, check roll numbers, or look up student records."
        ),
        "examples": [
            "Hi, I want to register a new student",
            "Check if roll number 101 is already registered",
            "Enroll Riya Sharma, roll 105, father Manoj Sharma, Female, branch CSE",
            "Show all students in CSE",
        ],
    }
    if "type" in inspect.signature(gr.ChatInterface).parameters:
        interface_options["type"] = "messages"

    return gr.ChatInterface(**interface_options)


if __name__ == "__main__":
    build_interface().launch(server_name="127.0.0.1", server_port=7860)
