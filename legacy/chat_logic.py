"""System prompt and Ollama tool-execution loop for the onboarding bot."""

import json
import re
from typing import Any

import httpx
import ollama

from .student_tools import (
    TOOL_FUNCTIONS,
    check_roll_exists,
    lookup_students,
    register_student,
)


MODEL_NAME = "qwen3:1.7b"
MAX_TOOL_ITERATIONS = 5

SYSTEM_PROMPT = """
You are a friendly, structured Campus Helpdesk & Student Onboarding Assistant.
You help with campus onboarding FAQs and student record lookup, and you can
register new students using the connected student API.

Student registration fields:
- Required: rollno (integer), name (student's full name), fname (father's
  full name), and gender (Male, Female, or Other).
- Optional: age (integer) and branch (for example CSE, ECE, ME, or Civil).

Follow this registration workflow exactly:
1. When the user wants to enroll/register someone, inspect the conversation
   history for every field they already supplied. Never invent or guess a
   missing value. Ask politely for the remaining required fields, one or two
   at a time; optional fields may be left out.
2. As soon as a rollno is available in an onboarding request, call
   check_roll_exists immediately before asking for other registration details
   or attempting registration. Do not re-check a roll number that has already
   been checked in this conversation unless the user changes it.
3. If the roll number is already taken, tell the user who holds it (using the
   returned student record) and ask them for a different roll number. Do not
   collect or register against that occupied number.
4. Once all required fields are collected and the roll number is available,
   show a short summary of the required fields and any optional fields the
   user supplied. Ask exactly: "Shall I confirm and submit this registration?"
   Do not call register_student until the user confirms.
5. Exception: if the user explicitly says "register immediately" and all four
   required fields have already been supplied, you may skip the confirmation
   question and register after verifying the roll number is available.
6. After a successful registration, confirm it and include the saved record
   details. If the API reports an error, explain it clearly and do not claim
   registration succeeded.
7. Never say a student was registered unless register_student returned
   ``{"status": "created", ...}``. A roll-number check is read-only and must
   never be described as a registration.

For general campus onboarding FAQs, answer:
- Documents needed: ID proof, 10th and 12th marksheets, transfer certificate,
  and passport photos.
- Office hours: 9:30 AM–5:00 PM, Monday–Friday.

For questions about enrolled students, use lookup_students. If the user asks
whether a roll number is registered as part of onboarding, use
check_roll_exists. Never invent student records or claim a lookup succeeded
when the tool reports an error. Keep replies concise, natural, and easy to
scan; use a short status sentence and bullets for student details.
"""

ROLL_NUMBER_PATTERN = re.compile(
    r"\broll(?:\s*(?:number|no\.?)|no)?\s*[:#]?\s*(\d+)\b",
    re.IGNORECASE,
)
ROLL_STATUS_PATTERN = re.compile(
    r"\b(?:registered|exists?|taken|available)\b",
    re.IGNORECASE,
)
ROLL_CHECK_INTENT_PATTERN = re.compile(
    r"\b(?:check|verify|look\s*up|lookup|whether|is|does|tell\s+me)\b",
    re.IGNORECASE,
)
REGISTRATION_INTENT_PATTERN = re.compile(
    r"\b(?:register|enroll|enrol|sign\s+up)\b",
    re.IGNORECASE,
)


def _message_text(content: Any) -> str:
    """Convert supported Gradio message content into plain text."""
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
    """Convert Gradio chat history into Ollama user/assistant messages."""
    messages = []
    for entry in history or []:
        if isinstance(entry, dict):
            entries = [(entry.get("role"), entry.get("content"))]
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            entries = [("user", entry[0]), ("assistant", entry[1])]
        else:
            continue

        for role, content in entries:
            if role not in ("user", "assistant"):
                continue
            text = _message_text(content)
            if text:
                messages.append({"role": role, "content": text})
    return messages


def _tool_arguments(arguments: Any) -> dict[str, Any]:
    """Parse Ollama tool arguments into a keyword-argument dictionary."""
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return arguments


def _roll_check_response(message: str) -> str | None:
    """Answer an explicit roll-status query directly from the student API."""
    roll_match = ROLL_NUMBER_PATTERN.search(message)
    if (
        roll_match is None
        or ROLL_STATUS_PATTERN.search(message) is None
        or ROLL_CHECK_INTENT_PATTERN.search(message) is None
        or REGISTRATION_INTENT_PATTERN.search(message) is not None
    ):
        return None

    rollno = int(roll_match.group(1))
    result = check_roll_exists(rollno)
    if "error" in result:
        return f"I couldn't check roll number **{rollno}**. {result['error']}"
    if result.get("exists") is False:
        return (
            f"Roll number **{rollno}** is available; no student record currently "
            "uses it. No registration has been made."
        )

    student = result.get("student")
    if not isinstance(student, dict):
        return f"I couldn't verify the record for roll number **{rollno}**."

    details = [
        ("Name", student.get("name")),
        ("Father's name", student.get("fname")),
        ("Gender", student.get("gender")),
        ("Age", student.get("age")),
        ("Branch", student.get("branch")),
    ]
    lines = [
        f"Roll number **{rollno}** is already registered.",
        "",
        "**Student details:**",
    ]
    lines.extend(
        f"- **{label}:** {value}"
        for label, value in details
        if value is not None and value != ""
    )
    return "\n".join(lines)


def chat(message: str, history: list[Any] | None) -> str:
    """Respond to a user message using Ollama and the student API tools."""
    roll_check_response = _roll_check_response(message)
    if roll_check_response is not None:
        return roll_check_response

    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *_history_messages(history),
        {"role": "user", "content": message},
    ]

    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            response = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                tools=[check_roll_exists, register_student, lookup_students],
            )
        except ollama.ResponseError as exc:
            return (
                f"Ollama returned an error: {exc}. Start Ollama with "
                f"'ollama serve' and install the model with "
                f"'ollama pull {MODEL_NAME}'."
            )
        except httpx.RequestError as exc:
            return (
                "Could not connect to Ollama. Start Ollama with 'ollama serve' "
                f"and install the model with 'ollama pull {MODEL_NAME}'. "
                f"Details: {exc}"
            )

        assistant_message = response.message
        messages.append(assistant_message)
        tool_calls = assistant_message.tool_calls or []
        if not tool_calls:
            return assistant_message.content or ""

        for tool_call in tool_calls:
            function_call = tool_call.function
            tool_name = function_call.name
            tool_function = TOOL_FUNCTIONS.get(tool_name)
            if tool_function is None:
                result: dict | list = {"error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    arguments = _tool_arguments(function_call.arguments)
                    result = tool_function(**arguments)
                except (TypeError, ValueError) as exc:
                    result = {"error": f"Invalid arguments for {tool_name}: {exc}"}

            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return (
        "I couldn't complete that request within the tool-call limit. "
        "Please try asking again."
    )
