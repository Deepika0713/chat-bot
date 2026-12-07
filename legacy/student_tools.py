"""HTTP tools for the local FastAPI student records service."""

import requests


STUDENTS_API_URL = "http://127.0.0.1:8000"


def _api_unavailable_error(exc: requests.RequestException) -> dict[str, str]:
    """Create a helpful error response when the student API cannot be reached.

    Args:
        exc: The request exception raised by the HTTP client.

    Returns:
        A dictionary explaining that the local FastAPI server is unavailable.
    """
    return {
        "error": (
            f"Student API is unavailable at {STUDENTS_API_URL}. "
            "Start it with 'uvicorn api.main:app --reload'. "
            f"Details: {exc}"
        )
    }


def check_roll_exists(rollno: int) -> dict:
    """Check whether a student's roll number is already registered.

    Call this as soon as a roll number is provided during onboarding, before
    collecting the remaining registration details.

    Args:
        rollno: The integer roll number to check.

    Returns:
        A dictionary with ``exists`` set to True and the student record when
        the roll number is taken, or ``exists`` set to False when it is free.
        If the student API is unavailable or returns an unexpected response,
        returns a dictionary with an ``error`` message.
    """
    try:
        response = requests.get(
            f"{STUDENTS_API_URL}/students/{rollno}",
            timeout=10,
        )
    except requests.RequestException as exc:
        return _api_unavailable_error(exc)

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
) -> dict:
    """Register a student through the FastAPI student records service.

    Only call this after the user has supplied all required fields, the roll
    number has been verified as available, and the user has confirmed the
    registration (unless they explicitly requested immediate registration).

    Args:
        rollno: The student's integer roll number.
        name: The student's full name.
        fname: The student's father's full name.
        gender: The student's gender, normally Male, Female, or Other.
        age: The student's age, if provided.
        branch: The student's academic branch, if provided.

    Returns:
        A dictionary containing the created student on success, or an error
        status and response details if the API rejects the registration.
    """
    payload = {
        "rollno": rollno,
        "name": name,
        "fname": fname,
        "gender": gender,
        "age": age,
        "branch": branch,
    }
    try:
        response = requests.post(
            f"{STUDENTS_API_URL}/students",
            json=payload,
            timeout=10,
        )
    except requests.RequestException as exc:
        return _api_unavailable_error(exc)

    if response.status_code == 201:
        return {"status": "created", "student": response.json()}
    if response.status_code in (400, 409, 422):
        return {"status": "error", "detail": response.text}
    return {
        "status": "error",
        "detail": (
            f"Student API returned HTTP {response.status_code}: {response.text}"
        ),
    }


def lookup_students(
    rollno: int | None = None,
    gender: str | None = None,
    branch: str | None = None,
) -> dict | list:
    """Look up one student or search enrolled students.

    Args:
        rollno: If provided, retrieve only the student with this roll number.
        gender: Optional gender filter when listing students.
        branch: Optional branch filter when listing students.

    Returns:
        The matching student record when ``rollno`` is provided, a list of
        student records when searching, or an error dictionary if the record
        is missing or the student API cannot be reached.
    """
    if rollno is not None:
        try:
            response = requests.get(
                f"{STUDENTS_API_URL}/students/{rollno}",
                timeout=10,
            )
        except requests.RequestException as exc:
            return _api_unavailable_error(exc)

        if response.status_code == 200:
            return response.json()
        if response.status_code == 404:
            return {
                "error": f"No student found with roll number {rollno}.",
                "status_code": 404,
            }
        return {
            "error": f"Student API returned HTTP {response.status_code}.",
            "detail": response.text,
        }

    params = {"gender": gender, "branch": branch}
    try:
        response = requests.get(
            f"{STUDENTS_API_URL}/students",
            params=params,
            timeout=10,
        )
    except requests.RequestException as exc:
        return _api_unavailable_error(exc)

    if response.status_code == 200:
        return response.json()
    return {
        "error": f"Student API returned HTTP {response.status_code}.",
        "detail": response.text,
    }


TOOL_FUNCTIONS = {
    "check_roll_exists": check_roll_exists,
    "register_student": register_student,
    "lookup_students": lookup_students,
}
