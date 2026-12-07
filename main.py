import json
from email.parser import BytesParser
from email.policy import default
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ValidationError


class Student(BaseModel):
    rollno: int
    name: str
    fname: str
    gender: str
    age: int | None = None
    branch: str | None = None


students_db: list[Student] = [
    Student(
        rollno=1,
        name="Alice",
        fname="Robert",
        gender="Female",
        age=20,
        branch="CSE",
    ),
    Student(
        rollno=2,
        name="Bob",
        fname="James",
        gender="Male",
        age=21,
        branch="ECE",
    ),
]

app = FastAPI()


def _form_data(body: bytes, content_type: str) -> dict[str, str]:
    if content_type.startswith("application/x-www-form-urlencoded"):
        return {
            key: values[-1]
            for key, values in parse_qs(body.decode("utf-8"), keep_blank_values=True).items()
        }

    message = BytesParser(policy=default).parsebytes(
        b"Content-Type: "
        + content_type.encode("utf-8")
        + b"\r\nMIME-Version: 1.0\r\n\r\n"
        + body
    )
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name and not part.get_filename():
            fields[name] = part.get_content()
    return fields


async def _student_input(request: Request) -> Student:
    data = dict(request.query_params)
    body = await request.body()
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()

    if body and content_type == "application/json":
        try:
            body_data = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
        if not isinstance(body_data, dict):
            raise HTTPException(status_code=422, detail="Student data must be a JSON object")
        data.update(body_data)
    elif body and content_type in (
        "application/x-www-form-urlencoded",
        "multipart/form-data",
    ):
        try:
            data.update(_form_data(body, request.headers["content-type"]))
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="Form data must be UTF-8 encoded") from exc
    elif body:
        raise HTTPException(status_code=415, detail="Use JSON or form-encoded student data")

    try:
        return Student(**data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc


@app.get("/")
def health_check():
    return {"message": "Student API is running"}


@app.get("/students", response_model=list[Student])
def get_students(
    rollno: int | None = None,
    gender: str | None = None,
    branch: str | None = None,
):
    students = students_db
    if rollno is not None:
        students = [student for student in students if student.rollno == rollno]
    if gender is not None:
        students = [student for student in students if student.gender == gender]
    if branch is not None:
        students = [student for student in students if student.branch == branch]
    return students


@app.get("/students/{rollno}", response_model=Student)
def get_student(rollno: int):
    for student in students_db:
        if student.rollno == rollno:
            return student
    raise HTTPException(status_code=404, detail="Student not found")


@app.post("/students", response_model=Student, status_code=status.HTTP_201_CREATED)
async def create_student(request: Request):
    student = await _student_input(request)
    if any(existing.rollno == student.rollno for existing in students_db):
        raise HTTPException(status_code=409, detail="A student with this rollno already exists")
    students_db.append(student)
    return student


@app.delete("/students/{rollno}")
def delete_student(rollno: int):
    for index, student in enumerate(students_db):
        if student.rollno == rollno:
            del students_db[index]
            return {"message": "Student deleted"}
    raise HTTPException(status_code=404, detail="Student not found")