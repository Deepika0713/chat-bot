"""In-memory FastAPI service for campus student records."""

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel


class Student(BaseModel):
    rollno: int
    name: str
    fname: str
    gender: str
    age: int | None = None
    branch: str | None = None


students_db: list[Student] = [
    Student(
        rollno=101,
        name="Aarav Sharma",
        fname="Rajesh Sharma",
        gender="Male",
        age=18,
        branch="CSE",
    ),
    Student(
        rollno=102,
        name="Ananya Patel",
        fname="Kiran Patel",
        gender="Female",
        age=19,
        branch="ECE",
    ),
    Student(
        rollno=103,
        name="Ishaan Verma",
        fname="Sanjay Verma",
        gender="Male",
        age=18,
        branch="ME",
    ),
]

app = FastAPI(title="Campus Student API")


@app.get("/")
def health_check() -> dict[str, str]:
    """Report that the student API is ready."""
    return {"message": "Student API is running"}


@app.get("/students", response_model=list[Student])
def get_students(
    rollno: int | None = None,
    gender: str | None = None,
    branch: str | None = None,
) -> list[Student]:
    """List students, optionally filtering by roll number, gender, or branch."""
    matches = students_db
    if rollno is not None:
        matches = [student for student in matches if student.rollno == rollno]
    if gender is not None:
        matches = [
            student for student in matches
            if student.gender.casefold() == gender.casefold()
        ]
    if branch is not None:
        matches = [
            student for student in matches
            if student.branch is not None
            and student.branch.casefold() == branch.casefold()
        ]
    return matches


@app.get("/students/{rollno}", response_model=Student)
def get_student(rollno: int) -> Student:
    """Return one student by roll number."""
    for student in students_db:
        if student.rollno == rollno:
            return student
    raise HTTPException(status_code=404, detail="Student not found")


@app.post(
    "/students",
    response_model=Student,
    status_code=status.HTTP_201_CREATED,
)
def create_student(student: Student) -> Student:
    """Create a student unless the roll number is already in use."""
    if any(existing.rollno == student.rollno for existing in students_db):
        raise HTTPException(
            status_code=409,
            detail="A student with this rollno already exists",
        )
    students_db.append(student)
    return student


@app.delete("/students/{rollno}")
def delete_student(rollno: int) -> dict[str, str]:
    """Delete one student by roll number."""
    for index, student in enumerate(students_db):
        if student.rollno == rollno:
            del students_db[index]
            return {"message": "Student deleted"}
    raise HTTPException(status_code=404, detail="Student not found")
