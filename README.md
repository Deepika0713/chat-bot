# Student Records API

A minimal FastAPI REST API for managing student records. Data is stored in memory, so changes are reset when the server restarts.

## Requirements

- Python 3.10 or later

## Install and run

From the project directory:

```powershell
python -m pip install fastapi uvicorn
python -m uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Student fields

| Field | Type | Required |
| --- | --- | --- |
| `rollno` | integer | Yes |
| `name` | string | Yes |
| `fname` | string (father's name) | Yes |
| `gender` | string | Yes |
| `age` | integer or `null` | No |
| `branch` | string or `null` | No |

Two sample students are loaded when the application starts.

## Endpoints

| Method | URL | Description |
| --- | --- | --- |
| `GET` | `/` | Health check |
| `GET` | `/students` | List all students; optionally filter by `rollno`, `gender`, and/or `branch` |
| `GET` | `/students/{rollno}` | Get a student by roll number |
| `POST` | `/students` | Add a student |
| `DELETE` | `/students/{rollno}` | Delete a student by roll number |

### Postman examples

List students:

```http
GET http://127.0.0.1:8000/students
```

Filter students (filters can be combined):

```http
GET http://127.0.0.1:8000/students?gender=Female&branch=ECE
```

Create a student: use `POST http://127.0.0.1:8000/students`, then select **Body → raw → JSON**:

```json
{
  "rollno": 3,
  "name": "Charlie",
  "fname": "David",
  "gender": "Male",
  "age": 20,
  "branch": "CSE"
}
```

The create endpoint also accepts query parameters or form data.

Delete a student:

```http
DELETE http://127.0.0.1:8000/students/3
```

### Response codes

- `201 Created` — student added
- `404 Not Found` — student does not exist
- `409 Conflict` — a student already uses that roll number
- `422 Unprocessable Entity` — student fields are missing or invalid
