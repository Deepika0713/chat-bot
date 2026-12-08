# DIIAI-20 — Build a Simple Python API Connected to Ollama

**Internship Organization:** National Informatics Centre (NIC), Bhubaneswar  
**Assignment ID:** DIIAI-20  
**Assignment:** Build a Simple Python API Connected to Ollama

## Overview

This assignment focuses on building a simple Python REST API that connects to a locally running Ollama server and interacts with a lightweight Large Language Model (LLM).

The application provides HTTP endpoints to check the server status and send user prompts to the Ollama model. It receives the model's response and returns it in JSON format.

The project also includes basic error handling for missing user inputs and unavailable Ollama servers.

## Objectives

- Install Ollama locally and download a lightweight language model.
- Set up a Python project environment using preferred web and HTTP libraries.
- Create a `GET` endpoint that returns the server status in JSON format.
- Create a `POST` endpoint that accepts a user prompt and sends it to Ollama.
- Return the generated model response through the API.
- Implement basic error handling for missing inputs and unreachable Ollama servers.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming language |
| Ollama | Runs local Large Language Models |
| FastAPI | Building REST API endpoints |
| Uvicorn | Running the Python API server |
| HTTP / JSON | Communication between the API and Ollama |

## Architecture

```text
       User / API Client
               |
               v
        Python REST API
               |
          GET / POST
               |
               v
        API Request Handler
               |
               v
          Ollama Server
               |
               v
         Language Model
               |
               v
        Generated Response
               |
               v
        JSON API Response
```

## Installation and Setup

### 1. Install Ollama

Download and install Ollama from:

https://ollama.com/download

Verify the installation:

```bash
ollama --version
```

### 2. Download a Lightweight Model

For example, download Llama 3.2:

```bash
ollama pull llama3.2
```

Run the model:

```bash
ollama run llama3.2
```

Ollama generally runs its local API server at:

```text
http://localhost:11434
```

### 3. Set Up the Python Environment

Create a virtual environment:

```bash
python -m venv venv
```

Activate it.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

For a FastAPI implementation:

```bash
pip install fastapi uvicorn requests
```

## API Endpoints

The application exposes the following endpoints.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks whether the Python API is running |
| POST | `/generate` | Accepts a user prompt and returns the Ollama model response |

*Note: These endpoint paths are illustrative. Update them to match the actual implementation.*

## API Workflow

### 1. GET Request — Server Status

The GET endpoint checks the API status and returns a JSON response.

Example:

```http
GET http://127.0.0.1:8000/
```

Example response:

```json
{
  "status": "success",
  "message": "API is running"
}
```

### 2. POST Request — Generate Model Response

The POST endpoint receives a user prompt, forwards it to Ollama, and returns the generated response.

Example request:

```http
POST http://127.0.0.1:8000/generate
```

Request body:

```json
{
  "prompt": "Explain Artificial Intelligence in simple words."
}
```

Example response:

```json
{
  "response": "Artificial Intelligence is a technology that enables machines to perform tasks that normally require human intelligence."
}
```

*Example responses are illustrative; actual responses depend on the selected model.*

## Running the Application

Start the Ollama service and ensure the selected model is available.

Run the Python API server:

```bash
uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

If FastAPI is used, interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## Error Handling

The application should handle the following scenarios:

| Error Scenario | Expected Handling |
|---|---|
| Missing prompt | Return an appropriate validation error |
| Empty user input | Reject the request |
| Ollama server unavailable | Return a meaningful connection error |
| Model not installed | Display an appropriate model-related error |
| Invalid API request | Return an appropriate HTTP error response |

## Expected Outcome

After completing the assignment:

- The Python API server runs successfully.
- The GET endpoint returns server status in JSON format.
- The POST endpoint accepts user prompts.
- The API communicates with the locally running Ollama server.
- The selected LLM generates a response.
- The generated response is returned to the client in JSON format.
- Basic errors are handled appropriately.

## Learning Outcomes

- Understanding REST API development using Python.
- Learning GET and POST HTTP methods.
- Understanding client-server communication.
- Connecting Python applications with locally hosted LLMs.
- Working with Ollama and lightweight language models.
- Processing JSON requests and responses.
- Implementing basic API validation and error handling.

---

**Assignment:** DIIAI-20  
**Project:** Python API Connected to Ollama  
**Internship Organization:** National Informatics Centre (NIC), Bhubaneswar
