# Hybrid RAG Campus Helpdesk

A locally run campus assistant that combines a Gradio chat interface, an
Ollama-powered tool router, PDF/text retrieval with embedded-image OCR, and a
separate FastAPI student-record service.

## Features

- **Chat and tool routing:** `qwen3:1.7b` uses the conversation and available
  tools to answer questions or request a document search or student API action.
- **Hybrid document retrieval:** selectable PDF text and locally OCRed embedded
  images are indexed alongside the campus handbook and supplemental documents.
- **Local OCR:** RapidOCR runs on CPU; EasyOCR can be installed as an optional
  fallback. No Ollama vision model is used.
- **Vector search:** `nomic-embed-text` generates embeddings and NumPy ranks
  results with cosine similarity.
- **Student API tools:** look up FastAPI sample records, check roll numbers, and
  register students after required details and user confirmation are collected.
- **Per-turn telemetry:** see matched/indexed chunk counts, token usage, active
  backends, tool calls, source pages or API endpoints, retrieval share, and
  similarity percentages alongside the chat.
- **Readable responsive UI:** fixed light styling, distinct user and assistant
  message surfaces, highlighted document citations, and a telemetry panel.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Gradio chat<br/>chatbot/app.py]
    UI --> TURN[Turn coordinator]
    TURN --> FAST[PDF image and directory fast paths]
    FAST --> RAG[RAG engine<br/>chatbot/rag_engine.py]
    TURN --> CHAT[Ollama chat and tool router<br/>qwen3:1.7b]
    CHAT -->|search_pdf_records| RAG
    CHAT -->|student tools| TOOLS[HTTP tools<br/>chatbot/api_tools.py]
    TOOLS --> API[FastAPI student service<br/>127.0.0.1:8000]
    FILES[PDFs, docs, campus handbook] --> INDEX[Text extraction and OCR]
    INDEX --> EMBED[nomic-embed-text embeddings]
    EMBED --> CACHE[(multimodal_vector_cache.npz)]
    CACHE --> RAG
    RAG -->|matched chunks and scores| CHAT
    TURN --> TELEMETRY[Turn telemetry<br/>chatbot/telemetry.py]
    CHAT -->|Ollama usage counts| TELEMETRY
    RAG -->|sources and retrieval scores| TELEMETRY
    TOOLS -->|endpoints and tool calls| TELEMETRY
    TELEMETRY --> UI
```

### What happens when a message arrives

1. The Gradio callback creates turn telemetry and checks the PDF-specific
   answer paths. PDF directory questions use the PDF roster as their source of
   truth; matching image questions can use the indexed OCR/image context.
2. For other questions, the app sends the conversation to `qwen3:1.7b`. The
   model may call `search_pdf_records`, `check_roll_exists`,
   `lookup_students`, or `register_student`. Tool results are returned to the
   model so it can compose the response. The tool loop is bounded to five
   iterations.
3. PDF search embeds the query with `nomic-embed-text`, compares it to cached
   vectors using NumPy cosine similarity, and returns the best-matching chunks
   with their document, page/section, content kind, relevance, and retrieval
   share.
4. Student tools make HTTP requests to the local FastAPI service. The API's
   in-memory sample records are separate from the PDF roster; the chatbot uses
   them only when the user explicitly asks about live API records or requests
   registration.
5. The app removes `<think>...</think>` blocks from the displayed answer and
   updates the telemetry panel with the reply.

## PDF indexing and retrieval

The index includes, when present:

- `student_directory_records.pdf` in the project root
- `chatbot/Student Directory Records.pdf`
- `knowledge/campus_handbook.txt`
- Every `.pdf` and `.txt` file under `docs/` (including subdirectories)

For each PDF page, `pypdf` extracts selectable text and divides it into
overlapping chunks of about 500 characters with about 100 characters of
overlap. Embedded images smaller than 100 by 100 pixels are skipped. Larger
images are deduplicated by SHA-256, passed through RapidOCR, and stored with
their filename, page, dimensions, and orientation. OCR lines below 0.5
confidence are excluded. If an image contains no readable text, an image
context record is still indexed for that page.

Text and image chunks are embedded with `nomic-embed-text`. The
`multimodal_vector_cache.npz` cache stores the index and embeddings; its
fingerprint includes source file hashes and relevant model, OCR, and chunking
settings. Unchanged sources can therefore reuse their cached index. Use
**Rebuild PDF Index** in the UI to force extraction and re-embedding.

For each query, the telemetry shows:

- **Chunks matched / indexed chunks** for the retrieval.
- **Prompt, completion, and total tokens.** Ollama's `prompt_eval_count` and
  `eval_count` are used when returned; missing values are estimated as
  `max(1, int(word_count * 1.3))` and labeled as estimates.
- **Similarity / relevance:** cosine similarity is clamped to 0–1 and
  displayed as a percentage. The panel includes average and top-match
  relevance.
- **Retrieval share:** each matched RAG chunk's cosine score divided by the
  sum of matched scores, expressed as a percentage.
- **Sources and tools:** PDF filename and page/section or FastAPI endpoint,
  source kind, per-source scores where applicable, and the tools executed
  during the turn.

## FastAPI service

The service is implemented in `api/main.py` and uses an in-memory list of
sample students. Records reset whenever the API process restarts.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | Health check |
| `GET` | `/students` | List students; optionally filter by roll number, gender, or branch |
| `GET` | `/students/{rollno}` | Look up one student |
| `POST` | `/students` | Create a student; returns a conflict if the roll number is already used |
| `DELETE` | `/students/{rollno}` | Delete one student through the API |

The chatbot exposes tools for checking a roll number, listing/looking up
students, and registering a student. Registration requires roll number, name,
parent name, and gender; the assistant checks availability and asks for
confirmation before submitting. Delete remains an API endpoint and is not
exposed as a chatbot tool.

## Project layout

```text
api/
  main.py                 FastAPI student service
chatbot/
  app.py                  Gradio UI, chat orchestration, and Ollama tool loop
  api_tools.py            HTTP client tools for FastAPI and PDF search
  rag_engine.py           PDF/text extraction, OCR, indexing, and retrieval
  telemetry.py            Per-turn token, source, score, and tool telemetry
  Student Directory Records.pdf
docs/                     Optional supplemental .txt and .pdf sources
knowledge/
  campus_handbook.txt     Main campus reference
legacy/                   Previous implementation; not used by the current app
```

## Install and run

Use Python 3.10–3.12. Python 3.12 is recommended on Windows; Python 3.15 does
not currently have a compatible Windows ONNX Runtime wheel for RapidOCR.

From the project root, create and activate a virtual environment and install
the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install Ollama, start it, and download the chat and embedding models:

```powershell
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

RapidOCR is the default CPU OCR engine. To enable the optional EasyOCR fallback
when RapidOCR cannot be loaded, install it separately:

```powershell
python -m pip install easyocr
```

Start the API and chatbot in separate PowerShell terminals, both from the
project root with the virtual environment activated:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

```powershell
python -m chatbot.app
```

Open `http://127.0.0.1:7860` for the chatbot. The API is available at
`http://127.0.0.1:8000`. If port 7860 is unavailable, the chatbot selects a
free port and prints the URL. To request a specific Gradio port, set it before
launching:

```powershell
$env:GRADIO_SERVER_PORT = "7861"
python -m chatbot.app
```

The first index build requires Ollama and `nomic-embed-text`; subsequent
searches reuse the cache until a source file or relevant index setting changes.
The **Rebuild PDF Index** button explicitly refreshes that cache.
