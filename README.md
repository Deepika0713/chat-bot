# Hybrid RAG Campus Helpdesk

A locally run campus assistant that combines a Gradio chat interface, an
Ollama-powered tool router, a standalone FastMCP multi-server gateway,
PDF/text retrieval with embedded-image OCR, and a separate FastAPI
student-record service.

## Features

- **Chat and tool routing:** `qwen3:1.7b` uses the conversation and available
  tools to answer questions or request a document search or student API action.
- **Hybrid document retrieval:** selectable PDF text and locally OCRed embedded
  images, labeled tables, and charts are indexed alongside DOCX, XLSX, CSV,
  Markdown, text, and standalone image files.
- **Incremental indexing:** SHA-256 per-file hashes skip unchanged extraction and
  embeddings, re-index modified sources only, and prune deleted-file vectors.
- **Multi-file ingestion:** upload documents and images from the RAG tab, or
  place supported files in `chatbot/`, `docs/`, or `uploaded_docs/`. Uploads are
  saved under `uploaded_docs/` and indexed immediately.
- **Index controls:** run a normal incremental sync or explicitly force a
  complete re-embedding. Per-file status includes the sync result, chunk count,
  and SHA-256; the report also shows the number of embeddings computed.
- **Local OCR:** RapidOCR runs on CPU; EasyOCR can be installed as an optional
  fallback. No Ollama vision model is used.
- **Vector search:** `nomic-embed-text` generates embeddings and ChromaDB ranks
  results with cosine similarity.
- **Student API tools:** look up FastAPI sample records, check roll numbers, and
  register students after required details and user confirmation are collected.
- **FastMCP gateway:** discover and call mounted RAG/API tools, inspect live
  index and student resources, and test tools from the Gradio playground.
- **Per-turn telemetry:** see matched/indexed chunk counts, token usage, active
  backends, tool calls, source pages or API endpoints, retrieval share, and
  similarity percentages alongside the chat.
- **Three-tab Gradio UI:** Campus Assistant Chat, RAG Index & File Sync, and
  FastMCP Gateway & Tool Playground. The RAG tab has a scrollable file-status
  view; the playground supports resource reads and interactive JSON tool calls.
- **Readable responsive UI:** light styling, distinct user and assistant
  message surfaces, highlighted document citations, and a telemetry panel.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Gradio chat<br/>chatbot/app.py]
    UI --> TURN[Turn coordinator]
    TURN --> FAST[PDF image and directory fast paths]
    FAST --> RAG[RAG engine<br/>chatbot/rag_engine.py]
    TURN --> MCP[FastMCP Client<br/>mcp_gateway.py]
    TURN --> CHAT[Ollama tool router<br/>qwen3:1.7b]
    CHAT -->|discovered MCP tools| MCP
    MCP -->|RAG tools and resource| RAG
    MCP -->|API tools and resource| API[FastAPI student service<br/>127.0.0.1:8000]
    FILES[PDFs, docs, chatbot files, uploads, campus handbook] --> INDEX[Text extraction and OCR]
    INDEX --> EMBED[nomic-embed-text embeddings]
    EMBED --> CACHE[(ChromaDB PersistentClient)]
    CACHE --> RAG
    RAG -->|matched chunks and scores| CHAT
    TURN --> TELEMETRY[Turn telemetry<br/>chatbot/telemetry.py]
    CHAT -->|Ollama usage counts| TELEMETRY
    RAG -->|sources and retrieval scores| TELEMETRY
    MCP -->|endpoints and tool calls| TELEMETRY
    TELEMETRY --> UI
```

### What happens when a message arrives

1. The Gradio callback creates turn telemetry and checks the PDF-specific
   answer paths. PDF directory questions use the PDF roster as their source of
   truth; matching image questions can use the indexed OCR/image context.
2. For other questions, the app connects to `mcp_gateway.py` with the FastMCP
   client, discovers mounted tools, and sends their schemas with the
   conversation to `qwen3:1.7b`. Tool results are returned to the model so it
   can compose the response. The tool loop is bounded to five iterations.
3. PDF search embeds the query with `nomic-embed-text`, compares it to cached
   embeddings with ChromaDB cosine search, and returns the best-matching chunks
   with their document, page/section, content kind, relevance, and retrieval
   share.
4. Student tools make HTTP requests to the local FastAPI service. The API's
   in-memory sample records are separate from the PDF roster; the chatbot uses
   them only when the user explicitly asks about live API records or requests
   registration.
5. The app removes `<think>...</think>` blocks from the displayed answer and
   updates the telemetry panel with the reply.

## Multi-format indexing and retrieval

The index includes, when present:

- `student_directory_records.pdf` in the project root
- All supported files under `chatbot/` (including PDFs added there)
- `knowledge/campus_handbook.txt`
- Supported files under `docs/` and `uploaded_docs/` (including subdirectories):
  `.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.png`, `.jpg`, `.jpeg`,
  and `.webp`

PDF page text is extracted with `pypdf`; `pdfplumber` extracts labeled,
header-preserving tables. Embedded PDF and DOCX images, spreadsheet images and
charts, and standalone images are OCR-indexed with RapidOCR. Spreadsheet chart
series and data references are also extracted from the workbook. DOCX tables,
spreadsheet sheets, and CSV rows are stored as structured tables with headers
preserved across chunks. Images smaller than 80 by 80 pixels are skipped. OCR
lines below 0.5 confidence are excluded.

ChromaDB persists chunk text, embeddings, and primitive metadata in the
`campus_multimodal_rag` collection under `./chroma_db`. The `file_manifest`
collection stores file hashes, indexing metadata, and the last sync report.
Each incremental sync hashes tracked files, skips unchanged sources without
extraction or embedding calls, updates changed files, and removes vectors and
manifest entries for deleted files. Existing JSON/NPZ cache files from older
versions are no longer read or written.

In the **RAG Index & File Sync** tab, upload multiple supported files to save
them under `uploaded_docs/` and automatically run an incremental sync. Use
**Sync New/Changed Files (Incremental)** to scan all tracked locations without
re-uploading files, or **Force Full Re-Embed All** to recompute every embedding.
The per-file table and summary report distinguish new, modified, unchanged, and
deleted files and show the actual embedding count.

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

The FastMCP gateway is a standalone stdio server with mounted `rag` and `api`
subservers. Its tools are `rag_search_pdf_records`, `rag_rebuild_pdf_index`,
`rag_sync_rag_files`, `api_check_roll_exists`, `api_register_student`, and
`api_lookup_students`. Its live resources are `rag://index/stats` and
`students://directory/live`.

The **FastMCP Gateway & Tool Playground** tab discovers mounted tools and
resources, renders their schemas, reads resource contents, and lets you run
tools with JSON arguments while showing the raw response and execution time.
Registration requires roll number, name, parent name, and gender; the assistant
checks availability and asks for confirmation before submitting. Delete
remains an API endpoint and is not exposed as a chatbot tool.

## Project layout

```text
api/
  main.py                 FastAPI student service
mcp_gateway.py            Standalone FastMCP multi-server gateway
chatbot/
  app.py                  Gradio chat, RAG sync tab, telemetry, and MCP playground
  api_tools.py            Existing direct HTTP/RAG helper functions
  rag_engine.py           Multi-format extraction, OCR, indexing, and retrieval
  telemetry.py            Per-turn token, source, score, and tool telemetry
  *.pdf, *.docx, *.xlsx    Supported reference files can be indexed here
.cursor/
  mcp.json                Cursor stdio configuration for the gateway
uploaded_docs/            Uploaded documents and images (created on first upload)
docs/                     Optional supplemental supported source files
knowledge/
  campus_handbook.txt     Main campus reference
legacy/                   Previous implementation; not used by the current app
chroma_db/                 Persistent chunk/vector and file-manifest collections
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

The standalone gateway is started automatically by the Gradio FastMCP client.
Cursor can also launch it using the checked-in `.cursor/mcp.json` configuration.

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

The first index build requires Ollama and `nomic-embed-text`. The ChromaDB
collections are created in `./chroma_db` when the app is run from the project
root. Subsequent syncs use SHA-256 hashes to skip unchanged files and embed only
newly added or modified sources. Use **Force Full Re-Embed All** in the
**RAG Index & File Sync** tab to recompute every file. The generated index and
uploaded documents are excluded from Git by `.gitignore`.

## Commit and push the current branch

Run these commands from the project root in PowerShell. They commit and push
the branch that is already checked out; they do not create or switch branches.
Confirm the branch and review the worktree before staging:

```powershell
git status --short
git branch --show-current
git diff --check
```

Stage only the files you intend to publish, then review the staged changes:

```powershell
git add README.md .gitignore requirements.txt mcp_gateway.py chatbot/app.py chatbot/rag_engine.py chatbot/telemetry.py
git diff --cached --check
git diff --cached --stat
git commit -m "Switch multimodal RAG storage to ChromaDB"
```

Push to the upstream of the current branch:

```powershell
git push
```

If the current branch does not have an upstream configured, set it to the
same-named branch on `origin` the first time:

```powershell
git push --set-upstream origin HEAD
```

Before committing, confirm that `.venv/`, `.env`, `uploaded_docs/`, and
generated index files are not staged. After the push, GitHub will show the
updated branch and offer the option to open or update a pull request.
