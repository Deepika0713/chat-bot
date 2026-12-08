# Hybrid RAG Campus Helpdesk

A local student onboarding chatbot that combines a FastAPI student-record API,
Ollama-powered campus document search, and a Gradio chat interface.

## Project layout

```text
api/        FastAPI student service
chatbot/    Gradio app, Ollama tools, and RAG engine
knowledge/  Main campus handbook
docs/       Optional supplemental .txt and .pdf files for retrieval
legacy/     Previous onboarding implementation, retained for reference
```

## Requirements

- Python 3.10 or later
- Ollama installed and running locally

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Pull the chat and embedding models:

```powershell
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
ollama pull qwen2.5vl:3b
```

Start the services in separate terminals from the project directory:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

```powershell
python -m chatbot.app
```

The API is available at `http://127.0.0.1:8000` and the chat UI at
`http://127.0.0.1:7860`. Student data is held in memory and resets when the API
restarts. If port 7860 (or a requested `GRADIO_SERVER_PORT`) is unavailable, the
app selects another port and Gradio prints the URL to open. To request a
specific port, set `$env:GRADIO_SERVER_PORT = "7861"` in PowerShell before
starting the chatbot. The first multimodal search or index rebuild creates
`multimodal_vector_cache.npz`; later searches reuse cached text/image embeddings
while source files and model settings remain unchanged. PDF images are OCRed
and described with `qwen2.5vl:3b` during indexing. If that model is unavailable,
selectable text is still indexed and the Gradio status reports skipped images.
The index includes
`student_directory_records.pdf` in the project root when present, the supplied
`chatbot/Student Directory Records.pdf` when present, and every `.txt` or
`.pdf` file under `docs/`, as well as the campus handbook. Use the
**Rebuild Multimodal PDF Index** button in Gradio to force re-extraction and
re-embedding.
Enrolled-student roster and count questions use the PDF directory; the FastAPI
service has separate in-memory sample records for explicit live API checks and
registration.

The previous chatbot implementation is retained in `legacy/`; it is not used by
the current app.
