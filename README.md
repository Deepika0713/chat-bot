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
restarts. The first document search creates `.cache/rag_cache.npz`; later
searches reuse its embeddings. Add `.txt` or `.pdf` reference files to `docs/`
to include them in campus search.

The previous chatbot implementation is retained in `legacy/`; it is not used by
the current app.
