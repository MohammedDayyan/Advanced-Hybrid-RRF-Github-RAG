# Hybrid GitHub RAG API

A small FastAPI service that indexes GitHub repository files or supplied text, retrieves relevant passages with BM25 and Ollama embeddings, combines rankings with reciprocal rank fusion (RRF), reranks candidates with Ollama, and asks a Groq chat model to answer using the retrieved context.

## Requirements

- Python 3.10 or newer
- Ollama running locally (or at the URL set in `OLLAMA_BASE_URL`)
- A Groq API key
- Network access to GitHub when using GitHub ingestion

The service uses Ollama for embeddings and reranking. The reranker is best effort: if it is unavailable, the retriever falls back to its RRF scores. The Groq chat completion is required for `/query` to return an answer.

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY` to your Groq key. Keep `.env` private; it is ignored by Git. Adjust the model names and service URLs if your setup differs.

Make sure Ollama is running and has the configured embedding model available. For the defaults:

```powershell
ollama pull nomic-embed-text
ollama pull bge-reranker-v2-m3
```

The configured reranker model must support Ollama's `/api/generate` endpoint. If it is unavailable, retrieval continues using RRF ranking.

## Run

```powershell
uvicorn app.main:app --reload
```

The API is served at `http://127.0.0.1:8000`. Interactive request docs are at `http://127.0.0.1:8000/docs`.

## API

### Ingest a GitHub repository

```http
POST /ingest/github
Content-Type: application/json
```

```json
{
  "owner": "octocat",
  "repo": "Hello-World",
  "ref": "main",
  "max_files": 30
}
```

The loader reads supported text/code files (`.md`, `.py`, `.ts`, `.tsx`, `.js`, `.json`, `.toml`, `.yaml`, `.yml`, `.rst`) up to 25 KB each. A `GITHUB_TOKEN` is optional but can raise GitHub API rate limits.

### Ingest supplied documents

```http
POST /ingest/docs
Content-Type: application/json
```

```json
{
  "docs": [
    {
      "text": "RRF combines ranked lists by summing reciprocal rank scores.",
      "metadata": {"source": "notes.md"}
    }
  ]
}
```

Each document needs a `text` string. `metadata` is optional and can include a `source` label used in citations.

### Ask a question

```http
POST /query
Content-Type: application/json
```

```json
{
  "question": "How does this project combine search results?"
}
```

The response includes the answer, retrieved contexts and sources, timing and token metrics, estimated cost, and a `trace_id`.

## Configuration

Settings are read from environment variables or `.env` at startup. See `.env.example` for the complete list. Main settings:

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Required key for Groq chat completions |
| `GROQ_BASE_URL` | Groq-compatible API base URL |
| `GROQ_MODEL` | Chat model ID available to your Groq account |
| `OLLAMA_BASE_URL` | Ollama service URL |
| `OLLAMA_EMBED_MODEL` | Model used to embed documents and queries |
| `OLLAMA_CROSS_ENCODER_MODEL` | Model used for best-effort passage reranking |
| `GITHUB_TOKEN` | Optional GitHub API token |
| `RRF_K` | RRF rank constant (default `60`) |
| `TRACE_DB_PATH` | SQLite trace database path (default `traces.db`) |

## Notes

- Indexed documents are held in memory and are cleared when the API process restarts. Ingest the documents again after a restart.
- Query traces are stored in a local SQLite database. The database is ignored by Git.
- A Groq `404` during `/query` usually indicates that the configured upstream endpoint or model ID was not found. Check `GROQ_BASE_URL` and `GROQ_MODEL`, then restart the service after changing `.env`.

## Tests

Run the test suite with:

```powershell
python -m pytest
```
