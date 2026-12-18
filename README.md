# RAGLab

An interactive platform for building, visualizing, and evaluating different Retrieval-Augmented Generation (RAG) techniques. It includes minimal implementations of several RAG approaches for question answering.

## Features

- Minimal, readable implementations of multiple RAG techniques
- Question answering over your own documents
- Easy configuration through environment variables
- Reproducible setup with `uv` and a locked dependency file

## Prerequisites

- Python (see `pyproject.toml` for the supported version)
- [uv](https://docs.astral.sh/uv/), a fast Python package and project manager
- An API key for your LLM provider (e.g. OpenAI)

Install `uv` if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd raglab
```

### 2. Install dependencies

```bash
uv sync
```

This creates a `.venv` virtual environment and installs all dependencies pinned in `uv.lock`.

### 3. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and set your keys, for example:

```env
LLM_API_KEY=your-key-here
```
### 4. Run Docker Compose Services
$ cd docker
$ cp .env.example .env
update .env with your credentials
$ cd docker
$ sudo docker compose up -d

### 5. Run the application

```bash
uv run uvicorn --app-dir src main:app --reload
```

The API is available at http://127.0.0.1:8000, with interactive docs at http://127.0.0.1:8000/docs.

The `/api/process/{project_id}` endpoint accepts a `chunking_strategy` of
`fixed_size`, `recursive` (the default), or `semantic`. Semantic chunking uses
the configured embedding provider to find topic boundaries; `chunk_size` and
`overlap_size` still apply.

Vector search uses the `VECTOR_DB_DISTANCE_METHOD` setting (`cosine`, `dot`,
`euclid`, or `manhattan`) when creating a collection. The NLP search and answer
endpoints accept `search_mode`: `vector` (default), `bm25`, or `hybrid`. BM25
uses Qdrant's full-text index on each chunk's `text` payload; hybrid mode
combines that query with dense vector search using Qdrant's built-in reciprocal
rank fusion (RRF). Qdrant 1.20 or newer is required for BM25 scoring.

Search and RAG answer results can optionally be reranked by setting
`RERANKING_BACKEND` and `RERANKING_MODEL_ID` in `.env`. Use `COHERE` with a
Cohere rerank model for native cross-encoder reranking. `OPENAI` and
`OPENROUTER` use the selected chat model to score each query-passage pair.
`RERANKING_CANDIDATE_LIMIT` controls how many initial results are considered
before returning the requested number. Leave `RERANKING_BACKEND` unset to
disable reranking.

Query rewriting can be enabled by setting `QUERY_REWRITER_BACKEND` and
`QUERY_REWRITER_MODEL_ID`. The NLP search and answer endpoints rewrite the
user's query before retrieval; `POST /api/v1/nlp/query/rewrite` returns both
the original and rewritten query. Leave `QUERY_REWRITER_BACKEND` unset to
disable rewriting.

When running with auto-reload, limit file watching to the application source so Uvicorn does not scan Docker's MongoDB data directory:

```bash
uv run uvicorn --app-dir src main:app --reload --reload-dir src
```

## Contributing

Contributions are welcome. Please open an issue to discuss major changes before submitting a pull request.
