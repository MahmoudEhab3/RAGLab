# RAGLab

An interactive platform for building, visualizing, and evaluating different Retrieval-Augmented Generation (RAG) techniques. It includes minimal implementations of several RAG approaches for question answering.

## Features

- Minimal, readable implementations of multiple RAG techniques
- Upload and process PDF, text, and CSV documents
- Configurable fixed-size and recursive chunking
- Vector, BM25, and hybrid retrieval with Qdrant
- Query rewriting to improve retrieval relevance using conversation history
- Reranking to reorder retrieved documents by relevance
- Support for Cohere, OpenAI, and OpenRouter for query rewriting and reranking
- RAGAS retrieval evaluation with Context Precision and Context Recall using an LLM-as-a-Judge approach.
- Prometheus metrics and Grafana dashboards for the service stack
- Easy configuration through environment variables
- Reproducible setup with `uv` and a locked dependency file

## Architecture

The application is a FastAPI service backed by MongoDB for project, asset, and
chunk metadata, and Qdrant for vector and hybrid search. Prometheus scrapes
metrics from FastAPI, MongoDB, Qdrant, Node Exporter, and Prometheus itself.
Grafana provides dashboards over the Prometheus data source. Docker Compose
runs these services behind Nginx.

## Prerequisites

- Python (see `pyproject.toml` for the supported version)
- [uv](https://docs.astral.sh/uv/), a fast Python package and project manager
- Docker Engine and the Docker Compose plugin (for the full service stack)
- An API key for each configured LLM provider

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

Open `.env` and set the model IDs and API keys for the providers you choose.
At minimum, configure a generation provider and model, an embedding provider
and model, the embedding size, and the vector database settings. Never commit
real API keys.

For local `uvicorn` runs, the application reads the repository-root `.env`.
For Docker Compose, copy the template to `docker/env/.env.app` instead and
configure that file. Inside Docker, set `MONGO_URL` to
`mongodb://mongodb:27017`; `localhost` inside the FastAPI container refers to
the container itself, not the MongoDB service.

### 4. Run Docker Compose Services

If the Compose environment file does not already exist, create it from the
template:

```bash
cp .env.example docker/env/.env.app
```

Set the Docker-specific values and provider credentials in
`docker/env/.env.app`, then start the services from the repository root:

```bash
docker compose -f docker/docker-compose.yml up -d
```

The Compose stack includes FastAPI, MongoDB, Qdrant, Nginx, Prometheus,
Grafana, and Node and MongoDB exporters. Data is persisted in Docker volumes.
Only Nginx publishes a host port by default:

| Service | Local URL |
| --- | --- |
| FastAPI | http://127.0.0.1/ |
| API documentation | http://127.0.0.1/docs |
| Grafana | http://127.0.0.1/grafana/ |
| Prometheus | http://127.0.0.1/prometheus |

When running FastAPI directly instead of through Docker Compose:

```bash
uv run uvicorn --app-dir src main:app --reload
```

The locally run API is available at http://127.0.0.1:8000, with interactive
docs at http://127.0.0.1:8000/docs.

## Typical document workflow

Use the same `project_id` for upload, processing, indexing, and querying. The
following examples use `demo`; replace the file path with a supported document.

1. Upload a document:

   ```bash
   curl -X POST -F "file=@./document.pdf" \
     http://127.0.0.1/api/upload/demo
   ```

2. Process uploaded files into chunks. To process just one uploaded file, pass
   its returned `file_id`; omit `file_id` to process all project files.

   ```bash
   curl -X POST http://127.0.0.1/api/process/demo \
     -H "Content-Type: application/json" \
     -d '{"chunking_strategy":"recursive","chunk_size":500,"overlap_size":20}'
   ```

   `chunking_strategy` supports `recursive` (the default) and `fixed_size`.

3. Add the processed chunks to the vector index:

   ```bash
   curl -X POST http://127.0.0.1/api/v1/nlp/index/push/demo \
     -H "Content-Type: application/json" \
     -d '{"do_reset":true}'
   ```

4. Search or ask a question against the project index:

   ```bash
   curl -X POST http://127.0.0.1/api/v1/nlp/index/search/demo \
     -H "Content-Type: application/json" \
     -d '{"text":"What is in this document?","limit":5,"search_mode":"vector"}'
   ```

   Replace `search` with `answer` at the end of the path to generate a RAG
   answer from the retrieved context. Supported search modes are `vector`,
   `bm25`, and `hybrid`.

The API also provides file upload and processing, index information, reranking,
query rewriting, and retrieval evaluation endpoints. Open the FastAPI docs
(`/docs`) for request and response schemas.

The `/api/process/{project_id}` endpoint accepts a `chunking_strategy` of
`fixed_size` or `recursive` (the default). `chunk_size` and `overlap_size`
control chunk length and overlap.

Vector search uses the `VECTOR_DB_DISTANCE_METHOD` setting (`cosine`, `dot`,
`euclid`, or `manhattan`) when creating a collection. The NLP search and answer
endpoints accept `search_mode`: `vector` (default), `bm25`, or `hybrid`. BM25
uses Qdrant's full-text index on each chunk's `text` payload; hybrid mode
combines that query with dense vector search using Qdrant's built-in reciprocal
rank fusion (RRF). Qdrant 1.20 or newer is required for BM25 scoring.
Indexing returns HTTP 503 with `vectordb_unavailable` if Qdrant cannot be
reached; check the Qdrant service before retrying.

Search and RAG answer results can optionally be reranked by setting
`RERANKING_BACKEND` and `RERANKING_MODEL_ID` in `.env`. Use `COHERE` with a
Cohere rerank model for native cross-encoder reranking. `OPENAI` and
`OPENROUTER` use the selected chat model to score each query-passage pair.
`RERANKING_CANDIDATE_LIMIT` controls how many initial results are considered
before returning the requested number. Leave `RERANKING_BACKEND` unset to
disable reranking. `POST /api/v1/nlp/index/rerank/{project_id}` returns the
ranked candidate list and reranker scores for inspection. Its default `limit`
is the configured candidate limit. For example:

```json
{
  "text": "What does this document say about indexing?",
  "limit": 20,
  "search_mode": "vector"
}
```

Query rewriting can be enabled by setting `QUERY_REWRITER_BACKEND` and
`QUERY_REWRITER_MODEL_ID`. The NLP search and answer endpoints rewrite the
user's query before retrieval. Requests may include a `history` array of
`{"role": "user"|"assistant", "content": "..."}` messages; rewriting uses at
most the last two history messages along with the current query. The history is
optional. `POST /api/v1/nlp/query/rewrite` is available to inspect the rewrite.
Leave `QUERY_REWRITER_BACKEND` unset to disable rewriting.
For example, provide the previous messages separately from the current query:

```json
{
  "text": "What about its limitations?",
  "history": [
    {"role": "user", "content": "What is RAG?"},
    {"role": "assistant", "content": "RAG retrieves context to support generation."}
  ]
}
```

### Retrieval evaluation with RAGAS

Set `RAGAS_BACKEND` to `OPENAI`, `COHERE`, or `OPENROUTER`, and configure
`RAGAS_MODEL_ID`. If `RAGAS_API_KEY` is unset, RAGLab uses the key for the
selected backend (`OPENAI_API_KEY`, `COHERE_API_KEY`, or `OPENROUTER_API_KEY`).
`RAGAS_API_URL` optionally overrides the endpoint for OpenAI-compatible
providers; OpenRouter defaults to `https://openrouter.ai/api/v1`. The Cohere
backend uses Cohere's native client. The judge remains independent from the
answer-generation model.

For example, use `RAGAS_BACKEND=COHERE` with a Cohere model ID, or
`RAGAS_BACKEND=OPENROUTER` with an OpenRouter model ID. The key is selected
from the matching provider setting unless `RAGAS_API_KEY` explicitly overrides
it.

Send a batch of questions and reference answers to
`POST /api/v1/nlp/evaluate/{project_id}`. RAGLab retrieves contexts from that
project's index using the selected `search_mode`, then returns RAGAS Context
Precision and Context Recall per question and as batch averages:

```json
{
  "cases": [
    {
      "question": "What does hybrid search combine?",
      "reference": "Hybrid search combines lexical and dense vector retrieval."
    }
  ],
  "limit": 5,
  "search_mode": "hybrid"
}
```

Each case requires a reference answer. Evaluation requests can contain up to 50
cases and may include the same optional conversation `history`. Cases with no
retrieved contexts receive zero for both metrics.
A starter set of RAG and Qdrant examples is
available in [rag_retrieval_eval.jsonl](datasets/rag_retrieval_eval.jsonl). Each
line is one evaluation case; pass the objects as the request's `cases` array.
The dataset is not added to the vector index automatically. Adjust the
references to match your PDFs after you ingest them.

## Dashboards

Open [Grafana](http://127.0.0.1/grafana/) after starting Docker Compose. The
dashboards in the configured Grafana instance are:

- [FastAPI Observability](http://127.0.0.1/grafana/d/fastapi-observability/fastapi-observability)
- [MongoDB](http://127.0.0.1/grafana/d/AyWQt9jWk/mongodb) - tag: `prometheus`
- [Node Exporter Full](http://127.0.0.1/grafana/d/rYdddlPWk/node-exporter-full) - tag: `linux`
- [Prometheus 2.0 Overview](http://127.0.0.1/grafana/d/eg7kfricbnzswa/prometheus-2-0-overview)
- [Qdrant Dashboard (Prometheus metrics only)](http://127.0.0.1/grafana/d/qdrant_prom_only_divakar/qdrant-dashboard-prometheus-metrics-only)

Prometheus is available at [http://127.0.0.1/prometheus](http://127.0.0.1/prometheus).
It scrapes FastAPI, MongoDB Exporter, Node Exporter, Qdrant, and Prometheus.
The FastAPI metrics endpoint is intended for internal Prometheus scraping and
is blocked from external access by Nginx. On a fresh Grafana volume, configure
Prometheus as a data source and import or provision the dashboards; Compose
does not include dashboard definitions. Change the Grafana admin credentials
before exposing the service beyond a trusted local network.

## Troubleshooting

- Check service status with
  `docker compose -f docker/docker-compose.yml ps`.
- Follow application logs with
  `docker compose -f docker/docker-compose.yml logs -f fastapi`.
- If startup reports that a provider could not be created, verify the selected
  backend, model ID, and corresponding API key in the environment file used by
  that run mode.
- If Qdrant or MongoDB cannot be reached from Docker, use the Compose service
  names (`qdrant` and `mongodb`) in connection settings rather than
  `localhost`.

When running with auto-reload, limit file watching to the application source so Uvicorn does not scan Docker's MongoDB data directory:

```bash
uv run uvicorn --app-dir src main:app --reload --reload-dir src
```

## Contributing

Contributions are welcome. Please open an issue to discuss major changes before submitting a pull request.
