# EDGAR document ingestion

The ingestion command retrieves recent SEC filings, parses and chunks them with
Docling, creates embeddings with OpenAI's `text-embedding-3-small` model, and
stores the chunks in a LangChain PGVector collection. Chunks use the matching
`cl100k_base` tokenizer with a 1,024-token budget by default. Adjust it with
`--chunk-max-tokens` when comparing retrieval quality.

Configure these variables in `.env` or your shell:

- `SEC_USER_AGENT`: your organization and a monitored contact email, as
  required by the SEC.
- `DATABASE_URL`: PostgreSQL connection URL using the psycopg 3 driver, for
  example `postgresql+psycopg://user:password@localhost:5432/agent_rag`.
- `OPENAI_API_KEY`: an API key with access to OpenAI embedding models.

PostgreSQL must have the pgvector extension available. Run the default Apple
10-K/10-Q ingestion with:

```powershell
uv run ingest-edgar
```

Options include `--ticker MSFT`, `--forms 10-K`, `--limit 2`,
and `--chunk-max-tokens 1536`. The default collection is
`edgar_filings_openai_1024`, separate from the previous 512-token collection.
For example, use a larger 1,536-token budget with:

```powershell
uv run ingest-edgar --ticker AAPL --limit 2 --chunk-max-tokens 1536 --collection edgar_filings_openai_1536
```

Use a distinct collection when testing a different chunk budget, then point
search and Q&A requests at that collection. Re-running an ingestion uses stable
chunk IDs based on each filing's accession number and chunk index. The default
collection keeps these 1536-dimensional embeddings separate from any
previously stored Qwen vectors. Embedding requests use the OpenAI API and incur
usage charges.

If the existing LangChain PGVector embedding table was created with a different
vector dimension, reset and recreate all LangChain PGVector tables once with:

```powershell
uv run ingest-edgar --ticker AAPL --limit 1 --reset-pgvector-tables
```

This deletes stored vectors from every collection in those tables. Do not pass
this option on later runs.

Search the ingested chunks with a natural-language query:

```powershell
uv run semantic-search --query "How did Apple describe its revenue growth?" --top-k 5
```

Filter by filing metadata, such as ticker and form:

```powershell
uv run semantic-search --query "revenue growth" --filter '{"ticker":"AAPL","form":"10-K"}'
```

The command returns JSON containing each result's rank, vector distance, chunk
content, and filing metadata. Lower vector distance indicates a closer match.
The same operation is available as
`semantic_search(query, k=5, metadata_filter={"ticker": "AAPL"})` from
`agent_rag.retrieval.semantic_search`; it loads `DATABASE_URL` and
`OPENAI_API_KEY` from `.env` automatically. You may also pass `database_url`
explicitly.

For results spread across different filings, use the diversified search command.
It retrieves a larger candidate pool, then round-robins results by
`accession_number` while preserving each filing's relevance order:

```powershell
uv run diversified-semantic-search --query "revenue growth" --filter '{"ticker":"AAPL","form":"10-K"}' --top-k 5
```

By default, the search retrieves ten candidate chunks per requested result.
Increase `--candidate-pool-size` if the most relevant chunks are concentrated
in a few filings. The function is also available as
`diversified_semantic_search(query, k=5, metadata_filter={"ticker": "AAPL"})`
from `agent_rag.retrieval.diversified_search`.

Ask a question over the retrieved filing chunks with GPT-5.6 Luna:

```powershell
uv run qna-edgar --query "How did Apple's revenue change?" --filter '{"ticker":"AAPL","form":"10-K"}' --top-k 5
```

You can also run the Q&A module directly:

```bash
python -m agent_rag.qa.question_answer --query "How did Apple's revenue change?" --filter '{"ticker":"AAPL","form":"10-K"}' --top-k 5
```

The Q&A response includes an answer with inline chunk citations and the source
chunks with filing metadata. Set `OPENAI_CHAT_MODEL` in `.env` or use `--model`
to select another chat model. `DATABASE_URL` and `OPENAI_API_KEY` are loaded
from `.env`.

## Backend services

The backend consists of FastAPI, PostgreSQL with pgvector, and Redis. DeepAgent
requests are queued by Celery: the API submits the job, a Celery worker runs it,
and PostgreSQL stores its status and result. Run PostgreSQL and Redis before
starting the API and worker.

### Configure the environment

From the project root, create or update `.env`:

```dotenv
SEC_USER_AGENT=YourOrganization contact@example.com
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/agent_rag
OPENAI_API_KEY=your-openai-api-key
CELERY_BROKER_URL=redis://localhost:6379/0
OPENAI_CHAT_MODEL=gpt-5.6-luna
POSTGRES_PASSWORD=replace-with-a-long-random-value
# Optional: Celery jobs processed concurrently (default: 2)
CELERY_WORKER_CONCURRENCY=2

# Optional: derived from DATABASE_URL when omitted.
# CELERY_RESULT_BACKEND=db+postgresql+psycopg://user:password@localhost:5432/agent_rag

# Optional: Backblaze B2 S3-compatible storage
# B2_ENDPOINT=https://s3.<your-bucket-region>.backblazeb2.com
# B2_KEY_ID=your-b2-key-id
# B2_APPLICATION_KEY=your-b2-application-key
# B2_REGION=your-bucket-region
# B2_BUCKET=your-bucket-name
```

The root `.env` is ignored by Git and should contain local secrets only. If it
was already staged, remove it from Git's index without deleting your local
file:

```bash
git rm --cached -- .env
```

The `B2_*` variables are only needed when using the `B2Storage` helper in
`agent_rag.storage.backblaze`; the current API and EDGAR ingestion pipeline do
not use Backblaze. Get the S3 endpoint and region from your bucket details in
Backblaze, and create an application key with only the permissions your use
needs (read/list, write, or delete).

Use the connection URL for your PostgreSQL and Redis instances if they are not
on `localhost`. URL-encode reserved characters in database credentials.
PostgreSQL must have pgvector available, and its user must be able to create
Celery's task-result tables. Results expire after 24 hours. `OPENAI_CHAT_MODEL`
is optional; the default is `gpt-5.6-luna`.

Install the project dependencies from the root directory:

```bash
uv sync
```

Start Redis using your local service manager or, if Redis is installed directly,
in its own terminal:

```bash
redis-server
```

The API and worker load `.env` from the project root. Keep PostgreSQL, Redis,
and the `.env` values available to both processes.

### Run the full app with Docker Compose

The root `Dockerfile` is shared by the API and Celery worker; Compose starts the
worker with its own command. `frontend/Dockerfile` builds the Vite app and
serves it with Nginx, which proxies `/api` requests to FastAPI. Compose also
starts PostgreSQL with pgvector and Redis, with persistent data volumes.

Set `POSTGRES_PASSWORD` in the root `.env` to a long random value containing
URL-safe characters. Then build and start all services from the repository root:

```bash
docker compose up --build
```

Open the frontend at `http://localhost:5173`, the API at
`http://localhost:8000`, and API docs at `http://localhost:8000/docs`. The API,
worker, database, and Redis are available as separate Compose services. To stop
them, press Ctrl+C and run:

```bash
docker compose down
```

Database contents persist in the Compose volume. To also remove persisted
database and Redis data, run `docker compose down --volumes`; this permanently
deletes that local data.

### GitHub Actions CI/CD

The workflow in `.github/workflows/ci-cd.yml` runs backend tests and frontend
lint/build checks on pull requests to `main`. After those checks pass, pushes
to `main` and version tags (`v*`) build the backend and frontend images and
publish them to GitHub Container Registry (GHCR). The worker uses the same
backend image as the API. This publishes images; deploying them to a hosting
provider still requires configuring that provider to pull the GHCR images.

### Start the API

Run in one terminal:

```bash
uv run uvicorn agent_rag.app.api:app --reload
```

The API listens at `http://127.0.0.1:8000`. Interactive docs are at
`http://127.0.0.1:8000/docs`; `GET /health` is a basic health check.

### Start the Celery worker

Run in a second terminal. Set `--concurrency` to the number of tasks to process
at the same time; adjust it based on available CPU and memory:

```bash
uv run celery -A agent_rag.worker.celery_app:celery_app worker \
  --loglevel=INFO --concurrency=4
```

For example, use `--concurrency=2` to run two tasks concurrently. The API can
serve search and Q&A requests without a Celery worker, but `POST /agent/query`
requires the worker and Redis broker to be available.

### Call the API

Search filings with metadata filters and optional candidate-pool size:

```bash
curl -X POST http://127.0.0.1:8000/search/diversified \
  -H "Content-Type: application/json" \
  -d '{"query":"revenue growth","metadata_filter":{"ticker":"AAPL","form":"10-K"},"top_k":5,"candidate_pool_size":50}'
```

Ask a question using standard or filing-diversified retrieval:

```bash
curl -X POST http://127.0.0.1:8000/questions \
  -H "Content-Type: application/json" \
  -d '{"query":"What were the main revenue drivers?","metadata_filter":{"ticker":"AAPL","form":"10-K"},"top_k":5}'
```

```bash
curl -X POST http://127.0.0.1:8000/questions/diversified \
  -H "Content-Type: application/json" \
  -d '{"query":"What were the main revenue drivers?","metadata_filter":{"ticker":"AAPL","form":"10-K"},"top_k":5,"candidate_pool_size":50}'
```

Both Q&A endpoints return a cited answer and source chunks. The DeepAgent
chooses its semantic query, metadata filter, and retrieval sizes, then returns
an answer with filing sources. Submit it as a background job:

```bash
curl -X POST http://127.0.0.1:8000/agent/query \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Compare Apple's revenue growth across recent 10-K filings."}'
```

For a one-off synchronous run without the API or Celery worker, use:

```bash
uv run python -m agent_rag.qa.rag_agent --prompt "What drove Apple's revenue growth?"
```

The API responds with HTTP 202 and a `task_id` plus `status_url`. Poll that URL
until the task reaches `SUCCESS` or `FAILURE`; a successful result contains
both `answer` and cited `sources`:

```bash
curl http://127.0.0.1:8000/agent/tasks/<task_id>
```

## Frontend

The React and TypeScript client lives in `frontend/`. Start the backend services
as described above first. The Vite development server proxies `/api` requests
to `http://127.0.0.1:8000`, so local development does not require separate
FastAPI CORS configuration.

From the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite, usually `http://localhost:5173`. The
frontend provides DeepAgent and direct Q&A modes, optional ticker/form filters,
Markdown and LaTeX rendering, and citation-linked filing source excerpts.
DeepAgent mode requires the API,
Redis, and a running Celery worker; direct Q&A requires the API and PostgreSQL.

The default API base is `/api`. To use another API origin, copy
`frontend/.env.example` to `frontend/.env.local` and set
`VITE_API_BASE_URL` to that base URL. A cross-origin deployment must allow the
frontend origin in FastAPI CORS settings, or route both frontend and API through
the same-origin reverse proxy.
