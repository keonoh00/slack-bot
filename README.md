# slack-bot

A Slack bot that answers questions about your own documents: PDFs (including
scans), HWP/HWPX, office files, images and audio recordings. Mention it in a
channel and it searches the indexed documents, answers in Korean with verified
document and page citations, and replies in the thread. Everything runs on your
own hardware: vLLM serves the language model and Qdrant stores the documents.

## How it works

```
Slack ── app_mention ──▶ FastAPI /slack/events ──▶ Redis ──▶ Celery worker
                         verify signature,                    │ load thread history
                         drop redeliveries                    │ answer pipeline ⇄ search ⇄ Qdrant
                                                              │ format the answer for Slack
Slack ◀──────────────── thread reply (chat.postMessage) ◀─────┘
```

1. The API verifies Slack's request signature, ignores Slack's redeliveries of
   an event it has already accepted, and queues the mention in Celery so Slack
   gets its response within 3 seconds.
2. The worker loads the earlier messages of the thread as conversation history,
   so follow-up questions work.
3. The answer pipeline (below) searches the documents and writes an answer
   whose every citation is checked against the passages it retrieved.
4. A second model call reformats the answer for Slack. If the reformatted text
   contains a number the original answer did not, or changes the citations,
   the original is sent instead. Citations become `[1]`, `[2]` with a list of
   document names and pages.

### Answer pipeline

A LangGraph graph of a few agents, with everything that can be decided
deterministically done in code. [docs/agentic-rag.md](docs/agentic-rag.md)
describes it in detail (in Korean).

```
question ─► plan ─► retrieval agents ─► assess ─► answer ─► verify ─► END
             │      (one per task, ▲      │         │
             │       in parallel)  ├──────┘         │  re-run only tasks short of evidence
             │                     └────────────────┘  or whose evidence did not answer
             └─► chat (greetings; no search)
```

| Step | What it does | Code |
| --- | --- | --- |
| plan | Planning agent (one model call): rewrites the question to stand alone, states its intent and splits it into up to 4 independent search tasks, each with a query, its purpose, the evidence it needs and the documents it names | `app/agent/planning.py` |
| retrieval agents | One subgraph per task, run in parallel. Each calls the search tool (MCP `search_documents`, or the same search in process), reviews the results and decides its next step: done, rewrite the query, widen the scope (all documents, more candidates, neighboring chunks), narrow it to documents, or stop. With no passage above the reranker threshold it widens without asking the model. Code checks each decision: one rewrite per task, no repeated or near-duplicate search, no stop before every document was searched, and no further widening once a wide search changed nothing. Identical searches of two agents are sent once | `app/agent/retrieval.py` |
| assess | Code, no model: checks that every task found evidence, re-runs only the tasks that are short of it and can still search, and returns the no-evidence reply without calling the answer model when no passage scored above the relevance threshold | `app/agent/assessment.py` |
| answer | Answer agent: answers from the merged, deduplicated evidence of all tasks with `[S1]` citations, naming the requirements it could not confirm. If it cannot answer from evidence the agents accepted, those tasks search further | `app/agent/answering.py` |
| verify | Code: every cited label must be a retrieved passage, and a document answer must cite at least one. Otherwise the answer is regenerated once; if it still fails, the whole answer is withheld | `app/agent/citations.py` |

Inside the search tool, dense (embedding) and sparse (BM25 over Korean
character bigrams) results from Qdrant are fused with reciprocal rank fusion
and reranked by a cross-encoder (`app/rag/search.py`).

Each question is limited to `RAG_MAX_ROUNDS` retrieval rounds,
`RAG_AGENT_STEPS` searches per agent per round, `RAG_MAX_SEARCH_CALLS` search
tool calls and `RAG_TIME_BUDGET` seconds before no new search starts.

The pipeline returns a JSON result (`app/agent/result.py`) with the status,
answer, citations and their chunk IDs, the verification outcome, every task
with its search history and status, the evidence assessment, the evidence,
model and search call counts, and timings. The prompts live in
[app/agent/prompts.py](app/agent/prompts.py).

Search runs inside the worker by default. Set `RAG_MCP_URL` to send it through
the MCP search server instead (see below).

## Requirements

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- Redis, Qdrant, and an OpenAI-compatible chat endpoint.
  [docker-compose.yaml](docker-compose.yaml) runs all three; the vLLM
  container needs an NVIDIA GPU. It takes 75% of the GPU's memory
  (`VLLM_GPU_MEMORY_UTILIZATION`) and leaves the rest to the worker's
  embedding and reranker models, which need about 5 GiB on the same GPU.
- A Slack workspace where you can install apps
- Optional, for indexing: LibreOffice (office files; HWP/HWPX with the
  [H2Orestart](https://github.com/ebandal/H2Orestart) extension) and ffmpeg
  (audio)

## Slack app setup

1. Create an app at <https://api.slack.com/apps>.
2. Under **OAuth & Permissions**, add these bot token scopes:
   - `app_mentions:read`
   - `chat:write`
   - `channels:history` and `groups:history` (thread history in public and
     private channels)
   - `assistant:write` (optional: shows a "답변 작성 중..." status while the
     bot works)

   Install the app and copy the **Bot User OAuth Token** (`xoxb-...`).
3. Under **Basic Information**, copy the **Signing Secret**.
4. Under **Event Subscriptions**, enable events, set the request URL to
   `https://<your-host>/slack/events`, and subscribe to the `app_mention` bot
   event. The API must be running and reachable for Slack to accept the URL.
5. Invite the bot to the channels where it should answer.

## Configuration

Copy [.env.example](.env.example) and fill in the values. The poe tasks read
`.env.dev` for development and `.env.prod` for `prod-celery` and `prod-mcp`.

```bash
cp .env.example .env.dev
```

The `RAG_*` settings (reranker model, candidate pool, scope levels, agent
limits, citation retries, MCP URL) are optional; `.env.example` lists their
defaults.

The containers in `docker-compose.yaml` listen on `127.0.0.1` only. To reach them
from another machine, for example a GPU server on a private network, set
`DOCKER_BIND_ADDRESS` to that network interface's address. Do not use `0.0.0.0`:
Redis and Qdrant have no authentication, and ports published by Docker bypass
host firewalls such as ufw.

## Running locally

```bash
uv sync
uv run poe dev-docker                        # Redis, Qdrant and vLLM
uv run hf download BAAI/bge-reranker-v2-m3   # reranker, loaded from the cache
uv run poe rag-index data/pdf/handbook.pdf   # index at least one document
uv run poe dev-api                           # API on http://localhost:8000
uv run poe dev-celery                        # worker, restarts on code changes
```

Slack has to reach `/slack/events` over HTTPS. `uv run poe dev-tunnel` runs a
Cloudflare Tunnel with `CLOUDFLARE_TUNNEL_TOKEN`; point the tunnel at
`http://localhost:8000`. Any other HTTPS tunnel works too.

## Indexing documents

```bash
uv run poe rag-index data/pdf/a.pdf data/docs/b.hwp
uv run poe rag-index --recreate data/docs     # every supported file in a folder
uv run poe rag-index --dry-run data/docs      # parse and chunk only
```

| Input | Handling |
| --- | --- |
| PDF | Layout-aware chunks of about 500 tokens (pymupdf4llm). Pages that need it get Korean OCR (RapidOCR PP-OCRv5 Korean); `--ocr force` OCRs every page, `--ocr off` none |
| Images | OCR, as a one-page scan |
| HWP / HWPX | LibreOffice + H2Orestart → PDF when the extension is installed (keeps pages and table layout); otherwise the built-in HWP 5.x / HWPX text extractor |
| DOCX, PPTX, XLSX, … | LibreOffice → PDF |
| Audio / video | Whisper speech-to-text with timestamps (`--asr-model`, default `openai/whisper-large-v3-turbo`) |
| TXT / MD | Paragraph chunks |

- Each chunk is stored with a dense vector (`QDRANT_EMBEDDING_MODEL_NAME`) and
  a sparse BM25 vector.
- Indexing a file again replaces its earlier chunks and leaves other files
  alone. Files are identified by file name, so two different files with the
  same name replace each other.
- `--recreate` drops the whole collection first. Use it after changing the
  embedding model, and once when upgrading from the dense-only collection
  layout.
- Indexing downloads the embedding, OCR and speech models. The worker only
  loads the embedding and reranker models from the Hugging Face cache, so
  download them on the machine that runs the worker before starting it.
- PDFs under `data/pdf/` are gitignored.

To try a search without Slack:

```bash
uv run poe rag-search "검색할 질문" --top-k 5
```

## MCP search server

`app/mcp/server.py` exposes the document search as MCP tools:
`search_documents` (hybrid search with reranking), `get_chunks` and
`list_documents`.

```bash
uv run poe dev-mcp                                   # Streamable HTTP, 127.0.0.1:8100/mcp
uv run python -m app.mcp.server --transport stdio    # for desktop MCP clients
```

With `RAG_MCP_URL=http://127.0.0.1:8100/mcp`, the worker searches through the
server, and the embedding and reranker models load in the server process
instead of the worker.

## Evaluation

```bash
uv run poe eval-generate --per-doc 100          # questions from every indexed document
uv run poe eval-generate --compose compound=100,partial=50
uv run poe eval --sample 200                    # score a stratified sample
uv run poe eval --sample 200 --update-baseline  # record evals/baseline.json
uv run poe eval-regression                      # sample of 200 vs the baseline; exit 1 on regression
```

- The generator writes `single`, `numeric`, `multi_hop` and `unanswerable`
  questions to `evals/data/qa.jsonl`. `--compose compound=N,partial=N` adds
  questions made of two existing ones: two answerable ones (`compound`), or
  an answerable and an unanswerable one (`partial`, which must be answered in
  part). Each answerable question keeps a verbatim
  quote of its source passage; an unanswerable question is kept only if a
  search of the whole collection finds nothing that answers it. Items are
  marked `reviewed: false` until a person checks them. They quote your
  documents, so treat the file as confidential as the documents.
- The runner scores the pipeline's JSON responses: answer accuracy (graded by
  a model against the reference answer), compound question resolution,
  partial question handling, key-fact recall, unanswerable accuracy and
  hallucination rate, false refusals, withheld answers, retrieval recall and
  complete evidence, citation hits and citation errors, latency, and model
  and search call counts. Reports go to
  `evals/results/`. Set `EVAL_JUDGE_BASE_URL`, `EVAL_JUDGE_MODEL` and
  `EVAL_JUDGE_API_KEY` to grade with a different model.
- `.github/workflows/eval.yml` runs the regression check for pipeline changes
  on a self-hosted runner labeled `gpu`, and the full set nightly.

## Deployment

The [Dockerfile](Dockerfile) builds an image that serves the API with uvicorn
on port 8000. The worker can run from the same image:

```bash
docker build -t slack-bot .
docker run -d --env-file .env.prod -p 127.0.0.1:8000:8000 slack-bot
docker run -d --env-file .env.prod \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  slack-bot .venv/bin/celery -A app.celery:celeryApp worker --concurrency=1 --loglevel=INFO
```

Inside a container, `localhost` is the container itself, so point `REDIS_URL`,
`VLLM_BASE_URL` and `QDRANT_URL` at addresses the container can reach. You can
also run the worker on the host with `uv run poe prod-celery`, and the MCP
search server with `uv run poe prod-mcp`.

The worker logs each question's full answer at INFO level. If your documents
are confidential, treat the worker logs as confidential too.

## Development

```bash
uv run pytest
uv run ruff check
```

`uv run pytest` never touches the GPU. Tests that load the real embedding and
reranker models onto the GPU are marked `gpu` and run only on request:

```bash
uv run poe test-gpu   # same as: uv run pytest --gpu -m gpu
```

They need the models in the local Hugging Face cache and 3 GiB of free GPU
memory (one model is loaded at a time); when the shared GPU has less, they are
skipped.

### End-to-end tests

`e2e/` mentions the bot the way Slack does and checks the reply. A signed event
goes through the real `/slack/events` route, Redis, a Celery worker, the agent
graph, Qdrant search with the real embedding and reranker models, and vLLM.
Only Slack is replaced, by a local fake Web API, so nothing is posted to a
workspace. The documents in `e2e/corpus` are indexed first.

```bash
uv run poe dev-docker   # vLLM, Qdrant, Redis
uv run poe test-e2e     # same as: uv run pytest e2e -v
```

Settings come from `.env.dev` (or the file named by `E2E_ENV_FILE`); variables
set in the environment win. Whatever the file says, the run indexes into its
own Qdrant collection, deleted afterwards, and uses its own Celery queue, so
it leaves the real collection and a running worker alone. A run takes about a
minute with the models on the GPU and about two on the CPU;
`E2E_REPLY_TIMEOUT` (default 900 seconds) is how long one reply may take.

## Project layout

| Path | Contents |
| --- | --- |
| `app/api` | FastAPI routes: `/slack/events` and `/health` |
| `app/slack` | Slack client, event schemas, thread history, redelivery check |
| `app/celery` | Celery app and the task that answers a mention |
| `app/agent` | Agent graph (planning, retrieval agents, assessment, answer), prompts, evidence merging, citation checks, Slack formatter |
| `app/rag` | Hybrid search, reranking, Qdrant layout, search backends |
| `app/mcp` | MCP search server |
| `app/ingest` | Document loaders (PDF/OCR, HWP/HWPX, office, audio) and indexer |
| `app/config` | Settings read from the environment |
| `evals` | Evaluation set generator, runner and scoring |
| `e2e` | End-to-end tests against the running stack, and the documents they index |
