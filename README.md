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

```
question ─► plan ─► retrieve ─► judge ─► answer ─► verify
             │       ▲ ▲          │        │
             │       │ └─ widen ◄─┘        │  (evidence insufficient)
             │       └─── widen ◄──────────┘  (no answer from the evidence)
             └─► chat (greetings; no search)   widening happens up to 2 times
```

| Step | What it does | Code |
| --- | --- | --- |
| plan | Rewrites the question to stand alone (resolving follow-ups) and splits it into up to 4 sub-queries; picks target documents if the question names them, which are then searched on their own as well as alongside the whole collection | `app/agent/graph.py` |
| retrieve | Per sub-query: dense (embedding) + sparse (BM25 over Korean character bigrams) search in Qdrant, fused with reciprocal rank fusion, then reranked by a cross-encoder. Results of all sub-queries are merged into one labeled evidence set | `app/rag/search.py`, `app/agent/evidence.py` |
| judge | The model checks per sub-query whether the evidence answers it. Partial or missing sub-queries are searched again with a wider scope: all documents, a larger candidate pool, neighboring chunks and a broader query, then the full question | `app/agent/graph.py` |
| answer | Answers only from the evidence, citing passages as `[S1]`. If it cannot answer from evidence the judge accepted (for example because the plan picked the wrong document), the scope is widened as above | `app/agent/prompts.py` |
| verify | Every cited label must be a retrieved passage, and a document answer must cite at least one. Otherwise the answer is regenerated once; if it still fails, the whole answer is withheld | `app/agent/citations.py` |

The pipeline returns a JSON result (`app/agent/result.py`) with the status,
answer, citations and their chunk IDs, the verification outcome, sub-query
statuses, the evidence and timings. The prompts live in
[app/agent/prompts.py](app/agent/prompts.py).

Search runs inside the worker by default. Set `RAG_MCP_URL` to send it through
the MCP search server instead (see below).

## Requirements

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- Redis, Qdrant, and an OpenAI-compatible chat endpoint.
  [docker-compose.yaml](docker-compose.yaml) runs all three; the vLLM
  container needs an NVIDIA GPU.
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

The `RAG_*` settings (reranker model, candidate pool, expansion rounds,
citation retries, MCP URL) are optional; `.env.example` lists their defaults.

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
uv run poe eval --sample 200                    # score a stratified sample
uv run poe eval --sample 200 --update-baseline  # record evals/baseline.json
uv run poe eval-regression                      # sample of 200 vs the baseline; exit 1 on regression
```

- The generator writes `single`, `numeric`, `multi_hop` and `unanswerable`
  questions to `evals/data/qa.jsonl`. Each answerable question keeps a verbatim
  quote of its source passage; an unanswerable question is kept only if a
  search of the whole collection finds nothing that answers it. Items are
  marked `reviewed: false` until a person checks them. They quote your
  documents, so treat the file as confidential as the documents.
- The runner scores the pipeline's JSON responses: answer accuracy (graded by
  a model against the reference answer), key-fact recall, unanswerable
  accuracy and hallucination rate, false refusals, withheld answers,
  retrieval recall, citation hits and latency. Reports go to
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

## Project layout

| Path | Contents |
| --- | --- |
| `app/api` | FastAPI routes: `/slack/events` and `/health` |
| `app/slack` | Slack client, event schemas, thread history, redelivery check |
| `app/celery` | Celery app and the task that answers a mention |
| `app/agent` | Answer pipeline, prompts, evidence merging, citation checks, Slack formatter |
| `app/rag` | Hybrid search, reranking, Qdrant layout, search backends |
| `app/mcp` | MCP search server |
| `app/ingest` | Document loaders (PDF/OCR, HWP/HWPX, office, audio) and indexer |
| `app/config` | Settings read from the environment |
| `evals` | Evaluation set generator, runner and scoring |
