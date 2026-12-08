"""End-to-end tests: a Slack mention answered by the whole bot.

A signed Slack event goes through the real FastAPI route, Redis, a Celery
worker, the agent graph, Qdrant hybrid search with the real embedding and
reranker models, and the vLLM server. Only Slack itself is replaced, by a
local fake Web API that records every call, so nothing reaches a workspace.
The documents in e2e/corpus are indexed with `python -m app.ingest` first.

    uv run poe test-e2e

Settings come from .env.dev (or the file in E2E_ENV_FILE); variables already
set in the environment win, e.g. VLLM_BASE_URL=... uv run poe test-e2e.
Whatever the file says, the run indexes into its own Qdrant collection
(deleted afterwards), uses its own Celery queue and fake Slack credentials,
and searches in-process, so it never touches the real collection, a running
worker or the MCP search server.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from dotenv import dotenv_values

E2E_DIR = Path(__file__).resolve().parent
ROOT = E2E_DIR.parent
RUN_ID = uuid.uuid4().hex[:8]
QUEUE = f"e2e-{RUN_ID}"
REQUIRED = [
    "VLLM_API_KEY",
    "VLLM_BASE_URL",
    "VLLM_MODEL",
    "QDRANT_URL",
    "QDRANT_EMBEDDING_MODEL_NAME",
    "REDIS_URL",
]
# Seconds to wait for the bot's reply to one mention.
REPLY_TIMEOUT = float(os.environ.get("E2E_REPLY_TIMEOUT", "900"))

BOT_USER = "U0E2EBOT"
HUMAN_USER = "U0E2EUSER"
CHANNEL = "C0E2E"

for key, value in dotenv_values(
    os.environ.get("E2E_ENV_FILE", ROOT / ".env.dev")
).items():
    if value is not None:
        os.environ.setdefault(key, value)

if missing := [key for key in REQUIRED if not os.environ.get(key)]:
    pytest.exit(
        f"E2E settings missing: {', '.join(missing)}. Set them in .env.dev, "
        "in the environment, or in a file named by E2E_ENV_FILE.",
        returncode=4,
    )

os.environ.update(
    QDRANT_COLLECTION=f"e2e-{RUN_ID}",
    RAG_MCP_URL="",
    SLACK_CODE_MASTER_BOT_TOKEN="xoxb-e2e",
    SLACK_CODE_MASTER_SIGNING_SECRET="e2e-signing-secret",
)


def pytest_collection_modifyitems(config, items):
    # tests/conftest.py sets fake service settings, and app.config.env reads
    # the environment once, so the two suites cannot share a process.
    if any(E2E_DIR not in item.path.parents for item in items):
        raise pytest.UsageError("Run the E2E suite on its own: uv run poe test-e2e")


def pytest_report_header(config):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    return [
        f"e2e: vLLM {os.environ['VLLM_BASE_URL']} ({os.environ['VLLM_MODEL']})",
        f"e2e: Qdrant {os.environ['QDRANT_URL']}, "
        + f"collection {os.environ['QDRANT_COLLECTION']}",
        f"e2e: embedding and reranker models on {device}",
    ]


def _checkVllm(env) -> None:
    import httpx

    response = httpx.get(
        f"{env.vllm.URL.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {env.vllm.API_KEY.get_secret_value()}"},
        timeout=5,
    )
    response.raise_for_status()
    served = [model["id"] for model in response.json()["data"]]

    if env.vllm.MODEL not in served:
        raise RuntimeError(f"it serves {served}, not {env.vllm.MODEL}")


@pytest.fixture(scope="session", autouse=True)
def services():
    """Stop at once, with the address, if a service of the stack is down."""
    import redis
    from qdrant_client import QdrantClient

    from app.config.env import env

    checks = {
        f"vLLM at {env.vllm.URL}": lambda: _checkVllm(env),
        f"Qdrant at {env.qdrant.URL}": lambda: QdrantClient(
            url=env.qdrant.URL, timeout=5
        ).get_collections(),
        "Redis": lambda: redis.Redis.from_url(env.redis.url, socket_timeout=5).ping(),
    }

    for name, check in checks.items():
        try:
            check()
        except Exception as exc:  # noqa: BLE001 - any failure makes it unusable
            pytest.exit(
                f"{name} is not usable: {exc}. Start the stack "
                "(uv run poe dev-docker) or point the settings at it.",
                returncode=3,
            )


def _writePdf(text: str, path: Path) -> None:
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    page.insert_font(fontname="ko", fontbuffer=pymupdf.Font("korea").buffer)

    if (
        page.insert_textbox(
            pymupdf.Rect(56, 56, 539, 786), text, fontname="ko", fontsize=11
        )
        < 0
    ):
        raise ValueError(f"{path.name} does not fit on one page")

    document.save(path)


@pytest.fixture(scope="session")
def corpus(services, tmp_path_factory):
    """Index e2e/corpus into this run's collection; e2e/corpus/pdf becomes PDFs."""
    from qdrant_client import QdrantClient

    from app.config.env import env

    folder = tmp_path_factory.mktemp("corpus")

    for path in (E2E_DIR / "corpus").iterdir():
        if path.is_file():
            shutil.copy(path, folder / path.name)

    for path in (E2E_DIR / "corpus" / "pdf").glob("*.txt"):
        _writePdf(path.read_text(encoding="utf-8"), folder / f"{path.stem}.pdf")

    try:
        indexing = subprocess.run(
            [sys.executable, "-m", "app.ingest", str(folder)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )

        if indexing.returncode != 0:
            pytest.fail(
                f"Indexing failed:\n{indexing.stdout}\n{indexing.stderr}",
                pytrace=False,
            )

        yield sorted(path.name for path in folder.iterdir())

    finally:
        QdrantClient(url=env.qdrant.URL).delete_collection(env.qdrant.COLLECTION)


class FakeSlack:
    """Stands in for the Slack Web API: records every call and answers ok.

    conversations.replies returns the messages put in `threads` for a thread.
    """

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.threads: dict[str, list[dict]] = {}
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handlerClass())
        self.url = f"http://127.0.0.1:{self._server.server_port}/api/"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def callsTo(self, method: str, threadTs: str) -> list[dict]:
        with self._lock:
            return [
                args
                for name, args in self.calls
                if name == method and args.get("thread_ts") == threadTs
            ]

    def _answer(self, method: str, args: dict) -> dict:
        with self._lock:
            self.calls.append((method, args))

        if method == "conversations.replies":
            return {
                "ok": True,
                "messages": list(self.threads.get(args.get("ts"), [])),
                "response_metadata": {"next_cursor": ""},
            }

        if method == "chat.postMessage":
            return {"ok": True, "channel": args.get("channel"), "ts": _newTs()}

        return {"ok": True}

    def _handlerClass(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self._reply(parse_qs(urlsplit(self.path).query))

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))

                if "json" in (self.headers.get("Content-Type") or ""):
                    self._reply(json.loads(raw or b"{}"))
                else:
                    self._reply(parse_qs(raw.decode()))

            def _reply(self, args: dict):
                args = {
                    key: value[0]
                    if isinstance(value, list) and len(value) == 1
                    else value
                    for key, value in args.items()
                }
                method = urlsplit(self.path).path.removeprefix("/api/")
                body = json.dumps(fake._answer(method, args)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        return Handler


_tsCounter = count()


def _newTs() -> str:
    # Slack message timestamps: unique and increasing.
    return f"{int(time.time())}.{next(_tsCounter):06d}"


@pytest.fixture(scope="session")
def slack():
    from app.slack.services import slackClient

    fake = FakeSlack()
    original = slackClient.base_url
    slackClient.base_url = fake.url

    yield fake

    slackClient.base_url = original
    fake.close()


@pytest.fixture(scope="session")
def worker(services):
    """A Celery worker in this process, on a queue only this run publishes to."""
    import redis
    from celery.contrib.testing.worker import start_worker

    from app.celery import celeryApp
    from app.config.env import env

    celeryApp.conf.task_default_queue = QUEUE

    with start_worker(
        celeryApp,
        pool="solo",
        loglevel="INFO",
        perform_ping_check=False,
        shutdown_timeout=60,
    ):
        yield

    redis.Redis.from_url(env.redis.url).delete(QUEUE, f"_kombu.binding.{QUEUE}")


@dataclass
class PipelineRun:
    history: list = field(default_factory=list)
    result: object = None
    error: BaseException | None = None


@dataclass
class Exchange:
    """What one mention led to, as Slack and the pipeline saw it."""

    question: str
    # Text of every chat.postMessage in the thread.
    replies: list[str]
    # Every assistant.threads.setStatus status in the thread, in order.
    statuses: list[str]
    # Celery tasks published for the mention (one per accepted delivery).
    published: int
    # Thread history the pipeline was given, and its AnswerResult.
    history: list
    result: object

    @property
    def reply(self) -> str:
        return self.replies[0] if self.replies else ""


class SlackBot:
    def __init__(self, client, slack: FakeSlack, runs: dict, published: list):
        from app.slack.services import signatureVerifier

        self._client = client
        self._slack = slack
        self._runs = runs
        self._published = published
        self._verifier = signatureVerifier

    def mention(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
        redeliver: bool = False,
    ) -> Exchange:
        """Mention the bot and wait for its reply.

        history: earlier (speaker, text) messages of the thread, speaker
        "user" or "bot"; the mention then replies in that thread.
        redeliver: send the event a second time, as Slack does when it
        retries a delivery it considers unacknowledged.
        """
        threadTs = _newTs()
        event = {"type": "app_mention", "channel": CHANNEL, "user": HUMAN_USER}

        if history:
            self._slack.threads[threadTs] = [
                {
                    "type": "message",
                    "ts": threadTs if i == 0 else _newTs(),
                    "text": text,
                }
                | ({"user": HUMAN_USER} if speaker == "user" else {"bot_id": "B0E2E"})
                for i, (speaker, text) in enumerate(history)
            ]
            event |= {"thread_ts": threadTs, "ts": _newTs()}
        else:
            event |= {"ts": threadTs}

        event["text"] = f"<@{BOT_USER}> {question}"
        payload = {
            "type": "event_callback",
            "event_id": f"Ev{RUN_ID}{event['ts'].replace('.', '')}",
            "event": event,
        }

        self._post(payload)

        if redeliver:
            self._post(payload, retry=1)

        # The worker clears the status last, after its reply or error message.
        self._waitFor(
            lambda: (
                ""
                in [
                    args.get("status")
                    for args in self._slack.callsTo(
                        "assistant.threads.setStatus", threadTs
                    )
                ]
            ),
            threadTs,
        )

        run = self._runs.get(event["text"], PipelineRun())

        if run.error is not None:
            raise AssertionError(f"The pipeline raised {run.error!r}") from run.error

        return Exchange(
            question=question,
            replies=[
                args.get("text", "")
                for args in self._slack.callsTo("chat.postMessage", threadTs)
            ],
            statuses=[
                args.get("status")
                for args in self._slack.callsTo("assistant.threads.setStatus", threadTs)
            ],
            published=self._published.count(event["ts"]),
            history=run.history,
            result=run.result,
        )

    def _post(self, payload: dict, retry: int | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        timestamp = str(int(time.time()))
        headers = {
            "Content-Type": "application/json",
            "X-Slack-Request-Timestamp": timestamp,
            "X-Slack-Signature": self._verifier.generate_signature(
                timestamp=timestamp, body=body
            ),
        }

        if retry:
            headers |= {
                "X-Slack-Retry-Num": str(retry),
                "X-Slack-Retry-Reason": "http_timeout",
            }

        response = self._client.post("/slack/events", content=body, headers=headers)
        assert response.status_code == 200, response.text

    def _waitFor(self, condition, threadTs: str) -> None:
        deadline = time.monotonic() + REPLY_TIMEOUT

        while time.monotonic() < deadline:
            if condition():
                return

            time.sleep(0.5)

        pytest.fail(
            f"No reply within {REPLY_TIMEOUT:.0f}s (E2E_REPLY_TIMEOUT). Slack calls "
            f"in the thread: {[c for c in self._slack.calls if threadTs in str(c)]}"
        )


@pytest.fixture(scope="session")
def bot(corpus, slack, worker):
    """Mentions the bot through the Slack events endpoint; see SlackBot.mention."""
    from celery.signals import after_task_publish
    from fastapi.testclient import TestClient

    from app.celery import tasks
    from app.main import app

    runs: dict[str, PipelineRun] = {}
    published: list[str] = []
    answerQuestion = tasks.answerQuestion

    async def recordingAnswer(question, history=None):
        run = runs[question] = PipelineRun(history=list(history or []))

        try:
            run.result = await answerQuestion(question, history)
        except BaseException as exc:
            run.error = exc
            raise

        return run.result

    def recordPublish(body=None, **_):
        # Protocol 2 body: (args, kwargs, embed); args end with the message ts.
        published.append(body[0][-1])

    after_task_publish.connect(recordPublish, weak=False)

    with (
        pytest.MonkeyPatch.context() as patch,
        TestClient(app) as client,
    ):
        patch.setattr(tasks, "answerQuestion", recordingAnswer)

        yield SlackBot(client, slack, runs, published)

    after_task_publish.disconnect(recordPublish)
