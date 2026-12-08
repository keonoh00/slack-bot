"""Generate an evaluation set from the indexed documents.

    python -m evals.generate --per-doc 100
    python -m evals.generate --per-doc 100 --sources 계획서.hwp 보고서.pdf
    python -m evals.generate --compose compound=100,partial=50

For every document, questions are written by the LLM from sampled chunks:
- single        one fact from one passage
- numeric       a number, date, ratio or amount from one passage
- multi_hop     needs two passages of the same document
- unanswerable  on the document's topic but not answered anywhere; kept only
                if a hybrid search of the whole collection finds no passage
                that answers it

With --compose, items are also built from the existing ones, without the
model:
- compound      two answerable questions (from different documents where
                possible) asked together; both answers are required
- partial       an answerable and an unanswerable question asked together;
                the answer must give the first and say the second is not in
                the documents

Each answerable item keeps a verbatim quote of its supporting passage, and is
dropped if the quote or its key facts cannot be found in that passage.
Items are appended as they are made, so an interrupted run can be resumed.
Generated items are marked reviewed=false; check them before relying on them.
"""

import argparse
import asyncio
import logging
import random
import re
from collections import Counter
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from qdrant_client import models

from app.agent.llm import invokeJson
from app.ingest.indexer import documentId
from app.rag.search import searchChunks
from app.rag.store import qdrantClient, toHit
from app.rag.types import Hit, SearchOptions, formatLocation
from evals.schema import EvalItem, GoldEvidence, QuestionType, appendItems, loadDataset
from evals.scoring import compact, containsText

logger = logging.getLogger("evals.generate")

DEFAULT_MIX = {"single": 55, "numeric": 15, "multi_hop": 15, "unanswerable": 15}
# Short enough to keep a one-sentence contract clause.
MIN_CHUNK_CHARS = 40
ATTEMPTS_PER_ITEM = 3

COMMON_RULES = """
Write in Korean. The question must be self-contained: someone who has not
seen the passage, choosing among many documents, must know what it asks.
Name the subject (organization, plan, system, year) instead of saying "this
document" or "the passage". Ask about content, not about page numbers,
section numbers or document formatting. Set skip to true if the passage has
no substantive content to ask about (e.g. a table of contents or a cover).
"""

SINGLE_PROMPT = f"""
You write evaluation questions for a document question-answering system.
From the passage, write one question answered by a single fact in it.
{COMMON_RULES}
Return JSON:
- question
- answer: the correct answer, one or two sentences
- key_facts: 1-3 short strings copied exactly from the passage that a correct
  answer must contain (names, numbers, dates, terms)
- quote: a verbatim span of the passage (one sentence or table row) that
  contains the answer
- skip
"""

NUMERIC_PROMPT = f"""
You write evaluation questions for a document question-answering system.
From the passage, write one question whose answer is a specific number,
amount, percentage, date or count stated in it. Include every constraint
(year, unit, scope) needed to make the answer unique.
{COMMON_RULES}
Return JSON:
- question
- answer: the correct answer with its unit, one sentence
- key_facts: the number(s) exactly as written in the passage
- quote: a verbatim span of the passage (one sentence or table row) that
  contains the number
- skip
"""

MULTI_HOP_PROMPT = f"""
You write evaluation questions for a document question-answering system.
Write one question that can only be answered by combining information from
BOTH passages (A and B), for example comparing two figures, or linking a
goal in one passage to a measure in the other.
{COMMON_RULES}
Return JSON:
- question
- answer: the correct answer, one to three sentences
- key_facts: 2-4 short strings copied exactly from the passages
- quote_a: a verbatim span of passage A that the answer needs
- quote_b: a verbatim span of passage B that the answer needs
- skip (true if the passages cannot be meaningfully combined)
"""

UNANSWERABLE_PROMPT = f"""
You write evaluation questions for a document question-answering system.
Write one question on the same subject as the passage that the passage does
NOT answer, and that a reader could plausibly expect the documents to
answer. Good patterns: ask for a year, figure, target, owner or detail that
is not stated; ask about a closely related item that is not covered. Do not
ask about something absurd or obviously out of scope.
{COMMON_RULES}
Return JSON:
- question
- reason: why the passage does not answer it
- skip
"""

CHECK_PROMPT = """
Decide whether any of the passages answers the question, fully and
explicitly, with every constraint (year, scope, unit) matching. Related
information that does not answer the exact question does not count.
Return JSON: {"answerable": boolean, "labels": [labels of passages that answer it]}
"""


class GeneratedQA(BaseModel):
    question: str = ""
    answer: str = ""
    key_facts: list[str] = Field(default_factory=list)
    quote: str = ""
    skip: bool = False


class GeneratedMultiHop(BaseModel):
    question: str = ""
    answer: str = ""
    key_facts: list[str] = Field(default_factory=list)
    quote_a: str = ""
    quote_b: str = ""
    skip: bool = False


class GeneratedUnanswerable(BaseModel):
    question: str = ""
    reason: str = ""
    skip: bool = False


class AnswerabilityCheck(BaseModel):
    answerable: bool
    labels: list[str] = Field(default_factory=list)


def passage(hit: Hit, label: str = "") -> str:
    header = f"{label}문서: {hit.source} | 위치: {formatLocation(hit)}"

    if hit.section:
        header += f" | 섹션: {hit.section}"

    return f"{header}\n{hit.text}"


def gold(hit: Hit, quote: str) -> GoldEvidence:
    return GoldEvidence(
        source=hit.source,
        quote=quote.strip(),
        chunk_id=hit.chunk_id,
        page_start=hit.page_start,
        page_end=hit.page_end,
    )


def groundedFacts(facts: list[str], *texts: str) -> list[str]:
    return [fact for fact in facts if any(containsText(text, fact) for text in texts)]


async def loadChunks(source: str) -> list[Hit]:
    hits: list[Hit] = []
    offset = None

    async with qdrantClient() as client:
        from app.config.env import env

        while True:
            records, offset = await client.scroll(
                collection_name=env.qdrant.COLLECTION,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source", match=models.MatchValue(value=source)
                        )
                    ]
                ),
                limit=256,
                offset=offset,
                with_payload=True,
            )
            hits += [toHit(record.payload) for record in records]

            if offset is None:
                break

    return sorted(hits, key=lambda hit: hit.ordinal)


async def makeSingle(hit: Hit, numeric: bool) -> dict | None:
    prompt = NUMERIC_PROMPT if numeric else SINGLE_PROMPT
    result = await invokeJson(
        GeneratedQA,
        [SystemMessage(content=prompt), HumanMessage(content=passage(hit))],
        1024,
    )

    if result is None or result.skip or not result.question.strip():
        return None

    if not containsText(hit.text, result.quote):
        return None

    facts = groundedFacts(result.key_facts, hit.text)

    if numeric and not any(re.search(r"\d", fact) for fact in facts):
        return None

    return {
        "question": result.question.strip(),
        "answer": result.answer.strip(),
        "key_facts": facts,
        "evidence": [gold(hit, result.quote)],
    }


async def makeMultiHop(first: Hit, second: Hit) -> dict | None:
    result = await invokeJson(
        GeneratedMultiHop,
        [
            SystemMessage(content=MULTI_HOP_PROMPT),
            HumanMessage(
                content=f"{passage(first, '[A] ')}\n\n{passage(second, '[B] ')}"
            ),
        ],
        1024,
    )

    if result is None or result.skip or not result.question.strip():
        return None

    if not containsText(first.text, result.quote_a) or not containsText(
        second.text, result.quote_b
    ):
        return None

    return {
        "question": result.question.strip(),
        "answer": result.answer.strip(),
        "key_facts": groundedFacts(result.key_facts, first.text, second.text),
        "evidence": [gold(first, result.quote_a), gold(second, result.quote_b)],
    }


async def makeUnanswerable(hit: Hit) -> dict | None:
    result = await invokeJson(
        GeneratedUnanswerable,
        [
            SystemMessage(content=UNANSWERABLE_PROMPT),
            HumanMessage(content=passage(hit)),
        ],
        768,
    )

    if result is None or result.skip or not result.question.strip():
        return None

    question = result.question.strip()
    found = await searchChunks(question, SearchOptions(top_k=8, candidate_pool=60))
    labeled = "\n\n".join(passage(h, f"[P{i}] ") for i, h in enumerate(found, start=1))

    check = await invokeJson(
        AnswerabilityCheck,
        [
            SystemMessage(content=CHECK_PROMPT),
            HumanMessage(content=f"Question: {question}\n\nPassages:\n{labeled}"),
        ],
        512,
    )

    if check is None or check.answerable:
        return None

    return {
        "question": question,
        "answer": None,
        "key_facts": [],
        "evidence": [],
        "meta": {"reason": result.reason, "topic_chunk": hit.chunk_id},
    }


async def generateType(
    source: str,
    chunks: list[Hit],
    kind: QuestionType,
    needed: int,
    startIndex: int,
    seen: set[str],
    output: Path,
    rng: random.Random,
    concurrency: int,
) -> int:
    eligible = [hit for hit in chunks if len(hit.text) >= MIN_CHUNK_CHARS]

    if kind == "numeric":
        eligible = [hit for hit in eligible if len(re.findall(r"\d+", hit.text)) >= 3]

    if not eligible or (kind == "multi_hop" and len(eligible) < 3):
        logger.warning("%s: not enough chunks for %s questions", source, kind)
        return 0

    made = 0
    attempts = 0
    maxAttempts = needed * ATTEMPTS_PER_ITEM

    while made < needed and attempts < maxAttempts:
        batch = min(concurrency, maxAttempts - attempts)
        attempts += batch
        jobs = []

        for _ in range(batch):
            hit = rng.choice(eligible)

            if kind == "multi_hop":
                others = [h for h in eligible if abs(h.ordinal - hit.ordinal) >= 2]
                jobs.append(makeMultiHop(hit, rng.choice(others or eligible)))
            elif kind == "unanswerable":
                jobs.append(makeUnanswerable(hit))
            else:
                jobs.append(makeSingle(hit, numeric=kind == "numeric"))

        results = await asyncio.gather(*jobs, return_exceptions=True)
        items = []

        for result in results:
            if isinstance(result, BaseException):
                logger.warning("Generation failed: %s", result)
                continue

            if result is None or made + len(items) >= needed:
                continue

            key = compact(result["question"])

            if key in seen:
                continue

            seen.add(key)
            items.append(
                EvalItem(
                    id=f"{documentId(source)}-{kind}-{startIndex + made + len(items):03d}",
                    type=kind,
                    question=result["question"],
                    answerable=kind != "unanswerable",
                    answer=result["answer"],
                    key_facts=result["key_facts"],
                    evidence=result["evidence"],
                    source=source,
                    meta={"generated": True, **result.get("meta", {})},
                )
            )

        appendItems(output, items)
        made += len(items)
        logger.info("%s %s: %d/%d (attempts %d)", source, kind, made, needed, attempts)

    return made


def joinQuestions(first: str, second: str) -> str:
    first = first.strip()

    if not first.endswith(("?", "？", ".")):
        first += "?"

    return f"{first} 그리고 {second.strip()}"


def composeItems(
    existing: list[EvalItem], counts: dict[str, int], rng: random.Random
) -> list[EvalItem]:
    """Compound and partial items made from existing single/numeric items."""
    simple = sorted(
        (i for i in existing if i.type in ("single", "numeric")), key=lambda i: i.id
    )
    unanswerable = sorted(
        (i for i in existing if i.type == "unanswerable"), key=lambda i: i.id
    )
    used = {
        tuple(item.meta.get("composed_from", []))
        for item in existing
        if item.type in ("compound", "partial")
    }
    numbers = {
        kind: sum(1 for item in existing if item.type == kind)
        for kind in ("compound", "partial")
    }
    made: list[EvalItem] = []

    def pick(pool: list[EvalItem], exclude: EvalItem | None = None) -> EvalItem:
        others = [i for i in pool if exclude is None or i.source != exclude.source]
        candidates = [i for i in others or pool if i is not exclude]
        return rng.choice(candidates)

    for kind in ("compound", "partial"):
        needed = counts.get(kind, 0)
        attempts = 0

        if not simple or (kind == "partial" and not unanswerable):
            logger.warning("Not enough items to compose %s questions", kind)
            continue

        while needed > 0 and attempts < needed * 20:
            attempts += 1
            first = rng.choice(simple)
            second = (
                pick(simple, first) if kind == "compound" else rng.choice(unanswerable)
            )
            parts = [first, second]

            if kind == "partial" and rng.random() < 0.5:
                parts.reverse()

            key = tuple(item.id for item in parts)

            if first is second or key in used:
                continue

            used.add(key)
            needed -= 1

            if kind == "compound":
                answer = f"(1) {parts[0].answer} (2) {parts[1].answer}"
            else:
                answer = " ".join(
                    f"({n}) {item.answer}"
                    if item.answerable
                    else f"({n}) 문서에서 확인할 수 없다: {item.question}"
                    for n, item in enumerate(parts, start=1)
                )

            answerable = [item for item in parts if item.answerable]
            made.append(
                EvalItem(
                    id=f"composed-{kind}-{numbers[kind]:03d}",
                    type=kind,
                    question=joinQuestions(parts[0].question, parts[1].question),
                    answerable=True,
                    answer=answer,
                    key_facts=[fact for item in answerable for fact in item.key_facts],
                    evidence=[gold for item in answerable for gold in item.evidence],
                    source=answerable[0].source,
                    meta={"composed_from": list(key)},
                )
            )
            numbers[kind] += 1

    return made


def parseMix(text: str | None, perDoc: int) -> dict[QuestionType, int]:
    weights = dict(DEFAULT_MIX)

    if text:
        weights = {}

        for part in text.split(","):
            name, value = part.split("=")
            weights[name.strip()] = float(value)

    total = sum(weights.values())
    counts = {name: int(perDoc * weight / total) for name, weight in weights.items()}
    counts["single"] = counts.get("single", 0) + perDoc - sum(counts.values())

    return counts  # type: ignore[return-value]


def compose(args: argparse.Namespace) -> None:
    output: Path = args.out
    existing = loadDataset(output) if output.exists() else []
    counts = {
        name.strip(): int(value)
        for name, value in (part.split("=") for part in args.compose.split(","))
    }
    items = composeItems(existing, counts, random.Random(args.seed))
    appendItems(output, items)
    print(f"{output}: composed {dict(Counter(item.type for item in items))}")


async def run(args: argparse.Namespace) -> None:
    from app.rag.backend import LocalSearchBackend

    output: Path = args.out
    existing = loadDataset(output) if output.exists() else []
    seen = {compact(item.question) for item in existing}
    have = Counter((item.source, item.type) for item in existing)

    documents = [doc.source for doc in await LocalSearchBackend().documents()]
    sources = args.sources or documents
    missing = [source for source in sources if source not in documents]

    if missing:
        raise SystemExit(f"Not indexed: {', '.join(missing)}")

    mix = parseMix(args.mix, args.per_doc)
    rng = random.Random(args.seed)

    for source in sources:
        chunks = await loadChunks(source)
        logger.info("%s: %d chunks", source, len(chunks))

        for kind, quota in mix.items():
            needed = quota - have[(source, kind)]

            if needed <= 0:
                continue

            prefix = f"{documentId(source)}-{kind}-"
            used = [
                int(item.id.removeprefix(prefix))
                for item in existing
                if item.id.startswith(prefix) and item.id.removeprefix(prefix).isdigit()
            ]

            await generateType(
                source,
                chunks,
                kind,
                needed,
                max(used, default=-1) + 1,
                seen,
                output,
                rng,
                args.concurrency,
            )

    final = loadDataset(output)
    counts = Counter(item.type for item in final)
    print(f"{output}: {len(final)} items {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an evaluation set.")
    parser.add_argument("--out", type=Path, default=Path("evals/data/qa.jsonl"))
    parser.add_argument("--per-doc", type=int, default=100)
    parser.add_argument(
        "--mix",
        help="Type weights, e.g. single=55,numeric=15,multi_hop=15,unanswerable=15",
    )
    parser.add_argument("--sources", nargs="+", help="Documents to use (default: all)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--compose",
        help="Only build compound/partial items from existing ones, "
        "e.g. compound=100,partial=50",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    if args.compose:
        compose(args)
        return

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
