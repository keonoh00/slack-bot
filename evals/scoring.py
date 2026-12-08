"""Scoring of pipeline JSON responses against the evaluation set.

Pure functions only (no model calls) so they can be unit tested.
"""

import math
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import BaseModel

from app.rag.sparse import plainText
from evals.schema import COMPOUND_TYPES, EvalItem, GoldEvidence

REFUSAL_STATUSES = {"unanswerable", "rejected", "error", "chat"}
VERDICT_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

# metric: (direction, allowed change before it counts as a regression)
REGRESSION_GATES: dict[str, tuple[Literal["higher", "lower"], float]] = {
    "overall": ("higher", 0.02),
    "answer_accuracy": ("higher", 0.02),
    "unanswerable_accuracy": ("higher", 0.03),
    "retrieval_recall": ("higher", 0.02),
    "citation_hit_rate": ("higher", 0.03),
    "hallucination_rate": ("lower", 0.03),
    "rejection_rate": ("lower", 0.02),
    "error_rate": ("lower", 0.01),
}

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# Whitespace and punctuation, except "." and "%" which change numbers.
_NON_WORD = re.compile(r"[^\w.%]+|_+")


def normalize(text: str) -> str:
    # Table chunks are HTML; compare their text, not their markup.
    text = unicodedata.normalize("NFKC", plainText(text)).lower()
    return _THOUSANDS.sub("", text)


def compact(text: str) -> str:
    """Normalized text without whitespace and punctuation, for containment checks."""
    return _NON_WORD.sub("", normalize(text))


def containsText(haystack: str, needle: str) -> bool:
    needle = compact(needle)
    return bool(needle) and needle in compact(haystack)


def keyFactRecall(answer: str, facts: Sequence[str]) -> float | None:
    if not facts:
        return None

    return sum(containsText(answer, fact) for fact in facts) / len(facts)


def evidenceMatches(source: str, text: str, gold: GoldEvidence) -> bool:
    return source == gold.source and containsText(text, gold.quote)


def goldRecall(retrieved: Iterable[dict], gold: Sequence[GoldEvidence]) -> float | None:
    """Fraction of gold evidence quotes found in the retrieved chunks."""
    if not gold:
        return None

    retrieved = list(retrieved)
    found = sum(
        any(evidenceMatches(r["source"], r.get("text", ""), g) for r in retrieved)
        for g in gold
    )

    return found / len(gold)


class ItemScore(BaseModel):
    id: str
    type: str
    source: str | None
    answerable: bool
    status: str
    refused: bool
    # Judge score for answerable items: 1 correct, 0.5 partial, 0 incorrect.
    correct: float | None = None
    verdict: str | None = None
    judge_reason: str = ""
    key_fact_recall: float | None = None
    retrieval_recall: float | None = None
    # Every gold passage was among the retrieved evidence.
    evidence_complete: bool | None = None
    citation_hit: bool | None = None
    # An answer was drafted, and a draft cited a label that was not a
    # retrieved passage (or cited nothing) and had to be regenerated or
    # withheld.
    drafted: bool = False
    citation_error: bool = False
    latency: float = 0.0
    # Model and search tool calls the pipeline made (None if not reported).
    llm_calls: int | None = None
    search_calls: int | None = None


def scoreItem(
    item: EvalItem,
    result: dict,
    verdict: str | None = None,
    judgeReason: str = "",
) -> ItemScore:
    """Score one pipeline response (AnswerResult as a dict)."""
    status = result.get("status", "error")
    refused = status in REFUSAL_STATUSES
    evidence = result.get("evidence", [])
    usage = result.get("usage") or {}
    verification = result.get("verification") or {}
    drafted = int(verification.get("attempts") or 0) > 0
    score = ItemScore(
        id=item.id,
        type=item.type,
        source=item.source,
        answerable=item.answerable,
        status=status,
        refused=refused,
        drafted=drafted,
        citation_error=drafted
        and (status == "rejected" or int(verification.get("attempts") or 0) > 1),
        latency=float(result.get("timings", {}).get("total", 0.0)),
        llm_calls=usage.get("llm_calls"),
        search_calls=usage.get("search_calls"),
    )

    if not item.answerable:
        return score

    answer = "" if refused else result.get("answer", "")

    if refused:
        score.correct = 0.0
        score.verdict = "refused"
    elif verdict is not None:
        score.correct = VERDICT_SCORES.get(verdict, 0.0)
        score.verdict = verdict
        score.judge_reason = judgeReason

    recall = keyFactRecall(answer, item.key_facts)
    score.key_fact_recall = recall
    score.retrieval_recall = goldRecall(evidence, item.evidence)

    if score.retrieval_recall is not None:
        score.evidence_complete = score.retrieval_recall == 1.0

    if not refused and item.evidence:
        citedLabels = {citation["label"] for citation in result.get("citations", [])}
        cited = [ref for ref in evidence if ref.get("label") in citedLabels]
        score.citation_hit = any(
            evidenceMatches(ref["source"], ref.get("text", ""), gold)
            for ref in cited
            for gold in item.evidence
        )

    return score


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), 4) if present else None


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None

    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))

    return round(ordered[index], 3)


def aggregate(scores: Sequence[ItemScore]) -> dict:
    answerable = [s for s in scores if s.answerable]
    unanswerable = [s for s in scores if not s.answerable]
    answered = [s for s in answerable if not s.refused]

    answerAccuracy = _mean(s.correct for s in answerable)
    unanswerableAccuracy = _mean(1.0 if s.refused else 0.0 for s in unanswerable)

    overall = None

    judged = [s for s in answerable if s.correct is not None]

    if judged or unanswerable:
        total = sum(s.correct or 0.0 for s in judged) + sum(
            1.0 for s in unanswerable if s.refused
        )
        overall = round(total / (len(judged) + len(unanswerable)), 4)

    latencies = [s.latency for s in scores if s.latency]
    compound = [s for s in answerable if s.type in COMPOUND_TYPES]
    partial = [s for s in answerable if s.type == "partial"]
    citationHit = _mean(
        None if s.citation_hit is None else float(s.citation_hit) for s in answered
    )

    return {
        "items": len(scores),
        "answerable_items": len(answerable),
        "unanswerable_items": len(unanswerable),
        "overall": overall,
        "answer_accuracy": answerAccuracy,
        # Answered items without a judge verdict (judge failed or disabled);
        # they are left out of answer_accuracy and overall.
        "unjudged": sum(1 for s in answerable if s.correct is None),
        "key_fact_recall": _mean(s.key_fact_recall for s in answerable),
        "unanswerable_accuracy": unanswerableAccuracy,
        "hallucination_rate": (
            round(1 - unanswerableAccuracy, 4)
            if unanswerableAccuracy is not None
            else None
        ),
        "false_refusal_rate": _mean(1.0 if s.refused else 0.0 for s in answerable),
        "rejection_rate": _mean(1.0 if s.status == "rejected" else 0.0 for s in scores),
        "error_rate": _mean(1.0 if s.status == "error" else 0.0 for s in scores),
        "retrieval_recall": _mean(s.retrieval_recall for s in answerable),
        # Answerable items whose retrieved evidence held every gold passage.
        "evidence_complete_rate": _mean(
            None if s.evidence_complete is None else float(s.evidence_complete)
            for s in answerable
        ),
        "citation_hit_rate": citationHit,
        # Answered items whose citations include no gold passage.
        "citation_miss_rate": None
        if citationHit is None
        else round(1 - citationHit, 4),
        # Drafted answers that cited a passage that was not retrieved (or
        # none) and had to be regenerated or withheld.
        "citation_error_rate": _mean(
            float(s.citation_error) for s in scores if s.drafted
        ),
        # Multi-requirement questions (multi_hop, compound) answered fully
        # correctly.
        "compound_resolution_rate": _mean(
            1.0 if s.verdict == "correct" else 0.0
            for s in compound
            if s.correct is not None
        ),
        # Partly answerable questions handled correctly: the supported part
        # answered, the rest reported as not found.
        "partial_handling_rate": _mean(
            1.0 if s.verdict == "correct" else 0.0
            for s in partial
            if s.correct is not None
        ),
        "latency_mean": _mean(latencies),
        "latency_p50": _percentile(latencies, 0.5),
        "latency_p95": _percentile(latencies, 0.95),
        "llm_calls_mean": _mean(s.llm_calls for s in scores),
        "search_calls_mean": _mean(s.search_calls for s in scores),
        "llm_calls_max": max(
            (s.llm_calls for s in scores if s.llm_calls is not None), default=None
        ),
        "search_calls_max": max(
            (s.search_calls for s in scores if s.search_calls is not None),
            default=None,
        ),
    }


def breakdown(scores: Sequence[ItemScore], key: str) -> dict[str, dict]:
    groups: dict[str, list[ItemScore]] = defaultdict(list)

    for score in scores:
        groups[str(getattr(score, key))].append(score)

    return {name: aggregate(group) for name, group in sorted(groups.items())}


def compareToBaseline(
    current: dict,
    baseline: dict,
    gates: dict[str, tuple[str, float]] = REGRESSION_GATES,
) -> list[str]:
    """Return a message for every gated metric that regressed."""
    failures = []

    for metric, (direction, tolerance) in gates.items():
        now = current.get(metric)
        before = baseline.get(metric)

        if now is None or before is None:
            continue

        change = now - before

        if direction == "higher" and change < -tolerance:
            failures.append(
                f"{metric}: {before:.4f} -> {now:.4f} (allowed drop {tolerance})"
            )
        elif direction == "lower" and change > tolerance:
            failures.append(
                f"{metric}: {before:.4f} -> {now:.4f} (allowed rise {tolerance})"
            )

    return failures


def stratifiedSample(
    items: Sequence[EvalItem], size: int, seed: int = 0
) -> list[EvalItem]:
    """Deterministic sample keeping the (source, type) mix of the dataset."""
    if size >= len(items):
        return list(items)

    groups: dict[tuple, list[EvalItem]] = defaultdict(list)

    for item in items:
        groups[(item.source or "", item.type)].append(item)

    rng = random.Random(seed)
    quotas = {key: size * len(group) / len(items) for key, group in groups.items()}
    counts = {key: int(quota) for key, quota in quotas.items()}
    remainder = size - sum(counts.values())

    for key in sorted(quotas, key=lambda k: (quotas[k] - counts[k], k), reverse=True)[
        :remainder
    ]:
        counts[key] += 1

    sample: list[EvalItem] = []

    for key in sorted(groups):
        group = sorted(groups[key], key=lambda item: item.id)
        sample += rng.sample(group, counts[key])

    return sorted(sample, key=lambda item: item.id)
