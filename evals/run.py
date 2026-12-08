"""Run the answer pipeline over the evaluation set and score its JSON responses.

    python -m evals.run                                  # full set
    python -m evals.run --sample 200                     # stratified sample
    python -m evals.run --sample 200 --baseline evals/baseline.json
    python -m evals.run --update-baseline                # record a new baseline

Writes evals/results/<run>/responses.jsonl (item, pipeline JSON, score) and
report.json (metrics overall, by question type and by document). With
--baseline, exits with status 1 if a gated metric regressed beyond its
tolerance (see evals.scoring.REGRESSION_GATES).
"""

import argparse
import asyncio
import hashlib
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from evals.schema import EvalItem, loadDataset
from evals.scoring import (
    REGRESSION_GATES,
    ItemScore,
    aggregate,
    breakdown,
    compareToBaseline,
    scoreItem,
    stratifiedSample,
)

logger = logging.getLogger("evals.run")

SHOWN_METRICS = [
    "overall",
    "answer_accuracy",
    "compound_resolution_rate",
    "partial_handling_rate",
    "key_fact_recall",
    "unanswerable_accuracy",
    "hallucination_rate",
    "false_refusal_rate",
    "rejection_rate",
    "error_rate",
    "retrieval_recall",
    "evidence_complete_rate",
    "citation_hit_rate",
    "citation_error_rate",
    "latency_mean",
    "latency_p50",
    "latency_p95",
    "llm_calls_mean",
    "search_calls_mean",
]


def gitCommit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"


async def evaluateItem(item: EvalItem, useJudge: bool) -> tuple[dict, ItemScore]:
    from app.agent.graph import answerQuestion
    from evals.judge import judgeAnswer

    started = time.perf_counter()

    try:
        result = (await answerQuestion(item.question)).model_dump()
    except Exception as error:
        logger.exception("Pipeline failed for %s", item.id)
        result = {
            "status": "error",
            "answer": "",
            "error": f"{type(error).__name__}: {error}",
            "timings": {"total": round(time.perf_counter() - started, 3)},
        }

    verdict, reason = None, ""

    if useJudge and item.answerable and result.get("status") == "answered":
        try:
            verdict, reason = await judgeAnswer(
                item.question, item.answer or "", result.get("answer", "")
            )
        except Exception:
            logger.warning("Judge failed for %s", item.id, exc_info=True)

    return result, scoreItem(item, result, verdict, reason)


async def evaluate(items: list[EvalItem], concurrency: int, useJudge: bool, out: Path):
    semaphore = asyncio.Semaphore(concurrency)
    scores: list[ItemScore] = []
    done = 0

    async def worker(item: EvalItem):
        nonlocal done

        async with semaphore:
            result, score = await evaluateItem(item, useJudge)

        done += 1

        if done % 10 == 0 or done == len(items):
            logger.info("%d/%d evaluated", done, len(items))

        return item, result, score

    with out.open("w", encoding="utf-8") as file:
        for task in asyncio.as_completed([worker(item) for item in items]):
            item, result, score = await task
            scores.append(score)
            file.write(
                json.dumps(
                    {
                        "item": item.model_dump(),
                        "response": result,
                        "score": score.model_dump(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return sorted(scores, key=lambda score: score.id)


def printReport(metrics: dict, baseline: dict | None) -> None:
    print(f"\n{'metric':<24}{'value':>10}{'baseline':>12}")

    for name in SHOWN_METRICS:
        value = metrics.get(name)
        before = (baseline or {}).get(name)
        shown = "-" if value is None else f"{value:.4f}"
        shownBefore = "" if before is None else f"{before:.4f}"
        print(f"{name:<24}{shown:>10}{shownBefore:>12}")

    print(
        f"\nitems={metrics['items']} answerable={metrics['answerable_items']} "
        f"unanswerable={metrics['unanswerable_items']} unjudged={metrics['unjudged']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the answer pipeline.")
    parser.add_argument("--dataset", type=Path, default=Path("evals/data/qa.jsonl"))
    parser.add_argument("--sample", type=int, help="Stratified sample size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("evals/results"))
    parser.add_argument("--baseline", type=Path, help="Fail if metrics regress")
    parser.add_argument(
        "--update-baseline",
        nargs="?",
        const=Path("evals/baseline.json"),
        type=Path,
        help="Write this run's metrics as the baseline",
    )
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM grading")
    parser.add_argument("--reviewed-only", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    items = loadDataset(args.dataset)

    if args.reviewed_only:
        items = [item for item in items if item.reviewed]

    if args.sample:
        items = stratifiedSample(items, args.sample, args.seed)

    if not items:
        print("No evaluation items.")
        return 1

    runId = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{gitCommit()}"
    runDir = args.out / runId
    runDir.mkdir(parents=True, exist_ok=True)

    scores = asyncio.run(
        evaluate(items, args.concurrency, not args.no_judge, runDir / "responses.jsonl")
    )

    from app.config.env import env

    metrics = aggregate(scores)
    report = {
        "run": runId,
        "commit": gitCommit(),
        "dataset": str(args.dataset),
        "dataset_sha1": hashlib.sha1(args.dataset.read_bytes()).hexdigest(),
        "sample": args.sample,
        "seed": args.seed,
        "judge": not args.no_judge,
        "settings": {
            "model": env.vllm.MODEL,
            "embedding_model": env.qdrant.MODEL,
            **env.rag.model_dump(),
        },
        "metrics": metrics,
        "by_type": breakdown(scores, "type"),
        "by_source": breakdown(scores, "source"),
        "gates": {name: list(gate) for name, gate in REGRESSION_GATES.items()},
    }
    (runDir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    baseline = None

    if args.baseline and args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    printReport(metrics, (baseline or {}).get("metrics"))
    print(f"\nReport: {runDir / 'report.json'}")

    if args.update_baseline:
        args.update_baseline.write_text(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "run",
                        "commit",
                        "dataset_sha1",
                        "sample",
                        "seed",
                        "metrics",
                    )
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Baseline written: {args.update_baseline}")

    if args.baseline:
        if baseline is None:
            print(f"Baseline {args.baseline} not found; nothing to compare.")
            return 0

        if (
            baseline.get("dataset_sha1") != report["dataset_sha1"]
            or baseline.get("sample") != args.sample
        ):
            print("Warning: baseline used a different dataset or sample size.")

        failures = compareToBaseline(metrics, baseline["metrics"])

        if failures:
            print("\nREGRESSION:")

            for failure in failures:
                print(f"  {failure}")

            return 1

        print("\nNo regression against baseline.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
