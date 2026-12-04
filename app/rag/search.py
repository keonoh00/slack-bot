"""Hybrid search with cross-encoder reranking.

1. Dense (embedding) and sparse (BM25 keyword) candidates from Qdrant,
   fused with reciprocal rank fusion.
2. Optionally the neighboring chunks of each candidate.
3. Every candidate is rescored by the cross-encoder; the best top_k are kept.

Run directly to try a query:
    python -m app.rag.search "질문" --top-k 5
"""

import argparse
import asyncio

from app.rag import sparse
from app.rag.encoders import embedQuery, rerank
from app.rag.store import fetchNeighbors, hybridQuery, qdrantClient
from app.rag.types import Hit, SearchOptions, formatLocation


def rerankText(hit: Hit) -> str:
    return f"{hit.section}\n{hit.text}" if hit.section else hit.text


async def searchChunks(query: str, options: SearchOptions | None = None) -> list[Hit]:
    options = options or SearchOptions()
    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    denseVector = await asyncio.to_thread(embedQuery, query)
    sparseVector = sparse.queryVector(query)

    async with qdrantClient() as client:
        candidates = await hybridQuery(
            client,
            denseVector,
            sparseVector,
            options.candidate_pool,
            options.sources,
        )

        if options.neighbors and candidates:
            seeds = candidates[: max(options.top_k * 2, 10)]
            candidates += await fetchNeighbors(client, seeds, options.neighbors)

    if not candidates:
        return []

    scores = await asyncio.to_thread(
        rerank, query, [rerankText(hit) for hit in candidates]
    )

    ranked = sorted(
        (
            hit.model_copy(update={"score": score})
            for hit, score in zip(candidates, scores, strict=True)
        ),
        key=lambda hit: hit.score,
        reverse=True,
    )

    return ranked[: options.top_k]


async def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed documents.")
    parser.add_argument("query", help="Natural language search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--pool", type=int, default=40)
    parser.add_argument("--neighbors", type=int, default=0)
    parser.add_argument("--source", action="append", dest="sources")
    args = parser.parse_args()

    hits = await searchChunks(
        args.query,
        SearchOptions(
            top_k=args.top_k,
            candidate_pool=args.pool,
            neighbors=args.neighbors,
            sources=args.sources,
        ),
    )

    if not hits:
        print("No results found.")
        return

    for i, hit in enumerate(hits, start=1):
        print(f"\n{'=' * 20} Result {i} {'=' * 20}")
        print(f"Rerank score: {hit.score:.4f}  Fusion rank: {hit.fusion_rank}")
        print(f"Chunk: {hit.chunk_id}")
        print(f"Source: {hit.source} ({formatLocation(hit)})")
        print(f"Section: {hit.section}")
        print(f"\n{hit.text}")


if __name__ == "__main__":
    asyncio.run(main())
