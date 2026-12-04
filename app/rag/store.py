"""Qdrant collection layout and queries.

Each point holds one chunk with two vectors:
- "dense": sentence embedding (cosine)
- "sparse": BM25 term weights; Qdrant applies IDF (Modifier.IDF)
"""

import time
import uuid
from contextlib import asynccontextmanager

from qdrant_client import AsyncQdrantClient, models

from app.config.env import env
from app.rag.types import DocumentInfo, Hit

DENSE = "dense"
SPARSE = "sparse"
POINT_NAMESPACE = uuid.UUID("6f1c1c2e-3c55-4b3e-9a8e-4d0f6f0b7a11")
DOCUMENTS_TTL = 300.0

_documentsCache: tuple[float, list[DocumentInfo]] | None = None


def pointId(chunkId: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, chunkId))


@asynccontextmanager
async def qdrantClient():
    client = AsyncQdrantClient(url=env.qdrant.URL)

    try:
        yield client
    finally:
        await client.close()


def toHit(payload: dict | None, score: float = 0.0, fusionRank: int | None = None):
    payload = payload or {}

    return Hit(
        chunk_id=payload["chunk_id"],
        doc_id=payload["doc_id"],
        source=payload["source"],
        ordinal=payload["ordinal"],
        kind=payload.get("kind", "pdf"),
        section=payload.get("section") or "",
        page_start=payload.get("page_start"),
        page_end=payload.get("page_end"),
        time_start=payload.get("time_start"),
        time_end=payload.get("time_end"),
        text=payload.get("text", ""),
        score=score,
        fusion_rank=fusionRank,
    )


def sourceFilter(sources: list[str] | None) -> models.Filter | None:
    if not sources:
        return None

    return models.Filter(
        must=[models.FieldCondition(key="source", match=models.MatchAny(any=sources))]
    )


async def hybridQuery(
    client: AsyncQdrantClient,
    denseVector: list[float],
    sparseVector: tuple[list[int], list[float]],
    pool: int,
    sources: list[str] | None,
) -> list[Hit]:
    """Dense + sparse retrieval fused with reciprocal rank fusion."""
    queryFilter = sourceFilter(sources)
    indices, values = sparseVector

    prefetch = [
        models.Prefetch(
            query=denseVector,
            using=DENSE,
            limit=pool,
            filter=queryFilter,
        )
    ]

    if indices:
        prefetch.append(
            models.Prefetch(
                query=models.SparseVector(indices=indices, values=values),
                using=SPARSE,
                limit=pool,
                filter=queryFilter,
            )
        )

    response = await client.query_points(
        collection_name=env.qdrant.COLLECTION,
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=pool,
        with_payload=True,
    )

    return [
        toHit(point.payload, fusionRank=rank)
        for rank, point in enumerate(response.points, start=1)
    ]


async def fetchNeighbors(
    client: AsyncQdrantClient,
    hits: list[Hit],
    radius: int,
) -> list[Hit]:
    """Chunks within `radius` positions of each hit in the same document."""
    if radius <= 0 or not hits:
        return []

    conditions = [
        models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id", match=models.MatchValue(value=hit.doc_id)
                ),
                models.FieldCondition(
                    key="ordinal",
                    range=models.Range(
                        gte=hit.ordinal - radius,
                        lte=hit.ordinal + radius,
                    ),
                ),
            ]
        )
        for hit in hits
    ]

    records, _ = await client.scroll(
        collection_name=env.qdrant.COLLECTION,
        scroll_filter=models.Filter(should=conditions),
        limit=len(hits) * (2 * radius + 1),
        with_payload=True,
    )

    known = {hit.chunk_id for hit in hits}

    return [
        hit
        for hit in (toHit(record.payload) for record in records)
        if hit.chunk_id not in known
    ]


async def getChunks(client: AsyncQdrantClient, chunkIds: list[str]) -> list[Hit]:
    if not chunkIds:
        return []

    records = await client.retrieve(
        collection_name=env.qdrant.COLLECTION,
        ids=[pointId(chunkId) for chunkId in chunkIds],
        with_payload=True,
    )

    return [toHit(record.payload) for record in records]


async def listDocuments(client: AsyncQdrantClient) -> list[DocumentInfo]:
    global _documentsCache

    now = time.monotonic()

    if _documentsCache and now - _documentsCache[0] < DOCUMENTS_TTL:
        return _documentsCache[1]

    response = await client.facet(
        collection_name=env.qdrant.COLLECTION,
        key="source",
        limit=1000,
        exact=True,
    )

    documents = sorted(
        (
            DocumentInfo(source=str(hit.value), chunks=hit.count)
            for hit in response.hits
        ),
        key=lambda document: document.source,
    )
    _documentsCache = (now, documents)

    return documents
