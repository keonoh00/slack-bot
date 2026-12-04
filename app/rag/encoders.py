"""Dense embedding and cross-encoder reranking models.

Models load lazily on first use. Calls are serialized per model because the
pipeline runs several sub-queries concurrently from worker threads.
"""

import threading
from functools import lru_cache

from app.config.env import env

_encoderLock = threading.Lock()
_rerankerLock = threading.Lock()


@lru_cache(maxsize=1)
def getEncoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        env.qdrant.MODEL,
        local_files_only=env.rag.LOCAL_FILES_ONLY,
    )


@lru_cache(maxsize=1)
def getReranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        env.rag.RERANKER_MODEL,
        local_files_only=env.rag.LOCAL_FILES_ONLY,
        max_length=1024,
    )


def embedQuery(query: str) -> list[float]:
    with _encoderLock:
        return (
            getEncoder()
            .encode_query(
                query,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            .tolist()
        )


def rerank(query: str, passages: list[str]) -> list[float]:
    """Return a relevance probability (0..1) for each passage."""
    if not passages:
        return []

    import torch

    with _rerankerLock:
        scores = getReranker().predict(
            [(query, passage) for passage in passages],
            batch_size=16,
            show_progress_bar=False,
            activation_fn=torch.nn.Sigmoid(),
            convert_to_numpy=True,
        )

    return [float(score) for score in scores]
