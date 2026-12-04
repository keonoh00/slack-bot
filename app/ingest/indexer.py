"""Write chunks to Qdrant with dense and sparse vectors."""

import hashlib
import logging

from qdrant_client import QdrantClient, models

from app.config.env import env
from app.ingest.chunking import DocChunk
from app.rag import sparse
from app.rag.store import DENSE, SPARSE, pointId

logger = logging.getLogger(__name__)

BATCH_SIZE = 32


class SchemaMismatch(RuntimeError):
    pass


def documentId(source: str) -> str:
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]


def chunkId(docId: str, ordinal: int) -> str:
    return f"{docId}-{ordinal:04d}"


def embeddingText(chunk: DocChunk) -> str:
    return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text


class Indexer:
    def __init__(self, recreate: bool = False):
        from sentence_transformers import SentenceTransformer

        self.client = QdrantClient(url=env.qdrant.URL)
        self.collection = env.qdrant.COLLECTION
        self.encoder = SentenceTransformer(env.qdrant.MODEL)

        dimension = self.encoder.get_embedding_dimension()

        if dimension is None:
            raise ValueError("Embedding dimension cannot be verified")

        self.ensureCollection(dimension, recreate)

    def ensureCollection(self, dimension: int, recreate: bool) -> None:
        exists = self.client.collection_exists(self.collection)

        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False

        if exists:
            params = self.client.get_collection(self.collection).config.params
            vectors = params.vectors
            sparseVectors = params.sparse_vectors or {}

            if (
                not isinstance(vectors, dict)
                or DENSE not in vectors
                or SPARSE not in sparseVectors
            ):
                raise SchemaMismatch(
                    f"Collection '{self.collection}' uses the old dense-only layout. "
                    "Re-run with --recreate to rebuild it for hybrid search."
                )

            if vectors[DENSE].size != dimension:
                raise SchemaMismatch(
                    f"Collection '{self.collection}' has dimension "
                    f"{vectors[DENSE].size}, the encoder produces {dimension}. "
                    "Re-run with --recreate."
                )

            return

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

        for field, schema in (
            ("source", models.PayloadSchemaType.KEYWORD),
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("ordinal", models.PayloadSchemaType.INTEGER),
        ):
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=schema,
                wait=True,
            )

        logger.info("Created collection %s", self.collection)

    def deleteSource(self, source: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source", match=models.MatchValue(value=source)
                        )
                    ]
                )
            ),
            wait=True,
        )

    def index(self, source: str, kind: str, method: str, chunks: list[DocChunk]) -> int:
        """Replace all chunks of `source` with `chunks`. Returns the count."""
        docId = documentId(source)
        self.deleteSource(source)

        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [embeddingText(chunk) for chunk in batch]

            vectors = self.encoder.encode_document(
                texts,
                batch_size=8,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            points = []

            for offset, (chunk, text, vector) in enumerate(
                zip(batch, texts, vectors, strict=True)
            ):
                ordinal = start + offset
                identifier = chunkId(docId, ordinal)
                indices, values = sparse.documentVector(text)
                pointVectors: dict = {DENSE: vector.tolist()}

                if indices:
                    pointVectors[SPARSE] = models.SparseVector(
                        indices=indices, values=values
                    )

                points.append(
                    models.PointStruct(
                        id=pointId(identifier),
                        vector=pointVectors,
                        payload={
                            "chunk_id": identifier,
                            "doc_id": docId,
                            "source": source,
                            "ordinal": ordinal,
                            "kind": kind,
                            "method": method,
                            "section": chunk.section,
                            "page_start": chunk.page_start,
                            "page_end": chunk.page_end,
                            "time_start": chunk.time_start,
                            "time_end": chunk.time_end,
                            "types": chunk.types,
                            "text": chunk.text,
                        },
                    )
                )

            self.client.upsert(
                collection_name=self.collection,
                points=points,
                wait=True,
            )

            logger.info(
                "%s: indexed %d/%d",
                source,
                min(start + BATCH_SIZE, len(chunks)),
                len(chunks),
            )

        return len(chunks)
