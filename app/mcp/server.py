"""MCP server exposing document search.

Tools:
- search_documents: hybrid (dense + keyword) search with cross-encoder rerank
- get_chunks: fetch chunks by chunk ID
- list_documents: indexed documents and their chunk counts

Run over Streamable HTTP (used by the Slack pipeline when RAG_MCP_URL is set):
    python -m app.mcp.server --port 8100
Or over stdio for desktop MCP clients:
    python -m app.mcp.server --transport stdio
"""

import argparse
import logging

from mcp.server.mcpserver import MCPServer

from app.rag.search import searchChunks
from app.rag.store import getChunks, listDocuments, qdrantClient
from app.rag.types import ChunkList, DocumentList, SearchOptions, SearchResponse

logger = logging.getLogger(__name__)

server = MCPServer(
    name="document-search",
    instructions=(
        "Search the indexed reference documents. Use search_documents to find "
        "passages; cite them by chunk_id. Use get_chunks to re-read a cited chunk "
        "and list_documents to see which documents are indexed."
    ),
)


@server.tool()
async def search_documents(
    query: str,
    top_k: int = 6,
    candidate_pool: int = 40,
    sources: list[str] | None = None,
    neighbors: int = 0,
) -> SearchResponse:
    """Search document chunks relevant to a query.

    Combines dense (embedding) and sparse (keyword/BM25) retrieval with
    reciprocal rank fusion, then reranks the candidates with a cross-encoder.

    Args:
        query: Natural language search query.
        top_k: Number of chunks to return after reranking.
        candidate_pool: Candidates fetched from each retriever before reranking.
        sources: Only search these document names (see list_documents).
        neighbors: Also consider chunks this many positions around each candidate.
    """
    options = SearchOptions(
        top_k=top_k,
        candidate_pool=candidate_pool,
        sources=sources,
        neighbors=neighbors,
    )
    hits = await searchChunks(query, options)

    return SearchResponse(query=query, hits=hits)


@server.tool()
async def get_chunks(chunk_ids: list[str]) -> ChunkList:
    """Fetch chunks by chunk ID. IDs that do not exist are listed in `missing`."""
    async with qdrantClient() as client:
        chunks = await getChunks(client, chunk_ids)

    found = {chunk.chunk_id for chunk in chunks}

    return ChunkList(
        chunks=chunks,
        missing=[chunkId for chunkId in chunk_ids if chunkId not in found],
    )


@server.tool()
async def list_documents() -> DocumentList:
    """List indexed documents with their chunk counts."""
    async with qdrantClient() as client:
        documents = await listDocuments(client)

    return DocumentList(documents=documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Document search MCP server")
    parser.add_argument(
        "--transport", choices=["streamable-http", "stdio"], default="streamable-http"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load the embedding and reranker models before serving",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.preload:
        from app.rag.encoders import getEncoder, getReranker

        getEncoder()
        getReranker()

    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
