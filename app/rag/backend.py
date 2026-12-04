"""Search backends used by the answer pipeline.

- LocalSearchBackend runs hybrid search and reranking in this process.
- MCPSearchBackend calls the document-search MCP server (app.mcp.server).

openSearchBackend() picks MCP when RAG_MCP_URL is set.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol

from app.config.env import env
from app.rag.types import DocumentInfo, DocumentList, Hit, SearchOptions, SearchResponse


class SearchBackend(Protocol):
    name: str

    async def search(self, query: str, options: SearchOptions) -> list[Hit]: ...

    async def documents(self) -> list[DocumentInfo]: ...


class LocalSearchBackend:
    name = "local"

    async def search(self, query: str, options: SearchOptions) -> list[Hit]:
        from app.rag.search import searchChunks

        return await searchChunks(query, options)

    async def documents(self) -> list[DocumentInfo]:
        from app.rag.store import listDocuments, qdrantClient

        async with qdrantClient() as client:
            return await listDocuments(client)


class MCPSearchBackend:
    name = "mcp"

    def __init__(self, client: Any):
        self.client = client

    async def _call(self, tool: str, arguments: dict) -> dict:
        result = await self.client.call_tool(tool, arguments)
        texts = [getattr(content, "text", "") for content in (result.content or [])]

        if result.is_error:
            raise RuntimeError(f"MCP tool {tool} failed: {' '.join(texts)[:500]}")

        if result.structured_content is not None:
            return result.structured_content

        for text in texts:
            try:
                return json.loads(text)
            except ValueError:
                continue

        raise RuntimeError(f"MCP tool {tool} returned no structured result")

    async def search(self, query: str, options: SearchOptions) -> list[Hit]:
        data = await self._call(
            "search_documents",
            {"query": query, **options.model_dump()},
        )

        return SearchResponse.model_validate(data).hits

    async def documents(self) -> list[DocumentInfo]:
        data = await self._call("list_documents", {})

        return DocumentList.model_validate(data).documents


@asynccontextmanager
async def openSearchBackend() -> AsyncIterator[SearchBackend]:
    if not env.rag.MCP_URL:
        yield LocalSearchBackend()
        return

    from mcp import Client

    async with Client(env.rag.MCP_URL) as client:
        yield MCPSearchBackend(client)
