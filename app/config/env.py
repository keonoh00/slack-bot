import os

from pydantic import BaseModel, SecretStr


class SlackSettings(BaseModel):
    BOT_TOKEN: SecretStr
    SIGNING_SECRET: SecretStr


class RedisSettings(BaseModel):
    url: str


class vLLMSettings(BaseModel):
    API_KEY: SecretStr
    URL: str
    MODEL: str
    MAX_LEN: int


class QdrantSettings(BaseModel):
    URL: str
    COLLECTION: str
    MODEL: str


class RAGSettings(BaseModel):
    # Cross-encoder used to rerank hybrid search candidates.
    RERANKER_MODEL: str
    # Load embedding/reranker weights from the local HF cache only.
    LOCAL_FILES_ONLY: bool
    # When set, search runs through the MCP search server at this URL
    # (e.g. http://127.0.0.1:8100/mcp) instead of in-process.
    MCP_URL: str | None
    # Hybrid candidates fetched per retriever (dense and sparse) before fusion.
    CANDIDATE_POOL: int
    # Chunks kept per search after reranking.
    TOP_K: int
    # Search tasks the planner may split a question into.
    MAX_SUBQUERIES: int
    # Widest search scope level (0 = the initial scope); see app/agent/retrieval.py.
    MAX_EXPANSIONS: int
    # Searches one retrieval agent may run per round before reporting back.
    AGENT_STEPS: int
    # Retrieval rounds per question: the first, plus re-runs of the tasks that
    # are still short of evidence or whose evidence did not answer the question.
    MAX_ROUNDS: int
    # Search tool calls allowed per question, across all retrieval agents.
    MAX_SEARCH_CALLS: int
    # Seconds after which no new search starts; the answer is then written
    # from the evidence found so far.
    TIME_BUDGET: float
    # Reranker probability below which a chunk is not used as evidence.
    MIN_RERANK_SCORE: float
    # Approximate token budget for evidence passed to the answer step.
    EVIDENCE_TOKENS: int
    # Regenerations allowed after an answer fails citation verification.
    CITATION_RETRIES: int


class EnvVariables(BaseModel):
    slack: SlackSettings
    redis: RedisSettings
    vllm: vLLMSettings
    qdrant: QdrantSettings
    rag: RAGSettings


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)

    if value is None:
        return default

    return value.strip().lower() in ("1", "true", "yes", "on")


env = EnvVariables(
    slack=SlackSettings(
        BOT_TOKEN=SecretStr(os.environ["SLACK_CODE_MASTER_BOT_TOKEN"]),
        SIGNING_SECRET=SecretStr(os.environ["SLACK_CODE_MASTER_SIGNING_SECRET"]),
    ),
    redis=RedisSettings(
        url=os.environ["REDIS_URL"],
    ),
    vllm=vLLMSettings(
        API_KEY=SecretStr(os.environ["VLLM_API_KEY"]),
        URL=os.environ["VLLM_BASE_URL"],
        MODEL=os.environ["VLLM_MODEL"],
        MAX_LEN=int(os.environ.get("VLLM_MAX_LEN", "32768")),
    ),
    qdrant=QdrantSettings(
        URL=os.environ["QDRANT_URL"],
        COLLECTION=os.environ["QDRANT_COLLECTION"],
        MODEL=os.environ["QDRANT_EMBEDDING_MODEL_NAME"],
    ),
    rag=RAGSettings(
        RERANKER_MODEL=os.environ.get("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        LOCAL_FILES_ONLY=_flag("RAG_LOCAL_FILES_ONLY", True),
        MCP_URL=os.environ.get("RAG_MCP_URL") or None,
        CANDIDATE_POOL=int(os.environ.get("RAG_CANDIDATE_POOL", "40")),
        TOP_K=int(os.environ.get("RAG_TOP_K", "6")),
        MAX_SUBQUERIES=int(os.environ.get("RAG_MAX_SUBQUERIES", "4")),
        MAX_EXPANSIONS=int(os.environ.get("RAG_MAX_EXPANSIONS", "2")),
        AGENT_STEPS=int(os.environ.get("RAG_AGENT_STEPS", "2")),
        MAX_ROUNDS=int(os.environ.get("RAG_MAX_ROUNDS", "3")),
        MAX_SEARCH_CALLS=int(os.environ.get("RAG_MAX_SEARCH_CALLS", "24")),
        TIME_BUDGET=float(os.environ.get("RAG_TIME_BUDGET", "120")),
        MIN_RERANK_SCORE=float(os.environ.get("RAG_MIN_RERANK_SCORE", "0.05")),
        EVIDENCE_TOKENS=int(os.environ.get("RAG_EVIDENCE_TOKENS", "6000")),
        CITATION_RETRIES=int(os.environ.get("RAG_CITATION_RETRIES", "1")),
    ),
)
