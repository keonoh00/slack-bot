"""The real embedding and reranker models, loaded onto the GPU.

Skipped unless pytest runs with --gpu (`uv run poe test-gpu`). The GPU is
shared, so each model is loaded only for its own tests, freed afterwards, and
a model whose memory is not free is skipped rather than pushed onto the card.
Weights come from the local Hugging Face cache (RAG_LOCAL_FILES_ONLY).
"""

import gc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from app.config.env import env
from app.rag import encoders

pytestmark = pytest.mark.gpu

# conftest.py replaces the embedding model name for the unit tests; this is
# the one .env.example configures. The reranker keeps its real default.
EMBEDDING_MODEL = "nlpai-lab/KURE-v3"

# Each model's fp32 weights take about 2.1 GiB; these tests' activations are
# small, and only one model is loaded at a time.
MIN_FREE_GIB = 3.0

QUESTION = "연차 휴가는 다음 해로 며칠까지 이월할 수 있나요?"
RELEVANT = "미사용 연차 휴가는 다음 해로 최대 5일까지 이월할 수 있다."
UNRELATED = [
    "서버실 출입은 보안팀의 사전 승인을 받아야 한다.",
    "법인카드 사용 내역은 매월 10일까지 재무팀에 제출한다.",
    "사내 메신저 비밀번호는 90일마다 변경해야 한다.",
]


def _requireGpu():
    import torch

    if not torch.cuda.is_available():
        pytest.fail("--gpu was given but CUDA is not available")

    # Return the memory of a model an earlier fixture let go of. That cannot
    # happen in the fixture's own teardown: pytest still holds the model then.
    gc.collect()
    torch.cuda.empty_cache()

    free, _ = torch.cuda.mem_get_info()
    freeGib = free / 2**30

    if freeGib < MIN_FREE_GIB:
        pytest.skip(f"only {freeGib:.1f} GiB free on the GPU, need {MIN_FREE_GIB}")


# Class-scoped so each model is let go of as soon as its class has run;
# module-scoped fixtures would all stay loaded until the module ends.
@pytest.fixture(scope="class")
def encoder():
    _requireGpu()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(env.qdrant, "MODEL", EMBEDDING_MODEL)
        encoders.getEncoder.cache_clear()

        yield encoders.getEncoder()

        encoders.getEncoder.cache_clear()


@pytest.fixture(scope="class")
def reranker():
    _requireGpu()
    encoders.getReranker.cache_clear()

    yield encoders.getReranker()

    encoders.getReranker.cache_clear()


class TestEncoder:
    """Embeds queries for dense search; documents at indexing."""

    def test_encoder_loads_on_gpu(self, encoder):
        assert encoder.device.type == "cuda"

    def test_query_embedding_is_unit_length_with_the_model_dimension(self, encoder):
        vector = encoders.embedQuery(QUESTION)

        assert len(vector) == encoder.get_embedding_dimension()
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-3)

    def test_query_is_closest_to_the_passage_that_answers_it(self, encoder):
        # Documents are encoded the way app/ingest/indexer.py encodes them.
        passages = encoder.encode_document(
            [RELEVANT, *UNRELATED],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        similarities = passages @ np.array(encoders.embedQuery(QUESTION))

        assert similarities.argmax() == 0

    def test_concurrent_queries_match_sequential_ones(self, encoder):
        # The pipeline embeds sub-queries from several threads at once.
        queries = [QUESTION, RELEVANT, *UNRELATED] * 2
        sequential = [encoders.embedQuery(query) for query in queries]

        with ThreadPoolExecutor(max_workers=4) as pool:
            concurrent = list(pool.map(encoders.embedQuery, queries))

        np.testing.assert_allclose(concurrent, sequential, atol=1e-4)


class TestReranker:
    """Rescores hybrid search candidates."""

    def test_reranker_loads_on_gpu(self, reranker):
        assert reranker.device.type == "cuda"

    def test_rerank_keeps_the_answer_and_drops_unrelated_passages(self, reranker):
        scores = encoders.rerank(QUESTION, [RELEVANT, *UNRELATED])

        assert all(0.0 <= score <= 1.0 for score in scores)
        # Chunks under MIN_RERANK_SCORE are not used as evidence.
        assert scores[0] >= env.rag.MIN_RERANK_SCORE
        assert max(scores[1:]) < env.rag.MIN_RERANK_SCORE

    def test_rerank_keeps_passage_order_across_batches(self, reranker):
        # A full candidate pool spans several reranker batches of 16.
        passages = [
            UNRELATED[i % len(UNRELATED)] for i in range(env.rag.CANDIDATE_POOL)
        ]
        answerAt = len(passages) - 3
        passages[answerAt] = RELEVANT

        scores = encoders.rerank(QUESTION, passages)

        assert len(scores) == len(passages)
        assert int(np.argmax(scores)) == answerAt

    def test_rerank_truncates_passages_longer_than_the_model_limit(self, reranker):
        longPassage = RELEVANT + " " + " ".join(UNRELATED * 200)

        [score] = encoders.rerank(QUESTION, [longPassage])

        assert 0.0 <= score <= 1.0
