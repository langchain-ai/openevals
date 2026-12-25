import pytest

from openevals.string.embedding_similarity import (
    create_async_embedding_similarity_evaluator,
    create_embedding_similarity_evaluator,
)


class FakeEmbeddings:
    def __init__(self, outputs, reference_outputs):
        self.vectors = {"actual": outputs, "reference": reference_outputs}

    def embed_query(self, text):
        return self.vectors[text]

    async def aembed_query(self, text):
        return self.embed_query(text)


@pytest.mark.parametrize("algorithm", ["cosine", "dot_product"])
@pytest.mark.parametrize("dimensions", [(2, 3), (3, 2)])
def test_embedding_similarity_rejects_mismatched_dimensions(
    monkeypatch, algorithm, dimensions
):
    received, expected = dimensions
    embeddings = FakeEmbeddings([1.0] * received, [1.0] * expected)
    monkeypatch.setattr(
        "openevals.string.embedding_similarity.init_embeddings", lambda _: embeddings
    )
    evaluator = create_embedding_similarity_evaluator(algorithm=algorithm)

    with pytest.raises(ValueError, match=f"got {received} and {expected}"):
        evaluator(outputs="actual", reference_outputs="reference")


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", ["cosine", "dot_product"])
async def test_async_embedding_similarity_rejects_mismatched_dimensions(
    monkeypatch, algorithm
):
    embeddings = FakeEmbeddings([1.0, 2.0], [1.0, 2.0, 3.0])
    monkeypatch.setattr("langchain.embeddings.init_embeddings", lambda _: embeddings)
    evaluator = create_async_embedding_similarity_evaluator(algorithm=algorithm)

    with pytest.raises(ValueError, match="got 2 and 3"):
        await evaluator(outputs="actual", reference_outputs="reference")


@pytest.mark.parametrize(
    ("algorithm", "score"), [("cosine", 1.0), ("dot_product", 5.0)]
)
def test_embedding_similarity_preserves_scores_for_matching_dimensions(
    monkeypatch, algorithm, score
):
    embeddings = FakeEmbeddings([1.0, 2.0], [1.0, 2.0])
    monkeypatch.setattr(
        "openevals.string.embedding_similarity.init_embeddings", lambda _: embeddings
    )
    evaluator = create_embedding_similarity_evaluator(algorithm=algorithm)
    assert evaluator(outputs="actual", reference_outputs="reference")["score"] == score
