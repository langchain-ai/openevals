import pytest

from openevals.string.embedding_similarity import _handle_embedding_outputs


@pytest.mark.parametrize(
    "received, expected",
    [([0, 0], [1, 0]), ([1, 0], [0, 0]), ([0, 0], [0, 0])],
)
def test_cosine_rejects_zero_embeddings(received, expected):
    with pytest.raises(ValueError, match="non-zero embeddings"):
        _handle_embedding_outputs("cosine", received, expected)


def test_zero_similarity_is_valid():
    assert _handle_embedding_outputs("cosine", [0, 1], [1, 0]) == 0
    assert _handle_embedding_outputs("dot_product", [0, 0], [1, 0]) == 0
