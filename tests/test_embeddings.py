"""Checks for the embedding code. These call the real Lehmus server (VPN needed).

Run it from the project folder:

    python -m tests.test_embeddings
"""

import math

from research_discovery.config import load_settings
from research_discovery.rag.embeddings import (
    EMBEDDING_BATCH_SIZE,
    embed_texts,
    split_into_batches,
)


def cosine_similarity(first_vector: list[float], second_vector: list[float]) -> float:
    """Returns how similar two vectors are, from -1 (opposite) to 1 (same direction)."""
    dot_product = sum(a * b for a, b in zip(first_vector, second_vector))
    first_length = math.sqrt(sum(a * a for a in first_vector))
    second_length = math.sqrt(sum(b * b for b in second_vector))
    return dot_product / (first_length * second_length)


def test_split_into_batches():
    batches = split_into_batches(["a", "b", "c", "d", "e"], 2)
    assert batches == [["a", "b"], ["c", "d"], ["e"]]
    assert split_into_batches([], 2) == []


def test_one_vector_per_text(settings):
    result = embed_texts(["first text", "second text", "third text"], settings)
    assert result["status"] == "success", result
    assert len(result["vectors"]) == 3
    assert result["dimension"] == len(result["vectors"][0])
    assert result["model"] == settings["embedding_model"]
    print(f"  dimension: {result['dimension']}")


def test_similar_meaning_scores_higher(settings):
    texts = [
        "internship observing galaxies with a radio telescope",
        "summer research programme in radio astronomy",
        "a course about baking sourdough bread",
    ]
    vectors = embed_texts(texts, settings)["vectors"]
    astronomy_score = cosine_similarity(vectors[0], vectors[1])
    bakery_score = cosine_similarity(vectors[0], vectors[2])
    print(f"  telescope vs astronomy: {astronomy_score:.3f}")
    print(f"  telescope vs bakery:    {bakery_score:.3f}")
    assert astronomy_score > bakery_score


def test_order_is_kept_across_batches(settings):
    text_count = EMBEDDING_BATCH_SIZE + 8
    texts = [f"research topic number {number}" for number in range(text_count)]
    many_vectors = embed_texts(texts, settings)["vectors"]
    assert len(many_vectors) == text_count

    # The last text sits in the second batch. Embedding it alone must give the same vector.
    last_alone = embed_texts([texts[-1]], settings)["vectors"][0]
    assert cosine_similarity(many_vectors[-1], last_alone) > 0.999


def test_empty_list(settings):
    result = embed_texts([], settings)
    assert result["status"] == "success"
    assert result["vectors"] == []


def test_missing_model_gives_error(settings):
    settings_without_model = {**settings, "embedding_model": None}
    result = embed_texts(["some text"], settings_without_model)
    assert result["status"] == "error"
    assert "EMBEDDING_MODEL" in result["error_message"]


def test_unreachable_server_gives_error(settings):
    settings_with_dead_server = {**settings, "api_base": "http://127.0.0.1:9"}
    result = embed_texts(["some text"], settings_with_dead_server)
    assert result["status"] == "error"
    assert "vectors" not in result
    print(f"  error message: {result['error_message']}")


if __name__ == "__main__":
    loaded_settings = load_settings()
    test_split_into_batches()
    for test_function in [
        test_one_vector_per_text,
        test_similar_meaning_scores_higher,
        test_order_is_kept_across_batches,
        test_empty_list,
        test_missing_model_gives_error,
        test_unreachable_server_gives_error,
    ]:
        print(test_function.__name__)
        test_function(loaded_settings)
    print("All embedding checks passed.")
