"""Turns texts into vectors with the embedding model named in the settings.

A vector is a list of numbers that stands for the meaning of a text.
Texts with a similar meaning get vectors that point in a similar direction.
"""

from research_discovery.model_client import post_json

# How many texts go to the server in one request.
EMBEDDING_BATCH_SIZE = 32


def split_into_batches(texts: list[str], batch_size: int) -> list[list[str]]:
    """Cuts one long list into smaller lists of at most batch_size texts."""
    return [
        texts[start : start + batch_size]
        for start in range(0, len(texts), batch_size)
    ]


def embed_batch(texts: list[str], settings: dict) -> dict:
    """Sends one batch to the embedding model and returns its vectors in order."""
    payload = {"model": settings["embedding_model"], "input": texts}
    result = post_json(settings, "/embeddings", payload)
    if result["status"] != "success":
        return result

    # The server labels every vector with the position of its text.
    # Sorting by that position guarantees vector 0 belongs to text 0.
    items_in_order = sorted(result["data"]["data"], key=lambda item: item["index"])
    vectors = [item["embedding"] for item in items_in_order]

    if len(vectors) != len(texts):
        return {
            "status": "error",
            "error_message": f"asked for {len(texts)} vectors, got {len(vectors)}",
        }
    return {"status": "success", "vectors": vectors}


def embed_texts(texts: list[str], settings: dict) -> dict:
    """Turns a list of texts into a list of vectors, one vector per text.

    Returns a dict with:
      status      "success" or "error"
      vectors     the vectors, in the same order as the texts
      model       the embedding model id that made them
      dimension   how many numbers each vector has
    On failure it returns status "error" with an error_message and no vectors.
    """
    if settings["embedding_model"] is None:
        return {"status": "error", "error_message": "EMBEDDING_MODEL is not set"}

    all_vectors = []
    for batch in split_into_batches(texts, EMBEDDING_BATCH_SIZE):
        batch_result = embed_batch(batch, settings)
        if batch_result["status"] != "success":
            return batch_result
        all_vectors.extend(batch_result["vectors"])

    dimension = len(all_vectors[0]) if all_vectors else 0
    return {
        "status": "success",
        "vectors": all_vectors,
        "model": settings["embedding_model"],
        "dimension": dimension,
    }
