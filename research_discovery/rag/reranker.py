"""Scores how well each text answers a question, with the reranker model.

An embedding model reads the question and a text separately and compares two vectors.
A reranker reads the question and a text together, so its score is more precise.
It is slower per text, which is why it only gets the best candidates from the vector search.
"""

from research_discovery.model_client import post_json


def rerank_texts(question: str, texts: list[str], settings: dict) -> dict:
    """Returns one relevance score per text, in the same order as the texts.

    A score near 1 means the text answers the question, a score near 0 means it does not.
    On failure it returns status "error" with an error_message and no scores.
    """
    if settings["reranker_model"] is None:
        return {"status": "error", "error_message": "RERANKER_MODEL is not set"}
    if not texts:
        return {"status": "success", "scores": []}

    payload = {
        "model": settings["reranker_model"],
        "query": question,
        "documents": texts,
    }
    result = post_json(settings, "/rerank", payload)
    if result["status"] != "success":
        return result

    # The server labels every score with the position of its text.
    scores_by_position = {
        item["index"]: item["relevance_score"] for item in result["data"]["results"]
    }
    if len(scores_by_position) != len(texts):
        return {
            "status": "error",
            "error_message": f"asked for {len(texts)} scores, got {len(scores_by_position)}",
        }
    return {
        "status": "success",
        "scores": [scores_by_position[position] for position in range(len(texts))],
    }
