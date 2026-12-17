"""Finds the programmes that best answer a question.

The steps, in order:
  1. Turn the question into a vector.
  2. Ask the vector store for the nearest candidates, with the filters.
  3. Let the reranker score each candidate against the question.
  4. Return the full entries of the best ones, each labelled as a strong or weak match.

Nothing is dropped for a low score. A weak match is shown with its label,
so a real programme is never hidden and the agent can still say "no strong match".
"""

from pathlib import Path

from research_discovery.rag.embeddings import embed_texts
from research_discovery.rag.ingestion import OPPORTUNITIES_FILE, load_opportunities
from research_discovery.rag.reranker import rerank_texts
from research_discovery.rag.vector_store import (
    CHROMA_FOLDER,
    UNKNOWN_VALUE,
    find_nearest,
    open_collection,
)

# How many candidates the vector search hands to the reranker.
CANDIDATE_COUNT = 30
DEFAULT_RESULT_COUNT = 10

# A reranker score from this value up counts as a strong match, below it as a weak one.
# 0.02 comes from tests/evaluate_retrieval.py: unrelated questions scored at most 0.007,
# and at 0.02 every question with a known answer kept at least one strong match.
STRONG_MATCH_MIN_SCORE = 0.02

STRONG_MATCH = "strong"
WEAK_MATCH = "weak"
# Used when the reranker gave no score, so the strength is not known.
NOT_SCORED = "not_scored"


def load_entries_by_id(opportunities_file: Path) -> dict:
    """Reads opportunities.json and returns a dict from id to the full entry."""
    return {entry["id"]: entry for entry in load_opportunities(opportunities_file)}


def find_unknown_filter_fields(
    metadata: dict,
    countries: list[str] | None,
    degree_levels: list[str] | None,
) -> list[str]:
    """Names the filters a record passed only because its own value is unknown."""
    unknown_fields = []
    if countries and metadata["country"] == UNKNOWN_VALUE:
        unknown_fields.append("country")
    if degree_levels and UNKNOWN_VALUE in metadata["degree_level"]:
        unknown_fields.append("degree_level")
    return unknown_fields


def add_rerank_scores(question: str, candidates: list[dict], settings: dict) -> dict:
    """Scores the candidates with the reranker and sorts them, best first.

    If the reranker cannot be used, the candidates keep their vector search order
    and "reranked" is False. A search never fails only because of the reranker.
    """
    rerank_result = rerank_texts(question, [candidate["text"] for candidate in candidates], settings)
    if rerank_result["status"] != "success":
        unscored = [{**candidate, "rerank_score": None} for candidate in candidates]
        return {"reranked": False, "candidates": unscored}

    scored = [
        {**candidate, "rerank_score": score}
        for candidate, score in zip(candidates, rerank_result["scores"])
    ]
    scored.sort(key=lambda candidate: candidate["rerank_score"], reverse=True)
    return {"reranked": True, "candidates": scored}


def label_match_strength(rerank_score: float | None) -> str:
    """Turns a reranker score into a label: strong, weak or not_scored.

    Without a reranker score the strength is unknown, because vector similarity
    alone cannot tell a weak match from a good one.
    """
    if rerank_score is None:
        return NOT_SCORED
    if rerank_score >= STRONG_MATCH_MIN_SCORE:
        return STRONG_MATCH
    return WEAK_MATCH


def retrieve_opportunities(
    question: str,
    settings: dict,
    countries: list[str] | None = None,
    degree_levels: list[str] | None = None,
    result_count: int = DEFAULT_RESULT_COUNT,
    storage_folder: Path = CHROMA_FOLDER,
    opportunities_file: Path = OPPORTUNITIES_FILE,
) -> dict:
    """Returns the programmes that best match the question, best first.

    Each result holds the full "entry" from opportunities.json, its "similarity",
    its "rerank_score" (None when the reranker was not used), its "match_strength"
    (strong, weak or not_scored) and "unknown_filter_fields" (filters it passed
    only because its value is unknown).
    "strong_match_count" says how many of the returned results are strong matches.
    """
    if not question.strip():
        return {"status": "error", "error_message": "the question is empty"}

    embedding_result = embed_texts([question], settings)
    if embedding_result["status"] != "success":
        return embedding_result

    collection = open_collection(storage_folder)
    search_result = find_nearest(
        collection,
        embedding_result["vectors"][0],
        CANDIDATE_COUNT,
        countries,
        degree_levels,
    )
    if search_result["status"] != "success":
        return search_result

    ranking = add_rerank_scores(question, search_result["matches"], settings)

    entries_by_id = load_entries_by_id(opportunities_file)
    results = []
    for candidate in ranking["candidates"][:result_count]:
        entry = entries_by_id.get(candidate["id"])
        if entry is None:
            # The index holds a programme that has left the file. Skip it.
            continue
        results.append(
            {
                "entry": entry,
                "similarity": candidate["similarity"],
                "rerank_score": candidate["rerank_score"],
                "match_strength": label_match_strength(candidate["rerank_score"]),
                "unknown_filter_fields": find_unknown_filter_fields(
                    candidate["metadata"], countries, degree_levels
                ),
            }
        )

    return {
        "status": "success",
        "reranked": ranking["reranked"],
        "results": results,
        "strong_match_count": sum(
            1 for result in results if result["match_strength"] == STRONG_MATCH
        ),
    }
