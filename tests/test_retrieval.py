"""Checks for retrieval. They use the real index and the real models (VPN needed).

Run it from the project folder:

    python -m tests.test_retrieval
"""

from research_discovery.config import load_settings
from research_discovery.rag.ingestion import ingest_opportunities
from research_discovery.rag.reranker import rerank_texts
from research_discovery.rag.retrieval import (
    STRONG_MATCH_MIN_SCORE,
    label_match_strength,
    retrieve_opportunities,
)


def result_ids(result: dict) -> list[str]:
    """Returns the programme ids of a retrieval result, best first."""
    return [item["entry"]["id"] for item in result["results"]]


def print_results(result: dict) -> None:
    """Prints one line per result."""
    for item in result["results"]:
        score = item["rerank_score"]
        score_text = "  -   " if score is None else f"{score:.3f}"
        unknown_text = f"  unknown: {item['unknown_filter_fields']}" if item["unknown_filter_fields"] else ""
        print(f"  {score_text}  {item['match_strength']:<10} {item['entry']['id']:<42} {item['entry']['country']}{unknown_text}")
    print(f"  (strong matches: {result['strong_match_count']} of {len(result['results'])})")


def test_reranker_scores_keep_text_order(settings):
    texts = ["A bakery course about sourdough bread.", "A radio telescope summer programme."]
    result = rerank_texts("radio astronomy internship", texts, settings)
    assert result["status"] == "success", result
    assert result["scores"][1] > result["scores"][0]
    assert rerank_texts("anything", [], settings) == {"status": "success", "scores": []}


def test_match_strength_labels():
    assert label_match_strength(0.9) == "strong"
    assert label_match_strength(STRONG_MATCH_MIN_SCORE) == "strong"
    assert label_match_strength(STRONG_MATCH_MIN_SCORE / 2) == "weak"
    assert label_match_strength(None) == "not_scored"


def test_radio_astronomy(settings):
    result = retrieve_opportunities("radio astronomy internship", settings)
    print_results(result)
    assert result["status"] == "success" and result["reranked"] is True
    assert len(result["results"]) == 10
    strong_ids = [item["entry"]["id"] for item in result["results"] if item["match_strength"] == "strong"]
    assert "astron-jive-summer-research" in strong_ids
    # Strong matches come first, because the results are sorted by reranker score.
    strengths = [item["match_strength"] for item in result["results"]]
    assert strengths == sorted(strengths, key=lambda strength: strength != "strong")


def test_particle_physics(settings):
    result = retrieve_opportunities("particle physics summer student programme", settings)
    print_results(result)
    found_ids = result_ids(result)
    assert "desy-summer-student" in found_ids and "ifj-pan-ppss" in found_ids


def test_unrelated_question_has_no_strong_match(settings):
    result = retrieve_opportunities("cooking classes for beginners", settings, result_count=5)
    print_results(result)
    assert result["status"] == "success"
    assert result["strong_match_count"] == 0
    assert len(result["results"]) == 5
    assert all(item["match_strength"] == "weak" for item in result["results"])


def test_country_filter(settings):
    result = retrieve_opportunities(
        "physics summer research", settings, countries=["Finland", "Sweden"]
    )
    print_results(result)
    assert result["results"], "expected at least one result"
    for item in result["results"]:
        assert item["entry"]["country"] in ("Finland", "Sweden", None)


def test_degree_filter(settings):
    result = retrieve_opportunities("PhD internship", settings, degree_levels=["doctoral"])
    print_results(result)
    # Five programmes accept doctoral students and five have no stated level.
    assert len(result["results"]) == 10
    for item in result["results"]:
        levels = item["entry"]["degree_level"]
        assert "doctoral" in levels or levels == []
        assert (levels == []) == ("degree_level" in item["unknown_filter_fields"])


def test_entry_without_country_passes_country_filter(settings):
    result = retrieve_opportunities(
        "internship at a space agency", settings, countries=["Netherlands"]
    )
    print_results(result)
    esa_items = [item for item in result["results"] if item["entry"]["id"] == "esa-student-internships"]
    assert esa_items, "the ESA entry has no single country and should still be found"
    assert esa_items[0]["unknown_filter_fields"] == ["country"]


def test_result_count(settings):
    result = retrieve_opportunities("summer research programme", settings, result_count=3)
    assert len(result["results"]) == 3


def test_search_works_without_reranker(settings):
    settings_without_reranker = {**settings, "reranker_model": None}
    result = retrieve_opportunities("radio astronomy internship", settings_without_reranker, result_count=5)
    print_results(result)
    assert result["status"] == "success" and result["reranked"] is False
    assert len(result["results"]) == 5
    assert all(item["rerank_score"] is None for item in result["results"])
    assert all(item["match_strength"] == "not_scored" for item in result["results"])


def test_errors(settings):
    assert retrieve_opportunities("   ", settings)["status"] == "error"
    settings_with_dead_server = {**settings, "api_base": "http://127.0.0.1:9"}
    result = retrieve_opportunities("radio astronomy", settings_with_dead_server)
    assert result["status"] == "error"
    print(f"  error message: {result['error_message']}")


if __name__ == "__main__":
    loaded_settings = load_settings()
    index_state = ingest_opportunities(loaded_settings)
    assert index_state["status"] == "success", index_state
    print(f"index: {index_state['total']} programmes")

    test_match_strength_labels()
    for test_function in [
        test_reranker_scores_keep_text_order,
        test_radio_astronomy,
        test_particle_physics,
        test_unrelated_question_has_no_strong_match,
        test_country_filter,
        test_degree_filter,
        test_entry_without_country_passes_country_filter,
        test_result_count,
        test_search_works_without_reranker,
        test_errors,
    ]:
        print(test_function.__name__)
        test_function(loaded_settings)
    print("All retrieval checks passed.")
