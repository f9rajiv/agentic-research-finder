"""Checks for the search tool. They use the real index and the real models (VPN needed).

Run it from the project folder:

    python -m tests.test_search_tools
"""

import os

from google.adk.tools import FunctionTool

from research_discovery.tools.search_tools import (
    DETAILS_STATE_KEY,
    LAST_RESULT_IDS_STATE_KEY,
    NUMBERED_IDS_STATE_KEY,
    get_opportunity_details,
    normalise_degree_level,
    search_opportunities,
    split_interests,
)
from research_discovery.rag.ingestion import load_opportunities
from research_discovery.tools import search_tools

SHORT_RESULT_KEYS = {
    "number", "name", "institution", "country", "topic", "degree_level",
    "opening_status", "application_deadline", "deadline_status", "deadline_cycle",
    "official_link", "last_checked", "match_strength", "unknown_filter_fields",
}


class FakeToolContext:
    """Stands in for ADK's tool context. The tool only uses its state dict."""

    def __init__(self):
        self.state = {}


def print_results(answer: dict) -> None:
    """Prints one line per result."""
    print(f"  strong {answer['strong_match_count']} of {answer['result_count']}")
    for result in answer["results"][:5]:
        print(f"  {result['number']:>2}  {result['match_strength']:<10} {result['opening_status']:<16} {result['name'][:44]:<44} {result['country']}")


def test_degree_level_names():
    assert normalise_degree_level("PhD") == "doctoral"
    assert normalise_degree_level(" Master's ") == "master"
    assert normalise_degree_level("BSc") == "bachelor"
    assert normalise_degree_level("kindergarten") is None


def test_what_the_model_sees():
    declaration = FunctionTool(search_opportunities)._get_declaration()
    schema = declaration.parameters_json_schema or {}
    properties = schema.get("properties", {})
    print(f"  arguments shown to the model: {sorted(properties)}, required: {schema.get('required')}")
    assert sorted(properties) == ["countries", "degree_level", "query"]
    assert schema.get("required") == ["query"]
    assert "Never name a programme from memory" in declaration.description


def test_semantic_search_and_state():
    tool_context = FakeToolContext()
    answer = search_opportunities("radio astronomy internship", tool_context)
    print_results(answer)
    assert answer["status"] == "success"
    assert answer["result_count"] == 10 and answer["strong_match_count"] >= 1
    for result in answer["results"]:
        assert set(result) == SHORT_RESULT_KEYS
        assert result["opening_status"] in ("open", "expected", "none_advertised")

    # The model gets numbers 1 to 10 in order. The ids are only in session state.
    assert [result["number"] for result in answer["results"]] == list(range(1, 11))
    result_ids = tool_context.state[NUMBERED_IDS_STATE_KEY]
    assert "astron-jive-summer-research" in result_ids

    # The full records are in session state, with every stored field and the status reason.
    details = tool_context.state[DETAILS_STATE_KEY]
    assert sorted(details) == sorted(result_ids)
    assert tool_context.state[LAST_RESULT_IDS_STATE_KEY] == result_ids
    astron_detail = details["astron-jive-summer-research"]
    assert astron_detail["funding"] is not None and "status_reason" in astron_detail
    assert astron_detail["number"] == result_ids.index("astron-jive-summer-research") + 1
    print(f"  state holds {len(details)} full records, each with {len(astron_detail)} fields")


def test_numbers_stay_the_same_across_searches():
    tool_context = FakeToolContext()
    first_answer = search_opportunities("radio astronomy internship", tool_context)
    first_numbers = {result["name"]: result["number"] for result in first_answer["results"]}

    # A wider search finds some of the same programmes again, and some new ones.
    second_answer = search_opportunities("astronomy and astrophysics summer research", tool_context)
    found_again = 0
    new_numbers = []
    for result in second_answer["results"]:
        if result["name"] in first_numbers:
            assert result["number"] == first_numbers[result["name"]], "a programme changed its number"
            found_again += 1
        else:
            new_numbers.append(result["number"])
    print(f"  second search: {found_again} found again with the same number, new numbers {new_numbers}")
    assert found_again >= 1 and new_numbers, "the two searches should overlap partly"
    assert new_numbers == list(range(11, 11 + len(new_numbers)))

    # Nothing from the first search is lost, and every number points to one programme.
    numbered_ids = tool_context.state[NUMBERED_IDS_STATE_KEY]
    assert len(numbered_ids) == len(set(numbered_ids)) == 10 + len(new_numbers)
    assert sorted(tool_context.state[DETAILS_STATE_KEY]) == sorted(numbered_ids)


def test_lookup_by_number():
    declaration = FunctionTool(get_opportunity_details)._get_declaration()
    assert sorted((declaration.parameters_json_schema or {}).get("properties", {})) == ["number"]

    tool_context = FakeToolContext()
    answer = get_opportunity_details(1, tool_context)
    assert answer["status"] == "error" and "Run a search first" in answer["error_message"]

    search_answer = search_opportunities("radio astronomy internship", tool_context)
    third_result = search_answer["results"][2]
    answer = get_opportunity_details(3, tool_context)
    assert answer["status"] == "success" and answer["number"] == 3
    opportunity = answer["opportunity"]
    assert opportunity["name"] == third_result["name"]
    assert opportunity["official_link"] == third_result["official_link"]
    assert "funding" in opportunity and "notes" in opportunity and "status_reason" in opportunity
    assert "id" not in opportunity, "the model must not see the id"
    print(f"  number 3 is {opportunity['name']!r}, {len(opportunity)} fields")

    # A model sometimes sends a number as text. That still works.
    assert get_opportunity_details("3", tool_context)["opportunity"]["name"] == third_result["name"]

    for wrong_number in (0, 11, -1, "five"):
        answer = get_opportunity_details(wrong_number, tool_context)
        assert answer["status"] == "error", wrong_number
    # R3 is a researcher. It must never be read as programme 3.
    answer = get_opportunity_details("R3", tool_context)
    assert answer["status"] == "error" and "researcher" in answer["error_message"]
    # The model can send text, so that "R3" can reach the tool at all.
    assert declaration.parameters_json_schema["properties"]["number"]["type"] == "string"
    print(f"  error message: {get_opportunity_details(11, tool_context)['error_message']}")


def test_filters_and_country_names():
    answer = search_opportunities(
        "physics research internship", FakeToolContext(),
        countries=["UK", "the netherlands", "Greece"], degree_level="Masters",
    )
    print_results(answer)
    assert answer["countries_not_in_collection"] == ["Greece"]
    for result in answer["results"]:
        assert result["country"] in ("United Kingdom", "Netherlands", None)
        assert "master" in result["degree_level"] or result["degree_level"] == []


def test_no_strong_match_is_searched_again_by_interest():
    assert split_interests("particle physics and detector development") == ["particle physics", "detector development"]
    assert split_interests("radio astronomy, pulsars; AI") == ["radio astronomy", "pulsars", "AI"]
    assert split_interests(None) == [] and split_interests("a, b, c, d, e")[:1] == []

    entries = load_opportunities()[:3]

    def result(entry: dict, score: float) -> dict:
        return {"entry": entry, "rerank_score": score, "match_strength": "strong" if score >= 0.02 else "weak", "unknown_filter_fields": []}

    queries = []

    def fake_search(query, countries, degree_levels) -> dict:
        queries.append(query)
        if query == "particle physics":
            results = [result(entries[1], 0.3), result(entries[0], 0.01)]
        else:
            results = [result(entries[0], 0.015), result(entries[1], 0.013), result(entries[2], 0.004)]
        return {"status": "success", "reranked": True, "results": results, "strong_match_count": sum(r["match_strength"] == "strong" for r in results)}

    real_search = search_tools.run_search
    search_tools.run_search = fake_search
    try:
        tool_context = FakeToolContext()
        tool_context.state["student_profile"] = {"interests": "particle physics and detector development"}
        answer = search_opportunities("particle physics detector development research internship", tool_context)
        without_profile = search_opportunities("particle physics detector development research internship", FakeToolContext())
    finally:
        search_tools.run_search = real_search

    # The long phrase found nothing strong, so each stored interest was searched on its own.
    assert queries[:3] == ["particle physics detector development research internship", "particle physics", "detector development"]
    assert answer["also_searched_for"] == ["particle physics", "detector development"] and answer["strong_match_count"] == 1
    # Every programme is listed once, with its best score, best first.
    assert [found["name"] for found in answer["results"]] == [entries[1]["name"], entries[0]["name"], entries[2]["name"]]
    assert [found["match_strength"] for found in answer["results"]] == ["strong", "weak", "weak"]
    # With no stored interests there is nothing more to search for.
    assert without_profile["also_searched_for"] == [] and without_profile["strong_match_count"] == 0


def test_live_long_search_words_still_find_the_programme():
    tool_context = FakeToolContext()
    tool_context.state["student_profile"] = {"interests": "particle physics, detector development"}
    answer = search_opportunities(
        "particle physics detector development research internship", tool_context, countries=["Germany"], degree_level="master"
    )
    assert answer["status"] == "success", answer
    strong_names = [found["name"] for found in answer["results"] if found["match_strength"] == "strong"]
    print(f"  also searched for {answer['also_searched_for']}, strong: {strong_names}")
    assert "DESY Summer Student Programme" in strong_names, strong_names


def test_wrong_input_gives_error():
    assert search_opportunities("  ", FakeToolContext())["status"] == "error"
    answer = search_opportunities("physics", FakeToolContext(), degree_level="kindergarten")
    assert answer["status"] == "error"
    print(f"  error message: {answer['error_message']}")


def test_unreachable_server_gives_error():
    saved_api_base = os.environ.get("MODEL_API_BASE")
    os.environ["MODEL_API_BASE"] = "http://127.0.0.1:9/v1"
    try:
        tool_context = FakeToolContext()
        answer = search_opportunities("radio astronomy internship", tool_context)
    finally:
        os.environ["MODEL_API_BASE"] = saved_api_base
    print(f"  error message: {answer['error_message']}")
    assert answer["status"] == "error"
    assert "unavailable" in answer["error_message"]
    # No result is stored. Only the failure is noted, so the report can say that the search could not run.
    assert list(tool_context.state) == ["search_problems"] and list(tool_context.state["search_problems"]) == ["programme"]


if __name__ == "__main__":
    for test_function in [
        test_degree_level_names,
        test_what_the_model_sees,
        test_semantic_search_and_state,
        test_numbers_stay_the_same_across_searches,
        test_lookup_by_number,
        test_filters_and_country_names,
        test_no_strong_match_is_searched_again_by_interest,
        test_live_long_search_words_still_find_the_programme,
        test_wrong_input_gives_error,
        test_unreachable_server_gives_error,
    ]:
        print(test_function.__name__)
        test_function()
    print("All search tool checks passed.")
