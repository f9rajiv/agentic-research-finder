"""Checks the shortlist, without any model. Run with: python -m tests.test_shortlist

The shortlist is what the Discovery agent passes on to the later agents. The
two limits are MAX_PROGRAMMES_PASSED_ON and MAX_RESEARCHERS_PASSED_ON.
"""

from research_discovery.agents.progress import describe_discovery
from research_discovery.rag.ingestion import load_opportunities
from research_discovery.tools.report_builder import build_example_request
from research_discovery.tools import analysis_tools, eligibility_check_tools, fit_tools, search_tools
from research_discovery.tools.analysis_tools import pick_results_waiting_for_analysis
from research_discovery.tools.eligibility_check_tools import pick_programmes
from research_discovery.tools.fit_tools import find_all_candidates
from research_discovery.tools.openalex_tools import save_researchers_in_state
from research_discovery.tools.profile_tools import EMPTY_PROFILE
from research_discovery.tools.search_tools import search_opportunities
from research_discovery.tools.shortlist import (
    MAX_PROGRAMMES_PASSED_ON,
    MAX_RESEARCHERS_PASSED_ON,
    PROGRAMME,
    RESEARCHER,
    SEARCH_PROBLEMS_STATE_KEY,
    SEARCH_ROUNDS_STATE_KEY,
    SHORTLIST_STATE_KEY,
    add_search_round,
    is_on_shortlist,
    note_search_problem,
    start_search_rounds,
    take_turns,
    update_shortlist,
)
from research_discovery.tools.strategy_tools import REPORT_STATE_KEY, STRATEGY_STATE_KEY, get_ranked_results
from tests.test_eligibility_check_tools import FakeToolContext, add_programmes

PROGRAMME_IDS = [entry["id"] for entry in load_opportunities()]


class FakeCallbackContext:
    """Stands in for the context ADK gives to an agent callback. The callbacks only use its state."""

    def __init__(self, state: dict):
        self.state = state


def build_researchers(count: int) -> list:
    """Made-up researcher records in the form the researcher tool stores."""
    return [
        {
            "name": f"Made-up Researcher {position}",
            "institutions": ["Made-up Institute"],
            "research_topics": ["Radio Astronomy Observations and Technology"],
            "recent_topic_works": 20 - position,
            "recent_works": [{"title": f"A made-up paper, part {position}", "year": 2025}],
            "profile_link": f"https://openalex.org/A10000000{position:02d}",
        }
        for position in range(1, count + 1)
    ]


def build_big_search() -> FakeToolContext:
    """A session after a Discovery run that searched twice: 14 good programmes, 2 weak ones and 10 researchers."""
    tool_context = FakeToolContext()
    callback_context = FakeCallbackContext(tool_context.state)
    start_search_rounds(callback_context)

    # First programme search: numbers 1 to 8 are good matches, 9 and 10 are weak.
    add_programmes(tool_context, PROGRAMME_IDS[:8])
    add_programmes(tool_context, PROGRAMME_IDS[8:10], match_strength="weak")
    add_search_round(tool_context.state, PROGRAMME, [1, 2, 3, 4, 5, 6, 7, 8])
    # Second programme search: numbers 11 to 16 are good matches.
    add_programmes(tool_context, PROGRAMME_IDS[10:16])
    add_search_round(tool_context.state, PROGRAMME, [11, 12, 13, 14, 15, 16])

    # Two researcher searches of 5 each.
    researchers = build_researchers(10)
    save_researchers_in_state(tool_context, researchers[:5])
    add_search_round(tool_context.state, RESEARCHER, ["R1", "R2", "R3", "R4", "R5"])
    save_researchers_in_state(tool_context, researchers[5:])
    add_search_round(tool_context.state, RESEARCHER, ["R6", "R7", "R8", "R9", "R10"])

    update_shortlist(callback_context)
    return tool_context


def test_taking_turns():
    # One search: simply its best results, up to the limit.
    assert take_turns([["1", "2", "3", "4"]], 3, []) == ["1", "2", "3"]
    # Two searches: the best of each first, so the second topic is not pushed out by the first.
    assert take_turns([["1", "2", "3"], ["7", "8", "9"]], 4, []) == ["1", "7", "2", "8"]
    # A shorter search gives what it has. The other one fills the rest.
    assert take_turns([["1", "2", "3", "4"], ["7"]], 4, []) == ["1", "7", "2", "3"]
    # A result found by both searches is taken once.
    assert take_turns([["1", "2"], ["1", "7"]], 4, []) == ["1", "2", "7"]
    # A result that is listed already takes no place of the new search.
    assert take_turns([["1", "2", "3"]], 2, ["1"]) == ["2", "3"]
    assert take_turns([], 5, []) == [] and take_turns([[]], 5, []) == []


def test_one_search_passes_on_a_limited_number():
    tool_context = build_big_search()
    shortlist = tool_context.state[SHORTLIST_STATE_KEY]
    programmes = [number for number in shortlist if not number.startswith("R")]
    researchers = [number for number in shortlist if number.startswith("R")]
    assert len(programmes) == MAX_PROGRAMMES_PASSED_ON and len(researchers) == MAX_RESEARCHERS_PASSED_ON
    # Both searches have their best results on the list, taken in turns. No weak match is on it.
    assert programmes == ["1", "11", "2", "12", "3", "13", "4", "14", "5", "15"][:MAX_PROGRAMMES_PASSED_ON]
    assert researchers == ["R1", "R6", "R2", "R7", "R3"][:MAX_RESEARCHERS_PASSED_ON]


def test_every_later_tool_takes_only_the_shortlist():
    tool_context = build_big_search()
    shortlist = sorted(tool_context.state[SHORTLIST_STATE_KEY])

    waiting = pick_results_waiting_for_analysis(tool_context)
    assert sorted(result["number"] for result in waiting["results"]) == shortlist
    assert waiting["weak_count"] == 2

    for_eligibility = pick_programmes(tool_context, None, {})["programmes"]
    assert sorted(result["number"] for result in for_eligibility) == [n for n in shortlist if not n.startswith("R")]

    candidates = find_all_candidates(tool_context, dict(EMPTY_PROFILE), [])
    fit_numbers = [candidate["number"] for candidate in candidates["programmes"] + candidates["researchers"]]
    assert sorted(fit_numbers) == shortlist
    # A result the student asks about by number is still handed out.
    asked = find_all_candidates(tool_context, dict(EMPTY_PROFILE), ["16", "R10"])
    assert "16" in [candidate["number"] for candidate in asked["programmes"]]
    assert "R10" in [candidate["number"] for candidate in asked["researchers"]]


def test_one_call_of_each_tool_covers_a_whole_search():
    assert analysis_tools.MAX_PROGRAMMES_PER_CALL >= MAX_PROGRAMMES_PASSED_ON
    assert analysis_tools.MAX_RESEARCHERS_PER_CALL >= MAX_RESEARCHERS_PASSED_ON
    assert eligibility_check_tools.MAX_PROGRAMMES_PER_CALL >= MAX_PROGRAMMES_PASSED_ON
    assert fit_tools.MAX_RESULTS_PER_CALL >= MAX_PROGRAMMES_PASSED_ON + MAX_RESEARCHERS_PASSED_ON


def test_the_report_names_what_was_not_passed_on():
    tool_context = build_big_search()
    answer = get_ranked_results(tool_context)
    assert answer["status"] == "success" and answer["ranked_count"] == MAX_PROGRAMMES_PASSED_ON
    strategy = tool_context.state[STRATEGY_STATE_KEY]
    assert len(strategy["researchers"]) == MAX_RESEARCHERS_PASSED_ON
    # The two searches found 14 good programmes (1 to 8 and 11 to 16) and 10 researchers.
    # What is over the limit is named, in the order of the numbers. The 2 weak matches are counted apart.
    shortlist = tool_context.state[SHORTLIST_STATE_KEY]
    good_programmes = [str(number) for number in list(range(1, 9)) + list(range(11, 17))]
    all_researchers = [f"R{number}" for number in range(1, 11)]
    expected_not_passed_on = [number for number in good_programmes + all_researchers if number not in shortlist]
    assert [result["number"] for result in strategy["not_passed_on"]] == expected_not_passed_on
    assert len(expected_not_passed_on) == 24 - MAX_PROGRAMMES_PASSED_ON - MAX_RESEARCHERS_PASSED_ON
    assert strategy["left_out_count"] == 2

    report = tool_context.state[REPORT_STATE_KEY]
    assert f"PROGRAMMES, BEST FIRST ({MAX_PROGRAMMES_PASSED_ON})" in report
    assert f"RESEARCHERS, BEST FIRST ({MAX_RESEARCHERS_PASSED_ON})" in report
    assert f"MORE MATCHES, NOT CHECKED YET ({len(expected_not_passed_on)})" in report
    # The example names a number that is in the list. The first one here is a programme.
    assert f'Want one of these checked? Ask by its number, for example "explain number {expected_not_passed_on[0]}".' in report
    assert build_example_request("R4") == '"tell me more about R4"'
    # The block does not repeat the limit of one search. The heading and the example are enough.
    assert "One search checks at most" not in report
    details = tool_context.state["opportunity_details"]
    assert f"16. {details[PROGRAMME_IDS[15]]['name']}" in report and "R10. Made-up Researcher 10" in report
    assert "2 weaker search matches are not ranked here." in report

    # A small search leaves nothing out, and then the report has no such block.
    small_context = FakeToolContext()
    add_programmes(small_context, PROGRAMME_IDS[:3])
    get_ranked_results(small_context)
    assert "MORE MATCHES" not in small_context.state[REPORT_STATE_KEY]


def test_a_later_search_adds_to_the_shortlist():
    tool_context = build_big_search()
    first_shortlist = list(tool_context.state[SHORTLIST_STATE_KEY])
    callback_context = FakeCallbackContext(tool_context.state)

    # A new search starts. Its rounds start empty, and the shortlist is kept.
    start_search_rounds(callback_context)
    assert tool_context.state[SEARCH_ROUNDS_STATE_KEY] == {PROGRAMME: [], RESEARCHER: []}
    # It finds number 1 again, number 6 that was over the limit before, and a new programme 17.
    add_programmes(tool_context, PROGRAMME_IDS[16:17])
    add_search_round(tool_context.state, PROGRAMME, [6, 1, 17])
    update_shortlist(callback_context)
    assert tool_context.state[SHORTLIST_STATE_KEY] == first_shortlist + ["6", "17"]

    # A Discovery run that finds nothing leaves the shortlist as it is.
    start_search_rounds(callback_context)
    update_shortlist(callback_context)
    assert tool_context.state[SHORTLIST_STATE_KEY] == first_shortlist + ["6", "17"]


def test_without_a_shortlist_nothing_is_cut():
    # No Discovery agent ran in this session, for example in the checks of a single tool.
    state = {}
    assert is_on_shortlist(state, "3", "strong") and is_on_shortlist(state, "3", "not_scored")
    assert not is_on_shortlist(state, "3", "weak")
    assert is_on_shortlist(state, "R2")
    # An empty shortlist is a shortlist: Discovery ran and passed nothing on.
    state[SHORTLIST_STATE_KEY] = []
    assert not is_on_shortlist(state, "3", "strong") and not is_on_shortlist(state, "R2")


def test_a_search_that_could_not_run_is_said_plainly():
    # The programme search failed, as it does without an embedding model. Researchers were still found.
    tool_context = FakeToolContext()
    callback_context = FakeCallbackContext(tool_context.state)
    start_search_rounds(callback_context)
    note_search_problem(tool_context.state, PROGRAMME, "EMBEDDING_MODEL is not set")
    save_researchers_in_state(tool_context, build_researchers(2))
    add_search_round(tool_context.state, RESEARCHER, ["R1", "R2"])
    update_shortlist(callback_context)

    assert describe_discovery(tool_context.state) == "found 0 programmes and 2 researchers. The programme search could not run"
    get_ranked_results(tool_context)
    report = tool_context.state[REPORT_STATE_KEY]
    assert "No programme was ranked." in report
    assert "The programme search could not run in this search: EMBEDDING_MODEL is not set." in report
    assert "The researcher search could not run" not in report

    # The next search starts with no noted problem.
    start_search_rounds(callback_context)
    assert tool_context.state[SEARCH_PROBLEMS_STATE_KEY] == {}

    # The real tool notes its own failure.
    def failing_search(query, countries, degree_levels) -> dict:
        return {"status": "error", "error_message": "EMBEDDING_MODEL is not set"}

    real_search = search_tools.run_search
    search_tools.run_search = failing_search
    try:
        failed_context = FakeToolContext()
        assert search_opportunities("radio astronomy", failed_context)["status"] == "error"
    finally:
        search_tools.run_search = real_search
    assert failed_context.state[SEARCH_PROBLEMS_STATE_KEY] == {PROGRAMME: "EMBEDDING_MODEL is not set"}


def test_the_programme_search_stores_its_round():
    entries = load_opportunities()[:4]
    strengths = ["strong", "strong", "weak", "not_scored"]

    def fake_search(query, countries, degree_levels) -> dict:
        results = [
            {"entry": entry, "match_strength": strength, "unknown_filter_fields": []}
            for entry, strength in zip(entries, strengths)
        ]
        return {"status": "success", "results": results, "strong_match_count": 2}

    real_search = search_tools.run_search
    search_tools.run_search = fake_search
    try:
        tool_context = FakeToolContext()
        assert search_opportunities("radio astronomy", tool_context)["status"] == "success"
        assert search_opportunities("radio astronomy internship", tool_context)["status"] == "success"
    finally:
        search_tools.run_search = real_search
    # One round per search call, good matches only, in the order of the search.
    assert tool_context.state[SEARCH_ROUNDS_STATE_KEY][PROGRAMME] == [["1", "2", "4"], ["1", "2", "4"]]


if __name__ == "__main__":
    for test_function in [
        test_taking_turns,
        test_one_search_passes_on_a_limited_number,
        test_every_later_tool_takes_only_the_shortlist,
        test_one_call_of_each_tool_covers_a_whole_search,
        test_the_report_names_what_was_not_passed_on,
        test_a_later_search_adds_to_the_shortlist,
        test_without_a_shortlist_nothing_is_cut,
        test_a_search_that_could_not_run_is_said_plainly,
        test_the_programme_search_stores_its_round,
    ]:
        print(test_function.__name__)
        test_function()
    print("All shortlist checks passed.")
