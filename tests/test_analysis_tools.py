"""Checks for the two analysis tools. They use a made-up session state, so they need
no internet and no model.

Run it from the project folder:

    python -m tests.test_analysis_tools
"""

from google.adk.tools import FunctionTool

from research_discovery.tools.analysis_tools import (
    ANALYSIS_STATE_KEY,
    find_forbidden_content,
    ESTIMATED_DATES_CAVEAT,
    NO_POSITION_CAVEAT,
    find_missing_fields,
    get_results_to_analyse,
    save_analyses,
)
from research_discovery.tools.openalex_tools import (
    NUMBERED_RESEARCHER_IDS_STATE_KEY,
    RESEARCHER_DETAILS_STATE_KEY,
)
from research_discovery.tools.search_tools import DETAILS_STATE_KEY, NUMBERED_IDS_STATE_KEY

GOOD_SUMMARY = "A summer research programme in which students work on a radio astronomy project with a supervisor."
GOOD_SUITED_FOR = "Suits a master's student in astronomy or physics."


class FakeToolContext:
    """Stands in for ADK's tool context. The tools only use its state dict."""

    def __init__(self, state: dict):
        self.state = state


def build_programme(number: int, match_strength: str, **changes) -> dict:
    """Builds a stored programme record the way the search tool saves it."""
    programme = {
        "id": f"programme-{number}",
        "number": number,
        "name": f"Programme {number}",
        "university": "Sample Institute",
        "country": "Netherlands",
        "topic": "Radio astronomy research projects for students.",
        "research_group": None,
        "professor": None,
        "recent_work": None,
        "degree_level": ["bachelor", "master"],
        "required_skills": ["Programming"],
        "funding": "A monthly stipend.",
        "duration": "10 weeks",
        "work_mode": "on-site",
        "accepts_international": True,
        "visa_support": "Help with the visa is offered.",
        "nationality_limits": None,
        "opening_status": "open",
        "status_reason": "The application deadline has not passed.",
        "application_deadline": "2027-01-24",
        "deadline_status": "confirmed",
        "deadline_cycle": 2027,
        "official_link": f"https://example.org/programme-{number}",
        "notes": "Housing is arranged by the institute.",
        "match_strength": match_strength,
    }
    programme.update(changes)
    return programme


def build_state() -> dict:
    """Three programmes (two strong, one weak) and one researcher."""
    programmes = [
        build_programme(1, "strong"),
        build_programme(2, "weak"),
        build_programme(3, "strong", funding=None, visa_support=None, required_skills=[]),
    ]
    researcher = {
        "number": "R1",
        "name": "Sample Researcher",
        "institutions": ["Sample University (NL)"],
        "research_topics": ["Radio Astronomy Observations and Technology"],
        "recent_topic_works": 12,
        "works_count": 200,
        "cited_by_count": 5000,
        "recent_works": [{"title": "A survey of radio galaxies", "year": 2026, "link": "https://doi.org/x"}],
        "orcid": None,
        "profile_link": "https://openalex.org/A1",
    }
    return {
        NUMBERED_IDS_STATE_KEY: [programme["id"] for programme in programmes],
        DETAILS_STATE_KEY: {programme["id"]: programme for programme in programmes},
        NUMBERED_RESEARCHER_IDS_STATE_KEY: ["A1"],
        RESEARCHER_DETAILS_STATE_KEY: {"A1": researcher},
    }


def build_analysis(number: str, **changes) -> dict:
    analysis = {"number": number, "summary": GOOD_SUMMARY, "suited_for": GOOD_SUITED_FOR, "caveats": []}
    analysis.update(changes)
    return analysis


def test_what_the_model_sees():
    schema = FunctionTool(get_results_to_analyse)._get_declaration().parameters_json_schema or {}
    assert sorted(schema.get("properties", {})) == ["numbers"] and not schema.get("required")
    save_schema = FunctionTool(save_analyses)._get_declaration().parameters_json_schema or {}
    assert sorted(save_schema.get("properties", {})) == ["analyses"]
    assert save_schema.get("required") == ["analyses"]


def test_missing_fields_come_from_code():
    assert find_missing_fields(build_programme(1, "strong")) == []
    incomplete = build_programme(3, "strong", funding=None, visa_support="", required_skills=[])
    assert find_missing_fields(incomplete) == ["funding", "required skills", "visa support"]
    # False is an answer, not a missing value.
    assert find_missing_fields(build_programme(4, "strong", accepts_international=False)) == []


def test_results_to_analyse():
    tool_context = FakeToolContext(build_state())
    answer = get_results_to_analyse(tool_context)
    assert answer["status"] == "success" and answer["note"] is None
    # The weak programme is left out. The researcher comes after the programmes.
    assert [result["number"] for result in answer["results"]] == ["1", "3", "R1"]
    assert answer["weak_matches_skipped"] == 1

    first_programme = answer["results"][0]
    assert first_programme["kind"] == "programme" and first_programme["missing_fields"] == []
    # Links and ids never reach the model. Empty fields are left out, not shown as null.
    assert "official_link" not in first_programme and "id" not in first_programme
    assert "professor" not in first_programme
    assert answer["results"][1]["missing_fields"] == ["funding", "required skills", "visa support"]
    assert "funding" not in answer["results"][1]

    researcher = answer["results"][2]
    assert researcher["kind"] == "researcher"
    assert researcher["recent_work_titles"] == ["A survey of radio galaxies (2026)"]
    assert "profile_link" not in researcher


def test_asking_for_specific_numbers():
    tool_context = FakeToolContext(build_state())
    # A weak match is returned when the student asks for it by number.
    answer = get_results_to_analyse(tool_context, numbers=["2", "r1", "9", "R4", "seven"])
    assert [result["number"] for result in answer["results"]] == ["2", "R1"]
    assert answer["unknown_numbers"] == ["9", "R4", "seven"]


def test_nothing_to_analyse():
    answer = get_results_to_analyse(FakeToolContext({}))
    assert answer["results"] == [] and "nothing to assess" in answer["note"]

    only_weak = build_state()
    only_weak[DETAILS_STATE_KEY]["programme-1"]["match_strength"] = "weak"
    only_weak[DETAILS_STATE_KEY]["programme-3"]["match_strength"] = "weak"
    only_weak[NUMBERED_RESEARCHER_IDS_STATE_KEY] = []
    answer = get_results_to_analyse(FakeToolContext(only_weak))
    assert answer["results"] == [] and answer["weak_matches_skipped"] == 3


def test_saving_and_what_is_still_waiting():
    tool_context = FakeToolContext(build_state())
    get_results_to_analyse(tool_context)
    answer = save_analyses([build_analysis("1", caveats=["Housing is arranged, but check the dates."])], tool_context)
    assert answer == {"status": "success", "saved": ["1"], "rejected": [], "still_waiting": ["3", "R1"]}

    saved = tool_context.state[ANALYSIS_STATE_KEY]["1"]
    assert saved["kind"] == "programme" and saved["summary"] == GOOD_SUMMARY
    assert saved["caveats"] == ["Housing is arranged, but check the dates."]
    assert saved["standard_caveats"] == [], "a confirmed deadline needs no standard caveat"

    # The missing fields are added by code, whatever the agent wrote.
    answer = save_analyses([build_analysis(3, missing_fields=["nothing"]), build_analysis("r1")], tool_context)
    assert answer["saved"] == ["3", "R1"] and answer["still_waiting"] == []
    assert tool_context.state[ANALYSIS_STATE_KEY]["3"]["missing_fields"] == ["funding", "required skills", "visa support"]
    assert tool_context.state[ANALYSIS_STATE_KEY]["R1"]["missing_fields"] == []
    # A researcher always gets the note that no position is advertised.
    assert tool_context.state[ANALYSIS_STATE_KEY]["R1"]["standard_caveats"] == [NO_POSITION_CAVEAT]

    # An analysed result is not handed out again.
    assert get_results_to_analyse(tool_context)["results"] == []


def test_estimated_dates_get_their_caveat_from_code():
    state = build_state()
    state[DETAILS_STATE_KEY]["programme-1"]["deadline_status"] = "estimated"
    tool_context = FakeToolContext(state)
    save_analyses([build_analysis("1")], tool_context)
    assert tool_context.state[ANALYSIS_STATE_KEY]["1"]["standard_caveats"] == [ESTIMATED_DATES_CAVEAT]


def test_only_asked_numbers_count_as_waiting():
    # The student asked about one result, so the others are not reported as waiting.
    tool_context = FakeToolContext(build_state())
    get_results_to_analyse(tool_context, numbers=["2"])
    answer = save_analyses([build_analysis("2")], tool_context)
    assert answer["saved"] == ["2"] and answer["still_waiting"] == []


def test_rejected_assessments():
    tool_context = FakeToolContext(build_state())
    answer = save_analyses(
        [
            build_analysis("7"),
            build_analysis("1", summary="Too short."),
            build_analysis("3", summary=GOOD_SUMMARY + " See https://example.org for details."),
            build_analysis("R1", caveats=["one", "two", "three", "four"]),
            "not an object",
        ],
        tool_context,
    )
    assert answer["saved"] == []
    reasons = {str(item["number"]): item["reason"] for item in answer["rejected"]}
    print(f"  reasons: {reasons}")
    assert reasons["7"] == "No result has this number."
    assert "too short" in reasons["1"]
    assert "contains a link" in reasons["3"]
    assert "at most 3" in reasons["R1"]
    assert reasons["None"] == "Each item must be an object."
    assert tool_context.state[ANALYSIS_STATE_KEY] == {}
    assert save_analyses([], tool_context)["status"] == "error"


def test_facts_that_must_not_be_written():
    assert find_forbidden_content("See www.example.org") == "a link"
    assert find_forbidden_content("Apply by 2027-01-24.") == "a date"
    assert find_forbidden_content("The deadline is 24 January.") == "a date"
    assert find_forbidden_content("The stipend is 1200 EUR per month.") == "a money amount"
    assert find_forbidden_content("Paid 900 euros.") == "a money amount"
    # Plain numbers and durations are fine.
    assert find_forbidden_content("A 10 week programme for students with 6 semesters of study.") is None
    assert find_forbidden_content("The deadline is estimated from the last round.") is None


if __name__ == "__main__":
    for test_function in [
        test_what_the_model_sees,
        test_missing_fields_come_from_code,
        test_results_to_analyse,
        test_asking_for_specific_numbers,
        test_nothing_to_analyse,
        test_saving_and_what_is_still_waiting,
        test_estimated_dates_get_their_caveat_from_code,
        test_only_asked_numbers_count_as_waiting,
        test_rejected_assessments,
        test_facts_that_must_not_be_written,
    ]:
        print(test_function.__name__)
        test_function()
    print("All analysis tool checks passed.")
