"""Checks for the two Research Fit tools. The reranker is replaced by a stand-in, so
no internet and no model is needed. The programme records are real.

Run it from the project folder:

    python -m tests.test_fit_tools
"""

from google.adk.tools import FunctionTool

from research_discovery.tools import fit_tools
from research_discovery.tools.fit_tools import (
    FIT_PENDING_STATE_KEY,
    FIT_STATE_KEY,
    build_student_text,
    decide_fit_level,
    find_degree_level_fit,
    find_match_source,
    get_results_to_fit,
    save_fits,
)
from research_discovery.tools.openalex_tools import save_researchers_in_state
from research_discovery.tools.profile_tools import EMPTY_PROFILE, save_student_profile
from tests.test_eligibility_check_tools import add_programmes, build_context

GOOD_EXPLANATION = "Your interest in radio astronomy is what this programme works on."
PROGRAMMES = ["astron-jive-summer-research", "eso-summer-research", "helsinki-cs-summer-internships"]
ASTRONOMY_STUDENT = {
    "degree_level": "master",
    "field": "astronomy",
    "interests": "radio astronomy and pulsars",
    "skills_and_projects": "Python, a course project on pulsar timing",
}
RESEARCHERS = [
    {
        "name": "Made-up Researcher One",
        "institutions": ["Made-up Institute"],
        "research_topics": ["Pulsars and Gravitational Waves Research", "Radio Astronomy Observations and Technology"],
        "recent_topic_works": 12,
        "recent_works": [{"title": "Timing of millisecond pulsars with LOFAR", "year": 2025}],
        "profile_link": "https://openalex.org/A1000000001",
    },
    {
        "name": "Made-up Researcher Two",
        "institutions": ["Made-up University"],
        "research_topics": ["Marine Biology and Ecology"],
        "recent_topic_works": 9,
        "recent_works": [{"title": "Seasonal plankton blooms in the Baltic Sea", "year": 2024}],
        "profile_link": "https://openalex.org/A1000000002",
    },
]


def fake_rerank(question: str, texts: list, settings: dict) -> dict:
    """Stands in for the reranker: a text scores higher the more often it mentions astronomy words."""
    def score(text: str) -> float:
        lowered = text.lower()
        return 0.1 * lowered.count("astronom") + 0.1 * lowered.count("pulsar")
    return {"status": "success", "scores": [score(text) for text in texts]}


def failing_rerank(question: str, texts: list, settings: dict) -> dict:
    return {"status": "error", "error_message": "RERANKER_MODEL is not set"}


def with_reranker(stand_in, function):
    """Runs the function while the reranker is replaced by the stand-in."""
    real_rerank = fit_tools.rerank_texts
    fit_tools.rerank_texts = stand_in
    try:
        return function()
    finally:
        fit_tools.rerank_texts = real_rerank


def build_fit_context(programme_ids: list, with_researchers: bool = False, **profile_fields):
    tool_context = build_context(programme_ids, **profile_fields)
    if with_researchers:
        save_researchers_in_state(tool_context, [dict(researcher) for researcher in RESEARCHERS])
    return tool_context


def test_what_the_model_sees():
    schema = FunctionTool(get_results_to_fit)._get_declaration().parameters_json_schema or {}
    assert sorted(schema.get("properties", {})) == ["numbers"] and not schema.get("required")
    save_schema = FunctionTool(save_fits)._get_declaration().parameters_json_schema
    assert sorted(save_schema["properties"]) == ["fits"]


def test_student_text_holds_only_what_the_profile_says():
    assert build_student_text({**EMPTY_PROFILE, **ASTRONOMY_STUDENT}) == (
        "A master student in astronomy. Research interests: radio astronomy and pulsars. "
        "Skills and projects: Python, a course project on pulsar timing."
    )
    assert build_student_text({**EMPTY_PROFILE, "interests": "machine learning"}) == "A student. Research interests: machine learning."


def test_degree_level_fit():
    master = {**EMPTY_PROFILE, "degree_level": "master"}
    assert find_degree_level_fit(master, {"degree_level": ["bachelor", "master"]}) == "matches"
    assert find_degree_level_fit(master, {"degree_level": ["bachelor"]}) == "does_not_match"
    assert find_degree_level_fit(master, {"degree_level": []}) == "not_stated"
    assert find_degree_level_fit(EMPTY_PROFILE, {"degree_level": ["bachelor"]}) == "unknown"


def test_fit_levels():
    # A match on a research interest makes a strong fit, however many matches there are.
    assert decide_fit_level(["interests"], True) == "strong"
    assert decide_fit_level(["field", "interests", "skills_and_projects"], True) == "strong"
    # Field or skills alone make a partial fit, however many matches there are.
    assert decide_fit_level(["field"], True) == "partial"
    assert decide_fit_level(["field", "skills_and_projects"], True) == "partial"
    assert decide_fit_level([], True) == "weak"
    # No link found by the reranker: weak, whatever was written as a match.
    assert decide_fit_level(["interests", "field"], False) == "weak"
    # Without a ranking the matches alone decide.
    assert decide_fit_level(["interests"], None) == "strong" and decide_fit_level([], None) == "weak"


def test_where_a_quote_comes_from():
    profile = {**EMPTY_PROFILE, **ASTRONOMY_STUDENT}
    assert find_match_source("radio astronomy", profile) == "interests"
    assert find_match_source("Pulsars", profile) == "interests"
    assert find_match_source("python", profile) == "skills_and_projects"
    # "astronomy" is the field and also part of the interest. It counts as the field.
    assert find_match_source("astronomy", profile) == "field"
    # "pulsar timing" is in the project text, so it counts as a skill, not as an interest.
    assert find_match_source("pulsar timing", profile) == "skills_and_projects"
    assert find_match_source("signal processing", profile) is None


def test_incomplete_profile():
    tool_context = build_fit_context(PROGRAMMES, nationalities=["Nepal"])
    answer = with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    assert answer["status"] == "error" and answer["missing"] == ["field of study or research interests"]


def test_ranking_and_records():
    tool_context = build_fit_context(PROGRAMMES, with_researchers=True, **ASTRONOMY_STUDENT)
    answer = with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    assert answer["status"] == "success" and answer["notes"] == [] and answer["not_found"] == []
    assert answer["student"] == ASTRONOMY_STUDENT
    assert answer["checked_for"] == (
        "degree level: master; field: astronomy; interests: radio astronomy and pulsars; "
        "skills and projects: Python, a course project on pulsar timing"
    )

    programmes = answer["programmes"]
    assert [programme["fit_rank"] for programme in programmes] == [1, 2, 3], "programmes must come best first"
    assert all(programme["ranked_among"] == 3 for programme in programmes)
    by_number = {programme["number"]: programme for programme in programmes}
    # The computer science internship mentions no astronomy word, so no connection is found.
    assert by_number["3"]["fit_rank"] == 3 and by_number["3"]["has_connection"] is False
    assert by_number["1"]["has_connection"] is True and by_number["1"]["degree_level_fit"] == "matches"
    assert "topic" in by_number["1"]["record"] and "official_link" not in by_number["1"]["record"]
    assert "relevance_score" not in str(answer), "the raw score must never reach the model"

    # Researchers are ranked among themselves.
    researchers = answer["researchers"]
    assert [(researcher["number"], researcher["fit_rank"]) for researcher in researchers] == [("R1", 1), ("R2", 2)]
    assert researchers[1]["has_connection"] is False and researchers[0]["ranked_among"] == 2
    assert "degree_level_fit" not in researchers[0]
    assert researchers[0]["record"]["recent_work_titles"] == ["Timing of millisecond pulsars with LOFAR"]
    assert sorted(tool_context.state[FIT_PENDING_STATE_KEY]) == ["1", "2", "3", "R1", "R2"]


def test_saving_and_levels():
    tool_context = build_fit_context(PROGRAMMES, with_researchers=True, **ASTRONOMY_STUDENT)
    with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    answer = save_fits(
        [
            {
                "number": "1",
                "matches": [
                    {"student_words": "radio astronomy", "record_words": "Radio astronomy research"},
                    # Capitals and spacing may differ from the source.
                    {"student_words": "PYTHON", "record_words": "astronomy, physics,  computer science"},
                ],
                "missing": [],
                "explanation": GOOD_EXPLANATION,
            },
            {
                "number": "2",
                "matches": [{"student_words": "astronomy", "record_words": "ESO"}],
                "missing": ["The record does not say which research topics are offered."],
                "explanation": GOOD_EXPLANATION,
            },
            # Matches were written, but the reranker found no connection: the level stays weak.
            {
                "number": "3",
                "matches": [{"student_words": "Python", "record_words": "computer science"}],
                "explanation": GOOD_EXPLANATION,
            },
            {
                "number": "r1",
                "matches": [
                    {"student_words": "pulsars", "record_words": "Pulsars and Gravitational Waves Research"},
                    {"student_words": "pulsar timing", "record_words": "Timing of millisecond pulsars"},
                    # The field next to an interest that contains the same word: both are accepted.
                    {"student_words": "astronomy", "record_words": "Radio Astronomy Observations"},
                ],
                "explanation": GOOD_EXPLANATION,
            },
            {"number": "R2", "matches": [], "missing": ["Nothing links marine biology with the profile."], "explanation": GOOD_EXPLANATION},
        ],
        tool_context,
    )
    assert answer["rejected"] == [], answer["rejected"]
    levels = {item["number"]: item["fit_level"] for item in answer["saved"]}
    # 1 quotes an interest. 2 quotes only the field. 3 has no connection. R1 quotes an interest.
    assert levels == {"1": "strong", "2": "partial", "3": "weak", "R1": "strong", "R2": "weak"}, levels
    assert answer["still_waiting"] == []


def test_rejected_fits():
    tool_context = build_fit_context(PROGRAMMES, **ASTRONOMY_STUDENT)
    with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))

    def reason_for(fit: dict) -> str:
        answer = save_fits([{"explanation": GOOD_EXPLANATION, **fit}], tool_context)
        assert answer["saved"] == [], f"this fit must be rejected: {fit}"
        return answer["rejected"][0]["reason"]

    good_match = {"student_words": "radio astronomy", "record_words": "Radio astronomy research"}
    assert "not handed out" in reason_for({"number": "9", "matches": []})
    # A skill the student never stated.
    reason = reason_for({"number": "1", "matches": [{"student_words": "signal processing", "record_words": "Radio astronomy research"}]})
    assert "was not found in the student's profile" in reason
    # Words that are not in the record.
    reason = reason_for({"number": "1", "matches": [{"student_words": "pulsars", "record_words": "pulsar timing arrays"}]})
    assert "was not found in the record of this result" in reason
    # The same student words used twice.
    reason = reason_for({"number": "1", "matches": [good_match, {"student_words": "Radio  Astronomy", "record_words": "LOFAR"}]})
    assert "Each match needs its own" in reason
    assert "too short" in reason_for({"number": "1", "matches": [{"student_words": "a", "record_words": "LOFAR"}]})
    assert "at most 4" in reason_for({"number": "1", "matches": [good_match] * 5})
    assert "at most 3" in reason_for({"number": "1", "matches": [good_match], "missing": ["one item"] * 4})
    assert "contains a link" in reason_for({"number": "1", "matches": [good_match], "explanation": GOOD_EXPLANATION + " See https://example.org."})
    assert FIT_STATE_KEY in tool_context.state and tool_context.state[FIT_STATE_KEY] == {}

    # A correct fit is saved, with the quotes and the facts worked out by code.
    answer = save_fits(
        [{
            "number": "1",
            "matches": [good_match, {"student_words": "Python", "record_words": "computer science"}],
            "missing": ["The record asks for a referee at the home university."],
            "explanation": GOOD_EXPLANATION,
        }],
        tool_context,
    )
    assert answer["saved"] == [{"number": "1", "name": "ASTRON/JIVE Summer Research Programme", "fit_level": "strong", "fit_rank": 1, "ranked_among": 3}]
    assert answer["still_waiting"] == ["2", "3"]
    stored = tool_context.state[FIT_STATE_KEY]["1"]
    assert stored["matches"][0] == {**good_match, "profile_field": "interests"} and stored["degree_level_fit"] == "matches"
    assert stored["matches"][1]["profile_field"] == "skills_and_projects"
    assert stored["profile_basis"] == ASTRONOMY_STUDENT and len(stored["missing"]) == 1


def test_degree_level_note():
    tool_context = build_fit_context(["astron-jive-summer-research"], degree_level="bachelor", interests="radio astronomy and pulsars")
    answer = with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    assert answer["programmes"][0]["degree_level_fit"] == "does_not_match"
    saved = save_fits(
        [{"number": "1", "matches": [{"student_words": "radio astronomy", "record_words": "Radio astronomy research"}], "explanation": GOOD_EXPLANATION}],
        tool_context,
    )["saved"][0]
    assert saved["level_note"] == "The programme is for master students, and the profile says bachelor."
    # The level mismatch is reported next to the fit. It does not change the fit level.
    assert saved["fit_level"] == "strong"


def test_which_results_are_handed_out():
    tool_context = build_fit_context(PROGRAMMES[:2], **ASTRONOMY_STUDENT)
    add_programmes(tool_context, ["helsinki-cs-summer-internships"], match_strength="weak")
    answer = with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    assert sorted(programme["number"] for programme in answer["programmes"]) == ["1", "2"], "the weak match must be left out"

    match = {"student_words": "radio astronomy", "record_words": "Radio astronomy research"}
    save_fits([{"number": "1", "matches": [match], "explanation": GOOD_EXPLANATION}], tool_context)
    answer = with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    assert [programme["number"] for programme in answer["programmes"]] == ["2"]

    # A weak match can be asked for by number, and is then ranked together with the others.
    answer = with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context, numbers=["3", "r7", "44"]))
    assert [programme["number"] for programme in answer["programmes"]] == ["3"]
    assert answer["programmes"][0]["ranked_among"] == 3 and answer["not_found"] == ["R7", "44"]

    # When the profile changes, the old result no longer counts.
    save_student_profile(tool_context, interests="machine learning for galaxy surveys")
    answer = with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    assert sorted(programme["number"] for programme in answer["programmes"]) == ["1", "2"]


def test_without_a_reranker_and_with_a_thin_profile():
    tool_context = build_fit_context(PROGRAMMES[:2], field="physics")
    answer = with_reranker(failing_rerank, lambda: get_results_to_fit(tool_context))
    # A missing reranker switches the ranking off. It is not an error.
    assert answer["status"] == "success" and len(answer["notes"]) == 2
    assert "ranking is not available" in answer["notes"][0] and "says very little" in answer["notes"][1]
    assert answer["checked_for"] == "field: physics"
    assert all(programme["fit_rank"] is None and programme["has_connection"] is None for programme in answer["programmes"])
    saved = save_fits(
        [{"number": "1", "matches": [{"student_words": "physics", "record_words": "astronomy, physics"}], "explanation": GOOD_EXPLANATION}],
        tool_context,
    )["saved"][0]
    assert saved["fit_level"] == "partial" and saved["fit_rank"] is None

    assert with_reranker(fake_rerank, lambda: get_results_to_fit(build_fit_context([], field="physics")))["notes"]


if __name__ == "__main__":
    for test_function in [
        test_what_the_model_sees,
        test_student_text_holds_only_what_the_profile_says,
        test_degree_level_fit,
        test_fit_levels,
        test_where_a_quote_comes_from,
        test_incomplete_profile,
        test_ranking_and_records,
        test_saving_and_levels,
        test_rejected_fits,
        test_degree_level_note,
        test_which_results_are_handed_out,
        test_without_a_reranker_and_with_a_thin_profile,
    ]:
        print(test_function.__name__)
        test_function()
    print("All fit tool checks passed.")
