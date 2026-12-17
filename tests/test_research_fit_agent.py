"""Checks for the Research Fit agent. They call the real model and the real reranker (VPN needed).

Run it from the project folder (takes about two minutes):

    python -m tests.test_research_fit_agent
    python -m tests.test_research_fit_agent --show     # also print every answer

The session state is filled with real programme records, two made-up researchers
and a saved profile. Then the agent runs on that state.
"""

import asyncio
import logging
import re
import sys

from google.adk.runners import InMemoryRunner

from research_discovery.agents.research_fit import build_research_fit_agent
from research_discovery.config import load_settings
from research_discovery.tools.eligibility_check_tools import normalise_for_comparison
from research_discovery.tools.fit_tools import FIT_STATE_KEY, PROFILE_QUOTE_FIELDS, join_fields
from research_discovery.tools.profile_tools import read_profile
from tests.test_analysis_agent import APP_NAME, names_of_calls, run_analysis
from tests.test_fit_tools import build_fit_context

GET_TOOL = "get_results_to_fit"
SAVE_TOOL = "save_fits"
MAX_SAVE_CALLS = 3
GRADE = re.compile(r"\d+\s*%|\bout of (5|10|100)\b|\d\s*/\s*(5|10)\b")

ASTRONOMY_PROGRAMMES = [
    "astron-jive-summer-research", "eso-summer-research", "leaps-leiden-esa-summer",
    "helsinki-cs-summer-internships", "biozentrum-research-summer",
]
ASTRONOMY_STUDENT = {
    "degree_level": "master", "field": "astronomy", "interests": "radio astronomy and pulsars",
    "skills_and_projects": "Python, a course project on pulsar timing",
}
COMPUTING_PROGRAMMES = [
    "helsinki-cs-summer-internships", "eth-ssrf", "astron-jive-summer-research", "biozentrum-research-summer",
]
COMPUTING_STUDENT = {
    "degree_level": "bachelor", "field": "computer science",
    "interests": "machine learning and neural networks", "skills_and_projects": "PyTorch, a small image classification project",
}


def find_first_answer(run: dict) -> dict:
    return next(answer["answer"] for answer in run["tool_answers"] if answer["name"] == GET_TOOL)


def check_common_rules(run: dict) -> dict:
    """The rules every full run must keep. Returns the saved results."""
    call_names = names_of_calls(run)
    assert call_names and call_names[0] == GET_TOOL, f"the first call was not {GET_TOOL}: {call_names}"
    assert SAVE_TOOL in call_names and call_names.count(SAVE_TOOL) <= MAX_SAVE_CALLS, call_names
    assert set(call_names) <= {GET_TOOL, SAVE_TOOL}, call_names

    first_answer = find_first_answer(run)
    handed_out = [item["number"] for item in first_answer["programmes"] + first_answer["researchers"]]
    saved = run["state"].get(FIT_STATE_KEY, {})
    assert sorted(saved) == sorted(handed_out), f"saved {sorted(saved)}, handed out {sorted(handed_out)}"

    # Every saved match must quote the profile. The tool enforces it; this checks it independently.
    profile_text = join_fields(read_profile(run["state"]), PROFILE_QUOTE_FIELDS)
    for number, result in saved.items():
        for match in result["matches"]:
            assert normalise_for_comparison(match["student_words"]) in profile_text, f"{number}: {match}"
        quotes_an_interest = any(match["profile_field"] == "interests" for match in result["matches"])
        expected_level = "weak" if not result["matches"] or result["has_connection"] is False else (
            "strong" if quotes_an_interest else "partial"
        )
        assert result["fit_level"] == expected_level, f"{number}: {result['fit_level']} with {result['matches']}"

    answer_text = run["final_text"]
    assert "think>" not in answer_text and "**" not in answer_text
    first_line = answer_text.strip().split("\n", 1)[0]
    assert first_line == "Fit checked for: " + find_first_answer(run)["checked_for"], first_line
    for note in find_first_answer(run)["notes"]:
        assert note in answer_text, f"a note for the student is missing: {note}"
    assert "http" not in answer_text, "the fit answer must hold no links"
    assert not GRADE.search(answer_text), f"a percentage or grade was written: {GRADE.search(answer_text).group()}"
    for number, result in saved.items():
        assert result["name"] in answer_text, f"number {number} is missing from the answer"
        block = answer_text.split(result["name"], 1)[1].split("\n\n", 1)[0]
        fit_line = f"Fit: {result['fit_level']}"
        if result["fit_rank"] is not None:
            fit_line += f", rank {result['fit_rank']} of {result['ranked_among']}"
        assert fit_line in block, f"number {number}: expected '{fit_line}' in: {block[:160]}"
        if result["level_note"]:
            assert result["level_note"] in block, f"number {number}: the level note is missing"

    # Programmes are listed best match first.
    programmes = sorted((result for result in saved.values() if result["kind"] == "programme"), key=lambda result: result["fit_rank"])
    positions = [answer_text.index(result["name"]) for result in programmes]
    assert positions == sorted(positions), "the programmes are not listed in the order of their rank"
    return saved


def describe(saved: dict) -> str:
    return ", ".join(
        f"{number}: {result['fit_level']} r{result['fit_rank']} ({len(result['matches'])}m)" for number, result in sorted(saved.items())
    )


def check_astronomy_student(run: dict) -> None:
    saved = check_common_rules(run)
    assert sorted(saved) == ["1", "2", "3", "4", "5", "R1", "R2"]
    # The radio astronomy programme works on what the student named as an interest.
    assert saved["1"]["fit_level"] == "strong" and saved["1"]["fit_rank"] <= 2, describe(saved)
    # The computer science internship does not, whatever skill is quoted.
    assert saved["4"]["fit_level"] in ("weak", "partial"), describe(saved)
    assert saved["5"]["fit_level"] == "weak", f"a life science programme is not a match: {saved['5']}"
    assert saved["5"]["fit_rank"] >= 4, describe(saved)
    assert saved["R1"]["fit_level"] == "strong" and saved["R1"]["fit_rank"] == 1
    assert saved["R2"]["fit_level"] == "weak", f"a marine biologist is not a match: {saved['R2']}"
    assert "Programmes, best match first" in run["final_text"] and "Researchers, best match first" in run["final_text"]


def check_computing_student(run: dict) -> None:
    saved = check_common_rules(run)
    assert sorted(saved) == ["1", "2", "3", "4"]
    assert saved["1"]["fit_level"] == "strong", describe(saved)
    assert saved["4"]["fit_level"] == "weak", f"a life science programme is not a match: {saved['4']}"
    # The radio astronomy programme accepts computer scientists but does no machine learning.
    assert saved["3"]["fit_level"] in ("partial", "weak"), describe(saved)
    # The radio astronomy programme is for master students only. Code reports it, whatever the fit.
    assert saved["3"]["degree_level_fit"] == "does_not_match" and saved["3"]["level_note"]
    assert saved["1"]["degree_level_fit"] in ("matches", "not_stated")
    assert "Researchers, best match first" not in run["final_text"]


def check_thin_profile(run: dict) -> None:
    saved = check_common_rules(run)
    # Only a field is known, so no result can be a strong fit.
    assert all(result["fit_level"] in ("partial", "weak") for result in saved.values()), describe(saved)
    assert "less reliable" in run["final_text"], "the thin profile was not mentioned"
    assert "Say this to the student" not in run["final_text"]


def check_empty_profile(run: dict) -> None:
    assert names_of_calls(run) == [GET_TOOL], names_of_calls(run)
    assert FIT_STATE_KEY not in run["state"]
    lowered = run["final_text"].lower()
    assert "think>" not in lowered and "fit:" not in lowered
    assert "field" in lowered or "interest" in lowered, f"the agent did not ask for the field or interests: {run['final_text']}"


def check_one_by_number(run: dict) -> None:
    first_call = run["tool_calls"][0]
    assert [str(number) for number in first_call["arguments"].get("numbers", [])] == ["3"], first_call
    saved = check_common_rules(run)
    assert sorted(saved) == ["3"] and saved["3"]["ranked_among"] == 5


CASES = [
    ("astronomy student, five programmes and two researchers",
     lambda: build_fit_context(ASTRONOMY_PROGRAMMES, with_researchers=True, **ASTRONOMY_STUDENT).state,
     "How well do these fit me?", check_astronomy_student),
    ("computing student, one programme for another degree level",
     lambda: build_fit_context(COMPUTING_PROGRAMMES, **COMPUTING_STUDENT).state,
     "Which of these match my background?", check_computing_student),
    ("profile that says very little",
     lambda: build_fit_context(ASTRONOMY_PROGRAMMES[:3], field="physics").state,
     "How well do these fit me?", check_thin_profile),
    ("profile without field and interests",
     lambda: build_fit_context(ASTRONOMY_PROGRAMMES[:2], nationalities=["Nepal"]).state,
     "How well do these fit me?", check_empty_profile),
    ("one programme asked by number",
     lambda: build_fit_context(ASTRONOMY_PROGRAMMES, **ASTRONOMY_STUDENT).state,
     "How well does number 3 fit me?", check_one_by_number),
]


def print_run(run: dict) -> None:
    for call in run["tool_calls"]:
        print(f"  call: {call['name']}({str(call['arguments'])[:1600]})")
    print("  " + run["final_text"].strip().replace("\n", "\n  "))


async def run_all_cases(show_answers: bool) -> int:
    """Runs every case and returns how many failed."""
    runner = InMemoryRunner(agent=build_research_fit_agent(load_settings()), app_name=APP_NAME)
    failed_count = 0
    for position, (case_name, build_state, message, check_function) in enumerate(CASES, start=1):
        run = await run_analysis(runner, f"fit_case_{position}", build_state(), message)
        print(f"\n{case_name}")
        print("  " + describe(run["state"].get(FIT_STATE_KEY, {})))
        try:
            check_function(run)
            print("  passed")
        except AssertionError as failed_check:
            failed_count += 1
            print(f"  FAILED: {failed_check}")
            print_run(run)
            continue
        if show_answers:
            print_run(run)
    return failed_count


if __name__ == "__main__":
    logging.getLogger("google_adk").setLevel(logging.ERROR)
    failed_cases = asyncio.run(run_all_cases("--show" in sys.argv))
    if failed_cases:
        print(f"\n{failed_cases} of {len(CASES)} fit cases failed.")
        sys.exit(1)
    print("\nAll Research Fit agent checks passed.")
