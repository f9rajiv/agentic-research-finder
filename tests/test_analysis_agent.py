"""Checks for the Analysis agent. They call the real model, so the VPN must be on.

Run it from the project folder (takes a few minutes):

    python -m tests.test_analysis_agent
    python -m tests.test_analysis_agent --show     # also print every saved assessment

The session state is filled by the real search tools first, the same way the
Discovery agent fills it. Then the Analysis agent runs on that state.
"""

import asyncio
import json
import logging
import sys

from google.adk.runners import InMemoryRunner

from research_discovery.agents.analysis import build_analysis_agent
from research_discovery.config import load_settings
from research_discovery.tools.analysis_tools import (
    ANALYSIS_STATE_KEY,
    ESTIMATED_DATES_CAVEAT,
    MATCHES_WORTH_ANALYSING,
    NO_POSITION_CAVEAT,
    check_analysis,
    find_missing_fields,
)
from research_discovery.tools.openalex_tools import NUMBERED_RESEARCHER_IDS_STATE_KEY, find_researchers
from research_discovery.tools.search_tools import DETAILS_STATE_KEY, search_opportunities

APP_NAME = "analysis_check"
USER_ID = "check_user"
GET_TOOL = "get_results_to_analyse"
SAVE_TOOL = "save_analyses"
MAX_SAVE_CALLS = 3


class FakeToolContext:
    """Stands in for ADK's tool context while the state is filled."""

    def __init__(self):
        self.state = {}


def build_state_after_discovery(query: str, countries: list[str] | None, researcher_topic: str | None) -> dict:
    """Runs the real search tools and returns the session state they leave behind."""
    tool_context = FakeToolContext()
    search_answer = search_opportunities(query, tool_context, countries=countries)
    assert search_answer["status"] == "success", search_answer
    if researcher_topic:
        researcher_answer = find_researchers(researcher_topic, tool_context, countries=countries)
        assert researcher_answer["status"] == "success", researcher_answer
    return tool_context.state


async def run_analysis(runner: InMemoryRunner, session_id: str, state: dict, message: str) -> dict:
    """Runs the Analysis agent on a session that already holds this state."""
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state=state
    )
    events = await runner.run_debug(message, user_id=USER_ID, session_id=session_id, quiet=True)

    tool_calls = []
    tool_answers = []
    final_text = ""
    for event in events:
        for function_call in event.get_function_calls():
            tool_calls.append({"name": function_call.name, "arguments": dict(function_call.args)})
        for function_response in event.get_function_responses():
            tool_answers.append({"name": function_response.name, "answer": function_response.response})
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text or "" for part in event.content.parts)

    session = await runner.session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id)
    return {
        "tool_calls": tool_calls,
        "tool_answers": tool_answers,
        "final_text": final_text,
        "state": dict(session.state),
    }


def names_of_calls(run: dict) -> list[str]:
    return [call["name"] for call in run["tool_calls"]]


def find_expected_numbers(state: dict) -> list[str]:
    """Returns the numbers that must get an assessment: strong programmes and all researchers."""
    numbers = [
        str(detail["number"])
        for detail in state.get(DETAILS_STATE_KEY, {}).values()
        if detail["match_strength"] in MATCHES_WORTH_ANALYSING
    ]
    researcher_count = len(state.get(NUMBERED_RESEARCHER_IDS_STATE_KEY, []))
    return numbers + [f"R{position}" for position in range(1, researcher_count + 1)]


def check_saved_analyses(run: dict, expected_numbers: list[str]) -> None:
    """Checks that every expected result has a valid assessment, and nothing else was saved."""
    saved = run["state"].get(ANALYSIS_STATE_KEY, {})
    assert sorted(saved) == sorted(expected_numbers), (
        f"saved {sorted(saved)}, expected {sorted(expected_numbers)}"
    )
    details_by_number = {str(detail["number"]): detail for detail in run["state"].get(DETAILS_STATE_KEY, {}).values()}
    for number, analysis in saved.items():
        assert check_analysis(analysis) is None, f"{number}: {check_analysis(analysis)}"
        assert "*" not in json.dumps(analysis), f"{number} uses Markdown"
        if analysis["kind"] == "programme":
            assert analysis["missing_fields"] == find_missing_fields(details_by_number[number])
            # Code adds the caveat about estimated dates, so it can never be left out.
            is_estimated = details_by_number[number]["deadline_status"] == "estimated"
            assert analysis["standard_caveats"] == ([ESTIMATED_DATES_CAVEAT] if is_estimated else [])
        else:
            assert analysis["standard_caveats"] == [NO_POSITION_CAVEAT]


def check_normal_run(run: dict) -> None:
    assert names_of_calls(run)[0] == GET_TOOL, "the agent must read the records first"
    assert not run["tool_calls"][0]["arguments"].get("numbers"), "no numbers were asked for"
    assert 1 <= names_of_calls(run).count(SAVE_TOOL) <= MAX_SAVE_CALLS
    check_saved_analyses(run, find_expected_numbers(run["state"]))
    assert "*" not in run["final_text"], "the answer uses Markdown"


def check_nothing_to_analyse(run: dict) -> None:
    assert names_of_calls(run) == [GET_TOOL], f"expected one read and no save, got {names_of_calls(run)}"
    assert run["state"].get(ANALYSIS_STATE_KEY, {}) == {}
    assert "nothing" in run["final_text"].lower()


def check_specific_number(run: dict) -> None:
    asked = run["tool_calls"][0]["arguments"].get("numbers")
    assert names_of_calls(run)[0] == GET_TOOL and [str(number) for number in asked or []] == ["2"], asked
    check_saved_analyses(run, ["2"])


# Each case: name, how the state is filled (query, countries, researcher topic), the message, the check.
CASES = [
    (
        "radio astronomy with researchers",
        ("radio astronomy summer internship", None, "radio astronomy"),
        "Analyse the results that were found.",
        check_normal_run,
    ),
    (
        "machine learning in two countries",
        ("machine learning research internship", ["Switzerland", "Germany"], None),
        "Analyse the results that were found.",
        check_normal_run,
    ),
    (
        "only weak matches",
        ("culinary arts baking sourdough bread", None, None),
        "Analyse the results that were found.",
        check_nothing_to_analyse,
    ),
    (
        "one result asked by number",
        ("radio astronomy summer internship", None, None),
        "Analyse only number 2.",
        check_specific_number,
    ),
]


def print_run(case_name: str, run: dict, show_assessments: bool) -> None:
    """Prints what the agent did for one case."""
    print(f"\n{case_name}")
    for call, answer in zip(run["tool_calls"], run["tool_answers"]):
        if call["name"] == GET_TOOL:
            handed_out = [result["number"] for result in answer["answer"].get("results", [])]
            print(f"  {GET_TOOL}: handed out {handed_out}, weak skipped {answer['answer'].get('weak_matches_skipped')}")
        elif answer["answer"].get("status") != "success":
            sent = json.dumps(call["arguments"])
            print(f"  {SAVE_TOOL}: ERROR {answer['answer'].get('error_message')} | sent: {sent[:300]}")
        else:
            print(
                f"  {SAVE_TOOL}: saved {answer['answer'].get('saved')}, "
                f"rejected {answer['answer'].get('rejected')}, still waiting {answer['answer'].get('still_waiting')}"
            )
    if show_assessments:
        for number, analysis in run["state"].get(ANALYSIS_STATE_KEY, {}).items():
            print(f"  --- {number} ({analysis['kind']})")
            print(f"      summary: {analysis['summary']}")
            print(f"      suited for: {analysis['suited_for']}")
            print(f"      caveats: {analysis['caveats']}")
            print(f"      standard caveats (from code): {analysis['standard_caveats']}")
            print(f"      missing (from code): {analysis['missing_fields']}")


async def run_all_cases(show_assessments: bool) -> int:
    """Runs every case and returns how many failed."""
    runner = InMemoryRunner(agent=build_analysis_agent(load_settings()), app_name=APP_NAME)
    failed_count = 0
    for position, (case_name, (query, countries, researcher_topic), message, check_function) in enumerate(CASES, start=1):
        state = build_state_after_discovery(query, countries, researcher_topic)
        run = await run_analysis(runner, f"case_{position}", state, message)
        print_run(case_name, run, show_assessments)
        try:
            check_function(run)
            print("  passed")
        except (AssertionError, KeyError, IndexError) as failed_check:
            failed_count += 1
            print(f"  FAILED: {type(failed_check).__name__}: {failed_check}")
    return failed_count


if __name__ == "__main__":
    logging.getLogger("google_adk").setLevel(logging.ERROR)
    failed_cases = asyncio.run(run_all_cases(show_assessments="--show" in sys.argv))
    if failed_cases:
        print(f"\n{failed_cases} of {len(CASES)} Analysis cases failed.")
        sys.exit(1)
    print("\nAll Analysis agent checks passed.")
