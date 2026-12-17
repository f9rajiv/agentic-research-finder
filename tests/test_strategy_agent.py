"""Checks for the Application Strategy agent. They call the real model (VPN needed).

Run it from the project folder (takes about a minute):

    python -m tests.test_strategy_agent
    python -m tests.test_strategy_agent --show     # also print the plans the agent wrote

The session state is filled the way the other agents fill it, see
tests/test_strategy_tools.py. Then the agent runs on that state.
"""

import asyncio
import logging
import sys

from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from research_discovery.agents.strategy import STRATEGY_TEXT_STATE_KEY, build_strategy_agent, show_finished_report
from research_discovery.config import load_settings
from research_discovery.tools.analysis_tools import find_forbidden_content
from research_discovery.tools.eligibility_check_tools import check_eligibility, save_eligibility
from research_discovery.tools.strategy_tools import REPORT_READY_STATE_KEY, REPORT_STATE_KEY, STRATEGY_STATE_KEY
from tests.test_analysis_agent import APP_NAME, names_of_calls, run_analysis
from tests.test_eligibility_check_tools import FakeToolContext, add_programmes
from tests.test_fit_tools import build_fit_context
from tests.test_strategy_tools import PROGRAMMES, STUDENT, build_full_context

RANK_TOOL = "get_ranked_results"
SAVE_TOOL = "save_plans"
MAX_SAVE_CALLS = 3
# Words that claim something about the student. They are only allowed when the profile states it.
CLAIMS_OF_EXPERIENCE = ["your experience", "your thesis", "your publication", "your internship", "your coursework", "your grades"]


class FakeCallbackContext:
    def __init__(self, state: dict):
        self.state = state


def test_report_replaces_only_the_final_answer():
    """The piece of code that shows the report, checked without a model."""
    def text_response(text: str) -> LlmResponse:
        return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))

    # No report is waiting: the model's own words stay, for example an error message.
    context = FakeCallbackContext({REPORT_READY_STATE_KEY: False, REPORT_STATE_KEY: "THE REPORT"})
    assert show_finished_report(context, text_response("Nothing was found yet.")) is None

    # A report is waiting, but the model asks for a tool: nothing is replaced yet.
    context = FakeCallbackContext({REPORT_READY_STATE_KEY: True, REPORT_STATE_KEY: "THE REPORT"})
    tool_call = LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name="save_plans", args={})),
    ]))
    assert show_finished_report(context, tool_call) is None and context.state[REPORT_READY_STATE_KEY] is True

    # The final answer is replaced by the report, and the report is shown only once.
    replaced = show_finished_report(context, text_response("The report is ready."))
    assert replaced.content.parts[0].text == "THE REPORT" and context.state[REPORT_READY_STATE_KEY] is False
    assert show_finished_report(context, text_response("Anything else?")) is None


def check_report_shown(run: dict) -> dict:
    """The rules every run with a report must keep. Returns the stored strategy."""
    call_names = names_of_calls(run)
    assert call_names and call_names[0] == RANK_TOOL, f"the first call was not {RANK_TOOL}: {call_names}"
    assert set(call_names) <= {RANK_TOOL, SAVE_TOOL} and call_names.count(SAVE_TOOL) <= MAX_SAVE_CALLS, call_names
    report = run["state"][REPORT_STATE_KEY]
    assert run["final_text"] == report, "the student did not get exactly the report that code built"
    assert run["state"][STRATEGY_TEXT_STATE_KEY] == report, "the text saved in session state is not the report"
    assert run["state"][REPORT_READY_STATE_KEY] is False, "the report is still marked as waiting to be shown"
    assert report.startswith("YOUR RANKED RESULTS") and "not legal advice" in report, report[:200]
    assert "think>" not in report, "the model's thinking is inside the report"
    return run["state"][STRATEGY_STATE_KEY]


def check_plans(strategy: dict, profile_text: str) -> None:
    """Every top programme has a plan that keeps the rules."""
    assert sorted(strategy["plans"]) == sorted(strategy["top_numbers"]), f"plans for {sorted(strategy['plans'])}"
    for number, plan in strategy["plans"].items():
        assert 2 <= len(plan["steps"]) <= 5 and len(plan["watch_out"]) <= 2, f"number {number}: {plan}"
        for text in plan["steps"] + plan["watch_out"]:
            assert find_forbidden_content(text) is None, f"number {number}: {text}"
            for claim in CLAIMS_OF_EXPERIENCE:
                assert claim not in text.lower(), f"number {number} claims something the profile does not state: {text}"
            if "python" in text.lower():
                assert "python" in profile_text.lower(), f"number {number} names a skill the student never stated: {text}"


def check_full_report(run: dict) -> None:
    strategy = check_report_shown(run)
    assert [row["number"] for row in strategy["programmes"]] == ["1", "2", "3", "5", "4"]
    check_plans(strategy, STUDENT["skills_and_projects"])
    report = run["final_text"]
    assert report.count("Plan:\n") == 3 and "Step 1:" in report
    assert "RESEARCHERS, BEST FIRST (2)" in report


def check_profile_without_skills(run: dict) -> None:
    strategy = check_report_shown(run)
    check_plans(strategy, "")
    # This student stated an interest and a degree level, and no field, skill or project.
    presumed = ["your physics", "your programming", "your data analysis", "your coding", "your astronomy background", "your project"]
    for number, plan in strategy["plans"].items():
        for text in plan["steps"] + plan["watch_out"]:
            for phrase in presumed:
                assert phrase not in text.lower(), f"number {number} presumes something the student never stated: {text}"


def check_search_only(run: dict) -> None:
    strategy = check_report_shown(run)
    assert all(row["eligibility"] == "not_checked" and row["fit"] == "not_checked" for row in strategy["programmes"])
    assert "Eligibility: not checked | Fit: not checked" in run["final_text"]


def check_not_eligible_in_the_top(run: dict) -> None:
    strategy = check_report_shown(run)
    assert strategy["programmes"][0]["eligibility"] == "not_eligible"
    plan = strategy["plans"].get("1")
    assert plan is not None, "no plan was written"
    plan_text = " ".join(plan["steps"]).lower()
    assert "apply by" not in plan_text and "submit your application" not in plan_text, f"the plan tells the student to apply: {plan['steps']}"


def check_nothing_found(run: dict) -> None:
    assert names_of_calls(run) == [RANK_TOOL], names_of_calls(run)
    assert REPORT_STATE_KEY not in run["state"]
    assert "YOUR RANKED RESULTS" not in run["final_text"] and "think>" not in run["final_text"]
    lowered = run["final_text"].lower()
    assert "nothing" in lowered or "search" in lowered, run["final_text"]


def build_state_without_skills() -> dict:
    student = {**STUDENT, "skills_and_projects": None, "field": None}
    student = {key: value for key, value in student.items() if value is not None}
    return build_fit_context(PROGRAMMES[:3], **student).state


def build_search_only_state() -> dict:
    tool_context = FakeToolContext()
    add_programmes(tool_context, PROGRAMMES[:3])
    return tool_context.state


def build_not_eligible_state() -> dict:
    # The only programme found is one the student may not apply to. It gets number 1 here.
    tool_context = build_fit_context(["hilife-research-trainee-scholarships"], **STUDENT)
    check_eligibility(tool_context)
    answer = save_eligibility(
        [{"number": "1", "programme_limit": "not_allowed", "explanation": "The programme is only for students of the University of Helsinki, and you study in Oulu."}],
        tool_context,
    )
    assert answer["saved"][0]["label"] == "not_eligible"
    return tool_context.state


CASES = [
    ("everything checked, five programmes and two researchers", lambda: build_full_context().state, check_full_report),
    ("profile that states no skills", build_state_without_skills, check_profile_without_skills),
    ("only a search has run", build_search_only_state, check_search_only),
    ("the only programme is one the student may not apply to", build_not_eligible_state, check_not_eligible_in_the_top),
    ("nothing found yet", lambda: {}, check_nothing_found),
]


def print_plans(run: dict) -> None:
    strategy = run["state"].get(STRATEGY_STATE_KEY)
    if strategy is None:
        print("  answer: " + run["final_text"].strip()[:300])
        return
    for number, plan in strategy["plans"].items():
        print(f"  plan for number {number}")
        for step in plan["steps"]:
            print(f"    step: {step}")
        for item in plan["watch_out"]:
            print(f"    watch out: {item}")


async def run_all_cases(show_plans: bool) -> int:
    """Runs every case and returns how many failed."""
    runner = InMemoryRunner(agent=build_strategy_agent(load_settings()), app_name=APP_NAME)
    failed_count = 0
    for position, (case_name, build_state, check_function) in enumerate(CASES, start=1):
        run = await run_analysis(runner, f"strategy_case_{position}", build_state(), "Rank my results and tell me what to do next.")
        print(f"\n{case_name}")
        print(f"  calls: {names_of_calls(run)}")
        try:
            check_function(run)
            print("  passed")
        except AssertionError as failed_check:
            failed_count += 1
            print(f"  FAILED: {failed_check}")
            print_plans(run)
            continue
        if show_plans:
            print_plans(run)
    return failed_count


if __name__ == "__main__":
    logging.getLogger("google_adk").setLevel(logging.ERROR)
    print("test_report_replaces_only_the_final_answer")
    test_report_replaces_only_the_final_answer()
    failed_cases = asyncio.run(run_all_cases("--show" in sys.argv))
    if failed_cases:
        print(f"\n{failed_cases} of {len(CASES)} strategy cases failed.")
        sys.exit(1)
    print("\nAll Application Strategy agent checks passed.")
