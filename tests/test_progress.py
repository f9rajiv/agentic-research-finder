"""Checks the progress lines, without any model. Run with: python -m tests.test_progress"""

import contextlib
import io
import logging

from research_discovery.agents.progress import (
    PIPELINE_STEPS,
    build_progress_key,
    build_progress_line,
    describe_analysis,
    describe_discovery,
    describe_eligibility,
    describe_research_fit,
    describe_strategy,
    note_agent_end,
    note_agent_start,
    note_message_received,
)
from research_discovery.config import LITELLM_LOGGER_NAMES, build_chat_model
from research_discovery.tools.shortlist import SHORTLIST_STATE_KEY
from research_discovery.tools.strategy_tools import get_ranked_results, save_plans
from tests.test_strategy_tools import GOOD_PLAN, build_full_context


class FakeCallbackContext:
    """Stands in for the context ADK gives to an agent callback."""

    def __init__(self, agent_name: str, state: dict):
        self.agent_name = agent_name
        self.state = state


def build_finished_state() -> dict:
    """A session state as it is after a full search: 5 programmes, 2 researchers, all agents done."""
    tool_context = build_full_context()
    ranked = get_ranked_results(tool_context)
    plans = [dict(GOOD_PLAN, number=row["number"]) for row in ranked["top_programmes"]]
    assert save_plans(plans, tool_context)["status"] == "success"
    return tool_context.state


def test_lines_count_what_is_stored():
    state = build_finished_state()
    assert describe_discovery(state) == "found 5 programmes and 2 researchers"
    assert describe_analysis(state) == "wrote an assessment for 7 results"
    eligibility_text = describe_eligibility(state)
    assert eligibility_text.startswith("checked 5 programmes against the rules file: "), eligibility_text
    # The counts per label add up to the number of programmes.
    label_counts = [int(part.split()[0]) for part in eligibility_text.split(": ")[1].split(", ")]
    assert sum(label_counts) == 5, eligibility_text
    fit_text = describe_research_fit(state)
    assert fit_text.startswith("compared 7 results with your profile: "), fit_text
    assert sum(int(part.split()[0]) for part in fit_text.split(": ")[1].split(", ")) == 7, fit_text
    assert describe_strategy(state) == "ranked 5 programmes and 2 researchers, wrote a plan for the top 3"


def test_results_of_an_earlier_search_are_not_counted():
    state = build_finished_state()
    # A new search found fewer results. The old results are still stored under higher numbers.
    state["numbered_opportunity_ids"] = state["numbered_opportunity_ids"][:2]
    state["numbered_researcher_ids"] = []
    assert describe_discovery(state) == "found 2 programmes and 0 researchers"

    # When the search returned weak matches too, the line says how many are worth going on with.
    weak_id = state["numbered_opportunity_ids"][1]
    state["opportunity_details"][weak_id]["match_strength"] = "weak"
    assert describe_discovery(state) == "found 2 programmes and 0 researchers, passed on 1 programmes that match the topic well and 0 researchers"
    # The later agents are measured against what was passed on. The weak match is not expected of them.
    assert describe_analysis(state) == "wrote an assessment for 1 results"
    assert describe_eligibility(state).startswith("checked 1 programmes")
    assert describe_research_fit(state).startswith("compared 1 results")


def test_lines_follow_the_shortlist():
    state = build_finished_state()
    # Discovery found 5 programmes and 2 researchers, and passed on 3 and 1 of them.
    state[SHORTLIST_STATE_KEY] = ["1", "2", "4", "R2"]
    assert describe_discovery(state) == (
        "found 5 programmes and 2 researchers, passed on 3 programmes that match the topic well and 1 researchers"
    )
    # A result outside the shortlist is not counted, even when an agent has a result for it.
    assert describe_analysis(state) == "wrote an assessment for 4 results"
    assert describe_eligibility(state).startswith("checked 3 programmes against the rules file: ")
    assert describe_research_fit(state).startswith("compared 4 results with your profile: ")
    # A passed-on result that an agent did not cover still shows as a gap.
    del state["fit_results"]["4"]
    assert describe_research_fit(state).startswith("compared 3 of 4 results with your profile: ")


def test_a_gap_in_coverage_is_shown():
    state = build_finished_state()
    # One agent left a result out, for example because a tool hands out a limited number per search.
    del state["fit_results"]["2"]
    del state["eligibility_results"]["3"]
    del state["analysis_results"]["R1"]
    assert describe_research_fit(state).startswith("compared 6 of 7 results with your profile: "), describe_research_fit(state)
    assert describe_eligibility(state).startswith("checked 4 of 5 programmes against the rules file: ")
    assert describe_analysis(state) == "wrote an assessment for 6 of 7 results"


def test_nothing_checked_is_said_plainly():
    state = build_finished_state()
    state["eligibility_results"] = {}
    state["fit_results"] = {}
    assert describe_eligibility(state) == "checked no programme"
    assert describe_research_fit(state) == "compared no result with your profile"
    # Without a nationality the line gives the reason.
    state["student_profile"] = {"interests": "radio astronomy"}
    assert describe_eligibility(state) == "checked no programme, because the profile is missing: nationality, country of residence"


def test_line_form():
    assert build_progress_line("discovery_agent", "found 5 programmes and 2 researchers", 41.4) == (
        "1. Discovery: found 5 programmes and 2 researchers (41 s)"
    )
    # The two parallel agents say so.
    assert build_progress_line("eligibility_agent", "checked 5 programmes", 30.0).endswith("(30 s, at the same time as step 4)")
    assert build_progress_line("research_fit_agent", "compared 7 results", 29.6).endswith("(30 s, at the same time as step 3)")


def test_start_and_end_store_one_line_per_agent():
    state = build_finished_state()
    assert not any(build_progress_key(agent_name) in state for agent_name, _ in PIPELINE_STEPS), "a line exists before any agent ran"

    # The agents finish in a different order than the plan's. Each line still carries its own step number.
    for agent_name in ["discovery_agent", "analysis_agent", "research_fit_agent", "eligibility_agent", "strategy_agent"]:
        context = FakeCallbackContext(agent_name, state)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            assert note_agent_start(context) is None
        assert printed.getvalue() == "", "an agent prints nothing when it starts"
        assert state[build_progress_key(agent_name)]["line"] is None
        with contextlib.redirect_stdout(printed):
            assert note_agent_end(context) is None
        # One line per agent, printed when it has finished, with its summary.
        assert printed.getvalue() == f"  [done] {state[build_progress_key(agent_name)]['line']}\n"

    for position, (agent_name, shown_name) in enumerate(PIPELINE_STEPS, start=1):
        line = state[build_progress_key(agent_name)]["line"]
        assert line.startswith(f"{position}. {shown_name}: "), line
        assert line.endswith(" s)") or "at the same time as step" in line

    # A new search starts: the old line of an agent is gone until that agent has finished again.
    with contextlib.redirect_stdout(io.StringIO()):
        note_agent_start(FakeCallbackContext("strategy_agent", state))
    assert state[build_progress_key("strategy_agent")]["line"] is None, "an old line was kept for an unfinished agent"


def test_one_started_line_when_a_message_arrives():
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        # It returns None, so the turn goes on to the input check and the agents.
        assert note_message_received(FakeCallbackContext("research_discovery", {})) is None
    assert printed.getvalue() == "  [started] Working on your message.\n"


def test_only_the_agents_lines_are_printed_between_the_steps():
    # LiteLLM writes one "info" line per model call. Building the chat model switches that off.
    for logger_name in LITELLM_LOGGER_NAMES:
        logging.getLogger(logger_name).setLevel(logging.INFO)
    build_chat_model({"chat_model": "any-model", "api_base": "http://127.0.0.1:9/v1", "api_key": "not-a-real-key"})
    for logger_name in LITELLM_LOGGER_NAMES:
        logger = logging.getLogger(logger_name)
        assert not logger.isEnabledFor(logging.INFO), logger_name
        # Warnings and errors are still shown.
        assert logger.isEnabledFor(logging.WARNING), logger_name


if __name__ == "__main__":
    for test_function in [
        test_lines_count_what_is_stored,
        test_results_of_an_earlier_search_are_not_counted,
        test_lines_follow_the_shortlist,
        test_a_gap_in_coverage_is_shown,
        test_nothing_checked_is_said_plainly,
        test_line_form,
        test_start_and_end_store_one_line_per_agent,
        test_one_started_line_when_a_message_arrives,
        test_only_the_agents_lines_are_printed_between_the_steps,
    ]:
        test_function()
        print(test_function.__name__)
    print("All progress checks passed.")
