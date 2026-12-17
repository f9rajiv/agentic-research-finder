"""Progress lines: one line per agent of the full search, saying what it did and how long it took.

Why this exists. The full search runs as one tool of the Supervisor, and ADK
shows the user nothing of what happens inside a tool. Without these lines a
student waits two minutes and sees only the final report.

How it works. ADK can call a function before an agent starts and after it
ends. Before: the start time is stored in session state. After: code counts
what the agent left in session state and builds the line. The line is printed
at once, so it shows live in the terminal. It is also stored in session state,
so a check can see that every agent of a search finished. The lines are not
part of the report.

Every number in a line is counted by code from session state. No model writes
these lines.
"""

import time

from google.adk.agents import BaseAgent
from google.adk.agents.callback_context import CallbackContext

from research_discovery.tools.shortlist import SEARCH_PROBLEMS_STATE_KEY, is_on_shortlist
from research_discovery.tools.profile_tools import find_missing_for_eligibility, read_profile

PROGRESS_KEY_PREFIX = "progress_"

# The agents of the full search, in the order of the plan, with the name shown to the student.
PIPELINE_STEPS = [
    ("discovery_agent", "Discovery"),
    ("analysis_agent", "Analysis"),
    ("eligibility_agent", "Eligibility & Mobility"),
    ("research_fit_agent", "Research Fit"),
    ("strategy_agent", "Application Strategy"),
]
# The two agents that run at the same time, each with the step number of the other one.
PARALLEL_PARTNER = {"eligibility_agent": 4, "research_fit_agent": 3}

ELIGIBILITY_LABEL_WORDS = {
    "eligible": "eligible",
    "needs_permit": "with a permit needed",
    "not_eligible": "not eligible",
    "not_verified": "not verified",
    "unclear": "unclear",
}
FIT_LEVELS = ["strong", "partial", "weak"]


def build_progress_key(agent_name: str) -> str:
    """Each agent writes under its own key, so the two parallel agents never overwrite each other."""
    return PROGRESS_KEY_PREFIX + agent_name


def find_step(agent_name: str) -> tuple:
    """Returns the step number and the shown name of an agent, such as (3, "Eligibility & Mobility")."""
    for position, (step_agent_name, shown_name) in enumerate(PIPELINE_STEPS, start=1):
        if step_agent_name == agent_name:
            return position, shown_name
    return 0, agent_name


def find_current_numbers(state) -> tuple:
    """Returns the numbers of the programmes and of the researchers that Discovery passed on.

    These are the results the later agents work on. A weak programme match and
    a result beyond the limit of one search are not among them.
    """
    details = state.get("opportunity_details") or {}
    programme_numbers = []
    for position, opportunity_id in enumerate(state.get("numbered_opportunity_ids") or [], start=1):
        match_strength = details.get(opportunity_id, {}).get("match_strength", "weak")
        if is_on_shortlist(state, str(position), match_strength):
            programme_numbers.append(str(position))
    researcher_count = len(state.get("numbered_researcher_ids") or [])
    researcher_numbers = [
        f"R{position}" for position in range(1, researcher_count + 1) if is_on_shortlist(state, f"R{position}")
    ]
    return programme_numbers, researcher_numbers


def pick_current_results(state, state_key: str) -> list:
    """Returns the stored results of one agent that belong to the latest search.

    Results of an earlier search in the same conversation stay in session
    state. They must not be counted for this search.
    """
    programme_numbers, researcher_numbers = find_current_numbers(state)
    stored_results = state.get(state_key) or {}
    return [stored_results[number] for number in programme_numbers + researcher_numbers if number in stored_results]


def count_by(results: list, field_name: str, order: list, words: dict) -> str:
    """Counts results by one field and writes it as text, such as "2 strong, 3 partial"."""
    parts = []
    for value in order:
        count = sum(1 for result in results if result.get(field_name) == value)
        if count:
            parts.append(f"{count} {words.get(value, value)}")
    return ", ".join(parts)


def write_count(done_count: int, expected_count: int, noun: str) -> str:
    """Writes "12 of 15 results" when an agent did not cover everything, and "15 results" when it did."""
    if done_count < expected_count:
        return f"{done_count} of {expected_count} {noun}"
    return f"{done_count} {noun}"


def describe_discovery(state) -> str:
    """Says how many results the search returned, and how many of them are passed on.

    The later agents work only on what is passed on: the good matches, up to
    the limit of one search. So the report can hold fewer results than the
    search returned, and the line says so.
    """
    found_programme_count = len(state.get("numbered_opportunity_ids") or [])
    found_researcher_count = len(state.get("numbered_researcher_ids") or [])
    programme_numbers, researcher_numbers = find_current_numbers(state)
    summary = f"found {found_programme_count} programmes and {found_researcher_count} researchers"
    if len(programme_numbers) < found_programme_count or len(researcher_numbers) < found_researcher_count:
        summary += (
            f", passed on {len(programme_numbers)} programmes that match the topic well"
            f" and {len(researcher_numbers)} researchers"
        )
    for kind in sorted(state.get(SEARCH_PROBLEMS_STATE_KEY) or {}):
        summary += f". The {kind} search could not run"
    return summary


def describe_analysis(state) -> str:
    results = pick_current_results(state, "analysis_results")
    programme_numbers, researcher_numbers = find_current_numbers(state)
    expected_count = len(programme_numbers) + len(researcher_numbers)
    return f"wrote an assessment for {write_count(len(results), expected_count, 'results')}"


def describe_eligibility(state) -> str:
    results = pick_current_results(state, "eligibility_results")
    if not results:
        missing_items = find_missing_for_eligibility(read_profile(state))
        if missing_items:
            return f"checked no programme, because the profile is missing: {', '.join(missing_items)}"
        return "checked no programme"
    counts = count_by(results, "label", list(ELIGIBILITY_LABEL_WORDS), ELIGIBILITY_LABEL_WORDS)
    covered = write_count(len(results), len(find_current_numbers(state)[0]), "programmes")
    return f"checked {covered} against the rules file: {counts}"


def describe_research_fit(state) -> str:
    results = pick_current_results(state, "fit_results")
    if not results:
        return "compared no result with your profile"
    counts = count_by(results, "fit_level", FIT_LEVELS, {})
    programme_numbers, researcher_numbers = find_current_numbers(state)
    expected_count = len(programme_numbers) + len(researcher_numbers)
    return f"compared {write_count(len(results), expected_count, 'results')} with your profile: {counts}"


def describe_strategy(state) -> str:
    strategy = state.get("strategy_results") or {}
    programme_count = len(strategy.get("programmes") or [])
    researcher_count = len(strategy.get("researchers") or [])
    plan_count = len(strategy.get("plans") or [])
    return f"ranked {programme_count} programmes and {researcher_count} researchers, wrote a plan for the top {plan_count}"


DESCRIBERS = {
    "discovery_agent": describe_discovery,
    "analysis_agent": describe_analysis,
    "eligibility_agent": describe_eligibility,
    "research_fit_agent": describe_research_fit,
    "strategy_agent": describe_strategy,
}


def build_progress_line(agent_name: str, summary: str, seconds: float) -> str:
    """Builds the line of one agent, such as "1. Discovery: found 5 programmes and 5 researchers (41 s)"."""
    step_number, shown_name = find_step(agent_name)
    timing = f"{round(seconds)} s"
    if agent_name in PARALLEL_PARTNER:
        timing += f", at the same time as step {PARALLEL_PARTNER[agent_name]}"
    return f"{step_number}. {shown_name}: {summary} ({timing})"


STARTED_LINE = "  [started] Working on your message."


def note_message_received(callback_context: CallbackContext) -> None:
    """Prints one line as soon as a message arrives. ADK calls this before the first agent runs.

    Why: a full search is silent until its first agent has finished, which can
    take a minute or more. This line shows at once that the system is working.
    It returns None, so the turn goes on.
    """
    print(STARTED_LINE, flush=True)
    return None


def note_agent_start(callback_context: CallbackContext) -> None:
    """Stores when an agent started. ADK calls this before the agent runs.

    Nothing is printed here. Each agent gets one line, printed when it has
    finished, so the terminal stays short.

    Storing a new record also removes the line of an earlier search, so an old
    line can never be shown for an agent that did not finish this time.
    """
    agent_name = callback_context.agent_name
    callback_context.state[build_progress_key(agent_name)] = {"started_at": time.time(), "line": None}
    return None


def note_agent_end(callback_context: CallbackContext) -> None:
    """Builds, prints and stores the line of an agent. ADK calls this after the agent has ended."""
    agent_name = callback_context.agent_name
    progress_key = build_progress_key(agent_name)
    record = callback_context.state.get(progress_key) or {}
    seconds = time.time() - record.get("started_at", time.time())
    line = build_progress_line(agent_name, DESCRIBERS[agent_name](callback_context.state), seconds)
    callback_context.state[progress_key] = {"started_at": record.get("started_at"), "line": line}
    print(f"  [done] {line}", flush=True)
    return None


def as_callback_list(callbacks) -> list:
    """ADK takes one callback or a list of them. This always gives a list."""
    if callbacks is None:
        return []
    return list(callbacks) if isinstance(callbacks, list) else [callbacks]


def add_progress_lines(agent: BaseAgent) -> BaseAgent:
    """Makes an agent of the full search report its progress. Returns the same agent.

    A callback the agent already has is kept and runs first. Discovery has one
    that builds the shortlist, and its progress line counts that shortlist.
    """
    agent.before_agent_callback = as_callback_list(agent.before_agent_callback) + [note_agent_start]
    agent.after_agent_callback = as_callback_list(agent.after_agent_callback) + [note_agent_end]
    return agent
