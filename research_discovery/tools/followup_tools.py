"""Answers a follow-up question about one found result from session state, with no new search.

"Explain number 5" or "tell me more about R2" is answered here. The text is
built by code from stored data, the same way as the final report, and is shown
to the student word for word.
"""

import datetime

from google.adk.tools import ToolContext

from research_discovery.tools.analysis_tools import PROGRAMME, find_result
from research_discovery.tools.eligibility_tools import load_rules_data
from research_discovery.tools.profile_tools import read_profile
from research_discovery.tools.report_builder import build_programme_details, build_programme_summary, join_blocks
from research_discovery.tools.strategy_tools import STRATEGY_STATE_KEY, build_programme_row

# Texts that code has finished and that must reach the student unchanged.
# The Supervisor shows them in place of its own final answer.
READY_ANSWERS_STATE_KEY = "answers_ready_for_student"

# The stored facts of a programme that the short report leaves out.
EXTRA_PROGRAMME_FACTS = [
    ("Topic", "topic"),
    ("Required skills", "required_skills"),
    ("Degree level", "degree_level"),
    ("Funding", "funding"),
    ("Duration", "duration"),
    ("Work mode", "work_mode"),
    ("Who may apply", "nationality_limits"),
    ("Notes", "notes"),
]


def add_ready_answer(state, text: str) -> None:
    """Puts a finished text in the queue that the Supervisor shows to the student."""
    state[READY_ANSWERS_STATE_KEY] = list(state.get(READY_ANSWERS_STATE_KEY, [])) + [text]


def build_extra_fact_lines(programme: dict) -> list[str]:
    """One line per stored fact that is filled in."""
    lines = []
    for label, field_name in EXTRA_PROGRAMME_FACTS:
        value = programme.get(field_name)
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value)
        if value:
            lines.append(f"{label}: {value}")
    return lines


def explain_programme(result: dict, tool_context: ToolContext) -> str:
    """Builds the full explanation of one programme from stored data."""
    row = build_programme_row(result, tool_context.state, read_profile(tool_context.state), datetime.date.today())
    plans = tool_context.state.get(STRATEGY_STATE_KEY, {}).get("plans", {})
    disclaimer = load_rules_data()["disclaimer"]
    return join_blocks([
        [f"DETAILS FOR NUMBER {row['number']}"],
        build_programme_summary(row),
        build_programme_details(row, plans.get(row["number"]))[1:],
        build_extra_fact_lines(result["record"]),
        [disclaimer],
    ])


def explain_researcher(result: dict, tool_context: ToolContext) -> str:
    """Builds the full explanation of one researcher from stored data."""
    researcher = result["record"]
    number = result["number"]
    lines = [f"DETAILS FOR {number}", f"{number}. {researcher['name']}"]
    if researcher.get("institutions"):
        lines.append("Institution: " + ", ".join(str(institution) for institution in researcher["institutions"]))
    if researcher.get("research_topics"):
        lines.append("Research topics: " + ", ".join(researcher["research_topics"]))
    lines.append(f"Recent works on the searched topic: {researcher.get('recent_topic_works')}")
    for work in researcher.get("recent_works", []):
        lines.append(f"Recent work: {work['title']} ({work['year']})")

    fit = tool_context.state.get("fit_results", {}).get(number)
    if fit:
        lines.append(f"Fit: {fit['fit_level']}. {fit['explanation']}")
        if fit["matches"]:
            pairs = [f'"{match["student_words"]}" with "{match["record_words"]}"' for match in fit["matches"]]
            lines.append("Matches: " + "; ".join(pairs))
        if fit["missing"]:
            lines.append("Missing: " + "; ".join(fit["missing"]))
    else:
        lines.append("Fit: not checked.")
    lines.append("Position: No open position is advertised for this researcher.")
    lines.append("Next: Email the researcher, say which of their recent works interests you, and ask whether they take students.")
    if researcher.get("orcid"):
        lines.append(f"ORCID: {researcher['orcid']}")
    lines.append(f"Profile: {researcher['profile_link']}")
    return "\n".join(lines)


def explain_result(number: str, tool_context: ToolContext) -> dict:
    """Explains one found programme or researcher in full, from stored data.

    Use this when the student asks to explain, describe or tell more about a
    result by its number, for example "explain number 5" or "tell me more about
    R2". It runs no search and reads no web page. The explanation is shown to
    the student by the system, word for word.

    Args:
        number: The number of the result as the student wrote it, such as "5" for
            a programme or "R2" for a researcher. Never turn "R2" into "2".

    Returns:
        A dict with "status". On success it also holds number, name and a note on
        how your final answer is handled. On failure it holds an "error_message".
    """
    result = find_result(tool_context, number)
    if result is None:
        return {
            "status": "error",
            "error_message": f"There is no result with number {str(number).strip()}. "
            "Programmes have numbers such as 3, researchers have numbers such as R2.",
        }
    if result["kind"] == PROGRAMME:
        text = explain_programme(result, tool_context)
    else:
        text = explain_researcher(result, tool_context)
    add_ready_answer(tool_context.state, text)
    return {
        "status": "success",
        "number": result["number"],
        "name": result["record"]["name"],
        "note": "The explanation is shown to the student in place of your final answer. Reply with one short line.",
    }
