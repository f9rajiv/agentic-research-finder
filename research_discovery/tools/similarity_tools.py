"""The tool the Research Fit agent calls to order programmes by how well they fit a student."""

from google.adk.tools import ToolContext

from research_discovery.config import load_settings_or_none
from research_discovery.rag.ingestion import build_entry_text, load_opportunities
from research_discovery.rag.reranker import rerank_texts
from research_discovery.tools.search_tools import DETAILS_STATE_KEY

# At or below this score the model saw no connection between the student and the programme.
# The line is deliberately low, so only clearly unrelated programmes are marked.
# In tests/test_similarity_tools.py unrelated pairs scored at most 0.0012, and the
# weakest pair that is still related (a computer science student and a general
# computer science internship) scored 0.0047.
NO_CONNECTION_MAX_SCORE = 0.002

# An interests text with fewer words than this gives a less reliable order.
MIN_INTEREST_WORDS = 5

SHORT_INPUT_NOTE = (
    "The interests text is very short, so the order is less reliable. "
    "Ask the student for more detail about their studies, projects and interests."
)


def find_entries(opportunity_ids: list[str], tool_context: ToolContext) -> dict:
    """Looks up each programme by id, first in session state and then in the data file.

    Returns the found entries by id, and the list of ids that exist nowhere.
    """
    saved_details = tool_context.state.get(DETAILS_STATE_KEY, {})
    entries_in_file = {entry["id"]: entry for entry in load_opportunities()}

    found_entries = {}
    unknown_ids = []
    for opportunity_id in opportunity_ids:
        entry = saved_details.get(opportunity_id) or entries_in_file.get(opportunity_id)
        if entry is None:
            unknown_ids.append(opportunity_id)
        else:
            found_entries[opportunity_id] = entry
    return {"found_entries": found_entries, "unknown_ids": unknown_ids}


def build_ranking(found_entries: dict, scores: list[float]) -> list[dict]:
    """Orders the programmes by score, best first, and numbers them from 1."""
    scored_entries = sorted(
        zip(found_entries.values(), scores),
        key=lambda scored: scored[1],
        reverse=True,
    )
    return [
        {
            "fit_rank": position,
            "opportunity_id": entry["id"],
            "name": entry["name"],
            "relevance_score": round(score, 4),
            "has_connection": score > NO_CONNECTION_MAX_SCORE,
        }
        for position, (entry, score) in enumerate(scored_entries, start=1)
    ]


def compute_similarity(
    student_interests: str,
    opportunity_ids: list[str],
    tool_context: ToolContext,
) -> dict:
    """Orders programmes by how well they fit a student's background and interests.

    Use it once, with every programme id you want to compare. It tells you which
    programmes fit this student best. It does not tell you how good the fit is in
    absolute terms, so never show relevance_score to the student as a grade.

    Args:
        student_interests: One or two full sentences describing the student's field of
            study, projects, skills and research interests. Use only what the student
            wrote. Do not add interests or skills the student did not state.
            Example: "A master's student in physics with a signal processing project
            who is interested in space science and telescopes."
        opportunity_ids: The ids of the programmes to compare, as returned by
            search_opportunities, for example ["astron-jive-summer-research"].

    Returns:
        A dict with "status". On success it also holds:
        - ranking: the programmes, best fit first. Each has fit_rank (1 is the best fit
          among the given programmes), opportunity_id, name, relevance_score and
          has_connection.
        - has_connection on each programme: false means no link was found between the
          student and the programme. Say that this programme does not match the
          student's stated interests, even when its fit_rank is high.
        - unknown_ids: given ids that do not exist. Do not report on those.
        - note: a warning when the interests text was too short to trust the order.
        The order is a signal, not a reason. Explain each fit yourself by pointing to
        what the student wrote and what the programme asks for.
        On failure the dict holds "status": "error" and an "error_message".
    """
    if not student_interests or not student_interests.strip():
        return {"status": "error", "error_message": "student_interests is empty."}
    if not opportunity_ids:
        return {"status": "error", "error_message": "opportunity_ids is empty."}

    lookup = find_entries(opportunity_ids, tool_context)
    found_entries = lookup["found_entries"]
    if not found_entries:
        return {
            "status": "error",
            "error_message": "None of the given ids exist. Use ids from search_opportunities.",
        }

    settings = load_settings_or_none()
    if settings is None:
        return {"status": "error", "error_message": "The fit ranking is unavailable: settings are incomplete."}

    programme_texts = [build_entry_text(entry) for entry in found_entries.values()]
    rerank_result = rerank_texts(student_interests.strip(), programme_texts, settings)
    if rerank_result["status"] != "success":
        return {
            "status": "error",
            "error_message": "The fit ranking is unavailable right now: "
            + rerank_result["error_message"],
        }

    is_short_input = len(student_interests.split()) < MIN_INTEREST_WORDS
    return {
        "status": "success",
        "ranked_count": len(found_entries),
        "ranking": build_ranking(found_entries, rerank_result["scores"]),
        "unknown_ids": lookup["unknown_ids"],
        "note": SHORT_INPUT_NOTE if is_short_input else None,
    }
