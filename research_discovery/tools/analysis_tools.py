"""The two tools of the Analysis agent.

get_results_to_analyse hands over the records that Discovery found. save_analyses
takes the agent's short assessments, checks them and saves them in session state.

The split of work: code carries the facts (dates, links, which fields are missing),
the model writes the judgement (what a programme is, who it suits, what to watch out for).
"""

import re
from typing import Optional

from google.adk.tools import ToolContext

from research_discovery.tools.openalex_tools import (
    NUMBERED_RESEARCHER_IDS_STATE_KEY,
    RESEARCHER_DETAILS_STATE_KEY,
    format_researcher_number,
    parse_researcher_number,
)
from research_discovery.tools.search_tools import DETAILS_STATE_KEY, NUMBERED_IDS_STATE_KEY
from research_discovery.tools.shortlist import MATCHES_WORTH_ANALYSING, PROGRAMME, RESEARCHER, is_on_shortlist

# The assessments are saved here, as number -> assessment. Numbers are text: "3" or "R2".
ANALYSIS_STATE_KEY = "analysis_results"
# The numbers the agent was last given to assess. save_analyses uses it to say what is left.
HANDED_OUT_STATE_KEY = "analysis_handed_out"

MAX_PROGRAMMES_PER_CALL = 10
MAX_RESEARCHERS_PER_CALL = 5

# What the agent reads about a programme. Links and ids are left out on purpose.
PROGRAMME_FIELDS = [
    "name", "university", "country", "topic", "research_group", "professor", "recent_work",
    "degree_level", "required_skills", "funding", "duration", "work_mode",
    "accepts_international", "visa_support", "nationality_limits",
    "opening_status", "status_reason", "deadline_status", "deadline_cycle", "notes",
]

# Fields a student needs to decide. When one is empty, code reports it as missing.
FIELDS_A_STUDENT_NEEDS = {
    "funding": "funding",
    "duration": "duration",
    "required_skills": "required skills",
    "degree_level": "degree level",
    "accepts_international": "whether international students are accepted",
    "visa_support": "visa support",
    "country": "country",
}

# Caveats that follow directly from stored facts. Code adds them, so they are never forgotten.
ESTIMATED_DATES_CAVEAT = "The dates are estimated from an earlier round and may change."
NO_POSITION_CAVEAT = "No open position is advertised for this researcher."

MIN_SUMMARY_CHARACTERS = 40
MAX_SUMMARY_CHARACTERS = 600
MIN_SUITED_FOR_CHARACTERS = 10
MAX_SUITED_FOR_CHARACTERS = 300
MAX_CAVEATS = 3
MAX_CAVEAT_CHARACTERS = 250

# Facts that must come from stored data, never from the agent's text.
LINK = re.compile(r"https?://|www\.", re.IGNORECASE)
FULL_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\b", re.IGNORECASE)
MONEY = re.compile(r"€|\$|£|\b(?:EUR|USD|GBP|CHF|SEK|NOK|DKK|PLN)\b|\beuros?\b", re.IGNORECASE)


def is_empty(value) -> bool:
    """Says whether a stored value holds no information."""
    return value is None or value == "" or value == []


def find_missing_fields(detail: dict) -> list[str]:
    """Names the fields a student needs that the official page did not state."""
    return [label for field_name, label in FIELDS_A_STUDENT_NEEDS.items() if is_empty(detail.get(field_name))]


def build_programme_for_analysis(detail: dict) -> dict:
    """Builds what the agent reads about one programme."""
    record = {"number": str(detail["number"]), "kind": PROGRAMME}
    for field_name in PROGRAMME_FIELDS:
        if not is_empty(detail.get(field_name)):
            record[field_name] = detail[field_name]
    record["missing_fields"] = find_missing_fields(detail)
    return record


def build_researcher_for_analysis(researcher: dict) -> dict:
    """Builds what the agent reads about one researcher."""
    return {
        "number": researcher["number"],
        "kind": RESEARCHER,
        "name": researcher["name"],
        "institutions": researcher["institutions"],
        "research_topics": researcher["research_topics"],
        "recent_topic_works": researcher["recent_topic_works"],
        "recent_work_titles": [f"{work['title']} ({work['year']})" for work in researcher["recent_works"]],
    }


def find_result(tool_context: ToolContext, number) -> dict | None:
    """Finds the stored record for a number such as "3" or "R2". None when it does not exist."""
    cleaned = str(number).strip().upper()
    if cleaned.isdigit():
        numbered_ids = tool_context.state.get(NUMBERED_IDS_STATE_KEY, [])
        position = int(cleaned)
        if 1 <= position <= len(numbered_ids):
            detail = tool_context.state[DETAILS_STATE_KEY][numbered_ids[position - 1]]
            return {"number": str(position), "kind": PROGRAMME, "record": detail}
        return None

    position = parse_researcher_number(cleaned)
    numbered_ids = tool_context.state.get(NUMBERED_RESEARCHER_IDS_STATE_KEY, [])
    if position is not None and 1 <= position <= len(numbered_ids):
        researcher = tool_context.state[RESEARCHER_DETAILS_STATE_KEY][numbered_ids[position - 1]]
        return {"number": format_researcher_number(position), "kind": RESEARCHER, "record": researcher}
    return None


def build_for_analysis(result: dict) -> dict:
    """Builds what the agent reads, for a programme or a researcher."""
    if result["kind"] == PROGRAMME:
        return build_programme_for_analysis(result["record"])
    return build_researcher_for_analysis(result["record"])


def list_all_results(tool_context: ToolContext) -> list[dict]:
    """Returns every found programme and researcher, in the order of their numbers."""
    programme_count = len(tool_context.state.get(NUMBERED_IDS_STATE_KEY, []))
    researcher_count = len(tool_context.state.get(NUMBERED_RESEARCHER_IDS_STATE_KEY, []))
    numbers = [str(position) for position in range(1, programme_count + 1)]
    numbers += [format_researcher_number(position) for position in range(1, researcher_count + 1)]
    return [find_result(tool_context, number) for number in numbers]


def pick_results_waiting_for_analysis(tool_context: ToolContext) -> dict:
    """Picks the results that Discovery passed on and that have no assessment yet."""
    saved_analyses = tool_context.state.get(ANALYSIS_STATE_KEY, {})
    waiting = {PROGRAMME: [], RESEARCHER: []}
    weak_count = 0
    for result in list_all_results(tool_context):
        if result["number"] in saved_analyses:
            continue
        match_strength = result["record"].get("match_strength")
        if result["kind"] == PROGRAMME and match_strength not in MATCHES_WORTH_ANALYSING:
            weak_count += 1
            continue
        if not is_on_shortlist(tool_context.state, result["number"], match_strength):
            continue
        waiting[result["kind"]].append(result)
    picked = waiting[PROGRAMME][:MAX_PROGRAMMES_PER_CALL] + waiting[RESEARCHER][:MAX_RESEARCHERS_PER_CALL]
    return {"results": picked, "weak_count": weak_count}


def get_results_to_analyse(tool_context: ToolContext, numbers: Optional[list[str]] = None) -> dict:
    """Returns the stored records of the programmes and researchers that need an assessment.

    Call this first. It reads what the Discovery agent saved and runs no search.

    Args:
        numbers: Optional. Leave it out to get every result that has no assessment
            yet. Pass numbers only when the student asked about specific results,
            for example ["7"] or ["R2"]. Programmes have numbers like "3",
            researchers have numbers like "R2".

    Returns:
        A dict with "status". On success it also holds:
        - results: the records to assess. Each has number and kind ("programme" or
          "researcher"). A programme also has its stored facts (topic, degree_level,
          required_skills, funding, duration, opening_status with status_reason,
          deadline_status, notes and others) and missing_fields, the facts a student
          needs that the official page does not state. A researcher has name,
          institutions, research_topics, recent_topic_works and recent_work_titles.
        - weak_matches_skipped: how many weak programme matches were left out.
        - unknown_numbers: asked numbers that do not exist.
        - note: set when there is nothing to assess. Then say so and stop.
        A field that is absent from a record was not stated on the official page.
        Never fill it in from memory.
    """
    if numbers:
        found = [find_result(tool_context, number) for number in numbers]
        results = [result for result in found if result is not None]
        unknown_numbers = [str(number) for number, result in zip(numbers, found) if result is None]
        weak_count = 0
    else:
        picked = pick_results_waiting_for_analysis(tool_context)
        results = picked["results"]
        unknown_numbers = []
        weak_count = picked["weak_count"]

    tool_context.state[HANDED_OUT_STATE_KEY] = [result["number"] for result in results]

    note = None
    if not results:
        note = "There is nothing to assess. No strong programme match and no researcher is waiting."
    return {
        "status": "success",
        "results": [build_for_analysis(result) for result in results],
        "weak_matches_skipped": weak_count,
        "unknown_numbers": unknown_numbers,
        "note": note,
    }


def find_forbidden_content(text: str) -> str | None:
    """Names the kind of fact that must not be written in an assessment, when one is found."""
    if LINK.search(text):
        return "a link"
    if FULL_DATE.search(text):
        return "a date"
    if MONEY.search(text):
        return "a money amount"
    return None


def check_text(label: str, text, min_characters: int, max_characters: int) -> str | None:
    """Checks one text of an assessment. Returns what is wrong, or None when it is fine."""
    if not isinstance(text, str) or len(text.strip()) < min_characters:
        return f"{label} is missing or too short."
    if len(text) > max_characters:
        return f"{label} is longer than {max_characters} characters."
    forbidden = find_forbidden_content(text)
    if forbidden:
        return f"{label} contains {forbidden}. Describe it in words instead. The exact value is shown from stored data."
    return None


def check_analysis(analysis: dict) -> str | None:
    """Checks one assessment. Returns what is wrong, or None when it is fine."""
    problem = check_text("summary", analysis.get("summary"), MIN_SUMMARY_CHARACTERS, MAX_SUMMARY_CHARACTERS)
    if problem:
        return problem
    problem = check_text("suited_for", analysis.get("suited_for"), MIN_SUITED_FOR_CHARACTERS, MAX_SUITED_FOR_CHARACTERS)
    if problem:
        return problem

    caveats = analysis.get("caveats", [])
    if not isinstance(caveats, list) or len(caveats) > MAX_CAVEATS:
        return f"caveats must be a list of at most {MAX_CAVEATS} short texts."
    for caveat in caveats:
        problem = check_text("a caveat", caveat, 1, MAX_CAVEAT_CHARACTERS)
        if problem:
            return problem
    return None


def find_standard_caveats(result: dict) -> list[str]:
    """Returns the caveats that follow from the stored facts of a result."""
    if result["kind"] == RESEARCHER:
        return [NO_POSITION_CAVEAT]
    if result["record"].get("deadline_status") == "estimated":
        return [ESTIMATED_DATES_CAVEAT]
    return []


def build_saved_analysis(result: dict, analysis: dict) -> dict:
    """Builds the assessment that is stored.

    The missing fields and the standard caveats come from code, not from the agent.
    """
    missing_fields = find_missing_fields(result["record"]) if result["kind"] == PROGRAMME else []
    return {
        "number": result["number"],
        "kind": result["kind"],
        "summary": analysis["summary"].strip(),
        "suited_for": analysis["suited_for"].strip(),
        "caveats": [caveat.strip() for caveat in analysis.get("caveats", [])],
        "standard_caveats": find_standard_caveats(result),
        "missing_fields": missing_fields,
    }


def save_analyses(analyses: list[dict], tool_context: ToolContext) -> dict:
    """Saves your assessments of the results in session state. Call it once with all of them.

    Args:
        analyses: One item per result. Each item is an object with:
            - number: the number of the result, exactly as you received it ("3" or "R2").
            - summary: two or three sentences that say what this is and what the
              student would do there. For a researcher, what they work on.
            - suited_for: one sentence that says which student this suits (level,
              background, interests).
            - caveats: a list of at most 3 short texts, each one thing the student
              must know before relying on this result. An empty list when there is none.
              Leave out three things, because they are added automatically: that a
              date is estimated, that a field is missing, and that a researcher has
              no advertised position.
            Use only facts from the record of that result. Do not write links, dates
            or money amounts. Describe them in words, for example "the deadline is
            estimated from the last round".

    Returns:
        A dict with "status": "success" and:
        - saved: the numbers that were saved.
        - rejected: items that were not saved, each with number and reason. Correct
          them and call this tool again with only the corrected items.
        - still_waiting: numbers that were handed to you and have no assessment yet.
    """
    if not isinstance(analyses, list) or not analyses:
        return {"status": "error", "error_message": "analyses must be a list with at least one item."}

    saved_analyses = dict(tool_context.state.get(ANALYSIS_STATE_KEY, {}))
    saved_numbers = []
    rejected = []
    for analysis in analyses:
        if not isinstance(analysis, dict):
            rejected.append({"number": None, "reason": "Each item must be an object."})
            continue
        result = find_result(tool_context, analysis.get("number", ""))
        if result is None:
            rejected.append({"number": analysis.get("number"), "reason": "No result has this number."})
            continue
        problem = check_analysis(analysis)
        if problem:
            rejected.append({"number": result["number"], "reason": problem})
            continue
        saved_analyses[result["number"]] = build_saved_analysis(result, analysis)
        saved_numbers.append(result["number"])

    tool_context.state[ANALYSIS_STATE_KEY] = saved_analyses
    handed_out = tool_context.state.get(HANDED_OUT_STATE_KEY, [])
    still_waiting = [number for number in handed_out if number not in saved_analyses]
    return {
        "status": "success",
        "saved": saved_numbers,
        "rejected": rejected,
        "still_waiting": still_waiting,
    }
