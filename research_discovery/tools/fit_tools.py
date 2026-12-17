"""The two tools of the Research Fit agent.

get_results_to_fit orders the found programmes and researchers by how well they
match the student, and hands them to the agent. save_fits takes the agent's
reasons, checks them, and sets the fit level.

The split of work: the reranker gives the order, and code sets the level and
compares the degree level. The agent finds the matches. Every match must quote
the student's profile and the record, and code checks that both quotes are real.
The level follows from which part of the profile is matched: a match on the
student's research interests makes a strong fit, a match only on the field of
study or on skills makes a partial fit.
No percentage and no grade is ever produced, because the reranker's score is
good for ordering and not for grading.
"""

from typing import Optional

from google.adk.tools import ToolContext

from research_discovery.config import load_settings_or_none
from research_discovery.rag.ingestion import build_entry_text
from research_discovery.rag.reranker import rerank_texts
from research_discovery.tools.analysis_tools import PROGRAMME, RESEARCHER, check_text, find_result
from research_discovery.tools.eligibility_check_tools import normalise_for_comparison
from research_discovery.tools.openalex_tools import NUMBERED_RESEARCHER_IDS_STATE_KEY, format_researcher_number
from research_discovery.tools.profile_tools import find_missing_for_search, read_profile
from research_discovery.tools.search_tools import NUMBERED_IDS_STATE_KEY
from research_discovery.tools.shortlist import is_on_shortlist
from research_discovery.tools.similarity_tools import MIN_INTEREST_WORDS, NO_CONNECTION_MAX_SCORE

# The saved results, as number -> result.
FIT_STATE_KEY = "fit_results"
# What get_results_to_fit worked out and save_fits still needs.
FIT_PENDING_STATE_KEY = "fit_pending"

# Everything one search passes on fits in one call, so no result is left without a fit check.
# A fixed number, measured with the real model: it saved 15 of 15 results in one call, in 3 of 3 runs.
# It must not be smaller than what one search passes on, and a check makes sure of that.
MAX_RESULTS_PER_CALL = 15

STRONG = "strong"
PARTIAL = "partial"
WEAK = "weak"
# Where a quote from the profile can come from. When a quote is found in more than
# one field, the first one in this order counts. Interests come last on purpose:
# "astronomy" is both a field and a part of the interest "radio astronomy", and it
# must count as the field, so that a general word never makes a strong fit.
MATCH_SOURCES = ["field", "skills_and_projects", "interests"]
INTERESTS = "interests"

MAX_MATCHES = 4
MAX_MISSING = 3
MIN_QUOTE_CHARACTERS = 3
MIN_EXPLANATION_CHARACTERS = 30
MAX_EXPLANATION_CHARACTERS = 400
MIN_MISSING_CHARACTERS = 5
MAX_MISSING_CHARACTERS = 160

LEVEL_MATCHES = "matches"
LEVEL_DOES_NOT_MATCH = "does_not_match"
LEVEL_NOT_STATED = "not_stated"
LEVEL_UNKNOWN = "unknown"

# The fields of the profile that a fit depends on, and in which a quote may be found.
PROFILE_FIT_FIELDS = ["degree_level", "field", "interests", "skills_and_projects"]
PROFILE_QUOTE_FIELDS = ["field", "interests", "skills_and_projects"]

# The fields of a programme the agent reads, and in which a quote may be found.
PROGRAMME_FIT_FIELDS = [
    "entry_type", "university", "research_group", "topic", "required_skills", "degree_level", "recent_work", "notes",
]
PROGRAMME_QUOTE_FIELDS = ["name", "university", "research_group", "topic", "required_skills", "recent_work", "notes"]

# The notes are written for the student, because the agent shows them as they are.
SHORT_PROFILE_NOTE = (
    "Note: your profile says very little, so this order is less reliable. "
    "Tell me more about your studies, projects and interests for a better comparison."
)
NO_RANKING_NOTE = (
    "Note: the ranking is not available right now, so the results are not ordered. "
    "The fit levels come from the matches alone."
)


def build_profile_basis(profile: dict) -> dict:
    """The facts of the profile that a fit result depends on."""
    return {field_name: profile[field_name] for field_name in PROFILE_FIT_FIELDS}


def build_student_text(profile: dict) -> str:
    """Builds the sentence about the student that the reranker compares with each record.

    It is built by code from the stored profile, so nothing is added that the
    student did not say.
    """
    opening = f"A {profile['degree_level']} student" if profile["degree_level"] else "A student"
    if profile["field"]:
        opening += f" in {profile['field']}"
    parts = [opening + "."]
    if profile["interests"]:
        parts.append(f"Research interests: {profile['interests']}.")
    if profile["skills_and_projects"]:
        parts.append(f"Skills and projects: {profile['skills_and_projects']}.")
    return " ".join(parts)


def describe_student(profile: dict) -> str:
    """The line that tells the student which facts the fit was checked for."""
    labelled_values = [
        ("degree level", profile["degree_level"]),
        ("field", profile["field"]),
        ("interests", profile["interests"]),
        ("skills and projects", profile["skills_and_projects"]),
    ]
    return "; ".join(f"{label}: {value}" for label, value in labelled_values if value)


def join_fields(record: dict, field_names: list) -> str:
    """Joins some fields of a record into one normalised text, to look for quotes in."""
    values = []
    for field_name in field_names:
        value = record.get(field_name)
        if isinstance(value, list):
            values.extend(str(item) for item in value)
        elif value:
            values.append(str(value))
    return normalise_for_comparison(" ".join(values))


def find_degree_level_fit(profile: dict, programme: dict) -> str:
    """Compares the student's degree level with the levels the programme is for."""
    programme_levels = programme.get("degree_level") or []
    if not programme_levels:
        return LEVEL_NOT_STATED
    if profile["degree_level"] is None:
        return LEVEL_UNKNOWN
    return LEVEL_MATCHES if profile["degree_level"] in programme_levels else LEVEL_DOES_NOT_MATCH


def describe_level_fit(level_fit: str, profile: dict, programme: dict) -> str | None:
    """A ready sentence for the student when the degree level does not match."""
    if level_fit != LEVEL_DOES_NOT_MATCH:
        return None
    programme_levels = " and ".join(programme["degree_level"])
    return f"The programme is for {programme_levels} students, and the profile says {profile['degree_level']}."


def build_researcher_text(researcher: dict) -> str:
    """The text of a researcher that is compared with the student: topics and recent titles."""
    titles = [work["title"] for work in researcher.get("recent_works", [])]
    return "Research topics: " + ", ".join(researcher.get("research_topics", [])) + "\nRecent works: " + "; ".join(titles)


def rank_texts(student_text: str, texts: list) -> list | None:
    """Scores the texts against the student with the reranker. None when it is unavailable."""
    settings = load_settings_or_none()
    if settings is None or not texts:
        return None
    rerank_result = rerank_texts(student_text, texts, settings)
    return rerank_result["scores"] if rerank_result["status"] == "success" else None


def add_ranks(candidates: list, student_text: str) -> bool:
    """Writes fit_rank, ranked_among and has_connection into each candidate. Returns whether a ranking was made."""
    scores = rank_texts(student_text, [candidate["compare_text"] for candidate in candidates])
    for candidate in candidates:
        candidate.update({"fit_rank": None, "ranked_among": len(candidates), "has_connection": None})
    if scores is None:
        return not candidates
    best_first = sorted(zip(candidates, scores), key=lambda scored: scored[1], reverse=True)
    for position, (candidate, score) in enumerate(best_first, start=1):
        candidate.update({"fit_rank": position, "has_connection": score > NO_CONNECTION_MAX_SCORE})
    return True


def build_programme_candidate(result: dict, profile: dict) -> dict:
    """Builds what is known about one programme before the ranking."""
    programme = result["record"]
    level_fit = find_degree_level_fit(profile, programme)
    return {
        "number": result["number"],
        "kind": PROGRAMME,
        "name": programme["name"],
        "compare_text": build_entry_text(programme),
        "quote_text": join_fields(programme, PROGRAMME_QUOTE_FIELDS),
        "degree_level_fit": level_fit,
        "level_note": describe_level_fit(level_fit, profile, programme),
        "record": {
            field_name: programme[field_name]
            for field_name in PROGRAMME_FIT_FIELDS
            if programme.get(field_name) not in (None, "", [])
        },
    }


def build_researcher_candidate(result: dict) -> dict:
    """Builds what is known about one researcher before the ranking."""
    researcher = result["record"]
    titles = [work["title"] for work in researcher.get("recent_works", [])]
    record = {
        "institutions": researcher.get("institutions", []),
        "research_topics": researcher.get("research_topics", []),
        "recent_work_titles": titles,
    }
    return {
        "number": result["number"],
        "kind": RESEARCHER,
        "name": researcher["name"],
        "compare_text": build_researcher_text(researcher),
        "quote_text": join_fields(record, ["research_topics", "recent_work_titles"]),
        "degree_level_fit": None,
        "level_note": None,
        "record": record,
    }


def find_all_candidates(tool_context: ToolContext, profile: dict, asked_numbers: list) -> dict:
    """Collects every result that takes part in the ranking: what Discovery passed on, and the asked numbers."""
    state = tool_context.state
    programmes = []
    for position in range(1, len(state.get(NUMBERED_IDS_STATE_KEY, [])) + 1):
        result = find_result(tool_context, position)
        is_asked = result["number"] in asked_numbers
        if is_asked or is_on_shortlist(state, result["number"], result["record"]["match_strength"]):
            programmes.append(build_programme_candidate(result, profile))
    researchers = []
    for position in range(1, len(state.get(NUMBERED_RESEARCHER_IDS_STATE_KEY, [])) + 1):
        result = find_result(tool_context, format_researcher_number(position))
        if result["number"] in asked_numbers or is_on_shortlist(state, result["number"]):
            researchers.append(build_researcher_candidate(result))
    return {"programmes": programmes, "researchers": researchers}


def pick_to_hand_out(tool_context: ToolContext, candidates: list, asked_numbers: list, profile_basis: dict) -> list:
    """Picks the asked results, or every result without a current fit result."""
    if asked_numbers:
        return [candidate for candidate in candidates if candidate["number"] in asked_numbers]
    saved_results = tool_context.state.get(FIT_STATE_KEY, {})
    waiting = []
    for candidate in candidates:
        saved = saved_results.get(candidate["number"])
        # A result that was made for an older profile is done again.
        if saved is None or saved["profile_basis"] != profile_basis:
            waiting.append(candidate)
    return waiting[:MAX_RESULTS_PER_CALL]


def build_for_agent(candidate: dict) -> dict:
    """Builds what the agent reads about one result."""
    for_agent = {
        "number": candidate["number"],
        "name": candidate["name"],
        "fit_rank": candidate["fit_rank"],
        "ranked_among": candidate["ranked_among"],
        "has_connection": candidate["has_connection"],
        "record": candidate["record"],
    }
    if candidate["kind"] == PROGRAMME:
        for_agent["degree_level_fit"] = candidate["degree_level_fit"]
    return for_agent


def get_results_to_fit(tool_context: ToolContext, numbers: Optional[list[str]] = None) -> dict:
    """Orders the found programmes and researchers by how well they match the student, and returns them.

    Call this first. It reads the student profile and the results that were
    found. It runs no search.

    Args:
        numbers: Optional. Leave it out to get every result that has no fit result
            yet. Pass numbers such as ["3", "R1"] only when the student asked about
            specific results.

    Returns:
        A dict with "status". On success it also holds:
        - student: the student's degree_level, field, interests and
          skills_and_projects. Quotes for student_words come from the last three.
        - checked_for: the same facts as one ready line for your answer.
        - programmes and researchers: one item per result, with number, name and
          record (the facts you may quote from). fit_rank says where the result
          stands among ranked_among results of its kind, 1 being the best match.
          has_connection false means no link was found between the student and
          the result. A programme also has degree_level_fit: "matches",
          "does_not_match", "not_stated" or "unknown".
        - not_found: asked numbers that do not exist.
        - notes: ready sentences for the student. Show each one as it is.
        When the profile says nothing to compare, the dict holds "status": "error",
        an "error_message" and "missing". Then ask the student for those and stop.
    """
    profile = read_profile(tool_context.state)
    missing = find_missing_for_search(profile)
    if missing:
        return {
            "status": "error",
            "error_message": "The student profile is incomplete. Ask the student for: " + ", ".join(missing) + ".",
            "missing": missing,
        }

    asked_numbers = [str(number).strip().upper() for number in numbers or []]
    not_found = [number for number in asked_numbers if find_result(tool_context, number) is None]
    profile_basis = build_profile_basis(profile)
    student_text = build_student_text(profile)
    candidates = find_all_candidates(tool_context, profile, asked_numbers)

    notes = []
    ranked_programmes = add_ranks(candidates["programmes"], student_text)
    ranked_researchers = add_ranks(candidates["researchers"], student_text)
    if not (ranked_programmes and ranked_researchers):
        notes.append(NO_RANKING_NOTE)
    quote_words = " ".join(str(profile[field_name] or "") for field_name in PROFILE_QUOTE_FIELDS).split()
    if len(quote_words) < MIN_INTEREST_WORDS:
        notes.append(SHORT_PROFILE_NOTE)

    all_candidates = candidates["programmes"] + candidates["researchers"]
    handed_out = pick_to_hand_out(tool_context, all_candidates, asked_numbers, profile_basis)
    handed_out.sort(key=lambda candidate: (candidate["kind"] != PROGRAMME, candidate["fit_rank"] or 0))
    tool_context.state[FIT_PENDING_STATE_KEY] = {
        candidate["number"]: {
            field_name: candidate[field_name]
            for field_name in (
                "kind", "name", "fit_rank", "ranked_among", "has_connection", "degree_level_fit", "level_note", "quote_text",
            )
        } | {"profile_basis": profile_basis}
        for candidate in handed_out
    }
    if not handed_out:
        notes.append("There is nothing to compare. No result is waiting for a fit check.")
    return {
        "status": "success",
        "student": profile_basis,
        "checked_for": describe_student(profile),
        "programmes": [build_for_agent(candidate) for candidate in handed_out if candidate["kind"] == PROGRAMME],
        "researchers": [build_for_agent(candidate) for candidate in handed_out if candidate["kind"] == RESEARCHER],
        "not_found": not_found,
        "notes": notes,
    }


def check_quote(label: str, quote, source_text: str, source_name: str) -> str | None:
    """Checks that a quote is real. Returns what is wrong, or None when it is fine."""
    if not isinstance(quote, str) or len(quote.strip()) < MIN_QUOTE_CHARACTERS:
        return f"{label} is missing or too short."
    if normalise_for_comparison(quote) not in source_text:
        return f"{label} '{quote.strip()}' was not found in {source_name}. Copy the words exactly, or leave this match out."
    return None


def find_match_source(student_words: str, profile: dict) -> str | None:
    """Says which field of the profile a quote comes from. None when it is in none."""
    quote = normalise_for_comparison(student_words)
    for field_name in MATCH_SOURCES:
        if quote in normalise_for_comparison(profile[field_name] or ""):
            return field_name
    return None


def check_matches(matches, profile_text: str, record_text: str) -> str | None:
    """Checks every match of one fit. Returns what is wrong, or None when all are fine."""
    if not isinstance(matches, list) or len(matches) > MAX_MATCHES:
        return f"matches must be a list of at most {MAX_MATCHES} items."
    seen_student_words = []
    for match in matches:
        if not isinstance(match, dict):
            return "Each match must be an object with student_words and record_words."
        problem = check_quote("student_words", match.get("student_words"), profile_text, "the student's profile")
        problem = problem or check_quote("record_words", match.get("record_words"), record_text, "the record of this result")
        if problem:
            return problem
        student_words = normalise_for_comparison(match["student_words"])
        if student_words in seen_student_words:
            return f"Two matches use the same student_words '{match['student_words'].strip()}'. Each match needs its own."
        seen_student_words.append(student_words)
    return None


def check_missing(missing) -> str | None:
    """Checks the list of things the profile does not show. Returns what is wrong, or None."""
    if not isinstance(missing, list) or len(missing) > MAX_MISSING:
        return f"missing must be a list of at most {MAX_MISSING} short texts."
    for item in missing:
        problem = check_text("A missing item", item, MIN_MISSING_CHARACTERS, MAX_MISSING_CHARACTERS)
        if problem:
            return problem
    return None


def decide_fit_level(match_sources: list, has_connection: bool | None) -> str:
    """Sets the fit level from where the checked matches come from and the reranker's signal.

    - weak: nothing matches, or the reranker found no link at all.
    - strong: the result works on something the student named as a research interest.
    - partial: only the field of study or a skill matches.
    The number of matches plays no part, so the level does not change with how
    many quotes the agent happens to write.
    """
    if not match_sources or has_connection is False:
        return WEAK
    return STRONG if INTERESTS in match_sources else PARTIAL


def save_fits(fits: list[dict], tool_context: ToolContext) -> dict:
    """Saves your reasons for the fit of each result. Call it once with all of them.

    Args:
        fits: One item per result that get_results_to_fit returned. Each item is
            an object with:
            - number: the number of the result, exactly as you received it.
            - matches: a list of at most 4 links between the student and the result.
              Each is an object with student_words (words copied exactly from the
              student's field, interests or skills_and_projects) and record_words
              (words copied exactly from the record of this result). Use an empty
              list when nothing links them.
            - missing: a list of at most 3 short texts. Each names something the
              record asks for or works on that the profile does not show. Use an
              empty list when there is nothing.
            - explanation: one or two plain sentences for the student on why this
              fits or does not fit. Do not write links, dates or money amounts.

    Returns:
        A dict with "status": "success" and:
        - saved: the saved results, each with number, name, fit_level ("strong",
          "partial" or "weak"), fit_rank, ranked_among and, when the degree level
          does not match, a level_note. The level is set by the system from which
          part of the profile your checked matches quote.
        - rejected: items that were not saved, each with number and reason. Correct
          them and call this tool again with only the corrected items.
        - still_waiting: numbers that were handed to you and have no result yet.
    """
    if not isinstance(fits, list) or not fits:
        return {"status": "error", "error_message": "fits must be a list with at least one item."}

    pending = dict(tool_context.state.get(FIT_PENDING_STATE_KEY, {}))
    saved_results = dict(tool_context.state.get(FIT_STATE_KEY, {}))
    profile = read_profile(tool_context.state)
    profile_text = join_fields(profile, PROFILE_QUOTE_FIELDS)
    saved = []
    rejected = []
    for fit in fits:
        if not isinstance(fit, dict):
            rejected.append({"number": None, "reason": "Each item must be an object."})
            continue
        number = str(fit.get("number", "")).strip().upper()
        if number not in pending:
            rejected.append({"number": number, "reason": "This number was not handed out by get_results_to_fit."})
            continue
        matches = fit.get("matches", [])
        missing = fit.get("missing", [])
        problem = (
            check_matches(matches, profile_text, pending[number]["quote_text"])
            or check_missing(missing)
            or check_text("explanation", fit.get("explanation"), MIN_EXPLANATION_CHARACTERS, MAX_EXPLANATION_CHARACTERS)
        )
        if problem:
            rejected.append({"number": number, "reason": problem})
            continue

        checked = pending.pop(number)
        match_sources = [find_match_source(match["student_words"], profile) for match in matches]
        fit_level = decide_fit_level(match_sources, checked["has_connection"])
        saved_results[number] = {
            "number": number,
            "kind": checked["kind"],
            "name": checked["name"],
            "fit_level": fit_level,
            "fit_rank": checked["fit_rank"],
            "ranked_among": checked["ranked_among"],
            "has_connection": checked["has_connection"],
            "degree_level_fit": checked["degree_level_fit"],
            "level_note": checked["level_note"],
            "matches": [
                {
                    "student_words": match["student_words"].strip(),
                    "record_words": match["record_words"].strip(),
                    "profile_field": match_source,
                }
                for match, match_source in zip(matches, match_sources)
            ],
            "missing": [item.strip() for item in missing],
            "explanation": fit["explanation"].strip(),
            "profile_basis": checked["profile_basis"],
        }
        saved_entry = {
            "number": number,
            "name": checked["name"],
            "fit_level": fit_level,
            "fit_rank": checked["fit_rank"],
            "ranked_among": checked["ranked_among"],
        }
        if checked["level_note"]:
            saved_entry["level_note"] = checked["level_note"]
        saved.append(saved_entry)

    tool_context.state[FIT_STATE_KEY] = saved_results
    tool_context.state[FIT_PENDING_STATE_KEY] = pending
    return {"status": "success", "saved": saved, "rejected": rejected, "still_waiting": list(pending)}
