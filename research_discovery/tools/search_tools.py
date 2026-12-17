"""The search tool that finds programmes, and the lookup tool that reads one found programme.

The model never sees a programme's id. Every result gets a number, and the number
is what the model shows and passes back. The ids stay in session state, where only
code reads them. A model can mistype a long id, and it cannot mistype what it never sees.
"""

import datetime
import re
from typing import Optional

from google.adk.tools import ToolContext

from research_discovery.config import load_settings_or_none
from research_discovery.rag.ingestion import ingest_opportunities, load_opportunities
from research_discovery.rag.retrieval import retrieve_opportunities
from research_discovery.tools.date_tools import compute_opening_status
from research_discovery.tools.eligibility_tools import normalise_country
from research_discovery.tools.shortlist import MATCHES_WORTH_ANALYSING, PROGRAMME, add_search_round, note_search_problem

MAX_RESULTS = 10

# When the agent's search words give no strong match, code searches again for each stored interest on its own.
MAX_INTERESTS_SEARCHED = 3
MIN_INTEREST_CHARACTERS = 2
INTEREST_SEPARATORS = re.compile(r",|;|\n|\band\b")

# Session state keys. Later agents read the full entries from here.
DETAILS_STATE_KEY = "opportunity_details"
LAST_RESULT_IDS_STATE_KEY = "last_search_result_ids"
# The ids of every programme found in this conversation, in the order they were first
# found. The number of a programme is its place in this list, counted from 1.
NUMBERED_IDS_STATE_KEY = "numbered_opportunity_ids"

DEGREE_LEVEL_ALIASES = {
    "bachelor": "bachelor",
    "bachelors": "bachelor",
    "bsc": "bachelor",
    "undergraduate": "bachelor",
    "master": "master",
    "masters": "master",
    "msc": "master",
    "doctoral": "doctoral",
    "doctorate": "doctoral",
    "phd": "doctoral",
}


def normalise_degree_level(degree_level: str) -> str | None:
    """Maps what the model wrote to bachelor, master or doctoral. None when it fits none."""
    cleaned = degree_level.strip().lower().replace("'", "").replace(".", "")
    return DEGREE_LEVEL_ALIASES.get(cleaned)


def run_search(
    query: str,
    countries: list[str] | None,
    degree_levels: list[str] | None,
) -> dict:
    """Runs the embedding and reranker search. Returns an error dict when it cannot run."""
    settings = load_settings_or_none()
    if settings is None:
        return {"status": "error", "error_message": "settings are incomplete"}

    # Cheap when nothing changed. It also builds the index when setup was skipped.
    index_result = ingest_opportunities(settings)
    if index_result["status"] != "success":
        return index_result

    return retrieve_opportunities(query, settings, countries, degree_levels, MAX_RESULTS)


def read_stored_interests(tool_context: ToolContext) -> str | None:
    """Reads the interests from the stored student profile.

    The state key is written out here, because profile_tools imports this
    module and so cannot be imported from it.
    """
    return (tool_context.state.get("student_profile") or {}).get("interests")


def split_interests(interests: str | None) -> list:
    """Splits the stored interests into single topics: "particle physics and detectors" gives two."""
    parts = [part.strip() for part in INTEREST_SEPARATORS.split(interests or "")]
    return [part for part in parts if len(part) >= MIN_INTEREST_CHARACTERS][:MAX_INTERESTS_SEARCHED]


def merge_search_results(result_lists: list) -> list:
    """Keeps every programme once, with its best score, best first."""
    best_results = {}
    for results in result_lists:
        for result in results:
            programme_id = result["entry"]["id"]
            kept = best_results.get(programme_id)
            if kept is None or (result["rerank_score"] or 0) > (kept["rerank_score"] or 0):
                best_results[programme_id] = result
    ordered = sorted(best_results.values(), key=lambda result: result["rerank_score"] or 0, reverse=True)
    return ordered[:MAX_RESULTS]


def search_each_interest(found: dict, interests: list, countries: list | None, degree_levels: list | None) -> dict:
    """Searches again for each of the student's interests on its own, and merges everything.

    Why: the reranker scores a programme against the whole search phrase. A
    long phrase with two topics and a kind of position, such as "particle
    physics detector development research internship", made a particle physics
    programme a weak match. "particle physics" alone finds it.

    Returns the merged search result and the interests that were searched.
    """
    result_lists = [found["results"]]
    searched_interests = []
    for interest in interests:
        retried = run_search(interest, countries, degree_levels)
        if retried["status"] == "success":
            result_lists.append(retried["results"])
            searched_interests.append(interest)
    merged_results = merge_search_results(result_lists)
    merged = {
        **found,
        "results": merged_results,
        "strong_match_count": sum(1 for result in merged_results if result["match_strength"] == "strong"),
    }
    return {"found": merged, "searched_interests": searched_interests}


def build_detail(result: dict, today: datetime.date) -> dict:
    """Builds the full record that is saved in session state for one result."""
    entry = result["entry"]
    return {
        **entry,
        **compute_opening_status(entry, today),
        "match_strength": result["match_strength"],
        "unknown_filter_fields": result["unknown_filter_fields"],
    }


def build_short_result(detail: dict) -> dict:
    """Picks the few fields the model needs to list a result. The id is left out on purpose."""
    return {
        "number": detail["number"],
        "name": detail["name"],
        "institution": detail["university"],
        "country": detail["country"],
        "topic": detail["topic"],
        "degree_level": detail["degree_level"],
        "opening_status": detail["opening_status"],
        "application_deadline": detail["application_deadline"],
        "deadline_status": detail["deadline_status"],
        "deadline_cycle": detail["deadline_cycle"],
        "official_link": detail["official_link"],
        "last_checked": detail["last_checked"],
        "match_strength": detail["match_strength"],
        "unknown_filter_fields": detail["unknown_filter_fields"],
    }


def add_numbers(tool_context: ToolContext, details: list[dict]) -> None:
    """Gives every result its number and saves the numbered list in session state.

    A programme found again by a later search keeps the number it already has.
    A new programme gets the next free number.
    """
    numbered_ids = list(tool_context.state.get(NUMBERED_IDS_STATE_KEY, []))
    for detail in details:
        if detail["id"] not in numbered_ids:
            numbered_ids.append(detail["id"])
        detail["number"] = numbered_ids.index(detail["id"]) + 1
    tool_context.state[NUMBERED_IDS_STATE_KEY] = numbered_ids


def save_details_in_state(tool_context: ToolContext, details: list[dict]) -> None:
    """Saves the full records in session state, keeping the ones from earlier searches."""
    saved_details = dict(tool_context.state.get(DETAILS_STATE_KEY, {}))
    for detail in details:
        saved_details[detail["id"]] = detail
    tool_context.state[DETAILS_STATE_KEY] = saved_details
    tool_context.state[LAST_RESULT_IDS_STATE_KEY] = [detail["id"] for detail in details]


def search_opportunities(
    query: str,
    tool_context: ToolContext,
    countries: Optional[list[str]] = None,
    degree_level: Optional[str] = None,
) -> dict:
    """Searches the stored collection of real research programmes and internships in Europe.

    Always use this tool to find programmes. Never name a programme from memory.

    Args:
        query: What the student is looking for, in plain words. Describe the field and
            the kind of programme, for example "radio astronomy summer internship".
            Do not put the country or the degree level here. Use the other arguments.
        countries: Optional. Only search these countries, as English names, for example
            ["Finland", "Sweden"]. Leave it out to search all of Europe.
        degree_level: Optional. The student's level: "bachelor", "master" or "doctoral".
            Leave it out when the level is not known.

    Returns:
        A dict with "status". On success it also holds:
        - results: up to 10 programmes, best match first. Each has number, name, institution,
          country, topic, degree_level, opening_status (open, expected or none_advertised),
          application_deadline with deadline_status (confirmed or estimated) and
          deadline_cycle, official_link, last_checked and match_strength.
        - number on each result: the number that identifies the programme. Always show it
          and never change it. A programme keeps its number for the whole conversation,
          so the numbers of a later search can have gaps or be out of order.
        - strong_match_count: how many results are strong matches. When it is 0, tell the
          student that nothing in the collection clearly matches. Do not present weak
          matches as good finds.
        - match_strength on each result: "strong", "weak", or "not_scored" when the
          results could not be scored. Treat "not_scored" as uncertain.
        - unknown_filter_fields on each result: a filter the programme passed only because
          its own country or degree level is not stated. Tell the student to check it.
        - countries_not_in_collection: asked countries for which no programme is stored.
        - also_searched_for: filled when your words gave no strong match. The tool then
          searched again for each of the student's stored interests on its own, and the
          results hold the best of all these searches. You need not search again for them.
        The full record of every result is saved in session state, so details of a result
        can be read later without a new search.
        On failure the dict holds "status": "error" and an "error_message". Then tell the
        student the search is unavailable. Do not answer with programmes from memory.
    """
    if not query or not query.strip():
        return {"status": "error", "error_message": "The query is empty. Describe what to look for."}

    degree_levels = None
    if degree_level:
        normalised_level = normalise_degree_level(degree_level)
        if normalised_level is None:
            return {
                "status": "error",
                "error_message": "degree_level must be bachelor, master or doctoral.",
            }
        degree_levels = [normalised_level]

    entries = load_opportunities()
    known_countries = sorted({entry["country"] for entry in entries if entry["country"]})
    wanted_countries = [normalise_country(country, known_countries) for country in countries or []]
    countries_not_in_collection = [
        country for country in wanted_countries if country not in known_countries
    ]

    found = run_search(query.strip(), wanted_countries or None, degree_levels)
    if found["status"] != "success":
        note_search_problem(tool_context.state, PROGRAMME, found["error_message"])
        return {
            "status": "error",
            "error_message": "The programme search is unavailable right now: "
            + found["error_message"],
        }

    # No strong match for a scored search: code tries each stored interest on its own before giving up.
    searched_interests = []
    if found["strong_match_count"] == 0 and found.get("reranked"):
        interests = split_interests(read_stored_interests(tool_context))
        retried = search_each_interest(found, interests, wanted_countries or None, degree_levels)
        found = retried["found"]
        searched_interests = retried["searched_interests"]

    today = datetime.date.today()
    details = [build_detail(result, today) for result in found["results"]]
    add_numbers(tool_context, details)
    save_details_in_state(tool_context, details)
    # The good matches of this search, best first. Code picks from them what is passed on.
    good_match_numbers = [detail["number"] for detail in details if detail["match_strength"] in MATCHES_WORTH_ANALYSING]
    add_search_round(tool_context.state, PROGRAMME, good_match_numbers)

    return {
        "status": "success",
        "result_count": len(details),
        "strong_match_count": found["strong_match_count"],
        "countries_not_in_collection": countries_not_in_collection,
        "also_searched_for": searched_interests,
        "results": [build_short_result(detail) for detail in details],
    }


def find_id_for_number(tool_context: ToolContext, number: int) -> str | None:
    """Returns the id of the programme with this number, or None when no result has it."""
    numbered_ids = tool_context.state.get(NUMBERED_IDS_STATE_KEY, [])
    if 1 <= number <= len(numbered_ids):
        return numbered_ids[number - 1]
    return None


def get_opportunity_details(number: str, tool_context: ToolContext) -> dict:
    """Returns the full stored record of one programme that an earlier search found.

    Use this when the student asks about a result by its number, for example
    "explain number 5" or "tell me more about 3". It reads what the search already
    saved, so it is fast and runs no new search.

    Args:
        number: The number of the programme exactly as the student wrote it, for
            example "5". Pass "R2" as "R2" and never drop the letter. A number that
            starts with R is a researcher and is not found by this tool.

    Returns:
        A dict with "status". On success it also holds:
        - number: the number that was asked for.
        - opportunity: every stored field of the programme, such as funding, duration,
          required_skills, visa_support, nationality_limits, notes, opening_status
          with status_reason, the dates and the official_link.
        On failure the dict holds "status": "error" and an "error_message" that says
        which numbers exist. Then ask the student which result they mean. Do not guess.
    """
    if str(number).strip().upper().startswith("R"):
        return {
            "status": "error",
            "error_message": f"{number} is a researcher, not a programme. Use get_researcher_details for researchers.",
        }
    try:
        wanted_number = int(number)
    except (TypeError, ValueError):
        return {"status": "error", "error_message": "number must be a whole number, for example 5."}

    numbered_ids = tool_context.state.get(NUMBERED_IDS_STATE_KEY, [])
    if not numbered_ids:
        return {"status": "error", "error_message": "No programmes have been found yet. Run a search first."}

    opportunity_id = find_id_for_number(tool_context, wanted_number)
    if opportunity_id is None:
        return {
            "status": "error",
            "error_message": f"No result has number {wanted_number}. The numbers go from 1 to {len(numbered_ids)}.",
        }

    detail = tool_context.state[DETAILS_STATE_KEY][opportunity_id]
    opportunity = {field_name: value for field_name, value in detail.items() if field_name != "id"}
    return {"status": "success", "number": wanted_number, "opportunity": opportunity}
