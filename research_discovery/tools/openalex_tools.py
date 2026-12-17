"""Function tools that find researchers through the OpenAlex API.

OpenAlex is an open database of researchers and their papers.

How researchers are ranked: by the number of recent articles on the topic that were
written by a small team. Total citations are not used, because they put members of
very large collaborations first (thousands of authors on one paper), and those are
not the people a student would write to.

Only articles that mention one of the asked words are counted. An OpenAlex topic
can be much broader than what the student asked for. "Pulsars and Gravitational
Waves Research" is one topic, and without this rule a search for pulsars returns
the most active gravitational-wave researchers.

Every researcher gets a number such as R1. The model shows and passes back that
number. The full records stay in session state.
"""

import datetime
import re
from typing import Optional

import requests
from google.adk.tools import ToolContext

from research_discovery.config import SEARCH_CONTINENT, load_settings_or_none
from research_discovery.tools.countries import COUNTRY_CODES
from research_discovery.tools.eligibility_tools import normalise_country
from research_discovery.tools.shortlist import RESEARCHER, add_search_round, note_search_problem

OPENALEX_API_BASE = "https://api.openalex.org"
REQUEST_TIMEOUT_SECONDS = 30
REQUEST_HEADERS = {"User-Agent": "research-discovery-course-project/0.1"}

MAX_RESEARCHERS = 5
MAX_INSTITUTIONS_PER_RESEARCHER = 2
MAX_TOPICS_PER_RESEARCHER = 3
RECENT_WORKS_PER_RESEARCHER = 2
RECENT_WORKS_TO_FETCH = 50

# The ranking counts works on the topic from this many years back until today.
ACTIVITY_YEARS = 4
# A work only counts when it has at most this many authors.
MAX_TEAM_SIZE = 15
# Data sets and other records are left out of the count.
COUNTED_WORK_TYPES = "article|preprint"
# How many of the most active authors are looked at before the place filter is applied.
CANDIDATE_AUTHORS = 40

BUDGET_SPENT_STATUS = 429
AUTHOR_ID_PREFIX = "https://openalex.org/A"

# The asked topic is split into words with this pattern: runs of letters and digits.
WORD_PATTERN = re.compile(r"[^\W_]+")
# Two letters are kept, because "AI" and "5G" are topic words.
MIN_TOPIC_WORD_LENGTH = 2
JOINING_WORDS = ("and", "the", "for", "with", "from", "into", "of", "in", "on", "to", "an", "as", "at", "by", "or")

# Session state keys. The number of a researcher is the place in the list, counted from 1.
RESEARCHER_DETAILS_STATE_KEY = "researcher_details"
NUMBERED_RESEARCHER_IDS_STATE_KEY = "numbered_researcher_ids"
# Researchers are shown as R1, R2 and so on, so they are not mixed up with programme numbers.
RESEARCHER_NUMBER_PREFIX = "R"

def build_request_headers(api_key: str | None) -> dict:
    """Returns the request headers. The key travels in a header, never in the address."""
    headers = dict(REQUEST_HEADERS)
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


def describe_failed_status(status_code: int) -> str:
    """Turns a failed HTTP status into a message the agent can pass on to the student."""
    if status_code == BUDGET_SPENT_STATUS:
        return (
            "The free daily OpenAlex limit is used up. It resets at midnight UTC. "
            "A free OpenAlex key in .env gives a larger limit of its own."
        )
    return f"OpenAlex answered with status {status_code}."


def call_openalex(path: str, params: dict, api_key: str | None) -> dict:
    """Sends one GET request to OpenAlex and returns a dict with a status field."""
    try:
        response = requests.get(
            OPENALEX_API_BASE + path,
            params=params,
            headers=build_request_headers(api_key),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as error:
        return {
            "status": "error",
            "error_message": f"OpenAlex could not be reached ({type(error).__name__}).",
        }

    if response.status_code != 200:
        return {"status": "error", "error_message": describe_failed_status(response.status_code)}
    return {"status": "success", "data": response.json()}


def shorten_id(openalex_url: str) -> str:
    """Cuts 'https://openalex.org/T12450' down to 'T12450'."""
    return openalex_url.rsplit("/", 1)[-1]


def find_first_counted_year() -> int:
    """Returns the first year whose works count in the ranking."""
    return datetime.date.today().year - ACTIVITY_YEARS


def build_place_filter(field_prefix: str, country_codes: list[str]) -> str | None:
    """Builds the filter that keeps a search in the asked countries, or in the search region.

    field_prefix is the OpenAlex field that holds institutions. It differs between
    works ("authorships.institutions") and authors ("last_known_institutions").
    Returns None when there is no limit, which means the whole world.
    """
    if country_codes:
        return f"{field_prefix}.country_code:{'|'.join(country_codes)}"
    if SEARCH_CONTINENT:
        return f"{field_prefix}.continent:{SEARCH_CONTINENT}"
    return None


def find_topic_words(topic: str) -> list[str]:
    """Splits the asked topic into single words: "Radio astronomy and pulsars" gives radio, astronomy, pulsars.

    Only letters and digits are kept, so nothing in the topic can change the
    request that is sent to OpenAlex. Joining words and very short words say
    nothing about a topic and are left out.
    """
    topic_words = []
    for word in WORD_PATTERN.findall(topic.lower()):
        if len(word) >= MIN_TOPIC_WORD_LENGTH and word not in JOINING_WORDS and word not in topic_words:
            topic_words.append(word)
    return topic_words


def build_mention_filter(topic_words: list[str]) -> str | None:
    """The filter that keeps a work only when its title or abstract mentions one of the words.

    OpenAlex reads "|" between the words as "or", and it also finds other forms
    of a word, so "pulsars" finds "pulsar" too. None when there are no words.
    """
    if not topic_words:
        return None
    return "title_and_abstract.search:" + "|".join(topic_words)


def build_counted_work_filters(topic_id: str, topic_words: list[str] | None = None) -> list[str]:
    """The filters that decide which works count as recent work on a topic by a small team.

    With topic_words, a work counts only when it mentions one of them.
    """
    filters = [
        f"topics.id:{topic_id}",
        f"from_publication_date:{find_first_counted_year()}-01-01",
        f"authors_count:<{MAX_TEAM_SIZE + 1}",
        f"type:{COUNTED_WORK_TYPES}",
    ]
    mention_filter = build_mention_filter(topic_words or [])
    if mention_filter:
        filters.append(mention_filter)
    return filters


def find_topic(topic: str, api_key: str | None) -> dict:
    """Finds the OpenAlex research topic that best matches the words. None when nothing matches."""
    result = call_openalex(
        "/topics",
        {"search": topic, "per_page": 1, "select": "id,display_name"},
        api_key,
    )
    if result["status"] != "success":
        return result
    found_topics = result["data"]["results"]
    return {"status": "success", "topic": found_topics[0] if found_topics else None}


def count_recent_works_by_author(
    topic_id: str, country_codes: list[str], api_key: str | None, topic_words: list[str] | None = None
) -> dict:
    """Counts, for every author, the recent small-team works on the topic.

    Returns {"status": "success", "work_counts": {author id: count}}, most active first.
    The place filter here keeps works with at least one author in the place. Such a
    work can have co-authors elsewhere, so find_authors applies the place again.
    With topic_words, only works that mention one of them are counted.
    """
    filters = build_counted_work_filters(topic_id, topic_words)
    place_filter = build_place_filter("authorships.institutions", country_codes)
    if place_filter:
        filters.append(place_filter)

    result = call_openalex(
        "/works",
        {"filter": ",".join(filters), "group_by": "authorships.author.id"},
        api_key,
    )
    if result["status"] != "success":
        return result

    work_counts = {}
    for group in result["data"]["group_by"]:
        if str(group["key"]).startswith(AUTHOR_ID_PREFIX) and len(work_counts) < CANDIDATE_AUTHORS:
            work_counts[shorten_id(group["key"])] = group["count"]
    return {"status": "success", "work_counts": work_counts}


def find_authors(author_ids: list[str], country_codes: list[str], api_key: str | None) -> dict:
    """Loads these authors, keeping only the ones whose own institution is in the place."""
    filters = [f"openalex:{'|'.join(author_ids)}"]
    place_filter = build_place_filter("last_known_institutions", country_codes)
    if place_filter:
        filters.append(place_filter)
    return call_openalex(
        "/authors",
        {
            "filter": ",".join(filters),
            "per_page": CANDIDATE_AUTHORS,
            "select": "id,display_name,orcid,works_count,cited_by_count,last_known_institutions,topics",
        },
        api_key,
    )


def pick_most_active(authors: list[dict], work_counts: dict) -> list[dict]:
    """Orders authors by their recent works on the topic and keeps the first few.

    An author with no known institution is left out. A student could not find
    out where that person works, and such records are often errors in the data.
    """
    located_authors = [author for author in authors if author["last_known_institutions"]]
    ordered_authors = sorted(located_authors, key=lambda author: -work_counts[shorten_id(author["id"])])
    return ordered_authors[:MAX_RESEARCHERS]


def find_active_authors(topic_id: str, country_codes: list[str], api_key: str | None, topic_words: list[str]) -> dict:
    """Finds the most active authors on the topic in the place.

    Returns {"status": "success", "authors": [...], "work_counts": {...}, "found_works": bool}.
    found_works says whether any counted work exists at all. It is False when
    nothing was published, and True when works exist but no author is based in the place.
    """
    count_result = count_recent_works_by_author(topic_id, country_codes, api_key, topic_words)
    if count_result["status"] != "success":
        return count_result
    work_counts = count_result["work_counts"]
    if not work_counts:
        return {"status": "success", "authors": [], "work_counts": {}, "found_works": False}

    author_result = find_authors(list(work_counts), country_codes, api_key)
    if author_result["status"] != "success":
        return author_result
    authors = pick_most_active(author_result["data"]["results"], work_counts)
    return {"status": "success", "authors": authors, "work_counts": work_counts, "found_works": True}


def find_recent_works(
    author_ids: list[str], topic_id: str, api_key: str | None, topic_words: list[str] | None = None
) -> list[dict]:
    """Returns the newest counted works of these authors. An empty list when the call fails."""
    filters = build_counted_work_filters(topic_id, topic_words) + [f"author.id:{'|'.join(author_ids)}"]
    result = call_openalex(
        "/works",
        {
            "filter": ",".join(filters),
            "sort": "publication_date:desc",
            "per_page": RECENT_WORKS_TO_FETCH,
            "select": "id,display_name,publication_year,doi,authorships",
        },
        api_key,
    )
    if result["status"] != "success":
        return []
    return result["data"]["results"]


def pick_recent_works(author_url: str, works: list[dict]) -> list[dict]:
    """Picks the newest works in which this author appears."""
    own_works = [
        work for work in works
        if any(authorship["author"]["id"] == author_url for authorship in work["authorships"])
    ]
    return [
        {
            "title": work["display_name"],
            "year": work["publication_year"],
            "link": work["doi"] or work["id"],
        }
        for work in own_works[:RECENT_WORKS_PER_RESEARCHER]
    ]


def pick_institutions(author: dict, country_codes: list[str]) -> list[str]:
    """Names the researcher's institutions, the ones in the asked countries first."""
    preferred_codes = set(country_codes)
    institutions = author["last_known_institutions"] or []
    in_place = [i for i in institutions if (i["country_code"] or "").lower() in preferred_codes]
    elsewhere = [i for i in institutions if (i["country_code"] or "").lower() not in preferred_codes]
    return [
        f"{institution['display_name']} ({institution['country_code']})"
        for institution in (in_place + elsewhere)[:MAX_INSTITUTIONS_PER_RESEARCHER]
    ]


def build_researcher(author: dict, country_codes: list[str], work_counts: dict, works: list[dict]) -> dict:
    """Builds the record of one researcher that the tool returns."""
    return {
        "name": author["display_name"],
        "institutions": pick_institutions(author, country_codes),
        "research_topics": [
            topic["display_name"] for topic in (author["topics"] or [])[:MAX_TOPICS_PER_RESEARCHER]
        ],
        "recent_topic_works": work_counts[shorten_id(author["id"])],
        "works_count": author["works_count"],
        "cited_by_count": author["cited_by_count"],
        "recent_works": pick_recent_works(author["id"], works),
        "orcid": author["orcid"],
        "profile_link": author["id"],
    }


def format_researcher_number(position: int) -> str:
    """Turns 3 into 'R3'."""
    return f"{RESEARCHER_NUMBER_PREFIX}{position}"


def parse_researcher_number(number) -> int | None:
    """Turns 'R3', 'r3', '3' or 3 into 3. None when it is not a researcher number."""
    cleaned = str(number).strip().upper().removeprefix(RESEARCHER_NUMBER_PREFIX)
    return int(cleaned) if cleaned.isdigit() else None


def save_researchers_in_state(tool_context: ToolContext, researchers: list[dict]) -> None:
    """Gives every researcher a number and saves the records in session state.

    A researcher found again by a later search keeps the number they already have.
    """
    numbered_ids = list(tool_context.state.get(NUMBERED_RESEARCHER_IDS_STATE_KEY, []))
    saved_details = dict(tool_context.state.get(RESEARCHER_DETAILS_STATE_KEY, {}))
    for researcher in researchers:
        researcher_id = shorten_id(researcher["profile_link"])
        if researcher_id not in numbered_ids:
            numbered_ids.append(researcher_id)
        researcher["number"] = format_researcher_number(numbered_ids.index(researcher_id) + 1)
        saved_details[researcher_id] = researcher
    tool_context.state[NUMBERED_RESEARCHER_IDS_STATE_KEY] = numbered_ids
    tool_context.state[RESEARCHER_DETAILS_STATE_KEY] = saved_details


def note_failed_search(tool_context: ToolContext, failed_result: dict) -> dict:
    """Stores that the researcher search could not run, and returns the failure unchanged."""
    note_search_problem(tool_context.state, RESEARCHER, failed_result["error_message"])
    return failed_result


def find_country_codes(countries: list[str] | None) -> dict:
    """Maps country names to OpenAlex codes. An unknown name gives an error dict."""
    country_names = []
    for country in countries or []:
        if not country or not country.strip():
            continue
        country_name = normalise_country(country, list(COUNTRY_CODES))
        if country_name not in COUNTRY_CODES:
            return {
                "status": "error",
                "error_message": f"'{country}' is not a country name this tool knows.",
            }
        country_names.append(country_name)
    return {
        "status": "success",
        "country_names": country_names,
        "country_codes": [COUNTRY_CODES[country_name] for country_name in country_names],
    }


def join_with_or(words: list[str]) -> str:
    """Writes a list as plain text: "radio", "radio or pulsars", "radio, astronomy or pulsars"."""
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " or " + words[-1]


def describe_ranking(topic_words: list[str] | None = None) -> str:
    """Says in one sentence how the researchers are ordered, and which words a counted article mentions."""
    mention_part = f"that mention {join_with_or(topic_words)} and " if topic_words else "that "
    return (
        f"Ordered by the number of articles on this topic since {find_first_counted_year()} "
        f"{mention_part}have at most {MAX_TEAM_SIZE} authors. This shows who is active on the topic now."
    )


def find_researchers(
    topic: str,
    tool_context: ToolContext,
    countries: Optional[list[str]] = None,
) -> dict:
    """Finds real researchers who actively work on a topic, from the OpenAlex database.

    Use this for the "professors and groups" route. Never name a researcher from memory.
    Send only the research topic and the countries. Never send anything about the student.

    Args:
        topic: The research topic in two or three plain words, for example
            "radio astronomy" or "medical image analysis". Do not put a country here.
        countries: Optional. Only look in these countries, as English names, for
            example ["Finland", "Japan"]. Leave it out to search all countries.

    Returns:
        A dict with "status". On success it also holds:
        - matched_topic: the OpenAlex topic the words were matched to. Tell the student
          which topic was used, because it may be broader than what they asked.
        - counted_works_mention: the words of the topic. Only works that mention one
          of them were counted, so the list stays close to what was asked. It is
          empty when no such work exists and the whole topic was searched instead.
        - ranked_by: one sentence that says how the researchers are ordered.
        - researchers: up to 5 researchers, most active on the topic first. Each has
          number (such as R1), name, institutions, research_topics, recent_topic_works
          (how many recent works on the topic were counted), works_count, cited_by_count,
          recent_works (title, year, link; may be empty), orcid and profile_link
          (the researcher's OpenAlex page).
        - number on each researcher: always show it and never change it. A researcher
          keeps the number for the whole conversation.
        - note: set when no topic matched or nobody was found, so the list is empty.
        The list says who works on the topic, not who has an open position. Say
        "none advertised" unless a position was actually found.
        The full records are saved in session state for later questions.
        On failure the dict holds "status": "error" and an "error_message". Then tell
        the student that the researcher search is unavailable and give the reason.
    """
    if not topic or not topic.strip():
        return {"status": "error", "error_message": "The topic is empty."}

    place = find_country_codes(countries)
    if place["status"] != "success":
        return place
    country_codes = place["country_codes"]

    settings = load_settings_or_none() or {}
    api_key = settings.get("openalex_api_key")

    topic_result = find_topic(topic.strip(), api_key)
    if topic_result["status"] != "success":
        return note_failed_search(tool_context, topic_result)
    matched_topic = topic_result["topic"]

    answer = {
        "status": "success",
        "matched_topic": matched_topic["display_name"] if matched_topic else None,
        "countries": place["country_names"],
        "counted_works_mention": [],
        "ranked_by": describe_ranking(),
        "researchers": [],
        "note": None,
        "source": "OpenAlex (openalex.org)",
    }
    if matched_topic is None:
        answer["note"] = f"OpenAlex has no research topic matching '{topic.strip()}'. Try broader words."
        return answer

    topic_id = shorten_id(matched_topic["id"])
    topic_words = find_topic_words(topic)
    active = find_active_authors(topic_id, country_codes, api_key, topic_words)
    if active["status"] == "success" and not active["authors"] and topic_words:
        # Nobody has recent work that mentions the asked words. Then the whole topic is searched.
        topic_words = []
        active = find_active_authors(topic_id, country_codes, api_key, topic_words)
    if active["status"] != "success":
        return note_failed_search(tool_context, active)

    answer["counted_works_mention"] = topic_words
    answer["ranked_by"] = describe_ranking(topic_words)
    authors = active["authors"]
    work_counts = active["work_counts"]
    if not authors:
        answer["note"] = (
            "No researcher based in the asked place was found for this topic."
            if active["found_works"]
            else "No recent work on this topic was found in the asked place."
        )
        return answer

    works = find_recent_works([shorten_id(author["id"]) for author in authors], topic_id, api_key, topic_words)
    researchers = [build_researcher(author, country_codes, work_counts, works) for author in authors]
    save_researchers_in_state(tool_context, researchers)
    # The researchers of this search, most active first. Code picks from them what is passed on.
    add_search_round(tool_context.state, RESEARCHER, [researcher["number"] for researcher in researchers])
    answer["researchers"] = researchers
    return answer


def get_researcher_details(number: str, tool_context: ToolContext) -> dict:
    """Returns the stored record of one researcher that an earlier search found.

    Use this when the student asks about a researcher by number, for example
    "tell me more about R2". It reads what the search already saved, so it is fast
    and sends nothing to OpenAlex.

    Args:
        number: The number of the researcher as shown in the list, for example "R2".

    Returns:
        A dict with "status". On success it also holds:
        - researcher: the stored record, with number, name, institutions,
          research_topics, recent_topic_works, works_count, cited_by_count,
          recent_works, orcid and profile_link.
        On failure the dict holds "status": "error" and an "error_message" that says
        which numbers exist. Then ask the student which researcher they mean. Do not guess.
    """
    numbered_ids = tool_context.state.get(NUMBERED_RESEARCHER_IDS_STATE_KEY, [])
    if not numbered_ids:
        return {"status": "error", "error_message": "No researchers have been found yet. Run a search first."}

    position = parse_researcher_number(number)
    if position is None or not 1 <= position <= len(numbered_ids):
        return {
            "status": "error",
            "error_message": (
                f"No researcher has the number {number}. The numbers go from "
                f"{format_researcher_number(1)} to {format_researcher_number(len(numbered_ids))}."
            ),
        }

    researcher = tool_context.state[RESEARCHER_DETAILS_STATE_KEY][numbered_ids[position - 1]]
    return {"status": "success", "researcher": researcher}
