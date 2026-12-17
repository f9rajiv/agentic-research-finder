"""Looks up the country of a university in OpenAlex.

Why this exists. A student often says where they study and not where they
live. The profile then assumes that they live in the country of their
university, says so, and asks them to correct it. The country must be a fact,
so it comes from OpenAlex and not from the model's memory.

Only the name of the university is sent to OpenAlex. Nothing else about the
student leaves the system here.
"""

import re

from research_discovery.config import load_settings_or_none
from research_discovery.tools import openalex_tools
from research_discovery.tools.countries import COUNTRY_CODES

# OpenAlex gives a country as a two-letter code. Our table maps names to codes, so it is turned around.
COUNTRY_NAMES_BY_CODE = {code.lower(): name for name, code in COUNTRY_CODES.items()}

# How many search results are looked at.
MAX_CANDIDATES = 5
# OpenAlex also lists hospitals, companies and facilities. Only places of study count.
EDUCATION_TYPE = "education"
# Small words that do not tell two university names apart: "Oulu University" is "University of Oulu".
IGNORED_NAME_WORDS = {"of", "the", "at", "in", "and", "for"}

FOUND = "success"
NOT_FOUND = "not_found"
AMBIGUOUS = "ambiguous"


def find_name_words(name: str) -> frozenset:
    """Returns the words of a university name, in lower case and without the small words."""
    words = re.findall(r"[^\W\d_]+", name.lower())
    return frozenset(word for word in words if word not in IGNORED_NAME_WORDS)


def list_candidate_names(candidate: dict) -> list:
    """All names OpenAlex knows for one institution: its name, other spellings and acronyms."""
    names = [candidate.get("display_name") or ""]
    names += candidate.get("display_name_alternatives") or []
    names += candidate.get("display_name_acronyms") or []
    return names


def pick_country_code(university_name: str, candidates: list) -> str | None:
    """Returns the country code the candidates agree on, or None when they do not agree.

    Institutions with exactly the asked name count first. There is a
    "University of Georgia" in the United States and one in Georgia, and then
    no country is picked. With no exact name, every place of study among the
    results counts, and they must all be in one country.
    """
    places_of_study = [candidate for candidate in candidates if candidate.get("type") == EDUCATION_TYPE]
    asked_words = find_name_words(university_name)
    same_name = [
        candidate
        for candidate in places_of_study
        if any(find_name_words(name) == asked_words for name in list_candidate_names(candidate))
    ]
    country_codes = {
        (candidate.get("country_code") or "").lower()
        for candidate in (same_name or places_of_study)
    }
    country_codes.discard("")
    return country_codes.pop() if len(country_codes) == 1 else None


def find_university_country(university_name: str) -> dict:
    """Finds the country a university is in.

    Returns a dict with "status":
    - "success", with "country": the country name in the spelling of our country table.
    - "not_found": OpenAlex knows no place of study with this name.
    - "ambiguous": universities with this name exist in more than one country.
    - "error", with "error_message": OpenAlex could not be asked.
    """
    if not isinstance(university_name, str) or not find_name_words(university_name):
        return {"status": NOT_FOUND}

    settings = load_settings_or_none() or {}
    answer = openalex_tools.call_openalex(
        "/institutions",
        {
            "search": university_name.strip(),
            "per_page": MAX_CANDIDATES,
            "select": "display_name,display_name_alternatives,display_name_acronyms,country_code,type",
        },
        settings.get("openalex_api_key"),
    )
    if answer["status"] != "success":
        return answer

    candidates = answer["data"].get("results") or []
    if not any(candidate.get("type") == EDUCATION_TYPE for candidate in candidates):
        return {"status": NOT_FOUND}
    country_name = COUNTRY_NAMES_BY_CODE.get(pick_country_code(university_name, candidates) or "")
    if country_name is None:
        return {"status": AMBIGUOUS}
    return {"status": FOUND, "country": country_name}
