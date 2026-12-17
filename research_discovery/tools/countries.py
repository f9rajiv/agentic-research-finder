"""The table of country names and their two-letter codes.

The names and codes were fetched from OpenAlex (see data/country_codes.json), so
they match what the researcher search expects. The student profile uses the same
table to check that a nationality or a country of residence is a real country.
"""

import json
from pathlib import Path

from research_discovery.tools.eligibility_tools import normalise_country

COUNTRY_CODES_FILE = Path(__file__).resolve().parent.parent / "data" / "country_codes.json"


def load_country_codes() -> dict:
    """Reads the table of country names and their two-letter codes."""
    with open(COUNTRY_CODES_FILE, encoding="utf-8") as country_file:
        return json.load(country_file)["countries"]


COUNTRY_CODES = load_country_codes()


def find_country_name(text: str) -> str | None:
    """Returns the country name in the spelling of the table, or None when it is not a country.

    "the netherlands", "UK" and "usa" are understood. "Indian" or "Europe" are not countries.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    country_name = normalise_country(text, list(COUNTRY_CODES))
    return country_name if country_name in COUNTRY_CODES else None
