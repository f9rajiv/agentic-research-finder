"""Eligibility tool: looks up official rules by country and applicant category."""

import json
import pathlib

RULES_FILE = pathlib.Path(__file__).parent.parent / "data" / "eligibility_rules.json"

APPLICANT_CATEGORIES = [
    "local_student",
    "international_student_in_country",
    "international_applicant_abroad",
    "eu_eea_applicant",
]

COUNTRY_ALIASES = {
    "the netherlands": "Netherlands",
    "holland": "Netherlands",
    "uk": "United Kingdom",
    "great britain": "United Kingdom",
    "czech republic": "Czechia",
    "britain": "United Kingdom",
    "england": "United Kingdom",
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "america": "United States",
    "korea": "South Korea",
    "republic of korea": "South Korea",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "uae": "United Arab Emirates",
    "russian federation": "Russia",
}

TIER_VERIFIED = "verified"
TIER_LIVE = "live"
TIER_UNCLEAR = "unclear"


def load_rules_data() -> dict:
    """Read the eligibility rules file."""
    with open(RULES_FILE) as rules_file:
        return json.load(rules_file)


def find_free_movement_countries() -> set:
    """Returns the countries whose citizens may work in each other's countries without a permit.

    These are the EU member states plus Iceland, Liechtenstein, Norway and Switzerland.
    The list is read from the rules file, where every country carries this flag
    together with its official source.
    """
    rules_data = load_rules_data()
    return {source["country"] for source in rules_data["country_sources"] if source["eu_free_movement"]}


def normalise_country(country: str, known_countries: list) -> str:
    """Match the country the model wrote to the spelling used in the file."""
    cleaned = country.strip().lower()
    if cleaned in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[cleaned]
    for known_country in known_countries:
        if known_country.lower() == cleaned:
            return known_country
    return country.strip()


def find_country_source(rules_data: dict, country: str):
    """Return the official immigration link entry for a country, or None."""
    for source in rules_data["country_sources"]:
        if source["country"] == country:
            return source
    return None


def find_verified_rules(rules_data: dict, country: str, applicant_category: str, country_source) -> list:
    """Collect the checked rules for this country and category.

    National rules come first. If there are none and the student is an
    EU/EEA applicant, the EU-wide free movement rule is used where it applies.
    """
    country_block = rules_data["countries"].get(country)
    if country_block is not None:
        national_rules = [
            rule for rule in country_block["rules"]
            if rule["applicant_category"] == applicant_category
        ]
        if national_rules:
            return national_rules

    is_eu_applicant = applicant_category == "eu_eea_applicant"
    if is_eu_applicant and country_source is not None and country_source["eu_free_movement"]:
        return rules_data["eu_wide_rules"]
    return []


def get_eligibility_rules(country: str, applicant_category: str) -> dict:
    """Look up the official rules on whether a student may work or do an internship in a country.

    Always use this tool to answer an eligibility, visa or permit question.
    Never answer such a question from memory.

    Args:
        country: The country where the work or internship takes place,
            in English, for example "Finland" or "Germany".
        applicant_category: One of
            "local_student" (citizen or permanent resident of that country),
            "international_student_in_country" (non-EU student who already
            holds a student residence permit there),
            "international_applicant_abroad" (non-EU citizen living outside
            that country),
            "eu_eea_applicant" (EU, EEA or Swiss citizen).

    Returns:
        dict: "status" is "success" or "error". On success, "tier" tells you
        how to answer:
        - "verified": use the rules in "rules" and cite their "sources".
        - "live": no checked rules exist. Read "official_link" with the
          page tool, answer only from that page, and say the answer was
          "read live from the official page, not verified".
        - "unclear": say the eligibility is unclear. Do not guess.
        Always show "disclaimer" to the student.
    """
    if applicant_category not in APPLICANT_CATEGORIES:
        return {
            "status": "error",
            "error_message": "Unknown applicant_category '" + applicant_category
            + "'. Use one of: " + ", ".join(APPLICANT_CATEGORIES) + ".",
        }

    rules_data = load_rules_data()
    known_countries = [source["country"] for source in rules_data["country_sources"]]
    country_name = normalise_country(country, known_countries)
    country_source = find_country_source(rules_data, country_name)

    result = {
        "status": "success",
        "country": country_name,
        "applicant_category": applicant_category,
        "tier": TIER_UNCLEAR,
        "rules": [],
        "authority": None,
        "official_link": None,
        "disclaimer": rules_data["disclaimer"],
    }
    if country_source is not None:
        result["authority"] = country_source["authority"]
        result["official_link"] = country_source["link"]

    verified_rules = find_verified_rules(rules_data, country_name, applicant_category, country_source)
    if verified_rules:
        result["tier"] = TIER_VERIFIED
        result["rules"] = verified_rules
    elif result["official_link"] is not None:
        result["tier"] = TIER_LIVE
    return result
