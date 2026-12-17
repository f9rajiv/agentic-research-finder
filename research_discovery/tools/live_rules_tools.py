"""Live reading of a country's official immigration page, on request.

For most countries the rules file holds no checked rules, only the link to the
official immigration page. This tool downloads that page when the student asks,
so the agent can say what the page says today. The answer is always marked as
read live and not verified. Nothing in the stored rules or results is changed.
"""

import datetime
import re

from google.adk.tools import ToolContext

from research_discovery.tools.analysis_tools import PROGRAMME, find_result
from research_discovery.tools.eligibility_check_tools import look_up_rules
from research_discovery.tools.eligibility_tools import (
    TIER_VERIFIED,
    find_country_source,
    load_rules_data,
    normalise_country,
)
from research_discovery.tools.page_tools import download_page
from research_discovery.tools.profile_tools import find_missing_for_eligibility, read_profile

# The readings of this conversation, as country -> what was read and when.
LIVE_READINGS_STATE_KEY = "live_rule_readings"

PAGE_READ = "page_read"
VERIFIED_RULES_EXIST = "verified_rules_exist"
COULD_NOT_READ = "could_not_read"

LIVE_ANSWER_STATUS = "read live from the official page, not verified"
NOTHING_CHANGED_NOTE = "Nothing was changed in the stored rules or results."

# The words that mark the parts of a page worth reading for our question.
RELEVANT_WORDS = re.compile(r"student|intern|trainee|work permit|right to work|employ|working", re.IGNORECASE)
CHARACTERS_AROUND_A_WORD = 300
MAX_EXCERPT_CHARACTERS = 6000
MIN_RELEVANT_CHARACTERS = 400
PAGE_START_CHARACTERS = 3000

RELEVANT_PARTS = "the parts of the page that mention students, internships or work"
PAGE_START = "the start of the page, because no part of it mentions students, internships or work"


def error_answer(error_message: str, **extra_fields) -> dict:
    return {"status": "error", "error_message": error_message, **extra_fields}


def find_country_of_place(place: str, tool_context: ToolContext, known_countries: list) -> dict:
    """Turns a country name or a programme number into a country of the rules file.

    Returns the country, or an error text.
    """
    cleaned = str(place).strip()
    if re.fullmatch(r"[Rr]\d+", cleaned):
        return {"error": f"{cleaned.upper()} is a researcher. Give a country name or a programme number."}
    if cleaned.isdigit():
        result = find_result(tool_context, cleaned)
        if result is None or result["kind"] != PROGRAMME:
            return {"error": f"There is no programme with number {cleaned}."}
        country = result["record"].get("country")
        if country is None:
            return {"error": f"Programme {cleaned} does not state its country, so there is no country page to read."}
        cleaned = country

    country_name = normalise_country(cleaned, known_countries)
    if country_name not in known_countries:
        return {
            "error": f"There is no official immigration page stored for '{cleaned}'. "
            "Pages are stored for European countries only."
        }
    return {"country": country_name}


def merge_ranges(ranges: list) -> list:
    """Joins text ranges that touch or overlap, so no part of the page is given twice."""
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def pick_page_excerpts(page_text: str) -> dict:
    """Picks the parts of the page that are worth reading for the question.

    A page can be far too long for the model. The parts around words such as
    "student", "internship" and "work permit" are kept. When the page has no
    such part, its start is given, and the answer says so.
    """
    ranges = [
        (max(0, match.start() - CHARACTERS_AROUND_A_WORD), min(len(page_text), match.end() + CHARACTERS_AROUND_A_WORD))
        for match in RELEVANT_WORDS.finditer(page_text)
    ]
    excerpts = []
    used_characters = 0
    for start, end in merge_ranges(ranges):
        excerpt = page_text[start:end].strip()
        if used_characters + len(excerpt) > MAX_EXCERPT_CHARACTERS:
            break
        excerpts.append(excerpt)
        used_characters += len(excerpt)
    if used_characters < MIN_RELEVANT_CHARACTERS:
        return {"excerpts": [page_text[:PAGE_START_CHARACTERS].strip()], "excerpts_cover": PAGE_START}
    return {"excerpts": excerpts, "excerpts_cover": RELEVANT_PARTS}


def save_reading_in_state(tool_context: ToolContext, answer: dict) -> None:
    """Keeps a short record of the reading. The page text itself is not stored."""
    readings = dict(tool_context.state.get(LIVE_READINGS_STATE_KEY, {}))
    readings[answer["country"]] = {
        field_name: answer.get(field_name)
        for field_name in ("country", "result", "checked_link", "checked_on", "applicant_category", "reason")
    }
    tool_context.state[LIVE_READINGS_STATE_KEY] = readings


def read_country_rules_live(place: str, tool_context: ToolContext) -> dict:
    """Downloads the official immigration page of one country, so you can say what it says today.

    Use this only when the student asks to read, look up or check the official
    rules of a specific country or programme, for example "read the rules for
    Switzerland" or "check the official page for number 4". It takes a few
    seconds, because it downloads the page. It changes no stored rule and no
    eligibility result.

    Args:
        place: A country name in English, such as "Switzerland", or the number of
            a found programme, such as "4". For a number the programme's country is used.

    Returns:
        A dict with "status". On success "result" is one of:
        - "page_read": the page was downloaded. "page_excerpts" holds parts of
          its text and "excerpts_cover" says which parts. Answer only from them.
        - "verified_rules_exist": checked rules already exist for this student
          in this country, so no page was read. "rules" holds them. Use them.
        - "could_not_read": the page could not be read. "reason" says why.
        Every success also holds country, authority, checked_link, checked_on,
        applicant_category with category_reason (which kind of applicant the
        student is in that country), answer_status, closing_note and disclaimer.
        On an error the dict holds "status": "error" and an "error_message".
    """
    profile = read_profile(tool_context.state)
    missing = find_missing_for_eligibility(profile)
    if missing:
        return error_answer(
            "The student profile is incomplete. Ask the student for: " + ", ".join(missing) + ".", missing=missing
        )

    rules_data = load_rules_data()
    known_countries = [source["country"] for source in rules_data["country_sources"]]
    found = find_country_of_place(place, tool_context, known_countries)
    if "error" in found:
        return error_answer(found["error"])

    country = found["country"]
    looked_up = look_up_rules(profile, country)
    # The link is read from the country's entry, so it is there for every kind of applicant.
    country_source = find_country_source(rules_data, country)
    answer = {
        "status": "success",
        "country": country,
        "authority": country_source["authority"],
        "checked_link": country_source["link"],
        "checked_on": datetime.date.today().isoformat(),
        "applicant_category": looked_up["applicant_category"],
        "category_reason": looked_up["category_reason"],
        "closing_note": NOTHING_CHANGED_NOTE,
        "disclaimer": rules_data["disclaimer"],
    }

    if looked_up["tier"] == TIER_VERIFIED:
        answer.update({
            "result": VERIFIED_RULES_EXIST,
            "answer_status": "verified rules from the rules file",
            "rules": [
                {
                    "situation": rule["situation"],
                    "verdict": rule["verdict"],
                    "rule": rule["rule"],
                    "conditions": rule.get("conditions", []),
                    "source_link": rule["sources"][0]["link"],
                }
                for rule in looked_up["rules"]
            ],
        })
        save_reading_in_state(tool_context, answer)
        return answer

    answer["answer_status"] = LIVE_ANSWER_STATUS
    page = download_page(answer["checked_link"])
    if page["status"] != "success":
        answer.update({"result": COULD_NOT_READ, "reason": page["error_message"]})
    else:
        answer.update({"result": PAGE_READ, "page_title": page["title"], **pick_page_excerpts(page["text"])})
        answer["page_excerpts"] = answer.pop("excerpts")
    save_reading_in_state(tool_context, answer)
    return answer
