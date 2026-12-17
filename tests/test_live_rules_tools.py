"""Checks for the live reading tool. Pages are made up, so no internet and no model is needed.

Run it from the project folder:

    python -m tests.test_live_rules_tools
"""

from google.adk.tools import FunctionTool

from research_discovery.tools import live_rules_tools
from research_discovery.tools.eligibility_check_tools import ELIGIBILITY_STATE_KEY
from research_discovery.tools.live_rules_tools import (
    LIVE_READINGS_STATE_KEY,
    PAGE_START,
    RELEVANT_PARTS,
    pick_page_excerpts,
    read_country_rules_live,
)
from tests.test_eligibility_check_tools import build_context

FILLER = "General information about living in the country and its regions. "
RELEVANT_SENTENCE = "Students from third countries may do a paid internship of up to three months without a work permit."

NEPALESE_IN_FINLAND = {
    "nationalities": ["Nepal"], "residence_country": "Finland",
    "permit_type": "student_permit", "home_university": "University of Oulu",
}


def with_made_up_page(page_answer: dict, function):
    """Runs the function while every download returns this made-up page. Returns the asked links too."""
    asked_links = []

    def fake_download(url: str) -> dict:
        asked_links.append(url)
        return {**page_answer, "url": url}

    real_download = live_rules_tools.download_page
    live_rules_tools.download_page = fake_download
    try:
        return function(), asked_links
    finally:
        live_rules_tools.download_page = real_download


def good_page(text: str) -> dict:
    return {"status": "success", "title": "Made-up immigration page", "text": text}


def test_what_the_model_sees():
    schema = FunctionTool(read_country_rules_live)._get_declaration().parameters_json_schema
    assert sorted(schema["properties"]) == ["place"] and schema["properties"]["place"]["type"] == "string"


def test_excerpts():
    long_page = FILLER * 200 + RELEVANT_SENTENCE + FILLER * 200 + "An employer must register the trainee." + FILLER * 200
    picked = pick_page_excerpts(long_page)
    assert picked["excerpts_cover"] == RELEVANT_PARTS
    assert len(picked["excerpts"]) == 2 and RELEVANT_SENTENCE in picked["excerpts"][0]
    assert sum(len(excerpt) for excerpt in picked["excerpts"]) < 2000, "far more than the relevant parts was kept"

    # Words close together give one excerpt, not overlapping ones.
    close_together = FILLER * 20 + "A student may work. An intern may work. Employment needs a permit." + FILLER * 20
    assert len(pick_page_excerpts(close_together)["excerpts"]) == 1

    # A page without any relevant word: its start is given, and that is said.
    picked = pick_page_excerpts(FILLER * 300)
    assert picked["excerpts_cover"] == PAGE_START and len(picked["excerpts"][0]) <= 3000

    # A page full of relevant words stays inside the size limit.
    picked = pick_page_excerpts(("Students and interns. " + FILLER * 12) * 200)
    assert sum(len(excerpt) for excerpt in picked["excerpts"]) <= 6000


def test_page_read_for_a_country_without_checked_rules():
    tool_context = build_context(["eth-ssrf"], **NEPALESE_IN_FINLAND)
    page_text = FILLER * 50 + RELEVANT_SENTENCE + FILLER * 50
    answer, asked_links = with_made_up_page(good_page(page_text), lambda: read_country_rules_live("switzerland", tool_context))
    assert answer["status"] == "success" and answer["result"] == "page_read"
    assert answer["country"] == "Switzerland" and asked_links == [answer["checked_link"]]
    assert answer["checked_link"].startswith("https://") and answer["authority"]
    assert answer["applicant_category"] == "international_applicant_abroad"
    assert answer["answer_status"] == "read live from the official page, not verified"
    assert RELEVANT_SENTENCE in " ".join(answer["page_excerpts"]) and "not legal advice" in answer["disclaimer"]
    assert answer["closing_note"] == "Nothing was changed in the stored rules or results."

    # A short record is kept, without the page text. No eligibility result is touched.
    record = tool_context.state[LIVE_READINGS_STATE_KEY]["Switzerland"]
    assert record["result"] == "page_read" and "page_excerpts" not in record
    assert ELIGIBILITY_STATE_KEY not in tool_context.state


def test_programme_number_gives_its_country():
    tool_context = build_context(["eso-summer-research", "eth-ssrf", "esa-student-internships"], **NEPALESE_IN_FINLAND)
    answer, asked_links = with_made_up_page(good_page(FILLER * 60), lambda: read_country_rules_live("2", tool_context))
    assert answer["country"] == "Switzerland" and len(asked_links) == 1
    assert answer["excerpts_cover"] == PAGE_START

    # Wrong places are refused with a clear message, and no page is downloaded.
    for place, expected_text in [
        ("R1", "is a researcher"),
        ("9", "no programme with number 9"),
        ("3", "does not state its country"),
        ("Japan", "no official immigration page stored"),
        ("Atlantis", "no official immigration page stored"),
    ]:
        answer, asked_links = with_made_up_page(good_page(FILLER * 60), lambda: read_country_rules_live(place, tool_context))
        assert answer["status"] == "error" and expected_text in answer["error_message"], (place, answer)
        assert asked_links == []


def test_checked_rules_come_first():
    tool_context = build_context([], **NEPALESE_IN_FINLAND)
    answer, asked_links = with_made_up_page(good_page(FILLER * 60), lambda: read_country_rules_live("Germany", tool_context))
    assert answer["result"] == "verified_rules_exist" and asked_links == [], "a page was read although checked rules exist"
    assert answer["rules"] and all(rule["source_link"].startswith("https://") for rule in answer["rules"])
    assert answer["answer_status"] == "verified rules from the rules file"

    # An EU citizen is covered everywhere in the free-movement area by the EU-wide rule.
    eu_context = build_context([], nationalities=["Germany"], residence_country="Germany")
    answer, asked_links = with_made_up_page(good_page(FILLER * 60), lambda: read_country_rules_live("Austria", eu_context))
    assert answer["result"] == "verified_rules_exist" and asked_links == []
    # The United Kingdom is outside it, so the page is read.
    answer, asked_links = with_made_up_page(good_page(FILLER * 60), lambda: read_country_rules_live("UK", eu_context))
    assert answer["result"] == "page_read" and answer["country"] == "United Kingdom" and len(asked_links) == 1


def test_student_on_another_permit_still_gets_the_page():
    tool_context = build_context([], nationalities=["India"], residence_country="Finland", permit_type="other_permit")
    answer, asked_links = with_made_up_page(good_page(FILLER * 60), lambda: read_country_rules_live("Finland", tool_context))
    assert answer["result"] == "page_read" and answer["applicant_category"] is None
    assert asked_links == [answer["checked_link"]] and "migri" in answer["checked_link"]


def test_page_that_cannot_be_read():
    tool_context = build_context([], **NEPALESE_IN_FINLAND)
    unreadable = {"status": "error", "error_message": "The site answered with status 403."}
    answer, _ = with_made_up_page(unreadable, lambda: read_country_rules_live("Poland", tool_context))
    assert answer["status"] == "success" and answer["result"] == "could_not_read"
    assert answer["reason"] == "The site answered with status 403." and "page_excerpts" not in answer
    assert answer["checked_link"].startswith("https://")
    assert tool_context.state[LIVE_READINGS_STATE_KEY]["Poland"]["reason"] == answer["reason"]


def test_incomplete_profile():
    tool_context = build_context([], nationalities=["Nepal"], residence_country="Finland")
    answer, asked_links = with_made_up_page(good_page(FILLER * 60), lambda: read_country_rules_live("Poland", tool_context))
    assert answer["status"] == "error" and answer["missing"] and asked_links == []


if __name__ == "__main__":
    for test_function in [
        test_what_the_model_sees,
        test_excerpts,
        test_page_read_for_a_country_without_checked_rules,
        test_programme_number_gives_its_country,
        test_checked_rules_come_first,
        test_student_on_another_permit_still_gets_the_page,
        test_page_that_cannot_be_read,
        test_incomplete_profile,
    ]:
        print(test_function.__name__)
        test_function()
    print("All live rules tool checks passed.")
