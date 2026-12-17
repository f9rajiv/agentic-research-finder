"""Checks for the recheck tool. The web pages are made up, so they need no internet.

Run it from the project folder:

    python -m tests.test_recheck_tools
"""

import datetime

from google.adk.tools import FunctionTool

from research_discovery.tools import recheck_tools
from research_discovery.tools.recheck_tools import (
    RECHECK_STATE_KEY,
    find_deadline_excerpts,
    recheck_opportunity,
)
from research_discovery.tools.search_tools import DETAILS_STATE_KEY, NUMBERED_IDS_STATE_KEY

# Dates are built from today, so the checks keep working in later years.
TODAY = datetime.date.today()
UPCOMING_DEADLINE = TODAY + datetime.timedelta(days=40)
PAST_DEADLINE = TODAY - datetime.timedelta(days=40)
OTHER_UPCOMING_DATE = TODAY + datetime.timedelta(days=200)


class FakeToolContext:
    """Stands in for ADK's tool context. The tool only uses its state dict."""

    def __init__(self, state: dict):
        self.state = state


def write_long_date(date: datetime.date) -> str:
    """Writes a date the way a web page does, for example '24 January 2027'."""
    return f"{date.day} {date.strftime('%B %Y')}"


def build_state(deadline: datetime.date | None, **changes) -> dict:
    """One stored programme with this deadline."""
    programme = {
        "id": "sample-programme",
        "number": 1,
        "name": "Sample Summer Programme",
        "application_opens": None,
        "application_deadline": deadline.isoformat() if deadline else None,
        "deadline_status": "confirmed" if deadline else None,
        "official_link": "https://example.org/programme",
        "deadline_source_link": None,
        "last_checked": "2026-12-15",
    }
    programme.update(changes)
    return {NUMBERED_IDS_STATE_KEY: ["sample-programme"], DETAILS_STATE_KEY: {"sample-programme": programme}}


def recheck_with_page(state: dict, page: dict, number=1) -> tuple[dict, list[str]]:
    """Runs the tool with a made-up page. Also returns which addresses it tried to read."""
    requested_links = []

    def fake_download(url: str) -> dict:
        requested_links.append(url)
        return page

    real_download = recheck_tools.download_page
    recheck_tools.download_page = fake_download
    try:
        answer = recheck_opportunity(number, FakeToolContext(state))
    finally:
        recheck_tools.download_page = real_download
    return answer, requested_links


def readable_page(text: str) -> dict:
    return {"status": "success", "url": "https://example.org/programme", "title": "Programme", "text": text}


def test_what_the_model_sees():
    schema = FunctionTool(recheck_opportunity)._get_declaration().parameters_json_schema or {}
    assert sorted(schema.get("properties", {})) == ["number"] and schema.get("required") == ["number"]
    # The number is text, so that the model can send "R1" and the tool can refuse it.
    # With a whole-number argument the model dropped the R and rechecked programme 1.
    assert schema["properties"]["number"]["type"] == "string"


def test_deadline_confirmed():
    state = build_state(UPCOMING_DEADLINE)
    page_text = f"Welcome to the programme. The deadline for applications is {write_long_date(UPCOMING_DEADLINE)}. Apply online."
    answer, requested_links = recheck_with_page(state, readable_page(page_text))
    assert answer["status"] == "success" and answer["result"] == "confirmed"
    assert requested_links == ["https://example.org/programme"]
    assert answer["checked_link"] == "https://example.org/programme"
    assert answer["stored_deadline"] == UPCOMING_DEADLINE.isoformat()
    assert answer["checked_on"] == TODAY.isoformat() and answer["stored_data_last_checked"] == "2026-12-15"
    assert answer["upcoming_dates_on_page"] == []
    assert any("deadline for applications" in excerpt for excerpt in answer["page_excerpts"])
    # The result is kept for the rest of the conversation. The stored record is not changed.
    assert state[RECHECK_STATE_KEY]["1"] == {
        "result": "confirmed", "checked_on": TODAY.isoformat(), "checked_link": "https://example.org/programme",
    }
    assert state[DETAILS_STATE_KEY]["sample-programme"]["last_checked"] == "2026-12-15"


def test_deadline_written_without_year():
    page_text = f"The call is open. It closes on {UPCOMING_DEADLINE.day} {UPCOMING_DEADLINE.strftime('%B')}. Apply online."
    answer, _ = recheck_with_page(build_state(UPCOMING_DEADLINE), readable_page(page_text))
    assert answer["result"] == "confirmed_without_year"


def test_deadline_not_on_page():
    page_text = f"The programme runs until {write_long_date(OTHER_UPCOMING_DATE)}. Applications are open now."
    answer, _ = recheck_with_page(build_state(UPCOMING_DEADLINE), readable_page(page_text))
    assert answer["result"] == "could_not_confirm"
    assert "does not mean the deadline changed" in answer["meaning"]
    assert answer["upcoming_dates_on_page"] == [OTHER_UPCOMING_DATE.isoformat()]


def test_past_or_missing_stored_deadline():
    page_text = f"The next call closes on {write_long_date(OTHER_UPCOMING_DATE)}."
    answer, _ = recheck_with_page(build_state(PAST_DEADLINE), readable_page(page_text))
    assert answer["result"] == "other_dates_on_page"
    assert answer["upcoming_dates_on_page"] == [OTHER_UPCOMING_DATE.isoformat()]

    answer, _ = recheck_with_page(build_state(None), readable_page("Applications are accepted all year."))
    assert answer["result"] == "nothing_to_compare" and answer["stored_deadline"] is None


def test_unreadable_page():
    failed_page = {"status": "error", "url": "https://example.org/programme", "error_message": "The site answered with status 403."}
    state = build_state(UPCOMING_DEADLINE)
    answer, _ = recheck_with_page(state, failed_page)
    assert answer["status"] == "success" and answer["result"] == "could_not_read"
    assert answer["reason"] == "The site answered with status 403."
    # The stored facts and the link are still given, so the student can open the page.
    assert answer["stored_deadline"] == UPCOMING_DEADLINE.isoformat()
    assert answer["checked_link"] == "https://example.org/programme"
    assert answer["page_excerpts"] == [] and state[RECHECK_STATE_KEY]["1"]["result"] == "could_not_read"


def test_deadline_source_link_is_read_when_set():
    state = build_state(UPCOMING_DEADLINE, deadline_source_link="https://example.org/call")
    page_text = f"Deadline: {write_long_date(UPCOMING_DEADLINE)}"
    answer, requested_links = recheck_with_page(state, readable_page(page_text))
    assert requested_links == ["https://example.org/call"]
    assert answer["checked_link"] == "https://example.org/call" and answer["result"] == "confirmed"


def test_wrong_numbers():
    state = build_state(UPCOMING_DEADLINE)
    for wrong_number in (0, 2, "three"):
        answer, requested_links = recheck_with_page(state, readable_page("text"), number=wrong_number)
        assert answer["status"] == "error" and requested_links == [], wrong_number
    answer, requested_links = recheck_with_page(state, readable_page("text"), number="R1")
    assert "Only programmes can be rechecked" in answer["error_message"] and requested_links == []
    # A number sent as text still works.
    answer, _ = recheck_with_page(state, readable_page(f"Deadline: {write_long_date(UPCOMING_DEADLINE)}"), number="1")
    assert answer["result"] == "confirmed"


def test_excerpts():
    filler = "Some other text about the institute and its history. " * 10
    page_text = (
        filler + "The deadline for applications is the last day of January. " + filler
        + "Applications are reviewed in February. " + filler + "No more matches here."
    )
    excerpts = find_deadline_excerpts(page_text)
    assert len(excerpts) == 2
    assert "deadline for applications is the last day of January" in excerpts[0]
    assert all(len(excerpt) <= 300 for excerpt in excerpts)
    assert find_deadline_excerpts("Nothing relevant on this page.") == []


if __name__ == "__main__":
    for test_function in [
        test_what_the_model_sees,
        test_deadline_confirmed,
        test_deadline_written_without_year,
        test_deadline_not_on_page,
        test_past_or_missing_stored_deadline,
        test_unreadable_page,
        test_deadline_source_link_is_read_when_set,
        test_wrong_numbers,
        test_excerpts,
    ]:
        print(test_function.__name__)
        test_function()
    print("All recheck tool checks passed.")
