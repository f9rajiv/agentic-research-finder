"""Checks for the refresh script. They use made-up page texts, so they need no internet.

Run it from the project folder:

    python -m tests.test_refresh
"""

import datetime

from scripts.refresh_opportunities import (
    DEADLINE_FOUND,
    DEADLINE_FOUND_WITHOUT_YEAR,
    DEADLINE_MISSING,
    NEW_DATES,
    NOTHING_NEW,
    UNREADABLE,
    check_entry,
    compare_entry_with_page,
    find_dates_in_text,
    pick_page_to_check,
)

TODAY = datetime.date(2026, 12, 16)


def test_date_formats():
    text = (
        "Apply by 31 January 2027. The call opens on January 7, 2027. "
        "Interviews: 2027-02-15. Start 1.6.2027, end 31/08/2027. "
        "Results on the 3rd of March are not a full date. Deadline 15th Feb. 2027."
    )
    assert find_dates_in_text(text) == {
        datetime.date(2027, 1, 31),
        datetime.date(2027, 1, 7),
        datetime.date(2027, 2, 15),
        datetime.date(2027, 6, 1),
        datetime.date(2027, 8, 31),
    }
    # Some pages put a space before the ordinal ending.
    assert find_dates_in_text("a deadline of 31 st January 2027 .") == {datetime.date(2027, 1, 31)}
    # Impossible dates are ignored.
    assert find_dates_in_text("on 31 February 2027 and 45.13.2027") == set()
    assert find_dates_in_text("no dates here, only the year 2027") == set()


def test_stored_deadline_confirmed():
    entry = {"application_opens": "2027-01-07", "application_deadline": "2027-01-31"}
    comparison = compare_entry_with_page(entry, "Apply from 7 January 2027 until 31 January 2027.", TODAY)
    assert comparison == {"result": DEADLINE_FOUND, "upcoming_dates_on_page": []}


def test_stored_deadline_written_without_year():
    entry = {"application_opens": None, "application_deadline": "2027-01-11"}
    comparison = compare_entry_with_page(entry, "Call now open. Closes 11 January. How to apply.", TODAY)
    assert comparison == {"result": DEADLINE_FOUND_WITHOUT_YEAR, "upcoming_dates_on_page": []}
    comparison = compare_entry_with_page(entry, "Apply by January 11th at the latest.", TODAY)
    assert comparison["result"] == DEADLINE_FOUND_WITHOUT_YEAR


def test_stored_deadline_missing():
    entry = {"application_opens": None, "application_deadline": "2027-01-31"}
    comparison = compare_entry_with_page(entry, "The deadline is 15 February 2027.", TODAY)
    assert comparison == {"result": DEADLINE_MISSING, "upcoming_dates_on_page": ["2027-02-15"]}


def test_old_deadline_and_new_dates_on_page():
    # The stored deadline is from the last round, and the page now announces the next one.
    entry = {"application_opens": "2026-10-15", "application_deadline": "2026-11-30"}
    comparison = compare_entry_with_page(entry, "The next call closes on 30 November 2027.", TODAY)
    assert comparison == {"result": NEW_DATES, "upcoming_dates_on_page": ["2027-11-30"]}


def test_nothing_new():
    entry = {"application_opens": None, "application_deadline": None}
    comparison = compare_entry_with_page(entry, "The 2026 call closed on 1 March 2026.", TODAY)
    assert comparison == {"result": NOTHING_NEW, "upcoming_dates_on_page": []}


def test_deadline_source_link_is_checked_when_set():
    entry = {"official_link": "https://example.org/programme", "deadline_source_link": None}
    assert pick_page_to_check(entry) == "https://example.org/programme"
    entry["deadline_source_link"] = "https://example.org/call"
    assert pick_page_to_check(entry) == "https://example.org/call"
    # An entry written before the field existed still works.
    assert pick_page_to_check({"official_link": "https://example.org/programme"}) == "https://example.org/programme"


def test_unreadable_page():
    entry = {
        "id": "sample",
        "official_link": "not-a-web-address",
        "application_deadline": "2027-01-31",
        "deadline_status": "confirmed",
    }
    report = check_entry(entry, TODAY)
    assert report["result"] == UNREADABLE
    assert report["detail"] == "The address must start with http:// or https://."


if __name__ == "__main__":
    for test_function in [
        test_date_formats,
        test_stored_deadline_confirmed,
        test_stored_deadline_written_without_year,
        test_stored_deadline_missing,
        test_old_deadline_and_new_dates_on_page,
        test_nothing_new,
        test_deadline_source_link_is_checked_when_set,
        test_unreadable_page,
    ]:
        print(test_function.__name__)
        test_function()
    print("All refresh checks passed.")
