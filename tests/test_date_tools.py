"""Checks for date_tools. Run with: python -m tests.test_date_tools"""

import collections
import datetime
import json
import pathlib

from research_discovery.tools.date_tools import compute_opening_status, get_current_date

DATA_FILE = pathlib.Path(__file__).parent.parent / "research_discovery" / "data" / "opportunities.json"


def load_entries():
    with open(DATA_FILE) as data_file:
        return json.load(data_file)


def find_entry(entries, entry_id):
    for entry in entries:
        if entry["id"] == entry_id:
            return entry
    raise KeyError(entry_id)


def test_get_current_date():
    result = get_current_date()
    assert result["status"] == "success"
    assert result["current_date"] == datetime.date.today().isoformat()


def test_status_changes_with_the_date():
    aalto = find_entry(load_entries(), "aalto-asci-summer-research")
    before_opening = compute_opening_status(aalto, datetime.date(2026, 12, 15))
    while_open = compute_opening_status(aalto, datetime.date(2027, 1, 10))
    after_deadline = compute_opening_status(aalto, datetime.date(2027, 2, 5))
    assert before_opening["opening_status"] == "expected"
    assert while_open["opening_status"] == "open"
    assert after_deadline["opening_status"] == "expected"


def test_estimated_and_missing_dates():
    entries = load_entries()
    today = datetime.date(2026, 12, 15)
    daad = find_entry(entries, "daad-rise-germany")
    ista = find_entry(entries, "ista-scientific-internship")
    assert compute_opening_status(daad, today)["opening_status"] == "expected"
    assert compute_opening_status(ista, today)["opening_status"] == "none_advertised"


def show_status_counts():
    today = datetime.date(2026, 12, 15)
    counts = collections.Counter(
        compute_opening_status(entry, today)["opening_status"] for entry in load_entries()
    )
    print("Status of all entries on", today.isoformat(), dict(counts))


if __name__ == "__main__":
    test_get_current_date()
    test_status_changes_with_the_date()
    test_estimated_and_missing_dates()
    show_status_counts()
    print("All date tool checks passed.")
