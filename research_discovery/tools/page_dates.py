"""Finds dates in the text of a web page and compares them with the stored dates of a programme.

Used by the refresh script, which checks every programme, and by the recheck
tool, which checks one programme when a student asks.
"""

import datetime
import re

MAX_DATES_SHOWN = 4

MONTH_NUMBERS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
MONTH_PATTERN = "|".join(sorted(MONTH_NUMBERS, key=len, reverse=True))

# "31 January 2027", "31st Jan. 2027", and "31 st January 2027" as some pages write it
DAY_MONTH_YEAR = re.compile(rf"\b(\d{{1,2}})(?:\s?(?:st|nd|rd|th))?\.?\s+({MONTH_PATTERN})\.?,?\s+(\d{{4}})\b", re.IGNORECASE)
# "January 31, 2027"
MONTH_DAY_YEAR = re.compile(rf"\b({MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:\s?(?:st|nd|rd|th))?,?\s+(\d{{4}})\b", re.IGNORECASE)
# "31 January" and "January 31", for pages that leave the year out
DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:\s?(?:st|nd|rd|th))?\.?\s+({MONTH_PATTERN})\b", re.IGNORECASE)
MONTH_DAY = re.compile(rf"\b({MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:\s?(?:st|nd|rd|th))?\b", re.IGNORECASE)
# "2027-01-31"
YEAR_MONTH_DAY = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
# "31.1.2027" or "31/01/2027", read as day, month, year
NUMERIC_DAY_MONTH_YEAR = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b")

# The results, in the order they are printed.
UNREADABLE = "could not read"
DEADLINE_MISSING = "stored deadline not on page"
NEW_DATES = "page shows dates we do not have"
DEADLINE_FOUND = "stored deadline confirmed"
DEADLINE_FOUND_WITHOUT_YEAR = "stored deadline confirmed, page gives no year"
NOTHING_NEW = "nothing new"
RESULTS_NEEDING_A_LOOK = [UNREADABLE, DEADLINE_MISSING, NEW_DATES]


def make_date(year: int, month: int, day: int) -> datetime.date | None:
    """Builds a date, or returns None when the numbers are not a real date."""
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def find_dates_in_text(text: str) -> set[datetime.date]:
    """Finds every date written in the text, in the common English and numeric formats."""
    found_dates = set()
    for day, month_name, year in DAY_MONTH_YEAR.findall(text):
        found_dates.add(make_date(int(year), MONTH_NUMBERS[month_name.lower()], int(day)))
    for month_name, day, year in MONTH_DAY_YEAR.findall(text):
        found_dates.add(make_date(int(year), MONTH_NUMBERS[month_name.lower()], int(day)))
    for year, month, day in YEAR_MONTH_DAY.findall(text):
        found_dates.add(make_date(int(year), int(month), int(day)))
    for day, month, year in NUMERIC_DAY_MONTH_YEAR.findall(text):
        found_dates.add(make_date(int(year), int(month), int(day)))
    found_dates.discard(None)
    return found_dates


def find_days_in_text(text: str) -> set[tuple[int, int]]:
    """Finds every day written as a day and a month name, as (month, day), with or without a year."""
    found_days = set()
    for day, month_name in DAY_MONTH.findall(text):
        found_days.add((MONTH_NUMBERS[month_name.lower()], int(day)))
    for month_name, day in MONTH_DAY.findall(text):
        found_days.add((MONTH_NUMBERS[month_name.lower()], int(day)))
    return found_days


def read_stored_dates(entry: dict) -> set[datetime.date]:
    """Returns the opening date and the deadline stored for a programme, when present."""
    stored_dates = set()
    for field_name in ("application_opens", "application_deadline"):
        if entry.get(field_name):
            stored_dates.add(datetime.date.fromisoformat(entry[field_name]))
    return stored_dates


def compare_entry_with_page(entry: dict, page_text: str, today: datetime.date) -> dict:
    """Compares the stored dates of one programme with the dates written on its page.

    Only dates from today on matter. A past date on the page tells us nothing new.
    """
    upcoming_page_dates = {found for found in find_dates_in_text(page_text) if found >= today}
    stored_dates = read_stored_dates(entry)
    unknown_page_dates = sorted(upcoming_page_dates - stored_dates)

    stored_deadline = None
    if entry.get("application_deadline"):
        stored_deadline = datetime.date.fromisoformat(entry["application_deadline"])
    has_upcoming_deadline = stored_deadline is not None and stored_deadline >= today

    if has_upcoming_deadline and stored_deadline in upcoming_page_dates:
        result = DEADLINE_FOUND
    elif has_upcoming_deadline and (stored_deadline.month, stored_deadline.day) in find_days_in_text(page_text):
        result = DEADLINE_FOUND_WITHOUT_YEAR
    elif has_upcoming_deadline:
        result = DEADLINE_MISSING
    elif unknown_page_dates:
        result = NEW_DATES
    else:
        result = NOTHING_NEW

    return {
        "result": result,
        "upcoming_dates_on_page": [found.isoformat() for found in unknown_page_dates[:MAX_DATES_SHOWN]],
    }


def pick_page_to_check(entry: dict) -> str:
    """Returns the page that holds the dates of a programme.

    Most programmes write their dates on the official page. A few write them
    somewhere else, and that address is stored in deadline_source_link.
    """
    return entry.get("deadline_source_link") or entry["official_link"]
