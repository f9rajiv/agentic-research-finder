"""Date tools: today's date and the opening status of an entry."""

import datetime

OPEN = "open"
EXPECTED = "expected"
NONE_ADVERTISED = "none_advertised"


def get_current_date() -> dict:
    """Return today's date.

    Use this whenever you need to know the current date, for example to
    check whether a deadline has passed or how many days are left.
    Never guess the date from memory.

    Returns:
        dict: {"status": "success", "current_date": "YYYY-MM-DD"}
    """
    today = datetime.date.today()
    return {"status": "success", "current_date": today.isoformat()}


def parse_date(date_text):
    """Turn "YYYY-MM-DD" into a date, or return None when there is no date."""
    if date_text is None:
        return None
    return datetime.date.fromisoformat(date_text)


def compute_opening_status(entry: dict, today: datetime.date) -> dict:
    """Work out whether an entry is open, expected or not advertised.

    This is a helper for the code, not a tool for the model. It uses only
    the stored dates and today's date, so the status never goes stale.

    Args:
        entry: One entry from opportunities.json.
        today: The date to compare against.

    Returns:
        dict: {"opening_status": ..., "status_reason": ...}
    """
    opens = parse_date(entry["application_opens"])
    deadline = parse_date(entry["application_deadline"])

    if opens is None and deadline is None:
        return {
            "opening_status": NONE_ADVERTISED,
            "status_reason": "No application dates are published on the official page.",
        }

    if entry["deadline_status"] == "estimated":
        return {
            "opening_status": EXPECTED,
            "status_reason": "Dates are from the last call. Expect similar dates for the next one.",
        }

    if deadline is not None and today > deadline:
        return {
            "opening_status": EXPECTED,
            "status_reason": "This call closed on " + deadline.isoformat()
            + ". Expect similar dates for the next one.",
        }

    if opens is not None and today < opens:
        return {
            "opening_status": EXPECTED,
            "status_reason": "Applications open on " + opens.isoformat() + ".",
        }

    if deadline is None:
        return {
            "opening_status": OPEN,
            "status_reason": "Applications are open. No deadline is published.",
        }

    return {
        "opening_status": OPEN,
        "status_reason": "Applications are open until " + deadline.isoformat() + ".",
    }
