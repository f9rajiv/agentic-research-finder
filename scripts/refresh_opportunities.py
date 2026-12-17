"""Re-reads the official page of every programme and reports what needs a manual look.

It never changes opportunities.json. It only prints a report. A person then opens
the flagged pages and corrects the data by hand.

Run it from the project folder (internet needed, takes a few minutes):

    python -m scripts.refresh_opportunities
    python -m scripts.refresh_opportunities --limit 5      # only the first 5 programmes
"""

import argparse
import datetime
import time

from research_discovery.rag.ingestion import load_opportunities
from research_discovery.tools.page_dates import (
    DEADLINE_FOUND,
    DEADLINE_FOUND_WITHOUT_YEAR,
    DEADLINE_MISSING,
    NEW_DATES,
    NOTHING_NEW,
    RESULTS_NEEDING_A_LOOK,
    UNREADABLE,
    compare_entry_with_page,
    find_dates_in_text,
    pick_page_to_check,
)
from research_discovery.tools.page_tools import download_page

# A short wait between pages, so no website gets many requests at once.
SECONDS_BETWEEN_PAGES = 0.5


def check_entry(entry: dict, today: datetime.date) -> dict:
    """Downloads the page that holds one programme's dates and compares it with the stored data."""
    checked_link = pick_page_to_check(entry)
    report = {
        "id": entry["id"],
        "checked_link": checked_link,
        "stored_deadline": entry.get("application_deadline"),
        "deadline_status": entry.get("deadline_status"),
    }
    page = download_page(checked_link)
    if page["status"] != "success":
        return {**report, "result": UNREADABLE, "detail": page["error_message"]}

    comparison = compare_entry_with_page(entry, page["text"], today)
    return {**report, **comparison, "detail": None}


def print_report(reports: list[dict]) -> None:
    """Prints a summary, then the programmes that need a manual look."""
    print("\nSummary")
    for result in [UNREADABLE, DEADLINE_MISSING, NEW_DATES, DEADLINE_FOUND, DEADLINE_FOUND_WITHOUT_YEAR, NOTHING_NEW]:
        count = sum(1 for report in reports if report["result"] == result)
        print(f"  {count:>3}  {result}")

    for result in RESULTS_NEEDING_A_LOOK:
        matching_reports = [report for report in reports if report["result"] == result]
        if not matching_reports:
            continue
        print(f"\nNeeds a look: {result}")
        for report in matching_reports:
            print(f"  {report['id']}")
            print(f"      {report['checked_link']}")
            if report["detail"]:
                print(f"      {report['detail']}")
            if report["stored_deadline"]:
                print(f"      stored deadline: {report['stored_deadline']} ({report['deadline_status']})")
            if report.get("upcoming_dates_on_page"):
                print(f"      upcoming dates on the page: {', '.join(report['upcoming_dates_on_page'])}")

    print("\nNothing was changed. Open the flagged pages and correct opportunities.json by hand.")


def run_refresh(limit: int | None) -> list[dict]:
    """Checks the programmes one after another and returns one report per programme."""
    entries = load_opportunities()
    if limit is not None:
        entries = entries[:limit]

    today = datetime.date.today()
    reports = []
    for position, entry in enumerate(entries, start=1):
        report = check_entry(entry, today)
        reports.append(report)
        print(f"[{position:>2}/{len(entries)}] {report['result']:<46} {entry['id']}")
        time.sleep(SECONDS_BETWEEN_PAGES)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-read every programme's official page.")
    parser.add_argument("--limit", type=int, default=None, help="only check the first N programmes")
    arguments = parser.parse_args()
    print_report(run_refresh(arguments.limit))
