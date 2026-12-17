"""Checks for the Application Strategy tools and the report builder. No internet and no model needed.

Run it from the project folder:

    python -m tests.test_strategy_tools
    python -m tests.test_strategy_tools --show     # also print the whole report

The session state is filled the way the other agents fill it: real programme
records, two made-up researchers, a saved profile, and results saved through the
real tools of the Analysis, Eligibility and Research Fit agents.
"""

import datetime
import re
import sys

from google.adk.tools import FunctionTool

from research_discovery.tools.analysis_tools import get_results_to_analyse, save_analyses
from research_discovery.tools.eligibility_check_tools import check_eligibility, save_eligibility
from research_discovery.tools.fit_tools import get_results_to_fit, save_fits
from research_discovery.tools.profile_tools import read_profile, save_student_profile
from research_discovery.tools.strategy_tools import (
    REPORT_READY_STATE_KEY,
    REPORT_STATE_KEY,
    STRATEGY_STATE_KEY,
    find_recheck_hint,
    get_ranked_results,
    pick_next_action,
    rank_programmes,
    rank_researchers,
    save_plans,
)
from tests.test_eligibility_check_tools import FakeToolContext, add_programmes
from tests.test_fit_tools import build_fit_context, fake_rerank, with_reranker

TODAY = datetime.date(2026, 12, 16)
LINK = re.compile(r"https?://[^\s)\]]+")
PROGRAMMES = [
    "astron-jive-summer-research", "eso-summer-research", "leaps-leiden-esa-summer",
    "hilife-research-trainee-scholarships", "helsinki-cs-summer-internships",
]
STUDENT = {
    "nationalities": ["Nepal"], "residence_country": "Finland", "permit_type": "student_permit",
    "home_university": "University of Oulu", "degree_level": "master", "field": "astronomy",
    "interests": "radio astronomy and pulsars", "skills_and_projects": "Python, a course project on pulsar timing",
}
ELIGIBILITY_EXPLANATION = "The official rule and the programme's own limit lead to this result for your situation."
FIT_EXPLANATION = "Your stated interests and this record connect in the way the matches show."
GOOD_PLAN = {
    "steps": ["Read the list of offered projects on the official page.", "Ask a lecturer at your university to act as your referee."],
    "watch_out": ["A proof of studentship is required with the application."],
}


def fill_eligibility(tool_context) -> None:
    """Saves eligibility results the way the Eligibility agent does. Number 4 is outside its programme's limit."""
    handed_out = check_eligibility(tool_context)["programmes"]
    assessments = [
        {
            "number": programme["number"],
            "programme_limit": "not_allowed" if programme["number"] == "4" else "allowed",
            "explanation": ELIGIBILITY_EXPLANATION,
        }
        for programme in handed_out
    ]
    assert save_eligibility(assessments, tool_context)["rejected"] == []


def fill_fit(tool_context) -> None:
    """Saves fit results the way the Research Fit agent does."""
    with_reranker(fake_rerank, lambda: get_results_to_fit(tool_context))
    interest_match = {"student_words": "radio astronomy", "record_words": "Radio astronomy research"}
    fits = [
        {"number": "1", "matches": [interest_match], "missing": [], "explanation": FIT_EXPLANATION},
        {"number": "2", "matches": [{"student_words": "astronomy", "record_words": "astronomy"}], "explanation": FIT_EXPLANATION},
        {"number": "3", "matches": [{"student_words": "astronomy", "record_words": "astronomy"}], "explanation": FIT_EXPLANATION},
        {"number": "4", "matches": [], "missing": ["A life science background is asked for."], "explanation": FIT_EXPLANATION},
        {"number": "5", "matches": [], "explanation": FIT_EXPLANATION},
        {"number": "R1", "matches": [{"student_words": "pulsars", "record_words": "Pulsars and Gravitational Waves Research"}], "explanation": FIT_EXPLANATION},
        {"number": "R2", "matches": [], "explanation": FIT_EXPLANATION},
    ]
    answer = save_fits(fits, tool_context)
    assert answer["rejected"] == [], answer["rejected"]


def fill_analysis(tool_context) -> None:
    """Saves assessments the way the Analysis agent does."""
    handed_out = get_results_to_analyse(tool_context)["results"]
    analyses = [
        {
            "number": result["number"],
            "summary": "A summer research stay in which the student works on one project with a supervisor.",
            "suited_for": "Students with a background in the field of the host group.",
            "caveats": ["A referee at the home university is needed."] if result["number"] == "1" else [],
        }
        for result in handed_out
    ]
    answer = save_analyses(analyses, tool_context)
    assert answer["rejected"] == [], answer["rejected"]


def build_full_context():
    """A session after Discovery, Analysis, Eligibility and Research Fit have all run."""
    tool_context = build_fit_context(PROGRAMMES, with_researchers=True, **STUDENT)
    fill_analysis(tool_context)
    fill_eligibility(tool_context)
    fill_fit(tool_context)
    return tool_context


def rows_by_number(rows: list) -> dict:
    return {row["number"]: row for row in rows}


def test_what_the_model_sees():
    schema = FunctionTool(get_ranked_results)._get_declaration().parameters_json_schema or {}
    assert not schema.get("properties")
    assert sorted(FunctionTool(save_plans)._get_declaration().parameters_json_schema["properties"]) == ["plans"]


def test_ranking_order():
    tool_context = build_full_context()
    ranked = rank_programmes(tool_context, read_profile(tool_context.state), TODAY)
    rows = rows_by_number(ranked["rows"])
    facts = {number: (row["eligibility"], row["fit"], row["opening_status"]) for number, row in rows.items()}
    assert facts == {
        "1": ("needs_permit", "strong", "open"),
        "2": ("needs_permit", "partial", "open"),
        "3": ("needs_permit", "partial", "expected"),
        "4": ("not_eligible", "weak", "expected"),
        "5": ("eligible", "weak", "expected"),
    }, facts
    # Eligibility first, then fit, then opening. The programme the student may not apply to comes last.
    assert [row["number"] for row in ranked["rows"]] == ["1", "2", "3", "5", "4"]
    assert [row["rank"] for row in ranked["rows"]] == [1, 2, 3, 4, 5] and ranked["left_out_count"] == 0
    assert rows["1"]["days_left"] == 39 and rows["2"]["days_left"] == 46
    # A date of an earlier round has passed and gives no countdown.
    assert rows["3"]["deadline_passed"] is True and rows["3"]["days_left"] is None


def test_ranking_follows_the_date_and_the_profile():
    tool_context = build_full_context()
    profile = read_profile(tool_context.state)
    # After the ASTRON deadline the call is no longer open, so the open ESO call moves up within the same fit level.
    later = rank_programmes(tool_context, profile, datetime.date(2027, 1, 26))
    rows = rows_by_number(later["rows"])
    assert rows["1"]["opening_status"] == "expected" and rows["1"]["deadline_passed"] is True
    assert "closed on 2027-01-24" in rows["1"]["status_reason"]
    assert [row["number"] for row in later["rows"]][0] == "1", "fit comes before opening in the order"
    assert rows["2"]["recheck_hint"] and "deadline is close" in rows["2"]["recheck_hint"]

    # When the profile changes, results made for the old profile no longer count.
    save_student_profile(tool_context, nationalities=["Germany"], residence_country="Germany")
    changed = rank_programmes(tool_context, read_profile(tool_context.state), TODAY)
    assert all(row["eligibility"] == "not_checked" for row in changed["rows"])
    assert all(row["fit"] != "not_checked" for row in changed["rows"]), "the fit does not depend on the nationality"


def test_next_actions():
    def action(**facts) -> str:
        row = {"eligibility": "eligible", "opening_status": "open", "deadline": "2027-01-24", "days_left": 39,
               "status_reason": "Applications open on 2027-03-01.", **facts}
        return pick_next_action(row)

    assert action() == "Apply by 2027-01-24 (39 days left)."
    assert action(eligibility="needs_permit").endswith("A permit is needed, so start with that early.")
    assert "rules for your case are not verified" in action(eligibility="not_verified")
    assert "open eligibility point" in action(eligibility="unclear")
    assert action(deadline=None, days_left=None).startswith("Applications are open and no deadline is published.")
    assert action(opening_status="expected") == "Not open yet. Applications open on 2027-03-01. Watch the official page for the new call."
    assert action(opening_status="none_advertised").startswith("No call is advertised.")
    # A programme the student may not apply to never gets "apply by".
    assert action(eligibility="not_eligible").startswith("Do not plan on this one.")


def test_recheck_hints():
    fresh = {"last_checked": "2026-12-15"}
    assert find_recheck_hint(fresh, 39, TODAY) is None
    assert "deadline is close" in find_recheck_hint(fresh, 14, TODAY)
    assert "more than 30 days ago" in find_recheck_hint({"last_checked": "2026-11-01"}, 39, TODAY)
    assert find_recheck_hint({"last_checked": None}, None, TODAY) is None


def test_researchers_are_ranked_by_fit():
    tool_context = build_full_context()
    rows = rank_researchers(tool_context, read_profile(tool_context.state))
    assert [(row["number"], row["fit"]) for row in rows] == [("R1", "strong"), ("R2", "weak")]
    assert all("No position is advertised" in row["next_action"] for row in rows)
    assert rows[0]["profile_link"] == "https://openalex.org/A1000000001"


def test_tool_and_report(show_report: bool = False):
    tool_context = build_full_context()
    answer = get_ranked_results(tool_context)
    assert answer["status"] == "success" and answer["ranked_count"] == 5
    assert [programme["number"] for programme in answer["top_programmes"]] == ["1", "2", "3"]
    top = answer["top_programmes"][0]
    assert top["eligibility"] == "needs_permit" and top["fit"] == "strong" and top["what_it_is"]
    assert "A referee at the home university is needed." in top["caveats"]
    # The model gets no official link to copy. (A programme's notes may mention one; a plan with a link is rejected.)
    assert "official_link" not in top and "source_link" not in top
    assert tool_context.state[REPORT_READY_STATE_KEY] is True

    # The report exists before any plan was written, so it never depends on the model.
    report = tool_context.state[REPORT_STATE_KEY]
    assert "Plan: Apply by 2027-01-24" in report and "Step 1:" not in report

    saved = save_plans([{"number": "1", **GOOD_PLAN}, {"number": "2", **GOOD_PLAN}], tool_context)
    assert saved["saved"] == ["1", "2"] and saved["rejected"] == [] and saved["still_waiting"] == ["3"]
    report = tool_context.state[REPORT_STATE_KEY]
    if show_report:
        print(report)

    strategy = tool_context.state[STRATEGY_STATE_KEY]
    assert report.startswith("YOUR RANKED RESULTS") and "**" not in report
    assert "Profile used: nationality: Nepal; lives in: Finland; permit: student permit; university: University of Oulu" in report
    assert "PROGRAMMES, BEST FIRST (5)" in report and "DETAILS FOR THE TOP 3" in report and "RESEARCHERS, BEST FIRST (2)" in report
    assert report.rstrip().endswith("Always check the official source before applying.")

    # Level 1: every programme, in the order of the ranking, with its stored facts.
    summary_part = report.split("DETAILS FOR THE TOP 3")[0]
    positions = [summary_part.index(f"{row['number']}. {row['name']}") for row in strategy["programmes"]]
    assert positions == sorted(positions), "the programmes are not in the order of the ranking"
    assert "Eligibility: a permit is needed | Fit: strong | Status: open" in summary_part
    # The tool counts from the real date of today, so the expected number is counted here too.
    days_left = (datetime.date(2027, 1, 24) - datetime.date.today()).days
    assert f"Deadline: 2027-01-24 (confirmed, 2027 round), {days_left} days left" in summary_part
    assert "Deadline: last known 2026-02-06 (estimated, 2026 round). Expect a similar date for the next round." in summary_part
    assert "Eligibility: not eligible | Fit: weak | Status: expected" in summary_part
    assert "Next: Do not plan on this one." in summary_part
    for row in strategy["programmes"]:
        assert f"Link: {row['official_link']}" in summary_part and f"Last checked: {row['last_checked']}" in summary_part

    # Level 2: the reasons, the source, the matches, the caveats and the plan.
    details_part = report.split("DETAILS FOR THE TOP 3")[1].split("RESEARCHERS, BEST FIRST")[0]
    assert details_part.count("What it is:") == 3 and details_part.count("Official source: https://") == 3
    assert 'Matches: "radio astronomy" with "Radio astronomy research"' in details_part
    assert "Fit: strong, rank 1 of 5." in details_part
    assert "Watch out: A referee at the home university is needed." in details_part
    assert "Watch out: The dates are estimated from an earlier round and may change." in details_part
    assert "Watch out: A proof of studentship is required with the application." in details_part
    assert "Step 1: Read the list of offered projects on the official page." in details_part
    # The third top programme has no plan yet, so it shows the next action instead.
    assert details_part.count("Plan:\n") == 2 and "Plan: Not open yet." in details_part

    # Every link in the report is a stored one.
    stored_links = {row["official_link"] for row in strategy["programmes"]}
    stored_links |= {row["eligibility_result"]["source_link"] for row in strategy["programmes"]}
    stored_links |= {row["profile_link"] for row in strategy["researchers"]}
    for link in LINK.findall(report):
        assert link in stored_links, f"a link in the report is not from stored data: {link}"


def test_rejected_plans():
    tool_context = build_full_context()
    assert save_plans([{"number": "1", **GOOD_PLAN}], tool_context)["status"] == "error", "the ranking must come first"
    get_ranked_results(tool_context)

    def reason_for(plan: dict) -> str:
        answer = save_plans([plan], tool_context)
        assert answer["saved"] == [], f"this plan must be rejected: {plan}"
        return answer["rejected"][0]["reason"]

    assert "only written for the programmes in top_programmes" in reason_for({"number": "5", **GOOD_PLAN})
    assert "2 to 5" in reason_for({"number": "1", "steps": ["Read the list of offered projects."]})
    assert "at most 2" in reason_for({"number": "1", "steps": GOOD_PLAN["steps"], "watch_out": ["One thing to watch."] * 3})
    assert "contains a date" in reason_for({"number": "1", "steps": ["Send the application before 2027-01-24.", GOOD_PLAN["steps"][0]]})
    assert "contains a link" in reason_for({"number": "1", "steps": ["Open https://example.org and read it.", GOOD_PLAN["steps"][0]]})
    assert "too short" in reason_for({"number": "1", "steps": ["Apply.", GOOD_PLAN["steps"][0]]})
    assert tool_context.state[STRATEGY_STATE_KEY]["plans"] == {}


def test_with_little_or_nothing_stored():
    # Nothing found yet: an error message, and no report is announced.
    empty_context = FakeToolContext()
    assert get_ranked_results(empty_context)["status"] == "error"
    assert REPORT_READY_STATE_KEY not in empty_context.state

    # Only a search has run. The ranking still works, and says what was not checked.
    tool_context = FakeToolContext()
    add_programmes(tool_context, PROGRAMMES[:2])
    add_programmes(tool_context, ["helsinki-cs-summer-internships"], match_strength="weak")
    answer = get_ranked_results(tool_context)
    assert answer["status"] == "success" and answer["ranked_count"] == 2
    report = tool_context.state[REPORT_STATE_KEY]
    assert "Eligibility: not checked | Fit: not checked | Status: open" in report
    assert "Profile used: nothing was stated" in report
    assert "1 weaker search matches are not ranked here." in report
    assert "Eligibility: not checked." in report and "RESEARCHERS" not in report


if __name__ == "__main__":
    for test_function in [
        test_what_the_model_sees,
        test_ranking_order,
        test_ranking_follows_the_date_and_the_profile,
        test_next_actions,
        test_recheck_hints,
        test_researchers_are_ranked_by_fit,
        test_rejected_plans,
        test_with_little_or_nothing_stored,
    ]:
        print(test_function.__name__)
        test_function()
    print("test_tool_and_report")
    test_tool_and_report(show_report="--show" in sys.argv)
    print("All strategy tool checks passed.")
