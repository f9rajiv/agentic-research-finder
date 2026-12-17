"""The two tools of the Application Strategy agent.

get_ranked_results reads what the other agents stored, ranks the results and
picks the next action for each. save_plans takes the agent's plan for the top
results and checks it. Both rebuild the finished report, which is written by
code in report_builder.py.

The split of work: code ranks, picks the next action, flags dates and builds
the report, so every label, date and link is exactly the stored one. The agent
writes what needs judgement: the plan for the top results.
"""

import datetime

from google.adk.tools import ToolContext

from research_discovery.tools.analysis_tools import ANALYSIS_STATE_KEY, PROGRAMME, check_text, find_result, list_all_results
from research_discovery.tools.date_tools import EXPECTED, NONE_ADVERTISED, OPEN, compute_opening_status, parse_date
from research_discovery.tools.eligibility_check_tools import (
    ELIGIBILITY_STATE_KEY,
    ELIGIBLE,
    NEEDS_PERMIT,
    NOT_ELIGIBLE,
    NOT_VERIFIED,
    UNCLEAR,
)
from research_discovery.tools.eligibility_check_tools import build_profile_basis as build_eligibility_basis
from research_discovery.tools.eligibility_tools import load_rules_data
from research_discovery.tools.fit_tools import FIT_STATE_KEY, PARTIAL, STRONG, WEAK
from research_discovery.tools.fit_tools import build_profile_basis as build_fit_basis
from research_discovery.tools.openalex_tools import NUMBERED_RESEARCHER_IDS_STATE_KEY, format_researcher_number
from research_discovery.tools.profile_tools import read_profile
from research_discovery.tools.report_builder import NOT_CHECKED, build_report
from research_discovery.tools.search_tools import NUMBERED_IDS_STATE_KEY
from research_discovery.tools.shortlist import MATCHES_WORTH_ANALYSING, SEARCH_PROBLEMS_STATE_KEY, is_on_shortlist

# The ranking, the researchers and the plans, kept for follow-up questions.
STRATEGY_STATE_KEY = "strategy_results"
# The finished report text, and a flag that says it is waiting to be shown.
REPORT_STATE_KEY = "strategy_report"
REPORT_READY_STATE_KEY = "strategy_report_ready"

TOP_COUNT = 3

# A hint to recheck is added when the data is older than this, or the deadline is this close.
STALE_AFTER_DAYS = 30
DEADLINE_SOON_DAYS = 14

# The ranking order. A lower value ranks higher.
ELIGIBILITY_ORDER = {ELIGIBLE: 0, NEEDS_PERMIT: 0, NOT_VERIFIED: 1, UNCLEAR: 1, NOT_CHECKED: 1, NOT_ELIGIBLE: 2}
FIT_ORDER = {STRONG: 0, PARTIAL: 1, NOT_CHECKED: 2, WEAK: 3}
OPENING_ORDER = {OPEN: 0, EXPECTED: 1, NONE_ADVERTISED: 2}
NO_DEADLINE_DAYS = 100000

MIN_STEPS = 2
MAX_STEPS = 5
MAX_WATCH_OUT = 2
MIN_STEP_CHARACTERS = 15
MAX_STEP_CHARACTERS = 220

RESEARCHER_NEXT_ACTION = (
    "No position is advertised. Email the researcher, say which of their recent works "
    "interests you, and ask whether they take students."
)


def find_current_result(saved_results: dict, number: str, profile_basis: dict) -> dict | None:
    """Returns the saved result of another agent, but only when it was made for today's profile."""
    saved = saved_results.get(number)
    if saved is None or saved["profile_basis"] != profile_basis:
        return None
    return saved


def find_days_left(deadline: datetime.date | None, today: datetime.date) -> int | None:
    """Days until the deadline. None when there is no deadline or it has passed."""
    if deadline is None or deadline < today:
        return None
    return (deadline - today).days


def find_recheck_hint(programme: dict, days_left: int | None, today: datetime.date) -> str | None:
    """Says when the student should ask for a recheck of this programme."""
    last_checked = parse_date(programme.get("last_checked"))
    if days_left is not None and days_left <= DEADLINE_SOON_DAYS:
        return "The deadline is close. Ask for a recheck to make sure the date still holds."
    if last_checked is not None and (today - last_checked).days > STALE_AFTER_DAYS:
        return "This entry was checked more than 30 days ago. Ask for a recheck."
    return None


def pick_next_action(row: dict) -> str:
    """Picks the next thing the student should do, from the stored facts only."""
    if row["eligibility"] == NOT_ELIGIBLE:
        return "Do not plan on this one. The reason is given under its eligibility."

    if row["opening_status"] == OPEN and row["deadline"] and row["days_left"] is not None:
        action = f"Apply by {row['deadline']} ({row['days_left']} days left)."
    elif row["opening_status"] == OPEN:
        action = "Applications are open and no deadline is published. Apply soon."
    elif row["opening_status"] == EXPECTED:
        action = "Not open yet. " + row["status_reason"] + " Watch the official page for the new call."
    else:
        action = "No call is advertised. Check the official page, or ask the institute whether it takes students."

    if row["eligibility"] == NEEDS_PERMIT:
        action += " A permit is needed, so start with that early."
    elif row["eligibility"] == NOT_VERIFIED:
        action += " First check the official immigration page, because the rules for your case are not verified."
    elif row["eligibility"] == UNCLEAR:
        action += " First clear up the open eligibility point."
    return action


def build_programme_row(result: dict, state, profile: dict, today: datetime.date) -> dict:
    """Collects everything that is known about one programme into one row."""
    programme = result["record"]
    number = result["number"]
    eligibility = find_current_result(state.get(ELIGIBILITY_STATE_KEY, {}), number, build_eligibility_basis(profile))
    fit = find_current_result(state.get(FIT_STATE_KEY, {}), number, build_fit_basis(profile))
    deadline = parse_date(programme.get("application_deadline"))
    days_left = find_days_left(deadline, today)
    row = {
        "number": number,
        "name": programme["name"],
        "institution": programme.get("university"),
        "country": programme.get("country"),
        "official_link": programme.get("official_link"),
        "last_checked": programme.get("last_checked"),
        **compute_opening_status(programme, today),
        "deadline": programme.get("application_deadline"),
        "deadline_status": programme.get("deadline_status"),
        "deadline_cycle": programme.get("deadline_cycle"),
        "deadline_passed": deadline is not None and deadline < today,
        "days_left": days_left,
        "eligibility": eligibility["label"] if eligibility else NOT_CHECKED,
        "eligibility_result": eligibility,
        "fit": fit["fit_level"] if fit else NOT_CHECKED,
        "fit_result": fit,
        "analysis": state.get(ANALYSIS_STATE_KEY, {}).get(number),
        "recheck_hint": find_recheck_hint(programme, days_left, today),
        "required_skills": programme.get("required_skills") or [],
        "notes": programme.get("notes"),
    }
    row["next_action"] = pick_next_action(row)
    return row


def ranking_key(row: dict) -> tuple:
    """The order of the ranking: eligibility, then fit, then opening, then the nearest deadline."""
    fit_rank = row["fit_result"]["fit_rank"] if row["fit_result"] and row["fit_result"]["fit_rank"] else NO_DEADLINE_DAYS
    return (
        ELIGIBILITY_ORDER[row["eligibility"]],
        FIT_ORDER[row["fit"]],
        OPENING_ORDER[row["opening_status"]],
        row["days_left"] if row["days_left"] is not None else NO_DEADLINE_DAYS,
        fit_rank,
        int(row["number"]),
    )


def is_weak_match(result: dict) -> bool:
    """A programme that matched the search only weakly. A researcher is never a weak match."""
    return result["kind"] == PROGRAMME and result["record"]["match_strength"] not in MATCHES_WORTH_ANALYSING


def is_ranked(result: dict, state) -> bool:
    """A result is ranked when Discovery passed it on, or when another agent has a result for it.

    The second case is a result the student asked about by its number.
    """
    number = result["number"]
    if is_on_shortlist(state, number, result["record"].get("match_strength")):
        return True
    return number in state.get(ELIGIBILITY_STATE_KEY, {}) or number in state.get(FIT_STATE_KEY, {})


def find_not_passed_on(tool_context: ToolContext) -> list:
    """Lists the good matches that are not ranked, because one search passes on a limited number of results."""
    return [
        {"number": result["number"], "name": result["record"]["name"]}
        for result in list_all_results(tool_context)
        if not is_weak_match(result) and not is_ranked(result, tool_context.state)
    ]


def rank_programmes(tool_context: ToolContext, profile: dict, today: datetime.date) -> dict:
    """Builds the rows of all ranked programmes, best first, and counts the weak matches left out."""
    rows = []
    left_out_count = 0
    for position in range(1, len(tool_context.state.get(NUMBERED_IDS_STATE_KEY, [])) + 1):
        result = find_result(tool_context, position)
        if is_ranked(result, tool_context.state):
            rows.append(build_programme_row(result, tool_context.state, profile, today))
        elif is_weak_match(result):
            left_out_count += 1
    rows.sort(key=ranking_key)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return {"rows": rows, "left_out_count": left_out_count}


def rank_researchers(tool_context: ToolContext, profile: dict) -> list:
    """Builds the rows of all ranked researchers, ordered by their fit."""
    rows = []
    fit_results = tool_context.state.get(FIT_STATE_KEY, {})
    for position in range(1, len(tool_context.state.get(NUMBERED_RESEARCHER_IDS_STATE_KEY, [])) + 1):
        result = find_result(tool_context, format_researcher_number(position))
        if not is_ranked(result, tool_context.state):
            continue
        researcher = result["record"]
        fit = find_current_result(fit_results, result["number"], build_fit_basis(profile))
        rows.append({
            "number": result["number"],
            "position": position,
            "name": researcher["name"],
            "institutions": researcher.get("institutions", []),
            "profile_link": researcher.get("profile_link"),
            "fit": fit["fit_level"] if fit else NOT_CHECKED,
            "fit_result": fit,
            "analysis": tool_context.state.get(ANALYSIS_STATE_KEY, {}).get(result["number"]),
            "next_action": RESEARCHER_NEXT_ACTION,
        })
    rows.sort(key=lambda row: (
        FIT_ORDER[row["fit"]],
        row["fit_result"]["fit_rank"] if row["fit_result"] and row["fit_result"]["fit_rank"] else NO_DEADLINE_DAYS,
        row["position"],
    ))
    return rows


def build_row_for_agent(row: dict) -> dict:
    """Builds what the agent reads about one top result, to write its plan."""
    eligibility = row["eligibility_result"]
    fit = row["fit_result"]
    analysis = row["analysis"]
    return {
        "number": row["number"],
        "name": row["name"],
        "rank": row["rank"],
        "next_action": row["next_action"],
        "opening_status": row["opening_status"],
        "status_reason": row["status_reason"],
        "deadline_status": row["deadline_status"],
        "days_left": row["days_left"],
        "eligibility": row["eligibility"],
        "eligibility_explanation": eligibility["explanation"] if eligibility else None,
        "fit": row["fit"],
        "fit_explanation": fit["explanation"] if fit else None,
        "fit_missing": fit["missing"] if fit else [],
        "what_it_is": analysis["summary"] if analysis else None,
        "caveats": (analysis["caveats"] + analysis["standard_caveats"]) if analysis else [],
        "required_skills": row["required_skills"],
        "notes": row["notes"],
    }


def save_strategy(tool_context: ToolContext, strategy: dict) -> None:
    """Stores the strategy and rebuilds the finished report from it."""
    profile = read_profile(tool_context.state)
    tool_context.state[STRATEGY_STATE_KEY] = strategy
    tool_context.state[REPORT_STATE_KEY] = build_report(strategy, profile, load_rules_data()["disclaimer"])
    tool_context.state[REPORT_READY_STATE_KEY] = True


def get_ranked_results(tool_context: ToolContext) -> dict:
    """Ranks everything that was found for the student and returns the top programmes for planning.

    Call this first. It reads what the other agents stored: the found programmes
    and researchers, their assessments, the eligibility results and the fit
    results. It runs no search and reads no web page.

    Returns:
        A dict with "status". On success it also holds:
        - ranked_count: how many programmes were ranked.
        - top_programmes: the best ranked programmes, at most 3, with everything
          known about each: next_action, opening_status with status_reason,
          days_left, eligibility with eligibility_explanation, fit with
          fit_explanation and fit_missing, what_it_is, caveats, required_skills
          and notes. Write a plan for each of these.
        - student: what the student said about their studies, interests, skills
          and projects.
        - report_note: how your final answer is handled.
        When nothing was found yet, the dict holds "status": "error" and an
        "error_message". Then tell the student and stop.
    """
    profile = read_profile(tool_context.state)
    today = datetime.date.today()
    ranked = rank_programmes(tool_context, profile, today)
    researchers = rank_researchers(tool_context, profile)
    if not ranked["rows"] and not researchers:
        return {
            "status": "error",
            "error_message": "Nothing has been found yet, so there is nothing to rank. A search has to run first.",
        }

    save_strategy(tool_context, {
        "checked_on": today.isoformat(),
        "programmes": ranked["rows"],
        "left_out_count": ranked["left_out_count"],
        "not_passed_on": find_not_passed_on(tool_context),
        "search_problems": dict(tool_context.state.get(SEARCH_PROBLEMS_STATE_KEY) or {}),
        "researchers": researchers,
        "top_numbers": [row["number"] for row in ranked["rows"][:TOP_COUNT]],
        "plans": {},
    })
    return {
        "status": "success",
        "ranked_count": len(ranked["rows"]),
        "top_programmes": [build_row_for_agent(row) for row in ranked["rows"][:TOP_COUNT]],
        "student": build_fit_basis(profile),
        "report_note": (
            "The finished report is built by the system from stored data and shown to the student "
            "in place of your final answer. So your final answer is one short line."
        ),
    }


def check_plan(plan: dict) -> str | None:
    """Checks one plan. Returns what is wrong, or None when it is fine."""
    steps = plan.get("steps")
    if not isinstance(steps, list) or not MIN_STEPS <= len(steps) <= MAX_STEPS:
        return f"steps must be a list of {MIN_STEPS} to {MAX_STEPS} short texts."
    watch_out = plan.get("watch_out", [])
    if not isinstance(watch_out, list) or len(watch_out) > MAX_WATCH_OUT:
        return f"watch_out must be a list of at most {MAX_WATCH_OUT} short texts."
    for label, texts in (("A step", steps), ("A watch_out item", watch_out)):
        for text in texts:
            problem = check_text(label, text, MIN_STEP_CHARACTERS, MAX_STEP_CHARACTERS)
            if problem:
                return problem
    return None


def save_plans(plans: list[dict], tool_context: ToolContext) -> dict:
    """Saves your plan for each top programme. Call it once with all of them.

    Args:
        plans: One item per programme in top_programmes. Each item is an object with:
            - number: the number of the programme, exactly as you received it.
            - steps: a list of 2 to 5 short steps, in the order the student should
              do them. Each step is one plain sentence that starts with a verb.
            - watch_out: a list of at most 2 short texts, each one thing that could
              make the application fail. Use an empty list when there is nothing.
            Do not write links, dates or money amounts. The report shows the exact
            values from stored data.

    Returns:
        A dict with "status": "success" and:
        - saved: the numbers whose plan was saved.
        - rejected: items that were not saved, each with number and reason. Correct
          them and call this tool again with only the corrected items.
        - still_waiting: top programmes that have no plan yet.
    """
    strategy = tool_context.state.get(STRATEGY_STATE_KEY)
    if strategy is None:
        return {"status": "error", "error_message": "Call get_ranked_results first."}
    if not isinstance(plans, list) or not plans:
        return {"status": "error", "error_message": "plans must be a list with at least one item."}

    saved_plans = dict(strategy["plans"])
    saved = []
    rejected = []
    for plan in plans:
        if not isinstance(plan, dict):
            rejected.append({"number": None, "reason": "Each item must be an object."})
            continue
        number = str(plan.get("number", "")).strip()
        if number not in strategy["top_numbers"]:
            rejected.append({"number": number, "reason": "A plan is only written for the programmes in top_programmes."})
            continue
        problem = check_plan(plan)
        if problem:
            rejected.append({"number": number, "reason": problem})
            continue
        saved_plans[number] = {
            "steps": [step.strip() for step in plan["steps"]],
            "watch_out": [item.strip() for item in plan.get("watch_out", [])],
        }
        saved.append(number)

    save_strategy(tool_context, {**strategy, "plans": saved_plans})
    return {
        "status": "success",
        "saved": saved,
        "rejected": rejected,
        "still_waiting": [number for number in strategy["top_numbers"] if number not in saved_plans],
    }
