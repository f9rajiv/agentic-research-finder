"""Builds the finished report as plain text, from stored data only.

Every label, date and link in the report comes from session state, so nothing
is copied or retyped by the model. The text is kept simple: one fact per line
and an empty line between blocks, so it reads well in the terminal and in the
browser.

Level 1 is the short block every result gets. Level 2 is the longer block with
the reasons, shown for the top results.
"""

from research_discovery.tools.profile_tools import ASSUMED_FROM_MESSAGE
from research_discovery.tools.shortlist import PROGRAMME, RESEARCHER

NOT_CHECKED = "not_checked"

ELIGIBILITY_PHRASES = {
    "eligible": "eligible",
    "needs_permit": "a permit is needed",
    "not_eligible": "not eligible",
    "not_verified": "not verified, check the official page",
    "unclear": "unclear",
    NOT_CHECKED: "not checked",
}
FIT_PHRASES = {"strong": "strong", "partial": "partial", "weak": "weak", NOT_CHECKED: "not checked"}
OPENING_PHRASES = {"open": "open", "expected": "expected", "none_advertised": "none advertised"}

def describe_residence_assumption(profile: dict) -> str:
    """The note shown after the country of residence when the student did not state it."""
    source = "your message" if profile["residence_assumed_from"] == ASSUMED_FROM_MESSAGE else "your university"
    return f"(assumed from {source}, tell me if this is wrong)"


PROFILE_LABELS = [
    ("nationality", "nationalities"),
    ("lives in", "residence_country"),
    ("permit", "permit_type"),
    ("university", "home_university"),
    ("degree level", "degree_level"),
    ("field", "field"),
    ("interests", "interests"),
    ("skills and projects", "skills_and_projects"),
    ("wants to go to", "target_countries"),
]


def describe_profile(profile: dict) -> str:
    """One line with the profile facts the results rest on, so a wrong one is easy to spot."""
    parts = []
    for label, field_name in PROFILE_LABELS:
        value = profile.get(field_name)
        if isinstance(value, list):
            value = ", ".join(value)
        if not value:
            continue
        shown_value = str(value).replace("_", " ")
        if field_name == "residence_country" and profile.get("residence_assumed_from"):
            shown_value += f" {describe_residence_assumption(profile)}"
        parts.append(f"{label}: {shown_value}")
    return "; ".join(parts) if parts else "nothing was stated"


def describe_deadline(row: dict) -> str:
    """The deadline line of a programme, with its confirmed or estimated label."""
    if not row["deadline"]:
        return "Deadline: none published"
    round_text = f", {row['deadline_cycle']} round" if row["deadline_cycle"] else ""
    if row["deadline_status"] == "estimated":
        # An estimated date is the date of an earlier round, so it is never shown as a countdown.
        return f"Deadline: last known {row['deadline']} (estimated{round_text}). Expect a similar date for the next round."
    text = f"Deadline: {row['deadline']} ({row['deadline_status']}{round_text})"
    if row["deadline_passed"]:
        return text + ", this date has passed"
    if row["days_left"] is not None:
        return text + f", {row['days_left']} days left"
    return text


def describe_place(row: dict) -> str:
    return ", ".join(part for part in (row["institution"], row["country"]) if part) or "Institution not stated"


def build_programme_summary(row: dict) -> list[str]:
    """Level 1: the short block of one programme."""
    lines = [
        f"{row['number']}. {row['name']}",
        describe_place(row),
        f"Eligibility: {ELIGIBILITY_PHRASES[row['eligibility']]} | Fit: {FIT_PHRASES[row['fit']]} "
        f"| Status: {OPENING_PHRASES[row['opening_status']]}",
        describe_deadline(row),
        f"Next: {row['next_action']}",
        f"Link: {row['official_link']}",
    ]
    checked_line = f"Last checked: {row['last_checked']}"
    if row["recheck_hint"]:
        checked_line += f". {row['recheck_hint']}"
    lines.append(checked_line)
    return lines


def build_eligibility_lines(row: dict) -> list[str]:
    """Level 2: why this eligibility, with the page to open."""
    result = row["eligibility_result"]
    if result is None:
        return ["Eligibility: not checked."]
    lines = [f"Eligibility: {ELIGIBILITY_PHRASES[result['label']]}. {result['explanation']}"]
    if result["source_link"]:
        lines.append(f"{result['source_label']}: {result['source_link']}")
    return lines


def build_fit_lines(row: dict) -> list[str]:
    """Level 2: why this fit, with what matches and what is missing."""
    result = row["fit_result"]
    if result is None:
        return ["Fit: not checked."]
    fit_text = f"Fit: {result['fit_level']}"
    if result["fit_rank"] is not None:
        fit_text += f", rank {result['fit_rank']} of {result['ranked_among']}"
    lines = [f"{fit_text}. {result['explanation']}"]
    if result["matches"]:
        pairs = [f'"{match["student_words"]}" with "{match["record_words"]}"' for match in result["matches"]]
        lines.append("Matches: " + "; ".join(pairs))
    if result["missing"]:
        lines.append("Missing: " + "; ".join(result["missing"]))
    if result.get("level_note"):
        lines.append(f"Level: {result['level_note']}")
    return lines


def collect_watch_out(row: dict, plan: dict | None) -> list[str]:
    """Everything the student must watch out for: from the assessment and from the plan."""
    items = []
    if row.get("analysis"):
        items.extend(row["analysis"]["caveats"] + row["analysis"]["standard_caveats"])
    if plan:
        items.extend(plan["watch_out"])
    return items


def build_programme_details(row: dict, plan: dict | None) -> list[str]:
    """Level 2: the longer block of one top programme."""
    lines = [f"{row['number']}. {row['name']}"]
    analysis = row["analysis"]
    if analysis:
        lines.append(f"What it is: {analysis['summary']}")
        lines.append(f"Suited for: {analysis['suited_for']}")
    lines.extend(build_eligibility_lines(row))
    lines.extend(build_fit_lines(row))
    lines.append(f"Dates: {row['status_reason']}")
    for item in collect_watch_out(row, plan):
        lines.append(f"Watch out: {item}")
    if plan:
        lines.append("Plan:")
        lines.extend(f"Step {position}: {step}" for position, step in enumerate(plan["steps"], start=1))
    else:
        lines.append(f"Plan: {row['next_action']}")
    return lines


def build_researcher_summary(row: dict) -> list[str]:
    """The block of one researcher."""
    lines = [f"{row['number']}. {row['name']}"]
    if row["institutions"]:
        lines.append(", ".join(str(institution) for institution in row["institutions"]))
    fit = row["fit_result"]
    if fit is None:
        lines.append("Fit: not checked")
    else:
        fit_text = f"Fit: {fit['fit_level']}"
        if fit["fit_rank"] is not None:
            fit_text += f", rank {fit['fit_rank']} of {fit['ranked_among']}"
        lines.append(f"{fit_text}. {fit['explanation']}")
    if row["analysis"]:
        lines.append(f"Works on: {row['analysis']['summary']}")
    lines.append(f"Next: {row['next_action']}")
    if row["profile_link"]:
        lines.append(f"Profile: {row['profile_link']}")
    return lines


def join_blocks(blocks: list) -> str:
    """Joins blocks of lines with an empty line between them."""
    return "\n\n".join("\n".join(block) for block in blocks if block)


def build_example_request(number: str) -> str:
    """Writes what the student can type to have one result checked, with a number that is really in the list."""
    if number.startswith("R"):
        return f'"tell me more about {number}"'
    return f'"explain number {number}"'


def build_not_passed_on_block(not_passed_on: list) -> list:
    """Names the good matches that are not ranked, so the student knows they exist and can ask for one."""
    if not not_passed_on:
        return []
    return [
        f"MORE MATCHES, NOT CHECKED YET ({len(not_passed_on)})",
        f"Want one of these checked? Ask by its number, for example {build_example_request(not_passed_on[0]['number'])}.",
    ] + [f"{result['number']}. {result['name']}" for result in not_passed_on]


def build_report(strategy: dict, profile: dict, disclaimer: str) -> str:
    """Builds the whole report text from the stored strategy."""
    programmes = strategy["programmes"]
    researchers = strategy["researchers"]
    blocks = [[
        "YOUR RANKED RESULTS",
        f"Built on {strategy['checked_on']} from stored data. No web page was read for this report.",
        f"Profile used: {describe_profile(profile)}",
        "If something in the profile is wrong, tell me and the results will be checked again.",
    ]]

    if programmes:
        blocks.append([f"PROGRAMMES, BEST FIRST ({len(programmes)})"])
        blocks.extend(build_programme_summary(row) for row in programmes)
        top_rows = [row for row in programmes if row["number"] in strategy["top_numbers"]]
        blocks.append([f"DETAILS FOR THE TOP {len(top_rows)}"])
        blocks.extend(build_programme_details(row, strategy["plans"].get(row["number"])) for row in top_rows)
    else:
        blocks.append(["PROGRAMMES", "No programme was ranked."])
    # A search that could not run is said plainly, so "nothing found" is never mistaken for "nothing exists".
    search_problems = strategy.get("search_problems") or {}
    if search_problems.get(PROGRAMME):
        blocks.append([f"The programme search could not run in this search: {search_problems[PROGRAMME]}."])

    if researchers:
        blocks.append([f"RESEARCHERS, BEST FIRST ({len(researchers)})"])
        blocks.extend(build_researcher_summary(row) for row in researchers)
    if search_problems.get(RESEARCHER):
        blocks.append([f"The researcher search could not run in this search: {search_problems[RESEARCHER]}."])

    blocks.append(build_not_passed_on_block(strategy.get("not_passed_on") or []))

    closing = []
    if strategy["left_out_count"]:
        closing.append(f"{strategy['left_out_count']} weaker search matches are not ranked here.")
    closing.extend([
        'You can ask for more, for example "explain number 5" or "recheck number 3".',
        disclaimer,
    ])
    blocks.append(closing)
    return join_blocks(blocks)
