"""Checks for the Eligibility & Mobility agent. They call the real model, so the VPN must be on.

Run it from the project folder (takes about two minutes):

    python -m tests.test_eligibility_agent
    python -m tests.test_eligibility_agent --show     # also print every answer

The session state is filled with real programme records and a saved profile.
Then the agent runs on that state. No web page is read.
"""

import asyncio
import logging
import re
import sys

from google.adk.runners import InMemoryRunner

from research_discovery.agents.eligibility import build_eligibility_agent
from research_discovery.config import load_settings
from research_discovery.tools.eligibility_check_tools import ELIGIBILITY_STATE_KEY
from research_discovery.tools.search_tools import DETAILS_STATE_KEY
from tests.test_analysis_agent import APP_NAME, names_of_calls, run_analysis
from tests.test_eligibility_check_tools import build_context

CHECK_TOOL = "check_eligibility"
SAVE_TOOL = "save_eligibility"
MAX_SAVE_CALLS = 3
LINK = re.compile(r"https?://[^\s)\]]+")

LABEL_PHRASES = {
    "eligible": "eligible",
    "needs_permit": "a permit is needed",
    "not_eligible": "not eligible",
    "not_verified": "not verified, check the official page",
    "unclear": "unclear",
}


def find_known_links(state: dict) -> set:
    """Collects every link the agent may show: the saved sources and the programme pages."""
    links = set()
    for result in state.get(ELIGIBILITY_STATE_KEY, {}).values():
        links.add(result["source_link"])
    for detail in state.get(DETAILS_STATE_KEY, {}).values():
        links.add(detail["official_link"])
    return {link for link in links if link}


def check_no_leaked_reasoning(run: dict) -> None:
    """The model's private reasoning must never reach the student."""
    assert "think>" not in run["final_text"], f"reasoning leaked into the answer: {run['final_text'][:300]}"


def check_common_rules(run: dict, expected_labels: dict) -> None:
    """The rules every full run must keep. expected_labels maps number -> allowed labels."""
    call_names = names_of_calls(run)
    assert call_names and call_names[0] == CHECK_TOOL, f"the first call was not {CHECK_TOOL}: {call_names}"
    assert SAVE_TOOL in call_names, "nothing was saved"
    assert call_names.count(SAVE_TOOL) <= MAX_SAVE_CALLS, f"too many save calls: {call_names}"
    assert set(call_names) <= {CHECK_TOOL, SAVE_TOOL}, call_names

    saved = run["state"].get(ELIGIBILITY_STATE_KEY, {})
    assert sorted(saved) == sorted(expected_labels), f"saved {sorted(saved)}, expected {sorted(expected_labels)}"
    for number, allowed_labels in expected_labels.items():
        label = saved[number]["label"]
        assert label in allowed_labels, f"number {number} got '{label}', expected one of {allowed_labels}: {saved[number]['explanation']}"

    answer_text = run["final_text"]
    check_no_leaked_reasoning(run)
    assert "**" not in answer_text, "the answer uses Markdown"
    assert answer_text.strip().startswith("Eligibility checked for:"), answer_text[:120]
    assert "not legal advice" in answer_text, "the disclaimer is missing"
    known_links = find_known_links(run["state"])
    for link in LINK.findall(answer_text):
        assert link.rstrip(".,") in known_links, f"a link in the answer is not from stored data: {link}"
    for number, result in saved.items():
        assert result["name"] in answer_text, f"number {number} is missing from the answer"
        block = answer_text.split(result["name"], 1)[1].split("\n\n", 1)[0]
        phrase = LABEL_PHRASES[result["label"]]
        assert f"Eligibility: {phrase}" in block, f"number {number}: expected '{phrase}' in: {block[:200]}"
        if result["source_link"]:
            assert result["source_link"] in block, f"number {number}: the source link is missing"


def check_non_eu_student_in_finland(run: dict) -> None:
    check_common_rules(run, {
        "1": ["eligible"],                    # open to students at Finnish universities
        "2": ["not_eligible"],                # only University of Helsinki students
        "3": ["needs_permit"],                # Germany, applicant from abroad, priority is not a limit
        "4": ["not_verified"],                # Switzerland, no checked rules
        "5": ["not_eligible"],                # Swiss or EU citizens only
        "6": ["not_eligible", "unclear"],     # on-site for EU citizens only, online possible
    })
    saved = run["state"][ELIGIBILITY_STATE_KEY]
    assert saved["2"]["programme_limit"] == "not_allowed" and saved["5"]["programme_limit"] == "not_allowed"
    assert saved["2"]["source_label"] == "Programme page"
    assert "Nepal" in run["final_text"] and "Finland" in run["final_text"]


def check_eu_citizen(run: dict) -> None:
    check_common_rules(run, {
        "1": ["eligible"],                    # German citizen, programme in Germany
        "2": ["eligible"],                    # Swiss or EU citizens: free movement rule
        "3": ["not_eligible"],                # British citizens and UK home students only
        "4": ["not_verified", "unclear"],     # United Kingdom, no checked rules
    })
    saved = run["state"][ELIGIBILITY_STATE_KEY]
    assert saved["1"]["applicant_category"] == "local_student"
    assert saved["2"]["programme_limit"] == "allowed", saved["2"]["explanation"]


def check_rule_options(run: dict) -> None:
    # Both pay a stipend and neither record says the internship is part of the studies,
    # so "eligible, no permit needed" would be an unsupported answer.
    check_common_rules(run, {
        "1": ["needs_permit", "unclear"],
        "2": ["needs_permit", "unclear"],
    })
    save_calls = [call for call in run["tool_calls"] if call["name"] == SAVE_TOOL]
    for assessment in save_calls[-1]["arguments"]["assessments"]:
        assert "rule_option" in assessment, f"no rule option was chosen: {assessment}"
    saved = run["state"][ELIGIBILITY_STATE_KEY]
    for number in ("1", "2"):
        assert saved[number]["rule_evidence"] is None or saved[number]["immigration_verdict"] != "eligible"


def check_incomplete_profile(run: dict) -> None:
    assert names_of_calls(run) == [CHECK_TOOL], names_of_calls(run)
    assert ELIGIBILITY_STATE_KEY not in run["state"]
    check_no_leaked_reasoning(run)
    answer_text = run["final_text"].lower()
    assert "permit" in answer_text, f"the agent did not ask for the permit: {run['final_text']}"
    assert "eligibility:" not in answer_text, "a result was given without a complete profile"


def check_one_by_number(run: dict) -> None:
    first_call = run["tool_calls"][0]
    assert [str(number) for number in first_call["arguments"].get("numbers", [])] == ["2"], first_call
    check_common_rules(run, {"2": ["not_eligible"]})


FINLAND_PROGRAMMES = [
    "helsinki-cs-summer-internships", "hilife-research-trainee-scholarships", "eso-summer-research",
    "eth-ssrf", "biozentrum-research-summer", "camk-summer-student-program",
]
NEPALESE_IN_FINLAND = {
    "nationalities": ["Nepal"], "residence_country": "Finland",
    "permit_type": "student_permit", "home_university": "University of Oulu",
}

CASES = [
    (
        "non-EU student in Finland, six programmes",
        build_context(FINLAND_PROGRAMMES, **NEPALESE_IN_FINLAND).state,
        "Can I apply to these programmes?",
        check_non_eu_student_in_finland,
    ),
    (
        "EU citizen living in another EU country",
        build_context(
            ["eso-summer-research", "biozentrum-research-summer", "mrc-lms-undergraduate-summer-programme", "cambridge-amgen-scholars"],
            nationalities=["Germany"], residence_country="Sweden", home_university="Lund University",
        ).state,
        "Check my eligibility.",
        check_eu_citizen,
    ),
    (
        "country with two rules that differ",
        build_context(
            ["leaps-leiden-esa-summer", "uva-vu-physics-summer-internship"],
            nationalities=["India"], residence_country="Netherlands",
            permit_type="student_permit", home_university="University of Amsterdam",
        ).state,
        "Am I eligible for these?",
        check_rule_options,
    ),
    (
        "profile without the permit",
        build_context(FINLAND_PROGRAMMES[:2], nationalities=["Nepal"], residence_country="Finland").state,
        "Can I apply to these programmes?",
        check_incomplete_profile,
    ),
    (
        "one programme asked by number",
        build_context(FINLAND_PROGRAMMES, **NEPALESE_IN_FINLAND).state,
        "Am I eligible for number 2?",
        check_one_by_number,
    ),
]


def print_run(run: dict) -> None:
    for call in run["tool_calls"]:
        print(f"  call: {call['name']}({str(call['arguments'])[:900]})")
    print("  " + run["final_text"].strip().replace("\n", "\n  "))


async def run_all_cases(show_answers: bool) -> int:
    """Runs every case and returns how many failed."""
    runner = InMemoryRunner(agent=build_eligibility_agent(load_settings()), app_name=APP_NAME)
    failed_count = 0
    for position, (case_name, state, message, check_function) in enumerate(CASES, start=1):
        run = await run_analysis(runner, f"eligibility_case_{position}", state, message)
        print(f"\n{case_name}")
        saved = run["state"].get(ELIGIBILITY_STATE_KEY, {})
        print("  " + ", ".join(f"{number}: {result['label']} ({result['programme_limit']})" for number, result in sorted(saved.items())))
        try:
            check_function(run)
            print("  passed")
        except AssertionError as failed_check:
            failed_count += 1
            print(f"  FAILED: {failed_check}")
            print_run(run)
            continue
        if show_answers:
            print_run(run)
    return failed_count


if __name__ == "__main__":
    logging.getLogger("google_adk").setLevel(logging.ERROR)
    failed_cases = asyncio.run(run_all_cases("--show" in sys.argv))
    if failed_cases:
        print(f"\n{failed_cases} of {len(CASES)} eligibility cases failed.")
        sys.exit(1)
    print("\nAll Eligibility agent checks passed.")
