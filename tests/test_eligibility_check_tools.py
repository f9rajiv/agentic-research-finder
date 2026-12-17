"""Checks for the two eligibility check tools. They use the real rules file and real
programme records, and need no internet and no model.

Run it from the project folder:

    python -m tests.test_eligibility_check_tools
"""

import datetime

from google.adk.tools import FunctionTool

from research_discovery.rag.ingestion import load_opportunities
from research_discovery.tools.eligibility_check_tools import (
    ELIGIBILITY_PENDING_STATE_KEY,
    ELIGIBILITY_STATE_KEY,
    check_eligibility,
    decide_label,
    find_applicant_category,
    save_eligibility,
)
from research_discovery.tools.profile_tools import EMPTY_PROFILE, save_student_profile
from research_discovery.tools.search_tools import add_numbers, build_detail, save_details_in_state

GOOD_EXPLANATION = "The official rules allow this for the student, and the programme states no limit that excludes them."


class FakeToolContext:
    """Stands in for ADK's tool context. The tools only use its state dict."""

    def __init__(self):
        self.state = {}


def add_programmes(tool_context: FakeToolContext, programme_ids: list[str], match_strength: str = "strong") -> None:
    """Puts real programme records into session state, the way the search tool does."""
    entries_by_id = {entry["id"]: entry for entry in load_opportunities()}
    today = datetime.date.today()
    details = [
        build_detail({"entry": entries_by_id[programme_id], "match_strength": match_strength, "unknown_filter_fields": []}, today)
        for programme_id in programme_ids
    ]
    add_numbers(tool_context, details)
    save_details_in_state(tool_context, details)


def build_context(programme_ids: list[str], **profile_fields) -> FakeToolContext:
    """A session with these programmes found and this profile saved."""
    tool_context = FakeToolContext()
    add_programmes(tool_context, programme_ids)
    if profile_fields:
        answer = save_student_profile(tool_context, **profile_fields)
        assert answer["problems"] == [], answer["problems"]
    return tool_context


def profile_of(nationalities, residence_country, permit_type=None) -> dict:
    return {**EMPTY_PROFILE, "nationalities": nationalities, "residence_country": residence_country, "permit_type": permit_type}


def test_applicant_categories():
    def category(profile, country):
        return find_applicant_category(profile, country)["category"]

    nepalese_in_finland = profile_of(["Nepal"], "Finland", "student_permit")
    assert category(nepalese_in_finland, "Finland") == "international_student_in_country"
    assert category(nepalese_in_finland, "Germany") == "international_applicant_abroad"
    assert category(profile_of(["Finland"], "Finland"), "Finland") == "local_student"
    assert category(profile_of(["Finland"], "Finland"), "Germany") == "eu_eea_applicant"
    assert category(profile_of(["Norway"], "Norway"), "Switzerland") == "eu_eea_applicant"
    # A permanent resident counts as local. A citizen living abroad is still local at home.
    assert category(profile_of(["India"], "Germany", "permanent_residence"), "Germany") == "local_student"
    assert category(profile_of(["Finland"], "Japan"), "Finland") == "local_student"
    # The United Kingdom is outside free movement, in both directions.
    assert category(profile_of(["Germany"], "Germany"), "United Kingdom") == "international_applicant_abroad"
    assert category(profile_of(["United Kingdom"], "United Kingdom"), "Finland") == "international_applicant_abroad"
    # One EU passport is enough.
    assert category(profile_of(["India", "Ireland"], "India"), "Finland") == "eu_eea_applicant"
    # Another kind of permit: the rules file has no category, so none is made up.
    other_permit = find_applicant_category(profile_of(["India"], "Finland", "other_permit"), "Finland")
    assert other_permit["category"] is None and "no rules for that case" in other_permit["reason"]


def test_labels():
    assert decide_label("eligible", "none_stated") == "eligible"
    assert decide_label("eligible", "allowed") == "eligible"
    assert decide_label("needs_permit", "allowed") == "needs_permit"
    assert decide_label("not_verified", "none_stated") == "not_verified"
    # The programme's own limit can only make things worse, never better.
    assert decide_label("eligible", "not_allowed") == "not_eligible"
    assert decide_label("eligible", "unclear") == "unclear"
    assert decide_label("not_eligible", "allowed") == "not_eligible"


def test_what_the_model_sees():
    schema = FunctionTool(check_eligibility)._get_declaration().parameters_json_schema or {}
    assert sorted(schema.get("properties", {})) == ["numbers"] and not schema.get("required")
    save_schema = FunctionTool(save_eligibility)._get_declaration().parameters_json_schema or {}
    assert sorted(save_schema.get("properties", {})) == ["assessments"]


def test_incomplete_profile():
    tool_context = build_context(["eso-summer-research"], nationalities=["Nepal"], residence_country="Finland")
    answer = check_eligibility(tool_context)
    assert answer["status"] == "error"
    assert answer["missing"] == ["type of residence permit in the country of residence"]
    assert ELIGIBILITY_PENDING_STATE_KEY not in tool_context.state


def test_non_eu_student_in_finland():
    programme_ids = ["helsinki-cs-summer-internships", "eso-summer-research", "eth-ssrf", "esa-student-internships"]
    tool_context = build_context(
        programme_ids, nationalities=["Nepal"], residence_country="Finland",
        permit_type="student_permit", home_university="University of Oulu",
    )
    answer = check_eligibility(tool_context)
    assert answer["status"] == "success" and "not legal advice" in answer["disclaimer"]
    assert answer["profile_used"]["is_eu_eea_or_swiss_citizen"] is False
    records = {record["number"]: record for record in answer["programmes"]}

    finland = records["1"]
    assert finland["applicant_category"] == "international_student_in_country"
    assert finland["tier"] == "verified" and finland["immigration_verdict"] == "eligible"
    assert finland["student_lives_in_this_country"] is True
    assert "nationality_limits" in finland["programme_limits"]
    # The model reads the rule, but never its links.
    assert finland["rules"] and "sources" not in finland["rules"][0]
    assert "official_link" not in finland and "http" not in str(finland["rules"])

    germany = records["2"]
    assert germany["applicant_category"] == "international_applicant_abroad"
    assert germany["immigration_verdict"] == "needs_permit"

    # Switzerland has no checked rules for this case, so nothing is claimed.
    switzerland = records["3"]
    assert switzerland["tier"] == "live" and switzerland["immigration_verdict"] == "not_verified"
    assert switzerland["rules"] == []

    # ESA does not state its country, so the result is unclear.
    no_country = records["4"]
    assert no_country["country"] is None and no_country["immigration_verdict"] == "unclear"

    saved = save_eligibility(
        [
            {"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION},
            {"number": "2", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION},
            {"number": 3, "programme_limit": "none_stated", "explanation": GOOD_EXPLANATION},
        ],
        tool_context,
    )
    assert [(item["number"], item["label"]) for item in saved["saved"]] == [
        ("1", "eligible"), ("2", "needs_permit"), ("3", "not_verified"),
    ]
    assert saved["rejected"] == [] and saved["still_waiting"] == ["4"]
    # Each saved programme comes with the one page the student should open.
    first, second, third = saved["saved"]
    assert first["source_label"] == "Official source" and "migri.fi" in first["source_link"]
    assert second["source_label"] == "Official source" and second["country"] == "Germany"
    assert third["source_label"] == "Official page to check" and third["source_link"].startswith("https://")
    assert first["name"] == tool_context.state["opportunity_details"]["helsinki-cs-summer-internships"]["name"]

    # When the programme's own limit decides, the programme page is the source.
    limited = save_eligibility(
        [{"number": "4", "programme_limit": "not_allowed", "explanation": GOOD_EXPLANATION}], tool_context
    )["saved"][0]
    assert limited["label"] == "not_eligible" and limited["source_label"] == "Programme page"
    assert limited["source_link"] == tool_context.state["opportunity_details"]["esa-student-internships"]["official_link"]

    stored = tool_context.state[ELIGIBILITY_STATE_KEY]
    # The sources and the official link are stored by code, for the report.
    assert stored["1"]["rules"][0]["sources"][0]["link"].startswith("https://")
    assert stored["3"]["official_link"].startswith("https://") and stored["3"]["rules"] == []
    assert "not legal advice" in stored["1"]["disclaimer"]
    assert stored["1"]["profile_basis"]["nationalities"] == ["Nepal"]


def test_eu_citizen():
    tool_context = build_context(
        ["eso-summer-research", "biozentrum-research-summer", "cambridge-amgen-scholars"],
        nationalities=["Germany"], residence_country="Sweden",
    )
    answer = check_eligibility(tool_context)
    records = {record["number"]: record for record in answer["programmes"]}
    assert answer["profile_used"]["is_eu_eea_or_swiss_citizen"] is True
    assert records["1"]["applicant_category"] == "local_student"
    # Switzerland has no national rules in the file, so the EU-wide free movement rule is used.
    assert records["2"]["applicant_category"] == "eu_eea_applicant"
    assert records["2"]["tier"] == "verified" and records["2"]["immigration_verdict"] == "eligible"
    # In the United Kingdom an EU citizen is an applicant from abroad, with no checked rules.
    assert records["3"]["applicant_category"] == "international_applicant_abroad"
    assert records["3"]["immigration_verdict"] == "not_verified"


def test_rules_with_different_outcomes():
    tool_context = build_context(
        ["leaps-leiden-esa-summer"], nationalities=["India"], residence_country="Netherlands",
        permit_type="student_permit", home_university="University of Amsterdam",
    )
    record = check_eligibility(tool_context)["programmes"][0]
    # A paid job needs a work permit, a traineeship within the studies does not.
    assert "immigration_verdict" not in record
    assert [option["option"] for option in record["rule_options"]] == [1, 2]
    assert {option["verdict"] for option in record["rule_options"]} == {"needs_permit", "eligible"}

    # Without a choice nothing is saved.
    answer = save_eligibility([{"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION}], tool_context)
    assert answer["saved"] == [] and "rule_option is needed" in answer["rejected"][0]["reason"]
    answer = save_eligibility([{"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION, "rule_option": 5}], tool_context)
    assert "from 0 to 2" in answer["rejected"][0]["reason"]

    # The lenient option, "no permit needed", is only accepted with a real quote from the record.
    lenient = next(option for option in record["rule_options"] if option["verdict"] == "eligible")
    lenient_choice = {"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION, "rule_option": lenient["option"]}
    answer = save_eligibility([lenient_choice], tool_context)
    assert answer["saved"] == [] and "needs rule_evidence" in answer["rejected"][0]["reason"]
    answer = save_eligibility([{**lenient_choice, "rule_evidence": "The internship is a compulsory part of the curriculum."}], tool_context)
    assert answer["saved"] == [] and "was not found in the record" in answer["rejected"][0]["reason"]
    answer = save_eligibility([{**lenient_choice, "rule_evidence": "too short"}], tool_context)
    assert answer["saved"] == [] and ELIGIBILITY_STATE_KEY in tool_context.state and tool_context.state[ELIGIBILITY_STATE_KEY] == {}
    # A quote that is in the record is accepted, whatever its spacing and capitals.
    answer = save_eligibility([{**lenient_choice, "rule_evidence": "  OPEN to all   nationalities. "}], tool_context)
    assert answer["saved"][0]["label"] == "eligible"
    assert tool_context.state[ELIGIBILITY_STATE_KEY]["1"]["rule_evidence"].strip() == "OPEN to all   nationalities."
    check_eligibility(tool_context, numbers=["1"])

    chosen = next(option for option in record["rule_options"] if option["verdict"] == "needs_permit")
    answer = save_eligibility(
        [{"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION, "rule_option": chosen["option"]}],
        tool_context,
    )
    assert answer["saved"][0]["label"] == "needs_permit"
    stored = tool_context.state[ELIGIBILITY_STATE_KEY]["1"]
    assert len(stored["rules"]) == 1 and stored["rules"][0]["verdict"] == "needs_permit"

    # "Cannot tell" keeps both rules and gives the label unclear.
    check_eligibility(tool_context, numbers=["1"])
    answer = save_eligibility(
        [{"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION, "rule_option": 0}], tool_context
    )
    assert answer["saved"][0]["label"] == "unclear"
    assert len(tool_context.state[ELIGIBILITY_STATE_KEY]["1"]["rules"]) == 2


def test_rejected_assessments():
    tool_context = build_context(["eso-summer-research"], nationalities=["Finland"], residence_country="Finland")
    check_eligibility(tool_context)
    answer = save_eligibility(
        [
            {"number": "9", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION},
            {"number": "1", "programme_limit": "probably", "explanation": GOOD_EXPLANATION},
            {"number": "1", "programme_limit": "allowed", "explanation": "Short."},
            {"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION + " See https://example.org."},
        ],
        tool_context,
    )
    reasons = [item["reason"] for item in answer["rejected"]]
    assert answer["saved"] == [] and len(reasons) == 4
    assert "not handed out" in reasons[0] and "must be one of" in reasons[1]
    assert "too short" in reasons[2] and "contains a link" in reasons[3]
    assert answer["still_waiting"] == ["1"] and tool_context.state[ELIGIBILITY_STATE_KEY] == {}


def test_which_programmes_are_checked():
    tool_context = build_context(["eso-summer-research", "mpia-summer-internship"], nationalities=["Finland"], residence_country="Finland")
    add_programmes(tool_context, ["cern-summer-student"], match_strength="weak")
    answer = check_eligibility(tool_context)
    assert [record["number"] for record in answer["programmes"]] == ["1", "2"], "the weak match must be left out"

    save_eligibility([{"number": "1", "programme_limit": "allowed", "explanation": GOOD_EXPLANATION}], tool_context)
    # A programme with a result is not handed out again.
    assert [record["number"] for record in check_eligibility(tool_context)["programmes"]] == ["2"]
    # A weak match and a researcher number can still be asked for by number.
    answer = check_eligibility(tool_context, numbers=["3", "R1", "44"])
    assert [record["number"] for record in answer["programmes"]] == ["3"]
    assert answer["not_programmes"] == ["R1", "44"]

    # When the profile changes, the old result no longer counts.
    save_student_profile(tool_context, nationalities=["Nepal"], residence_country="Nepal")
    answer = check_eligibility(tool_context)
    assert [record["number"] for record in answer["programmes"]] == ["1", "2"]
    assert answer["programmes"][0]["applicant_category"] == "international_applicant_abroad"

    assert check_eligibility(build_context([], nationalities=["Finland"], residence_country="Finland"))["note"]


if __name__ == "__main__":
    for test_function in [
        test_applicant_categories,
        test_labels,
        test_what_the_model_sees,
        test_incomplete_profile,
        test_non_eu_student_in_finland,
        test_eu_citizen,
        test_rules_with_different_outcomes,
        test_rejected_assessments,
        test_which_programmes_are_checked,
    ]:
        print(test_function.__name__)
        test_function()
    print("All eligibility check tool checks passed.")
