"""The two tools of the Eligibility & Mobility agent.

check_eligibility works out, for each found programme, which kind of applicant the
student is in that country and which official rules apply. save_eligibility takes
the agent's judgement and sets the final label.

The split of work: code carries the facts (the applicant category, the official
rules with their sources, the label). The model judges what is written as free
text: whether the programme's own limits apply to this student, and which rule
fits when a country has two rules with different outcomes.
"""

import re
from typing import Optional

from google.adk.tools import ToolContext

from research_discovery.tools.analysis_tools import PROGRAMME, check_text, find_result
from research_discovery.tools.eligibility_tools import (
    TIER_LIVE,
    TIER_VERIFIED,
    find_free_movement_countries,
    get_eligibility_rules,
    load_rules_data,
)
from research_discovery.tools.profile_tools import PERMANENT_RESIDENCE, STUDENT_PERMIT, find_missing_for_eligibility, read_profile
from research_discovery.tools.search_tools import NUMBERED_IDS_STATE_KEY
from research_discovery.tools.shortlist import is_on_shortlist

# The saved results, as programme number -> result.
ELIGIBILITY_STATE_KEY = "eligibility_results"
# What check_eligibility worked out and save_eligibility still needs.
ELIGIBILITY_PENDING_STATE_KEY = "eligibility_pending"

MAX_PROGRAMMES_PER_CALL = 10

# The applicant categories of the rules file.
LOCAL_STUDENT = "local_student"
EU_EEA_APPLICANT = "eu_eea_applicant"
INTERNATIONAL_STUDENT_IN_COUNTRY = "international_student_in_country"
INTERNATIONAL_APPLICANT_ABROAD = "international_applicant_abroad"

# The labels a programme can get.
ELIGIBLE = "eligible"
NEEDS_PERMIT = "needs_permit"
NOT_ELIGIBLE = "not_eligible"
NOT_VERIFIED = "not_verified"
UNCLEAR = "unclear"

# What the agent can say about the programme's own limits.
NONE_STATED = "none_stated"
ALLOWED = "allowed"
NOT_ALLOWED = "not_allowed"
PROGRAMME_LIMIT_VALUES = (NONE_STATED, ALLOWED, NOT_ALLOWED, UNCLEAR)

# The least number of characters a quote from the record must have to count as evidence.
MIN_EVIDENCE_CHARACTERS = 15

MIN_EXPLANATION_CHARACTERS = 30
MAX_EXPLANATION_CHARACTERS = 500

# What the agent reads from the programme record to judge its own limits.
PROGRAMME_LIMIT_FIELDS = [
    "nationality_limits", "accepts_international", "visa_support", "degree_level",
    "funding", "duration", "work_mode", "notes",
]


def build_profile_basis(profile: dict) -> dict:
    """The facts of the profile that an eligibility result depends on."""
    return {
        "nationalities": profile["nationalities"],
        "residence_country": profile["residence_country"],
        "residence_assumed_from": profile["residence_assumed_from"],
        "permit_type": profile["permit_type"],
        "home_university": profile["home_university"],
    }


def is_free_movement_citizen(profile: dict) -> bool:
    """Says whether the student is a citizen of an EU or EEA country or of Switzerland."""
    free_movement_countries = find_free_movement_countries()
    return any(nationality in free_movement_countries for nationality in profile["nationalities"])


def find_applicant_category(profile: dict, country: str) -> dict:
    """Works out which kind of applicant the student is for a programme in this country.

    Returns the category and the reason in words. The category is None when the
    rules file has no category for the student's situation.
    """
    if country in profile["nationalities"]:
        return {"category": LOCAL_STUDENT, "reason": f"The student is a citizen of {country}."}

    lives_there = profile["residence_country"] == country
    if lives_there and profile["permit_type"] == PERMANENT_RESIDENCE:
        return {"category": LOCAL_STUDENT, "reason": f"The student is a permanent resident of {country}."}

    if country in find_free_movement_countries() and is_free_movement_citizen(profile):
        return {
            "category": EU_EEA_APPLICANT,
            "reason": "The student is a citizen of an EU or EEA country or of Switzerland, and the programme is in such a country.",
        }

    if lives_there and profile["permit_type"] == STUDENT_PERMIT:
        return {
            "category": INTERNATIONAL_STUDENT_IN_COUNTRY,
            "reason": f"The student lives in {country} on a student residence permit.",
        }
    if lives_there:
        return {
            "category": None,
            "reason": f"The student lives in {country} on another kind of permit. The rules file has no rules for that case.",
        }
    return {
        "category": INTERNATIONAL_APPLICANT_ABROAD,
        "reason": f"The student is not a citizen of {country} and does not live there.",
    }


def describe_rule(rule: dict) -> dict:
    """The part of a rule the agent reads. Sources and links stay in session state."""
    return {
        "situation": rule["situation"],
        "verdict": rule["verdict"],
        "rule": rule["rule"],
        "conditions": rule.get("conditions", []),
    }


def look_up_rules(profile: dict, country: str | None) -> dict:
    """Finds the category, the rules and the verdict for one programme country.

    immigration_verdict is None when the rules give different verdicts for
    different situations. Then the agent has to say which situation fits.
    """
    looked_up = {
        "applicant_category": None,
        "category_reason": "The programme does not state its country.",
        "tier": UNCLEAR,
        "immigration_verdict": UNCLEAR,
        "rules": [],
        "authority": None,
        "official_link": None,
        "disclaimer": load_rules_data()["disclaimer"],
    }
    if country is None:
        return looked_up

    category = find_applicant_category(profile, country)
    looked_up["applicant_category"] = category["category"]
    looked_up["category_reason"] = category["reason"]
    if category["category"] is None:
        return looked_up

    answer = get_eligibility_rules(country, category["category"])
    looked_up.update({
        "tier": answer["tier"],
        "rules": answer["rules"],
        "authority": answer["authority"],
        "official_link": answer["official_link"],
    })
    if answer["tier"] == TIER_VERIFIED:
        verdicts = {rule["verdict"] for rule in answer["rules"]}
        looked_up["immigration_verdict"] = verdicts.pop() if len(verdicts) == 1 else None
    elif answer["tier"] == TIER_LIVE:
        looked_up["immigration_verdict"] = NOT_VERIFIED
    return looked_up


def build_for_agent(number: str, detail: dict, looked_up: dict, profile: dict) -> dict:
    """Builds what the agent reads about one programme."""
    country = detail.get("country")
    record = {
        "number": number,
        "name": detail["name"],
        "country": country,
        "applicant_category": looked_up["applicant_category"],
        "category_reason": looked_up["category_reason"],
        "tier": looked_up["tier"],
        "authority": looked_up["authority"],
        "student_is_citizen_of_this_country": country in profile["nationalities"],
        "student_lives_in_this_country": country is not None and profile["residence_country"] == country,
        "programme_limits": {
            field_name: detail[field_name]
            for field_name in PROGRAMME_LIMIT_FIELDS
            if detail.get(field_name) not in (None, "", [])
        },
    }
    if looked_up["immigration_verdict"] is None:
        record["rule_options"] = [
            {"option": position, **describe_rule(rule)}
            for position, rule in enumerate(looked_up["rules"], start=1)
        ]
    else:
        record["immigration_verdict"] = looked_up["immigration_verdict"]
        record["rules"] = [describe_rule(rule) for rule in looked_up["rules"]]
    return record


def pick_programmes(tool_context: ToolContext, numbers: list | None, profile_basis: dict) -> dict:
    """Picks the programmes to check: the asked ones, or every passed-on programme without a current result."""
    if numbers:
        found = [find_result(tool_context, number) for number in numbers]
        programmes = [result for result in found if result is not None and result["kind"] == PROGRAMME]
        not_programmes = [
            str(number) for number, result in zip(numbers, found)
            if result is None or result["kind"] != PROGRAMME
        ]
        return {"programmes": programmes, "not_programmes": not_programmes}

    saved_results = tool_context.state.get(ELIGIBILITY_STATE_KEY, {})
    programmes = []
    for position in range(1, len(tool_context.state.get(NUMBERED_IDS_STATE_KEY, [])) + 1):
        result = find_result(tool_context, position)
        if not is_on_shortlist(tool_context.state, result["number"], result["record"]["match_strength"]):
            continue
        saved = saved_results.get(result["number"])
        # A result that was made for an older profile is checked again.
        if saved is None or saved["profile_basis"] != profile_basis:
            programmes.append(result)
    return {"programmes": programmes[:MAX_PROGRAMMES_PER_CALL], "not_programmes": []}


def check_eligibility(tool_context: ToolContext, numbers: Optional[list[str]] = None) -> dict:
    """Works out, for the found programmes, which official rules apply to this student.

    Call this first. It reads the student profile and the programmes that were
    found, and looks the rules up in the checked rules file. It runs no search
    and reads no web page.

    Args:
        numbers: Optional. Leave it out to check every strong programme match that
            has no result yet. Pass programme numbers such as ["3"] only when the
            student asked about specific programmes.

    Returns:
        A dict with "status". On success it also holds:
        - profile_used: the student's nationalities, country of residence, permit
          type and home university, and whether they are an EU, EEA or Swiss citizen.
          When residence_assumed_from names a university, the student did not say
          where they live and the country of that university was assumed.
        - programmes: one record per programme, with number, name, country,
          applicant_category with category_reason, tier and programme_limits (the
          programme's own stated limits and related facts).
          A record has either immigration_verdict with rules, or rule_options.
          immigration_verdict is "eligible", "needs_permit", "not_eligible",
          "not_verified" (no checked rules exist for this country) or "unclear".
          rule_options appears when the country has rules with different outcomes
          for different situations. Then you choose the option that fits the programme.
        - not_programmes: asked numbers that are not programmes.
        - note: set when there is nothing to check.
        - disclaimer: the "not legal advice" sentence. Always show it to the student.
        When the profile is incomplete the dict holds "status": "error", an
        "error_message" and "missing". Then ask the student for those items and stop.
    """
    profile = read_profile(tool_context.state)
    missing = find_missing_for_eligibility(profile)
    if missing:
        return {
            "status": "error",
            "error_message": "The student profile is incomplete. Ask the student for: " + ", ".join(missing) + ".",
            "missing": missing,
        }

    profile_basis = build_profile_basis(profile)
    picked = pick_programmes(tool_context, numbers, profile_basis)
    pending = {}
    records = []
    for result in picked["programmes"]:
        detail = result["record"]
        looked_up = look_up_rules(profile, detail.get("country"))
        pending[result["number"]] = {
            **looked_up,
            "name": detail["name"],
            "country": detail.get("country"),
            "programme_link": detail.get("official_link"),
            "profile_basis": profile_basis,
        }
        records.append(build_for_agent(result["number"], detail, looked_up, profile))
    tool_context.state[ELIGIBILITY_PENDING_STATE_KEY] = pending

    note = None
    if not records:
        note = "There is nothing to check. No strong programme match is waiting."
    return {
        "status": "success",
        "profile_used": {**profile_basis, "is_eu_eea_or_swiss_citizen": is_free_movement_citizen(profile)},
        "programmes": records,
        "not_programmes": picked["not_programmes"],
        "note": note,
        "disclaimer": load_rules_data()["disclaimer"],
    }


def normalise_for_comparison(text: str) -> str:
    """Lower case with single spaces, so a quote is found even when its spacing differs."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def build_record_text(detail: dict) -> str:
    """Joins the fields of a programme record in which evidence may be found."""
    return normalise_for_comparison(" ".join(str(detail.get(field_name) or "") for field_name in PROGRAMME_LIMIT_FIELDS))


def check_evidence(evidence, record_text: str) -> str | None:
    """Checks that the evidence is a real quote from the record. Returns what is wrong, or None."""
    if not isinstance(evidence, str) or len(evidence.strip()) < MIN_EVIDENCE_CHARACTERS:
        return (
            "The option you chose says that no permit is needed, while another option says one is needed. "
            "That choice needs rule_evidence: words copied exactly from the record that say the situation of "
            "that option applies. When the record holds no such words, choose the other option, or 0."
        )
    if normalise_for_comparison(evidence) not in record_text:
        return (
            "rule_evidence was not found in the record. Copy the words exactly from the record. "
            "When the record holds no such words, choose the other option, or 0."
        )
    return None


def pick_rule(pending: dict, assessment: dict, record_text: str) -> dict:
    """Settles the immigration verdict, using the agent's choice when the rules differ.

    The lenient option, the one that says no permit is needed while another
    option says one is, is accepted only with a quote from the record as
    evidence. So a missing fact can never make the result more favourable.
    Returns the verdict and the rules it rests on, or a problem text.
    """
    if pending["immigration_verdict"] is not None:
        return {"verdict": pending["immigration_verdict"], "rules": pending["rules"]}

    option_count = len(pending["rules"])
    try:
        option = int(assessment.get("rule_option"))
    except (TypeError, ValueError):
        return {"problem": f"rule_option is needed for this programme: a number from 1 to {option_count}, or 0 when none fits."}
    if not 0 <= option <= option_count:
        return {"problem": f"rule_option must be a number from 0 to {option_count}."}
    if option == 0:
        return {"verdict": UNCLEAR, "rules": pending["rules"]}
    chosen_rule = pending["rules"][option - 1]
    is_lenient_choice = chosen_rule["verdict"] == ELIGIBLE and any(
        rule["verdict"] != ELIGIBLE for rule in pending["rules"]
    )
    if is_lenient_choice:
        problem = check_evidence(assessment.get("rule_evidence"), record_text)
        if problem:
            return {"problem": problem}
    return {"verdict": chosen_rule["verdict"], "rules": [chosen_rule]}


def decide_label(immigration_verdict: str, programme_limit: str) -> str:
    """Sets the final label from the official rules and the programme's own limits."""
    if programme_limit == NOT_ALLOWED or immigration_verdict == NOT_ELIGIBLE:
        return NOT_ELIGIBLE
    if programme_limit == UNCLEAR:
        return UNCLEAR
    return immigration_verdict


def pick_source(checked: dict, rules: list, programme_limit: str) -> dict:
    """Picks the one link the student should open first, and says what it is.

    When the programme's own limit decided the result, that is the programme page.
    Otherwise it is the official source of the rule, or the authority's page when
    no checked rule exists.
    """
    if programme_limit in (NOT_ALLOWED, UNCLEAR) or checked["tier"] == UNCLEAR:
        return {"source_label": "Programme page", "source_link": checked["programme_link"]}
    if checked["tier"] == TIER_VERIFIED and rules and rules[0].get("sources"):
        return {"source_label": "Official source", "source_link": rules[0]["sources"][0]["link"]}
    return {"source_label": "Official page to check", "source_link": checked["official_link"]}


def save_eligibility(assessments: list[dict], tool_context: ToolContext) -> dict:
    """Saves your judgement of the checked programmes. Call it once with all of them.

    Args:
        assessments: One item per programme that check_eligibility returned. Each
            item is an object with:
            - number: the number of the programme, exactly as you received it.
            - programme_limit: your judgement of the programme's own limits on who
              may apply, for this student:
              "none_stated" (the record states no such limit),
              "allowed" (a limit is stated and the student is inside it),
              "not_allowed" (a limit is stated and the student is clearly outside it),
              "unclear" (a limit is stated and you cannot tell from the profile).
            - rule_evidence: only when the rule_option you choose says that no permit
              is needed while another option says one is needed. Words copied exactly
              from the record that say the situation of your option applies, for
              example that the internship is a required part of the study programme.
            - rule_option: only for a programme that came with rule_options. The
              number of the option whose situation fits this programme, or 0 when
              you cannot tell.
            - explanation: one to three plain sentences that tell the student why,
              naming the rule and the programme limit that decided it. Do not write
              links, dates or money amounts.

    Returns:
        A dict with "status": "success" and:
        - saved: the saved programmes, each with number, name, country, its final
          label ("eligible", "needs_permit", "not_eligible", "not_verified" or
          "unclear"), and source_label with source_link, the page the student
          should open. The label is set by the system from the official rules and
          your judgement.
        - rejected: items that were not saved, each with number and reason. Correct
          them and call this tool again with only the corrected items.
        - still_waiting: numbers that were handed to you and have no result yet.
    """
    if not isinstance(assessments, list) or not assessments:
        return {"status": "error", "error_message": "assessments must be a list with at least one item."}

    pending = dict(tool_context.state.get(ELIGIBILITY_PENDING_STATE_KEY, {}))
    saved_results = dict(tool_context.state.get(ELIGIBILITY_STATE_KEY, {}))
    saved = []
    rejected = []
    for assessment in assessments:
        if not isinstance(assessment, dict):
            rejected.append({"number": None, "reason": "Each item must be an object."})
            continue
        number = str(assessment.get("number", "")).strip()
        if number not in pending:
            rejected.append({"number": number, "reason": "This number was not handed out by check_eligibility."})
            continue
        if assessment.get("programme_limit") not in PROGRAMME_LIMIT_VALUES:
            rejected.append({"number": number, "reason": "programme_limit must be one of: " + ", ".join(PROGRAMME_LIMIT_VALUES) + "."})
            continue
        problem = check_text("explanation", assessment.get("explanation"), MIN_EXPLANATION_CHARACTERS, MAX_EXPLANATION_CHARACTERS)
        if problem:
            rejected.append({"number": number, "reason": problem})
            continue
        record_text = build_record_text(find_result(tool_context, number)["record"])
        picked_rule = pick_rule(pending[number], assessment, record_text)
        if "problem" in picked_rule:
            rejected.append({"number": number, "reason": picked_rule["problem"]})
            continue

        checked = pending.pop(number)
        label = decide_label(picked_rule["verdict"], assessment["programme_limit"])
        source = pick_source(checked, picked_rule["rules"], assessment["programme_limit"])
        saved_results[number] = {
            "number": number,
            "name": checked["name"],
            "label": label,
            **source,
            "immigration_verdict": picked_rule["verdict"],
            "programme_limit": assessment["programme_limit"],
            "explanation": assessment["explanation"].strip(),
            "country": checked["country"],
            "applicant_category": checked["applicant_category"],
            "category_reason": checked["category_reason"],
            "tier": checked["tier"],
            "rules": picked_rule["rules"],
            "rule_evidence": assessment.get("rule_evidence") if len(picked_rule["rules"]) == 1 else None,
            "authority": checked["authority"],
            "official_link": checked["official_link"],
            "disclaimer": checked["disclaimer"],
            "profile_basis": checked["profile_basis"],
        }
        saved.append({"number": number, "name": checked["name"], "country": checked["country"], "label": label, **source})

    tool_context.state[ELIGIBILITY_STATE_KEY] = saved_results
    tool_context.state[ELIGIBILITY_PENDING_STATE_KEY] = pending
    return {"status": "success", "saved": saved, "rejected": rejected, "still_waiting": list(pending)}
