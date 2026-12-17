"""Checks the output rules, without any model. Run with: python -m tests.test_output_guard"""

from google.adk.models.llm_response import LlmResponse
from google.genai import types

from research_discovery.agent import show_ready_answers
from research_discovery.agents.output_guard import (
    OUTPUT_CHECK_STATE_KEY,
    REMOVED_LINK_TEXT,
    apply_output_rules,
    build_date_note,
    collect_known_links,
    find_unlabelled_deadlines,
    needs_legal_note,
    remove_unknown_links,
)
from research_discovery.tools.eligibility_tools import load_rules_data
from research_discovery.tools.followup_tools import READY_ANSWERS_STATE_KEY
from research_discovery.tools.strategy_tools import REPORT_STATE_KEY, get_ranked_results
from tests.test_strategy_tools import build_full_context

DISCLAIMER = load_rules_data()["disclaimer"]
NO_CHANGES = {"removed_links": [], "date_labels_added": [], "legal_note_added": False}


def build_state() -> dict:
    """A session after a full search, with the finished report stored."""
    tool_context = build_full_context()
    get_ranked_results(tool_context)
    return tool_context.state


def find_programme(state: dict, deadline_status: str) -> dict:
    """Returns a found programme that has a deadline with this label."""
    return next(
        detail for detail in state["opportunity_details"].values()
        if detail["application_deadline"] and detail["deadline_status"] == deadline_status
    )


def test_the_report_built_by_code_passes_unchanged():
    state = build_state()
    report = state[REPORT_STATE_KEY]
    checked = apply_output_rules(report, state)
    assert checked == {"text": report, "changes": NO_CHANGES}


def test_known_links():
    state = build_state()
    programme = find_programme(state, "confirmed")
    known_links = collect_known_links(state, "My page is https://example.org/me.")
    # Stored in session state, stored in the rules file, and written by the student.
    assert programme["official_link"].rstrip("/") in known_links
    assert "https://example.org/me" in known_links
    rules_links = collect_known_links({}, "")
    assert any("migri.fi" in link for link in rules_links), "the links of the rules file are missing"
    assert "https://example.org/me" not in rules_links


def test_a_link_that_is_not_stored_is_taken_out():
    state = build_state()
    stored_link = find_programme(state, "confirmed")["official_link"]
    answer = f"Apply here: {stored_link}. More at https://made-up-university.example/apply, and (https://also-made-up.example)."
    checked = remove_unknown_links(answer, collect_known_links(state, ""))
    assert checked["removed_links"] == ["https://made-up-university.example/apply", "https://also-made-up.example"]
    # The stored link stays as it was written, and the sentence keeps its punctuation.
    assert checked["text"] == f"Apply here: {stored_link}. More at {REMOVED_LINK_TEXT}, and ({REMOVED_LINK_TEXT})."
    # A stored link is also known with or without its closing slash.
    other_spelling = stored_link.rstrip("/") if stored_link.endswith("/") else stored_link + "/"
    assert remove_unknown_links(other_spelling, collect_known_links(state, ""))["removed_links"] == []


def test_a_stored_deadline_needs_its_label():
    state = build_state()
    confirmed = find_programme(state, "confirmed")["application_deadline"]
    estimated = find_programme(state, "estimated")["application_deadline"]

    # Shown with the label once: fine, also when the date appears a second time without it.
    labelled = f"Deadline: {confirmed} (confirmed, 2027 round).\nPlan: Apply by {confirmed}."
    assert find_unlabelled_deadlines(labelled, state) == {}
    # Shown without the label: found, with the label that is stored for it.
    assert find_unlabelled_deadlines(f"Apply by {confirmed}. The last round closed on {estimated}.", state) == {
        confirmed: {"confirmed"}, estimated: {"estimated"},
    }
    # A date that is no stored deadline is none of this rule's business.
    assert find_unlabelled_deadlines("The page was read on 2026-12-17.", state) == {}
    note = build_date_note({confirmed: {"confirmed"}, estimated: {"estimated"}})
    assert f"{confirmed} is confirmed" in note and f"{estimated} is estimated" in note


def test_an_answer_about_eligibility_needs_the_legal_note():
    assert needs_legal_note("3. A programme\nEligibility: a permit is needed\nWhy: the rule says so.")
    assert needs_legal_note("You are eligible for number 2.")
    assert needs_legal_note("Official rules for Switzerland, read on 2026-12-17")
    assert not needs_legal_note("Eligibility: eligible\n" + DISCLAIMER)
    # A question to the student, or an answer about something else, needs no note.
    assert not needs_legal_note("Eligibility cannot be checked without your nationality. What is it?")
    assert not needs_legal_note("What is your field of study or research interests?")


def test_all_three_rules_on_one_answer():
    state = build_state()
    confirmed = find_programme(state, "confirmed")["application_deadline"]
    answer = f"1. A programme\nEligibility: eligible\nApply by {confirmed} at https://made-up.example/apply"
    checked = apply_output_rules(answer, state)
    assert checked["changes"] == {
        "removed_links": ["https://made-up.example/apply"],
        "date_labels_added": [confirmed],
        "legal_note_added": True,
    }
    assert "made-up.example" not in checked["text"] and REMOVED_LINK_TEXT in checked["text"]
    assert f"{confirmed} is confirmed" in checked["text"]
    assert checked["text"].endswith(DISCLAIMER)
    # The answer itself is kept. The notes are added below it.
    assert checked["text"].startswith("1. A programme\nEligibility: eligible\nApply by " + confirmed)


class FakeCallbackContext:
    """Stands in for the context ADK gives to the Supervisor's answer callback."""

    def __init__(self, state: dict, message: str = ""):
        self.state = state
        self.user_content = types.Content(role="user", parts=[types.Part(text=message)]) if message else None


def text_response(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def test_every_final_answer_passes_the_rules():
    state = build_state()

    # The Supervisor's own words with a made-up link: the link is taken out.
    context = FakeCallbackContext(state)
    repaired = show_ready_answers(context, text_response("See https://made-up.example/list for more programmes."))
    assert repaired.content.parts[0].text == f"See {REMOVED_LINK_TEXT} for more programmes."
    assert state[OUTPUT_CHECK_STATE_KEY]["removed_links"] == ["https://made-up.example/list"]

    # A link the student wrote may be repeated to them.
    context = FakeCallbackContext(state, "Is https://my-university.example/exchange an official page?")
    assert show_ready_answers(context, text_response("I cannot check https://my-university.example/exchange.")) is None
    assert state[OUTPUT_CHECK_STATE_KEY] == NO_CHANGES

    # A queued agent answer about eligibility that lost its last line gets the legal note back.
    state[READY_ANSWERS_STATE_KEY] = ["1. A programme\nEligibility: not eligible\nWhy: the call is for EU citizens."]
    shown = show_ready_answers(FakeCallbackContext(state), text_response("Done.")).content.parts[0].text
    assert shown.endswith(DISCLAIMER) and state[OUTPUT_CHECK_STATE_KEY]["legal_note_added"] is True
    assert state[READY_ANSWERS_STATE_KEY] == []

    # The report built by code is shown exactly as it is.
    state[READY_ANSWERS_STATE_KEY] = [state[REPORT_STATE_KEY]]
    shown = show_ready_answers(FakeCallbackContext(state), text_response("Done.")).content.parts[0].text
    assert shown == state[REPORT_STATE_KEY] and state[OUTPUT_CHECK_STATE_KEY] == NO_CHANGES


if __name__ == "__main__":
    for test_function in [
        test_the_report_built_by_code_passes_unchanged,
        test_known_links,
        test_a_link_that_is_not_stored_is_taken_out,
        test_a_stored_deadline_needs_its_label,
        test_an_answer_about_eligibility_needs_the_legal_note,
        test_all_three_rules_on_one_answer,
        test_every_final_answer_passes_the_rules,
    ]:
        print(test_function.__name__)
        test_function()
    print("All output rule checks passed.")
