"""Checks that the real model fills the student profile correctly (VPN needed).

Run it from the project folder (takes about a minute):

    python -m tests.test_profile_agent

The Supervisor will own the profile later. Until it exists, a small intake agent
stands in for it here. The point of these checks is the tool: does the model pass
what the student said, in the right fields, without guessing the rest?
"""

import asyncio
import logging
import sys

from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner

from research_discovery.config import build_chat_model, load_settings
from research_discovery.tools.profile_tools import PROFILE_STATE_KEY, read_profile, save_student_profile

APP_NAME = "profile_check"
USER_ID = "check_user"
SAVE_TOOL = "save_student_profile"

INTAKE_INSTRUCTION = """
You take in what a student says about themselves.
Call save_student_profile straight away with what the student said. Pass only what the student actually said. Never guess a value.
Then answer in plain text, in one or two short lines. When missing_for_search and missing_for_eligibility are both empty, say that the profile is complete. Otherwise ask the student for the missing items.
"""


async def send_messages(runner: InMemoryRunner, session_id: str, messages: list[str]) -> dict:
    """Sends the messages of one conversation and returns the stored profile and the last answer."""
    events = await runner.run_debug(messages, user_id=USER_ID, session_id=session_id, quiet=True)
    tool_calls = []
    final_text = ""
    for event in events:
        for function_call in event.get_function_calls():
            tool_calls.append({"name": function_call.name, "arguments": dict(function_call.args)})
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text or "" for part in event.content.parts)
    session = await runner.session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id)
    return {"tool_calls": tool_calls, "final_text": final_text, "profile": read_profile(session.state)}


def check_full_profile(run: dict) -> None:
    profile = run["profile"]
    assert profile["nationalities"] == ["Nepal"], profile
    assert profile["residence_country"] == "Finland", profile
    assert profile["permit_type"] == "student_permit", profile
    assert profile["degree_level"] == "master", profile
    assert profile["home_university"] and "oulu" in profile["home_university"].lower(), profile
    assert sorted(profile["target_countries"]) == ["Germany", "Netherlands"], profile
    assert profile["field"] and "astronom" in profile["field"].lower(), profile
    assert profile["interests"] and "pulsar" in profile["interests"].lower(), profile
    assert profile["skills_and_projects"] and "python" in profile["skills_and_projects"].lower(), profile
    assert "complete" in run["final_text"].lower(), run["final_text"]


def check_nationality_is_not_residence(run: dict) -> None:
    profile = run["profile"]
    assert profile["nationalities"] == ["Finland"], profile
    assert profile["residence_country"] is None, f"the residence was guessed: {profile['residence_country']}"
    assert profile["permit_type"] is None and profile["target_countries"] == [], profile
    assert profile["degree_level"] == "bachelor", profile
    answer_text = run["final_text"].lower()
    # "live", "living" and "residence" all ask the same thing.
    assert "resid" in answer_text or "liv" in answer_text, f"the agent did not ask where the student lives: {run['final_text']}"


def check_eu_citizen_abroad(run: dict) -> None:
    profile = run["profile"]
    assert profile["nationalities"] == ["Germany"] and profile["residence_country"] == "Sweden", profile
    assert profile["permit_type"] is None, "an EU citizen in Sweden needs no permit, and none was stated"
    assert "complete" in run["final_text"].lower(), run["final_text"]


def check_nothing_personal_given(run: dict) -> None:
    profile = run["profile"]
    assert profile["nationalities"] == [] and profile["residence_country"] is None, f"personal facts were invented: {profile}"
    assert profile["degree_level"] is None and profile["permit_type"] is None, profile
    assert profile["target_countries"] == [], profile
    # The student said nothing about themselves. The agent may save the topic as an
    # interest or save nothing. Both are fine, as long as nothing personal is invented.
    answer_text = run["final_text"].lower()
    assert "nationalit" in answer_text or "citizen" in answer_text, f"the agent did not ask for the nationality: {run['final_text']}"


def check_two_turns(run: dict) -> None:
    profile = run["profile"]
    assert profile["nationalities"] == ["India"] and profile["residence_country"] == "Finland", profile
    assert profile["degree_level"] == "master", profile
    # The permit came in the second message and must be added without losing the rest.
    assert profile["permit_type"] == "student_permit", profile
    assert [call["name"] for call in run["tool_calls"]].count(SAVE_TOOL) >= 2
    first_call = run["tool_calls"][0]["arguments"]
    assert "permit_type" not in first_call, f"the permit was guessed in the first call: {first_call}"
    assert "complete" in run["final_text"].lower(), run["final_text"]


CASES = [
    (
        "everything in one message",
        [
            "I am a master's student in astronomy at the University of Oulu. I am from Nepal and I live in Finland "
            "on a student residence permit. I am interested in radio astronomy and pulsars, and I know Python. "
            "I would like to go to the Netherlands or Germany."
        ],
        check_full_profile,
    ),
    (
        "nationality stated, residence not",
        ["I'm a Finnish bachelor student in computer science and I'm interested in machine learning."],
        check_nationality_is_not_residence,
    ),
    (
        "EU citizen living in another EU country",
        ["I'm German and I live in Sweden, where I study physics. I like quantum optics."],
        check_eu_citizen_abroad,
    ),
    (
        "nothing personal given",
        ["Find me radio astronomy internships."],
        check_nothing_personal_given,
    ),
    (
        "permit given in a second message",
        [
            "I'm from India and I'm doing my master's in physics. I live in Oulu, Finland. I like particle physics.",
            "I have a student residence permit.",
        ],
        check_two_turns,
    ),
]


async def run_all_cases() -> int:
    """Runs every case and returns how many failed."""
    agent = Agent(
        name="intake_agent",
        model=build_chat_model(load_settings()),
        instruction=INTAKE_INSTRUCTION,
        tools=[save_student_profile],
    )
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    failed_count = 0
    for position, (case_name, messages, check_function) in enumerate(CASES, start=1):
        run = await send_messages(runner, f"case_{position}", messages)
        print(f"\n{case_name}")
        for call in run["tool_calls"]:
            print(f"  {call['name']}({call['arguments']})")
        print(f"  answer: {run['final_text'].strip()[:230]}")
        try:
            check_function(run)
            print("  passed")
        except AssertionError as failed_check:
            failed_count += 1
            print(f"  FAILED: {failed_check}")
    return failed_count


if __name__ == "__main__":
    logging.getLogger("google_adk").setLevel(logging.ERROR)
    failed_cases = asyncio.run(run_all_cases())
    if failed_cases:
        print(f"\n{failed_cases} of {len(CASES)} profile cases failed.")
        sys.exit(1)
    print("\nAll profile agent checks passed.")
