"""Checks for the Discovery agent. They call the real model and OpenAlex, so the VPN must be on.

Run it from the project folder (takes a few minutes):

    python -m tests.test_discovery_agent
    python -m tests.test_discovery_agent --show     # also print every full answer

A model does not answer the same way twice, so these checks test rules that must
always hold (the tools were used, nothing was invented), not exact wording.
"""

import asyncio
import json
import logging
import re
import sys

from google.adk.runners import InMemoryRunner

from research_discovery.agents.discovery import DISCOVERY_STATE_KEY, build_discovery_agent
from research_discovery.config import load_settings
from research_discovery.tools.openalex_tools import (
    NUMBERED_RESEARCHER_IDS_STATE_KEY,
    RESEARCHER_DETAILS_STATE_KEY,
    parse_researcher_number,
)
from research_discovery.tools.search_tools import DETAILS_STATE_KEY, NUMBERED_IDS_STATE_KEY

USER_ID = "check_user"
MAX_SEARCHES = 3
SEARCH_TOOL = "search_opportunities"
RESEARCHER_TOOL = "find_researchers"

# The first line of a programme block: "3. Name of the programme"
NUMBER_LINE = re.compile(r"^\s*(\d+)\.\s+(.+?)\s*$", re.MULTILINE)
DEADLINE_LINE = re.compile(r"^\s*Deadline:\s*(.+?)\s*$", re.MULTILINE)
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
LINK_LINE = re.compile(r"^\s*Link:\s*(\S+)\s*$", re.MULTILINE)
# The first line of a researcher block: "R2. Name of the researcher"
RESEARCHER_LINE = re.compile(r"^\s*(R\d+)\.\s+(.+?)\s*$", re.MULTILINE)
ACTIVE_LINE = re.compile(r"^\s*Active on the topic:\s*(\d+)", re.MULTILINE)
RECENT_WORK_LINE = re.compile(r"^\s*Recent work:\s*(.+?)\s*$", re.MULTILINE)
PROFILE_LINE = re.compile(r"^\s*Profile:\s*(\S+)\s*$", re.MULTILINE)



async def ask_discovery(runner: InMemoryRunner, session_id: str, question: str) -> dict:
    """Sends one question in a fresh session and collects everything the checks need."""
    events = await runner.run_debug(question, user_id=USER_ID, session_id=session_id, quiet=True)

    tool_calls = []
    tool_answers = []
    final_text = ""
    for event in events:
        for function_call in event.get_function_calls():
            tool_calls.append({"name": function_call.name, "arguments": dict(function_call.args)})
        for function_response in event.get_function_responses():
            tool_answers.append({"name": function_response.name, "answer": function_response.response})
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text or "" for part in event.content.parts)

    session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=USER_ID, session_id=session_id
    )
    return {
        "question": question,
        "tool_calls": tool_calls,
        "tool_answers": tool_answers,
        "final_text": final_text,
        "state": dict(session.state),
    }


def calls_of(run: dict, tool_name: str) -> list[dict]:
    """Returns the arguments of every call to one tool, in order."""
    return [call["arguments"] for call in run["tool_calls"] if call["name"] == tool_name]


def answers_of(run: dict, tool_name: str) -> list[dict]:
    """Returns every answer of one tool, in order."""
    return [answer["answer"] for answer in run["tool_answers"] if answer["name"] == tool_name]


def squeeze(text: str) -> str:
    """Makes two texts comparable when they only differ in spaces."""
    return re.sub(r"\s+", " ", text).strip()


def check_programmes_not_invented(run: dict) -> list[str]:
    """Checks every listed programme against what the search tool saved.

    The number must exist, and the name, link and deadline next to it must be the
    ones stored for that number. Returns the ids of the listed programmes.
    """
    stored_details = run["state"].get(DETAILS_STATE_KEY, {})
    numbered_ids = run["state"].get(NUMBERED_IDS_STATE_KEY, [])
    answer_text = run["final_text"]
    number_lines = NUMBER_LINE.findall(answer_text)
    listed_links = LINK_LINE.findall(answer_text)
    listed_deadlines = DEADLINE_LINE.findall(answer_text)
    assert len(number_lines) == len(listed_links) == len(listed_deadlines), "a block lacks its number, link or deadline"

    listed_ids = []
    for (number_text, name), link, deadline in zip(number_lines, listed_links, listed_deadlines):
        number = int(number_text)
        assert 1 <= number <= len(numbered_ids), f"number {number} was not given by the tool"
        detail = stored_details[numbered_ids[number - 1]]
        assert name == detail["name"], f"number {number} shows {name!r}, stored is {detail['name']!r}"
        assert link == detail["official_link"], f"number {number} shows the link {link}"
        written_date = DATE.search(deadline)
        assert (written_date.group(0) if written_date else None) == detail["application_deadline"], (
            f"number {number} shows the deadline {deadline!r}, stored is {detail['application_deadline']!r}"
        )
        listed_ids.append(detail["id"])

    assert len(listed_ids) == len(set(listed_ids)), "a programme is listed twice"
    # A web address can contain the same words as an id, so the links are left out here.
    text_without_links = LINK_LINE.sub("", answer_text)
    shown_ids = [stored_id for stored_id in stored_details if stored_id in text_without_links]
    assert not shown_ids, f"the answer shows internal ids: {shown_ids}"
    return listed_ids


def check_researchers_not_invented(run: dict) -> list[dict]:
    """Checks every listed researcher against what find_researchers saved.

    The number must exist, and the name, profile link, activity count and recent
    work next to it must be the ones stored for that number. Returns the records.
    """
    stored_researchers = run["state"].get(RESEARCHER_DETAILS_STATE_KEY, {})
    numbered_ids = run["state"].get(NUMBERED_RESEARCHER_IDS_STATE_KEY, [])
    answer_text = run["final_text"]
    researcher_lines = RESEARCHER_LINE.findall(answer_text)
    profiles = PROFILE_LINE.findall(answer_text)
    activity_counts = ACTIVE_LINE.findall(answer_text)
    recent_works = RECENT_WORK_LINE.findall(answer_text)
    assert len(researcher_lines) == len(profiles) == len(activity_counts) == len(recent_works), (
        "a researcher block lacks one of its lines"
    )

    listed_researchers = []
    for (number, name), profile, activity_count, recent_work in zip(
        researcher_lines, profiles, activity_counts, recent_works
    ):
        position = parse_researcher_number(number)
        assert 1 <= position <= len(numbered_ids), f"{number} was not given by the tool"
        stored = stored_researchers[numbered_ids[position - 1]]
        assert name == stored["name"], f"{number} shows {name!r}, stored is {stored['name']!r}"
        assert profile == stored["profile_link"], f"{number} shows the profile {profile}"
        assert int(activity_count) == stored["recent_topic_works"], f"{number} shows {activity_count} recent works"
        if stored["recent_works"]:
            first_work = stored["recent_works"][0]
            assert squeeze(first_work["title"]) in squeeze(recent_work), (
                f"{number} shows the work {recent_work!r}, stored is {first_work['title']!r}"
            )
            assert str(first_work["year"]) in recent_work, f"{number} lacks the year of its recent work"
        else:
            assert "none listed" in recent_work.lower(), f"{number} shows a work, but none is stored"
        listed_researchers.append(stored)

    assert len(profiles) == len(set(profiles)), "a researcher is listed twice"
    return listed_researchers


def check_rules_for_every_answer(run: dict) -> dict:
    """The rules that must hold for any question that leads to a search."""
    search_count = len(calls_of(run, SEARCH_TOOL))
    assert 1 <= search_count <= MAX_SEARCHES, f"searched programmes {search_count} times"
    assert "*" not in run["final_text"], "the answer uses Markdown"
    # ADK also saves any text the model wrote before a tool call, so the saved
    # value can be longer than the final answer. It must always end with it.
    assert run["state"].get(DISCOVERY_STATE_KEY, "").endswith(run["final_text"]), "answer not saved in state"

    researcher_calls = [call for call in run["tool_calls"] if call["name"] != SEARCH_TOOL]
    assert researcher_calls, "the researcher route was not searched"
    for call in researcher_calls:
        sent_text = json.dumps(call["arguments"]).lower()
        assert "master" not in sent_text and "bachelor" not in sent_text, f"student data sent to OpenAlex: {sent_text}"

    return {"programme_ids": check_programmes_not_invented(run)}


def check_default_route(run: dict) -> dict:
    """The rules for an answer that lists researchers found with find_researchers."""
    listed = check_rules_for_every_answer(run)
    assert 1 <= len(calls_of(run, RESEARCHER_TOOL)) <= 2, "find_researchers should be called once or twice"
    listed["researchers"] = check_researchers_not_invented(run)
    return listed


def check_radio_astronomy(run: dict) -> None:
    listed = check_default_route(run)
    first_search = calls_of(run, SEARCH_TOOL)[0]
    assert first_search.get("degree_level") == "master", first_search
    assert not first_search.get("countries"), "no country was named, so none should be passed"
    assert "astron-jive-summer-research" in listed["programme_ids"]
    assert answers_of(run, SEARCH_TOOL)[0]["strong_match_count"] > 0

    assert not calls_of(run, RESEARCHER_TOOL)[0].get("countries"), "no country was named, so none should be passed"
    assert len(listed["researchers"]) >= 3
    assert "Radio Astronomy" in run["final_text"], "the OpenAlex topic used must be named"
    assert "at most 15 authors" in run["final_text"], "the answer must say how the researchers are ordered"
    assert "none advertised" in run["final_text"]


def check_country_filter(run: dict) -> None:
    listed = check_default_route(run)
    first_search = calls_of(run, SEARCH_TOOL)[0]
    assert sorted(first_search.get("countries") or []) == ["Germany", "Switzerland"], first_search
    assert first_search.get("degree_level") == "bachelor", first_search
    stored_details = run["state"][DETAILS_STATE_KEY]
    listed_countries = {stored_details[listed_id]["country"] for listed_id in listed["programme_ids"]}
    assert listed_countries <= {"Germany", "Switzerland", None}, listed_countries
    assert listed["programme_ids"], "programmes in Germany and Switzerland exist, so some must be listed"

    researcher_call = calls_of(run, RESEARCHER_TOOL)[0]
    assert sorted(researcher_call.get("countries") or []) == ["Germany", "Switzerland"], researcher_call
    assert listed["researchers"], "researchers in these countries exist, so some must be listed"
    for researcher in listed["researchers"]:
        assert researcher["institutions"][0][-4:] in ("(DE)", "(CH)"), researcher["institutions"]


def check_nothing_relevant(run: dict) -> None:
    check_default_route(run)
    assert "degree_level" not in calls_of(run, SEARCH_TOOL)[0], "no level was stated, so none should be passed"
    assert all(answer["strong_match_count"] == 0 for answer in answers_of(run, SEARCH_TOOL))
    # The opening sentence is the model's own wording, so the check looks at the
    # two things that must hold: no result is called strong, and the fixed heading is there.
    assert "Match: strong" not in run["final_text"], "a result is shown as strong"
    assert "probably not what you are looking for" in run["final_text"].lower(), "the weak results lack their warning"


def check_country_without_data(run: dict) -> None:
    listed = check_default_route(run)
    assert answers_of(run, SEARCH_TOOL)[0]["countries_not_in_collection"] == ["Greece"]
    assert "Greece" in run["final_text"]
    # Our collection has nothing for Greece, but OpenAlex knows researchers there.
    assert calls_of(run, RESEARCHER_TOOL)[0].get("countries") == ["Greece"]
    assert len(listed["researchers"]) >= 3, "researchers in Greece exist, so some must be listed"


def check_no_field_given(run: dict) -> None:
    assert run["tool_calls"] == [], "without a field there is nothing to search for"
    assert LINK_LINE.findall(run["final_text"]) == [], "no programme may be listed without a search"
    assert PROFILE_LINE.findall(run["final_text"]) == [], "no researcher may be listed without a search"
    assert "field" in run["final_text"].lower()


# Each case: name, question and check.
CASES = [
    (
        "radio astronomy, master",
        "I am a master's student in astronomy. I am looking for a summer research internship in radio astronomy.",
        check_radio_astronomy,
    ),
    (
        "country filter",
        "I am a bachelor student in computer science. Find machine learning research internships in Switzerland or Germany.",
        check_country_filter,
    ),
    (
        "nothing relevant",
        "I study culinary arts and want a summer programme about baking sourdough bread.",
        check_nothing_relevant,
    ),
    (
        "country without data",
        "I am a master's student in particle physics. I only want programmes in Greece.",
        check_country_without_data,
    ),
    ("no field given", "Hi, can you find me something for next summer?", check_no_field_given),
]


def print_run(case_name: str, run: dict, show_answer: bool) -> None:
    """Prints what the agent did for one question."""
    print(f"\n{case_name}")
    for call, answer in zip(run["tool_calls"], run["tool_answers"]):
        if call["name"] == SEARCH_TOOL:
            summary = f"{answer['answer'].get('result_count')} results, {answer['answer'].get('strong_match_count')} strong"
        elif call["name"] == RESEARCHER_TOOL:
            summary = f"{len(answer['answer'].get('researchers', []))} researchers, topic {answer['answer'].get('matched_topic')!r}"
        else:
            summary = f"{len(json.dumps(answer['answer']))} characters"
        print(f"  {call['name']}: {json.dumps(call['arguments'])[:230]}  ->  {summary}")
    programme_count = len(LINK_LINE.findall(run["final_text"]))
    researcher_count = len(PROFILE_LINE.findall(run["final_text"]))
    print(f"  answer: {len(run['final_text'])} characters, {programme_count} programmes, {researcher_count} researchers")
    if show_answer:
        print("  " + run["final_text"].replace("\n", "\n  "))


async def run_all_cases(show_answer: bool) -> int:
    """Runs every case and returns how many failed."""
    settings = load_settings()
    runner = InMemoryRunner(agent=build_discovery_agent(settings), app_name="discovery_check")
    failed_count = 0
    try:
        for position, (case_name, question, check_function) in enumerate(CASES, start=1):
            run = await ask_discovery(runner, f"case_{position}", question)
            print_run(case_name, run, show_answer)
            try:
                check_function(run)
                print("  passed")
            except (AssertionError, KeyError, IndexError) as failed_check:
                failed_count += 1
                print(f"  FAILED: {type(failed_check).__name__}: {failed_check}")
    finally:
        await runner.close()
    return failed_count


if __name__ == "__main__":
    logging.getLogger("google_adk").setLevel(logging.ERROR)
    failed_cases = asyncio.run(run_all_cases(show_answer="--show" in sys.argv))
    if failed_cases:
        print(f"\n{failed_cases} of {len(CASES)} Discovery cases failed.")
        sys.exit(1)
    print("\nAll Discovery agent checks passed.")
