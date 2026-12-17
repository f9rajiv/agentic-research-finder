"""Checks for the follow-up tool and for the Supervisor's own code. No internet and no model needed.

Run it from the project folder:

    python -m tests.test_followup_tools
"""

from google.adk.models.llm_response import LlmResponse
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

from research_discovery.agent import (
    RESEARCHER_PAGE_LINE,
    build_root_agent,
    build_supervisor,
    build_supervisor_instruction,
    check_profile_before_search,
    keep_agent_answer_for_student,
    show_ready_answers,
)
from research_discovery.agents.discovery import build_discovery_agent, drop_home_countries_from_search
from research_discovery.agents.eligibility import FULL_SEARCH_PART
from research_discovery.agents.intake import drop_permit_the_student_did_not_name, keep_only_tool_calls
from research_discovery.agents.progress import note_agent_end, note_agent_start
from research_discovery.config import load_settings
from research_discovery.rag.ingestion import load_opportunities
from research_discovery.tools.followup_tools import READY_ANSWERS_STATE_KEY, explain_result
from research_discovery.tools.shortlist import start_search_rounds, update_shortlist
from research_discovery.tools.strategy_tools import get_ranked_results, save_plans
from tests.test_eligibility_check_tools import FakeToolContext, add_programmes
from tests.test_strategy_tools import GOOD_PLAN, build_full_context


def test_explaining_a_programme():
    tool_context = build_full_context()
    get_ranked_results(tool_context)
    save_plans([{"number": "1", **GOOD_PLAN}], tool_context)

    answer = explain_result("1", tool_context)
    assert answer["status"] == "success" and answer["name"] == "ASTRON/JIVE Summer Research Programme"
    text = tool_context.state[READY_ANSWERS_STATE_KEY][-1]
    assert text.startswith("DETAILS FOR NUMBER 1") and "not legal advice" in text
    # The short block, the reasons, the plan and the stored facts the report leaves out.
    for expected in [
        "Eligibility: a permit is needed | Fit: strong | Status: open", "Official source: https://",
        'Matches: "radio astronomy" with "Radio astronomy research"', "Step 1:", "Funding: Stipend of 190 EUR per week",
        "Required skills: Background in astronomy", "Link: https://www.astron.nl/education/summer-research-programme/",
    ]:
        assert expected in text, f"missing in the explanation: {expected}"

    # A programme outside the top 3 has no plan. It still gets its reasons and its next action.
    explain_result(" 5 ", tool_context)
    text = tool_context.state[READY_ANSWERS_STATE_KEY][-1]
    assert text.startswith("DETAILS FOR NUMBER 5") and "Plan: Not open yet." in text and "Fit: weak" in text
    assert len(tool_context.state[READY_ANSWERS_STATE_KEY]) == 2


def test_explaining_a_researcher_and_wrong_numbers():
    tool_context = build_full_context()
    answer = explain_result("r1", tool_context)
    assert answer["status"] == "success" and answer["number"] == "R1"
    text = tool_context.state[READY_ANSWERS_STATE_KEY][-1]
    for expected in [
        "DETAILS FOR R1", "Made-up Researcher One", "Recent work: Timing of millisecond pulsars with LOFAR (2025)",
        "Fit: strong.", "No open position is advertised", "Profile: https://openalex.org/A1000000001",
    ]:
        assert expected in text, f"missing in the explanation: {expected}"

    for wrong_number in ("44", "R9", "abc"):
        answer = explain_result(wrong_number, tool_context)
        assert answer["status"] == "error" and "no result with number" in answer["error_message"]
    assert len(tool_context.state[READY_ANSWERS_STATE_KEY]) == 1

    # Right after a search, before any agent has assessed anything, an explanation still works.
    search_only = FakeToolContext()
    add_programmes(search_only, ["eso-summer-research"])
    assert explain_result("1", search_only)["status"] == "success"
    assert "Eligibility: not checked." in search_only.state[READY_ANSWERS_STATE_KEY][-1]


def test_search_is_stopped_until_the_profile_allows_it():
    supervisor = build_supervisor(load_settings())
    tools_by_name = {tool.name: tool for tool in supervisor.tools if isinstance(tool, AgentTool)}
    full_search = tools_by_name["full_search"]

    # Nothing to search for: the search never runs.
    empty_context = FakeToolContext()
    stopped = check_profile_before_search(full_search, {"request": "internships"}, empty_context)
    assert stopped["status"] == "not_run" and stopped["ask_the_student_for"] == ["field of study or research interests"]
    assert check_profile_before_search(full_search, {"request": "internships"}, empty_context)["status"] == "not_run"

    # A topic, but nothing to check eligibility with: the student is asked once.
    tool_context = FakeToolContext()
    tool_context.state["student_profile"] = {"interests": "radio astronomy"}
    stopped = check_profile_before_search(full_search, {"request": "radio astronomy"}, tool_context)
    assert stopped["ask_the_student_for"] == ["nationality", "country of residence"] and "search anyway" in stopped["note"]
    # The second time the search runs, so a student who does not want to answer is not stuck.
    assert check_profile_before_search(full_search, {"request": "radio astronomy"}, tool_context) is None

    # When the student answers one item and another is still open, they are asked for that one.
    tool_context.state["student_profile"] = {"interests": "radio astronomy", "nationalities": ["Nepal"], "residence_country": "Finland"}
    stopped = check_profile_before_search(full_search, {"request": "radio astronomy"}, tool_context)
    assert stopped["ask_the_student_for"] == ["type of residence permit in the country of residence"]

    # A complete profile, and other tools, are never stopped.
    complete_context = FakeToolContext()
    complete_context.state["student_profile"] = {"interests": "physics", "nationalities": ["Finland"], "residence_country": "Finland"}
    assert check_profile_before_search(full_search, {"request": "physics"}, complete_context) is None
    assert check_profile_before_search(tools_by_name["analysis_agent"], {"request": "recheck 1"}, empty_context) is None


def test_supervisor_is_told_what_the_profile_holds():
    class FakeContext:
        state = {"student_profile": {"interests": "machine learning", "nationalities": ["Germany"]}}

    instruction = build_supervisor_instruction(FakeContext())
    assert "- Stored: nationality: Germany; interests: machine learning" in instruction
    assert "- Missing for a search: nothing" in instruction
    assert "- Missing for an eligibility check: country of residence" in instruction

    class EmptyContext:
        state = {}

    instruction = build_supervisor_instruction(EmptyContext())
    assert "- Stored: nothing was stated" in instruction
    assert "- Missing for a search: field of study or research interests" in instruction


def test_supervisor_has_no_web_search():
    class EmptyContext:
        state = {}

    # Asked for a researcher's own page, the Supervisor is told to say that there is no web search.
    instruction = build_supervisor_instruction(EmptyContext())
    assert RESEARCHER_PAGE_LINE in instruction and "Give no web address yourself." in instruction
    supervisor = build_root_agent(load_settings()).sub_agents[1]
    tool_names = [getattr(tool, "name", getattr(tool, "__name__", "")) for tool in supervisor.tools]
    assert tool_names == ["full_search", "explain_result", "analysis_agent", "eligibility_agent", "research_fit_agent", "strategy_agent"], tool_names
    # The settings hold nothing for a web search.
    assert not {"google_api_key", "web_search_model"} & set(load_settings())


def test_supervisor_is_told_what_was_assumed():
    class AssumedContext:
        state = {"student_profile": {
            "nationalities": ["Nepal"], "home_university": "University of Oulu",
            "residence_country": "Finland", "residence_assumed_from": "University of Oulu",
        }}

    instruction = build_supervisor_instruction(AssumedContext())
    # The profile line marks the country as assumed, and the sentence for the student is written by code.
    assert "lives in: Finland (assumed from your university, tell me if this is wrong)" in instruction
    assert (
        'start your answer with exactly this text: "I assumed that you live in Finland, because that is where '
        'University of Oulu is. Tell me if this is wrong."'
    ) in instruction

    class StatedContext:
        state = {"student_profile": {"nationalities": ["Nepal"], "home_university": "University of Oulu", "residence_country": "Finland"}}

    assert "ssumed" not in build_supervisor_instruction(StatedContext()).split("The student's profile right now")[1]


def test_agent_answers_reach_the_student_unchanged():
    supervisor = build_supervisor(load_settings())
    eligibility_tool = next(tool for tool in supervisor.tools if getattr(tool, "name", "") == "eligibility_agent")
    tool_context = FakeToolContext()
    # The link is a stored official link, so the output rules have nothing to repair.
    stored_link = load_opportunities()[0]["official_link"]
    long_answer = "Eligibility checked for: Nepal\n" + f"A line with a link {stored_link}\n" * 40

    # The agent's whole answer is queued for the student. The model gets only its beginning.
    for_model = keep_agent_answer_for_student(eligibility_tool, {}, tool_context, long_answer)
    assert tool_context.state[READY_ANSWERS_STATE_KEY] == [long_answer.strip()]
    assert len(for_model["answer_begins_with"]) == 400 and "in place of your final answer" in for_model["note"]
    # The result of an ordinary tool is left alone.
    assert keep_agent_answer_for_student(explain_result, {}, tool_context, {"status": "success"}) is None

    class FakeCallbackContext:
        state = tool_context.state
        user_content = None

    def text_response(text: str) -> LlmResponse:
        return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))

    replaced = show_ready_answers(FakeCallbackContext(), text_response("Here are your results."))
    assert replaced.content.parts[0].text == long_answer.strip()
    assert tool_context.state[READY_ANSWERS_STATE_KEY] == []
    # With nothing waiting, the Supervisor's own words reach the student.
    assert show_ready_answers(FakeCallbackContext(), text_response("Which country do you live in?")) is None


def test_intake_agent_stays_silent():
    # Text without a tool call is dropped, so the student never sees it and the loop tries again.
    chatty = LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Got it!")]))
    assert keep_only_tool_calls(None, chatty).content.parts == []
    # A tool call is passed on untouched.
    call = LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name="save_student_profile", args={"interests": "physics"})),
    ]))
    assert keep_only_tool_calls(None, call) is None and call.content.parts[0].function_call.args == {"interests": "physics"}


def test_home_countries_are_no_search_filter():
    discovery = build_discovery_agent(load_settings())
    search_tool = next(tool for tool in discovery.tools if getattr(tool, "__name__", "") == "search_opportunities")

    class FakeTool:
        def __init__(self, name: str):
            self.name = name

    def filter_countries(profile: dict, countries: list, tool_name: str = "search_opportunities"):
        tool_context = FakeToolContext()
        tool_context.state["student_profile"] = profile
        args = {"query": "radio astronomy", "countries": list(countries)}
        assert drop_home_countries_from_search(FakeTool(tool_name), args, tool_context) is None
        return args.get("countries")

    lives_in_finland = {"nationalities": ["Nepal"], "residence_country": "Finland"}
    # Where the student lives or comes from is not where they want to go.
    assert filter_countries(lives_in_finland, ["Finland"]) is None
    assert filter_countries(lives_in_finland, ["finland", "Germany", "Nepal"]) == ["Germany"]
    assert filter_countries(lives_in_finland, ["Finland"], "find_researchers") is None
    # Unless the student named that country as a target.
    wants_finland = dict(lives_in_finland, target_countries=["Finland"])
    assert filter_countries(wants_finland, ["Finland", "Germany"]) == ["Finland", "Germany"]
    # Without a profile nothing is changed, and other tools are never touched.
    assert filter_countries({}, ["Finland"]) == ["Finland"]
    assert filter_countries(lives_in_finland, ["Finland"], "some_other_tool") == ["Finland"]
    assert search_tool is not None and discovery.before_tool_callback is drop_home_countries_from_search


def test_a_permit_is_saved_only_when_the_student_names_one():
    class FakeTool:
        name = "save_student_profile"

    def saved_arguments(message: str, arguments: dict) -> dict:
        tool_context = FakeToolContext()
        tool_context.user_content = types.Content(role="user", parts=[types.Part(text=message)])
        assert drop_permit_the_student_did_not_name(FakeTool(), arguments, tool_context) is None
        return arguments

    # The follow-up that went wrong: the message names no permit, so the permit is not saved.
    assert saved_arguments("Read the official rules for Germany.", {"permit_type": "other_permit"}) == {}
    assert saved_arguments("What should I do next?", {"permit_type": "student_permit", "field": "physics"}) == {"field": "physics"}
    # The student names their permit, visa or residence status: it is passed on to the tool.
    for message in [
        "I live in Finland on a student residence permit.",
        "I have a student visa.",
        "I am a permanent resident of Sweden.",
        "I hold an EU Blue Card.",
    ]:
        assert saved_arguments(message, {"permit_type": "student_permit"}) == {"permit_type": "student_permit"}, message
    # A save without a permit is left as it is.
    assert saved_arguments("I am from Nepal.", {"nationalities": ["Nepal"]}) == {"nationalities": ["Nepal"]}
    intake_agent = build_root_agent(load_settings()).sub_agents[0].sub_agents[0]
    assert intake_agent.before_tool_callback is drop_permit_the_student_did_not_name


def test_the_system_has_the_planned_shape():
    root_agent = build_root_agent(load_settings())
    assert [agent.name for agent in root_agent.sub_agents] == ["intake_step", "supervisor"]
    assert [agent.name for agent in root_agent.sub_agents[0].sub_agents] == ["intake_agent"]
    supervisor = root_agent.sub_agents[1]
    pipeline = next(tool.agent for tool in supervisor.tools if getattr(tool, "name", "") == "full_search")
    # A fixed order, with eligibility and fit side by side in the third step.
    assert [agent.name for agent in pipeline.sub_agents] == ["discovery_agent", "analysis_agent", "eligibility_and_fit", "strategy_agent"]
    assert sorted(agent.name for agent in pipeline.sub_agents[2].sub_agents) == ["eligibility_agent", "research_fit_agent"]
    # Only the eligibility agent inside the search is told that it is a step of the search.
    eligibility_in_search = next(agent for agent in pipeline.sub_agents[2].sub_agents if agent.name == "eligibility_agent")
    eligibility_alone = next(tool.agent for tool in supervisor.tools if getattr(tool, "name", "") == "eligibility_agent")
    assert FULL_SEARCH_PART in eligibility_in_search.instruction and FULL_SEARCH_PART not in eligibility_alone.instruction
    # All five agents of the search report their progress. The single agents next to it do not.
    reporting = [agent for agent in pipeline.sub_agents if agent.name != "eligibility_and_fit"] + pipeline.sub_agents[2].sub_agents
    assert len(reporting) == 5 and all(agent.after_agent_callback[-1] is note_agent_end for agent in reporting)
    # Discovery builds the shortlist first, so its progress line can count what was passed on.
    discovery = pipeline.sub_agents[0]
    assert discovery.before_agent_callback == [start_search_rounds, note_agent_start]
    assert discovery.after_agent_callback == [update_shortlist, note_agent_end]
    single_agents = [tool.agent for tool in supervisor.tools if isinstance(tool, AgentTool) and tool.name != "full_search"]
    assert all(agent.after_agent_callback is None for agent in single_agents)


if __name__ == "__main__":
    for test_function in [
        test_explaining_a_programme,
        test_explaining_a_researcher_and_wrong_numbers,
        test_search_is_stopped_until_the_profile_allows_it,
        test_supervisor_is_told_what_the_profile_holds,
        test_supervisor_has_no_web_search,
        test_supervisor_is_told_what_was_assumed,
        test_agent_answers_reach_the_student_unchanged,
        test_intake_agent_stays_silent,
        test_home_countries_are_no_search_filter,
        test_a_permit_is_saved_only_when_the_student_names_one,
        test_the_system_has_the_planned_shape,
    ]:
        print(test_function.__name__)
        test_function()
    print("All follow-up and Supervisor code checks passed.")
