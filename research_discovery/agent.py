"""The Supervisor and the pipeline. This is the entry point for `adk run` and `adk web`.

The pattern is Supervisor, with a Sequential pipeline and one Concurrent step:

    every message
      -> intake agent:  saves what the student said about themselves
      -> Supervisor:    decides what to run
           -> full_search:  Discovery -> Analysis -> (Eligibility || Research Fit) -> Application Strategy
           -> single agents, for small requests such as "recheck number 3"
           -> explain_result, for follow-ups that are answered from stored data

The Supervisor is an LLM agent. It decides what to run. Code guarantees the
order inside a full search, tells the Supervisor what the profile holds, and
stops a search that cannot give a useful result yet. The agents share their
results through session state, and each one writes under its own key.
"""


from google.adk.agents import Agent, ParallelAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from research_discovery.agents.analysis import build_analysis_agent
from research_discovery.agents.discovery import build_discovery_agent
from research_discovery.agents.eligibility import build_eligibility_agent
from research_discovery.agents.input_guard import build_input_guard, drop_blocked_messages, read_message_text
from research_discovery.agents.intake import build_intake_step
from research_discovery.agents.output_guard import OUTPUT_CHECK_STATE_KEY, apply_output_rules
from research_discovery.agents.progress import add_progress_lines, note_message_received
from research_discovery.agents.reasoning_guard import clean_model_answer, repair_tool_call_written_as_text
from research_discovery.agents.research_fit import build_research_fit_agent
from research_discovery.agents.strategy import build_strategy_agent, has_tool_call
from research_discovery.config import build_chat_model, load_settings
from research_discovery.tools.followup_tools import READY_ANSWERS_STATE_KEY, add_ready_answer, explain_result
from research_discovery.tools.profile_tools import (
    ASSUMED_FROM_MESSAGE,
    find_missing_for_eligibility,
    find_missing_for_search,
    read_profile,
)
from research_discovery.tools.report_builder import describe_profile

FULL_SEARCH_NAME = "full_search"
SUPERVISOR_TOOL_NAMES = [
    FULL_SEARCH_NAME, "explain_result", "analysis_agent", "eligibility_agent", "research_fit_agent", "strategy_agent",
]
# A low temperature makes the model's output less random. Choosing what to run needs no variety.
SUPERVISOR_TEMPERATURE = 0.0
# The eligibility items the student was already asked for, so they are asked only once.
ASKED_ITEMS_STATE_KEY = "eligibility_items_asked"
PREVIEW_CHARACTERS = 400

FULL_SEARCH_DESCRIPTION = (
    "Runs the whole chain for a new search: finds programmes and researchers, assesses them, "
    "checks the student's eligibility and fit, ranks everything and builds the final report. "
    "Pass the search as 'request': one or two sentences with the topic, the degree level and "
    "the countries, in the student's own words."
)

SUPERVISOR_INSTRUCTION = """
You are the Supervisor of a system that helps students find research programmes, internships and researchers to work with, and tells them whether they can realistically apply.

You decide what to run for the student's latest message. You do not search, assess or judge yourself. Agents and tools do that, and their finished answers are shown to the student word for word.

The student's profile is kept by the intake step, which has already saved what the latest message said. You cannot change the profile. What it holds right now is listed at the end of this text.

Choose the one line that fits the student's latest message, and do what it says. Call the tool straight away. Do not write any text before a tool call.
- The message is about something other than research opportunities and applying to them: say in one sentence that you only help with those. Call no tool.
- The student wants a search, such as "find internships in radio astronomy", or answers a question you asked before a search: call full_search. In request, write the topic, the degree level and the countries the student wants to go to, in the student's own words. Leave out where the student lives, their nationality and their permit. Those are stored and the agents read them from there. Use the topic from earlier in the conversation when the latest message does not repeat it. Always call it, also when the profile is incomplete. The system checks the profile and tells you what to ask.
- "Explain number 5" or "tell me more about R2": call explain_result.
- "Recheck number 3" or "is that deadline still right": call analysis_agent.
- A question about eligibility, about one programme's eligibility, or a request to read the official rules of a country: call eligibility_agent.
- "How well does number 4 fit me": call research_fit_agent.
- "Rank them again" or "what should I do next": call strategy_agent.
- The student corrects a fact about themselves after results were shown: call eligibility_agent and research_fit_agent, and then strategy_agent, so the results match the new profile.
For an agent, pass the student's request as request, in their own words. Keep numbers exactly as written. R2 is a researcher and 2 is a programme.

After a tool
- When the result says that a text is shown to the student in place of your answer, reply with one short sentence. The system replaces it.
- When the result tells you to ask the student for something, ask for exactly that, in one or two sentences, and nothing else. Never ask which countries to search in. Countries are optional.
- Plain text only. No Markdown and no asterisks.

Rules
- Never state a fact about a programme, a researcher, a deadline or a visa rule from your memory. Those come only from the agents and tools.
- Never say that something was saved, searched or checked unless a tool result says so.
"""


EXPLAIN_LINE = '- "Explain number 5" or "tell me more about R2": call explain_result.\n'
# This system has no web search. The line keeps the Supervisor from presenting a stored profile as a
# researcher's own website, and from giving an address out of its memory.
RESEARCHER_PAGE_LINE = (
    '- "Find the official page of R2" or "does R2 have a website": call no tool. Say that this system has no web '
    "search, so it cannot look for a researcher's own page, and that \"tell me more about R2\" shows "
    "the stored profile links. Give no web address yourself.\n"
)


# Country names that are written with "the" in a sentence: "in the Netherlands".
COUNTRIES_WITH_THE = {
    "Netherlands", "United States", "United Kingdom", "United Arab Emirates", "Philippines", "Czech Republic",
    "Dominican Republic", "Central African Republic", "Bahamas", "Maldives", "Gambia", "Comoros", "Seychelles",
    "Marshall Islands", "Solomon Islands",
}


def build_assumed_residence_sentence(profile: dict) -> str:
    """The sentence that tells the student what was assumed about where they live. Code writes it, so it is always the same."""
    country = profile["residence_country"]
    if country in COUNTRIES_WITH_THE:
        country = "the " + country
    if profile["residence_assumed_from"] == ASSUMED_FROM_MESSAGE:
        return f"I assumed from your message that you live in {country}. Tell me if this is wrong."
    return f"I assumed that you live in {country}, because that is where {profile['residence_assumed_from']} is. Tell me if this is wrong."


def build_supervisor_instruction(context: ReadonlyContext) -> str:
    """Builds the Supervisor's instruction for this turn.

    ADK calls this before every model call of the Supervisor. The fixed text is
    followed by what the profile holds right now, read from session state by
    code. So the Supervisor never has to remember or work out the profile.
    """
    profile = read_profile(context.state)
    missing_for_search = find_missing_for_search(profile)
    missing_for_eligibility = find_missing_for_eligibility(profile)
    profile_lines = [
        "The student's profile right now",
        f"- Stored: {describe_profile(profile)}",
        f"- Missing for a search: {', '.join(missing_for_search) or 'nothing'}",
        f"- Missing for an eligibility check: {', '.join(missing_for_eligibility) or 'nothing'}",
    ]
    if profile["residence_assumed_from"]:
        profile_lines.append(
            "- Assumed, not stated by the student: where they live. Whenever you ask the student for a missing "
            f'detail, start your answer with exactly this text: "{build_assumed_residence_sentence(profile)}"'
        )
    instruction = SUPERVISOR_INSTRUCTION.replace(EXPLAIN_LINE, EXPLAIN_LINE + RESEARCHER_PAGE_LINE)
    return instruction + "\n" + "\n".join(profile_lines) + "\n"


def build_pipeline(settings: dict) -> SequentialAgent:
    """Builds the full search: four steps in a fixed order, the third one with two agents in parallel.

    Every agent in it reports its progress, because the student sees nothing else of a search that runs as a tool.
    """
    parallel_checks = ParallelAgent(
        name="eligibility_and_fit",
        description="Checks eligibility and research fit at the same time. Neither needs the other's result.",
        sub_agents=[
            add_progress_lines(build_eligibility_agent(settings, inside_full_search=True)),
            add_progress_lines(build_research_fit_agent(settings)),
        ],
    )
    return SequentialAgent(
        name=FULL_SEARCH_NAME,
        description=FULL_SEARCH_DESCRIPTION,
        sub_agents=[
            add_progress_lines(build_discovery_agent(settings)),
            add_progress_lines(build_analysis_agent(settings)),
            parallel_checks,
            add_progress_lines(build_strategy_agent(settings)),
        ],
    )


def check_profile_before_search(tool: BaseTool, args: dict, tool_context: ToolContext) -> dict | None:
    """Stops a full search that cannot give a useful result yet, and says what to ask the student.

    ADK calls this before every tool of the Supervisor. Returning a dict skips
    the tool and gives the dict to the model as the tool's result.
    - Nothing to search for: the search never runs.
    - Nothing to check eligibility with: the student is asked once. If they go
      on without answering, the search runs and eligibility is "not checked".
    """
    if tool.name != FULL_SEARCH_NAME:
        return None
    profile = read_profile(tool_context.state)
    missing_for_search = find_missing_for_search(profile)
    if missing_for_search:
        return {
            "status": "not_run",
            "ask_the_student_for": missing_for_search,
            "note": "The search was not run, because there is nothing to search for yet. Ask the student for this.",
        }

    missing_for_eligibility = find_missing_for_eligibility(profile)
    if missing_for_eligibility and tool_context.state.get(ASKED_ITEMS_STATE_KEY) != missing_for_eligibility:
        tool_context.state[ASKED_ITEMS_STATE_KEY] = missing_for_eligibility
        return {
            "status": "not_run",
            "ask_the_student_for": missing_for_eligibility,
            "note": "The search was not run yet. Ask the student for exactly these items. Say that eligibility cannot "
            "be checked without them, and that they can also say 'search anyway' to go on without them.",
        }
    return None


def keep_agent_answer_for_student(tool: BaseTool, args: dict, tool_context: ToolContext, tool_response) -> dict | None:
    """Keeps the finished answer of an agent, so it reaches the student word for word.

    ADK calls this after every tool of the Supervisor. For an agent tool, the
    agent's answer is put in the queue for the student, and the Supervisor model
    gets only its beginning. So the model never has to copy a long answer.
    """
    if not isinstance(tool, AgentTool) or not isinstance(tool_response, str) or not tool_response.strip():
        return None
    add_ready_answer(tool_context.state, tool_response.strip())
    return {
        "status": "success",
        "answer_begins_with": tool_response.strip()[:PREVIEW_CHARACTERS],
        "note": "The whole answer of this agent is shown to the student in place of your final answer. Reply with one short line.",
    }


def show_ready_answers(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
    """Puts the finished answers in place of the Supervisor's final answer, and applies the output rules.

    ADK calls this with every model answer of the Supervisor. An answer that
    asks for a tool is passed on. A final answer is replaced when finished
    texts are waiting. Otherwise the Supervisor's own words reach the student,
    for example a question about a missing profile item.

    Every final answer passes here, so this is where the output rules run:
    code checks the links, the date labels and the "not legal advice" note.
    """
    cleaned_response = clean_model_answer(callback_context, llm_response)
    if repair_tool_call_written_as_text(llm_response, SUPERVISOR_TOOL_NAMES):
        return llm_response
    if llm_response.partial or has_tool_call(llm_response):
        return cleaned_response

    ready_answers = callback_context.state.get(READY_ANSWERS_STATE_KEY) or []
    if ready_answers:
        callback_context.state[READY_ANSWERS_STATE_KEY] = []
        final_text = "\n\n".join(ready_answers)
    else:
        final_text = read_message_text(llm_response.content)

    student_message = read_message_text(callback_context.user_content)
    checked = apply_output_rules(final_text, callback_context.state, student_message)
    callback_context.state[OUTPUT_CHECK_STATE_KEY] = checked["changes"]
    if not ready_answers and checked["text"] == final_text:
        return cleaned_response
    llm_response.content = types.Content(role="model", parts=[types.Part(text=checked["text"])])
    return llm_response


def build_supervisor(settings: dict) -> Agent:
    """Builds the Supervisor with the full search, the single agents and the follow-up tool."""
    tools = [
        AgentTool(agent=build_pipeline(settings)),
        explain_result,
        AgentTool(agent=build_analysis_agent(settings)),
        AgentTool(agent=build_eligibility_agent(settings)),
        AgentTool(agent=build_research_fit_agent(settings)),
        AgentTool(agent=build_strategy_agent(settings)),
    ]

    return Agent(
        name="supervisor",
        description="Decides which agent to run for the student's message.",
        model=build_chat_model(settings),
        instruction=build_supervisor_instruction,
        generate_content_config=types.GenerateContentConfig(temperature=SUPERVISOR_TEMPERATURE),
        tools=tools,
        # A message the input check stopped earlier is not read again here.
        before_model_callback=drop_blocked_messages,
        before_tool_callback=check_profile_before_search,
        after_tool_callback=keep_agent_answer_for_student,
        after_model_callback=show_ready_answers,
    )


def build_root_agent(settings: dict) -> SequentialAgent:
    """Builds the whole system: on every message the intake step runs first, then the Supervisor.

    In front of both stands the input check. It is code that ADK calls before
    the first agent, and it ends the turn when a message is not safe. Without a
    guardrail model there is no check and the system runs as before.
    """
    # ADK runs these in order before the first agent. The first prints the "started" line.
    # The input check comes second, and it is left out when no guardrail model is set.
    input_guard = build_input_guard(settings)
    return SequentialAgent(
        name="research_discovery",
        description="Finds research opportunities for a student and explains whether they can apply.",
        sub_agents=[build_intake_step(settings), build_supervisor(settings)],
        before_agent_callback=[note_message_received] + ([input_guard] if input_guard else []),
    )


root_agent = build_root_agent(load_settings())
