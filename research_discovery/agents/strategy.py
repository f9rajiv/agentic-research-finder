"""The Application Strategy agent.

It is the last specialist. It ranks everything that was found and tells the
student what to do next.

The split of work: code ranks, picks the next action and builds the report from
stored data, so every label, date and link is exact. The agent writes the plan
for the top programmes, because that needs judgement.

The finished report is put in place of the agent's last message by code. A model
that copies sixty lines can drop or change one. This way it cannot.
"""

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from research_discovery.agents.reasoning_guard import clean_model_answer
from research_discovery.config import build_chat_model
from research_discovery.tools.strategy_tools import (
    REPORT_READY_STATE_KEY,
    REPORT_STATE_KEY,
    get_ranked_results,
    save_plans,
)

# The report the student saw is saved in session state under this key.
STRATEGY_TEXT_STATE_KEY = "strategy_text"

STRATEGY_DESCRIPTION = (
    "Ranks the programmes and researchers that were found, using the eligibility and fit "
    "results and the dates, and writes the final report with a plan for the top programmes."
)

STRATEGY_INSTRUCTION = """
You are the Application Strategy agent in a system that helps students find research programmes, internships and researchers to work with.

Other agents have already found the programmes, assessed them, checked the student's eligibility and compared them with the student's profile. You never search. The system ranks the results and builds the report. Your job is the plan for the top programmes: what the student should do, in which order.

Call get_ranked_results straight away. Do not write any text before a tool call.
Plain text only. No Markdown and no asterisks.

Steps
1. Call get_ranked_results.
2. If it returns status error, tell the student in one line what it says, and stop.
3. Write a plan for every programme in top_programmes, as described below.
4. Call save_plans once, with all plans in one list.
5. If save_plans returns rejected items, correct those and call it again with only the corrected ones. Do this at most twice.
6. Your final answer is one short line, such as "The report is ready." The system shows the finished report to the student in its place.

What a plan holds
- number: the number of the programme, exactly as the tool gave it.
- steps: 2 to 5 short steps, in the order the student should do them. Each step is one plain sentence that starts with a verb.
- watch_out: at most 2 short texts. Each is one thing that could make this application fail. Use an empty list when there is nothing.

How to write good steps
- Start from next_action. The first step is the thing that cannot wait, for example a permit question, an unclear eligibility point, or a close deadline.
- Name what to prepare when the record says it, for example a document or a referee mentioned in notes, or a skill in required_skills.
- Use the fit. Tell the student which of their stated interests or skills to point to in the application.
- Use fit_missing honestly. When the record asks for something the profile does not show, tell the student to check whether they have it, or to say openly that they are new to it. Never tell them to claim it.
- When the call is not open yet, the steps are about preparing and about watching the official page.
- When eligibility is not_eligible, say plainly in the steps that applying here is not worth the time, and what to do instead with the other results.

Rules
- Use only what the tool returned. Never use knowledge from your memory about a programme, an institute or a country's rules.
- The student has only what the student field says. Never write that the student has a skill, a course, a project, a background or an experience that is not stated there. Words such as "your programming skills" or "your physics background" are only allowed when student states them. For anything the record asks for and student does not state, write "check whether you have" or "if you have".
- Never write links, dates or money amounts. Say "the deadline shown in the report" or "the official page". The report shows the exact values.
- Do not repeat in watch_out what caveats already says. The report shows the caveats itself.
"""


def has_tool_call(llm_response: LlmResponse) -> bool:
    """Says whether the model asked for a tool in this answer."""
    if llm_response.content is None or not llm_response.content.parts:
        return False
    return any(part.function_call for part in llm_response.content.parts)


def show_finished_report(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
    """Puts the report that code built in place of the model's final answer.

    ADK calls this with every model answer. An answer that asks for a tool is
    passed on unchanged. The final answer is replaced by the stored report, but
    only when a report is waiting to be shown. So an error message from the
    model, written when nothing could be ranked, still reaches the student.
    """
    cleaned_response = clean_model_answer(callback_context, llm_response)
    if llm_response.partial or has_tool_call(llm_response):
        return cleaned_response
    if not callback_context.state.get(REPORT_READY_STATE_KEY):
        return cleaned_response

    callback_context.state[REPORT_READY_STATE_KEY] = False
    report = callback_context.state[REPORT_STATE_KEY]
    llm_response.content = types.Content(role="model", parts=[types.Part(text=report)])
    return llm_response


def build_strategy_agent(settings: dict) -> Agent:
    """Builds the Application Strategy agent with its two tools."""
    return Agent(
        name="strategy_agent",
        description=STRATEGY_DESCRIPTION,
        model=build_chat_model(settings),
        instruction=STRATEGY_INSTRUCTION,
        tools=[get_ranked_results, save_plans],
        output_key=STRATEGY_TEXT_STATE_KEY,
        after_model_callback=show_finished_report,
    )
