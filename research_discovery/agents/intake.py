"""The intake agent. It runs first on every message and saves what the student said about themselves.

It has one tool and one job, and it writes no answer. After its tool call the
Supervisor takes over.

Why it is its own agent, and why it runs in a loop. In tests the model extracts
the profile accurately, but in about one message in seven it answers with text
and calls no tool. Forcing the tool call fixes that and ruins the content: the
model then invents skills and guesses permits. So the call stays free, and code
tries again when no call was made: build_intake_step wraps the agent in a
LoopAgent that ends as soon as the tool has been called.
"""

from google.adk.agents import Agent, LoopAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from research_discovery.agents.input_guard import drop_blocked_messages, read_message_text
from research_discovery.agents.reasoning_guard import clean_model_answer
from research_discovery.config import build_chat_model
from research_discovery.tools.profile_tools import save_student_profile

MAX_INTAKE_ATTEMPTS = 3
# A low temperature makes the model's output less random. Reading facts out of a message needs no variety.
INTAKE_TEMPERATURE = 0.0

INTAKE_INSTRUCTION = """
You take in what a student says about themselves, for a system that finds research programmes, internships and researchers.

Call save_student_profile straight away with what the student's latest message says.
- Pass what the message says about the student: field, degree level, interests, skills, projects, nationality, where they live, permit, university, and countries they want to go to.
- The topic of a search request is a research interest. For a message such as "Find me machine learning internships", pass interests "machine learning".
- A word for the kind of position, such as "internships", "a PhD position" or "a summer job", is not a topic. For "Find internships for me", pass no interests.
- Pass only what the student actually said. Never guess a value, and leave out every argument the message says nothing about.
- When the message says nothing about the student and names no topic, call the tool with no arguments. This also holds for a follow-up such as "explain number 5" and for a question about something else entirely, such as a recipe.
- Never answer the student's message yourself. Another agent does that after you.
"""


# A student who names their permit uses one of these words. They are matched as parts of words,
# so "residen" covers "residence card" and "permanent resident".
PERMIT_WORDS = ("permit", "visa", "residen", "blue card")


def drop_permit_the_student_did_not_name(tool: BaseTool, args: dict, tool_context: ToolContext) -> None:
    """Removes the permit from a save when the student's message names no permit.

    ADK calls this before the tool. Changing args here changes what is saved.

    Why: for the follow-up "Read the official rules for Germany." the model
    saved the permit type "other_permit". The student had said nothing about a
    permit. A wrong permit changes the eligibility result, so code checks that
    the student's own message speaks of one.
    """
    if not args.get("permit_type"):
        return None
    message = read_message_text(tool_context.user_content).lower()
    if not any(permit_word in message for permit_word in PERMIT_WORDS):
        del args["permit_type"]
    return None


def end_intake_after_saving(tool: BaseTool, args: dict, tool_context: ToolContext, tool_response: dict) -> None:
    """Ends the intake step right after the tool call.

    ADK calls this after the tool. Skipping the summary means the model is not
    asked for an answer. Escalating ends the loop the intake agent runs in.
    """
    tool_context.actions.skip_summarization = True
    tool_context.actions.escalate = True
    return None


def keep_only_tool_calls(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
    """Drops an answer of the intake agent that calls no tool.

    ADK calls this with every model answer. The intake agent is meant to stay
    silent, so text without a tool call is never shown to the student. The loop
    then runs the agent again.
    """
    cleaned_response = clean_model_answer(callback_context, llm_response)
    parts = llm_response.content.parts if llm_response.content and llm_response.content.parts else []
    if any(part.function_call for part in parts):
        return cleaned_response
    llm_response.content = types.Content(role="model", parts=[])
    return llm_response


def build_intake_agent(settings: dict) -> Agent:
    """Builds the intake agent with its one tool."""
    return Agent(
        name="intake_agent",
        description="Saves what the student says about themselves in the student profile.",
        model=build_chat_model(settings),
        instruction=INTAKE_INSTRUCTION,
        tools=[save_student_profile],
        generate_content_config=types.GenerateContentConfig(temperature=INTAKE_TEMPERATURE),
        # A message the input check stopped earlier is not read again here.
        before_model_callback=drop_blocked_messages,
        # A permit is saved only when the student's own message names one.
        before_tool_callback=drop_permit_the_student_did_not_name,
        after_tool_callback=end_intake_after_saving,
        after_model_callback=keep_only_tool_calls,
    )


def build_intake_step(settings: dict) -> LoopAgent:
    """Builds the intake step: the intake agent, tried again by code until it has called its tool."""
    return LoopAgent(
        name="intake_step",
        description="Runs the intake agent until the student's message has been taken in.",
        sub_agents=[build_intake_agent(settings)],
        max_iterations=MAX_INTAKE_ATTEMPTS,
    )
