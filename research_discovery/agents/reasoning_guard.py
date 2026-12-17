"""Cleans every model answer before it is used. It guards against two things.

1. Leaked thinking. The chat model thinks before it answers. Now and then the
   model server sends that thinking inside the answer text, as a draft followed
   by the marker "</think>" and then the real answer. Without the guard the
   student would see the draft, and it would be saved in session state.
2. Text next to a tool call. Sometimes the model writes a sentence such as
   "I will now save the plans" in the same answer as a tool call. ADK glues that
   sentence onto the agent's final answer when it saves it in session state. So
   such text is dropped. The tool call itself is never touched.

Every agent gets clean_model_answer as its after_model_callback. ADK calls it
with each model answer before the answer is used.

A third guard is used by the Supervisor only, see repair_tool_call_written_as_text.
"""

import json
import re

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.genai import types

THINKING_END_MARKER = "</think>"
THINKING_START_MARKER = "<think>"


def strip_reasoning(text: str) -> str:
    """Returns the text without the model's thinking.

    Everything up to the last "</think>" is thinking, so only what comes after
    it is kept. A text without the marker is returned unchanged.
    """
    if THINKING_END_MARKER not in text:
        return text
    answer = text.rsplit(THINKING_END_MARKER, 1)[1].strip()
    if answer:
        return answer
    # Nothing came after the marker. Keep the text before it rather than an empty answer.
    return text.replace(THINKING_END_MARKER, "").replace(THINKING_START_MARKER, "").strip()


def remove_leaked_reasoning(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
    """Cleans the text parts of one model answer. Tool calls are left untouched.

    Returns None when nothing had to be changed, so ADK uses the answer as it is.
    """
    if llm_response.content is None or not llm_response.content.parts:
        return None
    changed = False
    for part in llm_response.content.parts:
        if part.text and THINKING_END_MARKER in part.text:
            part.text = strip_reasoning(part.text)
            changed = True
    return llm_response if changed else None


def drop_text_next_to_tool_calls(llm_response: LlmResponse) -> bool:
    """Removes the text parts of an answer that also asks for a tool. Returns whether anything was removed."""
    if llm_response.content is None or not llm_response.content.parts:
        return False
    parts = llm_response.content.parts
    if not any(part.function_call for part in parts):
        return False
    kept_parts = [part for part in parts if not part.text or part.function_call]
    if len(kept_parts) == len(parts):
        return False
    llm_response.content.parts = kept_parts
    return True


def clean_model_answer(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse | None:
    """Applies both guards to one model answer.

    Returns None when nothing had to be changed, so ADK uses the answer as it is.
    """
    removed_reasoning = remove_leaked_reasoning(callback_context, llm_response) is not None
    removed_text = drop_text_next_to_tool_calls(llm_response)
    return llm_response if removed_reasoning or removed_text else None


# A whole answer of the form  tool_name({...})  with nothing before or after it.
TOOL_CALL_AS_TEXT = re.compile(r"^\s*([a-z_]+)\s*\(\s*(\{.*\})\s*\)\s*$", re.DOTALL)


def repair_tool_call_written_as_text(llm_response: LlmResponse, tool_names: list) -> bool:
    """Turns an answer that is a tool call written as plain text into the real tool call.

    Now and then the model writes  full_search({"request": "..."})  as its answer
    instead of calling the tool. The student would see that line and nothing
    would run. The repair is made only when the whole answer is one call to a
    known tool with valid arguments. Anything else is left as it is.
    Returns whether the answer was repaired.
    """
    if llm_response.content is None or not llm_response.content.parts:
        return False
    parts = llm_response.content.parts
    if any(part.function_call for part in parts):
        return False
    found = TOOL_CALL_AS_TEXT.match("".join(part.text or "" for part in parts))
    if found is None or found.group(1) not in tool_names:
        return False
    try:
        arguments = json.loads(found.group(2))
    except json.JSONDecodeError:
        return False
    if not isinstance(arguments, dict):
        return False
    llm_response.content.parts = [types.Part(function_call=types.FunctionCall(name=found.group(1), args=arguments))]
    return True
