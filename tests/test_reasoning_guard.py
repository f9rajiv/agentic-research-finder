"""Checks for the guard that keeps the model's thinking out of the answers. No model needed.

Run it from the project folder:

    python -m tests.test_reasoning_guard
"""

from google.adk.models.llm_response import LlmResponse
from google.genai import types

from research_discovery.agents.reasoning_guard import (
    clean_model_answer,
    remove_leaked_reasoning,
    repair_tool_call_written_as_text,
    strip_reasoning,
)


def test_strip_reasoning():
    assert strip_reasoning("A plain answer.") == "A plain answer."
    # The form that was seen from the model server: a draft, the marker, then the answer.
    assert strip_reasoning("A first draft.\n</think>\n\nThe real answer.") == "The real answer."
    assert strip_reasoning("<think>Let me see.</think>The real answer.") == "The real answer."
    assert strip_reasoning("one</think>two</think>\nThe real answer.\n") == "The real answer."
    # Nothing after the marker: the text is kept, the markers are removed.
    assert strip_reasoning("<think>Only this.</think>") == "Only this."
    assert strip_reasoning("") == ""


def build_response(parts: list) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=parts))


def test_callback_cleans_text_parts():
    response = build_response([types.Part(text="Draft.\n</think>\n\nAnswer.")])
    cleaned = remove_leaked_reasoning(None, response)
    assert cleaned is response and response.content.parts[0].text == "Answer."


def test_callback_leaves_clean_answers_and_tool_calls_alone():
    assert remove_leaked_reasoning(None, build_response([types.Part(text="Answer.")])) is None
    assert remove_leaked_reasoning(None, LlmResponse(content=None)) is None

    tool_call = types.Part(function_call=types.FunctionCall(name="check_eligibility", args={"numbers": ["2"]}))
    response = build_response([types.Part(text="Thinking.</think>"), tool_call])
    remove_leaked_reasoning(None, response)
    assert response.content.parts[1].function_call.args == {"numbers": ["2"]}
    assert "</think>" not in response.content.parts[0].text


def test_text_next_to_a_tool_call_is_dropped():
    def tool_call_part() -> types.Part:
        return types.Part(function_call=types.FunctionCall(name="save_plans", args={"plans": []}))

    # A sentence written next to a tool call is removed. The call stays as it was.
    response = build_response([types.Part(text="I will now save the plans."), tool_call_part()])
    assert clean_model_answer(None, response) is response
    assert len(response.content.parts) == 1 and response.content.parts[0].function_call.name == "save_plans"

    # An answer that is only a tool call, or only text, is left alone.
    assert clean_model_answer(None, build_response([tool_call_part()])) is None
    assert clean_model_answer(None, build_response([types.Part(text="The final answer.")])) is None
    assert clean_model_answer(None, LlmResponse(content=None)) is None

    # Both guards work in one answer.
    response = build_response([types.Part(text="Draft.</think>The final answer.")])
    assert clean_model_answer(None, response) is response and response.content.parts[0].text == "The final answer."


def test_tool_call_written_as_text_is_repaired():
    tool_names = ["full_search", "explain_result"]

    # The form that was seen from the model: the whole answer is one call.
    response = build_response([types.Part(text='full_search({"request": "Find internships for me."})')])
    assert repair_tool_call_written_as_text(response, tool_names) is True
    call = response.content.parts[0].function_call
    assert call.name == "full_search" and call.args == {"request": "Find internships for me."}

    response = build_response([types.Part(text='  explain_result( {"number": "R2"} )\n')])
    assert repair_tool_call_written_as_text(response, tool_names) and response.content.parts[0].function_call.args == {"number": "R2"}

    # Everything else is left alone: ordinary text, a tool that does not exist, broken arguments, text around the call.
    for text in [
        "Which country do you live in?",
        'delete_everything({"confirm": true})',
        'full_search({"request": })',
        'full_search(["a list"])',
        'I will call full_search({"request": "x"}) now.',
    ]:
        response = build_response([types.Part(text=text)])
        assert repair_tool_call_written_as_text(response, tool_names) is False, text
        assert response.content.parts[0].text == text

    # A real tool call is never touched.
    real_call = build_response([types.Part(function_call=types.FunctionCall(name="full_search", args={"request": "x"}))])
    assert repair_tool_call_written_as_text(real_call, tool_names) is False
    assert repair_tool_call_written_as_text(LlmResponse(content=None), tool_names) is False


if __name__ == "__main__":
    for test_function in [
        test_strip_reasoning,
        test_callback_cleans_text_parts,
        test_callback_leaves_clean_answers_and_tool_calls_alone,
        test_text_next_to_a_tool_call_is_dropped,
        test_tool_call_written_as_text_is_repaired,
    ]:
        print(test_function.__name__)
        test_function()
    print("All reasoning guard checks passed.")
