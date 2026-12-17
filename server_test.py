"""Checks that the model server answers with our key and our models.

Run it from the project folder:

    python server_test.py

It sends one small request to the chat model, the embedding model and the reranker.
Then it runs a tiny ADK agent with one tool, to prove that the chat model can call
a tool through ADK. The key is never printed.
"""

import asyncio
import logging
import sys

import litellm
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner

from research_discovery.config import (
    CHAT_COMPLETIONS_ENDPOINT,
    RESPONSES_ENDPOINT,
    build_chat_model,
    load_settings,
)
from research_discovery.model_client import post_json

# The model cannot know this word. It can only repeat it after calling the tool.
CODE_WORD = "LUMIKKO-7341"
TEST_STUDENT_NAME = "Aino"


def check_chat_model(settings: dict) -> dict:
    """Asks the chat model for a one-word answer."""
    payload = {
        "model": settings["chat_model"],
        "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
        "max_tokens": 200,
    }
    result = post_json(settings, "/chat/completions", payload)
    if result["status"] != "success":
        return result

    answer_text = result["data"]["choices"][0]["message"].get("content") or ""
    return {"status": "success", "detail": f"answered: {answer_text.strip()[:60]!r}"}


def check_embedding_model(settings: dict) -> dict:
    """Turns one sentence into a vector and reports the vector size."""
    if settings["embedding_model"] is None:
        return {"status": "skipped", "detail": "EMBEDDING_MODEL is not set"}

    payload = {
        "model": settings["embedding_model"],
        "input": ["summer internship in radio astronomy"],
    }
    result = post_json(settings, "/embeddings", payload)
    if result["status"] != "success":
        return result

    vector = result["data"]["data"][0]["embedding"]
    return {"status": "success", "detail": f"vector with {len(vector)} numbers"}


def check_reranker_model(settings: dict) -> dict:
    """Asks the reranker to order two short texts for one question."""
    if settings["reranker_model"] is None:
        return {"status": "skipped", "detail": "RERANKER_MODEL is not set"}

    documents = [
        "A bakery course about sourdough bread.",
        "A summer research programme at a radio telescope institute.",
    ]
    payload = {
        "model": settings["reranker_model"],
        "query": "radio astronomy internship",
        "documents": documents,
    }
    result = post_json(settings, "/rerank", payload)
    if result["status"] != "success":
        return result

    ranked_results = result["data"]["results"]
    best_result = max(ranked_results, key=lambda item: item["relevance_score"])
    best_document = documents[best_result["index"]]
    return {"status": "success", "detail": f"best match: {best_document!r}"}


def build_code_word_tool(recorded_calls: list):
    """Builds the test tool. Every call is written into recorded_calls."""

    def get_code_word(student_name: str) -> dict:
        """Returns the secret code word that belongs to one student.

        Args:
            student_name: The first name of the student.

        Returns:
            dict: {"status": "success", "code_word": ...}
        """
        recorded_calls.append(student_name)
        return {"status": "success", "code_word": CODE_WORD}

    return get_code_word


def find_final_text(events: list) -> str:
    """Returns the text of the agent's final answer."""
    for event in reversed(events):
        if event.is_final_response() and event.content and event.content.parts:
            return "".join(part.text or "" for part in event.content.parts)
    return ""


def describe_failure(error: Exception, settings: dict) -> str:
    """Returns a short error text that can never contain the key."""
    message = str(error).replace(settings["api_key"], "***")
    return f"{type(error).__name__}: {message[:200]}"


async def run_agent_with_tool(settings: dict, endpoint: str) -> dict:
    """Runs one question through a one-tool agent and checks that the tool was used."""
    recorded_calls = []
    agent = Agent(
        name="server_test_agent",
        model=build_chat_model(settings, endpoint),
        instruction="You answer questions about code words. Use the tool to look them up.",
        tools=[build_code_word_tool(recorded_calls)],
    )
    runner = InMemoryRunner(agent=agent, app_name="server_test")
    question = f"What is the code word for the student {TEST_STUDENT_NAME}?"
    events = await runner.run_debug(question, quiet=True)

    final_text = find_final_text(events)
    if not recorded_calls:
        return {"status": "error", "error_message": f"the model did not call the tool, it said: {final_text[:80]!r}"}
    if CODE_WORD not in final_text:
        return {"status": "error", "error_message": f"tool called, but the answer lacks the code word: {final_text[:80]!r}"}
    return {
        "status": "success",
        "detail": f"tool called with {recorded_calls[0]!r}, answered: {final_text.strip()[:60]!r}",
    }


def check_adk_tool_call(settings: dict, endpoint: str) -> dict:
    """Runs the agent check on one endpoint. A crash becomes an error result."""
    try:
        return asyncio.run(run_agent_with_tool(settings, endpoint))
    except Exception as error:  # Any failure here means this endpoint does not work for us.
        return {"status": "error", "error_message": describe_failure(error, settings)}


def silence_library_messages() -> None:
    """Stops ADK and LiteLLM from printing their own long error text.

    An endpoint that does not work is an expected result here, and the check
    already prints one short line for it.
    """
    litellm.suppress_debug_info = True
    for logger_name in ("google_adk", "LiteLLM"):
        logging.getLogger(logger_name).setLevel(logging.CRITICAL)


def run_adk_checks(settings: dict) -> bool:
    """Tries the agent check on both endpoints. One working endpoint is enough."""
    silence_library_messages()
    working_endpoints = []
    for endpoint in (CHAT_COMPLETIONS_ENDPOINT, RESPONSES_ENDPOINT):
        result = check_adk_tool_call(settings, endpoint)
        if result["status"] == "success":
            working_endpoints.append(endpoint)
        else:
            # Only one endpoint has to work, so a failure here is a note and not a failed run.
            result = {"status": "no", "detail": result["error_message"]}
        print_result(f"ADK tool call via {endpoint}", result)
    return bool(working_endpoints)


def print_result(check_name: str, result: dict) -> None:
    """Prints one line for one check."""
    detail = result.get("detail") or result.get("error_message", "")
    print(f"{check_name:<36} {result['status']:<8} {detail}")


def run_all_checks() -> bool:
    """Runs every check and returns True when none of them failed."""
    settings = load_settings()
    checks = [
        ("chat model", check_chat_model),
        ("embedding model", check_embedding_model),
        ("reranker", check_reranker_model),
    ]

    all_passed = True
    for check_name, check_function in checks:
        result = check_function(settings)
        print_result(check_name, result)
        if result["status"] == "error":
            all_passed = False

    if not run_adk_checks(settings):
        all_passed = False
    return all_passed


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
