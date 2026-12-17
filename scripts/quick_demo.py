"""A quick demo: one message to the whole system, and the answer it gives.

Everything is real here: the models, the programme search and OpenAlex. The
VPN must be on. One message starts a full search, which takes about three
minutes when the model server is quick and up to ten when it is busy.

Run it from the project folder:

    python -m scripts.quick_demo
    python -m scripts.quick_demo --message "I am a ... Find research internships for me in ..."

The answer is printed, and the whole run is saved in demo/quick_demo.txt.
This script stands on its own. It needs no other demo file.
"""

import argparse
import asyncio
import datetime
import logging
import time
import warnings
from pathlib import Path

from google.adk.runners import InMemoryRunner

from research_discovery.agent import build_root_agent
from research_discovery.config import load_settings

TRANSCRIPT_FILE = Path(__file__).resolve().parent.parent / "demo" / "quick_demo.txt"
APP_NAME = "quick_demo"
USER_ID = "demo_student"
SESSION_ID = "quick_demo"

# One student and one target country keep the search short. The student is not an
# EU citizen, so the answer also shows how the system explains a permit.
DEFAULT_MESSAGE = (
    "I am a master's student in astronomy at the University of Oulu. I am from Nepal and I live in Finland "
    "on a student residence permit. I am interested in radio astronomy and pulsars, and I know Python. "
    "Find research internships for me in Germany."
)


def describe_settings(settings: dict) -> str:
    """Says which optional features are on. No value of any setting is written."""
    features = [
        ("programme search (embedding model)", settings["embedding_model"]),
        ("reranker", settings["reranker_model"]),
        ("input check (guardrail model)", settings["guardrail_model"]),
        ("own OpenAlex key", settings["openalex_api_key"]),
    ]
    return "; ".join(f"{name}: {'on' if value else 'off'}" for name, value in features)


async def send_message(runner: InMemoryRunner, message: str) -> dict:
    """Sends one message and returns what the student sees, with the tools the system called."""
    started = time.time()
    events = await runner.run_debug(message, user_id=USER_ID, session_id=SESSION_ID, quiet=True)
    tool_calls = [function_call.name for event in events for function_call in event.get_function_calls()]
    answer = ""
    for event in events:
        if event.is_final_response() and event.content and event.content.parts:
            answer = "".join(part.text or "" for part in event.content.parts)
    return {"tool_calls": tool_calls, "answer": answer.strip(), "seconds": round(time.time() - started)}


def build_transcript(message: str, turn: dict, settings_text: str) -> str:
    """Puts the run into one text: when it ran, the message, the tools that were called, and the answer."""
    lines = [
        "QUICK DEMO: one message to the whole system",
        f"Run on {datetime.date.today().isoformat()}. Optional features: {settings_text}",
        "",
        f"> {message}",
        f"[tools called: {', '.join(turn['tool_calls']) or 'none'}] [{turn['seconds']} s]",
        "",
        turn["answer"],
    ]
    return "\n".join(lines) + "\n"


async def run_quick_demo(message: str) -> None:
    """Runs the one message through the real system, prints the answer and saves the transcript."""
    settings = load_settings()
    settings_text = describe_settings(settings)
    print(f"Optional features: {settings_text}")
    print(f"\n> {message}\n", flush=True)

    runner = InMemoryRunner(agent=build_root_agent(settings), app_name=APP_NAME)
    turn = await send_message(runner, message)
    await runner.close()

    print(f"\n{turn['answer']}\n")
    TRANSCRIPT_FILE.parent.mkdir(exist_ok=True)
    with open(TRANSCRIPT_FILE, "w", encoding="utf-8") as output_file:
        output_file.write(build_transcript(message, turn, settings_text))
    print(f"Took {turn['seconds']} s. Saved in {TRANSCRIPT_FILE}")


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sends one message to the whole system and saves the answer.")
    parser.add_argument("--message", default=DEFAULT_MESSAGE, help="the student's message, in place of the built-in one")
    return parser.parse_args()


if __name__ == "__main__":
    # The libraries write many lines of their own. Only real problems are shown.
    logging.getLogger().setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    asyncio.run(run_quick_demo(read_arguments().message))
