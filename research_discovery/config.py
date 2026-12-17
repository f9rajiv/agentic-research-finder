"""Reads the project settings from the .env file and builds the chat model for the agents.

Key values are only read here. They are never printed and never written in code.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

REQUIRED_NAMES = ("MODEL_API_BASE", "MODEL_API_KEY", "CHAT_MODEL")

# If the address in .env ends with one of these, it is a full endpoint and not the base.
ENDPOINT_SUFFIXES = ("/responses", "/chat/completions", "/embeddings", "/rerank")

# Where the live researcher search looks when the student names no country.
# None means the whole world, so the student sees the most relevant researchers
# wherever they work. To keep it to one continent, set a name OpenAlex knows,
# for example "europe". The programme collection is a separate matter: it is
# stored data and covers Europe only today.
SEARCH_CONTINENT = None

# The two ways an OpenAI-compatible server can be asked for an answer. LiteLLM picks
# the endpoint from the prefix in front of the model id.
CHAT_COMPLETIONS_ENDPOINT = "chat_completions"
RESPONSES_ENDPOINT = "responses"
MODEL_PREFIXES = {
    CHAT_COMPLETIONS_ENDPOINT: "openai/",
    RESPONSES_ENDPOINT: "openai/responses/",
}


def read_value(name: str) -> str | None:
    """Returns the value of one environment variable, or None when it is empty."""
    value = os.environ.get(name, "").strip()
    return value or None


def normalise_api_base(api_base: str) -> str:
    """Cuts a trailing slash and a trailing endpoint name off the server address."""
    cleaned_base = api_base.rstrip("/")
    for suffix in ENDPOINT_SUFFIXES:
        if cleaned_base.endswith(suffix):
            return cleaned_base[: -len(suffix)]
    return cleaned_base


def load_settings() -> dict:
    """Loads .env and returns every setting in one dict.

    The server address, the key and the chat model are required, so a missing one raises a clear error.
    Every other value is optional and is None when it is not set.
    """
    load_dotenv(ENV_FILE)

    missing_names = [name for name in REQUIRED_NAMES if read_value(name) is None]
    if missing_names:
        raise ValueError("Missing in .env: " + ", ".join(missing_names))

    return {
        "api_base": normalise_api_base(read_value("MODEL_API_BASE")),
        "api_key": read_value("MODEL_API_KEY"),
        "chat_model": read_value("CHAT_MODEL"),
        "embedding_model": read_value("EMBEDDING_MODEL"),
        "reranker_model": read_value("RERANKER_MODEL"),
        "guardrail_model": read_value("GUARDRAIL_MODEL"),
        "openalex_api_key": read_value("OPENALEX_API_KEY"),
    }


def load_settings_or_none() -> dict | None:
    """Returns the settings, or None when a required value is missing in .env.

    Tools use this one, because a tool must return an error dict and never raise.
    """
    try:
        return load_settings()
    except ValueError:
        return None


# LiteLLM's own loggers. At the level "info" they print a line such as
# "LiteLLM completion() model= ...; provider = openai" for every model call.
LITELLM_LOGGER_NAMES = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy")


def quiet_litellm_logs() -> None:
    """Lets LiteLLM print warnings and errors only.

    Why: `adk run` switches logging to "info". LiteLLM then writes one line per
    model call into the conversation, between the agents' own progress lines.
    A real problem is still shown, because warnings and errors stay on.
    """
    for logger_name in LITELLM_LOGGER_NAMES:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def build_chat_model(settings: dict, endpoint: str = CHAT_COMPLETIONS_ENDPOINT) -> LiteLlm:
    """Builds the model object that every agent uses.

    ADK talks to the model server through LiteLLM. The "openai/" prefix only means
    "this server speaks the OpenAI format". No request goes to OpenAI.
    """
    quiet_litellm_logs()
    return LiteLlm(
        model=MODEL_PREFIXES[endpoint] + settings["chat_model"],
        api_base=settings["api_base"],
        api_key=settings["api_key"],
    )
