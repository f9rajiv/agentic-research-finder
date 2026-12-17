"""One small function for sending a request to the model server.

The server is Lehmus today. Its address and key come from the settings,
so a different OpenAI-compatible server needs no change in this file.

The embedding code, the reranker code and the server test all use it,
so the request and its error handling are written only once.
"""

import requests

CONNECT_TIMEOUT_SECONDS = 10
READ_TIMEOUT_SECONDS = 60
MAX_ERROR_CHARACTERS = 200


def post_json(settings: dict, path: str, payload: dict, read_timeout_seconds: int = READ_TIMEOUT_SECONDS) -> dict:
    """Sends one POST request to the model server and returns a dict with a status field.

    On success the dict holds the server's answer under "data".
    On failure it holds a short "error_message". The key is never included.
    A caller that must be quick can pass a shorter read_timeout_seconds.
    """
    url = settings["api_base"] + path
    headers = {"Authorization": "Bearer " + settings["api_key"]}

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=(CONNECT_TIMEOUT_SECONDS, read_timeout_seconds),
        )
    except requests.RequestException as error:
        return {
            "status": "error",
            "error_message": f"could not reach the server ({type(error).__name__})",
        }

    if response.status_code != 200:
        short_text = response.text[:MAX_ERROR_CHARACTERS]
        return {
            "status": "error",
            "error_message": f"HTTP {response.status_code}: {short_text}",
        }

    return {"status": "success", "data": response.json()}
