"""Checks for the fit ranking tool. They call the real reranker (VPN needed).

Run it from the project folder:

    python -m tests.test_similarity_tools
"""

import os

from google.adk.tools import FunctionTool

from research_discovery.tools.search_tools import DETAILS_STATE_KEY
from research_discovery.tools.similarity_tools import compute_similarity

PROGRAMME_IDS = [
    "stor-i-summer-research-programme",
    "cnio-summer-training",
    "max-planck-cs-internships",
    "cactus-internship",
    "desy-summer-student",
    "mpia-summer-internship",
    "astron-jive-summer-research",
]

ASTRONOMY_STUDENT = (
    "A master's student in physics with a signal processing project "
    "who is interested in space science and telescopes."
)
MACHINE_LEARNING_STUDENT = (
    "A bachelor's student in computer science who built an image classifier "
    "with PyTorch and wants to do research in machine learning."
)
BIOLOGY_STUDENT = (
    "A bachelor's student in molecular biology with lab experience in cell culture "
    "who is interested in cancer research."
)


class FakeToolContext:
    """Stands in for ADK's tool context. The tool only uses its state dict."""

    def __init__(self):
        self.state = {}


def print_ranking(answer: dict) -> None:
    """Prints one line per ranked programme."""
    for item in answer["ranking"]:
        connection_text = "" if item["has_connection"] else "  (no connection)"
        print(f"  #{item['fit_rank']}  {item['relevance_score']:.4f}  {item['opportunity_id']}{connection_text}")


def test_what_the_model_sees():
    declaration = FunctionTool(compute_similarity)._get_declaration()
    schema = declaration.parameters_json_schema or {}
    print(f"  arguments shown to the model: {sorted(schema.get('properties', {}))}")
    assert sorted(schema.get("properties", {})) == ["opportunity_ids", "student_interests"]
    assert sorted(schema.get("required", [])) == ["opportunity_ids", "student_interests"]


def test_each_student_gets_the_fitting_programme_first():
    expected_first = [
        (ASTRONOMY_STUDENT, "astron-jive-summer-research"),
        (MACHINE_LEARNING_STUDENT, "cactus-internship"),
        (BIOLOGY_STUDENT, "cnio-summer-training"),
    ]
    for student_interests, expected_id in expected_first:
        answer = compute_similarity(student_interests, PROGRAMME_IDS, FakeToolContext())
        assert answer["status"] == "success", answer
        print(f"  {student_interests[:60]}...")
        print_ranking(answer)
        assert answer["ranking"][0]["opportunity_id"] == expected_id
        assert [item["fit_rank"] for item in answer["ranking"]] == list(range(1, len(PROGRAMME_IDS) + 1))
        assert answer["ranked_count"] == len(PROGRAMME_IDS)
        assert answer["unknown_ids"] == [] and answer["note"] is None


def test_unrelated_programme_has_no_connection():
    answer = compute_similarity(BIOLOGY_STUDENT, PROGRAMME_IDS, FakeToolContext())
    connection_by_id = {item["opportunity_id"]: item["has_connection"] for item in answer["ranking"]}
    assert connection_by_id["cnio-summer-training"] is True
    assert connection_by_id["astron-jive-summer-research"] is False
    assert connection_by_id["desy-summer-student"] is False

    # A computer science student and a general computer science internship are related,
    # even though that internship's text never says "machine learning".
    answer = compute_similarity(MACHINE_LEARNING_STUDENT, PROGRAMME_IDS, FakeToolContext())
    connection_by_id = {item["opportunity_id"]: item["has_connection"] for item in answer["ranking"]}
    assert connection_by_id["max-planck-cs-internships"] is True
    assert connection_by_id["cnio-summer-training"] is False


def test_entry_is_read_from_state_first():
    tool_context = FakeToolContext()
    tool_context.state[DETAILS_STATE_KEY] = {
        "only-in-state": {
            "id": "only-in-state",
            "name": "Telescope Signal Processing Internship",
            "university": "Sample Observatory",
            "topic": "Signal processing for space telescopes, for physics students.",
        }
    }
    answer = compute_similarity(ASTRONOMY_STUDENT, ["only-in-state", "cnio-summer-training"], tool_context)
    print_ranking(answer)
    assert answer["ranking"][0]["opportunity_id"] == "only-in-state"


def test_unknown_ids():
    answer = compute_similarity(ASTRONOMY_STUDENT, ["astron-jive-summer-research", "made-up-id"], FakeToolContext())
    assert answer["status"] == "success"
    assert answer["unknown_ids"] == ["made-up-id"] and answer["ranked_count"] == 1

    all_unknown = compute_similarity(ASTRONOMY_STUDENT, ["made-up-id"], FakeToolContext())
    assert all_unknown["status"] == "error"
    print(f"  error message: {all_unknown['error_message']}")


def test_short_input_gets_a_note():
    answer = compute_similarity("physics", PROGRAMME_IDS, FakeToolContext())
    assert answer["status"] == "success"
    assert answer["note"] is not None
    print(f"  note: {answer['note']}")


def test_wrong_input_gives_error():
    assert compute_similarity("  ", PROGRAMME_IDS, FakeToolContext())["status"] == "error"
    assert compute_similarity(ASTRONOMY_STUDENT, [], FakeToolContext())["status"] == "error"


def test_unreachable_server_gives_error():
    saved_api_base = os.environ.get("MODEL_API_BASE")
    os.environ["MODEL_API_BASE"] = "http://127.0.0.1:9/v1"
    try:
        answer = compute_similarity(ASTRONOMY_STUDENT, PROGRAMME_IDS, FakeToolContext())
    finally:
        os.environ["MODEL_API_BASE"] = saved_api_base
    assert answer["status"] == "error"
    print(f"  error message: {answer['error_message']}")


if __name__ == "__main__":
    for test_function in [
        test_what_the_model_sees,
        test_each_student_gets_the_fitting_programme_first,
        test_unrelated_programme_has_no_connection,
        test_entry_is_read_from_state_first,
        test_unknown_ids,
        test_short_input_gets_a_note,
        test_wrong_input_gives_error,
        test_unreachable_server_gives_error,
    ]:
        print(test_function.__name__)
        test_function()
    print("All similarity tool checks passed.")
