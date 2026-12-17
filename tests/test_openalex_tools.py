"""Checks for the researcher tools. The live part sends a few requests to OpenAlex
(internet needed, no key needed).

Run it from the project folder:

    python -m tests.test_openalex_tools
"""

from google.adk.tools import FunctionTool

from research_discovery.tools import openalex_tools
from research_discovery.tools.openalex_tools import (
    NUMBERED_RESEARCHER_IDS_STATE_KEY,
    RESEARCHER_DETAILS_STATE_KEY,
    build_counted_work_filters,
    build_mention_filter,
    build_place_filter,
    build_request_headers,
    describe_failed_status,
    describe_ranking,
    find_country_codes,
    find_topic_words,
    find_researchers,
    get_researcher_details,
    parse_researcher_number,
    pick_institutions,
    pick_most_active,
    pick_recent_works,
)

RESEARCHER_KEYS = {
    "number", "name", "institutions", "research_topics", "recent_topic_works",
    "works_count", "cited_by_count", "recent_works", "orcid", "profile_link",
}


class FakeToolContext:
    """Stands in for ADK's tool context. The tools only use its state dict."""

    def __init__(self):
        self.state = {}


def print_researchers(answer: dict) -> None:
    """Prints one line per researcher."""
    for researcher in answer["researchers"]:
        print(
            f"  {researcher['number']:<3} {researcher['recent_topic_works']:>3} recent works  "
            f"{researcher['name']:<28} {researcher['institutions'][0]}"
        )


def test_key_travels_in_a_header():
    assert "Authorization" not in build_request_headers(None)
    assert build_request_headers("sample-key")["Authorization"] == "Bearer sample-key"


def test_budget_message():
    message = describe_failed_status(429)
    assert "used up" in message and "midnight UTC" in message
    assert describe_failed_status(500) == "OpenAlex answered with status 500."


def test_place_filter_and_region_setting():
    # Asked countries win over the region.
    assert build_place_filter("last_known_institutions", ["nl"]) == "last_known_institutions.country_code:nl"
    assert build_place_filter("authorships.institutions", ["ch", "de"]) == "authorships.institutions.country_code:ch|de"
    # The normal setting: no region, so a search without a country covers the whole world.
    assert openalex_tools.SEARCH_CONTINENT is None
    assert build_place_filter("last_known_institutions", []) is None

    # The region switch still works when someone sets it in config.py.
    openalex_tools.SEARCH_CONTINENT = "europe"
    try:
        assert build_place_filter("last_known_institutions", []) == "last_known_institutions.continent:europe"
        assert build_place_filter("last_known_institutions", ["nl"]) == "last_known_institutions.country_code:nl"
    finally:
        openalex_tools.SEARCH_CONTINENT = None


def test_country_names():
    place = find_country_codes(["the netherlands", "UK", " "])
    assert place["country_names"] == ["Netherlands", "United Kingdom"]
    assert place["country_codes"] == ["nl", "gb"]
    assert find_country_codes(None)["country_codes"] == []
    # Countries outside Europe are known too, in the spellings a model may use.
    place = find_country_codes(["USA", "japan", "South Korea", "Türkiye"])
    assert place["country_names"] == ["United States", "Japan", "South Korea", "Turkey"]
    assert place["country_codes"] == ["us", "jp", "kr", "tr"]
    assert len(openalex_tools.COUNTRY_CODES) > 200
    assert find_country_codes(["Atlantis"])["status"] == "error"


def test_picking_institutions_works_and_order():
    author = {
        "id": "https://openalex.org/A1",
        "last_known_institutions": [
            {"display_name": "Far University", "country_code": "AU"},
            {"display_name": "Near University", "country_code": "NL"},
        ],
    }
    assert pick_institutions(author, ["nl"]) == ["Near University (NL)", "Far University (AU)"]
    # Without an asked country the order from OpenAlex is kept.
    assert pick_institutions(author, []) == ["Far University (AU)", "Near University (NL)"]

    works = [
        {"display_name": "Own paper", "publication_year": 2026, "doi": None, "id": "https://openalex.org/W1",
         "authorships": [{"author": {"id": "https://openalex.org/A1"}}]},
        {"display_name": "Other paper", "publication_year": 2026, "doi": "https://doi.org/x", "id": "https://openalex.org/W2",
         "authorships": [{"author": {"id": "https://openalex.org/A2"}}]},
    ]
    assert pick_recent_works("https://openalex.org/A1", works) == [
        {"title": "Own paper", "year": 2026, "link": "https://openalex.org/W1"}
    ]

    # The most active author comes first, whatever order OpenAlex returned them in.
    known_place = [{"display_name": "Near University", "country_code": "NL"}]
    authors = [
        {"id": "https://openalex.org/A1", "last_known_institutions": known_place},
        {"id": "https://openalex.org/A2", "last_known_institutions": known_place},
        {"id": "https://openalex.org/A3", "last_known_institutions": known_place},
        # Very active, but nobody knows where this person works, so they are left out.
        {"id": "https://openalex.org/A4", "last_known_institutions": []},
        {"id": "https://openalex.org/A5", "last_known_institutions": None},
    ]
    ordered = pick_most_active(authors, {"A1": 4, "A2": 30, "A3": 11, "A4": 99, "A5": 98})
    assert [author["id"][-2:] for author in ordered] == ["A2", "A3", "A1"]


def test_researcher_numbers():
    assert parse_researcher_number("R3") == 3
    assert parse_researcher_number(" r12 ") == 12
    assert parse_researcher_number(3) == 3
    assert parse_researcher_number("three") is None
    assert parse_researcher_number("R") is None


def test_topic_words_and_the_mention_filter():
    assert find_topic_words("Radio astronomy and pulsars") == ["radio", "astronomy", "pulsars"]
    # Two letters count, joining words and repeats do not.
    assert find_topic_words("AI for the analysis of AI") == ["ai", "analysis"]
    # Only letters and digits are kept, so a comma or "|" in the topic cannot change the request.
    assert find_topic_words("x-ray, imaging|radio") == ["ray", "imaging", "radio"]
    assert find_topic_words(" , ") == []

    assert build_mention_filter(["radio", "pulsars"]) == "title_and_abstract.search:radio|pulsars"
    assert build_mention_filter([]) is None
    with_words = build_counted_work_filters("T1", ["pulsars"])
    without_words = build_counted_work_filters("T1")
    assert with_words == without_words + ["title_and_abstract.search:pulsars"]
    assert "that mention radio, astronomy or pulsars and have at most" in describe_ranking(["radio", "astronomy", "pulsars"])
    assert "that mention pulsars and have at most" in describe_ranking(["pulsars"])
    assert "mention" not in describe_ranking() and "mention" not in describe_ranking([])


class FakeOpenAlex:
    """Answers the calls of one search from fixed data, and keeps the filters that were sent.

    Works that mention the asked words exist only for the authors in
    authors_with_mentions. Without the mention filter the two other authors are found.
    """

    def __init__(self, authors_with_mentions: list):
        self.authors_with_mentions = authors_with_mentions
        self.work_filters = []

    def call(self, path: str, params: dict, api_key) -> dict:
        if path == "/topics":
            return {"status": "success", "data": {"results": [{"id": "https://openalex.org/T1", "display_name": "Made-up Topic"}]}}
        if path == "/works" and "group_by" in params:
            self.work_filters.append(params["filter"])
            authors = self.authors_with_mentions if "title_and_abstract.search" in params["filter"] else ["A8", "A9"]
            groups = [{"key": f"https://openalex.org/{author}", "count": 5 - position} for position, author in enumerate(authors)]
            return {"status": "success", "data": {"group_by": groups}}
        if path == "/works":
            self.work_filters.append(params["filter"])
            return {"status": "success", "data": {"results": []}}
        wanted = params["filter"].split(",")[0].removeprefix("openalex:").split("|")
        authors = [
            {
                "id": f"https://openalex.org/{author}", "display_name": f"Made-up Researcher {author}", "orcid": None,
                "works_count": 10, "cited_by_count": 20, "topics": [],
                "last_known_institutions": [{"display_name": "Made-up University", "country_code": "DE"}],
            }
            for author in wanted
        ]
        return {"status": "success", "data": {"results": authors}}


def run_search_with_fake_openalex(fake: FakeOpenAlex, topic: str) -> dict:
    saved_call = openalex_tools.call_openalex
    openalex_tools.call_openalex = fake.call
    try:
        return find_researchers(topic, FakeToolContext(), countries=["Germany"])
    finally:
        openalex_tools.call_openalex = saved_call


def test_only_works_that_mention_the_words_are_counted():
    fake = FakeOpenAlex(authors_with_mentions=["A1", "A2"])
    answer = run_search_with_fake_openalex(fake, "radio pulsars")
    assert answer["status"] == "success"
    assert [researcher["profile_link"] for researcher in answer["researchers"]] == ["https://openalex.org/A1", "https://openalex.org/A2"]
    assert answer["counted_works_mention"] == ["radio", "pulsars"]
    assert "that mention radio or pulsars" in answer["ranked_by"]
    # The count and the shown recent works both use the words. No second search was needed.
    assert len(fake.work_filters) == 2
    assert all("title_and_abstract.search:radio|pulsars" in work_filter for work_filter in fake.work_filters)


def test_the_whole_topic_is_searched_when_no_work_mentions_the_words():
    fake = FakeOpenAlex(authors_with_mentions=[])
    answer = run_search_with_fake_openalex(fake, "radio pulsars")
    assert answer["status"] == "success"
    assert [researcher["profile_link"] for researcher in answer["researchers"]] == ["https://openalex.org/A8", "https://openalex.org/A9"]
    # The answer says that the words were not used, and the sentence about the order does not name them.
    assert answer["counted_works_mention"] == [] and "mention" not in answer["ranked_by"]
    assert "title_and_abstract.search" in fake.work_filters[0]
    assert all("title_and_abstract.search" not in work_filter for work_filter in fake.work_filters[1:])


def test_what_the_model_sees():
    schema = FunctionTool(find_researchers)._get_declaration().parameters_json_schema or {}
    assert sorted(schema.get("properties", {})) == ["countries", "topic"]
    assert schema.get("required") == ["topic"]
    lookup_schema = FunctionTool(get_researcher_details)._get_declaration().parameters_json_schema or {}
    assert sorted(lookup_schema.get("properties", {})) == ["number"]


def test_wrong_input_gives_error():
    assert find_researchers("  ", FakeToolContext())["status"] == "error"
    tool_context = FakeToolContext()
    answer = find_researchers("radio astronomy", tool_context, countries=["Atlantis"])
    assert answer["status"] == "error" and tool_context.state == {}
    print(f"  error message: {answer['error_message']}")


def test_live_search_in_one_country():
    tool_context = FakeToolContext()
    answer = find_researchers("radio astronomy", tool_context, countries=["the netherlands"])
    assert answer["status"] == "success", answer
    print(f"  matched topic: {answer['matched_topic']}")
    print(f"  {answer['ranked_by']}")
    print_researchers(answer)
    assert "Radio Astronomy" in answer["matched_topic"]
    assert answer["countries"] == ["Netherlands"]
    assert len(answer["researchers"]) == 5
    for researcher in answer["researchers"]:
        assert set(researcher) == RESEARCHER_KEYS
        assert researcher["institutions"] and "(NL)" in researcher["institutions"][0]
        assert researcher["profile_link"].startswith("https://openalex.org/A")
    assert [researcher["number"] for researcher in answer["researchers"]] == ["R1", "R2", "R3", "R4", "R5"]
    work_counts = [researcher["recent_topic_works"] for researcher in answer["researchers"]]
    assert work_counts == sorted(work_counts, reverse=True) and work_counts[-1] >= 1
    assert sum(1 for researcher in answer["researchers"] if researcher["recent_works"]) >= 3

    # The records are in session state, and the lookup tool reads them without a new search.
    assert len(tool_context.state[NUMBERED_RESEARCHER_IDS_STATE_KEY]) == 5
    assert len(tool_context.state[RESEARCHER_DETAILS_STATE_KEY]) == 5
    second_researcher = get_researcher_details("R2", tool_context)
    assert second_researcher["status"] == "success"
    assert second_researcher["researcher"] == answer["researchers"][1]
    assert get_researcher_details("r2", tool_context)["researcher"]["name"] == answer["researchers"][1]["name"]
    for wrong_number in ("R0", "R6", "second", "7"):
        assert get_researcher_details(wrong_number, tool_context)["status"] == "error", wrong_number
    print(f"  error message: {get_researcher_details('R6', tool_context)['error_message']}")

    # A second search keeps the numbers of researchers who were found before.
    first_numbers = {researcher["name"]: researcher["number"] for researcher in answer["researchers"]}
    wider_answer = find_researchers("radio astronomy", tool_context, countries=["Netherlands", "Germany"])
    print_researchers(wider_answer)
    for researcher in wider_answer["researchers"]:
        if researcher["name"] in first_numbers:
            assert researcher["number"] == first_numbers[researcher["name"]]
        else:
            assert int(researcher["number"][1:]) > 5
    numbered_ids = tool_context.state[NUMBERED_RESEARCHER_IDS_STATE_KEY]
    assert len(numbered_ids) == len(set(numbered_ids)) == len(tool_context.state[RESEARCHER_DETAILS_STATE_KEY])


def test_live_small_teams_come_first():
    # Particle physics has experiments with thousands of authors per paper. The ranking
    # must not return people who only appear on those.
    answer = find_researchers("particle physics", FakeToolContext(), countries=["Greece"])
    assert answer["status"] == "success", answer
    print_researchers(answer)
    assert len(answer["researchers"]) >= 3
    for researcher in answer["researchers"]:
        assert researcher["works_count"] < 1500, f"{researcher['name']} looks like a large-collaboration member"


def test_live_search_without_country_covers_the_world():
    answer = find_researchers("medical image analysis", FakeToolContext())
    assert answer["status"] == "success", answer
    print(f"  matched topic: {answer['matched_topic']}")
    print_researchers(answer)
    assert answer["countries"] == [] and len(answer["researchers"]) == 5
    assert all(researcher["institutions"] for researcher in answer["researchers"])


def test_live_search_outside_europe():
    answer = find_researchers("radio astronomy", FakeToolContext(), countries=["Australia"])
    assert answer["status"] == "success", answer
    print_researchers(answer)
    assert answer["countries"] == ["Australia"] and len(answer["researchers"]) == 5
    for researcher in answer["researchers"]:
        assert "(AU)" in researcher["institutions"][0], researcher["institutions"]


def test_live_no_matching_topic():
    tool_context = FakeToolContext()
    answer = find_researchers("zzzqqqxxyy", tool_context)
    assert answer["status"] == "success"
    assert answer["researchers"] == [] and answer["matched_topic"] is None
    assert tool_context.state == {}
    print(f"  note: {answer['note']}")


def test_lookup_before_any_search():
    answer = get_researcher_details("R1", FakeToolContext())
    assert answer["status"] == "error" and "Run a search first" in answer["error_message"]


def test_unreachable_openalex_gives_error():
    saved_api_base = openalex_tools.OPENALEX_API_BASE
    openalex_tools.OPENALEX_API_BASE = "http://127.0.0.1:9"
    try:
        tool_context = FakeToolContext()
        answer = find_researchers("radio astronomy", tool_context)
    finally:
        openalex_tools.OPENALEX_API_BASE = saved_api_base
    # No result is stored. Only the failure is noted, so the report can say that the search could not run.
    assert answer["status"] == "error" and tool_context.state == {"search_problems": {"researcher": answer["error_message"]}}
    print(f"  error message: {answer['error_message']}")


if __name__ == "__main__":
    for test_function in [
        test_key_travels_in_a_header,
        test_budget_message,
        test_place_filter_and_region_setting,
        test_country_names,
        test_picking_institutions_works_and_order,
        test_researcher_numbers,
        test_topic_words_and_the_mention_filter,
        test_only_works_that_mention_the_words_are_counted,
        test_the_whole_topic_is_searched_when_no_work_mentions_the_words,
        test_what_the_model_sees,
        test_wrong_input_gives_error,
        test_live_search_in_one_country,
        test_live_small_teams_come_first,
        test_live_search_without_country_covers_the_world,
        test_live_search_outside_europe,
        test_live_no_matching_topic,
        test_lookup_before_any_search,
        test_unreachable_openalex_gives_error,
    ]:
        print(test_function.__name__)
        test_function()
    print("All OpenAlex tool checks passed.")
