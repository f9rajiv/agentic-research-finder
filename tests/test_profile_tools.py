"""Checks for the student profile tool. They need no model. One check asks OpenAlex for a university's country.

Run it from the project folder:

    python -m tests.test_profile_tools
"""

from google.genai import types

from research_discovery.tools import openalex_tools, university_tools
from research_discovery.tools.eligibility_tools import find_free_movement_countries
from research_discovery.tools.profile_tools import (
    ASSUMED_FROM_MESSAGE,
    EMPTY_PROFILE,
    PROFILE_STATE_KEY,
    UNIVERSITY_LOOKUP_STATE_KEY,
    names_a_topic,
    needs_permit_type,
    read_profile,
    save_student_profile,
)
from research_discovery.tools.report_builder import describe_profile


class FakeToolContext:
    """Stands in for ADK's tool context. The tool only uses its state dict."""

    def __init__(self):
        self.state = {}


def test_free_movement_countries_come_from_the_rules_file():
    countries = find_free_movement_countries()
    assert len(countries) == 31
    assert {"Finland", "Germany", "Norway", "Switzerland", "Iceland"} <= countries
    assert "United Kingdom" not in countries


def test_saving_a_full_profile():
    tool_context = FakeToolContext()
    answer = save_student_profile(
        tool_context,
        nationalities=["nepal"],
        residence_country="Finland",
        permit_type="student residence permit",
        home_university="University of Oulu",
        degree_level="Master's",
        field="astronomy",
        interests="radio astronomy and pulsars",
        skills_and_projects="Python, a course project on pulsar timing",
        target_countries=["the netherlands", "Germany"],
    )
    assert answer["status"] == "success" and answer["problems"] == []
    assert answer["profile"] == {
        "nationalities": ["Nepal"],
        "residence_country": "Finland",
        # The student stated where they live, so nothing was assumed and the university was not looked up.
        "residence_assumed_from": None,
        "permit_type": "student_permit",
        "home_university": "University of Oulu",
        "degree_level": "master",
        "field": "astronomy",
        "interests": "radio astronomy and pulsars",
        "skills_and_projects": "Python, a course project on pulsar timing",
        "target_countries": ["Netherlands", "Germany"],
    }
    assert sorted(answer["saved_fields"]) == sorted(set(EMPTY_PROFILE) - {"residence_assumed_from"})
    assert UNIVERSITY_LOOKUP_STATE_KEY not in tool_context.state
    assert answer["missing_for_search"] == [] and answer["missing_for_eligibility"] == []
    assert tool_context.state[PROFILE_STATE_KEY] == answer["profile"]


def test_profile_fills_up_over_several_calls():
    tool_context = FakeToolContext()
    answer = save_student_profile(tool_context, interests="machine learning")
    assert answer["missing_for_search"] == []
    assert answer["missing_for_eligibility"] == ["nationality", "country of residence"]

    answer = save_student_profile(tool_context, nationalities=["India"])
    assert answer["profile"]["interests"] == "machine learning", "an earlier field was lost"
    assert answer["missing_for_eligibility"] == ["country of residence"]

    # A non-EU citizen living in an EU country: now the permit matters.
    answer = save_student_profile(tool_context, residence_country="Finland")
    assert answer["missing_for_eligibility"] == ["type of residence permit in the country of residence"]

    answer = save_student_profile(tool_context, permit_type="student_permit")
    assert answer["missing_for_eligibility"] == []

    # A field passed again replaces the old value.
    answer = save_student_profile(tool_context, nationalities=["Sri Lanka"])
    assert answer["profile"]["nationalities"] == ["Sri Lanka"]


def test_when_the_permit_matters():
    def profile_of(nationalities, residence_country):
        return {**EMPTY_PROFILE, "nationalities": nationalities, "residence_country": residence_country}

    assert needs_permit_type(profile_of(["India"], "Finland")) is True
    # At home no permit is needed.
    assert needs_permit_type(profile_of(["India"], "India")) is False
    assert needs_permit_type(profile_of(["Finland"], "Finland")) is False
    # An EU citizen in another free-movement country needs none.
    assert needs_permit_type(profile_of(["Germany"], "Sweden")) is False
    assert needs_permit_type(profile_of(["Germany"], "Norway")) is False
    # The United Kingdom is outside free movement, in both directions.
    assert needs_permit_type(profile_of(["Germany"], "United Kingdom")) is True
    assert needs_permit_type(profile_of(["United Kingdom"], "Finland")) is True
    # With two nationalities, one EU passport is enough.
    assert needs_permit_type(profile_of(["India", "Ireland"], "Finland")) is False
    # Nothing can be said before both facts are known.
    assert needs_permit_type(profile_of([], "Finland")) is False
    assert needs_permit_type(profile_of(["India"], None)) is False


def test_wrong_values_are_not_saved():
    tool_context = FakeToolContext()
    answer = save_student_profile(
        tool_context,
        nationalities=["Indian"],
        residence_country="Europe",
        permit_type="tourist visa",
        degree_level="kindergarten",
        field="   ",
        target_countries=["Germany", "Atlantis"],
    )
    assert answer["saved_fields"] == []
    problem_fields = [problem["field"] for problem in answer["problems"]]
    # The blank field is treated as not given, so it is neither saved nor reported.
    assert problem_fields == [
        "nationalities", "residence_country", "permit_type", "degree_level", "target_countries",
    ]
    print(f"  nationality problem: {answer['problems'][0]['reason']}")
    assert "'India' and not 'Indian'" in answer["problems"][0]["reason"]
    assert answer["profile"] == EMPTY_PROFILE

    # One wrong field does not block the good ones.
    answer = save_student_profile(tool_context, nationalities=["India"], residence_country="Narnia")
    assert answer["saved_fields"] == ["nationalities"] and len(answer["problems"]) == 1


def test_a_kind_of_position_is_not_a_topic():
    assert names_a_topic("machine learning internships") and names_a_topic("Radio astronomy")
    assert names_a_topic("research in particle physics") and names_a_topic("AI")
    for no_topic in ("internships", "Internships.", "a summer research position", "PhD positions", "research opportunities abroad"):
        assert not names_a_topic(no_topic), no_topic

    tool_context = FakeToolContext()
    answer = save_student_profile(tool_context, interests="internships", degree_level="master")
    assert answer["saved_fields"] == ["degree_level"] and answer["problems"][0]["field"] == "interests"
    # So the search still knows that it has nothing to look for.
    assert answer["missing_for_search"] == ["field of study or research interests"]
    answer = save_student_profile(tool_context, interests="machine learning internships")
    assert answer["saved_fields"] == ["interests"] and answer["missing_for_search"] == []


def test_placeholder_values_are_not_saved():
    tool_context = FakeToolContext()
    save_student_profile(tool_context, field="physics", nationalities=["India"])
    # A model sometimes sends "None" as text for the fields it has nothing for.
    answer = save_student_profile(
        tool_context, field="None", interests="null", degree_level="None", permit_type="unknown",
        home_university=" ", nationalities=["None"], target_countries=[], residence_country="N/A",
    )
    assert answer["saved_fields"] == [] and answer["problems"] == [], answer
    assert answer["profile"]["field"] == "physics" and answer["profile"]["nationalities"] == ["India"]
    assert answer["profile"]["interests"] is None and answer["profile"]["home_university"] is None


def test_reading_an_empty_profile():
    profile = read_profile({})
    assert profile == EMPTY_PROFILE
    # A change to what was read never touches the template.
    profile["nationalities"].append("India")
    assert EMPTY_PROFILE["nationalities"] == []


def run_with_fake_lookup(countries_by_university: dict, action) -> list:
    """Runs action with a stand-in for the university lookup. Returns the names that were looked up."""
    looked_up = []

    def fake_lookup(university_name: str) -> dict:
        looked_up.append(university_name)
        country = countries_by_university.get(university_name)
        if country is None:
            return {"status": university_tools.NOT_FOUND}
        return {"status": university_tools.FOUND, "country": country}

    real_lookup = university_tools.find_university_country
    university_tools.find_university_country = fake_lookup
    try:
        action()
    finally:
        university_tools.find_university_country = real_lookup
    return looked_up


def test_residence_is_assumed_from_the_university():
    known = {"University of Oulu": "Finland", "Lund University": "Sweden"}
    tool_context = FakeToolContext()
    answers = []

    def conversation() -> None:
        # The student names a university and not where they live.
        answers.append(save_student_profile(tool_context, nationalities=["Nepal"], home_university="University of Oulu"))
        # A later message about something else does not ask OpenAlex again.
        answers.append(save_student_profile(tool_context, field="astronomy"))
        # The student moves to another university: the assumption follows it.
        answers.append(save_student_profile(tool_context, home_university="Lund University"))
        # A university that is not found ends the assumption. Nothing is guessed.
        answers.append(save_student_profile(tool_context, home_university="Hogwarts"))
        # Back to a known university, and then the student says where they live. That always wins.
        answers.append(save_student_profile(tool_context, home_university="University of Oulu"))
        answers.append(save_student_profile(tool_context, residence_country="Nepal"))
        # After that the university no longer changes the country of residence.
        answers.append(save_student_profile(tool_context, home_university="Lund University"))

    looked_up = run_with_fake_lookup(known, conversation)
    residences = [(answer["profile"]["residence_country"], answer["profile"]["residence_assumed_from"]) for answer in answers]
    assert residences == [
        ("Finland", "University of Oulu"),
        ("Finland", "University of Oulu"),
        ("Sweden", "Lund University"),
        (None, None),
        ("Finland", "University of Oulu"),
        ("Nepal", None),
        ("Nepal", None),
    ], residences
    # Each university was asked once in the whole conversation.
    assert looked_up == ["University of Oulu", "Lund University", "Hogwarts"], looked_up

    # An assumed country is not reported as saved by the student, and the permit is then asked for.
    assert "residence_country" not in answers[0]["saved_fields"]
    assert answers[0]["missing_for_eligibility"] == ["type of residence permit in the country of residence"]
    # The profile line says that it is an assumption.
    assumed_line = describe_profile(answers[0]["profile"])
    assert "lives in: Finland (assumed from your university, tell me if this is wrong)" in assumed_line, assumed_line
    assert "assumed" not in describe_profile(answers[5]["profile"])


def test_no_university_or_a_stated_residence_means_no_lookup():
    tool_context = FakeToolContext()

    def conversation() -> None:
        save_student_profile(tool_context, nationalities=["Finland"], field="physics")
        save_student_profile(tool_context, residence_country="Germany", home_university="Heidelberg University")

    assert run_with_fake_lookup({"Heidelberg University": "Germany"}, conversation) == []
    assert read_profile(tool_context.state)["residence_assumed_from"] is None


class ToolContextWithMessage(FakeToolContext):
    """A tool context that also holds the student's message, as ADK's does."""

    def __init__(self, message: str, state: dict | None = None):
        super().__init__()
        self.state = state if state is not None else {}
        self.user_content = types.Content(role="user", parts=[types.Part(text=message)])


def test_a_residence_the_student_did_not_state_is_marked_as_assumed():
    known = {"Aalto University": "Finland", "Lund University": "Sweden"}

    def save(message: str, state: dict | None = None, **arguments) -> dict:
        answers = []
        run_with_fake_lookup(known, lambda: answers.append(save_student_profile(ToolContextWithMessage(message, state), **arguments)))
        return answers[0]

    def residence_of(answer: dict) -> tuple:
        return answer["profile"]["residence_country"], answer["profile"]["residence_assumed_from"]

    # The model filled in Finland for "I am Finnish". The message does not say where the student lives,
    # so the country counts as assumed. The university is the better source and is named.
    answer = save("I am Finnish and I study physics at Aalto University.", nationalities=["Finland"], residence_country="Finland", home_university="Aalto University")
    assert residence_of(answer) == ("Finland", "Aalto University") and "residence_country" not in answer["saved_fields"]
    # The model says Germany and the university is in Sweden: the university decides.
    answer = save("I am German and I study physics at Lund University.", nationalities=["Germany"], residence_country="Germany", home_university="Lund University")
    assert residence_of(answer) == ("Sweden", "Lund University")
    # No university: the country the model read between the lines is kept, and marked.
    answer = save("I study computer science in Germany and I am Indian.", nationalities=["India"], residence_country="Germany")
    assert residence_of(answer) == ("Germany", ASSUMED_FROM_MESSAGE) and "residence_country" not in answer["saved_fields"]
    assert "lives in: Germany (assumed from your message, tell me if this is wrong)" in describe_profile(answer["profile"])
    assert answer["missing_for_eligibility"] == ["type of residence permit in the country of residence"]

    # The student says where they live, in many wordings: it is saved as stated.
    for message in [
        "I am from Nepal and I live in Finland.",
        "I'm Brazilian, currently based in Finland.",
        "I am in Finland for my master's.",
        "I moved to Finland last year.",
        "I am a resident of Finland.",
        "Finland",
        "In Finland, with my family.",
    ]:
        answer = save(message, residence_country="Finland")
        assert residence_of(answer) == ("Finland", None) and "residence_country" in answer["saved_fields"], message

    # After an assumption: a short "yes" confirms it, and a stated country replaces it.
    state = {}
    save("I study at Aalto University.", state, home_university="Aalto University")
    assert residence_of(save("What can you do?", state)) == ("Finland", "Aalto University")
    confirmed = save("Yes, that is right.", state, residence_country="Finland")
    assert residence_of(confirmed) == ("Finland", None)
    state = {}
    save("I study at Aalto University.", state, home_university="Aalto University")
    assert residence_of(save("No, I live in Nepal.", state, residence_country="Nepal")) == ("Nepal", None)
    # A stated country is never replaced by an assumption afterwards.
    assert residence_of(save("I am Nepalese and I study physics.", state, nationalities=["Nepal"], residence_country="Finland")) == ("Nepal", None)

    # A university name the model put in quotes is stored without them.
    assert save("I study at Lund University.", home_university='"Lund University"')["profile"]["home_university"] == "Lund University"


def test_picking_the_country_of_a_university():
    def place(name: str, country_code: str, kind: str = "education", other_names=()) -> dict:
        return {"display_name": name, "country_code": country_code, "type": kind, "display_name_alternatives": list(other_names)}

    pick = university_tools.pick_country_code
    # The hospital is no place of study. The two places of study are in one country.
    oulu = [place("Oulu University Hospital", "FI", "healthcare"), place("University of Oulu", "FI"), place("Oulu University of Applied Sciences", "FI")]
    assert pick("Oulu University", oulu) == "fi"
    # Two universities with the asked name in two countries: no country is picked.
    assert pick("University of Georgia", [place("University of Georgia", "US"), place("University of Georgia", "GE")]) is None
    # The exact name wins over a similar name in another country.
    assert pick("University of Georgia", [place("University of Georgia", "US"), place("Agricultural University of Georgia", "GE")]) == "us"
    # Another spelling that OpenAlex lists counts as the same name.
    assert pick("TU Delft", [place("Delft University of Technology", "NL", other_names=["TU Delft"]), place("Delft College", "US")]) == "nl"
    # No exact name, and the results are in two countries: no country is picked.
    assert pick("Northern University", [place("Great Northern University", "US"), place("Northern Arctic University", "RU")]) is None
    assert pick("Anything", [place("Some Company", "DE", "company")]) is None

    # When OpenAlex cannot be reached, nothing is assumed and no error leaves the tool.
    saved_api_base = openalex_tools.OPENALEX_API_BASE
    openalex_tools.OPENALEX_API_BASE = "http://127.0.0.1:9"
    try:
        assert university_tools.find_university_country("University of Oulu")["status"] == "error"
        tool_context = FakeToolContext()
        answer = save_student_profile(tool_context, home_university="University of Oulu")
    finally:
        openalex_tools.OPENALEX_API_BASE = saved_api_base
    assert answer["status"] == "success" and answer["profile"]["residence_country"] is None
    assert answer["missing_for_eligibility"] == ["nationality", "country of residence"]


def test_live_university_lookup():
    expected = {
        "University of Oulu": "Finland",
        "Oulu University": "Finland",
        "Tribhuvan University": "Nepal",
        "ETH Zurich": "Switzerland",
        "TU Delft": "Netherlands",
    }
    for university_name, country in expected.items():
        found = university_tools.find_university_country(university_name)
        print(f"  {university_name}: {found}")
        assert found == {"status": "success", "country": country}, (university_name, found)
    for university_name in ["Heidelberg University", "University of Georgia"]:
        found = university_tools.find_university_country(university_name)
        print(f"  {university_name}: {found}")
        assert found == {"status": "ambiguous"}, (university_name, found)
    assert university_tools.find_university_country("Zzqx Plorb Institute of Nothing")["status"] == "not_found"
    assert university_tools.find_university_country("   ")["status"] == "not_found"


if __name__ == "__main__":
    for test_function in [
        test_free_movement_countries_come_from_the_rules_file,
        test_saving_a_full_profile,
        test_profile_fills_up_over_several_calls,
        test_when_the_permit_matters,
        test_wrong_values_are_not_saved,
        test_a_kind_of_position_is_not_a_topic,
        test_placeholder_values_are_not_saved,
        test_reading_an_empty_profile,
        test_residence_is_assumed_from_the_university,
        test_no_university_or_a_stated_residence_means_no_lookup,
        test_a_residence_the_student_did_not_state_is_marked_as_assumed,
        test_picking_the_country_of_a_university,
        test_live_university_lookup,
    ]:
        print(test_function.__name__)
        test_function()
    print("All profile tool checks passed.")
