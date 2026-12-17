"""The student profile. One tool saves what the student says about themselves in session state.

Every later agent reads the profile from session state through its own tools, so
all agents work from the same facts and the model never has to repeat them.
"""

import copy
from typing import Optional

from google.adk.tools import ToolContext

from research_discovery.tools.countries import find_country_name
from research_discovery.tools.eligibility_tools import find_free_movement_countries
from research_discovery.tools.search_tools import normalise_degree_level
from research_discovery.tools import university_tools

PROFILE_STATE_KEY = "student_profile"
# The universities already looked up in this conversation, as name -> country or None. Each is asked once.
UNIVERSITY_LOOKUP_STATE_KEY = "university_lookups"

STUDENT_PERMIT = "student_permit"
PERMANENT_RESIDENCE = "permanent_residence"
OTHER_PERMIT = "other_permit"

# The ways a student or a model may name a permit, mapped to the three kinds we tell apart.
PERMIT_ALIASES = {
    "student_permit": STUDENT_PERMIT,
    "student permit": STUDENT_PERMIT,
    "student residence permit": STUDENT_PERMIT,
    "residence permit for studies": STUDENT_PERMIT,
    "study permit": STUDENT_PERMIT,
    "student visa": STUDENT_PERMIT,
    "permanent_residence": PERMANENT_RESIDENCE,
    "permanent residence": PERMANENT_RESIDENCE,
    "permanent resident": PERMANENT_RESIDENCE,
    "permanent residence permit": PERMANENT_RESIDENCE,
    "other_permit": OTHER_PERMIT,
    "other permit": OTHER_PERMIT,
    "work permit": OTHER_PERMIT,
    "family permit": OTHER_PERMIT,
    "residence permit": OTHER_PERMIT,
}

MAX_FIELD_CHARACTERS = 120
MAX_UNIVERSITY_CHARACTERS = 150
MAX_INTERESTS_CHARACTERS = 600
MAX_SKILLS_CHARACTERS = 800

EMPTY_PROFILE = {
    "nationalities": [],
    "residence_country": None,
    # The university the country of residence was taken from, when the student did not state where they live.
    "residence_assumed_from": None,
    "permit_type": None,
    "home_university": None,
    "degree_level": None,
    "field": None,
    "interests": None,
    "skills_and_projects": None,
    "target_countries": [],
}


def read_profile(state) -> dict:
    """Returns the stored profile with every field present. Other tools use this."""
    return {**copy.deepcopy(EMPTY_PROFILE), **state.get(PROFILE_STATE_KEY, {})}


def check_countries(values: list) -> dict:
    """Turns a list of country names into the spelling of the table. Unknown names are reported."""
    known_names = []
    unknown_values = []
    for value in values:
        country_name = find_country_name(value)
        if country_name is None:
            unknown_values.append(value)
        elif country_name not in known_names:
            known_names.append(country_name)
    return {"known": known_names, "unknown": unknown_values}


def describe_unknown_countries(unknown_values: list) -> str:
    """The message for values that are not country names."""
    return (
        f"Not a country name: {unknown_values}. Use the English name of the country, "
        "for example 'India' and not 'Indian'."
    )


def check_text(value, max_characters: int) -> str | None:
    """Returns the trimmed text, or None when it is empty or far too long."""
    if not isinstance(value, str) or len(value) > max_characters:
        return None
    return value.strip().strip("\"'").strip() or None


# Values a model sometimes sends for "nothing". They are treated as not given.
PLACEHOLDER_VALUES = {"", "none", "null", "n/a", "na", "unknown", "not stated", "not specified"}


# Words that name a kind of position or a wish, not a field or a research topic.
WORDS_THAT_ARE_NO_TOPIC = {
    "a", "an", "any", "some", "the", "for", "me", "my", "in", "and", "or", "of", "to", "good", "best", "new",
    "internship", "internships", "intern", "position", "positions", "job", "jobs", "work", "placement", "placements",
    "research", "summer", "winter", "opportunity", "opportunities", "programme", "programmes", "program", "programs",
    "project", "projects", "phd", "doctoral", "master", "masters", "bachelor", "thesis", "student", "students",
    "group", "groups", "lab", "labs", "professor", "professors", "researcher", "researchers", "supervisor",
    "study", "studies", "abroad", "europe", "paid", "funded", "find", "search", "looking",
}


def names_a_topic(text: str) -> bool:
    """Says whether a text names a field or a topic, and not only a kind of position.

    "machine learning internships" names a topic. "internships" or "a summer
    research position" does not, so it gives a search nothing to look for.
    """
    words = [word.strip(".,;:!?'\"()").lower() for word in text.split()]
    return any(word and word not in WORDS_THAT_ARE_NO_TOPIC for word in words)


def drop_placeholder(value):
    """Returns None for a value that only says "nothing", so it is never saved as a fact."""
    if isinstance(value, str):
        return None if value.strip().lower() in PLACEHOLDER_VALUES else value
    if isinstance(value, list):
        kept_items = [item for item in value if drop_placeholder(item) is not None]
        return kept_items or None
    return value


def needs_permit_type(profile: dict) -> bool:
    """Says whether the student's permit matters for the eligibility check.

    It matters when the student lives in a country that is not their own and is
    not covered by free movement. A citizen needs no permit at home, and an EU
    citizen needs none in another free-movement country.
    """
    nationalities = profile["nationalities"]
    residence_country = profile["residence_country"]
    if not nationalities or residence_country is None:
        return False
    if residence_country in nationalities:
        return False
    free_movement_countries = find_free_movement_countries()
    is_free_mover = any(nationality in free_movement_countries for nationality in nationalities)
    return not (is_free_mover and residence_country in free_movement_countries)


def find_missing_for_search(profile: dict) -> list[str]:
    """Names what the search still needs. A field or an interest is enough to search."""
    if profile["field"] is None and profile["interests"] is None:
        return ["field of study or research interests"]
    return []


def find_missing_for_eligibility(profile: dict) -> list[str]:
    """Names what the eligibility check still needs."""
    missing = []
    if not profile["nationalities"]:
        missing.append("nationality")
    if profile["residence_country"] is None:
        missing.append("country of residence")
    if needs_permit_type(profile) and profile["permit_type"] is None:
        missing.append("type of residence permit in the country of residence")
    return missing


# What residence_assumed_from holds when the country was not taken from a university but read
# between the lines of the student's message, as in "I study computer science in Germany".
ASSUMED_FROM_MESSAGE = "your message"

# A student who says where they live uses one of these. They are matched as parts of the text,
# so "resid" covers "resident", "residence" and "reside".
RESIDENCE_WORDS = (
    "live", "living", "based", "resid", "stay", "moved", "located", "my home",
    "i am in ", "i'm in ", "im in ", "currently in ",
)
# A reply this short that names the country answers the question "where do you live?".
MAX_WORDS_OF_A_SHORT_ANSWER = 8


def read_student_message(tool_context) -> str | None:
    """Returns the text of the student's latest message, or None when the tool was called without one.

    ADK hands the message to every tool call. A check that calls the tool
    directly has none, and then every value counts as stated.
    """
    content = getattr(tool_context, "user_content", None)
    if content is None:
        return None
    return " ".join(part.text for part in (content.parts or []) if getattr(part, "text", None))


def student_stated_residence(message: str | None, country_name: str, profile: dict) -> bool:
    """Says whether the student's own message states that they live in this country.

    Why: the model sometimes fills in a country of residence that the student
    never gave, for example Finland for "I am Finnish", or Germany for "I study
    in Germany". Such a value may be right, but it is an assumption, and the
    student must be told so.
    """
    if message is None:
        return True
    text = message.lower()
    if any(residence_word in text for residence_word in RESIDENCE_WORDS):
        return True
    is_short_answer = len(text.split()) <= MAX_WORDS_OF_A_SHORT_ANSWER
    names_the_country = country_name.lower() in text
    # "Yes, that is right" after the system said what it assumed confirms the assumption.
    confirms_the_assumption = profile["residence_assumed_from"] is not None and profile["residence_country"] == country_name
    return is_short_answer and (names_the_country or confirms_the_assumption)


def find_country_of_university(state, university_name: str) -> str | None:
    """Returns the country of a university, or None when it is not known. Each name is looked up once."""
    lookups = dict(state.get(UNIVERSITY_LOOKUP_STATE_KEY) or {})
    if university_name not in lookups:
        found = university_tools.find_university_country(university_name)
        lookups[university_name] = found.get("country") if found["status"] == university_tools.FOUND else None
        state[UNIVERSITY_LOOKUP_STATE_KEY] = lookups
    return lookups[university_name]


def assume_residence(profile: dict, state, residence_was_stated: bool, read_between_the_lines: str | None) -> None:
    """Fills in the country of residence when the student did not state it, and marks it as assumed.

    Why: a student who says "I study at the University of Oulu" most often
    lives in Finland, and asking for it feels like asking for the obvious.
    The assumption is marked in the profile, so every place that shows the
    profile says it is an assumption and asks the student to correct it.

    Where the country comes from, best source first:
    1. The country of the student's university, looked up in OpenAlex. That is a fact.
    2. read_between_the_lines: a country the model took from the message
       although the student did not say they live there.

    What the student says always wins. A stated country of residence removes
    the assumption, and it is never replaced by one.
    """
    if residence_was_stated:
        profile["residence_assumed_from"] = None
        return
    residence_is_open = profile["residence_country"] is None or profile["residence_assumed_from"] is not None
    if not residence_is_open:
        return

    university_name = profile["home_university"]
    if university_name and profile["residence_assumed_from"] == university_name:
        return
    country_of_university = find_country_of_university(state, university_name) if university_name else None
    if country_of_university:
        profile["residence_country"] = country_of_university
        profile["residence_assumed_from"] = university_name
    elif read_between_the_lines:
        profile["residence_country"] = read_between_the_lines
        profile["residence_assumed_from"] = ASSUMED_FROM_MESSAGE
    elif profile["residence_assumed_from"] not in (None, ASSUMED_FROM_MESSAGE):
        # The student changed university and the new one is not found: the old assumption no longer holds.
        profile["residence_country"] = None
        profile["residence_assumed_from"] = None


def save_student_profile(
    tool_context: ToolContext,
    nationalities: Optional[list[str]] = None,
    residence_country: Optional[str] = None,
    permit_type: Optional[str] = None,
    home_university: Optional[str] = None,
    degree_level: Optional[str] = None,
    field: Optional[str] = None,
    interests: Optional[str] = None,
    skills_and_projects: Optional[str] = None,
    target_countries: Optional[list[str]] = None,
) -> dict:
    """Saves what the student has said about themselves. The other agents work from this profile.

    Call it whenever the student states something about themselves. Pass only
    what the student actually said, and leave every other argument out. Never
    guess a value. For example, "I am a Finnish student" states a nationality
    and does not say where the student lives.
    A later call adds to the profile. A field you pass again replaces the old value.

    Args:
        nationalities: The countries the student is a citizen of, as English country
            names, for example ["Nepal"]. Use the country, not the adjective:
            "India", not "Indian".
        residence_country: The country the student lives in now, as an English country name.
        permit_type: The student's residence permit in the country of residence:
            "student_permit", "permanent_residence" or "other_permit". Pass it only
            when the student named their permit, visa or residence card in their own
            words. Being a student in a country does not tell you which permit they
            hold, so "I study in Finland" is not a reason to pass student_permit.
            When it is needed and was not stated, the tool lists it as missing and
            you ask the student.
        home_university: The university the student is enrolled at now, for example
            "University of Oulu". Many programmes are open only to students of
            certain universities.
        degree_level: "bachelor", "master" or "doctoral".
        field: The field of study, for example "astronomy".
        interests: The research topics the student wants to work on, in their own words.
        skills_and_projects: Skills, courses and projects the student mentioned.
        target_countries: Countries the student wants to go to, as English country
            names. Leave it out when the student named none.

    Returns:
        A dict with "status": "success" and:
        - profile: the whole stored profile after this call. When the student did not
          say where they live, residence_country may hold an assumed country, and
          residence_assumed_from then says where it was taken from: the name of
          their university, or "your message". The tool does this itself. You still
          pass only what the student said.
        - saved_fields: the fields this call saved.
        - problems: values that were not saved, each with field and reason. Correct
          them and call the tool again with only those fields.
        - missing_for_search: what is still needed before programmes can be searched.
        - missing_for_eligibility: what is still needed before eligibility can be
          checked. Ask the student for these. Do not fill them in yourself.
    """
    profile = read_profile(tool_context.state)
    saved_fields = []
    problems = []
    nationalities = drop_placeholder(nationalities)
    residence_country = drop_placeholder(residence_country)
    permit_type = drop_placeholder(permit_type)
    home_university = drop_placeholder(home_university)
    degree_level = drop_placeholder(degree_level)
    field = drop_placeholder(field)
    interests = drop_placeholder(interests)
    skills_and_projects = drop_placeholder(skills_and_projects)
    target_countries = drop_placeholder(target_countries)

    if nationalities is not None:
        checked = check_countries(nationalities)
        if checked["unknown"] or not checked["known"]:
            problems.append({"field": "nationalities", "reason": describe_unknown_countries(checked["unknown"] or nationalities)})
        else:
            profile["nationalities"] = checked["known"]
            saved_fields.append("nationalities")

    # A country the model passed although the student's message does not say they live there.
    read_between_the_lines = None
    if residence_country is not None:
        country_name = find_country_name(residence_country)
        if country_name is None:
            problems.append({"field": "residence_country", "reason": describe_unknown_countries([residence_country])})
        elif student_stated_residence(read_student_message(tool_context), country_name, profile):
            profile["residence_country"] = country_name
            saved_fields.append("residence_country")
        else:
            read_between_the_lines = country_name

    if permit_type is not None:
        known_permit = PERMIT_ALIASES.get(str(permit_type).strip().lower())
        if known_permit is None:
            problems.append({
                "field": "permit_type",
                "reason": "permit_type must be student_permit, permanent_residence or other_permit.",
            })
        else:
            profile["permit_type"] = known_permit
            saved_fields.append("permit_type")

    if degree_level is not None:
        known_level = normalise_degree_level(str(degree_level))
        if known_level is None:
            problems.append({"field": "degree_level", "reason": "degree_level must be bachelor, master or doctoral."})
        else:
            profile["degree_level"] = known_level
            saved_fields.append("degree_level")

    text_fields = [
        ("home_university", home_university, MAX_UNIVERSITY_CHARACTERS),
        ("field", field, MAX_FIELD_CHARACTERS),
        ("interests", interests, MAX_INTERESTS_CHARACTERS),
        ("skills_and_projects", skills_and_projects, MAX_SKILLS_CHARACTERS),
    ]
    for field_name, value, max_characters in text_fields:
        if value is None:
            continue
        checked_text = check_text(value, max_characters)
        if checked_text is None:
            problems.append({"field": field_name, "reason": f"Must be a text of at most {max_characters} characters."})
        elif field_name in ("field", "interests") and not names_a_topic(checked_text):
            problems.append({
                "field": field_name,
                "reason": f"'{checked_text}' names a kind of position, not a field or a research topic. It was not saved.",
            })
        else:
            profile[field_name] = checked_text
            saved_fields.append(field_name)

    if target_countries is not None:
        checked = check_countries(target_countries)
        if checked["unknown"]:
            problems.append({"field": "target_countries", "reason": describe_unknown_countries(checked["unknown"])})
        else:
            profile["target_countries"] = checked["known"]
            saved_fields.append("target_countries")

    assume_residence(profile, tool_context.state, "residence_country" in saved_fields, read_between_the_lines)
    tool_context.state[PROFILE_STATE_KEY] = profile
    return {
        "status": "success",
        "profile": profile,
        "saved_fields": saved_fields,
        "problems": problems,
        "missing_for_search": find_missing_for_search(profile),
        "missing_for_eligibility": find_missing_for_eligibility(profile),
    }
