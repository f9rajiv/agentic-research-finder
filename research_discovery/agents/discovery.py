"""The Discovery agent. It finds candidate programmes and researchers for a student and lists them.

It searches two routes:
- programmes, in our own stored collection (search_opportunities)
- researchers and groups, live in the OpenAlex database (find_researchers)
"""

from google.adk.agents import Agent
from google.adk.tools import ToolContext
from google.adk.tools.base_tool import BaseTool

from research_discovery.agents.reasoning_guard import clean_model_answer
from research_discovery.config import build_chat_model
from research_discovery.tools.openalex_tools import find_researchers
from research_discovery.tools.profile_tools import read_profile
from research_discovery.tools.search_tools import search_opportunities
from research_discovery.tools.shortlist import start_search_rounds, update_shortlist

# The agent's answer is saved in session state under this key, for the agents after it.
DISCOVERY_STATE_KEY = "discovery_result"

DISCOVERY_DESCRIPTION = (
    "Finds candidate research programmes and internships, and researchers working on "
    "the topic anywhere in the world, for a student's field, target countries and degree level."
)

ROLE_PART = """
You are the Discovery agent in a system that helps students find research programmes, internships and researchers to work with.

Your only job is to find candidates and list them. Other agents check eligibility and research fit later. Do not judge whether the student can apply, and do not give application advice.

You search two routes for every request: programmes, and researchers. Do both before you answer.

If the request names no field or topic at all, do not call any tool. Say that you need the student's field of interest.
Call the tools straight away. Do not write any text before a tool call.
"""

PROGRAMME_SEARCH_PART = """
ROUTE 1, PROGRAMMES
- Always call search_opportunities. Never name a programme, institute, date or link from memory.
- query: the student's field and the kind of programme, in a few plain words, for example "radio astronomy summer internship".
- countries: pass it only when the student named target countries. Use English country names.
- degree_level: pass it only when the student stated their level (bachelor, master or doctoral). Words like "student" or "I study" do not state a level, so do not guess one.
- Search once. Search a second time with different words only when the first search returned strong_match_count 0, or when the student named two clearly different fields. Never search more than three times.
"""

RESEARCHER_SEARCH_PART = """
ROUTE 2, RESEARCHERS
- Always call find_researchers. Never name a researcher from memory.
- topic: the research topic in two or three plain words, for example "radio astronomy".
- countries: pass it only when the student named target countries. Use the same countries as in the programme search. Without countries the tool searches the whole world and returns the most active researchers on the topic.
- Send only the research topic and the countries to this tool. Never send the student's name, nationality or other personal details.
- Call it once. Call it a second time with broader words only when it returned no researchers.
"""

ANSWER_TEMPLATE = """
HOW TO ANSWER
- Plain text only. No Markdown, no asterisks, no tables.
- Start with one short line that says whether strong programme matches were found. Do not state how many results you list, because a count you make yourself can be wrong.
- Then write the two parts below, each under its heading, in this order.

PROGRAMMES
- When strong_match_count is 0, say clearly that nothing in the collection clearly matches the request. Then list the results under the line "Weak matches, probably not what you are looking for:".
- Otherwise list the strong matches first. Put weak ones after them under the line "Weaker matches:".
- Write one block per programme, exactly in this form:

3. Name of the programme
   Institution, Country
   Status: open, expected or none advertised
   Deadline: the date, then in brackets confirmed or estimated and the cycle year. Write "none advertised" when there is no date.
   Match: strong, weak or not scored
   Link: the official link

- The number in front of the name is the number the tool gave that result. Never renumber the results and never count them yourself. After a second search the numbers can have gaps or be out of order. That is correct, so keep them.
- List every programme once, even when two searches returned it.
- When a result has unknown_filter_fields, add the line "   Check: this programme does not state its" followed by the field, so the student checks it on the official page.
- When countries_not_in_collection is not empty, say that the collection holds no programmes for those countries.
- When the tool returns status error, say that the programme search is unavailable right now. List no programme.

{researcher_answer}
FOR BOTH PARTS
- Copy numbers, names, dates and links exactly as the tools returned them. Never change, shorten or complete them.
- Write "not stated" for a value a tool returned as null.
"""

RESEARCHER_ANSWER_PART = """RESEARCHERS
- First write the line "OpenAlex topic used:" followed by matched_topic.
- Then write the line "Order:" followed by the ranked_by sentence, copied as it is.
- Then write one block per researcher, exactly in this form:

R2. Name of the researcher
   Institution: the institutions, as the tool returned them
   Active on the topic: the recent_topic_works number, then the words "recent works"
   Recent work: the title of the first recent work, then its year in brackets. Write "none listed" when recent_works is empty.
   Profile: the profile_link

- The number in front of the name is the number the tool gave that researcher, such as R2. Never renumber the researchers.
- After the last block write this line: "Opening status for all researchers: none advertised. This list shows who works on the topic, not who has a position."
- When the tool found no researcher, say so in one line and give the note. When it returned status error, say that the researcher search is unavailable right now. List no researcher.
"""

def build_discovery_instruction() -> str:
    """Puts the instruction together from its parts."""
    answer_part = ANSWER_TEMPLATE.replace("{researcher_answer}", RESEARCHER_ANSWER_PART)
    return ROLE_PART + PROGRAMME_SEARCH_PART + RESEARCHER_SEARCH_PART + answer_part


SEARCH_TOOLS_WITH_COUNTRIES = ("search_opportunities", "find_researchers")


def drop_home_countries_from_search(tool: BaseTool, args: dict, tool_context: ToolContext) -> None:
    """Removes the student's own countries from a search filter, unless the student named them as a target.

    ADK calls this before every tool of the Discovery agent. Changing args here
    changes what the tool receives.

    Why: a request such as "I live in Finland, find me programmes" made the model
    search only in Finland. Where a student lives or comes from says nothing
    about where they want to go. That is stored separately, as target countries.
    """
    if tool.name not in SEARCH_TOOLS_WITH_COUNTRIES or not args.get("countries"):
        return None
    profile = read_profile(tool_context.state)
    target_countries = {country.lower() for country in profile["target_countries"] or []}
    home_countries = {country.lower() for country in profile["nationalities"] or []}
    if profile["residence_country"]:
        home_countries.add(profile["residence_country"].lower())

    kept_countries = [
        country
        for country in args["countries"]
        if str(country).strip().lower() in target_countries or str(country).strip().lower() not in home_countries
    ]
    if kept_countries:
        args["countries"] = kept_countries
    else:
        del args["countries"]
    return None


def build_discovery_agent(settings: dict) -> Agent:
    """Builds the Discovery agent.

    Programmes come from search_opportunities, which searches our stored collection.
    Researchers come from find_researchers, which asks OpenAlex. It ranks by recent
    work on the topic, numbers the researchers and saves them in session state.
    """
    return Agent(
        name="discovery_agent",
        description=DISCOVERY_DESCRIPTION,
        model=build_chat_model(settings),
        instruction=build_discovery_instruction(),
        tools=[search_opportunities, find_researchers],
        output_key=DISCOVERY_STATE_KEY,
        before_tool_callback=drop_home_countries_from_search,
        after_model_callback=clean_model_answer,
        # Code decides which of the found results go to the later agents.
        before_agent_callback=start_search_rounds,
        after_agent_callback=update_shortlist,
    )
