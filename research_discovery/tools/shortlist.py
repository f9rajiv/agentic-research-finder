"""The shortlist: the found results that the agents after Discovery work on.

Why this exists. Each later agent handles a limited number of results in one
go. Discovery may search more than once, and then it finds more than that. The
results beyond the limit used to end up in the report as "not checked".

Now code picks at most 10 programmes and 5 researchers per search, and only
those are passed on. Every result the report ranks is then fully checked. A
result that is not passed on keeps its number, and the report names it, so the
student can still ask about it.

How it works, in three steps:
1. Before Discovery starts, the list of search rounds is emptied.
2. Each search tool call adds one round: the numbers it found, best first.
3. After Discovery ends, code takes the best result of every round in turn
   until the limit is reached, and adds those numbers to the shortlist.

No model takes part in this. The choice is made by code from the search order.
"""

from google.adk.agents.callback_context import CallbackContext

PROGRAMME = "programme"
RESEARCHER = "researcher"

# Weak matches are "probably not what the student is looking for", so they are not
# passed on unless the student asks for one by number.
MATCHES_WORTH_ANALYSING = ("strong", "not_scored")

# How many results of one search go to the later agents. Every one of them costs the model
# writing time in three agents, so a small number keeps a search short. A good match beyond
# it is named in the report, and the student can ask for it by its number.
MAX_PROGRAMMES_PASSED_ON = 3
MAX_RESEARCHERS_PASSED_ON = 3
PASS_ON_LIMITS = {PROGRAMME: MAX_PROGRAMMES_PASSED_ON, RESEARCHER: MAX_RESEARCHERS_PASSED_ON}

# What the search tools found since Discovery started: one list of numbers per tool call.
SEARCH_ROUNDS_STATE_KEY = "search_rounds"
# The numbers that are passed on, such as ["1", "2", "R1"]. It grows with every search.
SHORTLIST_STATE_KEY = "shortlist"
# A search that could not run since Discovery started, as kind -> what went wrong.
SEARCH_PROBLEMS_STATE_KEY = "search_problems"


def read_search_rounds(state) -> dict:
    """Returns a copy of the stored search rounds, with an empty list for a kind that has none."""
    stored_rounds = state.get(SEARCH_ROUNDS_STATE_KEY) or {}
    return {kind: list(stored_rounds.get(kind, [])) for kind in PASS_ON_LIMITS}


def add_search_round(state, kind: str, numbers: list) -> None:
    """Stores what one search tool call found, best first. The two search tools call this."""
    search_rounds = read_search_rounds(state)
    search_rounds[kind].append([str(number) for number in numbers])
    state[SEARCH_ROUNDS_STATE_KEY] = search_rounds


def note_search_problem(state, kind: str, error_message: str) -> None:
    """Stores that a search could not run. The report then says so, and does not just show nothing."""
    search_problems = dict(state.get(SEARCH_PROBLEMS_STATE_KEY) or {})
    search_problems[kind] = error_message
    state[SEARCH_PROBLEMS_STATE_KEY] = search_problems


def take_turns(search_rounds: list, limit: int, already_listed: list) -> list:
    """Picks numbers up to the limit: the best of every round first, then the second best of every round.

    With one round this is simply its first results. With two rounds, for two
    different topics, both topics get a fair share instead of the first one
    filling the whole list.
    """
    picked = []
    longest_round = max((len(found_numbers) for found_numbers in search_rounds), default=0)
    for position in range(longest_round):
        for found_numbers in search_rounds:
            if position >= len(found_numbers) or len(picked) >= limit:
                continue
            number = found_numbers[position]
            if number not in already_listed and number not in picked:
                picked.append(number)
    return picked


def start_search_rounds(callback_context: CallbackContext) -> None:
    """Empties the search rounds and the noted search problems. ADK calls this before the Discovery agent runs."""
    callback_context.state[SEARCH_ROUNDS_STATE_KEY] = {kind: [] for kind in PASS_ON_LIMITS}
    callback_context.state[SEARCH_PROBLEMS_STATE_KEY] = {}
    return None


def update_shortlist(callback_context: CallbackContext) -> None:
    """Adds the best results of this search to the shortlist. ADK calls this after the Discovery agent has ended.

    A result that is on the shortlist already stays there and takes no place
    of the new search.
    """
    state = callback_context.state
    search_rounds = read_search_rounds(state)
    shortlist = list(state.get(SHORTLIST_STATE_KEY) or [])
    for kind, limit in PASS_ON_LIMITS.items():
        shortlist += take_turns(search_rounds[kind], limit, shortlist)
    state[SHORTLIST_STATE_KEY] = shortlist
    return None


def is_on_shortlist(state, number: str, match_strength: str | None = None) -> bool:
    """Says whether a found result is passed on to the agents after Discovery.

    Args:
        state: the session state.
        number: the number of the result, such as "3" or "R2".
        match_strength: for a programme, how well it matched the search. Leave
            it out for a researcher.

    When no shortlist is stored, the Discovery agent did not run in this
    session, so nothing was cut. Then every researcher and every good programme
    match counts, as it did before the shortlist existed.
    """
    shortlist = state.get(SHORTLIST_STATE_KEY)
    if shortlist is not None:
        return str(number) in shortlist
    return match_strength is None or match_strength in MATCHES_WORTH_ANALYSING
