"""The output rules: code checks every answer just before the student sees it.

Most of what the student reads is built by code from stored data. Some answers
are written by a model that was told to copy a link, a date or the "not legal
advice" sentence. These three rules check that it did, and repair the answer
when it did not.

1. Links. A link may be shown only when it is stored: in the data files, in
   session state, or in the student's own message. Any other link is taken out.
2. Date labels. A stored deadline that is shown must be shown with its label,
   confirmed or estimated, at least once. Otherwise a note with the label is added.
3. Legal note. An answer about eligibility must hold the "not legal advice"
   sentence. Otherwise it is added.

No model takes part. The rules never add a fact that is not stored.
"""

import re

from research_discovery.rag.ingestion import load_opportunities
from research_discovery.tools.eligibility_tools import load_rules_data

# What the last output check changed, for the demo and for the tests.
OUTPUT_CHECK_STATE_KEY = "output_check"

LINK = re.compile(r"https?://[^\s<>\"')\]]+")
LINK_END_CHARACTERS = ".,;:!?"
REMOVED_LINK_TEXT = "[link removed: it is not in the stored data]"

DEADLINE_LABELS = ("confirmed", "estimated")
# Words that show an answer says something about whether the student may apply.
ELIGIBILITY_WORDS = re.compile(r"\beligible\b|\beligibility:|permit is needed|official rules for", re.IGNORECASE)
LEGAL_NOTE_WORDS = "not legal advice"


def clean_link(link: str) -> str:
    """Cuts sentence punctuation and a closing slash off a link, so two spellings of one link compare equal."""
    return link.rstrip(LINK_END_CHARACTERS).rstrip("/")


def collect_texts(value) -> list:
    """Returns every text inside a nested value of dicts and lists."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in collect_texts(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in collect_texts(item)]
    return []


def find_links(value) -> set:
    """Returns every link found in the texts of a value, cleaned."""
    return {clean_link(link) for text in collect_texts(value) for link in LINK.findall(text)}


def collect_known_links(state, student_message: str) -> set:
    """Collects the links that may be shown: stored in the data files, in session state or written by the student."""
    known_links = find_links(load_opportunities()) | find_links(load_rules_data())
    # ADK's state object gives its content as a dict through to_dict. A plain dict is used as it is.
    stored_values = state.to_dict() if hasattr(state, "to_dict") else state
    known_links |= find_links(stored_values)
    return known_links | find_links(student_message)


def remove_unknown_links(text: str, known_links: set) -> dict:
    """Takes every link out of a text that is not a known link. Returns the text and the removed links."""
    removed_links = []

    def check_link(match: re.Match) -> str:
        link = match.group(0)
        if clean_link(link) in known_links:
            return link
        removed_links.append(clean_link(link))
        # Punctuation after the link belongs to the sentence, so it is kept.
        return REMOVED_LINK_TEXT + link[len(link.rstrip(LINK_END_CHARACTERS)):]

    return {"text": LINK.sub(check_link, text), "removed_links": removed_links}


def find_stored_deadlines(state) -> dict:
    """Returns the deadlines of the found programmes, as date -> the labels stored for that date."""
    stored_deadlines = {}
    for detail in (state.get("opportunity_details") or {}).values():
        deadline = detail.get("application_deadline")
        label = detail.get("deadline_status")
        if deadline and label in DEADLINE_LABELS:
            stored_deadlines.setdefault(deadline, set()).add(label)
    return stored_deadlines


def find_unlabelled_deadlines(text: str, state) -> dict:
    """Finds stored deadlines that the text shows without ever giving their label. Returns date -> labels."""
    unlabelled = {}
    for deadline, labels in find_stored_deadlines(state).items():
        if deadline not in text:
            continue
        shown_with_label = re.search(re.escape(deadline) + r"\s*\((" + "|".join(DEADLINE_LABELS) + ")", text)
        if not shown_with_label:
            unlabelled[deadline] = labels
    return unlabelled


def build_date_note(unlabelled_deadlines: dict) -> str:
    """Writes the note that gives the label of each date, from stored data."""
    parts = [
        f"{deadline} is {' or '.join(sorted(labels))}"
        for deadline, labels in sorted(unlabelled_deadlines.items())
    ]
    return "Date labels from the stored data: " + "; ".join(parts) + ". An estimated date is the date of the last round."


def needs_legal_note(text: str) -> bool:
    """An answer that speaks about eligibility and does not hold the "not legal advice" sentence."""
    return bool(ELIGIBILITY_WORDS.search(text)) and LEGAL_NOTE_WORDS not in text.lower()


def apply_output_rules(text: str, state, student_message: str = "") -> dict:
    """Applies the three rules to one answer.

    Returns a dict with "text", the answer the student may see, and "changes",
    what the rules had to repair. An answer that keeps the rules comes back
    unchanged, with all changes empty.
    """
    checked = remove_unknown_links(text, collect_known_links(state, student_message))
    checked_text = checked["text"]

    notes = []
    unlabelled_deadlines = find_unlabelled_deadlines(checked_text, state)
    if unlabelled_deadlines:
        notes.append(build_date_note(unlabelled_deadlines))
    legal_note_added = needs_legal_note(checked_text)
    if legal_note_added:
        notes.append(load_rules_data()["disclaimer"])
    if notes:
        checked_text = checked_text.rstrip() + "\n\n" + "\n".join(notes)

    return {
        "text": checked_text,
        "changes": {
            "removed_links": checked["removed_links"],
            "date_labels_added": sorted(unlabelled_deadlines),
            "legal_note_added": legal_note_added,
        },
    }
