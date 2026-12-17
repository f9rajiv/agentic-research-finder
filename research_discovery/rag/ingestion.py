"""Fills the vector store from opportunities.json.

One programme becomes one record: a text that says what the programme is about,
the vector of that text, and a little metadata for filtering.

Running it again is safe and cheap. Only new or changed programmes are embedded,
and programmes that left the file are removed from the store.
"""

import hashlib
import json
from pathlib import Path

from research_discovery.rag.embeddings import embed_texts
from research_discovery.rag.vector_store import (
    CHROMA_FOLDER,
    DATA_FOLDER,
    UNKNOWN_VALUE,
    count_records,
    delete_records,
    get_stored_metadata,
    open_collection,
    read_index_info,
    reset_collection,
    save_records,
    write_index_info,
)

OPPORTUNITIES_FILE = DATA_FOLDER / "opportunities.json"

# The fields that describe what a programme is about, with the label used in the text.
# Dates, funding and links are left out on purpose. They do not carry meaning for a search.
TEXT_FIELDS = [
    ("Name", "name"),
    ("Institution", "university"),
    ("Country", "country"),
    ("Topic", "topic"),
    ("Research group", "research_group"),
    ("Professor", "professor"),
    ("Recent work", "recent_work"),
    ("Group members", "group_members"),
    ("Required skills", "required_skills"),
    ("Degree level", "degree_level"),
    ("Notes", "notes"),
]


def load_opportunities(opportunities_file: Path = OPPORTUNITIES_FILE) -> list[dict]:
    """Reads the list of programmes from the JSON file."""
    with open(opportunities_file, encoding="utf-8") as file:
        return json.load(file)


def format_value(value) -> str:
    """Turns one field value into text. A list becomes its items joined with '; '."""
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    return str(value)


def build_entry_text(entry: dict) -> str:
    """Builds the text that gets embedded, one labelled line per filled field."""
    lines = []
    for label, field_name in TEXT_FIELDS:
        value = entry.get(field_name)
        if value in (None, "", []):
            continue
        lines.append(f"{label}: {format_value(value)}")
    return "\n".join(lines)


def build_entry_metadata(entry: dict) -> dict:
    """Builds the small metadata used to filter a search by country or degree level."""
    return {
        "country": entry.get("country") or UNKNOWN_VALUE,
        "degree_level": entry.get("degree_level") or [UNKNOWN_VALUE],
    }


def compute_content_hash(text: str, metadata: dict) -> str:
    """Returns a fingerprint of a record. It changes when the text or metadata changes."""
    content = text + "\n" + json.dumps(metadata, sort_keys=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_record_drafts(entries: list[dict]) -> list[dict]:
    """Turns every programme into a record that still lacks its vector."""
    drafts = []
    for entry in entries:
        text = build_entry_text(entry)
        metadata = build_entry_metadata(entry)
        metadata["content_hash"] = compute_content_hash(text, metadata)
        drafts.append({"id": entry["id"], "text": text, "metadata": metadata})
    return drafts


def sort_drafts_by_change(drafts: list[dict], stored_metadata: dict) -> dict:
    """Compares the drafts with what is stored and sorts them into groups."""
    new_drafts = []
    changed_drafts = []
    unchanged_count = 0

    for draft in drafts:
        stored = stored_metadata.get(draft["id"])
        if stored is None:
            new_drafts.append(draft)
        elif stored.get("content_hash") != draft["metadata"]["content_hash"]:
            changed_drafts.append(draft)
        else:
            unchanged_count += 1

    draft_ids = {draft["id"] for draft in drafts}
    removed_ids = [record_id for record_id in stored_metadata if record_id not in draft_ids]

    return {
        "new_drafts": new_drafts,
        "changed_drafts": changed_drafts,
        "unchanged_count": unchanged_count,
        "removed_ids": removed_ids,
    }


def made_by_other_model(collection, embedding_model: str) -> bool:
    """Says whether the stored vectors were made by a different embedding model."""
    stored_model = read_index_info(collection).get("embedding_model")
    return stored_model is not None and stored_model != embedding_model


def ingest_opportunities(
    settings: dict,
    storage_folder: Path = CHROMA_FOLDER,
    opportunities_file: Path = OPPORTUNITIES_FILE,
) -> dict:
    """Brings the vector store in line with opportunities.json.

    Returns a dict with status and the counts of added, updated, unchanged
    and removed records. On failure it returns status "error" with an
    error_message, and the store keeps what it had.
    """
    if settings["embedding_model"] is None:
        return {"status": "error", "error_message": "EMBEDDING_MODEL is not set"}

    collection = open_collection(storage_folder)
    rebuilt = made_by_other_model(collection, settings["embedding_model"])
    if rebuilt:
        collection = reset_collection(storage_folder)

    drafts = build_record_drafts(load_opportunities(opportunities_file))
    groups = sort_drafts_by_change(drafts, get_stored_metadata(collection))
    drafts_to_embed = groups["new_drafts"] + groups["changed_drafts"]

    if drafts_to_embed:
        embedding_result = embed_texts([draft["text"] for draft in drafts_to_embed], settings)
        if embedding_result["status"] != "success":
            return embedding_result

        records = [
            {**draft, "vector": vector}
            for draft, vector in zip(drafts_to_embed, embedding_result["vectors"])
        ]
        write_index_info(collection, embedding_result["model"], embedding_result["dimension"])
        save_result = save_records(collection, records)
        if save_result["status"] != "success":
            return save_result

    delete_records(collection, groups["removed_ids"])

    return {
        "status": "success",
        "added": len(groups["new_drafts"]),
        "updated": len(groups["changed_drafts"]),
        "unchanged": groups["unchanged_count"],
        "removed": len(groups["removed_ids"]),
        "total": count_records(collection),
        "rebuilt_for_new_model": rebuilt,
    }
