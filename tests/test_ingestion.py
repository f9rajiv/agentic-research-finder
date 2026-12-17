"""Checks for ingestion. They use a temporary folder and a small copy of the data,
so the real index is never touched. The embedding model is called (VPN needed).

Run it from the project folder:

    python -m tests.test_ingestion
"""

import json
import tempfile
from pathlib import Path

from research_discovery.config import load_settings
from research_discovery.rag.ingestion import (
    build_entry_metadata,
    build_entry_text,
    compute_content_hash,
    ingest_opportunities,
    load_opportunities,
)
from research_discovery.rag.vector_store import (
    get_stored_metadata,
    open_collection,
    read_index_info,
    write_index_info,
)

SAMPLE_SIZE = 4


def write_entries(opportunities_file: Path, entries: list[dict]) -> None:
    """Writes a list of programmes to a JSON file."""
    with open(opportunities_file, "w", encoding="utf-8") as file:
        json.dump(entries, file)


def test_entry_text():
    entry = {
        "id": "sample",
        "name": "Sample Programme",
        "university": "Sample Institute",
        "country": None,
        "topic": "Radio astronomy",
        "required_skills": ["Python", "Physics"],
        "degree_level": [],
        "notes": "",
        "application_deadline": "2027-01-31",
        "official_link": "https://example.org",
    }
    text = build_entry_text(entry)
    print("  " + text.replace("\n", "\n  "))
    assert text == (
        "Name: Sample Programme\n"
        "Institution: Sample Institute\n"
        "Topic: Radio astronomy\n"
        "Required skills: Python; Physics"
    )
    assert build_entry_metadata(entry) == {"country": "unknown", "degree_level": ["unknown"]}


def test_content_hash():
    metadata = {"country": "Finland", "degree_level": ["master"]}
    first_hash = compute_content_hash("some text", metadata)
    assert first_hash == compute_content_hash("some text", dict(metadata))
    assert first_hash != compute_content_hash("some other text", metadata)
    assert first_hash != compute_content_hash("some text", {**metadata, "country": "Sweden"})


def test_first_run_adds_everything(settings, storage_folder, opportunities_file):
    result = ingest_opportunities(settings, storage_folder, opportunities_file)
    print(f"  {result}")
    assert result["status"] == "success", result
    assert (result["added"], result["updated"], result["unchanged"], result["removed"]) == (SAMPLE_SIZE, 0, 0, 0)
    assert result["total"] == SAMPLE_SIZE
    assert read_index_info(open_collection(storage_folder)) == {
        "embedding_model": settings["embedding_model"],
        "dimension": 1024,
    }


def test_second_run_changes_nothing(settings, storage_folder, opportunities_file):
    # A server that cannot be reached proves that an unchanged run embeds nothing.
    settings_with_dead_server = {**settings, "api_base": "http://127.0.0.1:9"}
    result = ingest_opportunities(settings_with_dead_server, storage_folder, opportunities_file)
    print(f"  {result}")
    assert result["status"] == "success", result
    assert (result["added"], result["updated"], result["unchanged"], result["removed"]) == (0, 0, SAMPLE_SIZE, 0)


def test_changed_and_removed_entries(settings, storage_folder, opportunities_file, entries):
    changed_entries = [dict(entry) for entry in entries[:-1]]
    changed_entries[0]["topic"] = changed_entries[0]["topic"] + " Now also quantum computing."
    write_entries(opportunities_file, changed_entries)

    result = ingest_opportunities(settings, storage_folder, opportunities_file)
    print(f"  {result}")
    assert (result["added"], result["updated"], result["unchanged"], result["removed"]) == (0, 1, SAMPLE_SIZE - 2, 1)
    stored_ids = sorted(get_stored_metadata(open_collection(storage_folder)))
    assert stored_ids == sorted(entry["id"] for entry in changed_entries)


def test_failed_embedding_keeps_the_store(settings, storage_folder, opportunities_file, entries):
    write_entries(opportunities_file, entries)
    settings_with_dead_server = {**settings, "api_base": "http://127.0.0.1:9"}
    result = ingest_opportunities(settings_with_dead_server, storage_folder, opportunities_file)
    print(f"  {result}")
    assert result["status"] == "error"
    assert len(get_stored_metadata(open_collection(storage_folder))) == SAMPLE_SIZE - 1


def test_other_model_rebuilds_everything(settings, storage_folder, opportunities_file):
    write_index_info(open_collection(storage_folder), "an-older-embedding-model", 1024)
    result = ingest_opportunities(settings, storage_folder, opportunities_file)
    print(f"  {result}")
    assert result["rebuilt_for_new_model"] is True
    assert (result["added"], result["total"]) == (SAMPLE_SIZE, SAMPLE_SIZE)


if __name__ == "__main__":
    print("test_entry_text")
    test_entry_text()
    test_content_hash()

    loaded_settings = load_settings()
    sample_entries = load_opportunities()[:SAMPLE_SIZE]
    with tempfile.TemporaryDirectory() as temporary_folder:
        test_storage_folder = Path(temporary_folder) / "chroma_store"
        test_opportunities_file = Path(temporary_folder) / "opportunities.json"
        write_entries(test_opportunities_file, sample_entries)

        print("test_first_run_adds_everything")
        test_first_run_adds_everything(loaded_settings, test_storage_folder, test_opportunities_file)
        print("test_second_run_changes_nothing")
        test_second_run_changes_nothing(loaded_settings, test_storage_folder, test_opportunities_file)
        print("test_changed_and_removed_entries")
        test_changed_and_removed_entries(loaded_settings, test_storage_folder, test_opportunities_file, sample_entries)
        print("test_failed_embedding_keeps_the_store")
        test_failed_embedding_keeps_the_store(loaded_settings, test_storage_folder, test_opportunities_file, sample_entries)
        print("test_other_model_rebuilds_everything")
        test_other_model_rebuilds_everything(loaded_settings, test_storage_folder, test_opportunities_file)
    print("All ingestion checks passed.")
