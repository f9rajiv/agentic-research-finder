"""Checks for the vector store. They use a temporary folder and tiny hand-made vectors,
so they need no model server and never touch the real index.

Run it from the project folder:

    python -m tests.test_vector_store
"""

import tempfile
from pathlib import Path

from research_discovery.rag.vector_store import (
    build_filter,
    delete_records,
    find_nearest,
    get_stored_metadata,
    open_collection,
    read_index_info,
    save_records,
    write_index_info,
)

# Three numbers per vector, so the directions are easy to picture.
SAMPLE_RECORDS = [
    {
        "id": "astronomy-finland",
        "vector": [1.0, 0.0, 0.0],
        "text": "radio astronomy summer school",
        "metadata": {"country": "Finland", "degree_level": ["bachelor", "master"]},
    },
    {
        "id": "astronomy-germany",
        "vector": [0.9, 0.1, 0.0],
        "text": "astrophysics internship",
        "metadata": {"country": "Germany", "degree_level": ["master"]},
    },
    {
        "id": "biology-finland",
        "vector": [0.0, 0.0, 1.0],
        "text": "marine biology field course",
        "metadata": {"country": "Finland", "degree_level": ["bachelor"]},
    },
]


def test_empty_collection(collection):
    assert get_stored_metadata(collection) == {}
    assert read_index_info(collection) == {}
    result = find_nearest(collection, [1.0, 0.0, 0.0], 5)
    assert result == {"status": "success", "matches": []}


def test_save_and_find(collection):
    assert save_records(collection, SAMPLE_RECORDS) == {"status": "success", "saved_count": 3}

    result = find_nearest(collection, [1.0, 0.0, 0.0], 3)
    found_ids = [match["id"] for match in result["matches"]]
    assert found_ids == ["astronomy-finland", "astronomy-germany", "biology-finland"]

    best_match = result["matches"][0]
    assert abs(best_match["similarity"] - 1.0) < 0.0001
    assert best_match["text"] == "radio astronomy summer school"
    assert best_match["metadata"]["country"] == "Finland"
    for match in result["matches"]:
        print(f"  {match['id']:<20} similarity {match['similarity']:.3f}")


def test_filters(collection):
    assert build_filter(None, None) is None
    assert build_filter(["Germany"], None) == {"country": {"$in": ["Germany", "unknown"]}}

    only_germany = find_nearest(collection, [1.0, 0.0, 0.0], 3, countries=["Germany"])
    assert [match["id"] for match in only_germany["matches"]] == ["astronomy-germany"]

    only_bachelor = find_nearest(collection, [1.0, 0.0, 0.0], 3, degree_levels=["bachelor"])
    assert [match["id"] for match in only_bachelor["matches"]] == [
        "astronomy-finland",
        "biology-finland",
    ]

    finland_master = find_nearest(
        collection, [1.0, 0.0, 0.0], 3, countries=["Finland"], degree_levels=["master"]
    )
    assert [match["id"] for match in finland_master["matches"]] == ["astronomy-finland"]


def test_unknown_values_pass_a_filter(collection):
    unknown_record = {
        "id": "unknown-everything",
        "vector": [0.8, 0.2, 0.0],
        "text": "a programme with no country and no degree level",
        "metadata": {"country": "unknown", "degree_level": ["unknown"]},
    }
    save_records(collection, [unknown_record])
    result = find_nearest(
        collection, [1.0, 0.0, 0.0], 5, countries=["Germany"], degree_levels=["master"]
    )
    assert [match["id"] for match in result["matches"]] == ["astronomy-germany", "unknown-everything"]
    delete_records(collection, ["unknown-everything"])


def test_saving_again_replaces(collection):
    changed_record = {**SAMPLE_RECORDS[2], "text": "marine biology field course, updated"}
    save_records(collection, [changed_record])
    assert len(get_stored_metadata(collection)) == 3

    result = find_nearest(collection, [0.0, 0.0, 1.0], 1)
    assert result["matches"][0]["text"].endswith("updated")


def test_wrong_vector_size_gives_error(collection):
    bad_record = {**SAMPLE_RECORDS[0], "id": "too-short", "vector": [1.0, 0.0]}
    result = save_records(collection, [bad_record])
    assert result["status"] == "error"
    print(f"  error message: {result['error_message']}")


def test_delete(collection):
    delete_records(collection, ["biology-finland"])
    delete_records(collection, [])
    assert sorted(get_stored_metadata(collection)) == ["astronomy-finland", "astronomy-germany"]


def test_index_info(collection):
    write_index_info(collection, "some-embedding-model", 3)
    assert read_index_info(collection) == {
        "embedding_model": "some-embedding-model",
        "dimension": 3,
    }


def test_data_survives_reopening(storage_folder):
    reopened_collection = open_collection(storage_folder)
    assert sorted(get_stored_metadata(reopened_collection)) == [
        "astronomy-finland",
        "astronomy-germany",
    ]
    assert read_index_info(reopened_collection)["dimension"] == 3


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary_folder:
        test_folder = Path(temporary_folder)
        test_collection = open_collection(test_folder)
        for test_function in [
            test_empty_collection,
            test_save_and_find,
            test_filters,
            test_unknown_values_pass_a_filter,
            test_saving_again_replaces,
            test_wrong_vector_size_gives_error,
            test_delete,
            test_index_info,
        ]:
            print(test_function.__name__)
            test_function(test_collection)
        print("test_data_survives_reopening")
        test_data_survives_reopening(test_folder)
    print("All vector store checks passed.")
