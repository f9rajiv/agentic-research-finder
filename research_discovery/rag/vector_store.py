"""Stores vectors on disk with ChromaDB and finds the nearest ones.

This is the only file that knows about Chroma. The rest of the code calls
these functions, so a different vector database would only change this file.

Chroma never makes vectors here. We always hand it vectors made by our own
embedding model (see embeddings.py).
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.errors import ChromaError

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
CHROMA_FOLDER = DATA_FOLDER / "chroma_store"
COLLECTION_NAME = "opportunities"

# Cosine distance compares the direction of two vectors and ignores their length.
DISTANCE_SETTING = {"hnsw": {"space": "cosine"}}

# Chroma metadata cannot hold an empty value, so a missing one gets this marker.
UNKNOWN_VALUE = "unknown"


def open_client(storage_folder: Path):
    """Opens the Chroma database that lives in a folder on disk."""
    return chromadb.PersistentClient(
        path=str(storage_folder),
        settings=Settings(anonymized_telemetry=False),
    )


def open_collection(storage_folder: Path = CHROMA_FOLDER):
    """Opens the collection stored in a folder on disk, creating it when it is new.

    A collection is like one table: every record has an id, a vector,
    a text and some metadata.
    """
    client = open_client(storage_folder)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration=DISTANCE_SETTING,
        embedding_function=None,
    )


def reset_collection(storage_folder: Path = CHROMA_FOLDER):
    """Deletes every record and returns a new, empty collection.

    Needed when the embedding model changes. A collection accepts only one
    vector size, and vectors from two models cannot be compared anyway.
    """
    client = open_client(storage_folder)
    client.delete_collection(COLLECTION_NAME)
    return open_collection(storage_folder)


def save_records(collection, records: list[dict]) -> dict:
    """Adds records to the collection, or replaces the ones whose id already exists.

    Each record is a dict with "id", "vector", "text" and "metadata".
    """
    if not records:
        return {"status": "success", "saved_count": 0}

    try:
        collection.upsert(
            ids=[record["id"] for record in records],
            embeddings=[record["vector"] for record in records],
            documents=[record["text"] for record in records],
            metadatas=[record["metadata"] for record in records],
        )
    except (ChromaError, ValueError) as error:
        return {"status": "error", "error_message": f"could not save records: {error}"}

    return {"status": "success", "saved_count": len(records)}


def build_filter(countries: list[str] | None, degree_levels: list[str] | None) -> dict | None:
    """Turns plain filter lists into the condition format that Chroma understands.

    A record whose country or degree level is unknown always passes that filter,
    so a real opportunity is never hidden only because a value is missing.
    Returns None when no filter was asked for.
    """
    conditions = []
    if countries:
        conditions.append({"country": {"$in": countries + [UNKNOWN_VALUE]}})
    if degree_levels:
        # degree_level is a list, so each wanted level gets its own "contains" check.
        level_checks = [
            {"degree_level": {"$contains": level}}
            for level in degree_levels + [UNKNOWN_VALUE]
        ]
        conditions.append({"$or": level_checks})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def find_nearest(
    collection,
    query_vector: list[float],
    result_count: int,
    countries: list[str] | None = None,
    degree_levels: list[str] | None = None,
) -> dict:
    """Returns the stored records whose vectors are closest to the query vector.

    countries and degree_levels are optional filters, for example
    countries=["Finland", "Sweden"] and degree_levels=["master"].
    Each match has "id", "similarity" (1.0 means same direction), "text" and "metadata".
    The best match comes first.
    """
    try:
        found = collection.query(
            query_embeddings=[query_vector],
            n_results=result_count,
            where=build_filter(countries, degree_levels),
            include=["documents", "metadatas", "distances"],
        )
    except (ChromaError, ValueError) as error:
        return {"status": "error", "error_message": f"could not search: {error}"}

    # Chroma answers with one list per query. We sent one query, so we take list 0.
    matches = []
    for record_id, distance, text, metadata in zip(
        found["ids"][0],
        found["distances"][0],
        found["documents"][0],
        found["metadatas"][0],
    ):
        matches.append(
            {
                "id": record_id,
                "similarity": 1 - distance,
                "text": text,
                "metadata": metadata,
            }
        )
    return {"status": "success", "matches": matches}


def get_stored_metadata(collection) -> dict:
    """Returns the metadata of every stored record, as a dict from id to metadata."""
    stored = collection.get(include=["metadatas"])
    return dict(zip(stored["ids"], stored["metadatas"]))


def count_records(collection) -> int:
    """Returns how many records are stored."""
    return collection.count()


def delete_records(collection, record_ids: list[str]) -> None:
    """Removes the records with these ids. Does nothing for an empty list."""
    if record_ids:
        collection.delete(ids=record_ids)


def write_index_info(collection, embedding_model: str, dimension: int) -> None:
    """Notes on the collection which embedding model made its vectors, and their size."""
    collection.modify(
        metadata={"embedding_model": embedding_model, "dimension": dimension}
    )


def read_index_info(collection) -> dict:
    """Returns the note written by write_index_info, or an empty dict for a new collection."""
    return dict(collection.metadata or {})
