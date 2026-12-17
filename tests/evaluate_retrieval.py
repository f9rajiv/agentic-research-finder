"""Measures how good the programme search is, with questions whose answers we know.

It answers two things:
  1. Does the reranker help? Each question runs with and without it.
  2. Is the strong-match line in the right place? It shows the reranker scores
     of expected and other programmes.

Run it from the project folder (VPN needed):

    python -m tests.evaluate_retrieval
"""

import json
from pathlib import Path

from research_discovery.config import load_settings
from research_discovery.rag.ingestion import ingest_opportunities
from research_discovery.rag.retrieval import (
    CANDIDATE_COUNT,
    STRONG_MATCH_MIN_SCORE,
    retrieve_opportunities,
)

QUESTIONS_FILE = Path(__file__).resolve().parent / "retrieval_questions.json"
TOP_COUNT = 5
SCORE_LINES_TO_TRY = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def load_questions() -> list[dict]:
    """Reads the questions and their expected programme ids."""
    with open(QUESTIONS_FILE, encoding="utf-8") as file:
        return json.load(file)


def run_question(question: dict, settings: dict) -> list[dict]:
    """Runs one question and returns every candidate as id, rerank score and strength."""
    answer = retrieve_opportunities(
        question["question"],
        settings,
        countries=question.get("countries"),
        result_count=CANDIDATE_COUNT,
    )
    assert answer["status"] == "success", answer
    return [
        {
            "id": result["entry"]["id"],
            "rerank_score": result["rerank_score"],
            "match_strength": result["match_strength"],
        }
        for result in answer["results"]
    ]


def measure_ranking(ranked_ids: list[str], expected_ids: list[str]) -> dict:
    """Compares one ranked list with the expected programmes.

    hit              1 when at least one expected programme is in the top 5
    recall           the share of expected programmes found in the top 5
                     (out of 5 at most, because only 5 places exist)
    reciprocal_rank  1 divided by the position of the first expected programme
    """
    top_ids = ranked_ids[:TOP_COUNT]
    found_in_top = [expected_id for expected_id in expected_ids if expected_id in top_ids]
    first_positions = [
        position
        for position, ranked_id in enumerate(ranked_ids, start=1)
        if ranked_id in expected_ids
    ]
    return {
        "hit": 1 if found_in_top else 0,
        "recall": len(found_in_top) / min(len(expected_ids), TOP_COUNT),
        "reciprocal_rank": 1 / first_positions[0] if first_positions else 0.0,
    }


def average(values: list[float]) -> float:
    """Returns the mean of a list, or 0 for an empty list."""
    return sum(values) / len(values) if values else 0.0


def compare_with_and_without_reranker(questions: list[dict], settings: dict) -> list[dict]:
    """Runs every question both ways, prints one line per question and the averages."""
    settings_without_reranker = {**settings, "reranker_model": None}
    reranked_runs = []
    totals = {"vector": [], "reranked": []}

    print(f"\n1. Top {TOP_COUNT} with and without the reranker")
    print(f"{'question':<50} {'vector only':<22} {'with reranker':<22}")
    for question in questions:
        reranked_candidates = run_question(question, settings)
        reranked_runs.append({"question": question, "candidates": reranked_candidates})
        if not question["expected_ids"]:
            continue

        vector_candidates = run_question(question, settings_without_reranker)
        measures = {
            "vector": measure_ranking([c["id"] for c in vector_candidates], question["expected_ids"]),
            "reranked": measure_ranking([c["id"] for c in reranked_candidates], question["expected_ids"]),
        }
        cells = []
        for mode in ("vector", "reranked"):
            totals[mode].append(measures[mode])
            found_count = round(measures[mode]["recall"] * min(len(question["expected_ids"]), TOP_COUNT))
            wanted_count = min(len(question["expected_ids"]), TOP_COUNT)
            first_place = round(1 / measures[mode]["reciprocal_rank"]) if measures[mode]["reciprocal_rank"] else "-"
            cells.append(f"{found_count} of {wanted_count}, first at #{first_place}")
        label = question["question"] + (" [" + ",".join(question["countries"]) + "]" if question.get("countries") else "")
        print(f"{label[:49]:<50} {cells[0]:<22} {cells[1]:<22}")

    print(f"\n{'average over ' + str(len(totals['vector'])) + ' questions':<50} {'vector only':<22} {'with reranker':<22}")
    for measure_name, title in [
        ("hit", f"hit rate in top {TOP_COUNT}"),
        ("recall", f"recall in top {TOP_COUNT}"),
        ("reciprocal_rank", "mean reciprocal rank"),
    ]:
        vector_value = average([m[measure_name] for m in totals["vector"]])
        reranked_value = average([m[measure_name] for m in totals["reranked"]])
        print(f"{title:<50} {vector_value:<22.2f} {reranked_value:<22.2f}")
    return reranked_runs


def check_strong_match_line(reranked_runs: list[dict]) -> None:
    """Shows how different score lines would split expected programmes from the others."""
    expected_scores = []
    other_scores = []
    not_retrieved = []
    print("\n2. Reranker scores of the expected programmes")
    for run in reranked_runs:
        expected_ids = run["question"]["expected_ids"]
        scores_by_id = {c["id"]: c["rerank_score"] for c in run["candidates"]}
        for candidate in run["candidates"]:
            if candidate["id"] in expected_ids:
                expected_scores.append(candidate["rerank_score"])
            else:
                other_scores.append(candidate["rerank_score"])
        missing_ids = [expected_id for expected_id in expected_ids if expected_id not in scores_by_id]
        not_retrieved.extend((run["question"]["question"], missing_id) for missing_id in missing_ids)
        if expected_ids:
            weak_ids = [
                f"{expected_id} ({scores_by_id[expected_id]:.3f})"
                for expected_id in expected_ids
                if expected_id in scores_by_id and scores_by_id[expected_id] < STRONG_MATCH_MIN_SCORE
            ]
            if weak_ids:
                print(f"  weak in '{run['question']['question']}': {', '.join(weak_ids)}")
        else:
            best_score = max(scores_by_id.values())
            strong_count = sum(1 for c in run["candidates"] if c["match_strength"] == "strong")
            print(f"  no-answer question '{run['question']['question']}': {strong_count} strong, best score {best_score:.3f}")

    for question_text, missing_id in not_retrieved:
        print(f"  not among the {CANDIDATE_COUNT} candidates in '{question_text}': {missing_id}")

    print(f"\n3. Where to put the strong-match line (now {STRONG_MATCH_MIN_SCORE})")
    print(f"{'line':<8} {'expected programmes at or above':<36} {'other programmes at or above':<30}")
    for score_line in SCORE_LINES_TO_TRY:
        expected_above = sum(1 for score in expected_scores if score >= score_line)
        other_above = sum(1 for score in other_scores if score >= score_line)
        print(
            f"{score_line:<8} {f'{expected_above} of {len(expected_scores)}':<36} "
            f"{f'{other_above} of {len(other_scores)}':<30}"
        )


if __name__ == "__main__":
    loaded_settings = load_settings()
    index_state = ingest_opportunities(loaded_settings)
    assert index_state["status"] == "success", index_state
    print(f"index: {index_state['total']} programmes, {len(load_questions())} questions")

    all_reranked_runs = compare_with_and_without_reranker(load_questions(), loaded_settings)
    check_strong_match_line(all_reranked_runs)
