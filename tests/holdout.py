"""
tests/holdout.py
----------------
Holdout evaluation script to verify generalization separately from evaluate.py.

Runs:
  - 10 new relevant queries (none shared with tests/evaluate.py)
  - 5 new unrelated queries (none shared with tests/evaluate.py or retrieval.py)

Reports:
  - Precision@1 (thresholded: top result must be expected_id AND found=True)
  - Mean Reciprocal Rank (MRR@5 over the top-5 ranked list)
  - Unrelated query rejection count
  - Full details and scores for every failure

Usage:
  .venv\\Scripts\\python.exe tests\\holdout.py
"""

from pathlib import Path
import sys

# Allow importing retrieval.py from the project root folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from retrieval import (  # noqa: E402
    NO_MATCH_MESSAGE,
    SIMILARITY_THRESHOLD,
    TOP_K,
    build_index,
    load_qa_records,
    search,
)

# 10 new relevant queries targeting XML records not tested in tests/evaluate.py.
HOLDOUT_RELEVANT_QUERIES = [
    ("Converting uppercase letters to lowercase so variants match the same term", "5"),
    ("Sorted list of docIDs stored for a term inside an inverted index", "7"),
    ("Comparing logical AND OR NOT filtering with score-ordered search results", "9"),
    ("Counting how often a word appears inside one document with log scaling", "11"),
    ("Multiplying local word count by global rarity to score term importance", "13"),
    ("Preventing long documents from outranking short ones using L2 norm", "15"),
    ("Ordering documents by estimated probability of relevance", "19"),
    ("Share of all relevant items in the corpus that the search manages to find", "22"),
    ("Tightening the cutoff raises accuracy of hits while missing more relevant items", "25"),
    ("Searching structured documents marked up with tags to return focused elements", "26"),
]

# 5 new unrelated queries (different from evaluate.py and retrieval.py).
HOLDOUT_UNRELATED_QUERIES = [
    "What are the best tourist spots to visit in Paris?",
    "How do solar panels generate electricity?",
    "Tips for pruning tomato plants in summer",
    "How to tune a six-string acoustic guitar",
    "What causes earthquakes along tectonic plate boundaries?",
]


def evaluate_holdout():
    """Run all holdout queries and print metrics plus every failure."""
    records = load_qa_records()
    record_by_id = {rec["id"]: rec for rec in records}
    vectorizer, tfidf_matrix = build_index(records)

    print("=" * 78)
    print(f"HOLDOUT REPORT (SIMILARITY_THRESHOLD = {SIMILARITY_THRESHOLD}, TOP_K = {TOP_K})")
    print("=" * 78)

    p_at_1_hits = 0
    reciprocal_ranks = []
    relevant_failures = []

    print("\n--- Holdout Relevant Queries (10) ---")
    for index, (query, expected_id) in enumerate(HOLDOUT_RELEVANT_QUERIES, start=1):
        response = search(query, records, vectorizer, tfidf_matrix)
        results = response["results"]

        top_result = results[0] if results else None
        top_id = top_result["id"] if top_result else None
        top_score = top_result["score"] if top_result else 0.0

        expected_rank = None
        expected_score = 0.0
        for rank, item in enumerate(results, start=1):
            if item["id"] == expected_id:
                expected_rank = rank
                expected_score = item["score"]
                break

        rr = (1.0 / expected_rank) if expected_rank is not None else 0.0
        reciprocal_ranks.append(rr)

        passed_p1 = bool(response["found"] and top_id == expected_id)
        if passed_p1:
            p_at_1_hits += 1
            status = "PASS"
        else:
            status = "FAIL"
            full_response = search(
                query, records, vectorizer, tfidf_matrix, top_k=len(records)
            )
            full_rank = None
            for r, item in enumerate(full_response["results"], start=1):
                if item["id"] == expected_id:
                    full_rank = r
                    expected_score = item["score"]
                    break

            relevant_failures.append({
                "index": index,
                "query": query,
                "processed_query": response["processed_query"],
                "expected_id": expected_id,
                "expected_question": record_by_id[expected_id]["question"],
                "expected_rank": full_rank,
                "expected_score": expected_score,
                "found": response["found"],
                "top3": results[:3],
            })

        print(
            f"{index:2d}. [{status}] expected=ID {expected_id:>2} | "
            f"top=ID {top_id:>2} ({top_score:.4f}) | found={str(response['found']):<5} | "
            f"RR={rr:.3f} | {query}"
        )

    precision_at_1 = p_at_1_hits / len(HOLDOUT_RELEVANT_QUERIES)
    mrr = sum(reciprocal_ranks) / len(HOLDOUT_RELEVANT_QUERIES)

    rejected_count = 0
    unrelated_failures = []

    print("\n--- Holdout Unrelated Queries (5) ---")
    for index, query in enumerate(HOLDOUT_UNRELATED_QUERIES, start=1):
        response = search(query, records, vectorizer, tfidf_matrix)
        results = response["results"]
        top_score = results[0]["score"] if results else 0.0
        top_id = results[0]["id"] if results else None

        if not response["found"]:
            rejected_count += 1
            status = "REJECTED"
        else:
            status = "FALSE POSITIVE"
            unrelated_failures.append({
                "index": index,
                "query": query,
                "processed_query": response["processed_query"],
                "top3": results[:3],
            })

        print(
            f"{index:2d}. [{status:<14}] top=ID {top_id:>2} ({top_score:.4f}) | "
            f"returned='{response['answer'] if not response['found'] else 'MATCH'}' | {query}"
        )

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(
        f"Precision@1 (thresholded) : {p_at_1_hits}/{len(HOLDOUT_RELEVANT_QUERIES)} = {precision_at_1:.4f}"
    )
    print(f"Mean Reciprocal Rank @{TOP_K}   : {mrr:.4f}")
    print(f"Unrelated Rejected        : {rejected_count}/{len(HOLDOUT_UNRELATED_QUERIES)}")

    print("\n" + "=" * 78)
    print("FAILURES")
    print("=" * 78)

    if not relevant_failures and not unrelated_failures:
        print("None! All queries passed.")
        return

    for fail in relevant_failures:
        reason = (
            f"Below threshold/coverage ({NO_MATCH_MESSAGE})"
            if not fail["found"]
            else f"Wrong top-1 (expected ID {fail['expected_id']})"
        )
        print(f"\n[Relevant #{fail['index']}] {reason}")
        print(f"  Query           : {fail['query']}")
        print(f"  Processed query : {fail['processed_query']}")
        print(
            f"  Expected        : ID {fail['expected_id']} (actual rank {fail['expected_rank']}, "
            f"score={fail['expected_score']:.4f}) | {fail['expected_question']}"
        )
        print("  Top 3 returned  :")
        for rank, item in enumerate(fail["top3"], start=1):
            print(f"    {rank}. [ID {item['id']:>2}] score={item['score']:.4f} | {item['question']}")

    for fail in unrelated_failures:
        print(f"\n[Unrelated #{fail['index']}] False positive")
        print(f"  Query           : {fail['query']}")
        print(f"  Processed query : {fail['processed_query']}")
        print("  Top 3 returned  :")
        for rank, item in enumerate(fail["top3"], start=1):
            print(f"    {rank}. [ID {item['id']:>2}] score={item['score']:.4f} | {item['question']}")


if __name__ == "__main__":
    evaluate_holdout()
