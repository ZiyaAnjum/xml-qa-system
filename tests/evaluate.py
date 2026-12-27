"""
tests/evaluate.py
-----------------
Evaluation script for the XML-Based IR Question Answering System.

Runs:
  - 15 reworded relevant queries (each mapped to its expected XML record id)
  - 5 unrelated out-of-domain queries

Reports:
  - Precision@1 (thresholded: top result must be expected_id AND >= threshold)
  - Mean Reciprocal Rank (MRR@5 over the top-5 ranked list)
  - Unrelated query rejection count (score < SIMILARITY_THRESHOLD)
  - Full details and scores for every failure

Usage:
  .venv\\Scripts\\python.exe tests\\evaluate.py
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

# 15 relevant queries, reworded so they do not copy the stored <question> text.
RELEVANT_QUERIES = [
    ("Breaking sentences into individual words before building a search index", "1"),
    ("Why do search engines ignore frequent function words like the and is?", "2"),
    ("Cutting endings off words so related forms share one root", "3"),
    ("Converting words to proper dictionary entries instead of chopping suffixes", "4"),
    ("Data structure mapping each vocabulary word to documents that contain it", "6"),
    ("How do search engines support exact phrase queries and word proximity?", "8"),
    ("Shrinking postings lists on disk using gap encoding to save memory", "10"),
    ("Formula that boosts rare words appearing in only a few documents", "12"),
    ("Ranking method with k1 and b parameters for term frequency saturation", "14"),
    ("Representing text as points in high-dimensional term space", "16"),
    ("Measuring the angle between two term vectors regardless of length", "17"),
    ("Proportion of returned search hits that are genuinely useful", "21"),
    ("Single balanced harmonic mean combining two core evaluation metrics", "23"),
    ("Averaging precision at each relevant hit rank across multiple test queries", "24"),
    ("Path syntax for navigating XML nodes and filtering by attributes", "28"),
]

# 5 unrelated queries that should all fall below SIMILARITY_THRESHOLD.
UNRELATED_QUERIES = [
    "How do I bake a sourdough loaf at home?",
    "What is the weather forecast in Tokyo tomorrow?",
    "Best exercises to strengthen lower back muscles",
    "When did the Roman Empire fall?",
    "How to replace a flat car tire safely",
]


def evaluate():
    """Run all evaluation queries and print metrics plus every failure."""
    records = load_qa_records()
    record_by_id = {rec["id"]: rec for rec in records}
    vectorizer, tfidf_matrix = build_index(records)

    print("=" * 78)
    print(f"EVALUATION REPORT (SIMILARITY_THRESHOLD = {SIMILARITY_THRESHOLD}, TOP_K = {TOP_K})")
    print("=" * 78)

    # ------------------------------------------------------------------
    # 1. Relevant Queries (Precision@1 and MRR@5)
    # ------------------------------------------------------------------
    p_at_1_hits = 0
    reciprocal_ranks = []
    relevant_failures = []

    print("\n--- Relevant Queries (15) ---")
    for index, (query, expected_id) in enumerate(RELEVANT_QUERIES, start=1):
        response = search(query, records, vectorizer, tfidf_matrix)
        results = response["results"]

        top_result = results[0] if results else None
        top_id = top_result["id"] if top_result else None
        top_score = top_result["score"] if top_result else 0.0

        # Find the rank of the expected record inside the top-K results.
        expected_rank = None
        expected_score = 0.0
        for rank, item in enumerate(results, start=1):
            if item["id"] == expected_id:
                expected_rank = rank
                expected_score = item["score"]
                break

        # Reciprocal rank (0 if expected record did not appear in top-K).
        rr = (1.0 / expected_rank) if expected_rank is not None else 0.0
        reciprocal_ranks.append(rr)

        # Precision@1 counts a hit only when the system accepts a match AND
        # the accepted rank-1 record equals expected_id.
        passed_p1 = bool(response["found"] and top_id == expected_id)
        if passed_p1:
            p_at_1_hits += 1
            status = "PASS"
        else:
            status = "FAIL"
            # Determine exact rank across all 30 records for failure analysis.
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

    precision_at_1 = p_at_1_hits / len(RELEVANT_QUERIES)
    mrr = sum(reciprocal_ranks) / len(RELEVANT_QUERIES)

    # ------------------------------------------------------------------
    # 2. Unrelated Queries (Rejection Accuracy)
    # ------------------------------------------------------------------
    rejected_count = 0
    unrelated_failures = []

    print("\n--- Unrelated Queries (5) ---")
    for index, query in enumerate(UNRELATED_QUERIES, start=1):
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

    # ------------------------------------------------------------------
    # 3. Summary Metrics
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"Precision@1 (thresholded) : {p_at_1_hits}/{len(RELEVANT_QUERIES)} = {precision_at_1:.4f}")
    print(f"Mean Reciprocal Rank @{TOP_K}   : {mrr:.4f}")
    print(f"Unrelated Rejected        : {rejected_count}/{len(UNRELATED_QUERIES)}")

    # ------------------------------------------------------------------
    # 4. Detailed Failure Breakdown
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("FAILURES")
    print("=" * 78)

    if not relevant_failures and not unrelated_failures:
        print("None! All queries passed.")
        return

    for fail in relevant_failures:
        reason = (
            f"Below threshold ({NO_MATCH_MESSAGE})"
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
        print(f"\n[Unrelated #{fail['index']}] False positive (exceeded threshold {SIMILARITY_THRESHOLD})")
        print(f"  Query           : {fail['query']}")
        print(f"  Processed query : {fail['processed_query']}")
        print("  Top 3 returned  :")
        for rank, item in enumerate(fail["top3"], start=1):
            print(f"    {rank}. [ID {item['id']:>2}] score={item['score']:.4f} | {item['question']}")


if __name__ == "__main__":
    evaluate()
