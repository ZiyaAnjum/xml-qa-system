"""
app.py
------
Flask web server for the Web-Based Intelligent Question Answering and
XML-Based Information Retrieval System.

Loads data/qa.xml and builds the TF-IDF index once when the server starts,
then serves a simple search interface at http://127.0.0.1:5000.
"""

import difflib
import re

from flask import Flask, render_template, request
from markupsafe import Markup, escape

from retrieval import (
    NO_MATCH_MESSAGE,
    SIMILARITY_THRESHOLD,
    STEMMER,
    STOP_WORDS,
    build_index,
    load_qa_records,
    search,
)

# Create the Flask application instance.
app = Flask(__name__)

# Load the XML knowledge base and fit TF-IDF once at startup for fast queries.
RECORDS = load_qa_records()
VECTORIZER, TFIDF_MATRIX = build_index(RECORDS)

# Collect sorted unique category names for the optional filter dropdown.
CATEGORIES = sorted({record["category"] for record in RECORDS if record["category"]})

# Map record ID -> row index in TFIDF_MATRIX for score explanation lookups.
RECORD_INDEX_BY_ID = {record["id"]: idx for idx, record in enumerate(RECORDS)}

# Build a clean sorted list of real words from data/qa.xml for spelling suggestions.
# Using unstemmed dataset words gives readable suggestions like "precision"
# instead of Porter stems like "precis".
DATASET_WORDS = sorted({
    word.lower()
    for record in RECORDS
    for word in re.findall(r"[A-Za-z]+", f"{record['question']} {record['keywords']} {record['answer']}")
    if len(word) >= 3 and word.lower() not in STOP_WORDS
})

# Sample questions displayed as quick-try buttons on the page.
SAMPLE_QUERIES = [
    "How does TF-IDF weighting work?",
    "Why do we remove stopwords?",
    "Explain cosine similarity",
    "Difference between precision and recall",
    "How is XML retrieval different from plain text search?",
]


# Helper: Safely highlight words whose Porter stem matches a processed query term.
def highlight_matches(text, query_stems):
    """
    Wrap words in `text` that match any stem in `query_stems` with <mark> tags.

    Security: every piece of text is HTML-escaped with markupsafe.escape()
    BEFORE any <mark> tag is added, so raw HTML characters can never execute.
    """
    if not text or not query_stems:
        return escape(text)

    # Split into alternating non-word and alphanumeric word chunks so
    # punctuation (like hyphens in "TF-IDF") and spacing stay intact.
    parts = re.split(r"([A-Za-z0-9]+)", text)
    highlighted = []

    for part in parts:
        safe_part = escape(part)
        if part and part.isalnum():
            lowered = part.lower()
            if lowered not in STOP_WORDS and STEMMER.stemWord(lowered) in query_stems:
                highlighted.append(Markup(f"<mark>{safe_part}</mark>"))
                continue
        highlighted.append(safe_part)

    return Markup("").join(highlighted)


# Helper: Explain how each processed query term contributed to a record's score.
def explain_result(processed_query, record_id, displayed_score):
    """
    Break down a record's cosine similarity score into per-term contributions.

    Because TF-IDF vectors use norm="l2", cosine similarity is the sum of
    (doc_weight * query_weight) over each unique processed query term.
    """
    if not processed_query:
        return [], 0.0

    # Keep unique processed terms in the order they appeared in the query.
    unique_terms = list(dict.fromkeys(processed_query.split()))
    query_vector = VECTORIZER.transform([processed_query])
    doc_idx = RECORD_INDEX_BY_ID[record_id]

    term_rows = []
    for term in unique_terms:
        col = VECTORIZER.vocabulary_.get(term)
        if col is None:
            term_rows.append({
                "term": term,
                "in_vocab": False,
                "doc_weight": 0.0,
                "query_weight": 0.0,
                "contribution": 0.0,
            })
        else:
            d_weight = float(TFIDF_MATRIX[doc_idx, col])
            q_weight = float(query_vector[0, col])
            term_rows.append({
                "term": term,
                "in_vocab": True,
                "doc_weight": round(d_weight, 4),
                "query_weight": round(q_weight, 4),
                "contribution": round(d_weight * q_weight, 4),
            })

    # Fix any +/-0.0001 rounding drift on the largest contributor so the
    # displayed term contributions ALWAYS add up exactly to displayed_score.
    rounded_sum = round(sum(row["contribution"] for row in term_rows), 4)
    diff = round(displayed_score - rounded_sum, 4)
    if diff != 0.0:
        contributing = [row for row in term_rows if row["contribution"] > 0]
        if contributing:
            largest = max(contributing, key=lambda row: row["contribution"])
            largest["contribution"] = round(largest["contribution"] + diff, 4)

    total_contribution = round(sum(row["contribution"] for row in term_rows), 4)
    return term_rows, total_contribution


# Helper: Suggest spelling corrections using difflib against words in data/qa.xml.
def suggest_spelling(query):
    """
    Return a suggested query string if any word looks misspelled compared to
    words in data/qa.xml, or None if no close correction is found.

    Never auto-corrects the search; the UI displays this as a clickable link.
    """
    if not query:
        return None

    parts = re.split(r"([A-Za-z]+)", query)
    suggested_parts = []
    changed = False

    for part in parts:
        lowered = part.lower()
        # Only check alphabetic words of length >= 3 that are not stopwords
        # and are not already exact words in the dataset.
        if (
            part.isalpha()
            and len(lowered) >= 3
            and lowered not in STOP_WORDS
            and lowered not in DATASET_WORDS
        ):
            matches = difflib.get_close_matches(lowered, DATASET_WORDS, n=1, cutoff=0.75)
            if matches and matches[0] != lowered:
                suggested_parts.append(matches[0])
                changed = True
                continue
        suggested_parts.append(part)

    return "".join(suggested_parts) if changed else None


@app.route("/", methods=["GET"])
def home():
    """
    Render the QA search page and handle GET queries.

    URL parameters:
      - q: the user's question string
      - category: optional category name to restrict results
    """
    # Check whether the user actually submitted a search (has "q" parameter).
    submitted = "q" in request.args
    query = request.args.get("q", "").strip()
    selected_category = request.args.get("category", "").strip()

    # Ignore unknown category values so tampered URLs behave safely.
    if selected_category not in CATEGORIES:
        selected_category = ""

    # Default view state before any query is submitted.
    error_message = ""
    found = False
    best_result = None
    other_results = []
    processed_query = ""
    suggestion = None

    if submitted:
        if not query:
            # Handle empty or whitespace-only queries politely.
            error_message = "Please enter a question to search."
        else:
            # Check for possible typos using difflib (never auto-corrected).
            suggestion = suggest_spelling(query)

            # Run TF-IDF + cosine similarity retrieval from retrieval.py.
            category_filter = selected_category or None
            response = search(
                query=query,
                records=RECORDS,
                vectorizer=VECTORIZER,
                tfidf_matrix=TFIDF_MATRIX,
                category=category_filter,
            )
            processed_query = response["processed_query"]
            query_stems = set(processed_query.split())

            # Drop any result with a score of 0 so irrelevant items are hidden.
            nonzero_results = []
            for item in response["results"]:
                if item["score"] > 0:
                    display_item = dict(item)
                    display_item["highlighted_question"] = highlight_matches(
                        item["question"], query_stems
                    )
                    display_item["highlighted_answer"] = highlight_matches(
                        item["answer"], query_stems
                    )
                    term_breakdown, total_contribution = explain_result(
                        processed_query, item["id"], item["score"]
                    )
                    display_item["term_breakdown"] = term_breakdown
                    display_item["total_contribution"] = total_contribution
                    nonzero_results.append(display_item)

            if response["found"] and nonzero_results:
                found = True
                best_result = nonzero_results[0]
                other_results = nonzero_results[1:]
            else:
                # Below threshold (or no nonzero matches): show only the
                # "No relevant answer found" message and no result cards.
                found = False
                best_result = None
                other_results = []

    return render_template(
        "index.html",
        categories=CATEGORIES,
        sample_queries=SAMPLE_QUERIES,
        total_records=len(RECORDS),
        threshold=SIMILARITY_THRESHOLD,
        no_match_message=NO_MATCH_MESSAGE,
        submitted=submitted,
        query=query,
        selected_category=selected_category,
        processed_query=processed_query,
        error_message=error_message,
        found=found,
        best_result=best_result,
        other_results=other_results,
        suggestion=suggestion,
    )


@app.route("/browse", methods=["GET"])
def browse():
    """Display all XML Q&A records grouped by category."""
    grouped_records = [
        (cat, [record for record in RECORDS if record["category"] == cat])
        for cat in CATEGORIES
    ]
    return render_template(
        "browse.html",
        grouped_records=grouped_records,
        total_records=len(RECORDS),
        threshold=SIMILARITY_THRESHOLD,
    )


if __name__ == "__main__":
    # Run locally on port 5000 (debug=False keeps it clean for assessment demos).
    app.run(host="127.0.0.1", port=5000, debug=False)
