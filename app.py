"""
app.py
------
Flask web server for the Web-Based Intelligent Question Answering and
XML-Based Information Retrieval System.

Loads data/qa.xml and builds the TF-IDF index once when the server starts,
then serves a simple search interface at http://127.0.0.1:5000.
"""

from flask import Flask, render_template, request

from retrieval import (
    NO_MATCH_MESSAGE,
    SIMILARITY_THRESHOLD,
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

# Sample questions displayed as quick-try buttons on the page.
SAMPLE_QUERIES = [
    "How does TF-IDF weighting work?",
    "Why do we remove stopwords?",
    "Explain cosine similarity",
    "Difference between precision and recall",
    "How is XML retrieval different from plain text search?",
]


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

    if submitted:
        if not query:
            # Handle empty or whitespace-only queries politely.
            error_message = "Please enter a question to search."
        else:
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

            # Drop any result with a score of 0 so irrelevant items are hidden.
            nonzero_results = [
                item for item in response["results"] if item["score"] > 0
            ]

            if response["found"] and nonzero_results:
                found = True
                best_result = nonzero_results[0]
                other_results = nonzero_results[1:]
            else:
                # Below threshold (or no nonzero matches): keep best_result empty
                # and show any weak nonzero matches below for transparency.
                found = False
                best_result = None
                other_results = nonzero_results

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
    )


if __name__ == "__main__":
    # Run locally on port 5000 (debug=False keeps it clean for assessment demos).
    app.run(host="127.0.0.1", port=5000, debug=False)
