"""
retrieval.py
------------
XML loading, text preprocessing, TF-IDF indexing, and cosine similarity
retrieval for the Web-Based Intelligent Question Answering and XML-Based
Information Retrieval System.

Every step uses plain functions and clear comments so students can
trace and explain each line during assessment.
"""

from pathlib import Path
import string
import sys
import xml.etree.ElementTree as ET

import snowballstemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# ---------------------------------------------------------------------------
# Named constants
# ---------------------------------------------------------------------------

# Path to the XML knowledge base (relative to this file so it works anywhere).
DEFAULT_XML_PATH = Path(__file__).resolve().parent / "data" / "qa.xml"

# Minimum cosine similarity score required to accept a match as relevant.
# Values below this threshold return NO_MATCH_MESSAGE.
# Chosen from test runs: highest unrelated score was 0.1209 (accidental match on
# "final") and lowest relevant top-1 score was 0.3425, so 0.20 gives a clean margin
# above false positives while still allowing shorter/paraphrased relevant queries.
SIMILARITY_THRESHOLD = 0.20

# Minimum fraction of processed query terms that must exist in the TF-IDF
# vocabulary. Prevents out-of-domain queries with one rare colliding word
# from getting an artificially high cosine similarity score.
VOCAB_COVERAGE_THRESHOLD = 0.40

# Number of top-ranked records to return for each query.
TOP_K = 5

# Message returned when the best similarity score is below the threshold.
NO_MATCH_MESSAGE = "No relevant answer found"

# ---------------------------------------------------------------------------
# Stopwords and Porter stemmer setup
# ---------------------------------------------------------------------------

# Use scikit-learn's built-in English stopword list (no external download needed).
STOP_WORDS = ENGLISH_STOP_WORDS

# Create the Porter stemmer once at module load using snowballstemmer.
STEMMER = snowballstemmer.stemmer("porter")

# Translation table that replaces every punctuation mark with a space.
# Using a space prevents words like "TF-IDF" from merging into "tfidf".
PUNCTUATION_TO_SPACE = str.maketrans(string.punctuation, " " * len(string.punctuation))


# ---------------------------------------------------------------------------
# 1. XML Parsing
# ---------------------------------------------------------------------------

def load_qa_records(xml_path=DEFAULT_XML_PATH):
    """
    Parse data/qa.xml using xml.etree.ElementTree and return a list of dicts.

    Each dictionary contains:
      - id: record identifier string
      - category: topic category string
      - question: question text
      - answer: answer text
      - keywords: comma-separated keyword text
      - combined_text: question + keywords + answer (used to build TF-IDF)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    records = []
    for record_elem in root.findall("record"):
        record_id = record_elem.attrib.get("id", "").strip()
        category = (record_elem.findtext("category") or "").strip()
        question = (record_elem.findtext("question") or "").strip()
        answer = (record_elem.findtext("answer") or "").strip()
        keywords = (record_elem.findtext("keywords") or "").strip()

        # Combine question, keywords, and answer once each so TF-IDF indexes all three.
        combined_text = f"{question} {keywords} {answer}"

        records.append({
            "id": record_id,
            "category": category,
            "question": question,
            "answer": answer,
            "keywords": keywords,
            "combined_text": combined_text,
        })

    return records


# ---------------------------------------------------------------------------
# 2. Text Preprocessing
# ---------------------------------------------------------------------------

def preprocess_text(text):
    """
    Clean and normalize text using the same pipeline for documents and queries:
      1. Convert to lowercase
      2. Replace punctuation with spaces
      3. Split into individual word tokens
      4. Remove English stopwords
      5. Apply Porter stemming to reduce words to their base stems
    """
    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove punctuation (replacing with spaces keeps hyphenated terms separate)
    text = text.translate(PUNCTUATION_TO_SPACE)

    # Step 3: Split on whitespace into tokens
    tokens = text.split()

    # Step 4: Remove common stopwords (e.g., "the", "is", "and")
    filtered_tokens = [word for word in tokens if word not in STOP_WORDS]

    # Step 5: Stem each remaining token (e.g., "indexing" -> "index")
    stemmed_tokens = STEMMER.stemWords(filtered_tokens)

    # Join back into a single space-separated string for TfidfVectorizer.
    return " ".join(stemmed_tokens)


# ---------------------------------------------------------------------------
# 3. TF-IDF Index Building
# ---------------------------------------------------------------------------

def build_index(records):
    """
    Preprocess every record's combined text and fit a TfidfVectorizer on them.

    Returns:
      - vectorizer: fitted TfidfVectorizer (reused to transform user queries)
      - tfidf_matrix: sparse matrix of TF-IDF vectors, one row per record
    """
    # Preprocess all documents (question + keywords + answer).
    processed_docs = [preprocess_text(rec["combined_text"]) for rec in records]

    # Fit TF-IDF on the preprocessed corpus and transform documents into vectors.
    # norm="l2" is set explicitly so every vector has unit length (L2 norm = 1).
    # Because of this, the dot product between a document vector and a query
    # vector equals their cosine similarity: (d · q) / (||d|| * ||q||) = d · q.
    vectorizer = TfidfVectorizer(norm="l2")
    tfidf_matrix = vectorizer.fit_transform(processed_docs)

    return vectorizer, tfidf_matrix


# ---------------------------------------------------------------------------
# 4. Query Ranking with Cosine Similarity
# ---------------------------------------------------------------------------

def search(
    query,
    records,
    vectorizer,
    tfidf_matrix,
    top_k=TOP_K,
    threshold=SIMILARITY_THRESHOLD,
    category=None,
):
    """
    Rank XML Q&A records against a user query using cosine similarity.

    If `category` is provided, only records in that category are ranked
    (while keeping the TF-IDF weights fitted on the full dataset).

    Returns a dictionary containing:
      - query: the original user query
      - processed_query: the preprocessed version used for matching
      - category: the selected category filter (or None)
      - threshold: the similarity cutoff applied
      - found: True if the top score meets or exceeds threshold, else False
      - answer: top answer text, or NO_MATCH_MESSAGE if below threshold
      - results: top_k ranked records with their similarity scores
    """
    # Preprocess the user query using the exact same steps as the documents.
    processed_query = preprocess_text(query)

    # Handle empty queries or queries containing only stopwords/punctuation.
    if not processed_query:
        return {
            "query": query,
            "processed_query": processed_query,
            "category": category,
            "threshold": threshold,
            "coverage": 0.0,
            "found": False,
            "answer": NO_MATCH_MESSAGE,
            "results": [],
        }

    # Vocabulary coverage check: calculate what fraction of the processed
    # query terms appear in the fitted TF-IDF vocabulary.
    query_terms = processed_query.split()
    in_vocab_count = sum(1 for term in query_terms if term in vectorizer.vocabulary_)
    coverage = in_vocab_count / len(query_terms)

    # Convert the preprocessed query into a TF-IDF vector.
    query_vector = vectorizer.transform([processed_query])

    # Compute cosine similarity using the dot product of the TF-IDF matrix and
    # the query vector. Since TfidfVectorizer uses norm="l2", both the document
    # vectors and the query vector have length 1, so:
    #   cosine_similarity(d, q) = (d · q) / (||d|| * ||q||) = (d · q) / (1 * 1) = d · q
    similarity_scores = (tfidf_matrix @ query_vector.T).toarray().flatten()

    # Keep only matching category indices if a category filter is active.
    if category:
        candidate_indices = [
            i for i, rec in enumerate(records) if rec["category"] == category
        ]
    else:
        candidate_indices = list(range(len(records)))

    # Sort candidate record indices from highest similarity score to lowest.
    ranked_indices = sorted(
        candidate_indices,
        key=lambda i: similarity_scores[i],
        reverse=True,
    )[:top_k]

    # Build the top-k result list with rounded scores for clean display.
    results = []
    for idx in ranked_indices:
        rec = records[idx]
        results.append({
            "id": rec["id"],
            "category": rec["category"],
            "question": rec["question"],
            "answer": rec["answer"],
            "keywords": rec["keywords"],
            "score": round(float(similarity_scores[idx]), 4),
        })

    # Accept the top match only if BOTH vocabulary coverage and cosine
    # similarity score meet their thresholds.
    best_score = results[0]["score"] if results else 0.0
    if coverage >= VOCAB_COVERAGE_THRESHOLD and best_score >= threshold:
        found = True
        best_answer = results[0]["answer"]
    else:
        found = False
        best_answer = NO_MATCH_MESSAGE

    return {
        "query": query,
        "processed_query": processed_query,
        "category": category,
        "threshold": threshold,
        "coverage": round(coverage, 4),
        "found": found,
        "answer": best_answer,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Command-Line Test Runner
# ---------------------------------------------------------------------------

def _print_search_output(response):
    """Print a query result and its top-5 similarity scores in a readable format."""
    print("=" * 72)
    print(f"Query           : {response['query']}")
    print(f"Processed Query : {response['processed_query']}")
    print(f"Threshold       : {response['threshold']}")
    print(f"Status          : {'MATCH FOUND' if response['found'] else NO_MATCH_MESSAGE}")
    print(f"Returned Answer : {response['answer']}")
    print("Top 5 Results:")
    if not response["results"]:
        print("  (none)")
    for rank, item in enumerate(response["results"], start=1):
        print(f"  {rank}. [ID {item['id']:>2}] score={item['score']:.4f} | {item['question']}")


def main():
    """
    Command-line test for retrieval.py.

    Usage:
      .venv\\Scripts\\python.exe retrieval.py                # run built-in test queries
      .venv\\Scripts\\python.exe retrieval.py "your query"   # test a single query
    """
    records = load_qa_records()
    vectorizer, tfidf_matrix = build_index(records)
    print(f"Loaded {len(records)} XML records from {DEFAULT_XML_PATH.name}.")

    # If the user passes a custom query on the command line, run just that query.
    if len(sys.argv) > 1:
        user_query = " ".join(sys.argv[1:])
        response = search(user_query, records, vectorizer, tfidf_matrix)
        _print_search_output(response)
        print("=" * 72)
        return

    # Otherwise, run 5 relevant IR queries and 2 unrelated queries.
    test_queries = [
        # 5 relevant queries
        "How does TF-IDF weighting work?",
        "Why do we remove stopwords during text preprocessing?",
        "Explain cosine similarity between query and document vectors",
        "What is the difference between precision and recall?",
        "How is XML retrieval different from plain text search?",
        # 2 unrelated queries
        "What is the recipe for chocolate chip cookies?",
        "Who won the FIFA World Cup final?",
    ]

    for query in test_queries:
        response = search(query, records, vectorizer, tfidf_matrix)
        _print_search_output(response)
    print("=" * 72)


if __name__ == "__main__":
    main()

