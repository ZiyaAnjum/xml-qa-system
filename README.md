# Web-Based Intelligent Question Answering & XML-Based Information Retrieval System

A college Information Retrieval (IR) assessment project that answers natural-language questions over a structured XML knowledge base (`data/qa.xml`) using classical IR techniques — no database, no paid APIs, and no LLMs.

## Tech Stack
- **Backend:** Python, Flask (`Flask==3.1.3`)
- **IR / NLP:** scikit-learn (`TfidfVectorizer`, `ENGLISH_STOP_WORDS`), `snowballstemmer` (`porter`)
- **XML Parsing:** Python standard library (`xml.etree.ElementTree`)
- **Frontend:** Plain HTML, CSS, and JavaScript

> **Environment note:** The initial plan used NLTK and `sklearn.metrics.pairwise.cosine_similarity`. On this Windows machine, Application Control blocked NLTK's `regex` DLL (`_regex`) and scikit-learn's `_radius_neighbors_classmode` DLL. With approval, the project switched to `snowballstemmer.stemmer("porter")`, scikit-learn's built-in `ENGLISH_STOP_WORDS`, and the exact dot-product formula over L2-normalized TF-IDF vectors (`TfidfVectorizer(norm="l2")`).

## Project Structure
```text
xml-qa-system/
├── rules.md            # Project constraints and workflow guidelines
├── README.md           # Setup, architecture, evaluation results, and limitations
├── EXPLAIN.md          # Simple walkthrough, worked TF-IDF example, and viva Q&A
├── requirements.txt    # Python dependencies
├── app.py              # Flask server and GET / route
├── retrieval.py        # XML parsing, preprocessing, TF-IDF indexing, and search
├── data/
│   └── qa.xml          # 30 IR Q&A records in XML format (6 categories × 5 records)
├── templates/
│   ├── index.html      # Search interface template
│   └── browse.html     # Browse all questions grouped by category
├── static/
│   ├── style.css       # Clean, mobile-friendly styles
│   └── script.js       # Quick-try chips and client-side empty-query guard
└── tests/
    ├── evaluate.py     # 15 reworded relevant + 5 unrelated evaluation queries
    └── holdout.py      # 10 unseen relevant + 5 unseen unrelated holdout queries
```

## Architecture
```text
data/qa.xml (30 records)
        │
        ▼  xml.etree.ElementTree (load_qa_records)
question + keywords + answer
        │
        ▼  lowercase → punctuation to space → split → ENGLISH_STOP_WORDS → Porter stemmer
Preprocessed Corpus
        │
        ▼  TfidfVectorizer(norm="l2") (built once at Flask startup)
TF-IDF Document Matrix (L2-normalized)
        │
        │        User Query (?q=...&category=...)
        │               │
        │               ▼  same preprocess_text()
        │        Coverage Check (≥ 40% terms in vocabulary)
        │               │
        │               ▼  vectorizer.transform()
        └──────► Dot Product (tfidf_matrix @ query_vector.T) = Cosine Similarity
                        │
                        ▼  optional category filter + sort top 5
                 Score ≥ 0.20 AND Coverage ≥ 40%?
                   ├── Yes → Highlight Best Answer (#1) + non-zero results (#2–#5)
                   └── No  → Show only "No relevant answer found"
```

## Setup and Run Steps

### 1. Create / activate virtual environment (if needed)
The project uses `.venv\Scripts\python.exe` on Windows:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the Web App
```powershell
.\.venv\Scripts\python.exe app.py
```
Then open **http://127.0.0.1:5000** in your browser.

### 3. Run the Command-Line Retrieval Test
```powershell
# Run the built-in 5 relevant + 2 unrelated queries
.\.venv\Scripts\python.exe retrieval.py

# Or test a single custom query
.\.venv\Scripts\python.exe retrieval.py "What is stemming?"
```

### 4. Run the Evaluation Scripts
```powershell
.\.venv\Scripts\python.exe tests\evaluate.py
.\.venv\Scripts\python.exe tests\holdout.py
```

## Features
- **Search with optional category filter:** Queries `data/qa.xml` using TF-IDF + cosine similarity (`norm="l2"` dot product) and optionally restricts ranking to one category while keeping full-corpus IDF weights.
- **Stemmed word highlighting:** Highlights words in matching questions and answers whose Porter stem matches the query (for example, `"removing"` highlights `"removed"`). Every text chunk is HTML-escaped with `markupsafe.escape()` *before* adding `<mark>` tags to prevent XSS.
- **Collapsible "Why this result?" panel:** Expandable `<details>` table under each result showing every unique processed query term, its document weight, query weight, and exact contribution to the cosine score (plus `not in vocab` labels for unknown terms). Any `±0.0001` rounding difference is adjusted on the largest contributor so the sum always matches the displayed score.
- **"Did you mean?" spelling suggestions:** Uses Python's `difflib.get_close_matches()` against unstemmed words in `data/qa.xml` (so suggestions read `"precision"` instead of `"precis"`). Shown as a clickable link preserving any selected category — it never auto-corrects the user's query.
- **Browse questions page (`/browse`):** Lists all 30 Q&A records grouped across the 6 categories with category jump links, record IDs, keywords, and an `Ask in Search →` link back to the search page.

## Screenshots
Replace the placeholder paths below with captured screenshots before final submission:

- **Home page & search box:** `![Home Page](docs/screenshots/home.png)`
- **Best answer highlighted + other ranked results:** `![Search Results](docs/screenshots/results.png)`
- **"Why this result?" score breakdown panel:** `![Why This Result](docs/screenshots/why-panel.png)`
- **"Did you mean?" spelling suggestion:** `![Did You Mean](docs/screenshots/did-you-mean.png)`
- **Category filter applied:** `![Category Filter](docs/screenshots/category-filter.png)`
- **No-match / below-threshold message:** `![No Match](docs/screenshots/no-match.png)`
- **Browse questions page (`/browse`):** `![Browse Questions](docs/screenshots/browse.png)`
- **Mobile layout:** `![Mobile View](docs/screenshots/mobile.png)`

## Final Evaluation Results
Configuration in [retrieval.py](retrieval.py):
- Indexed text per record: `question + keywords + answer` (each once)
- `SIMILARITY_THRESHOLD = 0.20`
- `VOCAB_COVERAGE_THRESHOLD = 0.40` (at least 40% of processed query terms must exist in the TF-IDF vocabulary)
- `TOP_K = 5`

| Test Set | Queries | Precision@1 (thresholded) | MRR@5 | Unrelated Rejected |
| --- | :---: | :---: | :---: | :---: |
| **`tests/evaluate.py`** | 15 relevant + 5 unrelated | **10/15 (`0.6667`)** | **`0.7222`** | **4/5** |
| **`tests/holdout.py`** | 10 relevant + 5 unrelated | **7/10 (`0.7000`)** | **`0.8500`** | **5/5** |
| **Combined unrelated** | 10 unrelated total | — | — | **9/10** |

The earlier 7-query check in `retrieval.py` also passes 100%: all 5 relevant queries return `MATCH FOUND` with the expected record at Rank #1 (including ID 27 for *"How is XML retrieval different from plain text search?"* at `0.4508`), and both unrelated queries return `No relevant answer found`.

## Field-Weighting Experiment (and Why We Reverted It)
We tested two changes together against the original baseline:
1. **Field weighting:** repeating `<question>` and `<keywords>` twice (`question × 2 + keywords × 2 + answer × 1`).
2. **Vocabulary coverage check:** rejecting queries when `< 40%` of processed query terms are in the TF-IDF vocabulary.

| Test Set | Metric | Original Baseline | Field Weighting + Coverage | **Final (Coverage Only)** |
| --- | --- | :---: | :---: | :---: |
| **`tests/evaluate.py`** | Precision@1 | 10/15 (`0.6667`) | 10/15 (`0.6667`) | **10/15 (`0.6667`)** |
| **`tests/evaluate.py`** | MRR@5 | `0.7222` | `0.7111` | **`0.7222`** |
| **`tests/evaluate.py`** | Unrelated Rejected | 3/5 | 4/5 | **4/5** |
| **`tests/holdout.py`** | Precision@1 | 7/10 (`0.7000`) | 6/10 (`0.6000`) | **7/10 (`0.7000`)** |
| **`tests/holdout.py`** | MRR@5 | `0.8500` | `0.7333` | **`0.8500`** |
| **`tests/holdout.py`** | Unrelated Rejected | 4/5 | 5/5 | **5/5** |

**Why field weighting was reverted:**
- While field weighting boosted scores on queries that echoed `<question>`/`<keywords>` wording, it **hurt paraphrased queries** whose matching words live mostly in `<answer>`.
  - On `holdout.py`, ID 5 (*case folding*) flipped from **PASS (`0.2687`) → FAIL** because ID 20 (`0.2631`) outscored ID 5 (`0.2506`) on repeated `"match"`.
  - On `holdout.py`, ID 22 (*recall*) dropped from **rank 1 (`0.1790`) → rank 3 (`0.1327`)**.
  - On `evaluate.py`, ID 3 (*stemming*) dropped from **rank 2 (`0.1631`) → rank 3 (`0.1218`)**.
- The **40% vocabulary coverage check** alone kept the full false-positive improvement (`7/10 → 9/10` unrelated queries rejected — fixing *"flat car tire"* and *"tourist spots in Paris"*) with **zero regression** in Precision@1 or MRR@5. Therefore, we kept the coverage check and reverted field weighting.

## Known Limitations
- **Vocabulary / synonym mismatch:** Pure TF-IDF only matches shared word stems. Reworded queries using synonyms (e.g., `"proportion of returned search hits that are genuinely useful"` for *precision*, or `"function words"` for *stopwords*) can score low or rank poorly.
- **Boundary false positives:** One unrelated query (`"Best exercises to strengthen lower back muscles"`) still slips through at score `0.2441` (ID 20) because `2/5` processed terms (`best`, `lower`) exist in the corpus — meeting the `40%` coverage cutoff exactly.
- **No phrase / bigram matching:** Only unigrams are indexed, so multi-word concepts like `"word endings"` or `"exact phrase"` are treated as separate words.
- **Small static dataset:** `data/qa.xml` contains 30 curated IR records loaded once at server startup; edits to the XML file require restarting `app.py`.
- **No admin/edit UI or persistence:** By design (no database), users can search and filter records but cannot add/edit Q&A entries from the browser.
