# EXPLAIN.md — Simple Guide to How This System Works

This guide explains our **Web-Based Intelligent Question Answering and XML-Based Information Retrieval System** in plain English so every student can explain the code, math, and evaluation during viva.

---

## 1. End-to-End Flow: From XML to Ranked Results

When you start `app.py` and ask a question in the browser, 7 simple steps happen:

1. **Load XML (`load_qa_records` in `retrieval.py`)**
   - Python's built-in `xml.etree.ElementTree` parses `data/qa.xml` (30 `<record>` entries).
   - For each record, we read `id`, `<category>`, `<question>`, `<answer>`, and `<keywords>`.
   - We join them into one string: `question + " " + keywords + " " + answer`.

2. **Preprocess every record (`preprocess_text`)**
   - Convert text to **lowercase** so `"Search"` and `"search"` match.
   - Replace **punctuation with spaces** so `"TF-IDF"` becomes `"tf idf"` instead of `"tfidf"`.
   - **Split** on whitespace into word tokens.
   - Remove **English stopwords** (`ENGLISH_STOP_WORDS` from scikit-learn, 318 common words like `"the"`, `"is"`, `"and"`).
   - Apply **Porter stemming** (`snowballstemmer.stemmer("porter")`) so `"indexing"`, `"indexed"`, and `"indexes"` all reduce to `"index"`.

3. **Build the TF-IDF Index once at startup (`build_index`)**
   - `TfidfVectorizer(norm="l2")` learns the vocabulary (**445 unique stemmed terms** across our 30 records), calculates IDF weights, converts each record into a numerical vector, and scales every vector to length **1.0**.

4. **Preprocess the user's query (`search`)**
   - When a user submits `GET /?q=...&category=...`, the query goes through the **exact same `preprocess_text()` steps** so query terms and document terms match cleanly.
   - If the query is empty or only contains stopwords/punctuation, return `"No relevant answer found"`.

5. **Vocabulary coverage check**
   - Count how many processed query terms actually appear in the fitted TF-IDF vocabulary.
   - Divide by total processed query terms: `coverage = in_vocab_count / len(query_terms)`.
   - If `coverage < 0.40` (less than 40%), the query is treated as out-of-domain and returns `"No relevant answer found"`. This stops unrelated queries like *"How to replace a flat car tire safely?"* (only `"flat"` matches, `1/5 = 20%`) from sneaking through.

6. **Compute similarity and rank**
   - Transform the processed query into an L2-normalized TF-IDF vector using `vectorizer.transform(...)`.
   - Multiply the document matrix by the query vector:
     `(tfidf_matrix @ query_vector.T).toarray().flatten()`
   - If the user chose a **category filter**, keep only records in that category (while keeping the IDF weights learned from all 30 records).
   - Sort from highest similarity score to lowest and take the top 5 (`TOP_K = 5`).

7. **Apply the confidence threshold and render the UI (`app.py`, `templates/index.html`)**
   - Only accept a match if **both** `coverage >= 0.40` **and** `top_score >= 0.20` (`SIMILARITY_THRESHOLD`).
   - If accepted: highlight Rank #1 as the **Best Answer**, and show any other results with `score > 0` below it.
   - If rejected: show **only** `"No relevant answer found"` with **no result cards**.

---

## 2. Worked TF-IDF and Cosine Similarity Example (Using Our Real Data)

We use the exact formulas scikit-learn's `TfidfVectorizer(norm="l2")` uses by default (`sublinear_tf=False`, `smooth_idf=True`, natural log `ln`):

- **Term Frequency:**
  $$\text{tf}(t, d) = \text{count of term } t \text{ in document } d$$
- **Smooth Inverse Document Frequency** ($N = 30$ records, $\text{df}(t)$ = number of records containing term $t$):
  $$\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
- **Raw TF-IDF weight:**
  $$w(t, d) = \text{tf}(t, d) \times \text{idf}(t)$$
- **L2 normalization** (scales vector length to 1):
  $$\hat{v}_i = \frac{v_i}{\sqrt{\sum_j v_j^2}}$$

### Example Query
- **User query:** `"What is the difference between precision and recall?"`
- **Processed query:** `"differ precis recal"` (3 terms; `"what"`, `"is"`, `"the"`, `"between"`, `"and"` are stopwords)
- **Vocabulary coverage:** all 3 terms exist in the 445-term vocabulary → `3 / 3 = 100%` (passes `>= 40%`).

### Step A: Query Vector
| Term $t$ | $\text{tf}_q$ | $\text{df}(t)$ across 30 records | $\text{idf}(t) = \ln\left(\frac{31}{1+\text{df}}\right) + 1$ | Raw weight $w_q$ | Normalized $\hat{q}_t = w_q / 4.3786$ |
| --- | :---: | :---: | :---: | :---: | :---: |
| `differ` | 1 | 8 | $\ln(31/9) + 1 = 2.2368$ | `2.2368` | **`0.5108`** |
| `precis` | 1 | 6 | $\ln(31/7) + 1 = 2.4881$ | `2.4881` | **`0.5682`** |
| `recal` | 1 | 4 | $\ln(31/5) + 1 = 2.8245$ | `2.8245` | **`0.6451`** |

Query L2 length:
$$\|q\| = \sqrt{2.2368^2 + 2.4881^2 + 2.8245^2} = 4.3786$$

Notice why `recal` gets the highest weight (`0.6451`): it appears in fewer documents ($\text{df}=4$) than `differ` ($\text{df}=8$), so it is more distinctive.

### Step B: Document Vector for Record ID 25 (*"What is the precision-recall tradeoff?"*)
After preprocessing, Record 25 has **49 tokens**, and the L2 length of its full raw TF-IDF vector across all terms in the record is:
$$\|d_{25}\| = 30.6003$$

For the 3 terms shared with the query:
| Term $t$ | $\text{tf}_{d25}$ | $\text{idf}(t)$ | Raw weight $w_{d25}$ | Normalized $\hat{d}_{25,t} = w_{d25} / 30.6003$ |
| --- | :---: | :---: | :---: | :---: |
| `differ` | 0 | `2.2368` | `0.0000` | **`0.0000`** |
| `precis` | 5 | `2.4881` | `12.4404` | **`0.4065`** |
| `recal` | 5 | `2.8245` | `14.1227` | **`0.4615`** |

*(All other terms in Record 25 have weight `0` in the query vector, so they contribute `0` to the dot product.)*

### Step C: Similarity Score (Dot Product)
$$\text{score}(d_{25}, q) = (0.0000 \times 0.5108) + (0.4065 \times 0.5682) + (0.4615 \times 0.6451)$$
$$= 0.0000 + 0.2310 + 0.2977 = \mathbf{0.5287}$$

That matches `retrieval.py`'s output for Record ID 25 (`0.5287`) exactly! Because `0.5287 >= 0.20` and coverage is `100% >= 40%`, Record 25 is returned as Rank #1 (**Best Answer**).

---

## 3. Why the Dot Product Equals Cosine Similarity

The general formula for cosine similarity between two vectors $d$ and $q$ is:
$$\cos(\theta) = \frac{d \cdot q}{\|d\| \times \|q\|}$$

Because we explicitly pass `norm="l2"` to `TfidfVectorizer(norm="l2")`:
- Every document vector already has length $\|d\| = 1$.
- Every transformed query vector already has length $\|q\| = 1$.

So the denominator becomes $1 \times 1 = 1$, and the formula simplifies to:
$$\cos(\theta) = \frac{d \cdot q}{1 \times 1} = d \cdot q$$

That is why `(tfidf_matrix @ query_vector.T).toarray().flatten()` gives the **exact same numbers** as `sklearn.metrics.pairwise.cosine_similarity` — and in our environment, it also avoids importing scikit-learn's blocked `_radius_neighbors_classmode` DLL.

---

## 4. Understanding Precision@1 and MRR

We evaluate our system on two separate test sets (`tests/evaluate.py` and `tests/holdout.py`) using reworded questions that do not copy the stored `<question>` text.

### Precision@1 (Thresholded)
- **Simple meaning:** Out of all relevant test queries, what fraction returned the **exact right record at Rank #1** *and* passed the threshold/coverage checks?
- **Formula:**
  $$\text{Precision@1} = \frac{\text{Number of relevant queries answered correctly at Rank \#1}}{\text{Total relevant queries}}$$
- **Our results:**
  - `evaluate.py`: `10 / 15 = 0.6667`
  - `holdout.py`: `7 / 10 = 0.7000`

### Mean Reciprocal Rank (MRR@5)
- **Simple meaning:** How high up in the top-5 list does the right answer appear on average? Rank #1 gives `1.0`, Rank #2 gives `0.5`, Rank #3 gives `1/3 ≈ 0.333`, and outside top 5 gives `0`.
- **Formula:**
  $$\text{MRR@5} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
- **Our results:**
  - `evaluate.py`: $(10 \times 1 + \frac{1}{2} + \frac{1}{3} + 3 \times 0) / 15 = 10.8333 / 15 = \mathbf{0.7222}$
  - `holdout.py`: $(8 \times 1 + \frac{1}{2} + 1 \times 0) / 10 = 8.5 / 10 = \mathbf{0.8500}$
  - *Notice why holdout MRR@5 (`0.8500`) is higher than Precision@1 (`0.7000`):* one holdout query (ID 22, *recall*) ranked the right record at **#1** (`RR = 1.0`), even though its score (`0.1790`) was just below the `0.20` cutoff so thresholded Precision@1 counted it as a miss.

### Unrelated Query Rejection
- Out of 10 total unrelated queries across both sets:
  - `evaluate.py`: **4 / 5** rejected
  - `holdout.py`: **5 / 5** rejected
  - **Combined: 9 / 10** correctly returned `"No relevant answer found"`.

---

## 5. Extra UI & Explainability Features (How Each Works)

All four features live in `app.py`, `templates/`, and `static/style.css` — they do **not** change `retrieval.py`, ranking order, or thresholds.

### A. Stemmed Word Highlighting (`highlight_matches` in `app.py`)
- When a result card is displayed, we take the set of processed query stems (for example, `{"remov", "stopword"}`).
- We split each question and answer with `re.split(r"([A-Za-z0-9]+)", text)` so every word, space, and punctuation mark stays in its exact place (so `"TF-IDF"` splits into `"TF"`, `"-"`, `"IDF"` just like our preprocessor does).
- **Security step (XSS prevention):** every single chunk is escaped with `markupsafe.escape()` *first*, turning `<`, `>`, `&`, and quotes into safe HTML entities (`&lt;`, `&gt;`, `&amp;`).
- If a word is not a stopword and its Porter stem (`STEMMER.stemWord(word.lower())`) is in the query stems, we wrap that **already-escaped** word in `<mark>...</mark>`. That is why searching `"removing"` safely highlights `"removed"` in yellow while `"Q&A"` stays safely escaped as `Q&amp;A`.

### B. Collapsible "Why this result?" Panel (`explain_result` in `app.py`)
- Under every result card, we render a native HTML `<details><summary>Why this result?</summary>...</details>` panel (keyboard-accessible, no extra JavaScript needed).
- For each **unique** processed query term (in query order), we look up:
  - `doc_weight` = that term's L2-normalized TF-IDF value in the record
  - `query_weight` = that term's L2-normalized TF-IDF value in the query
  - `contribution` = `doc_weight × query_weight`
- Terms not present in the TF-IDF vocabulary are shown with `0.0000` and a `not in vocab` label so students can immediately see which words were ignored.
- **How the rounding adjustment works:** in Python floats, exact unrounded contributions always add up to the exact unrounded cosine score. However, rounding each row to 4 decimal places separately can drift by `±0.0001` (for example, `0.2310 + 0.2976 = 0.5286` when the rounded cosine score is `0.5287`). After rounding every term contribution to 4 decimals, we compute:
  `diff = round(displayed_score - sum(rounded_contributions), 4)`
  If `diff` is non-zero, we add `diff` to the **largest contributing term** so the bottom row **Total** always matches the displayed cosine score exactly.

### C. "Did you mean?" Spelling Suggestions (`suggest_spelling` in `app.py`)
- At startup, `app.py` builds `DATASET_WORDS`: a sorted list of unique, lowercase, non-stopword alphabetic words (length ≥ 3) collected directly from `data/qa.xml`. We use **unstemmed** words so suggestions look like `"precision"` and `"recall"` instead of Porter stems like `"precis"` and `"recal"`.
- For each alphabetic word (length ≥ 3) in the user's query that is not a stopword and not already in `DATASET_WORDS`, we call `difflib.get_close_matches(word, DATASET_WORDS, n=1, cutoff=0.75)`.
- We intentionally do **not** skip words just because their Porter stem exists in the vocabulary — otherwise a typo like `"recal"` (which happens to be the stem of `"recall"`) would not get suggested as `"recall"`.
- If at least one word changes, the UI shows a clickable link (`Did you mean: precision and recall?`) that keeps any selected category filter. It **never auto-corrects** the search, so the user always sees what was actually queried.

### D. "Browse questions" Page (`browse` route + `templates/browse.html`)
- A top navigation bar (`Search` | `Browse questions`) links between `/` and `/browse`.
- `GET /browse` groups all 30 records from `RECORDS` by sorted `CATEGORIES` and passes them to `templates/browse.html`.
- The page provides category jump links at the top, a count badge per category (`5 records`), each record's `ID`, question, answer, and keywords, plus an **`Ask in Search →`** link that opens that exact question in the search page (with its category pre-selected).

---

## 6. 20 Likely Viva Questions (with Short, Clear Answers)

1. **Why use XML instead of a database for this project?**
   XML is structured, human-readable, portable, and directly demonstrates XML-based Information Retrieval using tags like `<category>`, `<question>`, `<answer>`, and `<keywords>`. For a small 30-record knowledge base, parsing XML into memory once at startup is fast and needs no database server.

2. **Which Python module parses `data/qa.xml`, and how does it work?**
   `xml.etree.ElementTree` (built into Python). `ET.parse()` reads the file into a tree, `getroot()` gets `<qa_dataset>`, `findall("record")` loops over every Q&A entry, and `findtext(...)` extracts each child tag's text.

3. **Why must queries and documents go through the exact same preprocessing steps?**
   Otherwise the same word could appear in different forms and fail to match — for example, a query with `"Indexing?"` wouldn't match a stored document containing `"index"` unless both are lowercased, stripped of punctuation, and stemmed identically.

4. **Why do we replace punctuation with a space instead of deleting it?**
   Deleting punctuation merges hyphenated words like `"TF-IDF"` into `"tfidf"`, which wouldn't match `"tf"` or `"idf"`. Replacing punctuation with a space splits `"TF-IDF"` cleanly into `"tf"` and `"idf"`.

5. **What is the difference between stemming and lemmatization? Which one does your project use?**
   Stemming chops word endings using heuristic rules (fast, not always real dictionary words, e.g., `"precision"` → `"precis"`). Lemmatization uses vocabulary and grammar rules to return valid dictionary words (slower). Our project uses the **Porter stemmer** from `snowballstemmer`.

6. **Why do we remove stopwords?**
   Words like `"the"`, `"is"`, and `"and"` appear in almost every document and carry very little topic meaning. Removing them shrinks the vocabulary, reduces noise, and lets TF-IDF focus on content words.

7. **What is TF-IDF in one sentence?**
   TF-IDF multiplies how often a term appears in one document (**TF**) by how rare that term is across all documents (**IDF**), so important, distinctive words get the highest scores.

8. **Why does scikit-learn add `+ 1` inside and outside the IDF formula?**
   Adding `1` inside $\frac{1+N}{1+\text{df}}$ (*smooth IDF*) prevents division by zero if a term has $\text{df}=0$, and adding `+ 1` outside prevents common words appearing in every document from getting a weight of exactly `0`.

9. **What is the Vector Space Model (VSM) in your app?**
   Every XML record and every user query is represented as a vector in a 445-dimensional space (one dimension per unique stemmed vocabulary term), weighted by TF-IDF. Relevance is measured by the angle between the vectors.

10. **Why is cosine similarity better than just counting matching words?**
    Counting raw overlaps favors long documents that mention words more times and treats common words the same as rare keywords. TF-IDF + cosine similarity weights rare terms higher and normalizes for document length.

11. **Why does your code use `tfidf_matrix @ query_vector.T` instead of `cosine_similarity()`?**
    Because `TfidfVectorizer(norm="l2")` scales every document and query vector to length 1, the dot product is mathematically identical to cosine similarity. It also avoids importing scikit-learn's `pairwise` module, whose `_radius_neighbors_classmode` DLL is blocked by Windows Application Control on this machine.

12. **Why do you have both `SIMILARITY_THRESHOLD = 0.20` and `VOCAB_COVERAGE_THRESHOLD = 0.40`?**
    If a user asks *"How to replace a flat car tire safely?"*, four words are unknown to the vocabulary and get ignored, leaving just `"flat"` (a rare word from `"flat-text"`), which creates a high fake cosine score (`0.3722`). Checking that at least **40%** of query terms exist in the vocabulary catches these out-of-domain queries, raising unrelated rejections from `7/10` to `9/10`.

13. **What happens if a user picks a category filter in the web app?**
    `retrieval.search()` keeps only records in that selected category when ranking and returning the top 5, while still using the IDF weights learned from the full 30-record dataset so term importance stays consistent.

14. **Why did you test field weighting (`question × 2, keywords × 2, answer × 1`) and then revert it?**
    We tested it on both `evaluate.py` and a separate `holdout.py`. Although it boosted scores on direct keyword queries, it hurt paraphrased queries that matched `<answer>` text — dropping holdout Precision@1 from `7/10` to `6/10` and MRR@5 from `0.8500` to `0.7333`. Keeping only the 40% coverage check gave us the better unrelated rejection (`9/10`) with zero ranking loss.

15. **What is the biggest weakness of this system and how would you improve it later?**
    The main weakness is **vocabulary/synonym mismatch** — for example, `"proportion of returned search hits that are genuinely useful"` doesn't share enough exact stems with `"fraction of retrieved documents that are relevant"` (precision, ID 21). In future work, we could improve recall with a small pure-Python IR synonym dictionary, richer `<keywords>` in `data/qa.xml`, or word bigrams (`ngram_range=(1, 2)`), always validating changes on the holdout set.

16. **How do you make word highlighting safe against HTML injection (XSS)?**
    `highlight_matches()` calls `markupsafe.escape()` on every text chunk *before* wrapping matching words in `<mark>` tags. That way, characters like `<`, `>`, or `&` from any record are always rendered as literal text (`&lt;`, `&gt;`, `&amp;`), never executed as HTML or JavaScript.

17. **Why do you adjust rounding in the "Why this result?" breakdown table?**
    The unrounded per-term products always equal the exact cosine similarity, but rounding each row to 4 decimal places separately can leave a tiny `±0.0001` rounding gap. Adding that difference to the largest contributing term ensures the table total always equals the displayed similarity score exactly.

18. **Why does "Did you mean?" use unstemmed words from `data/qa.xml` instead of `vectorizer.vocabulary_`?**
    `vectorizer.vocabulary_` stores Porter stems like `"precis"` and `"recal"`, which look broken to users. Matching with `difflib.get_close_matches()` against unstemmed words in `data/qa.xml` produces readable suggestions like `"precision"` and `"recall"`.

19. **Why does "Did you mean?" show a clickable link instead of auto-correcting the query?**
    Auto-correcting can silently change a valid technical term or give unexpected results without telling the user. Showing a clickable link preserves transparency and lets the user decide whether to re-run the suggested query (while keeping any selected category filter).

20. **How does the "Browse questions" page work without a database?**
    `app.py` already loads all 30 XML records into memory as `RECORDS` at startup. The `/browse` route simply groups that list by sorted category names and passes the groups to `templates/browse.html`, where each card also includes an `Ask in Search →` link back to `/`.
