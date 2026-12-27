# Project Rules

## Project Overview
**Web-Based Intelligent Question Answering and XML-Based Information Retrieval System** (college Information Retrieval assessment).

## Tech Stack
- **Backend:** Python, Flask
- **IR / NLP:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`, `ENGLISH_STOP_WORDS`), snowballstemmer (`porter`)
- **Frontend:** Plain HTML, CSS, and JavaScript
- **Data Storage:** XML file (`data/qa.xml`)

## Strict Constraints
- **No database** (all Q&A data lives in `data/qa.xml`).
- **No paid APIs**.
- **No LLMs** (all retrieval and answering must use classical IR/NLP techniques).
- **No unrequested frameworks or heavy dependencies** (stick to the stack above).

## Code Quality Rules
- Keep code **simple, clear, and easy to follow**.
- Write **helpful comments** explaining what each important step does and why, because students must be able to explain every line during assessment.
- Prefer straightforward functions and clear variable names over clever abstractions or complex patterns.
- Keep XML parsing, IR/NLP logic, and Flask routing cleanly separated.

## Workflow Rules
1. **Build only the phase explicitly asked for.** Do not jump ahead or add extra features from later phases.
2. **Follow these rules in every task.**
3. **After completing each phase**, clearly tell the user:
   - What was created or changed
   - How to run it
   - How to test it
4. **Stop after reporting** and wait for the next phase instruction.

## Project Structure
```text
xml-qa-system/
├── rules.md        # Project guidelines (this file)
├── app.py          # Flask web server and routes
├── retrieval.py    # XML loading, text preprocessing, and IR/QA logic
├── data/
│   └── qa.xml      # Knowledge base stored in XML format
├── templates/      # HTML templates rendered by Flask
├── static/         # Plain CSS and JavaScript files
└── tests/          # Automated tests for retrieval and routes
```
