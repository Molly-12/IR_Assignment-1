# IR Assignment 1 — End-to-End Information Retrieval System

*BITS Pilani — WILP — Information Retrieval Lab Assignment 1 (S2-25)*

A single-file Streamlit application that demonstrates an end-to-end IR pipeline:
text preprocessing, inverted indexing, phrase queries, dictionary trees, and
tolerant retrieval — every step exposed through an interactive front-end.

## Folder layout

```
IR Assignment 1/
├── app.py              ← the Streamlit application (single source of truth)
├── requirements.txt    ← Python dependencies
├── README.md           ← this file
└── data/               ← 10 sample .txt documents bundled with the app
    ├── 01_information_retrieval.txt
    ├── 02_machine_learning.txt
    ├── ...
    └── 10_search_engines.txt
```

## Installing dependencies

```bash
pip install -r requirements.txt
```

## Downloading NLTK data (one-time)

The first run needs three small NLTK corpora (≈ 30 MB total) for stop-words,
the Porter stemmer's punctuation tokenizer, and the WordNet lemmatizer.
The app *tries* to fetch them automatically; if your lab has internet
access the download is silent and instantaneous. If it fails (firewall /
proxy), the app falls back to a built-in English stop-word list and a
no-op lemmatiser so the rest of the workflow still runs.

To download manually:

```bash
python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt','punkt_tab','stopwords','wordnet','omw-1.4')]"
```

## Running the app

```bash
streamlit run app.py
```

Streamlit will print a local URL (e.g. `http://localhost:8501`) — open it in
a browser. The first run takes a few seconds to build the inverted index;
later runs are cached.

## What's inside the app (mapped to the rubric)

| Tab | Component | Marks |
|---|---|---|
| 📄 Documents              | Upload + preview                                    | (UI)  |
| 🧹 Preprocessing          | Tokenise, lowercase, stop-words, hyphens, stem/lemma + inference | 1.5 + 1 |
| 🗂️ Inverted index         | Term lookup, postings, position lists                | (B)   |
| 📝 Phrase queries         | Biword vs Positional index with side-by-side results | 1.5   |
| 🌳 BST vs B-Tree          | Timed comparison, configurable t and insert order    | 1.5   |
| 🔧 Tolerant retrieval     | Edit distance, k-gram wildcard, Soundex             | 1.5   |
| 📊 Inferences             | Compulsory discussion answers (G)                    | 1     |
| (Streamlit workflow)      | Single front-end driving everything                  | 1     |
| (Virtual lab usage)       | Run inside the lab and screenshot                    | 1     |
| **Total**                 |                                                      | **10**|

## Sidebar controls

* **Document source** — pick the bundled corpus or upload your own .txt files.
* **Preprocessing options** — toggle lowercase, stop-words, hyphen policy
  (`split` / `join` / `keep`) and normalisation (`stem` / `lemma` / `none`).
  Every tab re-renders against the chosen options.

## Troubleshooting

* **`No module named streamlit`** — run `pip install -r requirements.txt`.
* **`LookupError: Resource stopwords not found`** — run the manual NLTK
  download command above. The app will still work without it (using the
  built-in fallback) but the stop-word coverage will be slightly smaller.
* **Wildcard search returns nothing for `*ing`** — that's expected when
  stemming is on (Porter strips suffixes). Switch *Normalisation* to
  `none` in the sidebar and rerun.
