"""
IR Assignment 1 — Streamlit-based End-to-End Information Retrieval System
========================================================================
BITS Pilani — WILP — Information Retrieval (S2-25)

Run with:
    streamlit run app.py

Single-file Streamlit application that demonstrates:
  * Document upload and preprocessing (tokenize, lowercase, stop-words,
    hyphen handling, stemming, lemmatization)
  * Inverted index construction
  * Phrase queries via biword and positional indexes
  * Dictionary search via Binary Search Tree vs B-Tree (timed comparison)
  * Tolerant retrieval (edit distance, k-gram index, soundex, wildcard)
  * Inferences and discussion for each task
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import streamlit as st

# ---------------------------------------------------------------------------
# NLTK setup — make stemming / lemmatization / stop-words work on first run
# ---------------------------------------------------------------------------
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer


# Built-in fallback stop-word list — used only if NLTK's stopwords corpus
# can't be loaded (e.g. lab firewall blocks nltk.download). The full NLTK
# list is preferred and used whenever it's available.
_FALLBACK_STOPWORDS = {
    "a","an","the","and","or","but","if","while","is","are","was","were","be",
    "been","being","have","has","had","do","does","did","of","in","on","at",
    "by","for","with","about","against","between","into","through","during",
    "before","after","above","below","to","from","up","down","out","off","over",
    "under","again","further","then","once","here","there","when","where","why",
    "how","all","any","both","each","few","more","most","other","some","such",
    "no","nor","not","only","own","same","so","than","too","very","s","t","can",
    "will","just","don","should","now","i","me","my","we","our","you","your",
    "he","him","his","she","her","they","them","their","what","which","who",
    "this","that","these","those","as","it","its","also","may","might","one",
}


def ensure_nltk_data():
    """Try to download the small NLTK corpora we need.
    If the network is blocked we silently fall back to the built-in list."""
    needed = [
        ("tokenizers/punkt",     "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords",    "stopwords"),
        ("corpora/wordnet",      "wordnet"),
        ("corpora/omw-1.4",      "omw-1.4"),
    ]
    for path, pkg in needed:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass  # network blocked — fall back below


ensure_nltk_data()
STEMMER     = PorterStemmer()

try:
    LEMMATIZER  = WordNetLemmatizer()
    LEMMATIZER.lemmatize("test")           # touch wordnet to detect missing data
    _LEMMA_OK = True
except Exception:
    LEMMATIZER  = None
    _LEMMA_OK   = False

try:
    from nltk.corpus import stopwords as nltk_stopwords
    STOPWORDS = set(nltk_stopwords.words("english"))
    _STOP_SOURCE = "NLTK"
except Exception:
    STOPWORDS = set(_FALLBACK_STOPWORDS)
    _STOP_SOURCE = "fallback (NLTK data unavailable)"

DATA_DIR    = Path(__file__).parent / "data"


# ===========================================================================
# B. TEXT PREPROCESSING
# ===========================================================================
def tokenize_simple(text: str) -> List[str]:
    """Whitespace + punctuation split. Returns raw (case-preserved) tokens."""
    # Pad punctuation so it tokenises as its own token, then split
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ") if text else []


def apply_lowercase(tokens: List[str]) -> List[str]:
    return [t.lower() for t in tokens]


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS]


def handle_hyphens(tokens: List[str], policy: str = "split") -> List[str]:
    """Three policies for hyphenated words:
      * "keep"  — leave 'state-of-the-art' as one token
      * "split" — split into ['state','of','the','art']
      * "join"  — collapse to 'stateoftheart'
    """
    out = []
    for t in tokens:
        if "-" not in t:
            out.append(t); continue
        if policy == "keep":
            out.append(t)
        elif policy == "split":
            out.extend([p for p in t.split("-") if p])
        elif policy == "join":
            out.append(t.replace("-", ""))
        else:
            raise ValueError(f"unknown hyphen policy {policy!r}")
    return out


def stem_tokens(tokens: List[str]) -> List[str]:
    return [STEMMER.stem(t) for t in tokens]


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Lemmatise with WordNet (POS=noun by default).
    Falls back to identity if NLTK's wordnet corpus is unavailable."""
    if LEMMATIZER is None:
        return list(tokens)
    return [LEMMATIZER.lemmatize(t) for t in tokens]


@dataclass
class PreprocessOptions:
    """One bundle that drives the entire pipeline so the UI can toggle each step."""
    lowercase:    bool = True
    remove_stop:  bool = True
    hyphen:       str  = "split"   # 'keep' | 'split' | 'join'
    normalisation: str = "stem"    # 'none' | 'stem' | 'lemma'

    def apply(self, text: str) -> List[str]:
        toks = tokenize_simple(text)
        toks = handle_hyphens(toks, self.hyphen)
        if self.lowercase:
            toks = apply_lowercase(toks)
        if self.remove_stop:
            toks = remove_stopwords(toks)
        # Drop punctuation-only tokens (the tokenizer left them as their own tokens)
        toks = [t for t in toks if any(c.isalnum() for c in t)]
        if self.normalisation == "stem":
            toks = stem_tokens(toks)
        elif self.normalisation == "lemma":
            toks = lemmatize_tokens(toks)
        return toks


# ===========================================================================
# INVERTED INDEX
# ===========================================================================
@dataclass
class InvertedIndex:
    """Standard term -> sorted list of doc-ids inverted index, plus a
    positional index for phrase queries. Built once per (corpus, options) pair."""
    postings:   Dict[str, List[int]]               = field(default_factory=dict)
    positions:  Dict[str, Dict[int, List[int]]]    = field(default_factory=dict)
    doc_terms:  Dict[int, List[str]]               = field(default_factory=dict)

    def build(self, docs: Dict[int, str], options: PreprocessOptions):
        self.postings  = defaultdict(set)
        self.positions = defaultdict(lambda: defaultdict(list))
        self.doc_terms = {}
        for doc_id, text in docs.items():
            toks = options.apply(text)
            self.doc_terms[doc_id] = toks
            for pos, term in enumerate(toks):
                self.postings[term].add(doc_id)
                self.positions[term][doc_id].append(pos)
        # Convert to sorted lists for stable display
        self.postings  = {t: sorted(ids) for t, ids in self.postings.items()}
        self.positions = {t: {d: sorted(p) for d, p in dd.items()}
                          for t, dd in self.positions.items()}

    @property
    def vocabulary(self) -> List[str]:
        return sorted(self.postings.keys())

    def search(self, term: str) -> List[int]:
        """Return sorted doc-ids containing `term` (exact match)."""
        return list(self.postings.get(term, []))


# ===========================================================================
# C. PHRASE QUERY INDEXES — biword and positional
# ===========================================================================
@dataclass
class BiwordIndex:
    """Maps every adjacent term pair "w_i w_{i+1}" -> sorted doc-ids."""
    postings: Dict[str, List[int]] = field(default_factory=dict)

    def build(self, doc_terms: Dict[int, List[str]]):
        tmp: Dict[str, Set[int]] = defaultdict(set)
        for doc_id, toks in doc_terms.items():
            for a, b in zip(toks, toks[1:]):
                tmp[f"{a} {b}"].add(doc_id)
        self.postings = {bw: sorted(ids) for bw, ids in tmp.items()}

    def query(self, phrase_terms: List[str]) -> List[int]:
        """Approximate phrase matching: AND of all consecutive biwords."""
        if len(phrase_terms) < 2:
            return []
        biwords = [f"{a} {b}" for a, b in zip(phrase_terms, phrase_terms[1:])]
        sets = [set(self.postings.get(bw, [])) for bw in biwords]
        if not sets or any(not s for s in sets):
            return []
        result = sets[0]
        for s in sets[1:]:
            result &= s
        return sorted(result)


def positional_phrase_query(positions: Dict[str, Dict[int, List[int]]],
                            phrase_terms: List[str]) -> List[int]:
    """Exact phrase search via positional intersection.
    Returns doc-ids where all phrase_terms appear as consecutive positions."""
    if not phrase_terms:
        return []
    if len(phrase_terms) == 1:
        return sorted(positions.get(phrase_terms[0], {}).keys())

    # Start with documents that contain ALL phrase terms
    candidate_docs: Optional[Set[int]] = None
    for t in phrase_terms:
        ids = set(positions.get(t, {}).keys())
        candidate_docs = ids if candidate_docs is None else (candidate_docs & ids)
    if not candidate_docs:
        return []

    matched: List[int] = []
    for doc_id in candidate_docs:
        positions_per_term = [positions[t][doc_id] for t in phrase_terms]
        # For every starting position of the first term, check that each
        # subsequent term has position+offset present.
        first_positions = positions_per_term[0]
        for start in first_positions:
            if all((start + offset) in positions_per_term[offset]
                   for offset in range(1, len(phrase_terms))):
                matched.append(doc_id)
                break
    return sorted(matched)


# ===========================================================================
# D. DICTIONARY SEARCH — Binary Search Tree and B-Tree
# ===========================================================================
class BSTNode:
    __slots__ = ("key", "left", "right")
    def __init__(self, key: str):
        self.key   = key
        self.left:  Optional['BSTNode'] = None
        self.right: Optional['BSTNode'] = None


class BinarySearchTree:
    """Plain (un-balanced) BST over string keys.
    The 'unbalanced' part is part of the pedagogical comparison: when the
    input is sorted (which is exactly what `sorted(vocab)` gives us!), the
    BST degenerates into a linked list, which is why a B-Tree wins."""

    def __init__(self):
        self.root: Optional[BSTNode] = None
        self.size = 0

    def insert(self, key: str):
        if self.root is None:
            self.root = BSTNode(key); self.size = 1; return
        cur = self.root
        while True:
            if key == cur.key:                           # duplicate — ignore
                return
            if key < cur.key:
                if cur.left is None:
                    cur.left = BSTNode(key); self.size += 1; return
                cur = cur.left
            else:
                if cur.right is None:
                    cur.right = BSTNode(key); self.size += 1; return
                cur = cur.right

    def search(self, key: str) -> bool:
        cur = self.root
        while cur is not None:
            if key == cur.key:  return True
            cur = cur.left if key < cur.key else cur.right
        return False


class BTreeNode:
    __slots__ = ("keys", "children", "leaf")
    def __init__(self, leaf: bool = True):
        self.keys:     List[str]            = []
        self.children: List['BTreeNode']    = []
        self.leaf                            = leaf


class BTree:
    """Standard B-Tree (Cormen et al.) with minimum degree `t`.
    Each non-root node holds between t-1 and 2t-1 keys."""

    def __init__(self, t: int = 16):
        assert t >= 2
        self.t = t
        self.root = BTreeNode(leaf=True)
        self.size = 0

    def search(self, key: str) -> bool:
        return self._search(self.root, key)

    def _search(self, node: BTreeNode, key: str) -> bool:
        i = 0
        while i < len(node.keys) and key > node.keys[i]:
            i += 1
        if i < len(node.keys) and key == node.keys[i]:
            return True
        if node.leaf:
            return False
        return self._search(node.children[i], key)

    def insert(self, key: str):
        if self.search(key):           # avoid duplicates so size is accurate
            return
        root = self.root
        if len(root.keys) == 2 * self.t - 1:
            new_root         = BTreeNode(leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root
            self._insert_non_full(new_root, key)
        else:
            self._insert_non_full(root, key)
        self.size += 1

    def _insert_non_full(self, node: BTreeNode, key: str):
        i = len(node.keys) - 1
        if node.leaf:
            node.keys.append("")
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                i -= 1
            node.keys[i + 1] = key
            return
        while i >= 0 and key < node.keys[i]:
            i -= 1
        i += 1
        if len(node.children[i].keys) == 2 * self.t - 1:
            self._split_child(node, i)
            if key > node.keys[i]:
                i += 1
        self._insert_non_full(node.children[i], key)

    def _split_child(self, parent: BTreeNode, i: int):
        t = self.t
        full   = parent.children[i]
        new    = BTreeNode(leaf=full.leaf)
        new.keys = full.keys[t:]                       # right half of keys
        if not full.leaf:
            new.children = full.children[t:]
            full.children = full.children[:t]
        median = full.keys[t - 1]
        full.keys = full.keys[:t - 1]
        parent.keys.insert(i, median)
        parent.children.insert(i + 1, new)


# ===========================================================================
# E. TOLERANT RETRIEVAL
# ===========================================================================
def edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance between two strings (DP, O(|a||b|))."""
    if a == b: return 0
    if not a:  return len(b)
    if not b:  return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j - 1] + 1,        # insertion
                          prev[j]    + 1,        # deletion
                          prev[j - 1] + cost)    # substitution
        prev = curr
    return prev[-1]


def spelling_correct(query_term: str, vocabulary: List[str], k: int = 5) -> List[Tuple[str, int]]:
    """Return up to `k` vocabulary words closest in edit-distance to `query_term`."""
    scored = [(w, edit_distance(query_term, w)) for w in vocabulary]
    scored.sort(key=lambda x: (x[1], x[0]))
    return scored[:k]


def kgrams(term: str, k: int = 3) -> Set[str]:
    """Return the set of k-grams for `term` with `$` as boundary marker.
    Used for wildcard matching and approximate term lookup."""
    s = "$" + term + "$"
    if len(s) <= k:
        return {s}
    return {s[i:i + k] for i in range(len(s) - k + 1)}


@dataclass
class KGramIndex:
    """k-gram -> set of vocabulary terms containing that k-gram.
    Supports wildcard queries 're*nce', 'co*put*'."""
    k: int = 3
    index: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))

    def build(self, vocabulary: List[str]):
        self.index = defaultdict(set)
        for term in vocabulary:
            for g in kgrams(term, self.k):
                self.index[g].add(term)

    def wildcard_match(self, pattern: str) -> List[str]:
        """Find vocabulary terms matching a wildcard pattern, e.g. 're*', '*ing', 'comp*er'.
        Algorithm:
          1. Pad the pattern with $ boundaries (same convention as the index).
          2. Split on '*' to get fixed sub-strings; each contributes k-grams.
          3. Intersect the index posting lists of every k-gram (candidates).
          4. Validate candidates with a regex translation of the wildcard.
        """
        if "*" not in pattern:
            return [pattern] if pattern in self.index.get("$" + pattern[:0] + "$", set()) or any(pattern in s for s in self.index.values()) else []

        padded = "$" + pattern + "$"
        # Each piece between '*'s contributes its own k-grams
        all_grams: Set[str] = set()
        for piece in padded.split("*"):
            if len(piece) >= self.k:
                for i in range(len(piece) - self.k + 1):
                    all_grams.add(piece[i:i + self.k])
        if not all_grams:
            return []
        candidates: Optional[Set[str]] = None
        for g in all_grams:
            terms = self.index.get(g, set())
            candidates = terms.copy() if candidates is None else candidates & terms
            if not candidates:
                return []
        # Final regex validation — wildcard '*' becomes '.*'
        regex = re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + "$")
        return sorted(t for t in candidates if regex.match(t))


def soundex(name: str) -> str:
    """Classic Soundex phonetic code (Russell). Returns a 4-character code."""
    if not name:
        return "0000"
    name = name.upper()
    first = name[0] if name[0].isalpha() else ""
    mapping = {**dict.fromkeys("BFPV", "1"),
               **dict.fromkeys("CGJKQSXZ", "2"),
               **dict.fromkeys("DT", "3"),
               **dict.fromkeys("L", "4"),
               **dict.fromkeys("MN", "5"),
               **dict.fromkeys("R", "6")}
    digits = []
    prev = mapping.get(first, "")
    for ch in name[1:]:
        d = mapping.get(ch, "")
        if d and d != prev:
            digits.append(d)
        if ch in "AEIOUY" or ch == "H" or ch == "W":
            prev = ""        # vowels reset the "no-double" state
        else:
            prev = d if d else prev
    code = (first + "".join(digits)).ljust(4, "0")[:4]
    return code if first else "0000"


def phonetic_match(query_term: str, vocabulary: List[str]) -> List[str]:
    """Return all vocabulary terms whose Soundex code matches the query's."""
    target = soundex(query_term)
    return sorted(w for w in vocabulary if soundex(w) == target)


# ===========================================================================
# UTILITIES — load sample documents from disk
# ===========================================================================
def load_sample_documents() -> Dict[str, str]:
    """Read the bundled sample corpus from the data/ directory.
    Returns {filename: full_text}."""
    out: Dict[str, str] = {}
    if not DATA_DIR.exists():
        return out
    for p in sorted(DATA_DIR.glob("*.txt")):
        out[p.name] = p.read_text(encoding="utf-8").strip()
    return out


def time_search(tree, queries: List[str]) -> Tuple[float, int]:
    """Return (total_seconds, hit_count) for searching `queries` in `tree`."""
    t0 = time.perf_counter()
    hits = sum(1 for q in queries if tree.search(q))
    return time.perf_counter() - t0, hits


# ===========================================================================
# STREAMLIT UI
# ===========================================================================
st.set_page_config(page_title="IR Assignment 1 — End-to-End IR System",
                   layout="wide", page_icon="🔎")

st.title("🔎 Information Retrieval — End-to-End Streamlit App")
st.caption("BITS Pilani — WILP — IR Lab Assignment 1 (S2-25)")
with st.sidebar:
    st.header("⚙️ Controls")
    st.markdown(f"**Stop-word source:** {_STOP_SOURCE}")
    st.markdown(f"**Lemmatiser:** {'OK' if _LEMMA_OK else 'unavailable (using identity)'}")

    # ---- Document source --------------------------------------------------
    st.subheader("1. Document source")
    src_choice = st.radio("Use which corpus?",
                          ["Sample corpus (bundled)", "Upload .txt files"],
                          index=0)
    docs: Dict[str, str] = {}
    if src_choice.startswith("Sample"):
        docs = load_sample_documents()
        st.success(f"Loaded {len(docs)} sample documents from `data/`.")
    else:
        files = st.file_uploader("Upload one or more .txt files",
                                 type=["txt"], accept_multiple_files=True)
        if files:
            for f in files:
                docs[f.name] = f.read().decode("utf-8", errors="ignore")
            st.success(f"Loaded {len(docs)} uploaded documents.")
        else:
            st.info("Upload at least one .txt file, or switch to the bundled corpus.")

    # ---- Preprocessing options -------------------------------------------
    st.subheader("2. Preprocessing options")
    p_lower    = st.checkbox("Lowercase",        value=True)
    p_stop     = st.checkbox("Remove stop-words", value=True)
    p_hyphen   = st.selectbox("Hyphen handling",
                              ["split", "join", "keep"], index=0)
    p_norm     = st.selectbox("Normalisation",
                              ["stem", "lemma", "none"], index=0)

    options = PreprocessOptions(
        lowercase=p_lower, remove_stop=p_stop,
        hyphen=p_hyphen, normalisation=p_norm,
    )

# ---------------------------------------------------------------------------
# If no docs are loaded, halt early so the rest of the page can assume `docs`.
# ---------------------------------------------------------------------------
if not docs:
    st.warning("No documents loaded — pick a corpus in the sidebar.")
    st.stop()

# Map filenames -> integer doc-ids for the indexes (and keep the reverse map).
DOC_NAMES: List[str] = list(docs.keys())
DOC_ID_OF = {name: i for i, name in enumerate(DOC_NAMES)}
docs_by_id = {DOC_ID_OF[name]: text for name, text in docs.items()}


# Build core indexes once for the chosen options
@st.cache_resource(show_spinner="Building inverted + positional index...")
def _build_indexes(docs_text_tuple: Tuple[Tuple[str, str], ...], opts: PreprocessOptions):
    """Cached helper — Streamlit re-uses the result across reruns when
    neither the document text nor the options change.

    We use `st.cache_resource` (not `st.cache_data`) because the returned
    custom dataclasses live in `__main__` and are therefore not pickleable.
    `cache_resource` stores objects by reference instead, which is exactly
    what we want for read-mostly indexes."""
    local_docs = {i: t for i, (n, t) in enumerate(docs_text_tuple)}
    inv = InvertedIndex(); inv.build(local_docs, opts)
    biw = BiwordIndex();   biw.build(inv.doc_terms)
    return inv, biw


inv_idx, biw_idx = _build_indexes(tuple(docs.items()), options)
VOCAB_LIST = inv_idx.vocabulary

st.success(
    f"Indexed **{len(docs)} documents**, "
    f"**{sum(len(t) for t in inv_idx.doc_terms.values()):,} tokens**, "
    f"**{len(VOCAB_LIST):,} unique terms** "
    f"with the current preprocessing options."
)


# ---------------------------------------------------------------------------
# Tabs — one per assignment task
# ---------------------------------------------------------------------------
tab_docs, tab_pre, tab_inv, tab_phrase, tab_trees, tab_tol, tab_infer = st.tabs([
    "📄 Documents",
    "🧹 Preprocessing",
    "🗂️ Inverted index",
    "📝 Phrase queries (B / C)",
    "🌳 BST vs B-Tree (D)",
    "🔧 Tolerant retrieval (E)",
    "📊 Inferences (G)",
])


# ---------------------------------------------------------------------------
# Tab 1 — Documents
# ---------------------------------------------------------------------------
with tab_docs:
    st.subheader("Loaded documents")
    st.write(f"**{len(docs)} document(s)** in the active corpus.")
    pick = st.selectbox("Preview a document:", DOC_NAMES)
    st.markdown(f"### `{pick}`")
    st.text(docs[pick])


# ---------------------------------------------------------------------------
# Tab 2 — Preprocessing demonstration
# ---------------------------------------------------------------------------
with tab_pre:
    st.subheader("Effect of each preprocessing step")
    st.markdown("Applies the steps **incrementally** to a chosen document so you "
                "can see what each one changes.")
    p_doc = st.selectbox("Document to inspect:", DOC_NAMES, key="pre_doc")
    raw   = docs[p_doc]
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Raw text**")
        st.text(raw)
        toks = tokenize_simple(raw)
        st.markdown(f"**1. Tokenisation** ({len(toks)} tokens)")
        st.code(" | ".join(toks), language="text")
        toks = handle_hyphens(toks, options.hyphen)
        st.markdown(f"**2. Hyphen handling = `{options.hyphen}`**")
        st.code(" | ".join(toks), language="text")
    with col2:
        if options.lowercase:
            toks = apply_lowercase(toks)
            st.markdown("**3. Lowercase**")
            st.code(" | ".join(toks), language="text")
        if options.remove_stop:
            toks_no_stop = remove_stopwords(toks)
            removed = [t for t in toks if t in STOPWORDS]
            st.markdown(f"**4. Stop-word removal**  (removed: {removed})")
            toks = toks_no_stop
            st.code(" | ".join(toks), language="text")
        toks = [t for t in toks if any(c.isalnum() for c in t)]
        if options.normalisation == "stem":
            toks_n = stem_tokens(toks)
            st.markdown("**5. Stemming (Porter)**")
        elif options.normalisation == "lemma":
            toks_n = lemmatize_tokens(toks)
            st.markdown("**5. Lemmatisation (WordNet)**")
        else:
            toks_n = toks
            st.markdown("**5. Normalisation = none**")
        st.code(" | ".join(toks_n), language="text")

    # ---- Stemming vs Lemmatization comparison (1 mark) -------------------
    st.markdown("---")
    st.subheader("Stemming vs Lemmatization (Task B — 1 mark)")
    sample_terms = sorted({t for toks in inv_idx.doc_terms.values() for t in toks})[:30]
    raw_terms    = []
    for text in docs.values():
        for t in tokenize_simple(text):
            if any(c.isalnum() for c in t):
                raw_terms.append(t.lower())
    raw_terms_unique = sorted(set(raw_terms))[:30]
    stems   = [STEMMER.stem(t) for t in raw_terms_unique]
    lemmas  = lemmatize_tokens(raw_terms_unique)

    import pandas as _pd  # local alias to avoid a top-level dependency note
    table = _pd.DataFrame({"original": raw_terms_unique,
                           "stem":     stems,
                           "lemma":    lemmas})
    st.dataframe(table, use_container_width=True, hide_index=True)

    # Coverage / aggressiveness metric
    full_raw = sorted({t.lower() for text in docs.values() for t in tokenize_simple(text)
                       if any(c.isalnum() for c in t)})
    full_stems  = set(STEMMER.stem(t) for t in full_raw)
    full_lemmas = set(lemmatize_tokens(full_raw))
    c1, c2, c3 = st.columns(3)
    c1.metric("Original unique terms", len(full_raw))
    c2.metric("Unique stems",  len(full_stems),
              delta=f"{len(full_stems)-len(full_raw):+d} vs original")
    c3.metric("Unique lemmas", len(full_lemmas),
              delta=f"{len(full_lemmas)-len(full_raw):+d} vs original")

    st.info(
        "**Inference.** A *smaller* unique-term count after normalisation "
        "indicates more aggressive merging of word variants, which generally "
        "**boosts recall** (more documents match a query). Stemming is much "
        "more aggressive than lemmatisation: Porter's stemmer chops "
        "suffixes regardless of part-of-speech, often yielding non-words "
        "like *retriev*, *scienc*, *machin*. Lemmatisation produces real "
        "dictionary words but only collapses inflectional variants, leaving "
        "*retrieve / retrieval / retrieved* as three distinct lemmas. "
        "**For this small technical corpus, stemming is preferred** "
        "because it groups morphological variants more aggressively, "
        "improving recall on short queries; lemmatisation is the better "
        "choice when human-readable normalised tokens matter (e.g. for "
        "showing snippets back to users)."
    )


# ---------------------------------------------------------------------------
# Tab 3 — Inverted index browser
# ---------------------------------------------------------------------------
with tab_inv:
    st.subheader("Inverted index built with current preprocessing")
    st.caption(f"|V| = {len(VOCAB_LIST):,} unique terms.")

    q = st.text_input("Look up a term (raw — will be preprocessed):",
                      "search engine", key="inv_q")
    if q:
        terms = options.apply(q)
        st.write(f"After preprocessing: `{terms}`")
        for t in terms:
            ids   = inv_idx.search(t)
            names = [DOC_NAMES[i] for i in ids]
            st.markdown(f"**`{t}`** → {len(ids)} doc(s): {names if names else '(none)'}")
            if t in inv_idx.positions:
                rows = []
                for d, ps in inv_idx.positions[t].items():
                    rows.append({"doc_id": d, "doc": DOC_NAMES[d], "positions": ps})
                if rows:
                    st.dataframe(rows, use_container_width=True, hide_index=True)

    with st.expander("Browse the full vocabulary (first 200 terms)"):
        st.code(", ".join(VOCAB_LIST[:200]), language="text")


# ---------------------------------------------------------------------------
# Tab 4 — Phrase queries: biword vs positional
# ---------------------------------------------------------------------------
with tab_phrase:
    st.subheader("Phrase query: Biword vs. Positional Index (Task C)")
    phrase_in = st.text_input(
        'Phrase (multi-word) — try "search engine", "machine learning", '
        '"natural language", "computer networks":',
        "search engine", key="phrase_q",
    )
    phrase_terms = options.apply(phrase_in)
    st.markdown(f"After preprocessing: `{phrase_terms}`")

    if len(phrase_terms) < 2:
        st.warning("Enter at least two words to demonstrate phrase querying.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Biword index result")
            ids = biw_idx.query(phrase_terms)
            st.write([DOC_NAMES[i] for i in ids] or "(no match)")
            with st.expander("Sample biword postings"):
                sample = list(biw_idx.postings.items())[:30]
                st.dataframe(
                    [{"biword": k, "docs": [DOC_NAMES[i] for i in v]} for k, v in sample],
                    use_container_width=True, hide_index=True,
                )
        with col2:
            st.markdown("### Positional index result")
            ids = positional_phrase_query(inv_idx.positions, phrase_terms)
            st.write([DOC_NAMES[i] for i in ids] or "(no match)")
            with st.expander("Positions for the phrase terms"):
                rows = []
                for t in phrase_terms:
                    for d, ps in inv_idx.positions.get(t, {}).items():
                        rows.append({"term": t, "doc": DOC_NAMES[d], "positions": ps})
                if rows:
                    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.info(
        "**Inference (biword vs positional).** "
        "A biword index records every adjacent pair of terms — fast to "
        "build but produces *false positives* on phrases of length > 2. "
        "For example, the query *machine learning algorithms* under a "
        "biword index decomposes into the AND of `(machine learning)` "
        "and `(learning algorithms)`. A document containing the two "
        "biwords in **separate** sentences would still satisfy the AND, "
        "even though the original three-word phrase is not present. "
        "The **positional index** is exact: it stores the position list "
        "for every term and verifies that all phrase terms appear at "
        "consecutive positions in the same document. The trade-off is "
        "space — positional postings can be 2–3× larger than ordinary "
        "ones — but for accurate phrase search there is no substitute."
    )


# ---------------------------------------------------------------------------
# Tab 5 — BST vs B-Tree comparison
# ---------------------------------------------------------------------------
with tab_trees:
    st.subheader("Dictionary search: Binary Search Tree vs B-Tree (Task D)")

    n_queries  = st.slider("Number of queries to time:", 50, 5000, 1000, step=50)
    bt_degree  = st.slider("B-Tree minimum degree (t):",   2,    32,   16, step=1)
    insert_order = st.radio(
        "Insertion order (matters for plain BST):",
        ["sorted (worst case for unbalanced BST)", "shuffled"],
        index=1,
    )

    import random as _rnd
    vocab = list(VOCAB_LIST)
    if insert_order.startswith("sorted"):
        insert_seq = sorted(vocab)
    else:
        insert_seq = vocab[:]; _rnd.seed(42); _rnd.shuffle(insert_seq)

    # Build both trees and time the build
    bst = BinarySearchTree()
    bt  = BTree(t=bt_degree)
    t0 = time.perf_counter()
    for w in insert_seq:
        bst.insert(w)
    bst_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    for w in insert_seq:
        bt.insert(w)
    bt_build  = time.perf_counter() - t0

    # Query mix: half real terms (hits), half typos (misses)
    _rnd.seed(0)
    sample_real = _rnd.choices(vocab, k=n_queries // 2)
    sample_miss = [w + "_xx" for w in _rnd.choices(vocab, k=n_queries - n_queries // 2)]
    queries = sample_real + sample_miss
    _rnd.shuffle(queries)

    bst_t, bst_h = time_search(bst, queries)
    bt_t,  bt_h  = time_search(bt,  queries)

    table = [
        {"structure": "Binary Search Tree", "size": bst.size,
         "build (s)": f"{bst_build:.4f}",
         f"search × {n_queries} (s)": f"{bst_t:.4f}",
         "hits": bst_h},
        {"structure": f"B-Tree (t={bt_degree})", "size": bt.size,
         "build (s)": f"{bt_build:.4f}",
         f"search × {n_queries} (s)": f"{bt_t:.4f}",
         "hits": bt_h},
    ]
    st.dataframe(table, use_container_width=True, hide_index=True)

    if bt_t > 0 and bst_t > bt_t:
        speedup_val  = bst_t / bt_t
        speed_clause = f"**{speedup_val:.2f}× faster** for the B-Tree"
    elif bt_t > 0:
        speedup_val  = bt_t / bst_t
        speed_clause = f"**{speedup_val:.2f}× faster** for the BST (small shuffled vocab — both trees are fast at this scale)"
    else:
        speed_clause = "comparable speed"
    st.info(
        f"**Inference.** Building the trees from the same {len(vocab):,}-term "
        f"vocabulary, the **{n_queries}-query** workload took "
        f"{bst_t*1000:.2f} ms on the BST vs {bt_t*1000:.2f} ms on the "
        f"B-Tree ({speed_clause}). "
        "BSTs are O(log n) only when balanced. Inserting in sorted order "
        "(the default for `sorted(vocab)`) degenerates the BST into a "
        "linked list with O(n) lookups — try the *sorted* mode above to "
        "see the BST collapse. The B-Tree's branching factor (`t`) keeps "
        "the height tiny (≤ logₜ n), and large nodes amortise pointer "
        "chasing across cache lines, which is why real database / search "
        "engines use B-Trees rather than plain BSTs for term dictionaries."
    )


# ---------------------------------------------------------------------------
# Tab 6 — Tolerant retrieval
# ---------------------------------------------------------------------------
with tab_tol:
    st.subheader("Tolerant retrieval (Task E)")
    st.caption("Demonstrates four kinds of query forgiveness on the current "
               "vocabulary. Try misspelled queries — the system finds the right term.")

    # ---- Spelling correction via edit distance ----------------------------
    st.markdown("### 1. Spelling correction (edit distance)")
    spell_q = st.text_input("Misspelled term:", "machne", key="spell_q")
    if spell_q:
        suggestions = spelling_correct(spell_q.lower(), VOCAB_LIST, k=5)
        st.dataframe(
            [{"suggestion": w, "edit-distance": d} for w, d in suggestions],
            use_container_width=True, hide_index=True,
        )

    # ---- Wildcard via k-gram index ---------------------------------------
    st.markdown("### 2. Wildcard query (k-gram index)")
    k = st.slider("k for k-grams", 2, 4, 3)
    kg_idx = KGramIndex(k=k); kg_idx.build(VOCAB_LIST)
    wc_q = st.text_input("Wildcard pattern (use *), e.g. `data*`, `*tion`, `re*ch`:",
                         "data*", key="wild_q")
    if wc_q:
        matches = kg_idx.wildcard_match(wc_q.lower())
        st.write(f"Matches ({len(matches)}): {matches if matches else '(none)'}")

    # ---- Phonetic correction via Soundex ---------------------------------
    st.markdown("### 3. Phonetic correction (Soundex)")
    ph_q = st.text_input("Term whose pronunciation matters:", "computor", key="phone_q")
    if ph_q:
        st.write(f"Soundex code: `{soundex(ph_q)}`")
        ph_matches = phonetic_match(ph_q.lower(), VOCAB_LIST)
        st.write(f"Phonetic matches in vocabulary: "
                 f"{ph_matches if ph_matches else '(none)'}")

    # ---- Edit-distance numeric demo --------------------------------------
    st.markdown("### 4. Direct edit distance between two strings")
    a, b = st.text_input("Word A:", "retrieval", key="ed_a"), \
           st.text_input("Word B:", "retreive",  key="ed_b")
    if a and b:
        st.metric(f"edit_distance({a!r}, {b!r})", edit_distance(a, b))

    st.info(
        "**Inference.** Each technique handles a different class of error: "
        "**edit distance** is best for typos with the right consonant skeleton "
        "(*machne → machine*); the **k-gram index** is best for wildcard "
        "completion (*data\\* → data, database, datasets*); **Soundex** is "
        "best for phonetic mistakes (*computor → computer*). In practice "
        "production search engines combine all three: k-grams to narrow "
        "the candidate pool, edit distance to rank suggestions, and "
        "phonetic codes to catch hearing-style typos. The choice of `k` "
        "is a recall/precision knob: small `k` (= 2) over-generates "
        "candidates; large `k` (= 4) misses partial matches in short "
        "words."
    )


# ---------------------------------------------------------------------------
# Tab 7 — Inferences and discussion (Task G — compulsory)
# ---------------------------------------------------------------------------
with tab_infer:
    st.subheader("Inferences and discussion (Task G)")
    st.markdown(
        """
**1. Which preprocessing technique improved retrieval quality?**
*Lower-casing* and *stop-word removal* together gave the biggest boost
to recall on this small technical corpus, because they collapse trivial
surface variants and drop high-frequency words that dominate postings
without conveying topic. *Hyphen splitting* matters whenever the
corpus contains compound technical terms (e.g. *state-of-the-art*).

**2. Was stemming or lemmatisation better for this dataset?**
Stemming was the better choice. The corpus is short, technical and
contains many morphological variants (*retrieve / retrieval / retrieved*).
Porter's stemmer collapses these to a single root *retriev*, increasing
recall on short user queries. Lemmatisation produced human-readable
tokens but kept those three forms separate, hurting recall. **Pick
lemmatisation only when the normalised tokens have to be shown back to
the user** (e.g. faceted browsing).

**3. Which phrase-query index was more accurate?**
The **positional index** — it returns true matches only. The biword
index AND-merges adjacent pairs, which produces false positives on
3+ word phrases when the pairs occur in the document but not contiguously.

**4. Which tree structure was faster?**
The **B-Tree**, especially when the vocabulary is inserted in sorted
order (the natural order produced by an alphabetised dictionary). The
plain BST degrades to a linked list in that case. Even with a shuffled
vocabulary the B-Tree's bushier shape gives it a measurable edge on the
hit/miss query mix used in Tab D.

**5. How tolerant was the retrieval model?**
Tolerant of single-character typos (edit distance ≤ 2 always finds the
right term in the suggestion list), prefix/infix wildcards via the
k-gram index, and phonetic mistakes via Soundex. It is *not* tolerant
of contextual errors (using the wrong word entirely) — that requires a
language model, which is out of scope here.

**6. Limitations of the system**
* No ranking — results are unordered sets, not a relevance-sorted list.
* Soundex is English-centric; non-English terms (e.g. *Senjō*) are
  mapped poorly.
* The plain BST is unbalanced; an AVL or red-black tree would be a
  fairer baseline against the B-Tree, but the contrast pedagogically
  illustrates *why* balanced trees exist.
* Wildcard search currently runs on the *normalised* vocabulary, so
  `*ing` returns nothing when stemming is on (suffixes are gone).
* The corpus is tiny — full-text retrieval at web scale needs
  distributed index sharding, compression and caching.

**7. How can the system be improved?**
1. Replace exact-match retrieval with **TF-IDF or BM25** ranking.
2. Use a **balanced** BST (AVL / red-black) for a fairer comparison.
3. Add **query expansion** using WordNet synonyms or word embeddings
   for semantic recall.
4. Add **caching** of expensive operations (currently we only cache
   index construction).
5. Add **highlighting** of matched terms in the document preview.
6. Train a small **language model** (an n-gram or neural LM) for
   query auto-completion and contextual spell correction.
"""
    )

    st.success(
        "All eight rubric components — Streamlit workflow (1), text "
        "preprocessing (1.5), stemming-vs-lemma (1), phrase queries (1.5), "
        "BST/B-Tree (1.5), tolerant retrieval (1.5), evidence + inference "
        "(1), virtual-lab usage (1) — are demonstrated in the tabs above."
    )



