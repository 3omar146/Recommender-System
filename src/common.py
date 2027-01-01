"""Shared settings and helpers. Every other file imports from here."""
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

# ---------------------------------------------------------------- folders
ROOT = Path(os.environ.get("NLP_PROJECT_DIR", Path(__file__).resolve().parents[1]))
RAW_DIR = ROOT / "data" / "raw"      # the Kaggle CSV goes here (laptop only)
ART_DIR = ROOT / "artifacts"         # clean data, weights, vectors, themes
RES_DIR = ROOT / "results"           # tables and figures for the report
JUDGE_SHEET = "judge_20_searches.csv"  # in results/, the only file there that we fill in by hand
for _d in (RAW_DIR, ART_DIR, RES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- settings
SEED = 42

# data
MIN_SUBCATEGORY = 20     # drop sub-categories with fewer products than this
BOILERPLATE_COUNT = 20   # drop sentences that appear in this many products
MAX_WORDS = 80           # words we keep from each product
MAX_NAME_WORDS = 20      # words we keep from each product name

# models
LABEL = "type"           # what our models learn to recognise, from the train products only
OUR_MODELS = ["rnn", "lstm", "gru", "transformer", "hmm", "sbertnet"]   # trained by us
TEXT_MODELS = ["sbert", "tfidf"]                                        # compare the text directly, no labels
MODELS = OUR_MODELS + TEXT_MODELS
SBERT_NAME = os.environ.get("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MODEL_LABELS = {"tfidf": "TF-IDF (baseline)", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU",
                "transformer": "Transformer", "hmm": "HMM",
                "sbertnet": "SBERT + our layer", "sbert": "SBERT as it comes"}

# themes and clusters
N_THEMES = 30            # products are grouped into this many themes
N_CLUSTERS = 8           # themes are grouped into this many clusters
NEAREST_THEMES = 2       # a query searches the clusters of its 2 nearest themes

PAD, UNK = 0, 1          # word ids 0 and 1 are reserved


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- text
_BOILERPLATE = re.compile(
    r"\bean code\s*:.*|\bfor queries\s*/\s*feedback.*|for beauty tips,? tricks & more visit\S*",
    re.S)


def _fix_odd_characters(match):
    """Broken encoding (like 'Ã‚Â') becomes a space. Real letters (like 'é') become plain ones."""
    run = match.group()
    if re.search("[ÃÂ€ƒ¢¬š„‚]", run):
        return " "
    plain = unicodedata.normalize("NFKD", run).encode("ascii", "ignore").decode()
    return plain if plain.strip() else " "


def clean_text(text):
    """The one cleaning function. Used for products AND for typed searches."""
    text = re.sub(r"<[^>]+>|https?://\S+", " ", str(text))
    text = re.sub(r"[^\x00-\x7f]+", _fix_odd_characters, text)
    text = re.sub(r"\s+", " ", text).lower()
    text = _BOILERPLATE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    """Lowercase words only. Numbers and punctuation are dropped."""
    return re.findall(r"[a-z]+", text.lower())


def to_ids(texts, vocab, max_words):
    """Turn texts into a table of word ids, padded with 0 on the right."""
    out = np.zeros((len(texts), max_words), dtype=np.int32)
    for i, text in enumerate(texts):
        ids = [vocab.get(w, UNK) for w in tokenize(text)[:max_words]] or [UNK]
        out[i, :len(ids)] = ids
    return out


# ---------------------------------------------------------------- saving and loading
def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def judged_by_hand(path):
    """True if this is the judging sheet and somebody has already filled in marks. We never replace that file."""
    path = Path(path)
    if path.name != JUDGE_SHEET or not path.exists():
        return False
    rows = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[1:]
    return any(row.strip() and not row.rstrip().endswith((",", ";", "\t")) for row in rows)


def need(path, made_by):
    """Give a helpful message when a file from an earlier step is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. Run {made_by} first, "
                                f"or download it with: python src/download_weights.py")
    return path


def load_products():
    df = pd.read_csv(need(ART_DIR / "products.csv", "src/prepare_data.py"), keep_default_na=False)
    return df


def rows_of(df, split):
    """Row numbers of one split. Row i of products.csv is row i of every vector file."""
    return np.flatnonzero((df["split"] == split).to_numpy())


def load_vocab():
    return load_json(need(ART_DIR / "vocab.json", "src/prepare_data.py"))


def normalize(x):
    """Make every row length 1, so a dot product is a cosine similarity."""
    if sp.issparse(x):
        norms = np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel())
        return sp.diags(1 / np.maximum(norms, 1e-9)) @ x
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def guesses_to_vectors(probabilities):
    """Turn a model's guesses (one probability per type) into a vector.

    With the square root, the cosine similarity of two vectors measures how much the two sets of
    guesses overlap. Tiny guesses are dropped, which makes the files about ten times smaller.
    """
    roots = np.sqrt(np.asarray(probabilities, dtype=np.float32))
    roots[(roots < 0.02) & (roots < roots.max(1, keepdims=True))] = 0
    return normalize(sp.csr_matrix(roots))


def vector_path(model, kind="text"):
    """kind='text' is name + description. kind='name' is the product name alone."""
    tail = "" if kind == "text" else "_names"
    if model == "tfidf":
        return ART_DIR / f"tfidf{tail}.npz"
    sparse, dense = ART_DIR / f"emb_{model}{tail}.npz", ART_DIR / f"emb_{model}{tail}.npy"
    return dense if model == "sbert" or (dense.exists() and not sparse.exists()) else sparse


def save_vectors(model, vectors, kind="text"):
    tail = "" if kind == "text" else "_names"
    if sp.issparse(vectors):
        name = f"tfidf{tail}.npz" if model == "tfidf" else f"emb_{model}{tail}.npz"
        sp.save_npz(ART_DIR / name, vectors.tocsr().astype(np.float32))
    else:
        np.save(ART_DIR / f"emb_{model}{tail}.npy", np.asarray(vectors, dtype=np.float16))  # half the size


def load_vectors(model, kind="text"):
    script = {"sbert": "src/run_sbert.py", "tfidf": "src/run_tfidf.py", "hmm": "src/train_hmm.py",
              "sbertnet": "src/train_sbertnet.py"}
    path = need(vector_path(model, kind), script.get(model, f"src/train_rnn.py --cell {model}"))
    return normalize(sp.load_npz(path).tocsr() if path.suffix == ".npz" else np.load(path))


def labels_of(products):
    """The types that exist in the train set, and each product's type as a number (-1 = not in train)."""
    values = products[LABEL].astype(str).to_numpy(object)
    labels = np.unique(values[rows_of(products, "train")])
    number = {label: i for i, label in enumerate(labels)}
    return labels, np.array([number.get(v, -1) for v in values])


def available_models():
    return [m for m in MODELS if vector_path(m).exists()]


def similarity(queries, products):
    """Cosine similarity table: one row per query, one column per product."""
    if sp.issparse(queries):                 # a full table on one side needs far less memory
        queries = queries.toarray()
    s = (products @ queries.T).T if sp.issparse(products) else queries @ products.T
    return np.ascontiguousarray(s, dtype=np.float32)
