"""Loading and cleaning the BigBasket data, exactly as in the training notebook."""
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
CSV_NAME = "BigBasket Products.csv"
KAGGLE_DATASET = "surajjha101/bigbasket-entire-product-list-28k-datapoints"

_nlp = spacy.blank("en")


def clean_text(text):
    """Lowercase and collapse repeated spaces."""
    return " ".join(str(text).lower().split())


def tokenize(text):
    return [token.text for token in _nlp(clean_text(text))]


def find_csv():
    local = ROOT / "data" / CSV_NAME
    if local.exists():
        return local
    import kagglehub
    folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    return next(folder.rglob(CSV_NAME))


def load_products():
    """One row per unique description."""
    df = pd.read_csv(find_csv())
    df = df.dropna(subset=["description"]).copy()
    df["clean"] = df["description"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["clean"]).reset_index(drop=True)
    df["product"] = df["product"].fillna("(no name)")
    return df


def test_rows(n):
    """The same test products as in the notebook (10%)."""
    _, temp = train_test_split(np.arange(n), test_size=0.2, random_state=42)
    _, test = train_test_split(temp, test_size=0.5, random_state=42)
    return test
