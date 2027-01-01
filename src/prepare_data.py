"""Step 1. Clean the BigBasket data, split it, and turn the words into numbers.

Makes: products.csv, catalog.csv, vocab.json, sequences.npy, name_sequences.npy, data_info.json
Run:   python src/prepare_data.py
"""
import hashlib
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (ART_DIR, BOILERPLATE_COUNT, MAX_NAME_WORDS, MAX_WORDS, MIN_SUBCATEGORY, RAW_DIR,
                    SEED, clean_text, save_json, to_ids, tokenize)

KAGGLE_DATASET = "surajjha101/bigbasket-entire-product-list-28k-datapoints"
COLUMNS = {"product", "category", "sub_category", "type", "description"}


def find_raw_csv():
    """Look in data/raw, then in the Kaggle input folder, then download it."""
    from pathlib import Path
    for folder in (RAW_DIR, Path("/kaggle/input")):
        for path in sorted(folder.rglob("*.csv")) if folder.exists() else []:
            try:
                if COLUMNS <= set(pd.read_csv(path, nrows=1).columns):
                    return path
            except Exception:
                continue
    print("CSV not found locally. Downloading it from Kaggle...")
    import kagglehub
    folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    for path in folder.rglob("*.csv"):
        return path
    raise FileNotFoundError("Put the BigBasket CSV in data/raw/ and run this again.")


def split_sentences(text):
    return re.split(r"(?<=[.!?:])\s+", text)


def clean(raw, log=print):
    """Return one clean row per product. `text` never contains any label."""
    df = raw.dropna(subset=["product", "description"]).copy()
    log(f"rows with a name and a description: {len(df):,} of {len(raw):,}")
    df["clean_name"] = df["product"].map(clean_text)
    df["clean_desc"] = df["description"].map(clean_text)

    # Sentences that appear in many products (addresses, adverts) say nothing about the product.
    unique = df.drop_duplicates(["clean_name", "clean_desc"]).drop_duplicates("clean_desc")
    counts = Counter()
    for text in unique["clean_desc"]:
        counts.update({s for s in split_sentences(text) if len(s.split()) >= 4})
    boilerplate = {s for s, n in counts.items() if n >= BOILERPLATE_COUNT}
    df["clean_desc"] = df["clean_desc"].map(
        lambda t: " ".join(s for s in split_sentences(t) if s not in boilerplate).strip())
    log(f"repeated sentences removed: {len(boilerplate)}")

    df = df[df["clean_desc"].str.split().str.len() >= 3]
    before = len(df)
    df = df.drop_duplicates("clean_desc")          # one product per description
    log(f"products sharing a description removed: {before - len(df):,}")

    sizes = df["sub_category"].map(df["sub_category"].value_counts())
    log(f"small sub-categories removed: {df.loc[sizes < MIN_SUBCATEGORY, 'sub_category'].nunique()}")
    df = df[sizes >= MIN_SUBCATEGORY].reset_index(drop=True)
    df["text"] = df["clean_name"] + " . " + df["clean_desc"]
    return df


def add_split(df):
    """80% train, 10% validation, 10% test, with the same mix of sub-categories in each."""
    rows = np.arange(len(df))
    train, rest = train_test_split(rows, test_size=0.2, stratify=df["sub_category"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED,
                                 stratify=df["sub_category"].iloc[rest])
    split = np.empty(len(df), dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    return df.assign(split=split)


def build_vocab(train_texts, min_count=2):
    """Word -> id, most common first. Built from the train set only."""
    counts = Counter(w for t in train_texts for w in tokenize(t))
    words = sorted((w for w, n in counts.items() if n >= min_count), key=lambda w: (-counts[w], w))
    return {w: i + 2 for i, w in enumerate(words)}   # 0 = padding, 1 = unknown word


def main():
    path = find_raw_csv()
    print("reading", path)
    df = add_split(clean(pd.read_csv(path)))

    products = pd.DataFrame({
        "id": df["index"] if "index" in df else np.arange(len(df)),
        "name": df["product"].map(lambda n: re.sub(r"\s+", " ", n).strip()),
        "text": df["text"], "category": df["category"], "sub_category": df["sub_category"],
        "type": df["type"], "split": df["split"]})
    products.to_csv(ART_DIR / "products.csv", index=False, lineterminator="\n")

    # Only for showing products in the demo. No model ever reads this file.
    show = {c: df[c] for c in ("brand", "sale_price", "rating") if c in df}
    pd.DataFrame({"id": products["id"], **show}).to_csv(ART_DIR / "catalog.csv", index=False, lineterminator="\n")

    vocab = build_vocab(products.loc[products["split"] == "train", "text"])
    save_json(vocab, ART_DIR / "vocab.json")
    np.save(ART_DIR / "sequences.npy", to_ids(products["text"], vocab, MAX_WORDS))
    np.save(ART_DIR / "name_sequences.npy", to_ids(products["name"].map(clean_text), vocab, MAX_NAME_WORDS))

    info = {"products": len(products), "vocab_words": len(vocab),
            "splits": products["split"].value_counts().to_dict(),
            "categories": products["category"].nunique(), "sub_categories": products["sub_category"].nunique(),
            "types": products["type"].nunique(),
            "median_words": int(products["text"].map(lambda t: len(tokenize(t))).median()),
            "fingerprint": hashlib.md5((ART_DIR / "products.csv").read_bytes()).hexdigest()}
    save_json(info, ART_DIR / "data_info.json")
    print(f"\n{len(products):,} products ready:", info["splits"])
    print(f"{info['sub_categories']} sub-categories, {info['types']} types, {len(vocab):,} words in the vocabulary")
    return products


if __name__ == "__main__":
    main()
