"""Makes app/store_data.csv.gz: the old prices and readable descriptions from the CSV in data/raw/.

It's already there, so you only run this if you change the dataset:   python tools/build_store.py
"""
import html
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import prepare_data  # noqa: E402

ADVERT = re.compile(r"\bean code\s*:.*|\bfor queries\s*/\s*feedback.*|for beauty tips,? tricks & more visit\S*", re.S | re.I)


def readable(text):
    """Like clean_text(), but it keeps the capital letters. This one is only for reading."""
    text = re.sub(r"<[^>]+>|https?://\S+", " ", html.unescape(str(text)))
    text = re.sub(r"[^\x00-\x7f]+", common._fix_odd_characters, text)
    return re.sub(r"\s+", " ", ADVERT.sub(" ", re.sub(r"\s+", " ", text))).strip()


def store_data():
    raw = pd.read_csv(prepare_data.find_raw_csv())
    products = common.load_products()
    rows = raw.set_index("index").loc[products["id"]]
    assert (rows["product"].str.split().str.join(" ").to_numpy() == products["name"].to_numpy()).all(), "different datasets"
    counts = Counter()
    for text in raw["description"].dropna().drop_duplicates():
        counts.update({s for s in prepare_data.split_sentences(common.clean_text(text)) if len(s.split()) >= 4})
    descriptions = [" ".join(s for s in prepare_data.split_sentences(readable(d))
                             if counts[common.clean_text(s)] < common.BOILERPLATE_COUNT) for d in rows["description"]]
    table = pd.DataFrame({"id": products["id"], "market_price": rows["market_price"].to_numpy(), "description": descriptions})
    path = ROOT / "app" / "store_data.csv.gz"
    table.to_csv(path, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    print(f"{path.name}: {len(table):,} products, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    store_data()
