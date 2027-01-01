"""The TF-IDF baseline. It compares products by the words they share.

Run:   python src/run_tfidf.py
Makes: tfidf.npz, tfidf_names.npz, tfidf_words.json, metrics_tfidf.json
"""
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import tracking
from common import (ART_DIR, clean_text, load_json, load_products, need, normalize, rows_of, save_json, save_vectors,
                    tokenize)

SETTINGS = dict(tokenizer=tokenize, token_pattern=None, lowercase=False, stop_words="english", sublinear_tf=True)


def main():
    products = load_products()
    with tracking.run("tfidf", params={"min_df": 2, "sublinear_tf": True}) as log:
        begin = time.time()
        model = TfidfVectorizer(min_df=2, **SETTINGS)
        model.fit(products["text"].iloc[rows_of(products, "train")])     # train set only
        seconds = time.time() - begin
        save_vectors("tfidf", model.transform(products["text"]))
        save_vectors("tfidf", model.transform(products["name"].map(clean_text)), kind="name")
        # Plain JSON instead of a pickle, so it loads with any scikit-learn version.
        save_json({"words": model.get_feature_names_out().tolist(), "idf": np.round(model.idf_, 6).tolist()},
                  ART_DIR / "tfidf_words.json")
        save_json(dict(model="tfidf", train_seconds=round(seconds, 1), words=len(model.idf_)),
                  ART_DIR / "metrics_tfidf.json")
        log.metrics({"train_seconds": seconds, "words": len(model.idf_)})
        log.files([ART_DIR / "tfidf_words.json"])
    print(f"TF-IDF ready: {len(model.idf_):,} words\n")


class Encoder:
    def __init__(self):
        saved = load_json(need(ART_DIR / "tfidf_words.json", "src/run_tfidf.py"))
        self.words = saved["words"]
        self.model = TfidfVectorizer(vocabulary=saved["words"], **SETTINGS)
        self.model.idf_ = np.array(saved["idf"])

    def encode(self, texts):
        texts = [texts] if isinstance(texts, str) else list(texts)
        return normalize(self.model.transform([clean_text(t) for t in texts]).tocsr().astype(np.float32))


if __name__ == "__main__":
    main()
