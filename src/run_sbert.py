"""The pre-trained Transformer. SBERT turns every description into a vector. No training needed.

Run:   python src/run_sbert.py
Makes: emb_sbert.npy, emb_sbert_names.npy, metrics_sbert.json
"""
import functools
import os
import time

import tracking
from common import ART_DIR, SBERT_NAME, clean_text, load_products, normalize, save_json, save_vectors


@functools.lru_cache(maxsize=1)
def load_model():
    os.environ.setdefault("USE_TF", "0")        # stops a TensorFlow clash on some Kaggle images
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(SBERT_NAME)


def main(batch_size=256):
    products = load_products()
    model = load_model()
    with tracking.run("sbert", params={"model": SBERT_NAME, "trained_by_us": False}) as log:
        begin = time.time()
        vectors = model.encode(products["text"].tolist(), batch_size=batch_size, show_progress_bar=True)
        names = model.encode(products["name"].map(clean_text).tolist(), batch_size=batch_size, show_progress_bar=False)
        seconds = time.time() - begin
        save_vectors("sbert", normalize(vectors))
        save_vectors("sbert", normalize(names), kind="name")
        save_json(dict(model="sbert", name=SBERT_NAME, train_seconds=0, encode_seconds=round(seconds, 1),
                       size=int(vectors.shape[1])), ART_DIR / "metrics_sbert.json")
        log.metrics({"encode_seconds": seconds, "size": vectors.shape[1]})
        log.files([ART_DIR / "metrics_sbert.json"])
    print(f"SBERT ready: {vectors.shape[0]:,} products, {vectors.shape[1]} numbers each, {seconds:.0f} seconds\n")


class Encoder:
    def __init__(self):
        self.model = load_model()

    def encode(self, texts):
        texts = [texts] if isinstance(texts, str) else list(texts)
        return normalize(self.model.encode([clean_text(t) for t in texts], show_progress_bar=False))


if __name__ == "__main__":
    main()
