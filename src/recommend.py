"""The recommender.

A search goes through four steps:
1. SBERT finds the query's 2 nearest themes.
2. We take the clusters those themes belong to and only look at products inside them.
3. Every model scores those products. Each model's scores are scaled to 0-1 first.
4. final score = w * average(the models we trained) + (1 - w) * average(SBERT, TF-IDF)

The trained models know which TYPE of product you want. SBERT and TF-IDF then pick the
ones whose text is closest, like "green tea with lemon" among all the green teas.

Try it:  python src/recommend.py "organic green tea"
"""
import argparse
from collections import OrderedDict

import numpy as np
import pandas as pd

from common import (ART_DIR, NEAREST_THEMES, OUR_MODELS, TEXT_MODELS, available_models, clean_text, load_json,
                    load_products, load_vectors, load_vocab, need, rows_of, similarity, tokenize)


def scale(scores):
    """Stretch each row so its worst product gets 0 and its best gets 1."""
    low, high = scores.min(1, keepdims=True), scores.max(1, keepdims=True)
    return (scores - low) / np.maximum(high - low, 1e-9)


def combine(scaled, w):
    """Average inside each family of models, then mix the two families with w."""
    families = [[scaled[m] for m in family if m in scaled] for family in (OUR_MODELS, TEXT_MODELS)]
    means = [sum(f) / len(f) if f else None for f in families]
    if means[0] is None or means[1] is None:         # only one family has been trained so far
        return means[1] if means[0] is None else means[0]
    return w * means[0] + (1 - w) * means[1]


TOP = 100        # a model agrees with a recommendation when the product is in its own top 100


def load_weight():
    path = ART_DIR / "weights.json"
    return load_json(path)["w"] if path.exists() else 0.5


def load_encoder(model):
    if model == "sbert":
        import run_sbert
        return run_sbert.Encoder()
    if model == "tfidf":
        import run_tfidf
        return run_tfidf.Encoder()
    if model == "sbertnet":
        import train_sbertnet
        return train_sbertnet.Encoder()
    if model == "hmm":
        import train_hmm
        return train_hmm.Encoder()
    import train_rnn
    return train_rnn.Encoder(model)


class Recommender:
    def __init__(self, models=None):
        self.models = list(models or available_models())
        if "sbert" not in self.models:
            raise FileNotFoundError("The recommender needs SBERT. Run src/run_sbert.py first.")
        self.products = load_products()
        groups = pd.read_csv(need(ART_DIR / "groups.csv", "src/build_groups.py"))
        if len(groups) != len(self.products) or (groups["id"].to_numpy() != self.products["id"].to_numpy()).any():
            raise ValueError("groups.csv and products.csv don't match. Run every step again on the same data.")
        self.themes = pd.read_csv(ART_DIR / "themes.csv").set_index("theme")
        self.centers = np.load(ART_DIR / "theme_centers.npy").astype(np.float32)
        self.product_theme, self.product_cluster = groups["theme"].to_numpy(), groups["cluster"].to_numpy()
        self.cluster_of_theme = self.themes["cluster"].sort_index().to_numpy()
        self.vectors = {m: load_vectors(m) for m in self.models}
        for m, v in self.vectors.items():
            if v.shape[0] != len(self.products):
                raise ValueError(f"the {m} vectors and products.csv don't match. Run the {m} step again.")
        self.w = load_weight()
        self._encoders, self._vocab, self._recent = {}, None, OrderedDict()

    # ------------------------------------------------------------ pieces
    def nearest_themes(self, sbert_vectors, n=NEAREST_THEMES):
        return np.argsort(-(sbert_vectors @ self.centers.T), axis=1, kind="stable")[:, :n]

    def allowed(self, sbert_vectors, columns, search):
        """True where a query is allowed to look at a product. One row per query."""
        if search == "all":
            return np.ones((len(sbert_vectors), len(columns)), dtype=bool)
        if search == "theme":
            nearest = self.nearest_themes(sbert_vectors, 1)
            return self.product_theme[columns][None] == nearest
        if search == "cluster":
            clusters = self.cluster_of_theme[self.nearest_themes(sbert_vectors)]
            return (self.product_cluster[columns][None, :, None] == clusters[:, None, :]).any(2)
        raise ValueError("search must be 'all', 'cluster' or 'theme'")

    # ------------------------------------------------------------ for evaluate.py
    def score_table(self, split, search="cluster", kind="text", models=None, w=None):
        """One row per product of this split, one column per TRAIN product.

        Products outside the search area get -1, so they always come last.
        """
        queries, train = rows_of(self.products, split), rows_of(self.products, "train")
        scaled, sbert = {}, None
        for m in models or self.models:
            q = load_vectors(m, kind)[queries] if kind == "name" else self.vectors[m][queries]
            scaled[m] = scale(similarity(q, self.vectors[m][train]))
        scores = combine(scaled, self.w if w is None else w)
        if search != "all":
            sbert = (load_vectors("sbert", kind) if kind == "name" else self.vectors["sbert"])[queries]
            scores = np.where(self.allowed(sbert, train, search), scores, -1.0).astype(np.float32)
        return scores

    def share_searched(self, split, search, kind="text"):
        queries, train = rows_of(self.products, split), rows_of(self.products, "train")
        return float(self.allowed(load_vectors("sbert", kind)[queries], train, search).mean())

    # ------------------------------------------------------------ for typed searches
    def encoder(self, model):
        if model not in self._encoders:
            self._encoders[model] = load_encoder(model)
        return self._encoders[model]

    def encode(self, model, text):
        return self.encoder(model).encode([text])

    def _model_scores(self, model, query):
        """One model's 0-1 scores for every product. The last 800 are kept, so repeating a search is instant.

        query: a typed search, or the row number of a product we already have.
        """
        key = (model, query)
        if key not in self._recent:
            if isinstance(query, str):
                self._recent[key] = scale(similarity(self.encode(model, query), self.vectors[model]))
            else:
                others = np.arange(len(self.products)) != query      # a product is always most similar to itself
                s = similarity(self.vectors[model][[query]], self.vectors[model])
                self._recent[key] = np.zeros_like(s)
                self._recent[key][:, others] = scale(s[:, others])
            while len(self._recent) > 800:
                self._recent.popitem(last=False)
        self._recent.move_to_end(key)
        return self._recent[key]

    def scores(self, query, models=None):
        """The final score of every product for a typed search."""
        return combine({m: self._model_scores(m, query) for m in models or self.models}, self.w)[0]

    def row_of(self, product_id):
        found = np.flatnonzero(self.products["id"].to_numpy() == product_id)
        if len(found) == 0:
            raise ValueError(f"no product with id {product_id}")
        return int(found[0])

    def who_agrees(self, query, product_ids):
        """For each product, the models that have it in their own top 100 for this search (or for this product's id)."""
        query = query if isinstance(query, str) else self.row_of(query)
        rows, votes = [self.row_of(p) for p in product_ids], [[] for _ in product_ids]
        for m in self.models:
            s = self._model_scores(m, query)[0]
            limit = np.partition(s, -TOP)[-TOP] if len(s) > TOP else 0
            for vote, score in zip(votes, s[rows]):
                if score >= limit and score > 0:             # 0 is the worst score, so that's never a vote
                    vote.append(m)
        return votes

    def knows(self, query):
        """False if none of the words appear in our products. Then the results are only a guess."""
        self._vocab = self._vocab or load_vocab()
        return any(word in self._vocab for word in tokenize(clean_text(query)))

    def recommend(self, query, n=10, search="cluster", models=None, skip_copies=True):
        """Return the best products for a typed search, as a table."""
        if not tokenize(clean_text(query)):
            raise ValueError("Type a product in English, like: green tea")
        models = list(models or self.models)
        columns = np.arange(len(self.products))
        sbert = self.encode("sbert", query)
        scaled = {m: self._model_scores(m, query) for m in models}
        total = combine(scaled, self.w)[0]
        ok = self.allowed(sbert, columns, search)[0]
        order = np.flatnonzero(ok)[np.argsort(-total[ok], kind="stable")]
        rows = self._without_copies(order, n) if skip_copies else order[:n]

        table = self.products.iloc[rows][["id", "name"]].reset_index(drop=True)
        table["score"] = total[rows]
        table["theme"] = self.themes["theme_name"].reindex(self.product_theme[rows]).to_numpy()
        table["cluster"] = self.themes["cluster_name"].reindex(self.product_theme[rows]).to_numpy()
        for m in models:
            table[m] = scaled[m][0][rows]
        nearest = self.nearest_themes(sbert)[0]
        table.attrs = {"known": self.knows(query),
                       "themes": [str(self.themes.loc[t, "theme_name"]) for t in nearest],
                       "clusters": list(dict.fromkeys(str(self.themes.loc[t, "cluster_name"]) for t in nearest)),
                       "searched": int(ok.sum()), "products": len(self.products)}
        return table

    # ------------------------------------------------------------ for the cart
    def similar_to(self, product_id, n=10, search="cluster", skip=()):
        """Products similar to one we already have. This is exactly what Precision@10 measures.

        skip: ids that shouldn't be suggested, like the ones already in the cart.
        """
        ids, row = self.products["id"].to_numpy(), self.row_of(product_id)
        columns = np.arange(len(ids))
        total = combine({m: self._model_scores(m, row) for m in self.models}, self.w)[0]
        ok = self.allowed(self.vectors["sbert"][[row]], columns, search)[0] & (columns != row) & ~np.isin(ids, list(skip))
        order = np.flatnonzero(ok)[np.argsort(-total[ok], kind="stable")]
        rows = self._without_copies(order, n, start=[row])
        table = self.products.iloc[rows][["id", "name"]].reset_index(drop=True)
        table["score"] = total[rows]
        table["theme"] = self.themes["theme_name"].reindex(self.product_theme[rows]).to_numpy()
        return table

    def for_cart(self, product_ids, n=6):
        """Suggestions for a whole cart: the best match for each product in turn, until we have n.

        We don't average the cart into one search. Tea and shampoo averaged together mean nothing.
        """
        cart = list(dict.fromkeys(product_ids))
        lists = [self.similar_to(p, n + len(cart), skip=cart).to_dict("records") for p in cart]
        names = dict(zip(self.products["id"], self.products["name"]))
        picked, seen = [], set()
        while len(picked) < n and any(lists):
            for product_id, options in zip(cart, lists):
                while options and options[0]["id"] in seen:
                    options.pop(0)
                if options and len(picked) < n:
                    best = options.pop(0)
                    seen.add(best["id"])
                    picked.append({**best, "because_of": names[product_id]})
        return pd.DataFrame(picked, columns=["id", "name", "score", "theme", "because_of"])

    def _without_copies(self, order, n, start=()):
        """Skip a product when its name is almost the same as one we already picked."""
        picked, seen = [], [set(tokenize(self.products["name"].iat[row])) for row in start]
        for row in order:
            words = set(tokenize(self.products["name"].iat[row]))
            if any(len(words & s) >= 0.8 * max(len(words | s), 1) for s in seen):
                continue
            picked.append(row)
            seen.append(words)
            if len(picked) == n:
                break
        return np.array(picked, dtype=int)


_default = None


def recommend(query, n=10, **options):
    """Shortcut that loads everything once."""
    global _default
    _default = _default or Recommender()
    return _default.recommend(query, n, **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--search", choices=["cluster", "all", "theme"], default="cluster")
    args = parser.parse_args()
    result = recommend(args.query, args.n, search=args.search)
    print("nearest themes:", " | ".join(result.attrs["themes"]))
    print(f"searched {result.attrs['searched']:,} of {result.attrs['products']:,} products\n")
    print(result[["name", "score", "theme"]].round(3).to_string(index=False))
