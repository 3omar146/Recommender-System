"""The recommendation engine: vectors -> themes -> families -> recommendations.

Recommendations come from the product's theme. If the theme is too small,
the rest of its family fills the remaining places. Inside a group, products
are ordered by cosine similarity.
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import normalize

from .data import ROOT, test_rows
from .embedder import MODELS_DIR, make_embedder

CACHE_DIR = ROOT / "cache"
# names of vector files made on Kaggle that differ from "<model>.npy"
SAVED_FILES = {"ELMo": "elmo_desc.npy"}


class Recommender:
    def __init__(self, df, model_name="SBERT", n_themes=90, n_families=11, embedder=None):
        self.df = df.copy()
        self.model_name = model_name
        self._embedder = embedder              # loaded only when it is needed
        self.vectors = normalize(self._product_vectors())
        self._cluster(n_themes, n_families)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = make_embedder(self.model_name)
        return self._embedder

    def _product_vectors(self):
        """Use saved vectors if they fit this data, otherwise embed and save."""
        CACHE_DIR.mkdir(exist_ok=True)
        cache = CACHE_DIR / f"{self.model_name}.npy"
        saved = MODELS_DIR / SAVED_FILES.get(self.model_name, f"{self.model_name}.npy")
        for path in (saved, cache):
            if path.exists():
                vectors = np.load(path)
                if self._matches(vectors):
                    print(f"Using saved vectors: {path}")
                    return vectors
                print(f"Ignoring {path}: it does not match the current data or model")
        vectors = self.embedder.embed(self.df["clean"].tolist())
        np.save(cache, vectors)
        return vectors

    def _matches(self, vectors):
        """Same number of rows, and a few rows embed to the same vectors."""
        if len(vectors) != len(self.df):
            return False
        if self.model_name == "ELMo":     # don't load ELMo just to check: row count only
            return vectors.shape[1] == 1024
        rows = [0, len(self.df) // 2, len(self.df) - 1]
        fresh = self.embedder.embed(self.df["clean"].iloc[rows].tolist())
        if fresh.shape[1] != vectors.shape[1]:
            return False
        similarity = (normalize(fresh) * normalize(vectors[rows])).sum(axis=1)
        return bool(similarity.min() > 0.99)

    def _cluster(self, n_themes, n_families):
        km = KMeans(n_clusters=n_themes, n_init=4, random_state=42).fit(self.vectors)
        families = AgglomerativeClustering(n_clusters=n_families).fit_predict(km.cluster_centers_)
        self.centres = normalize(km.cluster_centers_)
        self.theme_family = families          # family of each theme
        self.df["theme"] = km.labels_
        self.df["family"] = families[km.labels_]
        # names are only for display: the most common label inside each group
        for group, label in [("theme", "sub_category"), ("family", "category")]:
            names = self.df.groupby(group)[label].agg(lambda s: s.value_counts().index[0])
            self.df[f"{group}_name"] = self.df[group].map(names)

    def _pick(self, query_vector, theme, k, exclude=None):
        """Rows of the recommendations: the theme first, then its family."""
        similarity = self.vectors @ query_vector
        in_theme = self.df["theme"].to_numpy() == theme
        in_family = self.df["family"].to_numpy() == self.theme_family[theme]

        picked = []
        for group in (in_theme, in_family & ~in_theme):
            rows = np.flatnonzero(group)
            if exclude is not None:
                rows = rows[rows != exclude]
            rows = rows[np.argsort(similarity[rows])[::-1]]     # most similar first
            picked.extend(rows[:k - len(picked)])
            if len(picked) == k:
                break
        return np.array(picked, dtype=int), similarity

    def _table(self, rows, similarity, theme):
        result = self.df.iloc[rows].copy()
        result["similarity"] = similarity[rows]
        result["from"] = np.where(result["theme"] == theme, "theme", "family")
        return result

    def similar_to(self, row, k=5):
        """Products from the same theme (then family) as the product in this row."""
        theme = self.df["theme"].iat[row]
        rows, similarity = self._pick(self.vectors[row], theme, k, exclude=row)
        return self._table(rows, similarity, theme)

    def search(self, description, k=5):
        """Find the theme closest to a typed description, then recommend from it."""
        vector = normalize(self.embedder.embed([description.lower()]))[0]
        theme = int(np.argmax(self.centres @ vector))
        rows, similarity = self._pick(vector, theme, k)
        return self._table(rows, similarity, theme)

    def evaluate(self):
        """precision@5, purity and NMI, measured on the test products."""
        test = test_rows(len(self.df))
        labels = self.df["sub_category"].to_numpy()
        themes = self.df["theme"].to_numpy()
        hits = []
        for i in test:                                  # score the real recommendations
            rows, _ = self._pick(self.vectors[i], themes[i], 5, exclude=i)
            hits.append((labels[rows] == labels[i]).sum() / 5)
        rows = self.df.iloc[test]
        scores = {"precision@5": float(np.mean(hits))}
        for group, label in [("theme", "sub_category"), ("family", "category")]:
            counts = rows.groupby([group, label]).size()
            scores[f"{group} purity"] = float(counts.groupby(level=0).max().sum() / len(rows))
            scores[f"{group} NMI"] = float(normalized_mutual_info_score(rows[label], rows[group]))
        return scores
