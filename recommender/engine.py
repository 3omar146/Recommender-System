"""The recommendation engine: vectors -> themes -> families -> recommendations."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.preprocessing import normalize

from .data import ROOT, test_rows
from .embedder import MODELS_DIR, make_embedder

CACHE_DIR = ROOT / "cache"


class Recommender:
    def __init__(self, df, model_name="SBERT", n_themes=90, n_families=11, embedder=None):
        self.df = df.copy()
        self.model_name = model_name
        self.embedder = embedder or make_embedder(model_name)
        self.vectors = normalize(self._product_vectors())
        self._cluster(n_themes, n_families)

    def _product_vectors(self):
        """Use saved vectors if they fit this data, otherwise embed and save."""
        CACHE_DIR.mkdir(exist_ok=True)
        cache = CACHE_DIR / f"{self.model_name}.npy"
        # a file you made yourself (e.g. on Kaggle) can go in models/
        for path in (MODELS_DIR / f"{self.model_name}.npy", cache):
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
        rows = [0, len(self.df) // 2, len(self.df) - 1]
        fresh = self.embedder.embed(self.df["clean"].iloc[rows].tolist())
        if fresh.shape[1] != vectors.shape[1]:
            return False
        similarity = (normalize(fresh) * normalize(vectors[rows])).sum(axis=1)
        return bool(similarity.min() > 0.99)

    def _cluster(self, n_themes, n_families):
        km = KMeans(n_clusters=n_themes, n_init=4, random_state=42).fit(self.vectors)
        families = AgglomerativeClustering(n_clusters=n_families).fit_predict(km.cluster_centers_)
        self.df["theme"] = km.labels_
        self.df["family"] = families[km.labels_]
        # names are only for display: the most common label inside each group
        for group, label in [("theme", "sub_category"), ("family", "category")]:
            names = self.df.groupby(group)[label].agg(lambda s: s.value_counts().index[0])
            self.df[f"{group}_name"] = self.df[group].map(names)

    def _top(self, query_vector, k, exclude=None):
        similarity = self.vectors @ query_vector
        if exclude is not None:
            similarity[exclude] = -2
        top = np.argsort(similarity)[::-1][:k]
        result = self.df.iloc[top].copy()
        result["similarity"] = similarity[top]
        return result

    def similar_to(self, row, k=5):
        """Products like the product in this row."""
        return self._top(self.vectors[row], k, exclude=row)

    def search(self, description, k=5):
        """Products matching a description typed by the user."""
        vector = normalize(self.embedder.embed([description.lower()]))[0]
        return self._top(vector, k)

    def evaluate(self):
        """precision@5 and purity, measured on the test products."""
        test = test_rows(len(self.df))
        labels = self.df["sub_category"].to_numpy()
        hits = []
        for i in test:
            similarity = self.vectors @ self.vectors[i]
            similarity[i] = -2
            hits.append(np.mean(labels[np.argsort(similarity)[-5:]] == labels[i]))
        rows = self.df.iloc[test]
        scores = {"precision@5": float(np.mean(hits))}
        for group, label in [("theme", "sub_category"), ("family", "category")]:
            counts = rows.groupby([group, label]).size()
            scores[f"{group} purity"] = float(counts.groupby(level=0).max().sum() / len(rows))
        return scores
