"""Products -> themes -> clusters.

1. K-Means groups the SBERT vectors of the train products into themes.
2. Agglomerative clustering joins similar themes into clusters. A cluster is a group of themes.
3. Every other product, and every search, goes to its nearest theme. The theme tells us the cluster.

Run:   python src/build_groups.py                       (uses 30 themes and 8 clusters)
       python src/build_groups.py --explore             (compares other numbers first)
       python src/build_groups.py --themes 40 --clusters 10
Makes: theme_centers.npy, themes.csv, groups.csv, theme_map.csv and the figures
"""
import argparse

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score

import plots
import tracking
from common import (ART_DIR, N_CLUSTERS, N_THEMES, RES_DIR, SEED, load_json, load_products, load_vectors, normalize,
                    rows_of, save_json)


def make_themes(vectors, n_themes):
    """K-Means. Returns the theme of each product and the centre of each theme."""
    model = KMeans(n_themes, n_init=5, random_state=SEED).fit(vectors)
    return model.labels_, normalize(model.cluster_centers_)


def make_clusters(centers, n_clusters):
    """Join the most similar themes, step by step, until n_clusters are left."""
    return AgglomerativeClustering(n_clusters, linkage="ward").fit_predict(centers)


def purity(groups, categories):
    """How much of each group is one category? Averaged over all products. 1.0 is perfect."""
    table = pd.crosstab(np.asarray(groups), np.asarray(categories))
    return float(table.max(axis=1).sum() / table.to_numpy().sum())


def silhouette(vectors, groups):
    return float(silhouette_score(vectors, groups, metric="cosine", sample_size=min(5000, len(vectors)), random_state=SEED))


def explore(show=False):
    """Try different numbers of themes and clusters. Look at the theme names too, not just the scores."""
    products = load_products()
    train = rows_of(products, "train")
    vectors, category = load_vectors("sbert")[train], products["category"].to_numpy(object)[train]
    rows = []
    for n_themes in (20, 30, 40, 60):
        theme, centers = make_themes(vectors, n_themes)
        base = dict(themes=n_themes, theme_silhouette=silhouette(vectors, theme), theme_purity=purity(theme, category))
        for n_clusters in (6, 8, 10):
            cluster = make_clusters(centers, n_clusters)
            rows.append({**base, "clusters": n_clusters, "cluster_silhouette": silhouette(vectors, cluster[theme]),
                         "cluster_purity": purity(cluster[theme], category),
                         "biggest_cluster": float(np.bincount(cluster[theme]).max() / len(theme))})
        print(f"{n_themes} themes done", flush=True)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(RES_DIR / "groups_explore.csv", index=False)
    return table


def top_words(tfidf, groups, group, words, n=8):
    """Words that are common in this group and rare outside it."""
    inside = groups == group
    gap = np.asarray(tfidf[inside].mean(0)).ravel() - np.asarray(tfidf[~inside].mean(0)).ravel()
    picked = []
    for i in gap.argsort()[::-1]:
        word = words[i]
        same = any(word.startswith(p[:-1]) or p.startswith(word[:-1]) for p in picked if min(len(p), len(word)) > 3)
        if len(word) > 2 and not same:           # skip "container" when we already have "containers"
            picked.append(word)
        if len(picked) == n:
            return picked
    return picked


def draw_tree(centers, names, n_clusters, show=False):
    """The dendrogram: which themes join, and at what distance."""
    tree = linkage(centers, method="ward")
    cut = (tree[-n_clusters, 2] + tree[-(n_clusters - 1), 2]) / 2
    fig, ax = plots.plt.subplots(figsize=(9, 0.28 * len(names) + 1.5))
    dendrogram(tree, labels=names, orientation="right", ax=ax, color_threshold=0, above_threshold_color=plots.BLUE,
               leaf_font_size=9)
    for line in ax.collections:
        line.set_linewidth(1.5)
    ax.axvline(cut, color=plots.SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.set_title(f"How {len(names)} themes join into {n_clusters} clusters")
    ax.set_xlabel(f"distance between themes (the dashed line is where we cut, leaving {n_clusters} clusters)")
    ax.tick_params(axis="y", colors=plots.INK, length=0)
    ax.spines["left"].set_visible(False)
    plots.save(fig, "dendrogram.png", show)


def draw_map(points, cluster_names, show=False):
    """The same map once per cluster, with that cluster in blue."""
    ids = sorted(cluster_names)
    cols = 4
    rows = -(-len(ids) // cols)
    fig, axes = plots.plt.subplots(rows, cols, figsize=(3 * cols, 3.1 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, c in zip(axes.ravel(), ids):
        on = points["cluster"] == c
        ax.scatter(points.loc[~on, "x"], points.loc[~on, "y"], s=2, color=plots.FAINT, linewidths=0)
        ax.scatter(points.loc[on, "x"], points.loc[on, "y"], s=4, color=plots.BLUE, linewidths=0)
        ax.set_title(cluster_names[c], fontsize=10)
    fig.suptitle("Each dot is a product. Close dots have similar descriptions.", x=0.125, ha="left", color=plots.SOFT)
    plots.save(fig, "theme_map.png", show)


def main(n_themes=N_THEMES, n_clusters=N_CLUSTERS, show=False):
    products = load_products()
    train = rows_of(products, "train")
    vectors, tfidf = load_vectors("sbert"), load_vectors("tfidf")
    words = np.array(load_json(ART_DIR / "tfidf_words.json")["words"], dtype=object)
    category = products["category"].to_numpy(object)

    with tracking.run("themes_clusters", params=dict(themes=n_themes, clusters=n_clusters)) as log:
        train_theme, centers = make_themes(vectors[train], n_themes)
        cluster_of_theme = make_clusters(centers, n_clusters)

        # Renumber the clusters so the biggest is number 1.
        sizes = np.bincount(cluster_of_theme[train_theme], minlength=n_clusters)
        rank = np.empty(n_clusters, dtype=int)
        rank[np.argsort(-sizes, kind="stable")] = np.arange(1, n_clusters + 1)
        cluster_of_theme = rank[cluster_of_theme]

        theme = (vectors @ centers.T).argmax(1)            # nearest theme, for every product
        cluster = cluster_of_theme[theme]
        t_train, c_train, tfidf_train = theme[train], cluster[train], tfidf[train]

        cluster_words = {c: top_words(tfidf_train, c_train, c, words) for c in range(1, n_clusters + 1)}
        cluster_names = {c: ", ".join(w[:3]).capitalize() for c, w in cluster_words.items()}
        rows = []
        for t in range(n_themes):
            w = top_words(tfidf_train, t_train, t, words)
            share = pd.Series(category[train][t_train == t]).value_counts(normalize=True)
            c = int(cluster_of_theme[t])
            rows.append(dict(theme=t, theme_name=", ".join(w[:3]).capitalize(), cluster=c, cluster_name=cluster_names[c],
                             train_products=int((t_train == t).sum()), top_words=", ".join(w),
                             main_category=share.index[0], main_category_share=round(float(share.iloc[0]), 2)))
        themes = pd.DataFrame(rows)

        np.save(ART_DIR / "theme_centers.npy", centers)
        themes.to_csv(ART_DIR / "themes.csv", index=False)
        pd.DataFrame({"id": products["id"], "theme": theme, "cluster": cluster}).to_csv(ART_DIR / "groups.csv", index=False)

        table = pd.DataFrame([
            dict(level="Themes", how_many=n_themes, silhouette=silhouette(vectors[train], t_train),
                 purity=purity(t_train, category[train])),
            dict(level="Clusters", how_many=n_clusters, silhouette=silhouette(vectors[train], c_train),
                 purity=purity(c_train, category[train]))]).round(3)
        table.to_csv(RES_DIR / "themes_table.csv", index=False)
        save_json(dict(themes=n_themes, clusters=n_clusters), ART_DIR / "groups_info.json")

        # A 2-D map of a sample of products, for the report and the demo.
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        sample = np.sort(np.random.default_rng(SEED).choice(train, min(5000, len(train)), replace=False))
        small = PCA(min(50, vectors.shape[1]), random_state=SEED).fit_transform(vectors[sample])
        xy = TSNE(2, init="pca", perplexity=min(30, len(sample) // 4), random_state=SEED).fit_transform(small)
        points = pd.DataFrame({"id": products["id"].to_numpy()[sample], "x": xy[:, 0].round(2), "y": xy[:, 1].round(2),
                               "theme": theme[sample], "cluster": cluster[sample]})
        points.to_csv(ART_DIR / "theme_map.csv", index=False)

        draw_tree(centers, themes["theme_name"].tolist(), n_clusters, show)
        draw_map(points, cluster_names, show)
        for row in table.to_dict("records"):
            log.metrics({f"{row['level'].lower()}_silhouette": row["silhouette"],
                         f"{row['level'].lower()}_purity": row["purity"]})
        log.files([ART_DIR / "themes.csv", RES_DIR / "themes_table.csv", RES_DIR / "dendrogram.png",
                   RES_DIR / "theme_map.png"])

    for c in range(1, n_clusters + 1):
        print(f"\nCluster {c}: {cluster_names[c]}  ({(c_train == c).sum():,} train products)")
        for row in themes[themes["cluster"] == c].itertuples():
            print(f"    theme {row.theme:2d}: {row.top_words}")
    print()
    return themes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--themes", type=int, default=N_THEMES)
    parser.add_argument("--clusters", type=int, default=N_CLUSTERS)
    args = parser.parse_args()
    if args.explore:
        print(explore().to_string(index=False))
    main(args.themes, args.clusters)
