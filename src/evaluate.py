"""Check the recommendations against the real product types.

Precision@10: take a product, find its 10 best matches in the train set, and count how
many have the same `type`. Our models learned types from the train products only. The types of the
validation and test products are never shown to them. They are only used here, to grade.

Run:   python src/evaluate.py            (validation: tune w and compare)
       python src/evaluate.py --final    (the test set, ONCE, at the end)
Makes: weights.json, results.csv, system.csv, tuning.csv, judge_20_searches.csv and the figures
"""
import argparse

import numpy as np
import pandas as pd

import plots
import tracking
from common import (ART_DIR, JUDGE_SHEET, MODEL_LABELS, MODELS, OUR_MODELS, RES_DIR, available_models, judged_by_hand,
                    load_json, load_products, load_vectors, rows_of, save_json, similarity, vector_path)
from recommend import Recommender, combine, scale

K = 10
TOLERANCE = 0.01
SEARCHES = [
    "green tea", "shampoo for dry hair", "dark chocolate bar", "baby diapers", "dog food for puppies",
    "steel water bottle", "face wash for oily skin", "basmati rice", "peanut butter", "floor cleaner",
    "olive oil for cooking", "mens perfume", "gluten free pasta", "toothpaste for sensitive teeth", "roasted almonds",
    "instant coffee", "sun screen lotion", "non stick frying pan", "mango pickle", "scented candle"]


def evaluate(scores, split, k=K, products=None):
    """scores: one row per product of `split`, one column per train product."""
    products = load_products() if products is None else products
    types = products["type"].astype(str).to_numpy(object)
    query_type, train_type = types[rows_of(products, split)], types[rows_of(products, "train")]
    assert scores.shape == (len(query_type), len(train_type)), "rows = split products, columns = train products"
    counts = pd.Series(train_type).value_counts()
    keep = counts.reindex(query_type).fillna(0).to_numpy() >= k       # skip types with fewer than 10 train products
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    precision = (train_type[top] == query_type[:, None]).mean(1)
    return {"precision": float(precision[keep].mean()), "queries": int(keep.sum()), "skipped": int((~keep).sum())}


def score_model(model, split, kind="text", products=None):
    """Precision@10 for one model alone."""
    products = load_products() if products is None else products
    train = load_vectors(model)[rows_of(products, "train")]
    queries = load_vectors(model, kind)[rows_of(products, split)]
    return evaluate(similarity(queries, train), split, products=products)["precision"]


def tune(engine, show=False):
    """Choose w on the validation set. w = 0 uses only SBERT and TF-IDF, w = 1 only the models we trained.

    We don't take the very best w. We take the smallest one that is at most TOLERANCE below it.
    The difference is too small to matter for the types we know, and leaving more weight to SBERT and
    TF-IDF helps with new types, because they don't depend on labels (see docs/EXPERIMENTS.md).
    """
    products = engine.products
    queries, train = rows_of(products, "val"), rows_of(products, "train")
    scaled = {m: scale(similarity(v[queries], v[train])) for m, v in engine.vectors.items()}
    ok = engine.allowed(engine.vectors["sbert"][queries], train, "cluster")
    rows = []
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        scores = np.where(ok, combine(scaled, float(w)), -1.0)
        rows.append(dict(w=float(w), precision_at_10=evaluate(scores, "val", products=products)["precision"]))
    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "tuning.csv", index=False)
    good_enough = table["precision_at_10"] >= table["precision_at_10"].max() - TOLERANCE
    best = table[good_enough].iloc[0]
    save_json({"w": float(best["w"]), "val_precision_at_10": round(float(best["precision_at_10"]), 4),
               "models": engine.models}, ART_DIR / "weights.json")
    engine.w = float(best["w"])

    fig, ax = plots.plt.subplots(figsize=(7.5, 3.8))
    ax.plot(table["w"], table["precision_at_10"], color=plots.BLUE, lw=2)
    ax.scatter(best["w"], best["precision_at_10"], s=60, color=plots.BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"we use w = {best['w']:.1f}: {best['precision_at_10']:.3f}", (best["w"], best["precision_at_10"]),
                xytext=(0, -20), textcoords="offset points", ha="center", color=plots.INK)
    ax.margins(y=0.25)
    ax.grid(axis="y")
    ax.set_xlabel("w     (0 = only SBERT and TF-IDF,  1 = only the models we trained)")
    ax.set_ylabel("validation Precision@10")
    ax.set_title("How much weight should the trained models get?")
    plots.save(fig, "tuning.png", show)
    return table


def model_table(split, products):
    """Table 1 in the plan: each model alone."""
    rows = []
    for m in ["tfidf"] + [m for m in MODELS if m != "tfidf"]:
        if not vector_path(m).exists():
            continue
        info = ART_DIR / f"metrics_{m}.json"
        info = load_json(info) if info.exists() else {}
        rows.append(dict(model=MODEL_LABELS[m], learned_from="types" if m in OUR_MODELS else "no labels",
                         precision_full_text=score_model(m, split, "text", products),
                         precision_name_only=score_model(m, split, "name", products),
                         training_seconds=info.get("train_seconds")))
    return pd.DataFrame(rows)


def system_table(split, engine):
    """Table 2 in the plan: the full system."""
    names = {"all": "All models, search everything",
             "cluster": "All models, search the clusters of the 2 nearest themes",
             "theme": "All models, search the nearest theme only"}
    return pd.DataFrame([dict(
        version=label,
        precision_full_text=evaluate(engine.score_table(split, s), split, products=engine.products)["precision"],
        precision_name_only=evaluate(engine.score_table(split, s, "name"), split, products=engine.products)["precision"],
        share_searched=engine.share_searched(split, s)) for s, label in names.items()])


def judge_sheet(engine, n=5):
    """20 searches for us to judge by hand. Fill in the last column with 1 (good) or 0 (bad)."""
    path = RES_DIR / JUDGE_SHEET
    if judged_by_hand(path):
        print(f"{path.name} has marks in it, so it is left alone. Rename it to get a new empty one.")
        return
    rows = []
    for q in SEARCHES:
        for i, r in enumerate(engine.recommend(q, n).itertuples(), 1):
            rows.append(dict(search=q, rank=i, product=r.name, theme=r.theme, good_1_or_0=""))
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main(final=False, show=False):
    missing = [m for m in MODELS if m not in available_models()]
    if missing:
        print("not trained yet, so left out:", ", ".join(missing))
    engine = Recommender()
    split = "test" if final else "val"
    with tracking.run("final_test" if final else "validation", params={"models": ",".join(engine.models)}) as log:
        if final and (ART_DIR / "weights.json").exists() and load_json(ART_DIR / "weights.json")["models"] == engine.models:
            engine.w = load_json(ART_DIR / "weights.json")["w"]
        else:
            tune(engine, show)
        print(f"w = {engine.w} (chosen on validation)\n")
        models, system = model_table(split, engine.products), system_table(split, engine)
        tail = "" if final else "_validation"
        models.round(4).to_csv(RES_DIR / f"results{tail}.csv", index=False)
        system.round(4).to_csv(RES_DIR / f"system{tail}.csv", index=False)
        log.params({"w": engine.w})
        for key, name in MODEL_LABELS.items():
            score = models.loc[models["model"] == name, "precision_full_text"]
            if len(score):
                log.metrics({f"p10_{key}": score.iloc[0]})
        for s, r in zip(("all", "cluster", "theme"), system.itertuples()):
            log.metrics({f"p10_system_{s}": r.precision_full_text, f"share_searched_{s}": r.share_searched})
        if final:
            judge_sheet(engine)
            rows = [(r.model, r.precision_full_text) for r in models.itertuples()]
            rows += [("All models combined", system["precision_full_text"][0]),
                     ("Combined + clusters", system["precision_full_text"][1])]
            rows.sort(key=lambda r: -r[1])
            plots.bars([r[0] for r in rows], [r[1] for r in rows], "Precision@10 on the test set", "final_results.png",
                       highlight=("All models combined", "Combined + clusters"),
                       xlabel="orange = the combined system, blue = one model alone", fmt="{:.3f}", show=show)
        log.files([RES_DIR / f"results{tail}.csv", RES_DIR / f"system{tail}.csv", RES_DIR / "tuning.csv",
                   RES_DIR / "tuning.png", RES_DIR / "final_results.png", ART_DIR / "weights.json"])
    print("TEST SET" if final else "VALIDATION SET")
    print(models.round(3).to_string(index=False), "\n")
    print(system.round(3).to_string(index=False), "\n")
    return models, system


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true", help="use the test set")
    main(parser.parse_args().final)
