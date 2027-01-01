"""The store.  Run:  python app/server.py     (or double-click run_demo.bat)

This file only answers the web page's questions. The choosing happens in src/recommend.py and src/shopper.py.
"""
import argparse
import functools
import json
import mimetypes
import socket
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

APP = Path(__file__).resolve().parent
sys.path[:0] = [str(APP.parent / "src"), str(APP)]

import shopper as shop  # noqa: E402
from explain import Explainer  # noqa: E402
from common import ART_DIR, MODEL_LABELS, OUR_MODELS, RES_DIR, ROOT  # noqa: E402

for ending, kind in ((".js", "text/javascript"), (".css", "text/css"), (".woff2", "font/woff2")):
    mimetypes.add_type(kind, ending)             # some Windows computers have these wrong, and then the page stays empty

FIGURES = {"dendrogram", "training_curves", "theme_map", "tuning", "final_results", "data_overview"}
PER_PAGE = 48
NOT_ON_THE_HOME_PAGE = {"Sexual Wellness"}         # fine to search for


def photo_searches(row):
    """What to look up on Bing to find a photo of this product, best first. The dataset has no photos.

    The browser loads them straight from the web (see photo() in static/app.js). Nothing is saved here.
    """
    name, brand = row["name"], row["brand"]
    if row["category"] == "Fruits & Vegetables":
        return [f"{name} fresh {row['type']}", name]
    full = name if not brand or name.lower().startswith(brand.lower()) else f"{brand} {name}"
    return [full, f"{brand} {name.split(' - ')[0]}".strip(), f"{brand} {row['type']}".strip()]


class Store:
    """The catalogue, the recommender and the shopper, loaded once in the background."""

    def __init__(self):
        self.ready, self.error, self.step = False, None, "Starting"
        self.lock = threading.RLock()              # one question at a time goes to the models
        self.shopper = shop.Shopper(ROOT / "userdata" / "shopper.json")

    def load(self):
        try:
            if not (ART_DIR / "groups.csv").exists():
                raise FileNotFoundError("The trained models aren't on this computer yet. Close this, then run: "
                                        "python src/download_weights.py")
            self.step = "Loading the models"
            from recommend import Recommender
            self.engine = Recommender()
            self.step = "Filling the shelves"
            self.catalogue = self._catalogue()
            self.step = "Warming up. The very first time takes a minute, because it downloads SBERT"
            self.engine.recommend("green tea")
            self.explain = Explainer(self.engine)
            self.ready = True
            with self.lock:                        # the slow parts of the analytics pages, so they open at once
                self.explain.word_facts, self.explain.found_in, self.explain.mistakes
        except Exception as error:
            self.error = f"{error}" or type(error).__name__
            print("The store could not start:", self.error, file=sys.stderr)

    def _catalogue(self):
        engine, table = self.engine, self.engine.products[["id", "name", "category", "sub_category", "type"]].copy()
        prices = pd.read_csv(ART_DIR / "catalog.csv")
        extra = pd.read_csv(APP / "store_data.csv.gz")
        table = table.merge(prices, on="id", how="left", validate="1:1").merge(extra, on="id", how="left", validate="1:1")
        table["brand"] = table["brand"].fillna("").str.strip()
        table["price"] = table["sale_price"].fillna(0.0)
        table["old_price"] = table["market_price"].where(table["market_price"] > table["price"] + 0.5)
        table["off"] = (1 - table["price"] / table["old_price"]).fillna(0.0)
        table["theme"], table["cluster"] = engine.product_theme, engine.product_cluster
        centres = engine.centers / np.linalg.norm(engine.centers, axis=1, keepdims=True)
        table["typical"] = (engine.vectors["sbert"] * centres[engine.product_theme]).sum(1)    # close to its theme's centre
        return table.set_index("id", drop=False)

    # ------------------------------------------------------------ pieces
    def card(self, product_id, **more):
        row = self.catalogue.loc[product_id]
        return {"id": int(product_id), "name": row["name"], "brand": row["brand"], "price": float(row["price"]),
                "old_price": None if pd.isna(row["old_price"]) else float(row["old_price"]),
                "rating": None if pd.isna(row["rating"]) else float(row["rating"]),
                "photo": photo_searches(row), **more}

    def price_of(self, product_id):
        return self.catalogue.at[product_id, "price"]

    def theme_name(self, theme):
        return str(self.engine.themes.at[theme, "theme_name"])

    @functools.cached_property
    def typical(self):
        """{theme: its most typical products}, well rated and one of each type."""
        table = self.catalogue[~self.catalogue["type"].isin(NOT_ON_THE_HOME_PAGE) & (self.catalogue["rating"] >= 4)]
        table = table.sort_values("typical", ascending=False).drop_duplicates(["theme", "type"])
        return {int(theme): group["id"].tolist() for theme, group in table.groupby("theme")}

    def cards(self, picks):
        """Cards for [(product id, the search or bought product it came from)], with the models that agree."""
        votes = {}
        for source in dict.fromkeys(source for _, source in picks):
            mine = [p for p, s in picks if s == source]
            votes.update(zip(mine, self.engine.who_agrees(source, mine)))
        return [self.card(p, because=source if isinstance(source, str) else self.catalogue.at[source, "name"],
                          agree=[MODEL_LABELS[m] for m in votes[p]]) for p, source in picks]

    def cart(self):
        items = [self.card(p, count=n) for p, n in self.shopper.cart.items() if p in self.catalogue.index]
        return {"items": items, "count": sum(i["count"] for i in items),
                "total": sum(i["count"] * i["price"] for i in items),
                "saved": sum(i["count"] * ((i["old_price"] or i["price"]) - i["price"]) for i in items)}

    def order(self, order):
        items = [self.card(i["id"], count=i["count"], paid=i["price"]) for i in order["items"] if i["id"] in self.catalogue.index]
        return {**order, "items": items}


store = Store()


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=store.load, daemon=True).start()
    yield


app = FastAPI(title="Baqala", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def checks(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path != "/api/start" and not store.ready:
        return JSONResponse({"detail": store.error or "The store is still opening."}, 503)
    if request.method != "GET" and request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
        return JSONResponse({"detail": "Other websites can't change this store."}, 403)
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.exception_handler(ValueError)
async def bad_value(_, error):
    return JSONResponse({"detail": str(error)}, 400)


def known(product_id):
    if product_id not in store.catalogue.index:
        raise HTTPException(404, "This product isn't in the store.")
    return product_id


# ---------------------------------------------------------------- the store
@app.get("/api/start")
def start():
    """What the page needs before it can show anything."""
    if not store.ready:
        return {"ready": False, "step": store.step, "error": store.error}
    table, themes = store.catalogue, store.engine.themes
    departments = [{"name": c, "count": int(len(g)), "parts": g["sub_category"].value_counts().index.tolist()}
                   for c, g in table.groupby("category")]
    sizes = table["theme"].value_counts()
    return {"ready": True, "departments": sorted(departments, key=lambda d: -d["count"]),
            "themes": [{"id": int(t), "name": r["theme_name"], "cluster": int(r["cluster"]), "cluster_name": r["cluster_name"],
                        "count": int(sizes.get(t, 0))} for t, r in themes.iterrows()],
            "types": sorted(table["type"].unique().tolist()), "typesLearned": len(store.explain.labels), "searches": list(store.shopper.search_weights()),
            "cart": store.cart()["count"], "products": len(table)}


@app.get("/api/home")
def home():
    """Everything here is chosen by the models, from the searches and the orders."""
    with store.lock:
        me, engine, table = store.shopper, store.engine, store.catalogue
        weights = me.search_weights()
        bought = {p: w for p, w in me.bought_weights().items() if p in table.index}
        kinds = {}
        for p, w in bought.items():
            kinds[table.at[p, "type"]] = kinds.get(table.at[p, "type"], 0) + w / sum(bought.values())
        taken = set(bought) | set(me.cart)
        from_searches = shop.shelves_from_searches(engine, me, seen=taken)
        taken |= {p for shelf in from_searches for p, _ in shelf["picks"]}
        from_orders = shop.shelf_from_orders(engine, me, seen=taken) if bought else []
        taken |= {p for p, _ in from_orders}
        nearby = shop.shelf_from_neighbours(engine, me, store.typical, seen=taken)
        size = table["cluster"].map(engine.themes.drop_duplicates("cluster").set_index("cluster")["cluster_name"]).value_counts()
        home = shop.home_themes(engine, me)
        starter = sorted(store.typical, key=lambda t: (engine.cluster_of_theme[:t] == engine.cluster_of_theme[t]).sum())
        return {"search_count": len(me.searches), "order_count": len(me.orders), "models": len(engine.models),
                "liked": [{"texts": g["searches"], "weight": g["weight"], "read": store.explain.read_as({t: weights[t] for t in g["searches"]})}
                          for g in shop.group_searches(engine, weights)[:4]],
                "bought": sorted(({"type": k, "weight": w} for k, w in kinds.items()), key=lambda k: -k["weight"])[:4],
                "searches": [{"texts": s["searches"], "themes": s["themes"], "checked": int(size.reindex(s["clusters"]).sum()),
                              "products": store.cards(s["picks"])} for s in from_searches],
                "orders": store.cards(from_orders),
                "nearby": [store.card(p, because=store.theme_name(t)) for p, t in nearby], "themes": sorted(home),
                "starter": [] if home else [store.card(store.typical[t][0], because=store.theme_name(t)) for t in starter]}


def about(found):
    """How the search went: which themes and clusters it looked in, and how many products that is."""
    a = found.attrs
    return {"known": a["known"], "themes": a["themes"], "clusters": a["clusters"], "checked": a["searched"], "all": a["products"]}


class Search(BaseModel):
    text: str = Field(max_length=200)
    where: Literal["cluster", "theme", "all"] = "cluster"
    save: bool = False


@app.post("/api/search")
def search(ask: Search):
    with store.lock:
        found = store.engine.recommend(ask.text, 24, search=ask.where)
        if ask.save and found.attrs["known"]:
            store.shopper.add_search(ask.text)
        return {"products": [store.card(r.id, score=float(r.score), theme=r.theme) for r in found.itertuples()], **about(found)}


@app.get("/api/product/{product_id}")
def product(product_id: int):
    row = store.catalogue.loc[known(product_id)]
    with store.lock:
        similar = store.engine.similar_to(product_id, 12, skip=store.shopper.cart)
    return {**store.card(product_id), "description": row["description"], "category": row["category"],
            "sub_category": row["sub_category"], "type": row["type"], "theme": int(row["theme"]),
            "theme_name": store.theme_name(row["theme"]),
            "cluster_name": str(store.engine.themes.at[row["theme"], "cluster_name"]),
            "similar": [store.card(p) for p in similar["id"]]}


@app.get("/api/browse")
def browse(category: str = "", part: str = "", theme: int = -1, sort: str = "best", page: int = 1):
    table = store.catalogue
    if theme >= 0:
        table = table[table["theme"] == theme]
    if category:
        table = table[table["category"] == category]
    if part:
        table = table[table["sub_category"] == part]
    by = {"best": ("typical", False), "rating": ("rating", False), "low": ("price", True), "high": ("price", False),
          "off": ("off", False)}.get(sort, ("typical", False))
    table = table.sort_values(by[0], ascending=by[1], kind="stable", na_position="last")
    first = (max(page, 1) - 1) * PER_PAGE
    return {"count": len(table), "pages": -(-len(table) // PER_PAGE),
            "products": [store.card(p) for p in table["id"].iloc[first:first + PER_PAGE]]}


class CartChange(BaseModel):
    id: int
    count: int = Field(ge=0, le=99)


@app.get("/api/cart")
def cart():
    with store.lock:
        inside = {p for p in store.shopper.cart if p in store.catalogue.index}
        similar = store.engine.for_cart(list(inside), 12) if inside else None
        return {**store.cart(), "similar": [] if similar is None else
                [store.card(r.id, because=r.because_of) for r in similar.itertuples()]}


@app.post("/api/cart")
def change_cart(change: CartChange):
    store.shopper.set_count(known(change.id), change.count)
    return store.cart()


@app.post("/api/orders")
def complete_order():
    with store.lock:
        for gone in [p for p in store.shopper.cart if p not in store.catalogue.index]:
            store.shopper.set_count(gone, 0)
        return store.order(store.shopper.complete_order(store.price_of))


@app.get("/api/orders")
def orders():
    return [store.order(o) for o in reversed(store.shopper.orders)]


class Text(BaseModel):
    text: str = Field(max_length=200)


@app.post("/api/history/forget")
def forget(what: Text):
    store.shopper.forget_search(what.text)
    return {"done": True}


@app.post("/api/history/clear")
def clear():
    store.shopper.clear()
    return {"done": True}


# ---------------------------------------------------------------- analytics
@app.get("/api/analytics/shopper")
def about_the_shopper():
    """Everything the home page bases its choices on."""
    with store.lock:
        me = store.shopper
        weights = me.search_weights()
        counts, last = {}, {}
        for s in me.searches:
            counts[s["text"]], last[s["text"]] = counts.get(s["text"], 0) + 1, s["time"]
        groups = shop.group_searches(store.engine, weights)
        shelf = {g["searches"][0]: i for i, g in enumerate(shop.groups_with_a_shelf(groups, me.searches), 1)}
        bought = {p: w for p, w in me.bought_weights().items() if p in store.catalogue.index}
        lines = [(store.catalogue.loc[i["id"]], i) for o in me.orders for i in o["items"] if i["id"] in store.catalogue.index]
        spent = {}
        for row, item in lines:
            spent[row["category"]] = spent.get(row["category"], 0) + item["count"] * item["price"]
        return {"search_count": len(me.searches), "order_count": len(me.orders),
                "item_count": sum(i["count"] for _, i in lines), "spent": sum(spent.values()), "shelves": shop.SHELVES,
                "interests": [{"weight": g["weight"], "shelf": shelf.get(g["searches"][0]), "searches": [
                    {"text": t, "count": counts[t], "last": last[t], "weight": weights[t]} for t in g["searches"]]} for g in groups],
                "bought": [store.card(p, weight=w / sum(bought.values())) for p, w in list(bought.items())[:12]],
                "departments": sorted(({"name": k, "spent": v} for k, v in spent.items()), key=lambda d: -d["spent"])}


@app.post("/api/analytics/search")
def inside_a_search(ask: Search):
    """The same search, opened up: each model's score for the top products, and each model's own choices."""
    with store.lock:
        engine = store.engine
        found = engine.recommend(ask.text, 10, search=ask.where)
        return {**about(found), "w": engine.w, "text": ask.text,
                "models": [{"key": m, "name": MODEL_LABELS[m], "ours": m in OUR_MODELS} for m in engine.models],
                "products": [{"id": int(r["id"]), "name": r["name"], "score": float(r["score"]),
                              "models": [float(r[m]) for m in engine.models]} for r in found.to_dict("records")],
                "alone": [[store.card(p) for p in engine.recommend(ask.text, 5, search="all", models=[m])["id"]]
                          for m in engine.models]}


@app.post("/api/analytics/text")
def read_a_text(what: Text):
    """One text, followed from the raw words to every model's guess."""
    with store.lock:
        read = store.explain.read(what.text)
        for m in read["models"]:
            m["name"] = MODEL_LABELS[m["key"]]
        return read


@app.get("/api/analytics/words")
def words(department: str = ""):
    with store.lock:
        return {**store.explain.word_facts, "common": store.explain.common_words(department)}


@app.get("/api/analytics/models")
def models(kind: str = ""):
    """How big the models are, how the training went, and what one HMM learned."""
    with store.lock:
        explain = store.explain
        facts = [{"key": m, "name": MODEL_LABELS[m], **f} for m, f in explain.model_facts.items()]
        kinds = [str(k) for k in explain.engine.encoder("hmm").labels] if "hmm" in explain.guessers else []
        kind = kind if kind in kinds else next((k for k in ("Shampoo & Conditioner", *kinds) if k in kinds), "")
        return {"models": facts, **explain.training(), "types": kinds, "type": kind, "hmm": explain.inside_hmm(kind) if kind else []}


@app.get("/api/analytics/mistakes")
def mistakes():
    with store.lock:
        found = store.explain.mistakes
        if not found:
            return None
        names = {**MODEL_LABELS, "together": "All together"}
        return {**found, "models": [{**m, "name": names[m["key"]]} for m in found["models"]]}


@app.get("/api/analytics/themes")
def themes():
    points = pd.read_csv(ART_DIR / "theme_map.csv")
    points = points[points["id"].isin(store.catalogue.index)]
    table = store.engine.themes.reset_index()
    return {"points": {"x": points["x"].round(3).tolist(), "y": points["y"].round(3).tolist(), "theme": points["theme"].tolist(),
                       "name": store.catalogue["name"].loc[points["id"]].tolist(), "id": points["id"].tolist()},
            "themes": [{"id": int(r.theme), "name": r.theme_name, "cluster": int(r.cluster), "cluster_name": r.cluster_name,
                        "products": int(r.train_products), "words": r.top_words} for r in table.itertuples()],
            "figures": sorted(f for f in FIGURES if (RES_DIR / f"{f}.png").exists())}


@app.get("/api/analytics/results")
def results():
    final = (RES_DIR / "results.csv").exists() and (RES_DIR / "system.csv").exists()
    tail = "" if final else "_validation"

    def read(name):
        path = RES_DIR / f"{name}{tail}.csv"
        return json.loads(pd.read_csv(path).to_json(orient="records")) if path.exists() else []
    engine = store.engine
    return {"final": final, "models": read("results"), "system": read("system"), "w": engine.w, "products": len(store.catalogue),
            "vocab": len(store.explain.vocab), "types": len(store.explain.labels), "themes": len(engine.themes),
            "clusters": int(engine.themes["cluster"].nunique())}


@app.get("/api/analytics/catalogue")
def catalogue():
    table = store.catalogue
    groups = table.groupby("category")
    return {"products": len(table), "brands": int(table["brand"].replace("", np.nan).nunique()), "types": int(table["type"].nunique()),
            "rated": float(table["rating"].notna().mean()), "on_offer": float((table["off"] > 0).mean()),
            "departments": sorted(({"name": c, "products": len(g), "price": float(g["price"].median()), "off": float(g["off"].mean()),
                                    "rating": float(g["rating"].mean()) if g["rating"].notna().any() else None}
                                   for c, g in groups), key=lambda d: -d["products"]),
            "ratings": [int(((table["rating"] > r - 0.25) & (table["rating"] <= r + 0.25)).sum()) for r in np.arange(1, 5.01, 0.5)]}


# ---------------------------------------------------------------- files and pages
@app.get("/figures/{name}.png")
def figure(name: str):
    if name not in FIGURES or not (RES_DIR / f"{name}.png").exists():
        raise HTTPException(404)
    return FileResponse(RES_DIR / f"{name}.png")


@app.api_route("/api/{path:path}", methods=["GET", "POST"])
def nothing_here(path: str):
    raise HTTPException(404, "Nothing here.")


app.mount("/static", StaticFiles(directory=APP / "static"), name="static")


@app.get("/{path:path}")
def page(path: str):
    return FileResponse(APP / "static" / "index.html")


def answers(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def free_port(first=8000):
    for port in range(first, first + 20):
        if not answers(port):
            return port
    raise SystemExit("No free port between 8000 and 8019. Close another program and try again.")


def open_browser(port, address):
    for _ in range(60):                          # wait until the server is really there
        if answers(port):
            return webbrowser.open(address)
        time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open the store")
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    port = args.port or free_port()
    address = f"http://127.0.0.1:{port}"
    print(f"\nThe store is at {address}\nKeep this window open while you use it. Close it to stop.\n")
    if not args.no_browser:
        threading.Thread(target=open_browser, args=(port, address), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
