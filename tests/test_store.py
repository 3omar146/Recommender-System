"""Checks for the store. Run:  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT / "src"), str(ROOT / "app")) if p not in sys.path]

import common  # noqa: E402
import shopper as shop  # noqa: E402


class Clock:
    now = 1_000_000_000.0

    def __call__(self):
        return self.now


class Engine:
    """A tiny store with three kinds of products, so these tests don't need the trained models."""
    KINDS = {"tea": 0, "lemon tea": 0, "soap": 1, "hand soap": 1, "rice": 2}

    def __init__(self):
        self.products = pd.DataFrame({"id": np.arange(30) + 100})

    def knows(self, text):
        return text in self.KINDS

    def scores(self, text):
        kind = np.arange(30) // 10
        return (kind == self.KINDS[text]) + 0.01 * (np.arange(30) % (3 + len(text)))

    def recommend(self, text, n):
        return pd.DataFrame({"id": 100 + np.argsort(-self.scores(text), kind="stable")[:n]})

    def similar_to(self, product, n, skip=()):
        first = (product - 100) // 10 * 10 + 100
        return pd.DataFrame({"id": [p for p in range(first, first + 10) if p != product and p not in skip][:n]})


@pytest.fixture
def me(tmp_path):
    return shop.Shopper(tmp_path / "data" / "shopper.json", Clock())


def test_everything_is_still_there_after_a_restart(me):
    me.add_search("  Green   TEA ")
    me.set_count(5, 2)
    me.complete_order(lambda p: 10.5)
    me.set_count(6, 1)
    again = shop.Shopper(me.path)
    assert (again.searches, again.cart, again.orders) == (me.searches, {6: 1}, me.orders)
    assert again.searches[0]["text"] == "green tea" and again.orders[0]["total"] == 21


def test_a_damaged_file_is_kept_aside(me):
    me.add_search("tea")
    me.path.write_text('{"searches": [{"te')
    assert shop.Shopper(me.path).searches == []
    assert me.path.with_suffix(".broken.json").exists()


def test_reloading_a_search_does_not_count_twice(me):
    for text in ("tea", "tea", "soap", "tea"):
        me.add_search(text)
    assert [s["text"] for s in me.searches] == ["tea", "soap", "tea"]


def test_newer_and_repeated_searches_weigh_more(me):
    me.add_search("rice")
    me.add_search("soap")
    assert list(me.search_weights()) == ["soap", "rice"]
    me.add_search("rice")
    assert list(me.search_weights()) == ["rice", "soap"]
    before = me.search_weights()["rice"]
    me.clock.now += 7 * shop.DAY
    assert me.search_weights()["rice"] == pytest.approx(before / 2)


def test_similar_searches_share_a_shelf(me):
    for text in ("rice", "tea", "soap", "lemon tea", "nonsense"):
        me.add_search(text)
    groups = shop.group_searches(Engine(), me.search_weights())
    assert sorted(sorted(g["searches"]) for g in groups) == [["lemon tea", "tea"], ["rice"], ["soap"]]
    assert set(groups[0]["searches"]) == {"tea", "lemon tea"} and sum(g["weight"] for g in groups) == pytest.approx(1)
    shelves = shop.shelves_from_searches(Engine(), me, n=6, seen={100})
    shown = [p for s in shelves for p, _ in s["picks"]]
    assert len(shown) == len(set(shown)) == 18 and 100 not in shown


def test_the_newest_search_always_gets_a_shelf():
    groups = [{"searches": [t], "weight": w} for t, w in (("a", .4), ("b", .3), ("c", .2), ("d", .1))]
    log = [{"text": t} for t in ("a", "b", "c", "d", "unknown")]
    assert [g["searches"][0] for g in shop.groups_with_a_shelf(groups, log)] == ["a", "b", "d"]
    assert [g["searches"][0] for g in shop.groups_with_a_shelf(groups, log[:3])] == ["a", "b", "c"]
    assert shop.groups_with_a_shelf([], []) == []


def test_places_follow_the_weights():
    lists = {"a": list(range(20)), "b": list(range(10, 30))}
    picks = shop.share_out(lists, {"a": 2, "b": 1}, 9)
    assert [name for _, name in picks].count("a") == 6 and len({p for p, _ in picks}) == 9
    assert shop.share_out({"a": [1, 2], "b": [2]}, {"a": 1, "b": 1}, 9, seen={1}) == [(2, "a")]


def test_orders_suggest_similar_products_but_never_the_same_ones(me):
    me.set_count(100, 4)
    me.set_count(115, 1)
    me.complete_order(lambda p: 1)
    me.set_count(101, 1)
    picks = shop.shelf_from_orders(Engine(), me, n=6)
    assert [because for _, because in picks].count(100) == 4                 # 4 pieces weigh twice as much as 1
    assert not {p for p, _ in picks} & {100, 115, 101}
    assert me.cart == {101: 1}
    with pytest.raises(ValueError):
        shop.Shopper(me.path.with_name("other.json")).complete_order(lambda p: 1)


def test_neighbours_come_from_the_same_cluster_but_another_theme(me):
    engine = Engine()                                        # themes: 0 tea, 1 soap, 2 rice, 3 coffee. Tea and coffee share a cluster
    engine.product_theme = np.repeat([0, 1, 2], 10)
    engine.cluster_of_theme = np.array([7, 8, 9, 7])
    engine.centers = np.eye(4) + 0.1
    engine.encode = lambda model, text: engine.KINDS[text]
    engine.nearest_themes = lambda theme, n: np.array([[theme]])
    typical = {0: [100], 1: [110], 2: [120], 3: [201, 202, 203, 204, 205, 206]}
    me.add_search("tea")
    assert shop.home_themes(engine, me) == {0: 1}
    me.set_count(202, 1)                                     # already in the cart
    assert shop.shelf_from_neighbours(engine, me, typical) == [(201, 3), (203, 3), (204, 3), (205, 3)]
    me.add_search("rice")                                    # rice is alone in its cluster, so it has no neighbours
    assert {t for _, t in shop.shelf_from_neighbours(engine, me, typical, seen=[201])} == {3}
    assert shop.shelf_from_neighbours(engine, shop.Shopper(me.path.with_name("new.json")), typical) == []


@pytest.mark.skipif(not (common.ART_DIR / "groups.csv").exists(), reason="needs trained models")
def test_the_website(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import server
    from recommend import Recommender
    engine = Recommender()
    monkeypatch.setattr(engine, "encode", lambda model, text: engine.vectors[model][[len(text) * 7]])   # no SBERT download
    monkeypatch.setattr(server.store, "load", lambda: None)
    monkeypatch.setattr(server.store, "shopper", shop.Shopper(tmp_path / "shopper.json"))
    monkeypatch.setattr(server.store, "engine", engine, raising=False)
    monkeypatch.setattr(server.store, "catalogue", server.store._catalogue(), raising=False)
    monkeypatch.setattr(server.store, "explain", server.Explainer(engine), raising=False)
    with TestClient(server.app) as web:
        assert web.get("/api/home").status_code == 503                       # still opening
        assert web.get("/api/start").json()["ready"] is False
        monkeypatch.setattr(server.store, "ready", True)
        assert web.get("/api/start").json()["products"] == len(engine.products)
        fresh = web.get("/api/home").json()
        assert fresh["searches"] == fresh["orders"] == fresh["nearby"] == [] and len(fresh["starter"]) == len(engine.themes)

        found = web.post("/api/search", json={"text": "green tea", "save": True}).json()
        assert len(found["products"]) == 24 and found["checked"] < found["all"]
        web.post("/api/search", json={"text": "shampoo", "save": False})
        first, second = (p["id"] for p in found["products"][:2])
        assert web.post("/api/cart", json={"id": first, "count": 2}).json()["count"] == 2
        assert len(web.get("/api/cart").json()["similar"]) == 12
        assert web.post("/api/orders").json()["number"] == 1001
        assert web.post("/api/orders").status_code == 400                    # the cart is empty now

        home = web.get("/api/home").json()
        assert [s["texts"] for s in home["searches"]] == [["green tea"]]
        assert len(home["orders"]) == 12 and home["nearby"] and home["starter"] == []
        ids = [p["id"] for p in home["orders"] + home["searches"][0]["products"] + home["nearby"]]
        assert len(ids) == len(set(ids)) and first not in ids                 # nothing twice, nothing already bought
        assert len(home["searches"][0]["themes"]) == 2 and home["searches"][0]["checked"] == found["checked"]
        assert all(len(p["agree"]) <= home["models"] for p in home["orders"]) and home["orders"][0]["agree"]

        for path in ("product/%d" % second, "browse?theme=3&sort=low&page=2", "browse?category=Beverages", "orders", "analytics/shopper",
                     "analytics/themes", "analytics/results", "analytics/catalogue", "analytics/mistakes", "analytics/words?department=Beverages"):
            assert web.get("/api/" + path).status_code == 200, path
        assert len(web.post("/api/analytics/search", json={"text": "green tea"}).json()["alone"]) == len(engine.models)
        assert web.get("/api/product/-1").status_code == 404 and web.post("/api/cart", json={"id": -1, "count": 1}).status_code == 404
        assert web.post("/api/search", json={"text": "???"}).status_code == 400
        assert web.post("/api/history/clear", headers={"sec-fetch-site": "cross-site"}).status_code == 403
        assert "<title>Baqala</title>" in web.get("/product/5").text
        web.post("/api/history/clear")
        assert web.get("/api/home").json() == fresh


@pytest.mark.skipif(not common.vector_path("sbertnet").exists(), reason="needs version 2 weights")
def test_the_explanations_are_consistent(monkeypatch):
    from explain import WORDS_SHOWN, Explainer
    from recommend import Recommender
    engine = Recommender()

    class NoDownload:                                      # stands in for SBERT and the layer on top of it
        model = type("Model", (), {"tokenizer": None, "parameters": lambda self: []})()

        def encode(self, texts):
            return engine.vectors["sbertnet"][:len(texts)]
    engine._encoders.update(sbert=NoDownload(), sbertnet=NoDownload())
    explain = Explainer(engine)

    read = explain.read("Crunchy <b>Chicken</b> snack for DOGS, 500g qqqzzz")
    assert [w["word"] for w in read["words"]] == ["crunchy", "chicken", "snack", "for", "dogs", "g", "qqqzzz"]
    assert read["words"][-1]["id"] is None and read["words"][3]["tfidf"] == 0
    assert np.allclose(np.sum(read["attention"], 1), 1, atol=0.01)
    for m in read["models"]:
        assert len(m["words"]) == 7 and 0.99 < explain.guesses(m["key"], ["green tea"]).sum() < 1.01
        assert m["top"][0][1] == max(p for _, p in m["top"])
    long = explain.read("green tea " * 60)
    assert len(long["words"]) == common.MAX_WORDS and len(long["attention"]) == long["shown"] == WORDS_SHOWN
    assert explain.read("tea")["attention"] is None and explain.read("tea")["models"][0]["words"] == []
    with pytest.raises(ValueError):
        explain.read("123 !!")

    found = explain.mistakes                                # the saved guesses against the real types
    test = common.rows_of(engine.products, "test")
    lstm = next(m for m in found["models"] if m["key"] == "lstm")
    guess = np.asarray(engine.vectors["lstm"][test].argmax(1)).ravel()
    known = explain.truth[test] >= 0
    assert lstm["right"] == pytest.approx((guess == explain.truth[test])[known].mean())
    assert all(m["right"] <= m["five"] <= 1 for m in found["models"])
    assert explain.common_words("Beverages")[0]["word"] == "tea"
    assert len(explain.inside_hmm("Tea Bags")) == engine.encoder("hmm").parts[0].shape[1]
