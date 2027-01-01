"""Remembers what the shopper searched for and bought, and picks products for the home page.

Everything is saved in one file on this computer: userdata/shopper.json

From searches:  1. Weigh them. The newest counts most, and searching for something again adds to it.
                2. Group the ones that mean the same thing, like "green tea" and "lemon tea".
                3. The strongest groups each get a shelf. The newest search always gets one.
From orders:    every bought product suggests similar ones. Recent and bigger purchases get more places.
From clusters:  themes in the same cluster as yours, for something a little different.
"""
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

DAY = 24 * 60 * 60

# searches
NEXT_SEARCH = 0.9        # each newer search makes the older ones count 10% less
SEARCH_HALF_LIFE = 7     # after this many days a search counts half
SAME_INTEREST = 0.25     # two searches belong together when their scores correlate at least this much
SHELVES = 3              # how many groups of searches get a shelf
SEARCHES_USED = 30       # older searches than this are ignored

# orders
NEXT_ORDER = 0.8         # each newer order makes the older ones count 20% less
ORDER_HALF_LIFE = 30     # people buy groceries again for longer than they search for them

# neighbour themes
PER_NEIGHBOUR = 4        # no theme gets more places than this


class Shopper:
    """The shopper's searches, cart and orders. Saved after every change."""

    def __init__(self, path, clock=time.time):
        self.path, self.clock, self.lock = Path(path), clock, threading.RLock()
        self.searches, self.cart, self.orders = [], {}, []       # searches and orders: oldest first
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self.searches = [{"text": str(s["text"]), "time": float(s["time"])} for s in saved["searches"]]
                self.cart = {int(p): int(n) for p, n in saved["cart"].items()}
                self.orders = [{"number": int(o["number"]), "time": float(o["time"]), "total": float(o["total"]),
                                "items": [{"id": int(i["id"]), "count": int(i["count"]), "price": float(i["price"])}
                                          for i in o["items"]]} for o in saved["orders"]]
            except (ValueError, KeyError, TypeError, AttributeError):
                self.searches, self.cart, self.orders = [], {}, []
                os.replace(self.path, self.path.with_suffix(".broken.json"))      # keep it, but start fresh

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        draft = self.path.with_suffix(".tmp")
        draft.write_text(json.dumps({"searches": self.searches, "cart": self.cart, "orders": self.orders}, indent=1),
                         encoding="utf-8")
        for attempt in range(5):
            try:
                return os.replace(draft, self.path)
            except PermissionError:              # Windows: another program is looking at the file for a moment
                if attempt == 4:
                    raise
                time.sleep(0.1)

    # ------------------------------------------------------------ searches
    def add_search(self, text):
        """Save a search. Reloading the same page doesn't count twice."""
        text = " ".join(text.lower().split())
        with self.lock:
            if text and not (self.searches and self.searches[-1]["text"] == text):
                self.searches = self.searches[-499:] + [{"text": text, "time": self.clock()}]
                self._save()

    def forget_search(self, text):
        with self.lock:
            self.searches = [s for s in self.searches if s["text"] != text]
            self._save()

    def search_weights(self):
        """{search: weight}, strongest first."""
        weights, now = {}, self.clock()
        for age, search in enumerate(reversed(self.searches)):
            days = max(now - search["time"], 0) / DAY
            weight = NEXT_SEARCH ** age * 0.5 ** (days / SEARCH_HALF_LIFE)
            if search["text"] in weights or len(weights) < SEARCHES_USED:
                weights[search["text"]] = weights.get(search["text"], 0) + weight
        return dict(sorted(weights.items(), key=lambda pair: -pair[1]))

    # ------------------------------------------------------------ cart and orders
    def set_count(self, product_id, count):
        with self.lock:
            if count > 0:
                self.cart[product_id] = min(count, 99)
            else:
                self.cart.pop(product_id, None)
            self._save()

    def complete_order(self, price_of):
        """Turn the cart into a finished order."""
        with self.lock:
            if not self.cart:
                raise ValueError("The cart is empty.")
            items = [{"id": p, "count": n, "price": float(price_of(p))} for p, n in self.cart.items()]
            order = {"number": max((o["number"] for o in self.orders), default=1000) + 1, "time": self.clock(),
                     "total": round(sum(i["price"] * i["count"] for i in items), 2), "items": items}
            self.orders.append(order)
            self.cart = {}
            self._save()
            return order

    def bought_weights(self):
        """{product id: weight}, strongest first."""
        weights, now = {}, self.clock()
        for age, order in enumerate(reversed(self.orders)):
            days = max(now - order["time"], 0) / DAY
            for item in order["items"]:
                weight = NEXT_ORDER ** age * 0.5 ** (days / ORDER_HALF_LIFE) * item["count"] ** 0.5
                weights[item["id"]] = weights.get(item["id"], 0) + weight
        return dict(sorted(weights.items(), key=lambda pair: -pair[1]))

    def clear(self):
        """Forget the searches and the orders. The cart stays."""
        with self.lock:
            self.searches, self.orders = [], []
            self._save()


# ---------------------------------------------------------------- choosing products
def share_out(lists, weights, n, seen=()):
    """Fill n places from several ranked lists. A list with twice the weight gets about twice the places.

    lists: {name: [product ids, best first]}. Returns [(product id, name of the list it came from)].
    Every place goes to the list with the highest weight / (places it has + 1), like seats in an election.
    """
    left, places, seen, picked = {k: list(v) for k, v in lists.items()}, dict.fromkeys(lists, 0), set(seen), []
    while len(picked) < n:
        for options in left.values():
            while options and options[0] in seen:
                options.pop(0)
        waiting = [k for k, options in left.items() if options]
        if not waiting:
            break
        name = max(waiting, key=lambda k: weights[k] / (places[k] + 1))
        product = left[name].pop(0)
        places[name] += 1
        seen.add(product)
        picked.append((product, name))
    return picked


def group_searches(engine, weights):
    """Put searches together when they rank the whole store in a similar way.

    "green tea" and "tea bags" share only one word, but they push the same products up and the same ones down.
    Returns [{"searches": [...], "weight": share of all the weight}], strongest first.
    """
    texts = [t for t in weights if engine.knows(t)]
    if not texts:
        return []
    group = np.ones(len(texts), dtype=int)
    if len(texts) > 1:
        distance = np.clip(1 - np.corrcoef(np.vstack([engine.scores(t) for t in texts])), 0, 2)
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(distance, checks=False), "average")
        group = fcluster(tree, 1 - SAME_INTEREST, "distance")
    total = sum(weights[t] for t in texts)
    groups = [[t for t, g in zip(texts, group) if g == k] for k in np.unique(group)]
    return sorted(({"searches": g, "weight": sum(weights[t] for t in g) / total} for g in groups),
                  key=lambda g: -g["weight"])


def groups_with_a_shelf(groups, searches, shelves=SHELVES):
    """The strongest groups. If the newest search isn't in one of them, its group takes the last shelf."""
    chosen = groups[:shelves]
    group_of = {text: group for group in groups for text in group["searches"]}
    newest = next((group_of[s["text"]] for s in reversed(searches) if s["text"] in group_of), None)
    if newest is not None and newest not in chosen:
        chosen[-1] = newest
    return chosen


def shelves_from_searches(engine, shopper, n=12, seen=()):
    """One shelf for each chosen group of searches."""
    weights, seen, result = shopper.search_weights(), set(seen), []
    for group in groups_with_a_shelf(group_searches(engine, weights), shopper.searches):
        found = {t: engine.recommend(t, n + 10) for t in group["searches"]}
        picks = share_out({t: table["id"].tolist() for t, table in found.items()}, weights, n, seen)
        seen.update(p for p, _ in picks)
        if picks:
            looked = {k: list(dict.fromkeys(name for table in found.values() for name in table.attrs.get(k, [])))
                      for k in ("themes", "clusters")}                # where these searches looked
            result.append({**group, **looked, "picks": picks})
    return result


def shelf_from_orders(engine, shopper, n=12, seen=()):
    """Products similar to what was bought. Nothing that's already bought or in the cart."""
    known = set(engine.products["id"])
    weights = {p: w for p, w in shopper.bought_weights().items() if p in known}
    skip = set(weights) | set(shopper.cart) | set(seen)
    strongest = list(weights)[:n]
    lists = {p: engine.similar_to(p, n, skip=skip)["id"].tolist() for p in strongest}
    return share_out(lists, weights, n)


def home_themes(engine, shopper):
    """{theme: weight} for the themes the searches and the bought products belong to."""
    home, themes = {}, dict(zip(engine.products["id"], engine.product_theme))
    searches = {t: w for t, w in shopper.search_weights().items() if engine.knows(t)}
    bought = {p: w for p, w in shopper.bought_weights().items() if p in themes}
    for weights, find in ((searches, lambda t: engine.nearest_themes(engine.encode("sbert", t), 1)[0, 0]), (bought, themes.get)):
        for thing, w in weights.items():                                  # all searches together count as much as all orders
            theme = int(find(thing))
            home[theme] = home.get(theme, 0) + w / sum(weights.values())
    return home


def shelf_from_neighbours(engine, shopper, typical, n=12, seen=()):
    """Something a little different: products from other themes in the same clusters as the home themes.

    The closest themes get the most places, up to 4 each. typical: {theme: [product ids, most typical first]}.
    Returns [(product id, theme)].
    """
    home, bought = home_themes(engine, shopper), shopper.bought_weights()
    close, cluster, places = engine.centers @ engine.centers.T, engine.cluster_of_theme, {}
    for theme, w in home.items():
        for other in np.flatnonzero(cluster == cluster[theme]).tolist():
            if other not in home:
                places[other] = places.get(other, 0) + w * max(float(close[theme, other]), 0.01)
    skip = set(seen) | set(bought) | set(shopper.cart)
    return share_out({t: [p for p in typical.get(t, []) if p not in skip][:PER_NEIGHBOUR] for t in places}, places, n)
