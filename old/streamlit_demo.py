"""The demo page.  Run:  streamlit run app/demo.py"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import ART_DIR, MODEL_LABELS, OUR_MODELS, RES_DIR  # noqa: E402

st.set_page_config(page_title="Product recommender", page_icon="🛒", layout="wide", initial_sidebar_state="expanded")

EXAMPLES = ["green tea", "shampoo for dry hair", "dark chocolate", "food for puppies", "steel water bottle", "face wash for oily skin"]
SEARCH_LABELS = {"cluster": "Closest clusters", "all": "Every product", "theme": "Closest theme only"}


@st.cache_resource(show_spinner="Loading the models. The first time takes a minute...")
def load_engine():
    from recommend import Recommender
    engine = Recommender()
    engine.recommend("green tea")            # warm up, so the first real search is fast
    return engine


@st.cache_data
def load_catalog():
    path = ART_DIR / "catalog.csv"
    return pd.read_csv(path).set_index("id") if path.exists() else pd.DataFrame()


def plain(text):
    """Show product names as they are, without Markdown reading symbols like * or $."""
    text = str(text)
    for symbol in "\\`*_{}[]()#+!|$~:<>":
        text = text.replace(symbol, "\\" + symbol)
    return text


def details(product_id):
    """Brand, price and rating in one short line."""
    catalog = load_catalog()
    if product_id not in catalog.index:
        return ""
    row, parts = catalog.loc[product_id], []
    if isinstance(row.get("brand"), str):
        parts.append(plain(row["brand"].strip()))
    if pd.notna(row.get("sale_price")):
        parts.append(f"₹{row['sale_price']:,.0f}")
    if pd.notna(row.get("rating")):
        parts.append(f"{row['rating']:.1f} ★")
    return "  ·  ".join(parts)


def add_to_cart(product_id):
    cart = st.session_state.cart
    cart[product_id] = cart.get(product_id, 0) + 1


def take_out(product_id):
    cart = st.session_state.cart
    cart[product_id] -= 1
    if cart[product_id] == 0:
        del cart[product_id]


def empty_cart():
    st.session_state.cart = {}


def price_of(product_id):
    catalog = load_catalog()
    price = catalog["sale_price"].get(product_id) if "sale_price" in catalog else None
    return float(price) if pd.notna(price) else 0.0


def show_cart(engine):
    """The sidebar: what's in the cart, and similar products."""
    cart = st.session_state.cart
    st.header("Cart")
    if not cart:
        st.caption("Your cart is empty. Press Add next to a product, and similar ones will show up here.")
        return
    names = engine.products.set_index("id")["name"]
    for product_id, count in cart.items():
        text, less, more = st.columns([6, 1.3, 1.3], vertical_alignment="center")
        text.markdown(f"{plain(names[product_id])}  \n:gray[{count} × ₹{price_of(product_id):,.0f}]")
        less.button("−", key=f"less{product_id}", on_click=take_out, args=(product_id,), type="tertiary", help="Take one out")
        more.button("＋", key=f"more{product_id}", on_click=add_to_cart, args=(product_id,), type="tertiary", help="Add one more")
    st.markdown(f"**Total: ₹{sum(price_of(p) * n for p, n in cart.items()):,.0f}**")
    st.button("Empty the cart", on_click=empty_cart)

    st.divider()
    st.subheader("Similar to your cart")
    for item in engine.for_cart(cart, 6).itertuples():
        text, add = st.columns([5, 2], vertical_alignment="center")
        reason = f"  \n:gray[Similar to {plain(item.because_of)}]" if len(cart) > 1 else ""
        text.markdown(f"**{plain(item.name)}**  \n{details(item.id)}{reason}")
        add.button("Add", key=f"similar{item.id}", on_click=add_to_cart, args=(item.id,))


def use_example():
    if st.session_state.example:
        st.session_state.query = st.session_state.example


# ---------------------------------------------------------------- nothing trained yet
if not (ART_DIR / "groups.csv").exists():
    st.title("Almost there")
    st.write("The trained models aren't on this computer yet.")
    st.markdown("1. Run `notebooks/train_all.ipynb` on Kaggle.\n2. Then run this in the project folder:")
    st.code("python src/download_weights.py")
    st.write("Reload this page when it's done.")
    st.stop()

engine = load_engine()
st.session_state.setdefault("cart", {})
with st.sidebar:
    show_cart(engine)

st.title("Find similar products")
search_tab, compare_tab, themes_tab, results_tab = st.tabs(["Search", "Compare the models", "Themes and clusters", "Results"])

# ---------------------------------------------------------------- search
with search_tab:
    st.session_state.setdefault("query", "green tea")
    left, middle, right = st.columns([5, 2, 1.4], vertical_alignment="bottom")
    query = left.text_input("What are you looking for?", key="query", placeholder="green tea")
    where = middle.selectbox("Where to search", list(SEARCH_LABELS), format_func=SEARCH_LABELS.get)
    how_many = right.number_input("Results", 3, 20, 10)
    st.pills("Examples", EXAMPLES, key="example", on_change=use_example, label_visibility="collapsed")

    results = None
    if query.strip():
        try:
            results = engine.recommend(query, int(how_many), search=where)
        except ValueError as error:
            st.info(str(error))
    if results is not None:
        info = results.attrs
        if not info["known"]:
            st.warning("None of these words are in our products, so the results below are only a guess.")
        a, b, c = st.columns([3, 3, 2])
        a.markdown("**Nearest themes**  \n" + "  \n".join(plain(t) for t in info["themes"]))
        b.markdown("**Clusters we search**  \n" + ("  \n".join(plain(x) for x in info["clusters"])
                                                   if where == "cluster" else SEARCH_LABELS[where]))
        c.markdown(f"**Products checked**  \n{info['searched']:,} of {info['products']:,}")
        st.divider()
        for i, row in enumerate(results.itertuples(), 1):
            name, group, match, add = st.columns([5, 4, 2, 1.2], vertical_alignment="center")
            name.markdown(f"**{i}. {plain(row.name)}**  \n{details(row.id)}")
            group.markdown(f"{plain(row.theme)}  \n:gray[Cluster: {plain(row.cluster)}]")
            match.progress(min(max(float(row.score), 0.0), 1.0), text=f"score {row.score:.2f}")
            add.button("Add", key=f"add{row.id}", on_click=add_to_cart, args=(row.id,))
        with st.expander("How each model scored these products"):
            ours = ", ".join(MODEL_LABELS[m] for m in engine.models if m in OUR_MODELS)
            st.caption(f"Every model gives each product a score from 0 to 1. The final score is {engine.w:.0%} from the models "
                       f"we trained ({ours}) and {1 - engine.w:.0%} from SBERT and TF-IDF.")
            table = results[["name", "score"] + engine.models].rename(columns={"name": "Product", "score": "Final", **MODEL_LABELS})
            st.dataframe(table, hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.2f") for c in table.columns[1:]})

# ---------------------------------------------------------------- one column per model
with compare_tab:
    st.write("The same search, answered by each model on its own. This one looks at every product.")
    if query.strip() and results is not None:
        st.subheader(plain(query))
        for start in range(0, len(engine.models), 3):
            for column, model in zip(st.columns(3), engine.models[start:start + 3]):
                with column.container(border=True):
                    st.markdown(f"**{MODEL_LABELS[model]}**")
                    alone = engine.recommend(query, 5, search="all", models=[model])
                    st.markdown("\n".join(f"{i}. {plain(n)}" for i, n in enumerate(alone["name"], 1)))
    else:
        st.info("Type something in the Search tab first.")

# ---------------------------------------------------------------- themes and clusters
with themes_tab:
    themes = engine.themes.reset_index()
    st.write(f"{len(engine.products):,} products are grouped into {len(themes)} themes. "
             f"Similar themes are then grouped into {themes['cluster'].nunique()} clusters.")
    names = themes.drop_duplicates("cluster").set_index("cluster")["cluster_name"].sort_index()
    chosen = st.selectbox("Cluster", names.index, format_func=lambda c: f"{c}. {names[c]}")
    left, right = st.columns(2)
    inside = themes[themes["cluster"] == chosen]
    left.dataframe(inside[["theme_name", "train_products", "top_words"]].rename(
        columns={"theme_name": "Theme", "top_words": "Most typical words", "train_products": "Products"}),
        hide_index=True)
    points = pd.read_csv(ART_DIR / "theme_map.csv").merge(engine.products[["id", "name"]], on="id")
    points["theme_name"] = points["theme"].map(engine.themes["theme_name"])
    points["Cluster"] = (points["cluster"] == chosen).map({True: "This cluster", False: "Other clusters"})
    chart = alt.Chart(points.sort_values("Cluster")).mark_circle(size=22).encode(
        x=alt.X("x", axis=None), y=alt.Y("y", axis=None),
        color=alt.Color("Cluster", scale=alt.Scale(domain=["This cluster", "Other clusters"], range=["#257de0", "#b8b8b8"]),
                        legend=alt.Legend(title=None, orient="top")),
        opacity=alt.condition(alt.datum.Cluster == "This cluster", alt.value(0.9), alt.value(0.25)),
        tooltip=[alt.Tooltip("name", title="Product"), alt.Tooltip("theme_name", title="Theme")])
    right.altair_chart(chart.properties(height=430))
    right.caption("Each dot is a product. Close dots have similar descriptions.")
    if (RES_DIR / "dendrogram.png").exists():
        st.image(str(RES_DIR / "dendrogram.png"), width=900)

# ---------------------------------------------------------------- results
with results_tab:
    final = (RES_DIR / "results.csv").exists()
    tail = "" if final else "_validation"
    if (RES_DIR / f"results{tail}.csv").exists():
        st.write("Precision@10 is how many of the 10 recommended products have the same type as the product we searched with. "
                 + ("Measured on the test set." if final else "Measured on the validation set."))
        number = st.column_config.NumberColumn
        st.subheader("Each model alone")
        st.dataframe(pd.read_csv(RES_DIR / f"results{tail}.csv"), hide_index=True, column_config={
            "model": "Model", "learned_from": "Learned from", "precision_full_text": number("Full text", format="%.3f"),
            "precision_name_only": number("Name only", format="%.3f"),
            "training_seconds": number("Training time (s)", format="%.0f")})
        st.subheader("The full system")
        st.dataframe(pd.read_csv(RES_DIR / f"system{tail}.csv"), hide_index=True, column_config={
            "version": st.column_config.TextColumn("Version", width="large"),
            "precision_full_text": number("Full text", format="%.3f"),
            "precision_name_only": number("Name only", format="%.3f"),
            "share_searched": number("Products searched", format="percent")})
    else:
        st.info("No results yet. Run: python src/evaluate.py --final")
