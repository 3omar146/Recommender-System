"""Interface for the recommender.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from initial_trials.data import load_products
from initial_trials.embedder import MODEL_NAMES
from initial_trials.engine import Recommender

st.set_page_config(page_title="Product recommender", layout="wide")


@st.cache_data(show_spinner="Loading products...")
def get_products():
    return load_products()


@st.cache_resource(show_spinner="Preparing the model...", max_entries=2)
def get_recommender(model_name):
    return Recommender(get_products(), model_name)


@st.cache_data(show_spinner="Scoring...")
def get_scores(model_name):
    return get_recommender(model_name).evaluate()


def show(results):
    """Table of recommended products."""
    columns = ["product", "brand", "sale_price", "sub_category", "from", "similarity", "description"]
    st.dataframe(
        results[[c for c in columns if c in results.columns]],
        hide_index=True,
        column_config={"similarity": st.column_config.NumberColumn(format="%.3f"),
                       "description": st.column_config.TextColumn(width="large")},
    )


st.title("Product recommender")
model_name = st.sidebar.selectbox("Model", MODEL_NAMES)
k = st.sidebar.slider("Number of recommendations", 1, 20, 5)
engine = get_recommender(model_name)
df = engine.df

tab_search, tab_products, tab_scores = st.tabs(["Search", "Products", "Scores"])

with tab_search:
    with st.form("search"):
        query = st.text_area("Describe what you are looking for",
                             placeholder="a gentle shampoo that helps with dandruff")
        submitted = st.form_submit_button("Recommend")
    if submitted and query.strip():
        try:
            results = engine.search(query, k)
        except RuntimeError as error:
            st.warning(str(error))
        else:
            st.caption(f"Closest theme: {results['theme_name'].iloc[0]} "
                       f"(family: {results['family_name'].iloc[0]})")
            show(results)

with tab_products:
    words = st.text_input("Filter by product name")
    matches = df[df["product"].str.contains(words, case=False, regex=False)]
    st.caption(f"{len(matches)} products. Click the box at the left of a row to view one.")
    table = st.dataframe(
        matches[["product", "brand", "sale_price", "sub_category"]]
        if "brand" in matches else matches[["product", "sub_category"]],
        hide_index=True, height=300, on_select="rerun", selection_mode="single-row",
        key=f"products-{words}",
    )
    selected = table.selection.rows
    if selected:
        row = matches.index[selected[0]]
        st.subheader(df.at[row, "product"])
        st.markdown(f"**Family:** {df.at[row, 'family_name']}  |  **Theme:** {df.at[row, 'theme_name']}")
        st.write(df.at[row, "description"])
        st.subheader("Recommended from the same cluster")
        show(engine.similar_to(row, k))

with tab_scores:
    st.markdown("Measured on the **test products**. Higher is better for every number.")
    st.markdown("- **precision@5**: share of 5 recommendations with the same sub-category\n"
                "- **theme / family purity**: share of products matching their cluster's main "
                "sub-category / category\n"
                "- **NMI**: how well the clusters match those labels (0 to 1)")
    one, everything = st.columns(2)
    names = []
    if one.button(f"Score {model_name}"):
        names = [model_name]
    if everything.button("Compare all models"):
        names = MODEL_NAMES
    if names:
        rows = {}
        for name in names:
            try:
                rows[name] = get_scores(name)
            except Exception as error:          # e.g. a missing file for one model
                st.warning(f"{name}: {error}")
        if rows:
            st.dataframe(pd.DataFrame(rows).T.round(3))
