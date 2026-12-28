"""Interface for trying the recommendation engine.  Run:  streamlit run app.py"""
import streamlit as st

from recommender.data import load_products
from recommender.embedder import MODEL_NAMES
from recommender.engine import Recommender

st.set_page_config(page_title="Product recommender", layout="wide")


@st.cache_data(show_spinner="Loading products...")
def get_products():
    return load_products()


@st.cache_resource(show_spinner="Preparing the model (the first time takes a while)...")
def get_recommender(model_name):
    return Recommender(get_products(), model_name)


def show(results):
    columns = ["product", "brand", "sale_price", "sub_category", "theme_name", "from", "similarity", "description"]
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

tab_product, tab_text, tab_themes, tab_scores = st.tabs(
    ["Similar products", "Search by description", "Themes and families", "Scores"])

with tab_product:
    words = st.text_input("Filter product names", "shampoo")
    matches = df[df["product"].str.contains(words, case=False, regex=False)]
    if matches.empty:
        st.info("No product name contains that text.")
    else:
        row = st.selectbox(f"Pick a product ({len(matches)} matches)", matches.index,
                           format_func=lambda i: df.at[i, "product"])
        st.markdown(f"**Family:** {df.at[row, 'family_name']}  |  **Theme:** {df.at[row, 'theme_name']}")
        st.write(df.at[row, "description"])
        st.subheader("Recommended from this theme")
        results = engine.similar_to(row, k)
        show(results)
        same = (results["sub_category"] == df.at[row, "sub_category"]).sum()
        st.caption(f"{same} of {len(results)} share the sub-category of the picked product.")

with tab_text:
    query = st.text_area("Describe what you are looking for",
                         "a gentle shampoo that helps with dandruff")
    if query.strip():
        results = engine.search(query, k)
        st.caption(f"Closest theme: {results['theme_name'].iloc[0]}")
        show(results)

with tab_themes:
    family = st.selectbox("Family", sorted(df["family"].unique()),
                          format_func=lambda f: f"{f}: {df.loc[df.family == f, 'family_name'].iloc[0]}")
    in_family = df[df["family"] == family]
    theme = st.selectbox("Theme", sorted(in_family["theme"].unique()),
                         format_func=lambda t: f"{t}: {df.loc[df.theme == t, 'theme_name'].iloc[0]}")
    in_theme = in_family[in_family["theme"] == theme]
    st.caption(f"{len(in_theme)} products. Names are the most common category label in each group.")
    st.dataframe(in_theme[["product", "sub_category", "description"]], hide_index=True)

with tab_scores:
    st.write("Measured on the test products for the selected model.")
    if st.button("Calculate"):
        with st.spinner("Scoring..."):
            for column, (name, value) in zip(st.columns(3), engine.evaluate().items()):
                column.metric(name, f"{value:.3f}")
