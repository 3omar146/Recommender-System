# Product recommender

Recommends BigBasket products from their **descriptions**.

1. An embedder turns each description into a vector (pre-trained SBERT or ELMo, or the trained RNN / GRU / LSTM).
2. K-means groups products into 90 themes.
3. Hierarchical clustering groups the themes into 11 families.
4. Recommendations come from the product's **theme** (then its family, if the theme is too small),
   ordered by cosine similarity. Typed searches go to the closest theme first.

## Run (Windows, in this folder)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

The first run downloads the dataset and SBERT, then embeds every description.
The vectors are saved in `cache/`. Delete that folder if you replace a model.

If the dataset download fails, download "BigBasket Products.csv" from Kaggle
(surajjha101/bigbasket-entire-product-list-28k-datapoints) and put it in `data/`.

The `models/` folder must contain `itos_desc.pt`, `RNN_desc.pt`, `GRU_desc.pt`, `LSTM_desc.pt`.
It can also hold `SBERT.npy` (product vectors made on Kaggle), which skips embedding the catalogue.
`models/` is not pushed to Git, so copy it separately to another computer.

## Files

| File | What it does |
|---|---|
| `recommender/data.py` | loads and cleans the data |
| `recommender/embedder.py` | SBERT and the trained models |
| `recommender/engine.py` | themes, families, recommendations, scores |
| `app.py` | the interface |

ELMo's product vectors are read from `models/elmo_desc.npy`. Browsing and scores need
nothing else; typing a search with ELMo also needs `pip install tensorflow tensorflow-hub`.
