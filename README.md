# Product recommender (NLP project, topic 25)

Type a product, get similar products. It uses an RNN, an LSTM, a GRU, HMMs and two Transformers (one we train, and SBERT, which comes pre-trained) on the BigBasket dataset.

How it works:

1. SBERT turns every description into numbers. Products with similar numbers form **themes**, and similar themes form **clusters**.
2. The RNN, LSTM, GRU, Transformer, HMMs and a small layer on top of SBERT learn to guess a product's **type**, like "Green Tea" or "Shampoo".
3. A search only looks inside the clusters closest to it. All the models score what's there, and the best 10 are shown.
4. The store remembers what you search for and buy, and fills its home page with similar products.

## Run it

### 1. Get your DagsHub token
1. Make an account on [dagshub.com](https://dagshub.com).
2. Open [dagshub.com/user/settings/tokens](https://dagshub.com/user/settings/tokens) and copy your token.

You don't have to create a repo. The code makes a private one called `nlp-recommender` the first time.

### 2. Train on Kaggle
1. On Kaggle: *Create > Notebook*, then *File > Import Notebook* and upload `notebooks/train_all.ipynb`.
2. *Add Input*: search `BigBasket Entire Product List` and add the one by *surajjha101*.
3. *Session options*: Accelerator = GPU, Internet = On.
4. *Add-ons > Secrets*: add `DAGSHUB_TOKEN` with your token as the value, and attach it to the notebook.
5. *Run All*.

You can watch the scores live on your DagsHub repo page, under *Experiments*.

The free DagsHub plan allows 100 logged runs and 2 collaborators on a private repo. One full run of the notebook logs 11, so you have room for about 9 full runs. After that, delete old runs or make the repo public.

### 3. Run the demo on your laptop
Double-click `run_demo.bat`. The first time, it:

1. Installs the packages. This takes a few minutes.
2. Opens a file called `.env` in Notepad. Paste your token after `DAGSHUB_TOKEN=`, save, and close it.
3. Downloads the weights from DagsHub and opens the store in your browser.

Keep the black window open while you use the store. Close it to stop.

Trained again? Just start the demo. It checks DagsHub for newer weights every time and only downloads what changed.

The `.env` file stays on your laptop. Don't send it to anyone or upload it.

**DagsHub not working?** Download `nlp_artifacts.zip` from the notebook's *Output* tab. Extract it into the project folder, so the `artifacts` folder sits next to `src`. Then double-click `run_demo.bat`.

## The store

| Page | What's there |
|---|---|
| Home | Only recommendations: shelves for what you searched for and what you bought, how many models agree with each product, and something a little different from the same clusters |
| Search and product pages | The closest products, found by all the models together |
| Cart | Similar products for everything in it, and *Complete order* |
| Analytics | The NLP behind the store, and how good it is |

The analytics pages:

| Page | What it shows |
|---|---|
| Overview | The whole pipeline, from a product's text to a recommendation, and the final scores |
| Reading text | Type anything and see the words the models get, what each model thinks it is, which words mattered and what the Transformer looks at |
| The models | How each one works, its training curves, and what the HMM's hidden states learned |
| Model results | Precision@10, accuracy per department, and the types the models mix up |
| Inside a search | How one search picks its products, step by step |
| Themes and clusters | A map of the products, and what's in each cluster |
| Your shopping | What your searches and orders say you like. *Clear* is here too |
| The catalogue | Products, departments and prices |

**Photos:** the dataset has none. Your browser looks each product up on Bing by name and shows the photo straight from there, so you need internet. Nothing is saved in the project. A few photos will be of the wrong product. If none is found, the store draws a plain pack.

## Working as a team

`train_all.ipynb` does everything in one go. If each of you wants to train your own part:

| Notebook | Who | What it trains |
|---|---|---|
| `person1_data_rnn_hmm.ipynb` | Person 1 (Omar) | RNN, HMM |
| `person2_tfidf_lstm_gru.ipynb` | Person 2 | TF-IDF, LSTM, GRU, Transformer |
| `person3_sbert_themes.ipynb` | Person 3 | SBERT, themes, clusters |
| `final_evaluation.ipynb` | Anyone, last | Tunes the weights and runs the test |

The three person notebooks can run at the same time. Everyone must upload to the same DagsHub repo:

1. One person owns the repo. They create a private repo called `nlp-recommender` on DagsHub (or run their notebook first, which creates it), then add the other two as collaborators with write access in the repo's *Settings*.
2. The other two use their **own** token, and write the owner's username in the `DAGSHUB_OWNER` line at the top of the notebook.

## What's in each file

| File | What it does |
|---|---|
| `src/common.py` | Settings, `clean_text()`, `tokenize()` |
| `src/prepare_data.py` | Cleans the CSV, splits it, builds the vocabulary |
| `src/train_rnn.py` | Trains the RNN, LSTM, GRU or Transformer |
| `src/train_hmm.py` | Trains one HMM per product type |
| `src/run_sbert.py` | SBERT vectors |
| `src/train_sbertnet.py` | Trains a small layer on top of SBERT |
| `src/run_tfidf.py` | TF-IDF baseline |
| `src/build_groups.py` | Themes and clusters |
| `src/recommend.py` | `recommend("green tea")` |
| `src/shopper.py` | Remembers searches and orders, and picks the home page's products |
| `src/explain.py` | Shows what the models do with a text, and where they go wrong |
| `src/evaluate.py` | Precision@10, weight tuning, final test |
| `src/tracking.py` | DagsHub: logs the runs, uploads and downloads the weights |
| `src/plots.py` | The figures |
| `src/download_weights.py` | Gets the trained weights onto your laptop |
| `app/server.py` | The store's web server |
| `app/static/` | The store's pages |
| `app/store_data.csv.gz` | Old prices and readable descriptions, made by `tools/build_store.py` |
| `userdata/shopper.json` | Your searches, cart and orders. Only on your computer. Delete it to start over |
| `tools/build_notebooks.py` | Rebuilds the notebooks after you change something in `src/` |
| `tests/` | Quick checks: `pip install pytest`, then `python -m pytest tests -q` |
| `docs/EXPERIMENTS.md` | What we tried, what worked, and the numbers |
| `docs/NLP_Project_Split.md` | The plan |

**If you change a file in `src/`, run `python tools/build_notebooks.py`.** The notebooks carry their own copy of the code, so they need rebuilding before you upload them again.

## What to use in the report

Everything lands in `results/` after training.

| File | Shows |
|---|---|
| `results.csv` | Table 1: each model alone, on the test set |
| `system.csv` | Table 2: the full system, on the test set |
| `themes_table.csv` | Table 3: silhouette and purity |
| `final_results.png` | All versions side by side |
| `training_curves.png` | RNN, LSTM, GRU and Transformer while training |
| `hmm_states.csv` | Does the HMM learn from word order? (1 state means it ignores order) |
| `tuning.png` | How the weight `w` was chosen |
| `dendrogram.png` | How themes join into clusters |
| `theme_map.png` | A map of the products, one panel per cluster |
| `groups_explore.csv` | Other numbers of themes and clusters we tried |
| `judge_20_searches.csv` | 20 searches for you to judge by hand. Fill in the last column with 1 or 0. Once it has marks in it, the project never replaces it |

Files ending in `_validation` are for making choices. Use the ones without it in the report.

## Changing things

- **Number of themes and clusters:** in the notebook, change `n_themes=30, n_clusters=8`. Read the theme words before deciding.
- **Training settings:** `train_rnn.train("lstm", hidden_size=256, lr=0.001)`.
- **Run the final test once**, after you're done changing things.

## Training on your laptop instead

Put the Kaggle CSV in `data/raw/`, run `pip install -r requirements.txt hmmlearn`, then:

```
python src/prepare_data.py
python src/run_tfidf.py
python src/train_hmm.py --tune
python src/train_rnn.py --cell rnn
python src/train_rnn.py --cell lstm
python src/train_rnn.py --cell gru
python src/train_rnn.py --cell transformer
python src/run_sbert.py
python src/train_sbertnet.py
python src/build_groups.py
python src/evaluate.py
python src/evaluate.py --final
```
