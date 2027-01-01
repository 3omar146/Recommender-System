# NLP Recommender System: Work Split

**Dataset:** BigBasket products (Kaggle)
**Required models:** RNN, LSTM, GRU, HMM, Transformer (one we train, plus SBERT, which comes pre-trained)
**Baseline:** TF-IDF

Omar is doing all three parts himself, so read "Person 1, 2 and 3" below as three parts of the work.

## How we read the topic

| What the description says | What we build |
|---|---|
| "pre-trained Natural Language Processing model" | SBERT comes pre-trained. We train the RNN, LSTM, GRU, Transformer and HMM first, then freeze them. The recommender only uses finished models. |
| "items are segregated into broad themes based on the product description" | K-Means on the SBERT vectors. Every product gets one theme. |
| "themes are then put into clusters based on their similarity" | Similar themes are grouped together. A cluster is a group of themes. |
| "recommendation engine is based on the input given by the model" | The query's themes and clusters decide where to search. All the models rank what's there. |

Example: "face wash", "face cream" and "shaving" are three themes. They end up in one personal care cluster.

## Who does what

| | Person 1 (Omar) | Person 2 | Person 3 |
|---|---|---|---|
| **Models** | RNN, HMM | LSTM, GRU, TF-IDF | SBERT |
| **System work** | Cleaning, data split, demo | Training script, evaluation, tuning | Themes, clusters, recommender |
| **Must share first** | `products.csv`, `common.py` | `train_rnn.py`, `evaluate.py` | `emb_sbert.npy` |

## How the system works

1. Clean the data and split it into train, validation and test.
2. Each model turns every product description into a vector.
3. SBERT vectors are grouped into about 30 themes.
4. Similar themes are grouped into about 8 clusters.
5. A query comes in. We find its 2 nearest themes and take the clusters they belong to.
6. We search only the products in those clusters. All the models score them and the scores are combined.
7. The top 10 products are returned.

## Rules we all follow

- `products.csv` has these columns: `id, name, text, category, sub_category, type, split`
- `text` = name + description. **Never put category, sub_category or type in the text.** That leaks the answer.
- Everyone uses the same `clean_text()` and `tokenize()` from `common.py`. Typed queries go through them too.
- Every model saves `emb_<model>.npy`. Row 1 is the first product in `products.csv`, and so on. TF-IDF is saved as `tfidf.npz`.
- Every model has an `encode(text)` function that turns any typed text into a vector.
- Train on the train set only. Tune on validation. Touch the test set once, at the end.
- Use random seed 42 everywhere.

| Label | Used for |
|---|---|
| `type` of the train products | Training the RNN, LSTM, GRU, Transformer, HMM and the layer on SBERT |
| `type` of the validation and test products | Checking the recommendations. The models never see these |
| `category` | Checking the themes and clusters |

The recommender never looks up a product's labels.

## Person 1 (Omar): data, RNN, HMM, demo

**1. Clean the data**
- Drop rows with no name or description.
- Fix broken characters (like `â` and `Â`).
- Remove any sentence that appears in 20 or more products. These are things like the customer care address and "For beauty tips, tricks & more visit...". If they stay, they turn into fake themes.
- Keep one product per description. About 5,700 rows reuse another product's description. Do this **before** splitting.
- Drop sub-categories with fewer than 20 products. That's 9 of the 90, and only about 120 products.
- You should end up with around 21,400 products.

**2. Split it**
- 80% train, 10% validation, 10% test, keeping the same mix of sub-categories in each.
- Share `products.csv` and `common.py` right away. Everyone is waiting for them.

**3. Tokenize**
- Build the vocabulary from the train set only.
- Share `vocab.json` and `sequences.npy` with Person 2.

**4. RNN**
- Use Person 2's script with `--cell rnn`.
- It will be the weakest model. A plain RNN forgets the start of long texts. That's worth explaining in the report, since it's the reason LSTM and GRU exist.

**5. HMM**
- Train one HMM per product type on the train set (`CategoricalHMM` in `hmmlearn`).
- Use the 3,000 most common words. All other words become `<unk>`.
- Try 1, 2, 4 and 6 hidden states on validation (`train_hmm.py --tune`). With 1 state the HMM ignores word order, so the difference shows what order adds.
- Use smoothing. Otherwise one unseen word breaks the score.
- A product's vector is its score under each HMM, divided by the text length and turned into guesses that add up to 1.

**6. Demo**
- A small online store (`app/server.py`) that calls `recommend()` for every search.
- Show the nearest themes and how many products were checked on every search, so the grouping is visible.
- A cart with similar products for what's in it (`for_cart()`).
- The home page only shows recommendations (`src/shopper.py`): from past searches, from past orders, and from other themes in the same clusters. Every shelf says why it's there, and every product shows how many models agree.
- Analytics pages that show the NLP: the pipeline, what each model reads in a text, how the models trained, the results and the mistakes (`src/explain.py`).
- More analytics pages for one search step by step, the themes, the shopper's interests and the catalogue.

**Delivers:** `products.csv`, `common.py`, `vocab.json`, `sequences.npy`, `emb_rnn.npy`, `emb_hmm.npy`, demo app

## Person 2: LSTM, GRU, TF-IDF, evaluation

**1. One training script for RNN, LSTM and GRU**
- Embedding layer, then the RNN, LSTM, GRU or Transformer layer, then a layer that guesses the product `type`.
- Only the middle layer changes: `train_rnn.py --cell rnn|lstm|gru|transformer`.
- Start with embedding size 100, hidden size 128 and the first 80 words of each text.

**2. Train**
- Use class weights, because some types are much bigger than others.
- Stop early when the validation score stops improving.
- In one of every three batches, use the product name only. Typed searches are short, so the models need to see short text.

**3. Save the vectors**
- The model guesses from the **average of all hidden states**, not the last one. Ignore the padding.
- The last state forgets most of a long description. If you read it after the padding, it's useless.
- A product's vector is the model's guesses, like "90% shampoo, 8% hair oil".

**4. TF-IDF baseline**
- Fit it on the train set, then transform every product.
- Do this first. It takes minutes and gives you something to test the evaluation script with.

**5. Evaluation script**
- `evaluate(scores, split)` takes a score table: one row per test product, one column per train product. This way it works for single models and for the combined version.
- For each test product, take the 10 train products with the highest scores.
- Precision@10 = how many of the 10 have the same `type`, divided by 10.
- Skip types with fewer than 10 train products.
- Run it twice: once with the full text as the query, once with only the product name.

**6. Tune the weights on validation**
- Final score = `w` × average(the models we trained) + `(1 - w)` × average(SBERT, TF-IDF).
- Only `w` needs tuning. Try 0 to 1 in steps of 0.1. Take the smallest one that is at most 0.01 below the best, so new types still work.

**Delivers:** `train_rnn.py`, `emb_lstm.npy`, `emb_gru.npy`, `tfidf.npz`, `evaluate.py`, `results.csv`

## Person 3: SBERT, themes, clusters, recommender

**1. SBERT**
- Run `all-MiniLM-L6-v2` on every product. No training needed.
- Share `emb_sbert.npy` right away.
- For ranking, train a small layer on top that guesses the product type (`train_sbertnet.py`). SBERT itself stays frozen. The themes use SBERT without this layer.

**2. Themes (products into groups)**
- K-Means on the SBERT train vectors. Try 20, 30, 40 and 60 themes.
- Don't choose by silhouette score alone. It tends to keep rising as you add themes. Also check that the themes make sense when you read them.
- Name each theme from its top TF-IDF words.

**3. Clusters (themes into groups)**
- Take the centre of each theme and group the centres with `AgglomerativeClustering`. Try 6, 8 and 10 clusters.
- Draw the dendrogram. It shows exactly how themes join into clusters, so it's a great figure for the report.
- Validation products, test products and typed queries go to the nearest theme. The theme already tells you the cluster.

**4. Check the themes and clusters**
- Purity: for each group, what share of its products come from its biggest `category`? Average that over all products.

**5. Recommender**
- `recommend(query, n=10)` finds the query's 2 nearest themes, takes their clusters, and scores only the products inside them. It returns each product's name, score, theme and cluster.
- Scale each model's scores to 0-1 before combining them.
- `score_table(split, search)` returns the same scores as a table for `evaluate.py`, using train products only. `search` is `all`, `cluster` or `theme`.
- In the demo only, remove near-copies from the list.

**Delivers:** `emb_sbert.npy`, `groups.csv`, `themes.csv`, `recommend.py`

## Order of work

| Stage | Person 1 (Omar) | Person 2 | Person 3 |
|---|---|---|---|
| **1** | Clean, split, share data | Write the training script and `evaluate.py` | Write the SBERT, theme and cluster scripts |
| **2** | HMM, then RNN | TF-IDF, then LSTM and GRU | Share SBERT vectors, build themes and clusters |
| **3** | Demo page | Score every model on validation | `recommend()` |
| **4** | Connect the demo | Tune `w`, run the final test | Fill in the themes table, dendrogram |

In stage 1, Persons 2 and 3 can write their code on a few hundred rows of the raw CSV while they wait.

## Results

Test set, from the full Kaggle run. These go in the report. The demo's results tab and the `results/` folder have the same tables.

**1. Each model alone**

| Model | Precision@10, full text | Precision@10, name only | Training time |
|---|---|---|---|
| TF-IDF (baseline) | 0.555 | 0.464 | 1 s |
| RNN | 0.631 | 0.623 | 82 s |
| LSTM | 0.760 | 0.661 | 114 s |
| GRU | 0.744 | 0.627 | 80 s |
| Transformer | 0.726 | 0.642 | 96 s |
| HMM | 0.725 | 0.619 | 6 s |
| SBERT + our layer | 0.738 | 0.675 | 88 s |
| SBERT as it comes | 0.553 | 0.497 | none |

**2. The full system** (`w` = 0.6)

| Version | Precision@10, full text | Precision@10, name only | Share of products searched |
|---|---|---|---|
| All models, search everything | 0.798 | 0.714 | 100% |
| All models, search the clusters of the 2 nearest themes | 0.790 | 0.694 | 22.5% |
| All models, search the nearest theme only | 0.739 | 0.619 | 3.7% |

**3. Themes and clusters**

| Level | How many | Silhouette | Purity against `category` |
|---|---|---|---|
| Themes | 30 | 0.073 | 0.635 |
| Clusters | 8 | 0.066 | 0.546 |

**What this shows:** clusters make the search smaller, not more accurate. We look at less than a quarter of the products and lose only 0.008. Combining the models beats the best single one (LSTM, 0.760).

**Still to do:** judge the 20 searches in `results/judge_20_searches.csv` by hand.

What we tried, and why the system looks like this, is in `EXPERIMENTS.md`.

## Why there are two Transformers

The required list says "Transformer". The description says "pre-trained". We cover both:

- **Our own Transformer** (2 layers, 4 attention heads) is trained from scratch, the same way as the RNN, LSTM and GRU: `train_rnn.py --cell transformer`. It helps rank the products.
- **SBERT** comes pre-trained. It makes the themes, and it also helps rank.

## Report

Say these two things clearly:

- **How we read the topic.** The description is short, so explain that a cluster is a group of similar themes.
- **The comparison isn't fully equal.** The RNN, LSTM, GRU, Transformer, HMM and the layer on SBERT learned from the types of the train products. SBERT as it comes and TF-IDF never saw any labels.
