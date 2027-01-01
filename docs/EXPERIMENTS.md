# What we tried and what we found

Every number is Precision@10 on the **validation** set, unless it says otherwise: out of 10 recommended products, how many have the same type as the product we searched with. Random picks would score 0.01.

The test set was only used for the tables that say "test set". We looked at it for both versions, but we made every choice on the validation set.

Sections 1 to 6 come from separate, smaller runs. Train the same model twice and the score moves a little (up to about 0.02), so they don't match the final table exactly.

## Summary

| Idea | Result | Decision |
|---|---|---|
| Teach the models product types, not sub-categories | 0.66 to 0.80 | **Used. The biggest gain by far** |
| Add a small trained layer on top of SBERT | SBERT alone: 0.56 to 0.75 | **Used** |
| Train our own Transformer, next to SBERT | 0.73 alone, tiny gain combined | **Used**, so both kinds of Transformer are covered |
| A neural network that combines the scores | Tied with the weighted average | Not used |
| A plain average of all models | Slightly worse | Not used |
| As many themes as the dataset has categories (11) or sub-categories (81) | No real gain | Not used, we kept 30 |
| Clusters as a filter before ranking | Checks 22% of the products, loses about 0.01 | **Used** |

## Before and after

**Test set.** These are the final numbers for the report. Both columns are full Kaggle runs: "Version 1" is the first one, "Version 2" is the one the demo uses.

| | Version 1 | Version 2 |
|---|---|---|
| RNN | 0.396 | 0.631 |
| LSTM | 0.525 | 0.760 |
| GRU | 0.571 | 0.744 |
| Our Transformer | not in it | 0.726 |
| HMM | 0.511 | 0.725 |
| SBERT + our layer | not in it | 0.738 |
| SBERT as it comes | 0.553 | 0.553 |
| TF-IDF | 0.555 | 0.555 |
| **All combined, search everything** | **0.673** | **0.798** |
| **All combined, closest clusters only** | **0.665** | **0.790** |

- The closest clusters hold 22.5% of the products, so we skip more than three quarters of the search and lose 0.008.
- With only the product name as the search, the combined system went from 0.585 to 0.714.
- On the validation set, version 2 scored 0.803 (everything) and 0.794 (clusters). That's close to the test set, so we didn't just tune our way to a good number.

## 1. What should the models learn?

In version 1, the models learned to guess the `sub_category` (81 of them). But we grade on `type` (about 400). So a model could learn "this is Hair Care" and never need to tell shampoo from hair oil.

We tested the same GRU with different targets:

| The GRU learns | Full text | Name only |
|---|---|---|
| Sub-category (version 1) | 0.555 | 0.464 |
| Both | 0.731 | 0.619 |
| **Type** | **0.752** | **0.648** |

We also changed what we use as the vector. Version 1 used the hidden state. Version 2 uses the model's guesses, like "90% shampoo, 8% hair oil". With the type target, that took the GRU from 0.708 to 0.752.

**Is this fair?** Yes. The models only learn from the types of the *train* products. The types of the validation and test products are never shown to them. But SBERT as it comes and TF-IDF don't learn from any labels, so say that when you compare them.

## 2. What if new types are added?

The trained models can only guess types they've seen. We tested how bad that is. We hid 60 types from the models completely (3,269 train products), then searched for products of exactly those types. This used the GRU, the HMM and the SBERT layer.

| | New types | Known types |
|---|---|---|
| Trained models alone | 0.27 to 0.38 | 0.70 to 0.73 |
| SBERT and TF-IDF only | 0.559 | 0.585 |
| Version 1 combined (w = 0.8) | 0.543 | 0.658 |
| Version 2 combined (w = 0.8) | 0.520 | 0.785 |
| Version 2 combined (w = 0.7) | 0.536 | 0.785 |
| Version 2 combined (w = 0.5) | 0.562 | 0.776 |

- The system doesn't fail on new types. It drops to roughly what SBERT and TF-IDF can do alone.
- They carry it, because they compare text and don't need labels.
- Version 1 had the same weakness.
- The fix for a new type is to add its products and train again.

**This changed how we pick the weight.** The best `w` on validation was 1.0, which ignores SBERT and TF-IDF. But everything from 0.6 to 1.0 was within 0.006. So we take the smallest `w` that's at most 0.01 below the best. It costs almost nothing on known types and keeps new types working. The final Kaggle run picked `w` = 0.6.

## 3. How should we combine the scores?

Final score = `w` × average of the models we trained + `(1 - w)` × average of SBERT and TF-IDF.

We compared this with other ways, using the version 1 models and 5-fold cross-validation. SBERT was a stand-in in this test.

| Method | Score |
|---|---|
| Plain average of all models | 0.639 |
| **Two groups with a tuned weight** | **0.644** |
| A learned weight for each model | 0.642 |
| A small neural network | 0.640 |

The neural network tied with the simple method. It only sees a handful of scores per product, so there's little left to learn. It also can't train on the train products, because our models have already seen them and look too confident there. When a simple method ties with a complex one, the simple one is easier to explain.

## 4. SBERT or our own Transformer?

The required list says "Transformer". The description says "pre-trained". We use both.

This is version 2 with one model removed at a time. Each row uses its own best weight.

| Removed | Score |
|---|---|
| Nothing | 0.796 |
| RNN | 0.797 |
| LSTM | 0.794 |
| GRU | 0.792 |
| Our Transformer | 0.795 |
| HMM | 0.779 |
| SBERT + our layer | 0.791 |
| Both SBERT versions | 0.790 |
| SBERT and TF-IDF, everything not trained by us | 0.789 |

No single model carries the system. The HMM matters most, probably because it works so differently from the others. Differences under about 0.01 can be luck.

## 5. How many themes?

The dataset has 11 categories and 81 sub-categories (after cleaning). Should we use those numbers?

| Themes | Silhouette | Purity | Score when searching the nearest theme only | Share searched |
|---|---|---|---|---|
| 11 | 0.077 | 0.565 | 0.519 | 9.8% |
| **30** | 0.071 | 0.635 | 0.518 | 3.7% |
| 81 | 0.081 | 0.724 | 0.529 | 1.5% |

(SBERT alone, no clusters.)

- Asking for 11 themes doesn't give the 11 categories back. K-Means groups by wording, and only 57% of the products belong to their theme's main category.
- Purity always rises with more themes, because smaller groups are naturally purer.
- 81 small groups aren't "broad themes", which is what the description asks for.

## 6. Do the clusters help?

They make the search smaller, not more accurate.

| Search area | Score | Products checked |
|---|---|---|
| Everything | 0.805 | 100% |
| Clusters of the 2 nearest themes | 0.796 | 22% |
| Nearest theme only | 0.743 | 4% |

(Version 2, `w` = 1.0.) We also tried giving products a bonus for being in the same theme. It made the score slightly worse, so clusters only decide where to look.

## 7. Smaller things we tested

- **Average of the hidden states or the last one?** In an early trial, the average won clearly: LSTM 0.52 against 0.40, GRU 0.54 against 0.39.
- **Training on names too.** One in three batches shows only the product name. In an early trial, that took the GRU from 0.39 to 0.44 on short searches.
- **Does word order help the HMM?** A little. With 1 hidden state, order means nothing. It guessed 71.2% of the types right with 1 state, 71.8% with 2, 73.6% with 4 and 73.9% with 6.

## 8. The cart

The cart suggests similar products for what's already in it. It uses the same models and the same scores as the search, but the "search" is a product we already have, not typed text. That's exactly what Precision@10 measures.

With several products in the cart, we don't average them into one search. Tea and shampoo averaged together mean nothing. We find similar products for each item and take turns: the best match for item 1, then for item 2, and so on.

It suggests **similar** products, like another green tea. It can't suggest things people buy **together**, like tea and biscuits. That needs shopping histories, and this dataset doesn't have any.

## 9. The home page

The store saves every search and order in one file on this computer. The home page is built from it.

**From searches:**

1. **Weigh them.** The newest search counts 1, the one before it 0.9, then 0.81, and so on. A search also loses half its weight every week. Searching for something again adds to its weight.
2. **Group them.** Two searches belong together when they rank the whole store in a similar way (the correlation of their scores is at least 0.25).
3. **Give the top 3 groups a shelf.** The newest search always gets one. Inside a shelf, a search with twice the weight gets about twice the places.

**Why correlation?** We compared four ways to tell if two searches mean the same thing, on 34 searches from 11 topics. We scored how well the groups match the topics, where 1 is perfect.

| Two searches are alike when | Best score |
|---|---|
| Their SBERT vectors are close | 0.86 |
| They share the same top 200 products | 0.85 |
| SBERT and the trained models' guesses agree, averaged | 0.92 |
| **They rank the whole store in a similar way** | **1.00** |

That's the best cut-off for each one on the same searches, so it's a bit optimistic. On 39 new searches from 15 topics, the last one scored 0.92 with the cut-off at 0.25. For these tests we typed the searches through a stand-in for SBERT (cosine 0.89 with the real one).

**From orders:** every bought product suggests similar ones, with the same scores as the cart. A product's weight is the square root of how many were bought. Each newer order makes the older ones count 20% less, and the weight halves every 30 days. Nothing that's already bought or in the cart is suggested.

**From clusters:** the shelf "Something a little different". Every search and every bought product belongs to a theme. We take the other themes in the same cluster and show their most typical products, one of each type and up to 4 per theme. Closer themes get more places. So green tea leads to honey and juice, and coffee leads to cookies. It's only as good as the cluster: toothpaste leads to shaving brushes and mops, because "brush" put them together.

**How many models agree:** every recommended product has 8 small bars, one per model. A bar is filled when the product is in that model's own top 100 out of all 21,392. It doesn't change the order. It only shows whether the models see it the same way.

**When there's no history yet:** the page shows the most typical product of every theme and a few searches to start with.

We didn't measure whether shoppers like these choices. That needs real people, and this dataset has no shopping histories.

## 10. What do the models get wrong?

Precision@10 grades the recommendations. This grades the guesses: is the model's first guess the product's real type? We checked 2,138 test products, with 409 types to choose from. Two more test products have types the models never saw, so we left them out.

| Model | First guess right | Right type in the first 5 |
|---|---|---|
| RNN | 64.6% | 87.7% |
| LSTM | 75.4% | 91.4% |
| GRU | 74.6% | 91.5% |
| Our Transformer | 72.5% | 91.7% |
| HMM | 72.8% | 86.7% |
| SBERT + our layer | 73.9% | 93.8% |
| **All six, averaged** | **79.7%** | **94.9%** |

- **Most mistakes are between types that overlap.** The most common ones for all six together: Supplements & Proteins guessed as Ayurveda (7 times), Healthy, Baked Snacks as Roasted Seeds & Nuts (6), Tea Bags as Gourmet Tea & Tea Bags (5).
- **Beauty & Hygiene is easy (89%), Fruits & Vegetables is hard (56%).** But only 27 test products are fruits and vegetables, so that second number is rough.
- **The models read differently.** For "Crunchy chicken snack for dogs", the RNN, LSTM and GRU say frozen chicken snacks. The Transformer, the HMM and the SBERT layer notice "dogs" and say pet treats. Together they get it right. It's one example, not proof, but it shows why combining them helps.

All of this is in the store under Analytics.

## Limitations

- **New types** need the models to be trained again.
- **Precision@10 is strict.** Eau De Toilette matched with Eau De Parfum counts as wrong. In our trial of version 1, half of the "wrong" picks were still in the right sub-category.
- **Some themes are mixed.** One theme holds both protein supplements and pet food, because both descriptions talk about nutrition.
- **Similar isn't always useful.** After you buy a water bottle, the store suggests more water bottles. The shelf with neighbour themes helps, but it still only knows descriptions, not what people buy together.
- **One shopper.** The store doesn't have accounts. Everyone on the same computer shares one history.
- **English only.**
