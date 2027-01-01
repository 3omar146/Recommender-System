"""Rebuild the Kaggle notebooks from the files in src/.

The notebooks carry a copy of the code, so they run on Kaggle with nothing else to upload.
If you change a file in src/, run this again:   python tools/build_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["common.py", "tracking.py", "plots.py", "prepare_data.py", "run_tfidf.py", "train_rnn.py", "train_hmm.py",
         "run_sbert.py", "train_sbertnet.py", "build_groups.py", "recommend.py", "evaluate.py"]

SETUP_STEPS = """**Before you press Run All** (only the first time):

1. **Data:** right panel > *Add Input* > search `BigBasket Entire Product List` > add the one by *surajjha101*.
2. **Settings:** right panel > *Session options* > Accelerator: **GPU T4 x2** (or P100), Internet: **On**.
3. **DagsHub:** *Add-ons > Secrets* > add a secret named `DAGSHUB_TOKEN`, paste your token from
   [dagshub.com/user/settings/tokens](https://dagshub.com/user/settings/tokens), and tick the box to attach it.

Never paste the token in a cell. Anyone who sees the notebook would see it."""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip()}


def code(text, hide=False):
    meta = {"_kg_hide-input": True, "_kg_hide-output": True, "jupyter": {"source_hidden": True}} if hide else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def setup():
    cells = [
        md("## Setup"),
        code('''import os
# Leave the owner empty if the DagsHub repo is yours.
# If it's a teammate's repo, put their DagsHub username here (they must add you as a collaborator first).
os.environ["DAGSHUB_OWNER"] = ""
os.environ["DAGSHUB_REPO"] = "nlp-recommender"'''),
        code("!pip install -q hmmlearn dagshub mlflow sentence-transformers"),
        md("The next cells write the project's code into `src/`. They're the same files as in the project folder."),
        code("import os\nos.makedirs('src', exist_ok=True)", hide=True)]
    for name in FILES:
        cells.append(code(f"%%writefile src/{name}\n" + (ROOT / "src" / name).read_text(encoding="utf-8").rstrip(), hide=True))
    cells.append(code('''import sys
sys.path.insert(0, "src")
%matplotlib inline
import pandas as pd
import common, tracking, plots
tracking.connect();'''))
    return cells


DATA = [
    md("""## Clean and split the data
Drops empty rows, repeated advert sentences and copied descriptions. Then splits 80/10/10.
Everyone's notebook makes exactly the same `products.csv`, so our vectors line up."""),
    code("import prepare_data\nproducts = prepare_data.main()\nproducts.sample(5, random_state=1)"),
    code("plots.data_overview(products, show=True)")]

TFIDF = [md("## TF-IDF baseline\nCompares products by the words they share."), code("import run_tfidf\nrun_tfidf.main()")]

HMM = [
    md("""## HMM
One Hidden Markov Model per product type. With 1 state, word order means nothing.
If more states score higher, the HMM is learning something from the order."""),
    code("import train_hmm\nhmm = train_hmm.train(tune=True)"),
    code('pd.read_csv("results/hmm_states.csv").round(3)')]


def neural(cell, text, name=None):
    return [md(f"## {name or cell.upper()}\n{text}"), code(f'import train_rnn\n{cell} = train_rnn.train("{cell}")')]


RNN = neural("rnn", "The simplest one. It reads the words and learns to guess the product's type.\n"
             "It forgets the start of long texts, so expect it to be the weakest.")
LSTM = neural("lstm", "Adds gates and a memory cell, so it can remember words from much earlier.")
GRU = neural("gru", "Like the LSTM with fewer gates. Usually about as good, and faster.")
TRANSFORMER = neural("transformer", "No hidden state passed from word to word. Every word looks at all the others at once (attention).\n"
                     "Two layers and four attention heads, trained from scratch like the others.", "Transformer")
CURVES = [md("### Training curves"), code("plots.training_curves(show=True)")]

SBERT = [
    md("## SBERT (the pre-trained Transformer)\nAlready trained, so it only has to read our products. The themes come from these vectors."),
    code("import run_sbert\nrun_sbert.main()"),
    md("""### SBERT + our layer
SBERT stays frozen. A small network on top learns to guess the product type from SBERT's numbers."""),
    code("import train_sbertnet\ntrain_sbertnet.train()")]

GROUPS = [
    md("""## Themes and clusters
K-Means puts the products into themes. Then the most similar themes are joined into clusters.

First, compare a few numbers of themes and clusters:"""),
    code("import build_groups\nbuild_groups.explore()"),
    md("""Now build them. **Read the theme words below.** If two themes look the same, use fewer. If one theme mixes
unrelated things, use more."""),
    code("themes = build_groups.main(n_themes=30, n_clusters=8, show=True)")]

SAVE = [
    md("""## Save everything
Sends the weights to DagsHub. It also makes `nlp_artifacts.zip` in the *Output* tab, in case DagsHub isn't working."""),
    code("tracking.upload()\ntracking.make_zip();")]

VALIDATE = [
    md("## Compare on the validation set\nThis also chooses `w`, how much weight the trained models get."),
    code("import evaluate\nmodels, system = evaluate.main(show=True)"),
    code('plots.compare_models(models, "Precision@10 on validation, each model alone", "models_validation.png", show=True)')]

TRY = [
    md("## Try some searches"),
    code('''from recommend import Recommender
engine = Recommender()
for query in ["organic green tea", "shampoo for dry hair", "steel water bottle"]:
    print(query.upper())
    display(engine.recommend(query, 5)[["name", "score", "theme", "cluster"]].round(2))''')]

FINAL = [
    md("""## Final test
Run this **once**, when you're done changing things. These are the numbers for the report."""),
    code("models, system = evaluate.main(final=True, show=True)")]


def title(name, text, first=True):
    return [md(f"# {name}\n{text}\n\n{SETUP_STEPS if first else ''}")]


NOTEBOOKS = {
    "train_all.ipynb": title("Train everything", "Runs the whole project from the raw CSV to the final results.")
    + setup() + DATA + TFIDF + HMM + RNN + LSTM + GRU + TRANSFORMER + CURVES + SBERT + GROUPS + SAVE + VALIDATE + TRY + FINAL
    + [md("## Save the final results"), code("tracking.upload()\ntracking.make_zip();")],
    "person1_data_rnn_hmm.ipynb": title("Person 1: data, RNN, HMM", "Cleans the data and trains the RNN and the HMMs.")
    + setup() + DATA + HMM + RNN + CURVES + SAVE,
    "person2_tfidf_lstm_gru.ipynb": title("Person 2: TF-IDF, LSTM, GRU, Transformer", "Trains the baseline, the LSTM, the GRU and the Transformer.")
    + setup() + DATA + TFIDF + LSTM + GRU + TRANSFORMER + CURVES + SAVE,
    "person3_sbert_themes.ipynb": title("Person 3: SBERT, themes, clusters", "Makes the SBERT vectors and groups the products.")
    + setup() + DATA + TFIDF + SBERT + GROUPS + SAVE,
    "final_evaluation.ipynb": title("Final evaluation", "Run this after the three person notebooks. It gets everyone's "
                                    "weights from DagsHub, so all three must have uploaded to the **same** repo.")
    + setup() + [md("## Get everyone's weights"),
                 code('assert tracking.download(), "Could not get the weights from DagsHub"\nprint(common.available_models())')]
    + VALIDATE + TRY + FINAL + [md("## Save the results"), code("tracking.upload()\ntracking.make_zip();")]}


def main():
    folder = ROOT / "notebooks"
    folder.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        cells = [dict(c, id=f"cell-{i:02d}") for i, c in enumerate(cells)]
        book = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": True, "dataSources": []}}}
        (folder / name).write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print("built", name, len(cells), "cells")


if __name__ == "__main__":
    main()
