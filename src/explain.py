"""Opens up the NLP for the analytics pages: what happens to a text, and what every model makes of it.

Nothing here changes the recommendations. It only asks the finished models extra questions.
"""
import functools
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from common import ART_DIR, MAX_WORDS, OUR_MODELS, RES_DIR, clean_text, labels_of, load_json, load_vocab, rows_of, tokenize

WORDS_SHOWN = 14         # we test and draw this many words of a text, more wouldn't fit on the page
NETWORKS = ["rnn", "lstm", "gru", "transformer"]


class Explainer:
    def __init__(self, engine):
        self.engine, self.products, self.vocab = engine, engine.products, load_vocab()
        self.labels, self.truth = labels_of(self.products)
        # a trained model's vector is the square root of its guesses, one number for each type
        self.guessers = [m for m in OUR_MODELS if m in engine.vectors and sp.issparse(engine.vectors[m])
                         and engine.vectors[m].shape[1] == len(self.labels)]
        self._read = {}

    # ------------------------------------------------------------ one text
    def guesses(self, model, texts):
        """How much the model believes in each type. One row per text, one column per type."""
        return np.asarray(self.engine.encoder(model).encode(texts).toarray()) ** 2

    def read_as(self, weights):
        """What the trained models take these texts for: (type, how sure). weights: {text: weight}"""
        if not self.guessers:
            return None
        for text in weights:
            if text not in self._read:
                self._read[text] = np.mean([np.asarray(self.engine.encode(m, text).toarray())[0] ** 2 for m in self.guessers], 0)
        guess = sum(w * self._read[t] for t, w in weights.items()) / sum(weights.values())
        return str(self.labels[guess.argmax()]), float(guess.max())

    def read(self, text):
        """Follow one text from the raw words to the guesses."""
        cleaned = clean_text(text)
        words = tokenize(cleaned)[:MAX_WORDS]
        if not words:
            raise ValueError("Type some words in English, like: anti dandruff shampoo with lemon")
        if not self.guessers:
            raise ValueError("This page needs the newest weights. Close the store and start run_demo.bat again.")
        shown = words[:WORDS_SHOWN]
        tests = [" ".join(words), " ".join(reversed(words))]
        if len(words) > 1:
            tests += [" ".join(words[:i] + words[i + 1:]) for i in range(len(shown))]
        tables = {m: self.guesses(m, tests) for m in self.guessers}
        together = np.mean([t[0] for t in tables.values()], 0)
        best = int(together.argmax())
        models = [{"key": m, "top": self._top(t[0]), "backwards": self._top(t[1], 1)[0],
                   "words": (t[0, best] - t[2:, best]).round(4).tolist()} for m, t in tables.items()]
        return {"cleaned": cleaned, "words": self._words(words), "pieces": self._sbert_pieces(cleaned), "shown": len(shown),
                "together": self._top(together), "models": models, "best": str(self.labels[best]), "attention": self._attention(shown)}

    def _top(self, row, n=3):
        best = np.argsort(-row, kind="stable")[:n]
        return [[str(self.labels[i]), round(float(row[i]), 4)] for i in best if i == best[0] or row[i] >= 0.005]

    def _words(self, words):
        hmm_words = self.engine.encoder("hmm").vocab_words if "hmm" in self.guessers else 0
        columns = {w: i for i, w in enumerate(load_json(ART_DIR / "tfidf_words.json")["words"])}
        weights = self.engine.encode("tfidf", " ".join(words)).toarray()[0] if "tfidf" in self.engine.models else None
        return [{"word": w, "id": self.vocab.get(w), "hmm": self.vocab.get(w, 10 ** 9) < hmm_words + 2,
                 "products": self.found_in[w],
                 "tfidf": round(float(weights[columns[w]]), 3) if weights is not None and w in columns else 0.0} for w in words]

    def _sbert_pieces(self, cleaned):
        tokenizer = self.engine.encoder("sbert").model.tokenizer
        return tokenizer.tokenize(cleaned)[:60] if hasattr(tokenizer, "tokenize") else []

    def _attention(self, words):
        """How much each word looks at every other word, in the last layer of our own Transformer."""
        if "transformer" not in self.guessers or len(words) < 2:
            return None
        import torch
        network = self.engine.encoder("transformer").model
        ids = torch.tensor([[self.vocab.get(w, 1) for w in words]])
        with torch.no_grad():
            x = network.project(network.embed(ids)) + network.position(torch.arange(len(words)))
            for layer in network.middle.layers:
                _, weights = layer.self_attn(x, x, x, need_weights=True, average_attn_weights=True)
                x = layer(x)
        return weights[0].numpy().round(3).tolist()

    # ------------------------------------------------------------ all the text
    @functools.cached_property
    def _train_words(self):
        return [tokenize(t) for t in self.products["text"].iloc[rows_of(self.products, "train")]]

    @functools.cached_property
    def found_in(self):
        """{word: how many train products use it}"""
        return Counter(w for words in self._train_words for w in set(words))

    def common_words(self, category=""):
        """The words that say the most about a department: common there, rarer in the rest of the store."""
        train = self.products["category"].iloc[rows_of(self.products, "train")].to_numpy()
        rows = [w for w, c in zip(self._train_words, train) if not category or c == category]
        here = Counter(w for words in rows for w in set(words) if w not in ENGLISH_STOP_WORDS and len(w) > 2)
        if category:
            everywhere = len(self._train_words)
            order = sorted(here, key=lambda w: -here[w] / len(rows) * np.log(here[w] / len(rows) / (self.found_in[w] / everywhere)))
        else:
            order = [w for w, _ in here.most_common(12)]
        return [{"word": w, "share": here[w] / max(len(rows), 1)} for w in order[:12]]

    @functools.cached_property
    def word_facts(self):
        counts = Counter(w for words in self._train_words for w in words)
        lengths = np.array([len(w) for w in self._train_words])
        total, common = sum(counts.values()), sorted(counts.values(), reverse=True)
        return {"words": total, "different": len(counts), "vocab": len(self.vocab), "median": int(np.median(lengths)),
                "covered": sum(common[:3000]) / total, "cut": float((lengths > MAX_WORDS).mean()), "kept": MAX_WORDS}

    # ------------------------------------------------------------ the models
    @functools.cached_property
    def model_facts(self):
        """Size, training and validation score of every model."""
        facts = {}
        for m in self.engine.models:
            path = ART_DIR / f"metrics_{m}.json"
            saved = load_json(path) if path.exists() else {}
            facts[m] = {"accuracy": saved.get("val_accuracy"), "f1": saved.get("val_macro_f1"), "epoch": saved.get("best_epoch"),
                        "seconds": saved.get("train_seconds"), "size": saved.get("parameters") or self._size(m)}
        return facts

    def _size(self, model):
        """How many numbers the model learned."""
        if model == "tfidf":
            return None
        encoder = self.engine.encoder(model)
        if model == "hmm":
            return int(sum(p.size for p in encoder.parts))
        return int(sum(p.numel() for p in encoder.model.parameters()))

    def training(self):
        """The epochs of the four networks, the HMM's hidden states and the choice of w."""
        def read(name):
            path = RES_DIR / name
            return pd.read_csv(path).round(4).to_dict("list") if path.exists() else None
        history = {m: read(f"history_{m}.csv") for m in NETWORKS}
        return {"history": {m: {k: h[k] for k in ("epoch", "train_loss", "val_accuracy")} for m, h in history.items() if h},
                "states": read("hmm_states.csv"), "tuning": read("tuning.csv"), "w": self.engine.w}

    def inside_hmm(self, kind):
        """What the hidden states of one type's HMM learned: their favourite words and where they go next."""
        encoder = self.engine.encoder("hmm")
        names = [str(x) for x in encoder.labels]
        if kind not in names:
            raise ValueError("There's no HMM for this type.")
        (start, move, emit), i = encoder.parts, names.index(kind)
        words = {number: word for word, number in self.vocab.items() if number < emit.shape[2]}
        usual = emit.mean((0, 1))
        states = []
        for s in range(emit.shape[1]):
            interest = emit[i, s] * np.log(emit[i, s] / usual)          # common here, rarer in the other HMMs
            top = [int(w) for w in np.argsort(-interest) if int(w) in words][:8]
            after = int(move[i, s].argmax())
            states.append({"start": float(start[i, s]), "words": [words[w] for w in top], "next": after + 1,
                           "chance": float(move[i, s, after])})
        return states

    # ------------------------------------------------------------ mistakes
    @functools.cached_property
    def mistakes(self):
        """Each model's first guess for every test product, against the real type."""
        rows = rows_of(self.products, "test")
        rows = rows[self.truth[rows] >= 0]
        truth, departments = self.truth[rows], self.products["category"].to_numpy()[rows]
        names = self.products["name"].to_numpy()[rows]
        tables = {m: np.asarray(self.engine.vectors[m][rows].toarray()) ** 2 for m in self.guessers}
        if not tables:
            return None
        tables["together"] = np.mean(list(tables.values()), 0)
        sizes = Counter(departments)
        order = [d for d, _ in sizes.most_common()]
        models = []
        for m, table in tables.items():
            first = table.argmax(1)
            right = first == truth
            five = (np.argpartition(-table, 5, axis=1)[:, :5] == truth[:, None]).any(1)
            pairs = Counter(zip(truth[~right], first[~right]))
            mixed = []
            for (real, guess), n in pairs.most_common(8):
                example = names[np.flatnonzero((truth == real) & (first == guess))[0]]
                mixed.append({"real": str(self.labels[real]), "guess": str(self.labels[guess]), "count": n, "example": str(example)})
            models.append({"key": m, "right": float(right.mean()), "five": float(five.mean()), "mixed": mixed,
                           "departments": [float(right[departments == d].mean()) for d in order]})
        right = tables["together"].argmax(1) == truth
        by_type = [(str(self.labels[t]), float(right[truth == t].mean()), int((truth == t).sum())) for t in np.unique(truth)]
        by_type = sorted((t for t in by_type if t[2] >= 10), key=lambda t: (-t[1], -t[2]))
        return {"products": len(rows), "departments": [{"name": d, "products": sizes[d]} for d in order], "models": models,
                "easy": by_type[:7], "hard": by_type[::-1][:7]}
