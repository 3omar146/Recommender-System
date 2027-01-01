"""Train one Hidden Markov Model per product type.

Each HMM learns how products of one type are written. To describe a product, we ask every HMM
how well it explains the words, and turn the answers into guesses that add up to 1.

Run:   python src/train_hmm.py            (add --tune to try 1, 2, 4 and 6 states)
Makes: hmm.npz, emb_hmm.npz, emb_hmm_names.npz, metrics_hmm.json
"""
import argparse
import logging
import time
import warnings

import numpy as np

import tracking
from common import (ART_DIR, MAX_WORDS, PAD, RES_DIR, SEED, UNK, clean_text, guesses_to_vectors, labels_of,
                    load_products, load_vocab, need, normalize, rows_of, save_json, save_vectors, set_seed, to_ids)

DEFAULTS = dict(states=4, vocab_words=3000, iterations=10, smoothing=200.0)
SHARPNESS = 30.0      # how strongly a better score turns into a more confident guess


def limit_vocab(words, vocab_words):
    """Keep the most common words. Ids are sorted by frequency, so this is a simple cut."""
    return np.where(words >= vocab_words + 2, UNK, words)


def score(words, start, move, emit, batch_size=1024):
    """Forward algorithm for all the HMMs at once.

    words: (texts, max_words)  start: (hmms, states)  move: (hmms, states, states)  emit: (hmms, states, words)
    Returns the log-probability per word: one row per text, one column per HMM.
    """
    out = np.zeros((len(words), len(start)), dtype=np.float32)
    emit_by_word = np.ascontiguousarray(emit.transpose(2, 0, 1))        # (words, hmms, states)
    for i in range(0, len(words), batch_size):
        batch = words[i:i + batch_size]
        lengths = np.maximum((batch != PAD).sum(1), 1)
        total = np.zeros((len(batch), len(start)))
        alpha = start[None] * emit_by_word[batch[:, 0]]
        for t in range(batch.shape[1]):
            if t > 0:
                active = np.flatnonzero(lengths > t)
                if len(active) == 0:
                    break
                step = np.einsum("bhk,hkj->bhj", alpha[active], move) * emit_by_word[batch[active, t]]
            else:
                active, step = np.arange(len(batch)), alpha
            scale = step.sum(2)                                          # rescale so numbers don't vanish
            total[active] += np.log(scale)
            alpha[active] = step / scale[..., None]
        out[i:i + batch_size] = total / lengths[:, None]
    return out


def to_vectors(scores):
    """Scores per word -> guesses -> vectors."""
    z = SHARPNESS * scores
    z = np.exp(z - z.max(1, keepdims=True))
    return guesses_to_vectors(z / z.sum(1, keepdims=True))


def to_vectors_v1(scores):
    """For weights from our first version."""
    return normalize(scores - scores.mean(1, keepdims=True))


def fit_all(words, y, n_labels, cfg):
    """Fit one HMM for each type on its own training products."""
    from hmmlearn.hmm import CategoricalHMM
    logging.getLogger("hmmlearn").setLevel(logging.CRITICAL)
    warnings.filterwarnings("ignore", module="hmmlearn")
    n_words, k = cfg["vocab_words"] + 2, cfg["states"]
    background = np.bincount(words[words != PAD], minlength=n_words) + 1.0
    background[PAD] = 1e-6
    background /= background.sum()            # how common each word is overall
    prior = cfg["smoothing"] * background     # smoothing: every HMM starts with a bit of every word
    start, move, emit = np.zeros((n_labels, k)), np.zeros((n_labels, k, k)), np.zeros((n_labels, k, n_words))
    for label in range(n_labels):
        rows = words[y == label]
        lengths = (rows != PAD).sum(1)
        stream = rows[rows != PAD]
        model = CategoricalHMM(n_components=k, n_features=n_words, n_iter=cfg["iterations"], tol=1.0,
                               random_state=SEED, init_params="st", params="ste", emissionprob_prior=1 + prior,
                               implementation="scaling")
        noise = np.random.default_rng(SEED).uniform(0.5, 1.5, (k, n_words))   # so the states differ
        first = (np.bincount(stream, minlength=n_words) + prior) * noise
        model.emissionprob_ = first / first.sum(1, keepdims=True)
        model.fit(stream[:, None], lengths)
        start[label], move[label], emit[label] = model.startprob_, model.transmat_, model.emissionprob_
    return start.astype(np.float32), move.astype(np.float32), np.maximum(emit, 1e-12).astype(np.float32)


def train(tune=False, **changes):
    cfg = {**DEFAULTS, **changes}
    set_seed(SEED)
    products = load_products()
    words = np.load(need(ART_DIR / "sequences.npy", "src/prepare_data.py"))
    names = np.load(ART_DIR / "name_sequences.npy")
    labels, y = labels_of(products)
    train_rows, val_rows = rows_of(products, "train"), rows_of(products, "val")

    if tune:      # choose the number of hidden states on the validation set
        import pandas as pd
        table = []
        for states in (1, 2, 4, 6):
            cut = limit_vocab(words, cfg["vocab_words"])
            parts = fit_all(cut[train_rows], y[train_rows], len(labels), {**cfg, "states": states})
            acc = float((score(cut[val_rows], *parts).argmax(1) == y[val_rows]).mean())
            table.append(dict(states=states, val_accuracy=acc))
            print(f"{states} hidden states: val accuracy {acc:.3f}", flush=True)
        pd.DataFrame(table).to_csv(RES_DIR / "hmm_states.csv", index=False)
        cfg["states"] = max(table, key=lambda r: r["val_accuracy"])["states"]
        print("using", cfg["states"], "states")

    words, names = limit_vocab(words, cfg["vocab_words"]), limit_vocab(names, cfg["vocab_words"])
    with tracking.run("hmm", params=cfg) as log:
        print(f"HMM: training {len(labels)} models, {cfg['states']} hidden states each")
        begin = time.time()
        start, move, emit = fit_all(words[train_rows], y[train_rows], len(labels), cfg)
        seconds = time.time() - begin
        scores = score(words, start, move, emit)
        acc = float((scores[val_rows].argmax(1) == y[val_rows]).mean())
        np.savez_compressed(ART_DIR / "hmm.npz", start=start, move=move, emit=emit,
                            labels=np.array([str(x) for x in labels]), vocab_words=cfg["vocab_words"], vector="guesses")
        save_vectors("hmm", to_vectors(scores))
        save_vectors("hmm", to_vectors(score(names, start, move, emit)), kind="name")
        metrics = dict(model="hmm", val_accuracy=acc, train_seconds=round(seconds, 1), settings=cfg)
        save_json(metrics, ART_DIR / "metrics_hmm.json")
        log.metrics({"best_val_accuracy": acc, "train_seconds": seconds})
        log.files([ART_DIR / "hmm.npz", ART_DIR / "metrics_hmm.json"])
    print(f"val accuracy {acc:.3f}, {seconds:.0f} seconds\n")
    return metrics


class Encoder:
    """Loads the HMMs and turns typed text into vectors. Doesn't need hmmlearn."""

    def __init__(self):
        saved = np.load(need(ART_DIR / "hmm.npz", "src/train_hmm.py"))
        self.parts = saved["start"], saved["move"], saved["emit"]
        self.labels, self.vocab_words, self.vocab = saved["labels"], int(saved["vocab_words"]), load_vocab()
        self.to_vectors = to_vectors if "vector" in saved else to_vectors_v1

    def encode(self, texts, max_words=MAX_WORDS):
        texts = [texts] if isinstance(texts, str) else list(texts)
        words = limit_vocab(to_ids([clean_text(t) for t in texts], self.vocab, max_words), self.vocab_words)
        return self.to_vectors(score(words, *self.parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true")
    for key, value in DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    train(**vars(parser.parse_args()))
