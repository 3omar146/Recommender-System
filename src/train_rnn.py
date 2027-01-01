"""Train the RNN, LSTM, GRU or Transformer. Only the middle layer changes between them.

The network reads a product's words and learns to guess its type (shampoo, green tea, ...).
It guesses from the AVERAGE of all hidden states, because the last state forgets long texts.
A product's vector is the list of guesses: how much the model believes in each type.

Run:   python src/train_rnn.py --cell rnn      (or lstm, gru, transformer)
Makes: <cell>.pt, emb_<cell>.npz, emb_<cell>_names.npz, metrics_<cell>.json, history_<cell>.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import tracking
from common import (ART_DIR, LABEL, MAX_WORDS, MODEL_LABELS, PAD, RES_DIR, SEED, clean_text, guesses_to_vectors,
                    labels_of, load_products, load_vocab, need, normalize, rows_of, save_json, save_vectors, set_seed, to_ids)

CELLS = ["rnn", "lstm", "gru", "transformer"]
DEFAULTS = dict(embed_size=100, hidden_size=128, dropout=0.3, lr=2e-3, batch_size=128,
                max_epochs=60, patience=5, name_every=3)


class TextModel(nn.Module):
    def __init__(self, cell, vocab_size, n_labels, embed_size=100, hidden_size=128, dropout=0.3):
        super().__init__()
        self.cell = cell
        self.embed = nn.Embedding(vocab_size, embed_size, padding_idx=PAD)
        if cell == "transformer":      # 2 layers, 4 attention heads, trained from scratch
            self.position = nn.Embedding(MAX_WORDS, hidden_size)
            self.project = nn.Linear(embed_size, hidden_size)
            layer = nn.TransformerEncoderLayer(hidden_size, nhead=4, dim_feedforward=2 * hidden_size,
                                               dropout=dropout, batch_first=True)
            self.middle = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        else:
            layer = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
            self.middle = layer(embed_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, n_labels)

    def encode(self, words):
        """(batch, words) -> (batch, hidden_size)"""
        real = words != PAD                                   # True for words, False for padding
        x = self.dropout(self.embed(words))
        if self.cell == "transformer":
            x = self.project(x) + self.position(torch.arange(words.shape[1], device=words.device))
            states = self.middle(x, src_key_padding_mask=~real)
        else:
            states, _ = self.middle(x)
        mask = real.unsqueeze(-1).float()
        return (states * mask).sum(1) / mask.sum(1)           # average, ignoring the padding

    def forward(self, words):
        return self.output(self.dropout(self.encode(words)))

    def guess(self, words):
        """(batch, words) -> (batch, labels), probabilities that add up to 1"""
        return torch.softmax(self(words), dim=1)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def run_in_batches(function, words, batch_size=512):
    return torch.cat([function(words[i:i + batch_size]) for i in range(0, len(words), batch_size)])


def macro_f1(truth, guess):
    """F1 for each label, then the plain average, so small ones count too."""
    scores = []
    for label in np.unique(truth[truth >= 0]):
        hit = ((guess == label) & (truth == label)).sum()
        scores.append(2 * hit / ((guess == label).sum() + (truth == label).sum()))
    return float(np.mean(scores))


def train(cell, **changes):
    cfg = {**DEFAULTS, **changes}
    set_seed(SEED)
    device = get_device()
    products, vocab = load_products(), load_vocab()
    words = torch.tensor(np.load(need(ART_DIR / "sequences.npy", "src/prepare_data.py")), dtype=torch.long, device=device)
    names = torch.tensor(np.load(ART_DIR / "name_sequences.npy"), dtype=torch.long, device=device)
    labels, y = labels_of(products)
    target = torch.tensor(y, dtype=torch.long, device=device)
    train_rows, val_rows = rows_of(products, "train"), rows_of(products, "val")

    # Rare types count more. The square root keeps the weights from getting extreme.
    weight = 1 / np.sqrt(np.bincount(y[train_rows], minlength=len(labels)))
    weight = torch.tensor(weight / weight.mean(), dtype=torch.float32, device=device)

    shape = dict(cell=cell, vocab_size=len(vocab) + 2, n_labels=len(labels), embed_size=cfg["embed_size"],
                 hidden_size=cfg["hidden_size"], dropout=cfg["dropout"])
    model = TextModel(**shape).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_function = nn.CrossEntropyLoss(weight=weight)
    shuffle = np.random.default_rng(SEED)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_LABELS[cell]} on {device}: {n_params:,} parameters, {len(labels)} product {LABEL}s to tell apart")

    best_acc, best_state, bad_epochs, history = -1.0, None, 0, []
    start = time.time()
    with tracking.run(cell, params={**cfg, "parameters": n_params, "device": str(device)}) as log:
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            order, total = shuffle.permutation(train_rows), 0.0
            for step, i in enumerate(range(0, len(order), cfg["batch_size"])):
                batch = torch.as_tensor(order[i:i + cfg["batch_size"]], device=device)
                # Every third batch shows the name only, because typed searches are short.
                source = names if step % cfg["name_every"] == 0 else words
                optimizer.zero_grad()
                loss = loss_function(model(source[batch]), target[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(batch)

            model.eval()
            guess = run_in_batches(lambda w: model(w).argmax(1), words[val_rows]).cpu().numpy()
            acc = float((guess == y[val_rows]).mean())
            row = dict(epoch=epoch, train_loss=total / len(order), val_accuracy=acc,
                       val_macro_f1=macro_f1(y[val_rows], guess), seconds=time.time() - start)
            history.append(row)
            log.metrics({k: row[k] for k in ("train_loss", "val_accuracy", "val_macro_f1")}, step=epoch)
            print(f"epoch {epoch:2d}  loss {row['train_loss']:.3f}  val accuracy {acc:.3f}  "
                  f"macro F1 {row['val_macro_f1']:.3f}{'  *' if acc > best_acc else ''}", flush=True)

            if acc > best_acc:
                best_acc, bad_epochs = acc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs == cfg["patience"]:
                    print(f"no improvement for {bad_epochs} epochs, stopping")
                    break
        seconds = time.time() - start

        # Keep the best epoch, freeze it, and save a vector for every product.
        model.load_state_dict(best_state)
        model.eval()
        torch.save({"shape": shape, "labels": [str(x) for x in labels], "state": best_state, "vector": "guesses"},
                   ART_DIR / f"{cell}.pt")
        save_vectors(cell, guesses_to_vectors(run_in_batches(model.guess, words).cpu().numpy()))
        save_vectors(cell, guesses_to_vectors(run_in_batches(model.guess, names).cpu().numpy()), kind="name")

        best = max(history, key=lambda r: r["val_accuracy"])
        metrics = dict(model=cell, val_accuracy=best["val_accuracy"], val_macro_f1=best["val_macro_f1"],
                       best_epoch=best["epoch"], train_seconds=round(seconds, 1), parameters=n_params, settings=cfg)
        save_json(metrics, ART_DIR / f"metrics_{cell}.json")
        pd.DataFrame(history).to_csv(RES_DIR / f"history_{cell}.csv", index=False)
        log.metrics({"best_val_accuracy": best_acc, "train_seconds": seconds})
        log.files([ART_DIR / f"{cell}.pt", ART_DIR / f"metrics_{cell}.json", RES_DIR / f"history_{cell}.csv"])
    print(f"best val accuracy {best_acc:.3f} at epoch {best['epoch']}, {seconds:.0f} seconds\n")
    return metrics


class Encoder:
    """Loads a trained model and turns typed text into vectors."""

    def __init__(self, cell):
        saved = torch.load(need(ART_DIR / f"{cell}.pt", f"src/train_rnn.py --cell {cell}"),
                           map_location="cpu", weights_only=True)
        self.vocab, self.labels, self.vector = load_vocab(), saved["labels"], saved.get("vector", "hidden")
        self.model = TextModel(**saved["shape"])
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    def encode(self, texts, max_words=MAX_WORDS):
        texts = [texts] if isinstance(texts, str) else list(texts)
        words = torch.tensor(to_ids([clean_text(t) for t in texts], self.vocab, max_words), dtype=torch.long)
        if self.vector == "hidden":              # weights from our first version
            return normalize(run_in_batches(self.model.encode, words).numpy())
        return guesses_to_vectors(run_in_batches(self.model.guess, words).numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell", choices=CELLS, required=True)
    for key, value in DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    train(**vars(parser.parse_args()))
