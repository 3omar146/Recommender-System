"""Put a small network on top of SBERT, so SBERT also learns our product types.

SBERT itself stays frozen. We only train two small layers that read its 384 numbers
and guess the product's type, the same job the RNN, LSTM, GRU and Transformer have.

Run:   python src/train_sbertnet.py        (after run_sbert.py)
Makes: sbertnet.pt, emb_sbertnet.npz, emb_sbertnet_names.npz, metrics_sbertnet.json
"""
import time

import numpy as np
import torch
import torch.nn as nn

import tracking
from common import (ART_DIR, SEED, guesses_to_vectors, labels_of, load_products, load_vectors, need, rows_of, save_json,
                    save_vectors, set_seed)

DEFAULTS = dict(hidden_size=512, dropout=0.5, lr=2e-3, batch_size=128, max_epochs=80, patience=6, name_every=3)


def make_network(size_in, hidden_size, n_labels, dropout):
    return nn.Sequential(nn.Dropout(0.2), nn.Linear(size_in, hidden_size), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden_size, n_labels))


def train(**changes):
    cfg = {**DEFAULTS, **changes}
    set_seed(SEED)
    products = load_products()
    texts, names = torch.tensor(load_vectors("sbert")), torch.tensor(load_vectors("sbert", "name"))
    labels, y = labels_of(products)
    target, train_rows, val_rows = torch.tensor(y), rows_of(products, "train"), rows_of(products, "val")
    weight = 1 / np.sqrt(np.bincount(y[train_rows], minlength=len(labels)))
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weight / weight.mean(), dtype=torch.float32))
    shape = dict(size_in=texts.shape[1], hidden_size=cfg["hidden_size"], n_labels=len(labels), dropout=cfg["dropout"])
    model = make_network(**shape)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    shuffle, best_acc, best_state, bad_epochs, start = np.random.default_rng(SEED), -1.0, None, 0, time.time()

    with tracking.run("sbertnet", params=cfg) as log:
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            order = shuffle.permutation(train_rows)
            for step, i in enumerate(range(0, len(order), cfg["batch_size"])):
                batch = order[i:i + cfg["batch_size"]]
                source = names if step % cfg["name_every"] == 0 else texts
                optimizer.zero_grad()
                loss_function(model(source[batch]), target[batch]).backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                acc = float((model(texts[val_rows]).argmax(1) == target[val_rows]).float().mean())
            log.metrics({"val_accuracy": acc}, step=epoch)
            if acc > best_acc:
                best_acc, best_epoch, bad_epochs = acc, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs == cfg["patience"]:
                    break
        seconds = time.time() - start
        model.load_state_dict(best_state)
        model.eval()
        torch.save({"shape": shape, "labels": [str(x) for x in labels], "state": best_state}, ART_DIR / "sbertnet.pt")
        with torch.no_grad():
            save_vectors("sbertnet", guesses_to_vectors(torch.softmax(model(texts), 1).numpy()))
            save_vectors("sbertnet", guesses_to_vectors(torch.softmax(model(names), 1).numpy()), kind="name")
        metrics = dict(model="sbertnet", val_accuracy=best_acc, best_epoch=best_epoch, train_seconds=round(seconds, 1), settings=cfg)
        save_json(metrics, ART_DIR / "metrics_sbertnet.json")
        log.metrics({"best_val_accuracy": best_acc, "train_seconds": seconds})
        log.files([ART_DIR / "sbertnet.pt", ART_DIR / "metrics_sbertnet.json"])
    print(f"SBERT + our layer: val accuracy {best_acc:.3f} at epoch {best_epoch}, {seconds:.0f} seconds\n")
    return metrics


class Encoder:
    def __init__(self):
        import run_sbert
        saved = torch.load(need(ART_DIR / "sbertnet.pt", "src/train_sbertnet.py"), map_location="cpu", weights_only=True)
        self.sbert, self.model = run_sbert.Encoder(), make_network(**saved["shape"])
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    def encode(self, texts):
        with torch.no_grad():
            return guesses_to_vectors(torch.softmax(self.model(torch.tensor(self.sbert.encode(texts))), 1).numpy())


if __name__ == "__main__":
    train()
