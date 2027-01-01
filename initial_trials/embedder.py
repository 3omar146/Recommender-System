"""Turns texts into vectors, with SBERT, ELMo or one of your trained models."""
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from .data import ROOT, tokenize

MODELS_DIR = ROOT / "models"
PAD_ID, UNK_ID, MAX_LEN = 0, 1, 250
RNN_TYPES = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}
SBERT_NAME = "all-MiniLM-L6-v2"


class BaseModel(nn.Module):
    """The same layers as in the training notebook, so the saved weights fit."""

    def __init__(self, rnn_class, vocab_size, embed_dim=300, hidden_dim=512,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.rnn = rnn_class(embed_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)


class SBERTEmbedder:
    """Pre-trained Transformer sentence embedder."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(SBERT_NAME)

    def embed(self, texts):
        return self.model.encode(list(texts), batch_size=64, show_progress_bar=len(texts) > 1)


class RNNEmbedder:
    """Your trained RNN, GRU or LSTM. A vector is the average of its hidden states."""

    def __init__(self, kind):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        itos = torch.load(MODELS_DIR / "itos_desc.pt", weights_only=True)
        self.stoi = {word: i for i, word in enumerate(itos)}
        self.model = BaseModel(RNN_TYPES[kind], len(itos))
        weights = torch.load(MODELS_DIR / f"{kind}_desc.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.to(self.device).eval()

    def encode_words(self, text):
        ids = [self.stoi.get(w, UNK_ID) for w in tokenize(text)[:MAX_LEN]]
        return torch.tensor(ids or [UNK_ID])

    @torch.no_grad()
    def embed(self, texts, batch_size=64):
        seqs = [self.encode_words(t) for t in texts]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        result = np.zeros((len(seqs), self.model.rnn.hidden_size), dtype="float32")
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            x = pad_sequence([seqs[i] for i in ids], batch_first=True, padding_value=PAD_ID)
            x = x.to(self.device)
            out, _ = self.model.rnn(self.model.embedding(x))
            mask = (x != PAD_ID).unsqueeze(-1)
            result[ids] = ((out * mask).sum(1) / mask.sum(1)).cpu().numpy()
        return result


class ELMoEmbedder:
    """Pre-trained LSTM (ELMo). Only needed to embed new text, e.g. a typed search."""

    def __init__(self):
        try:
            import tensorflow as tf
            import tensorflow_hub as hub
        except ImportError as error:
            raise RuntimeError("Typed search with ELMo needs: "
                               "pip install tensorflow tensorflow-hub") from error
        self.tf = tf
        self.model = hub.load("https://tfhub.dev/google/elmo/3")

    def embed(self, texts, batch_size=32):
        texts = [" ".join(tokenize(t)[:MAX_LEN]) for t in texts]
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tf.constant(texts[start:start + batch_size])
            vectors.append(self.model.signatures["default"](batch)["default"].numpy())
        return np.vstack(vectors)


MODEL_NAMES = ["SBERT", "ELMo", "LSTM", "GRU", "RNN"]


def make_embedder(name):
    if name == "SBERT":
        return SBERTEmbedder()
    if name == "ELMo":
        return ELMoEmbedder()
    return RNNEmbedder(name)
