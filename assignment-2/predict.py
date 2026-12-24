"""Score new URLs or HDFS log blocks with the saved detectors.

Usage:   python predict.py input.csv [output.csv]
Input:   a CSV with a column `url`    (e.g. https://www.example.com)          -> CNN
         or a CSV with a column `events` (e.g. E5 E22 E5 E11 E9)              -> LSTM
Output:  the same rows plus `score` (0 to 1) and `alert` (1 = phishing / anomaly).
URLs are treated as text only; nothing is opened.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODEL_DIR = Path(__file__).resolve().parent / "models"


# The two classes are the same as in part1_phishing.ipynb and part2_logs.ipynb.
class CharCNN(nn.Module):
    def __init__(self, n_vocab, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x, lengths=None):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.out(self.drop(h.max(dim=2).values)).squeeze(-1)


class LogRNN(nn.Module):
    def __init__(self, n_events, emb=16, hidden=64, cell="LSTM"):
        super().__init__()
        self.emb = nn.Embedding(n_events, emb, padding_idx=0)
        self.rnn = getattr(nn, cell)(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if isinstance(h, tuple) else h
        return self.out(h[-1]).squeeze(-1)


def load(name):
    """Load a checkpoint: weights, vocabulary, L and the validation threshold."""
    ck = torch.load(MODEL_DIR / name, weights_only=True)
    cls = CharCNN if ck["kind"] == "url" else LogRNN
    model = cls(len(ck["vocab"]) + 2, **ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()                                   # switches dropout off
    return model, ck


def tokens(text, kind):
    """URL -> list of characters; events -> list of event IDs ('E5 E22' and '[E5,E22]' both work)."""
    text = "" if pd.isna(text) else str(text).strip()
    return list(text.lower()) if kind == "url" else re.findall(r"E\d+", text.upper())


@torch.no_grad()
def score(texts, model, ck, batch=4096):
    """Return the sigmoid score of every input; an empty input gets NaN."""
    vocab, L = ck["vocab"], ck["L"]
    ids = [[vocab.get(t, 1) for t in tokens(x, ck["kind"])[:L]] for x in texts]      # 1 = unknown
    out = np.full(len(ids), np.nan)
    ok = [i for i, s in enumerate(ids) if s]
    for start in range(0, len(ok), batch):
        part = ok[start:start + batch]
        X = torch.zeros(len(part), L, dtype=torch.long)                              # 0 = padding
        for row, i in enumerate(part):
            X[row, :len(ids[i])] = torch.tensor(ids[i])
        lengths = torch.tensor([len(ids[i]) for i in part])
        out[part] = torch.sigmoid(model(X, lengths)).numpy()
    return out


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) == 3 else src.with_name(src.stem + "_scored.csv")
    df = pd.read_csv(src, encoding="utf-8-sig")
    column = next((c for c in ("url", "events") if c in df.columns), None)
    if column is None:
        sys.exit(f"{src} needs a column 'url' or 'events'; found {list(df.columns)}")
    model, ck = load("cnn_url.pt" if column == "url" else "rnn_logs.pt")
    df["score"] = score(df[column], model, ck)
    df["alert"] = (df["score"] >= ck["threshold"]).astype(int)
    df.to_csv(dst, index=False, encoding="utf-8")
    print(f"{src.name}: {len(df)} rows, model {ck['kind']}, threshold {ck['threshold']:.4f}, "
          f"alerts {df.alert.sum()}, empty inputs {df.score.isna().sum()} -> {dst}")


if __name__ == "__main__":
    main()
