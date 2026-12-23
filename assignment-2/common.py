"""Shared paths, seed and metrics for DLC Assignment 2 (used by the three notebooks)."""
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DLC_A2_DATA", ROOT / "data" / "raw"))   # datasets, never committed
PROC_DIR = DATA_DIR.parent / "processed"   # per-row test scores (contain dataset rows, never committed)
OUT_DIR = ROOT / "outputs"       # tables, figures, split manifests
MODEL_DIR = ROOT / "models"      # checkpoints, baselines, thresholds
for d in (PROC_DIR, OUT_DIR / "figures", MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def data_file(name):
    """Find a dataset file by name anywhere under DATA_DIR."""
    hits = sorted(DATA_DIR.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {DATA_DIR} (see README, section Data)")
    return hits[0]


def max_f1_threshold(y, score):
    """Threshold with the highest F1. Call it on VALIDATION scores only."""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])])          # the last (p, r) point has no threshold


def binary_metrics(y, score, thr):
    """PR-AUC does not use the threshold; all other metrics do."""
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"PR-AUC": average_precision_score(y, score), "F1": f1_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "FPR": fp / (fp + tn), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}
