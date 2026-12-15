"""Shared config and helpers for DLC Assignment 1 (CIC-IDS2017).

Everything that more than one notebook needs lives here, so the notebooks
use the same paths, seeds, column lists and metrics.
"""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
# Folder with the 8 CSVs extracted from MachineLearningCSV.zip (folder "MachineLearningCVE").
RAW_DIR = Path(os.environ.get("CICIDS_DIR", ROOT / "data" / "raw" / "MachineLearningCVE"))
PROC_DIR = ROOT / "data" / "processed"    # generated arrays, never committed
OUT_DIR = ROOT / "outputs"                # manifest, tables, figures, results
for d in (PROC_DIR, OUT_DIR, OUT_DIR / "figures"):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- seeds
SEED = 42
MLP_SEEDS = [42, 43, 44]
# Fraction of each CSV to keep. 1.0 = full data. Lower it only if RAM < 8 GB and say so in the report.
SAMPLE_FRAC = float(os.environ.get("SAMPLE_FRAC", "1.0"))


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- files
DAY_OF_FILE = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Mon",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Tue",
    "Wednesday-workingHours.pcap_ISCX.csv": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Thu-AM",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Thu-PM",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Fri-AM",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "Fri-PM-PortScan",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "Fri-PM-DDoS",
}


def load_raw(raw_dir=RAW_DIR, sample_frac=SAMPLE_FRAC, seed=SEED):
    """Load the 8 CSVs: strip column names, numeric columns as float32, add `day`.

    `src_row` is the row number inside its file, so (day, src_row) identifies a raw row
    and the split manifest can be rebuilt from the original CSVs.
    Empty CSV lines (no label) are dropped per file to save memory; their count per day
    is kept in `df.attrs["empty_rows"]` for the audit.
    """
    parts, empty = [], {}
    for fname, day in DAY_OF_FILE.items():
        path = Path(raw_dir) / fname
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        dtypes = {c: ("object" if c.strip() == "Label" else "float32") for c in header}
        # latin-1 never fails to decode, so broken bytes in labels stay visible for the audit
        df = pd.read_csv(path, dtype=dtypes, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        df["src_row"] = np.arange(len(df), dtype=np.int64)
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=seed)
        no_label = df["Label"].isna()
        empty[day] = int(no_label.sum())
        df = df[~no_label].copy()
        df["Label"] = df["Label"].astype("category").astype(object)  # share one string object per label
        df["day"] = day
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    del parts
    df["day"] = df["day"].astype("category")
    df.attrs["empty_rows"] = empty
    return df


SENTINEL_COLS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]  # -1 = window not observed


def build_features(df, cols):
    """Stateless cleaning (learns nothing from the data), column by column to keep memory low.

    Infinity -> NaN, a 0/1 flag for the -1 sentinel in Init_Win_*, then negatives clipped at 0.
    Returns a float32 matrix (Fortran order: each column contiguous) and its column names.
    """
    flags = [c for c in SENTINEL_COLS if c in cols]
    names = list(cols) + [c + "_missing" for c in flags]
    X = np.empty((len(df), len(names)), dtype=np.float32, order="F")
    for j, c in enumerate(cols):
        col = X[:, j]
        col[:] = df[c].to_numpy()
        col[np.isinf(col)] = np.nan
    for c in flags:
        X[:, names.index(c + "_missing")] = X[:, names.index(c)] < 0
    for j in range(len(cols)):
        np.clip(X[:, j], 0, None, out=X[:, j])   # NaN stays NaN
    return X, names


def fix_label(s: pd.Series) -> pd.Series:
    """'Web Attack \x96 Brute Force' / 'Web Attack � XSS' / mojibake -> 'Web Attack - Brute Force'."""
    return s.str.replace(r"Web Attack[^A-Za-z]*", "Web Attack - ", regex=True).str.strip()


def row_hash(columns) -> np.ndarray:
    """64-bit hash per row from an iterable of 1-D columns (order matters).

    Same idea as pd.util.hash_pandas_object(df, index=False): hash each column with
    pd.util.hash_array and combine; done column by column so no copy of the table is made.
    """
    h = None
    for a in columns:
        ha = pd.util.hash_array(np.ascontiguousarray(a))
        h = ha if h is None else (h * np.uint64(1_000_003)) ^ ha   # uint64 overflow wraps on purpose
    return h


def cols_of(X):
    """Columns of a 2-D array, for row_hash."""
    return (X[:, j] for j in range(X.shape[1]))


# ---------------------------------------------------------------- metrics
def binary_metrics(y_true, score, thr):
    """All metrics required in Task 5 for one model and one threshold."""
    from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                                 precision_score, recall_score, confusion_matrix)
    y_pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": average_precision_score(y_true, score),
        "ROC-AUC": roc_auc_score(y_true, score),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def max_f1_threshold(y_true, score):
    """Threshold rule used for every model: maximise F1 on the validation set."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y_true, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.argmax(f1[:-1]))  # last (p, r) point has no threshold
    return float(t[i]), float(f1[i])


def log1p_inplace(X):
    """log1p that overwrites its input (saves one copy of a large matrix)."""
    return np.log1p(X, out=X)


# ---------------------------------------------------------------- low-memory preprocessing steps
# sklearn's SimpleImputer(strategy="median") and VarianceThreshold need ~3-4 extra copies of the
# training matrix (masked arrays / float64 variance). These two do the same job column by column.
from sklearn.base import BaseEstimator, TransformerMixin


class MedianImputer(TransformerMixin, BaseEstimator):
    """Same result as SimpleImputer(strategy="median"): learns one median per column on fit."""

    def __init__(self, copy=True):
        self.copy = copy

    def fit(self, X, y=None):
        self.statistics_ = np.array([np.nanmedian(X[:, j]) for j in range(X.shape[1])], dtype=np.float32)
        return self

    def transform(self, X):
        X = np.array(X, dtype=np.float32, copy=True) if self.copy else X
        for j, m in enumerate(self.statistics_):
            col = X[:, j]
            col[np.isnan(col)] = m
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class DropConstant(TransformerMixin, BaseEstimator):
    """Same result as VarianceThreshold(0.0) on data without NaN: drops columns constant on fit."""

    def fit(self, X, y=None):
        self.keep_ = np.array([X[:, j].min() != X[:, j].max() for j in range(X.shape[1])])
        return self

    def transform(self, X):
        return X[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)[self.keep_]
