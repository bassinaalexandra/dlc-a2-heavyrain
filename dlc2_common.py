"""Shared plumbing for DLC Assignment 2 (phishing URLs and HDFS logs).

Only helpers live here: paths, seeds, metrics, URL and event encoding. Models, training loops and every
modelling decision are written out in the notebooks so that they can be shown and explained.
Convention in all code: 1 = phishing / anomaly, 0 = legitimate / normal.
"""
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

SEED = 42
DATA_DIR = Path(os.environ.get("DLC_DATA_DIR", "data"))
ARTIFACTS = Path(os.environ.get("DLC_ARTIFACTS", "artifacts"))
MODELS = Path(os.environ.get("DLC_MODELS", "models"))
HANDOVER = Path(os.environ.get("DLC_HANDOVER", "handover"))
FIGURES = ARTIFACTS / "figures"
MAX_EPOCHS = int(os.environ.get("DLC_MAX_EPOCHS", "10"))          # the assignment says: at most 10
HDFS_SAMPLE = int(os.environ.get("DLC_HDFS_SAMPLE", "150000"))    # the assignment says: 150,000 blocks


def ensure_dirs():
    for d in (ARTIFACTS, FIGURES, MODELS, HANDOVER):
        d.mkdir(parents=True, exist_ok=True)


def find_file(name: str) -> Path:
    """Finds a dataset file anywhere below DATA_DIR, so the unzip location does not matter."""
    hits = sorted(DATA_DIR.rglob(name)) if DATA_DIR.exists() else []
    if not hits:
        raise FileNotFoundError(
            f"{name} not found under '{DATA_DIR}'. Put the datasets there (see README.md) "
            f"or set the environment variable DLC_DATA_DIR.")
    return hits[0]


# ------------------------------------------------------------------------------ seeds
def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------------------ json
class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(name: str, obj):
    with open(ARTIFACTS / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_Enc, ensure_ascii=False)


def load_json(name: str):
    with open(ARTIFACTS / name, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------ metrics
def binary_metrics(y, score, thr):
    """Threshold metrics. y in {0,1}; flagged if score >= thr."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(score) >= thr
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())

    def div(a, b):
        return a / b if b else 0.0

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {"precision": precision, "recall": recall,
            "f1": div(2 * precision * recall, precision + recall),
            "fpr": div(fp, fp + tn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def pr_auc(y, score):
    y = np.asarray(y)
    return float(average_precision_score(y, score)) if y.sum() > 0 else float("nan")


def metric_row(y, score, thr):
    """PR-AUC (threshold free) plus the threshold metrics at thr."""
    m = binary_metrics(y, score, thr)
    m["pr_auc"] = pr_auc(y, score)
    y = np.asarray(y)
    m["roc_auc"] = float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")
    m["n"], m["n_pos"] = int(len(y)), int(y.sum())
    return m


def threshold_max_f1(y, score):
    """Decision threshold chosen on the VALIDATION split: the score that maximises F1."""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


# ------------------------------------------------------------------------------ URLs
def normalize_url(u: str) -> str:
    """Format check: lower-case, remove http://, https://, a leading www. and a trailing /."""
    u = str(u).strip().lower()
    for prefix in ("https://", "http://"):
        if u.startswith(prefix):
            u = u[len(prefix):]
            break
    if u.startswith("www."):
        u = u[4:]
    return u.rstrip("/")


def build_char_vocab(urls):
    """Character vocabulary from the TRAINING urls only. 0 = padding, 1 = unknown."""
    counts = {}
    for u in urls:
        for ch in u:
            counts[ch] = counts.get(ch, 0) + 1
    chars = sorted(counts, key=lambda c: (-counts[c], c))
    return {ch: i + 2 for i, ch in enumerate(chars)}


def encode_urls(urls, vocab, max_len):
    """-> (int64 array [N, max_len], lengths). Long URLs keep their first max_len characters."""
    X = np.zeros((len(urls), max_len), dtype=np.int64)
    lengths = np.ones(len(urls), dtype=np.int64)
    for i, u in enumerate(urls):
        ids = [vocab.get(ch, 1) for ch in str(u)[:max_len]]
        if ids:
            X[i, :len(ids)] = ids
            lengths[i] = len(ids)
    return X, lengths


# ------------------------------------------------------------------------------ log events
_EVENT = re.compile(r"E\d+")


def parse_events(s) -> list:
    """'E5 E22 E5' or '[E5,E22,E5]' -> ['E5', 'E22', 'E5']."""
    return _EVENT.findall(str(s))


def build_event_vocab(seqs):
    """Event vocabulary from the TRAINING sequences only. 0 = padding, 1 = unknown."""
    events = sorted({e for s in seqs for e in s}, key=lambda e: int(e[1:]))
    return {e: i + 2 for i, e in enumerate(events)}


def encode_events(seqs, vocab, max_len):
    """-> (int64 array [N, max_len], lengths). Sequences longer than max_len keep their first max_len events."""
    X = np.zeros((len(seqs), max_len), dtype=np.int64)
    lengths = np.ones(len(seqs), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids = [vocab.get(e, 1) for e in s[:max_len]]
        if ids:
            X[i, :len(ids)] = ids
            lengths[i] = len(ids)
    return X, lengths


def event_counts(seqs, vocab):
    """Count vector per block: one column per known event and a last column for unknown events."""
    C = np.zeros((len(seqs), len(vocab) + 1), dtype=np.float32)
    for i, s in enumerate(seqs):
        for e in s:
            j = vocab.get(e)
            C[i, (j - 2) if j is not None else len(vocab)] += 1
    return C
