"""Scores a CSV with a column `url` (phishing CNN) or a column `events` (log RNN).

Usage:  python predict.py --input new.csv --output new_scored.csv [--model deep|baseline] [--models-dir models]

The output has all input columns plus  score (0 to 1)  and  alert (0 or 1), where alert = score >= the threshold
that was chosen on the validation split and saved with the model.
URLs are only treated as strings: nothing is ever opened or resolved.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from dlc2_common import encode_events, encode_urls, event_counts, parse_events
from models import CharCNN, LogRNN


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def squash(scores, threshold):
    """Maps a decision-function value to (0, 1) so that the saved threshold maps to 0.5 (only used for the baselines)."""
    return sigmoid(np.asarray(scores) - threshold)


def score_urls_cnn(urls, models_dir):
    ck = torch.load(Path(models_dir) / "cnn.pt", map_location="cpu", weights_only=True)
    model = CharCNN(len(ck["vocab"]) + 2, ck["emb_dim"], ck["n_filters"], ck["kernel"], ck["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, L = (torch.tensor(a) for a in encode_urls(urls, ck["vocab"], ck["L"]))
    with torch.no_grad():
        score = torch.cat([torch.sigmoid(model(X[i:i + 2048], L[i:i + 2048])) for i in range(0, len(X), 2048)]).numpy()
    return score, ck["threshold"]


def score_urls_baseline(urls, models_dir):
    b = joblib.load(Path(models_dir) / "baseline_tfidf.joblib")
    raw = b["clf"].decision_function(b["vectorizer"].transform(urls))
    return squash(raw, b["threshold"]), 0.5


def score_events_rnn(seqs, models_dir):
    ck = torch.load(Path(models_dir) / "rnn.pt", map_location="cpu", weights_only=True)
    model = LogRNN(len(ck["vocab"]) + 2, ck["emb_dim"], ck["hidden"], ck["cell"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, L = (torch.tensor(a) for a in encode_events(seqs, ck["vocab"], ck["L"]))
    with torch.no_grad():
        score = torch.cat([torch.sigmoid(model(X[i:i + 2048], L[i:i + 2048])) for i in range(0, len(X), 2048)]).numpy()
    return score, ck["threshold"]


def score_events_baseline(seqs, models_dir):
    b = joblib.load(Path(models_dir) / "baseline_counts.joblib")
    raw = b["clf"].decision_function(b["scaler"].transform(event_counts(seqs, b["vocab"])))
    return squash(raw, b["threshold"]), 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="CSV with a column 'url' or a column 'events'")
    ap.add_argument("--output", required=True, help="where to write the CSV with score and alert")
    ap.add_argument("--model", choices=["deep", "baseline"], default="deep", help="deep = CNN / RNN (default), baseline = TF-IDF / counts")
    ap.add_argument("--models-dir", default="models")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "url" in df.columns:
        kind, values = "url", df["url"].astype(str).tolist()
        score, thr = (score_urls_cnn if a.model == "deep" else score_urls_baseline)(values, a.models_dir)
    elif "events" in df.columns:
        kind, values = "events", [parse_events(s) for s in df["events"]]
        score, thr = (score_events_rnn if a.model == "deep" else score_events_baseline)(values, a.models_dir)
    else:
        sys.exit("error: the CSV needs a column 'url' or a column 'events' (found: " + ", ".join(df.columns) + ")")

    df["score"] = np.round(score, 6)
    df["alert"] = (score >= thr).astype(int)
    df.to_csv(a.output, index=False)
    name = {("url", "deep"): "character CNN", ("url", "baseline"): "TF-IDF baseline",
            ("events", "deep"): "LSTM/GRU", ("events", "baseline"): "event-count baseline"}[(kind, a.model)]
    print(f"{a.input}: {len(df)} rows scored with the {name} | threshold {thr:.4f} | alerts: {int(df['alert'].sum())} -> {a.output}")


if __name__ == "__main__":
    main()
