"""E0 baseline: char n-gram TF-IDF + LinearSVC with dev-only grid search."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.data import label_names, load_split
from src.metrics import compute_classification_metrics


def main():
    start = time.time()
    out_dir = ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    train, dev, test = load_split("train"), load_split("dev"), load_split("test")
    print("sizes", len(train), len(dev), len(test))
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 4), min_df=2, max_features=300_000,
        sublinear_tf=True, dtype=np.float32,
    )
    x_train = vectorizer.fit_transform(train["text"])
    x_dev = vectorizer.transform(dev["text"])
    x_test = vectorizer.transform(test["text"])
    print("tfidf shape", x_train.shape, "nnz", x_train.nnz, flush=True)
    y_train, y_dev, y_test = train["label"].to_numpy(), dev["label"].to_numpy(), test["label"].to_numpy()
    grid = []
    best = None
    for class_weight in [None, "balanced"]:
        for C in [0.1, 0.25, 0.5, 1.0, 2.0]:
            clf = LinearSVC(C=C, class_weight=class_weight, dual="auto", max_iter=5000, random_state=42)
            t = time.time()
            clf.fit(x_train, y_train)
            pred = clf.predict(x_dev)
            dev_m = compute_classification_metrics(y_dev, pred, label_names=label_names())
            row = {"class_weight": class_weight, "C": C, "dev_accuracy": dev_m["accuracy"], "dev_macro_f1": dev_m["macro_f1"], "seconds": round(time.time() - t, 2)}
            grid.append(row)
            print(" ", row, flush=True)
            if best is None or row["dev_macro_f1"] > best[0]["dev_macro_f1"]:
                best = (row, clf)
    best_row, clf = best
    pred = clf.predict(x_test)
    metrics = compute_classification_metrics(y_test, pred, label_names=label_names())
    # top-3 accuracy from decision scores (higher = more likely)
    scores = clf.decision_function(x_test)
    top3_idx = np.argsort(-scores, axis=1)[:, :3]
    metrics["top3_accuracy"] = round(float(np.mean([y_test[i] in top3_idx[i] for i in range(len(y_test))])), 6)
    result = {
        "run_name": "tfidf_linear_svc",
        "experiment": "tfidf_linear_svc",
        "seed": 42,
        "vectorizer": {"analyzer": "char", "ngram_range": [1, 4], "min_df": 2, "max_features": 300000, "sublinear_tf": True, "n_features": int(x_train.shape[1])},
        "best_dev": best_row,
        "dev_grid": grid,
        "test": metrics,
        "elapsed_seconds": round(time.time() - start, 2),
    }
    (out_dir / "tfidf_linear_svc.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({
        "text": test["text"].values, "true_label": y_test, "pred_label": pred,
        "true_name": [label_names()[i] for i in y_test], "pred_name": [label_names()[i] for i in pred],
        "correct": (y_test == pred).astype(int),
    }).to_parquet(out_dir / "tfidf_linear_svc_test_predictions.parquet", index=False)
    print("FINAL", json.dumps({"best_dev": best_row, "test_accuracy": metrics["accuracy"], "test_macro_f1": metrics["macro_f1"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
