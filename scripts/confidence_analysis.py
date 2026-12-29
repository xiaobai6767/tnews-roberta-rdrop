"""Analyse confidence-based abstention and a dev-tuned logit prior correction.

This is a post-processing study: neither threshold nor prior weight is tuned
on the test set.  The test predictions are only used to report the final
effect of a choice made on dev.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_split
from src.predictor import NewsTopicPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / "outputs/final_model"))
    parser.add_argument("--run-name", default="final")
    args = parser.parse_args()
    out = ROOT / "outputs" / "results"
    train = load_split("train")
    dev = load_split("dev")
    test = load_split("test")
    predictor = NewsTopicPredictor(args.model_dir)
    print("loading and predicting dev...", flush=True)
    dev_probs = predictor.predict_proba(list(dev["text"]))
    print("predicting test...", flush=True)
    test_probs = predictor.predict_proba(list(test["text"]))
    np.save(out / f"{args.run_name}_dev_probabilities.npy", dev_probs.astype(np.float32))
    np.save(out / f"{args.run_name}_test_probabilities_export.npy", test_probs.astype(np.float32))
    y_dev, y_test = dev["label"].to_numpy(), test["label"].to_numpy()

    def metrics(y, p):
        pred = p.argmax(1)
        return {"accuracy": round(float(accuracy_score(y, pred)), 6),
                "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 6)}

    base_dev = metrics(y_dev, dev_probs)
    base_test = metrics(y_test, test_probs)
    print("argmax dev", base_dev, "test", base_test)

    # 1) confidence-coverage curve for the selected model
    rows = []
    for threshold in np.arange(0.05, 0.951, 0.05):
        conf = dev_probs.max(1)
        keep = conf >= threshold
        rows.append({"threshold": round(float(threshold), 2), "coverage": round(float(keep.mean()), 4),
                     "accuracy": round(float(accuracy_score(y_dev[keep], dev_probs.argmax(1)[keep])), 4) if keep.any() else None,
                     "correct_rate": round(float((dev_probs.argmax(1)[keep] == y_dev[keep]).mean()), 4) if keep.any() else None})
    pd.DataFrame(rows).to_csv(out / f"{args.run_name}_confidence_coverage.csv", index=False)
    print("confidence curve sample:")
    for r in rows:
        if r["threshold"] in (0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8):
            print(" ", r)

    # 2) post-hoc prior correction: adjusted_logit = log p - tau * log prior
    counts = np.bincount(train["label"].to_numpy(), minlength=15).astype(float)
    prior = counts / counts.sum()
    log_prior = np.log(prior)
    dev_log = np.log(dev_probs + 1e-12)
    test_log = np.log(test_probs + 1e-12)
    grid = []
    best = None
    for tau in np.arange(-0.5, 1.501, 0.05):
        pred = (dev_log - tau * log_prior).argmax(1)
        macro = f1_score(y_dev, pred, average="macro", zero_division=0)
        acc = accuracy_score(y_dev, pred)
        grid.append({"tau": round(float(tau), 2), "dev_accuracy": round(float(acc), 6), "dev_macro_f1": round(float(macro), 6)})
        if best is None or macro > best[1]:
            best = (float(tau), float(macro), float(acc))
    tau = best[0]
    adj_test = (test_log - tau * log_prior).argmax(1)
    adj_metrics = {"accuracy": round(float(accuracy_score(y_test, adj_test)), 6),
                   "macro_f1": round(float(f1_score(y_test, adj_test, average="macro", zero_division=0)), 6)}
    result = {
        "model_dir": str(args.model_dir),
        "argmax": {"dev": base_dev, "test": base_test},
        "confidence_coverage": rows,
        "prior_adjust": {"formula": "argmax(log p - tau * log train_prior)", "best_tau_dev": tau,
                         "dev_accuracy": best[2], "dev_macro_f1": best[1],
                         "test_accuracy": adj_metrics["accuracy"], "test_macro_f1": adj_metrics["macro_f1"],
                         "grid": grid},
    }
    (out / f"{args.run_name}_confidence_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("prior adjust best tau", tau, "test", adj_metrics)


if __name__ == "__main__":
    main()
