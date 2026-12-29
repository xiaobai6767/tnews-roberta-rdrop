"""Aggregate seed runs into the result tables used by README and report."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"

DISPLAY = {
    "tfidf_linear_svc": "TF-IDF + LinearSVC",
    "bert_base": "BERT-base-chinese",
    "roberta_base": "RoBERTa-wwm-ext",
    "roberta_rdrop": "RoBERTa + R-Drop",
    "roberta_classweight": "RoBERTa + 类别加权",
    "roberta_rdrop_classweight": "RoBERTa + R-Drop + 类别加权",
}
EXPERIMENT_ORDER = ["tfidf_linear_svc", "bert_base", "roberta_base", "roberta_rdrop", "roberta_classweight", "roberta_rdrop_classweight"]


def mean_std(values):
    if not values:
        return None, None
    m = statistics.mean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(m, 6), round(s, 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-run", default="roberta_rdrop_classweight_s42")
    args = parser.parse_args()
    groups: dict[str, list[dict]] = {}
    for path in sorted(RESULTS.glob("*.json")):
        if path.name in {"aggregate.json", "final_summary.json", "summary.json"}:
            continue
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "test" not in r or "experiment" not in r:
            continue
        groups.setdefault(r["experiment"], []).append(r)
    aggregate = []
    for exp in EXPERIMENT_ORDER:
        runs = groups.get(exp, [])
        if not runs:
            continue
        accs = [r["test"]["accuracy"] for r in runs]
        f1s = [r["test"]["macro_f1"] for r in runs]
        wf1s = [r["test"]["weighted_f1"] for r in runs]
        top3 = [r["test"].get("top3_accuracy") for r in runs if r["test"].get("top3_accuracy") is not None]
        times = [r.get("elapsed_seconds", 0) for r in runs]
        row = {
            "experiment": exp,
            "display_name": DISPLAY.get(exp, exp),
            "n_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "runs": [r["run_name"] for r in runs],
            "accuracy_mean": mean_std(accs)[0], "accuracy_std": mean_std(accs)[1],
            "macro_f1_mean": mean_std(f1s)[0], "macro_f1_std": mean_std(f1s)[1],
            "weighted_f1_mean": mean_std(wf1s)[0], "weighted_f1_std": mean_std(wf1s)[1],
            "top3_accuracy_mean": mean_std(top3)[0] if top3 else None,
            "mean_elapsed_seconds": round(statistics.mean(times), 1) if times else None,
            "single_results": [{"run_name": r["run_name"], "seed": r["seed"], "accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"]} for r in runs],
        }
        aggregate.append(row)
    (RESULTS / "aggregate.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["experiment,display_name,n_seeds,accuracy_mean,accuracy_std,macro_f1_mean,macro_f1_std,weighted_f1_mean,top3_accuracy_mean,mean_elapsed_seconds"]
    for r in aggregate:
        lines.append(",".join(str(x) if x is not None else "" for x in [r["experiment"], r["display_name"], r["n_seeds"], r["accuracy_mean"], r["accuracy_std"], r["macro_f1_mean"], r["macro_f1_std"], r["weighted_f1_mean"], r["top3_accuracy_mean"], r["mean_elapsed_seconds"]]))
    (RESULTS / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    final_path = RESULTS / f"{args.final_run}.json"
    if final_path.exists():
        f = json.loads(final_path.read_text(encoding="utf-8"))
        final_summary = {
            "name": "RoBERTa-wwm-ext + R-Drop + 类别加权",
            "run_name": args.final_run,
            "seed": f["seed"],
            "accuracy": f["test"]["accuracy"],
            "macro_f1": f["test"]["macro_f1"],
            "weighted_f1": f["test"]["weighted_f1"],
            "top3_accuracy": f["test"].get("top3_accuracy"),
            "best_dev_macro_f1": f["best_dev"]["macro_f1"],
            "threshold_for_demo": 0.35,
        }
        (RESULTS / "final_summary.json").write_text(json.dumps(final_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
