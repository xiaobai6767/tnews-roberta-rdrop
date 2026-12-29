"""Data loading, cleaning, deterministic split construction and EDA helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def load_label_map() -> dict[str, dict[str, str]]:
    return json.loads((DATA_DIR / "label_map.json").read_text(encoding="utf-8"))


def label_names() -> list[str]:
    lm = load_label_map()
    return [lm[str(i)]["zh"] for i in range(len(lm))]


def label_descriptions() -> list[str]:
    lm = load_label_map()
    return [lm[str(i)]["desc"] for i in range(len(lm))]


def read_raw(split: str) -> pd.DataFrame:
    df = pd.read_parquet(RAW_DIR / f"tnews_{split}.parquet")
    df["sentence"] = df["sentence"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df


def prepare_data(seed: int = 42, dev_ratio: float = 0.1) -> dict[str, Any]:
    """Clean the official training split and create deterministic train/dev.

    The official CLUE TNEWS ``test`` file has labels masked as -1.  Therefore:
    * official train -> deduplicated/filtered -> stratified train/dev (90/10);
    * official validation (10,000 labelled rows) -> held-out test.

    Training texts that exactly appear in either labelled validation or the
    unlabeled official test are removed to avoid train/eval overlap.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    lm = load_label_map()
    raw_train = read_raw("train")
    raw_val = read_raw("validation")
    raw_test = read_raw("test")
    raw_counts = {
        "train": len(raw_train),
        "validation": len(raw_val),
        "test": len(raw_test),
    }
    if (raw_test["label"] != -1).any():
        raise ValueError("official TNEWS test labels are expected to be masked (-1)")

    train = raw_train.copy()
    # A sentence with multiple labels in train is ambiguous label noise.
    conflict_mask = train.groupby("sentence")["label"].transform("nunique") > 1
    conflict_sentences = int(train.loc[conflict_mask, "sentence"].nunique())
    conflict_rows = int(conflict_mask.sum())
    train = train.loc[~conflict_mask].copy()
    before_dedup = len(train)
    train = train.drop_duplicates(subset=["sentence", "label"], keep="first").reset_index(drop=True)
    intra_dedup_removed = before_dedup - len(train)

    eval_texts = set(raw_val["sentence"]) | set(raw_test["sentence"])
    overlap_mask = train["sentence"].isin(eval_texts)
    overlap_removed = int(overlap_mask.sum())
    train = train.loc[~overlap_mask].reset_index(drop=True)

    train_part, dev_part = train_test_split(
        train,
        test_size=dev_ratio,
        random_state=seed,
        stratify=train["label"],
    )
    train_part = train_part.reset_index(drop=True)
    dev_part = dev_part.reset_index(drop=True)
    for df in (train_part, dev_part, raw_val):
        df["label_name"] = df["label"].map(lambda x: lm[str(int(x))]["zh"])
        df["label_desc"] = df["label"].map(lambda x: lm[str(int(x))]["desc"])
        df.rename(columns={"sentence": "text"}, inplace=True)
    train_part["split"] = "train"
    dev_part["split"] = "dev"
    test_df = raw_val.copy()
    test_df["split"] = "test"

    for name, frame in [("train", train_part), ("dev", dev_part), ("test", test_df)]:
        frame.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
    unlabeled = raw_test[["sentence", "idx"]].rename(columns={"sentence": "text"})
    unlabeled.to_parquet(PROCESSED_DIR / "official_test_unlabeled.parquet", index=False)

    def length_stats(df: pd.DataFrame) -> dict[str, float]:
        lengths = df["text"].str.len()
        return {
            "mean": round(float(lengths.mean()), 2),
            "median": float(lengths.median()),
            "p95": float(lengths.quantile(0.95)),
            "max": int(lengths.max()),
        }

    stats: dict[str, Any] = {
        "source": "CLUE/clue tnews (official parquet)",
        "split_policy": "official train -> cleaned 90/10 stratified train/dev; official labelled validation kept as test; official test labels are -1 and unused for scoring",
        "seed": seed,
        "raw_counts": raw_counts,
        "cleaning": {
            "train_conflict_sentences": conflict_sentences,
            "train_conflict_rows": conflict_rows,
            "train_exact_duplicate_rows_removed": intra_dedup_removed,
            "train_eval_overlap_rows_removed": overlap_removed,
            "train_clean_rows_before_split": len(train),
        },
        "final_counts": {"train": len(train_part), "dev": len(dev_part), "test": len(test_df)},
        "label_counts": {
            name: {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
            for name, df in [("train", train_part), ("dev", dev_part), ("test", test_df)]
        },
        "label_names": {str(k): v["zh"] for k, v in lm.items()},
        "text_length": {name: length_stats(df) for name, df in [("train", train_part), ("dev", dev_part), ("test", test_df)]},
        "validation_quality_notes": {
            "val_conflicting_label_sentences": int(raw_val.groupby("text")["label"].nunique().gt(1).sum()),
            "note": "Official validation labels are kept unchanged for comparability; conflicting-label sentences are a known label-noise limitation.",
        },
    }
    (PROCESSED_DIR / "data_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/prepare_data.py first")
    return pd.read_parquet(path)


if __name__ == "__main__":
    print(json.dumps(prepare_data(), ensure_ascii=False, indent=2))
