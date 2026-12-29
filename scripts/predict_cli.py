"""Classify one or more TNEWS-style titles from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predictor import NewsTopicPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / "outputs" / "final_model"))
    parser.add_argument("--text", nargs="*", help="one or more news titles")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    texts = args.text or [input("请输入新闻标题：").strip()]
    predictor = NewsTopicPredictor(args.model_dir)
    outputs = predictor.predict(texts, top_k=3)
    if args.json:
        print(json.dumps(outputs, ensure_ascii=False, indent=2))
        return
    for title, result in zip(texts, outputs):
        print("标题：", title)
        print(f"预测：{result['label']}（{result['confidence']*100:.1f}%）")
        for i, item in enumerate(result["top3"], 1):
            print(f"  Top{i}: {item['label']}  {item['prob']*100:.2f}%")


if __name__ == "__main__":
    main()
