"""Flask demo entry point for the TNEWS news topic classifier.

    python app.py --port 7860
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.data import label_names, load_label_map
from src.predictor import NewsTopicPredictor

ROOT = Path(__file__).resolve().parent
EXAMPLES = [
    "国产航母海试成功，舰载机起降训练画面首次公开",
    "央行宣布下调存款准备金率0.5个百分点",
    "高考志愿填报指南：这些专业的就业前景值得关注",
    "中超联赛第10轮：上海海港主场逆转获胜",
    "新一代折叠屏手机发布，搭载自研芯片",
]


def load_report_metrics() -> dict:
    for name in ("final_summary.json", "final_metrics.json"):
        path = ROOT / "outputs" / "results" / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    # fallback: derive from the designated run file if present
    path = ROOT / "outputs" / "results" / "final_s42.json"
    if path.exists():
        r = json.loads(path.read_text(encoding="utf-8"))
        return {"accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"], "name": "RoBERTa-wwm-ext + R-Drop + 类别加权"}
    return {}


def create_app(model_dir: str | None = None, predictor=None) -> Flask:
    app = Flask(__name__, template_folder="app/templates", static_folder="app/static")
    app.config["MODEL_DIR"] = model_dir
    app.extensions["predictor_obj"] = predictor

    def get_predictor():
        if app.extensions["predictor_obj"] is None:
            app.extensions["predictor_obj"] = NewsTopicPredictor(model_dir=model_dir)
        return app.extensions["predictor_obj"]

    @app.get("/")
    def index():
        metrics = load_report_metrics()
        return render_template(
            "index.html", examples=EXAMPLES, metrics=metrics,
            labels=[v["zh"] for v in load_label_map().values()],
        )

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "model_dir": str(model_dir or ROOT / "outputs" / "final_model")})

    @app.get("/api/model-info")
    def model_info():
        metrics = load_report_metrics()
        return jsonify({"metrics": metrics, "labels": label_names()})

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        if not text:
            return jsonify({"error": "请输入一条新闻标题"}), 400
        if len(text) > 200:
            return jsonify({"error": "标题过长，请控制在 200 字以内"}), 400
        try:
            result = get_predictor().predict([text], top_k=3)[0]
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        result["text"] = text
        result["low_confidence"] = result["confidence"] < 0.35
        return jsonify(result)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()
    create_app(args.model_dir).run(host=args.host, port=args.port, debug=False)
