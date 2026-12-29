from pathlib import Path

import pytest

from src.predictor import NewsTopicPredictor


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "outputs" / "final_model"


@pytest.fixture(scope="module")
def predictor():
    if not MODEL_DIR.exists():
        pytest.skip("final model not exported yet; run training with --export-dir outputs/final_model")
    return NewsTopicPredictor(MODEL_DIR)


def test_predict_returns_top3(predictor):
    out = predictor.predict(["国产航母海试成功，舰载机起降训练画面首次公开"], top_k=3)[0]
    assert out["label"] in predictor.names
    assert len(out["top3"]) == 3
    assert abs(sum(x["prob"] for x in out["top3"]) - 1.0) < 0.05
    assert out["confidence"] == max(x["prob"] for x in out["top3"])


def test_predict_batch(predictor):
    texts = ["央行宣布下调存款准备金率0.5个百分点", "中超联赛第10轮：上海海港主场逆转获胜"]
    outs = predictor.predict(texts, top_k=3)
    assert len(outs) == 2
    assert all(len(x["top3"]) == 3 for x in outs)
