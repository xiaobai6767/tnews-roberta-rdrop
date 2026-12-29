from app import create_app


class DummyPredictor:
    def predict(self, texts, top_k=3):
        return [{
            "label_id": 9, "label": "军事", "confidence": 0.91,
            "top3": [
                {"label_id": 9, "label": "军事", "prob": 0.91},
                {"label_id": 11, "label": "国际", "prob": 0.05},
                {"label_id": 8, "label": "科技", "prob": 0.04},
            ],
        } for _ in texts]


def test_home_page():
    client = create_app(predictor=DummyPredictor()).test_client()
    r = client.get("/")
    assert r.status_code == 200
    assert "头条智分类" in r.get_data(as_text=True)


def test_predict_api():
    client = create_app(predictor=DummyPredictor()).test_client()
    r = client.post("/api/predict", json={"text": "航母编队开展实战化训练"})
    assert r.status_code == 200
    data = r.get_json()
    assert data["label"] == "军事"
    assert len(data["top3"]) == 3
    assert data["low_confidence"] is False


def test_predict_requires_text():
    client = create_app(predictor=DummyPredictor()).test_client()
    r = client.post("/api/predict", json={"text": "   "})
    assert r.status_code == 400
