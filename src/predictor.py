"""Reusable inference wrapper for the fine-tuned TNEWS classifier."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import label_names


ROOT = Path(__file__).resolve().parents[1]


class NewsTopicPredictor:
    """Load one exported model directory and classify short Chinese news titles."""

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None):
        self.model_dir = Path(model_dir) if model_dir else ROOT / "outputs" / "final_model"
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"model directory not found: {self.model_dir}. "
                "Run `python -m src.train --exp roberta_rdrop_classweight --seed 42 "
                "--export-dir outputs/final_model --run-name final_s42` first."
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir), num_labels=15, local_files_only=True
        ).to(self.device).eval()
        if hasattr(self.model, "set_use_kernels"):
            self.model.set_use_kernels(False)
        self.names = label_names()
        meta_path = self.model_dir / "training_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    @torch.inference_mode()
    def predict_proba(self, texts: list[str], batch_size: int = 128):
        if not texts:
            return []
        texts = [str(t).strip() for t in texts]
        batches = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            # Match the training/evaluation pipeline exactly: fixed-length
            # padding to 64 and fp32 inference.  Dynamic padding + bf16 gave
            # slightly different hard predictions from the reported test run.
            encoded = self.tokenizer(
                chunk, padding="max_length", truncation=True, max_length=64, return_tensors="pt"
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            logits = self.model(**encoded).logits.float()
            batches.append(torch.softmax(logits, dim=-1).cpu())
        return torch.cat(batches, dim=0).numpy()

    @torch.inference_mode()
    def predict(self, texts: list[str], top_k: int = 3) -> list[dict]:
        if not texts:
            return []
        probs = self.predict_proba(texts, batch_size=128)
        results = []
        for row in probs:
            order = row.argsort()[::-1][:top_k]
            results.append({
                "label_id": int(order[0]),
                "label": self.names[int(order[0])],
                "confidence": round(float(row[order[0]]), 6),
                "top3": [
                    {"label_id": int(i), "label": self.names[int(i)], "prob": round(float(row[i]), 6)}
                    for i in order
                ],
            })
        return results


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
