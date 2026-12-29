"""Fine-tune BERT/RoBERTa on TNEWS with optional R-Drop and class weights.

Example:
    python -m src.train --exp roberta_rdrop --seed 42 --run-name roberta_rdrop_s42
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import PROCESSED_DIR, label_names, load_split
from src.losses import make_class_weights, rdrop_loss
from src.metrics import compute_classification_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_config(exp: str, overrides: argparse.Namespace) -> dict:
    configs = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    cfg = dict(configs["defaults"])
    if exp not in configs["experiments"]:
        raise ValueError(f"unknown experiment: {exp}; choices={list(configs['experiments'])}")
    cfg.update(configs["experiments"][exp])
    if overrides.seed is not None:
        cfg["seed"] = overrides.seed
    if overrides.epochs is not None:
        cfg["epochs"] = overrides.epochs
    if overrides.max_train is not None:
        cfg["max_train"] = overrides.max_train
    return cfg


def encode_split(df: pd.DataFrame, tokenizer, max_length: int) -> TensorDataset:
    enc = tokenizer(
        list(df["text"]), truncation=True, max_length=max_length, padding="max_length",
        return_tensors="pt",
    )
    labels = torch.tensor(df["label"].astype(int).to_numpy(), dtype=torch.long)
    tensors = [enc["input_ids"], enc["attention_mask"]]
    if "token_type_ids" in enc:
        tensors.append(enc["token_type_ids"])
    tensors.append(labels)
    return TensorDataset(*tensors)


def batch_to_device(batch, device, has_token_type=True):
    input_ids, attention_mask = batch[0].to(device), batch[1].to(device)
    offset = 2
    token_type_ids = None
    if has_token_type:
        token_type_ids = batch[2].to(device)
        offset = 3
    labels = batch[offset].to(device)
    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids
    return kwargs


@torch.no_grad()
def predict(model, loader, device, has_token_type=True):
    model.eval()
    logits_all = []
    labels_all = []
    for batch in loader:
        kwargs = batch_to_device(batch, device, has_token_type)
        out = model(**kwargs)
        logits_all.append(out.logits.detach().float().cpu())
        labels_all.append(kwargs["labels"].detach().cpu())
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    probs = torch.softmax(logits, dim=-1).numpy()
    preds = probs.argmax(axis=1)
    return labels.numpy(), preds, probs


def evaluate(model, loader, device, has_token_type=True):
    labels, preds, probs = predict(model, loader, device, has_token_type)
    return compute_classification_metrics(labels, preds, probs, label_names=label_names())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None, help="smoke-test only")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-state", action="store_true")
    parser.add_argument("--export-dir", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.exp, args)
    seed = int(cfg["seed"])
    run_name = args.run_name or f"{args.exp}_s{seed}"
    results_dir = ROOT / "outputs" / "results"
    ckpt_root = ROOT / "outputs" / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{run_name}.json"
    if result_path.exists() and not args.force:
        print("already finished:", result_path, "(use --force to rerun)")
        return

    seed_everything(seed)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if device == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model_path = ROOT / cfg["model_dir"]
    if not model_path.exists():
        raise FileNotFoundError(f"model dir missing: {model_path}; run scripts/download_models.py first")
    print(f"[{run_name}] device={device} model={model_path.name} seed={seed} epochs={cfg['epochs']}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, use_fast=True)
    train_df = load_split("train")
    dev_df = load_split("dev")
    test_df = load_split("test")
    if args.max_train:
        train_df = train_df.sample(n=min(args.max_train, len(train_df)), random_state=seed).reset_index(drop=True)
        dev_df = dev_df.iloc[:512].reset_index(drop=True)
        test_df = test_df.iloc[:512].reset_index(drop=True)
    print("tokenizer:", type(tokenizer).__name__, "| sizes", len(train_df), len(dev_df), len(test_df), flush=True)
    train_ds = encode_split(train_df, tokenizer, cfg["max_length"])
    dev_ds = encode_split(dev_df, tokenizer, cfg["max_length"])
    test_ds = encode_split(test_df, tokenizer, cfg["max_length"])
    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], generator=train_gen, pin_memory=(device == "cuda"))
    dev_loader = DataLoader(dev_ds, batch_size=cfg["eval_batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=cfg["eval_batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=(device == "cuda"))

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), num_labels=15, local_files_only=True
    ).to(device)
    # Transformers 5 may auto-enable optional remote kernels; keep the project
    # fully offline/self-contained and deterministic by disabling that path.
    model.set_use_kernels(False)
    model_has_token_type = "token_type_ids" in tokenizer.model_input_names
    if not model_has_token_type:
        train_ds = TensorDataset(train_ds.tensors[0], train_ds.tensors[1], train_ds.tensors[-1])
        dev_ds = TensorDataset(dev_ds.tensors[0], dev_ds.tensors[1], dev_ds.tensors[-1])
        test_ds = TensorDataset(test_ds.tensors[0], test_ds.tensors[1], test_ds.tensors[-1])
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], generator=train_gen, pin_memory=(device == "cuda"))
        dev_loader = DataLoader(dev_ds, batch_size=cfg["eval_batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=(device == "cuda"))
        test_loader = DataLoader(test_ds, batch_size=cfg["eval_batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=(device == "cuda"))

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm")
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=float(cfg["learning_rate"]))
    total_steps = len(train_loader) * int(cfg["epochs"])
    warmup_steps = max(1, int(total_steps * float(cfg["warmup_ratio"])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup_steps) * max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps)),
    )
    class_weights = None
    beta = float(cfg.get("class_weight_beta", 0.0))
    if beta > 0:
        class_weights = make_class_weights(torch.tensor(train_df["label"].values), 15, beta).to(device)
        print("class weights:", [round(float(x), 3) for x in class_weights.cpu()], flush=True)
    alpha = float(cfg.get("rdrop_alpha", 0.0))
    use_bf16 = device == "cuda" and cfg.get("precision", "bf16") == "bf16"
    print("rdrop_alpha:", alpha, "class_weight_beta:", beta, "bf16:", use_bf16, flush=True)

    history = []
    best = {"macro_f1": -1.0, "epoch": 0}
    best_state = None
    start = time.time()
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        losses = []
        epoch_start = time.time()
        for step, batch in enumerate(train_loader, start=1):
            kwargs = batch_to_device(batch, device, model_has_token_type)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext():
                if alpha > 0:
                    out1 = model(**kwargs)
                    out2 = model(**kwargs)
                    loss = rdrop_loss(out1.logits, out2.logits, kwargs["labels"], alpha, class_weights)
                else:
                    out = model(**kwargs)
                    loss = rdrop_loss(out.logits, None, kwargs["labels"], 0.0, class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().float().cpu()))
            if step % max(1, len(train_loader) // 5) == 0 or step == len(train_loader):
                print(f"  epoch {epoch}/{cfg['epochs']} step {step}/{len(train_loader)} loss={np.mean(losses):.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-epoch_start:.1f}s", flush=True)
        dev_metrics = evaluate(model, dev_loader, device, model_has_token_type)
        row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 6), "dev_accuracy": dev_metrics["accuracy"], "dev_macro_f1": dev_metrics["macro_f1"], "dev_weighted_f1": dev_metrics["weighted_f1"], "epoch_seconds": round(time.time() - epoch_start, 2)}
        history.append(row)
        print("  DEV", json.dumps(row, ensure_ascii=False), flush=True)
        if dev_metrics["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": dev_metrics["macro_f1"], "accuracy": dev_metrics["accuracy"], "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device, model_has_token_type)
    y_true, y_pred, probs = predict(model, test_loader, device, model_has_token_type)
    # test predictions for error analysis
    pred_df = pd.DataFrame({
        "text": test_df["text"].values,
        "true_label": y_true,
        "pred_label": y_pred,
        "true_name": [label_names()[i] for i in y_true],
        "pred_name": [label_names()[i] for i in y_pred],
        "confidence": probs.max(axis=1),
        "correct": (y_true == y_pred).astype(int),
    })
    pred_df.to_parquet(results_dir / f"{run_name}_test_predictions.parquet", index=False)
    np.save(results_dir / f"{run_name}_test_probabilities.npy", probs.astype(np.float32))
    results = {
        "run_name": run_name, "experiment": args.exp, "seed": seed,
        "config": {k: v for k, v in cfg.items() if k not in {"model_dir"}},
        "model_dir": cfg["model_dir"],
        "data": {"train": len(train_df), "dev": len(dev_df), "test": len(test_df)},
        "best_dev": best, "history": history,
        "test": test_metrics,
        "elapsed_seconds": round(time.time() - start, 2),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch_version": torch.__version__,
    }
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.save_state:
        torch.save(best_state, ckpt_root / f"{run_name}.pt")
        print("saved state", ckpt_root / f"{run_name}.pt")
    if args.export_dir:
        export_dir = ROOT / args.export_dir
        export_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(export_dir))
        tokenizer.save_pretrained(str(export_dir))
        (export_dir / "training_meta.json").write_text(json.dumps({"run_name": run_name, "seed": seed, "config": cfg, "test_macro_f1": test_metrics["macro_f1"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("exported model", export_dir)
    print(f"[{run_name}] DONE test accuracy={test_metrics['accuracy']:.4f} macro_f1={test_metrics['macro_f1']:.4f} time={results['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
