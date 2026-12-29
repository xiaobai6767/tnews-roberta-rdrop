"""Download the two public Chinese pretrained encoders from ModelScope.

The script verifies file sizes and supports HTTP range resume.  We use
community/official ModelScope mirrors because the Hugging Face mirror was
throttled in our development environment; either source yields the same
public weights (RoBERTa-wwm-ext: Apache-2.0; BERT-base-chinese).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "roberta": {
        "repo": "dienstag/chinese-roberta-wwm-ext",
        "target": "hfl-chinese-roberta-wwm-ext",
        "files": ["config.json", "pytorch_model.bin", "tokenizer.json", "vocab.txt",
                  "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"],
    },
    "bert": {
        "repo": "AI-ModelScope/bert-base-chinese",
        "target": "bert-base-chinese",
        "files": ["config.json", "model.safetensors", "tokenizer.json", "vocab.txt", "tokenizer_config.json"],
    },
}


def list_repo(repo: str) -> dict[str, dict]:
    response = requests.get(
        f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files",
        params={"Revision": "master", "Root": "", "PageNumber": 1, "PageSize": 200},
        timeout=40,
    )
    response.raise_for_status()
    data = response.json()
    return {f["Name"]: f for f in data["Data"]["Files"]}


def download(repo: str, rel: str, item: dict, target: Path) -> None:
    size = int(item["Size"])
    if target.exists() and target.stat().st_size == size:
        print("  exists", rel, size)
        return
    part = target.with_suffix(target.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{rel}"
    started = time.time()
    for attempt in range(6):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as r:
                r.raise_for_status()
                if have and r.status_code == 200:
                    have = 0
                with part.open("ab" if have else "wb") as fh:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                            have += len(chunk)
                            if size > 50 * 1024 * 1024 and have % (100 * 1024 * 1024) < 1024 * 1024:
                                print(f"    {have/1048576:.0f}/{size/1048576:.0f} MB", flush=True)
            if have == size:
                break
            print("  short read", have, size, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("  retry after", type(exc).__name__, str(exc)[:100], flush=True)
            time.sleep(2)
    else:
        raise RuntimeError(f"download failed: {rel}")
    if target.exists():
        target.unlink()
    part.replace(target)
    print("  saved", rel, size, f"{time.time()-started:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["roberta", "bert"], default=None)
    args = parser.parse_args()
    for name, spec in MODELS.items():
        if args.only and args.only != name:
            continue
        target_dir = ROOT / ".models" / spec["target"]
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] listing {spec['repo']}")
        listing = list_repo(spec["repo"])
        for rel in spec["files"]:
            download(spec["repo"], rel, listing[rel], target_dir / rel)
    print("models ready under .models/")


if __name__ == "__main__":
    main()
