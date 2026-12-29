"""Download the trained final model from the GitHub Release v1.0.0."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/xiaobai6767/tnews-roberta-rdrop/releases/download/v1.0.0/final_model.zip"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", action="store_true", help="prepend https://gh-proxy.com/ for restricted networks")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    target = ROOT / "outputs" / "final_model" / "model.safetensors"
    if target.exists() and not args.force:
        print("final model already exists:", target)
        return
    cache = ROOT / ".cache" / "final_model.zip"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists() or args.force:
        url = ("https://gh-proxy.com/" + URL) if args.mirror else URL
        print("downloading", url)
        with requests.get(url, stream=True, timeout=(30, 300)) as r:
            r.raise_for_status()
            with cache.open("wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
    print("extracting", cache, "->", ROOT / "outputs")
    with zipfile.ZipFile(cache) as zf:
        zf.extractall(ROOT / "outputs")
    print("ready:", target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
