"""Download the official CLUE TNEWS parquet snapshot and verify SHA-256.

The raw snapshot is also committed to the repository for offline reproduction;
this script is for restoring it from the public mirror if it is missing.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "dataset_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(force: bool = False) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for split, info in manifest["files"].items():
        target = ROOT / info["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) == info["sha256"] and not force:
            print(f"[skip] {split} sha256 ok ({target.stat().st_size} bytes)")
            continue
        url = info.get("mirror_url", info["url"])
        print(f"[download] {split} <- {url}")
        response = requests.get(url, timeout=(30, 180))
        response.raise_for_status()
        target.write_bytes(response.content)
        actual = sha256(target)
        if actual != info["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {target}: {actual} != {info['sha256']}")
        print(f"[saved] {target} ({len(response.content)} bytes)")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
