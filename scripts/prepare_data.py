"""Run cleaning/EDA-safe split preparation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import prepare_data


if __name__ == "__main__":
    stats = prepare_data()
    print("raw:", stats["raw_counts"])
    print("cleaning:", stats["cleaning"])
    print("final:", stats["final_counts"])
    print("length:", stats["text_length"])
