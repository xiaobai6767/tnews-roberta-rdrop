"""Run a sequence of GPU experiments, skipping ones with existing results.

Example:
    python scripts/run_suite.py --specs roberta_rdrop:42,roberta_rdrop:2024
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", required=True, help="comma-separated exp:seed")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-state", action="store_true")
    args = parser.parse_args()
    logs = ROOT / "outputs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for spec in args.specs.split(","):
        exp, seed = spec.split(":")
        run_name = f"{exp}_s{seed}"
        result_path = ROOT / "outputs" / "results" / f"{run_name}.json"
        if result_path.exists() and not args.force:
            print("skip existing", run_name, flush=True)
            continue
        cmd = [sys.executable, "-m", "src.train", "--exp", exp, "--seed", seed, "--run-name", run_name, "--device", "cuda"]
        if args.force:
            cmd.append("--force")
        if args.save_state:
            cmd.append("--save-state")
        log_path = logs / f"{run_name}.log"
        print("START", run_name, flush=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
        print("END", run_name, "exit", proc.returncode, f"{time.time()-t0:.0f}s", flush=True)
        if proc.returncode != 0:
            print(log_path.read_text(encoding="utf-8")[-1500:], flush=True)
            sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
