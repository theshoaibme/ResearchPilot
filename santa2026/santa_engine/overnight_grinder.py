# Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
# Proprietary and Confidential — See /LICENSE for terms.
"""Crash-Safe Continuous 10-Core Multi-Engine Grinder for Santa 2026.

Cycles continuously across distinct random seeds without ever losing progress:
  Phase A: 65s/puzzle Deep Crystallization SuperWalk on structured sweet-spot (48..165) & medium (110..225) puzzles
  Phase B: Forbidden-Hub Earthquake Mutant Generation + HiGHS Steiner MILP + Basin-Locked SuperWalk
  Phase C: Multi-Alpha Hypergraph-Peel Beam-LNS v5 (W=160, 1/2/3-target ruin)

Every single improvement is 100% replay-verified via validator.validate_program() before atomically updating
submissions/santa_best.csv.

Usage:
  ../.venv/bin/python3 santa_engine/overnight_grinder.py
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run_step(desc: str, cmd: list[str]) -> None:
    print(f"\n==================== {desc} ====================", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    subprocess.run([sys.executable, "validator.py", "data/puzzles.csv", "submissions/santa_best.csv"], cwd=ROOT, check=True)


def main() -> None:
    py = sys.executable
    epoch = 0
    base = int(time.time()) % 1_000_000_000
    while True:
        epoch += 1
        s1 = base + epoch * 1_000_003
        s2 = base + epoch * 2_000_033
        s3 = base + epoch * 3_000_017
        print(f"\n################ GRINDER EPOCH {epoch} ################", flush=True)
        run_step(
            f"Epoch {epoch}A: 65s Deep Crystallization SuperWalk (Sweet-Spot 100)",
            [py, "santa_engine/run_superwalk.py", "sweet", "65.0", "100", str(s1)],
        )
        run_step(
            f"Epoch {epoch}B: Earthquake Forbidden-Hub + HiGHS MILP + SuperWalk (120 puzzles, 45s)",
            [py, "santa_engine/run_earthquake.py", "50", "185", "120", "2", "45.0", str(s2)],
        )
        run_step(
            f"Epoch {epoch}C: Hypergraph-Peel Beam-LNS v5 Sweep",
            [py, "santa_engine/run_beam_sweep.py", "22", "248", "144", "64", "24", str(s3)],
        )


if __name__ == "__main__":
    main()
