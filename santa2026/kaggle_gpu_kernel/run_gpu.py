# Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
# Proprietary and Confidential — See /LICENSE for terms.
"""Private Kaggle NVIDIA CUDA GPU Runner for Santa 2026."""

import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

print("=== 1. Hardware Check ===", flush=True)
print("vCPUs:", os.cpu_count(), flush=True)
smi = subprocess.run(["nvidia-smi"], text=True, capture_output=True)
print(smi.stdout if smi.returncode == 0 else smi.stderr, flush=True)
nvcc_v = subprocess.run(["nvcc", "--version"], text=True, capture_output=True)
print(nvcc_v.stdout if nvcc_v.returncode == 0 else "nvcc not found", flush=True)

WORK_DIR = pathlib.Path("/kaggle/working/santa2026_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = pathlib.Path("/kaggle/working")

# Locate bundle (Kaggle auto-extracts zip datasets into /kaggle/input/santa2026-pro-bundle/)
inp_root = pathlib.Path("/kaggle/input/santa2026-pro-bundle")
zips = list(inp_root.rglob("*.zip"))
if zips:
    print(f"Extracting {zips[0]} -> {WORK_DIR}", flush=True)
    with zipfile.ZipFile(zips[0], "r") as zf:
        zf.extractall(WORK_DIR)
else:
    print(f"Copying extracted dataset tree {inp_root} -> {WORK_DIR}", flush=True)
    for item in inp_root.iterdir():
        dst = WORK_DIR / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

SE = WORK_DIR / "santa_engine"
print("\n=== 2. Compiling NVIDIA CUDA GPU & C++ Engines ===", flush=True)
cap_proc = subprocess.run(
    ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
    text=True,
    capture_output=True,
)
if cap_proc.returncode == 0 and cap_proc.stdout.strip():
    cap_str = cap_proc.stdout.strip().splitlines()[0].replace(".", "")
    arch_flag = f"-arch=sm_{cap_str}"
    cmd_cuda = [
        "nvcc", "-O3", "-std=c++17", "--use_fast_math", arch_flag,
        str(SE / "cuda_mitm_engine.cu"), "-o", str(SE / "cuda_mitm_bin"),
    ]
    print("Running:", " ".join(cmd_cuda), flush=True)
    subprocess.run(cmd_cuda, check=True)
else:
    raise RuntimeError("No NVIDIA GPU detected on Kaggle kernel!")

for src, out in [
    ("superwalk.cpp", "superwalk_bin"),
    ("genesis_backbone.cpp", "genesis_backbone_bin"),
    ("beam_lns.cpp", "beam_lns_bin"),
]:
    if (SE / src).exists():
        cmd = ["g++", "-O3", "-std=c++17", "-march=native", str(SE / src), "-o", str(SE / out)]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

print("\n=== 3. Baseline Validation ===", flush=True)
subprocess.run(
    [sys.executable, str(WORK_DIR / "validator.py"), str(WORK_DIR / "data/puzzles.csv"), str(WORK_DIR / "submissions/santa_best.csv")],
    check=True,
)

print("\n=== 4. Running NVIDIA CUDA GPU 33.5M-Slot Full-S2 MITM Sweep + Hybrid Epoch ===", flush=True)
sys.path.insert(0, str(WORK_DIR))
from colab.colab_orchestrator import ColabHybridOrchestrator  # noqa: E402

orch = ColabHybridOrchestrator(WORK_DIR, OUT_DIR)
print(f"Start score: {orch.total_score():,}", flush=True)

# Full GPU Sweep across all non-trivial puzzles (len 20..280)
gain_gpu = orch.run_cuda_mitm_sweep(min_len=20, max_len=280, secs_per_puzzle=2.0, seed=2026112901)
print(f"\n[CUDA GPU Sweep Complete] Gain = -{gain_gpu} | Score = {orch.total_score():,}", flush=True)

# 1 Hybrid Epoch (Earthquake + HiGHS Steiner MILP + SuperWalk + GPU Re-sweep)
gain_ep = orch.run_hybrid_epoch(epoch=1, sw_secs=20.0, eq_mutants=4)
print(f"\n[Hybrid Epoch 1 Complete] Gain = -{gain_ep} | Final Score = {orch.total_score():,}", flush=True)

best_src = WORK_DIR / "submissions" / "santa_best.csv"
shutil.copy2(best_src, OUT_DIR / "santa_best.csv")
shutil.copy2(best_src, OUT_DIR / "submission.csv")

print("\n=== 5. Final Official Referee Verification ===", flush=True)
subprocess.run(
    [sys.executable, str(WORK_DIR / "validator.py"), str(WORK_DIR / "data/puzzles.csv"), str(OUT_DIR / "submission.csv")],
    check=True,
)
print("ALL DONE!", flush=True)
