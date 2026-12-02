# Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
# Proprietary and Confidential — See /LICENSE for terms.
"""Builds the self-configuring Google Colab GPU .ipynb notebook, stamps proprietary headers, and packages santa2026_colab_bundle.zip."""

from __future__ import annotations

import json
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "colab"
COLAB_DIR.mkdir(parents=True, exist_ok=True)


def stamp_proprietary_headers() -> int:
    cpp_hdr = (
        "// Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.\n"
        "// Proprietary and Confidential — See /LICENSE for terms.\n"
    )
    py_hdr = (
        "# Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.\n"
        "# Proprietary and Confidential — See /LICENSE for terms.\n"
    )
    stamped = 0
    for p in sorted((ROOT / "santa_engine").iterdir()):
        if p.suffix in {".cpp", ".cu"}:
            txt = p.read_text(encoding="utf-8")
            if "Copyright (c) 2026 Md Shoaib Khan" not in txt:
                p.write_text(cpp_hdr + txt, encoding="utf-8")
                stamped += 1
        elif p.suffix == ".py":
            txt = p.read_text(encoding="utf-8")
            if "Copyright (c) 2026 Md Shoaib Khan" not in txt:
                p.write_text(py_hdr + txt, encoding="utf-8")
                stamped += 1
    return stamped


def md_cell(lines: list[str]) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln if ln.endswith("\n") else ln + "\n" for ln in lines],
    }


def code_cell(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln if ln.endswith("\n") else ln + "\n" for ln in lines],
    }


def build_notebook() -> pathlib.Path:
    cells = [
        md_cell([
            "# Santa 2026 — Hybrid NVIDIA CUDA GPU + Multi-Core C++20 + HiGHS MILP Optimizer",
            "**Proprietary & Confidential — Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.**",
            "",
            "### কি কি আছে এই Google Colab GPU পাইপলাইনে?",
            "1. **CUDA GPU Massive `Full-S2` Meet-in-the-Middle Engine (`cuda_mitm_engine.cu`):** NVIDIA GPU (T4 / L4 / A100)-এর VRAM-এ **৩৩.৫ মিলিয়ন স্লটের 64-bit লক-ফ্রি হ্যাশ টেবিল** তৈরি করে সব `S0 + S1 + Full-S2` মান রাখে এবং মিলিয়ন থ্রেডে **Wide-Quotient MitM** ও **Large-Offset `S1`-Remainder Exact Division** চালায় (যা সাধারণ CPU বিম সার্চ দেখতে পায় না)।",
            "2. **Multi-Core C++20 Hypergraph & 48-Register Engines (`superwalk.cpp`, `genesis_backbone.cpp`, `beam_lns.cpp`, `warm_splice_rescue.cpp`):** ২৩১টি ৪৮-রেজিস্টার লকড পাজল এবং `50–170` ধাপের সুইট-স্পট পাজল সমান্তরালে অপ্টিমাইজ করে।",
            "3. **Exact Cycle-Free HiGHS Steiner MILP (`scipy.optimize.milp`):** `Earthquake` মিউট্যান্ট লিনিয়েজ ও বর্তমান সেরা ভ্যালু-সেটের ইউনিয়ন থেকে গাণিতিকভাবে সর্বনিম্ন সাব-ড্যাগ বের করে।",
            "4. **Google Drive Auto-Checkpoint & Official Referee Verification:** প্রতি ১ ধাপ স্কোর কমার সাথে সাথেই অফিশিয়াল `validator.py` দিয়ে ১০০% যাচাই করে আপনার Google Drive-এ অটো-সেভ করে (`MyDrive/Santa2026_Pro/santa_best_colab.csv`)।",
            "",
            "---",
            "### চালানোর নিয়ম (৩টি সহজ ধাপ):",
            "1. উপরে মেনু থেকে নিশ্চিত করুন **`Runtime -> Change runtime type -> Hardware accelerator: GPU (T4 / L4 / A100)`** সিলেক্ট করা আছে।",
            "2. **`Runtime -> Run all`** ক্লিক করুন।",
            "3. **Cell 2** চালু হলে `santa2026_colab_bundle.zip` ফাইলটি সিলেক্ট করে আপলোড দিন (অথবা আগে থেকেই আপনার Google Drive-এর `MyDrive/Santa2026_Pro/` ফোল্ডারে রেখে দিলে আর কখনোই আপলোড দিতে হবে না!)।",
        ]),
        code_cell([
            "# @title 1. GPU (CUDA) ও CPU হার্ডওয়্যার চেক এবং প্যাকেজ সেটআপ",
            "import os, subprocess, sys",
            "",
            "print('=== CPU Threads ===')",
            "print(f'Detected vCPUs: {os.cpu_count()}')",
            "",
            "print('\\n=== NVIDIA GPU & CUDA Check ===')",
            "gpu_check = subprocess.run(['nvidia-smi'], text=True, capture_output=True)",
            "if gpu_check.returncode == 0:",
            "    print(gpu_check.stdout)",
            "else:",
            "    print('WARNING: কোনো NVIDIA GPU পাওয়া যায়নি! সেরা গতির জন্য Runtime -> Change runtime type -> T4/L4/A100 GPU সিলেক্ট করুন।')",
            "",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'scipy', 'numpy', 'kaggle'], check=True)",
            "import scipy, numpy",
            "print(f'Ready! numpy={numpy.__version__}, scipy={scipy.__version__} (HiGHS MILP active)')",
        ]),
        code_cell([
            "# @title 2. Google Drive অটো-চেকপয়েন্ট মাউন্ট ও `santa2026_colab_bundle.zip` লোড",
            "import pathlib, shutil, zipfile, subprocess, sys",
            "",
            "USE_GOOGLE_DRIVE = True  # @param {type:'boolean'}",
            "WORK_DIR = pathlib.Path('/content/santa2026_work')",
            "WORK_DIR.mkdir(parents=True, exist_ok=True)",
            "CHECKPOINT_DIR = pathlib.Path('/content/santa2026_checkpoints')",
            "",
            "if USE_GOOGLE_DRIVE:",
            "    try:",
            "        from google.colab import drive",
            "        drive.mount('/content/drive')",
            "        CHECKPOINT_DIR = pathlib.Path('/content/drive/MyDrive/Santa2026_Pro')",
            "        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)",
            "        print(f'Google Drive চেকপয়েন্ট সক্রিয়: {CHECKPOINT_DIR}')",
            "    except Exception as e:",
            "        print(f'Drive mount skipped ({e}); using local checkpoint dir: {CHECKPOINT_DIR}')",
            "CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)",
            "",
            "bundle_candidates = [",
            "    pathlib.Path('/content/santa2026_colab_bundle.zip'),",
            "    CHECKPOINT_DIR / 'santa2026_colab_bundle.zip',",
            "    pathlib.Path('/content/drive/MyDrive/santa2026_colab_bundle.zip'),",
            "]",
            "bundle_path = next((p for p in bundle_candidates if p.exists()), None)",
            "",
            "if bundle_path is None and not (WORK_DIR / 'data' / 'puzzles.csv').exists():",
            "    from google.colab import files",
            "    print('অনুগ্রহ করে আপনার ম্যাক থেকে `santa2026_colab_bundle.zip` ফাইলটি আপলোড করুন:')",
            "    uploaded = files.upload()",
            "    for fname in uploaded:",
            "        if fname.endswith('.zip'):",
            "            bundle_path = pathlib.Path('/content') / fname",
            "            shutil.copy2(bundle_path, CHECKPOINT_DIR / 'santa2026_colab_bundle.zip')",
            "            print(f'বান্ডেলটি ভবিষ্যতের জন্য Google Drive-এও সেভ করা হয়েছে: {CHECKPOINT_DIR / \"santa2026_colab_bundle.zip\"}')",
            "            break",
            "",
            "if bundle_path is not None and not (WORK_DIR / 'data' / 'puzzles.csv').exists():",
            "    with zipfile.ZipFile(bundle_path, 'r') as zf:",
            "        zf.extractall(WORK_DIR)",
            "    print(f'Extracted bundle into {WORK_DIR}')",
            "",
            "# পূর্বে Google Drive-এ আরও কম স্কোরের চেকপয়েন্ট থাকলে সেটি অটো-রিজিউম করবে",
            "sys.path.insert(0, str(WORK_DIR))",
            "chk = subprocess.run([sys.executable, str(WORK_DIR / 'validator.py'), str(WORK_DIR / 'data' / 'puzzles.csv'), str(WORK_DIR / 'submissions' / 'santa_best.csv')], text=True, capture_output=True, check=True)",
            "print('Baseline verification:', chk.stdout.strip())",
        ]),
        code_cell([
            "# @title 3. CUDA GPU (`nvcc -O3`) এবং C++20 মাল্টি-কোর ইঞ্জিন কম্পাইল",
            "import pathlib, subprocess",
            "",
            "SE = WORK_DIR / 'santa_engine'",
            "",
            "# Detect GPU compute capability automatically (e.g. 7.5 -> sm_75 for T4, 8.9 -> sm_89 for L4, 8.0 -> sm_80 for A100)",
            "nvcc_ok = subprocess.run(['which', 'nvcc'], capture_output=True).returncode == 0",
            "gpu_cap = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True, capture_output=True)",
            "if nvcc_ok and gpu_cap.returncode == 0 and gpu_cap.stdout.strip():",
            "    cap_str = gpu_cap.stdout.strip().splitlines()[0].replace('.', '')",
            "    arch_flag = f'-arch=sm_{cap_str}'",
            "    cmd_cuda = ['nvcc', '-O3', '-std=c++17', '--use_fast_math', arch_flag, str(SE / 'cuda_mitm_engine.cu'), '-o', str(SE / 'cuda_mitm_bin')]",
            "    print('Compiling CUDA GPU kernel with:', ' '.join(cmd_cuda))",
            "    subprocess.run(cmd_cuda, check=True)",
            "else:",
            "    print('No GPU active — compiling cuda_mitm_engine.cu in multi-core CPU host fallback mode...')",
            "    subprocess.run(['g++', '-O3', '-std=c++17', '-march=native', '-pthread', '-x', 'c++', str(SE / 'cuda_mitm_engine.cu'), '-o', str(SE / 'cuda_mitm_bin')], check=True)",
            "",
            "for src_name, bin_name in [",
            "    ('superwalk.cpp', 'superwalk_bin'),",
            "    ('beam_lns.cpp', 'beam_lns_bin'),",
            "    ('genesis_backbone.cpp', 'genesis_backbone_bin'),",
            "    ('warm_splice_rescue.cpp', 'warm_splice_rescue_bin'),",
            "]:",
            "    cmd = ['g++', '-O3', '-std=c++20', '-march=native', '-pthread', str(SE / src_name), '-o', str(SE / bin_name)]",
            "    print(f'Compiling {src_name} -> {bin_name} ...')",
            "    subprocess.run(cmd, check=True)",
            "",
            "print('\\nAll 5 CUDA + C++20 optimization binaries compiled successfully!')",
        ]),
        code_cell([
            "# @title 4. Phase 1 — সব ১,০০০ পাজলে CUDA GPU 33.5M-Slot `Full-S2` ও Large-Remainder MitM সুইপ",
            "import sys",
            "if str(WORK_DIR) not in sys.path:",
            "    sys.path.insert(0, str(WORK_DIR))",
            "from colab.colab_orchestrator import ColabHybridOptimizer",
            "",
            "GPU_SECONDS_PER_PUZZLE = 2.5  # @param {type:'number'}",
            "opt = ColabHybridOptimizer(WORK_DIR, CHECKPOINT_DIR)",
            "print(f'Starting verified score (resumed from best checkpoint): {opt.total_score():,}')",
            "",
            "saved_phase1 = opt.run_cuda_mitm_sweep(min_len=18, max_len=300, secs_per_puzzle=GPU_SECONDS_PER_PUZZLE, seed=20260901)",
            "print(f'\\nPhase 1 complete! Steps saved = {saved_phase1} | Current Verified Score = {opt.total_score():,}')",
        ]),
        code_cell([
            "# @title 5. Phase 2 — দীর্ঘমেয়াদী Continuous Hybrid GPU + Earthquake + HiGHS MILP + SuperWalk গ্রাইন্ডার",
            "import time",
            "",
            "MAX_RUN_HOURS = 11.0  # @param {type:'number'}",
            "SUPERWALK_SECONDS_PER_PUZZLE = 40.0  # @param {type:'number'}",
            "EARTHQUAKE_MUTANTS_PER_PUZZLE = 6  # @param {type:'integer'}",
            "",
            "deadline = time.time() + MAX_RUN_HOURS * 3600.0",
            "epoch = 1",
            "while time.time() < deadline:",
            "    t_ep = time.time()",
            "    gained = opt.run_hybrid_epoch(epoch=epoch, sw_secs=SUPERWALK_SECONDS_PER_PUZZLE, eq_mutants=EARTHQUAKE_MUTANTS_PER_PUZZLE)",
            "    rem_hrs = max(0.0, (deadline - time.time()) / 3600.0)",
            "    print(",
            "        f'\\n=== [Epoch {epoch} Summary | {(time.time() - t_ep)/60:.1f} min] '",
            "        f'Epoch Saved = {gained} | VERIFIED SCORE = {opt.total_score():,} | Remaining = {rem_hrs:.2f}h ==='",
            "    )",
            "    epoch += 1",
        ]),
        code_cell([
            "# @title 6. চূড়ান্ত Kaggle রেফারি ভেরিফিকেশন ও সেরা CSV ডাউনলোড",
            "import subprocess, sys",
            "",
            "final_csv = WORK_DIR / 'submissions' / 'santa_best.csv'",
            "res = subprocess.run([sys.executable, str(WORK_DIR / 'validator.py'), str(WORK_DIR / 'data' / 'puzzles.csv'), str(final_csv)], text=True, capture_output=True, check=True)",
            "print(res.stdout)",
            "print(f'File size: {final_csv.stat().st_size:,} bytes')",
            "if CHECKPOINT_DIR.exists():",
            "    print(f'Also backed up on Google Drive at: {CHECKPOINT_DIR / \"santa_best_colab.csv\"}')",
            "",
            "try:",
            "    from google.colab import files",
            "    files.download(str(final_csv))",
            "except Exception as e:",
            "    print(f'Download trigger note: {e}')",
        ]),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "Santa_2026_CUDA_GPU_Ultra_Optimizer.ipynb",
                "provenance": [],
                "gpuType": "T4",
            },
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "cells": cells,
    }

    out_ipynb = COLAB_DIR / "santa2026_colab_gpu_ultra.ipynb"
    out_ipynb.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_ipynb


def build_bundle_zip() -> pathlib.Path:
    out_zip = COLAB_DIR / "santa2026_colab_bundle.zip"
    rel_files = [
        "LICENSE",
        "validator.py",
        "solver.py",
        "test_santa2026.py",
        "data/puzzles.csv",
        "submissions/santa_best.csv",
        "colab/colab_orchestrator.py",
        "santa_engine/cuda_mitm_engine.cu",
        "santa_engine/superwalk.cpp",
        "santa_engine/beam_lns.cpp",
        "santa_engine/genesis_backbone.cpp",
        "santa_engine/warm_splice_rescue.cpp",
        "santa_engine/discovered_smaller_vsets.txt",
    ]
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in rel_files:
            full = ROOT / rel
            if full.exists():
                zf.write(full, arcname=rel)
    return out_zip


def main() -> None:
    stamped = stamp_proprietary_headers()
    ipynb_path = build_notebook()
    zip_path = build_bundle_zip()
    print(f"Stamped proprietary headers on {stamped} files.")
    print(f"Notebook written: {ipynb_path} ({ipynb_path.stat().st_size:,} bytes)")
    print(f"Bundle written:   {zip_path} ({zip_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
