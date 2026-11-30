# Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
# Proprietary and Confidential — See /LICENSE for terms.
"""10-Core Multi-Trajectory Independent-Basin Crystallizer + Exact HiGHS Steiner MILP Recombiner.

Breaks frozen local-optimum DAG canyons by:
  1. Generating diverse fresh multi-target backbones via high-width Rudolph (varied HEAD, ALPHA, PROD_K, SMALL_BITS)
  2. Independently crystallizing each fresh backbone in its OWN basin via fixed SuperWalk (`Esub` independent descent)
  3. Solving the Global Exact Cycle-Free Minimum Steiner Hypergraph (HiGHS MILP) over the UNION of
     `santa_best.csv` + all crystallized independent basins to cherry-pick optimal sub-backbones across canyons!
  4. Atomically updating `submissions/santa_best.csv` ONLY after 100% exact `validator.validate_program()` verification.

Usage:
  python3 santa_engine/multi_basin_crystallizer.py [lo_len] [hi_len] [max_puzzles] [n_trajs] [sw_secs_per_traj] [seed]
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

csv.field_size_limit(1 << 28)

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from validator import Puzzle, load_puzzles, validate_program  # noqa: E402
from colab.colab_orchestrator import extract_values, solve_steiner_milp, to_pfmt_block  # noqa: E402
from santa_engine.run_superwalk import parse_superwalk_stdout, save_best  # noqa: E402

# Diverse Rudolph backbone generator arms (WIDTH, ALPHA, N_DONE, N_RECENT, SMALL_BITS, SMALL_N, HEAD, RR, PAIR, PROD_K, GROW, SLACK)
RUDOLPH_ARMS = [
    (48, 0.18, 72, 96, 17, 48, 4, 3, 3, 4, 5, 2),
    (48, 0.15, 64, 88, 16, 44, 0, 3, 3, 4, 5, 2),
    (48, 0.21, 80, 108, 18, 52, 2, 3, 3, 4, 5, 2),
    (40, 0.17, 68, 92, 15, 40, 6, 3, 3, 5, 5, 2),
    (40, 0.19, 60, 84, 18, 48, 3, 3, 3, 3, 5, 2),
    (56, 0.16, 76, 100, 17, 48, 1, 3, 3, 4, 5, 2),
]


def run_rudolph_arm(rudolph_bin: pathlib.Path, arm: tuple, puzzle: Puzzle) -> list[list] | None:
    line = " ".join(
        map(
            str,
            (
                puzzle.id,
                puzzle.value_limit,
                len(puzzle.starting_values),
                len(puzzle.targets),
                *puzzle.starting_values,
                *sorted(puzzle.targets),
            ),
        )
    )
    proc = subprocess.run(
        [str(rudolph_bin), *map(str, arm)],
        input=line + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out = proc.stdout.strip()
    if " " not in out:
        return None
    _, js = out.split(" ", 1)
    vr = validate_program(puzzle, js)
    if not vr.valid:
        return None
    return json.loads(js)


def main() -> None:
    lo_len = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    hi_len = int(sys.argv[2]) if len(sys.argv) > 2 else 260
    max_puzzles = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    n_trajs = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    sw_secs = float(sys.argv[5]) if len(sys.argv) > 5 else 15.0
    base_seed = int(sys.argv[6]) if len(sys.argv) > 6 else 2026112801

    rudolph_bin = ROOT / "cpp_engines" / "rudolph_bin"
    sw_bin = ROOT / "santa_engine" / "superwalk_bin"
    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    best_csv = ROOT / "submissions" / "santa_best.csv"

    best: dict[str, tuple[int, str, list[list]]] = {}
    for row in csv.DictReader(best_csv.open("r", encoding="utf-8")):
        pid = row["id"]
        vr = validate_program(puzzles[pid], row["program"])
        assert vr.valid, f"Invalid baseline on {pid}"
        best[pid] = (vr.length, row["program"], json.loads(row["program"]))

    start_total = sum(v[0] for v in best.values())
    targets = [p for p in puzzles.values() if lo_len <= best[p.id][0] <= hi_len]
    # Prioritize medium-high puzzles where backbone variance is highest
    targets.sort(key=lambda p: best[p.id][0], reverse=True)
    targets = targets[:max_puzzles]

    arms = [RUDOLPH_ARMS[(base_seed + k) % len(RUDOLPH_ARMS)] for k in range(n_trajs)]
    ncores = os.cpu_count() or 10
    print(
        f"[MultiBasin] Start score = {start_total:,} | {len(targets)} puzzles "
        f"(len in [{lo_len}, {hi_len}]) x {n_trajs} fresh basins x {sw_secs:.1f}s SuperWalk + Steiner MILP on {ncores} cores...",
        flush=True,
    )

    lock = threading.Lock()
    improved = 0
    saved = 0
    done_cnt = 0
    t0 = time.time()

    def process_puzzle(idx_p: tuple[int, Puzzle]) -> None:
        nonlocal improved, saved, done_cnt
        idx, p = idx_p
        with lock:
            cur_len, _, cur_prog = best[p.id]

        # Stage 1: Generate fresh distinct Rudolph backbones
        fresh_vsets: list[list[int]] = []
        seen_sigs: set[frozenset[int]] = {frozenset(extract_values(p, cur_prog))}
        for arm in arms:
            cand = run_rudolph_arm(rudolph_bin, arm, p)
            if cand is None:
                continue
            vs = list(dict.fromkeys(extract_values(p, cand)))
            sig = frozenset(vs)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                fresh_vsets.append(vs)

        # Stage 2: Independently crystallize each fresh basin via fixed SuperWalk (`Esub`), dumping minV!
        annealed_pools: list[list[int]] = [list(dict.fromkeys(extract_values(p, cur_prog)))]
        best_cand: list[list] | None = None
        if fresh_vsets:
            with tempfile.TemporaryDirectory() as td:
                sf = pathlib.Path(td) / "seeds.txt"
                dm = pathlib.Path(td) / "minv.txt"
                with sf.open("w", encoding="utf-8") as f:
                    for vs in fresh_vsets:
                        f.write(f"V {p.id} {cur_len} {len(vs)} {len(vs) - cur_len} {len(vs)} " + " ".join(map(str, vs)) + "\n")
                total_sw_secs = sw_secs * len(fresh_vsets)
                proc = subprocess.run(
                    [
                        str(sw_bin),
                        "--time",
                        f"{total_sw_secs:.1f}",
                        "--seed",
                        str(base_seed + idx * 10007),
                        "--T",
                        "0.30",
                        "--cap",
                        "4",
                        "--rb",
                        "0.58",
                        "--pair",
                        "0.22",
                        "--seed-sets",
                        str(sf),
                        "--dump-minv",
                        str(dm),
                    ],
                    input=to_pfmt_block(p, cur_prog),
                    text=True,
                    capture_output=True,
                    check=True,
                )
                best_cand = parse_superwalk_stdout(proc.stdout)
                if dm.exists():
                    for ln in dm.read_text().splitlines():
                        pts = ln.split()
                        if len(pts) >= 6 and pts[0] == "V":
                            annealed_pools.append([int(x) for x in pts[6:]])
                annealed_pools.extend(fresh_vsets)

        # Check direct independent-basin win
        with lock:
            if best_cand is not None:
                js = json.dumps(best_cand, separators=(",", ":"))
                vr = validate_program(p, js)
                if vr.valid and vr.length < best[p.id][0]:
                    diff = best[p.id][0] - vr.length
                    old_l = best[p.id][0]
                    best[p.id] = (vr.length, js, best_cand)
                    cur_len = vr.length
                    cur_prog = best_cand
                    improved += 1
                    saved += diff
                    save_best(best_csv, puzzles, best)
                    print(
                        f"  *** [BASIN DIRECT WIN] {p.id}: {old_l} -> {vr.length} (-{diff}) "
                        f"| NEW SCORE = {sum(v[0] for v in best.values()):,} ***",
                        flush=True,
                    )

        # Stage 3: Global Exact HiGHS Steiner MILP across UNION of santa_best + fresh/annealed basins!
        if len(annealed_pools) >= 2:
            m_prog, m_vals = solve_steiner_milp(p, annealed_pools, cur_len, time_limit=3.0)
            if m_prog is not None:
                with lock:
                    js = json.dumps(m_prog, separators=(",", ":"))
                    vr = validate_program(p, js)
                    if vr.valid and vr.length < best[p.id][0]:
                        diff = best[p.id][0] - vr.length
                        old_l = best[p.id][0]
                        best[p.id] = (vr.length, js, m_prog)
                        improved += 1
                        saved += diff
                        save_best(best_csv, puzzles, best)
                        print(
                            f"  *** [BASIN+MILP WIN] {p.id}: {old_l} -> {vr.length} (-{diff}) "
                            f"| NEW SCORE = {sum(v[0] for v in best.values()):,} ***",
                            flush=True,
                        )

        with lock:
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(targets):
                print(
                    f"  [Progress {done_cnt}/{len(targets)} | {time.time() - t0:.1f}s] "
                    f"wins={improved} (-{saved}) | score={sum(v[0] for v in best.values()):,}",
                    flush=True,
                )

    with ThreadPoolExecutor(ncores) as ex:
        list(ex.map(process_puzzle, enumerate(targets)))

    end_total = sum(v[0] for v in best.values())
    print(
        f"[MultiBasin Done in {time.time() - t0:.1f}s] {start_total:,} -> {end_total:,} "
        f"(improved {improved} puzzles, -{saved} steps)",
        flush=True,
    )


if __name__ == "__main__":
    main()
