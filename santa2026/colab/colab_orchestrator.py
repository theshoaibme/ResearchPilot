# Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
# Proprietary and Confidential — See /LICENSE for terms.
"""Google Colab Hybrid CUDA-GPU + Multi-Core CPU + HiGHS MILP Continuous Optimizer for Santa 2026."""

from __future__ import annotations

import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

csv.field_size_limit(1 << 28)

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validator import Puzzle, load_puzzles, validate_program  # noqa: E402


def to_pfmt_block(puzzle: Puzzle, prog: list[list]) -> str:
    lines = [
        f"P {puzzle.id} {len(puzzle.starting_values)} "
        + " ".join(map(str, puzzle.starting_values))
        + f" {len(puzzle.targets)} "
        + " ".join(map(str, puzzle.targets))
        + f" {puzzle.value_limit} {puzzle.registers} {len(prog)}"
    ]
    for op, a, b, d in prog:
        lines.append(f"{op} {a} {b} {d}")
    return "\n".join(lines) + "\n"


def parse_engine_stdout(stdout: str) -> list[list] | None:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    idx = 0
    best_prog: list[list] | None = None
    while idx < len(lines):
        parts = lines[idx].split()
        if parts[0] == "R" and len(parts) >= 4:
            n_ins = int(parts[3])
            ins_list = []
            for k in range(idx + 1, min(idx + 1 + n_ins, len(lines))):
                ip = lines[k].split()
                if len(ip) == 4:
                    ins_list.append([ip[0], int(ip[1]), int(ip[2]), int(ip[3])])
            if len(ins_list) == n_ins:
                best_prog = ins_list
            idx += 1 + n_ins
        else:
            idx += 1
    return best_prog


def extract_values(puzzle: Puzzle, prog: list[list]) -> list[int]:
    regs: list[int | None] = [None] * puzzle.registers
    for i, v in enumerate(puzzle.starting_values):
        regs[i] = v
    out: list[int] = []
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        assert a is not None and b is not None
        r = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = r
        out.append(r)
    return out


def find_cycles(chosen: dict[int, tuple[str, int, int]], starts: set[int]) -> list[list[int]]:
    state: dict[int, int] = {}
    parent: dict[int, int] = {}
    cycles: list[list[int]] = []
    for root in chosen:
        if state.get(root, 0) != 0:
            continue
        stack: list[tuple[int, int]] = [(root, 0)]
        while stack:
            u, stage = stack.pop()
            if stage == 0:
                state[u] = 1
                stack.append((u, 1))
                _, a, b = chosen[u]
                for w in (a, b):
                    if w in starts or w not in chosen:
                        continue
                    st = state.get(w, 0)
                    if st == 0:
                        parent[w] = u
                        stack.append((w, 0))
                    elif st == 1:
                        cyc = [u]
                        cur = u
                        while cur != w and cur in parent:
                            cur = parent[cur]
                            cyc.append(cur)
                        if cur == w:
                            cycles.append(cyc)
            else:
                state[u] = 2
    return cycles


def quick_schedule_dag(puzzle: Puzzle, chosen: dict[int, tuple[str, int, int]]) -> list[list] | None:
    starts = set(puzzle.starting_values)
    keep: dict[int, tuple[str, int, int]] = {}
    stk = [t for t in puzzle.targets if t not in starts]
    while stk:
        v = stk.pop()
        if v in starts or v in keep:
            continue
        rec = chosen[v]
        keep[v] = rec
        if rec[1] not in starts:
            stk.append(rec[1])
        if rec[2] not in starts:
            stk.append(rec[2])

    rng = np.random.default_rng(2026)
    nodes = list(keep.keys())
    for attempt in range(28):
        use_cnt: dict[int, int] = {}
        for _, (_, a, b) in keep.items():
            use_cnt[a] = use_cnt.get(a, 0) + 1
            if b != a:
                use_cnt[b] = use_cnt.get(b, 0) + 1
        done = set(starts)
        rem = set(nodes)
        order: list[int] = []
        noise = {v: float(rng.random()) for v in nodes}
        ok = True
        while rem:
            ready = [v for v in rem if keep[v][1] in done and keep[v][2] in done]
            if not ready:
                ok = False
                break
            best_v = min(
                ready,
                key=lambda v: (
                    (1 if use_cnt.get(v, 0) > 0 else 0)
                    - (1 if keep[v][1] not in starts and use_cnt.get(keep[v][1], 0) == 1 else 0)
                    - (
                        1
                        if keep[v][2] != keep[v][1]
                        and keep[v][2] not in starts
                        and use_cnt.get(keep[v][2], 0) == 1
                        else 0
                    ),
                    float(v) if attempt == 0 else noise[v],
                ),
            )
            rem.remove(best_v)
            done.add(best_v)
            order.append(best_v)
            _, a, b = keep[best_v]
            use_cnt[a] = use_cnt.get(a, 1) - 1
            if b != a:
                use_cnt[b] = use_cnt.get(b, 1) - 1
        if not ok:
            continue

        all_vals = list(puzzle.starting_values) + order
        pos = {v: i for i, v in enumerate(all_vals)}
        ns = len(puzzle.starting_values)
        n = len(all_vals)
        last = [-1] * n
        for k in range(ns, n):
            _, a, b = keep[all_vals[k]]
            last[pos[a]] = max(last[pos[a]], k)
            last[pos[b]] = max(last[pos[b]], k)
        reg_of = [-1] * n
        holder = [-1] * puzzle.registers
        for i in range(ns):
            reg_of[i] = i
            if last[i] >= ns:
                holder[i] = i
        prog = []
        spill = False
        for k in range(ns, n):
            op, a, b = keep[all_vals[k]]
            ia, ib = pos[a], pos[b]
            ra, rb = reg_of[ia], reg_of[ib]
            if last[ia] <= k and ra >= 0:
                holder[ra] = -1
            if last[ib] <= k and rb >= 0:
                holder[rb] = -1
            rd = next((r for r in range(puzzle.registers) if holder[r] == -1), -1)
            if rd < 0:
                spill = True
                break
            reg_of[k] = rd
            if last[k] > k:
                holder[rd] = k
            prog.append([op, ra, rb, rd])
        if not spill:
            js = json.dumps(prog, separators=(",", ":"))
            if validate_program(puzzle, js).valid:
                return prog
    return None


def solve_steiner_milp(puzzle: Puzzle, vsets: list[list[int]], best_len: int, time_limit: float = 3.0) -> tuple[list[list] | None, list[int] | None]:
    starts = set(puzzle.starting_values)
    pool_set = set(starts)
    freq: dict[int, int] = {}
    for vs in vsets:
        for v in set(vs) - starts:
            freq[v] = freq.get(v, 0) + 1
        pool_set.update(vs)
    non_starts = sorted(pool_set - starts)
    if len(non_starts) <= best_len:
        return None, None
    if len(non_starts) > 950:
        non_starts = sorted(
            sorted(non_starts, key=lambda v: (1 if v in puzzle.targets else 0, freq.get(v, 0)), reverse=True)[:950]
        )
        pool_set = starts | set(non_starts)
    pool = sorted(pool_set)
    lim = puzzle.value_limit
    recs: dict[int, list[tuple[str, int, int]]] = {v: [] for v in non_starts}
    for i, a in enumerate(pool):
        for j in range(i, len(pool)):
            b = pool[j]
            if a + b <= lim and (a + b) in recs:
                recs[a + b].append(("+", a, b))
            if a * b <= lim and (a * b) in recs:
                recs[a * b].append(("*", a, b))
            if b > a and (b - a) in recs:
                recs[b - a].append(("-", b, a))
            if a != 0 and b % a == 0 and (b // a) in recs:
                recs[b // a].append(("/", b, a))

    non_starts = [v for v in non_starts if recs[v]]
    v_idx = {v: i for i, v in enumerate(non_starts)}
    nv = len(non_starts)
    all_recipes: list[tuple[int, str, int, int]] = []
    val_rids: dict[int, list[int]] = {v: [] for v in non_starts}
    for v in non_starts:
        rv = sorted(
            recs[v],
            key=lambda r: (2 if r[1] in starts else 0) + (2 if r[2] in starts else 0) + freq.get(r[1], 0) + freq.get(r[2], 0),
            reverse=True,
        )
        for op, a, b in rv[:35]:
            if a == v or b == v:
                continue
            if (a not in starts and a not in v_idx) or (b not in starts and b not in v_idx):
                continue
            rid = len(all_recipes)
            all_recipes.append((v, op, a, b))
            val_rids[v].append(rid)

    nr = len(all_recipes)
    n_vars = nv + nr
    c = np.zeros(n_vars, dtype=float)
    c[:nv] = 1.0
    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    for t in puzzle.targets:
        if t not in starts:
            if t not in v_idx or not val_rids[t]:
                return None, None
            lb[v_idx[t]] = 1.0

    rows: list[tuple[list[int], list[float], float]] = []
    for v in non_starts:
        rids = val_rids[v]
        if not rids:
            ub[v_idx[v]] = 0.0
            continue
        rows.append(([v_idx[v]] + [nv + r for r in rids], [1.0] + [-1.0] * len(rids), 0.0))
    for rid, (_, _, a, b) in enumerate(all_recipes):
        if a not in starts:
            rows.append(([nv + rid, v_idx[a]], [1.0, -1.0], 0.0))
        if b != a and b not in starts:
            rows.append(([nv + rid, v_idx[b]], [1.0, -1.0], 0.0))
    rows.append((list(range(nv)), [1.0] * nv, float(best_len - 1)))
    integ = np.ones(n_vars, dtype=int)

    for _ in range(8):
        mat = lil_matrix((len(rows), n_vars), dtype=float)
        ub_c = np.empty(len(rows), dtype=float)
        for ri, (cols, vals, rhs) in enumerate(rows):
            mat.rows[ri] = cols
            mat.data[ri] = vals
            ub_c[ri] = rhs
        res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(mat.tocsc(), -np.inf, ub_c), options={"time_limit": time_limit})
        if not res.success or res.x is None:
            return None, None
        active = [non_starts[i] for i in range(nv) if res.x[i] > 0.5]
        if len(active) >= best_len:
            return None, None
        chosen: dict[int, tuple[str, int, int]] = {}
        chosen_rid: dict[int, int] = {}
        for v in active:
            for rid in val_rids[v]:
                if res.x[nv + rid] > 0.5:
                    _, op, a, b = all_recipes[rid]
                    chosen[v] = (op, a, b)
                    chosen_rid[v] = rid
                    break
        cycs = find_cycles(chosen, starts)
        if not cycs:
            return quick_schedule_dag(puzzle, chosen), active
        for cyc in cycs:
            rids = [nv + chosen_rid[u] for u in cyc if u in chosen_rid]
            if rids:
                rows.append((rids, [1.0] * len(rids), float(len(rids) - 1)))
    return None, None


class ColabHybridOptimizer:
    def __init__(self, work_dir: pathlib.Path, checkpoint_dir: pathlib.Path | None = None) -> None:
        self.work_dir = work_dir
        self.checkpoint_dir = checkpoint_dir
        self.puzzles = load_puzzles(work_dir / "data" / "puzzles.csv")
        self.best_csv = work_dir / "submissions" / "santa_best.csv"
        self.cuda_bin = work_dir / "santa_engine" / "cuda_mitm_bin"
        self.sw_bin = work_dir / "santa_engine" / "superwalk_bin"
        self.beam_bin = work_dir / "santa_engine" / "beam_lns_bin"
        self.gen_bin = work_dir / "santa_engine" / "genesis_backbone_bin"
        self.ws_bin = work_dir / "santa_engine" / "warm_splice_rescue_bin"
        self.lock = threading.Lock()
        self.best: dict[str, tuple[int, str, list[list]]] = {}
        self.unsched_bank: dict[str, list[list[int]]] = {}

        # Load best from Drive checkpoint if strictly better!
        cand_csvs = [self.best_csv]
        if checkpoint_dir is not None and (checkpoint_dir / "santa_best_colab.csv").exists():
            cand_csvs.append(checkpoint_dir / "santa_best_colab.csv")

        maps = [
            {r["id"]: r["program"] for r in csv.DictReader(cp.open("r", encoding="utf-8"))}
            for cp in cand_csvs
            if cp.exists()
        ]
        for pid, p in self.puzzles.items():
            for m in maps:
                if pid in m:
                    vr = validate_program(p, m[pid])
                    if vr.valid and (pid not in self.best or vr.length < self.best[pid][0]):
                        self.best[pid] = (vr.length, m[pid], json.loads(m[pid]))
        assert len(self.best) == 1000, f"Expected 1000 valid puzzles, got {len(self.best)}"

        disc_txt = work_dir / "santa_engine" / "discovered_smaller_vsets.txt"
        if disc_txt.exists():
            for ln in disc_txt.read_text().splitlines():
                pts = ln.split()
                if len(pts) >= 6 and pts[0] == "V":
                    pid = pts[1]
                    vs = [int(x) for x in pts[6:]]
                    if pid in self.best and len(vs) < self.best[pid][0]:
                        self.unsched_bank.setdefault(pid, []).append(vs)

        self._persist()

    def total_score(self) -> int:
        return sum(v[0] for v in self.best.values())

    def _persist(self) -> None:
        tmp = self.best_csv.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in self.puzzles:
                w.writerow([pid, self.best[pid][1]])
        tmp.replace(self.best_csv)
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.best_csv, self.checkpoint_dir / "santa_best_colab.csv")
            sc = self.total_score()
            snap = self.checkpoint_dir / f"santa_{sc}_verified.csv"
            if not snap.exists():
                shutil.copy2(self.best_csv, snap)

    def try_commit(self, pid: str, cand_prog: list[list] | None, tag: str) -> bool:
        if cand_prog is None:
            return False
        js = json.dumps(cand_prog, separators=(",", ":"))
        vr = validate_program(self.puzzles[pid], js)
        if not vr.valid:
            return False
        with self.lock:
            old_len = self.best[pid][0]
            if vr.length < old_len:
                diff = old_len - vr.length
                self.best[pid] = (vr.length, js, cand_prog)
                self._persist()
                tot = self.total_score()
                print(
                    f"  *** [{tag} WIN!] {pid}: {old_len} -> {vr.length} (-{diff}) "
                    f"| NEW VERIFIED TOTAL = {tot:,} ***",
                    flush=True,
                )
                return True
        return False

    def run_cuda_mitm_sweep(self, min_len: int = 18, max_len: int = 300, secs_per_puzzle: float = 2.0, seed: int = 20260801) -> int:
        targets = [p for p in self.puzzles.values() if min_len <= self.best[p.id][0] <= max_len]
        targets.sort(key=lambda p: self.best[p.id][0], reverse=True)
        start_sc = self.total_score()
        print(
            f"\n[Phase 1: CUDA GPU Massive Full-S2 MitM] Score={start_sc:,} | Scanning {len(targets)} puzzles "
            f"(budget={secs_per_puzzle}s/puzzle)...",
            flush=True,
        )
        t0 = time.time()
        batch_size = 25
        for b_start in range(0, len(targets), batch_size):
            batch = targets[b_start : b_start + batch_size]
            inp = "".join(to_pfmt_block(p, self.best[p.id][2]) for p in batch)
            with tempfile.TemporaryDirectory() as td:
                s_out = pathlib.Path(td) / "gpu_seeds.txt"
                proc = subprocess.run(
                    [str(self.cuda_bin), "--time", str(secs_per_puzzle), "--seed", str(seed + b_start), "--seed-out", str(s_out)],
                    input=inp,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                # Parse multiple R blocks if emitted
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                idx = 0
                while idx < len(lines):
                    pts = lines[idx].split()
                    if pts[0] == "R" and len(pts) >= 4:
                        pid = pts[1]
                        n_ins = int(pts[3])
                        ins = [
                            [lines[k].split()[0], int(lines[k].split()[1]), int(lines[k].split()[2]), int(lines[k].split()[3])]
                            for k in range(idx + 1, min(idx + 1 + n_ins, len(lines)))
                            if len(lines[k].split()) == 4
                        ]
                        if len(ins) == n_ins:
                            self.try_commit(pid, ins, "CUDA-GPU-MITM")
                        idx += 1 + n_ins
                    else:
                        idx += 1

                if s_out.exists():
                    for ln in s_out.read_text().splitlines():
                        pts = ln.split()
                        if len(pts) >= 6 and pts[0] == "V":
                            pid = pts[1]
                            vs = [int(x) for x in pts[6:]]
                            if len(vs) < self.best[pid][0]:
                                self.unsched_bank.setdefault(pid, []).append(vs)

            done = min(b_start + batch_size, len(targets))
            print(
                f"  [CUDA Progress {done}/{len(targets)} | {time.time() - t0:.1f}s] "
                f"Score={self.total_score():,} | Unscheduled smaller closures={len(self.unsched_bank)}",
                flush=True,
            )
        return start_sc - self.total_score()

    def run_hybrid_epoch(self, epoch: int, sw_secs: float = 35.0, eq_mutants: int = 6) -> int:
        ncores = max(2, os.cpu_count() or 4)
        start_sc = self.total_score()
        base_seed = 7000000 + epoch * 99991

        # Sub-phase A: Structured 50..165 Sweet-Spot (73% of recoverable leaderboard gap!)
        sweet = [
            p
            for p in self.puzzles.values()
            if 48 <= self.best[p.id][0] <= 170 and max(p.starting_values) <= 32
        ]
        rng = np.random.default_rng(base_seed)
        rng.shuffle(sweet)
        sweet_batch = sweet[: min(len(sweet), max(32, ncores * 8))]

        print(
            f"\n[Epoch {epoch}A: Earthquake + HiGHS Steiner MILP + SuperWalk] "
            f"Running on {len(sweet_batch)} structured sweet-spot puzzles across {ncores} CPU threads...",
            flush=True,
        )

        def worker_sweet(p: Puzzle) -> None:
            with self.lock:
                cur_prog = self.best[p.id][2]
                cur_len = self.best[p.id][0]
            inp = to_pfmt_block(p, cur_prog)
            with tempfile.TemporaryDirectory() as td:
                s_out = pathlib.Path(td) / "eq.txt"
                proc = subprocess.run(
                    [
                        str(self.gen_bin),
                        "--time",
                        "12.0",
                        "--width",
                        "96",
                        "--scratch",
                        "1",
                        "--earthquake",
                        str(eq_mutants),
                        "--seed",
                        str(base_seed + int(p.id.split("_")[1])),
                        "--seed-out",
                        str(s_out),
                    ],
                    input=inp,
                    text=True,
                    capture_output=True,
                )
                if proc.returncode == 0:
                    self.try_commit(p.id, parse_engine_stdout(proc.stdout), "GENESIS")
                vsets = [extract_values(p, cur_prog)]
                if s_out.exists():
                    for ln in s_out.read_text().splitlines():
                        pts = ln.split()
                        if len(pts) >= 6 and pts[0] == "V":
                            vsets.append([int(x) for x in pts[6:]])
                if len(vsets) >= 2:
                    milp_prog, smaller_vs = solve_steiner_milp(p, vsets, self.best[p.id][0], time_limit=3.0)
                    if milp_prog is not None:
                        self.try_commit(p.id, milp_prog, "EARTHQUAKE-MILP")
                    elif smaller_vs is not None and len(smaller_vs) < self.best[p.id][0]:
                        with self.lock:
                            self.unsched_bank.setdefault(p.id, []).append(smaller_vs)

                # Anneal with SuperWalk seeded by mutants!
                sw_cmd = [
                    str(self.sw_bin),
                    "--time",
                    str(sw_secs),
                    "--seed",
                    str(base_seed + 31337 + int(p.id.split("_")[1])),
                    "--T",
                    "0.28",
                    "--cap",
                    "4",
                ]
                if s_out.exists() and s_out.stat().st_size > 0:
                    sw_cmd.extend(["--seed-sets", str(s_out)])
                sw_proc = subprocess.run(sw_cmd, input=to_pfmt_block(p, self.best[p.id][2]), text=True, capture_output=True)
                if sw_proc.returncode == 0:
                    self.try_commit(p.id, parse_engine_stdout(sw_proc.stdout), "SUPERWALK")

        with ThreadPoolExecutor(ncores) as ex:
            list(ex.map(worker_sweet, sweet_batch))

        # Sub-phase B: Rescue unscheduled smaller closures + High-step Independent/Register-Wall puzzles
        heavy = [p for p in self.puzzles.values() if self.best[p.id][0] >= 170]
        rng.shuffle(heavy)
        heavy_batch = heavy[: min(len(heavy), max(16, ncores * 4))]
        for pid in list(self.unsched_bank.keys()):
            if self.puzzles[pid] not in heavy_batch:
                heavy_batch.insert(0, self.puzzles[pid])

        print(
            f"[Epoch {epoch}B: Register-Wall & Smaller-Closure Rescue] "
            f"Running on {len(heavy_batch)} heavy puzzles across {ncores} CPU threads...",
            flush=True,
        )

        def worker_heavy(p: Puzzle) -> None:
            with self.lock:
                cur_prog = self.best[p.id][2]
                cur_len = self.best[p.id][0]
                extra_vs = list(self.unsched_bank.get(p.id, []))
            with tempfile.TemporaryDirectory() as td:
                sf = pathlib.Path(td) / "seeds.txt"
                if extra_vs:
                    with sf.open("w", encoding="utf-8") as f:
                        for vs in extra_vs:
                            if len(vs) < cur_len:
                                f.write(f"V {p.id} {cur_len} {len(vs)} {len(vs) - cur_len} {len(vs)} " + " ".join(map(str, vs)) + "\n")
                sw_cmd = [
                    str(self.sw_bin),
                    "--time",
                    str(sw_secs * 1.25),
                    "--seed",
                    str(base_seed + 77777 + int(p.id.split("_")[1])),
                    "--T",
                    "0.25",
                    "--cap",
                    "4",
                ]
                if sf.exists() and sf.stat().st_size > 0:
                    sw_cmd.extend(["--seed-sets", str(sf)])
                sw_proc = subprocess.run(sw_cmd, input=to_pfmt_block(p, cur_prog), text=True, capture_output=True)
                if sw_proc.returncode == 0:
                    self.try_commit(p.id, parse_engine_stdout(sw_proc.stdout), "SUPERWALK-HEAVY")

        with ThreadPoolExecutor(ncores) as ex:
            list(ex.map(worker_heavy, heavy_batch))

        # Sub-phase C: Re-run CUDA GPU Massive S2 MitM on modified/sampled puzzles
        self.run_cuda_mitm_sweep(min_len=40, max_len=280, secs_per_puzzle=1.5, seed=base_seed + 555)
        return start_sc - self.total_score()
