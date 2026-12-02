# Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
# Proprietary and Confidential — See /LICENSE for terms.
"""Unblocked 10-core HiGHS MILP across all multi-lineage puzzles with pool > 550 (up to 1,500) + C++ SuperWalk rescue."""

from __future__ import annotations

import csv
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

csv.field_size_limit(1 << 28)

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from validator import Puzzle, load_puzzles, validate_program  # noqa: E402
from cpp_engines.milp_recombine import compile_dag_to_json, extract_values, find_cycles  # noqa: E402


def _solve_large_pool(args: tuple[Puzzle, list[list[int]], int, str]) -> tuple[str, str | None, list[int] | None]:
    puzzle, val_sets, best_len, base_prog_str = args
    starts = set(puzzle.starting_values)
    pool_set = set(starts)
    freq: dict[int, int] = {}
    for vs in val_sets:
        for v in set(vs) - starts:
            freq[v] = freq.get(v, 0) + 1
        pool_set.update(vs)

    non_starts = sorted(pool_set - starts)
    if len(non_starts) <= best_len:
        return puzzle.id, None, None

    # Cap at 1100 highest-frequency + base values if huge
    if len(non_starts) > 1100:
        base_vs = set(extract_values(puzzle, base_prog_str)) - starts
        ranked = sorted(non_starts, key=lambda v: (1 if v in base_vs or v in puzzle.targets else 0, freq.get(v, 0)), reverse=True)
        non_starts = sorted(ranked[:1100])
        pool_set = starts | set(non_starts)

    pool = sorted(pool_set)
    lim = puzzle.value_limit
    recipes_by_val: dict[int, list[tuple[str, int, int]]] = {v: [] for v in non_starts}
    n_p = len(pool)
    for i in range(n_p):
        a = pool[i]
        for j in range(i, n_p):
            b = pool[j]
            s = a + b
            if s <= lim and s in recipes_by_val:
                recipes_by_val[s].append(("+", a, b))
            m = a * b
            if m <= lim and m in recipes_by_val:
                recipes_by_val[m].append(("*", a, b))
            if b > a:
                d = b - a
                if d in recipes_by_val:
                    recipes_by_val[d].append(("-", b, a))
            if a != 0 and b % a == 0:
                q = b // a
                if q in recipes_by_val:
                    recipes_by_val[q].append(("/", b, a))

    non_starts = [v for v in non_starts if recipes_by_val[v]]
    v_idx = {v: idx for idx, v in enumerate(non_starts)}
    nv = len(non_starts)

    # Prioritize recipes whose operands are starts or high-frequency shared hubs!
    all_recipes: list[tuple[int, str, int, int]] = []
    val_recipe_ids: dict[int, list[int]] = {v: [] for v in non_starts}
    for v in non_starts:
        recs = recipes_by_val[v]
        recs.sort(
            key=lambda r: (
                (2 if r[1] in starts else 0) + (2 if r[2] in starts else 0) + freq.get(r[1], 0) + freq.get(r[2], 0)
            ),
            reverse=True,
        )
        for op, a, b in recs[:40]:
            if a == v or b == v:
                continue
            if (a not in starts and a not in v_idx) or (b not in starts and b not in v_idx):
                continue
            rid = len(all_recipes)
            all_recipes.append((v, op, a, b))
            val_recipe_ids[v].append(rid)

    nr = len(all_recipes)
    n_vars = nv + nr
    c = np.zeros(n_vars, dtype=float)
    c[:nv] = 1.0

    lb_vars = np.zeros(n_vars, dtype=float)
    ub_vars = np.ones(n_vars, dtype=float)
    for t in puzzle.targets:
        if t not in starts:
            if t not in v_idx or not val_recipe_ids[t]:
                return puzzle.id, None, None
            lb_vars[v_idx[t]] = 1.0

    rows_data: list[tuple[list[int], list[float], float]] = []
    for v in non_starts:
        rids = val_recipe_ids[v]
        if not rids:
            ub_vars[v_idx[v]] = 0.0
            continue
        rows_data.append(([v_idx[v]] + [nv + r for r in rids], [1.0] + [-1.0] * len(rids), 0.0))

    for rid, (_, _, a, b) in enumerate(all_recipes):
        if a not in starts:
            rows_data.append(([nv + rid, v_idx[a]], [1.0, -1.0], 0.0))
        if b != a and b not in starts:
            rows_data.append(([nv + rid, v_idx[b]], [1.0, -1.0], 0.0))

    rows_data.append((list(range(nv)), [1.0] * nv, float(best_len - 1)))
    integrality = np.ones(n_vars, dtype=int)

    for _ in range(10):
        m_rows = len(rows_data)
        mat = lil_matrix((m_rows, n_vars), dtype=float)
        ub_con = np.empty(m_rows, dtype=float)
        for r_i, (cols, vals, rhs) in enumerate(rows_data):
            mat.rows[r_i] = cols
            mat.data[r_i] = vals
            ub_con[r_i] = rhs

        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb_vars, ub_vars),
            constraints=LinearConstraint(mat.tocsc(), -np.inf, ub_con),
            options={"time_limit": 3.5},
        )
        if not res.success or res.x is None:
            return puzzle.id, None, None

        sol = res.x
        active_vals = [non_starts[i] for i in range(nv) if sol[i] > 0.5]
        if len(active_vals) >= best_len:
            return puzzle.id, None, None

        chosen: dict[int, tuple[str, int, int]] = {}
        chosen_rid: dict[int, int] = {}
        for v in active_vals:
            for rid in val_recipe_ids[v]:
                if sol[nv + rid] > 0.5:
                    _, op, a, b = all_recipes[rid]
                    chosen[v] = (op, a, b)
                    chosen_rid[v] = rid
                    break

        cycles = find_cycles(chosen, starts)
        if not cycles:
            js = compile_dag_to_json(puzzle, chosen)
            return puzzle.id, js, active_vals

        for cyc in cycles:
            rids = [nv + chosen_rid[u] for u in cyc if u in chosen_rid]
            if rids:
                rows_data.append((rids, [1.0] * len(rids), float(len(rids) - 1)))

    return puzzle.id, None, None


def main() -> None:
    puzzles = load_puzzles(ROOT / "data" / "puzzles.csv")
    best_csv = ROOT / "submissions" / "santa_best.csv"
    best_map = {r["id"]: r["program"] for r in csv.DictReader(best_csv.open("r", encoding="utf-8"))}

    csv_paths = sorted((ROOT / "public_frontier").rglob("*.csv")) + sorted((ROOT / "submissions").glob("*.csv"))
    maps = []
    for p in csv_paths:
        try:
            d = {r["id"]: r["program"] for r in csv.DictReader(p.open("r", encoding="utf-8"))}
            if "scored_0001" in d:
                maps.append(d)
        except Exception:
            pass

    tasks: list[tuple[Puzzle, list[list[int]], int, str]] = []
    for pid, p in puzzles.items():
        blen = validate_program(p, best_map[pid]).length
        starts = set(p.starting_values)
        distinct_fs: set[frozenset[int]] = set()
        distinct_vs: list[list[int]] = []
        pool = set()
        for m in maps:
            if pid not in m:
                continue
            vr = validate_program(p, m[pid])
            if not vr.valid or vr.length > blen + 35:
                continue
            vs = extract_values(p, m[pid])
            fs = frozenset(vs) - starts
            if fs not in distinct_fs:
                distinct_fs.add(fs)
                distinct_vs.append(vs)
                pool.update(fs)
        if len(distinct_vs) >= 2 and len(pool) > 500:
            tasks.append((p, distinct_vs, blen, best_map[pid]))

    print(f"Testing {len(tasks)} previously skipped large-pool (>500) multi-lineage puzzles...", flush=True)
    t0 = time.time()
    improved = 0
    saved = 0
    unscheduled_smaller = 0
    with ProcessPoolExecutor(os.cpu_count() or 8) as ex:
        for pid, js, active_vals in ex.map(_solve_large_pool, tasks, chunksize=2):
            blen = validate_program(puzzles[pid], best_map[pid]).length
            if js is not None:
                vr = validate_program(puzzles[pid], js)
                if vr.valid and vr.length < blen:
                    diff = blen - vr.length
                    improved += 1
                    saved += diff
                    best_map[pid] = js
                    print(f"  [LARGE-POOL MILP WIN!] {pid}: {blen} -> {vr.length} (-{diff})", flush=True)
            elif active_vals is not None and len(active_vals) < blen:
                unscheduled_smaller += 1
                print(f"  [SMALLER VSET] {pid}: {blen} -> {len(active_vals)} (needs C++ scheduler)", flush=True)

    if improved > 0:
        with best_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in puzzles:
                w.writerow([pid, best_map[pid]])
    total = sum(validate_program(puzzles[pid], best_map[pid]).length for pid in puzzles)
    print(
        f"Done in {time.time() - t0:.1f}s: improved={improved} (-{saved}), "
        f"unscheduled_smaller={unscheduled_smaller}, verified total={total:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
