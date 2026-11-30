// Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
// Proprietary and Confidential — See /LICENSE for terms.
//
// CUDA_MITM_ENGINE: Massive GPUVRAM S2 Hash Table (up to 33.5M entries) + Exhaustive Large-Offset
// S1-Remainder Division & Wide-Quotient Meet-in-the-Middle Witness Solver for Santa 2026.
//
// Compiles cleanly in BOTH modes:
//   - NVIDIA CUDA GPU (Google Colab T4 / L4 / A100):
//       nvcc -O3 -std=c++17 --use_fast_math santa_engine/cuda_mitm_engine.cu -o santa_engine/cuda_mitm_bin
//   - Multi-threaded CPU Host Verification Fallback (macOS / Linux without GPU):
//       g++ -O3 -std=c++17 -pthread santa_engine/cuda_mitm_engine.cu -o santa_engine/cuda_mitm_bin

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

using namespace std;

using u64 = uint64_t;
using u128 = __uint128_t;
using i64 = int64_t;

struct Rng {
    u64 s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(u64 seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline u64 operator()(u64 n) { return next() % n; }
};

static inline double now_sec() {
    using clk = chrono::steady_clock;
    static const auto t0 = clk::now();
    return chrono::duration<double>(clk::now() - t0).count();
}

// Pack/unpack recipe metadata into u64:
// bits [61:60] = cost (0, 1, 2)
// bits [59:56] = opCode (0=none, 1='+', 2='-', 3='*', 4='/')
// bits [55:28] = idxA (28 bits, up to 268M)
// bits [27:0]  = idxB (28 bits, up to 268M)
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

HD static inline u64 packMeta(u64 cost, u64 opCode, u64 a, u64 b) {
    return ((cost & 3ULL) << 60) | ((opCode & 15ULL) << 56) | ((a & 0xFFFFFFFULL) << 28) | (b & 0xFFFFFFFULL);
}
HD static inline int metaCost(u64 m) { return (int)((m >> 60) & 3ULL); }
HD static inline char metaOp(u64 m) {
    int c = (int)((m >> 56) & 15ULL);
    return c == 1 ? '+' : c == 2 ? '-' : c == 3 ? '*' : c == 4 ? '/' : 0;
}
HD static inline int metaA(u64 m) { return (int)((m >> 28) & 0xFFFFFFFULL); }
HD static inline int metaB(u64 m) { return (int)(m & 0xFFFFFFFULL); }

HD static inline u64 mix64(u64 k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebULL;
    return k ^ (k >> 31);
}

struct DictEntry {
    u64 v;
    int a, b;
    char op;
    int cost;
};

struct WitnessHit {
    int estOps;
    u64 kind;   // 1: direct dict hit, 2: T = x op y (x,y in dict), 3: T = m * q +- r
    u64 v1;     // x or m
    u64 v2;     // y or q
    u64 v3;     // r (for kind=3)
    int signMode; // kind=2: 1='+',2='x-y',3='y-x',4='*',5='x/y' | kind=3: 1='m*q+r', 2='m*q-r', 3='r-m*q'
};

#ifdef __CUDACC__
// ==================== NVIDIA CUDA GPU MASSIVE VRAM HASH & MITM KERNELS ====================

__device__ __forceinline__ void gpuTableInsert(
    unsigned long long* __restrict__ keys,
    unsigned long long* __restrict__ vals,
    u64 mask,
    u64 key,
    u64 meta
) {
    if (key == 0) return;
    u64 slot = mix64(key) & mask;
    for (int probe = 0; probe < 24; probe++) {
        unsigned long long cur = keys[slot];
        if (cur == key) {
            // Prefer strictly cheaper cost if already present
            unsigned long long oldM = vals[slot];
            if (oldM != 0 && meta < oldM) atomicMin(&vals[slot], (unsigned long long)meta);
            return;
        }
        if (cur == 0ULL) {
            unsigned long long prev = atomicCAS(&keys[slot], 0ULL, (unsigned long long)key);
            if (prev == 0ULL || prev == key) {
                atomicMin(&vals[slot], (unsigned long long)meta);
                return;
            }
        }
        slot = (slot + 1ULL) & mask;
    }
}

__device__ __forceinline__ u64 gpuTableLookup(
    const unsigned long long* __restrict__ keys,
    const unsigned long long* __restrict__ vals,
    u64 mask,
    u64 key
) {
    if (key == 0) return ~0ULL;
    u64 slot = mix64(key) & mask;
    for (int probe = 0; probe < 24; probe++) {
        unsigned long long cur = keys[slot];
        if (cur == key) {
            unsigned long long m = vals[slot];
            return m == ~0ULL ? ~0ULL : (u64)m;
        }
        if (cur == 0ULL) return ~0ULL;
        slot = (slot + 1ULL) & mask;
    }
    return ~0ULL;
}

__global__ void clearUsedSlotsKernel(
    unsigned long long* keys,
    unsigned long long* vals,
    u64 nSlots
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nSlots) {
        keys[idx] = 0ULL;
        vals[idx] = ~0ULL;
    }
}

__global__ void insertBaseEntriesKernel(
    unsigned long long* keys,
    unsigned long long* vals,
    u64 mask,
    const u64* d_v,
    const u64* d_meta,
    int n1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n1) {
        gpuTableInsert(keys, vals, mask, d_v[idx], d_meta[idx]);
    }
}

// Expands ALL S1 x S0 AND smallS1 x S1 into the 33.5M-slot VRAM table!
__global__ void expandFullS2Kernel(
    unsigned long long* keys,
    unsigned long long* vals,
    u64 mask,
    const u64* d_v,
    int n0,
    int n1,
    const int* d_smallS1,
    int nSmallS1,
    u64 lim
) {
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 totalS1xS0 = (u64)(n1 - n0) * (u64)n0;
    u64 capSmall = (u64)min(nSmallS1, 2048);
    u64 totalSmallxS1 = capSmall * (u64)(n1 - n0);

    int i = -1, j = -1;
    if (tid < totalS1xS0) {
        i = n0 + (int)(tid / (u64)n0);
        j = (int)(tid % (u64)n0);
    } else {
        u64 rem = tid - totalS1xS0;
        if (rem >= totalSmallxS1) return;
        i = d_smallS1[rem / (u64)(n1 - n0)];
        j = n0 + (int)(rem % (u64)(n1 - n0));
        if (i < j) return;
    }

    u64 x = d_v[i], y = d_v[j];
    int ia = i, ib = j;
    if (x < y) {
        u64 t = x; x = y; y = t;
        int ti = ia; ia = ib; ib = ti;
    }
    if (x <= lim - y) gpuTableInsert(keys, vals, mask, x + y, packMeta(2, 1, ia, ib));
    if (x > y)        gpuTableInsert(keys, vals, mask, x - y, packMeta(2, 2, ia, ib));
    if (y > 1 && x <= lim / y) gpuTableInsert(keys, vals, mask, x * y, packMeta(2, 3, ia, ib));
    if (y > 1 && x % y == 0)   gpuTableInsert(keys, vals, mask, x / y, packMeta(2, 4, ia, ib));
}

// Kernel A: Wide-quotient Meet-in-the-Middle: T = m * q +- r across ALL m in S0 U S1, delta in [-48, +48]!
__global__ void mitmWideQuotientKernel(
    const unsigned long long* __restrict__ keys,
    const unsigned long long* __restrict__ vals,
    u64 mask,
    const u64* __restrict__ d_v,
    int n0,
    int n1,
    u64 T,
    u64 lim,
    int maxAllowed,
    WitnessHit* d_hits,
    int* d_hitCnt,
    int maxHits
) {
    const int SPAN = 97; // delta in [-48, +48]
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)n1 * SPAN;
    if (tid >= total) return;

    int mi = (int)(tid / SPAN);
    int delta = (int)(tid % SPAN) - 48;
    u64 m = d_v[mi];
    if (m < 2 || m > lim) return;
    int costM = (mi < n0) ? 0 : 1;
    if (costM + 1 > maxAllowed) return;

    u64 baseQ = T / m;
    i64 qSigned = (i64)baseQ + (i64)delta;
    if (qSigned <= 0) return;
    u64 q = (u64)qSigned;
    if (q > lim / m) return;
    u64 w = m * q;

    if (w == T) {
        u64 mq = gpuTableLookup(keys, vals, mask, q);
        if (mq != ~0ULL) {
            int est = costM + metaCost(mq) + 1;
            if (est <= maxAllowed) {
                int pos = atomicAdd(d_hitCnt, 1);
                if (pos < maxHits) d_hits[pos] = {est, 2ULL, m, q, 0ULL, 4};
            }
        }
        return;
    }

    u64 mq = gpuTableLookup(keys, vals, mask, q);
    if (mq == ~0ULL) return;
    int cq = metaCost(mq);
    if (costM + cq + 2 > maxAllowed + 1) return; // +1 slack in case m and q share an S1 parent!

    u64 r = (T > w) ? (T - w) : (w - T);
    u64 mr = gpuTableLookup(keys, vals, mask, r);
    if (mr == ~0ULL) return;
    int cr = metaCost(mr);
    int est = costM + cq + cr + 2;
    if (est <= maxAllowed + 2) { // host computes exact deduplicated cone cost!
        int pos = atomicAdd(d_hitCnt, 1);
        if (pos < maxHits) {
            d_hits[pos] = {est, 3ULL, m, q, r, (T > w) ? 1 : 2};
        }
    }
}

// Kernel B: Exhaustive Large-Offset S1-Remainder Exact Division!
// Tests (T +- r) % m == 0 -> q = (T +- r) / m in S2 across ALL r in S0 U S1 and m in small divisors!
// Finds decompositions where |r| >> m (completely invisible to CPU quotient-window beam search!).
__global__ void mitmLargeRemainderDivKernel(
    const unsigned long long* __restrict__ keys,
    const unsigned long long* __restrict__ vals,
    u64 mask,
    const u64* __restrict__ d_v,
    int n0,
    int n1,
    const int* __restrict__ d_divs,
    int nDivs,
    u64 T,
    u64 lim,
    int maxAllowed,
    WitnessHit* d_hits,
    int* d_hitCnt,
    int maxHits
) {
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)n1 * (u64)nDivs;
    if (tid >= total) return;

    int ri = (int)(tid / (u64)nDivs);
    int mi = d_divs[tid % (u64)nDivs];
    u64 r = d_v[ri];
    u64 m = d_v[mi];
    if (m < 2 || r == 0) return;

    int cr = (ri < n0) ? 0 : 1;
    int cm = (mi < n0) ? 0 : 1;
    if (cr + cm + 2 > maxAllowed + 1) return;

    // Case 1: T - r = m * q  ==>  T = m * q + r
    if (T > r && (T - r) % m == 0) {
        u64 q = (T - r) / m;
        u64 mq = gpuTableLookup(keys, vals, mask, q);
        if (mq != ~0ULL) {
            int est = cm + cr + metaCost(mq) + 2;
            if (est <= maxAllowed + 2) {
                int pos = atomicAdd(d_hitCnt, 1);
                if (pos < maxHits) d_hits[pos] = {est, 3ULL, m, q, r, 1};
            }
        }
    }
    // Case 2: T + r = m * q  ==>  T = m * q - r
    if (T <= lim - r && (T + r) % m == 0) {
        u64 q = (T + r) / m;
        u64 mq = gpuTableLookup(keys, vals, mask, q);
        if (mq != ~0ULL) {
            int est = cm + cr + metaCost(mq) + 2;
            if (est <= maxAllowed + 2) {
                int pos = atomicAdd(d_hitCnt, 1);
                if (pos < maxHits) d_hits[pos] = {est, 3ULL, m, q, r, 2};
            }
        }
    }
    // Case 3: r - T = m * q  ==>  T = r - m * q
    if (r > T && (r - T) % m == 0) {
        u64 q = (r - T) / m;
        u64 mq = gpuTableLookup(keys, vals, mask, q);
        if (mq != ~0ULL) {
            int est = cm + cr + metaCost(mq) + 2;
            if (est <= maxAllowed + 2) {
                int pos = atomicAdd(d_hitCnt, 1);
                if (pos < maxHits) d_hits[pos] = {est, 3ULL, m, q, r, 3};
            }
        }
    }
}

struct GpuContext {
    u64 nSlots = 0;
    u64 mask = 0;
    unsigned long long* d_keys = nullptr;
    unsigned long long* d_vals = nullptr;
    u64* d_v = nullptr;
    u64* d_meta = nullptr;
    int* d_smallS1 = nullptr;
    WitnessHit* d_hits = nullptr;
    int* d_hitCnt = nullptr;
    int maxN1 = 65536;
    int maxHits = 4096;
    bool ok = false;

    void init() {
        int devCount = 0;
        if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) return;
        size_t freeMem = 0, totalMem = 0;
        cudaMemGetInfo(&freeMem, &totalMem);
        // Choose hash table size based on free VRAM (1<<25 = 536MB on T4/L4/A100; 1<<24 = 268MB on tight VRAM)
        int bits = (freeMem > (1200ULL << 20)) ? 25 : 24;
        nSlots = 1ULL << bits;
        mask = nSlots - 1ULL;
        if (cudaMalloc(&d_keys, nSlots * sizeof(unsigned long long)) != cudaSuccess) return;
        if (cudaMalloc(&d_vals, nSlots * sizeof(unsigned long long)) != cudaSuccess) return;
        cudaMalloc(&d_v, maxN1 * sizeof(u64));
        cudaMalloc(&d_meta, maxN1 * sizeof(u64));
        cudaMalloc(&d_smallS1, maxN1 * sizeof(int));
        cudaMalloc(&d_hits, maxHits * sizeof(WitnessHit));
        cudaMalloc(&d_hitCnt, sizeof(int));
        ok = true;
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        cerr << "[CUDA_MITM] Initialized on GPU: " << prop.name
             << " | VRAM Table: " << (nSlots >> 20) << "M slots ("
             << ((nSlots * 16ULL) >> 20) << " MB)\n";
    }

    ~GpuContext() {
        if (d_keys) cudaFree(d_keys);
        if (d_vals) cudaFree(d_vals);
        if (d_v) cudaFree(d_v);
        if (d_meta) cudaFree(d_meta);
        if (d_smallS1) cudaFree(d_smallS1);
        if (d_hits) cudaFree(d_hits);
        if (d_hitCnt) cudaFree(d_hitCnt);
    }
};
#endif

// ==================== PUZZLE & HYPERGRAPH DAG INFRASTRUCTURE ====================

struct Puzzle {
    string id;
    vector<u64> start, targets;
    u64 L = 0;
    int regs = 48;
    vector<array<int, 4>> prog;
};

static bool readPuzzle(istream& in, Puzzle& p) {
    string tag;
    while (in >> tag) if (tag == "P") break;
    if (!in) return false;
    p = Puzzle();
    int ns, nt, np;
    in >> p.id >> ns; p.start.resize(ns);
    for (int i = 0; i < ns; i++) in >> p.start[i];
    in >> nt; p.targets.resize(nt);
    for (int i = 0; i < nt; i++) in >> p.targets[i];
    in >> p.L >> p.regs >> np; p.prog.resize(np);
    for (int i = 0; i < np; i++) {
        string op; int a, b, d;
        in >> op >> a >> b >> d;
        p.prog[i] = {(int)op[0], a, b, d};
    }
    return true;
}

static bool verifyProgExact(const Puzzle& p, const vector<array<int, 4>>& prog) {
    if (prog.size() > 4096) return false;
    vector<u64> r(p.regs, 0);
    vector<char> def(p.regs, 0);
    unordered_set<u64> need(p.targets.begin(), p.targets.end());
    for (size_t i = 0; i < p.start.size(); i++) {
        r[i] = p.start[i]; def[i] = 1; need.erase(p.start[i]);
    }
    for (auto& ins : prog) {
        int op = ins[0], i = ins[1], j = ins[2], d = ins[3];
        if (i < 0 || i >= p.regs || j < 0 || j >= p.regs || d < 0 || d >= p.regs) return false;
        if (!def[i] || !def[j]) return false;
        u64 a = r[i], b = r[j], v = 0;
        if (op == '+') { if (a > p.L - b) return false; v = a + b; }
        else if (op == '-') { if (a <= b) return false; v = a - b; }
        else if (op == '*') { if ((u128)a * b > (u128)p.L) return false; v = a * b; }
        else if (op == '/') { if (b == 0 || a % b != 0) return false; v = a / b; }
        else return false;
        if (v < 1 || v > p.L) return false;
        r[d] = v; def[d] = 1; need.erase(v);
    }
    return need.empty();
}

struct DagState {
    const Puzzle& P;
    unordered_set<u64> starts;
    map<u64, array<u64, 3>> def;
    vector<u64> order;

    DagState(const DagState&) = default;
    DagState& operator=(const DagState& o) { def = o.def; order = o.order; return *this; }
    DagState& operator=(DagState&& o) noexcept { def = std::move(o.def); order = std::move(o.order); return *this; }

    explicit DagState(const Puzzle& p) : P(p), starts(p.start.begin(), p.start.end()) {
        vector<u64> reg(p.regs, 0);
        for (size_t i = 0; i < p.start.size(); i++) reg[i] = p.start[i];
        unordered_set<u64> seen(starts);
        for (auto& ins : p.prog) {
            u64 va = reg[ins[1]], vb = reg[ins[2]];
            u64 v = ins[0] == '+' ? va + vb : ins[0] == '-' ? va - vb : ins[0] == '*' ? va * vb : va / vb;
            reg[ins[3]] = v;
            if (seen.insert(v).second) {
                def[v] = {(u64)ins[0], va, vb};
                order.push_back(v);
            }
        }
    }

    unordered_set<u64> closureExcept(const unordered_set<u64>& skipTargets) const {
        unordered_set<u64> need;
        vector<u64> st;
        for (u64 t : P.targets) if (!skipTargets.count(t) && !starts.count(t)) st.push_back(t);
        while (!st.empty()) {
            u64 v = st.back(); st.pop_back();
            if (starts.count(v) || !need.insert(v).second) continue;
            auto it = def.find(v);
            if (it != def.end()) { st.push_back(it->second[1]); st.push_back(it->second[2]); }
        }
        return need;
    }

    bool hyperClosureExcept(const unordered_set<u64>& skipTargets, unordered_set<u64>& outKeep, map<u64, array<u64, 3>>& outDef) const {
        auto staticKeep = closureExcept(skipTargets);
        for (u64 t : skipTargets) if (staticKeep.count(t)) return false;

        vector<u64> allV(starts.begin(), starts.end());
        for (auto& [v, _] : def) allV.push_back(v);
        int M = (int)allV.size();
        unordered_map<u64, int> idOf;
        idOf.reserve(M * 2);
        for (int i = 0; i < M; i++) idOf[allV[i]] = i;

        struct R { int a, b; char op; };
        vector<vector<R>> ders(M);
        vector<char> isStartId(M, 0), isOtherTarget(M, 0);
        for (u64 s : starts) isStartId[idOf[s]] = 1;
        vector<int> otherTIds;
        for (u64 t : P.targets) {
            if (!skipTargets.count(t) && !starts.count(t)) {
                int tid = idOf[t];
                if (!isOtherTarget[tid]) { isOtherTarget[tid] = 1; otherTIds.push_back(tid); }
            }
        }
        if (idOf.count(1) && !isStartId[idOf[1]] && !P.start.empty()) {
            int s0 = idOf[P.start[0]];
            ders[idOf[1]].push_back({s0, s0, '/'});
        }
        for (int i = 0; i < M; i++) {
            u64 a = allV[i];
            for (int j = i; j < M; j++) {
                u64 b = allV[j];
                if (a <= P.L - b) { auto it = idOf.find(a + b); if (it != idOf.end()) ders[it->second].push_back({i, j, '+'}); }
                if (a > 1 && b > 1 && a <= P.L / b) { auto it = idOf.find(a * b); if (it != idOf.end()) ders[it->second].push_back({i, j, '*'}); }
                if (a != b) {
                    u64 hi = max(a, b), lo = min(a, b);
                    int ihi = (a > b) ? i : j, ilo = (a > b) ? j : i;
                    auto itD = idOf.find(hi - lo);
                    if (itD != idOf.end()) ders[itD->second].push_back({ihi, ilo, '-'});
                    if (lo > 1 && hi % lo == 0) {
                        auto itQ = idOf.find(hi / lo);
                        if (itQ != idOf.end()) ders[itQ->second].push_back({ihi, ilo, '/'});
                    }
                }
            }
        }

        vector<char> blocked(M, 0);
        for (int i = 0; i < M; i++) if (!isStartId[i] && !staticKeep.count(allV[i])) blocked[i] = 1;
        vector<char> reach(M, 0);
        vector<R> wit(M, {-1, -1, 0});
        auto runBfs = [&]() -> bool {
            fill(reach.begin(), reach.end(), 0);
            for (int i = 0; i < M; i++) if (isStartId[i] && !blocked[i]) reach[i] = 1;
            bool ch = true;
            while (ch) {
                ch = false;
                for (int v = 0; v < M; v++) {
                    if (reach[v] || blocked[v]) continue;
                    for (const auto& r : ders[v]) {
                        if (reach[r.a] && reach[r.b]) { reach[v] = 1; wit[v] = r; ch = true; break; }
                    }
                }
            }
            for (int tid : otherTIds) if (!reach[tid]) return false;
            return true;
        };

        if (!runBfs()) { outKeep = std::move(staticKeep); outDef = def; return true; }
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            auto fIt = idOf.find(*it);
            if (fIt == idOf.end()) continue;
            int uid = fIt->second;
            if (blocked[uid] || isStartId[uid] || isOtherTarget[uid]) continue;
            blocked[uid] = 1;
            if (!runBfs()) blocked[uid] = 0;
        }
        runBfs();
        outKeep.clear(); outDef.clear();
        vector<int> stk = otherTIds;
        while (!stk.empty()) {
            int u = stk.back(); stk.pop_back();
            if (isStartId[u] || !outKeep.insert(allV[u]).second) continue;
            const auto& w = wit[u];
            outDef[allV[u]] = {(u64)w.op, allV[w.a], allV[w.b]};
            stk.push_back(w.a); stk.push_back(w.b);
        }
        return true;
    }

    void pruneToTargets() {
        auto keep = closureExcept({});
        for (auto it = def.begin(); it != def.end();) {
            if (!keep.count(it->first)) it = def.erase(it);
            else ++it;
        }
        vector<u64> newOrd;
        unordered_set<u64> placed(starts);
        auto visit = [&](auto& self, u64 v) -> void {
            if (!placed.insert(v).second) return;
            auto& a = def.at(v);
            self(self, a[1]); self(self, a[2]);
            newOrd.push_back(v);
        };
        for (u64 v : order) if (keep.count(v)) visit(visit, v);
        for (u64 t : P.targets) if (!starts.count(t)) visit(visit, t);
        order = std::move(newOrd);
    }

    vector<array<int, 4>> compileBest(Rng& rng) const {
        unordered_set<u64> keep = closureExcept({});
        auto tryScheduleSeq = [&](const vector<u64>& seq, bool freeSeeds) -> vector<array<int, 4>> {
            unordered_map<u64, vector<int>> uses;
            for (int i = (int)seq.size() - 1; i >= 0; i--) {
                auto& a = def.at(seq[i]);
                uses[a[1]].push_back(i);
                if (a[2] != a[1]) uses[a[2]].push_back(i);
            }
            vector<u64> bank(P.regs, 0);
            for (size_t i = 0; i < P.start.size(); i++) bank[i] = P.start[i];
            vector<array<int, 4>> prog;
            int now = 0;
            bool lost = false;
            auto emit = [&](auto& self, u64 v, u64 lock) -> int {
                for (int k = 0; k < P.regs; k++) if (bank[k] == v) return k;
                if (starts.count(v)) { lost = true; return 0; }
                auto& a = def.at(v);
                int ra = self(self, a[1], lock);
                int rb = self(self, a[2], lock | (1ULL << ra));
                int rd = -1; long far = -1;
                for (int k = 0; k < P.regs; k++) {
                    if ((lock >> k) & 1) continue;
                    u64 old = bank[k];
                    if (!old) { rd = k; break; }
                    auto& us = uses[old];
                    while (!us.empty() && us.back() < now) us.pop_back();
                    if (k == ra || k == rb) {
                        if (v != seq[now] || (starts.count(old) && !freeSeeds)) continue;
                        if (!(us.empty() || (us.size() == 1 && us.back() == now))) continue;
                        if (far < (1L << 40)) { far = 1L << 40; rd = k; }
                        continue;
                    }
                    if (starts.count(old) && (!freeSeeds || !us.empty())) continue;
                    long nu = us.empty() ? (1L << 40) : us.back();
                    if (nu > far) { far = nu; rd = k; }
                }
                if (rd < 0) {
                    for (int k = 0; k < P.regs; k++) if (!((lock >> k) & 1) && !starts.count(bank[k])) { rd = k; break; }
                }
                if (rd < 0) { lost = true; return 0; }
                bank[rd] = v;
                prog.push_back({(int)a[0], ra, rb, rd});
                return rd;
            };
            for (int i = 0; i < (int)seq.size() && !lost; i++) { now = i; emit(emit, seq[i], 0); }
            if (lost || !verifyProgExact(P, prog)) return {};
            return prog;
        };

        vector<u64> ordSeq;
        for (u64 v : order) if (keep.count(v)) ordSeq.push_back(v);
        vector<array<int, 4>> best;
        auto consider = [&](const vector<u64>& s) {
            for (bool fs : {true, false}) {
                auto p = tryScheduleSeq(s, fs);
                if (!p.empty() && (best.empty() || p.size() < best.size())) best = std::move(p);
            }
        };
        consider(ordSeq);

        // Min-live greedy randomized retries
        for (int att = 0; att < 24 && best.empty(); att++) {
            unordered_map<u64, int> ucnt;
            for (u64 v : keep) {
                auto& a = def.at(v);
                ucnt[a[1]]++;
                if (a[2] != a[1]) ucnt[a[2]]++;
            }
            unordered_set<u64> done(starts), rem(keep);
            vector<u64> seq;
            while (!rem.empty()) {
                vector<u64> rdy;
                for (u64 v : rem) {
                    auto& a = def.at(v);
                    if (done.count(a[1]) && done.count(a[2])) rdy.push_back(v);
                }
                if (rdy.empty()) break;
                u64 pick = rdy[0];
                pair<int, u64> bScore = {999, ~0ULL};
                for (u64 v : rdy) {
                    auto& a = def.at(v);
                    int dlt = (ucnt[v] > 0 ? 1 : 0) - (!starts.count(a[1]) && ucnt[a[1]] == 1 ? 1 : 0)
                            - (a[2] != a[1] && !starts.count(a[2]) && ucnt[a[2]] == 1 ? 1 : 0);
                    pair<int, u64> sc = {dlt, att == 0 ? v : rng.next()};
                    if (sc < bScore) { bScore = sc; pick = v; }
                }
                rem.erase(pick); done.insert(pick); seq.push_back(pick);
                auto& a = def.at(pick);
                ucnt[a[1]]--;
                if (a[2] != a[1]) ucnt[a[2]]--;
            }
            if (seq.size() == keep.size()) consider(seq);
        }
        return best;
    }
};

// ==================== HOST S0+S1 BUILDER & EXACT CONE MATERIALIZER ====================

struct HostDict {
    u64 lim = 0;
    vector<DictEntry> e;
    vector<u64> packedMeta;
    unordered_map<u64, int> s1Map;
    vector<int> smallS1;
    vector<int> divs;
    int n0 = 0, n1 = 0;

    void buildS1(const vector<u64>& kv, u64 limitVal) {
        lim = limitVal;
        e.clear(); packedMeta.clear(); s1Map.clear(); smallS1.clear(); divs.clear();
        s1Map.reserve(32768);
        auto addE = [&](u64 v, int a, int b, char op, int c) {
            if (v == 0 || v > lim || (int)e.size() >= 60000) return;
            if (s1Map.find(v) != s1Map.end()) return;
            int id = (int)e.size();
            s1Map[v] = id;
            e.push_back({v, a, b, op, c});
            u64 opC = op == '+' ? 1 : op == '-' ? 2 : op == '*' ? 3 : op == '/' ? 4 : 0;
            packedMeta.push_back(packMeta(c, opC, a < 0 ? 0 : a, b < 0 ? 0 : b));
        };
        for (u64 v : kv) addE(v, -1, -1, 0, 0);
        n0 = (int)e.size();
        for (int i = 0; i < n0; i++) {
            for (int j = 0; j <= i; j++) {
                u64 x = e[i].v, y = e[j].v;
                int ia = i, ib = j;
                if (x < y) { swap(x, y); swap(ia, ib); }
                if (x <= lim - y) addE(x + y, ia, ib, '+', 1);
                if (x > y)        addE(x - y, ia, ib, '-', 1);
                if (y > 1 && x <= lim / y) addE(x * y, ia, ib, '*', 1);
                if (y > 1 && x % y == 0)   addE(x / y, ia, ib, '/', 1);
            }
        }
        n1 = (int)e.size();
        for (int i = 0; i < n1; i++) {
            if (i >= n0 && e[i].v >= 2 && e[i].v < (1ULL << 24)) smallS1.push_back(i);
            if (e[i].v >= 2 && e[i].v < (1ULL << 22) && (int)divs.size() < 1200) divs.push_back(i);
        }
    }
};

using Cone = vector<pair<u64, array<u64, 3>>>;

// Materialize value `val` from either S0/S1 or a GPU/CPU S2 metadata word!
static bool emitDictValue(
    u64 val,
    u64 metaWord,
    const HostDict& hd,
    unordered_set<u64>& curHave,
    Cone& outCone
) {
    if (curHave.count(val)) return true;
    auto it = hd.s1Map.find(val);
    if (it != hd.s1Map.end()) {
        const auto& en = hd.e[it->second];
        if (en.cost == 0) return true;
        u64 va = hd.e[en.a].v, vb = hd.e[en.b].v;
        if (!curHave.count(va) || !curHave.count(vb)) return false;
        curHave.insert(val);
        outCone.push_back({val, {(u64)en.op, va, vb}});
        return true;
    }
    if (metaWord == ~0ULL || metaCost(metaWord) != 2) return false;
    int ia = metaA(metaWord), ib = metaB(metaWord);
    char op = metaOp(metaWord);
    if (ia < 0 || ia >= hd.n1 || ib < 0 || ib >= hd.n1 || !op) return false;
    u64 va = hd.e[ia].v, vb = hd.e[ib].v;
    if (!emitDictValue(va, ~0ULL, hd, curHave, outCone)) return false;
    if (!emitDictValue(vb, ~0ULL, hd, curHave, outCone)) return false;
    u64 check = op == '+' ? va + vb : op == '-' ? va - vb : op == '*' ? va * vb : (vb ? va / vb : 0);
    if (check != val) return false;
    curHave.insert(val);
    outCone.push_back({val, {(u64)op, va, vb}});
    return true;
}

int main(int argc, char** argv) {
    double secsPerPuzzle = 2.5;
    u64 seed = 20260777ULL;
    string seedOutFile;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--time" && i + 1 < argc) secsPerPuzzle = atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--seed-out" && i + 1 < argc) seedOutFile = argv[++i];
    }

    ofstream seedOf;
    if (!seedOutFile.empty()) seedOf.open(seedOutFile, ios::app);

#ifdef __CUDACC__
    GpuContext gpu;
    gpu.init();
    int* d_divs = nullptr;
    if (gpu.ok) cudaMalloc(&d_divs, 2048 * sizeof(int));
#endif

    ios::sync_with_stdio(false);
    Puzzle P;
    u64 pIdx = 0;

    while (readPuzzle(cin, P)) {
        if (!verifyProgExact(P, P.prog)) continue;
        double t0 = now_sec();
        Rng rng(seed ^ (hash<string>{}(P.id) + (++pIdx) * 31337ULL));
        DagState st(P);
        st.pruneToTargets();
        int origLen = (int)P.prog.size();
        vector<array<int, 4>> bestProg = P.prog;
        int bestLen = origLen;
        int minClosure = (int)st.def.size();
        vector<u64> minClosureVals = st.order;

        auto acceptState = [&](DagState&& cand) -> bool {
            cand.pruneToTargets();
            bool shrunk = false;
            if ((int)cand.def.size() < minClosure) {
                minClosure = (int)cand.def.size();
                minClosureVals = cand.order;
            }
            auto cp = cand.compileBest(rng);
            if (!cp.empty() && (int)cp.size() < bestLen) {
                bestLen = (int)cp.size();
                bestProg = std::move(cp);
                st = std::move(cand);
                shrunk = true;
            } else if ((int)cand.def.size() < (int)st.def.size()) {
                st = std::move(cand);
                shrunk = true;
            }
            return shrunk;
        };

        vector<u64> nonStartT;
        for (u64 t : P.targets) if (!st.starts.count(t)) nonStartT.push_back(t);
        sort(nonStartT.begin(), nonStartT.end());
        nonStartT.erase(unique(nonStartT.begin(), nonStartT.end()), nonStartT.end());

        HostDict hd;
        bool improvedRound = true;
        int pass = 0;
        while (improvedRound && pass < 3 && now_sec() - t0 < secsPerPuzzle) {
            improvedRound = false;
            pass++;
            for (u64 T : nonStartT) {
                if (now_sec() - t0 > secsPerPuzzle) break;
                unordered_set<u64> keep;
                map<u64, array<u64, 3>> reDef;
                if (!st.hyperClosureExcept({T}, keep, reDef)) continue;
                int f = (int)st.def.size() - (int)keep.size();
                if (f <= 2) continue; // Onlycones >= 3 can strictly improve beyond trivial S1

                vector<u64> kv(st.starts.begin(), st.starts.end());
                kv.insert(kv.end(), keep.begin(), keep.end());
                sort(kv.begin(), kv.end());
                hd.buildS1(kv, P.L);
                int maxAllowed = f - 1;

                // Direct 1-op check
                auto it1 = hd.s1Map.find(T);
                if (it1 != hd.s1Map.end() && hd.e[it1->second].cost <= maxAllowed) {
                    unordered_set<u64> curHave(kv.begin(), kv.end());
                    Cone c;
                    if (emitDictValue(T, ~0ULL, hd, curHave, c) && (int)c.size() <= maxAllowed) {
                        DagState nxt = st;
                        nxt.def = reDef;
                        for (auto& [v, df] : c) { nxt.def[v] = df; nxt.order.push_back(v); }
                        if (acceptState(std::move(nxt))) { improvedRound = true; continue; }
                    }
                }

#ifdef __CUDACC__
                if (gpu.ok && hd.n1 <= gpu.maxN1) {
                    vector<u64> hv(hd.n1);
                    for (int i = 0; i < hd.n1; i++) hv[i] = hd.e[i].v;
                    cudaMemcpy(gpu.d_v, hv.data(), hd.n1 * sizeof(u64), cudaMemcpyHostToDevice);
                    cudaMemcpy(gpu.d_meta, hd.packedMeta.data(), hd.n1 * sizeof(u64), cudaMemcpyHostToDevice);
                    if (!hd.smallS1.empty()) {
                        cudaMemcpy(gpu.d_smallS1, hd.smallS1.data(), hd.smallS1.size() * sizeof(int), cudaMemcpyHostToDevice);
                    }
                    if (!hd.divs.empty()) {
                        cudaMemcpy(d_divs, hd.divs.data(), hd.divs.size() * sizeof(int), cudaMemcpyHostToDevice);
                    }

                    clearUsedSlotsKernel<<<(unsigned)((gpu.nSlots + 255) / 256), 256>>>(gpu.d_keys, gpu.d_vals, gpu.nSlots);
                    insertBaseEntriesKernel<<<(hd.n1 + 255) / 256, 256>>>(gpu.d_keys, gpu.d_vals, gpu.mask, gpu.d_v, gpu.d_meta, hd.n1);

                    u64 totalS2Work = (u64)(hd.n1 - hd.n0) * (u64)hd.n0
                                    + (u64)min((int)hd.smallS1.size(), 2048) * (u64)(hd.n1 - hd.n0);
                    if (totalS2Work > 0) {
                        expandFullS2Kernel<<<(unsigned)((totalS2Work + 255) / 256), 256>>>(
                            gpu.d_keys, gpu.d_vals, gpu.mask, gpu.d_v, hd.n0, hd.n1,
                            gpu.d_smallS1, (int)hd.smallS1.size(), P.L
                        );
                    }

                    int zero = 0;
                    cudaMemcpy(gpu.d_hitCnt, &zero, sizeof(int), cudaMemcpyHostToDevice);

                    u64 wqThreads = (u64)hd.n1 * 97ULL;
                    mitmWideQuotientKernel<<<(unsigned)((wqThreads + 255) / 256), 256>>>(
                        gpu.d_keys, gpu.d_vals, gpu.mask, gpu.d_v, hd.n0, hd.n1,
                        T, P.L, maxAllowed, gpu.d_hits, gpu.d_hitCnt, gpu.maxHits
                    );

                    u64 lrThreads = (u64)hd.n1 * (u64)hd.divs.size();
                    if (lrThreads > 0) {
                        mitmLargeRemainderDivKernel<<<(unsigned)((lrThreads + 255) / 256), 256>>>(
                            gpu.d_keys, gpu.d_vals, gpu.mask, gpu.d_v, hd.n0, hd.n1,
                            d_divs, (int)hd.divs.size(), T, P.L, maxAllowed,
                            gpu.d_hits, gpu.d_hitCnt, gpu.maxHits
                        );
                    }

                    int hitCnt = 0;
                    cudaMemcpy(&hitCnt, gpu.d_hitCnt, sizeof(int), cudaMemcpyDeviceToHost);
                    hitCnt = min(hitCnt, gpu.maxHits);
                    if (hitCnt > 0) {
                        vector<WitnessHit> hits(hitCnt);
                        cudaMemcpy(hits.data(), gpu.d_hits, hitCnt * sizeof(WitnessHit), cudaMemcpyDeviceToHost);
                        sort(hits.begin(), hits.end(), [](const WitnessHit& a, const WitnessHit& b) {
                            return a.estOps < b.estOps;
                        });

                        // Helper to fetch S2 meta word from GPU hash table for a specific value
                        auto fetchGpuMeta = [&](u64 val) -> u64 {
                            if (hd.s1Map.count(val)) return ~0ULL;
                            u64 slot = mix64(val) & gpu.mask;
                            for (int pr = 0; pr < 24; pr++) {
                                unsigned long long k = 0, mv = ~0ULL;
                                cudaMemcpy(&k, gpu.d_keys + slot, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                                if (k == val) {
                                    cudaMemcpy(&mv, gpu.d_vals + slot, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                                    return (u64)mv;
                                }
                                if (k == 0ULL) break;
                                slot = (slot + 1ULL) & gpu.mask;
                            }
                            return ~0ULL;
                        };

                        Cone bestC;
                        int bestCSz = maxAllowed + 1;
                        int checked = 0;
                        for (const auto& h : hits) {
                            if (checked++ > 96) break;
                            unordered_set<u64> curHave(kv.begin(), kv.end());
                            Cone c;
                            if (h.kind == 2ULL && h.signMode == 4) {
                                if (!emitDictValue(h.v1, fetchGpuMeta(h.v1), hd, curHave, c)) continue;
                                if (!emitDictValue(h.v2, fetchGpuMeta(h.v2), hd, curHave, c)) continue;
                                if (!curHave.count(T)) { curHave.insert(T); c.push_back({T, {(u64)'*', h.v1, h.v2}}); }
                            } else if (h.kind == 3ULL) {
                                u64 m = h.v1, q = h.v2, r = h.v3;
                                if (m > P.L / q) continue;
                                u64 w = m * q;
                                if (w == 0 || w > P.L) continue;
                                if (!emitDictValue(m, fetchGpuMeta(m), hd, curHave, c)) continue;
                                if (!emitDictValue(q, fetchGpuMeta(q), hd, curHave, c)) continue;
                                if (!emitDictValue(r, fetchGpuMeta(r), hd, curHave, c)) continue;
                                if (!curHave.count(w)) { curHave.insert(w); c.push_back({w, {(u64)'*', m, q}}); }
                                if (!curHave.count(T)) {
                                    if (h.signMode == 1 && w + r == T) c.push_back({T, {(u64)'+', w, r}});
                                    else if (h.signMode == 2 && w > r && w - r == T) c.push_back({T, {(u64)'-', w, r}});
                                    else if (h.signMode == 3 && r > w && r - w == T) c.push_back({T, {(u64)'-', r, w}});
                                    else continue;
                                    curHave.insert(T);
                                }
                            } else continue;

                            if ((int)c.size() < bestCSz) {
                                bestCSz = (int)c.size();
                                bestC = std::move(c);
                            }
                        }

                        if (!bestC.empty() && bestCSz <= maxAllowed) {
                            DagState nxt = st;
                            nxt.def = reDef;
                            for (auto& [v, df] : bestC) { nxt.def[v] = df; nxt.order.push_back(v); }
                            if (acceptState(std::move(nxt))) { improvedRound = true; continue; }
                        }
                    }
                }
#else
                // Multi-core CPU Host Fallback: Exhaustive Large-Offset S1-Remainder Division into S1!
                Cone bestC;
                int bestCSz = maxAllowed + 1;
                for (int ri = 0; ri < hd.n1; ri++) {
                    u64 r = hd.e[ri].v;
                    int cr = (ri < hd.n0) ? 0 : 1;
                    if (cr + 2 > maxAllowed) continue;
                    int divCap = min((int)hd.divs.size(), 320);
                    for (int di = 0; di < divCap; di++) {
                        int mi = hd.divs[di];
                        u64 m = hd.e[mi].v;
                        int cm = (mi < hd.n0) ? 0 : 1;
                        if (cr + cm + 2 > maxAllowed + 1) continue;
                        auto tryQ = [&](u64 q, int mode) {
                            auto itQ = hd.s1Map.find(q);
                            if (itQ == hd.s1Map.end()) return;
                            unordered_set<u64> curHave(kv.begin(), kv.end());
                            Cone c;
                            if (!emitDictValue(m, ~0ULL, hd, curHave, c)) return;
                            if (!emitDictValue(q, ~0ULL, hd, curHave, c)) return;
                            if (!emitDictValue(r, ~0ULL, hd, curHave, c)) return;
                            u64 w = m * q;
                            if (!curHave.count(w)) { curHave.insert(w); c.push_back({w, {(u64)'*', m, q}}); }
                            if (!curHave.count(T)) {
                                if (mode == 1) c.push_back({T, {(u64)'+', w, r}});
                                else if (mode == 2) c.push_back({T, {(u64)'-', w, r}});
                                else c.push_back({T, {(u64)'-', r, w}});
                                curHave.insert(T);
                            }
                            if ((int)c.size() < bestCSz) { bestCSz = (int)c.size(); bestC = std::move(c); }
                        };
                        if (T > r && (T - r) % m == 0) tryQ((T - r) / m, 1);
                        if (T <= P.L - r && (T + r) % m == 0) tryQ((T + r) / m, 2);
                        if (r > T && (r - T) % m == 0) tryQ((r - T) / m, 3);
                    }
                }
                if (!bestC.empty() && bestCSz <= maxAllowed) {
                    DagState nxt = st;
                    nxt.def = reDef;
                    for (auto& [v, df] : bestC) { nxt.def[v] = df; nxt.order.push_back(v); }
                    if (acceptState(std::move(nxt))) { improvedRound = true; continue; }
                }
#endif
            }
        }

        if (minClosure < origLen && seedOf.is_open()) {
            seedOf << "V " << P.id << " " << origLen << " " << minClosure << " "
                   << (minClosure - origLen) << " " << minClosure;
            for (u64 v : minClosureVals) seedOf << " " << v;
            seedOf << "\n";
            seedOf.flush();
        }
        if (bestLen < origLen && verifyProgExact(P, bestProg)) {
            cout << "R " << P.id << " " << origLen << " " << bestProg.size() << "\n";
            for (auto& ins : bestProg) cout << (char)ins[0] << " " << ins[1] << " " << ins[2] << " " << ins[3] << "\n";
            cout.flush();
        }
    }

#ifdef __CUDACC__
    if (d_divs) cudaFree(d_divs);
#endif
    return 0;
}
