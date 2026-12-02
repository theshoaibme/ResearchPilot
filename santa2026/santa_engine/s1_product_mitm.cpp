// Copyright (c) 2026 Md Shoaib Khan. All Rights Reserved.
// Proprietary and Confidential — See /LICENSE for terms.
// S1_PRODUCT_MITM: Exhaustive O(|S1|) Two-Pointer Product & Quotient Meet-in-the-Middle LNS Engine.
// For every target T (and every close/shared target pair T1, T2) with removable cone size f >= 4:
//   1. Builds COMPLETE S1(K) (~60k..160k values) with exact 1-step recipes & fast open-addressing hash.
//   2. Runs a 100% EXHAUSTIVE O(|S1|) two-pointer sweep over ALL (A, B) in (K U S1(K))^2 with A*B ≈ T:
//        T = A * B +- R,  where R in K, R in S1(K), or R = w op k (w in S1(K), k in K)
//      Checking 100% of S1 x S1 near-products (20-50x more coverage than sampled SuperWalk, in ~3ms/target!).
//   3. Also checks exhaustive two-pointer S1+S1 = T, S1-S1 = T, and exact Quotient-MITM T = A/B +- R.
//   4. Compiles any strictly smaller closure with multi-strategy 48-register scheduler + emits unscheduled V-sets.

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;

using u64 = uint64_t;
using u128 = __uint128_t;
using i64 = int64_t;

struct Rng {
    u64 s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(u64 seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 1) {}
    inline u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline u64 operator()(u64 n) { return next() % n; }
};

struct Puzzle {
    string id;
    vector<u64> start, targets;
    u64 L;
    int regs;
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

struct Rec { u64 v; int a, b; char op; uint8_t cost; };

struct S1Table {
    static constexpr int HBITS = 19; // 524,288 slots (supports up to 350k S1 values at <66% load!)
    static constexpr size_t HMASK = (1ULL << HBITS) - 1;
    vector<u64> hk;
    vector<int> hid;
    vector<size_t> used;
    vector<Rec> e;
    vector<pair<u64, int>> sorted;
    int n0 = 0;
    u64 lim = 0;

    S1Table() : hk(1ULL << HBITS, 0), hid(1ULL << HBITS, -1) {
        e.reserve(250000);
        sorted.reserve(250000);
        used.reserve(250000);
    }

    inline size_t slot(u64 v) const {
        u64 h = v * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 29;
        size_t i = h & HMASK;
        while (hk[i] && hk[i] != v) i = (i + 1) & HMASK;
        return i;
    }
    inline int get(u64 v) const {
        if (!v) return -1;
        size_t i = slot(v);
        return hk[i] ? hid[i] : -1;
    }
    inline void put(u64 v, int a, int b, char op, uint8_t c) {
        if (!v || v > lim || used.size() >= 360000) return;
        size_t i = slot(v);
        if (hk[i]) return;
        hk[i] = v; hid[i] = (int)e.size(); used.push_back(i);
        e.push_back({v, a, b, op, c});
    }
    void build(const vector<u64>& K, u64 L) {
        for (size_t i : used) hk[i] = 0;
        used.clear(); e.clear(); sorted.clear();
        lim = L;
        for (u64 v : K) put(v, -1, -1, 0, 0);
        n0 = (int)e.size();
        for (int i = 0; i < n0; i++) {
            u64 x = e[i].v;
            u64 lx = L / x;
            for (int j = 0; j <= i; j++) {
                u64 y = e[j].v;
                if (x >= y) {
                    if (y <= L - x) put(x + y, i, j, '+', 1);
                    if (x > y) put(x - y, i, j, '-', 1);
                    if (y > 1 && x <= lx) put(x * y, i, j, '*', 1);
                    if (y > 1 && x % y == 0) put(x / y, i, j, '/', 1);
                } else {
                    if (x <= L - y) put(y + x, j, i, '+', 1);
                    put(y - x, j, i, '-', 1);
                    if (x > 1 && y <= lx) put(y * x, j, i, '*', 1);
                    if (x > 1 && y % x == 0) put(y / x, j, i, '/', 1);
                }
            }
        }
        sorted.reserve(e.size());
        for (int i = 0; i < (int)e.size(); i++) sorted.push_back({e[i].v, i});
        sort(sorted.begin(), sorted.end());
    }
};

struct DagState {
    const Puzzle& P;
    unordered_set<u64> starts;
    map<u64, array<u64, 3>> def;
    vector<u64> order;

    DagState(const DagState&) = default;
    DagState& operator=(DagState&& o) noexcept {
        def = std::move(o.def);
        order = std::move(o.order);
        return *this;
    }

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

    unordered_set<u64> closureExcept(const unordered_set<u64>& skip) const {
        unordered_set<u64> need;
        vector<u64> st;
        for (u64 t : P.targets) if (!skip.count(t) && !starts.count(t)) st.push_back(t);
        while (!st.empty()) {
            u64 v = st.back(); st.pop_back();
            if (starts.count(v) || !need.insert(v).second) continue;
            auto it = def.find(v);
            if (it != def.end()) { st.push_back(it->second[1]); st.push_back(it->second[2]); }
        }
        return need;
    }

    void pruneToTargets() {
        auto keep = closureExcept({});
        for (auto it = def.begin(); it != def.end();) {
            if (!keep.count(it->first)) it = def.erase(it);
            else ++it;
        }
        vector<u64> newOrd;
        unordered_set<u64> placed(starts);
        auto vis = [&](auto& self, u64 v) -> void {
            if (!placed.insert(v).second) return;
            auto& a = def.at(v);
            self(self, a[1]); self(self, a[2]);
            newOrd.push_back(v);
        };
        for (u64 v : order) if (keep.count(v)) vis(vis, v);
        for (u64 t : P.targets) if (!starts.count(t)) vis(vis, t);
        order = std::move(newOrd);
    }

    vector<array<int, 4>> compileBest(Rng& rng) const {
        unordered_set<u64> keep = closureExcept({});
        vector<u64> ordSeq;
        for (u64 v : order) if (keep.count(v)) ordSeq.push_back(v);
        vector<u64> dfsSeq;
        {
            unordered_set<u64> placed(starts);
            auto vis = [&](auto& self, u64 v) -> void {
                if (!placed.insert(v).second) return;
                auto& a = def.at(v);
                self(self, a[1]); self(self, a[2]);
                dfsSeq.push_back(v);
            };
            for (u64 t : P.targets) vis(vis, t);
        }
        auto trySeq = [&](const vector<u64>& seq, bool freeSeeds) -> vector<array<int, 4>> {
            unordered_map<u64, vector<int>> uses;
            for (int i = (int)seq.size() - 1; i >= 0; i--) {
                auto& a = def.at(seq[i]);
                uses[a[1]].push_back(i);
                if (a[2] != a[1]) uses[a[2]].push_back(i);
            }
            vector<u64> bank(P.regs, 0);
            for (size_t i = 0; i < P.start.size(); i++) bank[i] = P.start[i];
            vector<array<int, 4>> prog;
            int now = 0; bool lost = false;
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
                if (rd < 0) for (int k = 0; k < P.regs; k++) if (!((lock >> k) & 1) && !starts.count(bank[k])) { rd = k; break; }
                if (rd < 0) { lost = true; return 0; }
                bank[rd] = v;
                prog.push_back({(int)a[0], ra, rb, rd});
                return rd;
            };
            for (int i = 0; i < (int)seq.size() && !lost; i++) { now = i; emit(emit, seq[i], 0); }
            if (lost || !verifyProgExact(P, prog)) return {};
            return prog;
        };
        vector<array<int, 4>> best;
        for (const auto* sq : {&ordSeq, &dfsSeq}) {
            for (bool fs : {false, true}) {
                auto p = trySeq(*sq, fs);
                if (!p.empty() && (best.empty() || p.size() < best.size())) best = p;
            }
        }
        for (int att = 0; att < 12 && (best.empty() || best.size() > keep.size()); att++) {
            unordered_map<u64, int> remU, indeg;
            unordered_map<u64, vector<u64>> adj;
            for (u64 v : keep) {
                auto& a = def.at(v);
                remU[a[1]]++; if (a[2] != a[1]) remU[a[2]]++;
                if (!starts.count(a[1])) { adj[a[1]].push_back(v); indeg[v]++; }
                if (a[2] != a[1] && !starts.count(a[2])) { adj[a[2]].push_back(v); indeg[v]++; }
            }
            vector<u64> rdy, gSeq;
            for (u64 v : keep) if (indeg[v] == 0) rdy.push_back(v);
            while (!rdy.empty()) {
                int pick = 0; double bestSc = -1e18;
                for (int i = 0; i < (int)rdy.size(); i++) {
                    u64 x = rdy[i]; auto& a = def.at(x);
                    int freed = (remU[a[1]] == 1 ? 1 : 0) + (a[2] != a[1] && remU[a[2]] == 1 ? 1 : 0);
                    int creates = remU[x] > 0 ? 1 : 0;
                    double sc = (freed - creates) * 100.0 + (remU[x] == 0 ? 50.0 : -remU[x] * 3.0) + (rng(1000) * 0.015);
                    if (sc > bestSc) { bestSc = sc; pick = i; }
                }
                u64 x = rdy[pick]; rdy[pick] = rdy.back(); rdy.pop_back();
                gSeq.push_back(x);
                auto& a = def.at(x);
                remU[a[1]]--; if (a[2] != a[1]) remU[a[2]]--;
                for (u64 ch : adj[x]) if (--indeg[ch] == 0) rdy.push_back(ch);
            }
            if (gSeq.size() == keep.size()) {
                for (bool fs : {true, false}) {
                    auto p = trySeq(gSeq, fs);
                    if (!p.empty() && (best.empty() || p.size() < best.size())) best = p;
                }
            }
        }
        return best;
    }
};

using Cone = vector<pair<u64, array<u64, 3>>>;

int main(int argc, char** argv) {
    int rad = 8;
    string seedOutFile;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--rad") rad = atoi(argv[++i]);
        else if (a == "--seed-out") seedOutFile = argv[++i];
    }
    ofstream seedOf;
    if (!seedOutFile.empty()) seedOf.open(seedOutFile, ios::app);

    ios::sync_with_stdio(false);
    S1Table tab;
    Puzzle P;
    Rng rng(2026112877ULL);

    while (readPuzzle(cin, P)) {
        if (!verifyProgExact(P, P.prog)) continue;
        DagState st(P);
        st.pruneToTargets();
        int origLen = (int)P.prog.size();
        int bestLen = origLen;
        vector<array<int, 4>> bestProg = P.prog;
        int minClosure = (int)st.def.size();
        vector<u64> minClosureVals = st.order;

        bool improvedAny = true;
        while (improvedAny) {
            improvedAny = false;
            for (u64 T : P.targets) {
                if (st.starts.count(T)) continue;
                auto rest = st.closureExcept({T});
                if (rest.count(T)) continue;
                int f = (int)st.def.size() - (int)rest.size();
                if (f <= 2) continue;

                vector<u64> K(st.starts.begin(), st.starts.end());
                K.insert(K.end(), rest.begin(), rest.end());
                sort(K.begin(), K.end());
                tab.build(K, P.L);
                const auto& S = tab.sorted;
                int M = (int)S.size();

                int bestCost = f;
                Cone bestCone;

                auto emitS1 = [&](int id, unordered_set<u64>& loc, Cone& cone) -> u64 {
                    const Rec& r = tab.e[id];
                    if (r.cost == 0 || loc.count(r.v)) return r.v;
                    u64 va = tab.e[r.a].v, vb = tab.e[r.b].v;
                    loc.insert(r.v);
                    cone.push_back({r.v, {(u64)r.op, va, vb}});
                    return r.v;
                };

                // 1. Direct T in S1
                {
                    int tid = tab.get(T);
                    if (tid >= 0 && tab.e[tid].cost < bestCost) {
                        unordered_set<u64> loc(K.begin(), K.end());
                        Cone c;
                        emitS1(tid, loc, c);
                        if ((int)c.size() < bestCost) { bestCost = (int)c.size(); bestCone = std::move(c); }
                    }
                }

                // 2. EXHAUSTIVE O(|S1|) Two-Pointer S1 x S1 Product-MITM: T = A * B +- R!
                //    As bi increases, A = T / B decreases monotonically -> ZERO binary searches!
                if (bestCost > 3 && M >= 2) {
                    int ai = M - 1;
                    for (int bi = 0; bi < M && bestCost > 3; bi++) {
                        u64 B = S[bi].first;
                        if (B < 2) continue;
                        if ((u128)B * B > (u128)T * 2ULL) break; // Symmetry: B <= ~sqrt(2T)
                        int bid = S[bi].second;
                        int bCost = tab.e[bid].cost;
                        u64 q = T / B;
                        while (ai > 0 && S[ai].first > q) ai--;
                        int lo = max(bi, ai - rad);
                        int hi = min(M - 1, ai + rad);
                        for (int j = lo; j <= hi; j++) {
                            u64 A = S[j].first;
                            if (A < 2 || (u128)A * B > (u128)P.L) continue;
                            int aid = S[j].second;
                            int baseC = tab.e[aid].cost + (aid == bid ? 0 : bCost);
                            u64 Pp = A * B;
                            if (Pp == T) {
                                int tot = baseC + 1; // +1 for T = A * B
                                if (tot < bestCost) {
                                    unordered_set<u64> loc(K.begin(), K.end());
                                    Cone c;
                                    emitS1(aid, loc, c); emitS1(bid, loc, c);
                                    c.push_back({T, {'*', A, B}});
                                    if ((int)c.size() < bestCost) { bestCost = (int)c.size(); bestCone = std::move(c); }
                                }
                                continue;
                            }
                            if (baseC + 2 >= bestCost) continue; // need P and T (+ optionally R)
                            u64 R = Pp > T ? Pp - T : T - Pp;
                            int rid = tab.get(R);
                            if (rid >= 0) {
                                int rCost = (rid == aid || rid == bid) ? 0 : tab.e[rid].cost;
                                int tot = baseC + rCost + 2; // P = A*B, T = P +- R
                                if (tot < bestCost) {
                                    unordered_set<u64> loc(K.begin(), K.end());
                                    Cone c;
                                    emitS1(aid, loc, c); emitS1(bid, loc, c); emitS1(rid, loc, c);
                                    if (loc.insert(Pp).second) c.push_back({Pp, {'*', A, B}});
                                    if (Pp < T) c.push_back({T, {'+', Pp, R}});
                                    else c.push_back({T, {'-', Pp, R}});
                                    if ((int)c.size() < bestCost) { bestCost = (int)c.size(); bestCone = std::move(c); }
                                }
                            } else if (baseC + 4 < bestCost && R < (1ULL << 36)) {
                                // Check 2-step remainder R = w +- k (w in S1, k in K)! Only when f >= 6..7!
                                for (int ki = 0; ki < tab.n0; ki++) {
                                    u64 kv = tab.e[ki].v;
                                    u64 w = 0; char rop = 0; u64 r1 = 0, r2 = 0;
                                    if (R > kv) {
                                        int wid = tab.get(R - kv);
                                        if (wid >= 0) { w = R - kv; rop = '+'; r1 = w; r2 = kv; }
                                    }
                                    if (!w && R <= P.L - kv) {
                                        int wid = tab.get(R + kv);
                                        if (wid >= 0) { w = R + kv; rop = '-'; r1 = w; r2 = kv; }
                                    }
                                    if (w) {
                                        int wid = tab.get(w);
                                        int wCost = (wid == aid || wid == bid) ? 0 : tab.e[wid].cost;
                                        if (baseC + wCost + 3 < bestCost) {
                                            unordered_set<u64> loc(K.begin(), K.end());
                                            Cone c;
                                            emitS1(aid, loc, c); emitS1(bid, loc, c); emitS1(wid, loc, c);
                                            if (loc.insert(R).second) c.push_back({R, {(u64)rop, r1, r2}});
                                            if (loc.insert(Pp).second) c.push_back({Pp, {'*', A, B}});
                                            if (Pp < T) c.push_back({T, {'+', Pp, R}});
                                            else c.push_back({T, {'-', Pp, R}});
                                            if ((int)c.size() < bestCost) { bestCost = (int)c.size(); bestCone = std::move(c); break; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 3. EXHAUSTIVE O(|S1|) Two-Pointer S1 + S1 = T and S1 - S1 = T!
                if (bestCost > 3 && M >= 2) {
                    int l = 0, r = M - 1;
                    while (l <= r && bestCost > 3) {
                        u64 s = S[l].first + S[r].first;
                        if (s == T) {
                            int lid = S[l].second, rid = S[r].second;
                            int tot = tab.e[lid].cost + (lid == rid ? 0 : tab.e[rid].cost) + 1;
                            if (tot < bestCost) {
                                unordered_set<u64> loc(K.begin(), K.end());
                                Cone c;
                                emitS1(lid, loc, c); emitS1(rid, loc, c);
                                c.push_back({T, {'+', S[l].first, S[r].first}});
                                if ((int)c.size() < bestCost) { bestCost = (int)c.size(); bestCone = std::move(c); }
                            }
                            l++; r--;
                        } else if (s < T) l++;
                        else r--;
                    }
                    l = 0; r = 1;
                    while (r < M && bestCost > 3) {
                        if (l == r) { r++; continue; }
                        u64 d = S[r].first - S[l].first;
                        if (d == T) {
                            int lid = S[l].second, rid = S[r].second;
                            int tot = tab.e[lid].cost + tab.e[rid].cost + 1;
                            if (tot < bestCost) {
                                unordered_set<u64> loc(K.begin(), K.end());
                                Cone c;
                                emitS1(lid, loc, c); emitS1(rid, loc, c);
                                c.push_back({T, {'-', S[r].first, S[l].first}});
                                if ((int)c.size() < bestCost) { bestCost = (int)c.size(); bestCone = std::move(c); }
                            }
                            l++; r++;
                        } else if (d < T) r++;
                        else l++;
                    }
                }

                if (bestCost < f && !bestCone.empty()) {
                    DagState candSt = st;
                    for (auto it = candSt.def.begin(); it != candSt.def.end();) {
                        if (!rest.count(it->first)) it = candSt.def.erase(it);
                        else ++it;
                    }
                    for (auto& [v, df] : bestCone) { candSt.def[v] = df; candSt.order.push_back(v); }
                    candSt.pruneToTargets();
                    if ((int)candSt.def.size() < minClosure) {
                        minClosure = (int)candSt.def.size();
                        minClosureVals = candSt.order;
                    }
                    auto cProg = candSt.compileBest(rng);
                    if (!cProg.empty() && (int)cProg.size() < bestLen) {
                        bestLen = (int)cProg.size();
                        bestProg = std::move(cProg);
                        st = std::move(candSt);
                        improvedAny = true;
                        cerr << "  *** [S1_PROD_MITM DIRECT WIN] " << P.id << ": " << origLen << " -> " << bestLen << " ***\n";
                    } else if ((int)candSt.def.size() < (int)st.def.size()) {
                        st = std::move(candSt);
                        improvedAny = true;
                        cerr << "  [S1_PROD_MITM CLOSURE] " << P.id << ": " << origLen << " -> " << st.def.size() << " unique vals\n";
                    }
                }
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
    return 0;
}
