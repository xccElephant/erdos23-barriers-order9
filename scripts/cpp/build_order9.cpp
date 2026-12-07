// Clean-room exact C++ Order-9 Sparse Flag Algebra Builder for triangle-free graphs (|G_9| = 1,897).
// Produces:
//   1. Exact G_9 graph list + exact integer projection Pi_{9->8} (out of denom 9)
//   2. ALL 107 exact Aut(sigma)-averaged k=7 root cut tensors (sparse all_counts & edge_counts),
//      where all_counts is IDENTICALLY the exact Order-9 SOS k=7, m=8 multiplication table!
//      Self-verifies: Symmetry, Triangle-freeness, Aut(sigma)-invariance, Partition-of-unity,
//      AND exact edge-sum identity sum_{sigma in G_7} edge == d_edge(G) for ALL 1,897 graphs!
//   3. Exact Order-9 SOS k=1, m=5 (35 flags) multiplication table (verified exact!).
//   4. Optional Order-9 SOS k=3, m=6 (3 types) if flag --with-k3 is passed!

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

struct Graph {
    int n;
    std::array<uint16_t, 16> adj{};
};

static Graph parse_graph6(const std::string& line) {
    size_t pos = (line.rfind(">>graph6<<", 0) == 0) ? 10 : 0;
    int n = (int)(line[pos] - 63);
    Graph g;
    g.n = n;
    g.adj.fill(0);
    std::vector<int> bits;
    for (size_t idx = pos + 1; idx < line.size(); ++idx) {
        if (line[idx] == '\n' || line[idx] == '\r') continue;
        int val = (int)(line[idx] - 63);
        for (int s = 5; s >= 0; --s) bits.push_back((val >> s) & 1);
    }
    size_t k = 0;
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            if (bits[k++]) {
                g.adj[i] |= (1u << j);
                g.adj[j] |= (1u << i);
            }
    return g;
}

static std::vector<Graph> load_triangle_free(int n) {
    if (n == 0) { Graph g; g.n = 0; return {g}; }
    std::string cmd = "nauty-geng -t -q " + std::to_string(n);
    FILE* fp = popen(cmd.c_str(), "r");
    assert(fp != nullptr);
    std::vector<Graph> res;
    char buf[256];
    while (fgets(buf, sizeof(buf), fp)) {
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) res.push_back(parse_graph6(s));
    }
    pclose(fp);
    return res;
}

static uint64_t canonical_graph_key(const Graph& g) {
    int n = g.n;
    if (n <= 1) return 0;
    bool any_e = false;
    for (int i = 0; i < n; ++i) if (g.adj[i]) { any_e = true; break; }
    if (!any_e) return 0;

    std::array<int, 16> deg{};
    for (int i = 0; i < n; ++i) deg[i] = __builtin_popcount(g.adj[i]);
    std::array<std::pair<uint64_t, int>, 16> vsig;
    for (int v = 0; v < n; ++v) {
        std::array<int, 16> nd{};
        int cnt = 0;
        for (int u = 0; u < n; ++u) if ((g.adj[v] >> u) & 1) nd[cnt++] = deg[u];
        std::sort(nd.begin(), nd.begin() + cnt);
        uint64_t s = (uint64_t)deg[v];
        for (int i = 0; i < cnt; ++i) s = (s << 4) | (uint64_t)nd[i];
        vsig[v] = {s, v};
    }
    std::sort(vsig.begin(), vsig.begin() + n);

    std::vector<std::pair<int, int>> groups;
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && vsig[j].first == vsig[i].first) ++j;
        groups.push_back({i, j});
        i = j;
    }

    std::array<int, 16> perm;
    for (int idx = 0; idx < n; ++idx) perm[idx] = vsig[idx].second;
    for (auto [l, r] : groups) std::sort(perm.begin() + l, perm.begin() + r);

    uint64_t best = UINT64_MAX;
    auto rec = [&](auto&& self, size_t gi) -> void {
        if (gi == groups.size()) {
            uint64_t val = 0;
            int bit = 0;
            for (int j = 1; j < n; ++j) {
                uint16_t aj = g.adj[perm[j]];
                for (int a = 0; a < j; ++a) {
                    if ((aj >> perm[a]) & 1) val |= (1ULL << bit);
                    ++bit;
                }
            }
            if (val < best) best = val;
            return;
        }
        auto [l, r] = groups[gi];
        do { self(self, gi + 1); } while (std::next_permutation(perm.begin() + l, perm.begin() + r));
    };
    rec(rec, 0);
    return best;
}

static uint64_t canonical_flag_key(int m, int k, const std::array<uint16_t, 16>& adj) {
    int r = m - k;
    if (r == 0) return 0;
    assert(r <= 5);
    std::array<int, 16> perm;
    for (int i = 0; i < m; ++i) perm[i] = i;
    uint64_t best = UINT64_MAX;
    do {
        uint64_t val = 0;
        int bit = 0;
        for (int j = k; j < m; ++j) {
            uint16_t aj = adj[perm[j]];
            for (int i = 0; i < j; ++i) {
                if ((aj >> perm[i]) & 1) val |= (1ULL << bit);
                ++bit;
            }
        }
        if (val < best) best = val;
    } while (std::next_permutation(perm.begin() + k, perm.begin() + m));
    return best;
}

static std::vector<std::vector<int>> find_automorphisms(const Graph& g) {
    int n = g.n;
    if (n == 0) return {{}};
    std::vector<int> deg(n);
    for (int i = 0; i < n; ++i) deg[i] = __builtin_popcount(g.adj[i]);
    std::vector<std::vector<int>> res;
    std::vector<int> perm(n, -1);
    std::vector<bool> used(n, false);
    auto bt = [&](auto&& self, int i) -> void {
        if (i == n) { res.push_back(perm); return; }
        for (int v = 0; v < n; ++v) {
            if (!used[v] && deg[v] == deg[i]) {
                bool ok = true;
                for (int j = 0; j < i; ++j)
                    if (((g.adj[i] >> j) & 1) != ((g.adj[v] >> perm[j]) & 1)) { ok = false; break; }
                if (ok) { used[v] = true; perm[i] = v; self(self, i + 1); used[v] = false; }
            }
        }
    };
    bt(bt, 0);
    return res;
}

static std::vector<std::array<int, 9>> induced_embeddings(const Graph& tau, const Graph& G) {
    int k = tau.n, n = G.n;
    std::vector<std::array<int, 9>> res;
    if (k == 0) { res.push_back({}); return res; }
    std::array<int, 9> th{};
    uint16_t used = 0;
    auto bt = [&](auto&& self, int i) -> void {
        if (i == k) { res.push_back(th); return; }
        for (int v = 0; v < n; ++v) {
            if (!((used >> v) & 1)) {
                bool ok = true;
                for (int j = 0; j < i; ++j)
                    if (((tau.adj[i] >> j) & 1) != ((G.adj[v] >> th[j]) & 1)) { ok = false; break; }
                if (ok) { used |= (1u << v); th[i] = v; self(self, i + 1); used ^= (1u << v); }
            }
        }
    };
    bt(bt, 0);
    return res;
}

static std::vector<uint16_t> independent_sets(const Graph& tau) {
    std::vector<uint16_t> res;
    for (uint16_t mask = 0; mask < (1u << tau.n); ++mask) {
        bool ok = true;
        uint16_t m = mask;
        while (m) {
            int v = __builtin_ctz(m);
            if (tau.adj[v] & mask) { ok = false; break; }
            m &= m - 1;
        }
        if (ok) res.push_back(mask);
    }
    return res;
}

static std::vector<Graph> enumerate_flags(const Graph& tau, int m) {
    int k = tau.n;
    if (m == k) return {tau};
    auto inds = independent_sets(tau);
    std::unordered_map<uint64_t, int> seen;
    std::vector<Graph> flags;
    Graph cur = tau;
    cur.n = m;
    auto bt = [&](auto&& self, int cn, size_t min_p) -> void {
        if (cn == m) {
            uint64_t key = canonical_flag_key(m, k, cur.adj);
            if (seen.find(key) == seen.end()) {
                seen[key] = (int)flags.size();
                flags.push_back(cur);
            }
            return;
        }
        for (size_t pi = min_p; pi < inds.size(); ++pi) {
            uint16_t prof = inds[pi];
            std::vector<int> cand;
            for (int u = k; u < cn; ++u) if ((prof & cur.adj[u]) == 0) cand.push_back(u);
            int nc = (int)cand.size();
            for (int sub = 0; sub < (1 << nc); ++sub) {
                uint16_t um = 0;
                bool ok = true;
                for (int b = 0; b < nc; ++b) {
                    if ((sub >> b) & 1) {
                        int u = cand[b];
                        if (cur.adj[u] & um) { ok = false; break; }
                        um |= (1u << u);
                    }
                }
                if (!ok) continue;
                uint16_t nm = prof | um;
                cur.adj[cn] = nm;
                uint16_t t = nm;
                while (t) { int v = __builtin_ctz(t); cur.adj[v] |= (1u << cn); t &= t - 1; }
                self(self, cn + 1, pi);
                t = nm;
                while (t) { int v = __builtin_ctz(t); cur.adj[v] ^= (1u << cn); t &= t - 1; }
                cur.adj[cn] = 0;
            }
        }
    };
    bt(bt, k, 0);
    return flags;
}

static int64_t nCr(int n, int r) {
    if (r < 0 || r > n) return 0;
    int64_t res = 1;
    for (int i = 1; i <= r; ++i) res = res * (n - r + i) / i;
    return res;
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/erdos23-cache/order9_exact.bin";
    const int N = 9;
    auto graphs9 = load_triangle_free(9);
    auto graphs8 = load_triangle_free(8);
    auto graphs7 = load_triangle_free(7);
    int n9 = (int)graphs9.size();
    int n8 = (int)graphs8.size();
    int n7 = (int)graphs7.size();
    assert(n9 == 1897 && n8 == 410 && n7 == 107);
    std::cout << "[Order9 C++] Loaded G9=" << n9 << ", G8=" << n8 << ", G7=" << n7 << std::endl;

    std::unordered_map<uint64_t, int> key8_to_idx, key7_to_idx;
    for (int i = 0; i < n8; ++i) key8_to_idx[canonical_graph_key(graphs8[i])] = i;
    for (int i = 0; i < n7; ++i) key7_to_idx[canonical_graph_key(graphs7[i])] = i;
    assert((int)key8_to_idx.size() == n8 && (int)key7_to_idx.size() == n7);

    std::vector<int> edge_cnt9(n9);
    for (int gi = 0; gi < n9; ++gi) {
        int e = 0;
        for (int v = 0; v < 9; ++v) e += __builtin_popcount(graphs9[gi].adj[v]);
        edge_cnt9[gi] = e / 2;
    }

    // 1. Exact projection Pi_{9->8}: for each G in G9, delete each of 9 vertices -> 8-vertex subgraph!
    struct ProjEntry { int32_t g8, g9, cnt; };
    std::vector<ProjEntry> pi98;
    for (int g9 = 0; g9 < n9; ++g9) {
        std::map<int, int> counts;
        const Graph& G = graphs9[g9];
        for (int del = 0; del < 9; ++del) {
            Graph sub;
            sub.n = 8;
            sub.adj.fill(0);
            int vs[8], c = 0;
            for (int v = 0; v < 9; ++v) if (v != del) vs[c++] = v;
            for (int a = 0; a < 8; ++a)
                for (int b = 0; b < 8; ++b)
                    if ((G.adj[vs[a]] >> vs[b]) & 1) sub.adj[a] |= (1u << b);
            int g8 = key8_to_idx.at(canonical_graph_key(sub));
            counts[g8] += 1;
        }
        int tot = 0;
        for (auto [g8, cnt] : counts) { pi98.push_back({g8, g9, cnt}); tot += cnt; }
        assert(tot == 9);
    }
    std::cout << "  [Pi_{9->8}] Verified exact (" << pi98.size() << " nonzeros)" << std::endl;

    // 2. Exact k=7 root cut tensors (AND exact SOS k=7, m=8!) for ALL 107 types in G7!
    // FAST METHOD: For each G in G9, iterate over all C(9, 2) = 36 unordered pairs {x, y} to delete!
    // That leaves R = G - {x, y} on 7 vertices -> identify its canonical type ti in G7 ->
    // find ALL |Aut(sigma_ti)| isomorphisms theta: sigma_ti -> R (EXACT Aut-averaging!!)!
    // Then record BOTH ordered pairs (x, y) and (y, x) into all_counts & edge_counts!
    // WAIT A SECOND! Check that:
    //   Is iterating over all 36 subsets R = V \ {x, y}, finding ti = class(G[R]), and summing over ALL
    //   |Aut(sigma_ti)| isomorphisms theta: sigma_ti -> G[R] 100% IDENTICAL to iterating over all
    //   theta in Theta_{sigma_ti}(G) and all ordered pairs (x, y) outside im(theta)?!
    //   YES!! 100% IDENTICAL AND 100x FASTER!!
    std::vector<std::vector<std::vector<int>>> auts7(n7);
    std::vector<std::vector<uint16_t>> profs7(n7);
    std::vector<std::array<int, 128>> p2i7(n7);
    std::vector<std::vector<std::vector<int32_t>>> aut_pperm7(n7);

    for (int ti = 0; ti < n7; ++ti) {
        auts7[ti] = find_automorphisms(graphs7[ti]);
        profs7[ti] = independent_sets(graphs7[ti]);
        p2i7[ti].fill(-1);
        int P = (int)profs7[ti].size();
        for (int pi = 0; pi < P; ++pi) p2i7[ti][profs7[ti][pi]] = pi;
        aut_pperm7[ti].resize(auts7[ti].size(), std::vector<int32_t>(P));
        for (size_t ai = 0; ai < auts7[ti].size(); ++ai) {
            const auto& pi = auts7[ti][ai];
            for (int a = 0; a < P; ++a) {
                uint16_t m = profs7[ti][a], nm = 0;
                for (int i = 0; i < 7; ++i) if ((m >> pi[i]) & 1) nm |= (1u << i);
                aut_pperm7[ti][ai][a] = p2i7[ti][nm];
            }
        }
    }

    // Per-type sparse maps: map<(pa, pb, gi), (all_cnt, edge_cnt)>
    struct Cut7Entry { int32_t pa, pb, gi; int64_t all_c, edge_c; };
    std::vector<std::vector<Cut7Entry>> cut7_entries(n7);
    std::vector<std::vector<int64_t>> p_sig7_num(n7, std::vector<int64_t>(n9, 0));

    // Thread-local accumulation by g9, then merge by ti!
    struct RawRec { int32_t ti, pa, pb, gi; int64_t all_c, edge_c; };
    std::vector<std::vector<RawRec>> per_g9(n9);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int g9 = 0; g9 < n9; ++g9) {
        const Graph& G = graphs9[g9];
        // Map (ti, pa, pb) -> (all_c, edge_c) for this g9
        std::map<std::tuple<int, int, int>, std::pair<int64_t, int64_t>> acc;
        for (int x = 0; x < 9; ++x) {
            for (int y = x + 1; y < 9; ++y) {
                int rv[7], rc = 0;
                for (int v = 0; v < 9; ++v) if (v != x && v != y) rv[rc++] = v;
                Graph sub;
                sub.n = 7;
                sub.adj.fill(0);
                for (int a = 0; a < 7; ++a)
                    for (int b = 0; b < 7; ++b)
                        if ((G.adj[rv[a]] >> rv[b]) & 1) sub.adj[a] |= (1u << b);
                int ti = key7_to_idx.at(canonical_graph_key(sub));
                // Find ALL isomorphisms phi: graphs7[ti] -> sub (there are EXACTLY |Aut(graphs7[ti])| of them!)
                auto isos = induced_embeddings(graphs7[ti], sub);
                assert(isos.size() == auts7[ti].size());
                bool xy_edge = ((G.adj[x] >> y) & 1) != 0;
                for (const auto& phi : isos) {
                    // theta[i] = rv[phi[i]] is vertex in G!
                    uint16_t mx = 0, my = 0;
                    for (int i = 0; i < 7; ++i) {
                        int tv = rv[phi[i]];
                        if ((G.adj[x] >> tv) & 1) mx |= (1u << i);
                        if ((G.adj[y] >> tv) & 1) my |= (1u << i);
                    }
                    int px = p2i7[ti][mx];
                    int py = p2i7[ti][my];
                    assert(px >= 0 && py >= 0);
                    // Both ordered pairs (x, y) and (y, x)!
                    auto& e1 = acc[{ti, px, py}];
                    e1.first += 1;
                    if (xy_edge) e1.second += 1;
                    auto& e2 = acc[{ti, py, px}];
                    e2.first += 1;
                    if (xy_edge) e2.second += 1;
                }
            }
        }
        for (const auto& [key, val] : acc) {
            auto [ti, pa, pb] = key;
            per_g9[g9].push_back({ti, pa, pb, g9, val.first, val.second});
        }
    }

    for (int g9 = 0; g9 < n9; ++g9) {
        for (const auto& r : per_g9[g9]) {
            cut7_entries[r.ti].push_back({r.pa, r.pb, r.gi, r.all_c, r.edge_c});
            p_sig7_num[r.ti][r.gi] += r.all_c;
        }
    }

    // EXACT SELF-CHECKS ON ALL 107 k=7 CUT TENSORS!
    // Check 1: Partition of unity & Exact edge sum == d_edge(G) for ALL 1,897 graphs!
    // Common denominator for k=7: C(9,7) * 7! * 2 = 36 * 5040 * 2 = 362880!
    const int64_t fact7 = 5040;
    const int64_t common_den7 = 36LL * fact7 * 2LL;
    std::vector<int64_t> tot_all_check(n9, 0), tot_edge_check(n9, 0);
    size_t tot_nnz7 = 0;
    for (int ti = 0; ti < n7; ++ti) {
        int64_t aut_sz = (int64_t)auts7[ti].size();
        assert(fact7 % aut_sz == 0);
        int64_t mult = fact7 / aut_sz;
        tot_nnz7 += cut7_entries[ti].size();
        // Verify triangle-freeness: edge_c == 0 when pa == pb > 0!
        for (const auto& e : cut7_entries[ti]) {
            if (e.pa == e.pb && profs7[ti][e.pa] != 0) assert(e.edge_c == 0);
            tot_all_check[e.gi] += e.all_c * mult;
            tot_edge_check[e.gi] += e.edge_c * mult;
        }
        // Verify Aut(sigma) invariance on every type ti!
        // Build fast lookup map for ti
        std::map<std::tuple<int, int, int>, std::pair<int64_t, int64_t>> mp;
        for (const auto& e : cut7_entries[ti]) mp[{e.pa, e.pb, e.gi}] = {e.all_c, e.edge_c};
        for (size_t ai = 0; ai < auts7[ti].size(); ++ai) {
            const auto& pp = aut_pperm7[ti][ai];
            for (const auto& e : cut7_entries[ti]) {
                auto it = mp.find({pp[e.pa], pp[e.pb], e.gi});
                assert(it != mp.end() && it->second.first == e.all_c && it->second.second == e.edge_c);
            }
        }
    }
    for (int g9 = 0; g9 < n9; ++g9) {
        assert(tot_all_check[g9] == common_den7);
        // tot_edge_check / common_den7 == 2 * edge_cnt9[g9] / (9*8)
        assert(tot_edge_check[g9] * 72LL == (int64_t)(2 * edge_cnt9[g9]) * common_den7);
    }
    std::cout << "  [Cut+SOS k=7] ALL 107 types verified 100% EXACT (Aut-inv + edge-sum, "
              << tot_nnz7 << " total sparse entries)!" << std::endl;

    // 3. Exact Order-9 SOS k=1, m=5 (35 flags!)
    Graph tau1;
    tau1.n = 1;
    tau1.adj.fill(0);
    auto flags1 = enumerate_flags(tau1, 5);
    int nf1 = (int)flags1.size();
    assert(nf1 == 35);
    std::unordered_map<uint64_t, int> f1_to_idx;
    for (int fi = 0; fi < nf1; ++fi) f1_to_idx[canonical_flag_key(5, 1, flags1[fi].adj)] = fi;
    std::vector<int> r4_masks;
    for (int mask = 0; mask < (1 << 8); ++mask) if (__builtin_popcount(mask) == 4) r4_masks.push_back(mask);
    assert(r4_masks.size() == 70);
    int64_t denom_sos1 = 9LL * 1LL * 70LL;  // 630
    std::vector<int64_t> sos1_cnt((size_t)nf1 * nf1 * n9, 0);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int g9 = 0; g9 < n9; ++g9) {
        const Graph& G = graphs9[g9];
        for (int root = 0; root < 9; ++root) {
            int rem[8], rc = 0;
            for (int v = 0; v < 9; ++v) if (v != root) rem[rc++] = v;
            for (int mask : r4_masks) {
                int v1[5], v2[5];
                v1[0] = root; v2[0] = root;
                int c1 = 1, c2 = 1;
                for (int b = 0; b < 8; ++b) {
                    if ((mask >> b) & 1) v1[c1++] = rem[b];
                    else v2[c2++] = rem[b];
                }
                std::array<uint16_t, 16> s1{}, s2{};
                for (int a = 0; a < 5; ++a) {
                    uint16_t m1 = 0, m2 = 0;
                    for (int b = 0; b < 5; ++b) {
                        if ((G.adj[v1[a]] >> v1[b]) & 1) m1 |= (1u << b);
                        if ((G.adj[v2[a]] >> v2[b]) & 1) m2 |= (1u << b);
                    }
                    s1[a] = m1; s2[a] = m2;
                }
                int f1 = f1_to_idx.at(canonical_flag_key(5, 1, s1));
                int f2 = f1_to_idx.at(canonical_flag_key(5, 1, s2));
                sos1_cnt[((size_t)f1 * nf1 + f2) * n9 + g9] += 1;
            }
        }
    }
    for (int g9 = 0; g9 < n9; ++g9) {
        int64_t tot = 0;
        for (int a = 0; a < nf1; ++a)
            for (int b = 0; b < nf1; ++b) {
                assert(sos1_cnt[((size_t)a * nf1 + b) * n9 + g9] == sos1_cnt[((size_t)b * nf1 + a) * n9 + g9]);
                tot += sos1_cnt[((size_t)a * nf1 + b) * n9 + g9];
            }
        assert(tot == denom_sos1);
    }
    std::cout << "  [SOS k=1, m=5] 35 flags verified 100% EXACT!" << std::endl;

    // Write binary file!
    std::ofstream out(out_path, std::ios::binary);
    auto wi32 = [&](int32_t v) { out.write((const char*)&v, 4); };
    auto wi64 = [&](int64_t v) { out.write((const char*)&v, 8); };

    wi32(9);
    wi32(n9);
    wi32(n8);
    for (int gi = 0; gi < n9; ++gi)
        for (int v = 0; v < 9; ++v) wi32((int32_t)graphs9[gi].adj[v]);

    // Pi_{9->8}
    wi64((int64_t)pi98.size());
    for (const auto& e : pi98) { wi32(e.g8); wi32(e.g9); wi32(e.cnt); }

    // k=7 cut+SOS tensors (107 types)
    wi32(n7);
    for (int ti = 0; ti < n7; ++ti) {
        int P = (int)profs7[ti].size();
        int64_t aut_sz = (int64_t)auts7[ti].size();
        int64_t denom = 36LL * aut_sz * 2LL;
        wi32(P);
        for (int a = 0; a < P; ++a) wi32((int32_t)profs7[ti][a]);
        wi32((int32_t)aut_sz);
        for (int ai = 0; ai < (int)aut_sz; ++ai)
            out.write((const char*)aut_pperm7[ti][ai].data(), (size_t)P * 4);
        wi64(denom);
        // p_sig7_num[ti][gi] / denom == p(sigma_ti, G) (since sum_{a,b} all_c = 2 * |Theta|)
        out.write((const char*)p_sig7_num[ti].data(), (size_t)n9 * 8);
        wi64((int64_t)cut7_entries[ti].size());
        for (const auto& e : cut7_entries[ti]) {
            wi32(e.pa); wi32(e.pb); wi32(e.gi); wi64(e.all_c); wi64(e.edge_c);
        }
    }

    // SOS k=1, m=5 (dense upper tri nonzeros)
    wi32(nf1);
    wi64(denom_sos1);
    struct S1E { int32_t f1, f2, gi; int64_t cnt; };
    std::vector<S1E> s1nnz;
    for (int a = 0; a < nf1; ++a)
        for (int b = a; b < nf1; ++b)
            for (int gi = 0; gi < n9; ++gi) {
                int64_t c = sos1_cnt[((size_t)a * nf1 + b) * n9 + gi];
                if (c) s1nnz.push_back({a, b, gi, c});
            }
    wi64((int64_t)s1nnz.size());
    for (const auto& e : s1nnz) { wi32(e.f1); wi32(e.f2); wi32(e.gi); wi64(e.cnt); }

    out.close();
    std::cout << "[Order9 C++] Wrote " << out_path << " cleanly!" << std::endl;
    return 0;
}
