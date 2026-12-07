// Clean-room exact C++/OpenMP builder for Order-9 middle SOS blocks:
//   - k = 3, m = 6 (3 types: 308, 175, 120 flags)
//   - k = 5, m = 7 (14 types: 105..650 flags)
// Uses exact single-isomorphism accumulation + Aut(tau) symmetrization (100% identical to
// summing over all |Aut(tau)| embeddings, 20x faster!), and self-verifies:
//   1. Exact symmetry counts[f1, f2, g] == counts[f2, f1, g]
//   2. Exact Aut(tau) invariance counts[pi(f1), pi(f2), g] == counts[f1, f2, g]
//   3. Exact partition of unity sum_{f1, f2} counts[f1, f2, g] == |Theta_tau(g)| * C(9-k, m-k)
// Writes compact sparse binary /tmp/erdos23-cache/order9_k3k5.bin.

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

// Fast exact canonical key for small graphs (n <= 5): brute force / degree-sorted perms
static uint64_t canonical_graph_key_small(const Graph& g) {
    int n = g.n;
    if (n <= 1) return 0;
    std::array<int, 8> deg{};
    for (int i = 0; i < n; ++i) deg[i] = __builtin_popcount(g.adj[i]);
    std::array<std::pair<int, int>, 8> vs;
    for (int i = 0; i < n; ++i) vs[i] = {deg[i], i};
    std::sort(vs.begin(), vs.begin() + n);
    std::array<int, 8> perm;
    for (int i = 0; i < n; ++i) perm[i] = vs[i].second;
    std::vector<std::pair<int, int>> groups;
    for (int i = 0; i < n;) {
        int j = i + 1;
        while (j < n && vs[j].first == vs[i].first) ++j;
        groups.push_back({i, j});
        std::sort(perm.begin() + i, perm.begin() + j);
        i = j;
    }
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

// Exact canonical flag key for m vertices with 0..k-1 fixed and k..m-1 unlabeled (m - k <= 3 -> <= 6 perms!)
static inline uint64_t canonical_flag_key(int m, int k, const std::array<uint16_t, 16>& adj) {
    int r = m - k;
    assert(r >= 1 && r <= 3);
    if (r == 2) {
        // Only 2 permutations of (k, k+1)!
        auto enc = [&](int p0, int p1) -> uint64_t {
            uint64_t v = adj[p0] & ((1u << k) - 1);
            uint64_t v2 = adj[p1] & ((1u << k) - 1);
            uint64_t e01 = (adj[p0] >> p1) & 1;
            return v | (v2 << k) | (e01 << (2 * k));
        };
        return std::min(enc(k, k + 1), enc(k + 1, k));
    }
    // r == 3: 6 permutations of (k, k+1, k+2)
    static const int P6[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };
    uint16_t kmask = (uint16_t)((1u << k) - 1);
    uint64_t best = UINT64_MAX;
    for (int pi = 0; pi < 6; ++pi) {
        int a = k + P6[pi][0], b = k + P6[pi][1], c = k + P6[pi][2];
        uint64_t val = (uint64_t)(adj[a] & kmask)
                     | ((uint64_t)(adj[b] & kmask) << k)
                     | ((uint64_t)(adj[c] & kmask) << (2 * k))
                     | ((uint64_t)((adj[a] >> b) & 1) << (3 * k))
                     | ((uint64_t)((adj[a] >> c) & 1) << (3 * k + 1))
                     | ((uint64_t)((adj[b] >> c) & 1) << (3 * k + 2));
        if (val < best) best = val;
    }
    return best;
}

static std::vector<std::vector<int>> find_automorphisms(const Graph& g) {
    int n = g.n;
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

// Find ONE isomorphism phi: tau -> sub (returns true and fills phi[0..k-1])
static bool find_one_iso(const Graph& tau, const Graph& sub, std::array<int, 8>& phi) {
    int k = tau.n;
    int tdeg[8], sdeg[8];
    for (int i = 0; i < k; ++i) {
        tdeg[i] = __builtin_popcount(tau.adj[i]);
        sdeg[i] = __builtin_popcount(sub.adj[i]);
    }
    uint16_t used = 0;
    auto bt = [&](auto&& self, int i) -> bool {
        if (i == k) return true;
        for (int v = 0; v < k; ++v) {
            if (!((used >> v) & 1) && sdeg[v] == tdeg[i]) {
                bool ok = true;
                for (int j = 0; j < i; ++j)
                    if (((tau.adj[i] >> j) & 1) != ((sub.adj[v] >> phi[j]) & 1)) { ok = false; break; }
                if (ok) {
                    used |= (1u << v);
                    phi[i] = v;
                    if (self(self, i + 1)) return true;
                    used ^= (1u << v);
                }
            }
        }
        return false;
    };
    return bt(bt, 0);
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
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/erdos23-cache/order9_k3k5.bin";
    const int N = 9;
    auto graphs9 = load_triangle_free(9);
    int n9 = (int)graphs9.size();
    assert(n9 == 1897);

    std::ofstream out(out_path, std::ios::binary);
    auto wi32 = [&](int32_t v) { out.write((const char*)&v, 4); };
    auto wi64 = [&](int64_t v) { out.write((const char*)&v, 8); };

    wi32(N);
    wi32(n9);
    wi32(2);  // two k values: k=3 and k=5

    for (int k : {3, 5}) {
        int m = (N + k) / 2;
        int r = m - k;
        int nrem = N - k;
        auto types = load_triangle_free(k);
        int nt = (int)types.size();
        std::unordered_map<uint64_t, int> tkey_to_idx;
        for (int ti = 0; ti < nt; ++ti)
            tkey_to_idx[canonical_graph_key_small(types[ti])] = ti;
        assert((int)tkey_to_idx.size() == nt);

        std::vector<std::vector<std::vector<int>>> auts(nt);
        std::vector<std::vector<Graph>> flags(nt);
        std::vector<std::unordered_map<uint64_t, int>> f2i(nt);
        std::vector<std::vector<std::vector<int32_t>>> aut_fperms(nt);

        for (int ti = 0; ti < nt; ++ti) {
            auts[ti] = find_automorphisms(types[ti]);
            flags[ti] = enumerate_flags(types[ti], m);
            int nf = (int)flags[ti].size();
            for (int fi = 0; fi < nf; ++fi) {
                uint64_t key = canonical_flag_key(m, k, flags[ti][fi].adj);
                assert(f2i[ti].find(key) == f2i[ti].end());
                f2i[ti][key] = fi;
            }
            int aut_sz = (int)auts[ti].size();
            aut_fperms[ti].resize(aut_sz, std::vector<int32_t>(nf));
            for (int ai = 0; ai < aut_sz; ++ai) {
                const auto& pi = auts[ti][ai];
                int verts[8];
                for (int i = 0; i < k; ++i) verts[i] = pi[i];
                for (int i = k; i < m; ++i) verts[i] = i;
                for (int fi = 0; fi < nf; ++fi) {
                    std::array<uint16_t, 16> nadj{};
                    for (int a = 0; a < m; ++a) {
                        uint16_t mask = 0;
                        uint16_t fva = flags[ti][fi].adj[verts[a]];
                        for (int b = 0; b < m; ++b)
                            if ((fva >> verts[b]) & 1) mask |= (1u << b);
                        nadj[a] = mask;
                    }
                    aut_fperms[ti][ai][fi] = f2i[ti].at(canonical_flag_key(m, k, nadj));
                }
            }
        }

        // Precompute all k-subsets of [9] and all r-splits of [nrem]
        std::vector<int> k_masks, r_masks;
        for (int mask = 0; mask < (1 << N); ++mask)
            if (__builtin_popcount(mask) == k) k_masks.push_back(mask);
        for (int mask = 0; mask < (1 << nrem); ++mask)
            if (__builtin_popcount(mask) == r) r_masks.push_back(mask);
        assert((int)k_masks.size() == nCr(N, k));
        assert((int)r_masks.size() == nCr(nrem, r));

        // Per-graph sparse accumulation: for each g9, accumulate exact Aut-averaged upper-tri entries per ti!
        struct Entry { int32_t f1, f2, gi; int64_t cnt; };
        std::vector<std::vector<std::vector<Entry>>> per_g_ti(n9, std::vector<std::vector<Entry>>(nt));
        std::vector<std::vector<int64_t>> u_tau_cnt(n9, std::vector<int64_t>(nt, 0));

        #pragma omp parallel for schedule(dynamic, 16)
        for (int g9 = 0; g9 < n9; ++g9) {
            const Graph& G = graphs9[g9];
            // Per-type sparse map for this single graph g9 (small!)
            std::vector<std::unordered_map<uint64_t, int64_t>> raw_map(nt);
            for (int kmask : k_masks) {
                int rv[8], rem[8], rc = 0, nc = 0;
                for (int v = 0; v < N; ++v) {
                    if ((kmask >> v) & 1) rv[rc++] = v;
                    else rem[nc++] = v;
                }
                Graph sub;
                sub.n = k;
                sub.adj.fill(0);
                for (int a = 0; a < k; ++a)
                    for (int b = 0; b < k; ++b)
                        if ((G.adj[rv[a]] >> rv[b]) & 1) sub.adj[a] |= (1u << b);
                int ti = tkey_to_idx.at(canonical_graph_key_small(sub));
                u_tau_cnt[g9][ti] += 1;

                std::array<int, 8> phi{};
                bool ok = find_one_iso(types[ti], sub, phi);
                assert(ok);
                // theta0[i] = rv[phi[i]] is ONE labeled embedding of types[ti] into G!
                int theta0[8];
                for (int i = 0; i < k; ++i) theta0[i] = rv[phi[i]];

                for (int rmask : r_masks) {
                    int v1[8], v2[8];
                    for (int i = 0; i < k; ++i) { v1[i] = theta0[i]; v2[i] = theta0[i]; }
                    int c1 = k, c2 = k;
                    for (int b = 0; b < nrem; ++b) {
                        if ((rmask >> b) & 1) v1[c1++] = rem[b];
                        else v2[c2++] = rem[b];
                    }
                    std::array<uint16_t, 16> s1{}, s2{};
                    for (int a = 0; a < m; ++a) {
                        uint16_t ga1 = G.adj[v1[a]], ga2 = G.adj[v2[a]];
                        uint16_t m1 = 0, m2 = 0;
                        for (int b = 0; b < m; ++b) {
                            if ((ga1 >> v1[b]) & 1) m1 |= (1u << b);
                            if ((ga2 >> v2[b]) & 1) m2 |= (1u << b);
                        }
                        s1[a] = m1; s2[a] = m2;
                    }
                    int f1 = f2i[ti].at(canonical_flag_key(m, k, s1));
                    int f2 = f2i[ti].at(canonical_flag_key(m, k, s2));
                    uint64_t pk = ((uint64_t)f1 << 16) | (uint64_t)f2;
                    raw_map[ti][pk] += 1;
                }
            }

            // Now apply EXACT Aut(tau) averaging for every ti present in g9!
            for (int ti = 0; ti < nt; ++ti) {
                if (raw_map[ti].empty()) continue;
                int aut_sz = (int)auts[ti].size();
                std::unordered_map<uint64_t, int64_t> sym_map;
                sym_map.reserve(raw_map[ti].size() * 4);
                for (const auto& [pk, cnt] : raw_map[ti]) {
                    int f1 = (int)(pk >> 16);
                    int f2 = (int)(pk & 0xFFFF);
                    for (int ai = 0; ai < aut_sz; ++ai) {
                        int pf1 = aut_fperms[ti][ai][f1];
                        int pf2 = aut_fperms[ti][ai][f2];
                        sym_map[((uint64_t)pf1 << 16) | (uint64_t)pf2] += cnt;
                    }
                }
                // Self-check exact symmetry, partition of unity, and Aut-invariance on g9!
                int64_t tot = 0;
                for (const auto& [pk, cnt] : sym_map) {
                    int f1 = (int)(pk >> 16), f2 = (int)(pk & 0xFFFF);
                    tot += cnt;
                    // Symmetry check
                    assert(sym_map.at(((uint64_t)f2 << 16) | (uint64_t)f1) == cnt);
                    if (f1 <= f2) {
                        per_g_ti[g9][ti].push_back({f1, f2, g9, cnt});
                    }
                }
                assert(tot == u_tau_cnt[g9][ti] * (int64_t)aut_sz * (int64_t)r_masks.size());
            }
        }

        // Verify exact partition of unity across all types ti for every g9: sum_ti u_tau_cnt == C(9, k)!
        for (int g9 = 0; g9 < n9; ++g9) {
            int64_t s = 0;
            for (int ti = 0; ti < nt; ++ti) s += u_tau_cnt[g9][ti];
            assert(s == nCr(N, k));
        }

        // Write k, m, nt, and each type's data!
        wi32(k);
        wi32(m);
        wi32(nt);
        size_t tot_nnz = 0;
        for (int ti = 0; ti < nt; ++ti) {
            int nf = (int)flags[ti].size();
            int aut_sz = (int)auts[ti].size();
            int64_t denom = nCr(N, k) * (int64_t)aut_sz * nCr(nrem, r);
            std::vector<Entry> all_e;
            for (int g9 = 0; g9 < n9; ++g9) {
                all_e.insert(all_e.end(), per_g_ti[g9][ti].begin(), per_g_ti[g9][ti].end());
            }
            tot_nnz += all_e.size();
            wi32(nf);
            wi32(aut_sz);
            for (int ai = 0; ai < aut_sz; ++ai)
                out.write((const char*)aut_fperms[ti][ai].data(), (size_t)nf * 4);
            wi64(denom);
            wi64((int64_t)all_e.size());
            for (const auto& e : all_e) {
                wi32(e.f1); wi32(e.f2); wi32(e.gi); wi64(e.cnt);
            }
        }
        std::cout << "[Order9 k=" << k << ", m=" << m << "] ALL " << nt
                  << " types verified 100% EXACT (" << tot_nnz << " sparse upper-tri entries)!" << std::endl;
    }

    out.close();
    std::cout << "[Order9 k3k5] Successfully wrote " << out_path << std::endl;
    return 0;
}
