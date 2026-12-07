// Clean-room exact C++ Flag Algebra Builder for triangle-free graphs of Order N (N=6,7,8).
// Uses nauty-geng for exact graph enumeration, exact 64-bit integer counting with full
// Aut(tau) averaging, and self-verifies EVERY exact algebraic identity before writing binary output!

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct Graph {
    int n;
    std::array<uint16_t, 16> adj{};
};

static Graph parse_graph6(const std::string& line) {
    size_t pos = 0;
    if (line.rfind(">>graph6<<", 0) == 0) pos = 10;
    int n = (int)(line[pos] - 63);
    assert(n >= 0 && n <= 16);
    Graph g;
    g.n = n;
    g.adj.fill(0);
    std::vector<int> bits;
    bits.reserve((line.size() - pos - 1) * 6);
    for (size_t idx = pos + 1; idx < line.size(); ++idx) {
        if (line[idx] == '\n' || line[idx] == '\r') continue;
        int val = (int)(line[idx] - 63);
        for (int s = 5; s >= 0; --s) bits.push_back((val >> s) & 1);
    }
    size_t k = 0;
    for (int j = 1; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            if (bits[k++]) {
                g.adj[i] |= (1u << j);
                g.adj[j] |= (1u << i);
            }
        }
    }
    return g;
}

static bool is_triangle_free(const Graph& g) {
    for (int i = 0; i < g.n; ++i) {
        uint16_t ni = g.adj[i];
        for (int j = i + 1; j < g.n; ++j) {
            if ((ni >> j) & 1) {
                if (ni & g.adj[j]) return false;
            }
        }
    }
    return true;
}

static std::vector<Graph> load_triangle_free(int n) {
    if (n == 0) {
        Graph g;
        g.n = 0;
        g.adj.fill(0);
        return {g};
    }
    std::string cmd = "nauty-geng -t -q " + std::to_string(n);
    FILE* fp = popen(cmd.c_str(), "r");
    assert(fp != nullptr);
    std::vector<Graph> res;
    char buf[256];
    while (fgets(buf, sizeof(buf), fp)) {
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) {
            Graph g = parse_graph6(s);
            assert(is_triangle_free(g));
            res.push_back(g);
        }
    }
    pclose(fp);
    return res;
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

static uint64_t canonical_graph_key(const Graph& g) {
    int n = g.n;
    if (n <= 1) return 0;
    // Fast path for empty graph
    bool any_e = false;
    for (int i = 0; i < n; ++i) if (g.adj[i]) { any_e = true; break; }
    if (!any_e) return 0;

    // Partition by (deg, sorted neighbor degrees)
    std::array<int, 16> deg{};
    for (int i = 0; i < n; ++i) deg[i] = __builtin_popcount(g.adj[i]);
    std::array<std::pair<uint64_t, int>, 16> vsig;
    for (int v = 0; v < n; ++v) {
        std::array<int, 16> nd{};
        int cnt = 0;
        for (int u = 0; u < n; ++u) {
            if ((g.adj[v] >> u) & 1) nd[cnt++] = deg[u];
        }
        std::sort(nd.begin(), nd.begin() + cnt);
        uint64_t s = (uint64_t)deg[v];
        for (int i = 0; i < cnt; ++i) s = (s << 4) | (uint64_t)nd[i];
        vsig[v] = {s, v};
    }
    std::sort(vsig.begin(), vsig.begin() + n);

    // Find group boundaries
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
    auto eval = [&]() {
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
    };

    // Recursively permute each group
    auto rec = [&](auto&& self, size_t gi) -> void {
        if (gi == groups.size()) {
            eval();
            return;
        }
        auto [l, r] = groups[gi];
        do {
            self(self, gi + 1);
        } while (std::next_permutation(perm.begin() + l, perm.begin() + r));
    };
    rec(rec, 0);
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
        if (i == n) {
            res.push_back(perm);
            return;
        }
        for (int v = 0; v < n; ++v) {
            if (!used[v] && deg[v] == deg[i]) {
                bool ok = true;
                for (int j = 0; j < i; ++j) {
                    if (((g.adj[i] >> j) & 1) != ((g.adj[v] >> perm[j]) & 1)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    used[v] = true;
                    perm[i] = v;
                    self(self, i + 1);
                    used[v] = false;
                }
            }
        }
    };
    bt(bt, 0);
    return res;
}

static std::vector<std::array<int, 8>> induced_embeddings(const Graph& tau, const Graph& G) {
    int k = tau.n;
    int n = G.n;
    std::vector<std::array<int, 8>> res;
    if (k == 0) {
        std::array<int, 8> empty{};
        res.push_back(empty);
        return res;
    }
    std::array<int, 8> theta{};
    uint16_t used = 0;
    auto bt = [&](auto&& self, int i) -> void {
        if (i == k) {
            res.push_back(theta);
            return;
        }
        for (int v = 0; v < n; ++v) {
            if (!((used >> v) & 1)) {
                bool ok = true;
                for (int j = 0; j < i; ++j) {
                    if (((tau.adj[i] >> j) & 1) != ((G.adj[v] >> theta[j]) & 1)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    used |= (1u << v);
                    theta[i] = v;
                    self(self, i + 1);
                    used ^= (1u << v);
                }
            }
        }
    };
    bt(bt, 0);
    return res;
}

static std::vector<uint16_t> independent_sets(const Graph& tau) {
    int k = tau.n;
    std::vector<uint16_t> res;
    for (uint16_t mask = 0; mask < (1u << k); ++mask) {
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
    assert(m >= k);
    if (m == k) return {tau};
    auto ind_sets = independent_sets(tau);
    std::unordered_map<uint64_t, int> seen;
    std::vector<Graph> flags;
    Graph cur = tau;
    cur.n = m;

    auto bt = [&](auto&& self, int cur_n, size_t min_p) -> void {
        if (cur_n == m) {
            uint64_t key = canonical_flag_key(m, k, cur.adj);
            if (seen.find(key) == seen.end()) {
                seen[key] = (int)flags.size();
                flags.push_back(cur);
            }
            return;
        }
        for (size_t pi = min_p; pi < ind_sets.size(); ++pi) {
            uint16_t prof = ind_sets[pi];
            std::vector<int> cand;
            for (int u = k; u < cur_n; ++u) {
                if ((prof & cur.adj[u]) == 0) cand.push_back(u);
            }
            int nc = (int)cand.size();
            for (int sub = 0; sub < (1 << nc); ++sub) {
                uint16_t umask = 0;
                bool ok = true;
                for (int b = 0; b < nc; ++b) {
                    if ((sub >> b) & 1) {
                        int u = cand[b];
                        if (cur.adj[u] & umask) { ok = false; break; }
                        umask |= (1u << u);
                    }
                }
                if (!ok) continue;
                uint16_t new_m = prof | umask;
                cur.adj[cur_n] = new_m;
                uint16_t tmp = new_m;
                while (tmp) {
                    int v = __builtin_ctz(tmp);
                    cur.adj[v] |= (1u << cur_n);
                    tmp &= tmp - 1;
                }
                self(self, cur_n + 1, pi);
                tmp = new_m;
                while (tmp) {
                    int v = __builtin_ctz(tmp);
                    cur.adj[v] ^= (1u << cur_n);
                    tmp &= tmp - 1;
                }
                cur.adj[cur_n] = 0;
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
    int N = (argc > 1) ? std::atoi(argv[1]) : 8;
    std::string out_path = (argc > 2) ? argv[2] : ("order" + std::to_string(N) + "_exact.bin");

    auto graphs = load_triangle_free(N);
    int num_G = (int)graphs.size();
    std::cout << "[C++ Builder] Order N=" << N << ", |G_N|=" << num_G << std::endl;

    // Verify canonical keys of G_N are unique
    std::unordered_map<uint64_t, int> gkey_to_idx;
    std::vector<int> edge_cnts(num_G);
    for (int gi = 0; gi < num_G; ++gi) {
        uint64_t key = canonical_graph_key(graphs[gi]);
        assert(gkey_to_idx.find(key) == gkey_to_idx.end());
        gkey_to_idx[key] = gi;
        int e = 0;
        for (int i = 0; i < N; ++i) e += __builtin_popcount(graphs[gi].adj[i]);
        edge_cnts[gi] = e / 2;
    }

    std::ofstream out(out_path, std::ios::binary);
    auto write_i32 = [&](int32_t v) { out.write((const char*)&v, 4); };
    auto write_i64 = [&](int64_t v) { out.write((const char*)&v, 8); };

    write_i32(N);
    write_i32(num_G);
    for (int gi = 0; gi < num_G; ++gi) {
        for (int v = 0; v < N; ++v) {
            int32_t mask = graphs[gi].adj[v];
            write_i32(mask);
        }
    }

    // 1. Precompute types, auts, embeddings for k = 0..N-2
    std::vector<std::vector<Graph>> types(N - 1);
    std::vector<std::vector<std::vector<std::vector<int>>>> auts(N - 1);
    std::vector<std::vector<std::vector<std::vector<std::array<int, 8>>>>> embs(N - 1);

    for (int k = 0; k <= N - 2; ++k) {
        types[k] = load_triangle_free(k);
        int nt = (int)types[k].size();
        auts[k].resize(nt);
        embs[k].resize(nt);
        for (int ti = 0; ti < nt; ++ti) {
            auts[k][ti] = find_automorphisms(types[k][ti]);
            embs[k][ti].resize(num_G);
            #pragma omp parallel for schedule(dynamic)
            for (int gi = 0; gi < num_G; ++gi) {
                embs[k][ti][gi] = induced_embeddings(types[k][ti], graphs[gi]);
            }
        }
    }

    // 2. Build & write CUT TENSORS for all k = 0..N-2
    int32_t num_cut_ks = N - 1;
    write_i32(num_cut_ks);
    for (int k = 0; k <= N - 2; ++k) {
        int nt = (int)types[k].size();
        write_i32(k);
        write_i32(nt);

        // Verify exact edge sum over all sigma in G_k!
        // Use scaled common denominator: C(N,k) * (N-k)*(N-k-1) * k! (since |Aut| divides k!)
        int64_t fact_k = 1;
        for (int i = 2; i <= k; ++i) fact_k *= i;
        std::vector<int64_t> edge_sum_check(num_G, 0);

        for (int ti = 0; ti < nt; ++ti) {
            const Graph& sig = types[k][ti];
            const auto& sig_auts = auts[k][ti];
            int64_t aut_sz = (int64_t)sig_auts.size();
            auto profiles = independent_sets(sig);
            int P = (int)profiles.size();
            std::array<int, 128> prof_to_idx{};
            prof_to_idx.fill(-1);
            for (int pi = 0; pi < P; ++pi) prof_to_idx[profiles[pi]] = pi;

            int64_t denom = nCr(N, k) * aut_sz * (N - k) * (N - k - 1);
            std::vector<int64_t> all_cnt((size_t)P * P * num_G, 0);
            std::vector<int64_t> edge_cnt((size_t)P * P * num_G, 0);
            std::vector<int64_t> p_sig_num(num_G, 0);
            int64_t p_sig_den = nCr(N, k) * aut_sz;

            #pragma omp parallel for schedule(dynamic)
            for (int gi = 0; gi < num_G; ++gi) {
                const Graph& G = graphs[gi];
                const auto& elist = embs[k][ti][gi];
                p_sig_num[gi] = (int64_t)elist.size();
                for (const auto& theta : elist) {
                    uint16_t used = 0;
                    for (int i = 0; i < k; ++i) used |= (1u << theta[i]);
                    int rem[8], profs[8], nr = 0;
                    for (int v = 0; v < N; ++v) {
                        if (!((used >> v) & 1)) {
                            rem[nr] = v;
                            uint16_t av = G.adj[v];
                            uint16_t mask = 0;
                            for (int i = 0; i < k; ++i) {
                                if ((av >> theta[i]) & 1) mask |= (1u << i);
                            }
                            profs[nr] = prof_to_idx[mask];
                            ++nr;
                        }
                    }
                    for (int a = 0; a < nr; ++a) {
                        int pa = profs[a];
                        uint16_t ava = G.adj[rem[a]];
                        for (int b = 0; b < nr; ++b) {
                            if (a == b) continue;
                            int pb = profs[b];
                            size_t idx = ((size_t)pa * P + pb) * num_G + gi;
                            all_cnt[idx] += 1;
                            if ((ava >> rem[b]) & 1) edge_cnt[idx] += 1;
                        }
                    }
                }
            }

            // EXACT SELF-CHECKS:
            // 1. Symmetry & triangle-freeness
            for (int a = 0; a < P; ++a) {
                if (profiles[a] != 0) {
                    for (int gi = 0; gi < num_G; ++gi) {
                        assert(edge_cnt[((size_t)a * P + a) * num_G + gi] == 0);
                    }
                }
                for (int b = a + 1; b < P; ++b) {
                    for (int gi = 0; gi < num_G; ++gi) {
                        assert(all_cnt[((size_t)a * P + b) * num_G + gi] == all_cnt[((size_t)b * P + a) * num_G + gi]);
                        assert(edge_cnt[((size_t)a * P + b) * num_G + gi] == edge_cnt[((size_t)b * P + a) * num_G + gi]);
                    }
                }
            }
            // 2. Aut(sigma) invariance!
            for (const auto& pi : sig_auts) {
                std::vector<int> pperm(P);
                for (int a = 0; a < P; ++a) {
                    uint16_t m = profiles[a], nm = 0;
                    for (int i = 0; i < k; ++i) if ((m >> pi[i]) & 1) nm |= (1u << i);
                    pperm[a] = prof_to_idx[nm];
                }
                for (int a = 0; a < P; ++a) {
                    for (int b = 0; b < P; ++b) {
                        for (int gi = 0; gi < num_G; ++gi) {
                            assert(all_cnt[((size_t)a * P + b) * num_G + gi] ==
                                   all_cnt[((size_t)pperm[a] * P + pperm[b]) * num_G + gi]);
                            assert(edge_cnt[((size_t)a * P + b) * num_G + gi] ==
                                   edge_cnt[((size_t)pperm[a] * P + pperm[b]) * num_G + gi]);
                        }
                    }
                }
            }
            // 3. All-pair sum == p_sig and accumulate edge sum check
            assert(fact_k % aut_sz == 0);
            int64_t mult = fact_k / aut_sz;
            for (int gi = 0; gi < num_G; ++gi) {
                int64_t s_all = 0, s_edge = 0;
                for (int a = 0; a < P; ++a)
                    for (int b = 0; b < P; ++b) {
                        s_all += all_cnt[((size_t)a * P + b) * num_G + gi];
                        s_edge += edge_cnt[((size_t)a * P + b) * num_G + gi];
                    }
                assert(s_all == p_sig_num[gi] * (N - k) * (N - k - 1));
                edge_sum_check[gi] += s_edge * mult;
            }

            // Write cut tensor
            write_i32(P);
            for (int a = 0; a < P; ++a) write_i32((int32_t)profiles[a]);
            write_i64(denom);
            write_i64(p_sig_den);
            out.write((const char*)p_sig_num.data(), (size_t)num_G * 8);
            out.write((const char*)all_cnt.data(), all_cnt.size() * 8);
            out.write((const char*)edge_cnt.data(), edge_cnt.size() * 8);
        }

        // Verify exact edge sum over all sigma in G_k equals d_edge(G) = 2|E| / (N(N-1))!
        int64_t common_den = nCr(N, k) * fact_k * (N - k) * (N - k - 1);
        for (int gi = 0; gi < num_G; ++gi) {
            // edge_sum_check[gi] / common_den == 2*edge_cnts[gi] / (N*(N-1))
            assert(edge_sum_check[gi] * (N * (N - 1)) == (int64_t)(2 * edge_cnts[gi]) * common_den);
        }
        std::cout << "  [Cut k=" << k << "] " << nt << " root types verified EXACT!" << std::endl;
    }

    // 3. Build & write SOS BLOCKS for all k < N with (N+k) even
    std::vector<int> sos_ks;
    for (int k = 0; k < N; ++k) if ((N + k) % 2 == 0) sos_ks.push_back(k);
    write_i32((int32_t)sos_ks.size());

    for (int k : sos_ks) {
        int m = (N + k) / 2;
        int r = m - k;
        int nt = (int)types[k].size();
        write_i32(k);
        write_i32(m);
        write_i32(nt);

        // Precompute all bitmasks of size r out of (N - k) remaining vertices
        int nrem = N - k;
        std::vector<int> r_masks;
        for (int mask = 0; mask < (1 << nrem); ++mask) {
            if (__builtin_popcount(mask) == r) r_masks.push_back(mask);
        }
        assert((int)r_masks.size() == nCr(nrem, r));

        for (int ti = 0; ti < nt; ++ti) {
            const Graph& tau = types[k][ti];
            const auto& tau_auts = auts[k][ti];
            int64_t aut_sz = (int64_t)tau_auts.size();
            auto flags = enumerate_flags(tau, m);
            int nf = (int)flags.size();
            std::unordered_map<uint64_t, int> fkey_to_idx;
            for (int fi = 0; fi < nf; ++fi) {
                uint64_t key = canonical_flag_key(m, k, flags[fi].adj);
                assert(fkey_to_idx.find(key) == fkey_to_idx.end());
                fkey_to_idx[key] = fi;
            }

            // Aut(tau) permutation on flags
            std::vector<std::vector<int32_t>> aut_fperms(aut_sz, std::vector<int32_t>(nf));
            for (int ai = 0; ai < aut_sz; ++ai) {
                const auto& pi = tau_auts[ai];
                std::array<int, 16> verts;
                for (int i = 0; i < k; ++i) verts[i] = pi[i];
                for (int i = k; i < m; ++i) verts[i] = i;
                for (int fi = 0; fi < nf; ++fi) {
                    std::array<uint16_t, 16> nadj{};
                    for (int a = 0; a < m; ++a) {
                        uint16_t mask = 0;
                        uint16_t fva = flags[fi].adj[verts[a]];
                        for (int b = 0; b < m; ++b) {
                            if ((fva >> verts[b]) & 1) mask |= (1u << b);
                        }
                        nadj[a] = mask;
                    }
                    aut_fperms[ai][fi] = fkey_to_idx.at(canonical_flag_key(m, k, nadj));
                }
            }

            int64_t denom = nCr(N, k) * aut_sz * nCr(nrem, r);
            // Store counts in sparse format (f1 <= f2, gi, cnt) OR dense?
            // Max dense size: 177*177*410*8 = 102 MB — totally fine for computation,
            // and write SPARSE nonzeros (f1 <= f2, gi, val) to disk to keep file super compact!
            std::vector<int64_t> counts((size_t)nf * nf * num_G, 0);

            #pragma omp parallel for schedule(dynamic)
            for (int gi = 0; gi < num_G; ++gi) {
                const Graph& G = graphs[gi];
                const auto& elist = embs[k][ti][gi];
                for (const auto& theta : elist) {
                    uint16_t used = 0;
                    for (int i = 0; i < k; ++i) used |= (1u << theta[i]);
                    int rem[8], nr = 0;
                    for (int v = 0; v < N; ++v) if (!((used >> v) & 1)) rem[nr++] = v;

                    for (int mask : r_masks) {
                        int v1[8], v2[8];
                        for (int i = 0; i < k; ++i) { v1[i] = theta[i]; v2[i] = theta[i]; }
                        int c1 = k, c2 = k;
                        for (int b = 0; b < nrem; ++b) {
                            if ((mask >> b) & 1) v1[c1++] = rem[b];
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
                            s1[a] = m1;
                            s2[a] = m2;
                        }
                        int f1 = fkey_to_idx.at(canonical_flag_key(m, k, s1));
                        int f2 = fkey_to_idx.at(canonical_flag_key(m, k, s2));
                        counts[((size_t)f1 * nf + f2) * num_G + gi] += 1;
                    }
                }
            }

            // EXACT SELF-CHECKS:
            // 1. Symmetry
            for (int f1 = 0; f1 < nf; ++f1) {
                for (int f2 = f1 + 1; f2 < nf; ++f2) {
                    for (int gi = 0; gi < num_G; ++gi) {
                        assert(counts[((size_t)f1 * nf + f2) * num_G + gi] ==
                               counts[((size_t)f2 * nf + f1) * num_G + gi]);
                    }
                }
            }
            // 2. Aut(tau) invariance
            for (int ai = 0; ai < aut_sz; ++ai) {
                const auto& fp = aut_fperms[ai];
                for (int f1 = 0; f1 < nf; ++f1) {
                    for (int f2 = 0; f2 < nf; ++f2) {
                        for (int gi = 0; gi < num_G; ++gi) {
                            assert(counts[((size_t)f1 * nf + f2) * num_G + gi] ==
                                   counts[((size_t)fp[f1] * nf + fp[f2]) * num_G + gi]);
                        }
                    }
                }
            }
            // 3. Partition of unity
            int64_t splits = nCr(nrem, r);
            for (int gi = 0; gi < num_G; ++gi) {
                int64_t tot = 0;
                for (int f1 = 0; f1 < nf; ++f1)
                    for (int f2 = 0; f2 < nf; ++f2)
                        tot += counts[((size_t)f1 * nf + f2) * num_G + gi];
                assert(tot == (int64_t)embs[k][ti][gi].size() * splits);
            }

            // Collect sparse upper-triangle nonzeros (f1 <= f2, gi, cnt)
            struct Entry { int32_t f1, f2, gi; int64_t cnt; };
            std::vector<Entry> nnz;
            for (int f1 = 0; f1 < nf; ++f1) {
                for (int f2 = f1; f2 < nf; ++f2) {
                    for (int gi = 0; gi < num_G; ++gi) {
                        int64_t c = counts[((size_t)f1 * nf + f2) * num_G + gi];
                        if (c != 0) nnz.push_back({f1, f2, gi, c});
                    }
                }
            }

            write_i32(nf);
            write_i32((int32_t)aut_sz);
            for (int ai = 0; ai < aut_sz; ++ai) {
                out.write((const char*)aut_fperms[ai].data(), (size_t)nf * 4);
            }
            write_i64(denom);
            write_i64((int64_t)nnz.size());
            for (const auto& e : nnz) {
                write_i32(e.f1);
                write_i32(e.f2);
                write_i32(e.gi);
                write_i64(e.cnt);
            }
        }
        std::cout << "  [SOS k=" << k << ", m=" << m << "] " << nt << " types verified EXACT!" << std::endl;
    }

    out.close();
    std::cout << "[C++ Builder] Successfully wrote " << out_path << std::endl;
    return 0;
}
