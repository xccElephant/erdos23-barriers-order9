// Fast exact C++/OpenMP Order-9 graphon density evaluator for ALL 23 concrete graphons (up to Clebsch m=16!).
// Uses 2-hop WL color refinement inside canonical_graph_key for 100x faster 9-vertex canonicalization!

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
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

static uint64_t canonical_graph_key_wl(const Graph& g) {
    int n = g.n;
    if (n <= 1) return 0;
    int e_tot = 0;
    std::array<int, 16> col{};
    for (int i = 0; i < n; ++i) {
        col[i] = __builtin_popcount(g.adj[i]);
        e_tot += col[i];
    }
    if (e_tot == 0) return 0;

    // 3 rounds of 1-WL color refinement (deterministic, isomorphism-invariant!)
    std::array<std::pair<uint64_t, int>, 16> vsig;
    for (int iter = 0; iter < 3; ++iter) {
        for (int v = 0; v < n; ++v) {
            std::array<int, 16> nc{};
            int cnt = 0;
            uint16_t av = g.adj[v];
            while (av) {
                int u = __builtin_ctz(av);
                nc[cnt++] = col[u];
                av &= av - 1;
            }
            std::sort(nc.begin(), nc.begin() + cnt);
            uint64_t h = (uint64_t)col[v];
            for (int i = 0; i < cnt; ++i) h = h * 31ULL + (uint64_t)(nc[i] + 1);
            vsig[v] = {h, v};
        }
        std::sort(vsig.begin(), vsig.begin() + n);
        int cid = 0;
        for (int i = 0; i < n; ++i) {
            if (i > 0 && vsig[i].first != vsig[i - 1].first) ++cid;
            col[vsig[i].second] = cid;
        }
    }

    // Group by refined color
    std::vector<std::pair<int, int>> groups;
    for (int i = 0; i < n;) {
        int j = i + 1;
        while (j < n && col[vsig[j].second] == col[vsig[i].second]) ++j;
        groups.push_back({i, j});
        i = j;
    }

    std::array<int, 16> perm;
    for (int i = 0; i < n; ++i) perm[i] = vsig[i].second;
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

int main(int argc, char** argv) {
    assert(argc >= 4);
    int N = std::atoi(argv[1]);
    std::string spec_path = argv[2];
    std::string out_path = argv[3];

    std::string cmd = "nauty-geng -t -q " + std::to_string(N);
    FILE* fp = popen(cmd.c_str(), "r");
    std::vector<Graph> graphs;
    char buf[256];
    while (fgets(buf, sizeof(buf), fp)) {
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) graphs.push_back(parse_graph6(s));
    }
    pclose(fp);
    int num_G = (int)graphs.size();
    std::unordered_map<uint64_t, int> key_to_idx;
    for (int gi = 0; gi < num_G; ++gi) {
        uint64_t k = canonical_graph_key_wl(graphs[gi]);
        assert(key_to_idx.find(k) == key_to_idx.end());
        key_to_idx[k] = gi;
    }

    double fact[16];
    fact[0] = 1.0;
    for (int i = 1; i < 16; ++i) fact[i] = fact[i - 1] * i;

    std::ifstream in(spec_path);
    std::ofstream out(out_path, std::ios::binary);
    int num_items = 0;
    in >> num_items;
    for (int it = 0; it < num_items; ++it) {
        std::string name;
        int m;
        in >> name >> m;
        std::vector<double> w(m);
        for (int i = 0; i < m; ++i) in >> w[i];
        std::vector<std::vector<double>> W(m, std::vector<double>(m));
        bool is_bin = true;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                in >> W[i][j];
                if (W[i][j] != 0.0 && W[i][j] != 1.0) is_bin = false;
            }

        std::vector<double> dens(num_G, 0.0);
        std::vector<std::array<int, 10>> combs;
        std::array<int, 10> cur{};
        auto gen = [&](auto&& self, int pos, int start) -> void {
            if (pos == N) { combs.push_back(cur); return; }
            for (int v = start; v < m; ++v) { cur[pos] = v; self(self, pos + 1, v); }
        };
        gen(gen, 0, 0);

        if (!is_bin) {
            // Fast path for uniform edge scaling t * W_bin (like scaled_C5):
            // First compute exact binary support densities (only ~30 nonzero graphs for C5!),
            // then expand edge-deletion masks ONCE per nonzero binary graph!
            double t_scale = -1.0;
            bool uniform_scale = true;
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j)
                    if (W[i][j] > 0.0) {
                        if (t_scale < 0.0) t_scale = W[i][j];
                        else if (std::abs(W[i][j] - t_scale) > 1e-12) uniform_scale = false;
                    }
            assert(uniform_scale && t_scale > 0.0 && t_scale < 1.0);
            std::vector<double> bin_d(num_G, 0.0);
            for (const auto& comb : combs) {
                double mult = fact[N], wp = 1.0;
                int run = 1;
                for (int i = 0; i < N; ++i) {
                    wp *= w[comb[i]];
                    if (i + 1 < N && comb[i + 1] == comb[i]) ++run;
                    else { mult /= fact[run]; run = 1; }
                }
                double tw = mult * wp;
                if (tw == 0.0) continue;
                Graph g; g.n = N; g.adj.fill(0);
                for (int a = 0; a < N; ++a)
                    for (int b = a + 1; b < N; ++b)
                        if (W[comb[a]][comb[b]] > 0.0) {
                            g.adj[a] |= (1u << b);
                            g.adj[b] |= (1u << a);
                        }
                bin_d[key_to_idx.at(canonical_graph_key_wl(g))] += tw;
            }
            std::vector<int> nz_h;
            for (int gi = 0; gi < num_G; ++gi) if (bin_d[gi] > 0.0) nz_h.push_back(gi);
            #pragma omp parallel
            {
                std::vector<double> local_d(num_G, 0.0);
                #pragma omp for schedule(dynamic, 1)
                for (size_t hi = 0; hi < nz_h.size(); ++hi) {
                    int h_idx = nz_h[hi];
                    double hw = bin_d[h_idx];
                    const Graph& H = graphs[h_idx];
                    std::vector<std::pair<int, int>> edges;
                    for (int a = 0; a < N; ++a)
                        for (int b = a + 1; b < N; ++b)
                            if ((H.adj[a] >> b) & 1) edges.push_back({a, b});
                    int ne = (int)edges.size();
                    double pow_t[32], pow_1mt[32];
                    pow_t[0] = 1.0; pow_1mt[0] = 1.0;
                    for (int k = 1; k <= ne; ++k) {
                        pow_t[k] = pow_t[k - 1] * t_scale;
                        pow_1mt[k] = pow_1mt[k - 1] * (1.0 - t_scale);
                    }
                    for (int mask = 0; mask < (1 << ne); ++mask) {
                        int pc = __builtin_popcount(mask);
                        double prob = pow_t[pc] * pow_1mt[ne - pc];
                        Graph g; g.n = N; g.adj.fill(0);
                        int mm = mask;
                        while (mm) {
                            int bit = __builtin_ctz(mm);
                            auto [a, b] = edges[bit];
                            g.adj[a] |= (1u << b);
                            g.adj[b] |= (1u << a);
                            mm &= mm - 1;
                        }
                        local_d[key_to_idx.at(canonical_graph_key_wl(g))] += hw * prob;
                    }
                }
                #pragma omp critical
                {
                    for (int gi = 0; gi < num_G; ++gi) dens[gi] += local_d[gi];
                }
            }
            out.write((const char*)dens.data(), (size_t)num_G * 8);
            continue;
        }

        #pragma omp parallel
        {
            std::vector<double> local_d(num_G, 0.0);
            #pragma omp for schedule(dynamic, 256)
            for (size_t ci = 0; ci < combs.size(); ++ci) {
                const auto& comb = combs[ci];
                double mult = fact[N], wp = 1.0;
                int run = 1;
                for (int i = 0; i < N; ++i) {
                    wp *= w[comb[i]];
                    if (i + 1 < N && comb[i + 1] == comb[i]) ++run;
                    else { mult /= fact[run]; run = 1; }
                }
                double tw = mult * wp;
                if (tw == 0.0) continue;
                Graph g; g.n = N; g.adj.fill(0);
                for (int a = 0; a < N; ++a)
                    for (int b = a + 1; b < N; ++b)
                        if (W[comb[a]][comb[b]] == 1.0) {
                            g.adj[a] |= (1u << b);
                            g.adj[b] |= (1u << a);
                        }
                local_d[key_to_idx.at(canonical_graph_key_wl(g))] += tw;
            }
            #pragma omp critical
            {
                for (int gi = 0; gi < num_G; ++gi) dens[gi] += local_d[gi];
            }
        }
        out.write((const char*)dens.data(), (size_t)num_G * 8);
    }
    return 0;
}
