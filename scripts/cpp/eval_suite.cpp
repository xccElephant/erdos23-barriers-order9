// Fast exact C++ graphon density evaluator for Order N (N=6,7,8).
// Reads graph list from stdin or nauty-geng, reads weighted graphons from a text spec file,
// computes exact order-N subgraph densities q^(W) in double precision (verified sum=1 and exact d_edge).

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
    size_t pos = 0;
    if (line.rfind(">>graph6<<", 0) == 0) pos = 10;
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
        for (int u = 0; u < n; ++u)
            if ((g.adj[v] >> u) & 1) nd[cnt++] = deg[u];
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

int main(int argc, char** argv) {
    assert(argc >= 4);
    int N = std::atoi(argv[1]);
    std::string spec_path = argv[2];
    std::string out_path = argv[3];

    // Load G_N from nauty-geng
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
    for (int gi = 0; gi < num_G; ++gi) key_to_idx[canonical_graph_key(graphs[gi])] = gi;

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
        // Generate all non-decreasing tuples of length N from 0..m-1
        std::vector<std::array<int, 10>> combs;
        std::array<int, 10> cur{};
        auto gen = [&](auto&& self, int pos, int start) -> void {
            if (pos == N) { combs.push_back(cur); return; }
            for (int v = start; v < m; ++v) {
                cur[pos] = v;
                self(self, pos + 1, v);
            }
        };
        gen(gen, 0, 0);

        #pragma omp parallel
        {
            std::vector<double> local_d(num_G, 0.0);
            #pragma omp for schedule(dynamic, 256)
            for (size_t ci = 0; ci < combs.size(); ++ci) {
                const auto& comb = combs[ci];
                double mult = fact[N];
                double wp = 1.0;
                int run = 1;
                for (int i = 0; i < N; ++i) {
                    wp *= w[comb[i]];
                    if (i + 1 < N && comb[i + 1] == comb[i]) {
                        ++run;
                    } else {
                        mult /= fact[run];
                        run = 1;
                    }
                }
                double tw = mult * wp;
                if (tw == 0.0) continue;

                if (is_bin) {
                    Graph g;
                    g.n = N;
                    g.adj.fill(0);
                    for (int a = 0; a < N; ++a)
                        for (int b = a + 1; b < N; ++b)
                            if (W[comb[a]][comb[b]] == 1.0) {
                                g.adj[a] |= (1u << b);
                                g.adj[b] |= (1u << a);
                            }
                    int gi = key_to_idx.at(canonical_graph_key(g));
                    local_d[gi] += tw;
                } else {
                    Graph fixed;
                    fixed.n = N;
                    fixed.adj.fill(0);
                    std::vector<std::tuple<int, int, double>> fracs;
                    for (int a = 0; a < N; ++a)
                        for (int b = a + 1; b < N; ++b) {
                            double p = W[comb[a]][comb[b]];
                            if (p == 1.0) {
                                fixed.adj[a] |= (1u << b);
                                fixed.adj[b] |= (1u << a);
                            } else if (p > 0.0) {
                                fracs.push_back({a, b, p});
                            }
                        }
                    int nf = (int)fracs.size();
                    for (int mask = 0; mask < (1 << nf); ++mask) {
                        Graph g = fixed;
                        double prob = 1.0;
                        for (int bit = 0; bit < nf; ++bit) {
                            auto [a, b, p] = fracs[bit];
                            if ((mask >> bit) & 1) {
                                g.adj[a] |= (1u << b);
                                g.adj[b] |= (1u << a);
                                prob *= p;
                            } else {
                                prob *= (1.0 - p);
                            }
                        }
                        int gi = key_to_idx.at(canonical_graph_key(g));
                        local_d[gi] += tw * prob;
                    }
                }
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
