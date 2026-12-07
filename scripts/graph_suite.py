"""
Zero-Tolerance Concrete Graph & Graphon Test Suite for Erdős #23.
Computes EXACT rational (Fraction) order-N induced subgraph densities q^(W) and
EXACT D_2(W) = d_mono(W) / 2 for a diverse suite of triangle-free graphons spanning
all edge densities, especially the open middle band (0.2486, 0.3197).
"""

from __future__ import annotations
import itertools
from fractions import Fraction
import numpy as np
from flag_core import FlagAlgebra, canonical_adj_key, is_triangle_free


def exact_maxcut_weighted(
    m: int, weights: list[Fraction], edge_w: list[list[Fraction]]
) -> tuple[Fraction, Fraction]:
    """
    For a weighted blow-up graphon on m parts with part weights w_i (sum = 1)
    and symmetric edge weights W_{ij} in [0, 1] (W_{ii} = 0):
    Returns exact (d_edge, d_mono) where:
      d_edge = sum_{i,j} w_i w_j W_{ij}
      d_mono = min_{x in {0,1}^m} sum_{i,j: x_i == x_j} w_i w_j W_{ij} = 2 * D_2(W).
    (Since the cut function is multilinear in x_i in [0,1] with zero diagonal,
    its minimum over [0,1]^m is ALWAYS achieved at a corner x in {0,1}^m!)
    """
    assert sum(weights) == Fraction(1, 1)
    d_edge = Fraction(0, 1)
    # Precompute pair weights P_{ij} = w_i * w_j * W_{ij} for i < j
    pairs = []
    for i in range(m):
        assert edge_w[i][i] == 0
        for j in range(i + 1, m):
            p = weights[i] * weights[j] * edge_w[i][j]
            if p > 0:
                pairs.append((i, j, p))
                d_edge += 2 * p

    # Exact brute force over 2^(m-1) bipartitions (fix vertex 0 to side 0)
    # Works fast up to m <= 22 in Python
    if m <= 22:
        # Gray code enumeration for speed
        best_cut = Fraction(-1, 1)
        # Convert to scaled integers for blazing fast inner loop
        # Find common denominator
        from math import lcm
        den = 1
        for _, _, p in pairs:
            den = lcm(den, p.denominator)
        ipairs = [(i, j, int(p * den)) for i, j, p in pairs]
        # Adjacency list of integer weights
        adj_w = [[] for _ in range(m)]
        for i, j, w in ipairs:
            adj_w[i].append((j, w))
            adj_w[j].append((i, w))
        tot_int = sum(w for _, _, w in ipairs)

        side = [0] * m
        cur_cut = 0
        best_cut_int = 0
        # Gray code over bits 0..m-2 representing vertices 1..m-1
        prev_g = 0
        for step in range(1, 1 << (m - 1)):
            g = step ^ (step >> 1)
            diff = g ^ prev_g
            v = diff.bit_length()  # 1..m-1
            old_s = side[v]
            new_s = 1 - old_s
            side[v] = new_s
            delta = 0
            for u, w in adj_w[v]:
                if side[u] == old_s:
                    delta += w
                else:
                    delta -= w
            cur_cut += delta
            if cur_cut > best_cut_int:
                best_cut_int = cur_cut
            prev_g = g
        # Monochromatic unordered edge weight = tot_int - best_cut_int
        # Ordered monochromatic edge density d_mono = 2 * (tot_int - best_cut_int) / den
        d_mono = Fraction(2 * (tot_int - best_cut_int), den)
        return d_edge, d_mono
    else:
        raise ValueError(f"m={m} too large for brute-force exact MaxCut")


def exact_graphon_densities_frac(
    fa: FlagAlgebra, m: int, weights: list[Fraction], edge_w: list[list[Fraction]]
) -> list[Fraction]:
    """
    Compute EXACT rational order-N induced subgraph densities p(G, W) for a
    step-function graphon W on m parts with weights w_i and edge probabilities W_{ij} in [0,1].
    Handles both {0,1}-valued blow-ups and fractional W_{ij} (like t * W_{C_5})!
    """
    N = fa.N
    assert sum(weights) == Fraction(1, 1)
    # Verify triangle-freeness of support
    for i in range(m):
        assert edge_w[i][i] == 0
        for j in range(i + 1, m):
            if edge_w[i][j] > 0:
                for k in range(j + 1, m):
                    if edge_w[i][k] > 0 and edge_w[j][k] > 0:
                        raise ValueError("Graphon support contains a triangle!")

    is_binary = all(
        edge_w[i][j] in (0, 1) for i in range(m) for j in range(m)
    )

    from math import factorial

    fact_N = factorial(N)
    dens = [Fraction(0, 1)] * fa.num_graphs

    # Sum over multisets of size N from {0..m-1} (combinations_with_replacement)
    # Multiply by multinomial coefficient N! / prod(c_i!) * prod(w_i^{c_i})
    for comb in itertools.combinations_with_replacement(range(m), N):
        # Compute weight * multinomial coeff
        counts = {}
        for x in comb:
            counts[x] = counts.get(x, 0) + 1
        mult = fact_N
        w_prod = Fraction(1, 1)
        for x, c in counts.items():
            mult //= factorial(c)
            w_prod *= weights[x] ** c
        if w_prod == 0:
            continue
        term_w = mult * w_prod

        if is_binary:
            adj = [0] * N
            for a in range(N):
                ca = comb[a]
                for b in range(a + 1, N):
                    if edge_w[ca][comb[b]] == 1:
                        adj[a] |= 1 << b
                        adj[b] |= 1 << a
            g_idx = fa.key_to_idx[canonical_adj_key(N, adj)]
            dens[g_idx] += term_w
        else:
            # Find all pairs (a, b) with 0 < W[comb[a], comb[b]] < 1 and = 1
            fixed_adj = [0] * N
            frac_edges = []
            for a in range(N):
                ca = comb[a]
                for b in range(a + 1, N):
                    p = edge_w[ca][comb[b]]
                    if p == 1:
                        fixed_adj[a] |= 1 << b
                        fixed_adj[b] |= 1 << a
                    elif p > 0:
                        frac_edges.append((a, b, p))
            nf = len(frac_edges)
            for mask in range(1 << nf):
                adj = list(fixed_adj)
                prob = Fraction(1, 1)
                for bit in range(nf):
                    a, b, p = frac_edges[bit]
                    if (mask >> bit) & 1:
                        adj[a] |= 1 << b
                        adj[b] |= 1 << a
                        prob *= p
                    else:
                        prob *= (1 - p)
                g_idx = fa.key_to_idx[canonical_adj_key(N, adj)]
                dens[g_idx] += term_w * prob

    assert sum(dens) == Fraction(1, 1), f"Densities sum to {sum(dens)} != 1"
    return dens


def adj_from_edges(m: int, edges: list[tuple[int, int]]) -> list[list[Fraction]]:
    W = [[Fraction(0, 1)] * m for _ in range(m)]
    for u, v in edges:
        W[u][v] = Fraction(1, 1)
        W[v][u] = Fraction(1, 1)
    return W


def build_test_graphons() -> list[dict]:
    """Build a comprehensive list of triangle-free test graphons."""
    suite = []

    def add_graphon(name: str, m: int, weights: list[Fraction], W: list[list[Fraction]]):
        d_edge, d_mono = exact_maxcut_weighted(m, weights, W)
        suite.append(
            {
                "name": name,
                "m": m,
                "weights": weights,
                "W": W,
                "d_edge": d_edge,
                "d_mono": d_mono,
                "D2": d_mono / 2,
            }
        )

    # 1. Balanced C5 blow-up (extremal: d_edge = 0.40, D2 = 0.04)
    c5_W = adj_from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])
    add_graphon("W_C5_balanced", 5, [Fraction(1, 5)] * 5, c5_W)

    # 2. Unbalanced C5 blow-ups inside (0.2486, 0.3197)
    for name, ws in [
        ("C5_unbal_319", [Fraction(56, 100), Fraction(11, 100), Fraction(11, 100), Fraction(11, 100), Fraction(11, 100)]),
        ("C5_unbal_300", [Fraction(60, 100), Fraction(10, 100), Fraction(10, 100), Fraction(10, 100), Fraction(10, 100)]),
        ("C5_unbal_270", [Fraction(66, 100), Fraction(17, 200), Fraction(17, 200), Fraction(17, 200), Fraction(17, 200)]),
        ("C5_asym_310", [Fraction(35, 100), Fraction(25, 100), Fraction(15, 100), Fraction(15, 100), Fraction(10, 100)]),
        ("C5_asym_280", [Fraction(40, 100), Fraction(10, 100), Fraction(20, 100), Fraction(20, 100), Fraction(10, 100)]),
    ]:
        add_graphon(name, 5, ws, c5_W)

    # 3. Scaled C5 graphons t * W_C5 inside (0.2486, 0.3197)
    for num, den in [(3, 4), (4, 5), (7, 10), (5, 8)]:
        t = Fraction(num, den)
        Wt = [[c5_W[i][j] * t for j in range(5)] for i in range(5)]
        add_graphon(f"scaled_C5_{num}_{den}", 5, [Fraction(1, 5)] * 5, Wt)

    # 4. C5 + isolated vertices inside (0.2486, 0.3197)
    c5_iso_W = adj_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])
    for alpha in [Fraction(88, 100), Fraction(85, 100), Fraction(80, 100)]:
        ws = [alpha / 5] * 5 + [1 - alpha]
        add_graphon(f"C5_plus_iso_{int(alpha*100)}", 6, ws, c5_iso_W)

    # 5. C5 disjoint union K_{1,1} (bipartite + odd core)
    c5_k2_W = adj_from_edges(7, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6)])
    for alpha in [Fraction(8, 10), Fraction(7, 10)]:
        ws = [alpha / 5] * 5 + [(1 - alpha) / 2, (1 - alpha) / 2]
        add_graphon(f"C5_disj_K2_{int(alpha*10)}", 7, ws, c5_k2_W)

    # 6. Petersen graph (m=10, 3-regular -> d_edge = 0.30, D2 = 0.03)
    pet_edges = (
        [(i, (i + 1) % 5) for i in range(5)]
        + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
        + [(i, 5 + i) for i in range(5)]
    )
    pet_W = adj_from_edges(10, pet_edges)
    add_graphon("Petersen_unif", 10, [Fraction(1, 10)] * 10, pet_W)

    # 7. Clebsch graph srg(16, 5, 0, 2) (folded 5-cube: vertices are 0..15, edge iff hamming dist 1 or 4)
    cl_edges = []
    for i in range(16):
        for j in range(i + 1, 16):
            hd = (i ^ j).bit_count()
            if hd == 1 or hd == 4:
                cl_edges.append((i, j))
    assert len(cl_edges) == 40
    cl_W = adj_from_edges(16, cl_edges)
    add_graphon("Clebsch_unif", 16, [Fraction(1, 16)] * 16, cl_W)

    # 8. Kalbfleisch (3,5)-Ramsey circulant C_13(1, 5) (d_edge = 4/13 = 0.3077)
    k13_edges = set()
    for i in range(13):
        for d in [1, 5]:
            j = (i + d) % 13
            k13_edges.add((min(i, j), max(i, j)))
    k13_W = adj_from_edges(13, sorted(k13_edges))
    add_graphon("Kalbfleisch_C13_1_5", 13, [Fraction(1, 13)] * 13, k13_W)

    # 9. Grötzsch graph (m=11, |E|=20 -> d_edge = 40/121 = 0.3306) + weighted variant in band
    gr_edges = (
        [(i, (i + 1) % 5) for i in range(5)]
        + [(i, 5 + (i + 1) % 5) for i in range(5)]
        + [(i, 5 + (i - 1) % 5) for i in range(5)]
        + [(5 + i, 10) for i in range(5)]
    )
    gr_W = adj_from_edges(11, gr_edges)
    add_graphon("Grotzsch_unif", 11, [Fraction(1, 11)] * 11, gr_W)
    add_graphon(
        "Grotzsch_weighted_band",
        11,
        [Fraction(3, 40)] * 5 + [Fraction(3, 40)] * 5 + [Fraction(10, 40)],
        gr_W,
    )

    # 10. Circulant C_19(1, 4, 7) (6-regular, K3-free, d_edge = 6/19 = 0.3158)
    c19_edges = set()
    for i in range(19):
        for d in [1, 4, 7]:
            j = (i + d) % 19
            c19_edges.add((min(i, j), max(i, j)))
    c19_W = adj_from_edges(19, sorted(c19_edges))
    add_graphon("Circulant_C19_1_4_7", 19, [Fraction(1, 19)] * 19, c19_W)

    # 11. Circulant C_21(1, 3, 8) (6-regular, K3-free, d_edge = 6/21 = 0.2857)
    c21_edges = set()
    for i in range(21):
        for d in [1, 3, 8]:
            j = (i + d) % 21
            c21_edges.add((min(i, j), max(i, j)))
    c21_W = adj_from_edges(21, sorted(c21_edges))
    add_graphon("Circulant_C21_1_3_8", 21, [Fraction(1, 21)] * 21, c21_W)

    # 12. Mobius ladder And(3) = C_8(1, 4) (3-regular, d_edge = 3/8 = 0.375)
    v8_edges = [(i, (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(4)]
    v8_W = adj_from_edges(8, v8_edges)
    add_graphon("Andrasfai3_V8", 8, [Fraction(1, 8)] * 8, v8_W)

    # 13. Complete bipartite K_{1/2, 1/2} and K_{0.3, 0.7}
    k2_W = adj_from_edges(2, [(0, 1)])
    add_graphon("K_half_half", 2, [Fraction(1, 2), Fraction(1, 2)], k2_W)
    add_graphon("K_02_08", 2, [Fraction(1, 5), Fraction(4, 5)], k2_W)

    return suite


def compute_suite_densities(fa: FlagAlgebra, suite: list[dict], max_m: int = 21) -> list[dict]:
    """Compute exact rational density vector q^(W) on fa for every graphon with m <= max_m."""
    res = []
    for item in suite:
        if item["m"] > max_m:
            continue
        q_frac = exact_graphon_densities_frac(fa, item["m"], item["weights"], item["W"])
        # Verify edge density matches EXACTLY!
        calc_e = sum(q_frac[i] * fa.d_edge_frac[i] for i in range(fa.num_graphs))
        assert calc_e == item["d_edge"], (
            f"Edge density mismatch on {item['name']}: {calc_e} != {item['d_edge']}"
        )
        entry = dict(item)
        entry["q_frac"] = q_frac
        entry["q"] = np.array([float(x) for x in q_frac], dtype=np.float64)
        res.append(entry)
    return res


if __name__ == "__main__":
    suite = build_test_graphons()
    print(f"{'Name':<25} {'m':>3} {'d_edge':>10} {'D2/n^2':>10} {'d_mono':>10}")
    for s in suite:
        print(
            f"{s['name']:<25} {s['m']:>3} {float(s['d_edge']):>10.6f} "
            f"{float(s['D2']):>10.6f} {float(s['d_mono']):>10.6f}"
        )
    fa6 = FlagAlgebra(6)
    res6 = compute_suite_densities(fa6, suite, max_m=16)
    print(f"\nVerified exact Fraction order-6 densities for {len(res6)} graphons (0 errors)!")
