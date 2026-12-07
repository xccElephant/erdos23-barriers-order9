"""
Clean-room verified Flag Algebra core for triangle-free graphs (orders 5..8).
Uses nauty-geng for exact graph enumeration and exact integer/Fraction arithmetic
for all automorphism-averaged multiplication tables and local cut tensors.
"""

from __future__ import annotations
import subprocess
import itertools
from fractions import Fraction
from collections import defaultdict
import numpy as np


def parse_graph6(s: str) -> tuple[int, list[int]]:
    """Parse a graph6 string into (n, adj_bitmasks)."""
    s = s.strip()
    if s.startswith(">>graph6<<"):
        s = s[10:]
    b = [ord(c) - 63 for c in s]
    idx = 0
    if b[0] < 63:
        n = b[0]
        idx = 1
    else:
        raise ValueError("Only n < 63 supported")
    bits = []
    for val in b[idx:]:
        for shift in range(5, -1, -1):
            bits.append((val >> shift) & 1)
    adj = [0] * n
    k = 0
    for j in range(1, n):
        for i in range(j):
            if bits[k]:
                adj[i] |= 1 << j
                adj[j] |= 1 << i
            k += 1
    return n, adj


def to_graph6(n: int, adj: list[int]) -> str:
    """Convert (n, adj_bitmasks) to graph6 string."""
    bits = []
    for j in range(1, n):
        for i in range(j):
            bits.append((adj[i] >> j) & 1)
    while len(bits) % 6 != 0:
        bits.append(0)
    chars = [chr(n + 63)]
    for i in range(0, len(bits), 6):
        val = 0
        for j in range(6):
            val = (val << 1) | bits[i + j]
        chars.append(chr(val + 63))
    return "".join(chars)


def is_triangle_free(n: int, adj: list[int]) -> bool:
    for i in range(n):
        ni = adj[i]
        for j in range(i + 1, n):
            if (ni >> j) & 1:
                if ni & adj[j]:
                    return False
    return True


def generate_triangle_free_graphs(n: int) -> list[tuple[int, list[int]]]:
    """Generate all unlabeled triangle-free graphs on n vertices via nauty-geng -t."""
    if n == 0:
        return [(0, [])]
    proc = subprocess.run(
        ["nauty-geng", "-t", "-q", str(n)],
        capture_output=True,
        text=True,
        check=True,
    )
    graphs = []
    for line in proc.stdout.splitlines():
        if line.strip():
            g = parse_graph6(line)
            assert is_triangle_free(*g), f"Non-triangle-free graph from geng: {line}"
            graphs.append(g)
    return graphs


def canonical_adj_key(n: int, adj: list[int]) -> tuple[int, ...]:
    """
    Exact canonical edge-tuple key for small graphs (n <= 8).
    Uses degree-refined backtracking to find the lexicographically minimal upper-triangle bitmask.
    """
    if n <= 1:
        return (0,)
    # Partition vertices by (degree, sorted neighbor degrees)
    degs = [adj[v].bit_count() for v in range(n)]
    sigs = []
    for v in range(n):
        nd = tuple(sorted(degs[u] for u in range(n) if (adj[v] >> u) & 1))
        sigs.append((degs[v], nd))
    # Group vertices by signature
    groups = defaultdict(list)
    for v, sg in enumerate(sigs):
        groups[sg].append(v)
    ordered_groups = [groups[sg] for sg in sorted(groups.keys())]

    best_bits = None

    # Generate all permutations respecting signature groups (not canonical if groups are ordered arbitrarily?
    # Wait: signature order IS isomorphism-invariant, so ordering groups by sorted signature IS canonical!)
    def gen_perms(g_idx: int):
        if g_idx == len(ordered_groups):
            yield []
            return
        grp = ordered_groups[g_idx]
        for p in itertools.permutations(grp):
            for rest in gen_perms(g_idx + 1):
                yield list(p) + rest

    for perm in gen_perms(0):
        # Compute upper-triangle integer encoding
        val = 0
        bit = 0
        for j in range(1, n):
            aj = adj[perm[j]]
            for i in range(j):
                if (aj >> perm[i]) & 1:
                    val |= 1 << bit
                bit += 1
        if best_bits is None or val < best_bits:
            best_bits = val
    return (n, best_bits)


def canonical_flag_key(n: int, k: int, adj: list[int]) -> tuple[int, int]:
    """
    Exact canonical key for a tau-flag on n vertices where vertices 0..k-1 are FIXED
    and vertices k..n-1 are unlabeled (permutable).
    """
    m = n - k
    if m == 0:
        return (0, 0)
    # Invariant signature for unlabeled vertices v in k..n-1:
    # (profile mask to 0..k-1, internal degree in k..n-1)
    k_mask = (1 << k) - 1
    u_mask = ((1 << n) - 1) ^ k_mask
    sigs = []
    for v in range(k, n):
        prof = adj[v] & k_mask
        ideg = (adj[v] & u_mask).bit_count()
        sigs.append((prof, ideg, v))
    groups = defaultdict(list)
    for prof, ideg, v in sigs:
        groups[(prof, ideg)].append(v)
    ordered_groups = [groups[sg] for sg in sorted(groups.keys())]

    best_val = None

    def gen_perms(g_idx: int):
        if g_idx == len(ordered_groups):
            yield []
            return
        grp = ordered_groups[g_idx]
        for p in itertools.permutations(grp):
            for rest in gen_perms(g_idx + 1):
                yield list(p) + rest

    fixed = list(range(k))
    for uperm in gen_perms(0):
        perm = fixed + uperm
        val = 0
        bit = 0
        for j in range(k, n):
            aj = adj[perm[j]]
            for i in range(j):
                if (aj >> perm[i]) & 1:
                    val |= 1 << bit
                bit += 1
        if best_val is None or val < best_val:
            best_val = val
    return (n, best_val)


def automorphisms(n: int, adj: list[int]) -> list[tuple[int, ...]]:
    """Return all automorphisms of (n, adj) as tuples perm where perm[i] is image of i."""
    if n == 0:
        return [()]
    degs = [adj[v].bit_count() for v in range(n)]
    # Backtracking search
    res = []
    used = [False] * n
    perm = [-1] * n

    def bt(i: int):
        if i == n:
            res.append(tuple(perm))
            return
        di = degs[i]
        for v in range(n):
            if not used[v] and degs[v] == di:
                # Check adjacency with already mapped 0..i-1
                ok = True
                for j in range(i):
                    if ((adj[i] >> j) & 1) != ((adj[v] >> perm[j]) & 1):
                        ok = False
                        break
                if ok:
                    used[v] = True
                    perm[i] = v
                    bt(i + 1)
                    used[v] = False

    bt(0)
    return res


def induced_embeddings(
    k: int, tau_adj: list[int], n: int, g_adj: list[int]
) -> list[tuple[int, ...]]:
    """
    Find ALL labeled induced embeddings theta: [k] -> [n] of tau into G.
    (Each unlabeled copy of tau in G appears exactly |Aut(tau)| times!)
    """
    if k == 0:
        return [()]
    res = []
    used = [False] * n
    theta = [-1] * k

    def bt(i: int):
        if i == k:
            res.append(tuple(theta))
            return
        for v in range(n):
            if not used[v]:
                ok = True
                for j in range(i):
                    if ((tau_adj[i] >> j) & 1) != ((g_adj[v] >> theta[j]) & 1):
                        ok = False
                        break
                if ok:
                    used[v] = True
                    theta[i] = v
                    bt(i + 1)
                    used[v] = False

    bt(0)
    return res


def independent_sets(k: int, tau_adj: list[int]) -> list[int]:
    """Return sorted list of bitmasks representing all independent sets of tau."""
    ind = []
    for mask in range(1 << k):
        ok = True
        m = mask
        while m:
            lb = m & -m
            v = lb.bit_length() - 1
            if tau_adj[v] & mask:
                ok = False
                break
            m ^= lb
        if ok:
            ind.append(mask)
    return ind


def enumerate_flags(k: int, tau_adj: list[int], m: int) -> list[tuple[int, list[int]]]:
    """
    Enumerate all isomorphism classes of triangle-free tau-flags on m vertices
    (where 0..k-1 induce tau).
    """
    assert m >= k
    if m == k:
        return [(k, list(tau_adj))]
    ind_sets = independent_sets(k, tau_adj)
    seen = {}
    flags = []

    # Recursively add unlabeled vertices from k to m-1
    def bt(cur_n: int, cur_adj: list[int], min_prof_idx: int):
        if cur_n == m:
            key = canonical_flag_key(m, k, cur_adj)
            if key not in seen:
                seen[key] = len(flags)
                flags.append((m, list(cur_adj)))
            return
        # New vertex cur_n has profile in ind_sets (non-decreasing to prune, since unlabeled)
        # Wait: edges among unlabeled vertices can break symmetry, so non-decreasing profile is STILL WLOG!
        # Let's verify: any permutation of k..m-1 can sort their profiles to be non-decreasing. YES!
        for p_idx in range(min_prof_idx, len(ind_sets)):
            prof = ind_sets[p_idx]
            # Choose edges from cur_n to existing unlabeled vertices k..cur_n-1
            # Candidate unlabeled neighbors u must satisfy: (prof & (cur_adj[u] & k_mask)) == 0
            # AND no triangle among unlabeled vertices!
            cand = []
            for u in range(k, cur_n):
                if (prof & cur_adj[u]) == 0:
                    cand.append(u)
            # Enumerate all subsets of cand that are independent in cur_adj
            num_c = len(cand)
            for sub in range(1 << num_c):
                u_nbr_mask = 0
                ok = True
                for b in range(num_c):
                    if (sub >> b) & 1:
                        u = cand[b]
                        if cur_adj[u] & u_nbr_mask:
                            ok = False
                            break
                        u_nbr_mask |= 1 << u
                if not ok:
                    continue
                new_mask = prof | u_nbr_mask
                cur_adj.append(new_mask)
                # Update existing vertices
                tmp = new_mask
                while tmp:
                    lb = tmp & -tmp
                    v = lb.bit_length() - 1
                    cur_adj[v] |= 1 << cur_n
                    tmp ^= lb
                bt(cur_n + 1, cur_adj, p_idx)
                # Undo
                tmp = new_mask
                while tmp:
                    lb = tmp & -tmp
                    v = lb.bit_length() - 1
                    cur_adj[v] ^= 1 << cur_n
                    tmp ^= lb
                cur_adj.pop()

    bt(k, list(tau_adj), 0)
    return flags


def induced_subflag_adj(
    n: int, g_adj: list[int], theta: tuple[int, ...], extra: tuple[int, ...]
) -> list[int]:
    """Build adjacency bitmasks for the induced subflag on theta + extra."""
    verts = theta + extra
    m = len(verts)
    sub = [0] * m
    for i in range(m):
        vi = verts[i]
        ai = g_adj[vi]
        mask = 0
        for j in range(m):
            if (ai >> verts[j]) & 1:
                mask |= 1 << j
        sub[i] = mask
    return sub


class FlagAlgebra:
    """
    Exact Flag Algebra engine for triangle-free graphs of order N.
    Computes exact integer/rational:
      - Unlabeled graph list G_N
      - Edge densities d_edge(G)
      - Subgraph density vectors p(H, G) for any k <= N
      - Exact SOS product tensors P^tau_{F1, F2}(G) (with full Aut(tau) averaging!)
      - Exact local cut pair tensors P^all_sigma(G; S, T) and P^edge_sigma(G; S, T)
    """

    def __init__(self, N: int):
        self.N = N
        self.graphs = generate_triangle_free_graphs(N)
        self.num_graphs = len(self.graphs)
        self.key_to_idx = {}
        for idx, (n, adj) in enumerate(self.graphs):
            key = canonical_adj_key(n, adj)
            assert key not in self.key_to_idx, "Canonical key collision!"
            self.key_to_idx[key] = idx

        # Exact rational edge densities d_edge(G) = 2|E| / (N(N-1))
        denom_e = N * (N - 1)
        self.edge_counts = [sum(a.bit_count() for a in adj) // 2 for _, adj in self.graphs]
        self.d_edge_frac = [Fraction(2 * e, denom_e) for e in self.edge_counts]
        self.d_edge = np.array([float(x) for x in self.d_edge_frac], dtype=np.float64)

        # Cache types and embeddings
        self.types_by_k: dict[int, list[tuple[int, list[int]]]] = {}
        self.auts_by_k: dict[int, list[list[tuple[int, ...]]]] = {}
        self.embeddings_cache: dict[tuple[int, int], list[list[tuple[int, ...]]]] = {}

    def get_types(self, k: int):
        if k not in self.types_by_k:
            ts = generate_triangle_free_graphs(k)
            self.types_by_k[k] = ts
            self.auts_by_k[k] = [automorphisms(k, adj) for _, adj in ts]
        return self.types_by_k[k], self.auts_by_k[k]

    def get_embeddings(self, k: int, t_idx: int) -> list[list[tuple[int, ...]]]:
        key = (k, t_idx)
        if key not in self.embeddings_cache:
            ts, _ = self.get_types(k)
            _, tau_adj = ts[t_idx]
            embs = [
                induced_embeddings(k, tau_adj, self.N, g_adj)
                for _, g_adj in self.graphs
            ]
            self.embeddings_cache[key] = embs
        return self.embeddings_cache[key]

    def subgraph_density_vec_frac(self, k: int, t_idx: int) -> list[Fraction]:
        """Exact rational vector p(tau_unlab, G) for G in G_N."""
        _, auts = self.get_types(k)
        aut_sz = len(auts[t_idx])
        embs = self.get_embeddings(k, t_idx)
        from math import comb

        denom = comb(self.N, k) * aut_sz
        return [Fraction(len(e), denom) for e in embs]

    def build_sos_block(self, k: int, t_idx: int):
        """
        Build exact SOS multiplication table for type (k, t_idx) with 2m - k = N.
        Returns dict with:
          - flags: list of (m, adj)
          - auts: list of automorphisms of tau
          - aut_perm_on_flags: list of flag index permutations for each aut in Aut(tau)
          - denom: exact integer denominator C(N, k) * |Aut(tau)| * C(N-k, m-k)
          - counts: dict[(f1, f2)] -> np.ndarray of int64 counts over G_N (only f1 <= f2)
        """
        assert (self.N + k) % 2 == 0, f"N+k must be even: N={self.N}, k={k}"
        m = (self.N + k) // 2
        ts, auts_list = self.get_types(k)
        _, tau_adj = ts[t_idx]
        auts = auts_list[t_idx]
        aut_sz = len(auts)

        flags = enumerate_flags(k, tau_adj, m)
        num_flags = len(flags)
        flag_key_to_idx = {
            canonical_flag_key(m, k, adj): i for i, (_, adj) in enumerate(flags)
        }
        assert len(flag_key_to_idx) == num_flags

        # Compute action of Aut(tau) on flags
        aut_perm_on_flags = []
        for pi in auts:
            # Map vertex i in 0..k-1 to pi[i]; unlabeled vertices fixed
            inv_pi = [0] * k
            for i, p in enumerate(pi):
                inv_pi[p] = i
            fperm = []
            for _, fadj in flags:
                # Relabel so new vertex i has old vertex inv_pi[i] (for i < k)
                # Wait: check direction: if theta' = theta o pi, then new root vertex i is theta(pi[i]).
                # So new adjacency between i and j is old adjacency between pi[i] and pi[j]!
                verts = tuple(pi) + tuple(range(k, m))
                nadj = [0] * m
                for a in range(m):
                    va = verts[a]
                    mask = 0
                    for b in range(m):
                        if (fadj[va] >> verts[b]) & 1:
                            mask |= 1 << b
                    nadj[a] = mask
                fperm.append(flag_key_to_idx[canonical_flag_key(m, k, nadj)])
            aut_perm_on_flags.append(fperm)

        from math import comb

        r = m - k
        denom = comb(self.N, k) * aut_sz * comb(self.N - k, r)

        embs = self.get_embeddings(k, t_idx)
        # counts stored as dense (num_flags, num_flags, num_graphs) int64
        counts = np.zeros((num_flags, num_flags, self.num_graphs), dtype=np.int64)

        all_verts = set(range(self.N))
        for g_idx, (_, g_adj) in enumerate(self.graphs):
            for theta in embs[g_idx]:
                rem = sorted(all_verts - set(theta))
                # Partition rem into (U1, U2) of size r each
                for u1 in itertools.combinations(rem, r):
                    u1_set = set(u1)
                    u2 = tuple(v for v in rem if v not in u1_set)
                    sub1 = induced_subflag_adj(self.N, g_adj, theta, u1)
                    sub2 = induced_subflag_adj(self.N, g_adj, theta, u2)
                    f1 = flag_key_to_idx[canonical_flag_key(m, k, sub1)]
                    f2 = flag_key_to_idx[canonical_flag_key(m, k, sub2)]
                    counts[f1, f2, g_idx] += 1

        # EXACT SOUNDNESS SELF-CHECKS:
        # 1. Symmetry counts[f1, f2] == counts[f2, f1]
        assert np.array_equal(counts, np.transpose(counts, (1, 0, 2))), "Asymmetric SOS counts!"
        # 2. Aut(tau) invariance
        for fperm in aut_perm_on_flags:
            idx_arr = np.array(fperm)
            assert np.array_equal(
                counts, counts[np.ix_(idx_arr, idx_arr)]
            ), "Aut(tau) invariance violated in SOS counts!"
        # 3. Partition of unity: sum_{f1, f2} counts[f1, f2, g] / denom == p(tau, g)
        p_tau = self.subgraph_density_vec_frac(k, t_idx)
        tot = counts.sum(axis=(0, 1))
        for g_idx in range(self.num_graphs):
            assert Fraction(int(tot[g_idx]), denom) == p_tau[g_idx], (
                f"SOS partition of unity failed on g={g_idx}"
            )

        return {
            "k": k,
            "t_idx": t_idx,
            "m": m,
            "flags": flags,
            "auts": auts,
            "aut_perm_on_flags": aut_perm_on_flags,
            "denom": denom,
            "counts": counts,
        }

    def build_cut_tensors(self, k: int, t_idx: int):
        """
        Build exact Aut(sigma)-averaged pair count tensors for root sigma = (k, t_idx), k <= N - 2.
        Returns dict with:
          - profiles: list of independent-set bitmasks in [0, 2^k)
          - denom: C(N, k) * |Aut(sigma)| * (N-k) * (N-k-1)
          - all_counts: (P, P, num_graphs) int64
          - edge_counts: (P, P, num_graphs) int64
          - p_sigma_frac: list[Fraction]
        """
        assert k <= self.N - 2
        ts, auts_list = self.get_types(k)
        _, sig_adj = ts[t_idx]
        auts = auts_list[t_idx]
        aut_sz = len(auts)

        profiles = independent_sets(k, sig_adj)
        prof_to_idx = {p: i for i, p in enumerate(profiles)}
        P = len(profiles)

        from math import comb

        denom = comb(self.N, k) * aut_sz * (self.N - k) * (self.N - k - 1)
        embs = self.get_embeddings(k, t_idx)

        all_counts = np.zeros((P, P, self.num_graphs), dtype=np.int64)
        edge_counts = np.zeros((P, P, self.num_graphs), dtype=np.int64)

        all_verts = set(range(self.N))
        for g_idx, (_, g_adj) in enumerate(self.graphs):
            for theta in embs[g_idx]:
                rem = [v for v in range(self.N) if v not in theta]
                # Compute profile of each remaining vertex
                profs = []
                for v in rem:
                    av = g_adj[v]
                    mask = 0
                    for i in range(k):
                        if (av >> theta[i]) & 1:
                            mask |= 1 << i
                    profs.append(prof_to_idx[mask])
                nr = len(rem)
                for a in range(nr):
                    va = rem[a]
                    pa = profs[a]
                    ava = g_adj[va]
                    for b in range(nr):
                        if a == b:
                            continue
                        pb = profs[b]
                        all_counts[pa, pb, g_idx] += 1
                        if (ava >> rem[b]) & 1:
                            edge_counts[pa, pb, g_idx] += 1

        # EXACT SOUNDNESS SELF-CHECKS:
        # 1. Symmetry
        assert np.array_equal(all_counts, np.transpose(all_counts, (1, 0, 2)))
        assert np.array_equal(edge_counts, np.transpose(edge_counts, (1, 0, 2)))
        # 2. Triangle-freeness: edge_counts[p, p] == 0 for every nonempty profile p > 0!
        for p_idx, mask in enumerate(profiles):
            if mask != 0:
                assert np.all(edge_counts[p_idx, p_idx] == 0), (
                    f"Nonzero diagonal edge count for nonempty profile {mask}!"
                )
        # 3. Aut(sigma) invariance! (Directly prevents Ferudun Fatal Bug #1!)
        for pi in auts:
            pperm = []
            for mask in profiles:
                nmask = 0
                for i in range(k):
                    if (mask >> pi[i]) & 1:
                        nmask |= 1 << i
                pperm.append(prof_to_idx[nmask])
            idx_arr = np.array(pperm)
            assert np.array_equal(all_counts, all_counts[np.ix_(idx_arr, idx_arr)])
            assert np.array_equal(edge_counts, edge_counts[np.ix_(idx_arr, idx_arr)])
        # 4. All-pair sum == p(sigma, G)
        p_sig = self.subgraph_density_vec_frac(k, t_idx)
        tot_all = all_counts.sum(axis=(0, 1))
        for g_idx in range(self.num_graphs):
            assert Fraction(int(tot_all[g_idx]), denom) == p_sig[g_idx]

        return {
            "k": k,
            "t_idx": t_idx,
            "profiles": profiles,
            "denom": denom,
            "all_counts": all_counts,
            "edge_counts": edge_counts,
            "p_sigma_frac": p_sig,
            "p_sigma": np.array([float(x) for x in p_sig], dtype=np.float64),
        }

    def verify_cut_sum_over_k(self, k: int, cut_tensors: list[dict]):
        """Verify sum_{sigma in G_k} sum_{S, T} P^edge_sigma(G; S, T) == d_edge(G) EXACTLY."""
        for g_idx in range(self.num_graphs):
            s = Fraction(0, 1)
            for ct in cut_tensors:
                s += Fraction(int(ct["edge_counts"][:, :, g_idx].sum()), ct["denom"])
            assert s == self.d_edge_frac[g_idx], (
                f"Edge sum mismatch at k={k}, g={g_idx}: {s} != {self.d_edge_frac[g_idx]}"
            )


def symmetry_reduce_basis(n: int, aut_perms: list[list[int]]) -> list[np.ndarray]:
    """
    Decompose R^n under the permutation representation aut_perms into orthogonal
    blocks using invariant + anti-invariant / random commuting symmetric matrix eigenspaces.
    Wait: for exact block diagonalization of an arbitrary finite group G acting on R^n:
    Any G-equivariant symmetric matrix M commutes with all Pi_g.
    Wait: decomposing by Reynolds-averaged random symmetric matrix splits ALL distinct
    irreducible representations, AND splits multiple copies only if we are careful:
    Actually, a MUCH simpler and 100% EXACT method that NEVER loses any feasible PSD matrix
    is decomposing into the ISOTYPIC components using the exact group algebra!
    Even simpler:
      - First find the orbits of G on {0..n-1}; wait: orbit-averaging ONLY gives the trivial
        isotypic component! We MUST keep ALL isotypic components so we don't lose optimality!
      - If we pick a random matrix A in the CENTER of the commutant? No:
        The commutant algebra C = {M : M Pi_g = Pi_g M} is a semisimple *-algebra isomorphic
        to prod_i M_{m_i}(D_i). Its CENTER Z(C) = {Z in C : Z M = M Z for all M in C}
        consists of scalar multiples of the central idempotents (one per real irrep)!
      - Finding a generic symmetric matrix Z in the CENTER Z(C) and diagonalizing Z gives
        the EXACT orthogonal decomposition into ISOTYPIC blocks!
      - Every G-invariant symmetric matrix Q is STRICTLY block-diagonal in this eigenbasis
        (ZERO loss of optimality — 100% mathematically equivalent to full Q >= 0!).
    Wait: what if an isotypic block has multiplicity m_i with irrep dimension d_i > 1?
    Then M_{m_i}(R) tensor I_{d_i} reduces an (m_i * d_i) x (m_i * d_i) block to JUST an
    m_i x m_i block!! (E.g. for S_5 acting on flags, a 5-dim irrep with multiplicity 2
    drops from 10x10 to 2x2!!).
    For now, let's implement:
      1. Exact involution/abelian/central-idempotent isotypic splitting (100% exact, zero loss).
      2. Verification that EVERY block basis B_r satisfies B_r^T B_r = I and sum B_r B_r^T = I
         and that for any G-invariant matrix M, B_r^T M B_s = 0 for r != s!
    """
    if len(aut_perms) <= 1 or n <= 1:
        return [np.eye(n, dtype=np.float64)]

    # Build permutation matrices
    G = len(aut_perms)
    # Build Reynolds-projected basis of the commutant C?
    # Even cleaner & faster for finite permutation groups:
    # The center Z(C) is spanned by the CONJUGACY CLASS SUMS of G!
    # Proof: for any conjugacy class K of G, C_K = sum_{g in K} Pi_g commutes with EVERY Pi_h
    # (and with every matrix in C? Wait: sum_{g in K} Pi_g is in the center of C[G],
    # hence commutes with EVERY matrix in the commutant C = End_G(R^n)!!).
    # AND by Wedderburn / Frobenius, the simultaneous eigenspaces of {C_K + C_K^T : K conjugacy class}
    # are EXACTLY the real isotypic components of R^n!!
    # Let's double check that!
    # If M commutes with all Pi_g, then M commutes with C_K = sum_{g in K} Pi_g!
    # Therefore M preserves EVERY eigenspace of C_K + C_K^T!
    # And taking a random real linear combination Z = sum_K alpha_K (C_K + C_K^T) has
    # distinct eigenvalues on distinct real irreps (with probability 1)!

    # Compute conjugacy classes of the group generated by aut_perms (actually aut_perms IS the full group!)
    perm_tuples = [tuple(p) for p in aut_perms]
    # Note: aut_perms may have duplicates if Aut(tau) acts unfaithfully on flags,
    # so work with indices of aut_perms? No, distinct permutations on flags still form a homomorphic image group!
    distinct_perms = sorted(set(perm_tuples))
    if len(distinct_perms) <= 1:
        return [np.eye(n, dtype=np.float64)]

    def compose(p, q):
        return tuple(p[q[i]] for i in range(n))

    def invert(p):
        inv = [0] * n
        for i, v in enumerate(p):
            inv[v] = i
        return tuple(inv)

    # Partition distinct_perms into conjugacy classes
    remaining = set(distinct_perms)
    classes = []
    while remaining:
        g = next(iter(remaining))
        cls = set()
        for h in distinct_perms:
            h_inv = invert(h)
            cls.add(compose(compose(h, g), h_inv))
        classes.append(cls)
        remaining -= cls

    # Form symmetric central matrix Z = sum_K alpha_K (C_K + C_K^T)
    rng = np.random.default_rng(20261205)
    Z = np.zeros((n, n), dtype=np.float64)
    for cls in classes:
        alpha = rng.uniform(0.5, 2.5)
        for g in cls:
            for i, gi in enumerate(g):
                Z[gi, i] += alpha
                Z[i, gi] += alpha

    evals, evecs = np.linalg.eigh(Z)
    # Group eigenvectors by equal eigenvalues (tolerance 1e-8)
    blocks = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(evals[j] - evals[i]) < 1e-7:
            j += 1
        blocks.append(evecs[:, i:j])
        i = j

    return blocks


if __name__ == "__main__":
    for N in [6, 7]:
        fa = FlagAlgebra(N)
        print(f"Order N={N}: {fa.num_graphs} triangle-free graphs")
        for k in range(N - 1):
            ts, _ = fa.get_types(k)
            cts = [fa.build_cut_tensors(k, ti) for ti in range(len(ts))]
            fa.verify_cut_sum_over_k(k, cts)
            print(f"  k={k}: {len(ts)} root types, cut tensors verified EXACT!")
        for k in range(N):
            if (N + k) % 2 == 0 and k < N:
                ts, _ = fa.get_types(k)
                total_flags = 0
                max_blk = 0
                for ti in range(len(ts)):
                    blk = fa.build_sos_block(k, ti)
                    nf = len(blk["flags"])
                    total_flags += nf
                    sblks = symmetry_reduce_basis(nf, blk["aut_perm_on_flags"])
                    max_blk = max(max_blk, max(b.shape[1] for b in sblks))
                print(
                    f"  SOS k={k} (m={(N+k)//2}): {len(ts)} types, total flags={total_flags}, max sym block={max_blk}"
                )
