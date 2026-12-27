#!/usr/bin/env python3
"""
Zero-Dependency Pure-Python Standard-Library Exact Rational Verifier for Order-7
Flag Algebra Certificates of Erdos Problem #23.

Requires ONLY Python 3 standard library (fractions.Fraction, gzip, json, itertools, math).
ZERO floating-point operations are used in the proof check, and ZERO `assert` statements
are relied upon (every check executes unconditionally under `python3 -O` and `python3 -I`).

From first principles (without trusting precomputed tensors in JSON), this verifier:
  1. Independently enumerates all unlabeled triangle-free graphs G_k for k in {0..5, 7}
     (|G_0|=1, |G_1|=1, |G_2|=2, |G_3|=3, |G_4|=7, |G_5|=14, |G_7|=107) and verifies that
     the basis graph list is an exact bijection with G_7.
  2. Extracts every root type tau_{k,t} (k = 0..5) from its independent-set profile list,
     verifies it is simple, triangle-free, and bijects with G_k, and reconstructs from
     scratch ALL 28 cut tensors (p_sigma_num, p_sigma_den, denom, all_counts, edge_counts),
     ALL 18 SOS multiplication tensors (flags, Aut(tau)-averaged counts, denom), and the
     exact disjoint (e_1, e_2, H_3) tensor ee_h3_counts.
  3. Verifies exact bit-for-bit equality between every reconstructed tensor and the basis
     archive, plus exact algebraic invariants (symmetry, triangle-free diagonal theorem,
     partition of unity, sum_sigma p(sigma, G) == 1, and exact edge-sum identity).
  4. Evaluates each certificate directly against the independently reconstructed tensors:
       - All 18 unreduced symmetric rational SOS matrices Q_tau cover all 18 distinct
         types and are PSD via exact rational LDL^T (zero negative pivots in Fraction).
       - All cut weights w_i >= 0 (with sum w_i > 0), cut probabilities p_S in [0, 1],
         and band-lift multipliers lam_j >= 0.
       - max_{G in G_7} LHS(G) < 0 strictly in exact fractions.Fraction arithmetic.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import gzip
import itertools
import json
import math
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certificates"


class VerificationError(RuntimeError):
    """Raised whenever any mathematical, structural, or certificate check fails."""


def require(cond: bool, msg: str) -> None:
    """Unconditional check that cannot be stripped by `python3 -O`."""
    if not cond:
        raise VerificationError(msg)


def is_triangle_free(n: int, adj: list[int]) -> bool:
    for u in range(n):
        nu = adj[u]
        for v in range(u + 1, n):
            if (nu >> v) & 1:
                if nu & adj[v]:
                    return False
    return True


def independent_sets(k: int, adj: list[int]) -> list[int]:
    """Return sorted list of bitmasks representing all independent sets of (k, adj)."""
    ind: list[int] = []
    for mask in range(1 << k):
        ok = True
        m = mask
        while m:
            lb = m & -m
            v = lb.bit_length() - 1
            if adj[v] & mask:
                ok = False
                break
            m ^= lb
        if ok:
            ind.append(mask)
    return ind


def canonical_key_and_perm(n: int, adj: list[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    Exact degree-refined canonical upper-triangle key and achieving vertex order perm
    (where perm[new_i] = old_v) for small graphs (n <= 7).
    """
    if n == 0:
        return ((), ())
    if n == 1:
        return ((0,), (0,))

    degs = [adj[v].bit_count() for v in range(n)]
    groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for v in range(n):
        nd = tuple(sorted(degs[u] for u in range(n) if (adj[v] >> u) & 1))
        groups.setdefault((degs[v], nd), []).append(v)
    ordered_groups = [groups[sg] for sg in sorted(groups)]

    best_key: tuple[int, ...] | None = None
    best_perm: tuple[int, ...] | None = None
    for prod in itertools.product(*(itertools.permutations(g) for g in ordered_groups)):
        perm = tuple(v for grp in prod for v in grp)
        bits = []
        for j in range(1, n):
            aj = adj[perm[j]]
            row = 0
            for i in range(j):
                if (aj >> perm[i]) & 1:
                    row |= 1 << i
            bits.append(row)
        key = tuple(bits)
        if best_key is None or key < best_key:
            best_key = key
            best_perm = perm
    require(best_key is not None and best_perm is not None, "Canonical key failed")
    return best_key, best_perm


def canonical_key(n: int, adj: list[int]) -> tuple[int, ...]:
    key, _ = canonical_key_and_perm(n, adj)
    return key


def canonical_flag_key(m: int, k: int, adj: list[int]) -> int:
    """
    Exact canonical key for a tau-flag on m vertices where vertices 0..k-1 are fixed
    and vertices k..m-1 are unlabeled (permutable).
    """
    r = m - k
    if r == 0:
        return 0
    k_mask = (1 << k) - 1
    u_mask = ((1 << m) - 1) ^ k_mask
    groups: dict[tuple[int, int], list[int]] = {}
    for v in range(k, m):
        prof = adj[v] & k_mask
        ideg = (adj[v] & u_mask).bit_count()
        groups.setdefault((prof, ideg), []).append(v)
    ordered_groups = [groups[sg] for sg in sorted(groups)]

    fixed = tuple(range(k))
    best_val: int | None = None
    for prod in itertools.product(*(itertools.permutations(g) for g in ordered_groups)):
        perm = fixed + tuple(v for grp in prod for v in grp)
        val = 0
        bit = 0
        for j in range(k, m):
            aj = adj[perm[j]]
            for i in range(j):
                if (aj >> perm[i]) & 1:
                    val |= 1 << bit
                bit += 1
        if best_val is None or val < best_val:
            best_val = val
    require(best_val is not None, "Canonical flag key failed")
    return best_val


def enumerate_triangle_free_up_to(max_n: int) -> dict[int, list[list[int]]]:
    """
    Independently enumerate ALL unlabeled triangle-free graphs on n = 0..max_n vertices
    from first principles (by extending every graph in G_{n-1} by every independent set).
    """
    by_n: dict[int, list[list[int]]] = {0: [[]]}
    for n in range(1, max_n + 1):
        seen: set[tuple[int, ...]] = set()
        cur: list[list[int]] = []
        new_bit = 1 << (n - 1)
        for prev in by_n[n - 1]:
            for ind_mask in independent_sets(n - 1, prev):
                adj = list(prev) + [ind_mask]
                tmp = ind_mask
                while tmp:
                    lb = tmp & -tmp
                    v = lb.bit_length() - 1
                    adj[v] |= new_bit
                    tmp ^= lb
                key = canonical_key(n, adj)
                if key not in seen:
                    seen.add(key)
                    cur.append(adj)
        by_n[n] = cur
    return by_n


def find_automorphisms(n: int, adj: list[int]) -> list[tuple[int, ...]]:
    """Return all automorphisms perm of (n, adj) where perm[i] is image of i."""
    if n == 0:
        return [()]
    degs = [adj[v].bit_count() for v in range(n)]
    res: list[tuple[int, ...]] = []
    used = [False] * n
    perm = [-1] * n

    def bt(i: int) -> None:
        if i == n:
            res.append(tuple(perm))
            return
        di = degs[i]
        for v in range(n):
            if not used[v] and degs[v] == di:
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


def enumerate_flags(k: int, tau_adj: list[int], m: int) -> list[list[int]]:
    """
    Deterministically enumerate all isomorphism classes of triangle-free tau-flags
    on m vertices (matching build_order8.cpp and flag_core.py flag order).
    """
    require(m >= k, f"Invalid flag size m={m} < k={k}")
    if m == k:
        return [list(tau_adj)]
    ind_sets = independent_sets(k, tau_adj)
    seen: dict[int, int] = {}
    flags: list[list[int]] = []

    def bt(cur_n: int, cur_adj: list[int], min_prof_idx: int) -> None:
        if cur_n == m:
            key = canonical_flag_key(m, k, cur_adj)
            if key not in seen:
                seen[key] = len(flags)
                flags.append(list(cur_adj))
            return
        for p_idx in range(min_prof_idx, len(ind_sets)):
            prof = ind_sets[p_idx]
            cand = [u for u in range(k, cur_n) if (prof & cur_adj[u]) == 0]
            nc = len(cand)
            for sub in range(1 << nc):
                umask = 0
                ok = True
                for b in range(nc):
                    if (sub >> b) & 1:
                        u = cand[b]
                        if cur_adj[u] & umask:
                            ok = False
                            break
                        umask |= 1 << u
                if not ok:
                    continue
                new_mask = prof | umask
                cur_adj.append(new_mask)
                tmp = new_mask
                while tmp:
                    lb = tmp & -tmp
                    v = lb.bit_length() - 1
                    cur_adj[v] |= 1 << cur_n
                    tmp ^= lb
                bt(cur_n + 1, cur_adj, p_idx)
                tmp = new_mask
                while tmp:
                    lb = tmp & -tmp
                    v = lb.bit_length() - 1
                    cur_adj[v] ^= 1 << cur_n
                    tmp ^= lb
                cur_adj.pop()

    bt(k, list(tau_adj), 0)
    return flags


def induced_subflag_adj(g_adj: list[int], verts: tuple[int, ...]) -> list[int]:
    m = len(verts)
    sub = [0] * m
    for i in range(m):
        ai = g_adj[verts[i]]
        mask = 0
        for j in range(m):
            if (ai >> verts[j]) & 1:
                mask |= 1 << j
        sub[i] = mask
    return sub


def reconstruct_and_verify_basis(basis: dict) -> dict:
    """
    Independently enumerate G_0..G_5, G_7 and reconstruct ALL Order-7 Flag Algebra
    tensors (28 cut tensors, 18 SOS tables, ee_h3_counts) from first principles.
    Raises VerificationError on ANY mismatch with the loaded basis dictionary.
    Returns a clean, independently reconstructed tensor dictionary for certificate checks.
    """
    require(isinstance(basis, dict), "Basis JSON must be a dictionary")
    require(basis.get("N") == 7 and basis.get("num_G") == 107, "Basis must have N=7, num_G=107")
    graphs = basis.get("graphs")
    edge_counts_json = basis.get("edge_counts")
    require(isinstance(graphs, list) and len(graphs) == 107, "Basis must list exactly 107 graphs")
    require(isinstance(edge_counts_json, list) and len(edge_counts_json) == 107, "edge_counts length mismatch")

    # 1. Independently enumerate G_0..G_7 from first principles
    enum_G = enumerate_triangle_free_up_to(7)
    expected_counts = {0: 1, 1: 1, 2: 2, 3: 3, 4: 7, 5: 14, 6: 38, 7: 107}
    for n, cnt in expected_counts.items():
        require(len(enum_G[n]) == cnt, f"Enumerated |G_{n}| = {len(enum_G[n])}, expected {cnt}")
    enum_G7_keys = {canonical_key(7, adj) for adj in enum_G[7]}
    require(len(enum_G7_keys) == 107, "Duplicate key in enumerated G_7")

    # 2. Verify basis["graphs"] is a bijection with G_7
    seen_g7: set[tuple[int, ...]] = set()
    d_edge_frac: list[Fraction] = []
    clean_graphs: list[list[int]] = []
    for gi, adj in enumerate(graphs):
        require(isinstance(adj, list) and len(adj) == 7, f"Graph {gi} does not have 7 vertices")
        int_adj = [int(x) for x in adj]
        edges = 0
        for u in range(7):
            require(0 <= int_adj[u] < 128, f"Graph {gi} adjacency mask out of range")
            require(((int_adj[u] >> u) & 1) == 0, f"Self-loop in graph {gi}")
            for v in range(u + 1, 7):
                uv = (int_adj[u] >> v) & 1
                vu = (int_adj[v] >> u) & 1
                require(uv == vu, f"Asymmetric adjacency in graph {gi}")
                if uv:
                    edges += 1
                    require((int_adj[u] & int_adj[v]) == 0, f"Triangle detected in graph {gi}")
        require(edges == int(edge_counts_json[gi]), f"edge_counts mismatch at graph {gi}")
        key = canonical_key(7, int_adj)
        require(key not in seen_g7, f"Duplicate graph in basis G_7 at index {gi}")
        require(key in enum_G7_keys, f"Graph {gi} not in enumerated G_7")
        seen_g7.add(key)
        clean_graphs.append(int_adj)
        d_edge_frac.append(Fraction(2 * edges, 42))

    require(len(seen_g7) == 107, "Basis G_7 incomplete")

    # 3. Extract and verify all root types tau_{k, ti} for k = 0..5 from their independent-set profiles
    cut_tensors_json = basis.get("cut_tensors")
    require(isinstance(cut_tensors_json, dict), "Missing cut_tensors")
    require(set(cut_tensors_json.keys()) == {str(k) for k in range(6)}, "cut_tensors must cover k=0..5")

    types_by_k: dict[int, list[list[int]]] = {}
    type_key_to_info: dict[int, dict[tuple[int, ...], tuple[int, tuple[int, ...]]]] = {}
    auts_by_k: dict[int, list[list[tuple[int, ...]]]] = {}
    profiles_by_k: dict[int, list[list[int]]] = {}

    for k in range(6):
        cts = cut_tensors_json[str(k)]
        enum_Gk_keys = {canonical_key(k, adj) for adj in enum_G[k]}
        require(isinstance(cts, list) and len(cts) == len(enum_Gk_keys), f"Wrong type count at k={k}")

        k_types: list[list[int]] = []
        k_key_map: dict[tuple[int, ...], tuple[int, tuple[int, ...]]] = {}
        k_auts: list[list[tuple[int, ...]]] = []
        k_profs: list[list[int]] = []

        for ti, ct in enumerate(cts):
            require(int(ct["k"]) == k and int(ct["t_idx"]) == ti, f"Cut tensor metadata mismatch at k={k}, ti={ti}")
            profs = [int(p) for p in ct["profiles"]]
            prof_set = set(profs)
            # Reconstruct exact labeled adjacency of tau uniquely from its independent sets:
            # pair {u, v} is an edge iff (1<<u)|(1<<v) is NOT an independent set!
            tau_adj = [0] * k
            for u in range(k):
                for v in range(u + 1, k):
                    if ((1 << u) | (1 << v)) not in prof_set:
                        tau_adj[u] |= 1 << v
                        tau_adj[v] |= 1 << u
            require(is_triangle_free(k, tau_adj), f"Root type k={k}, ti={ti} is not triangle-free")
            expected_profs = independent_sets(k, tau_adj)
            require(profs == expected_profs, f"Profile list mismatch at k={k}, ti={ti}")
            require(profs[0] == 0, f"Empty profile must be index 0 at k={k}, ti={ti}")

            tkey, tperm = canonical_key_and_perm(k, tau_adj)
            require(tkey in enum_Gk_keys, f"Root type k={k}, ti={ti} not in G_{k}")
            require(tkey not in k_key_map, f"Duplicate root type at k={k}, ti={ti}")
            # tperm maps canonical position c -> vertex in tau_adj:
            # so canonical vertex c corresponds to tau_adj vertex tperm[c].
            k_key_map[tkey] = (ti, tperm)
            k_types.append(tau_adj)
            k_auts.append(find_automorphisms(k, tau_adj))
            k_profs.append(profs)

        types_by_k[k] = k_types
        type_key_to_info[k] = k_key_map
        auts_by_k[k] = k_auts
        profiles_by_k[k] = k_profs

    # 4. Precompute one isomorphism theta_0: [k] -> S for every k-subset S of every G in G_7
    #    (Every labeled induced embedding of tau_{k,ti} with image S is theta_0 o pi for pi in Aut(tau).)
    all_v = tuple(range(7))
    # subset_embs[k][ti][gi] = list of (theta_0, rem_verts)
    subset_embs: dict[int, list[list[list[tuple[tuple[int, ...], tuple[int, ...]]]]]] = {}
    for k in range(6):
        nt = len(types_by_k[k])
        k_map = type_key_to_info[k]
        embs_k: list[list[list[tuple[tuple[int, ...], tuple[int, ...]]]]] = [
            [[] for _ in range(107)] for _ in range(nt)
        ]
        for gi, g_adj in enumerate(clean_graphs):
            for comb in itertools.combinations(all_v, k):
                sub = induced_subflag_adj(g_adj, comb)
                skey, sperm = canonical_key_and_perm(k, sub)
                ti, tperm = k_map[skey]
                # sperm[c] is vertex index in sub (comb[sperm[c]] in G) at canonical pos c;
                # tperm[c] is vertex index in tau at canonical pos c.
                # Therefore theta_0[tperm[c]] = comb[sperm[c]] is an isomorphism tau -> G[comb]!
                theta0_list = [0] * k
                for c in range(k):
                    theta0_list[tperm[c]] = comb[sperm[c]]
                theta0 = tuple(theta0_list)
                # Direct sanity verification that theta0 is an induced embedding of tau into G
                tau_adj = types_by_k[k][ti]
                for a in range(k):
                    va = theta0[a]
                    for b in range(a + 1, k):
                        require(
                            ((tau_adj[a] >> b) & 1) == ((g_adj[va] >> theta0[b]) & 1),
                            f"Internal embedding mismatch at k={k}, ti={ti}, gi={gi}",
                        )
                comb_set = set(comb)
                rem = tuple(v for v in all_v if v not in comb_set)
                embs_k[ti][gi].append((theta0, rem))
        subset_embs[k] = embs_k

    # 5. Reconstruct ALL 28 cut tensors from first principles and verify exact equality with JSON
    recon_cuts: dict[int, list[dict]] = {}
    for k in range(6):
        nt = len(types_by_k[k])
        cts_json = cut_tensors_json[str(k)]
        k_recon: list[dict] = []
        p_sum_k = [Fraction(0, 1)] * 107
        edge_sum_k = [Fraction(0, 1)] * 107

        for ti in range(nt):
            ct_json = cts_json[ti]
            profs = profiles_by_k[k][ti]
            prof_to_idx = {p: i for i, p in enumerate(profs)}
            P = len(profs)
            auts = auts_by_k[k][ti]
            aut_sz = len(auts)

            # Action of Aut(tau) on profile indices: if theta' = theta o pi, then
            # bit i of new profile is adjacency to theta'(i) = theta(pi[i]) -> bit pi[i] of old profile!
            aut_pperms: list[list[int]] = []
            for pi in auts:
                pperm = []
                for mask in profs:
                    nmask = 0
                    for i in range(k):
                        if (mask >> pi[i]) & 1:
                            nmask |= 1 << i
                    pperm.append(prof_to_idx[nmask])
                aut_pperms.append(pperm)

            p_sigma_den = math.comb(7, k) * aut_sz
            denom = math.comb(7, k) * aut_sz * (7 - k) * (7 - k - 1)
            p_sigma_num = [0] * 107
            all_counts: dict[tuple[int, int, int], int] = {}
            edge_counts: dict[tuple[int, int, int], int] = {}

            for gi, g_adj in enumerate(clean_graphs):
                elist = subset_embs[k][ti][gi]
                p_sigma_num[gi] = len(elist) * aut_sz
                for theta0, rem in elist:
                    nr = len(rem)
                    rprofs = []
                    for v in rem:
                        av = g_adj[v]
                        mask = 0
                        for i in range(k):
                            if (av >> theta0[i]) & 1:
                                mask |= 1 << i
                        rprofs.append(prof_to_idx[mask])
                    for a in range(nr):
                        va = rem[a]
                        pa = rprofs[a]
                        ava = g_adj[va]
                        for b in range(nr):
                            if a == b:
                                continue
                            pb = rprofs[b]
                            is_e = (ava >> rem[b]) & 1
                            for pperm in aut_pperms:
                                ppa = pperm[pa]
                                ppb = pperm[pb]
                                key3 = (ppa, ppb, gi)
                                all_counts[key3] = all_counts.get(key3, 0) + 1
                                if is_e:
                                    edge_counts[key3] = edge_counts.get(key3, 0) + 1

            # Verify exact algebraic identities on reconstructed tensors
            for (s, t, gi), cnt in all_counts.items():
                require(all_counts.get((t, s, gi), 0) == cnt, f"Reconstructed all_counts asymmetric at k={k}, ti={ti}")
            for (s, t, gi), cnt in edge_counts.items():
                require(edge_counts.get((t, s, gi), 0) == cnt, f"Reconstructed edge_counts asymmetric at k={k}, ti={ti}")
                if s == t and profs[s] != 0:
                    raise VerificationError(
                        f"Triangle-free diagonal violated at k={k}, ti={ti}, s={s}"
                    )

            all_by_g = [0] * 107
            for (_, _, gi), cnt in all_counts.items():
                all_by_g[gi] += cnt
            edge_by_g = [0] * 107
            for (_, _, gi), cnt in edge_counts.items():
                edge_by_g[gi] += cnt
            for gi in range(107):
                p_frac = Fraction(p_sigma_num[gi], p_sigma_den)
                require(
                    Fraction(all_by_g[gi], denom) == p_frac,
                    f"Cut partition of unity failed at k={k}, ti={ti}, g={gi}",
                )
                p_sum_k[gi] += p_frac
                edge_sum_k[gi] += Fraction(edge_by_g[gi], denom)

            # Cross-check EVERY JSON field against first-principles reconstruction
            require(
                int(ct_json["denom"]) == denom,
                f"JSON cut denom mismatch at k={k}, ti={ti}: {ct_json['denom']} != {denom}",
            )
            require(
                int(ct_json["p_sigma_den"]) == p_sigma_den,
                f"JSON p_sigma_den mismatch at k={k}, ti={ti}: {ct_json['p_sigma_den']} != {p_sigma_den}",
            )
            json_ps_num = [int(x) for x in ct_json["p_sigma_num"]]
            require(
                json_ps_num == p_sigma_num,
                f"JSON p_sigma_num TAMPERED/MISMATCH at k={k}, ti={ti}!",
            )
            json_ec: dict[tuple[int, int, int], int] = {}
            for entry in ct_json["edge_nnz"]:
                require(len(entry) == 4, f"Malformed edge_nnz entry at k={k}, ti={ti}")
                s, t, gi, cnt = int(entry[0]), int(entry[1]), int(entry[2]), int(entry[3])
                require(cnt > 0, f"Non-positive edge_nnz count at k={k}, ti={ti}")
                key3 = (s, t, gi)
                require(key3 not in json_ec, f"Duplicate edge_nnz key at k={k}, ti={ti}")
                json_ec[key3] = cnt
            require(
                json_ec == edge_counts,
                f"JSON edge_nnz TAMPERED/MISMATCH at k={k}, ti={ti}!",
            )

            k_recon.append(
                {
                    "k": k,
                    "t_idx": ti,
                    "profiles": profs,
                    "denom": denom,
                    "p_sigma_den": p_sigma_den,
                    "p_sigma_num": p_sigma_num,
                    "edge_counts": edge_counts,
                    "edge_sum_by_g": edge_by_g,
                }
            )

        for gi in range(107):
            require(
                p_sum_k[gi] == Fraction(1, 1),
                f"Type probability sum != 1 at k={k}, g={gi}: {p_sum_k[gi]}",
            )
            require(
                edge_sum_k[gi] == d_edge_frac[gi],
                f"Edge-sum identity failed at k={k}, g={gi}: {edge_sum_k[gi]} != {d_edge_frac[gi]}",
            )
        recon_cuts[k] = k_recon

    # 6. Reconstruct ALL 18 SOS multiplication tensors (k in {1, 3, 5}) from first principles
    sos_blocks_json = basis.get("sos_blocks")
    require(isinstance(sos_blocks_json, list) and len(sos_blocks_json) == 18, "Must have exactly 18 SOS blocks")
    expected_sos_keys = [(1, 0)] + [(3, ti) for ti in range(3)] + [(5, ti) for ti in range(14)]
    json_sos_map: dict[tuple[int, int], dict] = {}
    for blk in sos_blocks_json:
        key = (int(blk["k"]), int(blk["t_idx"]))
        require(key not in json_sos_map, f"Duplicate SOS block {key} in basis")
        json_sos_map[key] = blk
    require(set(json_sos_map.keys()) == set(expected_sos_keys), "SOS block keys do not match Order-7 types")

    recon_sos: dict[tuple[int, int], dict] = {}
    for k, ti in expected_sos_keys:
        blk_json = json_sos_map[(k, ti)]
        m = (7 + k) // 2
        r = m - k
        tau_adj = types_by_k[k][ti]
        auts = auts_by_k[k][ti]
        aut_sz = len(auts)

        flags = enumerate_flags(k, tau_adj, m)
        nf = len(flags)
        fkey_to_idx = {canonical_flag_key(m, k, fadj): i for i, fadj in enumerate(flags)}
        require(len(fkey_to_idx) == nf, f"Flag canonical key collision at k={k}, ti={ti}")

        aut_fperms: list[list[int]] = []
        for pi in auts:
            verts = pi + tuple(range(k, m))
            fperm = []
            for fadj in flags:
                nadj = induced_subflag_adj(fadj, verts)
                fperm.append(fkey_to_idx[canonical_flag_key(m, k, nadj)])
            aut_fperms.append(fperm)

        denom_b = math.comb(7, k) * aut_sz * math.comb(7 - k, r)
        sos_full: dict[tuple[int, int, int], int] = {}
        for gi, g_adj in enumerate(clean_graphs):
            for theta0, rem in subset_embs[k][ti][gi]:
                for u1 in itertools.combinations(rem, r):
                    u1_set = set(u1)
                    u2 = tuple(v for v in rem if v not in u1_set)
                    sub1 = induced_subflag_adj(g_adj, theta0 + u1)
                    sub2 = induced_subflag_adj(g_adj, theta0 + u2)
                    f1 = fkey_to_idx[canonical_flag_key(m, k, sub1)]
                    f2 = fkey_to_idx[canonical_flag_key(m, k, sub2)]
                    for fperm in aut_fperms:
                        pf1 = fperm[f1]
                        pf2 = fperm[f2]
                        key3 = (pf1, pf2, gi)
                        sos_full[key3] = sos_full.get(key3, 0) + 1

        # Verify symmetry and partition of unity: sum_{f1, f2} counts / denom == p(tau, G)
        sos_by_g = [0] * 107
        sos_triu: dict[tuple[int, int, int], int] = {}
        for (f1, f2, gi), cnt in sos_full.items():
            require(sos_full.get((f2, f1, gi), 0) == cnt, f"SOS counts asymmetric at k={k}, ti={ti}")
            sos_by_g[gi] += cnt
            if f1 <= f2:
                sos_triu[(f1, f2, gi)] = cnt

        ct_ref = recon_cuts[k][ti]
        for gi in range(107):
            p_tau = Fraction(ct_ref["p_sigma_num"][gi], ct_ref["p_sigma_den"])
            require(
                Fraction(sos_by_g[gi], denom_b) == p_tau,
                f"SOS partition of unity failed at k={k}, ti={ti}, g={gi}",
            )

        # Cross-check JSON SOS block bit-for-bit
        require(int(blk_json["m"]) == m, f"JSON SOS m mismatch at {(k, ti)}")
        require(int(blk_json["nf"]) == nf, f"JSON SOS nf mismatch at {(k, ti)}")
        require(int(blk_json["denom"]) == denom_b, f"JSON SOS denom mismatch at {(k, ti)}")
        json_triu: dict[tuple[int, int, int], int] = {}
        for entry in blk_json["nnz"]:
            require(len(entry) == 4, f"Malformed SOS nnz entry at {(k, ti)}")
            f1, f2, gi, cnt = int(entry[0]), int(entry[1]), int(entry[2]), int(entry[3])
            require(0 <= f1 <= f2 < nf and 0 <= gi < 107 and cnt > 0, f"Invalid SOS nnz entry at {(k, ti)}")
            key3 = (f1, f2, gi)
            require(key3 not in json_triu, f"Duplicate SOS nnz entry at {(k, ti)}")
            json_triu[key3] = cnt
        require(
            json_triu == sos_triu,
            f"JSON SOS nnz TAMPERED/MISMATCH at {(k, ti)}!",
        )

        recon_sos[(k, ti)] = {
            "k": k,
            "m": m,
            "t_idx": ti,
            "nf": nf,
            "denom": denom_b,
            "triu_counts": sos_triu,
        }

    # 7. Reconstruct exact disjoint (e1, e2, H_3) counts from first principles
    h3_key_to_i = {canonical_key(3, adj): ti for ti, adj in enumerate(types_by_k[3])}
    ee_h3_denom = math.comb(7, 2) * math.comb(5, 2)  # 210
    ee_h3_counts = [[0] * 107 for _ in range(3)]
    for gi, g_adj in enumerate(clean_graphs):
        for u1, v1 in itertools.combinations(all_v, 2):
            if not ((g_adj[u1] >> v1) & 1):
                continue
            rem1 = tuple(v for v in all_v if v != u1 and v != v1)
            for u2, v2 in itertools.combinations(rem1, 2):
                if not ((g_adj[u2] >> v2) & 1):
                    continue
                rem2 = tuple(v for v in rem1 if v != u2 and v != v2)
                sub = induced_subflag_adj(g_adj, rem2)
                hi = h3_key_to_i[canonical_key(3, sub)]
                ee_h3_counts[hi][gi] += 1

    require(
        int(basis.get("ee_h3_denom", -1)) == ee_h3_denom,
        f"JSON ee_h3_denom mismatch: {basis.get('ee_h3_denom')} != {ee_h3_denom}",
    )
    require(
        basis.get("ee_h3_counts") == ee_h3_counts,
        "JSON ee_h3_counts TAMPERED/MISMATCH!",
    )

    return {
        "N": 7,
        "num_G": 107,
        "d_edge_frac": d_edge_frac,
        "cut_tensors": recon_cuts,
        "sos_blocks": recon_sos,
        "ee_h3_denom": ee_h3_denom,
        "ee_h3_counts": ee_h3_counts,
    }


def exact_rational_ldlt_check(Q_int: list[list[int]], den: int) -> bool:
    """Verify symmetric matrix Q = Q_int / den is PSD using exact fractions.Fraction LDL^T."""
    n = len(Q_int)
    A = [[Fraction(Q_int[i][j], den) for j in range(n)] for i in range(n)]
    for i in range(n):
        piv = A[i][i]
        if piv < 0:
            return False
        if piv == 0:
            for j in range(i + 1, n):
                if A[i][j] != 0 or A[j][i] != 0:
                    return False
            continue
        for j in range(i + 1, n):
            factor = A[j][i] / piv
            if factor == 0:
                continue
            for k in range(j, n):
                A[j][k] -= factor * A[i][k]
            for k in range(j + 1, n):
                A[k][j] = A[j][k]
    return True


def eval_band_lift_exact(
    spec: dict,
    recon: dict,
    a: Fraction,
    b: Fraction,
) -> list[Fraction]:
    num_G = recon["num_G"]
    d_edge_frac = recon["d_edge_frac"]
    kind = spec.get("kind")
    if kind == "d_ge_a":
        return [d_edge_frac[g] - a for g in range(num_G)]
    if kind == "d_le_b":
        return [b - d_edge_frac[g] for g in range(num_G)]
    if kind in ("d_ge_a_H5", "d_le_b_H5"):
        hi = int(spec["h_idx"])
        require(0 <= hi < 14, f"Invalid H5 index {hi}")
        ct = recon["cut_tensors"][5][hi]
        denom = ct["denom"]
        p_den = ct["p_sigma_den"]
        p_num = ct["p_sigma_num"]
        ec_sum = ct["edge_sum_by_g"]
        out = []
        for g in range(num_G):
            pH = Fraction(p_num[g], p_den)
            e_pH = Fraction(ec_sum[g], denom)
            out.append(e_pH - a * pH if kind == "d_ge_a_H5" else b * pH - e_pH)
        return out
    if kind == "quad_H3":
        hi = int(spec["h_idx"])
        require(0 <= hi < 3, f"Invalid H3 index {hi}")
        ct = recon["cut_tensors"][3][hi]
        denom = ct["denom"]
        p_den = ct["p_sigma_den"]
        p_num = ct["p_sigma_num"]
        ec_sum = ct["edge_sum_by_g"]
        ee_den = recon["ee_h3_denom"]
        ee_cnt = recon["ee_h3_counts"][hi]
        out = []
        for g in range(num_G):
            pH = Fraction(p_num[g], p_den)
            e_pH = Fraction(ec_sum[g], denom)
            ee_pH = Fraction(ee_cnt[g], ee_den)
            out.append((a + b) * e_pH - ee_pH - (a * b) * pH)
        return out
    raise VerificationError(f"Unknown band lift kind: {kind}")


def require_int(val: object, name: str) -> int:
    require(isinstance(val, int) and not isinstance(val, bool), f"{name} must be an integer, got {type(val).__name__}")
    return val


def parse_rational_pair(val: object, name: str) -> Fraction:
    require(isinstance(val, list) and len(val) == 2, f"{name} must be a [num, den] pair")
    num = require_int(val[0], f"{name}[0]")
    den = require_int(val[1], f"{name}[1]")
    require(den > 0, f"{name} denominator must be positive, got {den}")
    return Fraction(num, den)


def verify_certificate(cert_path: Path, recon: dict) -> None:
    t0 = time.time()
    with gzip.open(cert_path, "rt", encoding="utf-8") as f:
        cert = json.load(f)

    require(isinstance(cert, dict), "Certificate JSON must be a dictionary")
    require(cert.get("N") == 7, f"Certificate N must be 7, got {cert.get('N')}")
    num_G = recon["num_G"]
    d2_bound = parse_rational_pair(cert.get("D2_bound"), "D2_bound")
    mu0 = parse_rational_pair(cert.get("mu0"), "mu0")
    require(mu0 == 2 * d2_bound, f"mu0 ({mu0}) != 2 * D2_bound ({2 * d2_bound})")
    w_den = int(cert["weight_den"])
    s_den = int(cert["sos_den"])
    require(w_den > 0 and s_den > 0, "weight_den and sos_den must be positive")

    band = None
    if cert.get("band") is not None:
        raw_band = cert["band"]
        require(isinstance(raw_band, list) and len(raw_band) == 2, "band must be [a, b]")
        a = parse_rational_pair(raw_band[0], "band[0]")
        b = parse_rational_pair(raw_band[1], "band[1]")
        require(Fraction(0) <= a < b <= Fraction(1), f"Invalid band [{a}, {b}]")
        band = (a, b)

    # 1. Exact rational LDL^T check on all 18 distinct unreduced SOS blocks + SOS contraction
    sos_map = recon["sos_blocks"]
    cert_sos_blocks = cert.get("sos_blocks")
    require(
        isinstance(cert_sos_blocks, list) and len(cert_sos_blocks) == 18,
        "Certificate must specify all 18 SOS blocks",
    )
    lhs = [Fraction(0, 1)] * num_G
    seen_sos_keys: set[tuple[int, int]] = set()
    ldlt_passed = 0

    for cblk in cert_sos_blocks:
        key = (int(cblk["k"]), int(cblk["t_idx"]))
        require(key in sos_map, f"Unknown SOS block key {key}")
        require(key not in seen_sos_keys, f"Duplicate SOS block key {key} in certificate")
        seen_sos_keys.add(key)

        b_raw = sos_map[key]
        nf = int(cblk["nf"])
        require(nf == b_raw["nf"], f"SOS block {key} nf mismatch: {nf} != {b_raw['nf']}")
        triu = cblk["triu"]
        require(
            isinstance(triu, list) and len(triu) == nf * (nf + 1) // 2,
            f"SOS block {key} triu length mismatch",
        )
        Q_int = [[0] * nf for _ in range(nf)]
        idx = 0
        for i in range(nf):
            for j in range(i, nf):
                val = int(triu[idx])
                Q_int[i][j] = val
                Q_int[j][i] = val
                idx += 1
        require(exact_rational_ldlt_check(Q_int, s_den), f"Exact LDL^T failed on block {key}!")
        ldlt_passed += 1

        denom_b = b_raw["denom"]
        for (f1, f2, gi), cnt in b_raw["triu_counts"].items():
            q_ij = Q_int[f1][f2]
            if q_ij != 0:
                mult = 1 if f1 == f2 else 2
                lhs[gi] += Fraction(q_ij * mult * cnt, s_den * denom_b)

    require(seen_sos_keys == set(sos_map.keys()), "Certificate missing one or more SOS blocks")

    # 2. Exact band lifts (if banded)
    band_lifts = cert.get("band_lifts")
    require(isinstance(band_lifts, list), "band_lifts must be a list")
    if band is None:
        require(len(band_lifts) == 0, "Global certificate may not use band lifts!")
    else:
        for bentry in band_lifts:
            lam_num = int(bentry["lam_num"])
            require(lam_num >= 0, f"Negative band-lift multiplier {lam_num}")
            if lam_num == 0:
                continue
            lj = Fraction(lam_num, w_den)
            row_f = eval_band_lift_exact(bentry, recon, band[0], band[1])
            for g in range(num_G):
                lhs[g] += lj * row_f[g]

    # 3. Exact local cuts (evaluated strictly from reconstructed cut tensors)
    cuts = cert.get("cuts")
    require(isinstance(cuts, list), "cuts must be a list")
    w_tot = 0
    for centry in cuts:
        w_num = int(centry["w_num"])
        require(w_num >= 0, f"Negative cut weight {w_num}")
        w_tot += w_num
        if w_num == 0:
            continue
        k = int(centry["k"])
        ti = int(centry["t_idx"])
        require(k in recon["cut_tensors"], f"Invalid cut root size k={k}")
        cts_k = recon["cut_tensors"][k]
        require(0 <= ti < len(cts_k), f"Invalid cut root index t_idx={ti} for k={k}")
        ct = cts_k[ti]
        P = len(ct["profiles"])
        p_den = int(centry["p_den"])
        p_nums = centry["p_num"]
        require(isinstance(p_nums, list) and len(p_nums) == P and p_den > 0, "Invalid cut probabilities")
        p_f = [Fraction(int(x), p_den) for x in p_nums]
        require(all(Fraction(0) <= x <= Fraction(1) for x in p_f), "Cut probability outside [0, 1]")
        m_f = [[p_f[s] * p_f[t] + (1 - p_f[s]) * (1 - p_f[t]) for t in range(P)] for s in range(P)]

        wi = Fraction(w_num, w_den)
        denom_c = ct["denom"]
        ps_den = ct["p_sigma_den"]
        ps_num = ct["p_sigma_num"]

        acc = [Fraction(0, 1)] * num_G
        for (s, t, gi), cnt in ct["edge_counts"].items():
            acc[gi] += m_f[s][t] * cnt
        for g in range(num_G):
            row_g = acc[g] / denom_c - mu0 * Fraction(ps_num[g], ps_den)
            lhs[g] += wi * row_g

    require(w_tot > 0, "Total cut dual weight must be strictly positive!")
    max_lhs = max(lhs)
    require(max_lhs < 0, f"Certificate FAILED: max_G(LHS) = {float(max_lhs)} >= 0")
    band_str = "global [0, 1]" if band is None else f"[{band[0]}, {band[1]}]"
    print(
        f"[VERIFIED EXACT] {cert_path.name:<34} | band={band_str:<16} | D2<={d2_bound} "
        f"| LDL^T={ldlt_passed}/18 PSD | max_G(LHS)={float(max_lhs):+.6e} < 0 ({time.time()-t0:.2f}s)"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="First-principles pure-Python exact rational verifier for Order-7 Flag Algebra certificates."
    )
    parser.add_argument(
        "--basis",
        type=Path,
        default=CERT_DIR / "o7_basis_and_tensors.json.gz",
        help="Path to o7_basis_and_tensors.json.gz (cross-checked against first-principles reconstruction)",
    )
    parser.add_argument(
        "certificates",
        nargs="*",
        type=Path,
        help="Certificate .json.gz files to verify (defaults to all 3 archived Order-7 certificates)",
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    with gzip.open(args.basis, "rt", encoding="utf-8") as f:
        basis = json.load(f)
    recon = reconstruct_and_verify_basis(basis)
    print(
        f"[PASS] Independently enumerated G_0..G_5 & G_7 (107 graphs) and reconstructed from first principles "
        f"all 18 SOS tables, 28 cut tensors (p_sigma + diagonal + edge-sum), and ee_h3_counts "
        f"(100% match with {args.basis.name}) in {time.time()-t0:.2f}s.\n"
    )

    cert_paths = (
        args.certificates
        if args.certificates
        else [
            CERT_DIR / "cert_o7_global_10_219.json.gz",
            CERT_DIR / "cert_o7_lower_tail_1_25.json.gz",
            CERT_DIR / "cert_o7_upper_tail_1_25.json.gz",
        ]
    )
    for cp in cert_paths:
        verify_certificate(cp, recon)

    print("\nALL ORDER-7 EXACT RATIONAL LDL^T CERTIFICATES VERIFIED WITH ZERO FLOATING-POINT TOLERANCE.")


if __name__ == "__main__":
    try:
        main()
    except VerificationError as exc:
        print(f"[REJECTED] {exc}", file=sys.stderr)
        sys.exit(1)
