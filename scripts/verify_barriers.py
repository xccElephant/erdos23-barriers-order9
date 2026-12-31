#!/usr/bin/env python3
"""
Self-Contained Pure-Python Companion Verifier for the Mid-Density Non-Flag-Algebra
Barrier Theorems and Positive Structural Reductions on Erdos Problem #23.

Requires only the Python 3 standard library (zero third-party packages).
All checks execute unconditionally via explicit VerificationError (safe under `python3 -O`).

Verification scope (strictly separated between exact arithmetic and float64):
  Exact integer / rational arithmetic (zero floating-point operations):
  - Lemma 2.1 (Clebsch graph srg(16, 5, 0, 2)): triangle-freeness, edge-transitivity via
    explicit F_2^4 linear automorphisms, minimal polynomial (A-5I)(A-I)(A+3I) = 0, exact
    spectrum 5^(1), 1^(10), (-3)^(5), and exact global Max-Cut (min_mono = 8, D2 = 1/32).
  - Theorem 3.1: Monochromatic N(v) & maximum-independent-set oracle barrier on Clebsch
    (all 16 size-5 independent sets equal N(v); exact min_mono = 11 => 11/256 > 1/25).
  - Theorem 3.2: Opposite-side edge-neighborhood oracle barrier on Clebsch
    (exact min_mono = 12 => 3/64 > 1/25).
  - Theorem 3.3: Local Max-Cut k-flip barrier on Clebsch and its blow-ups: explicit balanced
    (8,8) cut at 12/256 = 3/64 with slacks {+1 x12, +5 x4}; exact 1/2/3/4-flip minima =
    13/12/11/8; explicit check that flipping {0, 4, 8} reduces mono from 12 to 11; exhaustive
    scan over all 2^15 Clebsch cuts confirming that every 3-flip-stable cut of the 16-vertex
    Clebsch graph is globally optimal (mono = 8); exhaustive check on the 32-vertex blow-up
    G_Cl[2] confirming strict k-flip optimality (min delta = +2) for k in {1, 2, 3} at
    D2 = 3/64 > 1/25; cut-preserving isomorphism to the Oct 17, 2026 Clebsch cut
    chi_i = floor(831 / 2^i) mod 2; and strict 1-flip optimum 13/289 > 1/25 on Ramsey36_t1.
  - Theorem 3.5 (rational polynomial component): exact Fraction check that 50*d^2 - 29*d + 4 < 0
    at d = 2486/10000 and d = 3197/10000 (hence h(d) > 1/25 on [0.2486, 0.3197] by convexity)
    and exact integer peak check 71^2 = 5041 > 5000 <=> (3 - 2*sqrt(2))/4 > 1/25.
  - Theorem 3.6 (selected rational threshold consequences): exact Fraction checks that
    3197/10000 < 1/3, 1-vertex envelope slack L(0.2486) = 443/10000 > 0, and N(v)-deletion
    surplus vanishes at d = 4/27 and is strictly positive at d = 0.2486 and d = 0.3197.
  - Section 4 (rational component): Lemma 4.1(iii) alpha range, exact Fraction comparison
    p_ind(d) < p_EFPS(d) across the 10^-4 grid on [0.2486, 0.3197], exact Fraction values
    at d = 1/4 (39/1600 vs 27/800) and d = 0.25005, and exact Fraction step-graphon p(C4)
    for Ramsey36_t0 and Circ_C21(3,4,5).

  IEEE 754 float64 numerical evaluations:
  - Theorem 3.4: float64 evaluation of the transcendental arccos/cos lower bounds (eq. 3.1)
    on Clebsch, Kalbfleisch C_13(1,5), Petersen, and Higman-Sims (all > 0.04).
  - Theorem 3.5 (irrational root/peak evaluation): float64 verification of the irrational
    roots (29 +- sqrt(41))/100 and peak (3 - 2*sqrt(2))/4 within 1e-15.
  - Section 4 (float64 component): EFPS variance check across the 36 catalog graphs
    (data/adversarial_catalog.json, tolerance 1e-12), float64 quadratic roots for
    58*d^2 - 33*d + 4 = 0, and float64 numerical quadrature for p(C4, G(S^2, 1/2)).
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


class VerificationError(RuntimeError):
    """Raised whenever any barrier or structural reduction check fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def build_clebsch_int() -> list[list[int]]:
    """Build adjacency matrix of the Clebsch graph srg(16, 5, 0, 2) on F_2^4."""
    A = [[0] * 16 for _ in range(16)]
    for i in range(16):
        for j in range(16):
            if (i ^ j).bit_count() in (1, 4):
                A[i][j] = 1
    return A


def matmul_int(X: list[list[int]], Y: list[list[int]]) -> list[list[int]]:
    n = len(X)
    Z = [[0] * n for _ in range(n)]
    for i in range(n):
        xi = X[i]
        zi = Z[i]
        for k in range(n):
            xik = xi[k]
            if xik:
                yk = Y[k]
                for j in range(n):
                    zi[j] += xik * yk[j]
    return Z


def shift_diag_int(A: list[list[int]], c: int) -> list[list[int]]:
    n = len(A)
    return [[A[i][j] + (c if i == j else 0) for j in range(n)] for i in range(n)]


def verify_clebsch_edge_transitivity(A: list[list[int]]) -> None:
    """Verify Aut(Clebsch) acts transitively on all 40 undirected edges via F_2^4 maps."""
    gens = [1, 2, 4, 8, 15]
    for i in range(16):
        for j in range(16):
            require(A[i][j] == (1 if (i ^ j) in gens else 0), "Clebsch Cayley adjacency mismatch")

    maps = [
        lambda x: x,                                          # 1 -> 1
        lambda x: ((x & 1) << 1) | ((x & 2) >> 1) | (x & 12), # 1 -> 2
        lambda x: ((x & 1) << 2) | ((x & 4) >> 2) | (x & 10), # 1 -> 4
        lambda x: ((x & 1) << 3) | ((x & 8) >> 3) | (x & 6),  # 1 -> 8
        lambda x: (15 if (x & 1) else 0) ^ (x & 14),          # 1 -> 15
    ]
    for g, fn in zip(gens, maps):
        perm = [fn(x) for x in range(16)]
        require(sorted(perm) == list(range(16)), "Map is not a bijection")
        require(perm[0] == 0 and perm[1] == g, f"Map failed to send (0,1)->(0,{g})")
        for i in range(16):
            for j in range(16):
                require(A[perm[i]][perm[j]] == A[i][j], "Map is not an automorphism")


def verify_ramsey36_strict_1flip() -> tuple[int, int, Fraction]:
    """Verify exact Ramsey R(3,6)-1 graph Ramsey36_t1 has a strict 1-flip optimum >= 13/289."""
    ramsey_path = DATA_DIR / "ramsey_graphs.json"
    with ramsey_path.open("r", encoding="utf-8") as f:
        rgraphs = {item["name"]: item for item in json.load(f)}
    g = rgraphs["Ramsey36_t1"]
    n = g["n"]
    masks = [int(m) for m in g["adj"]]
    require(n == 17, "Ramsey36_t1 must have n=17")
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if (masks[i] >> j) & 1]
    require(len(edges) == 42, "Ramsey36_t1 must have 42 edges")

    for i, j in edges:
        require((masks[i] & masks[j]) == 0, "Ramsey36_t1 contains a triangle!")

    found_mono = 0
    for mask in range(1 << (n - 1)):
        side = [0] + [(mask >> b) & 1 for b in range(n - 1)]
        mono = 0
        for u, v in edges:
            if side[u] == side[v]:
                mono += 1
        if mono < 13:
            continue
        strict = True
        for v in range(n):
            same = 0
            opp = 0
            mv = masks[v]
            sv = side[v]
            for u in range(n):
                if (mv >> u) & 1:
                    if side[u] == sv:
                        same += 1
                    else:
                        opp += 1
            if opp <= same:
                strict = False
                break
        if strict:
            found_mono = max(found_mono, mono)
            break
    require(found_mono >= 13, "Expected strict 1-flip local optimum >= 13 on Ramsey36_t1")
    d2 = Fraction(found_mono, n * n)
    require(d2 > Fraction(1, 25), "Ramsey36_t1 1-flip D2 must exceed 1/25")
    return found_mono, n, d2


def step_graphon_d_and_p_c4(n: int, adj_masks: list[int]) -> tuple[Fraction, Fraction]:
    """Exact uniform step-graphon edge density d(W_G) and p(C_4, W_G) = 3 * tr(A^4) / n^4."""
    A = [[(int(adj_masks[i]) >> j) & 1 for j in range(n)] for i in range(n)]
    e_sum = sum(sum(row) for row in A)
    A2 = matmul_int(A, A)
    tr4 = sum(A2[i][j] * A2[j][i] for i in range(n) for j in range(n))
    return Fraction(e_sum, n * n), Fraction(3 * tr4, n**4)


def cap_intersect_area_norm(gamma: float, r: float = math.pi / 3.0) -> float:
    """Normalized S^2 area of intersection of two equal spherical caps of radius r at angle gamma."""
    if gamma >= 2.0 * r:
        return 0.0
    if gamma <= 1e-15:
        return (1.0 - math.cos(r)) / 2.0
    ca = (math.cos(r) / math.sin(r)) * math.tan(0.5 * gamma)
    alpha = math.acos(max(-1.0, min(1.0, ca)))
    cphi = (math.cos(gamma) - math.cos(r) ** 2) / (math.sin(r) ** 2)
    phi = math.acos(max(-1.0, min(1.0, cphi)))
    return (2.0 * math.pi - 4.0 * alpha * math.cos(r) - 2.0 * phi) / (4.0 * math.pi)


def sphere_graphon_p_c4(n_z: int = 40, n_phi: int = 64) -> float:
    """
    Numerical quadrature of p(C_4, G(S^2, 1/2)) = 3 * t(C_4, G(S^2, 1/2))
    where x ~ y on S^2 iff <x, y> < -1/2 (exact density d = (1 - 1/2)/2 = 1/4).
    """
    dz = 0.5 / n_z
    zs = [-1.0 + (i + 0.5) * dz for i in range(n_z)]
    sins = [math.sqrt(max(0.0, 1.0 - z * z)) for z in zs]
    cos_phis = [math.cos((k + 0.5) * math.pi / n_phi) for k in range(n_phi)]

    tot = 0.0
    for i in range(n_z):
        zi, si = zs[i], sins[i]
        for j in range(n_z):
            zj, sj = zs[j], sins[j]
            z_prod = zi * zj
            s_prod = si * sj
            acc_phi = 0.0
            for cp in cos_phis:
                dot = max(-1.0, min(1.0, z_prod + s_prod * cp))
                acc_phi += cap_intersect_area_norm(math.acos(dot))
            tot += acc_phi / n_phi
    t_c4 = (1.0 / 16.0) * (tot / (n_z * n_z))
    return 3.0 * t_c4


def verify_all() -> None:
    print("=== Erdos #23 Mid-Density Non-FA Barrier & Structural Reduction Verifier ===\n")

    # 0. Clebsch basic invariants & exact integer minimal polynomial
    A = build_clebsch_int()
    n = 16
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i][j] == 1]
    require(len(edges) == 40, "Clebsch must have 40 edges")
    for i in range(n):
        require(sum(A[i]) == 5, "Clebsch must be 5-regular")
    for i, j in edges:
        for k in range(n):
            require(not (A[i][k] and A[j][k]), "Clebsch is not triangle-free!")
    for i in range(n):
        for j in range(i + 1, n):
            common = sum(A[i][k] * A[j][k] for k in range(n))
            if A[i][j] == 1:
                require(common == 0, "Adjacent vertices in Clebsch share a neighbor")
            else:
                require(common == 2, "Non-adjacent vertices in Clebsch do not have mu=2")
    print("[PASS][EXACT] Clebsch is srg(16, 5, 0, 2): triangle-free, n=16, e=40, d=5/16=0.3125.")

    verify_clebsch_edge_transitivity(A)
    print("[PASS][EXACT] Clebsch exact edge-transitivity verified via explicit F_2^4 automorphisms.")

    M = matmul_int(matmul_int(shift_diag_int(A, -5), shift_diag_int(A, -1)), shift_diag_int(A, 3))
    require(all(M[i][j] == 0 for i in range(n) for j in range(n)), "Minimal polynomial check failed")
    tr_a2 = sum(A[i][j] * A[j][i] for i in range(n) for j in range(n))
    require(tr_a2 == 80, "tr(A^2) != 80")
    require(
        1 + 10 + 5 == 16 and 5 * 1 + 1 * 10 - 3 * 5 == 0 and 25 * 1 + 1 * 10 + 9 * 5 == tr_a2,
        "Eigenvalue multiplicities mismatch",
    )
    print("[PASS][EXACT] Exact integer minimal polynomial (A-5I)(A-I)(A+3I)=0; spectrum 5^(1), 1^(10), (-3)^(5).")

    min_mono_global = 10**9
    for mask in range(1 << 15):
        side = [0] + [(mask >> b) & 1 for b in range(15)]
        mono = sum(1 for u, v in edges if side[u] == side[v])
        if mono < min_mono_global:
            min_mono_global = mono
    require(min_mono_global == 8, f"Expected global min_mono=8, got {min_mono_global}")
    print(f"[PASS][EXACT] Clebsch exact global min_mono = 8 => D2 = {Fraction(8, 256)} = {8/256:.6f}.")

    # Theorem 3.1: Monochromatic N(v) / Max-Independent-Set Oracle Barrier
    indep5 = [
        set(c)
        for c in itertools.combinations(range(16), 5)
        if all(A[u][v] == 0 for u, v in itertools.combinations(c, 2))
    ]
    has_indep6 = any(
        all(A[u][v] == 0 for u, v in itertools.combinations(c, 2))
        for c in itertools.combinations(range(16), 6)
    )
    require(not has_indep6, "Clebsch has independent set of size 6")
    nbrs = [{j for j in range(16) if A[i][j] == 1} for i in range(16)]
    require(len(indep5) == 16 and all(I in nbrs for I in indep5), "Size-5 independent sets mismatch")

    nv0 = sorted(nbrs[0])
    free = [i for i in range(16) if i not in nv0]
    min_mono_nv = 10**9
    for mask in range(1 << len(free)):
        side = [0] * 16
        for b, v in enumerate(free):
            side[v] = (mask >> b) & 1
        mono = sum(1 for u, v in edges if side[u] == side[v])
        if mono < min_mono_nv:
            min_mono_nv = mono
    require(min_mono_nv == 11, f"Expected mono N(v) min_mono=11, got {min_mono_nv}")
    require(Fraction(11, 256) > Fraction(1, 25), "11/256 must exceed 1/25")
    print("[PASS][EXACT] Theorem 3.1 (Mono N(v) / Max-IndSet Oracle): alpha=5, all 16 size-5 indep sets are N(v);")
    print(f"       exact min_mono = 11 => D2 = 11/256 = {11/256:.8f} > 1/25 = 0.04.")

    # Theorem 3.2: Opposite-Side Edge-Neighborhood Oracle Barrier
    n0 = sorted(nbrs[0])
    n1 = sorted(nbrs[1])
    require(set(n0).isdisjoint(set(n1)), "N(0) and N(1) must be disjoint")
    free_e = [i for i in range(16) if i not in n0 and i not in n1]
    require(len(free_e) == 6, "Expected 6 remaining vertices outside N(0) U N(1)")
    min_mono_ed = 10**9
    for mask in range(1 << len(free_e)):
        side = [0] * 16
        for v in n1:
            side[v] = 1
        for b, v in enumerate(free_e):
            side[v] = (mask >> b) & 1
        mono = sum(1 for u, v in edges if side[u] == side[v])
        if mono < min_mono_ed:
            min_mono_ed = mono
    require(min_mono_ed == 12, f"Expected edge oracle min_mono=12, got {min_mono_ed}")
    require(Fraction(12, 256) == Fraction(3, 64) > Fraction(1, 25), "3/64 must exceed 1/25")
    print(f"[PASS][EXACT] Theorem 3.2 (Edge N(u),N(v) Opposite-Side Oracle): exact min_mono = 12 => D2 = 3/64 = {3/64:.8f} > 1/25.")

    # Theorem 3.3: Local Max-Cut k-Flip Barrier (Clebsch, blow-up G_Cl[2], and Ramsey36_t1)
    A_set = {0, 2, 3, 5, 9, 12, 14, 15}
    s_star = [0 if i in A_set else 1 for i in range(16)]
    require(sum(1 for x in s_star if x == 0) == 8, "Cut A_set must be balanced (8,8)")
    mono_star = sum(1 for u, v in edges if s_star[u] == s_star[v])
    require(mono_star == 12, f"Expected mono_star=12, got {mono_star}")
    slacks = [
        sum(A[i][j] for j in range(16) if s_star[j] != s_star[i])
        - sum(A[i][j] for j in range(16) if s_star[j] == s_star[i])
        for i in range(16)
    ]
    require(sorted(slacks) == [1] * 12 + [5] * 4, f"Unexpected flip slacks: {sorted(slacks)}")
    for k, expected in [(1, 13), (2, 12), (3, 11), (4, 8)]:
        bm = 10**9
        for comb in itertools.combinations(range(16), k):
            side = list(s_star)
            for v in comb:
                side[v] ^= 1
            mono = sum(1 for u, v in edges if side[u] == side[v])
            if mono < bm:
                bm = mono
        require(bm == expected, f"k={k}: got {bm}, expected {expected}")

    # Explicit 3-flip witness on 16-vertex Clebsch: flipping {0, 4, 8} drops mono from 12 to 11
    s_048 = list(s_star)
    for v in (0, 4, 8):
        s_048[v] ^= 1
    require(
        sum(1 for u, v in edges if s_048[u] == s_048[v]) == 11,
        "Flipping {0, 4, 8} must reduce mono from 12 to 11",
    )

    # Exhaustive check over all 2^15 cuts of 16-vertex Clebsch (mod complementation):
    # every 3-flip-stable cut of G_Cl itself is globally optimal (mono = 8).
    adj_masks_cl = [sum(1 << j for j in range(16) if A[i][j]) for i in range(16)]
    mono_table = [0] * (1 << 16)
    for mask in range(1 << 16):
        m = 0
        for i in range(16):
            same = (~(mask ^ (0xFFFF if (mask >> i) & 1 else 0))) & adj_masks_cl[i]
            m += same.bit_count()
        mono_table[mask] = m // 2
    flips_1 = [1 << i for i in range(16)]
    flips_2 = [(1 << i) | (1 << j) for i, j in itertools.combinations(range(16), 2)]
    flips_3 = [(1 << i) | (1 << j) | (1 << k) for i, j, k in itertools.combinations(range(16), 3)]
    stable_1: dict[int, int] = {}
    stable_2: dict[int, int] = {}
    stable_3: dict[int, int] = {}
    for mask in range(1 << 15):
        m = mono_table[mask]
        if all(mono_table[mask ^ f] >= m for f in flips_1):
            stable_1[m] = stable_1.get(m, 0) + 1
            if all(mono_table[mask ^ f] >= m for f in flips_2):
                stable_2[m] = stable_2.get(m, 0) + 1
                if all(mono_table[mask ^ f] >= m for f in flips_3):
                    stable_3[m] = stable_3.get(m, 0) + 1
    require(stable_1 == {8: 5, 12: 40}, f"Unexpected 1-flip-stable Clebsch cuts: {stable_1}")
    require(stable_2 == {8: 5, 12: 40}, f"Unexpected 2-flip-stable Clebsch cuts: {stable_2}")
    require(stable_3 == {8: 5}, f"Every 3-flip-stable cut of 16-vertex Clebsch must have mono=8, got {stable_3}")

    # Exhaustive check on 32-vertex balanced blow-up G_Cl[2]: lifted cut is strictly k-flip
    # locally optimal for k in {1, 2, 3} with D2 = 48/1024 = 3/64 > 1/25.
    s2 = [s_star[v // 2] for v in range(32)]
    mono2 = sum(4 for u, v in edges if s_star[u] == s_star[v])
    require(mono2 == 48 and Fraction(mono2, 32 * 32) == Fraction(3, 64) > Fraction(1, 25), "G_Cl[2] base cut mismatch")
    for k, expected_min_delta in [(1, 2), (2, 2), (3, 2)]:
        min_d = 10**9
        for comb in itertools.combinations(range(32), k):
            sl = sum(2 * slacks[v // 2] for v in comb)
            ecut = 0
            emono = 0
            for x, y in itertools.combinations(comb, 2):
                if A[x // 2][y // 2]:
                    if s2[x] != s2[y]:
                        ecut += 1
                    else:
                        emono += 1
            d_val = sl - 2 * ecut + 2 * emono
            if d_val < min_d:
                min_d = d_val
        require(min_d == expected_min_delta, f"G_Cl[2] k={k}: min_delta={min_d}, expected {expected_min_delta}")

    # Explicit cut-preserving isomorphism to the Oct 17, 2026 wiki Clebsch cut chi_i = floor(831/2^i) mod 2
    even_subs = [x for x in range(32) if x.bit_count() % 2 == 0]
    H_wiki = [[1 if (even_subs[i] ^ even_subs[j]).bit_count() == 4 else 0 for j in range(16)] for i in range(16)]
    chi_wiki = [(831 >> i) & 1 for i in range(16)]
    iso_to_wiki = [6, 1, 11, 12, 8, 15, 5, 2, 9, 14, 4, 3, 7, 0, 10, 13]
    require(sorted(iso_to_wiki) == list(range(16)), "Wiki isomorphism is not a bijection")
    for i in range(16):
        require(s_star[i] == chi_wiki[iso_to_wiki[i]], "Wiki isomorphism does not preserve cut colors")
        for j in range(16):
            require(A[i][j] == H_wiki[iso_to_wiki[i]][iso_to_wiki[j]], "Wiki isomorphism does not preserve adjacency")

    r_mono, r_n, r_d2 = verify_ramsey36_strict_1flip()
    print(f"[PASS][EXACT] Theorem 3.3 (k-Flip Local Max-Cut Barrier): Clebsch A={sorted(A_set)}, mono=12 (3/64=0.046875),")
    print("       slacks={+1 x12, +5 x4}, exact min_mono after 1/2/3/4 flips = 13/12/11/8 (flipping {0,4,8} -> 11);")
    print("       all 2^15 Clebsch cuts scanned: 1/2-flip-stable={8 x5, 12 x40}, 3-flip-stable={8 x5} (all optimal);")
    print("       32-vertex blow-up G_Cl[2] lifted cut (48/1024=3/64): strictly k-flip optimal (min_delta=+2) for k=1,2,3;")
    print("       explicit cut-preserving isomorphism to Oct 17, 2026 Clebsch cut chi_i = floor(831/2^i) mod 2 verified;")
    print(f"       Ramsey36_t1 strict 1-flip local opt = {r_mono}/{r_n**2} = {float(r_d2):.6f} > 1/25.")

    # Theorem 3.4: Spectral / Aut(G)-Equivariant PSD Embedding + GW Hyperplane Rounding (float64 evaluation)
    gw_clebsch = (5.0 / 32.0) * (1.0 - math.acos(-0.6) / math.pi)
    gw_petersen = (3.0 / 20.0) * (1.0 - math.acos(-2.0 / 3.0) / math.pi)
    lmin_k13 = 2.0 * math.cos(8.0 * math.pi / 13.0) + 2.0 * math.cos(12.0 * math.pi / 13.0)
    gw_k13 = (2.0 / 13.0) * (1.0 - math.acos(lmin_k13 / 4.0) / math.pi)
    gw_hs = (22.0 / 200.0) * (1.0 - math.acos(-8.0 / 22.0) / math.pi)
    require(min(gw_clebsch, gw_petersen, gw_k13, gw_hs) > 0.04, "GW barrier bound failed")
    print("[PASS][FLOAT64] Theorem 3.4 (Spectral / Equivariant GW Rounding Barrier):")
    print(f"       Clebsch={gw_clebsch:.8f}, Kalbfleisch={gw_k13:.8f}, Petersen={gw_petersen:.8f}, HigmanSims={gw_hs:.8f} (all > 0.04).")

    # Theorem 3.5: Brandt's Trace-Identity Spectral Ceiling h(d) = d(1-2d)/(4(1-d))
    # Exact rational convexity/endpoint check of 50*d^2 - 29*d + 4 < 0 on [2486/10000, 3197/10000]
    # and exact integer peak check (3 - 2*sqrt(2))/4 > 1/25 <=> 71 > 50*sqrt(2) <=> 5041 > 5000.
    for d_end in (Fraction(2486, 10000), Fraction(3197, 10000)):
        require(50 * d_end * d_end - 29 * d_end + 4 < 0, f"50*d^2 - 29*d + 4 not < 0 at {d_end}")
        h_exact = d_end * (1 - 2 * d_end) / (4 * (1 - d_end))
        require(h_exact > Fraction(1, 25), f"h({d_end}) not > 1/25")
    require(71 * 71 > 50 * 50 * 2, "Exact integer peak inequality 5041 > 5000 failed")
    # Float64 evaluation of irrational roots and peak (1e-15 tolerance)
    d_lo = (29.0 - math.sqrt(41.0)) / 100.0
    d_hi = (29.0 + math.sqrt(41.0)) / 100.0
    d_peak = 1.0 - 1.0 / math.sqrt(2.0)
    h_peak = (3.0 - 2.0 * math.sqrt(2.0)) / 4.0
    h = lambda d: d * (1.0 - 2.0 * d) / (4.0 * (1.0 - d))
    require(abs(h(d_lo) - 0.04) < 1e-15, "h(d_lo) != 0.04")
    require(abs(h(d_hi) - 0.04) < 1e-15, "h(d_hi) != 0.04")
    require(abs(h(d_peak) - h_peak) < 1e-15, "h(d_peak) != h_peak")
    require(d_lo < 0.2486 and d_hi > 0.3197, "Trace ceiling interval does not cover (0.2486, 0.3197)")
    print(f"[PASS][EXACT+FLOAT64] Theorem 3.5 (Brandt's Trace-Identity Ceiling h(d)):")
    print("       exact rational check: 50*d^2-29*d+4 < 0 at 0.2486 & 0.3197 (convex => h(d)>1/25 on [0.2486,0.3197]); 5041>5000;")
    print(f"       float64 roots/peak (tol 1e-15): ({d_lo:.6f}, {d_hi:.6f}) >> (0.2486, 0.3197), peak = {h_peak:.6f} at d* = {d_peak:.6f}.")

    # Theorem 3.6: Selected rational threshold checks (structural/chromatic/calculus proofs are analytic)
    require(Fraction(3197, 10000) < Fraction(1, 3), "0.3197 must be < 1/3")
    l_min = Fraction(2486, 10000) / 2 - Fraction(2, 25)
    require(l_min == Fraction(443, 10000) > 0, "1-vertex envelope slack mismatch")
    for d_test in [Fraction(4, 27), Fraction(2486, 10000), Fraction(3197, 10000)]:
        val = Fraction(1, 25) * (1 - d_test) ** 2 + d_test ** 2 / 2 - Fraction(1, 25)
        if d_test == Fraction(4, 27):
            require(val == 0, "N(v)-deletion threshold mismatch at 4/27")
        else:
            require(val > 0, f"N(v)-deletion slack must be > 0 at {d_test}")
    print("[PASS][EXACT] Theorem 3.6 (Selected Rational Threshold Checks): delta/n < 0.3197 < 1/3;")
    print(f"       1-vertex envelope L(0.2486) = 443/10000 = {float(l_min):.4f} > 0; N(v)-deletion surplus > 0 at 0.2486, 0.3197 (0 at 4/27).")

    # Positive Structural Reductions: EFPS variance bound across 36 catalog graphs & sharpened p(C4) bound
    with (DATA_DIR / "adversarial_catalog.json").open("r", encoding="utf-8") as f:
        catalog = json.load(f)
    max_viol = 0.0
    for it in catalog:
        nn = it["n"]
        degs = [int(m).bit_count() / nn for m in it["adj"]]
        d = sum(degs) / nn
        rhs = 0.5 * d - sum(x * x for x in degs) / nn
        if it["D2"] > rhs + 1e-12:
            max_viol = max(max_viol, it["D2"] - rhs)
    require(max_viol == 0.0, f"EFPS variance violation: {max_viol}")

    # Lemma 4.1(iii) numerical range of 1/2 - 1/(25d) on (0.2486, 0.3197)
    alpha_lo = Fraction(1, 2) - Fraction(1, 25) / Fraction(2486, 10000)
    alpha_hi = Fraction(1, 2) - Fraction(1, 25) / Fraction(3197, 10000)
    require(Fraction(339, 1000) < alpha_lo < alpha_hi < Fraction(375, 1000), "Lemma 4.1(iii) alpha range mismatch")

    # Sharpened inductive edge-neighborhood p(C4) bound vs EFPS edge-cut p(C4) bound:
    # Inductive: p(C4) <= 3*d*(d^2 - (4/25)*d*(1-d))
    # EFPS:      p(C4) <= 6*d*(d/4 - 1/25)
    # Difference: EFPS - Ind = (3*d/50) * (-58*d^2 + 33*d - 4)
    # Exact roots of 58*d^2 - 33*d + 4 = 0: d = (33 +- sqrt(161)) / 116 ~= (0.175098, 0.393867).
    p_ind_frac = lambda d: 3 * d * (d * d - Fraction(4, 25) * d * (1 - d))
    p_efps_frac = lambda d: 6 * d * (d / 4 - Fraction(1, 25))
    r_lo = (33.0 - math.sqrt(161.0)) / 116.0
    r_hi = (33.0 + math.sqrt(161.0)) / 116.0
    require(abs(r_lo - 0.175098469479) < 1e-11 and abs(r_hi - 0.393867047762) < 1e-11, "Quadratic roots mismatch")
    require(p_ind_frac(Fraction(3939, 10000)) > p_efps_frac(Fraction(3939, 10000)), "Right root must be < 0.3939")
    for k in range(2486, 3198):
        df = Fraction(k, 10000)
        require(p_ind_frac(df) < p_efps_frac(df), f"Inductive p(C4) failed to beat EFPS at d={float(df)}")

    ind_2486 = p_ind_frac(Fraction(2486, 10000))
    efps_2486 = p_efps_frac(Fraction(2486, 10000))
    ind_quarter = p_ind_frac(Fraction(1, 4))
    efps_quarter = p_efps_frac(Fraction(1, 4))
    ind_25005 = p_ind_frac(Fraction(25005, 100000))
    ind_28684 = p_ind_frac(Fraction(28684, 100000))
    efps_28684 = p_efps_frac(Fraction(28684, 100000))

    require(ind_quarter == Fraction(39, 1600) and efps_quarter == Fraction(27, 800), "Exact d=1/4 p(C4) bounds mismatch")
    require(ind_25005 == Fraction(4879126065087, 200000000000000), "Exact d=0.25005 p(C4) bound mismatch")
    require(abs(float(ind_2486) - 0.023801665250880) < 1e-14, "d=0.2486 inductive bound mismatch")
    require(abs(float(ind_28684) - 0.042636300864914) < 1e-14, "d=0.28684 inductive bound mismatch")

    # Verify continuous sphere graphon G(S^2, 1/2) (exact d=1/4): p(C4) ~= 0.024046 < 39/1600 = 0.024375
    s2_pc4 = sphere_graphon_p_c4()
    require(0.02404 < s2_pc4 < 0.02405, f"Unexpected G(S^2,1/2) p(C4): {s2_pc4}")
    require(s2_pc4 < float(ind_quarter), "G(S^2,1/2) must lie below Theorem 4.2(ii) ceiling at d=1/4")
    require(0.02410 < float(ind_25005), "Discretized sphere sample (0.02410) lies below ceiling at d=0.25005")

    # Verify exact step-graphon p(C4) for Ramsey36_t0 and Circ_C21(3,4,5)
    with (DATA_DIR / "ramsey_graphs.json").open("r", encoding="utf-8") as f:
        r0 = {item["name"]: item for item in json.load(f)}["Ramsey36_t0"]
    d_r0, pc4_r0 = step_graphon_d_and_p_c4(r0["n"], r0["adj"])
    require(abs(float(d_r0) - 0.283737) < 1e-5 and abs(float(pc4_r0) - 0.036278) < 1e-5, "Ramsey36_t0 p(C4) mismatch")

    adj21 = [0] * 21
    for i in range(21):
        for s in (3, 4, 5):
            adj21[i] |= 1 << ((i + s) % 21)
            adj21[i] |= 1 << ((i - s) % 21)
    d_c21, pc4_c21 = step_graphon_d_and_p_c4(21, adj21)
    require(abs(float(d_c21) - 6.0 / 21.0) < 1e-12 and abs(float(pc4_c21) - 0.036929) < 1e-5, "Circ_C21 p(C4) mismatch")

    print(f"[PASS][EXACT+FLOAT64] Positive Structural Reductions: 0 EFPS variance violations (float64) across {len(catalog)} catalog graphs;")
    print(f"       exact rational grid & float64 roots confirm inductive p(C4) beats EFPS on ({r_lo:.6f}, {r_hi:.6f}) >> (0.2486, 0.3197):")
    print(f"       at d=0.2486 : {float(ind_2486):.5f} vs EFPS {float(efps_2486):.5f};")
    print(f"       at d=0.2500 : {float(ind_quarter):.6f} (39/1600) vs EFPS {float(efps_quarter):.6f} (27/800);")
    print(f"                     G(S^2,1/2) has exact d=1/4, float64 quadrature p(C4)={s2_pc4:.6f} < 0.024375 (gap 3.3e-4, NOT ruled out);")
    print(f"       at d=0.25005: {float(ind_25005):.6f} (exceeds discretized 0.02410, NOT ruled out);")
    print(f"       at d=0.28684: {float(ind_28684):.5f} vs EFPS {float(efps_28684):.5f}")
    print(f"                     (exact step-graphon p(C4): Ramsey36_t0={float(pc4_r0):.5f}, Circ_C21(3,4,5)={float(pc4_c21):.5f}).")

    print("\nALL EXACT INTEGER/RATIONAL CHECKS AND FLOAT64 NUMERICAL EVALUATIONS PASSED.")


if __name__ == "__main__":
    try:
        verify_all()
    except VerificationError as exc:
        print(f"[REJECTED] {exc}", file=sys.stderr)
        sys.exit(1)
