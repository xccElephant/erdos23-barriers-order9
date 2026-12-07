#!/usr/bin/env python3
"""
Zero-Dependency Pure-Python Standard-Library Exact Rational Verifier for Order-7
Flag Algebra Certificates of Erdos Problem #23.

Requires ONLY Python 3 standard library (fractions.Fraction, gzip, json, itertools, math).
ZERO floating-point operations are used in the proof check.

Verifies:
  1. All 107 graphs in G_7 are simple, triangle-free, and pairwise non-isomorphic.
  2. All 18 SOS tables satisfy exact symmetry and positive denominators, and all 28 cut
     tensors satisfy exact symmetry, the triangle-free diagonal theorem
     (C^edge_sigma(G; S, S) == 0 for every nonempty profile S != 0), and the exact
     edge-sum identity sum_{sigma in G_k} sum_{S,T} P^edge_sigma(G; S, T) == d_edge(G).
  3. For each certificate:
       - All 18 unreduced symmetric rational SOS matrices Q_tau are PSD via exact
         rational LDL^T (zero negative pivots in fractions.Fraction).
       - All cut weights w_i >= 0 (with sum w_i > 0), all cut probabilities p_S in [0, 1],
         and all band-lift multipliers lam_j >= 0.
       - Every cut row and band-lift row is evaluated directly from exact integers in
         fractions.Fraction, and max_{G in G_7} LHS(G) < 0 strictly!
"""

from __future__ import annotations

from fractions import Fraction
import gzip
import itertools
import json
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certificates"


def canonical_key(n: int, adj: list[int]) -> tuple[int, ...]:
    """Exact degree-partitioned canonical adjacency key for small graphs (n <= 7)."""
    degs = [adj[v].bit_count() for v in range(n)]
    groups: dict[int, list[int]] = {}
    for v in range(n):
        groups.setdefault(degs[v], []).append(v)
    ordered_groups = [groups[d] for d in sorted(groups)]

    best = None
    for prod in itertools.product(*(itertools.permutations(g) for g in ordered_groups)):
        perm = [v for grp in prod for v in grp]
        bits = []
        for j in range(1, n):
            aj = adj[perm[j]]
            row = 0
            for i in range(j):
                if (aj >> perm[i]) & 1:
                    row |= 1 << i
            bits.append(row)
        t = tuple(bits)
        if best is None or t < best:
            best = t
    assert best is not None
    return best


def verify_basis_integrity(basis: dict) -> list[Fraction]:
    """Verify combinatorial and algebraic integrity of G_7, 18 SOS tables, and 28 cut tensors."""
    N = basis["N"]
    num_G = basis["num_G"]
    assert N == 7 and num_G == 107
    graphs = basis["graphs"]
    assert len(graphs) == 107

    seen_keys = set()
    d_edge_frac: list[Fraction] = []
    for gi, adj in enumerate(graphs):
        assert len(adj) == 7
        edges = 0
        for u in range(7):
            assert ((adj[u] >> u) & 1) == 0, "Self-loop detected"
            for v in range(u + 1, 7):
                uv = (adj[u] >> v) & 1
                vu = (adj[v] >> u) & 1
                assert uv == vu, "Adjacency not symmetric"
                if uv:
                    edges += 1
                    assert (adj[u] & adj[v]) == 0, f"Graph {gi} contains a triangle!"
        assert edges == basis["edge_counts"][gi]
        key = canonical_key(7, adj)
        assert key not in seen_keys, f"Duplicate graph in G_7 at index {gi}"
        seen_keys.add(key)
        d_edge_frac.append(Fraction(2 * edges, 7 * 6))

    # Verify SOS blocks metadata & upper-triangle bounds
    assert len(basis["sos_blocks"]) == 18
    for blk in basis["sos_blocks"]:
        assert blk["denom"] > 0
        nf = blk["nf"]
        for f1, f2, gi, cnt in blk["nnz"]:
            assert 0 <= f1 <= f2 < nf and 0 <= gi < num_G and cnt > 0

    # Verify cut tensors: triangle-free diagonal theorem & exact edge-sum identity for every k=0..5
    for k_str, cts in basis["cut_tensors"].items():
        k = int(k_str)
        edge_sum_k = [Fraction(0, 1)] * num_G
        for ct in cts:
            profs = ct["profiles"]
            assert profs[0] == 0
            denom = ct["denom"]
            assert denom > 0
            # Reconstruct symmetric check and diagonal check
            ec_map: dict[tuple[int, int, int], int] = {}
            for s, t, gi, cnt in ct["edge_nnz"]:
                if s == t and profs[s] != 0:
                    raise AssertionError(
                        f"Triangle-free diagonal theorem violated at k={k}, ti={ct['t_idx']}, s={s}"
                    )
                ec_map[(s, t, gi)] = cnt
                edge_sum_k[gi] += Fraction(cnt, denom)
            for (s, t, gi), cnt in ec_map.items():
                assert ec_map.get((t, s, gi), 0) == cnt, "Cut edge_counts not symmetric!"
        for gi in range(num_G):
            assert edge_sum_k[gi] == d_edge_frac[gi], (
                f"Edge-sum identity failed at k={k}, g={gi}: {edge_sum_k[gi]} != {d_edge_frac[gi]}"
            )

    return d_edge_frac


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
    basis: dict,
    d_edge_frac: list[Fraction],
    a: Fraction,
    b: Fraction,
) -> list[Fraction]:
    num_G = basis["num_G"]
    kind = spec["kind"]
    if kind == "d_ge_a":
        return [d_edge_frac[g] - a for g in range(num_G)]
    if kind == "d_le_b":
        return [b - d_edge_frac[g] for g in range(num_G)]
    if kind in ("d_ge_a_H5", "d_le_b_H5"):
        ct = basis["cut_tensors"]["5"][spec["h_idx"]]
        denom = ct["denom"]
        p_den = ct["p_sigma_den"]
        p_num = ct["p_sigma_num"]
        ec_sum = [0] * num_G
        for _, _, gi, cnt in ct["edge_nnz"]:
            ec_sum[gi] += cnt
        out = []
        for g in range(num_G):
            pH = Fraction(p_num[g], p_den)
            e_pH = Fraction(ec_sum[g], denom)
            out.append(e_pH - a * pH if kind == "d_ge_a_H5" else b * pH - e_pH)
        return out
    if kind == "quad_H3":
        hi = spec["h_idx"]
        ct = basis["cut_tensors"]["3"][hi]
        denom = ct["denom"]
        p_den = ct["p_sigma_den"]
        p_num = ct["p_sigma_num"]
        ec_sum = [0] * num_G
        for _, _, gi, cnt in ct["edge_nnz"]:
            ec_sum[gi] += cnt
        ee_den = basis["ee_h3_denom"]
        ee_cnt = basis["ee_h3_counts"][hi]
        out = []
        for g in range(num_G):
            pH = Fraction(p_num[g], p_den)
            e_pH = Fraction(ec_sum[g], denom)
            ee_pH = Fraction(ee_cnt[g], ee_den)
            out.append((a + b) * e_pH - ee_pH - (a * b) * pH)
        return out
    raise ValueError(f"Unknown band lift kind: {kind}")


def verify_certificate(cert_path: Path, basis: dict, d_edge_frac: list[Fraction]) -> None:
    t0 = time.time()
    with gzip.open(cert_path, "rt", encoding="utf-8") as f:
        cert = json.load(f)

    assert cert["N"] == 7
    num_G = basis["num_G"]
    d2_bound = Fraction(cert["D2_bound"][0], cert["D2_bound"][1])
    mu0 = Fraction(cert["mu0"][0], cert["mu0"][1])
    assert mu0 == 2 * d2_bound
    w_den = int(cert["weight_den"])
    s_den = int(cert["sos_den"])
    assert w_den > 0 and s_den > 0

    band = None
    if cert["band"] is not None:
        a = Fraction(cert["band"][0][0], cert["band"][0][1])
        b = Fraction(cert["band"][1][0], cert["band"][1][1])
        assert Fraction(0) <= a < b <= Fraction(1)
        band = (a, b)

    # 1. Exact rational LDL^T check on all 18 unreduced SOS blocks + SOS contraction
    sos_map = {(blk["k"], blk["t_idx"]): blk for blk in basis["sos_blocks"]}
    assert len(cert["sos_blocks"]) == 18
    lhs = [Fraction(0, 1)] * num_G
    ldlt_passed = 0

    for cblk in cert["sos_blocks"]:
        key = (int(cblk["k"]), int(cblk["t_idx"]))
        b_raw = sos_map[key]
        nf = int(cblk["nf"])
        assert nf == b_raw["nf"]
        triu = cblk["triu"]
        assert len(triu) == nf * (nf + 1) // 2
        Q_int = [[0] * nf for _ in range(nf)]
        idx = 0
        for i in range(nf):
            for j in range(i, nf):
                val = int(triu[idx])
                Q_int[i][j] = val
                Q_int[j][i] = val
                idx += 1
        assert exact_rational_ldlt_check(Q_int, s_den), f"Exact LDL^T failed on block {key}!"
        ldlt_passed += 1

        denom_b = int(b_raw["denom"])
        for f1, f2, gi, cnt in b_raw["nnz"]:
            q_ij = Q_int[f1][f2]
            if q_ij != 0:
                mult = 1 if f1 == f2 else 2
                lhs[gi] += Fraction(q_ij * mult * cnt, s_den * denom_b)

    # 2. Exact band lifts (if banded)
    n_bands = len(cert["band_lifts"])
    if band is None:
        assert n_bands == 0, "Global certificate may not use band lifts!"
    else:
        for bentry in cert["band_lifts"]:
            lam_num = int(bentry["lam_num"])
            assert lam_num >= 0
            if lam_num == 0:
                continue
            lj = Fraction(lam_num, w_den)
            row_f = eval_band_lift_exact(bentry, basis, d_edge_frac, band[0], band[1])
            for g in range(num_G):
                lhs[g] += lj * row_f[g]

    # 3. Exact local cuts
    w_tot = 0
    for centry in cert["cuts"]:
        w_num = int(centry["w_num"])
        assert w_num >= 0
        w_tot += w_num
        if w_num == 0:
            continue
        k = int(centry["k"])
        ti = int(centry["t_idx"])
        ct = basis["cut_tensors"][str(k)][ti]
        P = len(ct["profiles"])
        p_den = int(centry["p_den"])
        p_nums = centry["p_num"]
        assert len(p_nums) == P and p_den > 0
        p_f = [Fraction(int(x), p_den) for x in p_nums]
        assert all(Fraction(0) <= x <= Fraction(1) for x in p_f)
        m_f = [[p_f[s] * p_f[t] + (1 - p_f[s]) * (1 - p_f[t]) for t in range(P)] for s in range(P)]

        wi = Fraction(w_num, w_den)
        denom_c = int(ct["denom"])
        ps_den = int(ct["p_sigma_den"])
        ps_num = ct["p_sigma_num"]

        acc = [Fraction(0, 1)] * num_G
        for s, t, gi, cnt in ct["edge_nnz"]:
            acc[gi] += m_f[s][t] * cnt
        for g in range(num_G):
            row_g = acc[g] / denom_c - mu0 * Fraction(ps_num[g], ps_den)
            lhs[g] += wi * row_g

    assert w_tot > 0, "Total cut dual weight must be strictly positive!"
    max_lhs = max(lhs)
    assert max_lhs < 0, f"Certificate FAILED: max_G(LHS) = {float(max_lhs)} >= 0"
    band_str = "global [0, 1]" if band is None else f"[{band[0]}, {band[1]}]"
    print(
        f"[VERIFIED EXACT] {cert_path.name:<34} | band={band_str:<16} | D2<={d2_bound} "
        f"| LDL^T={ldlt_passed}/18 PSD | max_G(LHS)={float(max_lhs):+.6e} < 0 ({time.time()-t0:.2f}s)"
    )


def main() -> None:
    t0 = time.time()
    basis_path = CERT_DIR / "o7_basis_and_tensors.json.gz"
    with gzip.open(basis_path, "rt", encoding="utf-8") as f:
        basis = json.load(f)
    d_edge_frac = verify_basis_integrity(basis)
    print(
        f"[PASS] Verified G_7 (107 triangle-free non-isomorphic graphs), 18 SOS tables, "
        f"and 28 cut tensors (triangle-free diagonal + exact edge-sum) in {time.time()-t0:.2f}s.\n"
    )

    cert_paths = (
        [Path(arg) for arg in sys.argv[1:]]
        if len(sys.argv) > 1
        else [
            CERT_DIR / "cert_o7_global_10_219.json.gz",
            CERT_DIR / "cert_o7_lower_tail_1_25.json.gz",
            CERT_DIR / "cert_o7_upper_tail_1_25.json.gz",
        ]
    )
    for cp in cert_paths:
        verify_certificate(cp, basis, d_edge_frac)

    print("\nALL ORDER-7 EXACT RATIONAL LDL^T CERTIFICATES VERIFIED WITH ZERO FLOATING-POINT TOLERANCE.")


if __name__ == "__main__":
    main()
