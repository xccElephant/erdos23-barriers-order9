#!/usr/bin/env python3
"""
Generate Self-Contained, Zero-Float Exact Rational Order-7 Flag Algebra Certificates
for Erdos Problem #23:
  1. certificates/o7_basis_and_tensors.json.gz  — Exact integer G_7 graphs, 18 SOS tables,
                                                  28 cut tensors, and exact disjoint (e1, e2, H_3) counts.
  2. certificates/cert_o7_global_10_219.json.gz — Global bound D2/n^2 <= 10/219 (n^2/21.9).
  3. certificates/cert_o7_lower_tail_1_25.json.gz — Lower tail d in [1/10, 39/200], D2/n^2 <= 1/25.
  4. certificates/cert_o7_upper_tail_1_25.json.gz — Upper tail d in [37/100, 79/200], D2/n^2 <= 1/25.

Every certificate stores exact integer dual weights, exact rational cut probability vectors,
and all 18 unreduced symmetric rational SOS matrices Q_tau (verified PSD by exact rational
LDL^T with zero negative pivots and zero floating-point error tolerance!).
"""

from __future__ import annotations

from fractions import Fraction
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np

from csdp_engine import FastCSDPEngine, ensure_cpp_binary
from flag_core import generate_triangle_free_graphs, canonical_adj_key

REPO_ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = REPO_ROOT / "certificates"
CACHE_DIR = Path(os.environ.get("ERDOS23_CACHE_DIR", os.path.join(tempfile.gettempdir(), "erdos23_build_cache")))


def exact_rational_ldlt_check(Q_frac: list[list[Fraction]]) -> bool:
    """Return True iff symmetric Q_frac is PSD via exact fractions.Fraction LDL^T."""
    n = len(Q_frac)
    A = [[Q_frac[i][j] for j in range(n)] for i in range(n)]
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


def compute_exact_ee_pH3(data: dict) -> tuple[int, list[list[int]]]:
    """Compute exact integer counts of ordered disjoint (e1, e2, H_3) in every G in G_7."""
    N = 7
    kH = 3
    tsH = generate_triangle_free_graphs(kH)
    hkeys = [canonical_adj_key(kH, adj) for _, adj in tsH]
    hkey_to_i = {hk: i for i, hk in enumerate(hkeys)}
    denom = math.comb(N, 2) * math.comb(N - 2, 2)  # 21 * 10 = 210
    all_v = list(range(N))
    counts = [[0] * data["num_G"] for _ in range(len(tsH))]
    for gi, (_, g_adj) in enumerate(data["graphs"]):
        for u1, v1 in itertools.combinations(all_v, 2):
            if not ((g_adj[u1] >> v1) & 1):
                continue
            rem1 = [v for v in all_v if v != u1 and v != v1]
            for u2, v2 in itertools.combinations(rem1, 2):
                if not ((g_adj[u2] >> v2) & 1):
                    continue
                rem2 = [v for v in rem1 if v != u2 and v != v2]
                sub = [0] * kH
                for i1 in range(kH):
                    vi = rem2[i1]
                    m = 0
                    for i2 in range(kH):
                        if (g_adj[vi] >> rem2[i2]) & 1:
                            m |= 1 << i2
                    sub[i1] = m
                hi = hkey_to_i[canonical_adj_key(kH, sub)]
                counts[hi][gi] += 1
    return denom, counts


def export_basis_and_tensors(data: dict, ee_h3_denom: int, ee_h3_counts: list[list[int]]) -> Path:
    """Export exact integer Order-7 graphs, 18 SOS tables, and 28 cut tensors to JSON.gz."""
    payload = {
        "N": 7,
        "num_G": int(data["num_G"]),
        "graphs": [[int(x) for x in adj] for _, adj in data["graphs"]],
        "edge_counts": [int(e) for e in data["edge_counts"]],
        "ee_h3_denom": int(ee_h3_denom),
        "ee_h3_counts": ee_h3_counts,
        "sos_blocks": [],
        "cut_tensors": {},
    }
    for blk in data["sos_blocks"]:
        arr = blk["nnz"]
        entries = [[int(r["f1"]), int(r["f2"]), int(r["gi"]), int(r["cnt"])] for r in arr]
        payload["sos_blocks"].append(
            {
                "k": int(blk["k"]),
                "m": int(blk["m"]),
                "t_idx": int(blk["t_idx"]),
                "nf": int(blk["nf"]),
                "denom": int(blk["denom"]),
                "nnz": entries,
            }
        )
    for k, cts in data["cut_tensors"].items():
        k_list = []
        for ct in cts:
            P = len(ct["profiles"])
            ec = ct["edge_counts"]
            nz_ec = []
            for s in range(P):
                for t in range(P):
                    for gi in range(data["num_G"]):
                        c = int(ec[s, t, gi])
                        if c != 0:
                            nz_ec.append([s, t, gi, c])
            k_list.append(
                {
                    "k": int(k),
                    "t_idx": int(ct["t_idx"]),
                    "profiles": [int(p) for p in ct["profiles"]],
                    "denom": int(ct["denom"]),
                    "p_sigma_den": int(ct["p_sigma_den"]),
                    "p_sigma_num": [int(x) for x in ct["p_sigma_num"]],
                    "edge_nnz": nz_ec,
                }
            )
        payload["cut_tensors"][str(k)] = k_list

    out_path = CERT_DIR / "o7_basis_and_tensors.json.gz"
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(payload, f, separators=(",", ":"))
    return out_path


def build_exact_band_lift_specs(a: Fraction | None, b: Fraction | None) -> list[dict]:
    """Return ordered list of band-lift specifications matching build_band_lifts_fast at N=7."""
    if a is None or b is None:
        return []
    specs = []
    if a > 0:
        specs.append({"kind": "d_ge_a"})
    if b < 1:
        specs.append({"kind": "d_le_b"})
    for hi in range(14):  # |G_5| = 14
        if a > 0:
            specs.append({"kind": "d_ge_a_H5", "h_idx": hi})
        if b < 1:
            specs.append({"kind": "d_le_b_H5", "h_idx": hi})
    if a > 0 and b < 1:
        for hi in range(3):  # |G_3| = 3
            specs.append({"kind": "quad_H3", "h_idx": hi})
    return specs


def eval_exact_band_lift_row(
    spec: dict,
    data: dict,
    ee_h3_denom: int,
    ee_h3_counts: list[list[int]],
    a: Fraction,
    b: Fraction,
) -> list[Fraction]:
    num_G = data["num_G"]
    d_edge = data["d_edge_frac"]
    kind = spec["kind"]
    if kind == "d_ge_a":
        return [d_edge[g] - a for g in range(num_G)]
    if kind == "d_le_b":
        return [b - d_edge[g] for g in range(num_G)]
    if kind in ("d_ge_a_H5", "d_le_b_H5"):
        ct = data["cut_tensors"][5][spec["h_idx"]]
        denom = int(ct["denom"])
        p_den = int(ct["p_sigma_den"])
        p_num = ct["p_sigma_num"]
        ec_sum = ct["edge_counts"].sum(axis=(0, 1))
        out = []
        for g in range(num_G):
            pH = Fraction(int(p_num[g]), p_den)
            e_pH = Fraction(int(ec_sum[g]), denom)
            out.append(e_pH - a * pH if kind == "d_ge_a_H5" else b * pH - e_pH)
        return out
    if kind == "quad_H3":
        hi = spec["h_idx"]
        ct = data["cut_tensors"][3][hi]
        denom = int(ct["denom"])
        p_den = int(ct["p_sigma_den"])
        p_num = ct["p_sigma_num"]
        ec_sum = ct["edge_counts"].sum(axis=(0, 1))
        out = []
        for g in range(num_G):
            pH = Fraction(int(p_num[g]), p_den)
            e_pH = Fraction(int(ec_sum[g]), denom)
            ee_pH = Fraction(int(ee_h3_counts[hi][g]), ee_h3_denom)
            out.append((a + b) * e_pH - ee_pH - (a * b) * pH)
        return out
    raise ValueError(f"Unknown band lift spec: {spec}")


def generate_all() -> None:
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    b8 = ensure_cpp_binary("build_order8", CACHE_DIR)
    o7_bin = CACHE_DIR / "order7_exact.bin"
    if not o7_bin.exists():
        subprocess.run([b8, "7", str(o7_bin)], check=True)

    eng7 = FastCSDPEngine(str(o7_bin))
    num_G = eng7.num_G
    ee_h3_denom, ee_h3_counts = compute_exact_ee_pH3(eng7.data)
    basis_path = export_basis_and_tensors(eng7.data, ee_h3_denom, ee_h3_counts)
    print(f"[Export] Wrote {basis_path.name} ({basis_path.stat().st_size / 1024:.1f} KB)")

    full_sos_map = {(b["k"], b["t_idx"]): b for b in eng7.data["sos_blocks"]}
    DEN = 10**6
    P_DEN = 1000  # Exact denominator for cut probabilities p_S in [0, 1]

    targets = [
        ("cert_o7_global_10_219.json.gz", "Global Order-7 bound D2/n^2 <= 10/219", None, Fraction(10, 219)),
        (
            "cert_o7_lower_tail_1_25.json.gz",
            "Order-7 lower tail [1/10, 39/200], D2/n^2 <= 1/25",
            (Fraction(1, 10), Fraction(39, 200)),
            Fraction(1, 25),
        ),
        (
            "cert_o7_upper_tail_1_25.json.gz",
            "Order-7 upper tail [37/100, 79/200], D2/n^2 <= 1/25",
            (Fraction(37, 100), Fraction(79, 200)),
            Fraction(1, 25),
        ),
    ]

    for fname, desc, band, d2_frac in targets:
        t0 = time.time()
        mu0_f = 2 * d2_frac
        bnd_fl = (float(band[0]), float(band[1])) if band is not None else None
        res = eng7.check_mu0(
            mu0=float(mu0_f),
            band=bnd_fl,
            use_band_lifts=(band is not None),
            use_inductive=False,
            max_rounds=8,
            verbose=False,
        )
        assert res["certified"], f"{desc} did not certify in float!"

        # Absorb cut scale into dual weight w_i so each cut row is the raw exact combinatorial inequality!
        cut_specs = res["cut_specs"]
        active_cuts = []
        for idx, spec in enumerate(cut_specs):
            raw_w = float(res["w_dual"][idx]) * spec["scale"]
            w_num = max(0, round(raw_w * DEN))
            if w_num == 0:
                continue
            p_nums = [int(round(float(x) * P_DEN)) for x in spec["p"]]
            assert all(0 <= pn <= P_DEN for pn in p_nums)
            active_cuts.append(
                {
                    "k": int(spec["k"]),
                    "t_idx": int(spec["t_idx"]),
                    "w_num": int(w_num),
                    "p_den": P_DEN,
                    "p_num": p_nums,
                }
            )
        assert sum(c["w_num"] for c in active_cuts) > 0

        band_specs = build_exact_band_lift_specs(band[0], band[1]) if band is not None else []
        active_bands = []
        if band is not None:
            assert len(band_specs) == len(res["lam_dual"])
            for j, bspec in enumerate(band_specs):
                lam_num = max(0, round(float(res["lam_dual"][j]) * DEN))
                if lam_num > 0:
                    entry = dict(bspec)
                    entry["lam_num"] = int(lam_num)
                    active_bands.append(entry)

        # Reconstruct all 18 full unreduced SOS matrices and round to exact integer matrices / DEN
        Q_full_float = {key: np.zeros((b["nf"], b["nf"]), dtype=np.float64) for key, b in full_sos_map.items()}
        for blk, Q_r in zip(eng7.sos_blocks, res["Q_list"]):
            Q_r = 0.5 * (Q_r + Q_r.T)
            ev, evec = np.linalg.eigh(Q_r)
            Q_psd = (evec * np.maximum(0.0, ev)) @ evec.T
            B = blk["B"]
            Q_full_float[(blk["k"], blk["t_idx"])] += B @ Q_psd @ B.T

        sos_out = []
        lhs_frac = [Fraction(0, 1)] * num_G
        for b_raw in eng7.data["sos_blocks"]:
            key = (b_raw["k"], b_raw["t_idx"])
            nf = int(b_raw["nf"])
            Qf = 0.5 * (Q_full_float[key] + Q_full_float[key].T)
            Q_int = [[int(round(float(Qf[i, j]) * DEN)) for j in range(nf)] for i in range(nf)]
            for i in range(nf):
                for j in range(i + 1, nf):
                    Q_int[j][i] = Q_int[i][j]
            Qr = [[Fraction(Q_int[i][j], DEN) for j in range(nf)] for i in range(nf)]
            shift = 0
            while not exact_rational_ldlt_check(Qr):
                shift = 1 if shift == 0 else shift * 4
                for i in range(nf):
                    Q_int[i][i] += shift
                    Qr[i][i] = Fraction(Q_int[i][i], DEN)
                assert shift <= 1000, f"Shift too large on {key}"

            # Contract exact SOS contribution
            denom_b = int(b_raw["denom"])
            for row in b_raw["nnz"]:
                f1 = int(row["f1"])
                f2 = int(row["f2"])
                gi = int(row["gi"])
                cnt = int(row["cnt"])
                q_ij = Q_int[f1][f2]
                if q_ij != 0:
                    mult = 1 if f1 == f2 else 2
                    lhs_frac[gi] += Fraction(q_ij * mult * cnt, DEN * denom_b)

            # Store upper triangle densely as flat list of ints
            triu = [Q_int[i][j] for i in range(nf) for j in range(i, nf)]
            sos_out.append({"k": int(b_raw["k"]), "t_idx": int(b_raw["t_idx"]), "nf": nf, "triu": triu})

        # Contract exact band lifts
        if band is not None:
            for bentry in active_bands:
                row_f = eval_exact_band_lift_row(bentry, eng7.data, ee_h3_denom, ee_h3_counts, band[0], band[1])
                lj = Fraction(bentry["lam_num"], DEN)
                for g in range(num_G):
                    lhs_frac[g] += lj * row_f[g]

        # Contract exact cuts (ZERO float rounding!)
        for centry in active_cuts:
            ct = eng7.data["cut_tensors"][centry["k"]][centry["t_idx"]]
            P = len(ct["profiles"])
            p_f = [Fraction(x, P_DEN) for x in centry["p_num"]]
            m_f = [[p_f[s] * p_f[t] + (1 - p_f[s]) * (1 - p_f[t]) for t in range(P)] for s in range(P)]
            wi = Fraction(centry["w_num"], DEN)
            ec = ct["edge_counts"]
            denom_c = int(ct["denom"])
            p_den = int(ct["p_sigma_den"])
            p_num = ct["p_sigma_num"]
            for g in range(num_G):
                acc = Fraction(0, 1)
                for s in range(P):
                    for t in range(P):
                        c = int(ec[s, t, g])
                        if c != 0:
                            acc += m_f[s][t] * c
                row_g = acc / denom_c - mu0_f * Fraction(int(p_num[g]), p_den)
                lhs_frac[g] += wi * row_g

        max_lhs = max(lhs_frac)
        assert max_lhs < 0, f"Exact zero-float LHS not negative for {desc}: {float(max_lhs)}"

        cert_obj = {
            "description": desc,
            "N": 7,
            "D2_bound": [d2_frac.numerator, d2_frac.denominator],
            "mu0": [mu0_f.numerator, mu0_f.denominator],
            "band": None
            if band is None
            else [[band[0].numerator, band[0].denominator], [band[1].numerator, band[1].denominator]],
            "weight_den": DEN,
            "sos_den": DEN,
            "cuts": active_cuts,
            "band_lifts": active_bands,
            "sos_blocks": sos_out,
            "max_lhs_exact": [max_lhs.numerator, max_lhs.denominator],
            "max_lhs_float": float(max_lhs),
        }
        out_p = CERT_DIR / fname
        with gzip.open(out_p, "wt", encoding="utf-8", compresslevel=9) as f:
            json.dump(cert_obj, f, separators=(",", ":"))
        print(
            f"[CERTIFIED EXACT] {fname:<34} ({out_p.stat().st_size / 1024:5.1f} KB): "
            f"18/18 LDL^T PSD, {len(active_cuts)} cuts, {len(active_bands)} band lifts, "
            f"max_G(LHS) = {float(max_lhs):+.6e} < 0 ({time.time()-t0:.1f}s)"
        )


if __name__ == "__main__":
    generate_all()
