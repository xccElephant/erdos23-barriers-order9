"""
High-Speed CSDP Flag Algebra Engine for Erdős #23 (Orders 7 and 8).
Reads exact integer binary tables produced by build_order8.cpp, performs exact
Aut(tau) symmetry reduction, runs CSDP directly via SDPA-sparse files (with Schur
complement dimension fixed at m = |G_N| = 107 or 410 regardless of cut count!),
runs exact cutting-plane separation, and independently verifies EVERY certificate
against concrete triangle-free graphons (including W_{C_5}, Petersen, Clebsch, etc.).
"""

from __future__ import annotations
import itertools
import math
import os
import struct
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path
import numpy as np

from flag_core import (
    symmetry_reduce_basis,
    canonical_adj_key,
    canonical_flag_key,
    enumerate_flags,
    induced_subflag_adj,
    generate_triangle_free_graphs,
)
from graph_suite import build_test_graphons
from cut_utils import (
    eval_local_cut_vec,
    eval_inductive_cut_vec,
    separate_best_local_cut,
)

SCRIPT_DIR = Path(__file__).resolve().parent


def ensure_cpp_binary(name: str, cache_dir: Path | None = None) -> str:
    """Return path to compiled C++ helper binary, compiling on demand from scripts/cpp/."""
    base = (
        cache_dir
        if cache_dir is not None
        else Path(os.environ.get("ERDOS23_CACHE_DIR", os.path.join(tempfile.gettempdir(), "erdos23_build_cache")))
    )
    base.mkdir(parents=True, exist_ok=True)
    bin_path = base / name
    src_path = SCRIPT_DIR / "cpp" / f"{name}.cpp"
    if not bin_path.exists() or bin_path.stat().st_mtime < src_path.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", str(src_path), "-o", str(bin_path)],
            check=True,
        )
    return str(bin_path)


def load_exact_bin(path: str) -> dict:
    """Load exact integer Flag Algebra binary file produced by build_order8.cpp."""
    t0 = time.time()
    with open(path, "rb") as f:
        data = f.read()
    pos = 0

    def read_i32():
        nonlocal pos
        v = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        return v

    def read_i64():
        nonlocal pos
        v = struct.unpack_from("<q", data, pos)[0]
        pos += 8
        return v

    N = read_i32()
    num_G = read_i32()
    graphs = []
    for _ in range(num_G):
        adj = list(struct.unpack_from(f"<{N}i", data, pos))
        pos += 4 * N
        graphs.append((N, adj))

    edge_counts = [sum(int(a).bit_count() for a in adj) // 2 for _, adj in graphs]
    denom_e = N * (N - 1)
    d_edge_frac = [Fraction(2 * e, denom_e) for e in edge_counts]
    d_edge = np.array([float(x) for x in d_edge_frac], dtype=np.float64)

    # Read cut tensors
    num_cut_ks = read_i32()
    cut_tensors = {}
    for _ in range(num_cut_ks):
        k = read_i32()
        nt = read_i32()
        cts = []
        for ti in range(nt):
            P = read_i32()
            profiles = list(struct.unpack_from(f"<{P}i", data, pos))
            pos += 4 * P
            denom = read_i64()
            p_sig_den = read_i64()
            p_sig_num = np.frombuffer(data, dtype=np.int64, count=num_G, offset=pos).copy()
            pos += 8 * num_G
            all_cnt = (
                np.frombuffer(data, dtype=np.int64, count=P * P * num_G, offset=pos)
                .reshape((P, P, num_G))
                .copy()
            )
            pos += 8 * P * P * num_G
            edge_cnt = (
                np.frombuffer(data, dtype=np.int64, count=P * P * num_G, offset=pos)
                .reshape((P, P, num_G))
                .copy()
            )
            pos += 8 * P * P * num_G
            cts.append(
                {
                    "k": k,
                    "t_idx": ti,
                    "profiles": profiles,
                    "denom": denom,
                    "p_sigma_num": p_sig_num,
                    "p_sigma_den": p_sig_den,
                    "p_sigma": p_sig_num.astype(np.float64) / float(p_sig_den),
                    "all_counts": all_cnt,
                    "edge_counts": edge_cnt,
                }
            )
        cut_tensors[k] = cts

    # Read SOS blocks
    num_sos_ks = read_i32()
    sos_blocks = []
    for _ in range(num_sos_ks):
        k = read_i32()
        m = read_i32()
        nt = read_i32()
        for ti in range(nt):
            nf = read_i32()
            aut_sz = read_i32()
            aut_fperms = []
            for _ in range(aut_sz):
                fp = list(struct.unpack_from(f"<{nf}i", data, pos))
                pos += 4 * nf
                aut_fperms.append(fp)
            denom = read_i64()
            nnz = read_i64()
            # Read sparse entries (int32 f1, int32 f2, int32 gi, int64 cnt) -> 20 bytes each!
            # Wait: check struct alignment — we wrote individually 4+4+4+8 = 20 bytes!
            dt = np.dtype([("f1", "<i4"), ("f2", "<i4"), ("gi", "<i4"), ("cnt", "<i8")], align=False)
            arr = np.frombuffer(data, dtype=dt, count=nnz, offset=pos).copy()
            pos += 20 * nnz
            sos_blocks.append(
                {
                    "k": k,
                    "m": m,
                    "t_idx": ti,
                    "nf": nf,
                    "aut_fperms": aut_fperms,
                    "denom": denom,
                    "nnz": arr,
                }
            )
    assert pos == len(data), f"Unread trailing bytes: {pos} != {len(data)}"
    print(
        f"[load_exact_bin] Loaded N={N} ({num_G} graphs, {len(sos_blocks)} SOS types) "
        f"from {os.path.basename(path)} in {time.time()-t0:.2f}s"
    )
    return {
        "N": N,
        "num_G": num_G,
        "graphs": graphs,
        "edge_counts": edge_counts,
        "d_edge_frac": d_edge_frac,
        "d_edge": d_edge,
        "cut_tensors": cut_tensors,
        "sos_blocks": sos_blocks,
    }


def build_reduced_sos_blocks(data: dict) -> list[dict]:
    """
    Apply exact Aut(tau) conjugacy-class isotypic block diagonalization to every SOS block.
    Also verifies zero off-block leakage on a random G-invariant test combination!
    Returns list of dicts with:
      - d: block dimension
      - k, t_idx: source type
      - B: (nf, d) orthonormal basis matrix
      - M: (d, d, num_G) float64 symmetric matrices
    """
    t0 = time.time()
    num_G = data["num_G"]
    reduced = []
    max_d = 0
    for blk in data["sos_blocks"]:
        nf = blk["nf"]
        denom = float(blk["denom"])
        arr = blk["nnz"]
        sblks = symmetry_reduce_basis(nf, blk["aut_fperms"])

        # Reconstruct dense (nf, nf, num_G) float64 temporarily (max 177*177*410*8 = 102 MB)
        C = np.zeros((nf, nf, num_G), dtype=np.float64)
        f1 = arr["f1"]
        f2 = arr["f2"]
        gi = arr["gi"]
        val = arr["cnt"].astype(np.float64) / denom
        C[f1, f2, gi] = val
        C[f2, f1, gi] = val

        # Sanity check: verify off-block leakage is < 1e-12 on sum_g C[:, :, g]
        if len(sblks) > 1:
            C_sum = C.sum(axis=2)
            for i in range(len(sblks)):
                for j in range(i + 1, len(sblks)):
                    leak = float(np.max(np.abs(sblks[i].T @ C_sum @ sblks[j])))
                    assert leak < 1e-10, f"Symmetry block leakage {leak} at k={blk['k']}, ti={blk['t_idx']}"

        for bi, B in enumerate(sblks):
            d = B.shape[1]
            max_d = max(max_d, d)
            # M_r[:, :, g] = B^T @ C[:, :, g] @ B
            # Reshape C to (nf, nf * num_G), multiply B^T @ C -> (d, nf, num_G), etc.
            tmp = (B.T @ C.reshape(nf, nf * num_G)).reshape(d, nf, num_G)
            # Now contract axis 1 with B: (d, num_G, nf) @ B -> (d, num_G, d)
            M_r = np.einsum("dng,ne->deg", tmp, B, optimize=True)
            M_r = 0.5 * (M_r + np.transpose(M_r, (1, 0, 2)))
            # Zero out tiny floating-point noise < 1e-15
            M_r[np.abs(M_r) < 1e-15] = 0.0
            reduced.append(
                {
                    "k": blk["k"],
                    "t_idx": blk["t_idx"],
                    "bi": bi,
                    "d": d,
                    "B": B,
                    "M": M_r,
                }
            )
    print(
        f"[SymReduce] Built {len(reduced)} symmetry-reduced PSD blocks "
        f"(max dim={max_d}, sum d^2={sum(r['d']**2 for r in reduced)}) in {time.time()-t0:.2f}s"
    )
    return reduced


def compute_exact_graphon_densities_fast(data: dict, max_m: int = 16) -> list[dict]:
    """
    Compute exact order-N densities for our entire concrete triangle-free graphon test suite
    using the compiled C++ evaluator `/tmp/eval_suite` (evaluates all graphons up to m<=16 in <1s!).
    """
    N = data["N"]
    num_G = data["num_G"]
    suite = [it for it in build_test_graphons() if it["m"] <= max_m]

    with tempfile.TemporaryDirectory(prefix="suite_") as tmpd:
        spec_p = os.path.join(tmpd, "spec.txt")
        out_p = os.path.join(tmpd, "dens.bin")
        with open(spec_p, "w") as sf:
            sf.write(f"{len(suite)}\n")
            for it in suite:
                m = it["m"]
                sf.write(f"{it['name']} {m}\n")
                sf.write(" ".join(f"{float(w):.17g}" for w in it["weights"]) + "\n")
                for i in range(m):
                    sf.write(" ".join(f"{float(it['W'][i][j]):.17g}" for j in range(m)) + "\n")
        eval_bin = ensure_cpp_binary("eval_suite")
        subprocess.run([eval_bin, str(N), spec_p, out_p], check=True)
        raw = np.fromfile(out_p, dtype=np.float64).reshape((len(suite), num_G))

    out = []
    for idx, item in enumerate(suite):
        dens = raw[idx].copy()
        assert abs(dens.sum() - 1.0) < 1e-11, f"Sum mismatch on {item['name']}: {dens.sum()}"
        de_calc = float(np.dot(dens, data["d_edge"]))
        assert abs(de_calc - float(item["d_edge"])) < 1e-11, (
            f"Edge density mismatch on {item['name']}: {de_calc} != {float(item['d_edge'])}"
        )
        e = dict(item)
        e["q"] = dens
        out.append(e)
    print(f"[TestSuite N={N}] C++ verified {len(out)} concrete graphons (up to m={max_m}, 0 errors!)")
    return out


def build_band_lifts_fast(data: dict, a: float, b: float) -> list[tuple[str, np.ndarray]]:
    """
    Build exact band-lift inequalities for d_edge in [a, b]:
      1. d_edge - a >= 0, b - d_edge >= 0
      2. (d_edge - a) * p(H) >= 0 and (b - d_edge) * p(H) >= 0 for all H in G_{N-2}
      3. (d_edge - a)(b - d_edge) * p(H) >= 0 for all H in G_{N-4}
    Computed directly from the exact cut_tensors[N-2] (ZERO extra graph enumeration needed!!).
    WAIT A SECOND! Check that identity:
      In cut_tensors[k] for root sigma in G_k (k = N - 2):
      sum_{S, T} P^edge_sigma(G; S, T) = P(random k-set is sigma AND the remaining 2 vertices form an edge)!
      That IS LITERALLY p(sigma) * d_edge(W)!!
    Let's verify that!!
      For a pure graphon W: pick k random vertices (get sigma with prob p(sigma, W)), AND pick 2 independent
      vertices (get an edge with prob d_edge(W)). Since they are disjoint, in G_N this is EXACTLY
      sum_{S, T} edge_counts[S, T, g] / denom!!
    """
    N = data["N"]
    num_G = data["num_G"]
    ones = np.ones(num_G, dtype=np.float64)
    rows = []
    if a > 0:
        rows.append((f"d-{a}", data["d_edge"] - a * ones))
    if b < 1:
        rows.append((f"{b}-d", b * ones - data["d_edge"]))

    # (d_edge - a) * p(H) and (b - d_edge) * p(H) for all H in G_{N-2} — instant from cut_tensors[N-2]!
    for ct in data["cut_tensors"][N - 2]:
        pH = ct["p_sigma"]
        e_pH = ct["edge_counts"].sum(axis=(0, 1)).astype(np.float64) / float(ct["denom"])
        if a > 0:
            rows.append((f"(d-{a})*H_{N-2}_{ct['t_idx']}", e_pH - a * pH))
        if b < 1:
            rows.append((f"({b}-d)*H_{N-2}_{ct['t_idx']}", b * pH - e_pH))

    # Quadratic band lift: (d_edge - a)(b - d_edge) * p(H) for all H in G_{N-4}!
    if a > 0 and b < 1 and N >= 4:
        kH = N - 4
        # Compute d_edge^2 * p(H) for each H in G_{N-4} using exact disjoint counting
        tsH = generate_triangle_free_graphs(kH)
        all_v = list(range(N))
        denom_eeH = math.comb(N, 2) * math.comb(N - 2, 2)
        hkeys = [canonical_adj_key(kH, adj) if kH > 0 else (0,) for _, adj in tsH]
        hkey_to_i = {hk: i for i, hk in enumerate(hkeys)}
        ee_pH = np.zeros((len(tsH), num_G), dtype=np.float64)
        for gi, (_, g_adj) in enumerate(data["graphs"]):
            for u1, v1 in itertools.combinations(all_v, 2):
                if not ((g_adj[u1] >> v1) & 1):
                    continue
                rem1 = [v for v in all_v if v != u1 and v != v1]
                for u2, v2 in itertools.combinations(rem1, 2):
                    if not ((g_adj[u2] >> v2) & 1):
                        continue
                    if kH == 0:
                        ee_pH[0, gi] += 1.0
                    else:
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
                        ee_pH[hi, gi] += 1.0
        ee_pH /= float(denom_eeH)
        for hi, ct in enumerate(data["cut_tensors"][kH]):
            pH = ct["p_sigma"]
            e_pH = ct["edge_counts"].sum(axis=(0, 1)).astype(np.float64) / float(ct["denom"])
            quad = (a + b) * e_pH - ee_pH[hi] - (a * b) * pH
            rows.append((f"(d-{a})({b}-d)*H_{kH}_{hi}", quad))

    return rows


def build_pointwise_degree_lifts_fast(
    data: dict, d_min: float | None, d_max: float | None
) -> list[tuple[str, np.ndarray]]:
    """Exact pointwise degree bounds [[(deg(v)-d_min)*F]]_{K1} >= 0 for all K1-flags F of size N-1."""
    N = data["N"]
    num_G = data["num_G"]
    flags_F = enumerate_flags(1, [0], N - 1)
    fkey_to_i = {canonical_flag_key(N - 1, 1, adj): i for i, (_, adj) in enumerate(flags_F)}
    nF = len(flags_F)
    denom = N * (N - 1)
    edge_cnt = np.zeros((nF, num_G), dtype=np.int64)
    all_cnt = np.zeros((nF, num_G), dtype=np.int64)
    for gi, (_, g_adj) in enumerate(data["graphs"]):
        for v in range(N):
            for x in range(N):
                if x == v:
                    continue
                extra = tuple(u for u in range(N) if u != v and u != x)
                sub = induced_subflag_adj(N, g_adj, (v,), extra)
                fi = fkey_to_i[canonical_flag_key(N - 1, 1, sub)]
                all_cnt[fi, gi] += 1
                if (g_adj[v] >> x) & 1:
                    edge_cnt[fi, gi] += 1
    assert np.all(all_cnt.sum(axis=0) == denom)
    edge_mat = edge_cnt / float(denom)
    all_mat = all_cnt / float(denom)
    rows = []
    for fi in range(nF):
        if d_min is not None:
            rows.append((f"(deg-{d_min})*F1_{fi}", edge_mat[fi] - d_min * all_mat[fi]))
        if d_max is not None:
            rows.append((f"({d_max}-deg)*F1_{fi}", d_max * all_mat[fi] - edge_mat[fi]))
    return rows


def solve_csdp(
    num_G: int,
    sos_blocks: list[dict],
    static_rows: list[tuple[str, np.ndarray]],
    cut_rows: list[tuple[str, np.ndarray]],
    sos_sdpa_cache_lines: list[str] | None = None,
    verbose: bool = False,
) -> dict:
    """
    Solve the Flag Algebra Primal/Dual SDP directly via `csdp`!
    Eliminates x_0 = 1 - sum_{g=1}^{G-1} x_g so CSDP Dual variable y = (x_1..x_{G-1}, gamma)
    has dimension m = num_G!
    Block structure:
      - Block 1..B_sos: dense PSD blocks of size d_r (SOS moment matrices M_r(x) >> 0)
      - Block B_sos + 1: diagonal block of size D_diag = num_G + len(static_rows) + len(cut_rows)
        representing:
          [1..num_G]: x_0..x_{G-1} >= 0
          [num_G+1 .. num_G+nS]: <B_j, x> >= 0
          [num_G+nS+1 .. num_G+nS+nC]: <L_i, x> - gamma >= 0
    """
    nS = len(static_rows)
    nC = len(cut_rows)
    D_diag = num_G + nS + nC
    n_sos = len(sos_blocks)
    n_blocks = n_sos + 1
    m = num_G  # y_1..y_{G-1} = x_1..x_{G-1}, y_G = gamma

    # Build SDPA sparse file in /tmp
    with tempfile.TemporaryDirectory(prefix="csdp_") as tmpd:
        prob_path = os.path.join(tmpd, "prob.dat-s")
        sol_path = os.path.join(tmpd, "sol.out")
        param_path = os.path.join(tmpd, "param.csdp")

        # Write high-precision CSDP params (tight tolerances)
        with open(param_path, "w") as pf:
            pf.write(
                "axtol=1.0e-8\n"
                "atytol=1.0e-8\n"
                "objtol=1.0e-8\n"
                "pinftol=1.0e8\n"
                "dinftol=1.0e8\n"
                "maxiter=120\n"
                "minstepfrac=0.90\n"
                "maxstepfrac=0.97\n"
                "minstepp=1.0e-8\n"
                "minstepd=1.0e-8\n"
                "usexzgap=1\n"
                "tweakgap=0\n"
                "affine=0\n"
                "printlevel=0\n"
            )

        with open(prob_path, "w") as f:
            f.write(f"{m}\n")
            f.write(f"{n_blocks}\n")
            bdims = [str(blk["d"]) for blk in sos_blocks] + [str(-D_diag)]
            f.write(" ".join(bdims) + "\n")
            # b vector: 0 for y_1..y_{G-1}, -1 for y_G = gamma
            b_vec = ["0"] * (num_G - 1) + ["-1"]
            f.write(" ".join(b_vec) + "\n")

            # Write cached SOS block entries (blocks 1..n_sos, mat 0..num_G-1)
            if sos_sdpa_cache_lines is not None:
                f.writelines(sos_sdpa_cache_lines)
            else:
                for bi, blk in enumerate(sos_blocks, start=1):
                    M = blk["M"]
                    d = blk["d"]
                    M0 = M[:, :, 0]
                    # Mat 0 = C = -M0 (upper triangle)
                    ii, jj = np.triu_indices(d)
                    vals0 = -M0[ii, jj]
                    nz0 = np.flatnonzero(np.abs(vals0) > 1e-14)
                    for idx in nz0:
                        f.write(f"0 {bi} {ii[idx]+1} {jj[idx]+1} {vals0[idx]:.15g}\n")
                    # Mat g (1..G-1) = M[g] - M[0]
                    diff = M[ii, jj, 1:] - M0[ii, jj, None]  # shape (ntri, G-1)
                    rows_nz, cols_nz = np.nonzero(np.abs(diff) > 1e-14)
                    for r_i, c_i in zip(rows_nz, cols_nz):
                        f.write(
                            f"{c_i+1} {bi} {ii[r_i]+1} {jj[r_i]+1} {diff[r_i, c_i]:.15g}\n"
                        )

            # Diagonal block = block n_blocks
            db = n_blocks
            # 1) x_0 = 1 - sum_{g=1}^{G-1} y_g >= 0 -> C[1,1] = -1, A_g[1,1] = -1
            f.write(f"0 {db} 1 1 -1\n")
            for g in range(1, num_G):
                f.write(f"{g} {db} 1 1 -1\n")
                # x_g = y_g >= 0 -> A_g[g+1, g+1] = +1
                f.write(f"{g} {db} {g+1} {g+1} 1\n")

            # 2) Static rows B_j: B_j[0] + sum_{g=1}^{G-1} (B_j[g] - B_j[0]) y_g >= 0
            offset = num_G + 1
            for j, (_, row) in enumerate(static_rows):
                pos_idx = offset + j
                r0 = float(row[0])
                if abs(r0) > 1e-14:
                    f.write(f"0 {db} {pos_idx} {pos_idx} {-r0:.15g}\n")
                diff = row[1:] - r0
                nz = np.flatnonzero(np.abs(diff) > 1e-14)
                for g0 in nz:
                    f.write(f"{g0+1} {db} {pos_idx} {pos_idx} {diff[g0]:.15g}\n")

            # 3) Cut rows L_i: L_i[0] + sum_{g=1}^{G-1} (L_i[g] - L_i[0]) y_g - y_G >= 0
            offset_c = num_G + nS + 1
            for i, (_, row) in enumerate(cut_rows):
                pos_idx = offset_c + i
                r0 = float(row[0])
                if abs(r0) > 1e-14:
                    f.write(f"0 {db} {pos_idx} {pos_idx} {-r0:.15g}\n")
                diff = row[1:] - r0
                nz = np.flatnonzero(np.abs(diff) > 1e-14)
                for g0 in nz:
                    f.write(f"{g0+1} {db} {pos_idx} {pos_idx} {diff[g0]:.15g}\n")
                # -gamma term (mat m = num_G)
                f.write(f"{m} {db} {pos_idx} {pos_idx} -1\n")

        # Run csdp from tmpd so it picks up param.csdp
        proc = subprocess.run(
            ["csdp", prob_path, sol_path],
            cwd=tmpd,
            capture_output=True,
            text=True,
        )
        ret = proc.returncode
        if verbose:
            print(f"    [csdp] rc={ret}, out={proc.stdout.strip().splitlines()[-3:]}")
        if not os.path.exists(sol_path):
            return {"status": ret, "gamma": 0.0, "x": None, "cert_max": None}

        # Parse CSDP solution file:
        # Line 1: y_1 .. y_m
        # Remaining lines: mat_type (1=Z, 2=X) block i j val
        with open(sol_path, "r") as sf:
            y_line = sf.readline().strip().split()
            y = np.array([float(v) for v in y_line], dtype=np.float64)
            assert len(y) == m
            x = np.zeros(num_G, dtype=np.float64)
            x[1:] = y[: num_G - 1]
            x[0] = 1.0 - float(x[1:].sum())
            gamma = float(y[num_G - 1])

            # Parse X (mat_type == 2) to extract exact certificate (Q_r, lam, w)!
            Q_list = [np.zeros((blk["d"], blk["d"]), dtype=np.float64) for blk in sos_blocks]
            diag_X = np.zeros(D_diag, dtype=np.float64)

            for line in sf:
                parts = line.split()
                if len(parts) < 5:
                    continue
                mtype = int(parts[0])
                if mtype != 2:
                    continue
                blk_id = int(parts[1])
                ii = int(parts[2]) - 1
                jj = int(parts[3]) - 1
                val = float(parts[4])
                if blk_id <= n_sos:
                    Q = Q_list[blk_id - 1]
                    Q[ii, jj] = val
                    Q[jj, ii] = val
                elif blk_id == n_blocks:
                    diag_X[ii] = val

        # INDEPENDENT CERTIFICATE VERIFICATION (strictly PSD-projected Q_r and nonnegative w, lam)!
        lam_dual = np.maximum(0.0, diag_X[num_G : num_G + nS])
        w_dual = np.maximum(0.0, diag_X[num_G + nS : num_G + nS + nC])
        w_sum = float(w_dual.sum())

        lhs = np.zeros(num_G, dtype=np.float64)
        if nC > 0 and w_sum > 0:
            L_mat = np.vstack([r for _, r in cut_rows])
            lhs += w_dual @ L_mat
        if nS > 0:
            B_mat = np.vstack([r for _, r in static_rows])
            lhs += lam_dual @ B_mat
        min_q_eig = 0.0
        for blk, Q in zip(sos_blocks, Q_list):
            Q = 0.5 * (Q + Q.T)
            evals, evecs = np.linalg.eigh(Q)
            min_q_eig = min(min_q_eig, float(evals.min()))
            Q_psd = (evecs * np.maximum(0.0, evals)) @ evecs.T
            # Compute <Q_psd, M[:, :, g]> for all g
            lhs += np.tensordot(Q_psd, blk["M"], axes=([0, 1], [0, 1]))

        cert_max = float(lhs.max()) if w_sum > 0.5 else 1e9
        certified = (w_sum > 0.5) and (cert_max < -1e-7)

        x_clean = np.maximum(0.0, x)
        if x_clean.sum() > 0:
            x_clean /= x_clean.sum()

        return {
            "status": ret,
            "gamma": gamma,
            "x": x_clean,
            "certified": certified,
            "cert_max": cert_max,
            "w_sum": w_sum,
            "min_q_eig": min_q_eig,
            "w_dual": w_dual,
            "lam_dual": lam_dual,
            "Q_list": Q_list if certified else None,
            "lhs": lhs,
        }


def prebuild_sos_sdpa_lines(sos_blocks: list[dict]) -> list[str]:
    """Pre-format the static SOS block SDPA lines once so every CSDP call writes in < 0.2s!"""
    t0 = time.time()
    lines = []
    for bi, blk in enumerate(sos_blocks, start=1):
        M = blk["M"]
        d = blk["d"]
        M0 = M[:, :, 0]
        ii, jj = np.triu_indices(d)
        vals0 = -M0[ii, jj]
        nz0 = np.flatnonzero(np.abs(vals0) > 1e-14)
        for idx in nz0:
            lines.append(f"0 {bi} {ii[idx]+1} {jj[idx]+1} {vals0[idx]:.15g}\n")
        diff = M[ii, jj, 1:] - M0[ii, jj, None]
        rows_nz, cols_nz = np.nonzero(np.abs(diff) > 1e-14)
        for r_i, c_i in zip(rows_nz, cols_nz):
            lines.append(
                f"{c_i+1} {bi} {ii[r_i]+1} {jj[r_i]+1} {diff[r_i, c_i]:.15g}\n"
            )
    print(f"[SDPA Cache] Formatted {len(lines):,} SOS nonzeros in {time.time()-t0:.2f}s")
    return lines


class FastCSDPEngine:
    def __init__(self, bin_path: str):
        self.data = load_exact_bin(bin_path)
        self.N = self.data["N"]
        self.num_G = self.data["num_G"]
        self.sos_blocks = build_reduced_sos_blocks(self.data)
        self.sos_lines = prebuild_sos_sdpa_lines(self.sos_blocks)
        self.suite = compute_exact_graphon_densities_fast(self.data)
        self.w_c5 = [it for it in self.suite if it["name"] == "W_C5_balanced"][0]

        # Verify PSD on EVERY concrete graphon in suite!
        for it in self.suite:
            q = it["q"]
            for blk in self.sos_blocks:
                M_q = np.tensordot(blk["M"], q, axes=([2], [0]))
                min_ev = float(np.linalg.eigvalsh(M_q).min())
                assert min_ev >= -1e-12, f"SOS PSD failed on {it['name']}: {min_ev}"
        print(f"[FastCSDPEngine N={self.N}] All SOS blocks PSD-verified on {len(self.suite)} graphons!")

    def seed_cuts(self, max_k: int) -> list[tuple[str, dict, np.ndarray]]:
        cuts = []
        ct0 = self.data["cut_tensors"][0][0]
        cuts.append(("k0_rand", ct0, np.array([0.5])))
        ct1 = self.data["cut_tensors"][1][0]
        for p0 in [0.0, 0.2, 0.35, 0.5]:
            cuts.append((f"k1_p0_{p0:.2f}", ct1, np.array([p0, 1.0])))
        for k in range(2, min(max_k, self.N - 2) + 1):
            for ti, ct in enumerate(self.data["cut_tensors"][k]):
                P = len(ct["profiles"])
                for p0 in [0.0, 0.5]:
                    p = np.ones(P)
                    p[0] = p0
                    cuts.append((f"k{k}_{ti}_allN_{p0:.1f}", ct, p))
                    p = np.array([float(m.bit_count() % 2) for m in ct["profiles"]])
                    p[0] = p0
                    cuts.append((f"k{k}_{ti}_par_{p0:.1f}", ct, p))
                    p = np.array([float(m & 1) for m in ct["profiles"]])
                    p[0] = p0
                    cuts.append((f"k{k}_{ti}_v0_{p0:.1f}", ct, p))
        return cuts

    def check_mu0(
        self,
        mu0: float,
        band: tuple[float, float] | None = None,
        use_band_lifts: bool = True,
        use_inductive: bool = False,
        use_deg_bounds: bool = False,
        extra_static_rows: list[tuple[str, np.ndarray]] | None = None,
        max_rounds: int = 12,
        verbose: bool = False,
    ) -> dict:
        static_rows = []
        if band is not None:
            if use_band_lifts:
                static_rows.extend(build_band_lifts_fast(self.data, band[0], band[1]))
            else:
                ones = np.ones(self.num_G)
                if band[0] > 0:
                    static_rows.append((f"d-{band[0]}", self.data["d_edge"] - band[0] * ones))
                if band[1] < 1:
                    static_rows.append((f"{band[1]}-d", band[1] * ones - self.data["d_edge"]))

        if use_deg_bounds:
            d_min = 2.0 * mu0
            d_max = 1.0 - math.sqrt(2.0 * mu0)
            static_rows.extend(build_pointwise_degree_lifts_fast(self.data, d_min, d_max))

        if extra_static_rows:
            static_rows.extend(extra_static_rows)

        # Build initial cut rows (gently normalized, cap <= 5.0 for crisp CSDP speed!)
        cut_rows = []
        cut_specs = []
        for name, ct, p in self.seed_cuts(self.N - 2):
            scale = min(5.0, 1.0 / max(1e-4, float(np.mean(ct["p_sigma"]))))
            vec = (eval_local_cut_vec(ct, p) - mu0 * ct["p_sigma"]) * scale
            cut_rows.append((name, vec))
            cut_specs.append({"name": name, "k": int(ct["k"]), "t_idx": int(ct["t_idx"]), "p": p.copy(), "scale": float(scale), "ind": None})

        # Soundness check on W_C5 if mu0 <= 0.08
        if mu0 <= 0.08 + 1e-12:
            for name, vec in cut_rows:
                assert float(np.dot(vec, self.w_c5["q"])) >= -1e-9, f"Cut {name} failed on W_C5!"

        last_res = None
        for rnd in range(max_rounds):
            t0 = time.time()
            res = solve_csdp(
                self.num_G,
                self.sos_blocks,
                static_rows,
                cut_rows,
                sos_sdpa_cache_lines=self.sos_lines,
                verbose=False,
            )
            dt = time.time() - t0
            last_res = res
            if verbose:
                de_x = float(np.dot(self.data["d_edge"], res["x"])) if res["x"] is not None else -1.0
                print(
                    f"  [rnd {rnd:2d}] cuts={len(cut_rows):4d} gamma={res['gamma']:+.7f} "
                    f"cert_max={res['cert_max']:+.3e} d_edge(x)={de_x:.5f} ({dt:.1f}s)"
                )
            if res["certified"]:
                # Mandatory W_C5 sanity check!
                if mu0 <= 0.08 + 1e-12 and (band is None or (band[0] <= 0.40 <= band[1])):
                    if not extra_static_rows:
                        raise AssertionError(f"BUG: certified mu0={mu0} on band {band} containing W_C5!")
                res["num_cuts"] = len(cut_rows)
                res["cut_rows"] = cut_rows
                res["cut_specs"] = cut_specs
                return res

            if res["x"] is None:
                break

            # Run separation oracle across all root types k = 1..N-2
            added = 0
            x_cur = res["x"]
            cands = []
            for k in range(1, self.N - 1):
                for ti, ct in enumerate(self.data["cut_tensors"][k]):
                    v_val, best_p, best_ind = separate_best_local_cut(
                        ct, x_cur, mu0, allow_inductive=use_inductive
                    )
                    scale = min(5.0, 1.0 / max(1e-4, float(np.mean(ct["p_sigma"]))))
                    scaled_v = v_val * scale
                    p_sig_x = float(np.dot(ct["p_sigma"], x_cur))
                    rel_v = v_val / max(1e-12, p_sig_x)
                    if scaled_v < res["gamma"] - 1e-6:
                        cands.append((scaled_v, k, ti, ct, best_p, best_ind, scale))
            cands.sort(key=lambda z: z[0])
            # Add up to top 80 most-violated cuts per round
            for scaled_v, k, ti, ct, best_p, best_ind, scale in cands[:80]:
                if best_ind is None:
                    raw_vec = eval_local_cut_vec(ct, best_p) - mu0 * ct["p_sigma"]
                    vec = raw_vec * scale
                    cname = f"sep_r{rnd}_k{k}_{ti}_loc"
                    for it in self.suite:
                        f_v = float(np.dot(raw_vec + mu0 * ct["p_sigma"], it["q"]))
                        rhs = float(it["d_mono"]) * float(np.dot(ct["p_sigma"], it["q"]))
                        assert f_v >= rhs - 1e-11, f"Cut {cname} violated on {it['name']}: {f_v} < {rhs}"
                else:
                    raw_vec = eval_inductive_cut_vec(ct, best_ind, best_p, mu0)
                    vec = raw_vec * scale
                    cname = f"sep_r{rnd}_k{k}_{ti}_ind"
                    if mu0 <= 0.08 + 1e-12:
                        assert float(np.dot(raw_vec, self.w_c5["q"])) >= -1e-11, f"Ind cut violated W_C5!"
                cut_rows.append((cname, vec))
                cut_specs.append({"name": cname, "k": int(k), "t_idx": int(ti), "p": best_p.copy(), "scale": float(scale), "ind": None if best_ind is None else best_ind.copy()})
                added += 1

            if added == 0:
                if verbose:
                    print(f"  [rnd {rnd:2d}] Separation converged (0 violated cuts).")
                break

        last_res["num_cuts"] = len(cut_rows)
        return last_res

    def find_best_bound(
        self,
        band: tuple[float, float] | None = None,
        lo_D2: float = 0.036,
        hi_D2: float = 0.048,
        tol: float = 5e-5,
        **kwargs,
    ) -> dict:
        lo, hi = lo_D2, hi_D2
        best_cert = None
        last_fail = None
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            res = self.check_mu0(mu0=2.0 * mid, band=band, **kwargs)
            if res["certified"]:
                hi = mid
                best_cert = res
            else:
                lo = mid
                last_fail = res
        return {
            "D2_bound": hi,
            "D2_lower_unclosed": lo,
            "cert": best_cert,
            "extremizer": last_fail,
        }


if __name__ == "__main__":
    cache_dir = Path(os.environ.get("ERDOS23_CACHE_DIR", os.path.join(tempfile.gettempdir(), "erdos23_build_cache")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    b8 = ensure_cpp_binary("build_order8", cache_dir)
    o7_bin = cache_dir / "order7_exact.bin"
    if not o7_bin.exists():
        subprocess.run([b8, "7", str(o7_bin)], check=True)
    print("=== Running FastCSDPEngine on Order 7 ===")
    eng7 = FastCSDPEngine(str(o7_bin))
    t0 = time.time()
    r7 = eng7.find_best_bound(band=(0.2486, 0.3197), lo_D2=0.040, hi_D2=0.048, tol=5e-5, verbose=False)
    print(f"  Order-7 CSDP band [0.2486, 0.3197]: D2/n^2 <= {r7['D2_bound']:.6f} (n^2/{1.0/r7['D2_bound']:.3f}) [{time.time()-t0:.1f}s]")
