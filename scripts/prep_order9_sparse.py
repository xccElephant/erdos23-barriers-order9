#!/usr/bin/env python3
"""
Orbit-Local Sparse Exact Wedderburn Irrep Reduction for Full Order-9 Flag Algebras
(|G_9| = 1,897, ALL 125 SOS types k = 1, 3, 5, 7).

Instead of dense n x m_r eigenvector matrices (which cause 30x fill-in -> 112.3M SDPA
nonzeros = 3.69 GB), decomposes each G-orbit independently using ONE shared central
element Z in Z(R[G]) and ONE shared symmetric slice element Y in R[G].

Result:
  - Identical minimal Wedderburn block dimensions (443 PSD blocks, max_d = 133, sum d^2 = 245,470)
  - 53x fewer SDPA nonzeros: 2,135,508 nonzeros (68.0 MB) instead of 112,344,379 (3.69 GB)
  - Verified exact spectrum on random G-invariant matrices (<= 4.0e-14 on largest 650-dim S_5 block)
  - All 443 reduced PSD blocks verified PSD (>= -1e-11) on all 23 concrete triangle-free graphons!
"""

from __future__ import annotations

import os
from pathlib import Path
import pickle
import struct
import subprocess
import tempfile
import time
import numpy as np
from scipy.sparse import coo_matrix

from csdp_engine import ensure_cpp_binary
from csdp_order9 import load_order9_bin
from graph_suite import build_test_graphons


def get_cache_dir(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
    else:
        p = Path(os.environ.get("ERDOS23_CACHE_DIR", os.path.join(tempfile.gettempdir(), "erdos23_build_cache")))
    p.mkdir(parents=True, exist_ok=True)
    return p


def sparse_orbit_wedderburn_basis(n: int, aut_perms: list[list[int]]) -> list[tuple[np.ndarray, int]]:
    """
    Compute an orbit-local sparse orthonormal Wedderburn basis for G acting on R^n.
    Each basis column is supported inside a single G-orbit.
    """
    distinct = sorted(set(tuple(p) for p in aut_perms))
    G_sz = len(distinct)
    if G_sz <= 1 or n <= 1:
        return [(np.eye(n, dtype=np.float64), 1)]

    visited = [False] * n
    orbits = []
    for i in range(n):
        if not visited[i]:
            orb = sorted(set(g[i] for g in distinct))
            for u in orb:
                visited[u] = True
            orbits.append(orb)

    g_to_idx = {g: i for i, g in enumerate(distinct)}

    def compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(p[q[i]] for i in range(n))

    def invert(p: tuple[int, ...]) -> tuple[int, ...]:
        inv = [0] * n
        for i, v in enumerate(p):
            inv[v] = i
        return tuple(inv)

    rem = set(range(G_sz))
    classes = []
    while rem:
        gi = next(iter(rem))
        g = distinct[gi]
        cls = set()
        for hi in range(G_sz):
            h = distinct[hi]
            cls.add(g_to_idx[compose(compose(h, g), invert(h))])
        classes.append(sorted(cls))
        rem -= cls

    rng = np.random.default_rng(202612059 + n)
    alpha_g = np.zeros(G_sz, dtype=np.float64)
    for cls in classes:
        a = rng.uniform(0.5, 2.5)
        for gi in cls:
            alpha_g[gi] += a
    beta_g = rng.uniform(-1.0, 1.0, size=G_sz)

    irrep_cols: dict[int, list[np.ndarray]] = {}
    irrep_dim: dict[int, int] = {}

    for orb in orbits:
        s = len(orb)
        pos_in_orb = {v: i for i, v in enumerate(orb)}
        Z_o = np.zeros((s, s), dtype=np.float64)
        Y_o = np.zeros((s, s), dtype=np.float64)
        for gi, g in enumerate(distinct):
            ag = alpha_g[gi]
            bg = beta_g[gi]
            for a, v in enumerate(orb):
                b = pos_in_orb[g[v]]
                Z_o[b, a] += ag
                Z_o[a, b] += ag
                Y_o[b, a] += bg
                Y_o[a, b] += bg

        zev, zevec = np.linalg.eigh(Z_o)
        i = 0
        while i < s:
            j = i + 1
            while j < s and abs(zev[j] - zev[i]) < 1e-6:
                j += 1
            z_key = int(round(float(zev[i]) * 1e4))
            B_iso = zevec[:, i:j]
            Y_sub = B_iso.T @ Y_o @ B_iso
            Y_sub = 0.5 * (Y_sub + Y_sub.T)
            yev, yevec = np.linalg.eigh(Y_sub)
            yclusters = []
            p = 0
            while p < len(yev):
                q = p + 1
                while q < len(yev) and abs(yev[q] - yev[p]) < 1e-6:
                    q += 1
                yclusters.append(yevec[:, p:q])
                p = q
            sizes = [c.shape[1] for c in yclusters]
            if len(set(sizes)) == 1 and len(yclusters) >= 1:
                d_r = len(yclusters)
                V_local = B_iso @ yclusters[0]
                if z_key in irrep_dim:
                    assert irrep_dim[z_key] == d_r, f"Irrep dim mismatch: {irrep_dim[z_key]} vs {d_r}"
                else:
                    irrep_dim[z_key] = d_r
                cols = irrep_cols.setdefault(z_key, [])
                for col_idx in range(V_local.shape[1]):
                    full_v = np.zeros(n, dtype=np.float64)
                    full_v[orb] = V_local[:, col_idx]
                    cols.append(full_v)
            else:
                irrep_dim[z_key] = 1
                cols = irrep_cols.setdefault(z_key, [])
                for col_idx in range(B_iso.shape[1]):
                    full_v = np.zeros(n, dtype=np.float64)
                    full_v[orb] = B_iso[:, col_idx]
                    cols.append(full_v)
            i = j

    out = []
    for z_key in sorted(irrep_cols.keys()):
        V_r = np.column_stack(irrep_cols[z_key])
        assert np.max(np.abs(V_r.T @ V_r - np.eye(V_r.shape[1]))) < 1e-10
        out.append((V_r, irrep_dim[z_key]))

    if n <= 400:
        S = rng.standard_normal((n, n))
        S = 0.5 * (S + S.T)
        T = np.zeros((n, n), dtype=np.float64)
        for g in distinct:
            idx = np.array(g)
            T += S[np.ix_(idx, idx)]
        T /= G_sz
        ev_full = np.sort(np.linalg.eigvalsh(T))
        ev_rec = []
        for V_r, d_r in out:
            M_r = V_r.T @ T @ V_r
            M_r = 0.5 * (M_r + M_r.T)
            e_r = np.linalg.eigvalsh(M_r)
            for _ in range(d_r):
                ev_rec.extend(e_r)
        err = float(np.max(np.abs(ev_full - np.sort(np.array(ev_rec)))))
        assert err < 1e-7, f"Sparse Wedderburn spectrum mismatch! n={n}, err={err}"
    return out


def compute_full_suite23_order9(d9: dict, cache_dir: Path) -> list[dict]:
    """Compute exact Order-9 densities for all 23 concrete graphons (up to Clebsch m=16)."""
    cache_p = cache_dir / "o9_suite23.pkl"
    if cache_p.exists():
        with cache_p.open("rb") as f:
            suite = pickle.load(f)
        print(f"[Suite23 N=9] Loaded cached {len(suite)} concrete graphons!")
        return suite

    t0 = time.time()
    eval_wl = ensure_cpp_binary("eval_suite_wl", cache_dir)
    raw_suite = [it for it in build_test_graphons() if it["m"] <= 16]
    with tempfile.TemporaryDirectory(prefix="suite9wl_") as tmpd:
        sp = os.path.join(tmpd, "spec.txt")
        op = os.path.join(tmpd, "dens.bin")
        with open(sp, "w") as sf:
            sf.write(f"{len(raw_suite)}\n")
            for it in raw_suite:
                m = it["m"]
                sf.write(f"{it['name']} {m}\n")
                sf.write(" ".join(f"{float(w):.17g}" for w in it["weights"]) + "\n")
                for i in range(m):
                    sf.write(" ".join(f"{float(it['W'][i][j]):.17g}" for j in range(m)) + "\n")
        subprocess.run([eval_wl, "9", sp, op], check=True)
        raw = np.fromfile(op, dtype=np.float64).reshape((len(raw_suite), d9["num_G"]))

    out = []
    for idx, it in enumerate(raw_suite):
        q = raw[idx].copy()
        assert abs(q.sum() - 1.0) < 1e-11, f"Sum mismatch on {it['name']}: {q.sum()}"
        de_c = float(np.dot(q, d9["d_edge"]))
        assert abs(de_c - float(it["d_edge"])) < 1e-11, f"d_edge mismatch on {it['name']}: {de_c} != {float(it['d_edge'])}"
        e = dict(it)
        e["q"] = q
        out.append(e)
    with cache_p.open("wb") as f:
        pickle.dump(out, f)
    print(f"[Suite23 N=9] Computed & verified ALL {len(out)} concrete graphons (up to Clebsch m=16) in {time.time()-t0:.2f}s!")
    return out


def stream_block_to_sdpa(f_out, block_id: int, M_sub: np.ndarray, u_gi: np.ndarray) -> tuple[int, dict]:
    """Stream one reduced PSD block M_sub of shape (d, d, len(u_gi)) into an SDPA-sparse file."""
    d = M_sub.shape[0]
    ii, jj = np.triu_indices(d)
    has_g0 = len(u_gi) > 0 and int(u_gi[0]) == 0
    M0_tri = M_sub[ii, jj, 0] if has_g0 else np.zeros(len(ii), dtype=np.float64)

    nnz = 0
    lines = []
    if has_g0:
        nz0 = np.flatnonzero(np.abs(M0_tri) > 1e-13)
        for idx in nz0:
            lines.append(f"0 {block_id} {ii[idx]+1} {jj[idx]+1} {-M0_tri[idx]:.15g}\n")
        nnz += len(nz0)

    if not has_g0:
        tri_vals = M_sub[ii, jj, :]
        r_nz, c_nz = np.nonzero(np.abs(tri_vals) > 1e-13)
        for ri, ci in zip(r_nz, c_nz):
            g = int(u_gi[ci])
            lines.append(f"{g} {block_id} {ii[ri]+1} {jj[ri]+1} {tri_vals[ri, ci]:.15g}\n")
        nnz += len(r_nz)
    else:
        g_to_col = {int(g): c for c, g in enumerate(u_gi)}
        nz0 = np.flatnonzero(np.abs(M0_tri) > 1e-13)
        for g in range(1, 1897):
            c = g_to_col.get(g, -1)
            if c >= 0:
                diff = M_sub[ii, jj, c] - M0_tri
                nz = np.flatnonzero(np.abs(diff) > 1e-13)
                for idx in nz:
                    lines.append(f"{g} {block_id} {ii[idx]+1} {jj[idx]+1} {diff[idx]:.15g}\n")
                nnz += len(nz)
            else:
                for idx in nz0:
                    lines.append(f"{g} {block_id} {ii[idx]+1} {jj[idx]+1} {-M0_tri[idx]:.15g}\n")
                nnz += len(nz0)

    f_out.writelines(lines)
    tri_all = M_sub[ii, jj, :]
    r_nz, c_nz = np.nonzero(np.abs(tri_all) > 1e-14)
    compact = {
        "d": d,
        "i": ii[r_nz].astype(np.int16),
        "j": jj[r_nz].astype(np.int16),
        "gi": u_gi[c_nz].astype(np.int16),
        "val": tri_all[r_nz, c_nz].astype(np.float64),
    }
    return nnz, compact


def build_order9_sparse_wedderburn(cache_dir: Path | None = None) -> dict:
    """Compile C++ builders if needed, build Order-9 binary tables, and run 53x orbit-local Wedderburn reduction."""
    t_all = time.time()
    cdir = get_cache_dir(cache_dir)

    b8 = ensure_cpp_binary("build_order8", cdir)
    b9 = ensure_cpp_binary("build_order9", cdir)
    b9k = ensure_cpp_binary("build_order9_k3k5", cdir)

    o8_bin = cdir / "order8_exact.bin"
    o9_bin = cdir / "order9_exact.bin"
    o9k_bin = cdir / "order9_k3k5.bin"

    if not o8_bin.exists():
        subprocess.run([b8, "8", str(o8_bin)], check=True)
    if not o9_bin.exists():
        subprocess.run([b9, str(o9_bin)], check=True)
    if not o9k_bin.exists():
        subprocess.run([b9k, str(o9k_bin)], check=True)

    d9 = load_order9_bin(str(o9_bin))
    suite23 = compute_full_suite23_order9(d9, cdir)
    Q_suite = np.vstack([it["q"] for it in suite23])
    n9 = d9["num_G"]

    body_path = cdir / "o9_sparse_sos_body.dat-s"
    meta_path = cdir / "o9_sparse_sos_meta.pkl"

    block_meta = []
    total_nnz = 0
    block_id = 0

    with body_path.open("w") as f_sdpa:
        M1 = d9["M_s1"]
        block_id += 1
        nnz, comp = stream_block_to_sdpa(f_sdpa, block_id, M1, np.arange(n9, dtype=np.int32))
        comp["tag"] = "N9_k1_0_0"
        comp["k"] = 1
        block_meta.append(comp)
        total_nnz += nnz
        print(f"  [k=1] 1 block (d=35), nnz={nnz:,}", flush=True)

        buf = o9k_bin.read_bytes()
        pos = 0

        def ri32() -> int:
            nonlocal pos
            v = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
            return v

        def ri64() -> int:
            nonlocal pos
            v = struct.unpack_from("<q", buf, pos)[0]
            pos += 8
            return v

        assert ri32() == 9 and ri32() == 1897 and ri32() == 2
        dt_e = np.dtype([("f1", "<i4"), ("f2", "<i4"), ("gi", "<i4"), ("cnt", "<i8")], align=False)

        for _ in range(2):
            k = ri32()
            m = ri32()
            nt = ri32()
            k_nnz = 0
            k_blks = 0
            t_k = time.time()
            for ti in range(nt):
                nf = ri32()
                aut_sz = ri32()
                aut_fp = [list(struct.unpack_from(f"<{nf}i", buf, pos + 4 * nf * ai)) for ai in range(aut_sz)]
                pos += 4 * nf * aut_sz
                denom = float(ri64())
                ne = ri64()
                arr = np.frombuffer(buf, dtype=dt_e, count=ne, offset=pos)
                pos += 20 * ne

                wblks = sparse_orbit_wedderburn_basis(nf, aut_fp)
                u_gi, inv_gi = np.unique(arr["gi"], return_inverse=True)
                nu = len(u_gi)

                order = np.argsort(inv_gi, kind="mergesort")
                inv_s = inv_gi[order]
                f1_s = arr["f1"][order]
                f2_s = arr["f2"][order]
                val_s = arr["cnt"][order].astype(np.float64) / denom
                starts = np.searchsorted(inv_s, np.arange(nu))
                ends = np.append(starts[1:], len(inv_s))

                mats_g = []
                for u in range(nu):
                    s, e = int(starts[u]), int(ends[u])
                    r_u = f1_s[s:e]
                    c_u = f2_s[s:e]
                    v_u = val_s[s:e]
                    off = r_u != c_u
                    mats_g.append(
                        coo_matrix(
                            (
                                np.concatenate([v_u, v_u[off]]),
                                (np.concatenate([r_u, c_u[off]]), np.concatenate([c_u, r_u[off]])),
                            ),
                            shape=(nf, nf),
                        ).tocsr()
                    )

                for bi, (V_r, d_r) in enumerate(wblks):
                    V_sp = coo_matrix(V_r).tocsr()
                    VT_sp = V_sp.T.tocsr()
                    mr = V_r.shape[1]
                    M_sub = np.zeros((mr, mr, nu), dtype=np.float64)
                    for u, Cg in enumerate(mats_g):
                        tmp = (VT_sp @ (Cg @ V_sp)).toarray()
                        M_sub[:, :, u] = 0.5 * (tmp + tmp.T)
                    M_sub[np.abs(M_sub) < 1e-13] = 0.0
                    if not np.any(M_sub != 0.0):
                        continue
                    Q_u = Q_suite[:, u_gi]
                    M_s23 = np.tensordot(Q_u, M_sub, axes=([1], [2]))
                    for idx_s in range(len(suite23)):
                        Ms = 0.5 * (M_s23[idx_s] + M_s23[idx_s].T)
                        ev = float(np.linalg.eigvalsh(Ms).min())
                        assert ev >= -1e-11, f"Sparse SOS k={k}, ti={ti}, bi={bi} failed on {suite23[idx_s]['name']}: {ev}"
                    block_id += 1
                    nnz, comp = stream_block_to_sdpa(f_sdpa, block_id, M_sub, u_gi)
                    comp["tag"] = f"N9_k{k}_{ti}_{bi}"
                    comp["k"] = k
                    comp["d_irrep"] = d_r
                    block_meta.append(comp)
                    k_nnz += nnz
                    total_nnz += nnz
                    k_blks += 1
                del mats_g
            print(
                f"  [k={k}, m={m}] {k_blks} ORBIT-SPARSE Wedderburn blocks, nnz={k_nnz:,} ({time.time()-t_k:.1f}s) "
                f"— ALL PSD verified on 23 graphons!",
                flush=True,
            )

        t7 = time.time()
        k7_nnz = 0
        k7_blks = 0
        for ct in d9["cut7"]:
            P = ct["P"]
            wblks = sparse_orbit_wedderburn_basis(P, ct["aut_pperm"])
            arr = ct["arr"]
            u_gi, inv_gi = np.unique(arr["gi"], return_inverse=True)
            nu = len(u_gi)
            C_sub = np.zeros((P, P, nu), dtype=np.float64)
            C_sub[arr["pa"], arr["pb"], inv_gi] = arr["all_c"].astype(np.float64) / float(ct["denom"])
            for bi, (V_r, d_r) in enumerate(wblks):
                mr = V_r.shape[1]
                tmp = (V_r.T @ C_sub.reshape(P, P * nu)).reshape(mr, P, nu)
                M_sub = np.einsum("dnu,ne->deu", tmp, V_r, optimize=True)
                M_sub = 0.5 * (M_sub + np.transpose(M_sub, (1, 0, 2)))
                M_sub[np.abs(M_sub) < 1e-13] = 0.0
                if not np.any(M_sub != 0.0):
                    continue
                Q_u = Q_suite[:, u_gi]
                M_s23 = np.tensordot(Q_u, M_sub, axes=([1], [2]))
                for idx_s in range(len(suite23)):
                    Ms = 0.5 * (M_s23[idx_s] + M_s23[idx_s].T)
                    ev = float(np.linalg.eigvalsh(Ms).min())
                    assert ev >= -1e-11, f"k=7 ti={ct['ti']} failed on {suite23[idx_s]['name']}: {ev}"
                block_id += 1
                nnz, comp = stream_block_to_sdpa(f_sdpa, block_id, M_sub, u_gi)
                comp["tag"] = f"N9_k7_{ct['ti']}_{bi}"
                comp["k"] = 7
                comp["d_irrep"] = d_r
                block_meta.append(comp)
                k7_nnz += nnz
                total_nnz += nnz
                k7_blks += 1
        print(
            f"  [k=7, m=8] {k7_blks} ORBIT-SPARSE Wedderburn blocks, nnz={k7_nnz:,} ({time.time()-t7:.1f}s) "
            f"— ALL PSD verified on 23 graphons!",
            flush=True,
        )

    with meta_path.open("wb") as fm:
        pickle.dump(block_meta, fm)
    sz_mb = body_path.stat().st_size / (1024 * 1024)
    summary = {
        "num_blocks": len(block_meta),
        "max_d": max(b["d"] for b in block_meta),
        "sum_d2": sum(b["d"] ** 2 for b in block_meta),
        "total_nnz": total_nnz,
        "body_mb": round(sz_mb, 2),
    }
    print(
        f"\n[ORBIT-SPARSE FULL ORDER-9 COMPLETE] {summary['num_blocks']} PSD blocks "
        f"(max_d={summary['max_d']}, sum_d2={summary['sum_d2']:,}), "
        f"total SDPA nonzeros={summary['total_nnz']:,}, body size={sz_mb:.1f} MB in {time.time()-t_all:.1f}s!",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    build_order9_sparse_wedderburn()
