"""
Clean-Room Verified Full Order-9 Flag Algebra CSDP Solver
(|G_9| = 1,897, ALL 125 SOS types k = 1, 3, 5, 7 -> 443 orbit-local sparse Wedderburn PSD blocks).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import tempfile
import time
import numpy as np

from csdp_engine import load_exact_bin, build_band_lifts_fast, build_pointwise_degree_lifts_fast
from csdp_order9 import load_order9_bin, eval_cut7_vec, separate_cut7
from cut_utils import eval_local_cut_vec, separate_best_local_cut
from flag_core import generate_triangle_free_graphs
from prep_order9_sparse import get_cache_dir


def build_bcl_special_k6_cuts(d8: dict) -> list[tuple[str, dict, np.ndarray]]:
    """Construct the K_2 U K_2 U K_2 and Clebsch-6 local cuts on Order-8 k=6 roots."""
    ts6 = generate_triangle_free_graphs(6)
    out = []
    for ti, (_, adj) in enumerate(ts6):
        e = sum(a.bit_count() for a in adj) // 2
        ds = tuple(sorted(a.bit_count() for a in adj))
        ct = d8["cut_tensors"][6][ti]
        profs = ct["profiles"]
        P = len(profs)
        if e == 3 and ds == (1, 1, 1, 1, 1, 1):
            used = set()
            edges = []
            for u in range(6):
                if u in used:
                    continue
                for v in range(6):
                    if (adj[u] >> v) & 1:
                        edges.append((u, v))
                        used.add(u)
                        used.add(v)
                        break
            assert len(edges) == 3
            for p0 in (0.0, 0.5):
                p = np.full(P, p0)
                for idx, m in enumerate(profs):
                    if m == 0:
                        p[idx] = p0
                        continue
                    for u, v in edges:
                        if (m >> u) & 1:
                            p[idx] = 1.0
                            break
                        if (m >> v) & 1:
                            p[idx] = 0.0
                            break
                out.append((f"BCL_3K2_p0_{p0}", ct, p))
        if e == 6 and ds == (1, 1, 2, 2, 3, 3):
            d3 = [v for v in range(6) if adj[v].bit_count() == 3]
            if (adj[d3[0]] >> d3[1]) & 1:
                v0, v1 = d3[0], d3[1]
                v4 = [v for v in range(6) if ((adj[v0] >> v) & 1) and adj[v].bit_count() == 1][0]
                v5 = [v for v in range(6) if ((adj[v1] >> v) & 1) and adj[v].bit_count() == 1][0]
                v3 = [v for v in range(6) if ((adj[v0] >> v) & 1) and v not in (v1, v4)][0]
                v2 = [v for v in range(6) if ((adj[v1] >> v) & 1) and v not in (v0, v5)][0]
                assert (adj[v2] >> v3) & 1
                mA = (1 << v0) | (1 << v3) | (1 << v4)
                mB = (1 << v1) | (1 << v2) | (1 << v5)
                for p0 in (0.0, 0.5):
                    p = np.full(P, p0)
                    for idx, m in enumerate(profs):
                        if m == 0:
                            p[idx] = p0
                        else:
                            ca = (m & mA).bit_count()
                            cb = (m & mB).bit_count()
                            p[idx] = 0.0 if ca >= cb else 1.0
                    out.append((f"BCL_Clebsch6_p0_{p0}", ct, p))
    return out


def eval_inductive_cut7_vec(ct7: dict, ind_mask: np.ndarray, p_u: np.ndarray, mu0: float, num_G: int) -> np.ndarray:
    """Exact sparse evaluation of native Order-9 global-maximizer inductive cut on a k=7 root."""
    assert not np.all(ind_mask), "Trivial all-V' inductive cut forbidden!"
    arr = ct7["arr"]
    pa = arr["pa"]
    pb = arr["pb"]
    gi = arr["gi"]
    denom = float(ct7["denom"])
    u_mask = ~ind_mask
    in_u_a = u_mask[pa]
    in_u_b = u_mask[pb]
    ec = arr["edge_c"].astype(np.float64) / denom
    w_e = np.zeros(len(pa), dtype=np.float64)
    both_u = in_u_a & in_u_b
    cross = in_u_a ^ in_u_b
    w_e[both_u] = p_u[pa[both_u]] * p_u[pb[both_u]] + (1.0 - p_u[pa[both_u]]) * (1.0 - p_u[pb[both_u]])
    w_e[cross] = 0.5
    both_v = (~in_u_a) & (~in_u_b)
    ac = arr["all_c"].astype(np.float64) / denom
    contrib = w_e * ec
    contrib[both_v] += mu0 * ac[both_v]
    out = np.zeros(num_G, dtype=np.float64)
    np.add.at(out, gi, contrib)
    return out - mu0 * ct7["p_sigma"]


def separate_cut7_full(
    ct7: dict, x: np.ndarray, mu0: float, allow_inductive: bool = False
) -> tuple[float, np.ndarray, np.ndarray | None]:
    """Enhanced k=7 separation (2-flip polish + optional 3-state inductive search)."""
    v_loc, p_loc = separate_cut7(ct7, x, mu0=mu0)
    P = ct7["P"]
    ps = float(np.dot(ct7["p_sigma"], x))
    if ps <= 1e-11:
        return 0.0, np.full(P, 0.5), None

    arr = ct7["arr"]
    ec = arr["edge_c"]
    nz = ec != 0
    E = np.zeros((P, P), dtype=np.float64)
    if np.any(nz):
        w = (ec[nz].astype(np.float64) / float(ct7["denom"])) * x[arr["gi"][nz]]
        np.add.at(E, (arr["pa"][nz], arr["pb"][nz]), w)
    E = 0.5 * (E + E.T)

    if P <= 45:
        def eval_b(bits: np.ndarray) -> tuple[float, float]:
            p = bits.copy()
            p[0] = 0.0
            e00 = E[0, 0]
            e0A = float(np.dot(E[0, 1:], p[1:]))
            e0B = float(np.dot(E[0, 1:], 1.0 - p[1:]))
            p0 = (
                round(float(np.clip(0.5 + (e0B - e0A) / (2.0 * e00), 0.0, 1.0)) * 1000.0) / 1000.0
                if e00 > 1e-14
                else (0.0 if e0A >= e0B else 1.0)
            )
            p[0] = p0
            m = np.outer(p, p) + np.outer(1.0 - p, 1.0 - p)
            return float(np.sum(m * E)) - mu0 * ps, p0

        b = p_loc.copy()
        b[0] = 0.0
        cv, cp0 = v_loc, p_loc[0]
        for i in range(1, P):
            for j in range(i + 1, P):
                b[i] = 1.0 - b[i]
                b[j] = 1.0 - b[j]
                v, p0 = eval_b(b)
                if v < cv - 1e-12:
                    cv, cp0 = v, p0
                else:
                    b[i] = 1.0 - b[i]
                    b[j] = 1.0 - b[j]
        b[0] = cp0
        v_loc, p_loc = cv, b

    best_v, best_p, best_ind = v_loc, p_loc, None

    if allow_inductive:
        A = np.zeros((P, P), dtype=np.float64)
        wa = (arr["all_c"].astype(np.float64) / float(ct7["denom"])) * x[arr["gi"]]
        np.add.at(A, (arr["pa"], arr["pb"]), wa)
        A = 0.5 * (A + A.T)

        def eval_st(st: np.ndarray) -> float:
            if np.all(st == 2):
                return 1e9
            is_A = (st == 1).astype(np.float64)
            is_B = (st == 0).astype(np.float64)
            is_I = (st == 2).astype(np.float64)
            is_U = 1.0 - is_I
            return float(is_A @ E @ is_A + is_B @ E @ is_B + is_U @ E @ is_I + mu0 * (is_I @ A @ is_I)) - mu0 * ps

        st0 = p_loc.round().astype(np.int32)
        st0[0] = 2
        st1 = np.ones(P, dtype=np.int32)
        st1[0] = 2
        starts = [st0, st1]
        rng = np.random.default_rng(91000 + ct7["ti"])
        for _ in range(10):
            s = rng.integers(0, 3, size=P, dtype=np.int32)
            s[0] = 2
            starts.append(s)
        for st in starts:
            cv = eval_st(st)
            improved = True
            while improved:
                improved = False
                for j in range(P):
                    old = st[j]
                    bs = old
                    for cand in (0, 1, 2):
                        if cand == old:
                            continue
                        st[j] = cand
                        v = eval_st(st)
                        if v < cv - 1e-12:
                            cv = v
                            bs = cand
                            improved = True
                    st[j] = bs
            if cv < best_v - 1e-12:
                best_v = cv
                best_ind = (st == 2).copy()
                best_p = (st == 1).astype(np.float64)

    return best_v, best_p, best_ind


class FullOrder9Solver:
    def __init__(self, cache_dir: Path | None = None):
        t0 = time.time()
        self.cache_dir = get_cache_dir(cache_dir)
        self.body_path = self.cache_dir / "o9_sparse_sos_body.dat-s"
        self.meta_path = self.cache_dir / "o9_sparse_sos_meta.pkl"
        self.suite_path = self.cache_dir / "o9_suite23.pkl"

        self.d9 = load_order9_bin(str(self.cache_dir / "order9_exact.bin"))
        self.d8 = load_exact_bin(str(self.cache_dir / "order8_exact.bin"))
        self.n9 = self.d9["num_G"]
        self.Pi98 = self.d9["Pi98"]
        with self.suite_path.open("rb") as f:
            self.suite23 = pickle.load(f)
        with self.meta_path.open("rb") as f:
            self.block_meta = pickle.load(f)
        self.w_c5 = [it for it in self.suite23 if it["name"] == "W_C5_balanced"][0]
        self.n_sos = len(self.block_meta)

        self.e_pH7 = []
        for ct7 in self.d9["cut7"]:
            arr = ct7["arr"]
            ec = arr["edge_c"]
            nz = ec != 0
            vec = np.zeros(self.n9, dtype=np.float64)
            if np.any(nz):
                np.add.at(vec, arr["gi"][nz], ec[nz].astype(np.float64) / float(ct7["denom"]))
            self.e_pH7.append(vec)
        assert np.max(np.abs(sum(self.e_pH7) - self.d9["d_edge"])) < 1e-12
        for it in self.suite23:
            assert abs(float(np.dot(it["q"], self.d9["d_edge"])) - float(it["d_edge"])) < 1e-11
        print(
            f"[FullOrder9Solver] Ready in {time.time()-t0:.2f}s: "
            f"{self.n9} states, {self.n_sos} Wedderburn SOS blocks (max_d={max(b['d'] for b in self.block_meta)}), "
            f"{len(self.suite23)} concrete graphons verified!",
            flush=True,
        )

    def build_native_band_lifts(self, a: float, b: float) -> list[tuple[str, np.ndarray]]:
        ones = np.ones(self.n9, dtype=np.float64)
        rows = []
        if a > 0:
            rows.append((f"d-{a}", self.d9["d_edge"] - a * ones))
        if b < 1:
            rows.append((f"{b}-d", b * ones - self.d9["d_edge"]))
        for ti, ct7 in enumerate(self.d9["cut7"]):
            pH = ct7["p_sigma"]
            eH = self.e_pH7[ti]
            if a > 0:
                rows.append((f"(d-{a})*H7_{ti}", eH - a * pH))
            if b < 1:
                rows.append((f"({b}-d)*H7_{ti}", b * pH - eH))
        for nm, r8 in build_band_lifts_fast(self.d8, a, b):
            if ")(" in nm:
                rows.append((f"L8_{nm}", r8 @ self.Pi98))
        for it in self.suite23:
            de = float(it["d_edge"])
            if a - 1e-12 <= de <= b + 1e-12:
                for nm, r in rows:
                    assert float(np.dot(r, it["q"])) >= -1e-11, f"Band lift {nm} violated {it['name']}!"
        return rows

    def build_initial_cut_bank(self) -> list[tuple]:
        bank = []
        ct0 = self.d8["cut_tensors"][0][0]
        f0 = eval_local_cut_vec(ct0, np.array([0.5])) @ self.Pi98
        bank.append(("k0_rand", ("L8", 0, 0), "L8", ct0, np.array([0.5]), None, f0, np.ones(self.n9), 1.0))
        ct1 = self.d8["cut_tensors"][1][0]
        for p0 in (0.0, 0.2, 0.35, 0.5):
            p = np.array([p0, 1.0])
            f1 = eval_local_cut_vec(ct1, p) @ self.Pi98
            bank.append((f"k1_{p0}", ("L8", 1, 0), "L8", ct1, p, None, f1, np.ones(self.n9), 1.0))
        for k in range(2, 7):
            for ti, ct8 in enumerate(self.d8["cut_tensors"][k]):
                P = len(ct8["profiles"])
                sc = min(5.0, 1.0 / max(1e-4, float(np.mean(ct8["p_sigma"]))))
                ps9 = ct8["p_sigma"] @ self.Pi98
                for p0 in (0.0, 0.5):
                    p1 = np.ones(P)
                    p1[0] = p0
                    bank.append((f"L8_k{k}_{ti}_allN_{p0}", ("L8", k, ti), "L8", ct8, p1, None, eval_local_cut_vec(ct8, p1) @ self.Pi98, ps9, sc))
                    p2 = np.array([float(m.bit_count() % 2) for m in ct8["profiles"]])
                    p2[0] = p0
                    bank.append((f"L8_k{k}_{ti}_par_{p0}", ("L8", k, ti), "L8", ct8, p2, None, eval_local_cut_vec(ct8, p2) @ self.Pi98, ps9, sc))
        for nm, ct8, p in build_bcl_special_k6_cuts(self.d8):
            sc = min(5.0, 1.0 / max(1e-4, float(np.mean(ct8["p_sigma"]))))
            ps9 = ct8["p_sigma"] @ self.Pi98
            bank.append((nm, ("L8", 6, ct8["t_idx"]), "L8", ct8, p, None, eval_local_cut_vec(ct8, p) @ self.Pi98, ps9, sc))
        for ct7 in self.d9["cut7"]:
            P = ct7["P"]
            ti = ct7["ti"]
            sc = min(5.0, 1.0 / max(1e-4, float(np.mean(ct7["p_sigma"]))))
            ps9 = ct7["p_sigma"]
            for mode in ("allN", "par", "v0"):
                if mode == "allN":
                    p = np.ones(P)
                elif mode == "par":
                    p = np.array([float(m.bit_count() % 2) for m in ct7["profiles"]])
                else:
                    p = np.array([float(m & 1) for m in ct7["profiles"]])
                p[0] = 0.0
                f9 = eval_cut7_vec(ct7, p, self.n9)
                bank.append((f"k7_{ti}_{mode}", ("k7", ti), "k7", ct7, p, None, f9, ps9, sc))

        for entry in bank:
            nm, _, _, _, _, _, f9, ps9, _ = entry
            for it in self.suite23:
                fv = float(np.dot(f9, it["q"]))
                rhs = float(it["d_mono"]) * float(np.dot(ps9, it["q"]))
                assert fv >= rhs - 1e-11, f"Seed {nm} violated {it['name']}: {fv} < {rhs}"
        return bank

    def solve_csdp_full9(
        self,
        static_rows: list[tuple[str, np.ndarray]],
        cut_rows: list[tuple[str, np.ndarray]],
        tol: float = 1e-7,
        maxiter: int = 100,
    ) -> dict:
        n9 = self.n9
        nS = len(static_rows)
        nC = len(cut_rows)
        D_diag = n9 + nS + nC
        n_sos = self.n_sos
        n_blocks = n_sos + 1
        m = n9

        with tempfile.TemporaryDirectory(prefix="csdp9f_") as tmpd:
            prob_p = os.path.join(tmpd, "prob.dat-s")
            sol_p = os.path.join(tmpd, "sol.out")
            with open(os.path.join(tmpd, "param.csdp"), "w") as pf:
                pf.write(
                    f"axtol={tol}\natytol={tol}\nobjtol={tol}\n"
                    f"pinftol=1.0e8\ndinftol=1.0e8\nmaxiter={maxiter}\n"
                    "minstepfrac=0.90\nmaxstepfrac=0.97\n"
                    "minstepp=1.0e-8\nminstepd=1.0e-8\n"
                    "usexzgap=1\ntweakgap=0\naffine=0\nprintlevel=0\n"
                )
            with open(prob_p, "wb") as fout:
                hdr = (
                    f"{m}\n{n_blocks}\n"
                    + " ".join([str(b["d"]) for b in self.block_meta] + [str(-D_diag)])
                    + "\n"
                    + " ".join(["0"] * (n9 - 1) + ["-1"])
                    + "\n"
                )
                fout.write(hdr.encode("ascii"))
                with self.body_path.open("rb") as fbody:
                    shutil.copyfileobj(fbody, fout, length=16 * 1024 * 1024)
                db = n_blocks
                dlines = [f"0 {db} 1 1 -1\n"]
                for g in range(1, n9):
                    dlines.append(f"{g} {db} 1 1 -1\n")
                    dlines.append(f"{g} {db} {g+1} {g+1} 1\n")
                off_s = n9 + 1
                for j, (_, row) in enumerate(static_rows):
                    pi = off_s + j
                    r0 = float(row[0])
                    if abs(r0) > 1e-13:
                        dlines.append(f"0 {db} {pi} {pi} {-r0:.15g}\n")
                    diff = row[1:] - r0
                    for g0 in np.flatnonzero(np.abs(diff) > 1e-13):
                        dlines.append(f"{g0+1} {db} {pi} {pi} {diff[g0]:.15g}\n")
                off_c = n9 + nS + 1
                for i, (_, row) in enumerate(cut_rows):
                    pi = off_c + i
                    r0 = float(row[0])
                    if abs(r0) > 1e-13:
                        dlines.append(f"0 {db} {pi} {pi} {-r0:.15g}\n")
                    diff = row[1:] - r0
                    for g0 in np.flatnonzero(np.abs(diff) > 1e-13):
                        dlines.append(f"{g0+1} {db} {pi} {pi} {diff[g0]:.15g}\n")
                    dlines.append(f"{m} {db} {pi} {pi} -1\n")
                fout.write("".join(dlines).encode("ascii"))

            t_csdp = time.time()
            env_c = dict(os.environ)
            env_c["OPENBLAS_NUM_THREADS"] = "1"
            env_c["OMP_NUM_THREADS"] = "1"
            proc = subprocess.run(["csdp", prob_p, sol_p], cwd=tmpd, env=env_c, capture_output=True, text=True)
            dt_csdp = time.time() - t_csdp
            rc = proc.returncode
            if not os.path.exists(sol_p):
                return {"status": rc, "gamma": 0.0, "x": None, "certified": False, "cert_max": 1e9, "dt_csdp": dt_csdp}

            with open(sol_p, "r") as sf:
                y = np.array([float(v) for v in sf.readline().strip().split()], dtype=np.float64)
                assert len(y) == m
                x = np.zeros(n9, dtype=np.float64)
                x[1:] = y[: n9 - 1]
                x[0] = 1.0 - float(x[1:].sum())
                gamma = float(y[n9 - 1])

                Q_list = [np.zeros((b["d"], b["d"]), dtype=np.float64) for b in self.block_meta]
                diag_X = np.zeros(D_diag, dtype=np.float64)
                for line in sf:
                    parts = line.split()
                    if len(parts) < 5 or int(parts[0]) != 2:
                        continue
                    bid = int(parts[1])
                    ii = int(parts[2]) - 1
                    jj = int(parts[3]) - 1
                    val = float(parts[4])
                    if bid <= n_sos:
                        Q = Q_list[bid - 1]
                        Q[ii, jj] = val
                        Q[jj, ii] = val
                    elif bid == n_blocks:
                        diag_X[ii] = val

        lam_dual = np.maximum(0.0, diag_X[n9 : n9 + nS])
        w_dual = np.maximum(0.0, diag_X[n9 + nS : n9 + nS + nC])
        w_sum = float(w_dual.sum())

        lhs = np.zeros(n9, dtype=np.float64)
        if nC > 0 and w_sum > 0:
            L_mat = np.vstack([r for _, r in cut_rows])
            lhs += w_dual @ L_mat
        if nS > 0:
            B_mat = np.vstack([r for _, r in static_rows])
            lhs += lam_dual @ B_mat

        min_q_eig = 0.0
        for comp, Q in zip(self.block_meta, Q_list):
            Q = 0.5 * (Q + Q.T)
            ev, evec = np.linalg.eigh(Q)
            min_q_eig = min(min_q_eig, float(ev.min()))
            Q_psd = (evec * np.maximum(0.0, ev)) @ evec.T
            ii = comp["i"]
            jj = comp["j"]
            gi = comp["gi"]
            val = comp["val"]
            mult = np.where(ii == jj, 1.0, 2.0)
            np.add.at(lhs, gi, mult * Q_psd[ii, jj] * val)

        cert_max = float(lhs.max()) if w_sum > 0.5 else 1e9
        certified = (w_sum > 0.5) and (cert_max < -1e-7)

        x_clean = np.maximum(0.0, x)
        if x_clean.sum() > 0:
            x_clean /= x_clean.sum()

        return {
            "status": rc,
            "gamma": gamma,
            "x": x_clean,
            "certified": certified,
            "cert_max": cert_max,
            "w_sum": w_sum,
            "min_q_eig": min_q_eig,
            "dt_csdp": dt_csdp,
            "lhs": lhs,
            "w_dual": w_dual if certified else None,
            "lam_dual": lam_dual if certified else None,
            "Q_list": Q_list if certified else None,
        }

    def solve_per_root(
        self,
        mu0: float,
        band: tuple[float, float] | None,
        cut_bank: list,
        use_ind: bool = False,
        use_deg: bool = False,
        max_rounds: int = 6,
        label: str = "",
        verbose: bool = True,
    ) -> dict:
        static_rows = self.build_native_band_lifts(band[0], band[1]) if band is not None else []
        if use_deg:
            deg8 = build_pointwise_degree_lifts_fast(self.d8, 2.0 * mu0, 1.0 - math.sqrt(2.0 * mu0))
            static_rows.extend([(f"L8_{nm}", r @ self.Pi98) for nm, r in deg8])

        last_res = None
        history: list[dict] = []
        for rnd in range(max_rounds):
            cut_rows = []
            row_meta = []
            for entry in cut_bank:
                nm, rkey, kind, ct_obj, p_vec, ind_m, f9_cached, ps9, sc = entry
                if ind_m is not None and not use_ind:
                    continue
                raw = f9_cached - mu0 * ps9 if ind_m is None else eval_inductive_cut7_vec(ct_obj, ind_m, p_vec, mu0, self.n9)
                cut_rows.append((nm, raw * sc))
                row_meta.append((rkey, raw))

            res = self.solve_csdp_full9(static_rows, cut_rows)
            res["numerical_pass"] = res["certified"]
            last_res = res
            de_x = float(np.dot(self.d9["d_edge"], res["x"])) if res["x"] is not None else -1.0
            rnd_rec = {
                "round": rnd,
                "cuts": len(cut_rows),
                "rc": int(res["status"]),
                "gamma": float(res["gamma"]),
                "cert_max": float(res["cert_max"]),
                "min_q_eig": float(res["min_q_eig"]),
                "numerical_pass": bool(res["certified"]),
                "d_edge": de_x,
                "dt_csdp": float(res["dt_csdp"]),
                "added_cuts": 0,
                "min_k7_d2": None,
            }
            history.append(rnd_rec)
            if verbose:
                print(
                    f"  [{label} D2={0.5*mu0:.5f} rnd {rnd}] cuts={len(cut_rows):4d} rc={res['status']} "
                    f"gamma={res['gamma']:+.7f} cert_max={res['cert_max']:+.2e} minQ={res['min_q_eig']:+.1e} "
                    f"NUM_PASS={res['certified']} d_edge={de_x:.5f} ({res['dt_csdp']:.1f}s)",
                    flush=True,
                )
            if res["certified"]:
                if mu0 <= 0.08 + 1e-12 and (band is None or (band[0] <= 0.40 <= band[1])):
                    raise AssertionError(f"BUG: numerical pass at mu0={mu0} on band {band} containing W_C5!")
                for it in self.suite23:
                    if band is None or (band[0] - 1e-12 <= float(it["d_edge"]) <= band[1] + 1e-12):
                        if not use_ind and not use_deg:
                            assert 0.5 * mu0 >= float(it["D2"]) - 1e-9
                res["history"] = history
                return res
            if res["x"] is None:
                break

            x_cur = res["x"]
            best_exist: dict[tuple, float] = {}
            for rkey, raw in row_meta:
                v = float(np.dot(raw, x_cur))
                if rkey not in best_exist or v < best_exist[rkey]:
                    best_exist[rkey] = v

            added = 0
            min_k7_d2 = 1.0
            for ct7 in self.d9["cut7"]:
                ti = ct7["ti"]
                ps = float(np.dot(ct7["p_sigma"], x_cur))
                if ps < 1e-8:
                    continue
                v_val, bp, bi = separate_cut7_full(ct7, x_cur, mu0=mu0, allow_inductive=use_ind)
                if bi is None:
                    d2_est = 0.5 * (mu0 + v_val / ps)
                    if d2_est < min_k7_d2:
                        min_k7_d2 = d2_est
                if v_val < best_exist.get(("k7", ti), 1e9) - 2e-5 * ps:
                    sc = min(5.0, 1.0 / max(1e-4, float(np.mean(ct7["p_sigma"]))))
                    if bi is None:
                        f9 = eval_cut7_vec(ct7, bp, self.n9)
                        for it in self.suite23:
                            assert float(np.dot(f9, it["q"])) >= float(it["d_mono"]) * float(np.dot(ct7["p_sigma"], it["q"])) - 1e-11
                        cut_bank.append((f"pr9_k7_{ti}_{len(cut_bank)}", ("k7", ti), "k7", ct7, bp, None, f9, ct7["p_sigma"], sc))
                    else:
                        if mu0 <= 0.08 + 1e-12:
                            assert float(np.dot(eval_inductive_cut7_vec(ct7, bi, bp, mu0, self.n9), self.w_c5["q"])) >= -1e-11
                        cut_bank.append((f"pr9_k7ind_{ti}_{len(cut_bank)}", ("k7", ti), "k7", ct7, bp, bi, None, ct7["p_sigma"], sc))
                    added += 1

            x8_cur = self.Pi98 @ x_cur
            for k in range(1, 7):
                for ti, ct8 in enumerate(self.d8["cut_tensors"][k]):
                    ps = float(np.dot(ct8["p_sigma"], x8_cur))
                    if ps < 1e-7:
                        continue
                    v_val, bp, _ = separate_best_local_cut(ct8, x8_cur, mu0, allow_inductive=False)
                    if v_val < best_exist.get(("L8", k, ti), 1e9) - 2e-5 * ps:
                        f9 = eval_local_cut_vec(ct8, bp) @ self.Pi98
                        ps9 = ct8["p_sigma"] @ self.Pi98
                        for it in self.suite23:
                            assert float(np.dot(f9, it["q"])) >= float(it["d_mono"]) * float(np.dot(ps9, it["q"])) - 1e-11
                        sc = min(5.0, 1.0 / max(1e-4, float(np.mean(ct8["p_sigma"]))))
                        cut_bank.append((f"pr9_L8_k{k}_{ti}_{len(cut_bank)}", ("L8", k, ti), "L8", ct8, bp, None, f9, ps9, sc))
                        added += 1

            rnd_rec["added_cuts"] = added
            rnd_rec["min_k7_d2"] = float(min_k7_d2)
            if verbose:
                print(f"    per-root sep added {added} cuts (min k=7 D2 on x_cur = {min_k7_d2:.6f})", flush=True)
            if added == 0:
                break
        if last_res is not None:
            last_res["history"] = history
        return last_res
