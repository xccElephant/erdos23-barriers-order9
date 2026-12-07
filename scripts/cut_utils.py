"""
Pure-NumPy local and global-maximizer inductive cut evaluation and separation utilities
for triangle-free Flag Algebra SDP relaxations of Erdos Problem #23.
(Zero dependency on cvxpy.)
"""

from __future__ import annotations

import numpy as np


def eval_local_cut_vec(ct: dict, p: np.ndarray) -> np.ndarray:
    """Compute exact Flag Algebra vector [[f_{sigma, p}]]_sigma on G_N."""
    m_mat = np.outer(p, p) + np.outer(1.0 - p, 1.0 - p)
    return np.tensordot(m_mat, ct["edge_counts"], axes=([0, 1], [0, 1])) / float(ct["denom"])


def eval_inductive_cut_vec(
    ct: dict, ind_mask: np.ndarray, p_u: np.ndarray, mu0: float
) -> np.ndarray:
    """
    Compute exact Flag Algebra vector for a global-maximizer inductive subset-deletion cut:
      ind_mask: boolean array of length P (True if profile S lies in the inductive block V')
      p_u: array of length P in [0, 1] for profiles in U = ~ind_mask
      Returns LHS - mu0 * p(sigma), nonnegative on any global maximizer W* with d_mono(W*) >= mu0.
    """
    P = len(ind_mask)
    u_mask = ~ind_mask
    m_mat = np.outer(p_u, p_u) + np.outer(1.0 - p_u, 1.0 - p_u)
    w_edge = np.zeros((P, P), dtype=np.float64)
    for s in range(P):
        for t in range(P):
            if u_mask[s] and u_mask[t]:
                w_edge[s, t] = m_mat[s, t]
            elif u_mask[s] != u_mask[t]:
                w_edge[s, t] = 0.5
    w_all = np.outer(ind_mask.astype(np.float64), ind_mask.astype(np.float64)) * mu0
    return (
        np.tensordot(w_edge, ct["edge_counts"], axes=([0, 1], [0, 1]))
        + np.tensordot(w_all, ct["all_counts"], axes=([0, 1], [0, 1]))
    ) / float(ct["denom"]) - mu0 * ct["p_sigma"]


def separate_best_local_cut(
    ct: dict, x: np.ndarray, mu0: float, allow_inductive: bool = False
) -> tuple[float, np.ndarray, np.ndarray | None]:
    """
    Find the most violated local cut p in [0, 1]^P (and optionally inductive subset V')
    for root sigma = ct at candidate moment vector x in Delta^{G_N}.
    """
    P = len(ct["profiles"])
    p_sig_x = float(np.dot(ct["p_sigma"], x))
    if p_sig_x <= 1e-11:
        return 0.0, np.full(P, 0.5), None

    E = np.tensordot(ct["edge_counts"], x, axes=([2], [0])) / float(ct["denom"])
    A = np.tensordot(ct["all_counts"], x, axes=([2], [0])) / float(ct["denom"])
    assert ct["profiles"][0] == 0

    def opt_p0_and_val(bits_nonempty: np.ndarray) -> tuple[float, float]:
        p = bits_nonempty.copy()
        p[0] = 0.0
        e00 = E[0, 0]
        e0A = float(np.dot(E[0, 1:], p[1:]))
        e0B = float(np.dot(E[0, 1:], 1.0 - p[1:]))
        if e00 > 1e-14:
            p0 = float(np.clip(0.5 + (e0B - e0A) / (2.0 * e00), 0.0, 1.0))
        else:
            p0 = 0.0 if e0A >= e0B else 1.0
        p0 = round(p0 * 1000.0) / 1000.0
        p[0] = p0
        m_mat = np.outer(p, p) + np.outer(1.0 - p, 1.0 - p)
        return float(np.sum(m_mat * E)) - mu0 * p_sig_x, p0

    best_val = 1e9
    best_p = np.full(P, 0.5)
    best_ind = None

    if P - 1 <= 10:
        for mask in range(1 << max(0, P - 1)):
            bits = np.zeros(P, dtype=np.float64)
            for j in range(P - 1):
                if (mask >> j) & 1:
                    bits[j + 1] = 1.0
            val, p0 = opt_p0_and_val(bits)
            if val < best_val:
                best_val = val
                best_p = bits.copy()
                best_p[0] = p0
                best_ind = None
    else:
        rng = np.random.default_rng(12345 + ct["k"] * 1000 + ct["t_idx"])
        starts = []
        if P > 2:
            _, evecs = np.linalg.eigh(E[1:, 1:])
            for idx in (0, 1):
                b = np.zeros(P)
                b[1:] = (evecs[:, idx] >= 0).astype(np.float64)
                starts.append(b)
        starts.append(np.ones(P))
        starts.append(np.array([float(ct["profiles"][i].bit_count() % 2) for i in range(P)]))
        for bit in range(ct["k"]):
            starts.append(np.array([float((ct["profiles"][i] >> bit) & 1) for i in range(P)]))
        for _ in range(40):
            b = np.zeros(P)
            b[1:] = rng.integers(0, 2, size=P - 1).astype(np.float64)
            starts.append(b)

        for bits in starts:
            cur_val, cur_p0 = opt_p0_and_val(bits)
            improved = True
            while improved:
                improved = False
                for j in range(1, P):
                    bits[j] = 1.0 - bits[j]
                    v, p0 = opt_p0_and_val(bits)
                    if v < cur_val - 1e-12:
                        cur_val, cur_p0 = v, p0
                        improved = True
                    else:
                        bits[j] = 1.0 - bits[j]
            if cur_val < best_val:
                best_val = cur_val
                best_p = bits.copy()
                best_p[0] = cur_p0
                best_ind = None

    if allow_inductive:
        def eval_state_fast(state: np.ndarray) -> float:
            if np.all(state == 2):
                return 1e9
            is_A = (state == 1).astype(np.float64)
            is_B = (state == 0).astype(np.float64)
            is_I = (state == 2).astype(np.float64)
            is_U = 1.0 - is_I
            return (
                float(is_A @ E @ is_A + is_B @ E @ is_B + is_U @ E @ is_I + mu0 * (is_I @ A @ is_I))
                - mu0 * p_sig_x
            )

        rng = np.random.default_rng(99999 + ct["k"] * 1000 + ct["t_idx"])
        st0 = best_p.round().astype(np.int32)
        st0[0] = 2
        st1 = np.ones(P, dtype=np.int32)
        st1[0] = 2
        st_starts = [st0, st1]
        for _ in range(25):
            st = rng.integers(0, 3, size=P, dtype=np.int32)
            st[0] = 2
            st_starts.append(st)
        for _ in range(15):
            st_starts.append(rng.integers(0, 3, size=P, dtype=np.int32))

        for st in st_starts:
            cur_v = eval_state_fast(st)
            improved = True
            while improved:
                improved = False
                for j in range(P):
                    old_s = st[j]
                    best_s = old_s
                    for cand_s in (0, 1, 2):
                        if cand_s == old_s:
                            continue
                        st[j] = cand_s
                        v = eval_state_fast(st)
                        if v < cur_v - 1e-12:
                            cur_v = v
                            best_s = cand_s
                            improved = True
                    st[j] = best_s
            if cur_v < best_val - 1e-12:
                best_val = cur_v
                best_ind = (st == 2).copy()
                best_p = (st == 1).astype(np.float64)

    return best_val, best_p, best_ind
