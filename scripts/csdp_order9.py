"""
Clean-Room Order-9 Flag Algebra Binary Loader & k=7 Root Cut Separator (|G_9| = 1,897).
"""

from __future__ import annotations

import struct
import time
import numpy as np


def load_order9_bin(path: str) -> dict:
    t0 = time.time()
    with open(path, "rb") as f:
        data = f.read()
    pos = 0

    def ri32() -> int:
        nonlocal pos
        v = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        return v

    def ri64() -> int:
        nonlocal pos
        v = struct.unpack_from("<q", data, pos)[0]
        pos += 8
        return v

    N = ri32()
    n9 = ri32()
    n8 = ri32()
    assert N == 9 and n9 == 1897 and n8 == 410
    graphs = []
    for _ in range(n9):
        adj = list(struct.unpack_from("<9i", data, pos))
        pos += 36
        graphs.append((9, adj))
    edge_cnts = [sum(int(a).bit_count() for a in adj) // 2 for _, adj in graphs]
    d_edge = np.array([2.0 * e / 72.0 for e in edge_cnts], dtype=np.float64)

    n_pi = ri64()
    dt_pi = np.dtype([("g8", "<i4"), ("g9", "<i4"), ("cnt", "<i4")], align=False)
    pi_arr = np.frombuffer(data, dtype=dt_pi, count=n_pi, offset=pos)
    pos += 12 * n_pi
    Pi98 = np.zeros((n8, n9), dtype=np.float64)
    Pi98[pi_arr["g8"], pi_arr["g9"]] = pi_arr["cnt"].astype(np.float64) / 9.0
    assert np.max(np.abs(Pi98.sum(axis=0) - 1.0)) < 1e-14

    n7 = ri32()
    cut7 = []
    dt_c7 = np.dtype(
        [("pa", "<i4"), ("pb", "<i4"), ("gi", "<i4"), ("all_c", "<i8"), ("edge_c", "<i8")],
        align=False,
    )
    for ti in range(n7):
        P = ri32()
        profiles = list(struct.unpack_from(f"<{P}i", data, pos))
        pos += 4 * P
        aut_sz = ri32()
        aut_pperm = []
        for _ in range(aut_sz):
            pp = list(struct.unpack_from(f"<{P}i", data, pos))
            pos += 4 * P
            aut_pperm.append(pp)
        denom = ri64()
        p_sig_num = np.frombuffer(data, dtype=np.int64, count=n9, offset=pos).copy()
        pos += 8 * n9
        nnz = ri64()
        arr = np.frombuffer(data, dtype=dt_c7, count=nnz, offset=pos).copy()
        pos += 28 * nnz
        cut7.append(
            {
                "ti": ti,
                "P": P,
                "profiles": profiles,
                "aut_pperm": aut_pperm,
                "denom": denom,
                "p_sigma": p_sig_num.astype(np.float64) / float(denom),
                "arr": arr,
            }
        )

    nf1 = ri32()
    denom_s1 = ri64()
    nnz_s1 = ri64()
    dt_s1 = np.dtype([("f1", "<i4"), ("f2", "<i4"), ("gi", "<i4"), ("cnt", "<i8")], align=False)
    s1_arr = np.frombuffer(data, dtype=dt_s1, count=nnz_s1, offset=pos).copy()
    pos += 20 * nnz_s1
    assert pos == len(data)

    M_s1 = np.zeros((nf1, nf1, n9), dtype=np.float64)
    vals = s1_arr["cnt"].astype(np.float64) / float(denom_s1)
    M_s1[s1_arr["f1"], s1_arr["f2"], s1_arr["gi"]] = vals
    M_s1[s1_arr["f2"], s1_arr["f1"], s1_arr["gi"]] = vals

    print(
        f"[load_order9] Loaded N=9 (1897 graphs, 107 k=7 cut+SOS types, SOS k=1 nf={nf1}) "
        f"in {time.time()-t0:.2f}s"
    )
    return {
        "N": 9,
        "num_G": n9,
        "graphs": graphs,
        "d_edge": d_edge,
        "Pi98": Pi98,
        "cut7": cut7,
        "M_s1": M_s1,
    }


def eval_cut7_vec(ct: dict, p: np.ndarray, num_G: int) -> np.ndarray:
    """Fast sparse evaluation of [[f_{sigma, p}]]_sigma on G_9."""
    arr = ct["arr"]
    pa = arr["pa"]
    pb = arr["pb"]
    ec = arr["edge_c"]
    nz = ec != 0
    if not np.any(nz):
        return np.zeros(num_G, dtype=np.float64)
    pa = pa[nz]
    pb = pb[nz]
    ec = ec[nz].astype(np.float64) / float(ct["denom"])
    gi = arr["gi"][nz]
    w = p[pa] * p[pb] + (1.0 - p[pa]) * (1.0 - p[pb])
    out = np.zeros(num_G, dtype=np.float64)
    np.add.at(out, gi, w * ec)
    return out


def separate_cut7(ct: dict, x: np.ndarray, mu0: float) -> tuple[float, np.ndarray]:
    """Fast sparse separation over local cuts p in [0, 1]^P for a k=7 root sigma."""
    P = ct["P"]
    ps = float(np.dot(ct["p_sigma"], x))
    if ps <= 1e-11:
        return 0.0, np.full(P, 0.5)
    arr = ct["arr"]
    ec = arr["edge_c"]
    nz = ec != 0
    E = np.zeros((P, P), dtype=np.float64)
    if np.any(nz):
        w = (ec[nz].astype(np.float64) / float(ct["denom"])) * x[arr["gi"][nz]]
        np.add.at(E, (arr["pa"][nz], arr["pb"][nz]), w)
    E = 0.5 * (E + E.T)

    def opt_p0(bits: np.ndarray) -> tuple[float, float]:
        p = bits.copy()
        p[0] = 0.0
        e00 = E[0, 0]
        e0A = float(np.dot(E[0, 1:], p[1:]))
        e0B = float(np.dot(E[0, 1:], 1.0 - p[1:]))
        if e00 > 1e-14:
            p0 = round(float(np.clip(0.5 + (e0B - e0A) / (2.0 * e00), 0.0, 1.0)) * 1000.0) / 1000.0
        else:
            p0 = 0.0 if e0A >= e0B else 1.0
        p[0] = p0
        m = np.outer(p, p) + np.outer(1.0 - p, 1.0 - p)
        return float(np.sum(m * E)) - mu0 * ps, p0

    rng = np.random.default_rng(7000 + ct["ti"])
    starts = []
    if P > 2:
        _, evecs = np.linalg.eigh(E[1:, 1:])
        for col in range(min(3, P - 1)):
            b = np.zeros(P)
            b[1:] = (evecs[:, col] >= 0).astype(np.float64)
            starts.append(b)
    starts.append(np.ones(P))
    starts.append(np.array([float(m.bit_count() % 2) for m in ct["profiles"]]))
    for bit in range(7):
        starts.append(np.array([float((m >> bit) & 1) for m in ct["profiles"]]))
    for _ in range(30):
        b = np.zeros(P)
        b[1:] = rng.integers(0, 2, size=P - 1).astype(np.float64)
        starts.append(b)

    best_v = 1e9
    best_p = np.full(P, 0.5)
    for bits in starts:
        cv, cp0 = opt_p0(bits)
        improved = True
        while improved:
            improved = False
            for j in range(1, P):
                bits[j] = 1.0 - bits[j]
                v, p0 = opt_p0(bits)
                if v < cv - 1e-12:
                    cv, cp0 = v, p0
                    improved = True
                else:
                    bits[j] = 1.0 - bits[j]
        if cv < best_v:
            best_v = cv
            best_p = bits.copy()
            best_p[0] = cp0
    return best_v, best_p
