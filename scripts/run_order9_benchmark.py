#!/usr/bin/env python3
"""
Reproducible Full Order-9 Flag Algebra Benchmark Driver for Erdos Problem #23.

Modes:
  --prep-only     Compile C++ exact builders, compute 23 concrete graphons at Order 9,
                  run 53x orbit-local sparse Wedderburn reduction (443 PSD blocks,
                  2,135,508 nonzeros, 68.0 MB), and verify PSD on all 23 graphons (~55s).
  --global-cert   Run --prep-only if needed, then certify global D2/n^2 <= 0.043645
                  (n^2/22.912) via CSDP with per-root k=1..7 separation (~20-25 min).
  --target D2     Run Full Order-9 global (or --band A B) CSDP check at custom target D2.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from prep_order9_sparse import build_order9_sparse_wedderburn, get_cache_dir
from full_order9_solver import FullOrder9Solver


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible Full Order-9 Flag Algebra Benchmark (Erdos #23)")
    ap.add_argument("--prep-only", action="store_true", help="Build exact C++ tables + 53x Wedderburn reduction + 23-graphon PSD checks")
    ap.add_argument("--global-cert", action="store_true", help="Certify Full Order-9 global bound D2/n^2 <= 0.043645 (n^2/22.912)")
    ap.add_argument("--target", type=float, default=None, help="Custom target D2/n^2 threshold")
    ap.add_argument("--band", type=float, nargs=2, default=None, metavar=("A", "B"), help="Optional edge-density band [A, B]")
    ap.add_argument("--inductive", action="store_true", help="Enable native Order-9 global-maximizer inductive cuts + degree bounds")
    ap.add_argument("--max-rounds", type=int, default=5, help="Max per-root cutting-plane rounds (default: 5)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Directory for compiled C++ binaries & SDPA cache")
    args = ap.parse_args()

    cdir = get_cache_dir(args.cache_dir)
    if args.prep_only or not (cdir / "o9_sparse_sos_body.dat-s").exists():
        summary = build_order9_sparse_wedderburn(cdir)
        assert summary["num_blocks"] == 443
        assert summary["max_d"] == 133
        assert summary["sum_d2"] == 245470
        assert summary["total_nnz"] == 2135508
        if args.prep_only and not args.global_cert and args.target is None:
            return

    d2_target = args.target if args.target is not None else 0.043645
    band = tuple(args.band) if args.band is not None else None
    solver = FullOrder9Solver(cdir)
    cut_bank = solver.build_initial_cut_bank()
    res = solver.solve_per_root(
        mu0=2.0 * d2_target,
        band=band,
        cut_bank=cut_bank,
        use_ind=args.inductive,
        use_deg=args.inductive,
        max_rounds=args.max_rounds,
        label="O9_BENCHMARK",
        verbose=True,
    )
    print(
        f"\n[RESULT] target D2/n^2 <= {d2_target:.6f} (n^2/{1.0/d2_target:.3f}) | "
        f"band={band} | certified={res['certified']} | gamma={res['gamma']:+.7f} | "
        f"cert_max={res['cert_max']:+.2e} | min_q_eig={res['min_q_eig']:+.1e}"
    )


if __name__ == "__main__":
    main()
