#!/usr/bin/env python3
"""
Reproducible Full Order-9 Flag Algebra Numerical Benchmark Driver for Erdos Problem #23.

Note: Order-9 CSDP runs provide numerical floating-point SDP evidence (using float64
eigenvalue projection in the orbit-local Wedderburn basis and residual threshold
max_G(LHS) < -1e-7), NOT exact rational two-sided proofs. For zero-float exact rational
proofs, see Order-7 certificates verified by `scripts/verify_order7_rational_certs.py`.

Modes:
  --prep-only     Compile C++ exact builders, compute 23 concrete graphons at Order 9,
                  run 53x orbit-local sparse Wedderburn reduction (443 PSD blocks,
                  2,135,508 nonzeros, 68.0 MB), and verify PSD on all 23 graphons (~55s).
  --global-cert   Run --prep-only if needed, then run the Full Order-9 numerical CSDP
                  global check at D2 <= 0.043645 (approx n^2/22.912 edges) with per-root
                  k=1..7 separation (~20-70 min depending on CPU/BLAS).
  --target D2     Run Full Order-9 global (or --band A B) numerical CSDP check at custom D2.
  --log-json PATH Write full environment provenance, initial cut bank size, and per-round
                  cut/residual trajectory to JSON for reproducibility.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np
import scipy

from prep_order9_sparse import build_order9_sparse_wedderburn, get_cache_dir
from full_order9_solver import FullOrder9Solver


def collect_provenance() -> dict:
    csdp_bin = shutil.which("csdp")
    csdp_banner = None
    if csdp_bin:
        try:
            proc = subprocess.run([csdp_bin], capture_output=True, text=True, timeout=5)
            lines = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
            csdp_banner = lines[0] if lines else None
        except Exception:
            csdp_banner = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "csdp_bin": csdp_bin,
        "csdp_banner": csdp_banner,
        "csdp_params": {"tol": 1e-7, "maxiter": 100, "openblas_threads": 1, "omp_threads": 1},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible Full Order-9 Flag Algebra Numerical Benchmark (Erdos #23)")
    ap.add_argument("--prep-only", action="store_true", help="Build exact C++ tables + 53x Wedderburn reduction + 23-graphon PSD checks")
    ap.add_argument("--global-cert", action="store_true", help="Run Full Order-9 numerical CSDP global check at D2 <= 0.043645 (approx n^2/22.912 edges)")
    ap.add_argument("--target", type=float, default=None, help="Custom target D2 threshold (dimensionless, i.e., edges/n^2)")
    ap.add_argument("--band", type=float, nargs=2, default=None, metavar=("A", "B"), help="Optional edge-density band [A, B]")
    ap.add_argument("--inductive", action="store_true", help="Enable native Order-9 global-maximizer inductive cuts + degree bounds")
    ap.add_argument("--max-rounds", type=int, default=5, help="Max per-root cutting-plane rounds (default: 5)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Directory for compiled C++ binaries & SDPA cache")
    ap.add_argument("--log-json", type=Path, default=None, help="Optional path to save run provenance and round-by-round trajectory as JSON")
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
    initial_cut_count = len(cut_bank)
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
        f"\n[NUMERICAL SDP RESULT] target D2 <= {d2_target:.6f} (approx n^2/{1.0/d2_target:.3f} edges) | "
        f"band={band} | initial_cuts={initial_cut_count} | final_cuts={len(cut_bank)} | "
        f"numerical_pass={res['certified']} (float64 residual check, not exact rational) | "
        f"gamma={res['gamma']:+.7f} | cert_max={res['cert_max']:+.2e} | min_q_eig={res['min_q_eig']:+.1e}"
    )

    if args.log_json is not None:
        log_payload = {
            "provenance": collect_provenance(),
            "target_D2": d2_target,
            "band": list(band) if band is not None else None,
            "inductive": bool(args.inductive),
            "max_rounds": int(args.max_rounds),
            "initial_cut_count": initial_cut_count,
            "final_cut_count": len(cut_bank),
            "numerical_pass": bool(res["certified"]),
            "gamma": float(res["gamma"]),
            "cert_max": float(res["cert_max"]),
            "min_q_eig": float(res["min_q_eig"]),
            "history": res.get("history", []),
        }
        args.log_json.parent.mkdir(parents=True, exist_ok=True)
        args.log_json.write_text(json.dumps(log_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[LOG] Saved run provenance and trajectory to {args.log_json}")


if __name__ == "__main__":
    main()
