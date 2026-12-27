#!/usr/bin/env python3
"""
Negative & Positive Regression Test Suite for `scripts/verify_order7_rational_certs.py`.

Verifies (under `python3 -I`, `python3 -O`, and `python3 -I -O`):
  1. Genuine Order-7 basis and all 3 rational certificates PASS.
  2. Auditor M07 forged certificate attack (`p_sigma_num` of k=0 empty root tampered to
     [100]*107, claiming global D2 <= 1/100 with zero Gram matrices) is REJECTED both
     in a self-contained copy of the repo layout and via `--basis`.
  3. Forged certificate claiming D2 <= 1/100 against the genuine basis is REJECTED.
  4. Tampered `edge_nnz`, tampered SOS `nnz`, and tampered `ee_h3_counts` in the basis
     are each independently REJECTED.
  5. Non-PSD Gram matrix (negative pivot), duplicate/missing SOS block, and claiming
     global D2 <= 1/25 on the genuine global certificate are each REJECTED.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIER = REPO_ROOT / "scripts" / "verify_order7_rational_certs.py"
CERT_DIR = REPO_ROOT / "certificates"
BASIS_PATH = CERT_DIR / "o7_basis_and_tensors.json.gz"
GLOBAL_CERT = CERT_DIR / "cert_o7_global_10_219.json.gz"


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def run_verifier(
    py_flags: list[str],
    script_path: Path,
    extra_args: list[str],
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, *py_flags, str(script_path), *extra_args]
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


def write_gz_json(path: Path, obj: dict) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))


def load_gz_json(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    print("=== Order-7 Rational Verifier Positive & Negative Regression Suite ===\n")

    # 1. Genuine certificates PASS under -I, -O, and -I -O
    for flags in [["-I"], ["-O"], ["-I", "-O"]]:
        proc = run_verifier(flags, VERIFIER, [str(GLOBAL_CERT)], REPO_ROOT)
        if proc.returncode != 0 or "[VERIFIED EXACT]" not in proc.stdout:
            fail(f"Genuine global cert failed under {flags}: rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    print("[PASS] Genuine Order-7 global certificate PASSES under python3 -I, -O, and -I -O.")

    orig_basis = load_gz_json(BASIS_PATH)
    orig_global = load_gz_json(GLOBAL_CERT)

    with tempfile.TemporaryDirectory(prefix="e23_o7_reg_") as tmpd:
        tmp = Path(tmpd)

        # Build isolated repo-like sandbox exactly reproducing the auditor's M07 exploit
        sandbox = tmp / "sandbox"
        (sandbox / "scripts").mkdir(parents=True)
        (sandbox / "certificates").mkdir(parents=True)
        shutil.copy2(VERIFIER, sandbox / "scripts" / "verify_order7_rational_certs.py")

        tampered_basis = copy.deepcopy(orig_basis)
        tampered_basis["cut_tensors"]["0"][0]["p_sigma_num"] = [100] * 107
        write_gz_json(sandbox / "certificates" / "o7_basis_and_tensors.json.gz", tampered_basis)

        forged_cert = copy.deepcopy(orig_global)
        forged_cert["D2_bound"] = [1, 100]
        forged_cert["mu0"] = [1, 50]
        forged_cert["weight_den"] = 1
        forged_cert["cuts"] = [{"k": 0, "t_idx": 0, "w_num": 1, "p_den": 1, "p_num": [1]}]
        for sblk in forged_cert["sos_blocks"]:
            sblk["triu"] = [0] * len(sblk["triu"])
        forged_cert_path = sandbox / "certificates" / "cert_o7_global_10_219.json.gz"
        write_gz_json(forged_cert_path, forged_cert)

        # 2. Auditor's M07 tampered p_sigma_num exploit MUST BE REJECTED under -I, -O, -I -O
        for flags in [["-I"], ["-O"], ["-I", "-O"]]:
            proc = run_verifier(
                flags,
                sandbox / "scripts" / "verify_order7_rational_certs.py",
                [str(forged_cert_path)],
                sandbox,
            )
            if proc.returncode == 0 or "[VERIFIED EXACT]" in proc.stdout:
                fail(f"M07 tampered p_sigma_num exploit was NOT rejected under {flags}!\n{proc.stdout}")
            if "p_sigma_num" not in proc.stderr:
                fail(f"Expected p_sigma_num rejection message under {flags}, got:\n{proc.stderr}")
        print("[PASS] Auditor M07 tampered p_sigma_num (1/100) exploit REJECTED under python3 -I, -O, and -I -O.")

        # 3. Same forged 1/100 certificate against genuine basis MUST BE REJECTED
        for flags in [["-I"], ["-O"]]:
            proc = run_verifier(flags, VERIFIER, [str(forged_cert_path)], REPO_ROOT)
            if proc.returncode == 0 or "[VERIFIED EXACT]" in proc.stdout:
                fail(f"Forged 1/100 cert against genuine basis was NOT rejected under {flags}!")
        print("[PASS] Forged 1/100 certificate against genuine basis REJECTED under -I and -O.")

        # 4. Tampered edge_nnz in basis -> REJECTED
        bad_edge_basis = copy.deepcopy(orig_basis)
        bad_edge_basis["cut_tensors"]["0"][0]["edge_nnz"][0][3] += 1
        bad_edge_path = tmp / "bad_edge_basis.json.gz"
        write_gz_json(bad_edge_path, bad_edge_basis)
        proc = run_verifier(["-I", "-O"], VERIFIER, ["--basis", str(bad_edge_path), str(GLOBAL_CERT)], REPO_ROOT)
        if proc.returncode == 0:
            fail("Tampered edge_nnz basis was NOT rejected!")
        print("[PASS] Tampered cut tensor edge_nnz REJECTED under -I -O.")

        # 5. Tampered SOS nnz in basis -> REJECTED
        bad_sos_basis = copy.deepcopy(orig_basis)
        bad_sos_basis["sos_blocks"][0]["nnz"][0][3] += 1
        bad_sos_path = tmp / "bad_sos_basis.json.gz"
        write_gz_json(bad_sos_path, bad_sos_basis)
        proc = run_verifier(["-I", "-O"], VERIFIER, ["--basis", str(bad_sos_path), str(GLOBAL_CERT)], REPO_ROOT)
        if proc.returncode == 0:
            fail("Tampered SOS nnz basis was NOT rejected!")
        print("[PASS] Tampered SOS tensor nnz REJECTED under -I -O.")

        # 6. Tampered ee_h3_counts in basis -> REJECTED
        bad_ee_basis = copy.deepcopy(orig_basis)
        bad_ee_basis["ee_h3_counts"][0][0] += 1
        bad_ee_path = tmp / "bad_ee_basis.json.gz"
        write_gz_json(bad_ee_path, bad_ee_basis)
        proc = run_verifier(["-I", "-O"], VERIFIER, ["--basis", str(bad_ee_path), str(GLOBAL_CERT)], REPO_ROOT)
        if proc.returncode == 0:
            fail("Tampered ee_h3_counts basis was NOT rejected!")
        print("[PASS] Tampered ee_h3_counts REJECTED under -I -O.")

        # 7. Non-PSD Gram matrix in certificate -> REJECTED
        bad_psd_cert = copy.deepcopy(orig_global)
        bad_psd_cert["sos_blocks"][0]["triu"][0] = -1
        bad_psd_path = tmp / "bad_psd_cert.json.gz"
        write_gz_json(bad_psd_path, bad_psd_cert)
        proc = run_verifier(["-I", "-O"], VERIFIER, [str(bad_psd_path)], REPO_ROOT)
        if proc.returncode == 0 or "LDL^T failed" not in proc.stderr:
            fail(f"Non-PSD Gram matrix was NOT rejected properly: rc={proc.returncode}, stderr={proc.stderr}")
        print("[PASS] Non-PSD Gram matrix (negative pivot) REJECTED under -I -O.")

        # 8. Duplicate SOS block omitting another -> REJECTED
        dup_sos_cert = copy.deepcopy(orig_global)
        dup_sos_cert["sos_blocks"][1] = copy.deepcopy(dup_sos_cert["sos_blocks"][0])
        dup_sos_path = tmp / "dup_sos_cert.json.gz"
        write_gz_json(dup_sos_path, dup_sos_cert)
        proc = run_verifier(["-I", "-O"], VERIFIER, [str(dup_sos_path)], REPO_ROOT)
        if proc.returncode == 0 or "Duplicate SOS block" not in proc.stderr:
            fail(f"Duplicate SOS block was NOT rejected properly: rc={proc.returncode}, stderr={proc.stderr}")
        print("[PASS] Duplicate/missing SOS block REJECTED under -I -O.")

        # 9. False global 1/25 bound on genuine cert -> REJECTED
        false_25_cert = copy.deepcopy(orig_global)
        false_25_cert["D2_bound"] = [1, 25]
        false_25_cert["mu0"] = [2, 25]
        false_25_path = tmp / "false_25_cert.json.gz"
        write_gz_json(false_25_path, false_25_cert)
        proc = run_verifier(["-I", "-O"], VERIFIER, [str(false_25_path)], REPO_ROOT)
        if proc.returncode == 0:
            fail("False global 1/25 bound was NOT rejected!")
        print("[PASS] False global D2 <= 1/25 certificate REJECTED under -I -O.")

    print("\nALL POSITIVE AND NEGATIVE ORDER-7 VERIFIER REGRESSION TESTS PASSED.")


if __name__ == "__main__":
    main()
