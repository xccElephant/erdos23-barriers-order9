# Mid-Density Structural Barriers and a Reproducible Full Order-9 Flag Algebra Benchmark for Erdős Problem #23

**Author:** Chucheng Xiang (`xcc2020@mail.ustc.edu.cn`, ORCID: [`0009-0000-3310-5528`](https://orcid.org/0009-0000-3310-5528))  
**Zenodo DOI:** [`doi:10.5281/zenodo.24947322`](https://doi.org/10.5281/zenodo.24947322) (Concept DOI: [`10.5281/zenodo.24947321`](https://doi.org/10.5281/zenodo.24947321) · [Zenodo Record `24947322`](https://zenodo.org/records/24947322))  
**Preprint:** [`aiXiv:2612.02564`](https://aixiv.online/abs/2612.02564) · [`hexagon:2612.00911`](https://hexagonmath.org/2612.00911) · [`paper/paper.pdf`](paper/paper.pdf) ([LaTeX source](paper/paper.tex))  
**Repository:** `https://github.com/xccElephant/erdos23-barriers-order9` *(v2.1.0)*

---

## Scope and Honest Positioning

Erdős Problem #23 (1975) conjectures that every triangle-free graph $G$ on $n$ vertices can be made bipartite by deleting at most $n^2/25$ edges, i.e., $D_2(G) := (e(G) - \mathrm{MaxCut}(G))/n^2 \le 1/25 = 0.04$, leaving an unclosed mid-density band $d = 2|E(G)|/n^2 \in (0.2486, 0.3197)$.

- **What this repository does NOT claim:** It does **not** prove $D_2(G) \le 1/25$ (at most $n^2/25$ edges), does **not** close any new positive-measure subinterval of $(0.2486, 0.3197)$, does **not** beat the $D_2(G) \le 1/23.5 \approx 0.042553$ upper bound claimed in Balogh–Clemen–Lidický (EuroComb 2021, `arXiv:2103.14179`)—while noting objectively that BCL 2021 is a 6-page conference extended abstract with no journal version, no published SDP certificates, and an archived code URL (`lidicky.name/pub/maxcut/`) returning HTTP `404`—and does **not** claim an exact two-sided rational proof of the Full Order-9 SDP optimum (the Order-9 floating-point bracket `(0.043536, 0.043645]` is numerical SDP evidence, distinct from the exact rational Order-7 proofs; neither endpoint is rigorously proved).
- **What this repository DOES provide:**
  1. **Six non-Flag-Algebra mid-density barrier theorems** (Theorems 3.1–3.6) ruling out six specific cut rules and analytical estimates on $(0.2486, 0.3197)$: (1) monolithic $N(v)$ / maximum-independent-set cuts, (2) opposite-side edge-neighborhood cuts (extending the Clebsch observation of Norin–Sun, `arXiv:1602.04370`, to completion-independence across all $2^6 = 64$ partitions of $R$), (3) $k$-flip local Max-Cut optimality for every fixed flip radius $k$, (4) spectral and $\mathrm{Aut}(G)$-equivariant Goemans–Williamson hyperplane rounding, (5) Brandt's triangle-free trace-identity spectral ceiling (crediting Brandt 1998 and acknowledging the strictly stronger Flag Algebra bound $q_n(G) \le \frac{15}{94}n$ of Balogh–Clemen–Lidický–Norin–Volec 2023), and (6) $\delta > n/3$ / $\delta > 10n/29$ chromatic classifications and smooth-envelope $1$-vertex or $N(v)$-deletion induction. The single 16-vertex **Clebsch graph** $\mathrm{srg}(16, 5, 0, 2)$ ($d = 5/16 = 0.3125$, exact $D_2 = 1/32$) simultaneously refutes (1), (2), (4), and $k$-flip local search for $k \le 2$ (whereas every $3$-flip-stable cut of the 16-vertex Clebsch graph itself is globally optimal with $8$ edges); its balanced blow-ups $G_{\mathrm{Cl}}[t]$ ($t > k/2$, starting at the 32-vertex blow-up $G_{\mathrm{Cl}}[2]$ for $k = 3$) extend the local-search obstruction to every fixed $k$. In `scripts/verify_barriers.py`, all finite enumerations in Lemma 2.1 and Theorems 3.1–3.3, the rational polynomial checks for Theorem 3.5, and selected rational threshold checks of Theorem 3.6 execute in exact integer/rational arithmetic, while the transcendental/irrational evaluations in Theorems 3.4–3.5 use `float64` arithmetic. As a positive counterpart, we prove existence of a $\{0,1\}$-valued triangle-free global maximizer and derive a **sharpened inductive edge-neighborhood $p(C_4)$ bound** (Theorem 4.2) strictly improving the Erdős–Faudree–Pach–Spencer threshold across $\big(\frac{33-\sqrt{161}}{116}, \frac{33+\sqrt{161}}{116}\big) \approx (0.175098, 0.393867) \supset (0.2486, 0.3197)$, with explicit comparisons to the October 17, 2026 Erdős Problems Research Wiki notes on two-root switching traps and recursive partial cuts.
  2. **Three compact zero-float exact rational Order-7 $LDL^T$ certificates** (`certificates/`, total `101 KB` compressed): global $D_2 < 10/219$ ($\approx n^2/21.9$ edges), lower tail $[1/10, 39/200]$ at $D_2 < 1/25$, and upper tail $[37/100, 79/200]$ at $D_2 < 1/25$, verified in $\approx 1.5$ seconds using only the Python 3 standard library by a first-principles verifier that independently enumerates $\mathcal{G}_0, \dots, \mathcal{G}_5, \mathcal{G}_7$ and reconstructs all 18 SOS tables, 28 cut tensors (including `p_sigma`), and `ee_h3` counts without trusting archived JSON tables (safe under both `python3 -I` and `python3 -O`), backed by a negative regression test suite (`scripts/test_order7_verifier_regression.py`).
  3. **An open, clean-room, reproducible Full Order-9 numerical Flag Algebra benchmark** ($|\mathcal{G}_9| = 1{,}897$ graphs, all 125 SOS types $k \in \{1, 3, 5, 7\}$, all 172 root cut types $k \le 7$), powered by a **53x orbit-local sparse Wedderburn reduction** ($112.3\text{M} \to 2{,}135{,}508$ SDPA nonzeros, $3.69\,\text{GB} \to 68.0\,\text{MB}$, 443 PSD blocks, $\max d = 133$, $\sum d^2 = 245{,}470$, computed in `float64` with $10^{-6}$ clustering tolerance and verified PSD on 23 concrete graphons). In `float64` `CSDP` solves, Full Order-9 passes its numerical dual-residual check at $D_2 \le \mathbf{0.043645}$ ($\approx n^2/22.912$ edges; fresh-start trajectory $586 \to 756 \to 901$ cuts, $\gamma \approx -2.8 \times 10^{-6}$, $\max_G \mathrm{LHS} \approx -2.75 \times 10^{-6}$) while leaving $0.043536$ numerically unclosed ($945$ cuts at round 4, $+1$ cut still added at the default 5-round cap; not a certified lower bound), exposing sharp sublinear diminishing returns across Orders $6 \to 7 \to 8 \to 9$.

---

## 2-Second Zero-Dependency Verification (Python 3 Standard Library Only)

Requires only Python 3 (zero third-party packages; all checks run unconditionally under `-I` and `-O`):

```bash
sha256sum -c SHA256SUMS.txt
python3 -I -O scripts/verify_barriers.py
python3 -I -O scripts/verify_order7_rational_certs.py
python3 -I -O scripts/test_order7_verifier_regression.py
```

**Expected output summary:**
- `verify_barriers.py` (`~0.40s`): `[PASS][EXACT]` on Clebsch invariants, edge-transitivity, exact integer minimal polynomial $(A-5I)(A-I)(A+3I)=0$, exact global $D_2 = 1/32$, all finite enumerations in Theorems 3.1–3.3 (including flipping `{0,4,8}` from 12 to 11, exhaustive $2^{15}$-cut scan showing every 3-flip-stable cut on 16-vertex Clebsch has 8 edges, strict 1/2/3-flip optimality on the 32-vertex blow-up $G_{\mathrm{Cl}}[2]$, cut-preserving isomorphism to the Oct 17, 2026 Clebsch cut, and `Ramsey36_t1` strict 1-flip $13/289 > 1/25$), exact rational convexity/endpoint checks for Theorem 3.5, and selected rational threshold checks for Theorem 3.6; `[PASS][FLOAT64]` / `[PASS][EXACT+FLOAT64]` on the `float64` transcendental/irrational evaluations in Theorems 3.4–3.5, 0 EFPS variance violations across 36 catalog graphs, strict sharpening of the inductive edge-neighborhood $p(C_4)$ bound across $(0.175098, 0.393867) \supset (0.2486, 0.3197)$, and evaluations at $d=0.2486$, $d=1/4$ (showing $G(S^2, 1/2)$ at $p(C_4) \approx 0.024046 < 39/1600 = 0.024375$ lies slightly below the ceiling), $d=0.25005$, and $d=0.28684$.
- `verify_order7_rational_certs.py` (`~1.5s`): `[PASS]` on independent first-principles enumeration of $\mathcal{G}_0, \dots, \mathcal{G}_5, \mathcal{G}_7$ ($107$ graphs) and reconstruction of all $18$ SOS tables, $28$ cut tensors (including `p_sigma_num`), and `ee_h3_counts`, followed by `[VERIFIED EXACT]` on all three rational certificates (`18/18` exact rational `LDL^T` PSD blocks, zero float operations):
  - `cert_o7_global_10_219.json.gz`: `D2 <= 10/219`, `max_G(LHS) = -8.451142e-05 < 0`
  - `cert_o7_lower_tail_1_25.json.gz`: `band = [1/10, 39/200]`, `D2 <= 1/25`, `max_G(LHS) = -2.415530e-04 < 0`
  - `cert_o7_upper_tail_1_25.json.gz`: `band = [37/100, 79/200]`, `D2 <= 1/25`, `max_G(LHS) = -5.957822e-04 < 0`
- `test_order7_verifier_regression.py` (`~15s`): verifies genuine Order-7 certificates PASS under `-I`, `-O`, and `-I -O`, while tampered `p_sigma_num` (`1/100` forged certificate), tampered `edge_nnz` / SOS `nnz` / `ee_h3_counts`, non-PSD Gram matrices, duplicate SOS blocks, and false `D2 <= 1/25` global claims are all REJECTED.

---

## Reproducing the Full Order-9 Flag Algebra Pipeline

Requires `g++` (OpenMP), `nauty-geng`, `csdp` (recommended with OpenBLAS), `numpy`, and `scipy` (on Debian/Ubuntu: `sudo apt-get install g++ nauty coinor-csdp libopenblas0-pthread python3-numpy python3-scipy`):

```bash
# 1. Compile C++ exact builders, compute 23 concrete graphons at Order 9,
#    run 53x orbit-local sparse Wedderburn reduction (443 PSD blocks, 2,135,508 nonzeros,
#    68.0 MB), and verify PSD on all 23 graphons (~60-100s):
python3 scripts/run_order9_benchmark.py --prep-only

# 2. Reproduce Full Order-9 numerical CSDP global check at D2 <= 0.043645 (approx n^2/22.912 edges)
#    with per-root k=1..7 separation and JSON provenance logging (~20-70 min depending on CPU/BLAS):
python3 scripts/run_order9_benchmark.py --global-cert --log-json o9_global_log.json

# 3. Optional: regenerate the 3 exact rational Order-7 certificates from scratch (~10s):
python3 scripts/generate_order7_rational_certs.py
```

---

## Key Verified Benchmarks

### Clean-Room Global Order Scaling

Only Order 7 (`10/219`) carries a zero-float exact rational certificate; Orders 6, 8, and 9 are numerical `float64` `CSDP` dual-residual upper-bound candidates.

| Order $N$ | $|\mathcal{G}_N|$ | SOS Types | Wedderburn $\sum d^2$ | Global $D_2$ UB | Approx. Edges | Marginal $\Delta D_2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | 38 | 10 (`k=0,2,4`) | ~1,100 | `0.046689` (num.) | $\approx n^2/21.418$ | baseline |
| 7 | 107 | 18 (`k=1,3,5`) | 4,139 | `0.045531` (num.); **`10/219` exact $\mathbb{Q}$** | $\approx n^2/21.963$ | `-0.001158` |
| 8 | 410 | 48 (`k=0,2,4,6`) | 37,758 | `0.044344` (num.) | $\approx n^2/22.551$ | `-0.001187` |
| **Full 9** | **1,897** | **125 (`k=1,3,5,7`)** | **245,470** | **`0.043645`** (num.; `0.043536` unclosed) | **$\approx n^2/22.912$** | **`-0.000699`** |

---

## Archive Contents and SHA-256 Checksums

| File | Description | SHA-256 |
| --- | --- | --- |
| `certificates/o7_basis_and_tensors.json.gz` | Exact integer $\mathcal{G}_7$ graphs, 18 SOS tables, 28 cut tensors (`76.3 KB`) | `51a1d65d252088dcd961c76d2280e7b875e4239c260cd4825bb344252570f736` |
| `certificates/cert_o7_global_10_219.json.gz` | Exact rational Order-7 global cert ($D_2 \le 10/219$, `7.8 KB`) | `a8b1d09a5bcbd701572731ff8469445270242b3e1ab8c81ca2a12694f8df1cba` |
| `certificates/cert_o7_lower_tail_1_25.json.gz` | Exact rational Order-7 lower-tail cert ($[0.10, 0.195]$, $D_2 \le 1/25$, `8.5 KB`) | `666bcf73b237ef5d77d81ca94d30dc873b006d3a7ba9eb1443f967130cd54a81` |
| `certificates/cert_o7_upper_tail_1_25.json.gz` | Exact rational Order-7 upper-tail cert ($[0.370, 0.395]$, $D_2 \le 1/25$, `7.6 KB`) | `4070dd4e82bb549e72a09cf2aef971e38b1db936c8b839619fac4336266b6083` |
| `scripts/verify_barriers.py` | Pure-stdlib verifier (exact integer/rational enumerations + `float64` evaluations, `-O`-safe) | `2f9e63fbcf106651868cd7a446ac202c8ae44209729b3f6a6166c5f78cec48e1` |
| `scripts/verify_order7_rational_certs.py` | Pure-stdlib first-principles zero-float exact rational `LDL^T` verifier (`-O`-safe) | `ffed0bc079cc67645e290f62afc3c3f7f2b682b975c3ae278bba27b5b9dd91bf` |
| `scripts/test_order7_verifier_regression.py` | Positive & negative regression test suite for Order-7 verifier (`-I`/`-O`) | `0f6cdd202749792a56b8b108e39e4a67b703e47df0362f7961b64d2d8df73514` |
| `data/adversarial_catalog.json` | 36 extremal circulant, adversarial, and 3-colorable triangle-free graphs | `ed59fb3d744ba2664034e35d4fd499e323b7d4055ca3f121f75791fe2fa013a1` |
| `data/ramsey_graphs.json` | 5 exact $R(3,6)-1$ Ramsey graphs ($n=17, \alpha=5$) | `7724461df2c128776889f78c8d79b04a1c655551af70114ea934df950f7795d7` |
| `data/suite_benchmark_results.json` | 41-graph mid-density benchmark table | `e28ea96a68881a5fe4109ee70bcefdd404612e2023ea7cc8e3b5e1dd0f2fe705` |

---

## Verification and Reproducibility

All six barrier theorems, Lemma 4.1, and Theorem 4.2 carry complete mathematical proofs in the paper, paired with `scripts/verify_barriers.py` (exact integer/rational verification for Lemma 2.1, Theorems 3.1–3.3, Theorem 3.5 polynomial checks, selected rational threshold checks of Theorem 3.6, and Section 4 rational evaluations; IEEE 754 `float64` evaluation for Theorem 3.4, Theorem 3.5 irrational roots/peak, catalog EFPS variance, and $G(S^2, 1/2)$ quadrature); all three Order-7 certificates are exact rational $LDL^T$ proofs verified from first-principles reconstructed Flag Algebra tensors with zero floating-point arithmetic and negative regression tests; and the Full Order-9 numerical benchmark is reproducible from the open-source C++/Python code in `scripts/`.

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@misc{xiang2026erdos23barriers,
  author       = {Xiang, Chucheng},
  title        = {Mid-Density Structural Barriers and a Reproducible Full Order-9 Flag Algebra Benchmark for Erd\H{o}s Problem \#23},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://github.com/xccElephant/erdos23-barriers-order9}},
  doi          = {10.5281/zenodo.24947322},
  note         = {Preprint and reproducible verification bundle, v2.1.0; aiXiv:2612.02564; hexagon:2612.00911}
}
```

## License

Released under the [MIT License](LICENSE).
