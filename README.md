# Mid-Density Structural Barriers and a Reproducible Full Order-9 Flag Algebra Benchmark for Erdős Problem #23

**Author:** Chucheng Xiang (`xcc2020@mail.ustc.edu.cn`, ORCID: [`0009-0000-3310-5528`](https://orcid.org/0009-0000-3310-5528))  
**Zenodo DOI:** [`doi:10.5281/zenodo.24947322`](https://doi.org/10.5281/zenodo.24947322) (Concept DOI: [`10.5281/zenodo.24947321`](https://doi.org/10.5281/zenodo.24947321) · [Zenodo Record `24947322`](https://zenodo.org/records/24947322))  
**Preprint:** [`aiXiv:2612.02564`](https://aixiv.online/abs/2612.02564) · [`hexagon:2612.00911`](https://hexagonmath.org/2612.00911v1) · [`paper/paper.pdf`](paper/paper.pdf) ([LaTeX source](paper/paper.tex))  
**Repository:** `https://github.com/xccElephant/erdos23-barriers-order9` *(Release [`v1.0.0`](https://github.com/xccElephant/erdos23-barriers-order9/releases/tag/v1.0.0))*

---

## Scope and Honest Positioning

Erdős Problem #23 (1975) conjectures that every triangle-free graph $G$ on $n$ vertices can be made bipartite by deleting at most $n^2/25$ edges, i.e., $D_2(G) \le 1/25 = 0.04$, leaving an unclosed mid-density band $d = 2|E(G)|/n^2 \in (0.2486, 0.3197)$.

- **What this repository does NOT claim:** It does **not** prove $D_2(G) \le n^2/25$, does **not** close any new positive-measure subinterval of $(0.2486, 0.3197)$, and does **not** beat the $n^2/23.5$ ($0.042553$) upper bound claimed in Balogh–Clemen–Lidický (EuroComb 2021, `arXiv:2103.14179`)—while noting objectively that BCL 2021 is a 6-page conference extended abstract with no journal version, no published SDP certificates, and an archived code URL (`lidicky.name/pub/maxcut/`) returning HTTP `404`.
- **What this repository DOES provide:**
  1. **Six machine-verified non-Flag-Algebra mid-density barrier theorems** (Theorems 3.1–3.6) showing that every standard global proof paradigm fails provably on $(0.2486, 0.3197)$—with the single 16-vertex **Clebsch graph** $\mathrm{srg}(16, 5, 0, 2)$ ($d = 5/16 = 0.3125$, exact $D_2 = 1/32$) simultaneously refuting four paradigms—together with a **sharpened inductive edge-neighborhood $p(C_4)$ bound** (Theorem 4.2) strictly improving the Erdős–Faudree–Pach–Spencer threshold across $(0.2486, 0.3197)$.
  2. **The first open, clean-room, fully reproducible Full Order-9 Flag Algebra benchmark** ($|\mathcal{G}_9| = 1{,}897$ graphs, all 125 SOS types $k \in \{1, 3, 5, 7\}$, all 172 root cut types $k \le 7$), powered by a **53x orbit-local sparse exact Wedderburn reduction** ($112.3\text{M} \to 2{,}135{,}508$ SDPA nonzeros, $3.69\,\text{GB} \to 68.1\,\text{MB}$, 443 PSD blocks, $\max d = 133$, $\sum d^2 = 245{,}470$). It pins down the Full Order-9 single-root local-cut optimum to $(0.043536, 0.043645]$ (certified global bound $D_2(G)/n^2 \le \mathbf{0.043645} = n^2/22.912$) and documents sharp sublinear diminishing returns across Orders $6 \to 7 \to 8 \to 9$.
  3. **Three compact zero-float exact rational Order-7 $LDL^T$ certificates** (`certificates/`, total `101 KB` compressed): global $10/219$ ($n^2/21.9$), lower tail $[1/10, 39/200]$ at $1/25$, and upper tail $[37/100, 79/200]$ at $1/25$, verified with zero floating-point tolerance in under $0.5$ seconds using only the Python 3 standard library.

---

## 1-Second Zero-Dependency Verification (Python 3 Standard Library Only)

Requires only Python 3 (zero third-party packages):

```bash
sha256sum -c SHA256SUMS.txt
python3 scripts/verify_barriers.py
python3 scripts/verify_order7_rational_certs.py
```

**Expected output summary:**
- `verify_barriers.py` (`~0.35s`): `[PASS]` on Clebsch invariants, edge-transitivity, exact integer minimal polynomial $(A-5I)(A-I)(A+3I)=0$, exact global $D_2 = 1/32$, all 6 barrier theorems (Theorems 3.1–3.6 including `Ramsey36_t1` strict 1-flip $13/289 > 1/25$), 0 EFPS variance violations across 36 catalog graphs, and strict sharpening of the inductive edge-neighborhood $p(C_4)$ bound across $(0.2486, 0.3197)$.
- `verify_order7_rational_certs.py` (`~0.45s`): `[PASS]` on $\mathcal{G}_7$ integrity ($107$ non-isomorphic triangle-free graphs, $18$ SOS tables, $28$ cut tensors) and `[VERIFIED EXACT]` on all three rational certificates (`18/18` exact rational `LDL^T` PSD blocks, zero float operations):
  - `cert_o7_global_10_219.json.gz`: `D2 <= 10/219`, `max_G(LHS) = -8.451142e-05 < 0`
  - `cert_o7_lower_tail_1_25.json.gz`: `band = [1/10, 39/200]`, `D2 <= 1/25`, `max_G(LHS) = -2.415530e-04 < 0`
  - `cert_o7_upper_tail_1_25.json.gz`: `band = [37/100, 79/200]`, `D2 <= 1/25`, `max_G(LHS) = -5.957822e-04 < 0`

---

## Reproducing the Full Order-9 Flag Algebra Pipeline

Requires `g++` (OpenMP), `nauty-geng`, `csdp` (recommended with OpenBLAS), `numpy`, and `scipy` (on Debian/Ubuntu: `sudo apt-get install g++ nauty coinor-csdp libopenblas0-pthread python3-numpy python3-scipy`):

```bash
# 1. Compile C++ exact builders, compute 23 concrete graphons at Order 9,
#    run 53x orbit-local sparse Wedderburn reduction (443 PSD blocks, 2,135,508 nonzeros,
#    68.1 MB), and verify PSD on all 23 concrete graphons (~60-80s):
python3 scripts/run_order9_benchmark.py --prep-only

# 2. Reproduce Full Order-9 global CSDP certification at D2/n^2 <= 0.043645 (n^2/22.912)
#    with per-root k=1..7 separation (~20-25 min on 4 cores, ~118 MB CSDP peak RSS):
python3 scripts/run_order9_benchmark.py --global-cert

# 3. Optional: regenerate the 3 exact rational Order-7 certificates from scratch (~10s):
python3 scripts/generate_order7_rational_certs.py
```

---

## Key Verified Benchmarks

### Clean-Room Global Order Scaling

| Order $N$ | $|\mathcal{G}_N|$ | SOS Types | Wedderburn $\sum d^2$ | Certified Global $D_2/n^2$ | Equiv. $n^2/c$ | Marginal $\Delta D_2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | 38 | 10 (`k=0,2,4`) | ~1,100 | `0.046689` | $n^2/21.418$ | baseline |
| 7 | 107 | 18 (`k=1,3,5`) | 4,139 | `0.045531` (`10/219` exact $\mathbb{Q}$) | $n^2/21.963$ | `-0.001158` |
| 8 | 410 | 48 (`k=0,2,4,6`) | 37,758 | `0.044344` | $n^2/22.551$ | `-0.001187` |
| **Full 9** | **1,897** | **125 (`k=1,3,5,7`)** | **245,470** | **`0.043645`** (opt $\in (0.043536, 0.043645]$) | **$n^2/22.912$** | **`-0.000699`** |

---

## Archive Contents and SHA-256 Checksums

| File | Description | SHA-256 |
| --- | --- | --- |
| `certificates/o7_basis_and_tensors.json.gz` | Exact integer $\mathcal{G}_7$ graphs, 18 SOS tables, 28 cut tensors (`76.3 KB`) | `51a1d65d252088dcd961c76d2280e7b875e4239c260cd4825bb344252570f736` |
| `certificates/cert_o7_global_10_219.json.gz` | Exact rational Order-7 global cert ($D_2 \le 10/219$, `7.8 KB`) | `a8b1d09a5bcbd701572731ff8469445270242b3e1ab8c81ca2a12694f8df1cba` |
| `certificates/cert_o7_lower_tail_1_25.json.gz` | Exact rational Order-7 lower-tail cert ($[0.10, 0.195]$, $D_2 \le 1/25$, `8.5 KB`) | `666bcf73b237ef5d77d81ca94d30dc873b006d3a7ba9eb1443f967130cd54a81` |
| `certificates/cert_o7_upper_tail_1_25.json.gz` | Exact rational Order-7 upper-tail cert ($[0.370, 0.395]$, $D_2 \le 1/25$, `7.6 KB`) | `4070dd4e82bb549e72a09cf2aef971e38b1db936c8b839619fac4336266b6083` |
| `scripts/verify_barriers.py` | Pure-stdlib verifier for all 6 barrier theorems & structural reductions | `15de27c8ae2144f3ece46353a5c43540879e61616d221af2313f7d38a03d68c2` |
| `scripts/verify_order7_rational_certs.py` | Pure-stdlib zero-float exact rational `LDL^T` verifier | `128f863a73d7a6734abbdf54d9fa5f6875a90e7319f73704f6af8a449166b172` |
| `data/adversarial_catalog.json` | 36 extremal circulant, adversarial, and 3-colorable triangle-free graphs | `ed59fb3d744ba2664034e35d4fd499e323b7d4055ca3f121f75791fe2fa013a1` |
| `data/ramsey_graphs.json` | 5 exact $R(3,6)-1$ Ramsey graphs ($n=17, \alpha=5$) | `7724461df2c128776889f78c8d79b04a1c655551af70114ea934df950f7795d7` |
| `data/suite_benchmark_results.json` | 41-graph mid-density benchmark table | `e28ea96a68881a5fe4109ee70bcefdd404612e2023ea7cc8e3b5e1dd0f2fe705` |

---

## Provenance and AI-Assistance Disclosure

AI-assisted coding and mathematical reasoning tools assisted with adversarial graph search, Flag Algebra SDP engineering, orbit-local Wedderburn implementation, and manuscript preparation under the direction and review of Chucheng Xiang. No mathematical result relies on any AI system: all six barrier theorems and the inductive $p(C_4)$ bound carry complete proofs and deterministic stdlib verifiers, all three Order-7 certificates are exact rational $LDL^T$ proofs verified with zero tolerance in pure Python, and the Full Order-9 benchmark is fully reproducible from the open-source C++/Python code in `scripts/`.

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
  note         = {Preprint and reproducible verification bundle, v1.0.0; aiXiv:2612.02564; hexagon:2612.00911}
}
```

## License

Released under the [MIT License](LICENSE).
