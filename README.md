# zk-ao-algebraic-benchmarks (v2.0.0)

Companion strictly non-Prony algebraic cryptanalysis, live bounty-frontier CICO root-recovery, and physical area-time (AT) complexity benchmark repository for Paper 8 of the Open-EFT Research Series:

- **Paper 8 (v2.0):** *Algebraic Ideal Invariance, Live Bounty-Frontier CICO Root Recovery, and Physical Area-Time Complexity Floors for ZK-Friendly Arithmetization-Oriented Hash Functions* (`v2.0`, December 2026)

Extending the non-Prony algebraic ideal-invariance and artifact-discrimination methodology of Paper 7 (`aiXiv:261211.000005`, v1.1) and the thermodynamic / Brent-Kung area-time (`AT`) cost-translation layer of Paper 6 (`aiXiv:261209.000003`, v1.0) into Zero-Knowledge Arithmetization-Oriented (AO) hash functions: **Poseidon2**, **Rescue-Prime**, and **Anemoi**.

## Repository Scope & Epistemic Hygiene

This repository provides two standalone pure-ASCII C++17 benchmark and solver suites covering all four tracks of Paper 8 (`v2.0`):
- **Tracks 1A, 1B, and 2 (`zk_ao_algebraic_benchmark.py` v1.1.0):** Exact SymPy Closed-Flystel syzygy verification and Anemoi Conjecture 2 ideal degrees, the Four-Test Artifact-Discrimination Protocol (tiny-prime field-equation collapse audit, exact production-prime Macaulay profiling across 31-/64-/254-bit fields, `9/9` prime-sparsity and linear-layer invariance assertions, Beyne et al. multiplicative-subgroup integral boundary, live `t=12` Poseidon2 countermeasure test, and bootstrap GCD scaling), and physical DRAM / 300 K Landauer / 100 MW CMOS / Brent-Kung 2D `AT` complexity floors.
- **Track 1C (`zk_ao_bounty_solver.py` v1.0.0):** Live compiled C++17/OpenMP/Barrett64 end-to-end CICO-1 and bivariate CICO-2 root recovery over production 31-bit ZK primes (KoalaBear and Mersenne-31) up to local 8-core / 1.8 GiB RAM workstation limits (`PeakRSS = 346.7 MB`), with independent pure-Python forward-permutation verification on every recovered solution.
- **Security Boundary:** Full-round 128-bit production deployments of Poseidon2, Rescue-Prime, and Anemoi remain `[BLOCKED BY DEGREE/COMPLEXITY WALL]`. Strictly non-Prony scope: no continuous-time stochastic bath or Prony auxiliary-variable analogies are used.

## Pinned Reproducibility & Hash Manifest (Inaugural Release v2.0.0)

| File | Version | Role / Scope | Size (B) | SHA-256 Prefix (`[:16]`) |
| :--- | :---: | :--- | ---: | :---: |
| `zk_ao_algebraic_benchmark.py` | `v1.1.0` | Tracks 1A, 1B, and 2 pure-ASCII diagnostic & physical `AT` harness (optional C++17 `__uint128_t` accelerator + Python bigint fallback) | 55,347 | `afd043bbfabb346b` |
| `zk_ao_bounty_solver.py` | `v1.0.0` | Track 1C live frontier C++17/OpenMP/Barrett64 CICO-1/CICO-2 solver (Engines A, B1, B2) | 91,509 | `044df3d5ffd7ee39` |
| `paper8_v2_0.tex` | `v2.0` | Pure-ASCII pdfLaTeX manuscript (`0 Overfull \hbox`, `0 Overfull \vbox`, `0 Warnings`, `13 == 13` citations) | 87,251 | `24b2ba3ce2e15c70` |
| `paper8_v2_0.pdf` | `v2.0` | Compiled 17-page publication PDF (3-pass `pdflatex`, 17/17 pages inside margins) | 740,338 | `87b8af2c8d0543b1` |

## Quickstart & Local Verification

1. Install Python dependencies (Python 3.10+ recommended; system `g++` with C++17 and OpenMP is required by `zk_ao_bounty_solver.py` and auto-detected for acceleration by `zk_ao_algebraic_benchmark.py`):

```bash
pip install -r requirements.txt
```

2. Verify script checksums (`afd043bbfabb346b` and `044df3d5ffd7ee39`):

```bash
sha256sum zk_ao_algebraic_benchmark.py zk_ao_bounty_solver.py
```

3. Run the Track 1A/1B/2 diagnostic & physical `AT` suite (~12.4 s, all assertions enforced):

```bash
python3 zk_ao_algebraic_benchmark.py
```

4. Run the Track 1C live frontier solver (fast all-engine smoke verification ~6.7 s, or individual locked frontier sweeps):

```bash
python3 zk_ao_bounty_solver.py --engine smoke
python3 zk_ao_bounty_solver.py --engine a
python3 zk_ao_bounty_solver.py --engine b1-m31
python3 zk_ao_bounty_solver.py --engine b2
python3 zk_ao_bounty_solver.py --engine b1-kb
```

## Locked Headline Verification Summary

### A. `zk_ao_algebraic_benchmark.py` (`v1.1.0`, 12.41 s)

- **Module 1 (SymPy Flystel Syzygy & Anemoi Conjecture 2):** Proves exact CCZ Closed-Flystel common-factor syzygy `beta*(y'+v)*E1_hom - (y'-v)^(alpha-1)*E2_hom == 0` forcing `D_ff = alpha + 1` (`4, 6, 8` for `alpha = 3, 5, 7`) and verifies exact `dim(F_p[x]/I_CICO) = (alpha + 2)^R` (`5, 25, 7, 7, 9 < (2*alpha)^R`) over KoalaBear-31b, Mersenne-31, BN254-254b, and Goldilocks-64b.
- **Module 2 (Test 1 -- Field-Equation Collapse Audit):** Demonstrates fake affine quotient collapse (`9 -> 3`) from `x_i^p - x_i` folding on tiny primes `p in {5, 11}`, vanishing on `p > D` and KoalaBear-31b (exact `9`).
- **Module 3 (Tests 2-3 -- Exact Macaulay Profiling & Subgroup Caveat):** Sound Poseidon2 (`M_I` and Cauchy) and Rescue-Prime give `def(D) = 0` up to `1,287` columns across 31-, 64-, and 254-bit primes; `9/9` NTT-vs.-random and `M_I`-vs.-Cauchy invariance assertions pass; weakened-MDS triggers at `D_ff = 3`; Beyne et al. order-256 subgroup zero-sum hits KoalaBear (`v_2(p-1)=24`) for `R_P <= 4` vs. `v_2(p-1)=1` on matched random prime.
- **Module 4 (Test 4 Scaling & `t=12` Countermeasure):** Standard `M_E = P_3 (x) M_4` gives `500/500` exact skips (nullity `4`); `M_E_bar = M_4 (x) P_3` gives `0/500` (nullity `0`). Univariate GCD scales polynomially in `log_2 p` (`gamma = 1.238 [1.021, 1.431]`) and exponentially in rounds (`beta = 1.883 [1.743, 1.946]` in degree `d`), contrasting with flat degree-3 collapse on `WeakSubspace`.
- **Module 5 (Track 2 -- Physical DRAM, Landauer & Brent-Kung `AT`):** Full-round 128-bit Macaulay/Wiedemann bounds sit at `2^182.73`--`2^707.30` `AT`-ops (`> 10^{+7.7}` EB RAM). Anemoi-128 (`l=1, alpha=3, r=21`: `2^118.16` RAM FreeLunch ops) requires `10^{+7.92}`--`10^{+8.52}` EB of polynomial-matrix storage, adding `+28.05` to `+29.05` bits of 2D routing penalty (`2^146.21`--`2^147.21` `AT`-ops).

### B. `zk_ao_bounty_solver.py` (`v1.0.0`, 8-core OpenMP, `PeakRSS = 346.7 MB`)

- **`--engine a` (59.56 s):** Live KoalaBear Anemoi `l=1` CICO-1 root recovery through `r=5` (`alpha=3`, `D_I=6,075`, `matGen=0.2436 s`, `polyDet=31.60 s`, verified root `70886591`) and `r=3` (`alpha=5`, `0.66 s`, root `1083872437`); live `r=6` quotient-ring `G_SHIFT` `matGen=3.1290 s` / `103.52 MB` RAM (`679.8x` faster and `27.7x` smaller than Bariant et al. CRYPTO 2024 Table 7); 80-seed spurious-root Wilson CI audit (`64/231 = 27.7% [22.3%, 33.8%]` genuine; `39/80 = 48.8%` seed hit rate).
- **`--engine b1-kb` (102.04 s) & `--engine b1-m31` (12.06 s):** Live full-width `t=16` Poseidon2 CICO-1 `((3,2),[1])` root recovery through **16 rounds** on KoalaBear (`deg=177,147`, `89.24 s`, 3 forward-verified roots) and **12 rounds** on Mersenne-31 (`deg=78,125`, `10.87 s`, 2 roots; exact Ethereum `(6,4)` structure solved in `0.17 s`, 2 roots); `M_E_bar = M_4 (x) P_4` blocks skip live on both fields.
- **`--engine b2` (30.98 s):** Live full-width `t=16` Poseidon2 bivariate CICO-2 over KoalaBear (`alpha=3`): Case I (`R_F=4`) through **11 rounds** (`0.85 s`, `deg_y=2,187`, 3 verified pairs); Case II (`R_F=6`, exact cubic elimination + `27x27` multiplication-matrix resultant `deg_mu=162`, `0.60 s` for 6 parametrizations) through **10 rounds** `(6,4)` (`19.01 s`, exact `deg_y(Res_x) = (alpha-1)*alpha^(R_P+5) = 39,366`, 2 verified pairs); `M_E_bar = M_4 (x) P_4` blocks skip live.

## Upstream Read-Only Series Baselines (Untouched)

- `open_eft_prony_fp.py` (`v2.2.0`, `8372e1cbab371024`) -- Paper 5 (`aiXiv:261204.000006`)
- `ecc_prony_benchmark.py` (`v1.0.0`, `30e846e4627c386b`) -- Paper 6 (`aiXiv:261209.000003`)
- `prony_hnp_harness.py` (`v1.1.0`, `30d27e1b02eb3d70`) -- Paper 7 Track 1B (`aiXiv:261211.000005`)
- `semaev_toy_benchmark.py` (`v1.0.0`, `66511be6cda1e6d0`) -- Paper 7 Track 2B (`aiXiv:261211.000005`)

## License & Citation

See `CITATION.cff` for structured academic citation metadata. Released for open cryptographic verification and reproducibility.
