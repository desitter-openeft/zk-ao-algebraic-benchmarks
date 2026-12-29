#!/usr/bin/env python3
"""
zk_ao_algebraic_benchmark.py (v1.1.0) -- Paper 8 Benchmark Harness
Strictly defensive, educational, and non-Prony algebraic cryptanalysis and
physical area-time (AT) complexity benchmark for ZK-friendly Arithmetization-
Oriented (AO) hash functions:
  - Poseidon2 (initial M_E, single internal round constant, sparse M_I vs.
    dense Cauchy M_E vs. weakened-MDS control; plus t=12 M_E = P_3 (x) M_4
    vs. zero-overhead countermeasure M_E_bar = M_4 (x) P_3)
  - Rescue-Prime (flipped S-box order, degree-alpha intermediate CICO encoding)
  - Anemoi (exact l=1 PHT [[2,1],[1,1]] + CCZ Closed Flystel verification)

Implements (with Phase 2 audited enrichments E1-E5):
  [Module 1] SymPy symbolic verification of Anemoi CCZ Flystel equivalence,
             Flystel common-factor homogeneous syzygy (D_ff = alpha + 1),
             and exact Anemoi l=1 ideal degree dim(F_p[x]/I_CICO) = (alpha+2)^R
             (Bouvier et al. 2022/840 Conjecture 2; E4).
  [Module 2] Test 1 (Field-Equation Collapse Audit): tiny primes p in {5, 11,
             17, 23} vs. production KoalaBear-31b showing x^p - x quotient
             collapse when D_reg >= p.
  [Module 3] Tests 2 & 3 (Exact Homogeneous Macaulay D_ff / Rank-Deficiency
             Profiler & NTT-Sparse vs. Random Prime + Linear-Layer Invariance)
             over production ZK primes (KoalaBear-31b, BabyBear-31b,
             Mersenne31-31b, Goldilocks-64b, BN254-254b) and matched random
             primes, plus weakened-MDS positive control (E1) and Beyne et al.
             (2020/188 Prop. 2) multiplicative-subgroup integral caveat (E5).
  [Module 4] Test 4 (Univariate CICO GCD Root-Finding Scaling + Bootstrap CIs)
             and live Skipping Class (Merz & Rodriguez Garcia 2026/306 Eq. 7)
             t=12 M_E = P_3 (x) M_4 vs. M_E_bar = M_4 (x) P_3 verification (E2).
  [Module 5] Track 2 Physical Area-Time (AT), DRAM/SRAM, 300 K Landauer,
             10 pJ/op CMOS, and 100 MW cluster-day ceilings calibrated verbatim
             to 2019/458, 2023/323, 2020/1143, 2022/840, 2024/347 (FreeLunch
             polyDet RAM vs. AT audit; E3), 2026/306, and 1312.1655v2 (Matrix-F5).
"""

import ctypes
import hashlib
import math
import os
import random
import shutil
import subprocess
import time

import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# 1. Production ZK Primes, Generators & Matched Generic Random Primes
# ---------------------------------------------------------------------------

PRODUCTION_PRIMES = {
    "KoalaBear_31b": (1 << 31) - (1 << 24) + 1,           # 2130706433 (a=3,5,7; g=3)
    "BabyBear_31b": (1 << 31) - (1 << 27) + 1,            # 2013265921 (a=7; g=31)
    "Mersenne31_31b": (1 << 31) - 1,                      # 2147483647 (a=5; g=7)
    "Goldilocks_64b": (1 << 64) - (1 << 32) + 1,          # 18446744069414584321 (a=7; g=7)
    "BN254_254b": 21888242871839275222246405745257275088548364400416034343698204186575808495617,
    "BLS12_381_255b": 52435875175126190479447740508185965837690552500527637822603658699938581184513,
}

# Verified multiplicative generators (2022/840 Sec. 5.3 & exact factorint checks)
PRIME_GENERATORS = {
    "KoalaBear_31b": 3,
    "BabyBear_31b": 31,
    "Mersenne31_31b": 7,
    "Goldilocks_64b": 7,
    "BN254_254b": 5,
    "BLS12_381_255b": 7,
}


def find_matched_random_prime(bits, alpha, seed):
    """Deterministic generic prime of exact bit-width with gcd(alpha, p-1)==1."""
    rng = random.Random(seed)
    while True:
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if sp.isprime(cand) and math.gcd(alpha, cand - 1) == 1:
            return cand


MATCHED_RANDOM_PRIMES = {
    "Rand_31b_a3": find_matched_random_prime(31, 3, 8001),
    "Rand_31b_a5": find_matched_random_prime(31, 5, 8002),
    "Rand_31b_a7": find_matched_random_prime(31, 7, 8003),
    "Rand_64b_a7": find_matched_random_prime(64, 7, 8004),
    "Rand_254b_a5": find_matched_random_prime(254, 5, 8005),
}


def two_adic_val(n):
    c = 0
    while n > 0 and (n & 1) == 0:
        n >>= 1
        c += 1
    return c


# ---------------------------------------------------------------------------
# 2. Optional C++17 Sparse Modular Rank Accelerator (u64 + __uint128_t)
# ---------------------------------------------------------------------------

_CPP_SRC = r"""
#include <cstdint>
#include <vector>
#include <algorithm>

extern "C" {

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t mod) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)mod);
}

static inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return res;
}

int sparse_rank_u64(
    int n_rows,
    int n_cols,
    const int* row_ptr,
    const int* col_idx,
    const uint64_t* vals,
    uint64_t mod
) {
    std::vector<int> order(n_rows);
    for (int i = 0; i < n_rows; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return (row_ptr[a + 1] - row_ptr[a]) < (row_ptr[b + 1] - row_ptr[b]);
    });

    std::vector<std::vector<std::pair<int, uint64_t>>> pivots(n_cols);
    std::vector<uint8_t> has_pivot(n_cols, 0);
    std::vector<uint64_t> dense(n_cols, 0);
    std::vector<int> touched;
    touched.reserve(256);

    int rank = 0;
    for (int oi = 0; oi < n_rows; ++oi) {
        int r = order[oi];
        touched.clear();
        for (int idx = row_ptr[r]; idx < row_ptr[r + 1]; ++idx) {
            int c = col_idx[idx];
            uint64_t v = vals[idx] % mod;
            if (v != 0) {
                if (dense[c] == 0) touched.push_back(c);
                uint64_t nv = dense[c] + v;
                if (nv >= mod || nv < dense[c]) nv -= mod;
                dense[c] = nv;
            }
        }
        if (touched.empty()) continue;
        std::sort(touched.begin(), touched.end());
        size_t pos = 0;
        int lead = -1;
        while (true) {
            lead = -1;
            for (; pos < touched.size(); ++pos) {
                if (dense[touched[pos]] != 0) {
                    lead = touched[pos];
                    break;
                }
            }
            if (lead == -1) break;
            if (has_pivot[lead]) {
                uint64_t factor = dense[lead];
                uint64_t neg_f = mod - factor;
                dense[lead] = 0;
                bool added_new = false;
                for (const auto& kv : pivots[lead]) {
                    int pc = kv.first;
                    if (pc == lead) continue;
                    uint64_t add = mul_mod(neg_f, kv.second, mod);
                    if (dense[pc] == 0 && add != 0) {
                        touched.push_back(pc);
                        added_new = true;
                    }
                    uint64_t nv = dense[pc] + add;
                    if (nv >= mod || nv < dense[pc]) nv -= mod;
                    dense[pc] = nv;
                }
                if (added_new) {
                    std::sort(touched.begin() + pos, touched.end());
                    touched.erase(std::unique(touched.begin() + pos, touched.end()), touched.end());
                }
                pos++;
            } else {
                uint64_t inv = pow_mod(dense[lead], mod - 2, mod);
                auto& prow = pivots[lead];
                prow.reserve(touched.size() - pos);
                for (size_t k = pos; k < touched.size(); ++k) {
                    int c = touched[k];
                    uint64_t v = dense[c];
                    if (v != 0) {
                        prow.push_back({c, mul_mod(v, inv, mod)});
                    }
                }
                has_pivot[lead] = 1;
                rank++;
                break;
            }
        }
        for (int c : touched) dense[c] = 0;
    }
    return rank;
}

}
"""


def _load_cpp_rank_backend():
    gxx = shutil.which("g++")
    if not gxx:
        return None
    cpp_path = "/tmp/zk_ao_sparse_rank_v110.cpp"
    so_path = "/tmp/zk_ao_sparse_rank_v110.so"
    try:
        with open(cpp_path, "w", encoding="ascii") as fh:
            fh.write(_CPP_SRC)
        proc = subprocess.run(
            [gxx, "-O3", "-shared", "-fPIC", "-std=c++17", cpp_path, "-o", so_path],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return None
        lib = ctypes.CDLL(so_path)
        lib.sparse_rank_u64.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        lib.sparse_rank_u64.restype = ctypes.c_int
        return lib
    except Exception:
        return None


CPP_RANK_LIB = _load_cpp_rank_backend()


def sparse_rank_mod_p(rows, n_cols, p):
    """Exact rank of sparse matrix over F_p (C++17 for <=64b, Python bigint for >64b)."""
    if not rows:
        return 0
    if CPP_RANK_LIB is not None and p < (1 << 64):
        n_rows = len(rows)
        row_ptr = np.empty(n_rows + 1, dtype=np.int32)
        nnz = sum(len(r) for r in rows)
        col_idx = np.empty(nnz, dtype=np.int32)
        vals = np.empty(nnz, dtype=np.uint64)
        cur = 0
        for i, r in enumerate(rows):
            row_ptr[i] = cur
            for c, v in r.items():
                col_idx[cur] = c
                vals[cur] = v % p
                cur += 1
        row_ptr[n_rows] = cur
        return int(
            CPP_RANK_LIB.sparse_rank_u64(
                n_rows,
                n_cols,
                row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                vals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_uint64(p),
            )
        )

    pivots = {}
    for row in sorted(rows, key=len):
        cur = dict(row)
        while cur:
            lead = min(cur.keys())
            val = cur[lead] % p
            if val == 0:
                del cur[lead]
                continue
            if lead in pivots:
                prow = pivots[lead]
                neg_val = p - val
                for c, pv in prow.items():
                    nv = (cur.get(c, 0) + neg_val * pv) % p
                    if nv:
                        cur[c] = nv
                    elif c in cur:
                        del cur[c]
            else:
                inv = pow(val, p - 2, p)
                pivots[lead] = {c: (v * inv) % p for c, v in cur.items()}
                break
    return len(pivots)


# ---------------------------------------------------------------------------
# 3. Exact Sparse Multivariate Polynomial Arithmetic & Macaulay Engine
# ---------------------------------------------------------------------------

def poly_add(a, b, p):
    out = dict(a)
    for m, c in b.items():
        v = (out.get(m, 0) + c) % p
        if v:
            out[m] = v
        elif m in out:
            del out[m]
    return out


def poly_sub(a, b, p):
    out = dict(a)
    for m, c in b.items():
        v = (out.get(m, 0) - c) % p
        if v:
            out[m] = v
        elif m in out:
            del out[m]
    return out


def poly_scale(a, s, p):
    s %= p
    if s == 0:
        return {}
    return {m: (c * s) % p for m, c in a.items()}


def poly_mul(a, b, p):
    out = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m = tuple(x + y for x, y in zip(m1, m2))
            v = (out.get(m, 0) + c1 * c2) % p
            if v:
                out[m] = v
            elif m in out:
                del out[m]
    return out


def poly_pow(a, e, n_vars, p):
    res = {(0,) * n_vars: 1}
    base = a
    while e > 0:
        if e & 1:
            res = poly_mul(res, base, p)
        base = poly_mul(base, base, p)
        e >>= 1
    return res


def poly_var(i, n_vars):
    m = [0] * n_vars
    m[i] = 1
    return {tuple(m): 1}


def poly_const(c, n_vars, p):
    c %= p
    if c == 0:
        return {}
    return {(0,) * n_vars: c}


def poly_deg(a):
    return max((sum(m) for m in a), default=-1)


def poly_hom_top(a):
    d = poly_deg(a)
    if d < 0:
        return {}
    return {m: c for m, c in a.items() if sum(m) == d}


def gen_monoms_exact_deg(n_vars, d):
    if n_vars == 1:
        yield (d,)
        return
    for k in range(d, -1, -1):
        for rest in gen_monoms_exact_deg(n_vars - 1, d - k):
            yield (k,) + rest


def gen_monoms_le_deg(n_vars, d_max):
    for d in range(d_max + 1):
        yield from gen_monoms_exact_deg(n_vars, d)


def hilbert_semi_regular(n_vars, degs, d_max=None):
    """Exact regular Hilbert series H(z) = prod(1 - z^{d_j}) / (1 - z)^n (1312.1655v2 Prop. 4)."""
    d_lim = sum(d - 1 for d in degs) + 2
    if d_max is not None and d_max > d_lim:
        d_lim = d_max
    num = [0] * (d_lim + 1)
    num[0] = 1
    for d in degs:
        nxt = list(num)
        for k in range(d, d_lim + 1):
            nxt[k] -= num[k - d]
        num = nxt
    H = list(num)
    for _ in range(n_vars):
        for k in range(1, d_lim + 1):
            H[k] += H[k - 1]
    d_semi = next((d for d, v in enumerate(H) if v <= 0), -1)
    return H, d_semi


def profile_macaulay_hom(polys, n_vars, p, d_max):
    """Exact homogeneous top-degree Macaulay rank profile vs. semi-regular expectation."""
    degs = [poly_deg(f) for f in polys]
    hom_polys = [poly_hom_top(f) for f in polys]
    H_semi, d_semi = hilbert_semi_regular(n_vars, degs, d_max)
    d_ff = None
    profile = []
    for D in range(min(degs), d_max + 1):
        cols = list(gen_monoms_exact_deg(n_vars, D))
        col_idx = {m: i for i, m in enumerate(cols)}
        n_cols = len(cols)
        rows = []
        for f, df in zip(hom_polys, degs):
            if D < df:
                continue
            for mult in gen_monoms_exact_deg(n_vars, D - df):
                r = {}
                for mf, cf in f.items():
                    mt = tuple(x + y for x, y in zip(mult, mf))
                    r[col_idx[mt]] = cf
                rows.append(r)
        rk = sparse_rank_mod_p(rows, n_cols, p)
        rk_semi = n_cols - max(0, H_semi[D])
        defic = rk_semi - rk
        if defic > 0 and d_ff is None:
            d_ff = D
        profile.append((D, n_cols, len(rows), rk, rk_semi, defic))
    return degs, d_semi, d_ff, profile


def profile_macaulay_affine_with_field_eqs(polys, n_vars, p, d_max, include_field_eqs=False):
    """Affine Macaulay matrix M_{<=D}(F) with optional x_i^p - x_i field equations (Test 1)."""
    all_polys = list(polys)
    if include_field_eqs:
        for i in range(n_vars):
            xi_p = poly_pow(poly_var(i, n_vars), p, n_vars, p)
            all_polys.append(poly_sub(xi_p, poly_var(i, n_vars), p))
    degs = [poly_deg(f) for f in all_polys]
    cols = list(gen_monoms_le_deg(n_vars, d_max))
    col_idx = {m: i for i, m in enumerate(cols)}
    n_cols = len(cols)
    rows = []
    for f, df in zip(all_polys, degs):
        if d_max < df:
            continue
        for mult in gen_monoms_le_deg(n_vars, d_max - df):
            r = {}
            for mf, cf in f.items():
                mt = tuple(x + y for x, y in zip(mult, mf))
                r[col_idx[mt]] = cf
            rows.append(r)
    rk = sparse_rank_mod_p(rows, n_cols, p)
    quot_dim = n_cols - rk
    return n_cols, len(rows), rk, quot_dim


# ---------------------------------------------------------------------------
# 4. Verbatim-Audited AO Polynomial System Builders (E1)
# ---------------------------------------------------------------------------

def build_poseidon2_cico(p, alpha, R_P, mode="poseidon2_MI"):
    """
    Width t=3 Poseidon2 CICO-1 matching Grassi et al. (2023/323 Fig. 1, Sec. 6):
      - Initial external linear layer M_E applied to input (x0, 11, 29)
      - 1 external round E_0: AddRoundConstants -> full S-box -> M_E
      - R_P internal rounds I_r: single round constant on word 0 -> single S-box -> M_I
      - Output constraint: state[0] = 0
    Modes:
      - 'poseidon2_MI': t=3 Poseidon2 MDS matrix [[2,1,1],[1,3,1],[1,1,4]] (mu in {2,3,4})
      - 'cauchy_ME':    dense 3x3 Cauchy MDS matrix
      - 'weak_mds':     weakened non-MDS matrix with zero active-branch feedback M_I[0][0]=0
    """
    n_vars = R_P + 1
    M_E = [[2, 1, 1], [1, 2, 1], [1, 1, 2]]
    if mode == "poseidon2_MI":
        M_I = [[2, 1, 1], [1, 3, 1], [1, 1, 4]]
    elif mode == "cauchy_ME":
        M_I = [[pow(i + j + 3, p - 2, p) for j in range(3)] for i in range(3)]
    elif mode == "weak_mds":
        M_I = [[0, 1, 1], [1, 2, 1], [1, 1, 2]]
    else:
        raise ValueError(mode)

    # Initial state (x0, 11, 29) passed through initial linear layer M_E (2023/323 Fig. 1)
    raw_in = [poly_var(0, n_vars), poly_const(11 % p, n_vars, p), poly_const(29 % p, n_vars, p)]
    st0 = []
    for i in range(3):
        acc = {}
        for j in range(3):
            acc = poly_add(acc, poly_scale(raw_in[j], M_E[i][j], p), p)
        st0.append(acc)

    # External round E_0: + rc0 -> x^alpha -> M_E
    rc0 = [7, 13, 19]
    s_in = [poly_pow(poly_add(st0[i], poly_const(rc0[i], n_vars, p), p), alpha, n_vars, p) for i in range(3)]
    state = []
    for i in range(3):
        acc = {}
        for j in range(3):
            acc = poly_add(acc, poly_scale(s_in[j], M_E[i][j], p), p)
        state.append(acc)

    # R_P internal rounds: single round constant on word 0 only (2023/323 Sec. 6)
    eqs = []
    for r in range(R_P):
        yr = poly_var(r + 1, n_vars)
        rc_int = poly_const(31 + 7 * r, n_vars, p)
        # Equation: yr - (state[0] + rc_int) = 0 (exact degree alpha)
        eqs.append(poly_sub(yr, poly_add(state[0], rc_int, p), p))
        yr_a = poly_pow(yr, alpha, n_vars, p)
        s_mid = [yr_a, state[1], state[2]]
        new_state = []
        for i in range(3):
            acc = {}
            for j in range(3):
                acc = poly_add(acc, poly_scale(s_mid[j], M_I[i][j], p), p)
            new_state.append(acc)
        state = new_state

    eqs.append(state[0])
    return n_vars, eqs


def build_poseidon2_univariate(p, alpha, R_P, mode="poseidon2_MI"):
    """Exact univariate CICO-1 F(X) in F_p[X] for width t=3 Poseidon2 (with initial M_E)."""
    def up_add(a, b):
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            out[i] = (va + vb) % p
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    def up_scale(a, s):
        s %= p
        if s == 0:
            return [0]
        return [(c * s) % p for c in a]

    def up_mul(a, b):
        out = [0] * (len(a) + len(b) - 1)
        for i, ca in enumerate(a):
            if ca == 0:
                continue
            for j, cb in enumerate(b):
                if cb == 0:
                    continue
                out[i + j] = (out[i + j] + ca * cb) % p
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out

    def up_pow(a, e):
        res = [1]
        base = a
        while e > 0:
            if e & 1:
                res = up_mul(res, base)
            base = up_mul(base, base)
            e >>= 1
        return res

    if mode == "poseidon2_MI":
        M_E = [[2, 1, 1], [1, 2, 1], [1, 1, 2]]
        M_I = [[2, 1, 1], [1, 3, 1], [1, 1, 4]]
        raw_in = [[0, 1], [11 % p], [29 % p]]
    elif mode == "weak_subspace":
        # M_I preserves V_inv = span{(0, 1, -1)^T}: M_I*(0,1,-1)^T = (0, 2, -2)^T
        M_E = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        M_I = [[2, 1, 1], [1, 3, 1], [1, 1, 3]]
        raw_in = [[7 % p], [0, 1], [0, p - 1]]
    else:
        raise ValueError(mode)

    # Initial M_E
    st = []
    for i in range(3):
        acc = [0]
        for j in range(3):
            acc = up_add(acc, up_scale(raw_in[j], M_E[i][j]))
        st.append(acc)

    # External round E_0
    rc0 = [7, 13, 19] if mode != "weak_subspace" else [0, 0, 0]
    s_in = [up_pow(up_add(st[i], [rc0[i] % p]), alpha) for i in range(3)]
    state = []
    for i in range(3):
        acc = [0]
        for j in range(3):
            acc = up_add(acc, up_scale(s_in[j], M_E[i][j]))
        state.append(acc)

    # R_P internal rounds (single round constant on word 0)
    for r in range(R_P):
        rc_int = (31 + 7 * r) % p if mode != "weak_subspace" else 0
        state[0] = up_pow(up_add(state[0], [rc_int]), alpha)
        nxt = []
        for i in range(3):
            acc = [0]
            for j in range(3):
                acc = up_add(acc, up_scale(state[j], M_I[i][j]))
            nxt.append(acc)
        state = nxt

    return state[1] if mode == "weak_subspace" else state[0]


def build_rescue_prime_cico(p, alpha, R):
    """Width t=2 Rescue-Prime CICO-1 (2020/1143 Alg. 3 flipped order: x^a then x^{1/a})."""
    M = [[pow(i + j + 2, p - 2, p) for j in range(2)] for i in range(2)]
    n_vars = 2 * R
    x_state = [poly_var(0, n_vars), poly_const(0, n_vars, p)]
    eqs = []
    for r in range(R):
        xa = [poly_pow(x_state[0], alpha, n_vars, p), poly_pow(x_state[1], alpha, n_vars, p)]
        rc_a = [17 + 13 * r, 23 + 19 * r]
        u = []
        for i in range(2):
            acc = poly_const(rc_a[i], n_vars, p)
            for j in range(2):
                acc = poly_add(acc, poly_scale(xa[j], M[i][j], p), p)
            u.append(acc)
        rc_b = [37 + 29 * r, 41 + 31 * r]
        if r < R - 1:
            z0 = poly_var(1 + 2 * r, n_vars)
            z1 = poly_var(2 + 2 * r, n_vars)
        else:
            z1 = poly_var(2 * R - 1, n_vars)
            inv_m00 = pow(M[0][0], p - 2, p)
            z0 = poly_scale(
                poly_add(poly_scale(z1, M[0][1], p), poly_const(rc_b[0], n_vars, p), p),
                (-inv_m00) % p,
                p,
            )
        eqs.append(poly_sub(poly_pow(z0, alpha, n_vars, p), u[0], p))
        eqs.append(poly_sub(poly_pow(z1, alpha, n_vars, p), u[1], p))
        x_next = []
        for i in range(2):
            acc = poly_const(rc_b[i], n_vars, p)
            acc = poly_add(acc, poly_scale(z0, M[i][0], p), p)
            acc = poly_add(acc, poly_scale(z1, M[i][1], p), p)
            x_next.append(acc)
        x_state = x_next
    return n_vars, eqs


def build_anemoi_l1_cico(p, alpha, R, g=5):
    """
    Exact Anemoi (l=1, width t=2, R rounds) CICO-1 (Bouvier et al. 2022/840 Sec. 5.1, 5.3;
    Bariant et al. 2024/347 Def. 14):
      - Linear layer M = PHT = [[2, 1], [1, 1]] (since M_x^1 = I)
      - Final linear layer M applied after round R-1
      - CICO-1 (2022/840 Def. 3): input (0, y_0), output (0, y_out) -> 2*u_{R-1} + v_{R-1} = 0
      - Closed Flystel_p (2022/840 Fig. 4b & Eq. 5):
          E1 (deg alpha): (yp - v)^alpha + g*yp^2 + g^-1 - xp = 0
          E2 (deg 2)    : (u - xp) - g*(v^2 - yp^2) + g^-1 = 0
    """
    n_vars = 2 * R
    beta = g % p
    gamma = pow(g, p - 2, p)
    inv2 = pow(2, p - 2, p)

    x_st = poly_const(0, n_vars, p)
    y_st = poly_var(0, n_vars)
    eqs = []
    for r in range(R):
        cx = poly_add(x_st, poly_const(13 + 17 * r, n_vars, p), p)
        cy = poly_add(y_st, poly_const(29 + 23 * r, n_vars, p), p)
        # Exact l=1 PHT: xp = 2*cx + cy, yp = cx + cy
        xp = poly_add(poly_scale(cx, 2, p), cy, p)
        yp = poly_add(cx, cy, p)
        if r < R - 1:
            u = poly_var(1 + 2 * r, n_vars)
            v = poly_var(2 + 2 * r, n_vars)
        else:
            v = poly_var(2 * R - 1, n_vars)
            # Final linear layer M: out_x = 2*u + v = 0 => u = -v/2
            u = poly_scale(v, (-inv2) % p, p)
        diff_yv = poly_sub(yp, v, p)
        yp2 = poly_pow(yp, 2, n_vars, p)
        v2 = poly_pow(v, 2, n_vars, p)
        E1 = poly_sub(
            poly_add(
                poly_add(poly_pow(diff_yv, alpha, n_vars, p), poly_scale(yp2, beta, p), p),
                poly_const(gamma, n_vars, p),
                p,
            ),
            xp,
            p,
        )
        E2 = poly_add(
            poly_sub(poly_sub(u, xp, p), poly_scale(poly_sub(v2, yp2, p), beta, p), p),
            poly_const(gamma, n_vars, p),
            p,
        )
        eqs.append(E1)
        eqs.append(E2)
        x_st, y_st = u, v
    return n_vars, eqs


# ---------------------------------------------------------------------------
# 5. E4 Helper: Exact SymPy Anemoi l=1 Quotient Dimension (2022/840 Conj. 2)
# ---------------------------------------------------------------------------

def verify_anemoi_conj2_quotient_dim(p, alpha, R, g):
    vars_list = [sp.Symbol("y0")]
    for r in range(R - 1):
        vars_list.extend([sp.Symbol(f"u{r}"), sp.Symbol(f"v{r}")])
    vars_list.append(sp.Symbol(f"v{R-1}"))

    beta = g % p
    gamma = pow(g, p - 2, p)
    inv2 = pow(2, p - 2, p)

    x_st = sp.Integer(0)
    y_st = vars_list[0]
    eqs = []
    for r in range(R):
        cx = x_st + ((13 + 17 * r) % p)
        cy = y_st + ((29 + 23 * r) % p)
        xp = 2 * cx + cy
        yp = cx + cy
        if r < R - 1:
            u = vars_list[1 + 2 * r]
            v = vars_list[2 + 2 * r]
        else:
            v = vars_list[-1]
            u = ((-inv2) % p) * v
        E1 = sp.expand((yp - v) ** alpha + beta * yp ** 2 + gamma - xp)
        E2 = sp.expand((u - xp) - beta * (v ** 2 - yp ** 2) + gamma)
        eqs.extend([E1, E2])
        x_st, y_st = u, v

    gb = sp.groebner(eqs, *vars_list, order="grevlex", domain=sp.GF(p))
    lms = [sp.Poly(poly_g, *vars_list, domain=sp.GF(p)).LM(order="grevlex") for poly_g in gb]
    max_exp = [0] * len(vars_list)
    for lm in lms:
        nz = [i for i, e in enumerate(lm) if e > 0]
        if len(nz) == 1:
            max_exp[nz[0]] = max(max_exp[nz[0]], lm[nz[0]])
    count = 0

    def rec(idx, cur):
        nonlocal count
        if idx == len(vars_list):
            if not any(all(cur[j] >= lm[j] for j in range(len(vars_list))) for lm in lms):
                count += 1
            return
        for e in range(max_exp[idx]):
            rec(idx + 1, cur + (e,))

    rec(0, ())
    max_deg_g = max(sp.Poly(poly_g, *vars_list, domain=sp.GF(p)).total_degree() for poly_g in gb)
    return count, max_deg_g


# ---------------------------------------------------------------------------
# 6. E2 Helper: Skipping Class (2026/306 Eq. 7 & Sec. 6) t=12 Countermeasure
# ---------------------------------------------------------------------------

def run_skipping_class_t12_benchmark(p, alpha, label):
    M4 = [
        [5, 7, 1, 3],
        [4, 6, 1, 1],
        [1, 3, 5, 7],
        [1, 1, 4, 6],
    ]
    P3 = [
        [2, 1, 1],
        [1, 2, 1],
        [1, 1, 2],
    ]

    def kron(A, B):
        ra, ca = len(A), len(A[0])
        rb, cb = len(B), len(B[0])
        out = [[0] * (ca * cb) for _ in range(ra * rb)]
        for i in range(ra):
            for j in range(ca):
                for k in range(rb):
                    for l in range(cb):
                        out[i * rb + k][j * cb + l] = (A[i][j] * B[k][l]) % p
        return out

    def mat_vec(M, v):
        return [sum(M[i][j] * v[j] for j in range(len(v))) % p for i in range(len(M))]

    def solve_lin(A, b):
        n = len(A)
        aug = [list(A[i]) + [b[i] % p] for i in range(n)]
        for col in range(n):
            piv = next((r for r in range(col, n) if aug[r][col] % p != 0), None)
            if piv is None:
                return None
            aug[col], aug[piv] = aug[piv], aug[col]
            inv = pow(aug[col][col], p - 2, p)
            aug[col] = [(x * inv) % p for x in aug[col]]
            for r in range(n):
                if r != col and aug[r][col] != 0:
                    f = aug[r][col]
                    aug[r] = [(aug[r][c] - f * aug[col][c]) % p for c in range(n + 1)]
        return [aug[i][n] for i in range(n)]

    def joint_nullity(M_mat):
        sub = [[(M_mat[i][j] + M_mat[4 + i][j]) % p for j in range(8)] for i in range(4)]
        sub += [[M_mat[8 + i][j] % p for j in range(8)] for i in range(4)]
        rk = 0
        for col in range(8):
            piv = next((r for r in range(rk, 8) if sub[r][col] % p != 0), None)
            if piv is None:
                continue
            sub[rk], sub[piv] = sub[piv], sub[rk]
            inv = pow(sub[rk][col], p - 2, p)
            sub[rk] = [(x * inv) % p for x in sub[rk]]
            for r in range(rk + 1, 8):
                f = sub[r][col]
                if f:
                    sub[r] = [(sub[r][c] - f * sub[rk][c]) % p for c in range(8)]
            rk += 1
        return 8 - rk

    ME_std = kron(P3, M4)
    ME_fix = kron(M4, P3)
    rng = random.Random(2026306 + alpha)
    C0 = [rng.randrange(1, p) for _ in range(12)]
    U0 = solve_lin(
        [[(3 * M4[i][j]) % p for j in range(4)] for i in range(4)],
        [(-(C0[i] + C0[4 + i])) % p for i in range(4)],
    )
    assert U0 is not None

    n_trials = 500
    std_inv = std_const = fix_inv = fix_const = 0
    u2_std_ref = u2_fix_ref = None
    for _ in range(n_trials):
        X = [rng.randrange(0, p) for _ in range(4)]
        inp = [(U0[i] + X[i]) % p for i in range(4)] + [(-X[i]) % p for i in range(4)] + [0, 0, 0, 0]
        y_std = [pow((v + C0[i]) % p, alpha, p) for i, v in enumerate(mat_vec(ME_std, inp))]
        y_fix = [pow((v + C0[i]) % p, alpha, p) for i, v in enumerate(mat_vec(ME_fix, inp))]
        if all((y_std[i] + y_std[4 + i]) % p == 0 for i in range(4)):
            std_inv += 1
        if u2_std_ref is None:
            u2_std_ref = tuple(y_std[8:12])
        if tuple(y_std[8:12]) == u2_std_ref:
            std_const += 1
        if all((y_fix[i] + y_fix[4 + i]) % p == 0 for i in range(4)):
            fix_inv += 1
        if u2_fix_ref is None:
            u2_fix_ref = tuple(y_fix[8:12])
        if tuple(y_fix[8:12]) == u2_fix_ref:
            fix_const += 1

    null_std = joint_nullity(ME_std)
    null_fix = joint_nullity(ME_fix)
    assert std_inv == n_trials and std_const == n_trials and null_std == 4
    assert fix_inv == 0 and null_fix == 0
    return {
        "label": label,
        "alpha": alpha,
        "n_trials": n_trials,
        "std_inv": std_inv,
        "std_const": std_const,
        "null_std": null_std,
        "fix_inv": fix_inv,
        "fix_const": fix_const,
        "null_fix": null_fix,
    }


# ---------------------------------------------------------------------------
# 7. E5 Helper: Beyne et al. (2020/188 Prop. 2) Multiplicative-Subgroup Integral
# ---------------------------------------------------------------------------

def eval_poseidon2_t3_scalar(x0, p, alpha, R_P):
    M_E = [[2, 1, 1], [1, 2, 1], [1, 1, 2]]
    M_I = [[2, 1, 1], [1, 3, 1], [1, 1, 4]]

    def mv(M, v):
        return [sum(M[i][j] * v[j] for j in range(3)) % p for i in range(3)]

    st = mv(M_E, [x0 % p, 11 % p, 29 % p])
    rc0 = [7, 13, 19]
    st = [pow((st[i] + rc0[i]) % p, alpha, p) for i in range(3)]
    st = mv(M_E, st)
    for r in range(R_P):
        st[0] = pow((st[0] + 31 + 7 * r) % p, alpha, p)
        st = mv(M_I, st)
    return st[0]


# ---------------------------------------------------------------------------
# 8. Univariate CICO GCD Root-Finding & Bootstrap OLS
# ---------------------------------------------------------------------------

def up_trim(a):
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def up_mod(a, b, p):
    a = list(a)
    up_trim(a)
    b = up_trim(list(b))
    db = len(b) - 1
    inv_lb = pow(b[-1], p - 2, p)
    while len(a) - 1 >= db and not (len(a) == 1 and a[0] == 0):
        shift = len(a) - 1 - db
        coef = (a[-1] * inv_lb) % p
        for i in range(db + 1):
            a[shift + i] = (a[shift + i] - coef * b[i]) % p
        up_trim(a)
    return a


def up_mul_mod(a, b, mod_poly, p):
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb == 0:
                continue
            out[i + j] = (out[i + j] + ca * cb) % p
    return up_mod(out, mod_poly, p)


def up_powmod_x(exp, mod_poly, p):
    res = [1]
    base = up_mod([0, 1], mod_poly, p)
    e = exp
    while e > 0:
        if e & 1:
            res = up_mul_mod(res, base, mod_poly, p)
        base = up_mul_mod(base, base, mod_poly, p)
        e >>= 1
    return res


def up_gcd(a, b, p):
    a = up_trim(list(a))
    b = up_trim(list(b))
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, up_mod(a, b, p)
    if a[-1] != 0:
        inv = pow(a[-1], p - 2, p)
        a = [(c * inv) % p for c in a]
    return a


def count_roots_gcd(F_poly, p):
    t0 = time.perf_counter()
    xp = up_powmod_x(p, F_poly, p)
    if len(xp) < 2:
        xp.extend([0] * (2 - len(xp)))
    xp[1] = (xp[1] - 1) % p
    g = up_gcd(F_poly, xp, p)
    return len(g) - 1, time.perf_counter() - t0


def bootstrap_ols_slope(xs, ys, n_boot=1000, seed=20261217):
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    n = len(x)

    def fit_slope(xa, ya):
        xm = xa - np.mean(xa)
        ym = ya - np.mean(ya)
        den = float(np.dot(xm, xm))
        return 0.0 if den <= 1e-18 else float(np.dot(xm, ym) / den)

    slope_hat = fit_slope(x, y)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = fit_slope(x[idx], y[idx])
    return slope_hat, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ---------------------------------------------------------------------------
# 9. Track 2: Verbatim-Calibrated Physical AT, DRAM & Landauer Layer (E1, E3)
# ---------------------------------------------------------------------------

def log2_binom(n, k):
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def physical_cost_from_ops_and_bytes(log2_ops, log2_storage_bytes, field_bits):
    """Translate RAM-model ops & storage bytes into physical Landauer, CMOS, 100 MW days, and Brent-Kung AT."""
    log10_2 = math.log10(2.0)
    log10_EB = 18.0
    kB_T_ln2 = 1.380649e-23 * 300.0 * math.log(2.0)  # 2.871e-21 J/bit
    E_land_op = kB_T_ln2 * max(field_bits * field_bits, 1000)
    E_cmos_op = 1.0e-11  # 10 pJ/op dedicated ASIC (Paper 6 Table 7)
    sec_per_day = 86400.0
    P_cluster_W = 1.0e8  # 100 MW

    # Brent-Kung 2D interconnect wire-routing penalty once S > 1 GB on-die SRAM (2^30 B)
    log2_AT_pen = max(0.0, 0.5 * (log2_storage_bytes - 30.0))
    log2_AT_ops = log2_ops + log2_AT_pen

    log10_ram_EB = log2_storage_bytes * log10_2 - log10_EB
    log10_E_land = log2_ops * log10_2 + math.log10(E_land_op)
    log10_E_cmos = log2_ops * log10_2 + math.log10(E_cmos_op)
    log10_days_ram = log10_E_cmos - math.log10(P_cluster_W * sec_per_day)
    log10_days_AT = log2_AT_ops * log10_2 + math.log10(E_cmos_op) - math.log10(P_cluster_W * sec_per_day)
    return {
        "log2_ops": log2_ops,
        "log2_AT_pen": log2_AT_pen,
        "log2_AT_ops": log2_AT_ops,
        "log10_ram_EB": log10_ram_EB,
        "log10_E_land": log10_E_land,
        "log10_days_ram": log10_days_ram,
        "log10_days_AT": log10_days_AT,
    }


def compute_macaulay_physical_row(name, source_tag, field_bits, n_vars, d_reg, row_wt=64, delta_f5=None):
    log2_N = log2_binom(n_vars + d_reg, d_reg)
    # Conservative omega=2.0 (design-spec bound) & sparse Block-Wiedemann (N^2 * row_wt)
    log2_ops_w2 = 2.0 * log2_N
    log2_ops_wied = 2.0 * log2_N + math.log2(row_wt)
    bytes_per_elem = math.ceil(field_bits / 8.0)
    log2_S_wied = log2_N + math.log2(row_wt * bytes_per_elem)
    phys = physical_cost_from_ops_and_bytes(log2_ops_wied, log2_S_wied, field_bits)
    # Bardet-Faugere-Salvy (1312.1655v2 Thm. 2 Table 1) Matrix-F5 exponent log2(B(delta)) * n_vars
    f5_table = {3: 6.16, 5: 8.43, 7: 9.90}
    log2_f5 = f5_table[delta_f5] * n_vars if delta_f5 in f5_table else None
    return {
        "name": name,
        "source": source_tag,
        "field_bits": field_bits,
        "n_vars": n_vars,
        "d_reg": d_reg,
        "log2_N": log2_N,
        "log2_ops_w2": log2_ops_w2,
        "log2_f5": log2_f5,
        **phys,
    }


def compute_freelunch_anemoi_row(label, field_bits, r, alpha, omega=2.81):
    """
    Exact Bariant et al. (2024/347 Def. 15, Prop. 7-8, Eq. 2, Table 6) FreeLunch polyDet
    RAM vs. Brent-Kung AT audit (E3):
      - u = v_r where v_0 = 1, v_{i+1} = v_i + 2*ceil(v_i / alpha)
      - D_H = alpha^r, D_I = u * D_H
      - polyDet RAM ops (Eq. 2): u * log2(u)^2 * D_H^omega
      - Polynomial matrix storage (Lemma 1-2): D_H x D_H matrix of degree-u polynomials
        = D_H^2 * u = D_H * D_I field elements!
    """
    v = 1
    for _ in range(r):
        v = v + 2 * math.ceil(v / alpha)
    u = v
    log2_DH = r * math.log2(alpha)
    log2_DI = math.log2(u) + log2_DH
    log2_pd_eq2 = math.log2(u) + 2.0 * math.log2(math.log2(max(u, 2))) + omega * log2_DH
    bytes_per_elem = math.ceil(field_bits / 8.0)
    log2_S_mat = 2.0 * log2_DH + math.log2(u) + math.log2(bytes_per_elem)
    phys = physical_cost_from_ops_and_bytes(log2_pd_eq2, log2_S_mat, field_bits)
    return {
        "label": label,
        "field_bits": field_bits,
        "r": r,
        "alpha": alpha,
        "u": u,
        "log2_DH": log2_DH,
        "log2_DI": log2_DI,
        **phys,
    }


# ---------------------------------------------------------------------------
# 10. Main Verification Runner (v1.1.0)
# ---------------------------------------------------------------------------

def run_all_benchmarks():
    t_start = time.perf_counter()
    self_path = os.path.abspath(__file__)
    self_sha16 = hashlib.sha256(open(self_path, "rb").read()).hexdigest()[:16]
    backend = "cpp17_sparse_u64+py_bigint" if CPP_RANK_LIB is not None else "python_sparse_bigint"

    print("=== BEGIN PAPER 8 v1.1.0 VERIFICATION SUMMARY ===")
    print(f"SCRIPT: zk_ao_algebraic_benchmark.py v1.1.0 | sha256[:16]={self_sha16} | backend={backend}")

    # ------------------------------------------------------------------
    # MODULE 1: SymPy Symbolic Proofs + E4 Anemoi Conj. 2 Ideal Degree
    # ------------------------------------------------------------------
    print("\n--- [MODULE 1] SYMPY FLYSTEL SYZYGY (D_ff = alpha+1) & ANEMOI CONJ. 2 IDEAL DEGREE (E4) ---")
    x, y, u, v, beta, gamma, t_sym = sp.symbols("x y u v beta gamma t")
    for alpha in (3, 5, 7):
        E1 = sp.expand((y - v) ** alpha + beta * y ** 2 + gamma - x)
        E2 = sp.expand((u - x) - beta * (v ** 2 - y ** 2) + gamma)
        sub_fwd = {
            x: t_sym ** alpha + beta * (v + t_sym) ** 2 + gamma,
            y: v + t_sym,
            u: t_sym ** alpha + beta * v ** 2,
        }
        assert sp.expand(E1.subs(sub_fwd)) == 0 and sp.expand(E2.subs(sub_fwd)) == 0
        E1_hom = (y - v) ** alpha
        E2_hom = beta * (y - v) * (y + v)
        assert sp.expand(beta * (y + v) * E1_hom - (y - v) ** (alpha - 1) * E2_hom) == 0
        comb = sp.expand(beta * (y + v) * E1 - (y - v) ** (alpha - 1) * E2)
        deg_comb = sp.Poly(comb, x, y, u, v).total_degree()
        print(
            f"SYMPY_FLYSTEL: alpha={alpha} | CCZ_exact=True | E1_deg={alpha} | E2_deg=2 | "
            f"hom_syzygy_deg={alpha + 1} (==0: True) | affine_fall_deg={deg_comb} (< {alpha + 1})"
        )

    for desc, pkey, alpha, R in [
        ("Anemoi_l1_KoalaBear_a3_R1", "KoalaBear_31b", 3, 1),
        ("Anemoi_l1_KoalaBear_a3_R2", "KoalaBear_31b", 3, 2),
        ("Anemoi_l1_Mersenne31_a5_R1", "Mersenne31_31b", 5, 1),
        ("Anemoi_l1_BN254_a5_R1", "BN254_254b", 5, 1),
        ("Anemoi_l1_Goldilocks_a7_R1", "Goldilocks_64b", 7, 1),
    ]:
        t0 = time.perf_counter()
        qdim, max_gb_deg = verify_anemoi_conj2_quotient_dim(
            PRODUCTION_PRIMES[pkey], alpha, R, PRIME_GENERATORS[pkey]
        )
        conj2 = (alpha + 2) ** R
        bez = (2 * alpha) ** R
        assert qdim == conj2, f"Conjecture 2 mismatch for {desc}: {qdim} != {conj2}"
        print(
            f"E4_CONJ2: {desc:28s} | dim(R/I)={qdim:2d} == (a+2)^R={conj2:2d} (< Bezout={bez:2d}) | "
            f"max_deg(G)={max_gb_deg} | {(time.perf_counter()-t0)*1000:6.1f} ms"
        )

    # ------------------------------------------------------------------
    # MODULE 2: Test 1 -- Field-Equation Collapse Audit
    # ------------------------------------------------------------------
    print("\n--- [MODULE 2 / TEST 1] FIELD-EQUATION COLLAPSE AUDIT (Rescue-Prime R=1, n=2, a=3, D_semi=5) ---")
    for p_test, label in [
        (5, "Tiny_p5"),
        (11, "Tiny_p11"),
        (17, "Tiny_p17"),
        (23, "Tiny_p23"),
        (PRODUCTION_PRIMES["KoalaBear_31b"], "KoalaBear_31b"),
    ]:
        nv, eqs = build_rescue_prime_cico(p_test, 3, 1)
        _, _, _, qd_no = profile_macaulay_affine_with_field_eqs(eqs, nv, p_test, 6, include_field_eqs=False)
        if p_test <= 23:
            d_fe = 6 if p_test == 5 else (12 if p_test == 11 else 6)
            _, _, _, qd_fe = profile_macaulay_affine_with_field_eqs(eqs, nv, p_test, d_fe, include_field_eqs=True)
            print(
                f"TEST1_FE: {label:14s} | p={p_test:10d} | D_eval={d_fe:2d} | "
                f"quot_no_FE(D=6)={qd_no:2d} (Bezout=9) | quot_with_FE(D={d_fe})={qd_fe:2d} | FE_collapse={p_test <= d_fe}"
            )
        else:
            print(
                f"TEST1_FE: {label:14s} | p={p_test:10d} | D_eval= 6 | "
                f"quot_no_FE(D=6)={qd_no:2d} (Bezout=9) | quot_with_FE=N/A (p>>D) | FE_collapse=False"
            )

    # ------------------------------------------------------------------
    # MODULE 3: Tests 2 & 3 -- Exact Macaulay Profiling (E1) + Integral Caveat (E5)
    # ------------------------------------------------------------------
    print("\n--- [MODULE 3 / TESTS 2 & 3] EXACT MACAULAY PROFILING OVER PRODUCTION ZK PRIMES & CONTROLS (E1) ---")
    macaulay_cases = [
        ("Poseidon2_MI", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 2, "poseidon2_MI", 8, 3),
        ("Poseidon2_MI", "Rand_31b_a3", MATCHED_RANDOM_PRIMES["Rand_31b_a3"], 3, 2, "poseidon2_MI", 8, 3),
        ("Poseidon2_Cauchy", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 2, "cauchy_ME", 8, 3),
        ("Poseidon2_WEAK", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 2, "weak_mds", 8, 3),
        ("Poseidon2_MI", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 3, "poseidon2_MI", 9, 3),
        ("Poseidon2_MI", "Rand_31b_a3", MATCHED_RANDOM_PRIMES["Rand_31b_a3"], 3, 3, "poseidon2_MI", 9, 3),
        ("Poseidon2_WEAK", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 3, "weak_mds", 9, 3),
        ("Poseidon2_MI", "Mersenne31_31b", PRODUCTION_PRIMES["Mersenne31_31b"], 5, 2, "poseidon2_MI", 11, 7),
        ("Poseidon2_MI", "BN254_254b", PRODUCTION_PRIMES["BN254_254b"], 5, 2, "poseidon2_MI", 11, 5),
        ("Poseidon2_MI", "Rand_254b_a5", MATCHED_RANDOM_PRIMES["Rand_254b_a5"], 5, 2, "poseidon2_MI", 11, 5),
        ("Poseidon2_MI", "BabyBear_31b", PRODUCTION_PRIMES["BabyBear_31b"], 7, 2, "poseidon2_MI", 13, 31),
        ("Poseidon2_MI", "Goldilocks_64b", PRODUCTION_PRIMES["Goldilocks_64b"], 7, 2, "poseidon2_MI", 13, 7),
        ("Poseidon2_MI", "Rand_64b_a7", MATCHED_RANDOM_PRIMES["Rand_64b_a7"], 7, 2, "poseidon2_MI", 13, 7),
        ("RescuePrime", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 2, None, 9, 3),
        ("RescuePrime", "Rand_31b_a3", MATCHED_RANDOM_PRIMES["Rand_31b_a3"], 3, 2, None, 9, 3),
        ("RescuePrime", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 3, None, 8, 3),
        ("RescuePrime", "Mersenne31_31b", PRODUCTION_PRIMES["Mersenne31_31b"], 5, 1, None, 10, 7),
        ("RescuePrime", "BN254_254b", PRODUCTION_PRIMES["BN254_254b"], 5, 1, None, 10, 5),
        ("RescuePrime", "Rand_254b_a5", MATCHED_RANDOM_PRIMES["Rand_254b_a5"], 5, 1, None, 10, 5),
        ("RescuePrime", "Goldilocks_64b", PRODUCTION_PRIMES["Goldilocks_64b"], 7, 1, None, 14, 7),
        ("Anemoi_l1_PHT", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 2, None, 8, 3),
        ("Anemoi_l1_PHT", "Rand_31b_a3", MATCHED_RANDOM_PRIMES["Rand_31b_a3"], 3, 2, None, 8, 3),
        ("Anemoi_l1_PHT", "KoalaBear_31b", PRODUCTION_PRIMES["KoalaBear_31b"], 3, 3, None, 8, 3),
        ("Anemoi_l1_PHT", "Mersenne31_31b", PRODUCTION_PRIMES["Mersenne31_31b"], 5, 2, None, 8, 7),
        ("Anemoi_l1_PHT", "BN254_254b", PRODUCTION_PRIMES["BN254_254b"], 5, 2, None, 8, 5),
        ("Anemoi_l1_PHT", "Rand_254b_a5", MATCHED_RANDOM_PRIMES["Rand_254b_a5"], 5, 2, None, 8, 5),
        ("Anemoi_l1_PHT", "BabyBear_31b", PRODUCTION_PRIMES["BabyBear_31b"], 7, 2, None, 9, 31),
        ("Anemoi_l1_PHT", "Goldilocks_64b", PRODUCTION_PRIMES["Goldilocks_64b"], 7, 2, None, 9, 7),
        ("Anemoi_l1_PHT", "Rand_64b_a7", MATCHED_RANDOM_PRIMES["Rand_64b_a7"], 7, 2, None, 9, 7),
    ]

    inv_records = {}
    for prim, pname, pval, alpha, r_param, mode, dmax, g_gen in macaulay_cases:
        t0 = time.perf_counter()
        if prim.startswith("Poseidon2"):
            nv, eqs = build_poseidon2_cico(pval, alpha, r_param, mode=mode)
        elif prim == "RescuePrime":
            nv, eqs = build_rescue_prime_cico(pval, alpha, r_param)
        elif prim == "Anemoi_l1_PHT":
            nv, eqs = build_anemoi_l1_cico(pval, alpha, r_param, g=g_gen)
        degs, d_semi, d_ff, prof = profile_macaulay_hom(eqs, nv, pval, dmax)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        max_cols = max(x[1] for x in prof)
        inv_records[(prim, pname, alpha, r_param)] = tuple((x[0], x[3], x[5]) for x in prof)
        def_str = ",".join(f"{x[0]}:{x[5]}" for x in prof if x[5] > 0) or "0"
        print(
            f"MACAULAY: {prim:16s} | {pname:14s} | a={alpha} | R={r_param} | n={nv} | "
            f"D_semi={d_semi:2d} | D_max={dmax:2d} | cols={max_cols:4d} | D_ff={str(d_ff):>4s} | "
            f"def(D:d)={def_str:20s} | {dt_ms:6.1f} ms"
        )

    inv_pairs = [
        (("Poseidon2_MI", "KoalaBear_31b", 3, 2), ("Poseidon2_MI", "Rand_31b_a3", 3, 2), "Poseidon2_MI 31b NTT vs Rand"),
        (("Poseidon2_MI", "KoalaBear_31b", 3, 2), ("Poseidon2_Cauchy", "KoalaBear_31b", 3, 2), "Poseidon2 M_I vs Cauchy M_E"),
        (("Poseidon2_MI", "BN254_254b", 5, 2), ("Poseidon2_MI", "Rand_254b_a5", 5, 2), "Poseidon2_MI 254b BN254 vs Rand"),
        (("Poseidon2_MI", "Goldilocks_64b", 7, 2), ("Poseidon2_MI", "Rand_64b_a7", 7, 2), "Poseidon2_MI 64b Goldilocks vs Rand"),
        (("RescuePrime", "KoalaBear_31b", 3, 2), ("RescuePrime", "Rand_31b_a3", 3, 2), "RescuePrime 31b NTT vs Rand"),
        (("RescuePrime", "BN254_254b", 5, 1), ("RescuePrime", "Rand_254b_a5", 5, 1), "RescuePrime 254b BN254 vs Rand"),
        (("Anemoi_l1_PHT", "KoalaBear_31b", 3, 2), ("Anemoi_l1_PHT", "Rand_31b_a3", 3, 2), "Anemoi_l1 31b NTT vs Rand"),
        (("Anemoi_l1_PHT", "BN254_254b", 5, 2), ("Anemoi_l1_PHT", "Rand_254b_a5", 5, 2), "Anemoi_l1 254b BN254 vs Rand"),
        (("Anemoi_l1_PHT", "Goldilocks_64b", 7, 2), ("Anemoi_l1_PHT", "Rand_64b_a7", 7, 2), "Anemoi_l1 64b Goldilocks vs Rand"),
    ]
    print("\n--- [TEST 3 ALGEBRAIC INVARIANCE ASSERTIONS (9/9)] ---")
    for k1, k2, desc in inv_pairs:
        eq = inv_records[k1] == inv_records[k2]
        assert eq, f"Invariance failed for {desc}"
        print(f"INVARIANCE_PASS: {desc:36s} -> exact_rank_profile_identical={eq}")

    print("\n--- [E5: BEYNE ET AL. (2020/188 PROP. 2) MULTIPLICATIVE-SUBGROUP INTEGRAL CAVEAT] ---")
    p_kb = PRODUCTION_PRIMES["KoalaBear_31b"]
    p_r31 = MATCHED_RANDOM_PRIMES["Rand_31b_a3"]
    ord_G = 256
    w_sub = pow(PRIME_GENERATORS["KoalaBear_31b"], (p_kb - 1) // ord_G, p_kb)
    G_elems = [pow(w_sub, k, p_kb) for k in range(ord_G)]
    print(
        f"E5_SUBGROUP: KoalaBear_31b v_2(p-1)={two_adic_val(p_kb-1)} (|G|=256 exists) vs "
        f"Rand_31b_a3 v_2(p-1)={two_adic_val(p_r31-1)} (max 2-subgroup={1 << two_adic_val(p_r31-1)})"
    )
    for R_P in (2, 3, 4, 5):
        deg_b = 3 ** (R_P + 1)
        f0 = eval_poseidon2_t3_scalar(0, p_kb, 3, R_P)
        ssum = sum(eval_poseidon2_t3_scalar(gx, p_kb, 3, R_P) for gx in G_elems) % p_kb
        res = (ssum - ord_G * f0) % p_kb
        if deg_b < ord_G:
            assert res == 0
        else:
            assert res != 0
        print(f"E5_INTEGRAL: KoalaBear_31b | |G|=256 | R_P={R_P} | deg=3^{R_P+1}={deg_b:3d} | res={res:10d} | zero_sum={res == 0}")

    # ------------------------------------------------------------------
    # MODULE 4: Test 4 Scaling + E2 Skipping Class Countermeasure Test
    # ------------------------------------------------------------------
    print("\n--- [MODULE 4 / E2] SKIPPING CLASS (2026/306 EQ. 7 & SEC. 6) t=12 MATRIX COUNTERMEASURE ---")
    for pkey, alpha in [("Goldilocks_64b", 7), ("KoalaBear_31b", 3)]:
        sc = run_skipping_class_t12_benchmark(PRODUCTION_PRIMES[pkey], alpha, pkey)
        print(
            f"E2_SKIP: {sc['label']:14s} | a={sc['alpha']} | "
            f"M_E=P3(x)M4: inv={sc['std_inv']}/{sc['n_trials']}, const_b2={sc['std_const']}/{sc['n_trials']}, nullity={sc['null_std']} | "
            f"M_E_bar=M4(x)P3: inv={sc['fix_inv']}/{sc['n_trials']}, const_b2={sc['fix_const']}/{sc['n_trials']}, nullity={sc['null_fix']}"
        )

    print("\n--- [MODULE 4 / TEST 4] UNIVARIATE CICO POSITIVE CONTROL & BOOTSTRAP SCALING CIs ---")
    for R_P in (1, 2, 3, 4):
        f_mi = build_poseidon2_univariate(p_kb, 3, R_P, mode="poseidon2_MI")
        f_wk = build_poseidon2_univariate(p_kb, 3, R_P, mode="weak_subspace")
        n_rt_mi, dt_mi = count_roots_gcd(f_mi, p_kb)
        n_rt_wk, dt_wk = count_roots_gcd(f_wk, p_kb)
        assert len(f_mi) - 1 == 3 ** (R_P + 1) and len(f_wk) - 1 == 3
        print(
            f"UNIV_CONTROL: KoalaBear_31b | a=3 | R_P={R_P} | "
            f"Poseidon2_MI: deg={len(f_mi)-1:3d}, roots={n_rt_mi}, t={dt_mi*1000:6.2f} ms | "
            f"WeakSubspace: deg={len(f_wk)-1:3d} (COLLAPSED!), roots={n_rt_wk}, t={dt_wk*1000:5.2f} ms"
        )

    p_scale_map = [
        (31, PRODUCTION_PRIMES["Mersenne31_31b"], "Mersenne31"),
        (64, find_matched_random_prime(64, 5, 9001), "Rand64_a5"),
        (128, find_matched_random_prime(128, 5, 9002), "Rand128_a5"),
        (254, PRODUCTION_PRIMES["BN254_254b"], "BN254"),
    ]
    xs_l2b, ys_l2t = [], []
    for b_val, p_val, tag in p_scale_map:
        f_u = build_poseidon2_univariate(p_val, 5, 1, mode="poseidon2_MI")
        med_t = float(np.median([count_roots_gcd(f_u, p_val)[1] for _ in range(5)]))
        xs_l2b.append(math.log2(b_val))
        ys_l2t.append(math.log2(med_t))
        print(f"SCALE_P: {tag:12s} | bits={b_val:3d} | deg={len(f_u)-1:2d} | median_t={med_t*1000:8.3f} ms")
    g_hat, g_lo, g_hi = bootstrap_ols_slope(xs_l2b, ys_l2t)
    a_hat, a_lo, a_hi = bootstrap_ols_slope([b for b, _, _ in p_scale_map], ys_l2t)
    print(f"FIT_VS_P: gamma (t~(log2 p)^gamma) = {g_hat:.3f} [{g_lo:.3f}, {g_hi:.3f}] | alpha_exp = {a_hat:.5f} [{a_lo:.5f}, {a_hi:.5f}]")

    xs_l2d, ys_l2td = [], []
    for R_P in (1, 2, 3, 4):
        f_u = build_poseidon2_univariate(p_kb, 3, R_P, mode="poseidon2_MI")
        deg = len(f_u) - 1
        reps = 5 if deg <= 81 else 3
        med_t = float(np.median([count_roots_gcd(f_u, p_kb)[1] for _ in range(reps)]))
        xs_l2d.append(math.log2(deg))
        ys_l2td.append(math.log2(med_t))
        print(f"SCALE_R: KoalaBear_31b | R_P={R_P} | deg={deg:3d} | median_t={med_t*1000:8.3f} ms")
    bd, bd_lo, bd_hi = bootstrap_ols_slope(xs_l2d, ys_l2td)
    print(f"FIT_VS_DEG: t ~ d^beta with beta = {bd:.3f} [{bd_lo:.3f}, {bd_hi:.3f}]")

    # ------------------------------------------------------------------
    # MODULE 5: Track 2 -- Verbatim-Calibrated Physical AT & FreeLunch Audit (E1, E3)
    # ------------------------------------------------------------------
    print("\n--- [MODULE 5A / TRACK 2] VERBATIM-CALIBRATED MACAULAY/F5 PHYSICAL AT CEILINGS (128-BIT) ---")
    prod_rows = [
        # Poseidon2 ABM bounds (2023/323 Eq. 1 & Table 1; 2019/458 App. C.2.2; 2026/306 Plonky3)
        ("Poseidon2-BN254 (t=3,r=2,a=5,R_P=56)", "2023/323 Eq.1", 254, 79, 69, 64, 5),
        ("Poseidon2-Goldilocks (t=12,r=8,a=7,R_P=22)", "2023/323 Eq.1", 64, 114, 61, 64, 7),
        ("Poseidon2-BabyBear (t=16,r=8,a=7,R_P=14)", "2023/323 Eq.1", 31, 134, 53, 64, 7),
        ("Poseidon2-KoalaBear (t=24,r=16,a=3,R_P=23)", "2026/306 Plonky3", 31, 207, 90, 64, 3),
        # Rescue-Prime exact Alg. 7 bounds (2020/1143 p. 9)
        ("RescuePrime-BN254 (m=3,c=1,a=5,N=14)", "2020/1143 Alg.7", 254, 41, 80, 64, 5),
        ("RescuePrime-Goldilocks (m=8,c=4,a=7,N=8)", "2020/1143 Alg.7", 64, 60, 170, 64, 7),
        ("RescuePrime-Goldilocks (m=12,c=4,a=7,N=8)", "2020/1143 Alg.7", 64, 92, 254, 64, 7),
        # Anemoi Modeling 1 (2022/840 Table 1a, Conj. 1, Estimate 2)
        ("Anemoi-128 (l=1,a=3,n_r=21,F_CICO)", "2022/840 Est.2", 254, 42, 43, 64, 3),
        ("Anemoi-128 (l=1,a=5,n_r=21,F_CICO)", "2022/840 Est.2", 254, 42, 44, 64, 5),
        ("Anemoi-127 (l=1,a=5,n_r=19,Sec.5.3)", "2022/840 Sec.5.3", 254, 38, 40, 64, 5),
        ("Anemoi-128 (l=2,a=5,n_r=14,F_CICO)", "2022/840 Est.2", 254, 56, 58, 64, 5),
    ]
    for args in prod_rows:
        c = compute_macaulay_physical_row(*args)
        f5_s = f"2^{c['log2_f5']:6.1f}" if c["log2_f5"] is not None else "N/A"
        print(
            f"TRACK2_MAC: {c['name']:44s} | n={c['n_vars']:3d},D={c['d_reg']:3d} | "
            f"w2=2^{c['log2_ops_w2']:6.2f} | Wied=2^{c['log2_ops']:6.2f} | AT=2^{c['log2_AT_ops']:6.2f} | "
            f"F5={f5_s} | RAM=10^{c['log10_ram_EB']:+6.2f} EB | Days_AT=10^{c['log10_days_AT']:+6.2f}"
        )

    print("\n--- [MODULE 5B / E3] FREELUNCH (2024/347 TABLE 6) ANEMOI polyDet RAM vs. PHYSICAL AT AUDIT ---")
    fl_cases = [
        ("Anemoi-128 l=1 a=3 r=21 (64b)", 64, 21, 3),
        ("Anemoi-128 l=1 a=3 r=21 (254b)", 254, 21, 3),
        ("Anemoi-127 l=1 a=5 r=19 (254b)", 254, 19, 5),
        ("Anemoi-128 l=1 a=5 r=21 (254b)", 254, 21, 5),
        ("Anemoi-128 l=1 a=7 r=20 (254b)", 254, 20, 7),
        ("Anemoi-128 l=1 a=11 r=19 (254b)", 254, 19, 11),
    ]
    for label, fbits, r, alpha in fl_cases:
        fl = compute_freelunch_anemoi_row(label, fbits, r, alpha, omega=2.81)
        print(
            f"E3_FREELUNCH: {fl['label']:32s} | u={fl['u']:6d} | log2(D_H)={fl['log2_DH']:5.2f} | "
            f"log2(D_I)={fl['log2_DI']:5.2f} | RAM_polyDet=2^{fl['log2_ops']:6.2f} | "
            f"AT_pen=+{fl['log2_AT_pen']:5.2f}b -> AT=2^{fl['log2_AT_ops']:6.2f} | "
            f"Mat_RAM=10^{fl['log10_ram_EB']:+5.2f} EB | Land=10^{fl['log10_E_land']:5.2f} J | "
            f"Days(100MW)=10^{fl['log10_days_ram']:+5.2f} (AT:10^{fl['log10_days_AT']:+5.2f})"
        )

    elapsed = time.perf_counter() - t_start
    print(f"\nTOTAL_ELAPSED_S: {elapsed:.2f}")
    print("=== END PAPER 8 v1.1.0 VERIFICATION SUMMARY ===")


if __name__ == "__main__":
    run_all_benchmarks()
