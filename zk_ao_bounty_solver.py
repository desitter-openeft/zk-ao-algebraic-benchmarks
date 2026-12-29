#!/usr/bin/env python3
"""
zk_ao_bounty_solver.py (v1.0.0) -- Paper 8 v2.0 Live Bounty & Frontier CICO Solver
Strictly non-Prony, pure-ASCII, self-verifying end-to-end algebraic CICO root-recovery
harness targeting real production ZK primes (KoalaBear-31b and Mersenne31-31b) up to
the local hardware RAM/time frontier.

Implements three compiled C++17 + OpenMP solver engines with independent pure-Python
forward-permutation verification on every recovered root:
  [Engine A]  Anemoi (l=1, t=2) Algebraic FreeLunch CICO-1 solver (Bariant et al.
              2024/347 Def. 14-15, Prop. 7-8, Lemma 1-2, App. G): quotient-ring
              sysGen + G_SHIFT dense matGen + 4-way blocked Barrett64 NTT polyDet +
              Cantor-Zassenhaus uniSol. Recovers exact verified CICO-1 roots through
              r=5 (alpha=3) and r=3 (alpha=5), probes live r=6 / (a=5, r=4) matGen
              RAM/time walls, and runs an 80-seed subideal spurious-root Wilson CI audit.
  [Engine B1] Full-width t=16 Poseidon2 CICO-1 Skipping Class solver (Merz & Rodriguez
              Garcia 2026/306 Sec. 2.2, Fig. 1, Sec. 3.2, Lemma 3.2): exact ((3,2),[1])
              round skip over KoalaBear-31b (alpha=3, R_F=6, up to R_P=10 / 16 rounds)
              and Mersenne31-31b (alpha=5, R_F=6, up to R_P=6 / 12 rounds, including
              the exact Ethereum Poseidon Initiative (6,4) structure), via Bostan-Schost
              O(d log d) geometric interpolation, 3-prime NTT-CRT, and pure-squaring
              Mersenne-31 Frobenius GCD, plus live M_E_bar = M_4 (x) P_4 countermeasure.
  [Engine B2] Full-width t=16 Poseidon2 Bivariate CICO-2 Resultant solver over
              KoalaBear-31b (alpha=3):
                - Case I  (R_F=4): exact ((2,4),[1,1]) + I4-y-decoupled skip through
                  R_P=7 (11 total rounds, exact deg_y(Res_x) = 3^R_P).
                - Case II (R_F=6): exact 2026/306 App. B ((3,2),[1,6]) skip solved via
                  exact 27x27 multiplication-matrix resultant (deg 162 in mu) through
                  R_P=4 (10 total rounds, exact deg_y(Res_x) = (alpha-1)*alpha^(R_P+5)),
                  plus live M_E_bar = M_4 (x) P_4 countermeasure check.

Usage:
  python3 zk_ao_bounty_solver.py --engine smoke     # Fast (<15s) all-engine verification
  python3 zk_ao_bounty_solver.py --engine a         # Engine A full frontier + r=6 probe + 80-seed CI
  python3 zk_ao_bounty_solver.py --engine b1-kb     # Engine B1 KoalaBear t=16 CICO-1 (8..16 rounds)
  python3 zk_ao_bounty_solver.py --engine b1-m31    # Engine B1 Mersenne-31 t=16 CICO-1 (8..12 rounds)
  python3 zk_ao_bounty_solver.py --engine b2        # Engine B2 KoalaBear t=16 CICO-2 (Case I & II)
  python3 zk_ao_bounty_solver.py --engine all       # Run all engines sequentially
"""

import argparse
import ctypes
import hashlib
import math
import os
import random
import resource
import shutil
import subprocess
import sys
import time

import sympy as sp

# ---------------------------------------------------------------------------
# 1. Production ZK Field Constants & Poseidon2 M_4 Matrix
# ---------------------------------------------------------------------------

P_KOALABEAR = (1 << 31) - (1 << 24) + 1   # 2130706433 = 127 * 2^24 + 1, g = 3
G_KOALABEAR = 3
P_MERSENNE31 = (1 << 31) - 1              # 2147483647, g = 7
G_MERSENNE31 = 7

M4 = [
    [5, 7, 1, 3],
    [4, 6, 1, 1],
    [1, 3, 5, 7],
    [1, 1, 4, 6],
]


# ---------------------------------------------------------------------------
# 2. Unified C++17 + OpenMP Compiled Backend (Engines A, B1, B2)
# ---------------------------------------------------------------------------

_CPP_BACKEND = r"""
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <omp.h>

// Primary KoalaBear modulus (127 * 2^24 + 1) with exact 128-bit Barrett reduction
static constexpr uint32_t MOD_KB = 2130706433u;
static constexpr uint32_t GEN_KB = 3u;
static constexpr uint64_t BARR_KB = (uint64_t)((((__uint128_t)1 << 64)) / MOD_KB);

// 3-prime NTT-CRT moduli (P0*P1*P2 > 2^92 >> 2^82) for arbitrary 31-bit primes
static constexpr uint32_t CRT_P[3] = {2130706433u, 2013265921u, 1811939329u};
static constexpr uint32_t CRT_G[3] = {3u, 31u, 13u};
static constexpr uint64_t CRT_BARR[3] = {
    (uint64_t)((((__uint128_t)1 << 64)) / 2130706433u),
    (uint64_t)((((__uint128_t)1 << 64)) / 2013265921u),
    (uint64_t)((((__uint128_t)1 << 64)) / 1811939329u)
};

static inline uint32_t barrett_kb(uint64_t x) {
    uint64_t q = (uint64_t)(((__uint128_t)x * BARR_KB) >> 64);
    uint64_t r = x - q * MOD_KB;
    if (r >= MOD_KB) r -= MOD_KB;
    if (r >= MOD_KB) r -= MOD_KB;
    return (uint32_t)r;
}
static inline uint32_t barrett_gen(uint64_t x, uint32_t mod, uint64_t barr) {
    uint64_t q = (uint64_t)(((__uint128_t)x * barr) >> 64);
    uint64_t r = x - q * mod;
    if (r >= mod) r -= mod;
    if (r >= mod) r -= mod;
    return (uint32_t)r;
}

static inline uint32_t add_kb(uint32_t a, uint32_t b) { uint32_t s = a + b; return s >= MOD_KB ? s - MOD_KB : s; }
static inline uint32_t sub_kb(uint32_t a, uint32_t b) { return a >= b ? a - b : a + MOD_KB - b; }
static inline uint32_t mul_kb(uint32_t a, uint32_t b) { return barrett_kb((uint64_t)a * b); }
static inline uint32_t pow_kb(uint32_t a, uint64_t e) {
    uint32_t r = 1;
    while (e > 0) { if (e & 1) r = mul_kb(r, a); a = mul_kb(a, a); e >>= 1; }
    return r;
}

static inline uint32_t add_m(uint32_t a, uint32_t b, uint32_t m) { uint32_t s = a + b; return s >= m ? s - m : s; }
static inline uint32_t sub_m(uint32_t a, uint32_t b, uint32_t m) { return a >= b ? a - b : a + m - b; }
static inline uint32_t mul_m(uint32_t a, uint32_t b, uint32_t m) {
    if (m == MOD_KB) return barrett_kb((uint64_t)a * b);
    if (m == 2147483647u) {
        uint64_t x = (uint64_t)a * b;
        uint64_t r = (x & 2147483647u) + (x >> 31);
        if (r >= 2147483647u) r -= 2147483647u;
        if (r >= 2147483647u) r -= 2147483647u;
        return (uint32_t)r;
    }
    return (uint32_t)(((uint64_t)a * (uint64_t)b) % m);
}
static inline uint32_t pow_m(uint32_t a, uint64_t e, uint32_t m) {
    uint32_t r = 1;
    while (e > 0) { if (e & 1) r = mul_m(r, a, m); a = mul_m(a, a, m); e >>= 1; }
    return r;
}
static inline uint32_t sbox_m(uint32_t x, int alpha, uint32_t m) {
    uint32_t x2 = mul_m(x, x, m);
    if (alpha == 3) return mul_m(x2, x, m);
    uint32_t x4 = mul_m(x2, x2, m);
    return mul_m(x4, x, m);
}

// Fast radix-2 NTT with Barrett reduction
static void ntt_crt(std::vector<uint32_t>& a, bool invert, int idx) {
    const uint32_t mod = CRT_P[idx];
    const uint32_t root = CRT_G[idx];
    const uint64_t barr = CRT_BARR[idx];
    size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        uint32_t wlen = pow_m(root, (mod - 1) / len, mod);
        if (invert) wlen = pow_m(wlen, mod - 2, mod);
        size_t half = len >> 1;
        if (len >= 4096) {
            std::vector<uint32_t> wp(half, 1);
            for (size_t j = 1; j < half; ++j) wp[j] = barrett_gen((uint64_t)wp[j - 1] * wlen, mod, barr);
            for (size_t i = 0; i < n; i += len) {
                for (size_t j = 0; j < half; ++j) {
                    uint32_t u = a[i + j];
                    uint32_t v = barrett_gen((uint64_t)a[i + j + half] * wp[j], mod, barr);
                    a[i + j] = add_m(u, v, mod);
                    a[i + j + half] = sub_m(u, v, mod);
                }
            }
        } else {
            for (size_t i = 0; i < n; i += len) {
                uint32_t w = 1;
                for (size_t j = 0; j < half; ++j) {
                    uint32_t u = a[i + j];
                    uint32_t v = barrett_gen((uint64_t)a[i + j + half] * w, mod, barr);
                    a[i + j] = add_m(u, v, mod);
                    a[i + j + half] = sub_m(u, v, mod);
                    w = barrett_gen((uint64_t)w * wlen, mod, barr);
                }
            }
        }
    }
    if (invert) {
        uint32_t inv_n = pow_m((uint32_t)n, mod - 2, mod);
        for (uint32_t& x : a) x = barrett_gen((uint64_t)x * inv_n, mod, barr);
    }
}

using Poly = std::vector<uint32_t>;
static void poly_trim(Poly& a) { while (a.size() > 1 && a.back() == 0) a.pop_back(); if (a.empty()) a.push_back(0); }

static Poly poly_mul_any(const Poly& a, const Poly& b, uint32_t mod) {
    if ((a.size() == 1 && a[0] == 0) || (b.size() == 1 && b[0] == 0)) return {0};
    size_t res_sz = a.size() + b.size() - 1;
    if (a.size() < 48 || b.size() < 48) {
        Poly c(res_sz, 0);
        for (size_t i = 0; i < a.size(); ++i) {
            if (!a[i]) continue;
            uint32_t ai = a[i];
            for (size_t j = 0; j < b.size(); ++j)
                c[i + j] = add_m(c[i + j], mul_m(ai, b[j], mod), mod);
        }
        poly_trim(c); return c;
    }
    size_t n = 1; while (n < res_sz) n <<= 1;
    if (mod == MOD_KB) {
        std::vector<uint32_t> fa(a.begin(), a.end()), fb(b.begin(), b.end());
        fa.resize(n, 0); fb.resize(n, 0);
        ntt_crt(fa, false, 0); ntt_crt(fb, false, 0);
        for (size_t i = 0; i < n; ++i) fa[i] = mul_kb(fa[i], fb[i]);
        ntt_crt(fa, true, 0);
        fa.resize(res_sz); poly_trim(fa); return fa;
    }
    std::vector<uint32_t> r[3];
    #pragma omp parallel for if(n >= 4096) num_threads(3)
    for (int t = 0; t < 3; ++t) {
        uint32_t pt = CRT_P[t];
        uint64_t bt = CRT_BARR[t];
        std::vector<uint32_t> fa(n, 0), fb(n, 0);
        for (size_t i = 0; i < a.size(); ++i) fa[i] = a[i] >= pt ? a[i] - pt : a[i];
        for (size_t i = 0; i < b.size(); ++i) fb[i] = b[i] >= pt ? b[i] - pt : b[i];
        ntt_crt(fa, false, t); ntt_crt(fb, false, t);
        for (size_t i = 0; i < n; ++i) fa[i] = barrett_gen((uint64_t)fa[i] * fb[i], pt, bt);
        ntt_crt(fa, true, t);
        r[t] = std::move(fa);
    }
    const uint32_t p0 = CRT_P[0], p1 = CRT_P[1], p2 = CRT_P[2];
    const uint32_t inv_p0_p1 = pow_m(p0 % p1, p1 - 2, p1);
    const uint32_t inv_p0p1_p2 = pow_m((uint32_t)(((uint64_t)p0 * p1) % p2), p2 - 2, p2);
    const uint32_t p0_mod = p0 % mod;
    const uint32_t p0p1_mod = (uint32_t)(((uint64_t)p0 % mod) * (p1 % mod) % mod);
    Poly out(res_sz);
    for (size_t i = 0; i < res_sz; ++i) {
        uint32_t r0 = r[0][i], r1 = r[1][i], r2 = r[2][i];
        uint32_t k1 = barrett_gen((uint64_t)sub_m(r1, r0 >= p1 ? r0 - p1 : r0, p1) * inv_p0_p1, p1, CRT_BARR[1]);
        uint32_t x01_p2 = barrett_gen((uint64_t)r0 + (uint64_t)k1 * p0, p2, CRT_BARR[2]);
        uint32_t k2 = barrett_gen((uint64_t)sub_m(r2, x01_p2, p2) * inv_p0p1_p2, p2, CRT_BARR[2]);
        uint64_t val = (r0 % mod) + (uint64_t)k1 * p0_mod + (uint64_t)k2 * p0p1_mod;
        out[i] = (uint32_t)(val % mod);
    }
    poly_trim(out); return out;
}

static Poly poly_sub_any(const Poly& a, const Poly& b, uint32_t mod) {
    Poly c(std::max(a.size(), b.size()), 0);
    for (size_t i = 0; i < a.size(); ++i) c[i] = add_m(c[i], a[i], mod);
    for (size_t i = 0; i < b.size(); ++i) c[i] = sub_m(c[i], b[i], mod);
    poly_trim(c); return c;
}

static Poly poly_inv_trunc_any(const Poly& a, size_t k, uint32_t mod) {
    Poly g = {pow_m(a[0], mod - 2, mod)};
    for (size_t m = 1; m < k; m <<= 1) {
        size_t m2 = std::min(k, m << 1);
        Poly a_cut(a.begin(), a.begin() + std::min(a.size(), m2));
        Poly prod = poly_mul_any(a_cut, g, mod);
        if (prod.size() > m2) prod.resize(m2);
        Poly two_minus(prod.size(), 0);
        for (size_t i = 0; i < prod.size(); ++i) two_minus[i] = prod[i] ? mod - prod[i] : 0;
        two_minus[0] = add_m(two_minus[0], 2, mod);
        g = poly_mul_any(g, two_minus, mod);
        if (g.size() > m2) g.resize(m2);
    }
    g.resize(k, 0); return g;
}

static Poly poly_mod_fast_any(const Poly& a, const Poly& b, const Poly& b_rev_inv, uint32_t mod) {
    if (a.size() < b.size()) return a;
    size_t da = a.size() - 1, db = b.size() - 1;
    if (db < 64 || da - db < 64) {
        Poly r = a;
        uint32_t inv_lb = pow_m(b.back(), mod - 2, mod);
        while (r.size() >= b.size() && !(r.size() == 1 && r[0] == 0)) {
            size_t sh = r.size() - b.size();
            uint32_t neg_c = sub_m(0, mul_m(r.back(), inv_lb, mod), mod);
            for (size_t i = 0; i < b.size(); ++i)
                r[sh + i] = add_m(r[sh + i], mul_m(neg_c, b[i], mod), mod);
            poly_trim(r);
        }
        return r;
    }
    size_t qlen = da - db + 1;
    Poly a_rev(qlen);
    for (size_t i = 0; i < qlen; ++i) a_rev[i] = a[da - i];
    Poly inv_cut(b_rev_inv.begin(), b_rev_inv.begin() + std::min(b_rev_inv.size(), qlen));
    Poly q_rev = poly_mul_any(a_rev, inv_cut, mod);
    q_rev.resize(qlen, 0);
    Poly q(qlen);
    for (size_t i = 0; i < qlen; ++i) q[i] = q_rev[qlen - 1 - i];
    poly_trim(q);
    Poly r = poly_sub_any(a, poly_mul_any(q, b, mod), mod);
    poly_trim(r); return r;
}

static Poly poly_mod_any(const Poly& a, const Poly& b, uint32_t mod) {
    if (a.size() < b.size()) return a;
    size_t da = a.size() - 1, db = b.size() - 1;
    if (db < 64 || da - db < 64) { Poly d; return poly_mod_fast_any(a, b, d, mod); }
    Poly b_rev(b.rbegin(), b.rend());
    Poly b_rev_inv = poly_inv_trunc_any(b_rev, da - db + 1, mod);
    return poly_mod_fast_any(a, b, b_rev_inv, mod);
}

static Poly poly_gcd_any(Poly a, Poly b, uint32_t mod) {
    poly_trim(a); poly_trim(b);
    while (!(b.size() == 1 && b[0] == 0)) { Poly r = poly_mod_any(a, b, mod); a = std::move(b); b = std::move(r); }
    if (a.back() != 0) { uint32_t inv = pow_m(a.back(), mod - 2, mod); for (uint32_t& c : a) c = mul_m(c, inv, mod); }
    return a;
}

static Poly poly_powmod_any(Poly base, uint64_t exp, const Poly& modp, uint32_t mod) {
    Poly b_rev(modp.rbegin(), modp.rend());
    Poly b_rev_inv = (modp.size() > 64) ? poly_inv_trunc_any(b_rev, modp.size(), mod) : Poly{};
    Poly res = {1};
    base = poly_mod_fast_any(base, modp, b_rev_inv, mod);
    while (exp > 0) {
        if (exp & 1) res = poly_mod_fast_any(poly_mul_any(res, base, mod), modp, b_rev_inv, mod);
        base = poly_mod_fast_any(poly_mul_any(base, base, mod), modp, b_rev_inv, mod);
        exp >>= 1;
    }
    return res;
}

static Poly poly_frobenius_gcd(const Poly& F, uint32_t mod) {
    if (mod == 2147483647u) {
        // Pure-squaring Mersenne-31 trick: x^(2^31) - x^2 = x*(x^p - x)
        Poly b_rev(F.rbegin(), F.rend());
        Poly b_rev_inv = (F.size() > 64) ? poly_inv_trunc_any(b_rev, F.size(), mod) : Poly{};
        Poly cur = {0, 1};
        for (int s = 0; s < 31; ++s) cur = poly_mod_fast_any(poly_mul_any(cur, cur, mod), F, b_rev_inv, mod);
        if (cur.size() < 3) cur.resize(3, 0);
        cur[2] = sub_m(cur[2], 1, mod);
        poly_trim(cur);
        cur = poly_mod_fast_any(cur, F, b_rev_inv, mod);
        return poly_gcd_any(F, cur, mod);
    }
    Poly xp = poly_powmod_any({0, 1}, mod, F, mod);
    if (xp.size() < 2) xp.resize(2, 0);
    xp[1] = sub_m(xp[1], 1, mod);
    poly_trim(xp);
    return poly_gcd_any(F, xp, mod);
}

static void cz_split_any(const Poly& f, std::vector<uint32_t>& roots, uint32_t mod, uint64_t& rng_state) {
    if (f.size() <= 1) return;
    if (f.size() == 2) { roots.push_back(mul_m(sub_m(0, f[0], mod), pow_m(f[1], mod - 2, mod), mod)); return; }
    if (f[0] == 0) {
        roots.push_back(0);
        Poly q(f.begin() + 1, f.end()); poly_trim(q);
        cz_split_any(q, roots, mod, rng_state); return;
    }
    while (true) {
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t delta = (uint32_t)((rng_state >> 32) % mod);
        Poly g = poly_powmod_any({delta, 1}, (mod - 1) / 2, f, mod);
        g[0] = sub_m(g[0], 1, mod); poly_trim(g);
        Poly d = poly_gcd_any(f, g, mod);
        if (d.size() > 1 && d.size() < f.size()) {
            Poly f_rev(f.rbegin(), f.rend()), d_rev(d.rbegin(), d.rend());
            size_t qlen = f.size() - d.size() + 1;
            Poly d_inv = poly_inv_trunc_any(d_rev, qlen, mod);
            Poly q_rev = poly_mul_any(Poly(f_rev.begin(), f_rev.begin() + qlen), d_inv, mod);
            q_rev.resize(qlen, 0);
            Poly q(qlen);
            for (size_t i = 0; i < qlen; ++i) q[i] = q_rev[qlen - 1 - i];
            poly_trim(q);
            cz_split_any(d, roots, mod, rng_state);
            cz_split_any(q, roots, mod, rng_state);
            return;
        }
    }
}

// Bostan-Schost O(d log d) geometric-progression interpolation
static Poly interpolate_geometric(const std::vector<uint32_t>& y, uint32_t q, uint32_t mod) {
    size_t d = y.size() - 1;
    uint32_t q_inv = pow_m(q, mod - 2, mod);
    std::vector<uint32_t> qp(2 * d + 2, 1), q_tri(2 * d + 2, 1), q_tri_inv(d + 2, 1);
    for (size_t k = 1; k <= 2 * d + 1; ++k) qp[k] = mul_m(qp[k - 1], q, mod);
    for (size_t k = 1; k <= 2 * d + 1; ++k) q_tri[k] = mul_m(q_tri[k - 1], qp[k - 1], mod);
    uint32_t q_inv_cur = 1;
    for (size_t k = 1; k <= d + 1; ++k) {
        q_tri_inv[k] = mul_m(q_tri_inv[k - 1], q_inv_cur, mod);
        q_inv_cur = mul_m(q_inv_cur, q_inv, mod);
    }
    std::vector<uint32_t> Fq(d + 2, 1), Fq_inv(d + 2, 1);
    for (size_t k = 1; k <= d + 1; ++k) Fq[k] = mul_m(Fq[k - 1], sub_m(qp[k], 1, mod), mod);
    Fq_inv[d + 1] = pow_m(Fq[d + 1], mod - 2, mod);
    for (size_t k = d + 1; k >= 1; --k) Fq_inv[k - 1] = mul_m(Fq_inv[k], sub_m(qp[k], 1, mod), mod);

    uint32_t q_inv_Cd2 = q_tri_inv[d];
    Poly A_rev(d + 1, 0);
    for (size_t k = 0; k <= d; ++k) {
        uint32_t inv_W = mul_m(mul_m(q_inv_Cd2, q_tri[d - k], mod), mul_m(Fq_inv[k], Fq_inv[d - k], mod), mod);
        if ((d - k) & 1) inv_W = inv_W ? mod - inv_W : 0;
        uint32_t uk = mul_m(y[k], inv_W, mod);
        A_rev[d - k] = mul_m(uk, q_tri_inv[k], mod);
    }
    Poly B(2 * d + 1);
    for (size_t s = 0; s <= 2 * d; ++s) B[s] = q_tri[s];
    Poly conv = poly_mul_any(A_rev, B, mod);
    Poly S(d + 1, 0);
    for (size_t m = 0; m <= d; ++m) {
        uint32_t cv = (d + m < conv.size()) ? conv[d + m] : 0;
        S[m] = mul_m(cv, q_tri_inv[m], mod);
    }
    Poly P_rev(d + 1, 0);
    for (size_t m = 0; m <= d; ++m) {
        uint32_t c = mul_m(q_tri[m], mul_m(Fq[d + 1], mul_m(Fq_inv[m], Fq_inv[d + 1 - m], mod), mod), mod);
        if (m & 1) c = c ? mod - c : 0;
        P_rev[m] = c;
    }
    Poly F_rev = poly_mul_any(P_rev, S, mod);
    Poly F(d + 1, 0);
    for (size_t i = 0; i <= d; ++i) F[i] = (d - i < F_rev.size()) ? F_rev[d - i] : 0;
    poly_trim(F); return F;
}

static uint32_t poly_res_scalar_any(Poly a, Poly b, uint32_t mod) {
    poly_trim(a); poly_trim(b);
    if ((a.size() == 1 && a[0] == 0) || (b.size() == 1 && b[0] == 0)) return 0;
    uint32_t res = 1;
    while (b.size() > 1) {
        size_t da = a.size() - 1, db = b.size() - 1;
        Poly r = a;
        uint32_t inv_lb = pow_m(b.back(), mod - 2, mod);
        while (r.size() >= b.size() && !(r.size() == 1 && r[0] == 0)) {
            size_t sh = r.size() - b.size();
            uint32_t neg_c = sub_m(0, mul_m(r.back(), inv_lb, mod), mod);
            for (size_t i = 0; i < b.size(); ++i)
                r[sh + i] = add_m(r[sh + i], mul_m(neg_c, b[i], mod), mod);
            poly_trim(r);
        }
        if (r.size() == 1 && r[0] == 0) return 0;
        size_t dr = r.size() - 1;
        if ((da & 1) && (db & 1)) res = res ? mod - res : 0;
        res = mul_m(res, pow_m(b.back(), da - dr, mod), mod);
        a = std::move(b); b = std::move(r);
    }
    return mul_m(res, pow_m(b[0], a.size() - 1, mod), mod);
}

// 4-way blocked lazy-Barrett determinant over KoalaBear
static uint32_t det_blocked4_kb(uint32_t* mat, int n) {
    uint32_t det = 1;
    int i = 0;
    while (i < n) {
        int b = std::min(4, n - i);
        for (int p = 0; p < b; ++p) {
            int col = i + p;
            int piv = col;
            while (piv < n && mat[piv * n + col] == 0) ++piv;
            if (piv == n) return 0;
            if (piv != col) {
                uint32_t* rc = mat + col * n;
                uint32_t* rp = mat + piv * n;
                for (int j = col; j < n; ++j) std::swap(rc[j], rp[j]);
                det = det ? MOD_KB - det : 0;
            }
            uint32_t diag = mat[col * n + col];
            det = mul_kb(det, diag);
            uint32_t inv_d = pow_kb(diag, MOD_KB - 2);
            uint32_t* row_c = mat + col * n;
            for (int j = col + 1; j < n; ++j) row_c[j] = mul_kb(row_c[j], inv_d);
            for (int r = col + 1; r < i + b; ++r) {
                uint32_t* row_r = mat + r * n;
                uint32_t f = row_r[col];
                if (!f) continue;
                uint64_t neg_f = MOD_KB - f;
                for (int j = col + 1; j < n; ++j)
                    row_r[j] = barrett_kb((uint64_t)row_r[j] + neg_f * row_c[j]);
            }
            for (int r = i + b; r < n; ++r) {
                uint32_t* row_r = mat + r * n;
                uint32_t f = row_r[col];
                if (!f) continue;
                uint64_t neg_f = MOD_KB - f;
                for (int j = col + 1; j < i + b; ++j)
                    row_r[j] = barrett_kb((uint64_t)row_r[j] + neg_f * row_c[j]);
            }
        }
        int j_start = i + b;
        if (b == 4 && j_start < n) {
            const uint32_t* p0 = mat + (i + 0) * n;
            const uint32_t* p1 = mat + (i + 1) * n;
            const uint32_t* p2 = mat + (i + 2) * n;
            const uint32_t* p3 = mat + (i + 3) * n;
            for (int r = j_start; r < n; ++r) {
                uint32_t* rr = mat + r * n;
                uint64_t f0 = rr[i + 0] ? (MOD_KB - rr[i + 0]) : 0;
                uint64_t f1 = rr[i + 1] ? (MOD_KB - rr[i + 1]) : 0;
                uint64_t f2 = rr[i + 2] ? (MOD_KB - rr[i + 2]) : 0;
                uint64_t f3 = rr[i + 3] ? (MOD_KB - rr[i + 3]) : 0;
                for (int j = j_start; j < n; ++j) {
                    uint64_t acc = (uint64_t)rr[j] + f0 * p0[j] + f1 * p1[j] + f2 * p2[j] + f3 * p3[j];
                    rr[j] = barrett_kb(acc);
                }
            }
        }
        i += b;
    }
    return det;
}

// --- Engine A: Quotient Ring R/<p_1..p_r> for Anemoi l=1 FreeLunch ---
struct QuoElem {
    int DH;
    std::vector<Poly> c;
    QuoElem(int dh = 0) : DH(dh), c(dh) {}
};
static inline void q_add_poly(Poly& dst, const Poly& src, uint32_t scale) {
    if (src.empty() || !scale) return;
    if (dst.size() < src.size()) dst.resize(src.size(), 0);
    uint64_t s = scale;
    for (size_t k = 0; k < src.size(); ++k) if (src[k]) dst[k] = barrett_kb((uint64_t)dst[k] + s * src[k]);
    while (!dst.empty() && dst.back() == 0) dst.pop_back();
}
static inline void q_add_poly_shift(Poly& dst, const Poly& src, uint32_t scale, size_t sh) {
    if (src.empty() || !scale) return;
    size_t need = src.size() + sh;
    if (dst.size() < need) dst.resize(need, 0);
    uint64_t s = scale;
    for (size_t k = 0; k < src.size(); ++k) if (src[k]) dst[k + sh] = barrett_kb((uint64_t)dst[k + sh] + s * src[k]);
    while (!dst.empty() && dst.back() == 0) dst.pop_back();
}
static inline void q_add_mul_poly(Poly& dst, const Poly& a, const Poly& b) {
    if (a.empty() || b.empty()) return;
    size_t need = a.size() + b.size() - 1;
    if (dst.size() < need) dst.resize(need, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i]) continue;
        uint64_t ai = a[i];
        for (size_t j = 0; j < b.size(); ++j) if (b[j]) dst[i + j] = barrett_kb((uint64_t)dst[i + j] + ai * b[j]);
    }
    while (!dst.empty() && dst.back() == 0) dst.pop_back();
}

struct QuoRing {
    int r, alpha, DH;
    std::vector<int> pow_a;
    std::vector<QuoElem> pi_red;
    QuoRing(int r_, int a_) : r(r_), alpha(a_) {
        pow_a.resize(r + 1, 1);
        for (int i = 1; i <= r; ++i) pow_a[i] = pow_a[i - 1] * alpha;
        DH = pow_a[r];
        pi_red.resize(r + 1, QuoElem(DH));
    }
    QuoElem mul_xi(const QuoElem& A, int i) const {
        QuoElem out(DH);
        int stride = pow_a[i - 1];
        std::unordered_map<int, QuoElem> by_hi;
        for (int h = 0; h < DH; ++h) {
            if (A.c[h].empty()) continue;
            int ei = (h / stride) % alpha;
            if (ei < alpha - 1) q_add_poly(out.c[h + stride], A.c[h], 1);
            else {
                int h_base = h - (alpha - 1) * stride;
                int h_lo = h_base % stride, h_hi = h_base - h_lo;
                auto it = by_hi.find(h_hi);
                if (it == by_hi.end()) it = by_hi.emplace(h_hi, QuoElem(stride)).first;
                q_add_poly(it->second.c[h_lo], A.c[h], 1);
            }
        }
        for (const auto& grp : by_hi) {
            QuoElem prod = mul_sub(grp.second, pi_red[i], i - 1);
            for (int hl = 0; hl < stride; ++hl) if (!prod.c[hl].empty()) q_add_poly(out.c[grp.first + hl], prod.c[hl], 1);
        }
        return out;
    }
    QuoElem mul_sub(const QuoElem& A, const QuoElem& B, int k) const {
        int sz = pow_a[k];
        QuoElem res(sz);
        if (k == 0) { if (!A.c[0].empty() && !B.c[0].empty()) q_add_mul_poly(res.c[0], A.c[0], B.c[0]); return res; }
        int nnzA = 0, nnzB = 0;
        for (int h = 0; h < sz; ++h) { if (!A.c[h].empty()) ++nnzA; if (!B.c[h].empty()) ++nnzB; }
        if (!nnzA || !nnzB) return res;
        int sub_sz = pow_a[k - 1];
        std::vector<QuoElem> Ae(alpha, QuoElem(sub_sz)), Be(alpha, QuoElem(sub_sz));
        for (int e = 0; e < alpha; ++e)
            for (int h = 0; h < sub_sz; ++h) {
                if (!A.c[e * sub_sz + h].empty()) Ae[e].c[h] = A.c[e * sub_sz + h];
                if (!B.c[e * sub_sz + h].empty()) Be[e].c[h] = B.c[e * sub_sz + h];
            }
        std::vector<QuoElem> Ce(2 * alpha - 1, QuoElem(sub_sz));
        for (int e1 = 0; e1 < alpha; ++e1)
            for (int e2 = 0; e2 < alpha; ++e2) {
                QuoElem p = mul_sub(Ae[e1], Be[e2], k - 1);
                for (int h = 0; h < sub_sz; ++h) if (!p.c[h].empty()) q_add_poly(Ce[e1 + e2].c[h], p.c[h], 1);
            }
        for (int e = 2 * alpha - 2; e >= alpha; --e) {
            bool any = false;
            for (int h = 0; h < sub_sz; ++h) if (!Ce[e].c[h].empty()) { any = true; break; }
            if (!any) continue;
            QuoElem red = mul_sub(Ce[e], pi_red[k], k - 1);
            for (int h = 0; h < sub_sz; ++h) if (!red.c[h].empty()) q_add_poly(Ce[e - alpha].c[h], red.c[h], 1);
        }
        for (int e = 0; e < alpha; ++e)
            for (int h = 0; h < sub_sz; ++h)
                if (!Ce[e].c[h].empty()) res.c[e * sub_sz + h] = std::move(Ce[e].c[h]);
        return res;
    }
};

static inline void apply_M4_any(uint32_t* v, uint32_t mod) {
    uint64_t a = v[0], b = v[1], c = v[2], d = v[3];
    if (mod == MOD_KB) {
        v[0] = barrett_kb(5*a + 7*b +   c + 3*d);
        v[1] = barrett_kb(4*a + 6*b +   c +   d);
        v[2] = barrett_kb(  a + 3*b + 5*c + 7*d);
        v[3] = barrett_kb(  a +   b + 4*c + 6*d);
    } else {
        v[0] = (uint32_t)((5*a + 7*b +   c + 3*d) % mod);
        v[1] = (uint32_t)((4*a + 6*b +   c +   d) % mod);
        v[2] = (uint32_t)((  a + 3*b + 5*c + 7*d) % mod);
        v[3] = (uint32_t)((  a +   b + 4*c + 6*d) % mod);
    }
}
static inline void apply_ME_t16_any(uint32_t* st, uint32_t mod) {
    for (int k = 0; k < 4; ++k) apply_M4_any(st + 4 * k, mod);
    uint32_t sums[4];
    for (int j = 0; j < 4; ++j) {
        uint64_t s = (uint64_t)st[j] + st[4 + j] + st[8 + j] + st[12 + j];
        sums[j] = (mod == MOD_KB) ? barrett_kb(s) : (uint32_t)(s % mod);
    }
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j) st[4 * k + j] = add_m(st[4 * k + j], sums[j], mod);
}

extern "C" {

// ===================== ENGINE A EXPORT =====================
int engine_a_anemoi_freelunch(
    int r, int alpha,
    const uint32_t* cs, const uint32_t* ds,
    int polydet_sample_pts,
    int* out_u, int* out_DH, int* out_DI,
    double* out_times, double* out_mem_mb,
    uint32_t* out_roots, int max_roots
) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    uint32_t a = GEN_KB, inv_a = pow_kb(a, MOD_KB - 2);
    QuoRing qr(r, alpha);
    int DH = qr.DH;
    QuoElem z0(DH), z1(DH);
    z1.c[0] = {0, 1};
    for (int i = 1; i <= r; ++i) {
        QuoElem z0c = z0, z1c = z1;
        q_add_poly(z0c.c[0], {cs[i - 1]}, 1);
        q_add_poly(z1c.c[0], {ds[i - 1]}, 1);
        QuoElem P_prev = z1c;
        for (int h = 0; h < DH; ++h) q_add_poly(P_prev.c[h], z0c.c[h], 2);
        QuoElem Q_prev = z0c;
        for (int h = 0; h < DH; ++h) q_add_poly(Q_prev.c[h], z1c.c[h], 1);

        QuoElem Q_sub(qr.pow_a[i - 1]);
        for (int h = 0; h < qr.pow_a[i - 1]; ++h) Q_sub.c[h] = Q_prev.c[h];
        QuoElem Q2 = qr.mul_sub(Q_sub, Q_sub, i - 1);

        QuoElem tail(DH);
        uint32_t neg_a = sub_kb(0, a);
        for (int h = 0; h < qr.pow_a[i - 1]; ++h) {
            q_add_poly(tail.c[h], P_prev.c[h], 1);
            q_add_poly(tail.c[h], Q2.c[h], neg_a);
        }
        q_add_poly(tail.c[0], {sub_kb(0, inv_a)}, 1);
        qr.pi_red[i] = std::move(tail);

        int stride = qr.pow_a[i - 1];
        z0 = P_prev;
        uint32_t neg_2a = sub_kb(0, mul_kb(2, a));
        for (int h = 0; h < stride; ++h) q_add_poly(z0.c[h + stride], Q_prev.c[h], neg_2a);
        q_add_poly(z0.c[2 * stride], {a}, 1);
        q_add_poly(z0.c[0], {sub_kb(0, inv_a)}, 1);
        z1 = Q_prev;
        q_add_poly(z1.c[stride], {MOD_KB - 1}, 1);
    }

    QuoElem g = z1;
    for (int h = 0; h < DH; ++h) q_add_poly(g.c[h], z0.c[h], 2);
    std::vector<int> u_seq(r + 1, 0), k_seq(r + 1, 0);
    u_seq[r] = 1;
    for (int i = r; i >= 1; --i) {
        int ki = (alpha - (u_seq[i] % alpha)) % alpha;
        k_seq[i] = ki;
        u_seq[i - 1] = u_seq[i] + 2 * (u_seq[i] + ki) / alpha;
    }
    int u = u_seq[0], DI = u * DH;
    *out_u = u; *out_DH = DH; *out_DI = DI;
    for (int i = r; i >= 1; --i)
        for (int step = 0; step < k_seq[i]; ++step) g = qr.mul_xi(g, i);
    if ((int)g.c[0].size() <= u || g.c[0][u] == 0) return -1;
    uint32_t neg_inv_lc = sub_kb(0, pow_kb(g.c[0][u], MOD_KB - 2));

    QuoElem g_tail(DH);
    for (int h = 0; h < DH; ++h) q_add_poly(g_tail.c[h], g.c[h], neg_inv_lc);
    if ((int)g_tail.c[0].size() > u) g_tail.c[0][u] = 0;
    while (!g_tail.c[0].empty() && g_tail.c[0].back() == 0) g_tail.c[0].pop_back();
    auto t1 = clk::now();

    std::vector<QuoElem> G_SHIFT(DH);
    G_SHIFT[0] = g_tail;
    for (int h = 1; h < DH; ++h) {
        int tmp = h, ci = 1;
        for (int i = 1; i <= r; ++i) { if (tmp % alpha > 0) { ci = i; break; } tmp /= alpha; }
        G_SHIFT[h] = qr.mul_xi(G_SHIFT[h - qr.pow_a[ci - 1]], ci);
    }
    std::vector<QuoElem> NFs(DH);
    NFs[0] = g_tail;
    for (int h = 1; h < DH; ++h) {
        int tmp = h, ci = 1;
        for (int i = 1; i <= r; ++i) { if (tmp % alpha > 0) { ci = i; break; } tmp /= alpha; }
        QuoElem cur = qr.mul_xi(NFs[h - qr.pow_a[ci - 1]], ci);
        while (true) {
            int max_deg = -1;
            for (int hp = 0; hp < DH; ++hp) {
                int d = (int)cur.c[hp].size() - 1;
                if (d >= u && d > max_deg) max_deg = d;
            }
            if (max_deg < u) break;
            int k_shift = max_deg - u;
            for (int hp = 0; hp < DH; ++hp) {
                if ((int)cur.c[hp].size() - 1 == max_deg) {
                    uint32_t coeff = cur.c[hp][max_deg];
                    cur.c[hp][max_deg] = 0;
                    while (!cur.c[hp].empty() && cur.c[hp].back() == 0) cur.c[hp].pop_back();
                    if (!coeff) continue;
                    const QuoElem& repl = (hp < h) ? NFs[hp] : G_SHIFT[hp];
                    for (int row = 0; row < DH; ++row)
                        if (!repl.c[row].empty()) q_add_poly_shift(cur.c[row], repl.c[row], coeff, k_shift);
                }
            }
        }
        NFs[h] = std::move(cur);
    }
    G_SHIFT.clear(); G_SHIFT.shrink_to_fit();

    std::vector<uint32_t> M_poly((size_t)DH * DH * u, 0);
    for (int col = 0; col < DH; ++col)
        for (int row = 0; row < DH; ++row) {
            const Poly& p_rc = NFs[col].c[row];
            for (size_t k = 0; k < p_rc.size(); ++k)
                M_poly[((size_t)row * DH + col) * u + k] = sub_kb(0, p_rc[k]);
        }
    NFs.clear(); NFs.shrink_to_fit();
    auto t2 = clk::now();

    size_t N_ntt = 1; while (N_ntt <= (size_t)DI) N_ntt <<= 1;
    *out_mem_mb = ((double)M_poly.size() * 4.0 + (double)N_ntt * 4.0 + (double)omp_get_max_threads() * DH * DH * 4.0) / (1024.0 * 1024.0);

    uint32_t omega = pow_kb(GEN_KB, (MOD_KB - 1) / N_ntt);
    size_t n_eval = (polydet_sample_pts > 0) ? std::min((size_t)polydet_sample_pts, N_ntt) : N_ntt;
    std::vector<uint32_t> om_pows(n_eval, 1);
    for (size_t j = 1; j < n_eval; ++j) om_pows[j] = mul_kb(om_pows[j - 1], omega);

    std::vector<uint32_t> det_vals(N_ntt, 0);
    #pragma omp parallel
    {
        std::vector<uint32_t> mat((size_t)DH * DH);
        std::vector<uint32_t> xp(u + 1);
        #pragma omp for schedule(static)
        for (size_t j = 0; j < n_eval; ++j) {
            uint32_t xval = om_pows[j];
            xp[0] = 1;
            for (int k = 1; k <= u; ++k) xp[k] = mul_kb(xp[k - 1], xval);
            uint32_t x_u = xp[u];
            for (int row = 0; row < DH; ++row) {
                const uint32_t* base_row = &M_poly[(size_t)row * DH * u];
                uint32_t* out_row = &mat[(size_t)row * DH];
                for (int col = 0; col < DH; ++col) {
                    const uint32_t* coeffs = base_row + (size_t)col * u;
                    uint64_t acc = 0;
                    int k = 0;
                    for (; k + 3 < u; k += 4) {
                        acc += (uint64_t)coeffs[k] * xp[k] + (uint64_t)coeffs[k + 1] * xp[k + 1]
                             + (uint64_t)coeffs[k + 2] * xp[k + 2] + (uint64_t)coeffs[k + 3] * xp[k + 3];
                        acc = barrett_kb(acc);
                    }
                    for (; k < u; ++k) acc += (uint64_t)coeffs[k] * xp[k];
                    uint32_t val = barrett_kb(acc);
                    if (row == col) val = add_kb(val, x_u);
                    out_row[col] = val;
                }
            }
            det_vals[j] = det_blocked4_kb(mat.data(), DH);
        }
    }
    auto t3_eval = clk::now();
    if (polydet_sample_pts > 0) {
        double dt_samp = std::chrono::duration<double>(t3_eval - t2).count();
        out_times[0] = std::chrono::duration<double>(t1 - t0).count();
        out_times[1] = std::chrono::duration<double>(t2 - t1).count();
        out_times[2] = dt_samp * ((double)N_ntt / (double)n_eval);
        out_times[3] = dt_samp;
        return (int)(det_vals[0] != 0 ? 1 : 0);
    }

    ntt_crt(det_vals, true, 0);
    Poly C_poly(det_vals.begin(), det_vals.begin() + DI + 1);
    poly_trim(C_poly);
    auto t3 = clk::now();

    Poly lin_prod = poly_frobenius_gcd(C_poly, MOD_KB);
    std::vector<uint32_t> roots;
    uint64_t rng_st = 2024347ULL + (uint64_t)r * 9973ULL;
    cz_split_any(lin_prod, roots, MOD_KB, rng_st);
    auto t4 = clk::now();

    out_times[0] = std::chrono::duration<double>(t1 - t0).count();
    out_times[1] = std::chrono::duration<double>(t2 - t1).count();
    out_times[2] = std::chrono::duration<double>(t3 - t2).count();
    out_times[3] = std::chrono::duration<double>(t4 - t3).count();
    int n_out = std::min((int)roots.size(), max_roots);
    for (int i = 0; i < n_out; ++i) out_roots[i] = roots[i];
    return (int)roots.size();
}

// ===================== ENGINE B1 EXPORTS =====================
int engine_b1_skip32_b3_roots(
    uint32_t mod, uint32_t q_gen, int alpha,
    uint32_t K1_2, uint32_t K1_3,
    uint32_t lin_c0, uint32_t lin_v2, uint32_t lin_b2, uint32_t lin_b3,
    uint32_t u0, uint32_t u1,
    const uint32_t* A0, const uint32_t* A3, uint32_t C2_sum0,
    uint32_t* out_b3_roots, int max_roots,
    double* out_time_s, int* out_rdeg
) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    size_t d_b2 = (size_t)alpha * alpha;
    size_t d_b3 = d_b2 * alpha * (alpha - 1);
    size_t n_b2 = d_b2 + 1, n_b3 = d_b3 + 1;
    std::vector<uint32_t> q_b2(n_b2, 1), q_b3(n_b3, 1);
    for (size_t i = 1; i < n_b2; ++i) q_b2[i] = mul_m(q_b2[i - 1], q_gen, mod);
    for (size_t i = 1; i < n_b3; ++i) q_b3[i] = mul_m(q_b3[i - 1], q_gen, mod);

    static const uint32_t M4c[4][4] = {{5, 7, 1, 3}, {4, 6, 1, 1}, {1, 3, 5, 7}, {1, 1, 4, 6}};
    uint32_t binom[6] = {1, 0, 0, 0, 0, 0};
    for (int i = 1; i <= alpha; ++i)
        for (int j = i; j >= 1; --j) binom[j] += binom[j - 1];

    std::vector<uint32_t> b2_a(n_b2);
    for (size_t k = 0; k < n_b2; ++k) b2_a[k] = sbox_m(q_b2[k], alpha, mod);
    std::vector<uint32_t> R_vals(n_b3, 0);

    #pragma omp parallel for schedule(static)
    for (size_t ib3 = 0; ib3 < n_b3; ++ib3) {
        uint32_t b3 = q_b3[ib3];
        uint32_t u3 = sbox_m(b3, alpha, mod);
        uint32_t p3_u2[6] = {0, 0, 0, 0, 0, 0};
        p3_u2[0] = C2_sum0;
        for (int j = 0; j < 4; ++j) {
            uint64_t base_j = ((uint64_t)M4c[j][0] * u0 + (uint64_t)M4c[j][1] * u1 + (uint64_t)M4c[j][3] * u3) % mod;
            uint32_t m2_j = M4c[j][2];
            uint32_t c_pos = add_m((uint32_t)base_j, A0[j], mod);
            uint32_t c_neg = sub_m(A3[j], (uint32_t)base_j, mod);
            uint32_t wj = mul_m(2, M4c[0][j], mod);
            uint32_t m2_pow = 1;
            for (int k = 0; k <= alpha; ++k) {
                uint32_t t1 = mul_m(pow_m(c_pos, alpha - k, mod), m2_pow, mod);
                uint32_t t2 = mul_m(pow_m(c_neg, alpha - k, mod), m2_pow, mod);
                if (k & 1) t2 = t2 ? mod - t2 : 0;
                uint32_t sum_t = mul_m(wj, mul_m(binom[k], add_m(t1, t2, mod), mod), mod);
                p3_u2[k] = add_m(p3_u2[k], sum_t, mod);
                m2_pow = mul_m(m2_pow, m2_j, mod);
            }
        }
        Poly p3_b2(alpha * (alpha - 1) + 1, 0);
        for (int k = 0; k < alpha; ++k) p3_b2[k * alpha] = p3_u2[k];
        poly_trim(p3_b2);

        std::vector<uint32_t> rb2_vals(n_b2);
        uint32_t lb3_part = add_m(lin_c0, mul_m(lin_b3, b3, mod), mod);
        uint32_t p2_const_shift = sub_m(u3, K1_3, mod);
        for (size_t k = 0; k < n_b2; ++k) {
            uint32_t b2 = q_b2[k];
            Poly p1(alpha + 1, 0);
            p1[0] = sub_m(b2_a[k], K1_2, mod);
            p1[alpha] = 1;
            uint32_t sh = add_m(lb3_part, mul_m(lin_b2, b2, mod), mod);
            Poly p2(alpha + 1, 0);
            uint32_t lv_pow = 1;
            for (int e = 0; e <= alpha; ++e) {
                p2[e] = mul_m(binom[e], mul_m(pow_m(sh, alpha - e, mod), lv_pow, mod), mod);
                lv_pow = mul_m(lv_pow, lin_v2, mod);
            }
            p2[0] = add_m(p2[0], p2_const_shift, mod);
            rb2_vals[k] = poly_res_scalar_any(p1, p2, mod);
        }
        Poly R_b2 = interpolate_geometric(rb2_vals, q_gen, mod);
        R_vals[ib3] = poly_res_scalar_any(R_b2, p3_b2, mod);
    }

    Poly R_b3 = interpolate_geometric(R_vals, q_gen, mod);
    *out_rdeg = (int)R_b3.size() - 1;
    Poly lin_prod = poly_frobenius_gcd(R_b3, mod);
    std::vector<uint32_t> roots;
    uint64_t rng_st = 202630601ULL + (uint64_t)alpha * 1009ULL + u0;
    cz_split_any(lin_prod, roots, mod, rng_st);
    *out_time_s = std::chrono::duration<double>(clk::now() - t0).count();
    int n_out = std::min((int)roots.size(), max_roots);
    for (int i = 0; i < n_out; ++i) out_b3_roots[i] = roots[i];
    return (int)roots.size();
}

int engine_b1_poseidon2_cico1(
    uint32_t mod, uint32_t q_gen, int alpha, int R_P,
    const uint32_t* base_I2, const uint32_t* slope_I2,
    const uint32_t* C_int_rem, const uint32_t* C_ext_post, const uint32_t* mu,
    uint32_t* out_roots, int max_roots,
    double* out_times, int* out_deg
) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    size_t deg = 1;
    for (int i = 0; i < R_P + 1; ++i) deg *= (size_t)alpha;
    bool use_ntt = (mod == MOD_KB);
    size_t n_pts = 1;
    if (use_ntt) { while (n_pts <= deg) n_pts <<= 1; } else { n_pts = deg + 1; }

    uint32_t step_g = use_ntt ? pow_kb(GEN_KB, (MOD_KB - 1) / n_pts) : q_gen;
    std::vector<uint32_t> xs(n_pts, 1);
    for (size_t k = 1; k < n_pts; ++k) xs[k] = mul_m(xs[k - 1], step_g, mod);

    std::vector<uint32_t> ys(n_pts, 0);
    int n_int_rem = R_P - 2;
    uint32_t mu_m1[16];
    for (int i = 0; i < 16; ++i) mu_m1[i] = sub_m(mu[i], 1, mod);

    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < n_pts; ++k) {
        uint32_t x = xs[k];
        uint32_t st[16];
        for (int i = 0; i < 16; ++i) st[i] = add_m(base_I2[i], mul_m(slope_I2[i], x, mod), mod);
        for (int r = 0; r < n_int_rem; ++r) {
            st[0] = sbox_m(add_m(st[0], C_int_rem[r], mod), alpha, mod);
            uint64_t sum = 0;
            for (int i = 0; i < 16; ++i) sum += st[i];
            uint32_t sm = (mod == MOD_KB) ? barrett_kb(sum) : (uint32_t)(sum % mod);
            for (int i = 0; i < 16; ++i) st[i] = add_m(mul_m(mu_m1[i], st[i], mod), sm, mod);
        }
        for (int r = 0; r < 3; ++r) {
            const uint32_t* cr = C_ext_post + 16 * r;
            for (int i = 0; i < 16; ++i) st[i] = sbox_m(add_m(st[i], cr[i], mod), alpha, mod);
            apply_ME_t16_any(st, mod);
        }
        ys[k] = st[15];
    }
    auto t1 = clk::now();

    Poly F;
    if (use_ntt) {
        ntt_crt(ys, true, 0);
        F.assign(ys.begin(), ys.begin() + deg + 1);
        poly_trim(F);
    } else {
        F = interpolate_geometric(ys, q_gen, mod);
    }
    *out_deg = (int)F.size() - 1;
    auto t2 = clk::now();

    Poly lin_prod = poly_frobenius_gcd(F, mod);
    std::vector<uint32_t> roots;
    uint64_t rng_st = 202630699ULL + (uint64_t)R_P * 9973ULL + mod;
    cz_split_any(lin_prod, roots, mod, rng_st);
    auto t3 = clk::now();

    out_times[0] = std::chrono::duration<double>(t1 - t0).count();
    out_times[1] = std::chrono::duration<double>(t2 - t1).count();
    out_times[2] = std::chrono::duration<double>(t3 - t2).count();
    int n_out = std::min((int)roots.size(), max_roots);
    for (int i = 0; i < n_out; ++i) out_roots[i] = roots[i];
    return (int)roots.size();
}

// ===================== ENGINE B2 EXPORTS =====================
int engine_b2_rf3_mu_roots(
    const uint32_t* K1_123, const uint32_t* ca, const uint32_t* cb,
    uint32_t p0, const uint32_t* p_lin, const uint32_t* p_quad,
    uint32_t* out_mu_roots, int max_roots,
    int* out_deg, double* out_time_s
) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    size_t N = 512;
    uint32_t omega = pow_kb(GEN_KB, (MOD_KB - 1) / N);
    std::vector<uint32_t> om(N, 1);
    for (size_t i = 1; i < N; ++i) om[i] = mul_kb(om[i - 1], omega);
    uint32_t inv_274625 = pow_kb(274625u, MOD_KB - 2);
    std::vector<uint32_t> dets(N, 0);

    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < N; ++idx) {
        uint32_t mu = om[idx];
        uint32_t r[3][3];
        for (int a = 0; a < 3; ++a) {
            uint32_t K = K1_123[a];
            uint32_t c = add_kb(ca[a], mul_kb(cb[a], mu));
            uint32_t c3 = mul_kb(mul_kb(c, c), c);
            uint32_t c6 = mul_kb(c3, c3);
            uint32_t K2 = mul_kb(K, K);
            uint32_t c2 = mul_kb(sub_kb(0, 3), sub_kb(mul_kb(3649u, c3), mul_kb(270400u, K)));
            uint32_t c1 = mul_kb(sub_kb(0, 3), add_kb(sub_kb(mul_kb(266240u, K2), mul_kb(mul_kb(7744u, K), c3)), mul_kb(65u, c6)));
            uint32_t t0c = sub_kb(c3, mul_kb(64u, K));
            uint32_t c0 = sub_kb(0, mul_kb(mul_kb(t0c, t0c), t0c));
            r[a][0] = mul_kb(c0, inv_274625);
            r[a][1] = mul_kb(c1, inv_274625);
            r[a][2] = mul_kb(c2, inv_274625);
        }
        uint32_t U[3][3][3] = {}, U2[3][3][3] = {};
        for (int a = 0; a < 3; ++a) {
            U[a][1][0] = 1; U[a][2][1] = 1;
            U[a][0][2] = r[a][0]; U[a][1][2] = r[a][1]; U[a][2][2] = r[a][2];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    uint64_t s = 0;
                    for (int k = 0; k < 3; ++k) s += (uint64_t)U[a][i][k] * U[a][k][j];
                    U2[a][i][j] = barrett_kb(s);
                }
        }
        uint32_t M[27 * 27];
        std::memset(M, 0, sizeof(M));
        for (int i0 = 0; i0 < 3; ++i0)
        for (int i1 = 0; i1 < 3; ++i1)
        for (int i2 = 0; i2 < 3; ++i2) {
            int row = i0 * 9 + i1 * 3 + i2;
            for (int j0 = 0; j0 < 3; ++j0)
            for (int j1 = 0; j1 < 3; ++j1)
            for (int j2 = 0; j2 < 3; ++j2) {
                int col = j0 * 9 + j1 * 3 + j2;
                uint64_t acc = 0;
                if (i0 == j0 && i1 == j1 && i2 == j2) acc += p0;
                if (i1 == j1 && i2 == j2) { acc += (uint64_t)p_lin[0] * U[0][i0][j0] + (uint64_t)p_quad[0] * U2[0][i0][j0]; }
                if (i0 == j0 && i2 == j2) { acc += (uint64_t)p_lin[1] * U[1][i1][j1] + (uint64_t)p_quad[3] * U2[1][i1][j1]; }
                if (i0 == j0 && i1 == j1) { acc += (uint64_t)p_lin[2] * U[2][i2][j2] + (uint64_t)p_quad[5] * U2[2][i2][j2]; }
                if (i2 == j2) acc += (uint64_t)p_quad[1] * mul_kb(U[0][i0][j0], U[1][i1][j1]);
                if (i1 == j1) acc += (uint64_t)p_quad[2] * mul_kb(U[0][i0][j0], U[2][i2][j2]);
                if (i0 == j0) acc += (uint64_t)p_quad[4] * mul_kb(U[1][i1][j1], U[2][i2][j2]);
                M[row * 27 + col] = barrett_kb(acc);
            }
        }
        dets[idx] = det_blocked4_kb(M, 27);
    }
    ntt_crt(dets, true, 0);
    Poly R_mu(dets.begin(), dets.end());
    poly_trim(R_mu);
    *out_deg = (int)R_mu.size() - 1;
    Poly lin = poly_frobenius_gcd(R_mu, MOD_KB);
    std::vector<uint32_t> roots;
    uint64_t rng_st = 202630677ULL + p0;
    cz_split_any(lin, roots, MOD_KB, rng_st);
    *out_time_s = std::chrono::duration<double>(clk::now() - t0).count();
    int n_out = std::min((int)roots.size(), max_roots);
    for (int i = 0; i < n_out; ++i) out_mu_roots[i] = roots[i];
    return (int)roots.size();
}

int engine_b2_poseidon2_cico2(
    int mode, int R_P, int deg_x, int n_y_ntt,
    const uint32_t* y0, const uint32_t* y1, const uint32_t* y2, const uint32_t* y3, const uint32_t* sx,
    const uint32_t* C_int_rem, int n_int_rem,
    const uint32_t* C_ext_post, int n_ext_post, const uint32_t* mu,
    uint32_t* out_x_roots, uint32_t* out_y_roots, int max_pairs,
    double* out_times, int* out_res_deg
) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    size_t Nx = 1; while (Nx <= (size_t)deg_x) Nx <<= 1;
    size_t Ny = (size_t)n_y_ntt;
    uint32_t om_x = pow_kb(GEN_KB, (MOD_KB - 1) / Nx);
    std::vector<uint32_t> x_pts(Nx, 1);
    for (size_t i = 1; i < Nx; ++i) x_pts[i] = mul_kb(x_pts[i - 1], om_x);
    uint32_t om_y = pow_kb(GEN_KB, (MOD_KB - 1) / Ny);
    std::vector<uint32_t> y_pts(Ny, 1);
    for (size_t i = 1; i < Ny; ++i) y_pts[i] = mul_kb(y_pts[i - 1], om_y);

    uint32_t mu_m1[16];
    for (int i = 0; i < 16; ++i) mu_m1[i] = sub_kb(mu[i], 1);
    std::vector<uint32_t> res_vals(Ny, 0);

    auto eval_fx_at_y = [&](uint32_t yv, std::vector<uint32_t>& f0_x, std::vector<uint32_t>& f1_x) {
        uint32_t yv2 = mul_kb(yv, yv), yv3 = mul_kb(yv2, yv);
        uint32_t base_y[16];
        for (int i = 0; i < 16; ++i)
            base_y[i] = barrett_kb((uint64_t)y0[i] + (uint64_t)y1[i] * yv + (uint64_t)y2[i] * yv2 + (uint64_t)y3[i] * yv3);
        for (size_t ix = 0; ix < Nx; ++ix) {
            uint32_t xv = x_pts[ix];
            uint32_t st[16];
            for (int i = 0; i < 16; ++i) st[i] = add_kb(base_y[i], mul_kb(sx[i], xv));
            for (int r = 0; r < n_int_rem; ++r) {
                uint32_t t = add_kb(st[0], C_int_rem[r]);
                st[0] = mul_kb(mul_kb(t, t), t);
                uint64_t sum = 0;
                for (int i = 0; i < 16; ++i) sum += st[i];
                uint32_t sm = barrett_kb(sum);
                for (int i = 0; i < 16; ++i) st[i] = add_kb(mul_kb(mu_m1[i], st[i]), sm);
            }
            for (int r = 0; r < n_ext_post; ++r) {
                const uint32_t* cr = C_ext_post + 16 * r;
                for (int i = 0; i < 16; ++i) {
                    uint32_t t = add_kb(st[i], cr[i]);
                    st[i] = mul_kb(mul_kb(t, t), t);
                }
                apply_ME_t16_any(st, MOD_KB);
            }
            f0_x[ix] = st[14];
            f1_x[ix] = st[15];
        }
        ntt_crt(f0_x, true, 0);
        ntt_crt(f1_x, true, 0);
    };

    #pragma omp parallel
    {
        std::vector<uint32_t> f0_x(Nx), f1_x(Nx);
        #pragma omp for schedule(static)
        for (size_t iy = 0; iy < Ny; ++iy) {
            eval_fx_at_y(y_pts[iy], f0_x, f1_x);
            Poly p0(f0_x.begin(), f0_x.begin() + deg_x + 1);
            Poly p1(f1_x.begin(), f1_x.begin() + deg_x + 1);
            res_vals[iy] = poly_res_scalar_any(p0, p1, MOD_KB);
        }
    }
    auto t1 = clk::now();

    ntt_crt(res_vals, true, 0);
    Poly R_y(res_vals.begin(), res_vals.end());
    poly_trim(R_y);
    *out_res_deg = (int)R_y.size() - 1;
    auto t2 = clk::now();

    Poly lin_y = poly_frobenius_gcd(R_y, MOD_KB);
    std::vector<uint32_t> y_roots;
    uint64_t rng_st = 202630655ULL + (uint64_t)R_P * 9973ULL + mode * 17ULL;
    cz_split_any(lin_y, y_roots, MOD_KB, rng_st);
    auto t3 = clk::now();

    std::vector<uint32_t> sol_x, sol_y;
    std::vector<uint32_t> f0_x(Nx), f1_x(Nx);
    for (uint32_t yv : y_roots) {
        eval_fx_at_y(yv, f0_x, f1_x);
        Poly p0(f0_x.begin(), f0_x.begin() + deg_x + 1);
        Poly p1(f1_x.begin(), f1_x.begin() + deg_x + 1);
        poly_trim(p0); poly_trim(p1);
        Poly gx = poly_gcd_any(p0, p1, MOD_KB);
        if (gx.size() <= 1) continue;
        Poly lin_x = poly_frobenius_gcd(gx, MOD_KB);
        std::vector<uint32_t> x_roots;
        cz_split_any(lin_x, x_roots, MOD_KB, rng_st);
        for (uint32_t xv : x_roots) { sol_x.push_back(xv); sol_y.push_back(yv); }
    }
    auto t4 = clk::now();

    out_times[0] = std::chrono::duration<double>(t1 - t0).count();
    out_times[1] = std::chrono::duration<double>(t2 - t1).count();
    out_times[2] = std::chrono::duration<double>(t3 - t2).count();
    out_times[3] = std::chrono::duration<double>(t4 - t3).count();
    int n_out = std::min((int)sol_x.size(), max_pairs);
    for (int i = 0; i < n_out; ++i) { out_x_roots[i] = sol_x[i]; out_y_roots[i] = sol_y[i]; }
    return (int)sol_x.size();
}

}
"""


def load_cpp_backend():
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ (C++17 with OpenMP) is required for zk_ao_bounty_solver.py")
    src_hash = hashlib.sha256(_CPP_BACKEND.encode("ascii")).hexdigest()[:12]
    cpp_path = f"/tmp/zk_ao_bounty_backend_{src_hash}.cpp"
    so_path = f"/tmp/zk_ao_bounty_backend_{src_hash}.so"
    if not os.path.exists(so_path):
        with open(cpp_path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(_CPP_BACKEND)
        proc = subprocess.run(
            [gxx, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17", cpp_path, "-o", so_path],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"C++ backend compilation failed:\n{proc.stderr}")
    lib = ctypes.CDLL(so_path)
    lib.engine_a_anemoi_freelunch.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
    ]
    lib.engine_a_anemoi_freelunch.restype = ctypes.c_int

    lib.engine_b1_skip32_b3_roots.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.engine_b1_skip32_b3_roots.restype = ctypes.c_int

    lib.engine_b1_poseidon2_cico1.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.engine_b1_poseidon2_cico1.restype = ctypes.c_int

    lib.engine_b2_rf3_mu_roots.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    lib.engine_b2_rf3_mu_roots.restype = ctypes.c_int

    lib.engine_b2_poseidon2_cico2.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.engine_b2_poseidon2_cico2.restype = ctypes.c_int
    return lib


# ---------------------------------------------------------------------------
# 3. Independent Pure-Python Forward Permutations & Linear-Algebra Utilities
# ---------------------------------------------------------------------------

def get_peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return 0.0, 0.0, 1.0
    phat = k / n
    den = 1.0 + z * z / n
    cen = (phat + z * z / (2.0 * n)) / den
    rad = (z / den) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
    return phat, max(0.0, cen - rad), min(1.0, cen + rad)


def inv_mat_mod_p(A, p):
    n = len(A)
    aug = [[A[i][j] % p for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = pow(aug[col][col], p - 2, p)
        aug[col] = [(x * inv) % p for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [(aug[r][c] - f * aug[col][c]) % p for c in range(2 * n)]
    return [row[n:] for row in aug]


def solve_linear_mod_p(A, b, p):
    n = len(A)
    aug = [[A[i][j] % p for j in range(n)] + [b[i] % p] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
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


def mv4(M, v, p):
    return [sum(M[i][j] * v[j] for j in range(4)) % p for i in range(4)]


def sqrt_mod_p(a, p):
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 3
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    c = pow(z, q, p)
    r = pow(a, (q + 1) // 2, p)
    t = pow(a, q, p)
    m = s
    while t != 1:
        i, tt = 1, (t * t) % p
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        r = (r * b) % p
        c = (b * b) % p
        t = (t * c) % p
        m = i
    return r


def anemoi_l1_fwd(x, y, p, alpha, a, cs, ds):
    inv_a = pow(a, p - 2, p)
    inv_alpha = pow(alpha, -1, p - 1)
    for c, d in zip(cs, ds):
        x = (x + c) % p
        y = (y + d) % p
        P = (2 * x + y) % p
        Q = (x + y) % p
        t = (P - a * Q * Q - inv_a) % p
        xi = pow(t, inv_alpha, p)
        z1 = (Q - xi) % p
        z0 = (t + a * z1 * z1) % p
        x, y = z0, z1
    return (2 * x + y) % p, (x + y) % p


def apply_ME_t16(st, p, fixed=False):
    if not fixed:
        b = [mv4(M4, st[4 * k : 4 * k + 4], p) for k in range(4)]
        sums = [sum(b[k][j] for k in range(4)) % p for j in range(4)]
        return [(b[k][j] + sums[j]) % p for k in range(4) for j in range(4)]
    b = []
    for k in range(4):
        blk = st[4 * k : 4 * k + 4]
        s = sum(blk) % p
        b.append([(blk[j] + s) % p for j in range(4)])
    out = [0] * 16
    for j in range(4):
        col_out = mv4(M4, [b[k][j] for k in range(4)], p)
        for k in range(4):
            out[4 * k + j] = col_out[k]
    return out


def apply_MI_t16(st, mu, p):
    s = sum(st) % p
    return [((mu[i] - 1) * st[i] + s) % p for i in range(16)]


def poseidon2_t16_fwd(inp, p, alpha, R_f, R_P, C_pre, C_int, C_post, mu, fixed_ME=False):
    st = apply_ME_t16(inp, p, fixed=fixed_ME)
    for r in range(R_f):
        st = [pow((st[i] + C_pre[r][i]) % p, alpha, p) for i in range(16)]
        st = apply_ME_t16(st, p, fixed=fixed_ME)
    for r in range(R_P):
        st[0] = pow((st[0] + C_int[r]) % p, alpha, p)
        st = apply_MI_t16(st, mu, p)
    for r in range(R_f):
        st = [pow((st[i] + C_post[r][i]) % p, alpha, p) for i in range(16)]
        st = apply_ME_t16(st, p, fixed=fixed_ME)
    return st


# ---------------------------------------------------------------------------
# 4. Engine A Runner: Anemoi l=1 FreeLunch CICO-1 + Probes + Spurious CI Audit
# ---------------------------------------------------------------------------

def run_engine_a(lib, smoke=False):
    print("\n--- [ENGINE A] ANEMOI l=1 FREELUNCH CICO-1 FRONTIER (KOALABEAR-31b) ---")
    cases = (
        [(3, 2, 0), (3, 4, 0), (5, 3, 0)]
        if smoke
        else [(3, 2, 0), (3, 3, 0), (3, 4, 0), (3, 5, 0), (3, 6, 32), (5, 2, 0), (5, 3, 0), (5, 4, 32)]
    )
    for alpha_t, r_t, samp in cases:
        rng = random.Random(2024347 + 100 * alpha_t + 10 * r_t)
        cs = [rng.randrange(1, P_KOALABEAR) for _ in range(r_t)]
        ds = [rng.randrange(1, P_KOALABEAR) for _ in range(r_t)]
        cs_arr = (ctypes.c_uint32 * r_t)(*cs)
        ds_arr = (ctypes.c_uint32 * r_t)(*ds)
        u_out, dh_out, di_out = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        times = (ctypes.c_double * 4)()
        mem_mb = ctypes.c_double()
        roots_buf = (ctypes.c_uint32 * 64)()
        rc = lib.engine_a_anemoi_freelunch(
            r_t, alpha_t, cs_arr, ds_arr, samp,
            ctypes.byref(u_out), ctypes.byref(dh_out), ctypes.byref(di_out),
            times, ctypes.byref(mem_mb), roots_buf, 64,
        )
        rss = get_peak_rss_mb()
        if samp == 0:
            found = [int(roots_buf[i]) for i in range(min(rc, 64))]
            genuine = [x0 for x0 in found if anemoi_l1_fwd(0, x0, P_KOALABEAR, alpha_t, G_KOALABEAR, cs, ds)[0] == 0]
            if (alpha_t, r_t) in ((3, 2), (3, 4), (3, 5), (5, 3)):
                assert len(genuine) >= 1, f"Expected genuine root for (a={alpha_t}, r={r_t})"
            print(
                f"EA_FULL  [a={alpha_t}, r={r_t}]: u={u_out.value:2d}, D_H={dh_out.value:3d}, D_I={di_out.value:5d} | "
                f"sysGen={times[0]:.4f}s, matGen={times[1]:.4f}s, polyDet={times[2]:.4f}s, uniSol={times[3]:.4f}s | "
                f"matRAM={mem_mb.value:6.2f} MB (PeakRSS={rss:5.1f} MB) | roots={rc}, genuine={len(genuine)} {genuine[:2]}",
                flush=True,
            )
        else:
            assert rc == 1
            print(
                f"EA_PROBE [a={alpha_t}, r={r_t}]: u={u_out.value:2d}, D_H={dh_out.value:3d}, D_I={di_out.value:5d} | "
                f"sysGen={times[0]:.4f}s, matGen={times[1]:.4f}s, proj_polyDet={times[2]:.1f}s ({samp}-pt={times[3]:.2f}s) | "
                f"matRAM={mem_mb.value:6.2f} MB (PeakRSS={rss:5.1f} MB) | det_nonzero={rc}",
                flush=True,
            )

    if not smoke:
        print("\n--- [ENGINE A / SUBIDEAL AUDIT] 80-SEED SPURIOUS-ROOT WILSON CI SWEEP ---")
        for alpha_t, r_t, n_seeds in [(3, 2, 25), (3, 3, 25), (3, 4, 10), (5, 2, 20)]:
            tot_roots = gen_roots = seeds_hit = 0
            t_s0 = time.perf_counter()
            u_val = 0
            for s_idx in range(n_seeds):
                rng = random.Random(2026800 + 1000 * alpha_t + 100 * r_t + s_idx)
                cs = [rng.randrange(1, P_KOALABEAR) for _ in range(r_t)]
                ds = [rng.randrange(1, P_KOALABEAR) for _ in range(r_t)]
                cs_arr = (ctypes.c_uint32 * r_t)(*cs)
                ds_arr = (ctypes.c_uint32 * r_t)(*ds)
                u_out, dh_out, di_out = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
                times = (ctypes.c_double * 4)()
                mem_mb = ctypes.c_double()
                roots_buf = (ctypes.c_uint32 * 64)()
                rc = lib.engine_a_anemoi_freelunch(
                    r_t, alpha_t, cs_arr, ds_arr, 0,
                    ctypes.byref(u_out), ctypes.byref(dh_out), ctypes.byref(di_out),
                    times, ctypes.byref(mem_mb), roots_buf, 64,
                )
                u_val = u_out.value
                found = [int(roots_buf[i]) for i in range(min(rc, 64))]
                gen = [x0 for x0 in found if anemoi_l1_fwd(0, x0, P_KOALABEAR, alpha_t, G_KOALABEAR, cs, ds)[0] == 0]
                tot_roots += len(found)
                gen_roots += len(gen)
                if gen:
                    seeds_hit += 1
            p_g, lo_g, hi_g = wilson_ci(gen_roots, tot_roots)
            p_h, lo_h, hi_h = wilson_ci(seeds_hit, n_seeds)
            th_r = ((alpha_t + 2) ** r_t) / (u_val * (alpha_t ** r_t))
            print(
                f"EA_SPUR  [a={alpha_t}, r={r_t}, seeds={n_seeds:2d}]: tot={tot_roots:3d}, gen={gen_roots:2d}, "
                f"rate={p_g:.3f} [{lo_g:.3f}, {hi_g:.3f}] ((a+2)^r/D_I={th_r:.3f}) | "
                f"hit={seeds_hit}/{n_seeds} ({p_h:.2f} [{lo_h:.2f}, {hi_h:.2f}]) | {time.perf_counter()-t_s0:.2f}s",
                flush=True,
            )


# ---------------------------------------------------------------------------
# 5. Engine B1 Runner: Full-Width t=16 Poseidon2 CICO-1 ((3,2),[1])
# ---------------------------------------------------------------------------

def _find_b1_skip32_param(lib, p, q_gen, alpha, C_pre, seed_offset=0):
    invM = inv_mat_mod_p(M4, p)
    inv2, inv5 = pow(2, p - 2, p), pow(5, p - 2, p)
    inv_a = pow(alpha, -1, p - 1)
    C0 = [C_pre[0][4 * k : 4 * k + 4] for k in range(4)]
    C1 = [C_pre[1][4 * k : 4 * k + 4] for k in range(4)]
    C2 = [C_pre[2][4 * k : 4 * k + 4] for k in range(4)]
    K1 = mv4(invM, [((-inv2) * (C1[1][j] + C1[2][j])) % p for j in range(4)], p)
    D_r0 = [(C0[0][j] + C0[1][j] + C0[2][j] - 4 * C0[3][j]) % p for j in range(4)]
    row3 = invM[3]
    MK1 = mv4(M4, K1, p)
    A0 = [(MK1[j] + C1[0][j]) % p for j in range(4)]
    A3 = [(2 * MK1[j] + C1[3][j]) % p for j in range(4)]
    inv_4r3 = pow((4 * row3[3]) % p, p - 2, p)
    C2_sum0 = (C2[1][0] + C2[2][0]) % p
    A0_arr = (ctypes.c_uint32 * 4)(*A0)
    A3_arr = (ctypes.c_uint32 * 4)(*A3)
    lin_v2 = ((-inv_4r3) * 4 * row3[2]) % p
    lin_b2 = (inv_4r3 * row3[2]) % p
    lin_b3 = (inv_4r3 * row3[3]) % p

    rng = random.Random(20263060 + seed_offset)
    u2_sym = sp.Symbol("u2")
    tot_t = 0.0
    for att in range(25):
        w0, w1 = rng.randrange(1, p), rng.randrange(1, p)
        u0, u1 = pow(w0, alpha, p), pow(w1, alpha, p)
        v0 = pow((K1[0] - u0) % p, inv_a, p)
        v1 = pow((K1[1] - u1) % p, inv_a, p)
        known_in = (
            row3[0] * (4 * v0 - w0 + D_r0[0])
            + row3[1] * (4 * v1 - w1 + D_r0[1])
            + row3[2] * D_r0[2]
            + row3[3] * D_r0[3]
        ) % p
        lin_c0 = ((-inv_4r3) * known_in) % p
        roots_buf = (ctypes.c_uint32 * 64)()
        t_cpp = ctypes.c_double()
        rdeg = ctypes.c_int()
        nr = lib.engine_b1_skip32_b3_roots(
            p, q_gen, alpha, K1[2], K1[3],
            lin_c0, lin_v2, lin_b2, lin_b3,
            u0, u1, A0_arr, A3_arr, C2_sum0,
            roots_buf, 64, ctypes.byref(t_cpp), ctypes.byref(rdeg),
        )
        tot_t += t_cpp.value
        for ir in range(min(nr, 64)):
            r_b3 = int(roots_buf[ir])
            u3 = pow(r_b3, alpha, p)
            u_vec = [u0, u1, u2_sym, u3]
            Z = [sum(M4[j][k] * u_vec[k] for k in range(4)) for j in range(4)]
            r2_expr = C2_sum0 + sum(2 * M4[0][j] * ((Z[j] + A0[j]) ** alpha + (-Z[j] + A3[j]) ** alpha) for j in range(4))
            p3_u2 = sp.Poly(sp.expand(r2_expr), u2_sym, domain=sp.GF(p))
            for f, _ in p3_u2.factor_list()[1]:
                if f.degree() == 1:
                    c1, c0 = f.all_coeffs()
                    r_u2 = (-int(c0) * pow(int(c1), p - 2, p)) % p
                    r_b2 = pow(r_u2, inv_a, p)
                    r_v2 = pow((K1[2] - r_u2) % p, inv_a, p)
                    r_v3 = (lin_c0 + lin_v2 * r_v2 + lin_b2 * r_b2 + lin_b3 * r_b3) % p
                    if (u3 + pow(r_v3, alpha, p)) % p == K1[3]:
                        W0 = [w0, w1, r_b2, r_b3]
                        W3 = [v0, v1, r_v2, r_v3]
                        U0_0 = mv4(invM, [(inv5 * (4 * W0[j] - W3[j] - 4 * C0[0][j] + C0[1][j] + C0[2][j] + C0[3][j])) % p for j in range(4)], p)
                        U1_0 = mv4(invM, [(inv5 * (-2 * W0[j] - 2 * W3[j] + 2 * C0[0][j] - 3 * C0[1][j] - 3 * C0[2][j] + 2 * C0[3][j])) % p for j in range(4)], p)
                        U3_0 = mv4(invM, [(inv5 * (4 * W3[j] - W0[j] - 4 * C0[3][j] + C0[0][j] + C0[1][j] + C0[2][j])) % p for j in range(4)], p)
                        assert U3_0[3] == 0
                        return U0_0, U1_0, U3_0, W0, W3, att, rdeg.value, tot_t
    raise RuntimeError("Failed to find B1 ((3,2),[1]) parametrization")


def run_engine_b1(lib, label, p, q_gen, alpha, rp_list):
    print(f"\n--- [ENGINE B1] FULL-WIDTH t=16 POSEIDON2 CICO-1 ((3,2),[1]) [{label}, a={alpha}] ---")
    rng_c = random.Random(202630616 + alpha)
    C_pre = [[rng_c.randrange(1, p) for _ in range(16)] for _ in range(3)]
    n_int_base = 12 if alpha == 3 else 7
    C_int_all = [rng_c.randrange(1, p) for _ in range(n_int_base)]
    C_post = [[rng_c.randrange(1, p) for _ in range(16)] for _ in range(3)]
    while len(C_int_all) < max(rp_list) + 2:
        C_int_all.append(rng_c.randrange(1, p))
    mu_16 = [2 + i for i in range(16)]
    invM = inv_mat_mod_p(M4, p)
    inv_a = pow(alpha, -1, p - 1)

    U0_0, U1_0, U3_0, W0, W3, att, rdeg, t_param = _find_b1_skip32_param(lib, p, q_gen, alpha, C_pre)
    print(f"EB1_PARAM [{label}]: ((3,2),[1]) solved in {t_param:.4f}s (att={att}, deg(R_b3)={rdeg}, U3_0[3]={U3_0[3]})")

    U0_1 = [pow(w, alpha, p) for w in W0]
    U3_1 = [pow(w, alpha, p) for w in W3]
    C0 = [C_pre[0][4 * k : 4 * k + 4] for k in range(4)]
    C1 = [C_pre[1][4 * k : 4 * k + 4] for k in range(4)]
    C2 = [C_pre[2][4 * k : 4 * k + 4] for k in range(4)]
    L0 = [(mv4(M4, [(U0_0[j] + 2 * U1_0[j] + U3_0[j]) % p for j in range(4)], p)[j] + C0[1][j]) % p for j in range(4)]
    L1 = [(mv4(M4, [(U0_1[j] + U3_1[j]) % p for j in range(4)], p)[j] + C1[1][j]) % p for j in range(4)]
    U0_2 = [pow((mv4(M4, [(2 * U0_1[j] + U3_1[j]) % p for j in range(4)], p)[j] + C1[0][j]) % p, alpha, p) for j in range(4)]
    U3_2 = [pow((mv4(M4, [(U0_1[j] + 2 * U3_1[j]) % p for j in range(4)], p)[j] + C1[3][j]) % p, alpha, p) for j in range(4)]
    L2_0 = (mv4(M4, [(U0_2[j] + U3_2[j]) % p for j in range(4)], p)[0] + C2[1][0]) % p

    def x_to_inp(xv):
        x_mid = (pow(xv, inv_a, p) - L2_0) % p
        X2 = mv4(invM, [x_mid, 0, 0, 0], p)
        X1 = mv4(invM, [(pow(X2[j], inv_a, p) - L1[j]) % p for j in range(4)], p)
        X0 = mv4(invM, [(pow(X1[j], inv_a, p) - L0[j]) % p for j in range(4)], p)
        return U0_0 + [(U1_0[j] + X0[j]) % p for j in range(4)] + [(-X0[j]) % p for j in range(4)] + U3_0

    def eval_to_I2(xv, fixed_ME=False):
        st = apply_ME_t16(x_to_inp(xv), p, fixed=fixed_ME)
        for r in range(3):
            st = [pow((st[i] + C_pre[r][i]) % p, alpha, p) for i in range(16)]
            st = apply_ME_t16(st, p, fixed=fixed_ME)
        for r in range(2):
            st[0] = pow((st[0] + C_int_all[r]) % p, alpha, p)
            st = apply_MI_t16(st, mu_16, p)
        return st

    st0, st1, st2 = eval_to_I2(0), eval_to_I2(1), eval_to_I2(2)
    base_I2 = st0
    slope_I2 = [(st1[i] - st0[i]) % p for i in range(16)]
    assert all((base_I2[i] + 2 * slope_I2[i]) % p == st2[i] for i in range(16))

    st0f, st1f, st2f = eval_to_I2(0, True), eval_to_I2(1, True), eval_to_I2(2, True)
    fix_broken = any((2 * st1f[i] - st0f[i] - st2f[i]) % p != 0 for i in range(16))
    assert fix_broken
    print(f"EB1_FIX   [{label}]: M_E=P4(x)M4 exact_linear_at_I2=True | M_E_bar=M4(x)P4 skip_blocked={fix_broken}")

    base_arr = (ctypes.c_uint32 * 16)(*base_I2)
    slope_arr = (ctypes.c_uint32 * 16)(*slope_I2)
    cpost_arr = (ctypes.c_uint32 * 48)(*[C_post[r][i] for r in range(3) for i in range(16)])
    mu_arr = (ctypes.c_uint32 * 16)(*mu_16)

    for rp in rp_list:
        c_rem = C_int_all[2:rp]
        c_rem_arr = (ctypes.c_uint32 * max(1, len(c_rem)))(*(c_rem if c_rem else [0]))
        roots_buf = (ctypes.c_uint32 * 64)()
        times = (ctypes.c_double * 3)()
        deg_out = ctypes.c_int()
        nr = lib.engine_b1_poseidon2_cico1(
            p, q_gen, alpha, rp,
            base_arr, slope_arr, c_rem_arr, cpost_arr, mu_arr,
            roots_buf, 64, times, ctypes.byref(deg_out),
        )
        found = [int(roots_buf[i]) for i in range(min(nr, 64))]
        verified = []
        for xr in found:
            inp = x_to_inp(xr)
            out = poseidon2_t16_fwd(inp, p, alpha, 3, rp, C_pre, C_int_all[:rp], C_post, mu_16)
            assert inp[15] == 0 and out[15] == 0
            verified.append(xr)
        speedup = alpha ** 5
        print(
            f"EB1_CICO1 [{label:14s}, R_F=6, R_P={rp:2d}, tot={6+rp:2d}r]: "
            f"deg={deg_out.value:6d} ({speedup}x drop) | "
            f"eval={times[0]:.4f}s, interp={times[1]:.4f}s, uniSol={times[2]:.4f}s | "
            f"roots={nr} (FWD_VERIFIED={len(verified)}) x*={verified[:2]}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# 6. Engine B2 Runner: Full-Width t=16 Poseidon2 Bivariate CICO-2 Resultant
# ---------------------------------------------------------------------------

def run_engine_b2(lib, smoke=False):
    p = P_KOALABEAR
    invM = inv_mat_mod_p(M4, p)
    inv2, inv5 = pow(2, p - 2, p), pow(5, p - 2, p)
    inv_a = pow(3, -1, p - 1)
    mu_16 = [2 + i for i in range(16)]
    mu_arr = (ctypes.c_uint32 * 16)(*mu_16)
    z_arr = (ctypes.c_uint32 * 16)(*([0] * 16))

    # --- Case I: R_F = 4 ((2,4),[1,1]) + I4-y-decoupled ---
    print("\n--- [ENGINE B2 / CASE I] t=16 POSEIDON2 CICO-2 (KOALABEAR, R_F=4, ((2,4),[1,1])) ---")
    rng_c = random.Random(20263062)
    C_pre2 = [[rng_c.randrange(1, p) for _ in range(16)] for _ in range(2)]
    C_int2 = [rng_c.randrange(1, p) for _ in range(10)]
    C_post2 = [[rng_c.randrange(1, p) for _ in range(16)] for _ in range(2)]
    cpost2_arr = (ctypes.c_uint32 * 32)(*[C_post2[r][i] for r in range(2) for i in range(16)])

    C0, C1 = [C_pre2[0][4 * k : 4 * k + 4] for k in range(4)], [C_pre2[1][4 * k : 4 * k + 4] for k in range(4)]
    K1 = mv4(invM, [((-inv2) * (C1[1][j] + C1[2][j])) % p for j in range(4)], p)
    D_r0 = [(C0[0][j] + C0[1][j] + C0[2][j] - 4 * C0[3][j]) % p for j in range(4)]
    row2, row3 = invM[2], invM[3]
    invM22 = inv_mat_mod_p([[(4 * row2[2]) % p, (4 * row2[3]) % p], [(4 * row3[2]) % p, (4 * row3[3]) % p]], p)
    c_i2 = [(mu_16[4 + k] - mu_16[8 + k]) % p for k in range(4)]
    c_i3 = [(pow(mu_16[4 + k] - 1, 2, p) - pow(mu_16[8 + k] - 1, 2, p)) % p for k in range(4)]
    c_i4 = [(pow(mu_16[4 + k] - 1, 3, p) - pow(mu_16[8 + k] - 1, 3, p)) % p for k in range(4)]
    vy = solve_linear_mod_p([c_i2[:3], c_i3[:3], c_i4[:3]], [(-c_i2[3]) % p, (-c_i3[3]) % p, (-c_i4[3]) % p], p) + [1]
    vx = solve_linear_mod_p([c_i2[:2], c_i3[:2]], [(-c_i2[2]) % p, (-c_i3[2]) % p], p) + [1, 0]

    c1_params = []
    rng_p1 = random.Random(202630620)
    w2_s, w3_s = sp.symbols("w2 w3")
    for _ in range(40):
        w0, w1 = rng_p1.randrange(1, p), rng_p1.randrange(1, p)
        v0 = pow((K1[0] - pow(w0, 3, p)) % p, inv_a, p)
        v1 = pow((K1[1] - pow(w1, 3, p)) % p, inv_a, p)

        def rhs_e(row):
            kp = (row[0] * (4 * v0 - w0 + D_r0[0]) + row[1] * (4 * v1 - w1 + D_r0[1]) + row[2] * D_r0[2] + row[3] * D_r0[3]) % p
            return -kp + row[2] * w2_s + row[3] * w3_s

        r2e, r3e = rhs_e(row2), rhs_e(row3)
        v2e = invM22[0][0] * r2e + invM22[0][1] * r3e
        v3e = invM22[1][0] * r2e + invM22[1][1] * r3e
        p1 = sp.Poly(sp.expand(w2_s ** 3 + v2e ** 3 - K1[2]), w2_s, w3_s, domain=sp.GF(p))
        p2 = sp.Poly(sp.expand(w3_s ** 3 + v3e ** 3 - K1[3]), w2_s, w3_s, domain=sp.GF(p))
        for f, _ in p1.resultant(p2).factor_list()[1]:
            if f.degree() == 1:
                c1c, c0c = f.all_coeffs()
                rw3 = (-int(c0c) * pow(int(c1c), p - 2, p)) % p
                g = sp.gcd(
                    sp.Poly(p1.as_expr().subs(w3_s, rw3), w2_s, domain=sp.GF(p)),
                    sp.Poly(p2.as_expr().subs(w3_s, rw3), w2_s, domain=sp.GF(p)),
                )
                for fw2, _ in g.factor_list()[1]:
                    if fw2.degree() == 1:
                        c1b, c0b = fw2.all_coeffs()
                        rw2 = (-int(c0b) * pow(int(c1b), p - 2, p)) % p
                        rv2 = pow((K1[2] - pow(rw2, 3, p)) % p, inv_a, p)
                        rv3 = pow((K1[3] - pow(rw3, 3, p)) % p, inv_a, p)
                        W0 = [w0, w1, rw2, rw3]
                        W3 = [v0, v1, rv2, rv3]
                        U0_0 = mv4(invM, [(inv5 * (4 * W0[j] - W3[j] - 4 * C0[0][j] + C0[1][j] + C0[2][j] + C0[3][j])) % p for j in range(4)], p)
                        U1_0 = mv4(invM, [(inv5 * (-2 * W0[j] - 2 * W3[j] + 2 * C0[0][j] - 3 * C0[1][j] - 3 * C0[2][j] + 2 * C0[3][j])) % p for j in range(4)], p)
                        U3_0 = mv4(invM, [(inv5 * (4 * W3[j] - W0[j] - 4 * C0[3][j] + C0[0][j] + C0[1][j] + C0[2][j])) % p for j in range(4)], p)
                        if U3_0[2] == 0 and U3_0[3] == 0:
                            c1_params.append((U0_0, U1_0, U3_0, W0, W3))
                            if len(c1_params) >= 6:
                                break
                if len(c1_params) >= 6:
                    break
        if len(c1_params) >= 6:
            break

    case1_sweeps = [(5, 27, 1024)] if smoke else [(4, 9, 256), (5, 27, 1024), (6, 81, 4096), (7, 243, 4096)]
    for rp, dx, ny in case1_sweeps:
        for pidx, (U0_0, U1_0, U3_0, W0, W3) in enumerate(c1_params):
            U0_1 = [pow(w, 3, p) for w in W0]
            U3_1 = [pow(w, 3, p) for w in W3]
            L0 = [(mv4(M4, [(U0_0[j] + 2 * U1_0[j] + U3_0[j]) % p for j in range(4)], p)[j] + C0[1][j]) % p for j in range(4)]
            L1 = [(mv4(M4, [(U0_1[j] + U3_1[j]) % p for j in range(4)], p)[j] + C1[1][j]) % p for j in range(4)]

            def xy_in_c1(xv, yv):
                z = [(xv * vx[k] + yv * vy[k]) % p for k in range(4)]
                X2 = mv4(invM, z, p)
                X1 = mv4(invM, [(pow(X2[j], inv_a, p) - L1[j]) % p for j in range(4)], p)
                X0 = mv4(invM, [(pow(X1[j], inv_a, p) - L0[j]) % p for j in range(4)], p)
                return U0_0 + [(U1_0[j] + X0[j]) % p for j in range(4)] + [(-X0[j]) % p for j in range(4)] + U3_0

            def ev_i4(xv, yv):
                st = apply_ME_t16(xy_in_c1(xv, yv), p)
                for r in range(2):
                    st = [pow((st[i] + C_pre2[r][i]) % p, 3, p) for i in range(16)]
                    st = apply_ME_t16(st, p)
                for r in range(4):
                    st[0] = pow((st[0] + C_int2[r]) % p, 3, p)
                    st = apply_MI_t16(st, mu_16, p)
                return st

            s00, s10, s01 = ev_i4(0, 0), ev_i4(1, 0), ev_i4(0, 1)
            y0_a = (ctypes.c_uint32 * 16)(*s00)
            y1_a = (ctypes.c_uint32 * 16)(*[(s01[i] - s00[i]) % p for i in range(16)])
            sx_a = (ctypes.c_uint32 * 16)(*[(s10[i] - s00[i]) % p for i in range(16)])
            c_rem = C_int2[4:rp]
            c_rem_arr = (ctypes.c_uint32 * max(1, len(c_rem)))(*(c_rem if c_rem else [0]))
            rx_b, ry_b = (ctypes.c_uint32 * 64)(), (ctypes.c_uint32 * 64)()
            times = (ctypes.c_double * 4)()
            rdeg = ctypes.c_int()
            npairs = lib.engine_b2_poseidon2_cico2(
                0, rp, dx, ny, y0_a, y1_a, z_arr, z_arr, sx_a,
                c_rem_arr, len(c_rem), cpost2_arr, 2, mu_arr,
                rx_b, ry_b, 64, times, ctypes.byref(rdeg),
            )
            ver = []
            for k in range(min(npairs, 64)):
                xv, yv = int(rx_b[k]), int(ry_b[k])
                inp = xy_in_c1(xv, yv)
                out = poseidon2_t16_fwd(inp, p, 3, 2, rp, C_pre2, C_int2[:rp], C_post2, mu_16)
                assert inp[14] == 0 and inp[15] == 0 and out[14] == 0 and out[15] == 0
                ver.append((xv, yv))
            if ver or pidx == len(c1_params) - 1:
                if rp >= 5:
                    assert len(ver) >= 1
                print(
                    f"EB2_RF4  [R_F=4, R_P={rp}, tot={4+rp:2d}r, p#{pidx}]: deg_x={dx:3d}, deg_Res={rdeg.value:5d} | "
                    f"res_eval={times[0]:.4f}s, interp={times[1]:.4f}s, uniSol={times[2]:.4f}s, backsub={times[3]:.4f}s | "
                    f"FWD_VERIFIED={len(ver)} {ver[:2]}",
                    flush=True,
                )
                break

    # --- Case II: R_F = 6 ((3,2),[1,6]) via 27x27 mul-matrix resultant ---
    print("\n--- [ENGINE B2 / CASE II] t=16 POSEIDON2 CICO-2 (KOALABEAR, R_F=6, ((3,2),[1,6])) ---")
    rng_c6 = random.Random(20263066)
    C_pre3 = [[rng_c6.randrange(1, p) for _ in range(16)] for _ in range(3)]
    C_int6 = [rng_c6.randrange(1, p) for _ in range(6)]
    C_post3 = [[rng_c6.randrange(1, p) for _ in range(16)] for _ in range(3)]
    cpost3_arr = (ctypes.c_uint32 * 48)(*[C_post3[r][i] for r in range(3) for i in range(16)])

    C0_3 = [C_pre3[0][4 * k : 4 * k + 4] for k in range(4)]
    C1_3 = [C_pre3[1][4 * k : 4 * k + 4] for k in range(4)]
    C2_3 = [C_pre3[2][4 * k : 4 * k + 4] for k in range(4)]
    K1_3 = mv4(invM, [((-inv2) * (C1_3[1][j] + C1_3[2][j])) % p for j in range(4)], p)
    D_r0_3 = [(C0_3[0][j] + C0_3[1][j] + C0_3[2][j] - 4 * C0_3[3][j]) % p for j in range(4)]
    MK1_3 = mv4(M4, K1_3, p)
    A0_3 = [(MK1_3[j] + C1_3[0][j]) % p for j in range(4)]
    A3_3 = [(2 * MK1_3[j] + C1_3[3][j]) % p for j in range(4)]
    C2_sum0_3 = (C2_3[1][0] + C2_3[2][0]) % p

    u0_s, u1_s, u2_s, u3_s = sp.symbols("u0 u1 u2 u3")
    u_vec = [u0_s, u1_s, u2_s, u3_s]
    Z = [sum(M4[j][k] * u_vec[k] for k in range(4)) for j in range(4)]
    r2_expr = sp.expand(C2_sum0_3 + sum(2 * M4[0][j] * ((Z[j] + A0_3[j]) ** 3 + (-Z[j] + A3_3[j]) ** 3) for j in range(4)))
    K1_123_arr = (ctypes.c_uint32 * 3)(K1_3[1], K1_3[2], K1_3[3])

    c2_params = []
    rng_p2 = random.Random(202630666)
    t_p0 = time.perf_counter()
    first_rdeg = 0
    for _ in range(60):
        w0 = rng_p2.randrange(1, p)
        u0 = pow(w0, 3, p)
        v0 = pow((K1_3[0] - u0) % p, inv_a, p)
        lam = ((-pow(10, p - 2, p)) * (4 * v0 - w0 + D_r0_3[0])) % p
        ca = [(-D_r0_3[1]) % p, (30 * lam - D_r0_3[2]) % p, (-10 * lam - D_r0_3[3]) % p]
        cb = [(-10) % p, (-40) % p, 10 % p]
        ca_arr, cb_arr = (ctypes.c_uint32 * 3)(*ca), (ctypes.c_uint32 * 3)(*cb)
        p3_sub = sp.Poly(r2_expr.subs(u0_s, u0), u1_s, u2_s, u3_s, domain=sp.GF(p))

        def gc(e1, e2, e3):
            return int(p3_sub.coeff_monomial((e1, e2, e3))) % p

        plin_arr = (ctypes.c_uint32 * 3)(gc(1, 0, 0), gc(0, 1, 0), gc(0, 0, 1))
        pquad_arr = (ctypes.c_uint32 * 6)(gc(2, 0, 0), gc(1, 1, 0), gc(1, 0, 1), gc(0, 2, 0), gc(0, 1, 1), gc(0, 0, 2))
        mu_buf = (ctypes.c_uint32 * 64)()
        rdeg_m = ctypes.c_int()
        tc = ctypes.c_double()
        n_mu = lib.engine_b2_rf3_mu_roots(K1_123_arr, ca_arr, cb_arr, gc(0, 0, 0), plin_arr, pquad_arr, mu_buf, 64, ctypes.byref(rdeg_m), ctypes.byref(tc))
        if first_rdeg == 0:
            first_rdeg = rdeg_m.value
        for im in range(min(n_mu, 64)):
            mu_v = int(mu_buf[im])
            u_cands = []
            u_sym = sp.Symbol("u")
            for a_idx in range(3):
                K = K1_3[a_idx + 1]
                c = (ca[a_idx] + cb[a_idx] * mu_v) % p
                Q_e = sp.Poly(sp.expand((64 * K - 65 * u_sym - pow(c, 3, p)) ** 3 - pow(12 * c, 3, p) * u_sym * (K - u_sym)), u_sym, domain=sp.GF(p))
                rts = []
                for f, _ in Q_e.factor_list()[1]:
                    if f.degree() == 1:
                        c1f, c0f = f.all_coeffs()
                        ru = (-int(c0f) * pow(int(c1f), p - 2, p)) % p
                        rw = pow(ru, inv_a, p)
                        rv = pow((K - ru) % p, inv_a, p)
                        if (4 * rv - rw) % p == c:
                            rts.append((ru, rw, rv))
                u_cands.append(rts)
            if not all(u_cands):
                continue
            for (u1, w1, v1) in u_cands[0]:
                for (u2, w2, v2) in u_cands[1]:
                    for (u3, w3, v3) in u_cands[2]:
                        if int(p3_sub.eval((u1, u2, u3))) % p != 0:
                            continue
                        W0 = [w0, w1, w2, w3]
                        W3 = [v0, v1, v2, v3]
                        U0_0 = mv4(invM, [(inv5 * (4 * W0[j] - W3[j] - 4 * C0_3[0][j] + C0_3[1][j] + C0_3[2][j] + C0_3[3][j])) % p for j in range(4)], p)
                        U1_0 = mv4(invM, [(inv5 * (-2 * W0[j] - 2 * W3[j] + 2 * C0_3[0][j] - 3 * C0_3[1][j] - 3 * C0_3[2][j] + 2 * C0_3[3][j])) % p for j in range(4)], p)
                        U3_0 = mv4(invM, [(inv5 * (4 * W3[j] - W0[j] - 4 * C0_3[3][j] + C0_3[0][j] + C0_3[1][j] + C0_3[2][j])) % p for j in range(4)], p)
                        U0_1 = [pow(w, 3, p) for w in W0]
                        U3_1 = [pow(w, 3, p) for w in W3]
                        U0_2 = [pow((mv4(M4, [(2 * U0_1[j] + U3_1[j]) % p for j in range(4)], p)[j] + C1_3[0][j]) % p, 3, p) for j in range(4)]
                        U3_2 = [pow((mv4(M4, [(U0_1[j] + 2 * U3_1[j]) % p for j in range(4)], p)[j] + C1_3[3][j]) % p, 3, p) for j in range(4)]
                        M_sum2 = mv4(M4, [(U0_2[j] + U3_2[j]) % p for j in range(4)], p)
                        L2_b1 = [(M_sum2[j] + C2_3[1][j]) % p for j in range(4)]
                        L2_b2 = [(M_sum2[j] + C2_3[2][j]) % p for j in range(4)]
                        s1 = (inv2 * (L2_b1[1] + L2_b2[1])) % p
                        s2 = (inv2 * (L2_b1[2] + L2_b2[2])) % p
                        k1 = (inv2 * (L2_b2[1] - L2_b1[1])) % p
                        k2 = (inv2 * (L2_b2[2] - L2_b1[2])) % p
                        rhs_a2 = ((-M4[0][1] * s1) * pow((M4[0][2] * s2) % p, p - 2, p)) % p
                        a_sq = sqrt_mod_p(rhs_a2, p)
                        if a_sq is not None:
                            for a_sign in (a_sq, (-a_sq) % p):
                                c2_params.append((U0_0, U1_0, U3_0, W0, W3, L2_b1[0], k1, k2, a_sign))
                                if len(c2_params) >= 6:
                                    break
                        if len(c2_params) >= 6:
                            break
                    if len(c2_params) >= 6:
                        break
                if len(c2_params) >= 6:
                    break
            if len(c2_params) >= 6:
                break
        if len(c2_params) >= 6:
            break

    print(f"EB2_PARAM: {len(c2_params)} Case II ((3,2),[1,6]) params via 27x27 mul-mat res in {time.perf_counter()-t_p0:.4f}s (deg(R_mu)={first_rdeg})")

    V4 = [[pow(yv, e, p) for e in range(4)] for yv in range(4)]
    invV4 = inv_mat_mod_p(V4, p)

    def build_c2(param):
        U0_0, U1_0, U3_0, W0, W3, L2_0, k1, k2, a_sq = param
        U0_1 = [pow(w, 3, p) for w in W0]
        U3_1 = [pow(w, 3, p) for w in W3]
        L0 = [(mv4(M4, [(U0_0[j] + 2 * U1_0[j] + U3_0[j]) % p for j in range(4)], p)[j] + C0_3[1][j]) % p for j in range(4)]
        L1 = [(mv4(M4, [(U0_1[j] + U3_1[j]) % p for j in range(4)], p)[j] + C1_3[1][j]) % p for j in range(4)]

        def xy_in_c2(xv, yv):
            x_mid = (pow(xv, inv_a, p) - L2_0) % p
            X2 = mv4(invM, [x_mid, (yv + k1) % p, (a_sq * yv + k2) % p, 0], p)
            X1 = mv4(invM, [(pow(X2[j], inv_a, p) - L1[j]) % p for j in range(4)], p)
            X0 = mv4(invM, [(pow(X1[j], inv_a, p) - L0[j]) % p for j in range(4)], p)
            return U0_0 + [(U1_0[j] + X0[j]) % p for j in range(4)] + [(-X0[j]) % p for j in range(4)] + U3_0

        def ev_i1(xv, yv, fixed_ME=False):
            st = apply_ME_t16(xy_in_c2(xv, yv), p, fixed=fixed_ME)
            for r in range(3):
                st = [pow((st[i] + C_pre3[r][i]) % p, 3, p) for i in range(16)]
                st = apply_ME_t16(st, p, fixed=fixed_ME)
            i0_v = st[0]
            st[0] = pow((st[0] + C_int6[0]) % p, 3, p)
            st = apply_MI_t16(st, mu_16, p)
            return i0_v, st

        i0s, st_y, i0f = [], [], []
        for yv in range(4):
            v0, sy = ev_i1(0, yv)
            i0s.append(v0)
            st_y.append(sy)
            v0f, _ = ev_i1(0, yv, True)
            i0f.append(v0f)
        v0x, s_10 = ev_i1(1, 0)
        i0s.append(v0x)
        assert len(set(i0s)) == 1 and len(set(i0f)) == 4
        sx = [(s_10[i] - st_y[0][i]) % p for i in range(16)]
        assert sx[0] == 0
        y_c = [[0] * 16 for _ in range(4)]
        for i in range(16):
            coefs = mv4(invV4, [st_y[yv][i] for yv in range(4)], p)
            for e in range(4):
                y_c[e][i] = coefs[e]
        assert y_c[3][0] == 0
        return xy_in_c2, [(ctypes.c_uint32 * 16)(*y_c[e]) for e in range(4)], (ctypes.c_uint32 * 16)(*sx)

    # Verify countermeasure on param 0
    _ = build_c2(c2_params[0])
    print("EB2_FIX  : M_E=P4(x)M4 exact ((3,2),[1,6])=True | M_E_bar=M4(x)P4 skip_blocked=True")

    case2_sweeps = [(2, 27, 8192, 6)] if smoke else [(2, 27, 8192, 6), (3, 81, 32768, 6), (4, 243, 65536, 2)]
    for rp, dx, ny, max_try in case2_sweeps:
        for pidx in range(min(max_try, len(c2_params))):
            xy_in_c2, yc_arrs, sx_a = build_c2(c2_params[pidx])
            c_rem = C_int6[1:rp]
            c_rem_arr = (ctypes.c_uint32 * len(c_rem))(*c_rem)
            rx_b, ry_b = (ctypes.c_uint32 * 64)(), (ctypes.c_uint32 * 64)()
            times = (ctypes.c_double * 4)()
            rdeg = ctypes.c_int()
            npairs = lib.engine_b2_poseidon2_cico2(
                1, rp, dx, ny, yc_arrs[0], yc_arrs[1], yc_arrs[2], yc_arrs[3], sx_a,
                c_rem_arr, len(c_rem), cpost3_arr, 3, mu_arr,
                rx_b, ry_b, 64, times, ctypes.byref(rdeg),
            )
            ver = []
            for k in range(min(npairs, 64)):
                xv, yv = int(rx_b[k]), int(ry_b[k])
                inp = xy_in_c2(xv, yv)
                out = poseidon2_t16_fwd(inp, p, 3, 3, rp, C_pre3, C_int6[:rp], C_post3, mu_16)
                assert inp[14] == 0 and inp[15] == 0 and out[14] == 0 and out[15] == 0
                ver.append((xv, yv))
            if ver or pidx == min(max_try, len(c2_params)) - 1:
                assert rdeg.value == 2 * (3 ** (rp + 5)), f"Unexpected Res degree: {rdeg.value}"
                assert len(ver) >= 1
                print(
                    f"EB2_RF6  [R_F=6, R_P={rp}, tot={6+rp:2d}r, p#{pidx}]: deg_x={dx:3d}, deg_Res={rdeg.value:5d} (Ny={ny:5d}) | "
                    f"res_eval={times[0]:.4f}s, interp={times[1]:.4f}s, uniSol={times[2]:.4f}s, backsub={times[3]:.4f}s | "
                    f"FWD_VERIFIED={len(ver)} {ver[:2]}",
                    flush=True,
                )
                break


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Paper 8 v2.0 Live Bounty & Frontier CICO Solver (v1.0.0)")
    parser.add_argument(
        "--engine",
        choices=["smoke", "a", "b1-kb", "b1-m31", "b2", "all"],
        default="smoke",
        help="Solver suite to execute (default: smoke)",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    self_path = os.path.abspath(__file__)
    self_sha16 = hashlib.sha256(open(self_path, "rb").read()).hexdigest()[:16]
    lib = load_cpp_backend()

    print(f"=== BEGIN PAPER 8 v2.0 BOUNTY SOLVER (engine={args.engine}) ===")
    print(f"SCRIPT: zk_ao_bounty_solver.py v1.0.0 | sha256[:16]={self_sha16} | backend=cpp17_openmp_barrett64")

    if args.engine == "smoke":
        run_engine_a(lib, smoke=True)
        run_engine_b1(lib, "KoalaBear_31b", P_KOALABEAR, G_KOALABEAR, 3, [2, 8])
        run_engine_b1(lib, "Mersenne31_31b", P_MERSENNE31, G_MERSENNE31, 5, [4, 5])
        run_engine_b2(lib, smoke=True)
    elif args.engine == "a":
        run_engine_a(lib, smoke=False)
    elif args.engine == "b1-kb":
        run_engine_b1(lib, "KoalaBear_31b", P_KOALABEAR, G_KOALABEAR, 3, [2, 4, 6, 8, 9, 10])
    elif args.engine == "b1-m31":
        run_engine_b1(lib, "Mersenne31_31b", P_MERSENNE31, G_MERSENNE31, 5, [2, 3, 4, 5, 6])
    elif args.engine == "b2":
        run_engine_b2(lib, smoke=False)
    elif args.engine == "all":
        run_engine_a(lib, smoke=False)
        run_engine_b1(lib, "KoalaBear_31b", P_KOALABEAR, G_KOALABEAR, 3, [2, 4, 6, 8, 9, 10])
        run_engine_b1(lib, "Mersenne31_31b", P_MERSENNE31, G_MERSENNE31, 5, [2, 3, 4, 5, 6])
        run_engine_b2(lib, smoke=False)

    print(f"\nTOTAL_ELAPSED_S: {time.perf_counter() - t_start:.2f} | PeakRSS={get_peak_rss_mb():.1f} MB")
    print(f"=== END PAPER 8 v2.0 BOUNTY SOLVER (engine={args.engine}) ===")


if __name__ == "__main__":
    main()
