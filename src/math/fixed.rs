//! THE RADIANT (`0.1.0` — Prime Radiant) — Math: Pure-Integer Fixed-Point Transcendentals & Operators
//!
//! Zero runtime floats in production code | Bit-exact across all five Pentarchy targets.
//!
//! Numeric Hygiene Standard:
//! - `Q1.14` (`1.0 == 16_384`): public API probabilities, stresses, log-odds, rates.
//! - `Q1.28` (`1.0 == 2^28`): internal guard-bit integrators (Hawkes decay, CTMC beliefs,
//!   transcendental intermediates) using symmetric round-to-nearest => `< 1 LSB_Q14` drift
//!   across 40,320+ live 15-second ticks without error-diffusion complexity.
//! - `Q40`   (`1.0 == 2^40`): anytime-valid Ville supermartingales (intentional floor).

#![allow(clippy::needless_range_loop)]

pub const Q14_ONE: i32 = 16_384;
pub const Q14_ONE_I16: i16 = 16_384;
pub const Q14_ONE_I64: i64 = 16_384;
pub const Q28_ONE: i64 = 1_i64 << 28;
pub const Q28_ONE_I128: i128 = 1_i128 << 28;
pub const Q40_ONE: u64 = 1_u64 << 40;

/// Exact `round(ln(2) * 2^14)` and `round(ln(2) * 2^28)`.
pub const LN2_Q14: i32 = 11_357;
pub const LN2_Q28: i128 = 186_065_279;

/// Exact 5 Gauss-Chebyshev nodes `xi_m = cos((2m+1)*pi/10)` & basis `T_k(xi_m)` in Q1.14.
pub const CHEB_XI_Q14: [i32; 5] = [15_582, 9_630, 0, -9_630, -15_582];
pub const CHEB_T_Q14: [[i32; 5]; 5] = [
    [16_384, 16_384, 16_384, 16_384, 16_384],
    [15_582, 9_630, 0, -9_630, -15_582],
    [13_255, -5_063, -16_384, -5_063, 13_255],
    [9_630, -15_582, 0, 15_582, -9_630],
    [5_063, -13_255, 16_384, -13_255, 5_063],
];

/// Canonical Elfving-Kingman 4-regime CTMC prior generator `Q` in `Q1.28 / week`.
/// Used as shrinkage prior for empirically distilled per-field generators.
pub const CANONICAL_CTMC_Q_Q28: [[i64; 4]; 4] = [
    [-17_561_353, 13_736_752, 3_092_056, 732_545],
    [37_172_818, -67_057_590, 27_890_783, 1_993_989],
    [5_902_891, 52_021_274, -87_232_277, 29_308_112],
    [4_260_900, 18_491_905, 65_431_714, -88_184_519],
];

/// 95% normal quantile `z = 1.96` and `z^2 = 3.8416` in Q1.14 for exact integer Wilson LB.
const WILSON_Z_Q14: u128 = 32_113;
const WILSON_Z2_Q14: u128 = 62_941;

// =========================================================================
// 0. SYMMETRIC ROUND-TO-NEAREST PRIMITIVES
// =========================================================================

/// Symmetric round-to-nearest `v / 2^14` (zero systematic floor bias).
#[inline(always)]
pub const fn round_shift14_i64(v: i64) -> i32 {
    const HALF: i64 = 1_i64 << 13;
    let r = if v >= 0 {
        (v.saturating_add(HALF)) >> 14
    } else {
        -((-v).saturating_add(HALF) >> 14)
    };
    if r > i32::MAX as i64 {
        i32::MAX
    } else if r < i32::MIN as i64 {
        i32::MIN
    } else {
        r as i32
    }
}

/// Symmetric round-to-nearest `v / 2^14` from `i128` to `i32`.
#[inline(always)]
pub const fn round_shift14_i128(v: i128) -> i32 {
    const HALF: i128 = 1_i128 << 13;
    let r = if v >= 0 {
        (v + HALF) >> 14
    } else {
        -((-v + HALF) >> 14)
    };
    if r > i32::MAX as i128 {
        i32::MAX
    } else if r < i32::MIN as i128 {
        i32::MIN
    } else {
        r as i32
    }
}

/// Symmetric round-to-nearest `v / 2^28` from `i128` to `i64`.
#[inline(always)]
pub const fn round_shift28_i128(v: i128) -> i64 {
    const HALF: i128 = 1_i128 << 27;
    let r = if v >= 0 {
        (v + HALF) >> 28
    } else {
        -((-v + HALF) >> 28)
    };
    if r > i64::MAX as i128 {
        i64::MAX
    } else if r < i64::MIN as i128 {
        i64::MIN
    } else {
        r as i64
    }
}

// =========================================================================
// 1. EXACT INTEGER ROOTS
// =========================================================================

#[inline]
pub const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1_u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

#[inline]
pub const fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1_u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Square root of a non-negative `Q1.14` fixed-point value (`<= 1 LSB`).
#[inline]
pub const fn sqrt_q14(x_q14: i32) -> i32 {
    if x_q14 <= 0 {
        return 0;
    }
    isqrt_u64((x_q14 as u64) << 14) as i32
}

// =========================================================================
// 2. <= 1 LSB PURE-INTEGER TRANSCENDENTALS (Q1.14 & Q1.28)
// =========================================================================

/// Computes `ln(m)` in `Q28` for `m_q28 in [Q28_ONE, 2 * Q28_ONE)` using
/// `ln(m) = 2 * (u + u^3/3 + u^5/5 + u^7/7 + u^9/9)` where `u = (m-1)/(m+1) in [0, 1/3)`.
#[inline]
fn ln_mantissa_q28(m_q28: i128) -> i128 {
    let u = ((m_q28 - Q28_ONE_I128) << 28) / (m_q28 + Q28_ONE_I128);
    let u2 = (u * u) >> 28;
    let t3 = (u * u2) >> 28;
    let t5 = (t3 * u2) >> 28;
    let t7 = (t5 * u2) >> 28;
    let t9 = (t7 * u2) >> 28;
    2 * (u + t3 / 3 + t5 / 5 + t7 / 7 + t9 / 9)
}

/// Exact natural logarithm `ln(x_q14 / 16384)` in `Q1.14` (`<= 1 LSB` across all `u32 > 0`).
pub fn ln_q14(x_q14: u32) -> i32 {
    if x_q14 == 0 {
        return -163_840;
    }
    let msb = 31 - x_q14.leading_zeros() as i32;
    let m_q28 = if msb <= 28 {
        (x_q14 as i128) << (28 - msb)
    } else {
        (x_q14 as i128) >> (msb - 28)
    };
    let ln_x_q28 = ((msb - 14) as i128) * LN2_Q28 + ln_mantissa_q28(m_q28);
    round_shift14_i128(ln_x_q28)
}

/// Exact base-2 logarithm `log2(x_q14 / 16384)` in `Q1.14` (`<= 1 LSB` across all `u32 > 0`).
pub fn log2_q14(x_q14: u32) -> i32 {
    if x_q14 == 0 {
        return -236_372;
    }
    let msb = 31 - x_q14.leading_zeros() as i32;
    let m_q28 = if msb <= 28 {
        (x_q14 as i128) << (28 - msb)
    } else {
        (x_q14 as i128) >> (msb - 28)
    };
    let ln_m = ln_mantissa_q28(m_q28);
    let frac_q14 = ((ln_m << 14) + (LN2_Q28 / 2)) / LN2_Q28;
    (msb - 14) * Q14_ONE + frac_q14 as i32
}

/// Exact base-2 logarithm `log2(x)` in `Q1.14` for raw positive integers `x: u64` (`<= 1 LSB`).
pub fn log2_u64_q14(x: u64) -> i32 {
    if x <= 1 {
        return 0;
    }
    let k = 63 - x.leading_zeros() as i32;
    let m_q28 = if k <= 28 {
        (x as i128) << (28 - k)
    } else {
        (x as i128) >> (k - 28)
    };
    let ln_m = ln_mantissa_q28(m_q28);
    let frac_q14 = ((ln_m << 14) + (LN2_Q28 / 2)) / LN2_Q28;
    (k << 14) + frac_q14 as i32
}

/// High-precision `exp(-x_q28 / 2^28)` in `Q1.28` (`<= 2 LSB_Q28`, strictly monotone).
/// Powers guard-bit `Q1.28` time integrators with zero sticky stall and zero floor collapse.
pub fn exp_neg_q28(x_q28: u64) -> i64 {
    if x_q28 == 0 {
        return Q28_ONE;
    }
    // exp(-21) * 2^28 = 0.203 < 0.5 -> exact 0 in Q28.
    if x_q28 >= 21 * (Q28_ONE as u64) {
        return 0;
    }
    let x = x_q28 as i128;
    let mut k = (x / LN2_Q28) as u32;
    let mut r = x - (k as i128) * LN2_Q28;
    if r > (LN2_Q28 >> 1) {
        k += 1;
        r -= LN2_Q28;
    }
    if k >= 30 {
        return 0;
    }
    let r2 = round_shift28_i128(r * r) as i128;
    let r3 = round_shift28_i128(r2 * r) as i128;
    let r4 = round_shift28_i128(r3 * r) as i128;
    let r5 = round_shift28_i128(r4 * r) as i128;
    let r6 = round_shift28_i128(r5 * r) as i128;
    let r7 = round_shift28_i128(r6 * r) as i128;
    let r8 = round_shift28_i128(r7 * r) as i128;
    let exp_neg_r = Q28_ONE_I128 - r + r2 / 2 - r3 / 6 + r4 / 24 - r5 / 120 + r6 / 720 - r7 / 5_040
        + r8 / 40_320;
    let val = if k == 0 {
        exp_neg_r
    } else {
        (exp_neg_r.max(0) + (1_i128 << (k - 1))) >> k
    };
    val.clamp(0, Q28_ONE_I128) as i64
}

/// Exact exponential decay `exp(-x_q14 / 16384)` in `Q1.14` (`<= 1 LSB`, strictly monotone).
#[inline]
pub fn exp_neg_q14(x_q14: u32) -> i32 {
    if x_q14 == 0 {
        return Q14_ONE;
    }
    if x_q14 >= 180_224 {
        return 0;
    }
    let q28 = exp_neg_q28((x_q14 as u64) << 14);
    round_shift14_i64(q28).clamp(0, Q14_ONE)
}

/// Exact `Q1.28` continuous-time semigroup decay `exp(-rate_q14 * dt_q14 / 2^28)`.
/// Note: `Q1.14 * Q1.14` yields exact `Q1.28` with zero pre-exponent truncation!
#[inline]
pub fn decay_factor_q28(rate_q14: i32, dt_q14: i32) -> i64 {
    if rate_q14 <= 0 || dt_q14 <= 0 {
        return Q28_ONE;
    }
    let arg_q28 = (rate_q14 as u64).saturating_mul(dt_q14 as u64);
    exp_neg_q28(arg_q28)
}

/// Continuous-time semigroup decay `exp(-rate_q14 * dt_q14 / Q14_ONE^2)` rounded to `Q1.14`.
#[inline]
pub fn decay_factor_q14(rate_q14: i32, dt_q14: i32) -> i32 {
    round_shift14_i64(decay_factor_q28(rate_q14, dt_q14)).clamp(0, Q14_ONE)
}

#[inline]
pub fn log_sum_exp2_q14(a: i32, b: i32) -> i32 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let gap = (hi - lo).clamp(0, 180_224) as u32;
    hi + ln_q14((Q14_ONE + exp_neg_q14(gap)) as u32)
}

// =========================================================================
// 3. PROBABILITY SIMPLEX & INFORMATION THEORY
// =========================================================================

pub fn softmax_q14<const N: usize>(logits: &[i32; N]) -> [i16; N] {
    let mut out = [0i16; N];
    if N == 0 {
        return out;
    }
    let mut max_l = logits[0];
    for i in 1..N {
        if logits[i] > max_l {
            max_l = logits[i];
        }
    }
    let mut weights = [0i64; N];
    let mut sum = 0i64;
    let mut best_i = 0usize;
    for i in 0..N {
        let gap = ((max_l as i64) - (logits[i] as i64)).clamp(0, 180_224) as u32;
        weights[i] = (exp_neg_q14(gap) as i64).max(1);
        sum += weights[i];
        if weights[i] > weights[best_i] {
            best_i = i;
        }
    }
    let mut assigned = 0i32;
    for i in 0..N {
        let p = ((weights[i] * Q14_ONE_I64) / sum) as i32;
        out[i] = p as i16;
        assigned += p;
    }
    out[best_i] = (out[best_i] as i32 + (Q14_ONE - assigned)) as i16;
    out
}

pub fn normalize_probs_q14<const N: usize>(raw: &[i16; N]) -> [i16; N] {
    let mut out = [0i16; N];
    if N == 0 {
        return out;
    }
    let mut clean = [0i32; N];
    let mut sum = 0i32;
    let mut best_i = 0usize;
    for i in 0..N {
        clean[i] = (raw[i] as i32).clamp(0, Q14_ONE);
        sum += clean[i];
        if clean[i] > clean[best_i] {
            best_i = i;
        }
    }
    if sum == 0 {
        out[0] = Q14_ONE_I16;
        return out;
    }
    let mut assigned = 0i32;
    for i in 0..N {
        let p = ((clean[i] as i64 * Q14_ONE_I64) / sum as i64) as i32;
        out[i] = p as i16;
        assigned += p;
    }
    out[best_i] = (out[best_i] as i32 + (Q14_ONE - assigned)) as i16;
    out
}

/// Normalized Shannon entropy `H(p) / log2(N)` in `Q1.14` (`0` = deterministic, `16_384` = uniform).
pub fn normalized_shannon_entropy_q14<const N: usize>(probs: &[i16; N]) -> i16 {
    if N <= 1 {
        return 0;
    }
    let mut h_bits_q14 = 0i64;
    for &p in probs {
        if p > 0 {
            h_bits_q14 += ((p as i64) * (-log2_q14(p as u32)).max(0) as i64) >> 14;
        }
    }
    let max_bits_q14 = log2_q14((N as u32) * (Q14_ONE as u32)).max(1) as i64;
    ((h_bits_q14 << 14) / max_bits_q14).clamp(0, Q14_ONE_I64) as i16
}

// =========================================================================
// 4. GENERAL PURE-INTEGER Q1.28 CTMC MATRIX EXPONENTIAL `exp(Q * dt)`
// =========================================================================

/// Pure-integer `Q1.28` norm-adaptive Scaling-and-Squaring CTMC Matrix Exponential
/// `P(dt) = exp(Q * dt / tau_0)` in `Q1.28` (`sum == Q28_ONE` on every row).
/// Drives drift-free multi-year Markov propagation in `Q1.28`.
pub fn ctmc_exp_4x4_q28(q_gen_q28: &[[i64; 4]; 4], dt_q14: i32) -> [[i64; 4]; 4] {
    let dt = dt_q14.clamp(0, Q14_ONE * 520) as i64;
    if dt == 0 {
        let mut id = [[0i64; 4]; 4];
        for i in 0..4 {
            id[i][i] = Q28_ONE;
        }
        return id;
    }

    let mut max_rate = Q28_ONE;
    for i in 0..4 {
        let r = (-q_gen_q28[i][i]).max(0);
        if r > max_rate {
            max_rate = r;
        }
    }

    let (mut dt_s, mut s) = (dt << 14, 0u32);
    while (((max_rate as i128) * (dt_s as i128)) >> 28) > (Q28_ONE_I128 >> 3) && s < 22 {
        dt_s >>= 1;
        s += 1;
    }

    let mut a = [[0i64; 4]; 4];
    for i in 0..4 {
        let mut off_sum = 0i64;
        for j in 0..4 {
            if i != j {
                let v = round_shift28_i128((q_gen_q28[i][j].max(0) as i128) * (dt_s as i128));
                a[i][j] = v;
                off_sum += v;
            }
        }
        a[i][i] = -off_sum;
    }

    let a2 = matmul_4x4_q28(&a, &a);
    let a3 = matmul_4x4_q28(&a2, &a);
    let a4 = matmul_4x4_q28(&a3, &a);
    let a5 = matmul_4x4_q28(&a4, &a);

    let mut p = [[0i64; 4]; 4];
    for i in 0..4 {
        let mut row_sum = 0i64;
        for j in 0..4 {
            let base = if i == j { Q28_ONE } else { 0 };
            p[i][j] =
                (base + a[i][j] + a2[i][j] / 2 + a3[i][j] / 6 + a4[i][j] / 24 + a5[i][j] / 120)
                    .max(0);
            row_sum += p[i][j];
        }
        p[i][i] += Q28_ONE - row_sum;
    }

    for _ in 0..s {
        p = matmul_4x4_q28(&p, &p);
        for i in 0..4 {
            let (mut row_sum, mut best_j) = (0i64, 0usize);
            for j in 0..4 {
                p[i][j] = p[i][j].max(0);
                row_sum += p[i][j];
                if p[i][j] > p[i][best_j] {
                    best_j = j;
                }
            }
            p[i][best_j] += Q28_ONE - row_sum;
        }
    }
    p
}

/// Propagates a `Q1.28` probability row vector `p_next = p * P(dt)` with symmetric rounding
/// and exact `sum == Q28_ONE` preservation.
#[inline]
pub fn ctmc_step_probs_q28(p_q28: &[i64; 4], trans_q28: &[[i64; 4]; 4]) -> [i64; 4] {
    let mut out = [0i64; 4];
    let (mut sum, mut best_j) = (0i64, 0usize);
    for j in 0..4 {
        let mut acc = 0i128;
        for i in 0..4 {
            acc += (p_q28[i] as i128) * (trans_q28[i][j] as i128);
        }
        out[j] = round_shift28_i128(acc).max(0);
        sum += out[j];
        if out[j] > out[best_j] {
            best_j = j;
        }
    }
    out[best_j] += Q28_ONE - sum;
    out
}

/// Rounds `ctmc_exp_4x4_q28` to exact row-stochastic `Q1.14` (`sum == 16_384`).
pub fn ctmc_exp_4x4_q14(q_gen_q28: &[[i64; 4]; 4], dt_q14: i32) -> [[i32; 4]; 4] {
    let p = ctmc_exp_4x4_q28(q_gen_q28, dt_q14);
    let mut out = [[0i32; 4]; 4];
    for i in 0..4 {
        let (mut row_sum, mut best_j) = (0i32, 0usize);
        for j in 0..4 {
            out[i][j] = round_shift14_i64(p[i][j]).max(0);
            row_sum += out[i][j];
            if p[i][j] > p[i][best_j] {
                best_j = j;
            }
        }
        out[i][best_j] += Q14_ONE - row_sum;
    }
    out
}

#[inline]
fn matmul_4x4_q28(a: &[[i64; 4]; 4], b: &[[i64; 4]; 4]) -> [[i64; 4]; 4] {
    let mut c = [[0i64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0i128;
            for k in 0..4 {
                acc += (a[i][k] as i128) * (b[k][j] as i128);
            }
            c[i][j] = round_shift28_i128(acc);
        }
    }
    c
}

// =========================================================================
// 5. STATISTICAL & CALIBRATION PRIMITIVES (WILSON LB, PAV-4, CHEBYSHEV T4)
// =========================================================================

/// Exact pure-integer 95% Wilson Lower Bound (`z = 1.96`) in `Q1.14` (`<= 2 LSB`).
pub fn wilson_lower_bound_q14(successes_q8: u32, trials_q8: u32) -> i16 {
    if trials_q8 == 0 {
        return 4_096;
    }
    let n = trials_q8 as u128;
    let s = (successes_q8.min(trials_q8)) as u128;
    let q14 = Q14_ONE as u128;

    let p_q14 = (s << 14) / n;
    let z2_n = (WILSON_Z2_Q14 << 8) / n;
    let pq_n_q28 = ((p_q14 * (q14 - p_q14)) << 8) / n;
    let z2_4n2_q28 = (z2_n << 20) / n;
    let rad_q28 = pq_n_q28.saturating_add(z2_4n2_q28).min(u64::MAX as u128) as u64;
    let sqrt_q14 = isqrt_u64(rad_q28) as u128;
    let margin_q14 = (WILSON_Z_Q14 * sqrt_q14) >> 14;

    let pos_num = p_q14 + (z2_n >> 1);
    if pos_num <= margin_q14 {
        return 0;
    }
    let num = pos_num - margin_q14;
    let den = q14 + z2_n;
    ((num << 14) / den.max(1)).min(q14) as i16
}

/// Exact zero-alloc 4-point Pool-Adjacent-Violators (`PAV-4`) projection onto
/// `d[m+1] - d[m] >= -max_down_q14` clamped to `[-bound_q14, +bound_q14]`.
pub fn project_lipschitz_monotone_pav4(d: &mut [i16; 4], max_down_q14: i32, bound_q14: i32) {
    let mut bsum = [0i64; 4];
    let mut bcnt = [1i64; 4];
    for m in 0..4 {
        bsum[m] = d[m] as i64 + (m as i64) * (max_down_q14 as i64);
    }
    let mut nb = 4usize;
    let mut i = 0usize;
    while i + 1 < nb {
        if bsum[i] * bcnt[i + 1] > bsum[i + 1] * bcnt[i] {
            bsum[i] += bsum[i + 1];
            bcnt[i] += bcnt[i + 1];
            for k in (i + 1)..(nb - 1) {
                bsum[k] = bsum[k + 1];
                bcnt[k] = bcnt[k + 1];
            }
            nb -= 1;
            i = i.saturating_sub(1);
        } else {
            i += 1;
        }
    }
    let lim = bound_q14.min(i16::MAX as i32) as i64;
    let mut idx = 0usize;
    for b in 0..nb {
        let mean_y = bsum[b] / bcnt[b];
        for _ in 0..bcnt[b] {
            let v = mean_y - (idx as i64) * (max_down_q14 as i64);
            d[idx] = v.clamp(-lim, lim) as i16;
            idx += 1;
        }
    }
}

/// Pure-integer 5-node Gauss-Chebyshev `T_0..T_4` projection returning
/// `(mean_q14, parseval_std_q14, lo, hi)`.
pub fn chebyshev_t4_moments_q14(ys: &[i32; 5]) -> (i32, i32, i32, i32) {
    let mut sum0: i64 = 0;
    let (mut lo, mut hi) = (ys[0], ys[0]);
    for &y in ys {
        sum0 += y as i64;
        if y < lo {
            lo = y;
        }
        if y > hi {
            hi = y;
        }
    }
    let c0 = (sum0 / 5) as i32;
    let mut var_q28: u64 = 0;
    for k in 1..5 {
        let mut acc: i64 = 0;
        for m in 0..5 {
            acc += (ys[m] as i64) * (CHEB_T_Q14[k][m] as i64);
        }
        let ck = (2 * acc) / (5 * Q14_ONE_I64);
        var_q28 = var_q28.saturating_add((ck.unsigned_abs().saturating_mul(ck.unsigned_abs())) / 2);
    }
    let std_q14 = isqrt_u64(var_q28).min(i32::MAX as u64) as i32;
    (c0, std_q14, lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::spinor::splitmix64;

    #[test]
    fn torture_roots_exact_including_max_u64_u128() {
        assert_eq!(isqrt_u64(0), 0);
        assert_eq!(isqrt_u64(1), 1);
        assert_eq!(isqrt_u64(u64::MAX), (1u64 << 32) - 1);
        assert_eq!(isqrt_u128(0), 0);
        assert_eq!(isqrt_u128(1), 1);
        assert_eq!(isqrt_u128(u128::MAX), (1u128 << 64) - 1);
        for k in 0..63u32 {
            let p = 1u64 << k;
            let r = isqrt_u64(p);
            assert!(r * r <= p && (r + 1).saturating_mul(r + 1) > p);
        }
    }

    #[test]
    fn torture_exp_neg_q14_exhaustive_all_180225_values() {
        assert_eq!(exp_neg_q14(0), Q14_ONE);
        let mut prev = Q14_ONE;
        let mut max_err = 0i32;
        for x in 0..=180_224u32 {
            let got = exp_neg_q14(x);
            let exp = ((-(x as f64 / Q14_ONE as f64)).exp() * Q14_ONE as f64).round() as i32;
            let err = (got - exp).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(err <= 1, "exp_neg_q14({x})={got} expected {exp}");
            assert!(got <= prev, "non-monotone at {x}: {got} > {prev}");
            prev = got;
        }
        assert_eq!(exp_neg_q14(u32::MAX), 0);
        assert!(max_err <= 1);
    }

    #[test]
    fn torture_exp_neg_q28_10000_points_and_monotonicity() {
        assert_eq!(exp_neg_q28(0), Q28_ONE);
        let mut prev = Q28_ONE;
        let mut max_err = 0i64;
        for i in 0..=10_000u64 {
            let x_q28 = (i * 20 * (Q28_ONE as u64)) / 10_000;
            let got = exp_neg_q28(x_q28);
            let xf = x_q28 as f64 / Q28_ONE as f64;
            let exp = ((-xf).exp() * Q28_ONE as f64).round() as i64;
            let err = (got - exp).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(err <= 4, "exp_neg_q28({x_q28})={got} exp={exp} err={err}");
            assert!(got <= prev, "non-monotone Q28 at i={i}: {got} > {prev}");
            prev = got;
        }
        assert!(max_err <= 4);
    }

    #[test]
    fn torture_40320_live_15s_ticks_zero_time_drift_vs_analytical() {
        // Simulates 1 full week = 40,320 consecutive 15-second live ticks on BOTH:
        //  (a) full-scale excitation (1.0) AND
        //  (b) tiny excitation (100 / 16384 = 0.61%), where Q1.14 floor collapses & Q1.14 round stalls!
        let beta_q14: i32 = 5_843; // exp(-5843/16384) = 0.7000 per week
        let ticks_per_week: u64 = 40_320;
        // Exact per-15s exponent in Q28: (beta_q14 << 14) / 40_320
        // Using exact integer remainder accumulator for rational time!
        let num_per_tick: u128 = (beta_q14 as u128) << 14;
        let mut rem: u128 = 0;

        for &init_q14 in &[Q14_ONE_I64, 100_i64] {
            let mut state_q28: i64 = init_q14 << 14;
            rem = 0;
            for _ in 0..ticks_per_week {
                rem += num_per_tick;
                let step_arg = (rem / ticks_per_week as u128) as u64;
                rem %= ticks_per_week as u128;
                let df = exp_neg_q28(step_arg);
                state_q28 = round_shift28_i128((state_q28 as i128) * (df as i128));
            }
            let got_q14 = round_shift14_i64(state_q28);
            let exact_df = decay_factor_q28(beta_q14, Q14_ONE);
            let exact_q14 = round_shift14_i64(round_shift28_i128(
                ((init_q14 << 14) as i128) * (exact_df as i128),
            ));
            assert!(
                (got_q14 - exact_q14).abs() <= 1,
                "40,320-tick live drift for init={init_q14}: got={got_q14} exact={exact_q14}"
            );
        }
        assert_eq!(
            rem, 0,
            "rational clock remainder must close cleanly on full week"
        );
    }

    #[test]
    fn torture_ln_and_log2_edges_and_dense_sweep() {
        assert_eq!(ln_q14(Q14_ONE as u32), 0);
        assert_eq!(log2_q14(Q14_ONE as u32), 0);
        let mut pts: Vec<u32> = vec![1, 2, 3, 16_383, 16_384, 16_385, u32::MAX - 1, u32::MAX];
        for k in 1..31u32 {
            let p = 1u32 << k;
            pts.push(p - 1);
            pts.push(p);
            pts.push(p + 1);
        }
        let mut rng = 0xB0B_055_7047_0001_u64;
        for _ in 0..5_000 {
            let r = (splitmix64(&mut rng) as u32).max(1);
            pts.push(r);
        }
        for xu in pts {
            let xf = xu as f64 / Q14_ONE as f64;
            let exp_ln = (xf.ln() * Q14_ONE as f64).round() as i32;
            let exp_l2 = (xf.log2() * Q14_ONE as f64).round() as i32;
            assert!(
                (ln_q14(xu) - exp_ln).abs() <= 1,
                "ln_q14({xu})={} exp={exp_ln}",
                ln_q14(xu)
            );
            assert!(
                (log2_q14(xu) - exp_l2).abs() <= 1,
                "log2_q14({xu})={} exp={exp_l2}",
                log2_q14(xu)
            );
        }

        // log2_u64 boundary & dense sweep up to u64::MAX
        for &x in &[1u64, 2, 3, 1023, 1024, 1025, u64::MAX - 1, u64::MAX] {
            let exp = ((x as f64).log2() * Q14_ONE as f64).round() as i32;
            assert!(
                (log2_u64_q14(x) - exp).abs() <= 2,
                "log2_u64_q14({x})={} exp={exp}",
                log2_u64_q14(x)
            );
        }
    }

    #[test]
    fn torture_ctmc_5yr_semigroup_and_50_random_generators() {
        // 1. 1,000 tiny sequential steps (1000 * 0.01 wk = 10 wk) vs 1 analytical jump
        let step_dt = Q14_ONE / 100; // 163 (approx 0.0099487 wk -> 1000 * 163 = 163_000)
        let p_step = ctmc_exp_4x4_q28(&CANONICAL_CTMC_Q_Q28, step_dt);
        let p_direct = ctmc_exp_4x4_q28(&CANONICAL_CTMC_Q_Q28, step_dt * 1_000);
        let mut prob = [0i64, 0, Q28_ONE / 2, Q28_ONE / 2];
        for _ in 0..1_000 {
            prob = ctmc_step_probs_q28(&prob, &p_step);
            assert_eq!(prob.iter().sum::<i64>(), Q28_ONE);
        }
        let prob_direct = ctmc_step_probs_q28(&[0, 0, Q28_ONE / 2, Q28_ONE / 2], &p_direct);
        for r in 0..4 {
            let g14 = round_shift14_i64(prob[r]);
            let d14 = round_shift14_i64(prob_direct[r]);
            assert!(
                (g14 - d14).abs() <= 1,
                "1000-step CTMC drift on r={r}: {g14} vs {d14}"
            );
        }

        // 2. 260 weekly steps (5 years) vs 1 analytical 5-year jump
        let p_1wk = ctmc_exp_4x4_q28(&CANONICAL_CTMC_Q_Q28, Q14_ONE);
        let p_5yr = ctmc_exp_4x4_q28(&CANONICAL_CTMC_Q_Q28, Q14_ONE * 260);
        let mut prob5 = [Q28_ONE, 0, 0, 0];
        for _ in 0..260 {
            prob5 = ctmc_step_probs_q28(&prob5, &p_1wk);
        }
        let prob5_dir = ctmc_step_probs_q28(&[Q28_ONE, 0, 0, 0], &p_5yr);
        for r in 0..4 {
            assert!(
                (round_shift14_i64(prob5[r]) - round_shift14_i64(prob5_dir[r])).abs() <= 1,
                "5-yr CTMC drift on r={r}"
            );
        }

        // 3. 50 randomized valid empirical CTMC generators (slow, fast, stiff)
        let mut rng = 0xC74C_5050_2098_0002_u64;
        for _ in 0..50 {
            let mut q = [[0i64; 4]; 4];
            for i in 0..4 {
                let mut row_off = 0i64;
                for j in 0..4 {
                    if i != j {
                        // Off-diagonal rates spanning 0.001/wk .. 2.5/wk in Q28
                        let rate = (splitmix64(&mut rng) % (Q28_ONE as u64 * 5 / 2)) as i64;
                        q[i][j] = rate;
                        row_off += rate;
                    }
                }
                q[i][i] = -row_off;
            }
            let p_a = ctmc_exp_4x4_q28(&q, Q14_ONE / 4);
            let p_b = ctmc_exp_4x4_q28(&q, (Q14_ONE * 3) / 4);
            let p_ab = ctmc_exp_4x4_q28(&q, Q14_ONE);
            let prod = matmul_4x4_q28(&p_a, &p_b);
            for i in 0..4 {
                assert_eq!(p_ab[i].iter().sum::<i64>(), Q28_ONE);
                for j in 0..4 {
                    assert!(p_ab[i][j] >= 0);
                    let d14 = (round_shift14_i64(prod[i][j]) - round_shift14_i64(p_ab[i][j])).abs();
                    assert!(d14 <= 2, "random Q semigroup drift={d14}");
                }
            }
        }
    }

    #[test]
    fn torture_softmax_wilson_pav4_chebyshev_randomized() {
        let mut rng = 0x57A7_7047_2026_0003_u64;

        // 1,000 random softmax vectors + exact shift invariance at +/- 1,000,000
        for _ in 0..1_000 {
            let mut l = [0i32; 4];
            let mut ls = [0i32; 4];
            for r in 0..4 {
                l[r] = ((splitmix64(&mut rng) % 200_000) as i32) - 100_000;
                ls[r] = l[r] + 1_000_000;
            }
            let p = softmax_q14(&l);
            let ps = softmax_q14(&ls);
            assert_eq!(p.iter().map(|&v| v as i32).sum::<i32>(), Q14_ONE);
            assert_eq!(p, ps, "softmax must be shift-invariant");
        }

        // 1,000 random Wilson LB checks (N = 1..=50,000) against IEEE-754 oracle
        for _ in 0..1_000 {
            let n = ((splitmix64(&mut rng) % 50_000) as u32).max(1);
            let s = (splitmix64(&mut rng) as u32) % (n + 1);
            let got = wilson_lower_bound_q14(s * 256, n * 256);
            let pf = s as f64 / n as f64;
            let nf = n as f64;
            let z = 1.96;
            let z2 = z * z;
            let lb = (pf + z2 / (2.0 * nf) - z * ((pf * (1.0 - pf) + z2 / (4.0 * nf)) / nf).sqrt())
                / (1.0 + z2 / nf);
            let exp = (lb.max(0.0) * Q14_ONE as f64).round() as i16;
            assert!(
                (got - exp).abs() <= 2,
                "wilson({s}/{n}) got={got} exp={exp}"
            );
        }

        // 2,000 random PAV-4 projections: constraint + bounds + exact idempotence
        for _ in 0..2_000 {
            let mut d = [0i16; 4];
            for m in 0..4 {
                d[m] = ((splitmix64(&mut rng) % 60_000) as i32 - 30_000) as i16;
            }
            project_lipschitz_monotone_pav4(&mut d, 8_192, 30_720);
            for m in 0..4 {
                assert!(d[m].abs() <= 30_720);
            }
            for m in 0..3 {
                assert!(d[m + 1] as i32 - d[m] as i32 >= -8_192);
            }
            let snapshot = d;
            project_lipschitz_monotone_pav4(&mut d, 8_192, 30_720);
            assert_eq!(d, snapshot, "PAV-4 projection must be strictly idempotent");
        }

        // Chebyshev T4 exact polynomial checks: constant, linear, quadratic T_2
        let (mc, sc, _, _) = chebyshev_t4_moments_q14(&[12_345; 5]);
        assert_eq!((mc, sc), (12_345, 0));
        let (ml, sl, lo, hi) = chebyshev_t4_moments_q14(&CHEB_XI_Q14);
        assert_eq!((ml, lo, hi), (0, -15_582, 15_582));
        assert!((sl - 11_585).abs() <= 4);
        let (mq, sq, _, _) = chebyshev_t4_moments_q14(&CHEB_T_Q14[2]);
        assert!(mq.abs() <= 2, "T_2 mean must be ~0, got {mq}");
        assert!((sq - 11_585).abs() <= 4, "T_2 Parseval std={sq}");
    }
}
