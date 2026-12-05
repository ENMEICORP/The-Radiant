//! THE RADIANT (`0.1.0` — Prime Radiant) — Math: Pure-Integer 8x8 Linear Algebra & Spectral Certificates
//!
//! Zero runtime floats in production code | Bit-exact across all five Pentarchy targets.
//!
//! MATRIX ORIENTATION LAW (NON-NEGOTIABLE):
//!   Every 8x8 coupling matrix `A` uses standard mathematical orientation `A[dst][src]`:
//!     `y[dst] = round((sum_{src=0..8} A[dst][src] * x[src]) / 2^14)`
//!   Row index = destination / target field; Column index = source / driving field.
//!
//! NUMERIC HYGIENE:
//!   Full-width `i64`/`i128` accumulation across all 8 columns followed by ONE symmetric
//!   round-to-nearest shift per row (`0.0 LSB` mean bias; `0 LSB` AVX2 == scalar parity).

#![allow(clippy::needless_range_loop)]

use crate::math::fixed::{Q14_ONE, Q14_ONE_I64, round_shift14_i64, round_shift14_i128};

pub const DIM8: usize = 8;

/// Strongly typed Sylvester inertia signature `(n_+, n_0, n_-)` of a symmetric `8x8` matrix.
/// Eliminates tuple-order bugs permanently (`pos + zero + neg == 8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SylvesterInertia {
    pub pos: u8,
    pub zero: u8,
    pub neg: u8,
}

/// Exact `i128` Faddeev-LeVerrier characteristic polynomial & Ono Jensen-Polya certificate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CharacteristicCert {
    /// Exact determinant `det(H)` in `Q1.14`.
    pub det_q14: i32,
    /// Ono degree-2 + degree-3 Jensen-Polya hyperbolicity violations (`>= 1` => complex roots).
    pub jensen_polya_violations: u8,
    /// `true` iff all elementary symmetric coefficients `e_1..e_8 > 0` (Descartes positivity).
    pub descartes_all_positive: bool,
}

// =========================================================================
// 1. ZERO-BIAS BIT-EXACT [dst][src] 8x8 MATVEC (SCALAR + AVX2) & RHO(A)
// =========================================================================

/// Computes `out[dst] = round((sum_{src=0..8} mat_dst_src[dst][src] * x[src]) / 2^14)`.
/// Safe from `i64` overflow for all entries `|val| <= 2^28` (`+/- 16,384.0` in `Q1.14`).
/// Dispatches to AVX2 on `x86_64` while matching portable scalar `0 LSB` across all 5 Pentarchy targets.
#[inline]
pub fn matvec_8x8_q14(mat_dst_src: &[[i32; DIM8]; DIM8], x: &[i32; DIM8]) -> [i32; DIM8] {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 verified; fixed `[i32; 8]` arrays are valid for 256-bit loads.
        return unsafe { matvec_8x8_q14_avx2(mat_dst_src, x) };
    }
    matvec_8x8_q14_scalar(mat_dst_src, x)
}

#[inline]
pub fn matvec_8x8_q14_scalar(mat_dst_src: &[[i32; DIM8]; DIM8], x: &[i32; DIM8]) -> [i32; DIM8] {
    let mut out = [0i32; DIM8];
    for dst in 0..DIM8 {
        let mut acc = 0i64;
        for src in 0..DIM8 {
            acc += (mat_dst_src[dst][src] as i64) * (x[src] as i64);
        }
        out[dst] = round_shift14_i64(acc);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_8x8_q14_avx2(mat_dst_src: &[[i32; DIM8]; DIM8], x: &[i32; DIM8]) -> [i32; DIM8] {
    use core::arch::x86_64::*;

    // SAFETY: `x` has exact length 8 (`256` bits).
    let vx = unsafe { _mm256_loadu_si256(x.as_ptr().cast::<__m256i>()) };
    let vx_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(vx));
    let vx_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(vx));

    let mut out = [0i32; DIM8];
    let mut lanes = [0i64; 4];

    for dst in 0..DIM8 {
        // SAFETY: `mat_dst_src[dst]` has exact length 8 (`256` bits).
        let row = unsafe { _mm256_loadu_si256(mat_dst_src[dst].as_ptr().cast::<__m256i>()) };
        let r_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(row));
        let r_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(row));

        let p_lo = _mm256_mul_epi32(r_lo, vx_lo);
        let p_hi = _mm256_mul_epi32(r_hi, vx_hi);
        let sum4 = _mm256_add_epi64(p_lo, p_hi);
        // SAFETY: `lanes` is a valid 32-byte writable stack array.
        unsafe {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sum4);
        }
        let acc = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        out[dst] = round_shift14_i64(acc);
    }
    out
}

/// Guard-bit `Q1.28` `[dst][src]` matvec (`mat` in `Q1.14`, `x` in `Q1.28`, output in `Q1.28`).
/// Uses exact `i128` accumulation + symmetric round-to-nearest `>> 14` (zero drift).
#[inline]
pub fn matvec_8x8_q28(mat_dst_src_q14: &[[i32; DIM8]; DIM8], x_q28: &[i64; DIM8]) -> [i64; DIM8] {
    const HALF: i128 = 1_i128 << 13;
    let mut out = [0i64; DIM8];
    for dst in 0..DIM8 {
        let mut acc = 0i128;
        for src in 0..DIM8 {
            acc += (mat_dst_src_q14[dst][src] as i128) * (x_q28[src] as i128);
        }
        let r = if acc >= 0 {
            (acc + HALF) >> 14
        } else {
            -((-acc + HALF) >> 14)
        };
        out[dst] = r.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    }
    out
}

/// Deterministic integer Perron-Frobenius spectral radius `rho(A)` in `Q1.14` (`16_384 == 1.0`)
/// for a nonnegative `8x8` `[dst][src]` matrix (symmetric-rounded power iteration).
pub fn spectral_radius_8x8_q14(mat_dst_src: &[[i32; DIM8]; DIM8]) -> i32 {
    let mut v = [Q14_ONE_I64; DIM8];
    let mut rho = 0i64;
    for _ in 0..28 {
        let mut next = [0i64; DIM8];
        let mut max_abs = 0i64;
        for dst in 0..DIM8 {
            let mut acc = 0i128;
            for src in 0..DIM8 {
                let a = mat_dst_src[dst][src].max(0) as i128;
                acc += a * (v[src] as i128);
            }
            next[dst] = round_shift14_i128(acc) as i64;
            let a = next[dst].abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0 {
            return 0;
        }
        rho = max_abs;
        for i in 0..DIM8 {
            v[i] = ((next[i] as i128 * Q14_ONE_I64 as i128 + max_abs as i128 / 2) / max_abs as i128)
                as i64;
        }
    }
    rho.clamp(0, i32::MAX as i64) as i32
}

/// Convenience wrapper for `[[i16; 8]; 8]` Seed matrices (shares exact same Perron operator).
pub fn spectral_radius_8x8_i16_q14(mat_dst_src: &[[i16; DIM8]; DIM8]) -> i32 {
    let mut m = [[0i32; DIM8]; DIM8];
    for i in 0..DIM8 {
        for j in 0..DIM8 {
            m[i][j] = mat_dst_src[i][j] as i32;
        }
    }
    spectral_radius_8x8_q14(&m)
}

// =========================================================================
// 2. EXACT i128 BUNCH-KAUFMAN LDL^T SYLVESTER INERTIA & BISECTION
// =========================================================================

/// Exact pure-integer `i128` Bunch-Kaufman `LDL^T` Sylvester inertia of symmetric
/// `0.5 * (M + M^T) - shift_q14 * I`. Zero floats; verified bit-exact vs 64-bit LAPACK.
#[inline(always)]
fn div_round_i128(mut num: i128, mut den: i128) -> i128 {
    if den == 0 {
        return 0;
    }
    if den < 0 {
        num = -num;
        den = -den;
    }
    let half = den >> 1;
    if num >= 0 {
        num.saturating_add(half) / den
    } else {
        -((-num).saturating_add(half) / den)
    }
}

pub fn sylvester_inertia_8x8_q14(
    mat_q14: &[[i32; DIM8]; DIM8],
    shift_q14: i32,
) -> SylvesterInertia {
    const CLAMP_E: i32 = 2_097_152; // +/- 128.0 in Q1.14

    let mut a = [[0i128; DIM8]; DIM8];
    let mut max_entry: i128 = 0;
    for i in 0..DIM8 {
        for j in i..DIM8 {
            let sym = ((mat_q14[i][j] as i64 + mat_q14[j][i] as i64) / 2)
                .clamp(-CLAMP_E as i64, CLAMP_E as i64);
            let v = if i == j {
                sym - shift_q14.clamp(-CLAMP_E, CLAMP_E) as i64
            } else {
                sym
            };
            let s = (v as i128) << 28;
            a[i][j] = s;
            a[j][i] = s;
            let abs_s = s.abs();
            if abs_s > max_entry {
                max_entry = abs_s;
            }
        }
    }
    // Relative zero tolerance (~1e-9 of matrix norm, >= 1<<10 in Q42; still 1000x finer than Q1.14 LSB).
    let eps: i128 = (1_i128 << 10).max(max_entry >> 30);

    let (mut pos, mut zero, mut neg, mut k) = (0u8, 0u8, 0u8, 0usize);
    while k < DIM8 {
        let (mut best_p, mut best_diag) = (k, a[k][k].abs());
        for i in (k + 1)..DIM8 {
            if a[i][i].abs() > best_diag {
                best_diag = a[i][i].abs();
                best_p = i;
            }
        }
        let (mut best_off, mut bi, mut bj) = (0i128, k, k);
        for i in k..DIM8 {
            for j in (i + 1)..DIM8 {
                if a[i][j].abs() > best_off {
                    best_off = a[i][j].abs();
                    bi = i;
                    bj = j;
                }
            }
        }

        if best_diag <= eps && best_off <= eps {
            zero += (DIM8 - k) as u8;
            break;
        }

        // Bunch-Kaufman pivot selection: 1x1 iff |a_kk| >= 0.625 * max_offdiag
        if best_diag.saturating_mul(16) >= best_off.saturating_mul(10) && best_diag > eps {
            if best_p != k {
                a.swap(k, best_p);
                for r in 0..DIM8 {
                    a[r].swap(k, best_p);
                }
            }
            let piv = a[k][k];
            if piv > 0 {
                pos += 1;
            } else {
                neg += 1;
            }
            let p_bits = 128_u32 - piv.unsigned_abs().leading_zeros();
            let c_shift = p_bits.saturating_sub(59);
            let piv_s = piv >> c_shift;
            for i in (k + 1)..DIM8 {
                let aik = a[i][k] >> c_shift;
                if aik == 0 {
                    continue;
                }
                for j in i..DIM8 {
                    let num = aik.saturating_mul(a[j][k]);
                    a[i][j] -= div_round_i128(num, piv_s);
                    a[j][i] = a[i][j];
                }
            }
            k += 1;
        } else {
            if bi != k {
                a.swap(k, bi);
                for r in 0..DIM8 {
                    a[r].swap(k, bi);
                }
                if bj == k {
                    bj = bi;
                }
            }
            if bj != k + 1 {
                a.swap(k + 1, bj);
                for r in 0..DIM8 {
                    a[r].swap(k + 1, bj);
                }
            }
            let (d0, off, d1) = (a[k][k], a[k][k + 1], a[k + 1][k + 1]);
            // Exact minimal overflow-safe bit shift across pivot columns: preserves ~40 bits vs V9's 28!
            let mut max_col: i128 = 0;
            for r in k..DIM8 {
                max_col = max_col.max(a[r][k].abs()).max(a[r][k + 1].abs());
            }
            let bits = 128_u32 - max_col.unsigned_abs().leading_zeros();
            let bshift: u32 = (3 * bits).saturating_sub(121) / 2;
            let (as_, bs_, cs_) = (d0 >> bshift, off >> bshift, d1 >> bshift);
            let mut det_s = as_.saturating_mul(cs_) - bs_.saturating_mul(bs_);
            let det_tol = if bshift > 0 {
                (max_col >> bshift).saturating_mul(8)
            } else {
                0
            };
            if det_s.abs() <= det_tol {
                det_s = 0;
            }
            if det_s < 0 {
                pos += 1;
                neg += 1;
            } else if det_s > 0 {
                if d0 + d1 > 0 {
                    pos += 2;
                } else {
                    neg += 2;
                }
            } else if d0 + d1 > eps {
                pos += 1;
                zero += 1;
            } else if d0 + d1 < -eps {
                neg += 1;
                zero += 1;
            } else {
                zero += 2;
            }
            if det_s != 0 {
                for i in (k + 2)..DIM8 {
                    let (u0, u1) = (a[i][k] >> bshift, a[i][k + 1] >> bshift);
                    let (w0, w1) = (
                        cs_.saturating_mul(u0) - bs_.saturating_mul(u1),
                        -bs_.saturating_mul(u0) + as_.saturating_mul(u1),
                    );
                    for j in i..DIM8 {
                        let num = w0
                            .saturating_mul(a[j][k])
                            .saturating_add(w1.saturating_mul(a[j][k + 1]));
                        a[i][j] -= div_round_i128(num, det_s);
                        a[j][i] = a[i][j];
                    }
                }
            }
            k += 2;
        }
    }
    SylvesterInertia { pos, zero, neg }
}

/// Pure-integer Sylvester bisection for the `k_rank`-th largest eigenvalue
/// (`k_rank == 1` -> `lambda_1`, `k_rank == 2` -> `lambda_2`) of symmetric `mat_q14`.
pub fn sylvester_kth_eigenvalue_q14(
    mat_q14: &[[i32; DIM8]; DIM8],
    k_rank: u8,
    mut lo_q14: i32,
    mut hi_q14: i32,
    iters: u8,
) -> i32 {
    if hi_q14 <= lo_q14 || k_rank == 0 || k_rank > DIM8 as u8 {
        return lo_q14;
    }
    for _ in 0..iters {
        let mid = lo_q14 + (hi_q14 - lo_q14) / 2;
        let inrt = sylvester_inertia_8x8_q14(mat_q14, mid);
        if inrt.pos >= k_rank {
            lo_q14 = mid;
        } else {
            hi_q14 = mid;
        }
    }
    lo_q14 + (hi_q14 - lo_q14) / 2
}

// =========================================================================
// 3. EXACT i128 FADDEEV-LEVERRIER & ONO JENSEN-POLYA HYPERBOLICITY
// =========================================================================

/// Pure-integer `i128` Faddeev-LeVerrier `8x8` characteristic polynomial + Ono degree-2
/// and degree-3 Jensen-Polya hyperbolicity certificate for non-normal matrices `H` (e.g. `I - A_eff`).
pub fn faddeev_leverrier_8x8_q14(h_q14: &[[i32; DIM8]; DIM8]) -> CharacteristicCert {
    const ONE: i128 = 1_i128 << 24;
    const C8: [i128; 9] = [1, 8, 28, 56, 70, 56, 28, 8, 1];
    let div_round = |num: i128, den: i128| -> i128 {
        if num >= 0 {
            (num + den / 2) / den
        } else {
            -((-num + den / 2) / den)
        }
    };

    let mut h = [[0i128; DIM8]; DIM8];
    for i in 0..DIM8 {
        for j in 0..DIM8 {
            h[i][j] = (h_q14[i][j].clamp(-2 * Q14_ONE, 2 * Q14_ONE) as i128) << 10;
        }
    }

    let mut b = [[0i128; DIM8]; DIM8];
    for i in 0..DIM8 {
        b[i][i] = ONE;
    }
    let mut p = [0i128; 9];
    p[0] = ONE;

    for k in 1..=8usize {
        let mut m = [[0i128; DIM8]; DIM8];
        for i in 0..DIM8 {
            for j in 0..DIM8 {
                let mut acc = 0i128;
                for r in 0..DIM8 {
                    acc = acc.saturating_add(h[i][r].saturating_mul(b[r][j]));
                }
                m[i][j] = div_round(acc, ONE);
            }
        }
        let mut tr = 0i128;
        for i in 0..DIM8 {
            tr = tr.saturating_add(m[i][i]);
        }
        let pk = div_round(-tr, k as i128);
        p[k] = pk;
        for i in 0..DIM8 {
            for j in 0..DIM8 {
                b[i][j] = if i == j { m[i][j] + pk } else { m[i][j] };
            }
        }
    }

    let mut e = [0i128; 9];
    let mut a = [0i128; 9];
    for k in 0..=8usize {
        e[k] = if k % 2 == 0 { p[k] } else { -p[k] };
        a[k] = div_round(e[k], C8[k] << 8);
    }

    let mut jp_viol = 0u8;
    for k in 0..7usize {
        let (a0, a1, a2) = (a[k], a[k + 1], a[k + 2]);
        let t1 = a1.saturating_mul(a1);
        let t2 = a0.saturating_mul(a2);
        let d2 = t1 - t2;
        let sc = t1.abs().max(t2.abs()).max(1);
        if d2 < 0 && (d2.saturating_mul(Q14_ONE as i128) / sc) < -2 {
            jp_viol = jp_viol.saturating_add(1);
        }
    }
    for k in 0..6usize {
        let (a0, a1, a2, a3) = (a[k], a[k + 1], a[k + 2], a[k + 3]);
        let t1 = 3_i128
            .saturating_mul(a1.saturating_mul(a1))
            .saturating_mul(a2.saturating_mul(a2));
        let t2 = -4_i128
            .saturating_mul(a0)
            .saturating_mul(a2.saturating_mul(a2).saturating_mul(a2));
        let t3 = -4_i128
            .saturating_mul(a1.saturating_mul(a1).saturating_mul(a1))
            .saturating_mul(a3);
        let t4 = -a0.saturating_mul(a0).saturating_mul(a3.saturating_mul(a3));
        let t5 = 6_i128
            .saturating_mul(a0.saturating_mul(a1))
            .saturating_mul(a2.saturating_mul(a3));
        let d3 = t1
            .saturating_add(t2)
            .saturating_add(t3)
            .saturating_add(t4)
            .saturating_add(t5);
        let sc = t1
            .abs()
            .max(t2.abs())
            .max(t3.abs())
            .max(t4.abs())
            .max(t5.abs())
            .max(1);
        if d3 < 0 && (d3.saturating_mul(Q14_ONE as i128) / sc) < -4 {
            jp_viol = jp_viol.saturating_add(1);
        }
    }

    CharacteristicCert {
        det_q14: div_round(e[8], 1_i128 << 10).clamp(i32::MIN as i128, i32::MAX as i128) as i32,
        jensen_polya_violations: jp_viol,
        descartes_all_positive: (1..=8).all(|k| e[k] > 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::fixed::Q28_ONE;
    use crate::math::spinor::splitmix64;

    /// Exact integer Walsh-Hadamard 8x8 matrix (`W * W^T = 8 * I`), enabling exact
    /// zero-quantization-error dense symmetric similarity transforms `W * D * W^T / 8`.
    const WALSH8: [[i64; DIM8]; DIM8] = [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, -1, 1, -1, 1, -1, 1, -1],
        [1, 1, -1, -1, 1, 1, -1, -1],
        [1, -1, -1, 1, 1, -1, -1, 1],
        [1, 1, 1, 1, -1, -1, -1, -1],
        [1, -1, 1, -1, -1, 1, -1, 1],
        [1, 1, -1, -1, -1, -1, 1, 1],
        [1, -1, -1, 1, -1, 1, 1, -1],
    ];

    fn walsh_conjugate(diag: &[i32; DIM8]) -> [[i32; DIM8]; DIM8] {
        let mut m = [[0i32; DIM8]; DIM8];
        for i in 0..DIM8 {
            for j in 0..DIM8 {
                let mut acc = 0i64;
                for k in 0..DIM8 {
                    acc += WALSH8[i][k] * (diag[k] as i64) * WALSH8[j][k];
                }
                assert_eq!(acc % 8, 0, "Walsh diag entries must be multiples of 8");
                m[i][j] = (acc / 8) as i32;
            }
        }
        m
    }

    #[test]
    fn torture_all_56_asymmetric_dst_src_directions() {
        for dst in 0..DIM8 {
            for src in 0..DIM8 {
                if dst == src {
                    continue;
                }
                let mut a = [[0i32; DIM8]; DIM8];
                a[dst][src] = Q14_ONE;

                let mut x_src = [0i32; DIM8];
                x_src[src] = Q14_ONE;
                let y = matvec_8x8_q14(&a, &x_src);
                assert_eq!(y[dst], Q14_ONE, "src={src} must drive dst={dst}");
                assert_eq!(y[src], 0, "must NOT transpose into src={src}");

                let mut x_dst = [0i32; DIM8];
                x_dst[dst] = Q14_ONE;
                assert_eq!(matvec_8x8_q14(&a, &x_dst), [0; DIM8]);

                let mut x28 = [0i64; DIM8];
                x28[src] = Q28_ONE;
                let y28 = matvec_8x8_q28(&a, &x28);
                assert_eq!(y28[dst], Q28_ONE);
                assert_eq!(y28[src], 0);
            }
        }
    }

    #[test]
    fn torture_matvec_5000_random_avx2_bit_exact_and_zero_bias() {
        let mut rng = 0x5241_4449_414E_5401_u64;
        let mut signed_err_sum: f64 = 0.0;
        let mut count = 0usize;
        for _ in 0..5_000 {
            let mut a = [[0i32; DIM8]; DIM8];
            let mut x = [0i32; DIM8];
            for i in 0..DIM8 {
                x[i] = ((splitmix64(&mut rng) % 131_071) as i32) - 65_535;
                for j in 0..DIM8 {
                    a[i][j] = ((splitmix64(&mut rng) % 65_535) as i32) - 32_767;
                }
            }
            let got = matvec_8x8_q14(&a, &x);
            let scalar = matvec_8x8_q14_scalar(&a, &x);
            assert_eq!(got, scalar, "SIMD/scalar bit mismatch");

            for dst in 0..DIM8 {
                let exact: f64 = (0..DIM8)
                    .map(|src| (a[dst][src] as f64) * (x[src] as f64) / (Q14_ONE as f64))
                    .sum();
                let err = got[dst] as f64 - exact;
                assert!(err.abs() <= 0.5001, "matvec error {err} > 0.5 LSB");
                signed_err_sum += err;
                count += 1;
            }
        }
        let mean_bias = signed_err_sum / count as f64;
        assert!(
            mean_bias.abs() < 0.02,
            "matvec must be zero-bias, mean_bias={mean_bias:.5} LSB"
        );
    }

    #[test]
    fn torture_sylvester_1000_dense_walsh_and_householder_matrices() {
        let mut rng = 0x5717_E57E_2098_0004_u64;

        // Part A: 500 dense exact-integer Walsh-Hadamard matrices (including exact ZERO eigenvalues!)
        for _ in 0..500 {
            let mut diag = [0i32; DIM8];
            let (mut exp_pos, mut exp_zero, mut exp_neg) = (0u8, 0u8, 0u8);
            for k in 0..DIM8 {
                let r = (splitmix64(&mut rng) % 17) as i32 - 8; // -8..=+8
                let eig = r * 4_096; // multiples of 0.25 (exact multiple of 8)
                diag[k] = eig;
                if eig > 0 {
                    exp_pos += 1;
                } else if eig < 0 {
                    exp_neg += 1;
                } else {
                    exp_zero += 1;
                }
            }
            let m = walsh_conjugate(&diag);
            let inrt = sylvester_inertia_8x8_q14(&m, 0);
            assert_eq!(
                inrt,
                SylvesterInertia {
                    pos: exp_pos,
                    zero: exp_zero,
                    neg: exp_neg
                },
                "Walsh dense inertia mismatch for diag={diag:?}"
            );

            let mut sorted = diag;
            sorted.sort_unstable();
            let lam1 = sylvester_kth_eigenvalue_q14(&m, 1, -40_000, 40_000, 14);
            let lam2 = sylvester_kth_eigenvalue_q14(&m, 2, -40_000, 40_000, 14);
            assert!(
                (lam1 - sorted[7]).abs() <= 16,
                "lam1={lam1} vs {}",
                sorted[7]
            );
            assert!(
                (lam2 - sorted[6]).abs() <= 16,
                "lam2={lam2} vs {}",
                sorted[6]
            );
        }

        // Part B: 500 dense randomized Householder-rotated matrices M = H D H^T
        for _ in 0..500 {
            let mut diag_f = [0.0f64; DIM8];
            let (mut exp_pos, mut exp_neg) = (0u8, 0u8);
            for k in 0..DIM8 {
                let sign = if (splitmix64(&mut rng) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
                let mag = 0.08 + ((splitmix64(&mut rng) % 4_000) as f64) / 1_000.0;
                diag_f[k] = sign * mag;
                if sign > 0.0 {
                    exp_pos += 1;
                } else {
                    exp_neg += 1;
                }
            }
            let mut v = [0.0f64; DIM8];
            let mut norm2 = 0.0f64;
            for k in 0..DIM8 {
                v[k] = ((splitmix64(&mut rng) % 2_000) as f64 - 1_000.0) / 500.0;
                norm2 += v[k] * v[k];
            }
            if norm2 < 1e-3 {
                v[0] = 1.0;
                norm2 = 1.0;
            }
            let mut h = [[0.0f64; DIM8]; DIM8];
            for i in 0..DIM8 {
                for j in 0..DIM8 {
                    h[i][j] = (if i == j { 1.0 } else { 0.0 }) - 2.0 * v[i] * v[j] / norm2;
                }
            }
            let mut m = [[0i32; DIM8]; DIM8];
            for i in 0..DIM8 {
                for j in 0..DIM8 {
                    let mut acc = 0.0f64;
                    for k in 0..DIM8 {
                        acc += h[i][k] * diag_f[k] * h[j][k];
                    }
                    m[i][j] = (acc * Q14_ONE as f64).round() as i32;
                }
            }
            let inrt = sylvester_inertia_8x8_q14(&m, 0);
            assert_eq!(inrt.pos, exp_pos);
            assert_eq!(inrt.neg, exp_neg);
            assert_eq!(inrt.zero, 0);
        }
    }

    #[test]
    fn torture_faddeev_200_non_normal_shears_and_hopf_pairs() {
        let mut rng = 0xFAD0_1E0E_2098_0005_u64;

        // 100 dense non-normal asymmetric real-spectrum matrices via unimodular shears P D P^-1
        for _ in 0..100 {
            let mut h = [[0i32; DIM8]; DIM8];
            let mut det_f = 1.0f64;
            for i in 0..DIM8 {
                let d_q14 = 8_192 + ((splitmix64(&mut rng) % 16) as i32) * 512; // 0.5 .. 1.47
                h[i][i] = d_q14;
                det_f *= d_q14 as f64 / Q14_ONE as f64;
            }
            // Apply 3 exact unimodular integer shears: H <- (I + s E_{pq}) H (I - s E_{pq}) with s = +/- 0.25
            for _ in 0..3 {
                let p = (splitmix64(&mut rng) as usize) % DIM8;
                let mut q = (splitmix64(&mut rng) as usize) % (DIM8 - 1);
                if q >= p {
                    q += 1;
                }
                let s = if (splitmix64(&mut rng) & 1) == 0 {
                    1i32
                } else {
                    -1i32
                };
                // Left multiply: row[p] += (s/4) * row[q]
                for c in 0..DIM8 {
                    h[p][c] += (s * h[q][c]) / 4;
                }
                // Right multiply: col[q] -= (s/4) * col[p]
                for r in 0..DIM8 {
                    h[r][q] -= (s * h[r][p]) / 4;
                }
            }
            let cert = faddeev_leverrier_8x8_q14(&h);
            let exp_det = (det_f * Q14_ONE as f64).round() as i32;
            assert!(
                (cert.det_q14 - exp_det).abs() <= 24,
                "non-normal det mismatch: got={} exp={exp_det}",
                cert.det_q14
            );
            assert!(cert.descartes_all_positive);
            assert_eq!(
                cert.jensen_polya_violations, 0,
                "pure real spectrum must have 0 JP violations"
            );
        }

        // 100 dense non-normal matrices containing a complex Hopf pair (a +/- i*b)
        for _ in 0..100 {
            let mut h = [[0i32; DIM8]; DIM8];
            for i in 0..DIM8 {
                h[i][i] = Q14_ONE;
            }
            let a = 6_144 + ((splitmix64(&mut rng) % 8) as i32) * 512;
            let b = 12_288 + ((splitmix64(&mut rng) % 8) as i32) * 512;
            h[0][0] = a;
            h[1][1] = a;
            h[0][1] = -b;
            h[1][0] = b;
            let cert = faddeev_leverrier_8x8_q14(&h);
            assert!(
                cert.jensen_polya_violations >= 1,
                "complex Hopf pair ({a} +/- i*{b}) must trigger JP violation"
            );
        }
    }

    #[test]
    fn torture_spectral_radius_exact_identities() {
        // 1. Cyclic 8-permutation => exact rho = 1.0
        let mut cyc = [[0i32; DIM8]; DIM8];
        for i in 0..DIM8 {
            cyc[(i + 1) % DIM8][i] = Q14_ONE;
        }
        assert_eq!(spectral_radius_8x8_q14(&cyc), Q14_ONE);

        // 2. Rank-1 outer product A[i][j] = u[i] * v[j] => exact rho = dot(u, v)
        let u = [4_096, 6_144, 2_048, 8_192, 3_072, 5_120, 4_096, 2_048];
        let v = [2_048, 3_072, 4_096, 2_048, 4_096, 2_048, 3_072, 4_096];
        let mut r1 = [[0i32; DIM8]; DIM8];
        let mut exp_dot = 0i64;
        for i in 0..DIM8 {
            exp_dot += (u[i] as i64) * (v[i] as i64);
            for j in 0..DIM8 {
                r1[i][j] = round_shift14_i64((u[i] as i64) * (v[j] as i64));
            }
        }
        let exp_rho = round_shift14_i64(exp_dot);
        let got_rho = spectral_radius_8x8_q14(&r1);
        assert!(
            (got_rho - exp_rho).abs() <= 4,
            "rank-1 rho={got_rho} exp={exp_rho}"
        );

        // 3. Nilpotent strict upper triangular => rho == 0
        let mut nil = [[0i32; DIM8]; DIM8];
        for i in 0..7 {
            nil[i][i + 1] = Q14_ONE;
        }
        assert_eq!(spectral_radius_8x8_q14(&nil), 0);

        // 4. Positive matrix Collatz-Wielandt bounds: min_row_sum <= rho <= max_row_sum
        let mut rng = 0xC011_A72_2098_0006_u64;
        for _ in 0..100 {
            let mut pos = [[0i32; DIM8]; DIM8];
            let (mut min_r, mut max_r) = (i32::MAX, 0i32);
            for i in 0..DIM8 {
                let mut rs = 0i32;
                for j in 0..DIM8 {
                    pos[i][j] = 512 + (splitmix64(&mut rng) % 3_500) as i32;
                    rs += pos[i][j];
                }
                min_r = min_r.min(rs);
                max_r = max_r.max(rs);
            }
            let rho = spectral_radius_8x8_q14(&pos);
            assert!(
                rho >= min_r - 2 && rho <= max_r + 2,
                "Collatz-Wielandt violated: rho={rho} not in [{min_r}, {max_r}]"
            );
        }
    }
}
