//! THE RADIANT (`0.1.0` — Prime Radiant) — Dynamics: Residual-Conditioned Random Matrix Theory (BBP / CMS)
//!
//! Pure-integer deterministic spectral phase-transition analyzer (`Q1.14` / `i128`,
//! zero floats, zero `unsafe`), strictly unified on Brick 0 `math::linalg`:
//! - Exact Hawkes Sylvester-Bendixson non-normal reactivity `lambda_max(0.5*(A + A^T))`
//!   and unstable-mode count `n_-(I - 0.5*(A + A^T))`.
//! - Structural residual conditioning: AR(1)-whitening followed by exact Gauss-Seidel
//!   inversion of the diagonally dominant calm equilibrium operator `(I + A_base)`, so known
//!   equilibrium Hawkes coupling never fabricates rank-1 phantom spikes at calm.
//! - Finite-sample Marchenko-Pastur + Johnstone Tracy-Widom upper bulk edge (`icbrt_u128`)
//!   with active-subspace (`k = n_active >= 3`) conditioning for Sylvester dual-spectrum
//!   inertia, Sylvester-bisection BBP gap (`lambda_1 - lambda_2`), and CMS 2nd/3rd moments.

use crate::dynamics::hawkes::{CSD_WINDOW, HawkesStepOutput};
use crate::math::fixed::{Q14_ONE, isqrt_u128};
use crate::math::linalg::{sylvester_inertia_8x8_q14, sylvester_kth_eigenvalue_q14};
use crate::ontology::taxonomy::NUM_FIELDS;
use crate::seed::RadiantSeed;

/// Minimum sliding-window length required for finite-sample RMT correlation estimation.
pub const RMT_MIN_WINDOW: usize = 12;

/// Minimum active axes required for collective Marchenko-Pastur / BBP testing.
pub const RMT_MIN_ACTIVE_FIELDS: usize = 3;

/// Minimum per-field structural residual RMS (`256 Q1.14` = `1.56%`, squared = `65_536`)
/// so sub-1.5% calm rounding ripples never inflate into correlation spikes.
const MIN_RESIDUAL_RMS_SQ: u128 = 65_536;

/// Number of Sylvester bisection iterations (`<= 7 LSB Q1.14` = `0.0004` eigenvalue precision).
const BISECTION_ITERS: u8 = 14;

/// Pure-integer Residual-Conditioned RMT, BBP Spectral Gap, Bendixson Reactivity,
/// and Chebyshev-Markov-Stieltjes (CMS) 2nd/3rd-Moment Synchronization Snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpectralRmtSnapshot {
    /// Number of non-flat fields contributing to the active structural residual subspace (`0..=8`).
    pub active_fields: u8,
    /// Exact Sylvester count `n_+(C_act - lambda_+^{TW} I)` of collective modes escaping the bulk.
    pub upper_outliers: u8,
    /// Exact Sylvester count `n_-(C_act - lambda_- I)` of lower-spectrum synchronization collapses.
    pub lower_collapse: u8,
    /// Exact Sylvester-Bendixson count `n_-(I - 0.5*(A_eff + A_eff^T))` of reactive Hawkes modes.
    pub hawkes_unstable_modes: u8,
    /// Finite-sample Marchenko-Pastur + Johnstone Tracy-Widom upper bulk edge (`Q1.14`).
    pub mp_upper_q14: i32,
    /// Marchenko-Pastur lower bulk edge (`Q1.14`).
    pub mp_lower_q14: i32,
    /// Exact top eigenvalue `lambda_1(C_act)` via pure-integer Sylvester bisection (`Q1.14`).
    pub lambda1_q14: i32,
    /// Exact second eigenvalue `lambda_2(C_act)` via pure-integer Sylvester bisection (`Q1.14`).
    pub lambda2_q14: i32,
    /// Exact Baik-Ben Arous-Peche spectral gap `(lambda_1 - lambda_2)_+` (`Q1.14`).
    pub bbp_gap_q14: i32,
    /// Exact Bendixson non-normal Hawkes reactivity `lambda_max(0.5*(A_eff + A_eff^T))` (`Q1.14`).
    pub hawkes_reactivity_q14: i32,
    /// Active-subspace effective rank `r_eff = k^2 / Tr(C_act^2)` in `Q1.14` (`1..=k`).
    pub eff_rank_q14: i32,
    /// Normalized active-subspace CMS 2nd-moment rank deficit `(k - r_eff) / (k - 1)` (`0..=16_384`).
    pub cms_rank_deficit_q14: i16,
    /// Normalized active-subspace CMS 3rd-moment cubic detachment (`0..=16_384`).
    pub cms_cubic_detachment_q14: i16,
}

/// Convenience entry point computing residual-conditioned RMT directly from a [`HawkesStepOutput`].
pub fn compute_rmt_from_hawkes_step(
    seed: &RadiantSeed,
    step: &HawkesStepOutput,
) -> SpectralRmtSnapshot {
    compute_residual_rmt_spectrum(
        &step.a_eff_q14,
        &seed.genome.hawkes_base_q14,
        &step.ar1_q14,
        &step.detrended_residuals_q14,
        step.history_len,
    )
}

/// Computes Hawkes Bendixson reactivity + structural-residual-conditioned RMT/BBP/CMS spectrum.
///
/// Steps:
/// 1. Exact symmetric Hawkes reactivity & unstable-mode inertia via `sylvester_inertia_8x8_q14`.
/// 2. AR(1)-whitening of OLS-detrended residuals (`e_f(t) = r_f(t+1) - phi_f * r_f(t)`).
/// 3. Structural residual conditioning `u_hat(t) = (I + A_base)^{-1} e(t)` removing known calm
///    linear Hawkes cross-splash (zero rank-1 phantoms at equilibrium).
/// 4. Active-subspace (`k >= 3`) correlation matrix, finite-sample MP + Tracy-Widom bulk edges,
///    Sylvester dual-spectrum counts, Sylvester-bisection `(lambda_1, lambda_2, bbp_gap)`,
///    and active-subspace CMS 2nd/3rd-moment certificates.
pub fn compute_residual_rmt_spectrum(
    a_eff_q14: &[[i32; NUM_FIELDS]; NUM_FIELDS],
    a_base_q14: &[[i16; NUM_FIELDS]; NUM_FIELDS],
    ar1_all: &[i16; NUM_FIELDS],
    res_all: &[[i32; CSD_WINDOW]; NUM_FIELDS],
    n: usize,
) -> SpectralRmtSnapshot {
    // 1. Hawkes Sylvester-Bendixson reactivity & stability certificate on 0.5*(A_eff + A_eff^T)
    let mut sym_a = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    let mut s_hawkes = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    for i in 0..NUM_FIELDS {
        for j in 0..NUM_FIELDS {
            let s = div_round_i128((a_eff_q14[i][j] as i128) + (a_eff_q14[j][i] as i128), 2) as i32;
            sym_a[i][j] = s;
            s_hawkes[i][j] = if i == j { Q14_ONE - s } else { -s };
        }
    }
    let hawkes_unstable_modes = sylvester_inertia_8x8_q14(&s_hawkes, 0).neg;
    let hawkes_reactivity_q14 =
        sylvester_kth_eigenvalue_q14(&sym_a, 1, 0, Q14_ONE * 4, BISECTION_ITERS);

    let mut snap = SpectralRmtSnapshot {
        hawkes_unstable_modes,
        hawkes_reactivity_q14,
        lambda1_q14: Q14_ONE,
        lambda2_q14: Q14_ONE,
        eff_rank_q14: Q14_ONE * (NUM_FIELDS as i32),
        ..Default::default()
    };

    let n_clamped = n.min(CSD_WINDOW);
    if n_clamped < RMT_MIN_WINDOW {
        return snap;
    }

    // 2. AR(1)-whitened innovations (symmetric-rounded to eliminate floor bias)
    let m = n_clamped - 1;
    let mut whitened = [[0i64; CSD_WINDOW]; NUM_FIELDS];
    for f in 0..NUM_FIELDS {
        let phi = ar1_all[f] as i128;
        for t in 0..m {
            let pred = round_shift14_i128_wide(phi * (res_all[f][t] as i128));
            whitened[f][t] = (res_all[f][t + 1] as i128 - pred)
                .clamp(i64::MIN as i128 / 4, i64::MAX as i128 / 4)
                as i64;
        }
    }

    // 3. Structural residual conditioning: invert known calm equilibrium `(I + A_base)`
    let mut struct_res = solve_structural_residuals_q14(a_base_q14, &whitened, m);

    // 4. Demean each field's structural residuals and gate active subspace (`RMS >= 1.56%`)
    let mut energy = [0u128; NUM_FIELDS];
    let mut active = [false; NUM_FIELDS];
    let mut n_active = 0usize;
    for f in 0..NUM_FIELDS {
        let mut sum = 0i128;
        for t in 0..m {
            sum += struct_res[f][t] as i128;
        }
        let mean = div_round_i128(sum, m as i128) as i64;
        let mut s = 0u128;
        for t in 0..m {
            let c = struct_res[f][t] - mean;
            struct_res[f][t] = c;
            let mag = (c as i128).unsigned_abs();
            s = s.saturating_add(mag.saturating_mul(mag));
        }
        energy[f] = s;
        if s >= (m as u128) * MIN_RESIDUAL_RMS_SQ {
            active[f] = true;
            n_active += 1;
        }
    }

    snap.active_fields = n_active as u8;
    if n_active < RMT_MIN_ACTIVE_FIELDS {
        snap.eff_rank_q14 = (n_active.max(1) as i32) * Q14_ONE;
        return snap;
    }

    // 5. Active-subspace correlation matrix `corr_pad` (inactive axes padded with exact 0.0
    //    so inactive eigenvalues never distort lambda_1, lambda_2, bbp_gap, or upper_outliers!)
    let mut corr_pad = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    for i in 0..NUM_FIELDS {
        if !active[i] {
            continue;
        }
        corr_pad[i][i] = Q14_ONE;
        for j in (i + 1)..NUM_FIELDS {
            if !active[j] {
                continue;
            }
            let mut dot = 0i128;
            for t in 0..m {
                dot += (struct_res[i][t] as i128) * (struct_res[j][t] as i128);
            }
            let denom = isqrt_u128(energy[i].saturating_mul(energy[j]));
            if denom > 0 {
                let mag = div_round_u128(dot.unsigned_abs().saturating_mul(Q14_ONE as u128), denom)
                    .min(Q14_ONE as u128) as i32;
                let val = if dot >= 0 { mag } else { -mag };
                corr_pad[i][j] = val;
                corr_pad[j][i] = val;
            }
        }
    }

    // 6. Finite-sample Marchenko-Pastur + Johnstone Tracy-Widom upper edge (`s_TW = 2.0`)
    let (mp_up_q14, mp_lo_q14) = finite_sample_mp_tw_edges_q14(n_active, m);

    // Exact active-subspace Sylvester dual-spectrum inertia
    let upper_outliers = sylvester_inertia_8x8_q14(&corr_pad, mp_up_q14).pos;
    let inactive_count = (NUM_FIELDS - n_active) as u8;
    let lower_collapse = if mp_lo_q14 > 0 {
        sylvester_inertia_8x8_q14(&corr_pad, mp_lo_q14)
            .neg
            .saturating_sub(inactive_count)
    } else {
        0
    };

    // Exact active-subspace Sylvester-bisection eigenvalues & BBP gap
    let max_eig_q14 = (n_active as i32) * Q14_ONE;
    let lambda1_q14 =
        sylvester_kth_eigenvalue_q14(&corr_pad, 1, Q14_ONE, max_eig_q14, BISECTION_ITERS);
    let lambda2_q14 = sylvester_kth_eigenvalue_q14(&corr_pad, 2, 0, lambda1_q14, BISECTION_ITERS);
    let bbp_gap_q14 = (lambda1_q14 - lambda2_q14).max(0);

    // 7. Exact active-subspace CMS 2nd & 3rd spectral moments (symmetric rounded `i128`)
    let mut c2 = [[0i128; NUM_FIELDS]; NUM_FIELDS];
    for i in 0..NUM_FIELDS {
        if !active[i] {
            continue;
        }
        for j in 0..NUM_FIELDS {
            if !active[j] {
                continue;
            }
            let mut acc = 0i128;
            for k in 0..NUM_FIELDS {
                if active[k] {
                    acc += (corr_pad[i][k] as i128) * (corr_pad[k][j] as i128);
                }
            }
            c2[i][j] = round_shift14_i128_wide(acc);
        }
    }

    let mut tr2 = 0i128;
    let mut tr3 = 0i128;
    for i in 0..NUM_FIELDS {
        if !active[i] {
            continue;
        }
        tr2 += c2[i][i];
        for j in 0..NUM_FIELDS {
            if active[j] {
                tr3 += round_shift14_i128_wide(c2[i][j] * (corr_pad[i][j] as i128));
            }
        }
    }

    let k128 = n_active as i128;
    let km1 = (n_active - 1) as i128;
    let min_tr = k128 * (Q14_ONE as i128);
    tr2 = tr2.max(min_tr);
    tr3 = tr3.max(min_tr);

    // eff_rank_q14 = (k^2 * Q14^2) / tr2  in [Q14_ONE, k * Q14_ONE]
    let eff_rank_q14 =
        div_round_i128(k128 * k128 * (1i128 << 28), tr2).clamp(Q14_ONE as i128, min_tr) as i32;
    let cms_rank_deficit_q14 =
        div_round_i128((max_eig_q14 - eff_rank_q14) as i128, km1).clamp(0, Q14_ONE as i128) as i16;

    // ratio_q14 = k * (tr3^2 / tr2^3) * Q14^2  in [Q14_ONE, k * Q14_ONE]
    // Since tr2, tr3 are Q1.14: (tr3^2 / Q14^2) / (tr2^3 / Q14^3) = tr3^2 * Q14 / tr2^3;
    // multiplied by Q14 for Q1.14 output gives k * tr3^2 * Q14^2 / tr2^3!
    let ratio_num = k128
        .saturating_mul(tr3)
        .saturating_mul(tr3)
        .saturating_mul(1i128 << 28);
    let ratio_den = tr2.saturating_mul(tr2).saturating_mul(tr2).max(1);
    let ratio_q14 = div_round_i128(ratio_num, ratio_den);
    let cms_cubic_detachment_q14 =
        div_round_i128((ratio_q14 - Q14_ONE as i128).max(0), km1).clamp(0, Q14_ONE as i128) as i16;

    snap.upper_outliers = upper_outliers;
    snap.lower_collapse = lower_collapse;
    snap.mp_upper_q14 = mp_up_q14;
    snap.mp_lower_q14 = mp_lo_q14;
    snap.lambda1_q14 = lambda1_q14;
    snap.lambda2_q14 = lambda2_q14;
    snap.bbp_gap_q14 = bbp_gap_q14;
    snap.eff_rank_q14 = eff_rank_q14;
    snap.cms_rank_deficit_q14 = cms_rank_deficit_q14;
    snap.cms_cubic_detachment_q14 = cms_cubic_detachment_q14;
    snap
}

/// Solves `(I + A_base) * u_hat(t) = innov(t)` for each `t in 0..m` via 12 pure-integer
/// `i128` Gauss-Seidel sweeps (`[dst][src]` convention), stripping known calm Hawkes
/// cross-excitation so RMT isolates excess synchronization above equilibrium physics.
/// Returns `innov` unchanged if `a_base_q14` is zero or not strictly diagonally dominant.
pub fn solve_structural_residuals_q14(
    a_base_q14: &[[i16; NUM_FIELDS]; NUM_FIELDS],
    innov: &[[i64; CSD_WINDOW]; NUM_FIELDS],
    m: usize,
) -> [[i64; CSD_WINDOW]; NUM_FIELDS] {
    let m_clamped = m.min(CSD_WINDOW);
    let mut diag = [0i128; NUM_FIELDS];
    let mut any_nonzero = false;
    for dst in 0..NUM_FIELDS {
        let d = (Q14_ONE as i128) + (a_base_q14[dst][dst] as i128);
        let mut off_abs = 0i128;
        for src in 0..NUM_FIELDS {
            let v = a_base_q14[dst][src] as i128;
            if v != 0 {
                any_nonzero = true;
            }
            if src != dst {
                off_abs += v.abs();
            }
        }
        // Require strict diagonal dominance with margin (`>= 1024 Q14`) for guaranteed contraction.
        if d <= off_abs + 1_024 {
            return *innov;
        }
        diag[dst] = d;
    }
    if !any_nonzero || m_clamped == 0 {
        return *innov;
    }

    let mut out = [[0i64; CSD_WINDOW]; NUM_FIELDS];
    for t in 0..m_clamped {
        let mut u = [0i128; NUM_FIELDS];
        for dst in 0..NUM_FIELDS {
            u[dst] = div_round_i128((innov[dst][t] as i128) << 14, diag[dst]);
        }
        for _ in 0..12 {
            for dst in 0..NUM_FIELDS {
                let mut rhs = (innov[dst][t] as i128) << 14;
                for src in 0..NUM_FIELDS {
                    if src != dst {
                        rhs -= (a_base_q14[dst][src] as i128) * u[src];
                    }
                }
                u[dst] = div_round_i128(rhs, diag[dst]);
            }
        }
        for dst in 0..NUM_FIELDS {
            out[dst][t] = u[dst].clamp(i64::MIN as i128 / 4, i64::MAX as i128 / 4) as i64;
        }
    }
    out
}

/// Finite-sample Marchenko-Pastur bulk edges calibrated with Johnstone (2001) Tracy-Widom
/// upper fluctuation margin (`+2.0 * sigma_TW`) for active dimension `k >= 3` and sample count `m >= 11`.
pub fn finite_sample_mp_tw_edges_q14(k: usize, m: usize) -> (i32, i32) {
    let k_u = k.clamp(1, NUM_FIELDS) as u128;
    let m_u = m.max(2) as u128;
    let q14 = Q14_ONE as u128;

    // Asymptotic MP edges: (1 +/- sqrt(k / m))^2
    let sqrt_q_q14 = isqrt_u128((k_u << 28) / m_u);
    let up_factor = q14 + sqrt_q_q14;
    let mp_asymp_up = round_shift14_u128(up_factor * up_factor);
    let lo_factor = q14.saturating_sub(sqrt_q_q14);
    let mp_lo = round_shift14_u128(lo_factor * lo_factor);

    // Johnstone TW1 scale: sigma_TW = (sqrt(m-1) + sqrt(k)) * (1/sqrt(m-1) + 1/sqrt(k))^(1/3) / m
    let m1_u = (m_u - 1).max(1);
    let sqrt_m1_q14 = isqrt_u128(m1_u << 28);
    let sqrt_k_q14 = isqrt_u128(k_u << 28);
    let inv_sqrt_m1_q14 = isqrt_u128((1u128 << 28) / m1_u);
    let inv_sqrt_k_q14 = isqrt_u128((1u128 << 28) / k_u);
    let cbrt_term_q14 = icbrt_u128((inv_sqrt_m1_q14 + inv_sqrt_k_q14) << 28);
    let prod_q14 = round_shift14_u128((sqrt_m1_q14 + sqrt_k_q14) * cbrt_term_q14);
    let sigma_tw_q14 = div_round_u128(prod_q14, m_u);

    // Upper cap stays strictly below k * Q14_ONE so true rank-1 lock-in is always detectable.
    let max_cap = (k_u * q14).saturating_sub(512);
    let mp_up = (mp_asymp_up + 2 * sigma_tw_q14).min(max_cap);
    (mp_up as i32, mp_lo as i32)
}

/// Exact floor integer cube root `floor(n^(1/3))` for `u128` via Newton-Raphson.
pub fn icbrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let bits = 128 - n.leading_zeros();
    let mut x = 1u128 << bits.div_ceil(3);
    loop {
        let x2 = x.saturating_mul(x);
        if x2 == 0 {
            return 1;
        }
        let next = (2 * x + n / x2) / 3;
        if next >= x {
            while x.saturating_mul(x).saturating_mul(x) > n {
                x -= 1;
            }
            return x;
        }
        x = next;
    }
}

#[inline]
const fn round_shift14_i128_wide(v: i128) -> i128 {
    const HALF: i128 = 1i128 << 13;
    if v >= 0 {
        (v + HALF) >> 14
    } else {
        -((-v + HALF) >> 14)
    }
}

#[inline]
const fn round_shift14_u128(v: u128) -> u128 {
    (v + (1u128 << 13)) >> 14
}

#[inline]
const fn div_round_i128(mut num: i128, mut den: i128) -> i128 {
    if den == 0 {
        return 0;
    }
    if den < 0 {
        num = -num;
        den = -den;
    }
    let half = den / 2;
    if num >= 0 {
        (num + half) / den
    } else {
        -((-num + half) / den)
    }
}

#[inline]
const fn div_round_u128(num: u128, den: u128) -> u128 {
    if den == 0 {
        return 0;
    }
    (num + den / 2) / den
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::hawkes::{HawkesEngine, HawkesInput, detrend_and_ar1_q14};
    use crate::math::spinor::splitmix64;
    use crate::ontology::mechanisms::{
        BASE_HAWKES_EQUILIBRIUM_Q14, STRESS_HAWKES_GAIN_Q14, effective_hawkes_matrix_q14,
    };

    /// Pure-integer symmetric approximately Gaussian variate (CLT sum of 6 uniforms, std ~= scale).
    fn rand_gauss_i32(rng: &mut u64, std_q14: i32) -> i32 {
        let mut s = 0i64;
        for _ in 0..6 {
            s += (splitmix64(rng) & 0xFFFF) as i64 - 32_768;
        }
        // Var(sum of 6 uniform[-32768, 32768]) = 6 * (65536^2 / 12) = 2 * 32768^2 -> std = sqrt(2)*32768 = 46341
        let z_q14 = (s * (Q14_ONE as i64)) / 46_341;
        ((z_q14 * (std_q14 as i64)) >> 14) as i32
    }

    #[test]
    fn test_icbrt_u128_and_structural_residual_decoupling_exactness() {
        assert_eq!(icbrt_u128(0), 0);
        assert_eq!(icbrt_u128(1), 1);
        assert_eq!(icbrt_u128(7), 1);
        assert_eq!(icbrt_u128(8), 2);
        assert_eq!(icbrt_u128(26), 2);
        assert_eq!(icbrt_u128(27), 3);
        assert_eq!(icbrt_u128((Q14_ONE as u128) << 28), Q14_ONE as u128);

        // Build synthetic innovations innov = (I + A_base) * u_true and verify exact recovery
        let mut rng = 0xB4B0_1234_5678_9ABC_u64;
        let m = 23usize;
        let mut u_true = [[0i64; CSD_WINDOW]; NUM_FIELDS];
        let mut innov = [[0i64; CSD_WINDOW]; NUM_FIELDS];
        for t in 0..m {
            for f in 0..NUM_FIELDS {
                u_true[f][t] = rand_gauss_i32(&mut rng, 4_000) as i64;
            }
            for dst in 0..NUM_FIELDS {
                let mut acc = (u_true[dst][t] as i128) << 14;
                for src in 0..NUM_FIELDS {
                    acc +=
                        (BASE_HAWKES_EQUILIBRIUM_Q14[dst][src] as i128) * (u_true[src][t] as i128);
                }
                innov[dst][t] = round_shift14_i128_wide(acc) as i64;
            }
        }
        let recovered = solve_structural_residuals_q14(&BASE_HAWKES_EQUILIBRIUM_Q14, &innov, m);
        for t in 0..m {
            for f in 0..NUM_FIELDS {
                let err = (recovered[f][t] - u_true[f][t]).abs();
                assert!(err <= 2, "field {f} t={t} decoupling error {err} > 2 LSB");
            }
        }
    }

    #[test]
    fn test_zero_rank1_ghosts_under_calm_hawkes_and_independent_white_noise() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let a_zero_i16 = [[0i16; NUM_FIELDS]; NUM_FIELDS];
        let a_zero_i32 = [[0i32; NUM_FIELDS]; NUM_FIELDS];

        // 1. Dead calm produces strictly zero alarms
        let dead = compute_residual_rmt_spectrum(
            &a_zero_i32,
            &a_zero_i16,
            &[0; NUM_FIELDS],
            &[[0; CSD_WINDOW]; NUM_FIELDS],
            CSD_WINDOW,
        );
        assert_eq!(dead.active_fields, 0);
        assert_eq!(dead.upper_outliers, 0);
        assert_eq!(dead.lower_collapse, 0);
        assert_eq!(dead.bbp_gap_q14, 0);
        assert_eq!(dead.cms_cubic_detachment_q14, 0);

        // 2. 100 independent pure white-noise windows: finite-sample TW edge eliminates ghosts!
        let mut rng = 0x5EED_4B01_CAFE_BABE_u64;
        let mut wn_ghosts = 0usize;
        for _ in 0..100 {
            let mut res_all = [[0i32; CSD_WINDOW]; NUM_FIELDS];
            let mut ar1_all = [0i16; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                let mut s = [0i32; CSD_WINDOW];
                for t in 0..CSD_WINDOW {
                    s[t] = 5_000 + rand_gauss_i32(&mut rng, 1_500);
                }
                let (ar1, _, res) = detrend_and_ar1_q14(&s);
                ar1_all[f] = ar1;
                res_all[f] = res;
            }
            let spec = compute_residual_rmt_spectrum(
                &a_zero_i32,
                &a_zero_i16,
                &ar1_all,
                &res_all,
                CSD_WINDOW,
            );
            if spec.upper_outliers > 0 {
                wn_ghosts += 1;
            }
        }
        assert!(
            wn_ghosts <= 2,
            "pure independent white noise phantom rate too high: {wn_ghosts}/100"
        );

        // 3. 100 independent calm Hawkes trajectories (with live A_base cross-coupling!):
        //    Structural residual conditioning MUST eliminate A_base cross-splash phantoms!
        let mut calm_hawkes_ghosts = 0usize;
        for _ in 0..100 {
            let mut eng = HawkesEngine::new();
            let mut last = None;
            for _ in 0..CSD_WINDOW {
                let mut sh = [0i32; NUM_FIELDS];
                let mut dm = [0i32; NUM_FIELDS];
                for f in 0..NUM_FIELDS {
                    let g = rand_gauss_i32(&mut rng, 2_000);
                    if g >= 0 {
                        sh[f] = g;
                    } else {
                        dm[f] = -g;
                    }
                }
                last = Some(eng.step(&seed, &HawkesInput::from_shocks(sh, dm, 0)));
            }
            let step = last.unwrap();
            let spec = compute_rmt_from_hawkes_step(&seed, &step);
            assert_eq!(spec.hawkes_unstable_modes, 0);
            if spec.upper_outliers > 0 {
                calm_hawkes_ghosts += 1;
            }
        }
        assert!(
            calm_hawkes_ghosts <= 2,
            "calm Hawkes residual-conditioned RMT phantom rate too high: {calm_hawkes_ghosts}/100"
        );
    }

    #[test]
    fn test_full_and_partial_rank1_lockin_exact_active_subspace_spectrum() {
        let mut base = [0i32; CSD_WINDOW];
        for t in 0..CSD_WINDOW {
            base[t] = 5_000 + ((t as i32 * 7) % 5) * 900 - ((t as i32 % 2) * 1_100);
        }
        let (ar_b, _, res_b) = detrend_and_ar1_q14(&base);
        let a_zero_i16 = [[0i16; NUM_FIELDS]; NUM_FIELDS];
        let a_zero_i32 = [[0i32; NUM_FIELDS]; NUM_FIELDS];

        // Case A: Full 8-axis planetary rank-1 lock-in
        let lock8 = compute_residual_rmt_spectrum(
            &a_zero_i32,
            &a_zero_i16,
            &[ar_b; NUM_FIELDS],
            &[res_b; NUM_FIELDS],
            CSD_WINDOW,
        );
        assert_eq!(lock8.active_fields, 8);
        assert_eq!(lock8.upper_outliers, 1);
        assert_eq!(lock8.lower_collapse, 7);
        assert!((lock8.lambda1_q14 - 8 * Q14_ONE).abs() <= 32);
        assert!(lock8.lambda2_q14 <= 32);
        assert!((lock8.bbp_gap_q14 - 8 * Q14_ONE).abs() <= 64);
        assert_eq!(lock8.eff_rank_q14, Q14_ONE);
        assert_eq!(lock8.cms_rank_deficit_q14, Q14_ONE as i16);
        assert_eq!(lock8.cms_cubic_detachment_q14, Q14_ONE as i16);

        // Case B: Partial 4-axis rank-1 lock-in (4 active axes, 4 flat axes)
        // Verifies inactive axes do NOT pollute lambda2, lower_collapse, eff_rank, or CMS!
        let mut res4 = [[0i32; CSD_WINDOW]; NUM_FIELDS];
        let mut ar4 = [0i16; NUM_FIELDS];
        for f in 0..4 {
            res4[f] = res_b;
            ar4[f] = ar_b;
        }
        let lock4 =
            compute_residual_rmt_spectrum(&a_zero_i32, &a_zero_i16, &ar4, &res4, CSD_WINDOW);
        assert_eq!(lock4.active_fields, 4);
        assert_eq!(lock4.upper_outliers, 1);
        assert_eq!(lock4.lower_collapse, 3);
        assert!((lock4.lambda1_q14 - 4 * Q14_ONE).abs() <= 32);
        assert!(lock4.lambda2_q14 <= 32);
        assert!((lock4.bbp_gap_q14 - 4 * Q14_ONE).abs() <= 64);
        assert_eq!(lock4.eff_rank_q14, Q14_ONE);
        assert_eq!(lock4.cms_rank_deficit_q14, Q14_ONE as i16);
        assert_eq!(lock4.cms_cubic_detachment_q14, Q14_ONE as i16);
    }

    #[test]
    fn test_silent_pre_crisis_common_factor_separates_decisively_from_calm_null() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut rng = 0xC0FF_EE4B_1122_3344_u64;

        let mut calm_l1_sum = 0i64;
        let mut sync_l1_sum = 0i64;
        let mut sync_detected = 0usize;
        let mut calm_fp = 0usize;

        for _ in 0..40 {
            // Calm independent shocks (identical marginal variance)
            let mut eng_c = HawkesEngine::new();
            let mut last_c = None;
            // Synchronized common-factor shocks (75% shared systemic driver + 25% idiosyncratic)
            let mut eng_s = HawkesEngine::new();
            let mut last_s = None;

            for _ in 0..CSD_WINDOW {
                let common = rand_gauss_i32(&mut rng, 1_800);
                let (mut sh_c, mut dm_c) = ([0i32; NUM_FIELDS], [0i32; NUM_FIELDS]);
                let (mut sh_s, mut dm_s) = ([0i32; NUM_FIELDS], [0i32; NUM_FIELDS]);
                for f in 0..NUM_FIELDS {
                    let gc = rand_gauss_i32(&mut rng, 2_000);
                    if gc >= 0 {
                        sh_c[f] = gc;
                    } else {
                        dm_c[f] = -gc;
                    }

                    let idio = rand_gauss_i32(&mut rng, 900);
                    let gs = common + idio;
                    if gs >= 0 {
                        sh_s[f] = gs;
                    } else {
                        dm_s[f] = -gs;
                    }
                }
                last_c = Some(eng_c.step(&seed, &HawkesInput::from_shocks(sh_c, dm_c, 0)));
                last_s = Some(eng_s.step(&seed, &HawkesInput::from_shocks(sh_s, dm_s, 0)));
            }
            let sc = compute_rmt_from_hawkes_step(&seed, &last_c.unwrap());
            let ss = compute_rmt_from_hawkes_step(&seed, &last_s.unwrap());
            calm_l1_sum += sc.lambda1_q14 as i64;
            sync_l1_sum += ss.lambda1_q14 as i64;
            if sc.upper_outliers > 0 {
                calm_fp += 1;
            }
            if ss.upper_outliers >= 1 && ss.bbp_gap_q14 > 2 * Q14_ONE {
                sync_detected += 1;
            }
        }

        assert!(calm_fp <= 1, "calm null false positives: {calm_fp}/40");
        assert!(
            sync_detected >= 38,
            "synchronized common-factor detection too weak: {sync_detected}/40"
        );
        assert!(
            sync_l1_sum > calm_l1_sum * 2,
            "sync mean lambda1 ({}) must exceed 2x calm mean lambda1 ({})",
            sync_l1_sum / 40,
            calm_l1_sum / 40
        );
    }

    #[test]
    fn test_hawkes_bendixson_reactivity_calm_vs_supercritical() {
        let a_calm = effective_hawkes_matrix_q14(
            &BASE_HAWKES_EQUILIBRIUM_Q14,
            &STRESS_HAWKES_GAIN_Q14,
            &[0; NUM_FIELDS],
        );
        let a_hot = effective_hawkes_matrix_q14(
            &BASE_HAWKES_EQUILIBRIUM_Q14,
            &STRESS_HAWKES_GAIN_Q14,
            &[Q14_ONE; NUM_FIELDS],
        );
        let empty = [[0i32; CSD_WINDOW]; NUM_FIELDS];

        let s_calm = compute_residual_rmt_spectrum(
            &a_calm,
            &BASE_HAWKES_EQUILIBRIUM_Q14,
            &[0; NUM_FIELDS],
            &empty,
            0,
        );
        let s_hot = compute_residual_rmt_spectrum(
            &a_hot,
            &BASE_HAWKES_EQUILIBRIUM_Q14,
            &[0; NUM_FIELDS],
            &empty,
            0,
        );

        assert_eq!(s_calm.hawkes_unstable_modes, 0);
        // True lambda_max(0.5*(A_base + A_base^T)) = 0.5261 (8_620 Q14)
        assert!(
            (s_calm.hawkes_reactivity_q14 - 8_620).abs() <= 128,
            "calm reactivity={}",
            s_calm.hawkes_reactivity_q14
        );
        assert!(s_hot.hawkes_unstable_modes >= 1);
        // True lambda_max(0.5*(A_full + A_full^T)) = 1.2151 (19_908 Q14)
        assert!(
            (s_hot.hawkes_reactivity_q14 - 19_908).abs() <= 160,
            "hot reactivity={}",
            s_hot.hawkes_reactivity_q14
        );
    }

    #[test]
    fn test_end_to_end_hawkes_to_rmt_systemic_crisis_bridge() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut eng = HawkesEngine::new();
        let mut rng = 0xDEAD_BEEF_4B00_2026_u64;
        let mut last = None;

        // 24 weeks of fluctuating synchronized systemic shocks escalating across all 8 fields
        for w in 0..CSD_WINDOW {
            let wave = if w % 2 == 0 { 22_000 } else { 10_000 }
                + rand_gauss_i32(&mut rng, 3_500).clamp(-4_000, 4_000);
            let mut sh = [0i32; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                sh[f] = (wave + rand_gauss_i32(&mut rng, 600)).max(1_000);
            }
            last = Some(eng.step(&seed, &HawkesInput::from_shocks(sh, [0; NUM_FIELDS], 0)));
        }
        let step = last.unwrap();
        let spec = compute_rmt_from_hawkes_step(&seed, &step);

        assert!(step.rho_eff_q14 > Q14_ONE);
        assert!(spec.hawkes_unstable_modes >= 1);
        assert!(spec.upper_outliers >= 1);
        assert!(spec.bbp_gap_q14 > 2 * Q14_ONE);
        assert!(spec.cms_rank_deficit_q14 > 8_192);
        assert!(spec.cms_cubic_detachment_q14 > 4_096);
    }
}
