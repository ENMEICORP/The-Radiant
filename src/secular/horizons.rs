//! THE RADIANT (`0.1.0` — Prime Radiant) — Secular: Eq. 26 Mori-Zwanzig Multi-Horizon Forecast Cones (`1W..1000Y+`)
//!
//! Combines exact `Q1.28` Chapman-Kolmogorov continuous-time Markov semigroup propagation
//! (`fixed::ctmc_exp_4x4_q28` extended to millennial scales via exact binary exponentiation
//! `P(nY) = P(1Y)^n`) with a reduced Mori-Zwanzig (1965) Generalized Master Equation memory
//! kernel and slow secular drift:
//!
//! - **Mesoscopic Memory Scale (`tau_mem`)**: Anchored directly in empirical pre-crisis lead
//!   time (`EmpiricalPriors::mean_lead_quarters_q8`), endogenous hysteresis
//!   (`hysteresis_gamma_q14`), and recovery rate (`recovery_alpha_q14`). Acute hysteresis stress
//!   and Hawkes supercriticality (`rho_eff > 0.85`) persist over `1M..5Y` via a decaying
//!   orthogonal memory variable `M_f(t) = m_f(0) * exp(-t / tau_mem)`, then relax ergodically
//!   toward the long-run stationary law rather than freezing transient shocks for centuries.
//! - **Secular Structural Drift**: Multi-decadal climate forcing (`temp_slope_mk_per_decade`)
//!   amplified by structural concentration fragility (`concentration_hhi_q14`) induces a smooth,
//!   bounded log-rate drift across `20Y..1000Y`.
//! - **Honest Epistemic Uncertainty (Law of Total Variance + Gauss-Chebyshev `T_0..T_4`)**:
//!   Propagates initial-state epistemic uncertainty from Brick 5 (`InferenceSnapshot`) and
//!   combines it in quadrature with 5-node Gauss-Chebyshev structural generator uncertainty
//!   (`fixed::CHEB_XI_Q14`, `fixed::chebyshev_t4_moments_q14`), widening monotonically with
//!   horizon and immediately expanding under sensor starvation.
//! - **Law 1 Compliance**: Every simplex probability and upper credible bound across all
//!   8 axes and all 8 horizons (`1W..1000Y`) strictly obeys `<= LAW1_MAX_PROB_Q14` (`94.995%`).
//!
//! Zero runtime floats, zero biased bit-shifts, symmetric round-to-nearest throughout.

use crate::dynamics::DynamicsSnapshot;
use crate::inference::InferenceSnapshot;
use crate::inference::regime::{LAW1_MAX_PROB_Q14, RegimeId};
use crate::math::fixed::{
    CHEB_XI_Q14, Q14_ONE, Q28_ONE, chebyshev_t4_moments_q14, ctmc_exp_4x4_q28, ctmc_step_probs_q28,
    exp_neg_q14, exp_neg_q28, isqrt_u64, round_shift14_i64, round_shift28_i128,
};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::{NUM_REGIMES, RadiantSeed};

/// Canonical count of forecast horizons spanning `1W` through `1000Y`.
pub const NUM_FORECAST_HORIZONS: usize = 8;

/// Human-readable labels for the 8 canonical forecast horizons.
pub const FORECAST_HORIZON_LABELS: [&str; NUM_FORECAST_HORIZONS] =
    ["1W", "1M", "1Q", "1Y", "5Y", "20Y", "100Y", "1000Y"];

/// Exact physical durations (in weeks) of the 8 canonical horizons (`52.1775 wk/yr`).
pub const FORECAST_HORIZON_WEEKS: [u32; NUM_FORECAST_HORIZONS] =
    [1, 4, 13, 52, 261, 1_044, 5_218, 52_178];

/// Midpoint Magnus substeps per horizon interval `[h_{k-1}, h_k]`, resolving non-autonomous
/// memory decay to `< 0.30 pp` against exact continuous Radau integration across `1W..1000Y`.
const MAGNUS_SUBSTEPS: [u32; NUM_FORECAST_HORIZONS] = [1, 1, 2, 4, 4, 2, 2, 2];

/// Hawkes supercriticality onset threshold (`0.85` in `Q1.14`) above which orthogonal
/// contagion memory activates.
const RHO_MEMORY_ONSET_Q14: i32 = 13_926;

/// Symmetric round-to-nearest `v / 2^14` from `i128` to `i64` (avoids `i32` saturation when
/// scaling `Q1.28` CTMC generator entries).
#[inline(always)]
const fn round_shift14_to_i64(v: i128) -> i64 {
    const HALF: i128 = 1_i128 << 13;
    let r = if v >= 0 {
        (v + HALF) >> 14
    } else {
        -((-v + HALF) >> 14)
    };
    if r > i64::MAX as i128 {
        i64::MAX
    } else if r < i64::MIN as i128 {
        i64::MIN
    } else {
        r as i64
    }
}

/// Pure-integer signed exponential `exp(x)` in `Q1.14` for `x_q14` clamped to `[-2.0, +2.0]`,
/// backed by Brick 0 `fixed::exp_neg_q28` (`<= 1 LSB` error vs `f64`).
#[inline]
pub fn exp_signed_q14(x_q14: i32) -> i32 {
    let x = x_q14.clamp(-2 * Q14_ONE, 2 * Q14_ONE);
    if x <= 0 {
        return round_shift14_i64(exp_neg_q28(((-x) as u64) << 14));
    }
    let en = exp_neg_q28((x as u64) << 14).max(1) as u128;
    // (2^14 * 2^28) / en = 2^42 / en, rounded to nearest integer.
    (((1_u128 << 42) + (en >> 1)) / en).min(i32::MAX as u128) as i32
}

/// Exact `Q1.28` 4x4 matrix product with symmetric round-to-nearest.
#[inline]
fn matmul_4x4_q28(
    a: &[[i64; NUM_REGIMES]; NUM_REGIMES],
    b: &[[i64; NUM_REGIMES]; NUM_REGIMES],
) -> [[i64; NUM_REGIMES]; NUM_REGIMES] {
    let mut c = [[0i64; NUM_REGIMES]; NUM_REGIMES];
    for i in 0..NUM_REGIMES {
        for j in 0..NUM_REGIMES {
            let mut acc = 0i128;
            for k in 0..NUM_REGIMES {
                acc += (a[i][k] as i128) * (b[k][j] as i128);
            }
            c[i][j] = round_shift28_i128(acc);
        }
    }
    c
}

/// Enforces non-negativity and exact row-stochastic sum `== Q28_ONE` on every row.
#[inline]
fn normalize_stochastic_4x4_q28(p: &mut [[i64; NUM_REGIMES]; NUM_REGIMES]) {
    for row in p.iter_mut() {
        let (mut sum, mut best_j) = (0i64, 0usize);
        for j in 0..NUM_REGIMES {
            row[j] = row[j].max(0);
            sum += row[j];
            if row[j] > row[best_j] {
                best_j = j;
            }
        }
        row[best_j] += Q28_ONE - sum;
    }
}

/// Exact binary exponentiation `base^exp` in `Q1.28` preserving row-stochasticity at every squaring.
fn matpow_4x4_q28(
    base: &[[i64; NUM_REGIMES]; NUM_REGIMES],
    mut exp: u32,
) -> [[i64; NUM_REGIMES]; NUM_REGIMES] {
    let mut res = [[0i64; NUM_REGIMES]; NUM_REGIMES];
    for (i, row) in res.iter_mut().enumerate() {
        row[i] = Q28_ONE;
    }
    let mut cur = *base;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = matmul_4x4_q28(&res, &cur);
            normalize_stochastic_4x4_q28(&mut res);
        }
        exp >>= 1;
        if exp > 0 {
            cur = matmul_4x4_q28(&cur, &cur);
            normalize_stochastic_4x4_q28(&mut cur);
        }
    }
    res
}

/// Exact Chapman-Kolmogorov CTMC transition matrix `P(weeks) = exp(Q * weeks)` in `Q1.28`
/// for arbitrary integer horizons from `0` to `100_000+` weeks (bypassing the 520-week
/// single-call clamp of `ctmc_exp_4x4_q28` via exact semigroup factorization `P(52)^y * P(rem)`).
pub fn ctmc_exp_weeks_q28(
    q_gen_q28: &[[i64; NUM_REGIMES]; NUM_REGIMES],
    weeks: u32,
) -> [[i64; NUM_REGIMES]; NUM_REGIMES] {
    if weeks == 0 {
        let mut id = [[0i64; NUM_REGIMES]; NUM_REGIMES];
        for (i, row) in id.iter_mut().enumerate() {
            row[i] = Q28_ONE;
        }
        return id;
    }
    if weeks <= 520 {
        return ctmc_exp_4x4_q28(q_gen_q28, (weeks as i32) * Q14_ONE);
    }
    let years = weeks / 52;
    let rem = weeks % 52;
    let p_1y = ctmc_exp_4x4_q28(q_gen_q28, 52 * Q14_ONE);
    let mut p = matpow_4x4_q28(&p_1y, years);
    if rem > 0 {
        let p_rem = ctmc_exp_4x4_q28(q_gen_q28, (rem as i32) * Q14_ONE);
        p = matmul_4x4_q28(&p, &p_rem);
        normalize_stochastic_4x4_q28(&mut p);
    }
    p
}

/// Multiplicative Doob-type generator tilting preserving valid CTMC structure
/// (non-negative off-diagonal rates, exact zero row sums).
///
/// Escalation transitions (`j > i`) are scaled by `up_scale_q14`; de-escalation transitions
/// (`j < i`) are scaled by `down_scale_q14`. Both scales are clamped to `[0.125, 4.0]`.
pub fn tilt_generator_q28(
    q_base: &[[i64; NUM_REGIMES]; NUM_REGIMES],
    up_scale_q14: i32,
    down_scale_q14: i32,
) -> [[i64; NUM_REGIMES]; NUM_REGIMES] {
    let up = up_scale_q14.clamp(2_048, 4 * Q14_ONE) as i128;
    let dn = down_scale_q14.clamp(2_048, 4 * Q14_ONE) as i128;
    let mut q = [[0i64; NUM_REGIMES]; NUM_REGIMES];
    for i in 0..NUM_REGIMES {
        let mut off_sum = 0i64;
        for j in 0..NUM_REGIMES {
            if i == j {
                continue;
            }
            let scale = if j > i { up } else { dn };
            let v = round_shift14_to_i64((q_base[i][j].max(0) as i128) * scale);
            q[i][j] = v;
            off_sum = off_sum.saturating_add(v);
        }
        q[i][i] = -off_sum;
    }
    q
}

/// Derives the Mori-Zwanzig orthogonal memory relaxation time `tau_mem` (in `Q1.14` weeks,
/// clamped to `13..=208` weeks) from `EmpiricalPriors`:
///
/// `tau_mem = 13 * mean_lead_quarters * (1 + 0.5 * hysteresis_gamma) * (1 - 0.5 * recovery_alpha)`.
#[inline]
pub fn compute_memory_tau_q14(
    mean_lead_quarters_q8: u16,
    hysteresis_gamma_q14: i16,
    recovery_alpha_q14: i16,
) -> i32 {
    // 13 weeks/quarter; Q8 << 6 == Q14.
    let tau_lead_q14 = (13_i64 * (mean_lead_quarters_q8 as i64)) << 6;
    let hyst = (hysteresis_gamma_q14 as i64).clamp(0, Q14_ONE as i64);
    let rec = (recovery_alpha_q14 as i64).clamp(0, Q14_ONE as i64);
    let hyst_fac = (Q14_ONE as i64) + (hyst >> 1);
    let rec_fac = (Q14_ONE as i64) - (rec >> 1);
    let t1 = round_shift14_i64(tau_lead_q14 * hyst_fac) as i64;
    let tau = round_shift14_i64(t1 * rec_fac);
    tau.clamp(13 * Q14_ONE, 208 * Q14_ONE)
}

/// Slow secular log-rate escalation drift `delta_sec(t)` in `Q1.14` driven by multi-decadal
/// climate forcing (`temp_slope_mk_per_decade`) and structural concentration (`concentration_hhi`).
///
/// `t_mid_half_weeks == 2 * t_mid_weeks` preserves exact half-week midpoint resolution.
#[inline]
fn secular_log_tilt_q14(t_mid_half_weeks: u64, temp_slope_mk: i32, hhi_q14: i16) -> i32 {
    // Saturation scale tau_clim = 100Y = 5_218 weeks => 2 * tau_clim = 10_436 half-weeks.
    let arg = ((t_mid_half_weeks.saturating_mul(Q14_ONE as u64) + 5_218) / 10_436)
        .min((10 * Q14_ONE) as u64) as u32;
    let prog_q14 = (Q14_ONE - exp_neg_q14(arg)) as i64;
    let slope_pos = temp_slope_mk.clamp(0, 600) as i64;
    let clim_q14 = (slope_pos * (Q14_ONE as i64) + 200) / 400;
    let hhi_amp_q14 = ((Q14_ONE >> 1) as i64) + (hhi_q14 as i64).clamp(0, Q14_ONE as i64);
    let s1 = round_shift14_i64(clim_q14 * hhi_amp_q14) as i64;
    let s2 = round_shift14_i64(s1 * prog_q14) as i64;
    round_shift14_i64(s2 * 3_277) // max 0.20 * clim * hhi_amp
}

/// Concave horizon-growing log-rate generator uncertainty `eps(t)` in `Q1.14`.
///
/// Starts at `0.08` (irreducible empirical estimation error on finite historical samples),
/// widens smoothly over mesoscopic (`2.5Y`) and secular (`50Y`) scales up to `0.52` at `1000Y`,
/// and receives an immediate epistemic boost under sensor starvation.
#[inline]
fn structural_log_eps_q14(t_mid_half_weeks: u64, starved: bool) -> i32 {
    let arg_med = ((t_mid_half_weeks.saturating_mul(Q14_ONE as u64) + 130) / 260)
        .min((10 * Q14_ONE) as u64) as u32;
    let arg_sec = ((t_mid_half_weeks.saturating_mul(Q14_ONE as u64) + 2_609) / 5_218)
        .min((10 * Q14_ONE) as u64) as u32;
    let f_med = (Q14_ONE - exp_neg_q14(arg_med)) as i64;
    let f_sec = (Q14_ONE - exp_neg_q14(arg_sec)) as i64;
    let mut eps = 1_311 + round_shift14_i64(f_med * 3_277) + round_shift14_i64(f_sec * 3_932);
    if starved {
        eps = (eps + 2_458).min(11_469);
    }
    eps
}

/// Rounds a `Q1.28` 4-regime distribution to `Q1.14` (`sum == Q14_ONE`) and enforces Law 1
/// (`max_k p[k] <= LAW1_MAX_PROB_Q14`), redistributing any tiny cap excess conservatively.
fn simplex_q28_to_law1_q14(p_q28: &[i64; NUM_REGIMES]) -> [i16; NUM_REGIMES] {
    let mut out = [0i32; NUM_REGIMES];
    let (mut sum, mut best_j) = (0i32, 0usize);
    for j in 0..NUM_REGIMES {
        out[j] = round_shift14_i64(p_q28[j]).clamp(0, Q14_ONE);
        sum += out[j];
        if p_q28[j] > p_q28[best_j] {
            best_j = j;
        }
    }
    out[best_j] = (out[best_j] + (Q14_ONE - sum)).clamp(0, Q14_ONE);

    // Enforce Law 1 ceiling (<= 15_564) while preserving exact simplex sum == 16_384.
    let cap = LAW1_MAX_PROB_Q14 as i32;
    let mut excess = 0i32;
    for v in out.iter_mut() {
        if *v > cap {
            excess += *v - cap;
            *v = cap;
        }
    }
    if excess > 0 {
        let mut rem = excess;
        let mut uncapped_count = 0i32;
        for &v in &out {
            if v < cap {
                uncapped_count += 1;
            }
        }
        if uncapped_count > 0 {
            let share = rem / uncapped_count;
            for v in out.iter_mut() {
                if *v < cap {
                    let add = share.min(cap - *v);
                    *v += add;
                    rem -= add;
                }
            }
            for v in out.iter_mut() {
                if rem <= 0 {
                    break;
                }
                if *v < cap {
                    let add = rem.min(cap - *v);
                    *v += add;
                    rem -= add;
                }
            }
        }
    }

    [out[0] as i16, out[1] as i16, out[2] as i16, out[3] as i16]
}

/// Propagates a single Gauss-Chebyshev node `xi_q14` incrementally across all 8 horizons
/// using chained midpoint-Magnus Mori-Zwanzig intervals.
#[allow(clippy::too_many_arguments)]
fn propagate_node_chain_q28(
    p0_q28: &[i64; NUM_REGIMES],
    q_base: &[[i64; NUM_REGIMES]; NUM_REGIMES],
    m0_q14: i32,
    tau_q14: i32,
    temp_slope_mk: i32,
    hhi_q14: i16,
    xi_q14: i32,
    starved: bool,
) -> [[i64; NUM_REGIMES]; NUM_FORECAST_HORIZONS] {
    // Node-perturbed memory persistence: xi < 0 (pessimistic) prolongs memory; xi > 0 shortens it.
    let tau_scale_q14 = exp_signed_q14(-round_shift14_i64((xi_q14 as i64) * 5_734));
    let tau_eff_q14 =
        round_shift14_i64((tau_q14 as i64) * (tau_scale_q14 as i64)).max(8 * Q14_ONE) as u64;

    let mut p = *p0_q28;
    let mut out = [[0i64; NUM_REGIMES]; NUM_FORECAST_HORIZONS];
    let mut t_prev: u32 = 0;

    for (h_idx, &t_target) in FORECAST_HORIZON_WEEKS.iter().enumerate() {
        let n_sub = MAGNUS_SUBSTEPS[h_idx];
        let dt_total = t_target.saturating_sub(t_prev);
        for s in 0..n_sub {
            let a = t_prev + (dt_total * s) / n_sub;
            let b = t_prev + (dt_total * (s + 1)) / n_sub;
            let dt = b.saturating_sub(a);
            if dt == 0 {
                continue;
            }
            let t_mid_half_w = (a as u64) + (b as u64);
            // (t_mid_weeks / tau_eff_weeks) in Q1.14 = ((t_mid_half_w << 27) + tau_eff/2) / tau_eff.
            let ratio_q14 = (((t_mid_half_w as u128) << 27) + ((tau_eff_q14 as u128) >> 1))
                / (tau_eff_q14 as u128);
            let mem_decay_q14 = exp_neg_q14(ratio_q14.min((10 * Q14_ONE) as u128) as u32);
            let m_mid_q14 = round_shift14_i64((m0_q14 as i64) * (mem_decay_q14 as i64));

            let d_sec_q14 = secular_log_tilt_q14(t_mid_half_w, temp_slope_mk, hhi_q14);
            let eps_mid_q14 = structural_log_eps_q14(t_mid_half_w, starved);
            let struct_log_q14 = -round_shift14_i64((xi_q14 as i64) * (eps_mid_q14 as i64));

            let log_up =
                round_shift14_i64((m_mid_q14 as i64) * 14_746) + d_sec_q14 + struct_log_q14;
            let log_dn =
                -round_shift14_i64((m_mid_q14 as i64) * 12_288) - (d_sec_q14 >> 1) - struct_log_q14;
            let up_scale = exp_signed_q14(log_up);
            let dn_scale = exp_signed_q14(log_dn);

            let q_eff = tilt_generator_q28(q_base, up_scale, dn_scale);
            let trans = ctmc_exp_weeks_q28(&q_eff, dt);
            p = ctmc_step_probs_q28(&p, &trans);
        }
        out[h_idx] = p;
        t_prev = t_target;
    }
    out
}

/// Forecast cone point for one axis at one horizon (`Q1.14`, Law-1 compliant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HorizonConePoint {
    /// Horizon duration in weeks (`1 ..= 52_178`).
    pub horizon_weeks: u32,
    /// Nominal (`xi = 0`) 4-regime distribution in `Q1.14` (`sum == 16_384`, max `<= 15_564`).
    pub nominal_probs_q14: [i16; NUM_REGIMES],
    /// Epistemic Gauss-Chebyshev mean rupture probability (`Q1.14`, `<= 15_564`).
    pub rupture_mean_q14: i16,
    /// Total Law-of-Total-Variance epistemic `sigma(P_Rupture)` (`Q1.14`).
    pub rupture_std_q14: i16,
    /// Honest lower `1-sigma` bound (`max(0, mean - std)`).
    pub rupture_lo_q14: i16,
    /// Honest upper `1-sigma` bound (`min(LAW1_MAX_PROB_Q14, mean + std)`).
    pub rupture_hi_q14: i16,
    /// Epistemic mean elevated probability `P(PreTipping + SystemicRupture)` (`<= 15_564`).
    pub elevated_mean_q14: i16,
    /// Pure structural non-stationarity component of `sigma` (Chebyshev Parseval std).
    pub structural_std_q14: i16,
}

/// Complete 8-horizon Mori-Zwanzig / Chapman-Kolmogorov forecast cone for a single phase axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldHorizonForecast {
    pub field: FieldId,
    /// Derived orthogonal memory relaxation scale `tau_mem` in `Q1.14` weeks.
    pub memory_tau_q14: i32,
    /// Initial orthogonal memory amplitude `m_f(0)` in `Q1.14`.
    pub memory_amp_q14: i32,
    /// Ordered forecasts across `1W, 1M, 1Q, 1Y, 5Y, 20Y, 100Y, 1000Y`.
    pub horizons: [HorizonConePoint; NUM_FORECAST_HORIZONS],
}

/// Planetary aggregate summary across all 8 phase axes at a single horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanetaryHorizonPoint {
    pub horizon_weeks: u32,
    pub dominant_field: FieldId,
    pub dominant_rupture_mean_q14: i16,
    pub dominant_rupture_std_q14: i16,
    pub dominant_rupture_lo_q14: i16,
    pub dominant_rupture_hi_q14: i16,
    /// Equal-weighted mean rupture probability across the 8 planetary axes (`Q1.14`).
    pub mean_rupture_q14: i16,
    /// Correlation-interpolated Fréchet probability of at least one axis in rupture (`<= 15_564`).
    pub any_axis_rupture_q14: i16,
    /// Equal-weighted mean elevated (`PreTipping + SystemicRupture`) probability across all 8 axes.
    pub mean_elevated_q14: i16,
}

/// Complete Eq. 26 planetary multi-horizon forecast snapshot (`1W .. 1000Y`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiHorizonSnapshot {
    pub fields: [FieldHorizonForecast; NUM_FIELDS],
    pub planetary: [PlanetaryHorizonPoint; NUM_FORECAST_HORIZONS],
    /// Coupled short/medium-term acute rupture index (`1M/1Q/1Y` weighted) feeding Eq. 22.
    pub acute_rupture_index_q14: i16,
    /// Coupled short/medium-term epistemic uncertainty feeding Eq. 22.
    pub acute_epistemic_std_q14: i16,
    /// True when upstream Brick 5 inference is in sensor-starvation abstention.
    pub starved: bool,
}

/// Computes the complete 8-horizon Mori-Zwanzig forecast cone for a single axis `field`.
#[allow(clippy::too_many_arguments)]
pub fn forecast_field_horizons(
    field: FieldId,
    p0_q14: &[i16; NUM_REGIMES],
    sigma0_q14: i16,
    stress_q14: i16,
    rho_eff_q14: i32,
    q_base: &[[i64; NUM_REGIMES]; NUM_REGIMES],
    mean_lead_quarters_q8: u16,
    hysteresis_gamma_q14: i16,
    recovery_alpha_q14: i16,
    concentration_hhi_q14: i16,
    temp_slope_mk: i32,
    starved: bool,
) -> FieldHorizonForecast {
    let tau_q14 = compute_memory_tau_q14(
        mean_lead_quarters_q8,
        hysteresis_gamma_q14,
        recovery_alpha_q14,
    );

    // Orthogonal memory amplitude m0 = (0.60 * stress + max(0, rho - 0.85)) * (1 + 0.5 * HHI).
    let stress_pos = (stress_q14 as i64).clamp(0, Q14_ONE as i64);
    let rho_ex = (rho_eff_q14 - RHO_MEMORY_ONSET_Q14).max(0) as i64;
    let m_raw = round_shift14_i64(stress_pos * 9_830) as i64 + rho_ex;
    let hhi_amp = (Q14_ONE as i64) + ((concentration_hhi_q14 as i64).clamp(0, Q14_ONE as i64) >> 1);
    let m0_q14 = round_shift14_i64(m_raw * hhi_amp).clamp(0, 24_576);

    // Promote calibrated initial simplex from Q1.14 to exact Q1.28 (sum == Q28_ONE).
    let mut p0_q28 = [0i64; NUM_REGIMES];
    let (mut sum_q28, mut best_j) = (0i64, 0usize);
    for j in 0..NUM_REGIMES {
        p0_q28[j] = (p0_q14[j].max(0) as i64) << 14;
        sum_q28 += p0_q28[j];
        if p0_q28[j] > p0_q28[best_j] {
            best_j = j;
        }
    }
    p0_q28[best_j] += Q28_ONE - sum_q28;

    // Evaluate all 5 Gauss-Chebyshev nodes across the 8 chained horizons.
    let mut node_chains = [[[0i64; NUM_REGIMES]; NUM_FORECAST_HORIZONS]; 5];
    for m in 0..5 {
        node_chains[m] = propagate_node_chain_q28(
            &p0_q28,
            q_base,
            m0_q14,
            tau_q14,
            temp_slope_mk,
            concentration_hhi_q14,
            CHEB_XI_Q14[m],
            starved,
        );
    }

    // Initial-state epistemic contraction scale tau_init = max(12w, tau_mem / 2).
    let tau_init_w = ((tau_q14 / Q14_ONE) / 2).max(12) as u64;
    let sigma0 = (sigma0_q14 as i64).clamp(0, Q14_ONE as i64);

    let horizons = core::array::from_fn(|h| {
        let w = FORECAST_HORIZON_WEEKS[h];
        let mut ys_rup = [0i32; 5];
        let mut ys_elev = [0i32; 5];
        for m in 0..5 {
            let pm = &node_chains[m][h];
            ys_rup[m] = round_shift14_i64(pm[RegimeId::SystemicRupture.index()]).clamp(0, Q14_ONE);
            ys_elev[m] = round_shift14_i64(
                pm[RegimeId::PreTipping.index()] + pm[RegimeId::SystemicRupture.index()],
            )
            .clamp(0, Q14_ONE);
        }

        let (mean_rup_raw, cheb_std_rup, _, _) = chebyshev_t4_moments_q14(&ys_rup);
        let (mean_elev_raw, _, _, _) = chebyshev_t4_moments_q14(&ys_elev);

        // Law of Total Variance: sigma_tot = sqrt(sigma_init_prop^2 + cheb_std_rup^2).
        let arg_init = (((w as u64) * (Q14_ONE as u64) + (tau_init_w >> 1)) / tau_init_w)
            .min((10 * Q14_ONE) as u64) as u32;
        let c_init = exp_neg_q14(arg_init) as i64;
        let sigma_init_prop = round_shift14_i64(sigma0 * c_init) as u64;
        let cheb_u = cheb_std_rup.max(0) as u64;
        let sigma_tot = isqrt_u64(
            sigma_init_prop
                .saturating_mul(sigma_init_prop)
                .saturating_add(cheb_u.saturating_mul(cheb_u)),
        )
        .min(LAW1_MAX_PROB_Q14 as u64) as i32;

        let mean_rup = mean_rup_raw.clamp(0, LAW1_MAX_PROB_Q14 as i32);
        let mean_elev = mean_elev_raw.clamp(0, LAW1_MAX_PROB_Q14 as i32);
        let lo = (mean_rup - sigma_tot).max(0);
        let hi = (mean_rup + sigma_tot).min(LAW1_MAX_PROB_Q14 as i32);

        // Node index 2 is exact xi_2 == 0 (nominal trajectory).
        let nominal_probs_q14 = simplex_q28_to_law1_q14(&node_chains[2][h]);

        HorizonConePoint {
            horizon_weeks: w,
            nominal_probs_q14,
            rupture_mean_q14: mean_rup as i16,
            rupture_std_q14: sigma_tot as i16,
            rupture_lo_q14: lo as i16,
            rupture_hi_q14: hi as i16,
            elevated_mean_q14: mean_elev as i16,
            structural_std_q14: cheb_std_rup.clamp(0, LAW1_MAX_PROB_Q14 as i32) as i16,
        }
    });

    FieldHorizonForecast {
        field,
        memory_tau_q14: tau_q14,
        memory_amp_q14: m0_q14,
        horizons,
    }
}

/// Computes the full Eq. 26 planetary multi-horizon forecast snapshot (`1W .. 1000Y`)
/// directly from `RadiantSeed`, Brick 4 `DynamicsSnapshot`, and Brick 5 `InferenceSnapshot`.
pub fn compute_multi_horizon_cones(
    seed: &RadiantSeed,
    dynamics: &DynamicsSnapshot,
    inference: &InferenceSnapshot,
) -> MultiHorizonSnapshot {
    let priors = &seed.priors;
    let rho_eff = dynamics.hawkes.rho_eff_q14;

    let fields: [FieldHorizonForecast; NUM_FIELDS] = core::array::from_fn(|f| {
        let field = FieldId::ALL[f];
        let p0 = inference.field_probs_q14(f);
        let sigma0 = inference.calibrator.fields[f].rupture_epistemic_std_q14;
        forecast_field_horizons(
            field,
            &p0,
            sigma0,
            dynamics.hawkes.stress_q14[f],
            rho_eff,
            &priors.ctmc_q_emp_q28[f],
            priors.mean_lead_quarters_q8[f],
            priors.hysteresis_gamma_q14[f],
            priors.recovery_alpha_q14[f],
            priors.concentration_hhi_q14[f],
            priors.temp_slope_mk_per_decade,
            inference.starved,
        )
    });

    // Effective cross-axis Fréchet correlation weight c in [0.25, 0.85] from mean HHI + rho_eff.
    let mean_hhi_q14: i32 = priors
        .concentration_hhi_q14
        .iter()
        .map(|&v| (v as i32).clamp(0, Q14_ONE))
        .sum::<i32>()
        / (NUM_FIELDS as i32);
    let rho_term = (rho_eff - 8_192).clamp(0, Q14_ONE);
    let corr_w_q14 = (4_096
        + round_shift14_i64((mean_hhi_q14 as i64) * 6_554)
        + round_shift14_i64((rho_term as i64) * 4_915))
    .clamp(4_096, 13_926);

    let planetary: [PlanetaryHorizonPoint; NUM_FORECAST_HORIZONS] = core::array::from_fn(|h| {
        let mut dom_idx = 0usize;
        let mut sum_rup: i64 = 0;
        let mut sum_elev: i64 = 0;
        let mut surv_all_indep_q14: i64 = Q14_ONE as i64;

        for f in 0..NUM_FIELDS {
            let pt = &fields[f].horizons[h];
            let r = pt.rupture_mean_q14 as i64;
            let e = pt.elevated_mean_q14 as i64;
            sum_rup += r;
            sum_elev += e;
            if pt.rupture_mean_q14 > fields[dom_idx].horizons[h].rupture_mean_q14 {
                dom_idx = f;
            }
            let one_minus_r = ((Q14_ONE as i64) - r).clamp(0, Q14_ONE as i64);
            surv_all_indep_q14 = round_shift14_i64(surv_all_indep_q14 * one_minus_r) as i64;
        }

        let dom = &fields[dom_idx].horizons[h];
        let p_comon = dom.rupture_mean_q14 as i64;
        let p_indep = ((Q14_ONE as i64) - surv_all_indep_q14).clamp(p_comon, Q14_ONE as i64);
        let any_axis = (round_shift14_i64(p_comon * (corr_w_q14 as i64))
            + round_shift14_i64(p_indep * ((Q14_ONE - corr_w_q14) as i64)))
        .clamp(p_comon as i32, LAW1_MAX_PROB_Q14 as i32);

        PlanetaryHorizonPoint {
            horizon_weeks: FORECAST_HORIZON_WEEKS[h],
            dominant_field: FieldId::ALL[dom_idx],
            dominant_rupture_mean_q14: dom.rupture_mean_q14,
            dominant_rupture_std_q14: dom.rupture_std_q14,
            dominant_rupture_lo_q14: dom.rupture_lo_q14,
            dominant_rupture_hi_q14: dom.rupture_hi_q14,
            mean_rupture_q14: ((sum_rup + (NUM_FIELDS as i64 / 2)) / (NUM_FIELDS as i64))
                .clamp(0, LAW1_MAX_PROB_Q14 as i64) as i16,
            any_axis_rupture_q14: any_axis as i16,
            mean_elevated_q14: ((sum_elev + (NUM_FIELDS as i64 / 2)) / (NUM_FIELDS as i64))
                .clamp(0, LAW1_MAX_PROB_Q14 as i64) as i16,
        }
    });

    // Coupled short/medium-term acute rupture index (weights: 25% 1M + 40% 1Q + 35% 1Y == 100%)
    // feeding Brick 6B Eq. 22 civilizational hazard integration.
    let acute_rupture_index_q14 =
        (round_shift14_i64((planetary[1].dominant_rupture_mean_q14 as i64) * 4_096)
            + round_shift14_i64((planetary[2].dominant_rupture_mean_q14 as i64) * 6_554)
            + round_shift14_i64((planetary[3].dominant_rupture_mean_q14 as i64) * 5_734))
        .clamp(0, LAW1_MAX_PROB_Q14 as i32) as i16;

    let acute_epistemic_std_q14 =
        (round_shift14_i64((planetary[1].dominant_rupture_std_q14 as i64) * 4_096)
            + round_shift14_i64((planetary[2].dominant_rupture_std_q14 as i64) * 6_554)
            + round_shift14_i64((planetary[3].dominant_rupture_std_q14 as i64) * 5_734))
        .clamp(0, LAW1_MAX_PROB_Q14 as i32) as i16;

    MultiHorizonSnapshot {
        fields,
        planetary,
        acute_rupture_index_q14,
        acute_epistemic_std_q14,
        starved: inference.starved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{DynamicsEngine, HawkesInput};
    use crate::inference::InferenceEngine;
    use crate::math::fixed::{CANONICAL_CTMC_Q_Q28, Q14_ONE_I16};

    fn matmul_4x4_f64(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
        let mut c = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut acc = 0.0;
                for k in 0..4 {
                    acc += a[i][k] * b[k][j];
                }
                c[i][j] = acc;
            }
        }
        c
    }

    fn expm_4x4_f64(q: &[[f64; 4]; 4], dt: f64) -> [[f64; 4]; 4] {
        if dt <= 0.0 {
            let mut id = [[0.0; 4]; 4];
            for i in 0..4 {
                id[i][i] = 1.0;
            }
            return id;
        }
        let max_rate = (0..4).map(|i| (-q[i][i]).max(0.0)).fold(1.0_f64, f64::max);
        let mut s = 0u32;
        let mut dt_s = dt;
        while max_rate * dt_s > 0.0625 && s < 28 {
            dt_s *= 0.5;
            s += 1;
        }
        let mut a = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] = q[i][j] * dt_s;
            }
        }
        let mut p = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            p[i][i] = 1.0;
        }
        let mut term = p;
        for n in 1..=12 {
            term = matmul_4x4_f64(&term, &a);
            let inv = 1.0 / (n as f64);
            for i in 0..4 {
                for j in 0..4 {
                    term[i][j] *= inv;
                    p[i][j] += term[i][j];
                }
            }
        }
        for _ in 0..s {
            p = matmul_4x4_f64(&p, &p);
        }
        p
    }

    #[test]
    fn test_ctmc_semigroup_parity_1w_to_1000y() {
        let mut q_f = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                q_f[i][j] = (CANONICAL_CTMC_Q_Q28[i][j] as f64) / (Q28_ONE as f64);
            }
        }

        let mut max_err_lsb = 0.0_f64;
        for &w in &FORECAST_HORIZON_WEEKS {
            let p_int = ctmc_exp_weeks_q28(&CANONICAL_CTMC_Q_Q28, w);
            let p_ref = expm_4x4_f64(&q_f, w as f64);
            for i in 0..4 {
                let row_sum: i64 = p_int[i].iter().sum();
                assert_eq!(
                    row_sum, Q28_ONE,
                    "row {i} must sum exactly to Q28_ONE at {w}w"
                );
                for j in 0..4 {
                    assert!(p_int[i][j] >= 0);
                    let err_lsb = ((p_int[i][j] as f64) / (Q28_ONE as f64) - p_ref[i][j]).abs()
                        * (Q14_ONE as f64);
                    max_err_lsb = max_err_lsb.max(err_lsb);
                }
            }
        }
        assert!(
            max_err_lsb < 0.05,
            "millennial CTMC semigroup max error must be << 1 LSB Q1.14, got {max_err_lsb:.4}"
        );

        // At 1000Y, all initial states must converge to the exact stationary distribution.
        let p_1000y = ctmc_exp_weeks_q28(&CANONICAL_CTMC_Q_Q28, 52_178);
        for i in 1..4 {
            for j in 0..4 {
                let diff = (p_1000y[i][j] - p_1000y[0][j]).abs();
                assert!(
                    diff < 16,
                    "1000Y CTMC must converge to unique stationary measure (diff={diff})"
                );
            }
        }
    }

    #[test]
    fn test_mori_zwanzig_parity_vs_f64_across_chebyshev_nodes() {
        let p0_q28 = [
            (0.05 * (Q28_ONE as f64)) as i64,
            (0.08 * (Q28_ONE as f64)) as i64,
            (0.12 * (Q28_ONE as f64)) as i64,
            Q28_ONE
                - (0.05 * (Q28_ONE as f64)) as i64
                - (0.08 * (Q28_ONE as f64)) as i64
                - (0.12 * (Q28_ONE as f64)) as i64,
        ];
        let tau_q14 = compute_memory_tau_q14(1_024, 2_458, 4_915);
        let m0_q14 = 11_500;
        let hhi_q14 = 4_096i16;
        let temp_mk = 200i32;

        let mut q_f = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                q_f[i][j] = (CANONICAL_CTMC_Q_Q28[i][j] as f64) / (Q28_ONE as f64);
            }
        }
        let tau_f = (tau_q14 as f64) / (Q14_ONE as f64);
        let m0_f = (m0_q14 as f64) / (Q14_ONE as f64);
        let hhi_f = (hhi_q14 as f64) / (Q14_ONE as f64);

        let mut max_err_lsb = 0.0_f64;
        for &xi_q in &CHEB_XI_Q14 {
            let chain_int = propagate_node_chain_q28(
                &p0_q28,
                &CANONICAL_CTMC_Q_Q28,
                m0_q14,
                tau_q14,
                temp_mk,
                hhi_q14,
                xi_q,
                false,
            );

            // Float64 exact mirror
            let xi_f = (xi_q as f64) / (Q14_ONE as f64);
            let tau_eff = (tau_f * (-(5_734.0 / (Q14_ONE as f64)) * xi_f).exp()).max(8.0);
            let mut p_f = [
                (p0_q28[0] as f64) / (Q28_ONE as f64),
                (p0_q28[1] as f64) / (Q28_ONE as f64),
                (p0_q28[2] as f64) / (Q28_ONE as f64),
                (p0_q28[3] as f64) / (Q28_ONE as f64),
            ];
            let mut t_prev = 0u32;
            for (h_idx, &t_target) in FORECAST_HORIZON_WEEKS.iter().enumerate() {
                let n_sub = MAGNUS_SUBSTEPS[h_idx];
                let dt_total = t_target - t_prev;
                for s in 0..n_sub {
                    let a = t_prev + (dt_total * s) / n_sub;
                    let b = t_prev + (dt_total * (s + 1)) / n_sub;
                    let dt = b - a;
                    if dt == 0 {
                        continue;
                    }
                    let t_mid = 0.5 * ((a + b) as f64);
                    let m_mid = m0_f * (-t_mid / tau_eff).exp();
                    let d_sec = (3_277.0 / (Q14_ONE as f64))
                        * ((temp_mk as f64) / 400.0)
                        * (0.5 + hhi_f)
                        * (1.0 - (-t_mid / 5_218.0).exp());
                    let eps_mid = (1_311.0 / (Q14_ONE as f64))
                        + (3_277.0 / (Q14_ONE as f64)) * (1.0 - (-t_mid / 130.0).exp())
                        + (3_932.0 / (Q14_ONE as f64)) * (1.0 - (-t_mid / 2_609.0).exp());
                    let struct_log = -xi_f * eps_mid;
                    let up = ((14_746.0 / (Q14_ONE as f64)) * m_mid + d_sec + struct_log)
                        .exp()
                        .clamp(0.125, 4.0);
                    let dn = (-(12_288.0 / (Q14_ONE as f64)) * m_mid - 0.5 * d_sec - struct_log)
                        .exp()
                        .clamp(0.125, 4.0);
                    let mut q_eff = [[0.0_f64; 4]; 4];
                    for i in 0..4 {
                        let mut off = 0.0;
                        for j in 0..4 {
                            if i != j {
                                q_eff[i][j] = q_f[i][j] * if j > i { up } else { dn };
                                off += q_eff[i][j];
                            }
                        }
                        q_eff[i][i] = -off;
                    }
                    let trans = expm_4x4_f64(&q_eff, dt as f64);
                    let mut next = [0.0_f64; 4];
                    for j in 0..4 {
                        for i in 0..4 {
                            next[j] += p_f[i] * trans[i][j];
                        }
                    }
                    p_f = next;
                }
                for j in 0..4 {
                    let err_lsb = ((chain_int[h_idx][j] as f64) / (Q28_ONE as f64) - p_f[j]).abs()
                        * (Q14_ONE as f64);
                    max_err_lsb = max_err_lsb.max(err_lsb);
                }
                t_prev = t_target;
            }
        }
        assert!(
            max_err_lsb <= 2.0,
            "Eq. 26 pure-integer parity must be <= 2.0 LSB vs f64, got {max_err_lsb:.4}"
        );
    }

    #[test]
    fn test_deep_calm_monotonic_uncertainty_and_law1() {
        let p0 = [15_466i16, 700, 200, 18];
        let fc = forecast_field_horizons(
            FieldId::EnergyMaterials,
            &p0,
            38,
            328,
            8_470,
            &CANONICAL_CTMC_Q_Q28,
            1_024,
            2_458,
            4_915,
            4_096,
            200,
            false,
        );

        assert!(
            fc.horizons[0].rupture_mean_q14 < 164,
            "1W deep calm rupture should remain < 1%, got {}",
            fc.horizons[0].rupture_mean_q14
        );

        for h in 0..NUM_FORECAST_HORIZONS {
            let pt = &fc.horizons[h];
            let simp_sum: i32 = pt.nominal_probs_q14.iter().map(|&v| v as i32).sum();
            assert_eq!(
                simp_sum, Q14_ONE,
                "nominal simplex sum must equal Q14_ONE at h={h}"
            );
            for &p in &pt.nominal_probs_q14 {
                assert!(
                    p >= 0 && p <= LAW1_MAX_PROB_Q14,
                    "Law 1 breach in nominal simplex"
                );
            }
            assert!(pt.rupture_mean_q14 <= LAW1_MAX_PROB_Q14);
            assert!(pt.rupture_hi_q14 <= LAW1_MAX_PROB_Q14);
            assert!(pt.elevated_mean_q14 <= LAW1_MAX_PROB_Q14);
            assert!(pt.rupture_lo_q14 <= pt.rupture_mean_q14);
            assert!(pt.rupture_mean_q14 <= pt.rupture_hi_q14);

            if h > 0 {
                assert!(
                    pt.rupture_std_q14 > fc.horizons[h - 1].rupture_std_q14,
                    "calm epistemic std must widen strictly with horizon: h={h} ({}) <= h-1 ({})",
                    pt.rupture_std_q14,
                    fc.horizons[h - 1].rupture_std_q14
                );
                assert!(
                    pt.structural_std_q14 > fc.horizons[h - 1].structural_std_q14,
                    "structural std must widen strictly with horizon"
                );
            }
        }
    }

    #[test]
    fn test_crisis_memory_persistence_and_ergodic_relaxation() {
        let p0_crisis = [492i16, 983, 2_621, 12_288];
        let with_mem = forecast_field_horizons(
            FieldId::EconomyMonetary,
            &p0_crisis,
            2_500,
            13_107,
            19_660,
            &CANONICAL_CTMC_Q_Q28,
            1_536,
            3_277,
            4_096,
            5_243,
            200,
            false,
        );
        let no_mem = forecast_field_horizons(
            FieldId::EconomyMonetary,
            &p0_crisis,
            2_500,
            0,
            8_192,
            &CANONICAL_CTMC_Q_Q28,
            1_536,
            3_277,
            4_096,
            5_243,
            200,
            false,
        );

        // Mori-Zwanzig memory sustains significantly elevated risk at 1Q and 1Y.
        assert!(
            with_mem.horizons[2].rupture_mean_q14 > no_mem.horizons[2].rupture_mean_q14 + 1_200,
            "1Q crisis risk must reflect active Mori-Zwanzig memory"
        );
        assert!(
            with_mem.horizons[3].rupture_mean_q14 > no_mem.horizons[3].rupture_mean_q14 + 1_000,
            "1Y crisis risk must reflect active Mori-Zwanzig memory"
        );

        // By 1000Y, transient crisis memory has dissipated ergodically.
        let diff_1000y =
            (with_mem.horizons[7].rupture_mean_q14 - no_mem.horizons[7].rupture_mean_q14).abs();
        assert!(
            diff_1000y <= 2,
            "1000Y forecast must relax ergodically independent of transient shock (diff={diff_1000y})"
        );
    }

    #[test]
    fn test_starvation_widens_all_horizon_cones_and_respects_law1() {
        let p0 = [12_000i16, 2_500, 1_300, 584];
        let observed = forecast_field_horizons(
            FieldId::GeopoliticsStatecraft,
            &p0,
            120,
            500,
            8_500,
            &CANONICAL_CTMC_Q_Q28,
            1_024,
            2_458,
            4_588,
            4_915,
            200,
            false,
        );
        let starved = forecast_field_horizons(
            FieldId::GeopoliticsStatecraft,
            &p0,
            2_200,
            500,
            8_500,
            &CANONICAL_CTMC_Q_Q28,
            1_024,
            2_458,
            4_588,
            4_915,
            200,
            true,
        );
        for h in 0..NUM_FORECAST_HORIZONS {
            assert!(
                starved.horizons[h].rupture_std_q14 > observed.horizons[h].rupture_std_q14,
                "starvation must widen epistemic std at horizon h={h}"
            );
            assert!(starved.horizons[h].rupture_hi_q14 <= LAW1_MAX_PROB_Q14);
        }
    }

    #[test]
    fn test_secular_priors_directional_sensitivity_and_pipeline_integration() {
        let p0_stress = [2_000i16, 3_000, 5_000, 6_384];

        // 1. Longer empirical pre-crisis lead time => longer Mori-Zwanzig memory => higher 1Y risk.
        let short_lead = forecast_field_horizons(
            FieldId::ClimateWaterFood,
            &p0_stress,
            1_000,
            10_000,
            16_500,
            &CANONICAL_CTMC_Q_Q28,
            512,
            2_458,
            4_096,
            4_096,
            200,
            false,
        );
        let long_lead = forecast_field_horizons(
            FieldId::ClimateWaterFood,
            &p0_stress,
            1_000,
            10_000,
            16_500,
            &CANONICAL_CTMC_Q_Q28,
            2_048,
            2_458,
            4_096,
            4_096,
            200,
            false,
        );
        assert!(long_lead.memory_tau_q14 > short_lead.memory_tau_q14);
        assert!(long_lead.horizons[3].rupture_mean_q14 > short_lead.horizons[3].rupture_mean_q14);

        // 2. Higher concentration HHI => higher fragility at 1Y and 100Y.
        let low_hhi = forecast_field_horizons(
            FieldId::AiSpace,
            &p0_stress,
            1_000,
            10_000,
            16_500,
            &CANONICAL_CTMC_Q_Q28,
            1_280,
            2_458,
            4_096,
            1_638,
            200,
            false,
        );
        let high_hhi = forecast_field_horizons(
            FieldId::AiSpace,
            &p0_stress,
            1_000,
            10_000,
            16_500,
            &CANONICAL_CTMC_Q_Q28,
            1_280,
            2_458,
            4_096,
            11_469,
            200,
            false,
        );
        assert!(high_hhi.horizons[3].rupture_mean_q14 > low_hhi.horizons[3].rupture_mean_q14);
        assert!(high_hhi.horizons[6].rupture_mean_q14 > low_hhi.horizons[6].rupture_mean_q14);

        // 3. Higher climate warming slope => higher secular 100Y/1000Y risk.
        let low_temp = forecast_field_horizons(
            FieldId::ClimateWaterFood,
            &p0_stress,
            1_000,
            1_000,
            9_000,
            &CANONICAL_CTMC_Q_Q28,
            1_280,
            2_458,
            4_096,
            4_096,
            80,
            false,
        );
        let high_temp = forecast_field_horizons(
            FieldId::ClimateWaterFood,
            &p0_stress,
            1_000,
            1_000,
            9_000,
            &CANONICAL_CTMC_Q_Q28,
            1_280,
            2_458,
            4_096,
            4_096,
            450,
            false,
        );
        assert!(high_temp.horizons[6].rupture_mean_q14 > low_temp.horizons[6].rupture_mean_q14);
        assert!(high_temp.horizons[7].rupture_mean_q14 > low_temp.horizons[7].rupture_mean_q14);

        // 4. End-to-end Brick 4 -> Brick 5 -> Brick 6A integration check.
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(&seed);
        let dyn_snap = dyn_eng.step(&seed, &HawkesInput::zero(1_700_604_800));
        let inf_snap = inf_eng.step_dynamics(&seed, &dyn_snap, Q14_ONE_I16);
        let mh = compute_multi_horizon_cones(&seed, &dyn_snap, &inf_snap);

        assert!(!mh.starved);
        for h in 0..NUM_FORECAST_HORIZONS {
            assert!(
                mh.planetary[h].any_axis_rupture_q14 >= mh.planetary[h].dominant_rupture_mean_q14
            );
            assert!(mh.planetary[h].any_axis_rupture_q14 <= LAW1_MAX_PROB_Q14);
            assert!(mh.planetary[h].dominant_rupture_hi_q14 <= LAW1_MAX_PROB_Q14);
        }
    }
}
