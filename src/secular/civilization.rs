//! Equation 22 (`CPC-KARDASHEV` + `LAW0-PRESERVE`): Pure-Integer 5-Node Gauss-Chebyshev
//! `T_0..T_4` Planetary Civilization Cones (`K(t) x C_LEO(t)`) & Law-0 Counterfactual
//! Preservation Calculus (`V_preserve`).
//!
//! Strictly grounded in verifiable physical and econometric models (zero ad-hoc thresholds,
//! zero commercial brand names, zero runtime floats):
//!
//! 1. **Wright's Law (1936) / Nagy et al. (2013) Orbital Launch Cost `C_LEO(t)`**:
//!    `C_LEO(t) = C_floor(xi) + (C_0 - C_floor(xi)) * (M_cum(t) / M_0)^(-b)`, where
//!    `C_0 = priors.c_leo_base_usd`, `b = -log2(1 - l)` with `l = priors.c_leo_learning_rate_q14`,
//!    evaluated via overflow-free exact logarithmic reformulation up to `1000Y`.
//! 2. **Smooth Off-World Industrial Redundancy `R_offworld(t)`**:
//!    Continuous Hill cost-viability `C_half^2 / (C_half^2 + C_LEO^2)` multiplied by Erlang-2
//!    multi-decadal infrastructure diffusion `(1 - exp(-t / tau_infra))^2`, capped at `0.85`
//!    to preserve correlated civilizational risk.
//! 3. **Sagan-Kardashev Energy Scale `K(t) = (log10(P) - 6) / 10`**:
//!    Anchored at `priors.kardashev_base_q14` (`0.7300`), modulated by bounded AI/compute
//!    productivity (`epoch_compute_doubling_months_q8`), Nordhaus DICE-style quadratic climate
//!    damage (`temp_slope_mk_per_decade`), supply-chain concentration (`concentration_hhi_q14`),
//!    acute crisis contraction from Eq. 26, and the terrestrial waste-heat thermodynamic limit
//!    (`K_earth_cap ~ 0.98`, lifted continuously only by off-world solar collection).
//! 4. **Incremental `Q1.28` Survival Integration & Law-0 `V_preserve`**:
//!    Integrates acute Eq. 26 hazard and secular climate/crisis hazard across `1Y..1000Y`,
//!    preserving strict Law-1 caps (`<= 94.995%`) with nonzero honest epistemic uncertainty at
//!    every horizon. Evaluates counterfactual preservation gain `law0_v_preserve_q14` from
//!    Brick 4 `Pearl do(Damper)` interventions (`0` continuously in calm, strictly positive in
//!    acute crisis) and `offworld_v_preserve_q14` against a strictly single-planet baseline.

use crate::dynamics::DynamicsSnapshot;
use crate::inference::regime::LAW1_MAX_PROB_Q14;
use crate::math::fixed::{
    CHEB_XI_Q14, Q14_ONE, Q28_ONE, chebyshev_t4_moments_q14, exp_neg_q14, exp_neg_q28, isqrt_u64,
    ln_q14, log2_q14, round_shift14_i64,
};
use crate::ontology::taxonomy::NUM_FIELDS;
use crate::secular::horizons::{MultiHorizonSnapshot, exp_signed_q14};
use crate::seed::RadiantSeed;

/// Canonical count of centennial/millennial civilizational forecast horizons.
pub const NUM_CIVILIZATION_HORIZONS: usize = 6;

/// Civilizational forecast horizons in years (`1Y .. 1000Y`).
pub const CIVILIZATION_HORIZON_YEARS: [u16; NUM_CIVILIZATION_HORIZONS] = [1, 5, 20, 50, 100, 1_000];

/// Discounted Law-0 multi-horizon survival weights (`sum == 16_384 == Q14_ONE`).
pub const LAW0_HORIZON_WEIGHTS_Q14: [i64; NUM_CIVILIZATION_HORIZONS] =
    [4_096, 3_604, 2_949, 2_458, 1_966, 1_311];

/// Incremental midpoint substeps per horizon interval `[h_{k-1}, h_k]` for exact `Q1.28`
/// cumulative hazard integration.
const HAZARD_SUBSTEPS: [u32; NUM_CIVILIZATION_HORIZONS] = [1, 1, 2, 2, 2, 4];

/// Quiet-regime baseline thresholds below which counterfactual `do(Damper)` yields zero
/// spurious preservation gain (continuous zero in calm, smooth activation under stress).
const CALM_RHO_FLOOR_Q14: i32 = 10_322; // 0.630
const CALM_STRESS_FLOOR_Q14: i32 = 1_638; // 0.100
const CALM_ACUTE_RUP_FLOOR_Q14: i32 = 1_147; // 7.00% stationary background

/// Maximum implementation-efficiency cap on counterfactual Pearl damper mitigation (`75%`),
/// enforcing epistemic humility against Goodhart / execution friction.
const MAX_DAMPER_MITIGATION_Q14: i32 = 12_288;

/// Symmetric round-to-nearest `v / 2^14` from `i128` to `i64` (prevents `i32` saturation on
/// `Q1.28` annual hazard accumulators).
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

/// Instantaneous physical state evaluated at `t_half_yr == 2 * t_yr` for one Gauss-Chebyshev node.
#[derive(Clone, Copy)]
struct InstantNodeState {
    c_leo_q14: i64,
    r_offworld_q14: i32,
    clim_damage_q14: i32,
}

/// Internal parameter bundle extracted from `EmpiricalPriors` for clean counterfactual reuse.
#[derive(Clone, Copy)]
struct SecularParams {
    kardashev_base_q14: i32,
    c_leo_base_usd: u32,
    c_leo_lr_q14: i16,
    compute_dbl_months_q8: u16,
    temp_slope_mk: i32,
    mean_annual_crisis_q14: i32,
    mean_hhi_q14: i32,
}

impl SecularParams {
    fn from_seed(seed: &RadiantSeed) -> Self {
        let p = &seed.priors;
        let mean_annual_crisis_q14 = p
            .annual_crisis_rate_q14
            .iter()
            .map(|&v| (v as i32).clamp(0, Q14_ONE))
            .sum::<i32>()
            / (NUM_FIELDS as i32);
        let mean_hhi_q14 = p
            .concentration_hhi_q14
            .iter()
            .map(|&v| (v as i32).clamp(0, Q14_ONE))
            .sum::<i32>()
            / (NUM_FIELDS as i32);
        Self {
            kardashev_base_q14: p.kardashev_base_q14.clamp(8_192, 24_576),
            c_leo_base_usd: p.c_leo_base_usd,
            c_leo_lr_q14: p.c_leo_learning_rate_q14,
            compute_dbl_months_q8: p.epoch_compute_doubling_months_q8,
            temp_slope_mk: p.temp_slope_mk_per_decade,
            mean_annual_crisis_q14,
            mean_hhi_q14,
        }
    }
}

/// Evaluates instantaneous `C_LEO(t)`, `R_offworld(t)`, and DICE quadratic climate damage `D(dT)`
/// at exact half-year timestamp `t_half_yr == 2 * t_yr`.
#[allow(clippy::too_many_arguments)]
fn eval_instant_state(
    t_half_yr: u64,
    b_wright_q14: i64,
    g_launch_q14: i64,
    c_base_usd: i64,
    c_floor_q14: i64,
    tau_infra_q14: u64,
    temp_slope_mk: i32,
    enable_offworld: bool,
) -> InstantNodeState {
    let q14 = Q14_ONE as i64;

    // 1. Wright's Law cumulative mass ratio:
    //    ln(M_cum(t) / M_0) = g*t + ln(exp(-g*t) + (1 - exp(-g*t)) / (g * tau_M)), tau_M = 5 yr.
    let gt_q14 = ((g_launch_q14 * (t_half_yr as i64)) + 1) >> 1;
    let e_mgt_q14 = exp_neg_q14(gt_q14.clamp(0, 10 * q14) as u32) as i64;
    let g_tau_q14 = (g_launch_q14 * 5).max(1_638);
    let term_q14 = e_mgt_q14 + (((q14 - e_mgt_q14) * q14 + (g_tau_q14 >> 1)) / g_tau_q14);
    let ln_term = ln_q14(term_q14.clamp(1, u32::MAX as i64) as u32) as i64;
    let ln_ratio_q14 = (gt_q14 + ln_term).max(0);
    let wright_arg_q14 = round_shift14_to_i64((b_wright_q14 as i128) * (ln_ratio_q14 as i128));
    let w_factor_q14 = exp_neg_q14(wright_arg_q14.clamp(0, 10 * q14) as u32) as i64;

    let c_base_q14 = c_base_usd << 14;
    let c_delta =
        round_shift14_to_i64(((c_base_q14 - c_floor_q14) as i128) * (w_factor_q14 as i128));
    let c_leo_q14 = (c_floor_q14 + c_delta).clamp(20 << 14, c_base_q14);

    // 2. Smooth Hill cost-viability x Erlang-2 infrastructure diffusion.
    let r_offworld_q14 = if enable_offworld {
        let ch_q14: u128 = 120_u128 << 14; // $120/kg half-saturation viability point
        let c_q14: u128 = c_leo_q14.max(1) as u128;
        let ch2 = ch_q14 * ch_q14;
        let c2 = c_q14 * c_q14;
        let denom = ch2 + c2;
        let s_cost_q14 = ((ch2 * (Q14_ONE as u128) + (denom >> 1)) / denom) as i64;

        // t / tau_infra in Q1.14 = ((t_half_yr << 27) + tau_infra/2) / tau_infra.
        let arg_infra = ((((t_half_yr as u128) << 27) + ((tau_infra_q14 as u128) >> 1))
            / (tau_infra_q14 as u128))
            .min((10 * Q14_ONE) as u128) as u32;
        let one_minus = (Q14_ONE - exp_neg_q14(arg_infra)) as i64;
        let s_infra_q14 = round_shift14_i64(one_minus * one_minus) as i64;

        // Capped at 0.85 (13_926) because correlated civilizational risks persist across habitats.
        let prod = round_shift14_i64(s_cost_q14 * s_infra_q14) as i64;
        round_shift14_i64(prod * 13_926).clamp(0, 13_926)
    } else {
        0
    };

    // 3. Cumulative effective warming dT(t) & DICE-style quadratic climate damage fraction.
    let arg_t =
        ((t_half_yr.saturating_mul(Q14_ONE as u64) + 150) / 300).min((10 * Q14_ONE) as u64) as u32;
    let t_prog_q14 = (Q14_ONE - exp_neg_q14(arg_t)) as i64;
    let slope_pos = temp_slope_mk.clamp(0, 800) as i64;
    let dt_max_q14 = (slope_pos * 15 * q14 + 500) / 1_000;
    let dt_q14 = round_shift14_i64(dt_max_q14 * t_prog_q14) as i64;
    let dt2_q14 = round_shift14_i64(dt_q14 * dt_q14) as i64;
    let psi_dt2_q14 = round_shift14_i64(dt2_q14 * 246) as i64; // psi = 0.015 / degC^2
    let clim_damage_q14 = ((psi_dt2_q14 * q14 + ((q14 + psi_dt2_q14) >> 1)) / (q14 + psi_dt2_q14))
        .clamp(0, q14) as i32;

    InstantNodeState {
        c_leo_q14,
        r_offworld_q14,
        clim_damage_q14,
    }
}

/// Output tuple evaluated at one horizon along a single Gauss-Chebyshev trajectory node.
#[derive(Clone, Copy, Default)]
struct NodeHorizonPoint {
    k_q14: i32,
    c_leo_usd: i32,
    r_offworld_q14: i32,
    surv_raw_q14: i32,
}

/// Propagates one Gauss-Chebyshev node `xi_q14` incrementally across all 6 civilizational horizons.
#[allow(clippy::too_many_arguments)]
fn eval_node_chain(
    xi_q14: i32,
    rho_q14: i32,
    mean_stress_q14: i32,
    acute_rup_q14: i32,
    starved: bool,
    params: &SecularParams,
    enable_offworld: bool,
) -> [NodeHorizonPoint; NUM_CIVILIZATION_HORIZONS] {
    let q14 = Q14_ONE as i64;

    // Starvation widens node perturbation by +20% to propagate honest epistemic uncertainty.
    let xi_eff = round_shift14_i64((xi_q14 as i64) * if starved { 19_661 } else { q14 })
        .clamp(-19_660, 19_660);

    // Bounded concave AI/compute productivity factor anchored at 6.0 months doubling (1536 Q8).
    let dbl = (params.compute_dbl_months_q8 as i64).clamp(256, 6_144);
    let ratio_ai_q14 = (1_536 * q14 + (dbl >> 1)) / dbl;
    let tech_fac_q14 =
        (12_288 + round_shift14_i64(ratio_ai_q14 * 4_096)).clamp(13_107, 22_118) as i64;

    // Exact Wright learning exponent b = -log2(1 - l) in Q1.14 (l clamped to 5%..50%).
    let l_clamped = (params.c_leo_lr_q14 as i32).clamp(819, 8_192);
    let b_wright_q14 = (-log2_q14((Q14_ONE - l_clamped) as u32)).max(1_200) as i64;

    // Annual orbital launch mass growth rate g_launch(xi, tech, stress, HHI).
    let xi_launch_scale = exp_signed_q14(round_shift14_i64((xi_eff as i64) * 9_011)) as i64;
    let stress_pos = mean_stress_q14.clamp(0, Q14_ONE) as i64;
    let stress_drag = (q14 - round_shift14_i64(stress_pos * 6_554) as i64).max(6_554);
    let hhi_drag =
        (q14 - round_shift14_i64((params.mean_hhi_q14 as i64) * 3_277) as i64).max(11_469);
    let g1 = round_shift14_i64(2_949 * xi_launch_scale) as i64;
    let g2 = round_shift14_i64(g1 * tech_fac_q14) as i64;
    let g3 = round_shift14_i64(g2 * stress_drag) as i64;
    let g_launch_q14 = (round_shift14_i64(g3 * hhi_drag) as i64).max(492);

    // Smooth thermodynamic + operational launch cost floor C_floor(xi).
    let c_base_usd = (params.c_leo_base_usd as i64).clamp(100, 50_000);
    let c_floor_q14: i64 = if enable_offworld {
        let floor_exp_arg = round_shift14_i64((q14 - (xi_eff as i64)) * 18_350);
        let half_scale = exp_signed_q14(floor_exp_arg >> 1) as i64;
        let floor_scale = round_shift14_i64(half_scale * half_scale) as i64;
        (35 * floor_scale).clamp(25 << 14, c_base_usd << 14)
    } else {
        c_base_usd.min(800) << 14
    };

    // Multi-decadal orbital infrastructure deployment time constant tau_infra(xi, stress).
    let tau_scale = exp_signed_q14(-round_shift14_i64((xi_eff as i64) * 6_554)) as i64;
    let stress_slow = q14 + (stress_pos >> 1);
    let t1 = round_shift14_i64(55 * q14 * tau_scale) as i64;
    let tau_infra_q14 = (round_shift14_i64(t1 * stress_slow) as i64).max(20 * q14) as u64;

    // Acute catastrophic hazard rate in Q1.28/yr (high precision, zero quantization drift).
    let rho_ex = (rho_q14 - 13_926).max(0) as i64;
    let acute_pos = acute_rup_q14.clamp(0, Q14_ONE) as i64;
    let hhi_risk_amp = q14 + ((params.mean_hhi_q14 as i64) >> 1);
    let h_acute_base_q28 = acute_pos * 573 + rho_ex * 492;
    let h_acute_yr_q28 = round_shift14_to_i64((h_acute_base_q28 as i128) * (hhi_risk_amp as i128));

    // Secular background bottleneck hazard rate in Q1.28/yr anchored in empirical crisis rate.
    let h_crisis_bg_q28 = (((params.mean_annual_crisis_q14 as i64) << 14) + 37) / 75;
    let xi_haz_scale = exp_signed_q14(-round_shift14_i64((xi_eff as i64) * 11_469)) as i64;

    // Precomputed Kardashev base growth factor (Sagan 1973 ~2.2%/yr primary power baseline).
    let k0 = params.kardashev_base_q14 as i64;
    let xi_k_scale = exp_signed_q14(round_shift14_i64((xi_eff as i64) * 7_373)) as i64;
    let k_rate_pre =
        round_shift14_i64((round_shift14_i64(1_556 * xi_k_scale) as i64) * tech_fac_q14) as i64;

    let mut cum_haz_sec_q28: i64 = 0;
    let mut t_prev: u32 = 0;
    let mut out = [NodeHorizonPoint::default(); NUM_CIVILIZATION_HORIZONS];

    for (h_idx, &h_yr_u16) in CIVILIZATION_HORIZON_YEARS.iter().enumerate() {
        let h_yr = h_yr_u16 as u32;
        let n_sub = HAZARD_SUBSTEPS[h_idx];
        let dt_total = h_yr.saturating_sub(t_prev);
        for s in 0..n_sub {
            let a = t_prev + (dt_total * s) / n_sub;
            let b = t_prev + (dt_total * (s + 1)) / n_sub;
            let dt = b.saturating_sub(a) as i64;
            if dt <= 0 {
                continue;
            }
            let mid = eval_instant_state(
                (a as u64) + (b as u64),
                b_wright_q14,
                g_launch_q14,
                c_base_usd,
                c_floor_q14,
                tau_infra_q14,
                params.temp_slope_mk,
                enable_offworld,
            );
            let h_clim_q28 = (mid.clim_damage_q14 as i64) * 98;
            let h_bg_q28 = round_shift14_to_i64(
                ((h_crisis_bg_q28 + h_clim_q28) as i128) * (hhi_risk_amp as i128),
            );
            let h_sec_yr_q28 =
                round_shift14_to_i64((h_bg_q28 as i128) * (xi_haz_scale as i128)).max(25_000);

            // Off-world single-point-of-failure shielding (up to 0.65 * 0.85 = 55.25% max).
            let shield_q14 = q14 - round_shift14_i64((mid.r_offworld_q14 as i64) * 10_650) as i64;
            let step_haz_q28 = round_shift14_to_i64((h_sec_yr_q28 as i128) * (shield_q14 as i128))
                .saturating_mul(dt);
            cum_haz_sec_q28 = cum_haz_sec_q28
                .saturating_add(step_haz_q28)
                .min(20 * Q28_ONE);
        }

        let end = eval_instant_state(
            2 * (h_yr as u64),
            b_wright_q14,
            g_launch_q14,
            c_base_usd,
            c_floor_q14,
            tau_infra_q14,
            params.temp_slope_mk,
            enable_offworld,
        );
        let c_leo_usd = round_shift14_to_i64(end.c_leo_q14 as i128).clamp(20, c_base_usd) as i32;

        // Sagan-Kardashev K(h_yr) with terrestrial waste-heat cap (0.980 = 16_056) lifted by R_ow.
        let drag_total = round_shift14_i64((q14 - (end.clim_damage_q14 as i64)) * hhi_drag) as i64;
        let k_rate_100y = (round_shift14_i64(k_rate_pre * drag_total) as i64).max(180);
        let k_raw_add = (k_rate_100y * (h_yr as i64) + 50) / 100;
        let k_cap = 16_056 + round_shift14_i64((end.r_offworld_q14 as i64) * 9_011) as i64;
        let span = (k_cap - k0).max(1_024);
        let sat_arg = ((k_raw_add * q14 + (span >> 1)) / span).clamp(0, 10 * q14) as u32;
        let k_gross = k0 + round_shift14_i64(span * (q14 - exp_neg_q14(sat_arg) as i64)) as i64;

        // Acute crisis primary-energy contraction envelope (peaks ~2..10Y, recovers ~25Y).
        let shock_amp = round_shift14_i64(acute_pos * 246) as i64;
        let onset_arg = (((h_yr as i64) * q14) / 2).clamp(0, 10 * q14) as u32;
        let decay_arg = (((h_yr as i64) * q14 + 12) / 25).clamp(0, 10 * q14) as u32;
        let shock_onset = (q14 - exp_neg_q14(onset_arg) as i64).max(0);
        let shock_env = exp_neg_q14(decay_arg) as i64;
        let k_shock =
            round_shift14_i64((round_shift14_i64(shock_amp * shock_onset) as i64) * shock_env)
                as i64;
        let k_q14 = (k_gross - k_shock).max(8_192) as i32;

        // Unclamped raw survival probability in Q1.14 for exact Gauss-Chebyshev moments.
        let acute_arg = (((h_yr as i64) * q14 + 5) / 10).clamp(0, 10 * q14) as u32;
        let acute_eff_q14 = 10 * (q14 - exp_neg_q14(acute_arg) as i64);
        let haz_acute_q28 =
            round_shift14_to_i64((h_acute_yr_q28 as i128) * (acute_eff_q14 as i128));
        let tot_haz_q28 = haz_acute_q28
            .saturating_add(cum_haz_sec_q28)
            .clamp(0, 20 * Q28_ONE) as u64;
        let surv_raw_q14 = round_shift14_i64(exp_neg_q28(tot_haz_q28)).clamp(0, Q14_ONE);

        out[h_idx] = NodeHorizonPoint {
            k_q14,
            c_leo_usd,
            r_offworld_q14: end.r_offworld_q14,
            surv_raw_q14,
        };
        t_prev = h_yr;
    }

    out
}

/// Civilization forecast cone at a single secular horizon (`1Y .. 1000Y`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CivilizationHorizonCone {
    pub horizon_yr: u16,
    /// Sagan-Kardashev energy index `K(t) = (log10(P) - 6) / 10` in `Q1.14` (`0.730 = 11_960`).
    pub kardashev_mean_q14: i32,
    pub kardashev_std_q14: i16,
    pub kardashev_lo_q14: i32,
    pub kardashev_hi_q14: i32,
    /// Wright's Law orbital launch cost `C_LEO` (`$/kg`) mean and Chebyshev `[lo, hi]` cone.
    pub c_leo_mean_usd: u32,
    pub c_leo_lo_usd: u32,
    pub c_leo_hi_usd: u32,
    /// Smooth off-world industrial & solar infrastructure redundancy (`Q1.14`, `0..=13_926`).
    pub offworld_redundancy_q14: i16,
    /// Civilizational bottleneck survival probability mean/std/cone (`Q1.14`, `<= LAW1_MAX_PROB_Q14`).
    pub survival_mean_q14: i16,
    pub survival_std_q14: i16,
    pub survival_lo_q14: i16,
    pub survival_hi_q14: i16,
}

/// Internal bundle retaining raw pre-Law-1 survival means for unbiased `V_preserve` differences.
struct BuiltCivilizationCones {
    horizons: [CivilizationHorizonCone; NUM_CIVILIZATION_HORIZONS],
    raw_survival_means_q14: [i32; NUM_CIVILIZATION_HORIZONS],
}

fn build_civilization_cones(
    params: &SecularParams,
    rho_q14: i32,
    mean_stress_q14: i32,
    acute_rup_q14: i32,
    acute_epistemic_std_q14: i32,
    starved: bool,
    enable_offworld: bool,
) -> BuiltCivilizationCones {
    let mut chains = [[NodeHorizonPoint::default(); NUM_CIVILIZATION_HORIZONS]; 5];
    for m in 0..5 {
        chains[m] = eval_node_chain(
            CHEB_XI_Q14[m],
            rho_q14,
            mean_stress_q14,
            acute_rup_q14,
            starved,
            params,
            enable_offworld,
        );
    }

    let mut raw_survival_means_q14 = [0i32; NUM_CIVILIZATION_HORIZONS];
    let init_part = round_shift14_i64(
        (acute_epistemic_std_q14.clamp(0, Q14_ONE) as i64) * if starved { 4_915 } else { 2_458 },
    ) as u64;
    let min_std_q14: i32 = if starved { 492 } else { 82 }; // 3.0% starved, 0.5% calm floor

    let horizons = core::array::from_fn(|h| {
        let mut ks = [0i32; 5];
        let mut cs = [0i32; 5];
        let mut rs = [0i32; 5];
        let mut svs = [0i32; 5];
        for m in 0..5 {
            ks[m] = chains[m][h].k_q14;
            cs[m] = chains[m][h].c_leo_usd;
            rs[m] = chains[m][h].r_offworld_q14;
            svs[m] = chains[m][h].surv_raw_q14;
        }

        let (km, k_std, klo, khi) = chebyshev_t4_moments_q14(&ks);
        let (cm, _, clo, chi) = chebyshev_t4_moments_q14(&cs);
        let (rm, _, _, _) = chebyshev_t4_moments_q14(&rs);
        let (sm_raw, s_std_cheb, slo_raw, shi_raw) = chebyshev_t4_moments_q14(&svs);

        raw_survival_means_q14[h] = sm_raw.clamp(0, Q14_ONE);

        // Combine Gauss-Chebyshev model spread with propagated acute epistemic uncertainty.
        let cheb_u = s_std_cheb.max(0) as u64;
        let s_std = (isqrt_u64(
            cheb_u
                .saturating_mul(cheb_u)
                .saturating_add(init_part.saturating_mul(init_part)),
        ) as i32)
            .max(min_std_q14)
            .min(LAW1_MAX_PROB_Q14 as i32);

        let cap = LAW1_MAX_PROB_Q14 as i32;
        let sm = sm_raw.clamp(0, cap);
        let slo = slo_raw.min(sm - s_std).clamp(0, sm);
        let shi = shi_raw.max(sm + s_std).clamp(sm, cap);

        CivilizationHorizonCone {
            horizon_yr: CIVILIZATION_HORIZON_YEARS[h],
            kardashev_mean_q14: km,
            kardashev_std_q14: k_std.clamp(0, i16::MAX as i32) as i16,
            kardashev_lo_q14: klo,
            kardashev_hi_q14: khi,
            c_leo_mean_usd: cm.max(0) as u32,
            c_leo_lo_usd: clo.max(0) as u32,
            c_leo_hi_usd: chi.max(0) as u32,
            offworld_redundancy_q14: rm.clamp(0, 13_926) as i16,
            survival_mean_q14: sm as i16,
            survival_std_q14: s_std as i16,
            survival_lo_q14: slo as i16,
            survival_hi_q14: shi as i16,
        }
    });

    BuiltCivilizationCones {
        horizons,
        raw_survival_means_q14,
    }
}

/// Complete Eq. 22 planetary civilization & Law-0 preservation calculus snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CivilizationSnapshot {
    pub horizons: [CivilizationHorizonCone; NUM_CIVILIZATION_HORIZONS],
    /// Counterfactual Law-0 preservation gain `V_preserve(t, do(Damper))` in `Q1.14`
    /// (`0` continuously in deep calm, strictly positive during mitigated systemic crisis).
    pub law0_v_preserve_q14: i16,
    /// Multi-planetary orbital redundancy survival uplift vs single-planet baseline (`Q1.14`).
    pub offworld_v_preserve_q14: i16,
    /// Canonical node ID (`0..80`) of the top Brick 4 Pearl damper evaluated for `V_preserve`.
    pub top_damper_var_id: Option<u16>,
    /// True when upstream inference is in sensor-starvation abstention.
    pub starved: bool,
}

/// Computes the Eq. 22 Gauss-Chebyshev `T_0..T_4` civilizational cones (`1Y .. 1000Y`) and
/// Law-0 counterfactual preservation values directly from `RadiantSeed`, Brick 4 `DynamicsSnapshot`,
/// and Brick 6A `MultiHorizonSnapshot`.
pub fn compute_civilization_cones(
    seed: &RadiantSeed,
    dynamics: &DynamicsSnapshot,
    horizons_mh: &MultiHorizonSnapshot,
) -> CivilizationSnapshot {
    let params = SecularParams::from_seed(seed);
    let mean_stress_q14: i32 = dynamics
        .hawkes
        .stress_q14
        .iter()
        .map(|&s| (s as i32).clamp(0, Q14_ONE))
        .sum::<i32>()
        / (NUM_FIELDS as i32);
    let rho_q14 = dynamics.hawkes.rho_eff_q14;
    let acute_rup_q14 = horizons_mh.acute_rupture_index_q14 as i32;
    let acute_std_q14 = horizons_mh.acute_epistemic_std_q14 as i32;
    let starved = horizons_mh.starved;

    let base = build_civilization_cones(
        &params,
        rho_q14,
        mean_stress_q14,
        acute_rup_q14,
        acute_std_q14,
        starved,
        true,
    );

    // Counterfactual 1: Law-0 Pearl do(Damper) preservation value (strictly passive calculus).
    // Mitigates only excess crisis stress/supercriticality/rupture above quiet baseline so
    // deep calm yields exact continuous 0 without discontinuous thresholds.
    let (law0_v_preserve_q14, top_damper_var_id) = if let Some(top_cf) = dynamics.dampers.first() {
        let frac = (top_cf.mitigation_ratio_q14 as i32).clamp(0, MAX_DAMPER_MITIGATION_Q14);
        let rho_excess = (rho_q14 - CALM_RHO_FLOOR_Q14).max(0);
        let stress_excess = (mean_stress_q14 - CALM_STRESS_FLOOR_Q14).max(0);
        let acute_excess = (acute_rup_q14 - CALM_ACUTE_RUP_FLOOR_Q14).max(0);

        if frac > 0 && (rho_excess > 0 || stress_excess > 0 || acute_excess > 0) {
            let rho_d = rho_q14 - round_shift14_i64((rho_excess as i64) * (frac as i64));
            let stress_d =
                mean_stress_q14 - round_shift14_i64((stress_excess as i64) * (frac as i64));
            let acute_d = acute_rup_q14 - round_shift14_i64((acute_excess as i64) * (frac as i64));

            let damped = build_civilization_cones(
                &params,
                rho_d,
                stress_d,
                acute_d,
                acute_std_q14,
                starved,
                true,
            );
            let mut v: i64 = 0;
            for i in 0..NUM_CIVILIZATION_HORIZONS {
                let d_s = (damped.raw_survival_means_q14[i] - base.raw_survival_means_q14[i]).max(0)
                    as i64;
                v += round_shift14_i64(LAW0_HORIZON_WEIGHTS_Q14[i] * d_s) as i64;
            }
            (
                v.clamp(0, LAW1_MAX_PROB_Q14 as i64) as i16,
                Some(top_cf.damper_var_id),
            )
        } else {
            (0, None)
        }
    } else {
        (0, None)
    };

    // Counterfactual 2: Off-world redundancy survival uplift vs single-planet baseline.
    let single_planet = build_civilization_cones(
        &params,
        rho_q14,
        mean_stress_q14,
        acute_rup_q14,
        acute_std_q14,
        starved,
        false,
    );
    let mut v_ow: i64 = 0;
    for i in 0..NUM_CIVILIZATION_HORIZONS {
        let d_s = (base.raw_survival_means_q14[i] - single_planet.raw_survival_means_q14[i]).max(0)
            as i64;
        v_ow += round_shift14_i64(LAW0_HORIZON_WEIGHTS_Q14[i] * d_s) as i64;
    }

    CivilizationSnapshot {
        horizons: base.horizons,
        law0_v_preserve_q14,
        offworld_v_preserve_q14: v_ow.clamp(0, LAW1_MAX_PROB_Q14 as i64) as i16,
        top_damper_var_id,
        starved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{DamperIntervention, DynamicsEngine, HawkesInput};
    use crate::inference::InferenceEngine;
    use crate::math::fixed::Q14_ONE_I16;
    use crate::ontology::taxonomy::FieldId;
    use crate::secular::horizons::compute_multi_horizon_cones;

    fn eval_node_chain_f64(
        xi: f64,
        rho: f64,
        mean_stress: f64,
        acute_rup: f64,
        starved: bool,
        params: &SecularParams,
        enable_offworld: bool,
    ) -> [(f64, f64, f64, f64); NUM_CIVILIZATION_HORIZONS] {
        let q14 = Q14_ONE as f64;
        let xi_eff = (xi * if starved { 19_661.0 / q14 } else { 1.0 })
            .clamp(-19_660.0 / q14, 19_660.0 / q14);
        let dbl = (params.compute_dbl_months_q8 as f64).clamp(256.0, 6_144.0) / 256.0;
        let tech_fac = (0.75 + 0.25 * (6.0 / dbl)).clamp(13_107.0 / q14, 22_118.0 / q14);
        let l = ((params.c_leo_lr_q14 as f64) / q14).clamp(819.0 / q14, 0.50);
        let b_wright = (-(1.0 - l).log2()).max(1_200.0 / q14);
        let mean_hhi = (params.mean_hhi_q14 as f64) / q14;
        let stress_drag = (1.0 - (6_554.0 / q14) * mean_stress.clamp(0.0, 1.0)).max(6_554.0 / q14);
        let hhi_drag = (1.0 - (3_277.0 / q14) * mean_hhi).max(11_469.0 / q14);
        let g_launch = ((2_949.0 / q14)
            * ((9_011.0 / q14) * xi_eff).exp()
            * tech_fac
            * stress_drag
            * hhi_drag)
            .max(492.0 / q14);
        let c_base = (params.c_leo_base_usd as f64).clamp(100.0, 50_000.0);
        let c_floor = if enable_offworld {
            let hs = (0.5 * (18_350.0 / q14) * (1.0 - xi_eff)).exp();
            (35.0 * hs * hs).clamp(25.0, c_base)
        } else {
            c_base.min(800.0)
        };
        let tau_infra =
            (55.0 * (-(6_554.0 / q14) * xi_eff).exp() * (1.0 + 0.5 * mean_stress.clamp(0.0, 1.0)))
                .max(20.0);

        let eval_inst = |t_yr: f64| -> (f64, f64, f64) {
            let gt = g_launch * t_yr;
            let e_mgt = (-gt.min(10.0)).exp();
            let g_tau = (g_launch * 5.0).max(1_638.0 / q14);
            let term = e_mgt + (1.0 - e_mgt) / g_tau;
            let ln_ratio = (gt + term.max(1e-6).ln()).max(0.0);
            let w_fac = (-(b_wright * ln_ratio).min(10.0)).exp();
            let c_leo = (c_floor + (c_base - c_floor) * w_fac).clamp(20.0, c_base);
            let r_ow = if enable_offworld {
                let s_cost = (120.0 * 120.0) / (120.0 * 120.0 + c_leo * c_leo);
                let s_infra = (1.0 - (-(t_yr / tau_infra).min(10.0)).exp()).powi(2);
                s_cost * s_infra * (13_926.0 / q14)
            } else {
                0.0
            };
            let t_prog = 1.0 - (-(t_yr / 150.0).min(10.0)).exp();
            let dt = ((params.temp_slope_mk.clamp(0, 800) as f64) * 15.0 / 1_000.0) * t_prog;
            let psi_dt2 = (246.0 / q14) * dt * dt;
            let clim_dmg = psi_dt2 / (1.0 + psi_dt2);
            (c_leo, r_ow, clim_dmg)
        };

        let hhi_amp = 1.0 + 0.5 * mean_hhi;
        let h_acute_yr = ((573.0 / q14) * acute_rup.clamp(0.0, 1.0)
            + (492.0 / q14) * (rho - 13_926.0 / q14).max(0.0))
            * hhi_amp;
        let h_crisis_bg = ((params.mean_annual_crisis_q14 as f64) / q14) / 75.0;
        let xi_haz = (-(11_469.0 / q14) * xi_eff).exp();
        let k0 = (params.kardashev_base_q14 as f64) / q14;
        let k_rate_pre = (1_556.0 / q14) * ((7_373.0 / q14) * xi_eff).exp() * tech_fac;

        let mut cum_haz = 0.0_f64;
        let mut t_prev = 0u32;
        let mut out = [(0.0, 0.0, 0.0, 0.0); NUM_CIVILIZATION_HORIZONS];

        for (h_idx, &h_yr_u16) in CIVILIZATION_HORIZON_YEARS.iter().enumerate() {
            let h_yr = h_yr_u16 as u32;
            let n_sub = HAZARD_SUBSTEPS[h_idx];
            let dt_total = h_yr - t_prev;
            for s in 0..n_sub {
                let a = t_prev + (dt_total * s) / n_sub;
                let b = t_prev + (dt_total * (s + 1)) / n_sub;
                let dt = (b - a) as f64;
                if dt <= 0.0 {
                    continue;
                }
                let (_, r_mid, clim_mid) = eval_inst(0.5 * ((a + b) as f64));
                let h_clim = clim_mid * (98.0 / q14);
                let h_sec_yr =
                    ((h_crisis_bg + h_clim) * hhi_amp * xi_haz).max(25_000.0 / (Q28_ONE as f64));
                let shield = 1.0 - (10_650.0 / q14) * r_mid;
                cum_haz += h_sec_yr * shield * dt;
            }
            let (c_leo, r_ow, clim_end) = eval_inst(h_yr as f64);
            let k_rate_100y = (k_rate_pre * (1.0 - clim_end) * hhi_drag).max(180.0 / q14);
            let k_raw_add = k_rate_100y * (h_yr as f64) / 100.0;
            let k_cap = (16_056.0 / q14) + r_ow * (9_011.0 / q14);
            let span = (k_cap - k0).max(1_024.0 / q14);
            let k_gross = k0 + span * (1.0 - (-(k_raw_add / span).min(10.0)).exp());
            let k_shock = (246.0 / q14)
                * acute_rup.clamp(0.0, 1.0)
                * (1.0 - (-((h_yr as f64) / 2.0).min(10.0)).exp())
                * (-((h_yr as f64) / 25.0).min(10.0)).exp();
            let k_val = (k_gross - k_shock).max(0.5);
            let haz_acute = h_acute_yr * 10.0 * (1.0 - (-((h_yr as f64) / 10.0).min(10.0)).exp());
            let surv_raw = (-(haz_acute + cum_haz).min(20.0)).exp();
            out[h_idx] = (k_val, c_leo, r_ow, surv_raw);
            t_prev = h_yr;
        }
        out
    }

    #[test]
    fn test_eq22_pure_integer_parity_vs_f64() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let params = SecularParams::from_seed(&seed);
        let q14 = Q14_ONE as f64;

        let regimes = [
            (8_470, 328, 300, false),
            (19_333, 12_288, 10_500, false),
            (8_470, 328, 800, true),
        ];

        let (mut max_k, mut max_r, mut max_s, mut max_c) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (rho, stress, arup, stv) in regimes {
            for &xi_q in &CHEB_XI_Q14 {
                let ci = eval_node_chain(xi_q, rho, stress, arup, stv, &params, true);
                let cf = eval_node_chain_f64(
                    (xi_q as f64) / q14,
                    (rho as f64) / q14,
                    (stress as f64) / q14,
                    (arup as f64) / q14,
                    stv,
                    &params,
                    true,
                );
                for h in 0..NUM_CIVILIZATION_HORIZONS {
                    max_k = max_k.max((ci[h].k_q14 as f64 - cf[h].0 * q14).abs());
                    max_c = max_c.max((ci[h].c_leo_usd as f64 - cf[h].1).abs());
                    max_r = max_r.max((ci[h].r_offworld_q14 as f64 - cf[h].2 * q14).abs());
                    max_s = max_s.max((ci[h].surv_raw_q14 as f64 - cf[h].3 * q14).abs());
                }
            }
        }
        assert!(max_k <= 2.5, "K(t) parity error too high: {max_k:.3} LSB");
        assert!(
            max_s <= 2.5,
            "Survival parity error too high: {max_s:.3} LSB"
        );
        assert!(
            max_r <= 4.0,
            "R_offworld parity error too high: {max_r:.3} LSB"
        );
        assert!(max_c <= 1.2, "C_LEO parity error too high: ${max_c:.3}/kg");
    }

    #[test]
    fn test_calm_wright_law_kardashev_thermodynamic_cap_and_law1() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let params = SecularParams::from_seed(&seed);
        let built = build_civilization_cones(&params, 8_470, 328, 300, 38, false, true);
        let single = build_civilization_cones(&params, 8_470, 328, 300, 38, false, false);

        // Anchor check at 1Y: near K0 = 0.730, C_LEO declining from $1500/kg via Wright's Law.
        assert!(built.horizons[0].kardashev_mean_q14 >= 11_960);
        assert!(
            built.horizons[0].c_leo_mean_usd < 1_500 && built.horizons[0].c_leo_mean_usd > 1_300
        );

        // Monotone Wright cost reduction & Kardashev progression + Law 1 & nonzero std everywhere.
        for h in 0..NUM_CIVILIZATION_HORIZONS {
            let c = &built.horizons[h];
            assert!(c.survival_mean_q14 <= LAW1_MAX_PROB_Q14);
            assert!(c.survival_hi_q14 <= LAW1_MAX_PROB_Q14);
            assert!(
                c.survival_std_q14 >= 82,
                "never emit fake 0.00% uncertainty at h={h}"
            );
            assert!(c.survival_lo_q14 <= c.survival_mean_q14);
            assert!(c.survival_mean_q14 <= c.survival_hi_q14);
            assert!(c.kardashev_lo_q14 <= c.kardashev_mean_q14);
            assert!(c.kardashev_mean_q14 <= c.kardashev_hi_q14);
            assert!(c.c_leo_lo_usd <= c.c_leo_mean_usd && c.c_leo_mean_usd <= c.c_leo_hi_usd);
            if h > 0 {
                assert!(c.c_leo_mean_usd <= built.horizons[h - 1].c_leo_mean_usd);
                assert!(c.kardashev_mean_q14 >= built.horizons[h - 1].kardashev_mean_q14);
                assert!(c.survival_std_q14 >= built.horizons[h - 1].survival_std_q14);
            }
        }

        // Planetary waste-heat thermodynamic limit: single-planet K(1000Y) stays strictly below Type I cap (~0.98),
        // while full off-world solar collection opens Type I+ upside with honest pessimistic bound < 1.00.
        assert!(
            single.horizons[5].kardashev_hi_q14 <= 16_060,
            "single-planet K must obey terrestrial waste-heat cap <= 0.980"
        );
        assert!(built.horizons[5].kardashev_hi_q14 > Q14_ONE + 3_000);
        assert!(built.horizons[5].kardashev_lo_q14 < Q14_ONE);
        assert!(built.raw_survival_means_q14[5] > single.raw_survival_means_q14[5] + 1_000);
    }

    #[test]
    fn test_acute_crisis_with_pearl_damper_yields_positive_law0_v_preserve() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(&seed);

        // 1. Calm baseline -> exact 0 Law-0 V_preserve even if dampers vector is populated.
        let dyn_calm = dyn_eng.step(&seed, &HawkesInput::zero(1_700_604_800));
        let inf_calm = inf_eng.step_dynamics(&seed, &dyn_calm, Q14_ONE_I16);
        let mh_calm = compute_multi_horizon_cones(&seed, &dyn_calm, &inf_calm);
        let civ_calm = compute_civilization_cones(&seed, &dyn_calm, &mh_calm);
        assert_eq!(
            civ_calm.law0_v_preserve_q14, 0,
            "deep calm must yield exact 0 Law-0 V_preserve"
        );
        assert!(civ_calm.offworld_v_preserve_q14 > 50);

        // 2. Drive multi-axis acute crisis so rho_eff > 1.0, stress is high, and Pearl dampers engage.
        let mut last_dyn = dyn_calm;
        let mut last_inf = inf_calm;
        for step in 1..=16u64 {
            let shock = HawkesInput {
                shock_q14: [14_000; NUM_FIELDS],
                damper_q14: [0; NUM_FIELDS],
                timestamp_epoch: 1_700_604_800 + step * 604_800,
            };
            last_dyn = dyn_eng.step(&seed, &shock);
            last_inf = inf_eng.step_dynamics(&seed, &last_dyn, Q14_ONE_I16);
        }
        let mh_crisis = compute_multi_horizon_cones(&seed, &last_dyn, &last_inf);

        // Verify strict monotonicity with mitigation ratio using synthetic Pearl damper check.
        let mut dyn_weak = last_dyn.clone();
        dyn_weak.dampers = vec![DamperIntervention {
            damper_var_id: 7,
            damper_title: "SyntheticWeakDamper".to_string(),
            field: FieldId::EnergyMaterials,
            budget_amp_q14: Q14_ONE,
            baseline_energy_q14: 10_000,
            mitigated_energy_q14: 8_000,
            mitigation_delta_q14: 2_000,
            mitigation_ratio_q14: 3_277, // 20%
        }];
        let mut dyn_strong = last_dyn.clone();
        dyn_strong.dampers = vec![DamperIntervention {
            damper_var_id: 7,
            damper_title: "SyntheticStrongDamper".to_string(),
            field: FieldId::EnergyMaterials,
            budget_amp_q14: Q14_ONE,
            baseline_energy_q14: 10_000,
            mitigated_energy_q14: 4_000,
            mitigation_delta_q14: 6_000,
            mitigation_ratio_q14: 9_830, // 60%
        }];

        let civ_real = compute_civilization_cones(&seed, &last_dyn, &mh_crisis);
        let civ_weak = compute_civilization_cones(&seed, &dyn_weak, &mh_crisis);
        let civ_strong = compute_civilization_cones(&seed, &dyn_strong, &mh_crisis);

        assert!(
            civ_real.law0_v_preserve_q14 > 50,
            "real crisis with Brick 4 Pearl damper must yield positive Law-0 V_preserve, got {}",
            civ_real.law0_v_preserve_q14
        );
        assert!(civ_real.top_damper_var_id.is_some());
        assert!(
            civ_strong.law0_v_preserve_q14 > civ_weak.law0_v_preserve_q14,
            "Law-0 V_preserve must grow monotonically with Pearl mitigation ratio"
        );
        // Crisis 20Y survival must be materially lower than calm 20Y survival.
        assert!(civ_real.horizons[2].survival_mean_q14 < civ_calm.horizons[2].survival_mean_q14);
    }

    #[test]
    fn test_starvation_widens_survival_and_kardashev_uncertainty_bounds() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let params = SecularParams::from_seed(&seed);
        let obs = build_civilization_cones(&params, 8_470, 328, 300, 40, false, true);
        let stv = build_civilization_cones(&params, 8_470, 328, 800, 2_200, true, true);

        for h in 0..NUM_CIVILIZATION_HORIZONS {
            assert!(
                stv.horizons[h].survival_std_q14 > obs.horizons[h].survival_std_q14,
                "starvation must widen survival epistemic std at h={h}"
            );
            assert!(stv.horizons[h].survival_hi_q14 <= LAW1_MAX_PROB_Q14);
            if h >= 2 {
                assert!(
                    stv.horizons[h].kardashev_std_q14 > obs.horizons[h].kardashev_std_q14,
                    "starvation must widen long-horizon Kardashev uncertainty at h={h}"
                );
            }
        }
    }

    #[test]
    fn test_all_secular_empirical_priors_directional_sensitivity() {
        let base_seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let eval = |seed: &RadiantSeed| {
            let p = SecularParams::from_seed(seed);
            build_civilization_cones(&p, 8_470, 328, 300, 40, false, true)
        };
        let base = eval(&base_seed);

        // 1. kardashev_base_q14 anchors K(1Y) directly.
        let mut s_k = base_seed.clone();
        s_k.priors.kardashev_base_q14 = 12_450; // 0.760 vs 0.730
        assert!(
            eval(&s_k).horizons[0].kardashev_mean_q14 > base.horizons[0].kardashev_mean_q14 + 400
        );

        // 2. c_leo_base_usd anchors C_LEO(1Y) directly.
        let mut s_c0 = base_seed.clone();
        s_c0.priors.c_leo_base_usd = 3_000;
        assert!(eval(&s_c0).horizons[0].c_leo_mean_usd > base.horizons[0].c_leo_mean_usd + 1_200);

        // 3. c_leo_learning_rate_q14 accelerates Wright's Law launch cost decline.
        let mut s_lr = base_seed.clone();
        s_lr.priors.c_leo_learning_rate_q14 = 1_311; // 8% vs 18%
        assert!(eval(&s_lr).horizons[3].c_leo_mean_usd > base.horizons[3].c_leo_mean_usd + 200);
        assert!(
            eval(&s_lr).horizons[4].offworld_redundancy_q14
                < base.horizons[4].offworld_redundancy_q14
        );

        // 4. epoch_compute_doubling_months_q8 modulates tech productivity (faster doubling -> higher K & lower C_LEO).
        let mut s_ai_slow = base_seed.clone();
        s_ai_slow.priors.epoch_compute_doubling_months_q8 = 3_072; // 12 mo vs 6 mo
        let slow_ai = eval(&s_ai_slow);
        assert!(slow_ai.horizons[3].c_leo_mean_usd > base.horizons[3].c_leo_mean_usd);
        assert!(slow_ai.horizons[4].kardashev_mean_q14 < base.horizons[4].kardashev_mean_q14);

        // 5. temp_slope_mk_per_decade increases DICE climate drag and lowers centennial survival.
        let mut s_hot = base_seed.clone();
        s_hot.priors.temp_slope_mk_per_decade = 450;
        let hot = eval(&s_hot);
        assert!(hot.horizons[5].kardashev_mean_q14 < base.horizons[5].kardashev_mean_q14);
        assert!(hot.horizons[5].survival_mean_q14 < base.horizons[5].survival_mean_q14 - 2_000);

        // 6. concentration_hhi_q14 increases fragility and lowers survival / K.
        let mut s_hhi = base_seed.clone();
        s_hhi.priors.concentration_hhi_q14 = [11_469; NUM_FIELDS];
        let high_hhi = eval(&s_hhi);
        assert!(high_hhi.horizons[5].kardashev_mean_q14 < base.horizons[5].kardashev_mean_q14);
        assert!(high_hhi.horizons[5].survival_mean_q14 < base.horizons[5].survival_mean_q14);
    }

    #[test]
    fn test_extreme_parameter_corners_zero_overflow() {
        let base_seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        for &c_base in &[0u32, 10, 1_500, 100_000] {
            for &lr in &[0i16, 500, 2_949, 16_384] {
                for &temp in &[-500i32, 0, 200, 2_000] {
                    for &dbl in &[0u16, 128, 1_536, 65_535] {
                        let mut s = base_seed.clone();
                        s.priors.c_leo_base_usd = c_base;
                        s.priors.c_leo_learning_rate_q14 = lr;
                        s.priors.temp_slope_mk_per_decade = temp;
                        s.priors.epoch_compute_doubling_months_q8 = dbl;
                        let p = SecularParams::from_seed(&s);
                        let b =
                            build_civilization_cones(&p, 24_000, 16_384, 15_564, 5_000, true, true);
                        for c in &b.horizons {
                            assert!(
                                c.survival_mean_q14 >= 0
                                    && c.survival_mean_q14 <= LAW1_MAX_PROB_Q14
                            );
                            assert!(c.survival_hi_q14 <= LAW1_MAX_PROB_Q14);
                            assert!(
                                c.offworld_redundancy_q14 >= 0
                                    && c.offworld_redundancy_q14 <= 13_926
                            );
                            assert!(c.kardashev_mean_q14 >= 8_192);
                        }
                    }
                }
            }
        }
    }
}
