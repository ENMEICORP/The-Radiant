//! THE RADIANT (`0.1.0` — Prime Radiant) — Inference: Eq. 1 `GVB-FSIT` Student-t4 Continuous-Time Regime Filter
//!
//! Pure-integer (`Q1.14` / `Q1.28` / `i128`, zero runtime floats, symmetric rounding everywhere)
//! continuous-time planetary regime filter coupling:
//! 1. Per-field Elfving-Kingman CTMC propagation (`fixed::ctmc_exp_4x4_q28` on
//!    `seed.priors.ctmc_q_emp_q28`) stored internally at `Q1.28` precision for exact
//!    Chapman-Kolmogorov sub-week semigroup fidelity.
//! 2. Heavy-tailed Student-$t_4$ emission likelihood on volatility-normalized Hawkes kinematics
//!    (`seed.priors.baseline_vol_q14`), resisting single-tick outlier contamination.
//! 3. SafeBayes / Bartlett-Kish Effective Sample Size and Fisher-Shannon Innovation Tempering
//!    (`FSIT`) preventing red-noise autocorrelation from manufacturing overconfidence.
//! 4. Empirical KL prior humility anchored to `seed.genome.regime_prior_logodds_q14` and
//!    `seed.priors.annual_crisis_rate_q14`.
//! 5. Optional algebraic subcritical stability barrier from Brick 4C `BifurcationCertificate`
//!    (`det(I - A_eff) > 0 && rho_eff < 0.88`), strictly vanishing to exact `0` at bifurcation
//!    or exogenous Dragon-King onset and toggleable via [`RegimeStepConfig`] for honest ablation.
//! 6. Exact conjugate Dirichlet effective-evidence tracker (`N_eff`) computing true posterior
//!    standard deviation `sigma_Dir(p_r) = sqrt(p_r * (1 - p_r) / (N_eff + 1))` rather than
//!    conflating 4-state Shannon entropy with probability standard deviation.
//! 7. Law 1 enforcement: strict certainty ceiling `<= 95.00%` (`15_564 / 16_384`) and
//!    silent-sensor-starvation epistemic abstention when `observation_confidence_q14 < silence_gate_q14`.

use crate::dynamics::DynamicsSnapshot;
use crate::math::fixed::{
    Q14_ONE, Q14_ONE_I16, Q28_ONE, ctmc_exp_4x4_q28, ctmc_step_probs_q28, decay_factor_q14,
    isqrt_u128, ln_q14, normalized_shannon_entropy_q14, round_shift14_i64, round_shift14_i128,
    softmax_q14, sqrt_q14,
};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::{NUM_REGIMES, RadiantSeed};

/// Law 1 maximum permitted probability mass on any single regime (`15_564 / 16_384 = 94.995% <= 95.00%`).
pub const LAW1_MAX_PROB_Q14: i16 = 15_564;

/// Canonical Student-$t_4$ regime emission locations `mu_r` in `Q1.14`: `[0.05, 0.34, 0.84, 1.32]`.
pub const REGIME_MU_Q14: [i32; NUM_REGIMES] = [819, 5_571, 13_763, 21_627];

/// Canonical Student-$t_4$ regime emission scales `sigma_r` in `Q1.14`: `[0.10, 0.18, 0.24, 0.24]`.
pub const REGIME_SIGMA_Q14: [i32; NUM_REGIMES] = [1_638, 2_949, 3_932, 3_932];

/// Exact `-ln(sigma_r / sigma_0)` normalization offsets in `Q1.14` (symmetric-rounded).
pub const NEG_LN_SIG_RATIO_Q14: [i32; NUM_REGIMES] = [0, -9_634, -14_347, -14_347];

/// Minimum Dirichlet effective evidence concentration `N_min = 2.0` (`Q1.14`).
pub const DIRICHLET_N_MIN_Q14: i32 = 2 * Q14_ONE;

/// Maximum Dirichlet effective evidence concentration `N_max = 28.0` (`Q1.14`), preserving adaptivity.
pub const DIRICHLET_N_MAX_Q14: i32 = 28 * Q14_ONE;

/// Exponential decay rate of `N_eff` during silence or elapsed time (`0.12 / week` in `Q1.14`).
pub const DIRICHLET_DECAY_RATE_Q14: i32 = 1_966;

/// SafeBayes / Bartlett-Kish minimum tempering floor (`0.42` in `Q1.14`).
pub const FSIT_ETA_MIN_Q14: i32 = 6_881;

/// SafeBayes / Grunwald-van Ommen maximum tempering ceiling (`0.85` in `Q1.14`).
pub const FSIT_ETA_MAX_Q14: i32 = 13_926;

/// Fisher-Shannon innovation scale `sigma_innov = 0.22` (`Q1.14`).
pub const FSIT_SIGMA_INNOV_Q14: i32 = 3_604;

/// Reference baseline volatility (`0.15` in `Q1.14`) for cross-field excitation normalization.
pub const BASELINE_VOL_REF_Q14: i32 = 2_458;

/// Reference annual crisis base rate (`3.5% / yr` in `Q1.14`) for empirical prior modulation.
const ANNUAL_CRISIS_REF_Q14: i32 = 573;

/// Maximum KL prior pull ceiling (`0.10` in `Q1.14`) under corroborated observation flow.
const GAMMA_KL_MAX_Q14: i32 = 1_638;

/// Subcritical algebraic stability barrier peak (`2.20` nats in `Q1.14`), vanishing at bifurcation.
const ALG_BARRIER_MAX_Q14: i32 = 36_045;

/// Symmetric round-to-nearest integer division `num / den` for strictly positive `den`.
#[inline(always)]
pub(crate) const fn round_div_i128(num: i128, den: i128) -> i128 {
    debug_assert!(den > 0);
    let half = den >> 1;
    if num >= 0 {
        (num + half) / den
    } else {
        -(((-num) + half) / den)
    }
}

/// Ordered planetary dynamical regime classification (`NUM_REGIMES = 4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RegimeId {
    Equilibrium = 0,
    MesoAnomaly = 1,
    PreTipping = 2,
    SystemicRupture = 3,
}

impl RegimeId {
    pub const ALL: [Self; NUM_REGIMES] = [
        Self::Equilibrium,
        Self::MesoAnomaly,
        Self::PreTipping,
        Self::SystemicRupture,
    ];

    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Equilibrium,
            1 => Self::MesoAnomaly,
            2 => Self::PreTipping,
            _ => Self::SystemicRupture,
        }
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Equilibrium => "EQUILIBRIUM",
            Self::MesoAnomaly => "MESO_ANOMALY",
            Self::PreTipping => "PRE_TIPPING",
            Self::SystemicRupture => "SYSTEMIC_RUPTURE",
        }
    }
}

/// Per-tick configuration for [`RegimeFilter::step`], enabling clean ablation and Law 1 gating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegimeStepConfig {
    /// Epistemic observation confidence in `0..=16_384` (from Brick 3 `EpistemicConsensus`).
    /// Values strictly below `seed.genome.silence_gate_q14` trigger Law 1 starvation abstention.
    pub observation_confidence_q14: i16,
    /// When `true`, applies the smoothly vanishing algebraic stability barrier from Brick 4C
    /// `BifurcationCertificate` (`det(I - A_eff) > 0 && rho_eff < 0.88`) to `SystemicRupture` only.
    pub use_bifurcation_barrier: bool,
}

impl Default for RegimeStepConfig {
    fn default() -> Self {
        Self {
            observation_confidence_q14: Q14_ONE_I16,
            use_bifurcation_barrier: true,
        }
    }
}

/// Per-field posterior state emitted by [`RegimeFilter::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldRegimeState {
    pub field: FieldId,
    /// Volatility-normalized composite Hawkes structural stress observable `Z_{f,t}` (`Q1.14`).
    pub z_obs_q14: i32,
    /// Law-1-capped 4-regime posterior probability simplex (`sum == 16_384`, max `<= 15_564`).
    pub probs_q14: [i16; NUM_REGIMES],
    /// Maximum a posteriori regime classification.
    pub map_regime: RegimeId,
    /// Conjugate Dirichlet effective evidence concentration `N_eff` (`Q1.14`, `[2.0, 28.0]`).
    pub n_eff_q14: i32,
    /// True finite-evidence posterior standard deviation `sigma_Dir(P_Rupture)` (`Q1.14`).
    pub rupture_dirichlet_std_q14: i16,
    /// Normalized 4-state Shannon entropy `H(p) / ln(4)` (`Q1.14`, aleatoric ambiguity diagnostic).
    pub shannon_entropy_q14: i16,
    /// Effective SafeBayes / FSIT tempering weight applied on this tick (`Q1.14`).
    pub eta_eff_q14: i16,
    /// Algebraic subcritical stability barrier subtracted from Rupture log-odds (`Q1.14` nats).
    pub alg_barrier_q14: i32,
    /// `true` when `observation_confidence_q14 < seed.genome.silence_gate_q14`.
    pub starved: bool,
}

/// Planetary 8-axis regime snapshot emitted by Brick 5A [`RegimeFilter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegimeSnapshot {
    pub tick: u64,
    pub dt_q14: i32,
    pub starved: bool,
    pub fields: [FieldRegimeState; NUM_FIELDS],
    pub dominant_field: FieldId,
    pub max_rupture_prob_q14: i16,
    pub dominant_rupture_std_q14: i16,
}

/// Vault-serializable `0-LSB` stasis checkpoint for [`RegimeFilter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegimeStasisState {
    pub tick: u64,
    pub probs_q28: [[i64; NUM_REGIMES]; NUM_FIELDS],
    pub n_eff_q14: [i32; NUM_FIELDS],
    pub prev_z_q14: [i32; NUM_FIELDS],
    pub prev_ar1_q14: [i16; NUM_FIELDS],
}

/// Enforces Law 1 (`p[r] <= LAW1_MAX_PROB_Q14 = 94.995% <= 95.00%`), strict positivity (`>= 1`),
/// and exact simplex conservation (`sum == 16_384`) via proportional redistribution.
pub fn enforce_law1_cap_q14(raw: &[i16; NUM_REGIMES]) -> [i16; NUM_REGIMES] {
    let mut pos = [0i128; NUM_REGIMES];
    let mut total = 0i128;
    for r in 0..NUM_REGIMES {
        pos[r] = (raw[r] as i128).max(1);
        total += pos[r];
    }

    let mut out = [0i32; NUM_REGIMES];
    let mut sum = 0i32;
    let mut mx = 0usize;
    for r in 0..NUM_REGIMES {
        let v = round_div_i128(pos[r] * (Q14_ONE as i128), total).max(1) as i32;
        out[r] = v;
        sum += v;
        if v > out[mx] {
            mx = r;
        }
    }
    out[mx] += Q14_ONE - sum;

    let cap = LAW1_MAX_PROB_Q14 as i32;
    if out[mx] > cap {
        let excess = out[mx] - cap;
        out[mx] = cap;
        let mut other_sum = 0i128;
        let mut best_other = if mx == 0 { 1 } else { 0 };
        for r in 0..NUM_REGIMES {
            if r == mx {
                continue;
            }
            other_sum += out[r] as i128;
            if out[r] > out[best_other] {
                best_other = r;
            }
        }
        let mut rem = excess;
        for r in 0..NUM_REGIMES {
            if r == mx || r == best_other {
                continue;
            }
            let add = round_div_i128((excess as i128) * (out[r] as i128), other_sum.max(1)) as i32;
            out[r] += add;
            rem -= add;
        }
        out[best_other] += rem;
    }

    [out[0] as i16, out[1] as i16, out[2] as i16, out[3] as i16]
}

/// Pure-integer Student-$t_4$ emission log-likelihood (up to an additive `nu=4` constant) in `Q1.14`:
/// `neg_ln_sig_ratio - (5/2) * ln(1 + ((z - mu) / sigma)^2 / 4)`.
/// Overflow-proof across the full `i32` domain via `i128` intermediate arithmetic.
#[inline]
pub fn student_t4_ll_q14(
    z_q14: i32,
    mu_q14: i32,
    sigma_q14: i32,
    neg_ln_sig_ratio_q14: i32,
) -> i32 {
    let sig = (sigma_q14 as i128).max(1);
    let d_norm = round_div_i128(
        ((z_q14 as i128) - (mu_q14 as i128)) * (Q14_ONE as i128),
        sig,
    );
    let d2_over_4 = round_div_i128(d_norm.saturating_mul(d_norm), 65_536);
    let arg = ((Q14_ONE as i128) + d2_over_4).clamp(Q14_ONE as i128, u32::MAX as i128) as u32;
    let ln_arg = ln_q14(arg) as i128;
    let penalty = round_div_i128(5 * ln_arg, 2);
    (neg_ln_sig_ratio_q14 as i128 - penalty).clamp(i32::MIN as i128 / 4, i32::MAX as i128 / 4)
        as i32
}

/// Canonical 4-regime Student-$t_4$ log-likelihood `ln p(z | r)` in `Q1.14`.
#[inline]
pub fn regime_student_t4_ll_q14(z_q14: i32, regime: usize) -> i32 {
    let r = regime.min(NUM_REGIMES - 1);
    student_t4_ll_q14(
        z_q14,
        REGIME_MU_Q14[r],
        REGIME_SIGMA_Q14[r],
        NEG_LN_SIG_RATIO_Q14[r],
    )
}

/// Bartlett-Kish / SafeBayes effective sample size tempering `(1 - phi_+) / (1 + phi_+)`
/// clamped to `[floor_q14, FSIT_ETA_MAX_Q14]`.
#[inline]
pub fn ess_temper_q14(ar1_q14: i16, floor_q14: i32) -> i32 {
    let phi = (ar1_q14 as i128).clamp(0, 15_728);
    let num = ((Q14_ONE as i128) - phi) * (Q14_ONE as i128);
    let den = (Q14_ONE as i128) + phi;
    (round_div_i128(num, den) as i32).clamp(floor_q14, FSIT_ETA_MAX_Q14)
}

/// Fisher-Shannon Innovation Tempering (`FSIT`) blending Bartlett-Kish ESS with innovation gain
/// `delta = |dz| / (|dz| + sigma_innov)` in `Q1.14`.
#[inline]
pub fn fsit_temper_q14(z_curr_q14: i32, z_prev_q14: i32, ar1_q14: i16) -> i32 {
    let eta_ess = ess_temper_q14(ar1_q14, FSIT_ETA_MIN_Q14);
    let dz = ((z_curr_q14 as i128) - (z_prev_q14 as i128)).abs();
    let delta = round_div_i128(dz * (Q14_ONE as i128), dz + (FSIT_SIGMA_INNOV_Q14 as i128)) as i32;
    let innov_floor = 7_373; // 0.45 in Q1.14
    let eta_innov =
        innov_floor + round_shift14_i64(((FSIT_ETA_MAX_Q14 - innov_floor) as i64) * (delta as i64));
    let blended = round_div_i128((eta_ess as i128) + (eta_ess.min(eta_innov) as i128), 2) as i32;
    blended.clamp(FSIT_ETA_MIN_Q14, FSIT_ETA_MAX_Q14)
}

/// Exact conjugate Dirichlet posterior standard deviation for probability `prob_q14` under
/// effective concentration `n_eff_q14`: `sigma = sqrt(p * (1 - p) / (N_eff + 1))` in `Q1.14`.
#[inline]
pub fn dirichlet_prob_std_q14(prob_q14: i16, n_eff_q14: i32) -> i16 {
    let p = (prob_q14 as i64).clamp(0, Q14_ONE as i64) as u128;
    let one_m_p = (Q14_ONE as u128).saturating_sub(p);
    let den = (n_eff_q14.max(DIRICHLET_N_MIN_Q14) as u128) + (Q14_ONE as u128);
    let num = p * one_m_p;
    let var_q28 = ((num << 14) + (den >> 1)) / den;
    isqrt_u128(var_q28).min(Q14_ONE as u128 / 2) as i16
}

/// Computes the per-field empirical prior log-probabilities in `Q1.14`, actively consuming both
/// `seed.genome.regime_prior_logodds_q14[f]` and `seed.priors.annual_crisis_rate_q14[f]`.
pub fn seed_prior_logprobs_q14(seed: &RadiantSeed, field_idx: usize) -> [i32; NUM_REGIMES] {
    let mut logits = seed.genome.regime_prior_logodds_q14[field_idx];
    let rate = (seed.priors.annual_crisis_rate_q14[field_idx] as i32).max(64);
    let ratio_q14 = round_div_i128(
        (rate as i128) * (Q14_ONE as i128),
        ANNUAL_CRISIS_REF_Q14 as i128,
    )
    .clamp(1_024, 65_536) as u32;
    let rate_shift = ln_q14(ratio_q14).clamp(-(Q14_ONE / 2), Q14_ONE / 2);
    logits[RegimeId::SystemicRupture.index()] = logits[RegimeId::SystemicRupture.index()]
        .saturating_add(round_div_i128(rate_shift as i128, 2) as i32);

    let probs = enforce_law1_cap_q14(&softmax_q14(&logits));
    let mut out = [0i32; NUM_REGIMES];
    for r in 0..NUM_REGIMES {
        out[r] = ln_q14((probs[r] as u32).max(1));
    }
    out
}

/// Computes the dimensionless Hawkes structural stress observable `Z_{f,t}` (`Q1.14`) from
/// instantaneous excitation (normalized by `seed.priors.baseline_vol_q14[f]`) and buffer erosion.
#[inline]
pub fn compute_field_z_q14(
    seed: &RadiantSeed,
    dyn_snap: &DynamicsSnapshot,
    field_idx: usize,
) -> i32 {
    let e_over_3 = round_div_i128(dyn_snap.hawkes.excitation_q14[field_idx] as i128, 3)
        .clamp(-4_096, 2 * (Q14_ONE as i128)) as i32;
    let vol_f = (seed.priors.baseline_vol_q14[field_idx] as i32).max(512);
    let vol_ratio_q14 = round_div_i128(
        (BASELINE_VOL_REF_Q14 as i128) * (Q14_ONE as i128),
        vol_f as i128,
    )
    .clamp(8_192, 32_768) as i32;
    let vol_scale_q14 = sqrt_q14(vol_ratio_q14);
    let z_exc = round_shift14_i64((e_over_3 as i64) * (vol_scale_q14 as i64));
    let s_f = (dyn_snap.hawkes.stress_q14[field_idx] as i64).clamp(0, Q14_ONE as i64);
    // 0.55 * z_exc + 0.65 * s_f (9_011 / 16_384 = 0.5500, 10_650 / 16_384 = 0.6500)
    round_shift14_i64(9_011 * (z_exc as i64) + 10_650 * s_f)
}

/// Computes the smoothly vanishing algebraic subcritical stability barrier (`Q1.14` nats)
/// subtracted from `SystemicRupture` log-odds when the linearized Hawkes system is deeply
/// Hurwitz-stable (`!saddle_node_crossed && det > 0.25 && rho_eff < 0.88`) and field `f` is not
/// experiencing an exogenous Dragon-King shock (`E_f < 3.2`). Strictly `0` at bifurcation.
#[inline]
pub fn compute_algebraic_barrier_q14(dyn_snap: &DynamicsSnapshot, field_idx: usize) -> i32 {
    let bif = &dyn_snap.bifurcation;
    let rho = dyn_snap.hawkes.rho_eff_q14;
    let e_f = dyn_snap.hawkes.excitation_q14[field_idx];
    // Thresholds: det > 0 (8D Hawkes scale ref 0.10 = 1_638), rho < 0.88 (14_418), E_f < 3.20 (52_429)
    if bif.saddle_node_crossed || bif.det_q14 <= 0 || rho >= 14_418 || e_f >= 52_429 {
        return 0;
    }
    let det_fac =
        round_div_i128((bif.det_q14 as i128) * (Q14_ONE as i128), 1_638).clamp(0, Q14_ONE as i128);
    let rho_fac = round_div_i128(((14_418 - rho) as i128) * (Q14_ONE as i128), 3_277)
        .clamp(0, Q14_ONE as i128);
    let exo_fac = round_div_i128(
        ((52_429 - e_f.max(0)) as i128) * (Q14_ONE as i128),
        Q14_ONE as i128,
    )
    .clamp(0, Q14_ONE as i128);

    let prod1 = round_shift14_i128(det_fac * rho_fac) as i128;
    let prod2 = round_shift14_i128(prod1 * exo_fac) as i128;
    let mut bar = round_shift14_i128((ALG_BARRIER_MAX_Q14 as i128) * prod2);

    // Non-normal transient reactivity margin (Trefethen & Embree 2005; Neubert & Caswell 1997)
    let react = dyn_snap.rmt.hawkes_reactivity_q14;
    if react > 0 && rho < 13_926 {
        let react_pen = round_div_i128(react as i128, 2).min(9_830); // up to 0.60 nats
        bar = bar.saturating_add(round_shift14_i128(react_pen * exo_fac));
    }
    bar.max(0)
}

#[inline]
fn argmax_regime(probs: &[i16; NUM_REGIMES]) -> RegimeId {
    let mut best = 0usize;
    for r in 1..NUM_REGIMES {
        if probs[r] > probs[best] {
            best = r;
        }
    }
    RegimeId::from_u8(best as u8)
}

#[inline]
fn lift_q14_to_q28(p_q14: &[i16; NUM_REGIMES]) -> [i64; NUM_REGIMES] {
    let mut out = [0i64; NUM_REGIMES];
    let mut sum = 0i64;
    let mut best = 0usize;
    for r in 0..NUM_REGIMES {
        out[r] = (p_q14[r] as i64).max(1) << 14;
        sum += out[r];
        if out[r] > out[best] {
            best = r;
        }
    }
    out[best] += Q28_ONE - sum;
    out
}

#[inline]
fn round_q28_to_q14(p_q28: &[i64; NUM_REGIMES]) -> [i16; NUM_REGIMES] {
    let mut raw = [0i16; NUM_REGIMES];
    for r in 0..NUM_REGIMES {
        raw[r] = round_shift14_i64(p_q28[r]).clamp(1, Q14_ONE) as i16;
    }
    enforce_law1_cap_q14(&raw)
}

/// Stateful pure-integer `Eq. 1` (`GVB-FSIT`) continuous-time 8-axis regime filter.
#[derive(Clone, Debug)]
pub struct RegimeFilter {
    tick: u64,
    probs_q28: [[i64; NUM_REGIMES]; NUM_FIELDS],
    n_eff_q14: [i32; NUM_FIELDS],
    prev_z_q14: [i32; NUM_FIELDS],
    prev_ar1_q14: [i16; NUM_FIELDS],
}

impl RegimeFilter {
    /// Initializes per-field `Q1.28` regime beliefs from `seed.genome.regime_prior_logodds_q14`
    /// and `seed.priors.annual_crisis_rate_q14` with conservative initial concentration `N_min = 2.0`.
    pub fn from_seed(seed: &RadiantSeed) -> Self {
        let mut probs_q28 = [[0i64; NUM_REGIMES]; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            let log_p = seed_prior_logprobs_q14(seed, f);
            let p_q14 = enforce_law1_cap_q14(&softmax_q14(&log_p));
            probs_q28[f] = lift_q14_to_q28(&p_q14);
        }
        Self {
            tick: 0,
            probs_q28,
            n_eff_q14: [DIRICHLET_N_MIN_Q14; NUM_FIELDS],
            prev_z_q14: [REGIME_MU_Q14[0]; NUM_FIELDS],
            prev_ar1_q14: [0i16; NUM_FIELDS],
        }
    }

    #[inline(always)]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    #[inline(always)]
    pub const fn probs_q28(&self) -> &[[i64; NUM_REGIMES]; NUM_FIELDS] {
        &self.probs_q28
    }

    #[inline(always)]
    pub const fn n_eff_q14(&self) -> &[i32; NUM_FIELDS] {
        &self.n_eff_q14
    }

    #[inline(always)]
    pub const fn prev_z_q14(&self) -> &[i32; NUM_FIELDS] {
        &self.prev_z_q14
    }

    #[inline(always)]
    pub const fn prev_ar1_q14(&self) -> &[i16; NUM_FIELDS] {
        &self.prev_ar1_q14
    }

    /// Advances internal beliefs purely through per-field continuous-time CTMC relaxation
    /// (`fixed::ctmc_exp_4x4_q28`) and decays `N_eff` toward `DIRICHLET_N_MIN_Q14` during blind
    /// stasis (`dt_q14` in `Q1.14` weeks). Preserves exact `Q1.28` semigroup invariance.
    pub fn propagate_blind_stasis(&mut self, seed: &RadiantSeed, dt_q14: i32) {
        if dt_q14 <= 0 {
            return;
        }
        let decay_n = decay_factor_q14(DIRICHLET_DECAY_RATE_Q14, dt_q14) as i64;
        for f in 0..NUM_FIELDS {
            let trans = ctmc_exp_4x4_q28(&seed.priors.ctmc_q_emp_q28[f], dt_q14);
            self.probs_q28[f] = ctmc_step_probs_q28(&self.probs_q28[f], &trans);
            let excess_n = (self.n_eff_q14[f] - DIRICHLET_N_MIN_Q14).max(0) as i64;
            self.n_eff_q14[f] = DIRICHLET_N_MIN_Q14 + round_shift14_i64(excess_n * decay_n);
        }
    }

    /// Exports an exact `0-LSB` stasis checkpoint.
    pub fn export_stasis(&self) -> RegimeStasisState {
        RegimeStasisState {
            tick: self.tick,
            probs_q28: self.probs_q28,
            n_eff_q14: self.n_eff_q14,
            prev_z_q14: self.prev_z_q14,
            prev_ar1_q14: self.prev_ar1_q14,
        }
    }

    /// Restores from a stasis checkpoint and optionally relaxes across `blind_dt_q14` weeks of
    /// unobserved downtime via exact `Q1.28` CTMC propagation.
    pub fn restore_from_stasis(
        &mut self,
        seed: &RadiantSeed,
        st: &RegimeStasisState,
        blind_dt_q14: i32,
    ) {
        self.tick = st.tick;
        self.probs_q28 = st.probs_q28;
        self.n_eff_q14 = st.n_eff_q14;
        self.prev_z_q14 = st.prev_z_q14;
        self.prev_ar1_q14 = st.prev_ar1_q14;
        if blind_dt_q14 > 0 {
            self.propagate_blind_stasis(seed, blind_dt_q14);
        }
    }

    /// Executes one deterministic continuous-time `Eq. 1` (`GVB-FSIT`) filtering step from a
    /// Brick 4 [`DynamicsSnapshot`].
    pub fn step(
        &mut self,
        seed: &RadiantSeed,
        dyn_snap: &DynamicsSnapshot,
        cfg: RegimeStepConfig,
    ) -> RegimeSnapshot {
        self.tick = self.tick.saturating_add(1);
        let dt_q14 = dyn_snap.hawkes.dt_q14.max(0);
        let obs_conf = (cfg.observation_confidence_q14 as i32).clamp(0, Q14_ONE);
        let starved = obs_conf < (seed.genome.silence_gate_q14 as i32);

        // Continuous-time evidence quantum: exact `dt` for sub-week live ticks, capped at `1.0`
        // for weekly/multi-week observations; initial `dt == 0` tick assimilates at `0.5`, while
        // duplicate `dt == 0` ticks on `tick > 1` are strictly idempotent (`ev_scale = 0`).
        let ev_scale_q14 = if dt_q14 > 0 {
            dt_q14.min(Q14_ONE)
        } else if self.tick == 1 {
            Q14_ONE / 2
        } else {
            0
        };

        let decay_n = if dt_q14 > 0 {
            decay_factor_q14(DIRICHLET_DECAY_RATE_Q14, dt_q14) as i64
        } else {
            Q14_ONE as i64
        };

        // Gentle KL prior humility rate: `0.006 + 0.04 * (1 - obs_conf)` per week
        let lambda_kl_q14 = 98 + round_shift14_i64(655 * ((Q14_ONE - obs_conf) as i64));
        let gamma_kl_q14 = if dt_q14 > 0 {
            (Q14_ONE - decay_factor_q14(lambda_kl_q14, dt_q14)).clamp(0, GAMMA_KL_MAX_Q14)
        } else {
            0
        };
        let one_minus_gamma_q14 = Q14_ONE - gamma_kl_q14;

        let mut fields = [FieldRegimeState {
            field: FieldId::GeopoliticsStatecraft,
            z_obs_q14: 0,
            probs_q14: [Q14_ONE_I16 / 4; NUM_REGIMES],
            map_regime: RegimeId::Equilibrium,
            n_eff_q14: DIRICHLET_N_MIN_Q14,
            rupture_dirichlet_std_q14: 0,
            shannon_entropy_q14: 0,
            eta_eff_q14: 0,
            alg_barrier_q14: 0,
            starved,
        }; NUM_FIELDS];

        let mut dominant_idx = 0usize;
        let mut best_dom_score = i32::MIN;
        let mut max_rupture_prob = 0i16;

        for f in 0..NUM_FIELDS {
            let z_f = compute_field_z_q14(seed, dyn_snap, f);
            let ar1_f = dyn_snap.hawkes.ar1_q14[f];

            // 1. Exact Q1.28 continuous-time CTMC propagation
            let pred_q28 = if dt_q14 > 0 {
                let trans = ctmc_exp_4x4_q28(&seed.priors.ctmc_q_emp_q28[f], dt_q14);
                ctmc_step_probs_q28(&self.probs_q28[f], &trans)
            } else {
                self.probs_q28[f]
            };

            let excess_n = (self.n_eff_q14[f] - DIRICHLET_N_MIN_Q14).max(0) as i64;
            let decayed_n = DIRICHLET_N_MIN_Q14 + round_shift14_i64(excess_n * decay_n);

            let alg_barrier = if cfg.use_bifurcation_barrier {
                compute_algebraic_barrier_q14(dyn_snap, f)
            } else {
                0
            };

            let (post_q14, eta_eff_q14) = if starved || ev_scale_q14 == 0 {
                // Under Law 1 sensor starvation or duplicate zero-dt tick: pure CTMC drift,
                // zero fabricated likelihood update, Dirichlet concentration decays honestly.
                self.probs_q28[f] = pred_q28;
                self.n_eff_q14[f] = decayed_n;
                (round_q28_to_q14(&pred_q28), 0i16)
            } else {
                let fsit_q14 = if self.tick == 1 {
                    ess_temper_q14(ar1_f, FSIT_ETA_MIN_Q14)
                } else {
                    fsit_temper_q14(z_f, self.prev_z_q14[f], ar1_f)
                };
                let eta_conf = round_shift14_i64((fsit_q14 as i64) * (obs_conf as i64));
                let eta_eff = round_shift14_i64((eta_conf as i64) * (ev_scale_q14 as i64));

                let log_prior_emp = seed_prior_logprobs_q14(seed, f);
                let mut log_post = [0i32; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    let pred_r_q14 = round_shift14_i64(pred_q28[r]).clamp(1, Q14_ONE) as u32;
                    let log_pred = ln_q14(pred_r_q14) as i64;
                    let anchored = round_shift14_i64((one_minus_gamma_q14 as i64) * log_pred)
                        + round_shift14_i64((gamma_kl_q14 as i64) * (log_prior_emp[r] as i64));
                    let ll_r = regime_student_t4_ll_q14(z_f, r) as i64;
                    let ev_term = round_shift14_i64(ll_r * (eta_eff as i64));
                    let bar_pen = if r == RegimeId::SystemicRupture.index() {
                        alg_barrier
                    } else {
                        0
                    };
                    log_post[r] = anchored.saturating_add(ev_term).saturating_sub(bar_pen);
                }

                let post = enforce_law1_cap_q14(&softmax_q14(&log_post));
                self.probs_q28[f] = lift_q14_to_q28(&post);

                // Accumulate Dirichlet effective sample size (`+2.8 * eta_eff`, capped at `28.0`)
                let n_gain = round_shift14_i64(45_875 * (eta_eff as i64)); // 2.80 * 16_384 = 45_875
                self.n_eff_q14[f] =
                    (decayed_n + n_gain).clamp(DIRICHLET_N_MIN_Q14, DIRICHLET_N_MAX_Q14);
                (post, eta_eff.clamp(0, Q14_ONE) as i16)
            };

            self.prev_z_q14[f] = z_f;
            self.prev_ar1_q14[f] = ar1_f;

            let map_regime = argmax_regime(&post_q14);
            let rup_p = post_q14[RegimeId::SystemicRupture.index()];
            let rup_std = dirichlet_prob_std_q14(rup_p, self.n_eff_q14[f]);
            let entropy = normalized_shannon_entropy_q14(&post_q14);

            if rup_p > max_rupture_prob {
                max_rupture_prob = rup_p;
            }
            let dom_score = (2 * (rup_p as i32))
                + (post_q14[RegimeId::PreTipping.index()] as i32)
                + ((post_q14[RegimeId::MesoAnomaly.index()] as i32) / 4);
            if dom_score > best_dom_score {
                best_dom_score = dom_score;
                dominant_idx = f;
            }

            fields[f] = FieldRegimeState {
                field: FieldId::from_u8(f as u8),
                z_obs_q14: z_f,
                probs_q14: post_q14,
                map_regime,
                n_eff_q14: self.n_eff_q14[f],
                rupture_dirichlet_std_q14: rup_std,
                shannon_entropy_q14: entropy,
                eta_eff_q14,
                alg_barrier_q14: alg_barrier,
                starved,
            };
        }

        RegimeSnapshot {
            tick: self.tick,
            dt_q14,
            starved,
            fields,
            dominant_field: FieldId::from_u8(dominant_idx as u8),
            max_rupture_prob_q14: max_rupture_prob,
            dominant_rupture_std_q14: fields[dominant_idx].rupture_dirichlet_std_q14,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::DynamicsEngine;
    use crate::dynamics::hawkes::{HawkesInput, TAU0_SECS};
    use crate::ingest::MAX_CERTAINTY_Q14;
    use crate::math::spinor::splitmix64;

    #[test]
    fn test_student_t4_ll_accuracy_and_heavy_tail_outlier_resistance() {
        // At exact regime center z == mu_0, penalty is exactly 0 and ll == 0.
        assert_eq!(regime_student_t4_ll_q14(REGIME_MU_Q14[0], 0), 0);
        // At z == mu_1, ll_1 == NEG_LN_SIG_RATIO_Q14[1].
        assert_eq!(
            regime_student_t4_ll_q14(REGIME_MU_Q14[1], 1),
            NEG_LN_SIG_RATIO_Q14[1]
        );
        // Heavy-tail check: 10-sigma jump grows logarithmically (~ -8.0 nats), never quadratic (-50 nats)!
        let z_10sig = REGIME_MU_Q14[0] + 10 * REGIME_SIGMA_Q14[0];
        let ll_10sig = regime_student_t4_ll_q14(z_10sig, 0);
        // Exact -2.5 * ln(1 + 100/4) = -2.5 * ln(26) = -8.1452 nats = -133_452 Q1.14
        assert!(
            (ll_10sig - (-133_452)).abs() <= 40,
            "expected ~ -133_452, got {ll_10sig}"
        );
        // Overflow-proof even at extreme i32 bounds
        let ll_extreme = regime_student_t4_ll_q14(1_000_000, 0);
        assert!(ll_extreme < ll_10sig);
    }

    #[test]
    fn test_law1_cap_simplex_conservation_and_strict_95pct_ceiling() {
        assert!(
            LAW1_MAX_PROB_Q14 <= MAX_CERTAINTY_Q14,
            "Law 1 cap must never exceed Brick 3 MAX_CERTAINTY_Q14"
        );
        let cases: [[i16; 4]; 6] = [
            [16_381, 1, 1, 1],
            [1, 1, 1, 16_381],
            [16_000, 300, 50, 34],
            [100, 200, 500, 15_584],
            [4_096, 4_096, 4_096, 4_096],
            [0, 0, 0, 0],
        ];
        for c in cases {
            let p = enforce_law1_cap_q14(&c);
            let sum: i32 = p.iter().map(|&x| x as i32).sum();
            assert_eq!(sum, Q14_ONE, "simplex sum violated for {c:?} -> {p:?}");
            for &x in &p {
                assert!(
                    (1..=LAW1_MAX_PROB_Q14).contains(&x),
                    "Law 1 bounds violated: {x} in {p:?}"
                );
            }
        }
        // Fuzz 200 pseudo-random simplices
        let mut st = 0x51A7_C0DE_u64;
        for _ in 0..200 {
            let mut raw = [0i16; 4];
            for r in 0..4 {
                let v = splitmix64(&mut st);
                raw[r] = (v % (Q14_ONE as u64 + 1)) as i16;
            }
            let p = enforce_law1_cap_q14(&raw);
            let sum: i32 = p.iter().map(|&x| x as i32).sum();
            assert_eq!(sum, Q14_ONE);
            assert!(p.iter().all(|&x| (1..=LAW1_MAX_PROB_Q14).contains(&x)));
        }
    }

    #[test]
    fn test_calm_eliminates_absurd_entropy_sigma_and_achieves_sharp_certainty() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut reg = RegimeFilter::from_seed(&seed);
        let cfg = RegimeStepConfig::default();

        let mut last = None;
        let t0 = 1_732_600_000u64;
        for week in 0..40u64 {
            let mut shock = [0i32; NUM_FIELDS];
            let mut damper = [0i32; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                let mut h_st = week.wrapping_mul(31).wrapping_add(f as u64 + 7);
                let h = splitmix64(&mut h_st);
                shock[f] = 240 + (h % 360) as i32; // calm 1.5%..3.7% background jitter
                damper[f] = 120;
            }
            let inp = HawkesInput {
                shock_q14: shock,
                damper_q14: damper,
                timestamp_epoch: t0 + week * TAU0_SECS,
            };
            let dsnap = dyn_eng.step(&seed, &inp);
            last = Some(reg.step(&seed, &dsnap, cfg));
        }

        let snap = last.expect("40 ticks executed");
        for f in 0..NUM_FIELDS {
            let fs = &snap.fields[f];
            assert_eq!(fs.map_regime, RegimeId::Equilibrium);
            assert!(
                fs.probs_q14[0] >= 13_926, // >= 85% sharp scientific calm certainty
                "field {f} calm P(Eq) too timid: {}",
                fs.probs_q14[0]
            );
            assert!(
                fs.probs_q14[0] <= LAW1_MAX_PROB_Q14,
                "field {f} breached Law 1 ceiling"
            );
            assert!(
                fs.probs_q14[3] <= 250, // <= 1.5% Rupture in calm
                "field {f} calm P(Rupture) too high: {}",
                fs.probs_q14[3]
            );
            // Permanently buries the old 1% +/- 49% HUD entropy-as-sigma defect!
            assert!(
                fs.rupture_dirichlet_std_q14 <= 410, // <= 2.5% posterior sigma in calm
                "field {f} calm sigma_Dir too wide: {}",
                fs.rupture_dirichlet_std_q14
            );
            assert!(fs.n_eff_q14 >= 12 * Q14_ONE);
        }
    }

    #[test]
    fn test_ctmc_blind_stasis_semigroup_stationary_relaxation_and_0lsb_roundtrip() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut r_one = RegimeFilter::from_seed(&seed);
        let mut r_four = RegimeFilter::from_seed(&seed);

        // 0-LSB stasis export/restore round-trip
        let st = r_one.export_stasis();
        let mut restored = RegimeFilter::from_seed(&seed);
        restored.restore_from_stasis(&seed, &st, 0);
        assert_eq!(restored.export_stasis(), st);

        // Semigroup check: 1 x 1.0 wk vs 4 x 0.25 wk in blind stasis
        r_one.propagate_blind_stasis(&seed, Q14_ONE);
        for _ in 0..4 {
            r_four.propagate_blind_stasis(&seed, Q14_ONE / 4);
        }
        for f in 0..NUM_FIELDS {
            for r in 0..NUM_REGIMES {
                let p1 = round_shift14_i64(r_one.probs_q28()[f][r]);
                let p4 = round_shift14_i64(r_four.probs_q28()[f][r]);
                assert!(
                    (p1 - p4).abs() <= 2,
                    "CTMC semigroup drift on f={f}, r={r}: {p1} vs {p4}"
                );
            }
        }

        // Long blind stasis (100 weeks) converges smoothly toward canonical stationary ~[56.6%, 23.9%, 13.9%, 5.6%]
        let mut r_long = RegimeFilter::from_seed(&seed);
        for _ in 0..10 {
            r_long.propagate_blind_stasis(&seed, 10 * Q14_ONE);
        }
        let p0 = round_shift14_i64(r_long.probs_q28()[0][0]);
        let p3 = round_shift14_i64(r_long.probs_q28()[0][3]);
        assert!(
            (8_900..=9_700).contains(&p0),
            "stationary Eq out of band: {p0}"
        );
        assert!(
            (700..=1_150).contains(&p3),
            "stationary Rup out of band: {p3}"
        );
    }

    #[test]
    fn test_progressive_crisis_escalates_and_damper_recovers_cleanly() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut reg = RegimeFilter::from_seed(&seed);
        let cfg = RegimeStepConfig::default();
        let t0 = 1_732_600_000u64;

        let mut peak_rup = 0i16;
        let mut saw_pretip = false;
        // 10 calm weeks, 18 crisis escalation weeks across 4 coupled axes, 16 recovery weeks
        for week in 0..44u64 {
            let mut shock = [250i32; NUM_FIELDS];
            let mut damper = [0i32; NUM_FIELDS];
            if (10..28).contains(&week) {
                let ramp = ((week - 10) as i32) * 550;
                shock[0] = 5_000 + ramp;
                shock[1] = 4_800 + ramp;
                shock[2] = 4_600 + ramp;
                shock[6] = 4_400 + ramp;
            } else if week >= 28 {
                damper = [12_000; NUM_FIELDS];
            }
            let inp = HawkesInput {
                shock_q14: shock,
                damper_q14: damper,
                timestamp_epoch: t0 + week * TAU0_SECS,
            };
            let dsnap = dyn_eng.step(&seed, &inp);
            let rsnap = reg.step(&seed, &dsnap, cfg);
            if rsnap.fields[0].map_regime == RegimeId::PreTipping {
                saw_pretip = true;
            }
            if rsnap.fields[0].probs_q14[3] > peak_rup {
                peak_rup = rsnap.fields[0].probs_q14[3];
            }
            // Law 1 never breached at any tick
            for f in 0..NUM_FIELDS {
                assert!(
                    rsnap.fields[f]
                        .probs_q14
                        .iter()
                        .all(|&p| p <= LAW1_MAX_PROB_Q14)
                );
            }
            if week == 43 {
                assert_eq!(
                    rsnap.fields[0].map_regime,
                    RegimeId::Equilibrium,
                    "damper cooling must return field 0 to Equilibrium, got {:?}",
                    rsnap.fields[0].probs_q14
                );
            }
        }
        assert!(saw_pretip, "progressive ramp must pass through PreTipping");
        assert!(
            peak_rup >= 11_469 && peak_rup <= LAW1_MAX_PROB_Q14, // >= 70% and <= 95%
            "peak crisis Rupture certainty out of band: {peak_rup}"
        );
    }

    #[test]
    fn test_algebraic_barrier_damps_subcritical_spike_and_vanishes_at_bifurcation() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_sub = DynamicsEngine::new();
        let mut reg_bar = RegimeFilter::from_seed(&seed);
        let mut reg_nobar = RegimeFilter::from_seed(&seed);
        let t0 = 1_732_600_000u64;

        // Single-field strong spike while global system remains algebraically subcritical
        let mut max_rup_bar = 0i16;
        let mut max_rup_nobar = 0i16;
        let mut saw_positive_barrier = false;
        for week in 0..16u64 {
            let mut shock = [180i32; NUM_FIELDS];
            if (6..12).contains(&week) {
                shock[0] = 11_500; // loud localized spike on field 0 only
            }
            let dsnap = dyn_sub.step(
                &seed,
                &HawkesInput {
                    shock_q14: shock,
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let s_bar = reg_bar.step(
                &seed,
                &dsnap,
                RegimeStepConfig {
                    observation_confidence_q14: Q14_ONE_I16,
                    use_bifurcation_barrier: true,
                },
            );
            let s_no = reg_nobar.step(
                &seed,
                &dsnap,
                RegimeStepConfig {
                    observation_confidence_q14: Q14_ONE_I16,
                    use_bifurcation_barrier: false,
                },
            );
            if s_bar.fields[0].alg_barrier_q14 > 0 {
                saw_positive_barrier = true;
            }
            max_rup_bar = max_rup_bar.max(s_bar.fields[0].probs_q14[3]);
            max_rup_nobar = max_rup_nobar.max(s_no.fields[0].probs_q14[3]);
        }
        assert!(
            saw_positive_barrier,
            "subcritical single-field spike must activate barrier"
        );
        assert!(
            max_rup_bar < max_rup_nobar,
            "algebraic barrier must damp subcritical Rupture: {max_rup_bar} vs {max_rup_nobar}"
        );

        // Supercritical multi-field cascade: barrier must vanish to exact 0
        let mut dyn_sup = DynamicsEngine::new();
        let mut saw_zero_at_bif = false;
        for week in 0..20u64 {
            let dsnap = dyn_sup.step(
                &seed,
                &HawkesInput {
                    shock_q14: [12_000; NUM_FIELDS],
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            if dsnap.bifurcation.saddle_node_crossed || dsnap.hawkes.rho_eff_q14 >= Q14_ONE {
                assert_eq!(compute_algebraic_barrier_q14(&dsnap, 0), 0);
                saw_zero_at_bif = true;
            }
        }
        assert!(saw_zero_at_bif, "test cascade must cross bifurcation");
    }

    #[test]
    fn test_law1_starvation_abstention_decays_neff_and_widens_sigma() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut reg = RegimeFilter::from_seed(&seed);
        let t0 = 1_732_600_000u64;

        // 20 weeks of steady corroborated calm to build high N_eff and tight sigma
        let mut pre_starve_neff = 0;
        let mut pre_starve_sig = 0;
        for week in 0..20u64 {
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: [250; NUM_FIELDS],
                    damper_q14: [100; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let rsnap = reg.step(&seed, &dsnap, RegimeStepConfig::default());
            pre_starve_neff = rsnap.fields[0].n_eff_q14;
            pre_starve_sig = rsnap.fields[0].rupture_dirichlet_std_q14;
        }

        // 15 weeks of sensor blackout (confidence below seed.genome.silence_gate_q14)
        let mut post_starve_neff = pre_starve_neff;
        let mut post_starve_sig = pre_starve_sig;
        for week in 20..35u64 {
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: [250; NUM_FIELDS],
                    damper_q14: [100; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let rsnap = reg.step(
                &seed,
                &dsnap,
                RegimeStepConfig {
                    observation_confidence_q14: 0,
                    use_bifurcation_barrier: true,
                },
            );
            assert!(rsnap.starved);
            post_starve_neff = rsnap.fields[0].n_eff_q14;
            post_starve_sig = rsnap.fields[0].rupture_dirichlet_std_q14;
        }

        assert!(
            post_starve_neff < pre_starve_neff,
            "starvation must decay Dirichlet N_eff: {post_starve_neff} vs {pre_starve_neff}"
        );
        assert!(
            post_starve_sig > pre_starve_sig,
            "starvation must honestly widen epistemic sigma: {post_starve_sig} vs {pre_starve_sig}"
        );
    }
}
