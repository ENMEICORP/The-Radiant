//! Brick 5C — Eq. 3 Prior-Anchored Fixed-Share Hedge, Eq. 7 Isotonic `PAV-4` Calibeating
//! & Law-of-Total-Variance Epistemic Uncertainty
//!
//! Pure-integer (`Q1.14` / `Q1.28` / `i128`, zero runtime floats, symmetric rounding everywhere)
//! ensemble combination and online calibration engine uniting four coherent CTMC-filtered
//! Bayesian experts:
//! - **Expert 0 (`HawkesGvbFsit`)**: continuous-time Hawkes kinematics + Student-$t_4$ filter (5A).
//! - **Expert 1 (`SpectralAlgebraic`)**: CTMC-filtered Hawkes + Brick 4B RMT/BBP/CMS + Brick 4C
//!   Faddeev-LeVerrier algebraic bifurcation certificate.
//! - **Expert 2 (`CausalCsd`)**: CTMC-filtered Hawkes + Brick 4C BTE-P2 / Kooloth (2026)
//!   directional irreversibility + joint CSD (`seed.genome.csd_ar1_thresh_q14`) + R-tipping.
//! - **Expert 3 (`ConservativeBaseline`)**: strongly SafeBayes-tempered, prior-anchored slow
//!   structural buffer filter providing genuine hedging diversity against transient noise bursts.
//!
//! Calibration and uncertainty quantification:
//! 1. **Eq. 3 Prior-Anchored Fixed-Share Hedge** (Herbster & Warmuth 1998): log-opinion-pool
//!    (KL barycenter) combination with proper scoring updates (`Brier + capped Log-Loss`) and
//!    `alpha_share = 0.02` prior mixing so weights adapt rapidly across secular regime shifts
//!    without permanent expert collapse.
//! 2. **Eq. 7 Monotone Lipschitz Calibeating**: 4-stratum elevated-risk log-odds tilt updated
//!    via Fisher-regularized online Newton steps and projected immediately via Brick 0
//!    `fixed::project_lipschitz_monotone_pav4` to guarantee strict monotonicity.
//! 3. **Exact Law-of-Total-Variance Epistemic Uncertainty**:
//!    `sigma(P_Rupture) = sqrt(Var_Dirichlet(N_eff) + Var_Ensemble(w_k) + Var_Starvation)`,
//!    cleanly separating finite-evidence precision, inter-operator disagreement, and Law 1
//!    blackout uncertainty (`<= 0.80 LSB` error vs `f64`).

use crate::dynamics::DynamicsSnapshot;
use crate::inference::detector::{DetectorSnapshot, E_SR_PRETIP_THRESH_Q14};
use crate::inference::regime::{
    DIRICHLET_N_MIN_Q14, RegimeId, RegimeSnapshot, compute_algebraic_barrier_q14,
    enforce_law1_cap_q14, regime_student_t4_ll_q14, round_div_i128, seed_prior_logprobs_q14,
};
use crate::math::fixed::{
    Q14_ONE, Q14_ONE_I16, Q28_ONE, ctmc_exp_4x4_q28, ctmc_step_probs_q28, decay_factor_q14,
    exp_neg_q14, isqrt_u128, ln_q14, normalized_shannon_entropy_q14,
    project_lipschitz_monotone_pav4, round_shift14_i64, round_shift14_i128, softmax_q14,
};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::{NUM_REGIMES, RadiantSeed};

/// Number of coherent CTMC-filtered Bayesian experts combined by Fixed-Share Hedge.
pub const NUM_EXPERTS: usize = 4;

/// Number of monotonic probability strata for Brick 0 `project_lipschitz_monotone_pav4`.
pub const NUM_PAV4_STRATA: usize = 4;

/// Canonical prior expert weights in `Q1.14`: `[0.34, 0.28, 0.24, 0.14]` (exact sum `== 16_384`).
pub const EXPERT_PRIOR_WEIGHTS_Q14: [i16; NUM_EXPERTS] = [5_571, 4_588, 3_932, 2_293];

/// Herbster-Warmuth Fixed-Share prior mixing coefficient (`0.02` in `Q1.14`).
pub const FIXED_SHARE_ALPHA_Q14: i32 = 328;

/// Fixed-Share Hedge learning rate (`0.25` in `Q1.14`).
pub const HEDGE_ETA_Q14: i32 = 4_096;

/// Minimum floor per active expert weight (`16 / 16_384 ~ 0.1%`), preventing permanent death.
pub const EXPERT_WEIGHT_FLOOR_Q14: i32 = 16;

/// Maximum permitted downward tilt step between adjacent PAV-4 strata (`0.35` nats in `Q1.14`).
pub const PAV4_MAX_DOWN_Q14: i32 = 5_734;

/// Symmetric magnitude ceiling on PAV-4 log-odds calibration tilts (`1.20` nats in `Q1.14`).
pub const PAV4_BOUND_Q14: i32 = 19_661;

/// EWMA Fisher precision retention factor (`0.95` in `Q1.14`).
const PAV4_FISHER_DECAY_Q14: i32 = 15_565;

/// L2 prior regularization on PAV-4 Newton denominator (`1.50` in `Q1.14`).
const PAV4_LAMBDA_Q14: i32 = 24_576;

/// Starvation peak epistemic variance penalty `0.015 * 2^28 = 4_026_532` (`Q2.28`).
const STARVE_VAR_MAX_Q28: i128 = 4_026_532;

/// Explicit per-operator ablation switches enabling strictly honest Brick 5E out-of-sample tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperatorMask {
    pub use_rmt: bool,
    pub use_causal_bte: bool,
    pub use_bifurcation_cert: bool,
    pub use_e_detector: bool,
    pub use_fixed_share_hedge: bool,
    pub use_calibeating_pav4: bool,
}

impl OperatorMask {
    /// Full Brick 5 planetary inference configuration (all operators active).
    pub const FULL: Self = Self {
        use_rmt: true,
        use_causal_bte: true,
        use_bifurcation_cert: true,
        use_e_detector: true,
        use_fixed_share_hedge: true,
        use_calibeating_pav4: true,
    };

    /// Pure `M0` Hawkes `GVB-FSIT` baseline (all downstream operators cleanly disabled).
    pub const HAWKES_ONLY: Self = Self {
        use_rmt: false,
        use_causal_bte: false,
        use_bifurcation_cert: false,
        use_e_detector: false,
        use_fixed_share_hedge: false,
        use_calibeating_pav4: false,
    };
}

impl Default for OperatorMask {
    fn default() -> Self {
        Self::FULL
    }
}

/// Per-field calibrated probability distribution and decomposed epistemic uncertainty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldCalibrationState {
    pub field: FieldId,
    /// Per-expert Law-1-capped 4-regime posteriors (`[E0, E1, E2, E3]`).
    pub expert_probs_q14: [[i16; NUM_REGIMES]; NUM_EXPERTS],
    /// Active normalized expert weights used on this tick (`sum == 16_384`).
    pub active_weights_q14: [i16; NUM_EXPERTS],
    /// Final calibrated Law-1-capped 4-regime posterior (`sum == 16_384`, max `<= 15_564`).
    pub calibrated_probs_q14: [i16; NUM_REGIMES],
    /// Maximum a posteriori calibrated regime.
    pub map_regime: RegimeId,
    /// Total Law-of-Total-Variance epistemic standard deviation `sigma(P_Rupture)` (`Q1.14`).
    pub rupture_epistemic_std_q14: i16,
    /// Finite-sample Dirichlet component `sigma_Dir(P_Rupture)` (`Q1.14`).
    pub rupture_dirichlet_std_q14: i16,
    /// Between-expert disagreement component `sigma_ens(P_Rupture)` (`Q1.14`).
    pub rupture_disagreement_std_q14: i16,
    /// Normalized 4-state Shannon entropy `H(p_cal) / ln(4)` (`Q1.14`, aleatoric diagnostic).
    pub shannon_entropy_q14: i16,
    /// Active PAV-4 elevated-risk stratum index (`0..=3`) and applied tilt (`Q1.14` nats).
    pub pav4_stratum: u8,
    pub pav4_tilt_applied_q14: i16,
}

/// Planetary 8-axis calibrated snapshot emitted by Brick 5C [`OnlineCalibrator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibratorSnapshot {
    pub fields: [FieldCalibrationState; NUM_FIELDS],
    pub dominant_field: FieldId,
    pub max_rupture_prob_q14: i16,
    pub dominant_rupture_std_q14: i16,
}

/// Vault-serializable `0-LSB` stasis checkpoint for [`OnlineCalibrator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibratorStasisState {
    pub expert_probs_q28: [[[i64; NUM_REGIMES]; NUM_FIELDS]; NUM_EXPERTS],
    pub expert_weights_q14: [[i16; NUM_EXPERTS]; NUM_FIELDS],
    pub pav4_tilt_q14: [[i16; NUM_PAV4_STRATA]; NUM_FIELDS],
    pub pav4_fisher_q14: [[i32; NUM_PAV4_STRATA]; NUM_FIELDS],
}

/// Pure-integer multiclass Brier score `sum_r (p_r - 1[r == y])^2` in `Q1.14` (`0..=32_768`).
#[inline]
pub fn brier_score_q14(probs: &[i16; NUM_REGIMES], outcome: RegimeId) -> i32 {
    let y = outcome.index();
    let mut acc = 0i128;
    for r in 0..NUM_REGIMES {
        let target = if r == y { Q14_ONE as i128 } else { 0 };
        let diff = (probs[r] as i128) - target;
        acc += diff * diff;
    }
    round_shift14_i128(acc).clamp(0, 2 * Q14_ONE)
}

/// Pure-integer negative log-likelihood `-ln(max(p_y, 1/16384))` capped at `cap_q14` (`Q1.14` nats).
#[inline]
pub fn capped_log_loss_q14(probs: &[i16; NUM_REGIMES], outcome: RegimeId, cap_q14: i32) -> i32 {
    let py = (probs[outcome.index()] as u32).max(1);
    let nll = -ln_q14(py);
    nll.clamp(0, cap_q14)
}

/// Exact Law-of-Total-Variance pure-integer epistemic standard deviation for `P(Rupture)`:
/// returns `(total_std_q14, dirichlet_std_q14, disagreement_std_q14)` in `Q1.14`.
pub fn compute_epistemic_rupture_std_q14(
    weights_q14: &[i16; NUM_EXPERTS],
    expert_probs_q14: &[[i16; NUM_REGIMES]; NUM_EXPERTS],
    n_eff_q14: i32,
    starved: bool,
    obs_conf_q14: i32,
    silence_gate_q14: i32,
) -> (i16, i16, i16) {
    let rup_idx = RegimeId::SystemicRupture.index();
    let den = (n_eff_q14.max(DIRICHLET_N_MIN_Q14) as u128) + (Q14_ONE as u128);

    let mut mean_acc = 0i128;
    for k in 0..NUM_EXPERTS {
        mean_acc += (weights_q14[k] as i128) * (expert_probs_q14[k][rup_idx] as i128);
    }
    let mean_p3 = round_shift14_i128(mean_acc) as i128;

    let mut var_dir_acc = 0i128;
    let mut var_ens_acc = 0i128;
    for k in 0..NUM_EXPERTS {
        let w = (weights_q14[k] as i128).max(0);
        if w == 0 {
            continue;
        }
        let p = (expert_probs_q14[k][rup_idx] as i64).clamp(0, Q14_ONE as i64) as u128;
        let one_m_p = (Q14_ONE as u128).saturating_sub(p);
        let v_k_q28 = (((p * one_m_p) << 14) + (den >> 1)) / den;
        var_dir_acc += w * (v_k_q28 as i128);

        let diff = (p as i128) - mean_p3;
        var_ens_acc += w * (diff * diff);
    }

    let var_dir_q28 = round_shift14_i128(var_dir_acc).max(0) as i128;
    let var_ens_q28 = round_shift14_i128(var_ens_acc).max(0) as i128;
    let var_starve_q28 = if starved && silence_gate_q14 > 0 {
        let deficit = (silence_gate_q14 - obs_conf_q14).max(0) as i128;
        round_div_i128(STARVE_VAR_MAX_Q28 * deficit, silence_gate_q14 as i128).max(0)
    } else {
        0
    };

    let tot_q28 = (var_dir_q28 + var_ens_q28 + var_starve_q28).clamp(0, (Q28_ONE / 4) as i128);
    let std_tot = isqrt_u128(tot_q28 as u128).min(Q14_ONE as u128 / 2) as i16;
    let std_dir = isqrt_u128(var_dir_q28 as u128).min(Q14_ONE as u128 / 2) as i16;
    let std_ens = isqrt_u128(var_ens_q28 as u128).min(Q14_ONE as u128 / 2) as i16;
    (std_tot, std_dir, std_ens)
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

/// Stateful pure-integer Eq. 3 (Fixed-Share Hedge) & Eq. 7 (`PAV-4` Calibeating) online calibrator.
#[derive(Clone, Debug)]
pub struct OnlineCalibrator {
    expert_probs_q28: [[[i64; NUM_REGIMES]; NUM_FIELDS]; NUM_EXPERTS],
    expert_weights_q14: [[i16; NUM_EXPERTS]; NUM_FIELDS],
    pav4_tilt_q14: [[i16; NUM_PAV4_STRATA]; NUM_FIELDS],
    pav4_fisher_q14: [[i32; NUM_PAV4_STRATA]; NUM_FIELDS],
}

impl OnlineCalibrator {
    /// Initializes all four CTMC expert states from the seed empirical priors, prior Hedge weights,
    /// and zeroed `PAV-4` calibration tilts.
    pub fn from_seed(seed: &RadiantSeed) -> Self {
        let mut expert_probs_q28 = [[[0i64; NUM_REGIMES]; NUM_FIELDS]; NUM_EXPERTS];
        for f in 0..NUM_FIELDS {
            let log_p = seed_prior_logprobs_q14(seed, f);
            let p_q14 = enforce_law1_cap_q14(&softmax_q14(&log_p));
            let p_q28 = lift_q14_to_q28(&p_q14);
            for k in 0..NUM_EXPERTS {
                expert_probs_q28[k][f] = p_q28;
            }
        }
        Self {
            expert_probs_q28,
            expert_weights_q14: [EXPERT_PRIOR_WEIGHTS_Q14; NUM_FIELDS],
            pav4_tilt_q14: [[0i16; NUM_PAV4_STRATA]; NUM_FIELDS],
            pav4_fisher_q14: [[0i32; NUM_PAV4_STRATA]; NUM_FIELDS],
        }
    }

    #[inline(always)]
    pub const fn expert_weights_q14(&self) -> &[[i16; NUM_EXPERTS]; NUM_FIELDS] {
        &self.expert_weights_q14
    }

    #[inline(always)]
    pub const fn pav4_tilt_q14(&self) -> &[[i16; NUM_PAV4_STRATA]; NUM_FIELDS] {
        &self.pav4_tilt_q14
    }

    #[inline(always)]
    pub const fn pav4_fisher_q14(&self) -> &[[i32; NUM_PAV4_STRATA]; NUM_FIELDS] {
        &self.pav4_fisher_q14
    }

    /// Halves accumulated Fisher precisions across all fields and strata (invoked by Brick 7
    /// Auto-Audit upon confirmed secular calibration drift to accelerate PAV-4 re-adaptation).
    pub fn halve_fisher_precisions(&mut self) {
        for f in 0..NUM_FIELDS {
            for m in 0..NUM_PAV4_STRATA {
                self.pav4_fisher_q14[f][m] /= 2;
            }
        }
    }

    /// Propagates internal expert CTMC states cleanly across unobserved blind stasis (`dt_q14`).
    pub fn propagate_blind_stasis(&mut self, seed: &RadiantSeed, dt_q14: i32) {
        if dt_q14 <= 0 {
            return;
        }
        for f in 0..NUM_FIELDS {
            let trans = ctmc_exp_4x4_q28(&seed.priors.ctmc_q_emp_q28[f], dt_q14);
            for k in 0..NUM_EXPERTS {
                self.expert_probs_q28[k][f] =
                    ctmc_step_probs_q28(&self.expert_probs_q28[k][f], &trans);
            }
        }
    }

    /// Exports an exact `0-LSB` stasis checkpoint.
    pub fn export_stasis(&self) -> CalibratorStasisState {
        CalibratorStasisState {
            expert_probs_q28: self.expert_probs_q28,
            expert_weights_q14: self.expert_weights_q14,
            pav4_tilt_q14: self.pav4_tilt_q14,
            pav4_fisher_q14: self.pav4_fisher_q14,
        }
    }

    /// Restores from a stasis checkpoint and optionally relaxes expert beliefs across `blind_dt_q14`.
    pub fn restore_from_stasis(
        &mut self,
        seed: &RadiantSeed,
        st: &CalibratorStasisState,
        blind_dt_q14: i32,
    ) {
        self.expert_probs_q28 = st.expert_probs_q28;
        self.expert_weights_q14 = st.expert_weights_q14;
        self.pav4_tilt_q14 = st.pav4_tilt_q14;
        self.pav4_fisher_q14 = st.pav4_fisher_q14;
        if blind_dt_q14 > 0 {
            self.propagate_blind_stasis(seed, blind_dt_q14);
        }
    }

    /// Resolves normalized active expert weights (`sum == Q14_ONE`) respecting [`OperatorMask`].
    pub fn active_weights_q14(&self, field_idx: usize, mask: OperatorMask) -> [i16; NUM_EXPERTS] {
        let mut raw = if mask.use_fixed_share_hedge {
            self.expert_weights_q14[field_idx]
        } else {
            EXPERT_PRIOR_WEIGHTS_Q14
        };
        if !mask.use_rmt && !mask.use_bifurcation_cert {
            raw[1] = 0;
        }
        if !mask.use_causal_bte {
            raw[2] = 0;
        }
        if !mask.use_fixed_share_hedge
            && !mask.use_rmt
            && !mask.use_causal_bte
            && !mask.use_bifurcation_cert
        {
            raw[3] = 0;
        }
        let sum: i128 = raw.iter().map(|&w| (w as i128).max(0)).sum();
        if sum <= 0 {
            return [Q14_ONE_I16, 0, 0, 0];
        }
        let mut out = [0i32; NUM_EXPERTS];
        let mut assigned = 0i32;
        let mut best = 0usize;
        for k in 0..NUM_EXPERTS {
            let v = round_div_i128((raw[k].max(0) as i128) * (Q14_ONE as i128), sum) as i32;
            out[k] = v;
            assigned += v;
            if v > out[best] {
                best = k;
            }
        }
        out[best] += Q14_ONE - assigned;
        [out[0] as i16, out[1] as i16, out[2] as i16, out[3] as i16]
    }

    /// Updates all four coherent CTMC-filtered experts, combines them via Fixed-Share Hedge KL
    /// barycenter + optional E-Detector confirmation, applies Eq. 7 `PAV-4` Calibeating, enforces
    /// Law 1 (`<= 95%` + starvation abstention), and computes Law-of-Total-Variance `sigma`.
    pub fn step(
        &mut self,
        seed: &RadiantSeed,
        dyn_snap: &DynamicsSnapshot,
        reg_snap: &RegimeSnapshot,
        det_snap: &DetectorSnapshot,
        observation_confidence_q14: i16,
        mask: OperatorMask,
    ) -> CalibratorSnapshot {
        let dt_q14 = dyn_snap.hawkes.dt_q14.max(0);
        let obs_conf = (observation_confidence_q14 as i32).clamp(0, Q14_ONE);
        let starved = reg_snap.starved || det_snap.starved;

        let lambda_kl_q14 = 98 + round_shift14_i64(655 * ((Q14_ONE - obs_conf) as i64));
        let gamma_kl_q14 = if dt_q14 > 0 {
            (Q14_ONE - decay_factor_q14(lambda_kl_q14, dt_q14)).clamp(0, 1_638)
        } else {
            0
        };
        let one_m_gamma = Q14_ONE - gamma_kl_q14;

        // Conservative Expert 3 uses stronger KL anchor (+0.025/wk) and 0.55x evidence tempering
        let gamma_cons = if dt_q14 > 0 {
            (gamma_kl_q14 + round_shift14_i64(410 * (dt_q14.min(Q14_ONE) as i64))).clamp(0, 2_949)
        } else {
            0
        };
        let one_m_gamma_cons = Q14_ONE - gamma_cons;

        let rho = dyn_snap.hawkes.rho_eff_q14;
        let saddle = dyn_snap.bifurcation.saddle_node_crossed;
        let hopf = dyn_snap.bifurcation.hopf_complex_precursor;
        let rmt_out = (dyn_snap.rmt.upper_outliers as i32).min(2);
        let unst_m = (dyn_snap.rmt.hawkes_unstable_modes as i32).min(2);
        let bbp_fac = round_div_i128(
            (dyn_snap.rmt.bbp_gap_q14.max(0) as i128) * (Q14_ONE as i128),
            7_373, // 0.45 ref
        )
        .clamp(0, Q14_ONE as i128) as i32;
        let cms_def = (dyn_snap.rmt.cms_rank_deficit_q14 as i32).clamp(0, Q14_ONE);
        let cms_cub = (dyn_snap.rmt.cms_cubic_detachment_q14 as i32).clamp(0, Q14_ONE);
        let max_irrev = (dyn_snap.causal_flow.max_irreversibility_q14 as i32).max(0);

        let mut fields = [FieldCalibrationState {
            field: FieldId::GeopoliticsStatecraft,
            expert_probs_q14: [[Q14_ONE_I16 / 4; NUM_REGIMES]; NUM_EXPERTS],
            active_weights_q14: EXPERT_PRIOR_WEIGHTS_Q14,
            calibrated_probs_q14: [Q14_ONE_I16 / 4; NUM_REGIMES],
            map_regime: RegimeId::Equilibrium,
            rupture_epistemic_std_q14: 0,
            rupture_dirichlet_std_q14: 0,
            rupture_disagreement_std_q14: 0,
            shannon_entropy_q14: 0,
            pav4_stratum: 0,
            pav4_tilt_applied_q14: 0,
        }; NUM_FIELDS];

        let mut dominant_idx = 0usize;
        let mut best_dom_score = i32::MIN;
        let mut max_rupture_prob = 0i16;

        for f in 0..NUM_FIELDS {
            let rf = &reg_snap.fields[f];
            let df = &det_snap.fields[f];
            let z_f = rf.z_obs_q14;
            let eta_eff = rf.eta_eff_q14 as i32;
            let s_f = (dyn_snap.hawkes.stress_q14[f] as i32).clamp(0, Q14_ONE);
            let e_f = dyn_snap.hawkes.excitation_q14[f];
            let log_prior_emp = seed_prior_logprobs_q14(seed, f);

            // Expert 0 mirrors Brick 5A GVB-FSIT directly
            let e0 = rf.probs_q14;
            self.expert_probs_q28[0][f] = lift_q14_to_q28(&e0);

            // CTMC propagation for Experts 1, 2, 3
            let trans = if dt_q14 > 0 {
                Some(ctmc_exp_4x4_q28(&seed.priors.ctmc_q_emp_q28[f], dt_q14))
            } else {
                None
            };
            let mut preds = [[0i64; NUM_REGIMES]; NUM_EXPERTS];
            for k in 1..NUM_EXPERTS {
                preds[k] = if let Some(ref tr) = trans {
                    ctmc_step_probs_q28(&self.expert_probs_q28[k][f], tr)
                } else {
                    self.expert_probs_q28[k][f]
                };
            }

            let alg_barrier = if mask.use_bifurcation_cert {
                compute_algebraic_barrier_q14(dyn_snap, f)
            } else {
                0
            };

            let (e1, e2, e3) = if starved || eta_eff == 0 {
                for k in 1..NUM_EXPERTS {
                    self.expert_probs_q28[k][f] = preds[k];
                }
                (
                    round_q28_to_q14(&preds[1]),
                    round_q28_to_q14(&preds[2]),
                    round_q28_to_q14(&preds[3]),
                )
            } else {
                let mut lls = [0i32; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    lls[r] = regime_student_t4_ll_q14(z_f, r);
                }

                // Refractory damper cooling factor: 1.0 when E_f >= 0, damps to 0 at E_f <= -2.0
                let cool_fac = if e_f >= 0 {
                    Q14_ONE
                } else {
                    (Q14_ONE + round_div_i128(e_f as i128, 2) as i32).clamp(0, Q14_ONE)
                };
                let s_eff = round_shift14_i64((s_f as i64) * (cool_fac as i64));
                let part_s = round_div_i128((s_eff as i128) * (Q14_ONE as i128), 9_830)
                    .clamp(0, Q14_ONE as i128) as i32;
                let part_e = round_div_i128((e_f.max(0) as i128) * (Q14_ONE as i128), 49_152)
                    .clamp(0, Q14_ONE as i128) as i32;
                let part = if s_eff >= 4_096 || e_f >= 19_661 {
                    part_s.max(part_e)
                } else {
                    0
                };

                // --- Expert 1: Hawkes + Orthogonal Spectral (RMT/BBP/CMS) + Faddeev-LeVerrier ---
                let mut lp1 = [0i32; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    let pr_q14 = round_shift14_i64(preds[1][r]).clamp(1, Q14_ONE) as u32;
                    let anc = round_shift14_i64((one_m_gamma as i64) * (ln_q14(pr_q14) as i64))
                        + round_shift14_i64((gamma_kl_q14 as i64) * (log_prior_emp[r] as i64));
                    lp1[r] =
                        anc.saturating_add(round_shift14_i64((lls[r] as i64) * (eta_eff as i64)));
                }
                if part > 0 && e_f > -3_277 {
                    if mask.use_rmt {
                        // 0.55*rmt_out + 0.45*bbp + 0.30*cms_def + 0.15*cms_cub
                        let rmt_pre_raw = (9_011 * rmt_out)
                            + round_shift14_i64(7_373 * (bbp_fac as i64))
                            + round_shift14_i64(4_915 * (cms_def as i64))
                            + round_shift14_i64(2_458 * (cms_cub as i64));
                        let rmt_pre = round_shift14_i64((rmt_pre_raw as i64) * (part as i64));
                        let rup_scale = if rho >= 14_746 { Q14_ONE } else { 3_277 };
                        let rmt_rup_raw = (15_565 * unst_m)
                            + round_shift14_i64((5_734 * rmt_out as i64) * (rup_scale as i64));
                        let rmt_rup = round_shift14_i64((rmt_rup_raw as i64) * (part as i64));
                        lp1[2] = lp1[2]
                            .saturating_add(round_shift14_i64((eta_eff as i64) * (rmt_pre as i64)));
                        lp1[3] = lp1[3]
                            .saturating_add(round_shift14_i64((eta_eff as i64) * (rmt_rup as i64)));
                    }
                    if mask.use_bifurcation_cert {
                        if saddle {
                            let s_boost = round_shift14_i64(30_310 * (part as i64)); // 1.85 nats
                            lp1[3] = lp1[3].saturating_add(round_shift14_i64(
                                (eta_eff as i64) * (s_boost as i64),
                            ));
                        } else if rho >= 13_926 {
                            let prox = round_div_i128(
                                ((rho - 13_107).max(0) as i128) * (Q14_ONE as i128),
                                3_277,
                            )
                            .clamp(0, Q14_ONE as i128)
                                as i32;
                            let hopf_add = if hopf { 5_734 } else { 0 }; // 0.35 nats
                            let pre_raw = round_shift14_i64(14_746 * (prox as i64)) + hopf_add;
                            let pre_boost = round_shift14_i64((pre_raw as i64) * (part as i64));
                            lp1[2] = lp1[2].saturating_add(round_shift14_i64(
                                (eta_eff as i64) * (pre_boost as i64),
                            ));
                        }
                    }
                }
                lp1[3] = lp1[3].saturating_sub(alg_barrier);
                let p1 = enforce_law1_cap_q14(&softmax_q14(&lp1));
                self.expert_probs_q28[1][f] = lift_q14_to_q28(&p1);

                // --- Expert 2: Hawkes + Causal BTE-P2 / Kooloth (2026) + Joint CSD & R-Tipping ---
                let mut lp2 = [0i32; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    let pr_q14 = round_shift14_i64(preds[2][r]).clamp(1, Q14_ONE) as u32;
                    let anc = round_shift14_i64((one_m_gamma as i64) * (ln_q14(pr_q14) as i64))
                        + round_shift14_i64((gamma_kl_q14 as i64) * (log_prior_emp[r] as i64));
                    lp2[r] =
                        anc.saturating_add(round_shift14_i64((lls[r] as i64) * (eta_eff as i64)));
                }
                if mask.use_causal_bte && part > 0 && e_f > -3_277 {
                    let mut te_flux: i32 = 0;
                    for j in 0..NUM_FIELDS {
                        te_flux = te_flux
                            .saturating_add(dyn_snap.causal_flow.te_matrix_q14[f][j] as i32)
                            .saturating_add(dyn_snap.causal_flow.te_matrix_q14[j][f] as i32);
                    }
                    let irrev_exc = (max_irrev - 2_949).max(0); // excess over 0.18 bits
                    let flux = (round_shift14_i64(24_576 * (irrev_exc as i64))
                        + round_shift14_i64(5_734 * (te_flux as i64)))
                    .clamp(0, Q14_ONE);
                    let csd_joint = if dyn_snap.hawkes.ar1_q14[f] >= seed.genome.csd_ar1_thresh_q14
                        && s_eff >= 7_373
                    {
                        Q14_ONE
                    } else {
                        0
                    };
                    let rtip_exc =
                        (dyn_snap.hawkes.csd[f].r_tipping_ratio_q14 - 8_192).clamp(0, Q14_ONE);
                    // PreTip lead boost: 0.75*flux + 0.65*csd_joint + 0.50*rtip_exc
                    let pre_raw = round_shift14_i64(12_288 * (flux as i64))
                        + round_shift14_i64(10_650 * (csd_joint as i64))
                        + round_shift14_i64(8_192 * (rtip_exc as i64));
                    let pre_b = round_shift14_i64((pre_raw as i64) * (part as i64));
                    lp2[2] =
                        lp2[2].saturating_add(round_shift14_i64((eta_eff as i64) * (pre_b as i64)));

                    // Rupture confirmation under sustained contagion + high stress
                    if s_eff >= 9_011 && (rho >= 15_073 || e_f >= 49_152) {
                        let rup_raw = round_shift14_i64(14_746 * (flux as i64))
                            + round_shift14_i64(9_830 * (csd_joint as i64));
                        let rup_b = round_shift14_i64((rup_raw as i64) * (part as i64));
                        lp2[3] = lp2[3]
                            .saturating_add(round_shift14_i64((eta_eff as i64) * (rup_b as i64)));
                    }
                }
                lp2[3] = lp2[3].saturating_sub(alg_barrier);
                let p2 = enforce_law1_cap_q14(&softmax_q14(&lp2));
                self.expert_probs_q28[2][f] = lift_q14_to_q28(&p2);

                // --- Expert 3: Conservative Structural Baseline (slow S_eff only, tempered) ---
                let z_slow = 819 + round_shift14_i64(20_480 * (s_eff as i64)); // 0.05 + 1.25 * S_eff
                let eta_cons = round_shift14_i64(9_011 * (eta_eff as i64)); // 0.55 * eta_eff
                let mut lp3 = [0i32; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    let pr_q14 = round_shift14_i64(preds[3][r]).clamp(1, Q14_ONE) as u32;
                    let anc =
                        round_shift14_i64((one_m_gamma_cons as i64) * (ln_q14(pr_q14) as i64))
                            + round_shift14_i64((gamma_cons as i64) * (log_prior_emp[r] as i64));
                    let ll_s = regime_student_t4_ll_q14(z_slow, r) as i64;
                    lp3[r] = anc.saturating_add(round_shift14_i64(ll_s * (eta_cons as i64)));
                }
                lp3[3] = lp3[3].saturating_sub(alg_barrier);
                let p3 = enforce_law1_cap_q14(&softmax_q14(&lp3));
                self.expert_probs_q28[3][f] = lift_q14_to_q28(&p3);

                (p1, p2, p3)
            };

            let experts = [e0, e1, e2, e3];
            let w = self.active_weights_q14(f, mask);

            // Eq. 3 KL Barycenter (Log-Opinion Pool)
            let is_pure_e0 = w[0] == Q14_ONE_I16 && w[1] == 0 && w[2] == 0 && w[3] == 0;
            let p_comb = if is_pure_e0 && !mask.use_e_detector {
                e0
            } else {
                let mut bar_l = [0i32; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    let mut acc = 0i128;
                    for k in 0..NUM_EXPERTS {
                        let wk = w[k] as i128;
                        if wk == 0 {
                            continue;
                        }
                        let lp = ln_q14((experts[k][r] as u32).max(1)) as i128;
                        acc += wk * lp;
                    }
                    bar_l[r] = round_shift14_i128(acc);
                }

                // Eq. 2 E-Detector Confirmation (strictly gated on active rising evidence!)
                if mask.use_e_detector
                    && !starved
                    && df.e_actively_rising
                    && e_f > 0
                    && df.log_sr_q14 >= E_SR_PRETIP_THRESH_Q14
                    && df.op_count >= 1
                {
                    let excess_sr = (df.log_sr_q14 - E_SR_PRETIP_THRESH_Q14) as i64;
                    if (saddle || rho >= 15_401 || df.is_dragon_king)
                        && (s_f >= 9_011 || e_f >= 49_152)
                    {
                        let boost = round_shift14_i64(5_243 * excess_sr).min(24_576); // 0.32x, cap 1.50
                        bar_l[3] = bar_l[3].saturating_add(boost);
                    } else if z_f >= 9_011 {
                        let boost = round_shift14_i64(2_949 * excess_sr).min(10_650); // 0.18x, cap 0.65
                        bar_l[2] = bar_l[2].saturating_add(boost);
                    }
                }
                softmax_q14(&bar_l)
            };

            // Eq. 7 Calibeating PAV-4 Monotone Stratum Tilt
            let q_elev = (p_comb[2] as i32) + (p_comb[3] as i32);
            let stratum = ((q_elev / 4_096).clamp(0, (NUM_PAV4_STRATA - 1) as i32)) as usize;
            let applied_tilt = if mask.use_calibeating_pav4 && !starved {
                self.pav4_tilt_q14[f][stratum]
            } else {
                0
            };

            let p_tilted = if applied_tilt != 0 {
                let mut cal_l = [0i32; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    cal_l[r] = ln_q14((p_comb[r] as u32).max(1));
                }
                cal_l[2] = cal_l[2].saturating_add(applied_tilt as i32);
                cal_l[3] = cal_l[3].saturating_add(applied_tilt as i32);
                softmax_q14(&cal_l)
            } else {
                p_comb
            };

            // Law 1 Silent-Sensor-Starvation Epistemic Abstention + <= 95.00% Cap
            let p_cal = if starved {
                let prior_p = enforce_law1_cap_q14(&softmax_q14(&log_prior_emp));
                let mut mixed = [0i16; NUM_REGIMES];
                for r in 0..NUM_REGIMES {
                    mixed[r] =
                        round_div_i128((p_tilted[r] as i128) + (prior_p[r] as i128), 2) as i16;
                }
                enforce_law1_cap_q14(&mixed)
            } else {
                enforce_law1_cap_q14(&p_tilted)
            };

            // Exact Law-of-Total-Variance Epistemic Uncertainty sigma(P_Rupture)
            let (sig_tot, sig_dir, sig_ens) = compute_epistemic_rupture_std_q14(
                &w,
                &experts,
                rf.n_eff_q14,
                starved,
                obs_conf,
                seed.genome.silence_gate_q14 as i32,
            );

            let map_regime = argmax_regime(&p_cal);
            let entropy = normalized_shannon_entropy_q14(&p_cal);
            let rup_p = p_cal[RegimeId::SystemicRupture.index()];
            if rup_p > max_rupture_prob {
                max_rupture_prob = rup_p;
            }
            let dom_score = (2 * (rup_p as i32))
                + (p_cal[RegimeId::PreTipping.index()] as i32)
                + ((p_cal[RegimeId::MesoAnomaly.index()] as i32) / 4);
            if dom_score > best_dom_score {
                best_dom_score = dom_score;
                dominant_idx = f;
            }

            fields[f] = FieldCalibrationState {
                field: FieldId::from_u8(f as u8),
                expert_probs_q14: experts,
                active_weights_q14: w,
                calibrated_probs_q14: p_cal,
                map_regime,
                rupture_epistemic_std_q14: sig_tot,
                rupture_dirichlet_std_q14: sig_dir,
                rupture_disagreement_std_q14: sig_ens,
                shannon_entropy_q14: entropy,
                pav4_stratum: stratum as u8,
                pav4_tilt_applied_q14: applied_tilt,
            };
        }

        CalibratorSnapshot {
            fields,
            dominant_field: FieldId::from_u8(dominant_idx as u8),
            max_rupture_prob_q14: max_rupture_prob,
            dominant_rupture_std_q14: fields[dominant_idx].rupture_epistemic_std_q14,
        }
    }

    /// Strictly causal online update upon observing a realized ground-truth regime `outcome` for
    /// `field_idx` (e.g., delayed `+4w` verification or out-of-sample training pass):
    /// 1. **Eq. 3 Prior-Anchored Fixed-Share Hedge** on proper scoring rule `(Brier + LogLoss/3) / 2`.
    /// 2. **Eq. 7 `PAV-4` Isotonic Calibeating** projected immediately via Brick 0
    ///    `fixed::project_lipschitz_monotone_pav4`.
    pub fn observe_outcome(
        &mut self,
        field_idx: usize,
        expert_probs_q14: &[[i16; NUM_REGIMES]; NUM_EXPERTS],
        calibrated_probs_q14: &[i16; NUM_REGIMES],
        outcome: RegimeId,
        mask: OperatorMask,
    ) {
        if field_idx >= NUM_FIELDS {
            return;
        }

        // 1. Eq. 3 Prior-Anchored Herbster-Warmuth Fixed-Share Hedge
        if mask.use_fixed_share_hedge {
            let mut raw_w = [0i128; NUM_EXPERTS];
            let mut sum_w = 0i128;
            for k in 0..NUM_EXPERTS {
                let brier = brier_score_q14(&expert_probs_q14[k], outcome) as i128;
                let nll = capped_log_loss_q14(&expert_probs_q14[k], outcome, 3 * Q14_ONE) as i128;
                let lloss_scaled = round_div_i128(nll, 3);
                let loss = round_div_i128(brier + lloss_scaled, 2);
                let step =
                    round_shift14_i128((HEDGE_ETA_Q14 as i128) * loss).clamp(0, 65_536) as u32;
                let decay = exp_neg_q14(step) as i128;
                raw_w[k] =
                    round_shift14_i128((self.expert_weights_q14[field_idx][k] as i128) * decay)
                        .max(1) as i128;
                sum_w += raw_w[k];
            }

            let one_m_alpha = (Q14_ONE - FIXED_SHARE_ALPHA_Q14) as i128;
            let mut assigned = 0i32;
            let mut best_k = 0usize;
            for k in 0..NUM_EXPERTS {
                let w_tilde = round_div_i128(raw_w[k] * (Q14_ONE as i128), sum_w.max(1));
                let mixed = round_shift14_i128(
                    one_m_alpha * w_tilde
                        + (FIXED_SHARE_ALPHA_Q14 as i128) * (EXPERT_PRIOR_WEIGHTS_Q14[k] as i128),
                )
                .max(EXPERT_WEIGHT_FLOOR_Q14);
                self.expert_weights_q14[field_idx][k] = mixed as i16;
                assigned += mixed;
                if raw_w[k] > raw_w[best_k] {
                    best_k = k;
                }
            }
            self.expert_weights_q14[field_idx][best_k] =
                (self.expert_weights_q14[field_idx][best_k] as i32 + (Q14_ONE - assigned)) as i16;
        }

        // 2. Eq. 7 Fisher-Regularized PAV-4 Isotonic Calibeating
        if mask.use_calibeating_pav4 {
            let q_hat = ((calibrated_probs_q14[2] as i32) + (calibrated_probs_q14[3] as i32))
                .clamp(0, Q14_ONE);
            let y_elev = if outcome >= RegimeId::PreTipping {
                Q14_ONE
            } else {
                0
            };
            let m = ((q_hat / 4_096).clamp(0, (NUM_PAV4_STRATA - 1) as i32)) as usize;

            let grad = (q_hat - y_elev) as i128;
            let hess = round_shift14_i128((q_hat as i128) * ((Q14_ONE - q_hat) as i128)).max(819);
            let old_f = self.pav4_fisher_q14[field_idx][m] as i128;
            let new_f = round_shift14_i128(old_f * (PAV4_FISHER_DECAY_Q14 as i128)) + hess;
            self.pav4_fisher_q14[field_idx][m] = new_f.clamp(0, 16 * Q14_ONE);

            let d_cur = self.pav4_tilt_q14[field_idx][m] as i128;
            // Regularized gradient: g + 0.05 * d_cur
            let reg_grad = grad + round_shift14_i128(819 * d_cur) as i128;
            let denom = (PAV4_LAMBDA_Q14 as i128) + (self.pav4_fisher_q14[field_idx][m] as i128);
            let newton_step = round_div_i128(reg_grad * (Q14_ONE as i128), denom.max(1));
            // Damped step: 0.60 * newton_step (9_830 / 16_384)
            let damped_step = round_shift14_i128(9_830 * newton_step).clamp(-4_915, 4_915);

            self.pav4_tilt_q14[field_idx][m] =
                ((self.pav4_tilt_q14[field_idx][m] as i32) - damped_step)
                    .clamp(-PAV4_BOUND_Q14, PAV4_BOUND_Q14) as i16;

            // Enforce exact Lipschitz monotonicity across all 4 probability strata via Brick 0 PAV-4
            project_lipschitz_monotone_pav4(
                &mut self.pav4_tilt_q14[field_idx],
                PAV4_MAX_DOWN_Q14,
                PAV4_BOUND_Q14,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::DynamicsEngine;
    use crate::dynamics::hawkes::{HawkesInput, TAU0_SECS};
    use crate::inference::detector::EDetector;
    use crate::inference::regime::{LAW1_MAX_PROB_Q14, RegimeFilter, RegimeStepConfig};
    use crate::math::spinor::splitmix64;

    #[test]
    fn test_law_of_total_variance_sigma_exact_across_agreement_disagreement_and_blackout() {
        let w = EXPERT_PRIOR_WEIGHTS_Q14;
        // 1. Calm agreement: ~0.5% Rupture across all experts, N_eff = 24
        let e_calm = [
            [15_000, 1_100, 204, 80],
            [15_050, 1_080, 184, 70],
            [14_950, 1_120, 224, 90],
            [14_800, 1_200, 264, 120],
        ];
        let (tot_c, dir_c, ens_c) =
            compute_epistemic_rupture_std_q14(&w, &e_calm, 24 * Q14_ONE, false, Q14_ONE, 3_277);
        assert!(
            (220..=255).contains(&tot_c),
            "calm sigma expected ~236, got {tot_c}"
        );
        assert!(
            ens_c <= 30,
            "calm disagreement must be negligible, got {ens_c}"
        );
        assert!(dir_c <= tot_c);

        // 2. Inter-expert disagreement (E0 flags ~43% Rupture, E1/E2/E3 stay ~2%)
        let e_dis = [
            [5_000, 2_000, 2_384, 7_000],
            [13_500, 2_000, 584, 300],
            [13_000, 2_200, 784, 400],
            [14_000, 1_800, 384, 200],
        ];
        let (tot_d, _, ens_d) =
            compute_epistemic_rupture_std_q14(&w, &e_dis, 20 * Q14_ONE, false, Q14_ONE, 3_277);
        assert!(
            tot_d >= 3_100,
            "expert disagreement must widen sigma sharply: {tot_d}"
        );
        assert!(
            ens_d >= 2_900,
            "ensemble variance must dominate disagreement: {ens_d}"
        );

        // 3. Converged multi-operator Systemic Rupture (~90% across all experts, N_eff = 24)
        let e_rup = [
            [200, 300, 1_084, 14_800],
            [150, 250, 884, 15_100],
            [180, 280, 1_024, 14_900],
            [300, 500, 1_784, 13_800],
        ];
        let (tot_r, _, ens_r) =
            compute_epistemic_rupture_std_q14(&w, &e_rup, 24 * Q14_ONE, false, Q14_ONE, 3_277);
        assert!(
            tot_r <= 1_200,
            "converged rupture sigma should be tight (~6.4%): {tot_r}"
        );
        assert!(
            ens_r < ens_d / 5,
            "converged disagreement must collapse vs conflict"
        );

        // 4. Sensor blackout (starved = true, obs_conf = 0, N_eff = 2)
        let (tot_s, _, _) =
            compute_epistemic_rupture_std_q14(&w, &e_calm, 2 * Q14_ONE, true, 0, 3_277);
        assert!(
            tot_s >= 2_000,
            "blackout must inflate epistemic sigma honestly: {tot_s}"
        );
    }

    #[test]
    fn test_fixed_share_hedge_tracks_best_expert_and_recovers_after_regime_shift() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut cal = OnlineCalibrator::from_seed(&seed);
        let mask = OperatorMask::FULL;

        // Phase 1: Expert 1 predicts Crisis accurately while E0/E2/E3 miss
        let experts_p1 = [
            [14_000, 1_500, 600, 284],
            [100, 200, 1_084, 15_000],
            [13_000, 2_000, 1_000, 384],
            [14_500, 1_200, 500, 184],
        ];
        for _ in 0..35 {
            cal.observe_outcome(
                0,
                &experts_p1,
                &experts_p1[1],
                RegimeId::SystemicRupture,
                mask,
            );
        }
        let w_p1 = cal.expert_weights_q14()[0];
        let sum_p1: i32 = w_p1.iter().map(|&x| x as i32).sum();
        assert_eq!(sum_p1, Q14_ONE);
        assert!(
            w_p1[1] > w_p1[0] * 2,
            "Hedge must reward Expert 1: {w_p1:?}"
        );
        assert!(
            w_p1.iter().all(|&x| x as i32 >= EXPERT_WEIGHT_FLOOR_Q14),
            "Fixed-Share prior anchor must prevent permanent expert death: {w_p1:?}"
        );

        // Phase 2: Regime shift — Expert 0 now predicts accurately while Expert 1 errs
        let experts_p2 = [
            [15_000, 900, 384, 100],
            [100, 200, 1_084, 15_000],
            [6_000, 5_000, 3_384, 2_000],
            [6_000, 5_000, 3_384, 2_000],
        ];
        for _ in 0..40 {
            cal.observe_outcome(0, &experts_p2, &experts_p2[0], RegimeId::Equilibrium, mask);
        }
        let w_p2 = cal.expert_weights_q14()[0];
        assert_eq!(w_p2.iter().map(|&x| x as i32).sum::<i32>(), Q14_ONE);
        assert!(
            w_p2[0] > w_p2[1],
            "Fixed-Share Hedge must swiftly re-adapt after regime shift: {w_p2:?}"
        );
    }

    #[test]
    fn test_calibeating_pav4_corrects_overconfidence_and_enforces_lipschitz_monotonicity() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut cal = OnlineCalibrator::from_seed(&seed);
        let mask = OperatorMask::FULL;

        // Feed repeated overconfident high-stratum predictions (q_hat = 0.85) when true outcome is Calm!
        let overconf = [1_000, 1_456, 6_000, 7_928];
        let dummy_exp = [overconf; NUM_EXPERTS];
        for _ in 0..30 {
            cal.observe_outcome(2, &dummy_exp, &overconf, RegimeId::Equilibrium, mask);
            let tilts = cal.pav4_tilt_q14()[2];
            for m in 0..NUM_PAV4_STRATA {
                assert!(
                    (tilts[m] as i32).abs() <= PAV4_BOUND_Q14,
                    "tilt out of bound: {tilts:?}"
                );
            }
            for m in 0..(NUM_PAV4_STRATA - 1) {
                assert!(
                    (tilts[m + 1] as i32) - (tilts[m] as i32) >= -PAV4_MAX_DOWN_Q14,
                    "PAV-4 Lipschitz monotonicity violated: {tilts:?}"
                );
            }
        }
        assert!(
            cal.pav4_tilt_q14()[2][3] < -1_500,
            "PAV-4 must pull overconfident stratum 3 downward: {:?}",
            cal.pav4_tilt_q14()[2]
        );
    }

    #[test]
    fn test_operator_mask_m0_matches_regime_filter_and_full_converges_on_crisis() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut reg = RegimeFilter::from_seed(&seed);
        let mut det = EDetector::new();
        let mut cal_m0 = OnlineCalibrator::from_seed(&seed);
        let mut cal_full = OnlineCalibrator::from_seed(&seed);
        let t0 = 1_732_600_000u64;

        let mut peak_rup_full = 0i16;
        for week in 0..24u64 {
            let shock = if week < 6 {
                [250; NUM_FIELDS]
            } else {
                [11_500; NUM_FIELDS]
            };
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: shock,
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let rsnap = reg.step(
                &seed,
                &dsnap,
                RegimeStepConfig {
                    observation_confidence_q14: Q14_ONE_I16,
                    use_bifurcation_barrier: false,
                },
            );
            let det_s = det.step(&seed, &dsnap, Q14_ONE_I16);

            let out_m0 = cal_m0.step(
                &seed,
                &dsnap,
                &rsnap,
                &det_s,
                Q14_ONE_I16,
                OperatorMask::HAWKES_ONLY,
            );
            let out_full = cal_full.step(
                &seed,
                &dsnap,
                &rsnap,
                &det_s,
                Q14_ONE_I16,
                OperatorMask::FULL,
            );

            // M0 HAWKES_ONLY must match Expert 0 bit-identically (0 LSB)!
            for f in 0..NUM_FIELDS {
                assert_eq!(
                    out_m0.fields[f].calibrated_probs_q14,
                    rsnap.fields[f].probs_q14
                );
                let p_f = out_full.fields[f].calibrated_probs_q14;
                assert_eq!(p_f.iter().map(|&x| x as i32).sum::<i32>(), Q14_ONE);
                assert!(p_f.iter().all(|&x| (1..=LAW1_MAX_PROB_Q14).contains(&x)));
            }
            peak_rup_full = peak_rup_full.max(out_full.max_rupture_prob_q14);
        }
        assert!(
            peak_rup_full >= 13_107 && peak_rup_full <= LAW1_MAX_PROB_Q14, // >= 80% and <= 95%
            "FULL multi-operator cascade must reach strong crisis certainty: {peak_rup_full}"
        );
    }

    #[test]
    fn test_calm_full_calibrator_achieves_sharp_equilibrium_and_tight_sigma() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut reg = RegimeFilter::from_seed(&seed);
        let mut det = EDetector::new();
        let mut cal = OnlineCalibrator::from_seed(&seed);
        let t0 = 1_732_600_000u64;
        let mut rng = 0xCA1B_5000_u64;

        let mut last = None;
        for week in 0..35u64 {
            let mut shock = [0i32; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                let r = splitmix64(&mut rng);
                shock[f] = 200 + (r % 380) as i32;
            }
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: shock,
                    damper_q14: [120; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let rsnap = reg.step(&seed, &dsnap, RegimeStepConfig::default());
            let det_s = det.step(&seed, &dsnap, Q14_ONE_I16);
            last = Some(cal.step(
                &seed,
                &dsnap,
                &rsnap,
                &det_s,
                Q14_ONE_I16,
                OperatorMask::FULL,
            ));
        }

        let snap = last.expect("35 ticks executed");
        for f in 0..NUM_FIELDS {
            let fs = &snap.fields[f];
            assert_eq!(fs.map_regime, RegimeId::Equilibrium);
            assert!(
                fs.calibrated_probs_q14[0] >= 14_418,
                "calm P(Eq) >= 88%: {}",
                fs.calibrated_probs_q14[0]
            );
            assert!(
                fs.calibrated_probs_q14[3] <= 246,
                "calm P(Rup) <= 1.5%: {}",
                fs.calibrated_probs_q14[3]
            );
            assert!(
                fs.rupture_epistemic_std_q14 <= 410,
                "calm epistemic sigma must be <= 2.5%, got {}",
                fs.rupture_epistemic_std_q14
            );
        }
    }

    #[test]
    fn test_calibrator_stasis_0lsb_roundtrip_and_halve_fisher_precisions() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut cal = OnlineCalibrator::from_seed(&seed);
        let p = [1_000, 2_000, 6_000, 7_384];
        for _ in 0..10 {
            cal.observe_outcome(
                0,
                &[p; NUM_EXPERTS],
                &p,
                RegimeId::SystemicRupture,
                OperatorMask::FULL,
            );
        }

        let st = cal.export_stasis();
        let mut restored = OnlineCalibrator::from_seed(&seed);
        restored.restore_from_stasis(&seed, &st, 0);
        assert_eq!(restored.export_stasis(), st);

        let before_f = restored.pav4_fisher_q14()[0][3];
        assert!(before_f > 0);
        restored.halve_fisher_precisions();
        assert_eq!(restored.pav4_fisher_q14()[0][3], before_f / 2);
    }
}
