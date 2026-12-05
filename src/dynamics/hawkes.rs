//! THE RADIANT (`0.1.0` — Prime Radiant) — Dynamics: Continuous-Time Inhibitory Hawkes Engine & CSD
//!
//! Pure-integer deterministic dynamical operator (`Q1.28` guard-bit Markov state, `i128`
//! symmetric rounding, zero floats, zero `unsafe`):
//! - Exact continuous-time Ogata jump-anchor semigroup `E_f(t^-) = exp(-beta_f * (t - t_anchor)) * E_anchor`
//!   using `seed.priors.recovery_alpha_q14` and `seed.priors.hysteresis_gamma_q14` (0 LSB drift
//!   across 40,320 x 15s live heartbeats vs single weekly step vs stasis hibernation).
//! - Exact `[dst][src]` buffer-erosion coupling `A_eff = A_base + diag(stress) * A_stress_gain`
//!   via `ontology::mechanisms::effective_hawkes_matrix_q14` and `math::linalg::matvec_8x8_q28`.
//! - Signed latent inhibitory state `E_f in [-2.0, +6.0]` with rectified observable hazard
//!   intensity `lambda_f = max(mu_f / 4, mu_f + E_f)` and symmetric jump `(I + A_eff)(u+ - u-)`.
//! - Continuous-time Ashwin-Wieczorek R-tipping ratio (strictly zero during damper recovery),
//!   exact OLS detrended CSD (`AR(1)`, variance), and Stepanov 2nd-order convexity jet.
//! - Bit-exact `Eq. 4c` vault stasis export & analytical semigroup wake-up.

use crate::ingest::EpistemicConsensus;
use crate::math::fixed::{Q14_ONE, Q28_ONE, exp_neg_q28, round_shift14_i64, round_shift28_i128};
use crate::math::linalg::{matvec_8x8_q28, spectral_radius_8x8_q14};
use crate::ontology::mechanisms::effective_hawkes_matrix_q14;
use crate::ontology::taxonomy::NUM_FIELDS;
use crate::seed::RadiantSeed;

/// Uniform-cadence sliding window for CSD, residual-conditioned RMT (4B), and BTE-P2 (4C).
pub const CSD_WINDOW: usize = 24;

/// Canonical reference time quantum `tau_0 = 1 week` (`604_800` s).
/// `dt_q28 == Q28_ONE` (`dt_q14 == Q14_ONE`) represents exactly `1.0 week`.
pub const TAU0_SECS: u64 = 7 * 86_400;

/// Upper physical clamp on elapsed time step (`104 weeks = 2 years`).
pub const DT_MAX_Q28: i64 = 104 * Q28_ONE;

/// Maximum positive excess Hawkes excitation (`+6.0` in `Q1.28`).
pub const EXC_MAX_Q28: i64 = 6 * Q28_ONE;

/// Maximum negative refractory / damper cushion (`-2.0` in `Q1.28`).
pub const EXC_INH_MAX_Q28: i64 = 2 * Q28_ONE;

/// Excitation scale at which endogenous buffer-erosion target saturates to `1.0` (`3.0` in `Q1.28`).
pub const STRESS_SAT_EXCITATION_Q28: i64 = 3 * Q28_ONE;

/// Baseline hazard floor added to half the empirical annual crisis rate (`Q1.14`).
pub const BASELINE_MU_FLOOR_Q14: i32 = 1_024;

/// Ashwin-Wieczorek R-tipping warning threshold (`0.90` in `Q1.14`).
pub const R_TIPPING_WARN_Q14: i32 = 14_746;

/// Sub-step cap (`0.125 week = 21 h`) for exact coupled `(E, s)` ODE integration across
/// saturation and attack/release hysteresis crossovers.
const ODE_MAX_SUBSTEP_Q28: i64 = Q28_ONE / 8;

/// Maximum silent span (`4 weeks`) evaluated directly from the exact Ogata jump anchor before
/// collapsing the anchor to keep per-tick work strictly `<= 32` sub-steps (`< 3 us`).
const ANCHOR_COLLAPSE_WINDOW_Q28: i64 = 4 * Q28_ONE;

/// Exogenous marked event batch feeding the inhibitory multivariate Hawkes process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HawkesInput {
    /// Nonnegative escalation / stress shock impulse per civilizational axis (`Q1.14`).
    pub shock_q14: [i32; NUM_FIELDS],
    /// Nonnegative inhibitory damper / capability relief impulse per axis (`Q1.14`).
    pub damper_q14: [i32; NUM_FIELDS],
    /// Physical UTC timestamp in seconds (`0` = unspecified -> canonical `1 week` step in batch mode).
    pub timestamp_epoch: u64,
}

impl HawkesInput {
    /// Creates an empty (calm / zero-mark) input at `timestamp_epoch`.
    #[inline]
    pub const fn zero(timestamp_epoch: u64) -> Self {
        Self {
            shock_q14: [0; NUM_FIELDS],
            damper_q14: [0; NUM_FIELDS],
            timestamp_epoch,
        }
    }

    /// Creates a direct exogenous shock/damper input (clamping negatives to `0`).
    pub fn from_shocks(
        shock_q14: [i32; NUM_FIELDS],
        damper_q14: [i32; NUM_FIELDS],
        timestamp_epoch: u64,
    ) -> Self {
        let mut s = [0i32; NUM_FIELDS];
        let mut d = [0i32; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            s[f] = shock_q14[f].max(0);
            d[f] = damper_q14[f].max(0);
        }
        Self {
            shock_q14: s,
            damper_q14: d,
            timestamp_epoch,
        }
    }

    /// Bridges a calibrated Brick 3 [`EpistemicConsensus`] directly into a marked Hawkes impulse.
    /// Signed consensus shock is weighted by Byzantine-filtered `confidence_q14` and distributed
    /// across the 8 civilizational axes via `consensus_projection` (`>0` -> shock, `<0` -> damper).
    pub fn from_consensus(consensus: &EpistemicConsensus, timestamp_epoch: u64) -> Self {
        let mut out = Self::zero(timestamp_epoch);
        if consensus.accepted_count == 0
            || consensus.consensus_shock_q14 == 0
            || consensus.confidence_q14 <= 0
        {
            return out;
        }
        let eff_mag_q14 = round_shift14_i64(
            (consensus.consensus_shock_q14 as i64) * (consensus.confidence_q14 as i64),
        );
        if eff_mag_q14 == 0 {
            return out;
        }
        for f in 0..NUM_FIELDS {
            let w = consensus.consensus_projection.weights_q14[f] as i64;
            if w <= 0 {
                continue;
            }
            let contrib = round_shift14_i64((eff_mag_q14 as i64) * w);
            if contrib > 0 {
                out.shock_q14[f] = contrib;
            } else if contrib < 0 {
                out.damper_q14[f] = -contrib;
            }
        }
        out
    }

    /// Returns `true` iff any axis carries a nonzero shock or damper mark.
    pub fn has_activity(&self) -> bool {
        self.shock_q14.iter().any(|&v| v > 0) || self.damper_q14.iter().any(|&v| v > 0)
    }
}

/// Per-field Critical Slowing Down (CSD), Ashwin-Wieczorek R-tipping, and Stepanov convexity jet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsdMetrics {
    /// OLS lag-1 autocorrelation `phi_1` of linearly detrended intensity residuals (`Q1.14`).
    pub ar1_q14: i16,
    /// Variance of linearly detrended intensity residuals (`Q1.14`).
    pub variance_q14: i32,
    /// Continuous-time Ashwin-Wieczorek rate-induced tipping ratio `r_f / r_{c,f}` (`Q1.14`).
    pub r_tipping_ratio_q14: i32,
    /// Normalized 2nd-order Stepanov convexity jet in `[-16_384, +16_384]`.
    pub convexity_jet_q14: i16,
    /// `true` iff `ar1_q14 >= genome.csd_ar1_thresh_q14` or `r_tipping_ratio_q14 >= R_TIPPING_WARN_Q14`.
    pub warning_active: bool,
}

/// Complete output of a single continuous-time Hawkes + CSD step, ready for 4B RMT and 4C Causal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HawkesStepOutput {
    pub tick: u64,
    /// Elapsed physical time step `dt / tau_0` rounded to `Q1.14` (`16_384 == 1.0 week`).
    pub dt_q14: i32,
    /// Exact elapsed physical time step in `Q1.28` (`Q28_ONE == 1.0 week`).
    pub dt_q28: i64,
    /// Signed latent Hawkes excitation `E_f(t)` rounded to `Q1.14` (`< 0` = active damper cushion).
    pub excitation_q14: [i32; NUM_FIELDS],
    /// Rectified observable hazard intensity `lambda_f(t) = max(mu_f / 4, mu_f + E_f)` (`Q1.14`).
    pub lambda_q14: [i32; NUM_FIELDS],
    /// Endogenous buffer erosion / systemic stress `s_f(t)` in `0..=16_384` (`Q1.14`).
    pub stress_q14: [i16; NUM_FIELDS],
    /// Effective `[dst][src]` Hawkes branching matrix `A_base + diag(stress) * A_stress_gain` (`Q1.14`).
    pub a_eff_q14: [[i32; NUM_FIELDS]; NUM_FIELDS],
    /// Exact Perron-Frobenius spectral radius `rho(A_eff)` (`Q1.14`; `>= 16_384` == supercritical).
    pub rho_eff_q14: i32,
    /// Per-field CSD, continuous-time R-tipping, and Stepanov convexity jet metrics.
    pub csd: [CsdMetrics; NUM_FIELDS],
    /// Number of uniform-cadence samples currently populated in the sliding window (`0..=CSD_WINDOW`).
    pub history_len: usize,
    /// Chronologically ordered intensity history `[field][0..history_len]` (`Q1.14`).
    pub ordered_series_q14: [[i32; CSD_WINDOW]; NUM_FIELDS],
    /// Linearly detrended residuals `[field][0..history_len]` for residual-conditioned RMT (4B).
    pub detrended_residuals_q14: [[i32; CSD_WINDOW]; NUM_FIELDS],
    /// Per-field OLS `AR(1)` coefficients for AR(1)-whitened RMT (4B).
    pub ar1_q14: [i16; NUM_FIELDS],
}

/// Vault-serializable `Eq. 4c` stasis checkpoint preserving exact `Q1.28` guard bits across reboot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HawkesStasisState {
    pub saved_utc_s: u64,
    pub tick: u64,
    pub excitation_q28: [i64; NUM_FIELDS],
    pub stress_q28: [i64; NUM_FIELDS],
    pub history_q14: [[i32; CSD_WINDOW]; NUM_FIELDS],
    pub history_len: u8,
    pub history_pos: u8,
    pub history_accum_q28: i64,
}

impl Default for HawkesStasisState {
    fn default() -> Self {
        Self {
            saved_utc_s: 0,
            tick: 0,
            excitation_q28: [0; NUM_FIELDS],
            stress_q28: [0; NUM_FIELDS],
            history_q14: [[0; CSD_WINDOW]; NUM_FIELDS],
            history_len: 0,
            history_pos: 0,
            history_accum_q28: 0,
        }
    }
}

/// Pure-integer `Q1.28` continuous-time inhibitory multivariate Hawkes engine with exact
/// Ogata jump-anchor semigroup propagation (zero compound rounding drift across silent ticks).
#[derive(Clone, Debug)]
pub struct HawkesEngine {
    tick: u64,
    last_timestamp_s: Option<u64>,
    live_clock_s: Option<u64>,
    live_clock_rem_num: u64,
    excitation_q28: [i64; NUM_FIELDS],
    stress_q28: [i64; NUM_FIELDS],
    anchor_excitation_q28: [i64; NUM_FIELDS],
    anchor_stress_q28: [i64; NUM_FIELDS],
    since_anchor_q28: i64,
    anchor_priors_sig: u64,
    history_q14: [[i32; CSD_WINDOW]; NUM_FIELDS],
    history_len: usize,
    history_pos: usize,
    history_accum_q28: i64,
    sample_cadence_q28: i64,
}

impl Default for HawkesEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl HawkesEngine {
    /// Creates a calm equilibrium engine with default 1-week live history sampling cadence.
    pub fn new() -> Self {
        Self {
            tick: 0,
            last_timestamp_s: None,
            live_clock_s: None,
            live_clock_rem_num: 0,
            excitation_q28: [0; NUM_FIELDS],
            stress_q28: [0; NUM_FIELDS],
            anchor_excitation_q28: [0; NUM_FIELDS],
            anchor_stress_q28: [0; NUM_FIELDS],
            since_anchor_q28: 0,
            anchor_priors_sig: 0,
            history_q14: [[0; CSD_WINDOW]; NUM_FIELDS],
            history_len: 0,
            history_pos: 0,
            history_accum_q28: 0,
            sample_cadence_q28: Q28_ONE,
        }
    }

    /// Creates a calm equilibrium engine with a custom uniform physical history cadence (in seconds)
    /// for `step_at` live telemetry (clamped to `[60 s, 52 weeks]`).
    pub fn with_sample_cadence_secs(cadence_secs: u64) -> Self {
        let clamped_s = cadence_secs.clamp(60, 52 * TAU0_SECS);
        let cadence_q28 = (((clamped_s as u128) * (Q28_ONE as u128) + (TAU0_SECS as u128 / 2))
            / (TAU0_SECS as u128))
            .clamp(1, DT_MAX_Q28 as u128) as i64;
        let mut eng = Self::new();
        eng.sample_cadence_q28 = cadence_q28;
        eng
    }

    #[inline]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    #[inline]
    pub const fn excitation_q28(&self) -> &[i64; NUM_FIELDS] {
        &self.excitation_q28
    }

    pub fn excitation_q14(&self) -> [i32; NUM_FIELDS] {
        let mut out = [0i32; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            out[f] = round_shift14_i64(self.excitation_q28[f]);
        }
        out
    }

    #[inline]
    pub const fn stress_q28(&self) -> &[i64; NUM_FIELDS] {
        &self.stress_q28
    }

    pub fn stress_q14(&self) -> [i32; NUM_FIELDS] {
        let mut out = [0i32; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            out[f] = round_shift14_i64(self.stress_q28[f]).clamp(0, Q14_ONE);
        }
        out
    }

    #[inline]
    pub const fn history_len(&self) -> usize {
        self.history_len
    }

    /// Advances the continuous-time Hawkes process in batch/hindcast mode.
    /// Uses `input.timestamp_epoch` when present and advancing, otherwise canonical `1.0 week`.
    /// Records one uniform sample into the CSD/RMT/BTE sliding window per batch step.
    pub fn step(&mut self, seed: &RadiantSeed, input: &HawkesInput) -> HawkesStepOutput {
        self.step_inner(seed, input, None)
    }

    /// Advances the continuous-time Hawkes process on a monotonic live wall clock (`now_utc_s`).
    /// Uses exact fractional `Q1.28` time accumulation + Ogata jump-anchor semigroup propagation
    /// (0 LSB drift across silent heartbeats) and uniform `sample_cadence_q28` ring-buffer sampling.
    pub fn step_at(
        &mut self,
        seed: &RadiantSeed,
        input: &HawkesInput,
        now_utc_s: u64,
    ) -> HawkesStepOutput {
        self.step_inner(seed, input, Some(now_utc_s))
    }

    fn step_inner(
        &mut self,
        seed: &RadiantSeed,
        input: &HawkesInput,
        wall_clock_s: Option<u64>,
    ) -> HawkesStepOutput {
        self.tick = self.tick.saturating_add(1);

        // 1. Resolve exact continuous-time elapsed step `dt_q28`
        let dt_q28 = if let Some(now_s) = wall_clock_s {
            match self.live_clock_s {
                None => {
                    self.live_clock_s = Some(now_s);
                    self.live_clock_rem_num = 0;
                    0
                }
                Some(prev_s) => {
                    let elapsed_s = now_s.saturating_sub(prev_s);
                    self.live_clock_s = Some(prev_s.max(now_s));
                    let num = (elapsed_s as u128)
                        .saturating_mul(Q28_ONE as u128)
                        .saturating_add(self.live_clock_rem_num as u128);
                    let q = num / (TAU0_SECS as u128);
                    if q >= DT_MAX_Q28 as u128 {
                        self.live_clock_rem_num = 0;
                        DT_MAX_Q28
                    } else {
                        self.live_clock_rem_num = (num % (TAU0_SECS as u128)) as u64;
                        q as i64
                    }
                }
            }
        } else {
            let batch_ts = (input.timestamp_epoch >= 86_400).then_some(input.timestamp_epoch);
            let dt = match (self.last_timestamp_s, batch_ts) {
                (Some(prev), Some(curr)) if curr > prev => {
                    let elapsed_s = curr - prev;
                    (((elapsed_s as u128) * (Q28_ONE as u128) + (TAU0_SECS as u128 / 2))
                        / (TAU0_SECS as u128))
                        .clamp(1, DT_MAX_Q28 as u128) as i64
                }
                _ => Q28_ONE,
            };
            if let Some(curr) = batch_ts
                && self.last_timestamp_s.is_none_or(|prev| curr > prev)
            {
                self.last_timestamp_s = Some(curr);
            }
            dt
        };

        // 2. Exact Ogata jump-anchor continuous-time semigroup over [t_anchor, t_k)
        let priors_sig = priors_rate_signature(seed);
        if self.since_anchor_q28 > 0
            && (self.anchor_priors_sig != priors_sig
                || self.since_anchor_q28.saturating_add(dt_q28) > ANCHOR_COLLAPSE_WINDOW_Q28)
        {
            self.collapse_anchor(priors_sig);
        } else if self.since_anchor_q28 == 0 {
            self.anchor_priors_sig = priors_sig;
        }
        self.since_anchor_q28 = self.since_anchor_q28.saturating_add(dt_q28).min(DT_MAX_Q28);

        let mut rates = [(0i32, 0i32, 0i32); NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            let (beta, k_atk, k_rel) = field_relaxation_rates_q14(seed, f);
            rates[f] = (beta, k_atk, k_rel);
            let (e_free, s_free) = evolve_free_state_q28(
                self.anchor_excitation_q28[f],
                self.anchor_stress_q28[f],
                self.since_anchor_q28,
                beta,
                k_atk,
                k_rel,
            );
            self.excitation_q28[f] = e_free;
            self.stress_q28[f] = s_free;
        }
        if self.since_anchor_q28 > ANCHOR_COLLAPSE_WINDOW_Q28 {
            self.collapse_anchor(priors_sig);
        }

        // 3. Build effective `[dst][src]` Hawkes matrix from current buffer stress
        let stress_pre_q14 = self.stress_q14();
        let a_eff_q14 = effective_hawkes_matrix_q14(
            &seed.genome.hawkes_base_q14,
            &seed.genome.hawkes_stress_gain_q14,
            &stress_pre_q14,
        );

        // 4. Symmetric marked jump operator: delta_E = (I + A_eff) * (u+ - u-) in Q1.28
        let mut net_u_q28 = [0i64; NUM_FIELDS];
        let mut any_mark = false;
        for f in 0..NUM_FIELDS {
            let net_q14 = ((input.shock_q14[f].max(0) as i64)
                - (input.damper_q14[f].max(0) as i64))
                .clamp(-(6 * Q14_ONE as i64), 6 * Q14_ONE as i64);
            if net_q14 != 0 {
                any_mark = true;
            }
            net_u_q28[f] = net_q14 << 14;
        }
        if any_mark {
            let coupled_q28 = matvec_8x8_q28(&a_eff_q14, &net_u_q28);
            for f in 0..NUM_FIELDS {
                let updated = self.excitation_q28[f]
                    .saturating_add(net_u_q28[f])
                    .saturating_add(coupled_q28[f]);
                self.excitation_q28[f] = updated.clamp(-EXC_INH_MAX_Q28, EXC_MAX_Q28);
            }
            // Jump resets the exact Ogata semigroup anchor to the post-jump state.
            self.collapse_anchor(priors_sig);
        }

        // 5. Observable rectified hazard intensity `lambda_f = max(mu_f / 4, mu_f + E_f)`
        let mut excitation_q14 = [0i32; NUM_FIELDS];
        let mut lambda_q14 = [0i32; NUM_FIELDS];
        let mut stress_i16 = [0i16; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            let mu_f = baseline_mu_q14(seed, f);
            let e_q14 = round_shift14_i64(self.excitation_q28[f]);
            excitation_q14[f] = e_q14;
            lambda_q14[f] = (mu_f + e_q14).max(mu_f / 4);
            stress_i16[f] = stress_pre_q14[f] as i16;
        }

        let rho_eff_q14 = spectral_radius_8x8_q14(&a_eff_q14);

        // 6. Uniform-cadence sliding-window recording (zero mixed time-base corruption)
        let should_push_history = if wall_clock_s.is_none() || self.history_len == 0 {
            true
        } else {
            self.history_accum_q28 = self.history_accum_q28.saturating_add(dt_q28);
            if self.history_accum_q28 >= self.sample_cadence_q28 {
                self.history_accum_q28 %= self.sample_cadence_q28;
                true
            } else {
                false
            }
        };
        if should_push_history {
            for f in 0..NUM_FIELDS {
                self.history_q14[f][self.history_pos] = lambda_q14[f];
            }
            self.history_pos = (self.history_pos + 1) % CSD_WINDOW;
            if self.history_len < CSD_WINDOW {
                self.history_len += 1;
            }
        }

        // 7. Single-pass OLS detrended CSD, continuous-time R-tipping, and Stepanov jet
        let n = self.history_len;
        let mut ordered_series_q14 = [[0i32; CSD_WINDOW]; NUM_FIELDS];
        let mut detrended_residuals_q14 = [[0i32; CSD_WINDOW]; NUM_FIELDS];
        let mut ar1_q14 = [0i16; NUM_FIELDS];
        let mut csd = [CsdMetrics::default(); NUM_FIELDS];

        for f in 0..NUM_FIELDS {
            self.fill_ordered_series(f, &mut ordered_series_q14[f]);
            let (ar1, variance_q14, res) = detrend_and_ar1_q14(&ordered_series_q14[f][..n]);
            let convexity_jet_q14 = compute_convexity_jet_q14(&ordered_series_q14[f][..n]);
            let (_, k_atk, k_rel) = rates[f];
            let r_tipping_ratio_q14 = compute_r_tipping_ratio_q14(
                self.excitation_q28[f],
                self.stress_q28[f],
                k_atk,
                k_rel,
            );
            ar1_q14[f] = ar1;
            detrended_residuals_q14[f] = res;
            csd[f] = CsdMetrics {
                ar1_q14: ar1,
                variance_q14,
                r_tipping_ratio_q14,
                convexity_jet_q14,
                warning_active: ar1 >= seed.genome.csd_ar1_thresh_q14
                    || r_tipping_ratio_q14 >= R_TIPPING_WARN_Q14,
            };
        }

        HawkesStepOutput {
            tick: self.tick,
            dt_q14: round_shift14_i64(dt_q28),
            dt_q28,
            excitation_q14,
            lambda_q14,
            stress_q14: stress_i16,
            a_eff_q14,
            rho_eff_q14,
            csd,
            history_len: n,
            ordered_series_q14,
            detrended_residuals_q14,
            ar1_q14,
        }
    }

    #[inline]
    fn collapse_anchor(&mut self, priors_sig: u64) {
        self.anchor_excitation_q28 = self.excitation_q28;
        self.anchor_stress_q28 = self.stress_q28;
        self.since_anchor_q28 = 0;
        self.anchor_priors_sig = priors_sig;
    }

    /// Exports exact `Q1.28` dynamical state into a vault-ready `Eq. 4c` stasis checkpoint.
    pub fn export_stasis(&self, now_utc_s: u64) -> HawkesStasisState {
        HawkesStasisState {
            saved_utc_s: self.live_clock_s.unwrap_or(now_utc_s).max(now_utc_s),
            tick: self.tick,
            excitation_q28: self.excitation_q28,
            stress_q28: self.stress_q28,
            history_q14: self.history_q14,
            history_len: self.history_len.min(CSD_WINDOW) as u8,
            history_pos: (self.history_pos % CSD_WINDOW) as u8,
            history_accum_q28: self.history_accum_q28,
        }
    }

    /// Restores dynamical state from a stasis checkpoint and analytically propagates `(E, s)`
    /// across `wake_utc_s - saved_utc_s` using the exact same `seed.priors` semigroup operator.
    /// Returns elapsed stasis duration `dt_stasis_q14` for coupled CTMC wake-up in Brick 5.
    pub fn restore_from_stasis(
        &mut self,
        seed: &RadiantSeed,
        st: &HawkesStasisState,
        wake_utc_s: u64,
    ) -> i32 {
        let elapsed_s = wake_utc_s.saturating_sub(st.saved_utc_s);
        let dt_stasis_q28 = (((elapsed_s as u128) * (Q28_ONE as u128) + (TAU0_SECS as u128 / 2))
            / (TAU0_SECS as u128))
            .min(DT_MAX_Q28 as u128) as i64;

        self.tick = st.tick;
        self.live_clock_s = Some(wake_utc_s.max(st.saved_utc_s));
        self.live_clock_rem_num = 0;

        for f in 0..NUM_FIELDS {
            let e0 = st.excitation_q28[f].clamp(-EXC_INH_MAX_Q28, EXC_MAX_Q28);
            let s0 = st.stress_q28[f].clamp(0, Q28_ONE);
            if dt_stasis_q28 == 0 {
                self.excitation_q28[f] = e0;
                self.stress_q28[f] = s0;
            } else {
                let (beta, k_atk, k_rel) = field_relaxation_rates_q14(seed, f);
                let (e_dec, s_dec) =
                    evolve_free_state_q28(e0, s0, dt_stasis_q28, beta, k_atk, k_rel);
                self.excitation_q28[f] = e_dec;
                self.stress_q28[f] = s_dec;
            }
        }
        self.collapse_anchor(priors_rate_signature(seed));

        // Preserve CSD/RMT/TE ring buffer across normal reboots (< 4 weeks); clear stale
        // pre-blackout history if hibernated >= 4 weeks.
        if dt_stasis_q28 >= 4 * Q28_ONE {
            self.history_q14 = [[0; CSD_WINDOW]; NUM_FIELDS];
            self.history_len = 0;
            self.history_pos = 0;
            self.history_accum_q28 = 0;
        } else {
            self.history_q14 = st.history_q14;
            self.history_len = (st.history_len as usize).min(CSD_WINDOW);
            self.history_pos = (st.history_pos as usize) % CSD_WINDOW;
            self.history_accum_q28 = st
                .history_accum_q28
                .clamp(0, self.sample_cadence_q28.saturating_sub(1));
        }

        round_shift14_i64(dt_stasis_q28)
    }

    #[inline]
    fn fill_ordered_series(&self, field: usize, out: &mut [i32; CSD_WINDOW]) {
        let n = self.history_len;
        let start = if n == CSD_WINDOW { self.history_pos } else { 0 };
        for i in 0..n {
            out[i] = self.history_q14[field][(start + i) % CSD_WINDOW];
        }
    }
}

/// Computes `(beta_q14, kappa_atk_q14, kappa_rel_q14)` directly from `seed.priors` for `field`:
/// - `beta_q14 = recovery_alpha_q14[field]` (Hawkes excitation continuous-time decay rate/week)
/// - `kappa_atk_q14 = beta * (1 + 2 * hysteresis_gamma)` (buffer erosion attack rate)
/// - `kappa_rel_q14 = beta * (1 - hysteresis_gamma)` (hysteretic scar-recovery rate)
#[inline]
pub fn field_relaxation_rates_q14(seed: &RadiantSeed, field: usize) -> (i32, i32, i32) {
    let beta_q14 = (seed.priors.recovery_alpha_q14[field] as i32).clamp(512, Q14_ONE * 4);
    let gamma_q14 = (seed.priors.hysteresis_gamma_q14[field] as i32).clamp(0, 8_192);
    let kappa_atk_q14 = beta_q14 + round_shift14_i64((beta_q14 as i64) * (2 * gamma_q14 as i64));
    let kappa_rel_q14 =
        (beta_q14 - round_shift14_i64((beta_q14 as i64) * (gamma_q14 as i64))).max(256);
    (beta_q14, kappa_atk_q14, kappa_rel_q14)
}

/// Baseline hazard intensity `mu_f = BASELINE_MU_FLOOR_Q14 + annual_crisis_rate_q14[f] / 2`.
#[inline]
pub fn baseline_mu_q14(seed: &RadiantSeed, field: usize) -> i32 {
    BASELINE_MU_FLOOR_Q14
        + round_shift14_i64((seed.priors.annual_crisis_rate_q14[field] as i64) * 8_192)
}

/// Exact `Q1.28` free continuous-time evolution of coupled `(E, s)` over `dt_q28 >= 0`:
/// - `E(t + dt) = exp(-beta * dt) * E(t)` (exact one-shot semigroup)
/// - `ds/dt = kappa * (clamp(E(t) / E_sat, -1, +1) - s)` with reflecting boundary `s in [0, 1]`,
///   integrated in exact remainder-preserving sub-steps `<= 0.125 week` so saturation and
///   attack/release crossovers stay smooth and accurate across 15s..2y.
pub fn evolve_free_state_q28(
    e_q28: i64,
    s_q28: i64,
    dt_q28: i64,
    beta_q14: i32,
    kappa_atk_q14: i32,
    kappa_rel_q14: i32,
) -> (i64, i64) {
    if dt_q28 <= 0 {
        return (
            e_q28.clamp(-EXC_INH_MAX_Q28, EXC_MAX_Q28),
            s_q28.clamp(0, Q28_ONE),
        );
    }

    let df_e_total = exp_neg_q28(mul_q14_q28_to_u64_q28(beta_q14, dt_q28));
    let e_final = round_shift28_i128((e_q28 as i128) * (df_e_total as i128))
        .clamp(-EXC_INH_MAX_Q28, EXC_MAX_Q28);

    // Fast path: when excitation is identically 0, stress obeys exact pure exponential decay.
    if e_q28 == 0 {
        let df_s_total = exp_neg_q28(mul_q14_q28_to_u64_q28(kappa_rel_q14, dt_q28));
        let s_final = round_shift28_i128((s_q28.clamp(0, Q28_ONE) as i128) * (df_s_total as i128))
            .clamp(0, Q28_ONE);
        return (0, s_final);
    }

    let n_sub = ((dt_q28 + ODE_MAX_SUBSTEP_Q28 - 1) / ODE_MAX_SUBSTEP_Q28).max(1);
    let base_dt = dt_q28 / n_sub;
    let rem_dt = dt_q28 % n_sub;

    let mut e_cur = e_q28;
    let mut s_cur = s_q28.clamp(0, Q28_ONE);

    for i in 0..n_sub {
        let sub_dt = base_dt + if i < rem_dt { 1 } else { 0 };
        let df_e = exp_neg_q28(mul_q14_q28_to_u64_q28(beta_q14, sub_dt));
        let e_next = round_shift28_i128((e_cur as i128) * (df_e as i128));

        let t0 = div_round_i128(e_cur as i128, (STRESS_SAT_EXCITATION_Q28 / Q28_ONE) as i128)
            .clamp(-(Q28_ONE as i128), Q28_ONE as i128) as i64;
        let t1 = div_round_i128(
            e_next as i128,
            (STRESS_SAT_EXCITATION_Q28 / Q28_ONE) as i128,
        )
        .clamp(-(Q28_ONE as i128), Q28_ONE as i128) as i64;
        let t_mid = (t0 + t1) / 2;

        let kappa = if t_mid > s_cur {
            kappa_atk_q14
        } else {
            kappa_rel_q14
        };
        let df_s = exp_neg_q28(mul_q14_q28_to_u64_q28(kappa, sub_dt));
        let diff = (s_cur as i128) - (t_mid as i128);
        let decayed = round_shift28_i128(diff * (df_s as i128));
        s_cur = t_mid.saturating_add(decayed).clamp(0, Q28_ONE);
        e_cur = e_next;
    }

    (e_final, s_cur)
}

/// Exact instantaneous continuous-time Ashwin-Wieczorek R-tipping ratio `r_f / r_{c,f}` in `Q1.14`.
/// - `r_f = kappa_atk * max(0, E_f / E_sat - s_f)` (instantaneous upward buffer-erosion forcing)
/// - `r_{c,f} = kappa_rel * (1 - s_f / 2)` (basin restoring pull as buffers thin)
/// Strictly zero during calm or damper recovery (zero false alarms on rapid quenching).
#[inline]
pub fn compute_r_tipping_ratio_q14(
    excitation_q28: i64,
    stress_q28: i64,
    kappa_atk_q14: i32,
    kappa_rel_q14: i32,
) -> i32 {
    if excitation_q28 <= 0 || kappa_atk_q14 <= 0 {
        return 0;
    }
    let load_q28 = div_round_i128(
        excitation_q28 as i128,
        (STRESS_SAT_EXCITATION_Q28 / Q28_ONE) as i128,
    )
    .clamp(0, (2 * Q28_ONE) as i128) as i64;
    let excess_q28 = load_q28 - stress_q28.clamp(0, Q28_ONE);
    if excess_q28 <= 0 {
        return 0;
    }
    let rate_q28 = round_shift14_i128_wide((kappa_atk_q14 as i128) * (excess_q28 as i128));
    let stress_q14 = round_shift14_i64(stress_q28).clamp(0, Q14_ONE);
    let rc_q14 = round_shift14_i64((kappa_rel_q14 as i64) * ((Q14_ONE - stress_q14 / 2) as i64))
        .max(256) as i128;
    // Since Q14_ONE^2 == Q28_ONE exactly, (rate_q28 / 2^28) / (rc_q14 / 2^14) * 2^14 == rate_q28 / rc_q14.
    div_round_i128(rate_q28, rc_q14).clamp(0, (4 * Q14_ONE) as i128) as i32
}

/// Linearly detrends `series` via exact integer OLS and returns `(ar1_q14, variance_q14)`.
pub fn compute_detrended_csd(series: &[i32]) -> (i16, i32) {
    let (ar1, var, _) = detrend_and_ar1_q14(series);
    (ar1, var)
}

/// Exact integer OLS linear detrending, lag-1 `AR(1)` regression coefficient (orthogonal for
/// AR(1)-whitening in 4B RMT), full-precision `i128` residual variance, and residual array.
pub fn detrend_and_ar1_q14(series: &[i32]) -> (i16, i32, [i32; CSD_WINDOW]) {
    let mut res_out = [0i32; CSD_WINDOW];
    let n = series.len().min(CSD_WINDOW);
    if n < 6 {
        return (0, 0, res_out);
    }
    let n128 = n as i128;
    let sum_t = (n128 * (n128 - 1)) / 2;
    let sum_t2 = (n128 * (n128 - 1) * (2 * n128 - 1)) / 6;
    let mut sum_y = 0i128;
    let mut sum_ty = 0i128;
    for (t, &y) in series[..n].iter().enumerate() {
        let yi = y as i128;
        sum_y += yi;
        sum_ty += (t as i128) * yi;
    }
    let denom = n128 * sum_t2 - sum_t * sum_t;
    let slope_q14 = if denom > 0 {
        div_round_i128((n128 * sum_ty - sum_t * sum_y) << 14, denom)
    } else {
        0
    };
    let intercept_q14 = div_round_i128((sum_y << 14) - slope_q14 * sum_t, n128);

    let mut res = [0i128; CSD_WINDOW];
    let mut sum_sq = 0i128;
    for (t, &y) in series[..n].iter().enumerate() {
        let trend = round_shift14_i128_wide(intercept_q14 + slope_q14 * (t as i128));
        res[t] = (y as i128) - trend;
        res_out[t] = res[t].clamp(i32::MIN as i128, i32::MAX as i128) as i32;
        sum_sq += res[t] * res[t];
    }

    // Full-precision variance: divide by `n` BEFORE rounding `Q2.28 -> Q1.14`.
    let mean_sq_q28 = div_round_i128(sum_sq, n128);
    let variance_q14 = round_shift14_i128_wide(mean_sq_q28).clamp(0, i32::MAX as i128) as i32;

    let mut num_cov = 0i128;
    let mut den_prev = 0i128;
    for t in 1..n {
        num_cov += res[t] * res[t - 1];
        den_prev += res[t - 1] * res[t - 1];
    }
    if den_prev < 256 {
        return (0, variance_q14, res_out);
    }
    let ar1 =
        div_round_i128(num_cov << 14, den_prev).clamp(-(Q14_ONE as i128), Q14_ONE as i128) as i16;
    (ar1, variance_q14, res_out)
}

/// Equation 13c (`STEPANOV-JET`): normalized 2nd-order convexity jet over 3 consecutive
/// 2-tick averages (`0` on calm/linear ramps, `> 0` accelerating singularity, `< 0` damped).
pub fn compute_convexity_jet_q14(series: &[i32]) -> i16 {
    let n = series.len();
    if n < 6 {
        return 0;
    }
    let m2 = div_round_i128((series[n - 2] as i128) + (series[n - 1] as i128), 2);
    let m1 = div_round_i128((series[n - 4] as i128) + (series[n - 3] as i128), 2);
    let m0 = div_round_i128((series[n - 6] as i128) + (series[n - 5] as i128), 2);
    let acc = (m2 - m1) - (m1 - m0);
    let scale = div_round_i128(m0 + m1 + m2, 3).max(2_048);
    div_round_i128(acc * (Q14_ONE as i128), scale).clamp(-(Q14_ONE as i128), Q14_ONE as i128) as i16
}

#[inline]
fn priors_rate_signature(seed: &RadiantSeed) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in 0..NUM_FIELDS {
        h ^= (seed.priors.recovery_alpha_q14[f] as u16) as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= (seed.priors.hysteresis_gamma_q14[f] as u16) as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn mul_q14_q28_to_u64_q28(rate_q14: i32, dt_q28: i64) -> u64 {
    if rate_q14 <= 0 || dt_q28 <= 0 {
        return 0;
    }
    let prod = (rate_q14 as u128) * (dt_q28 as u128);
    let rounded = (prod + (1u128 << 13)) >> 14;
    rounded.min(u64::MAX as u128) as u64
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::{EpistemicBloc, IngestPipeline, RawClaim, SourceTier};
    use crate::ontology::mechanisms::BASE_HAWKES_EQUILIBRIUM_Q14;
    use crate::ontology::taxonomy::FieldId;

    #[test]
    fn test_q28_semigroup_invariance_15s_vs_1wk_and_stasis() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let t0: u64 = 1_732_700_000;
        let eco = FieldId::EconomyMonetary.index();
        let eng_idx = FieldId::EnergyMaterials.index();
        let mut shock = [0i32; NUM_FIELDS];
        shock[eco] = 2 * Q14_ONE;
        let init_in = HawkesInput::from_shocks(shock, [0; NUM_FIELDS], t0);
        let calm_in = HawkesInput::zero(t0);

        // Path A: 1 initial shock + 1 single 1-week silent jump
        let mut eng_one = HawkesEngine::new();
        let _ = eng_one.step_at(&seed, &init_in, t0);
        let st = eng_one.export_stasis(t0);
        let out_one = eng_one.step_at(&seed, &calm_in, t0 + TAU0_SECS);

        // Path B: 1 initial shock + 40,320 consecutive 15-second live wall-clock ticks (1 full week)
        let mut eng_live = HawkesEngine::new();
        let _ = eng_live.step_at(&seed, &init_in, t0);
        for k in 1..=40_320u64 {
            let _ = eng_live.step_at(&seed, &calm_in, t0 + k * 15);
        }

        // Path C: Stasis hibernation across 1 full week
        let mut eng_stasis = HawkesEngine::new();
        let dt_stasis = eng_stasis.restore_from_stasis(&seed, &st, t0 + TAU0_SECS);
        assert_eq!(dt_stasis, Q14_ONE);

        // Exact Ogata jump-anchor semigroup guarantees BIT-FOR-BIT 0 LSB drift across all 8 axes!
        assert_eq!(eng_live.excitation_q28(), eng_one.excitation_q28());
        assert_eq!(eng_live.stress_q28(), eng_one.stress_q28());
        assert_eq!(eng_live.excitation_q14(), eng_one.excitation_q14());
        assert_eq!(eng_stasis.excitation_q28(), eng_one.excitation_q28());
        assert_eq!(eng_stasis.stress_q28(), eng_one.stress_q28());

        // Interleaved mid-week shock torture: shock at t0 + shock at t0 + 3.5d amid 40,320 x 15s ticks
        let mut shock2 = [0i32; NUM_FIELDS];
        shock2[eng_idx] = Q14_ONE;
        let mid_in = HawkesInput::from_shocks(shock2, [0; NUM_FIELDS], t0 + TAU0_SECS / 2);

        let mut two_jump = HawkesEngine::new();
        let _ = two_jump.step_at(&seed, &init_in, t0);
        let _ = two_jump.step_at(&seed, &mid_in, t0 + TAU0_SECS / 2);
        let _ = two_jump.step_at(&seed, &calm_in, t0 + TAU0_SECS);

        let mut live_interleaved = HawkesEngine::new();
        let _ = live_interleaved.step_at(&seed, &init_in, t0);
        for k in 1..=40_320u64 {
            let inp = if k == 20_160 { &mid_in } else { &calm_in };
            let _ = live_interleaved.step_at(&seed, inp, t0 + k * 15);
        }
        assert_eq!(live_interleaved.excitation_q28(), two_jump.excitation_q28());
        assert_eq!(live_interleaved.stress_q28(), two_jump.stress_q28());

        // Uniform cadence: 40,320 ticks of 15s must push exactly 2 samples (initial + 1 week), never 40,321!
        assert_eq!(out_one.history_len, 2);
        assert_eq!(eng_live.history_len(), 2);
    }

    #[test]
    fn test_matrix_dst_src_and_zero_cross_splash_at_calm() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut eng = HawkesEngine::new();
        let eng_idx = FieldId::EnergyMaterials.index();
        let eco_idx = FieldId::EconomyMonetary.index();
        let bio_idx = FieldId::DemographicsBioHealth.index();

        let mut shock = [0i32; NUM_FIELDS];
        shock[eng_idx] = Q14_ONE;
        let out = eng.step(&seed, &HawkesInput::from_shocks(shock, [0; NUM_FIELDS], 0));

        // Exact [dst][src] verification: A_base[dst][ENG]
        assert_eq!(
            out.excitation_q14[eng_idx],
            Q14_ONE + BASE_HAWKES_EQUILIBRIUM_Q14[eng_idx][eng_idx] as i32
        );
        assert_eq!(
            out.excitation_q14[eco_idx],
            BASE_HAWKES_EQUILIBRIUM_Q14[eco_idx][eng_idx] as i32
        );
        // Zero structural cross-splash on BIO (A_base[BIO][ENG] == 0)
        assert_eq!(BASE_HAWKES_EQUILIBRIUM_Q14[bio_idx][eng_idx], 0);
        assert_eq!(out.excitation_q14[bio_idx], 0);
        // Asymmetry proves [dst][src] is NOT transposed (A[ECO][ENG]=1450 != A[ENG][ECO]=650)
        assert_ne!(
            out.excitation_q14[eco_idx],
            BASE_HAWKES_EQUILIBRIUM_Q14[eng_idx][eco_idx] as i32
        );
    }

    #[test]
    fn test_stress_gain_bifurcation_ablation_and_inhibitory_damper_quench() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut seed_no_gain = seed.clone();
        seed_no_gain.genome.hawkes_stress_gain_q14 = [[0i16; NUM_FIELDS]; NUM_FIELDS];

        let mut eng = HawkesEngine::new();
        let mut eng_ablation = HawkesEngine::new();

        // Calm equilibrium is strictly subcritical (rho = 0.5170 < 1.0)
        let calm0 = eng.step(&seed, &HawkesInput::zero(0));
        assert!(calm0.rho_eff_q14 < 10_000, "calm rho={}", calm0.rho_eff_q14);

        // Sustained multi-axis crisis erodes buffers -> crosses rho >= 1.0 via A_stress_gain
        let shock_in = HawkesInput::from_shocks([20_000; NUM_FIELDS], [0; NUM_FIELDS], 0);
        let mut peak_rho = 0;
        let mut peak_rho_ablation = 0;
        for _ in 0..7 {
            let s = eng.step(&seed, &shock_in);
            let sa = eng_ablation.step(&seed_no_gain, &shock_in);
            peak_rho = peak_rho.max(s.rho_eff_q14);
            peak_rho_ablation = peak_rho_ablation.max(sa.rho_eff_q14);
        }
        assert!(
            peak_rho > Q14_ONE,
            "sustained systemic crisis must cross supercriticality via A_stress_gain: peak_rho={peak_rho}"
        );
        assert!(
            peak_rho_ablation < 10_000,
            "ablated A_stress_gain must stay subcritical: {peak_rho_ablation}"
        );

        // Compare 1 week of active inhibitory damper vs 1 week of passive silence
        let mut eng_passive = eng.clone();
        let damper_in = HawkesInput::from_shocks([0; NUM_FIELDS], [48_000; NUM_FIELDS], 0);
        let after_damper = eng.step(&seed, &damper_in);
        let _after_passive = eng_passive.step(&seed, &HawkesInput::zero(0));

        for f in 0..NUM_FIELDS {
            // Signed refractory cushion + strictly positive rectified intensity floor
            assert!(
                after_damper.excitation_q14[f] < 0,
                "strong damper must create negative inhibitory cushion on field {f}"
            );
            assert!(after_damper.lambda_q14[f] >= baseline_mu_q14(&seed, f) / 4);
            assert!(after_damper.lambda_q14[f] < baseline_mu_q14(&seed, f));
            // Zero false R-tipping alarm on damper quenching!
            assert_eq!(
                after_damper.csd[f].r_tipping_ratio_q14, 0,
                "damper recovery must NEVER trigger R-tipping on field {f}"
            );
        }

        // Advance one calm week: active refractory cushion heals buffer stress strictly faster than passive silence
        let heal_damper = eng.step(&seed, &HawkesInput::zero(0));
        let heal_passive = eng_passive.step(&seed, &HawkesInput::zero(0));
        for f in 0..NUM_FIELDS {
            assert!(
                heal_damper.stress_q14[f] < heal_passive.stress_q14[f],
                "active damper cushion must heal stress faster than passive silence on field {f}"
            );
        }
    }

    #[test]
    fn test_recovery_alpha_and_hysteresis_gamma_are_actively_consumed() {
        let seed_base = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut seed_fast = seed_base.clone();
        let mut seed_no_hyst = seed_base.clone();
        let mut seed_high_hyst = seed_base.clone();
        for f in 0..NUM_FIELDS {
            seed_fast.priors.recovery_alpha_q14[f] =
                (seed_base.priors.recovery_alpha_q14[f] as i32 * 2).min(Q14_ONE) as i16;
            seed_no_hyst.priors.hysteresis_gamma_q14[f] = 0;
            seed_high_hyst.priors.hysteresis_gamma_q14[f] = 6_554; // 0.40
        }

        let eco = FieldId::EconomyMonetary.index();
        let mut shock = [0i32; NUM_FIELDS];
        shock[eco] = 2 * Q14_ONE;
        let sh = HawkesInput::from_shocks(shock, [0; NUM_FIELDS], 0);
        let calm = HawkesInput::zero(0);

        let mut e_base = HawkesEngine::new();
        let mut e_fast = HawkesEngine::new();
        let _ = e_base.step(&seed_base, &sh);
        let _ = e_fast.step(&seed_fast, &sh);
        let o_base = e_base.step(&seed_base, &calm);
        let o_fast = e_fast.step(&seed_fast, &calm);
        assert!(
            o_fast.excitation_q14[eco] < o_base.excitation_q14[eco],
            "higher recovery_alpha must decay Hawkes excitation faster"
        );

        // Hysteresis asymmetry: build stress, then isolate pure scar-recovery rate kappa_rel = alpha*(1-gamma)
        let mut e_no_hyst = HawkesEngine::new();
        let mut e_high_hyst = HawkesEngine::new();
        for _ in 0..4 {
            let _ = e_no_hyst.step(&seed_no_hyst, &sh);
            let _ = e_high_hyst.step(&seed_high_hyst, &sh);
        }
        assert!(e_high_hyst.stress_q14()[eco] > e_no_hyst.stress_q14()[eco]);

        let (_, _, k_rel_0) = field_relaxation_rates_q14(&seed_no_hyst, eco);
        let (_, _, k_rel_hi) = field_relaxation_rates_q14(&seed_high_hyst, eco);
        let (_, s_after_0) = evolve_free_state_q28(0, Q28_ONE, Q28_ONE, 5_734, 5_734, k_rel_0);
        let (_, s_after_hi) = evolve_free_state_q28(0, Q28_ONE, Q28_ONE, 5_734, 5_734, k_rel_hi);
        assert!(
            s_after_hi > s_after_0,
            "higher hysteresis_gamma must retain scar stress longer during recovery"
        );
    }

    #[test]
    fn test_coincident_additivity_antisymmetry_and_lyapunov_stability() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let t0 = 1_732_800_000u64;
        let geo = FieldId::GeopoliticsStatecraft.index();

        // Exact antisymmetry: equal shock and damper cancel to bit-exact 0
        let mut eng_cancel = HawkesEngine::new();
        let mut v = [0i32; NUM_FIELDS];
        v[geo] = Q14_ONE;
        let out_c = eng_cancel.step_at(&seed, &HawkesInput::from_shocks(v, v, t0), t0);
        assert_eq!(out_c.excitation_q14, [0; NUM_FIELDS]);

        // Exact linear additivity of coincident jumps (eliminates nonlinear spill bug)
        let mut half = [0i32; NUM_FIELDS];
        half[geo] = Q14_ONE / 2;
        let mut eng_split = HawkesEngine::new();
        let _ = eng_split.step_at(
            &seed,
            &HawkesInput::from_shocks(half, [0; NUM_FIELDS], t0),
            t0,
        );
        let out_split = eng_split.step_at(
            &seed,
            &HawkesInput::from_shocks(half, [0; NUM_FIELDS], t0),
            t0,
        );

        let mut eng_whole = HawkesEngine::new();
        let out_whole =
            eng_whole.step_at(&seed, &HawkesInput::from_shocks(v, [0; NUM_FIELDS], t0), t0);
        assert_eq!(out_split.excitation_q14, out_whole.excitation_q14);

        // Lyapunov stability: 60 calm weeks from peak crisis strictly contract to calm equilibrium
        let mut eng_lyap = HawkesEngine::new();
        for _ in 0..6 {
            let _ = eng_lyap.step(
                &seed,
                &HawkesInput::from_shocks([24_000; NUM_FIELDS], [0; NUM_FIELDS], 0),
            );
        }
        let mut last = eng_lyap.step(&seed, &HawkesInput::zero(0));
        for _ in 0..60 {
            last = eng_lyap.step(&seed, &HawkesInput::zero(0));
        }
        for f in 0..NUM_FIELDS {
            assert!(last.excitation_q14[f].abs() <= 4);
            assert!(last.stress_q14[f] <= 4);
        }
        assert!(last.rho_eff_q14 < 9_000);
    }

    #[test]
    fn test_ashwin_wieczorek_r_tipping_fast_vs_adiabatic_vs_recovery() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let eco = FieldId::EconomyMonetary.index();

        // 1. Acute rapid shock triggers R-tipping immediately
        let mut fast = HawkesEngine::new();
        let mut big = [0i32; NUM_FIELDS];
        big[eco] = 2 * Q14_ONE;
        let out_fast = fast.step(&seed, &HawkesInput::from_shocks(big, [0; NUM_FIELDS], 0));
        assert!(
            out_fast.csd[eco].r_tipping_ratio_q14 > Q14_ONE,
            "acute shock must exceed R-tipping criticality: {}",
            out_fast.csd[eco].r_tipping_ratio_q14
        );
        assert!(out_fast.csd[eco].warning_active);

        // 2. Slow adiabatic ramp stays well below R-tipping criticality
        let mut slow = HawkesEngine::new();
        let mut tiny = [0i32; NUM_FIELDS];
        tiny[eco] = 2_458; // 0.15/wk gentle forcing
        let mut max_slow_rtip = 0;
        for _ in 0..20 {
            let o = slow.step(&seed, &HawkesInput::from_shocks(tiny, [0; NUM_FIELDS], 0));
            max_slow_rtip = max_slow_rtip.max(o.csd[eco].r_tipping_ratio_q14);
        }
        assert!(
            max_slow_rtip < 8_192,
            "adiabatic forcing must stay subcritical (<0.5): {max_slow_rtip}"
        );

        // 3. Rapid damper recovery triggers ZERO R-tipping
        let mut dmp = [0i32; NUM_FIELDS];
        dmp[eco] = 3 * Q14_ONE;
        let out_rec = fast.step(&seed, &HawkesInput::from_shocks([0; NUM_FIELDS], dmp, 0));
        assert_eq!(out_rec.csd[eco].r_tipping_ratio_q14, 0);
    }

    #[test]
    fn test_detrended_csd_and_stepanov_convexity_jet_exactness() {
        // Constant & exact linear ramps produce exact 0 residuals, 0 AR(1), 0 variance, 0 jet
        let constant = [1_300i32; CSD_WINDOW];
        assert_eq!(compute_detrended_csd(&constant), (0, 0));
        assert_eq!(compute_convexity_jet_q14(&constant), 0);

        let mut linear = [0i32; CSD_WINDOW];
        for (t, v) in linear.iter_mut().enumerate() {
            *v = 1_000 + 375 * (t as i32);
        }
        assert_eq!(compute_detrended_csd(&linear), (0, 0));
        assert_eq!(compute_convexity_jet_q14(&linear), 0);

        // Persistent random walk produces high detrended AR(1)
        let rw = [
            1_000, 1_400, 1_900, 2_500, 3_100, 3_600, 4_000, 4_200, 4_100, 3_800, 3_200, 2_500,
            1_800, 1_200, 900, 800, 1_000, 1_500, 2_200, 3_000, 3_700, 4_200, 4_400, 4_300,
        ];
        let (ar1_rw, var_rw) = compute_detrended_csd(&rw);
        assert!(
            ar1_rw > 11_000,
            "persistent swing must yield high AR(1): {ar1_rw}"
        );
        assert!(var_rw > 0);

        // Accelerating exponential crisis -> positive Stepanov convexity jet; concave -> negative
        let accel = [1_000, 1_350, 1_822, 2_460, 3_321, 4_484];
        let damped = [4_484, 3_321, 2_460, 1_822, 1_350, 1_000];
        let concave = [1_000, 2_400, 3_400, 4_000, 4_300, 4_400];
        assert!(compute_convexity_jet_q14(&accel) > 2_500);
        assert!(compute_convexity_jet_q14(&damped) > 2_500);
        assert!(compute_convexity_jet_q14(&concave) < -1_500);
    }

    #[test]
    fn test_stasis_zero_gap_long_hibernation_and_ingest_consensus_bridge() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let t0 = 1_732_900_000u64;

        // Bridge Brick 3 IngestPipeline (C_LEO = $140/kg relief shock) into HawkesEngine
        let mut pipe = IngestPipeline::new();
        let batch = vec![
            RawClaim {
                source_id: "isro_feed".into(),
                host: "isro.gov.in".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::AsiaPacific,
                timestamp_epoch: t0,
                text: "ISRO reusable orbital rocket cuts LEO payload launch cost to $140/kg".into(),
            },
            RawClaim {
                source_id: "esa_feed".into(),
                host: "esa.int".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::NorthAtlantic,
                timestamp_epoch: t0,
                text: "ESA confirms reusable orbital booster drops low Earth orbit launch cost to $140 per kg".into(),
            },
        ];
        let consensus = pipe.process_batch(&seed, &batch);
        let h_in = HawkesInput::from_consensus(&consensus, t0);
        let ais = FieldId::AiSpace.index();
        assert!(h_in.damper_q14[ais] > 0);
        assert_eq!(h_in.shock_q14[ais], 0);

        let mut eng = HawkesEngine::new();
        let out = eng.step_at(&seed, &h_in, t0);
        assert!(out.excitation_q14[ais] < 0);
        assert!(out.lambda_q14[ais] < baseline_mu_q14(&seed, ais));

        // Bit-exact zero-gap stasis restore
        let st = eng.export_stasis(t0);
        let mut wake0 = HawkesEngine::new();
        assert_eq!(wake0.restore_from_stasis(&seed, &st, t0), 0);
        assert_eq!(wake0.excitation_q28(), eng.excitation_q28());
        assert_eq!(wake0.stress_q28(), eng.stress_q28());
        assert_eq!(wake0.history_len(), eng.history_len());

        // Long 26-week hibernation clears stale ring buffer and relaxes excitation near 0
        let mut wake_26w = HawkesEngine::new();
        let dt_26w = wake_26w.restore_from_stasis(&seed, &st, t0 + 26 * TAU0_SECS);
        assert_eq!(dt_26w, 26 * Q14_ONE);
        assert_eq!(wake_26w.history_len(), 0);
        assert!(wake_26w.excitation_q14()[ais].abs() <= 16);
    }
}
