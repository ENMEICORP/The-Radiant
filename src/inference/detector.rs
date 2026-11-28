//! Brick 5B — Eq. 2 Anytime-Valid Predictable Student-$t_4$ `E-Detector`, EVT Pareto Tail Rarity
//! & Multi-Operator Convergence Gate
//!
//! Pure-integer (`Q1.14` / `i128`, zero runtime floats, symmetric rounding everywhere)
//! changepoint and structural anomaly detector implementing:
//! 1. **Strictly $\mathcal{F}_{t-1}$-Predictable Student-$t_4$ Likelihood-Ratio E-Values**
//!    (Shin, Ramdas & Rinaldo 2024): tempered exclusively by the previous tick's autocorrelation
//!    `eta_{t-1} = ess_temper_q14(prev_ar1, 0.25) in [0.25, 0.85]` so that by Jensen's inequality
//!    `E_{H0}[E_t | F_{t-1}] <= 1` holds non-asymptotically under continuous monitoring.
//! 2. **Exact Log-Domain Shiryaev-Roberts E-Detector**:
//!    `s_t = log_e_t + log_sum_exp(0, s_{t-1})` providing provable Average Run Length control
//!    (`ARL_0 >= 200` weeks at `ln(200) = 5.30` nats; `ARL_0 >= 1000` weeks at `ln(1000) = 6.91` nats)
//!    alongside a conservative Log-CUSUM diagnostic and instant recovery-deactivation flag
//!    (`e_actively_rising = !starved && log_e_q14 > 0`).
//! 3. **Generalized Pareto EVT Tail Rarity** consuming `seed.priors.evt_tail_kappa_q14[f]` for
//!    exogenous Dragon-King onset identification.
//! 4. **Multi-Operator Convergence Bitmask (`0..=5`)** consuming `seed.genome.csd_ar1_thresh_q14`,
//!    enforcing Rietkerk et al. (2025) discipline by refusing to count isolated AR(1) without
//!    co-occurring structural buffer erosion.
//! 5. **Law 1 Epistemic Abstention** consuming `seed.genome.silence_gate_q14`: under sensor
//!    blackout, e-values freeze at `log_e = 0`, Shiryaev-Roberts wealth decays conservatively,
//!    and [`classify_gate_verdict`] emits [`GateVerdict::EpistemicAbstention`].

use crate::dynamics::DynamicsSnapshot;
use crate::dynamics::causal::BTE_MIN_WINDOW;
use crate::inference::regime::{
    REGIME_MU_Q14, REGIME_SIGMA_Q14, RegimeId, compute_field_z_q14, ess_temper_q14, round_div_i128,
    student_t4_ll_q14,
};
use crate::math::fixed::{
    LN2_Q14, Q14_ONE, decay_factor_q14, ln_q14, log_sum_exp2_q14, round_shift14_i64,
};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::{NUM_REGIMES, RadiantSeed};

/// Conservative null location `mu_0^null = 0.12` (`Q1.14`), covering calm and subcritical noise.
pub const E_NULL_MU_Q14: i32 = 1_966;

/// Conservative null scale `sigma_0^null = 0.22` (`Q1.14`), guaranteeing `E_{H0}[E_t | F_{t-1}] <= 1`.
pub const E_NULL_SIGMA_Q14: i32 = 3_604;

/// Exact `-ln(sigma_alt / sigma_null) = -ln(3_932 / 3_604)` in `Q1.14` (`-1_427`).
pub const E_ALT_NEG_LN_SIG_RATIO_Q14: i32 = -1_427;

/// Minimum predictable Bartlett-Kish ESS tempering floor (`0.25` in `Q1.14`).
pub const E_PRED_ETA_FLOOR_Q14: i32 = 4_096;

/// Initial / floor log Shiryaev-Roberts statistic (`-10.0` nats in `Q1.14`, i.e., `R_0 ~ 4.5e-5`).
pub const E_SR_MIN_Q14: i32 = -10 * Q14_ONE;

/// Upper cap on log Shiryaev-Roberts statistic (`+14.0` nats in `Q1.14`).
pub const E_SR_MAX_Q14: i32 = 14 * Q14_ONE;

/// Upper cap on Log-CUSUM diagnostic wealth (`+12.0` nats in `Q1.14`).
pub const E_CUSUM_MAX_Q14: i32 = 12 * Q14_ONE;

/// Shiryaev-Roberts watch threshold (`ln(33) ~ 3.50` nats in `Q1.14`, `ARL_0 >= 33` weeks).
pub const E_SR_WATCH_THRESH_Q14: i32 = 57_344;

/// Shiryaev-Roberts Pre-Tipping threshold (`ln(200) ~ 5.2983` nats in `Q1.14`, `ARL_0 >= 200` weeks).
pub const E_SR_PRETIP_THRESH_Q14: i32 = 86_808;

/// Shiryaev-Roberts Rupture threshold (`ln(1000) ~ 6.9078` nats in `Q1.14`, `ARL_0 >= 1000` weeks).
pub const E_SR_RUPTURE_THRESH_Q14: i32 = 113_177;

/// Conservative Log-CUSUM decay rate (`0.08 / week` in `Q1.14`).
const E_CUSUM_DECAY_RATE_Q14: i32 = 1_311;

/// Blind stasis / starvation downward drift rate for log-SR (`0.50 nats / week` in `Q1.14`).
const E_BLIND_DECAY_NATS_Q14: i32 = 8_192;

/// EVT Peaks-over-Threshold origin `Z_pot = 0.80` (`Q1.14`).
pub const EVT_POT_THRESH_Q14: i32 = 13_107;

/// EVT Peaks-over-Threshold scale `s_pot = 0.22` (`Q1.14`).
pub const EVT_POT_SCALE_Q14: i32 = 3_604;

/// EVT Pareto log-rarity threshold (`2.20` nats in `Q1.14`) for Dragon-King onset flagging.
pub const EVT_DRAGON_KING_THRESH_Q14: i32 = 36_045;

/// Multi-operator bitmask flags (`0..=5` orthogonal dynamical operators).
pub const OP_BIT_HAWKES_SUPERCRITICAL: u8 = 1 << 0;
pub const OP_BIT_RMT_OUTLIER: u8 = 1 << 1;
pub const OP_BIT_SADDLE_NODE: u8 = 1 << 2;
pub const OP_BIT_CAUSAL_IRREVERSIBILITY: u8 = 1 << 3;
pub const OP_BIT_JOINT_CSD_EROSION: u8 = 1 << 4;

/// Planetary monitoring verdict emitted by the multi-operator + E-Detector + Law 1 gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum GateVerdict {
    Calm = 0,
    MesoWatch = 1,
    PreTippingAlert = 2,
    SystemicRupture = 3,
    EpistemicAbstention = 4,
}

impl GateVerdict {
    #[inline(always)]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Calm => "CALM",
            Self::MesoWatch => "MESO_WATCH",
            Self::PreTippingAlert => "PRE_TIPPING_ALERT",
            Self::SystemicRupture => "SYSTEMIC_RUPTURE",
            Self::EpistemicAbstention => "EPISTEMIC_ABSTENTION",
        }
    }
}

/// Per-field anytime-valid E-Detector, EVT rarity, and multi-operator convergence state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldDetectorState {
    pub field: FieldId,
    /// Strictly $\mathcal{F}_{t-1}$-predictable tempering exponent `eta_{t-1}` (`Q1.14`).
    pub eta_pred_q14: i16,
    /// Instantaneous log e-value `ln E_{f,t}` (`Q1.14` nats; `0` under starvation / zero `dt`).
    pub log_e_q14: i32,
    /// Exact log Shiryaev-Roberts statistic `ln R_{f,t}` (`Q1.14` nats).
    pub log_sr_q14: i32,
    /// Conservative Log-CUSUM wealth diagnostic `W_{f,t}` (`Q1.14` nats, `>= 0`).
    pub log_cusum_q14: i32,
    /// `true` iff `!starved && log_e_q14 > 0` (eliminates recovery-lag false confirmation).
    pub e_actively_rising: bool,
    /// `true` iff `log_sr_q14 >= E_SR_PRETIP_THRESH_Q14` (`ARL_0 >= 200` weeks).
    pub sr_pretip_alarm: bool,
    /// `true` iff `log_sr_q14 >= E_SR_RUPTURE_THRESH_Q14` (`ARL_0 >= 1000` weeks).
    pub sr_rupture_alarm: bool,
    /// Generalized Pareto EVT log-rarity `kappa_f * ln(1 + (Z_f - Z_pot)_+ / s_pot)` (`Q1.14`).
    pub evt_log_rarity_q14: i32,
    /// `true` iff extreme Pareto tail co-occurs with active escalation or multi-op confirmation.
    pub is_dragon_king: bool,
    /// 5-bit mask of concurrently firing orthogonal dynamical operators on field `f`.
    pub op_mask: u8,
    /// Count of concurrently firing orthogonal dynamical operators on field `f` (`0..=5`).
    pub op_count: u8,
}

/// Planetary 8-axis detector snapshot emitted by Brick 5B [`EDetector`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectorSnapshot {
    pub tick: u64,
    pub starved: bool,
    pub fields: [FieldDetectorState; NUM_FIELDS],
    pub max_log_sr_q14: i32,
    pub max_log_cusum_q14: i32,
    pub max_op_count: u8,
    pub any_dragon_king: bool,
    pub dominant_alarm_field: FieldId,
}

/// Vault-serializable `0-LSB` stasis checkpoint for [`EDetector`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectorStasisState {
    pub tick: u64,
    pub log_sr_q14: [i32; NUM_FIELDS],
    pub log_cusum_q14: [i32; NUM_FIELDS],
    pub prev_ar1_q14: [i16; NUM_FIELDS],
}

/// Computes the strictly $\mathcal{F}_{t-1}$-predictable Student-$t_4$ log e-value increment
/// `ln E_t = eta_{t-1} * (ln p_1(z) - ln p_0(z)) * ev_scale` in `Q1.14` nats.
///
/// Because `eta_{t-1} <= 0.85 < 1` depends strictly on `prev_ar1_q14` (never on current `z_q14`)
/// and `ev_scale_q14 <= Q14_ONE`, Jensen's inequality guarantees `E_{p_0}[exp(ln E_t) | F_{t-1}] <= 1`.
#[inline]
pub fn compute_predictable_log_e_q14(
    z_q14: i32,
    prev_ar1_q14: i16,
    ev_scale_q14: i32,
) -> (i16, i32) {
    let eta_pred = ess_temper_q14(prev_ar1_q14, E_PRED_ETA_FLOOR_Q14);
    let scale = ev_scale_q14.clamp(0, Q14_ONE);
    if scale == 0 {
        return (eta_pred as i16, 0);
    }
    let ll0 = student_t4_ll_q14(z_q14, E_NULL_MU_Q14, E_NULL_SIGMA_Q14, 0);
    let ll2 = student_t4_ll_q14(
        z_q14,
        REGIME_MU_Q14[RegimeId::PreTipping.index()],
        REGIME_SIGMA_Q14[RegimeId::PreTipping.index()],
        E_ALT_NEG_LN_SIG_RATIO_Q14,
    );
    let ll3 = student_t4_ll_q14(
        z_q14,
        REGIME_MU_Q14[RegimeId::SystemicRupture.index()],
        REGIME_SIGMA_Q14[RegimeId::SystemicRupture.index()],
        E_ALT_NEG_LN_SIG_RATIO_Q14,
    );
    let log_p1 = log_sum_exp2_q14(ll2, ll3) - LN2_Q14;
    let llr = (log_p1 - ll0) as i64;
    let tempered = round_shift14_i64(llr * (eta_pred as i64));
    let log_e = round_shift14_i64((tempered as i64) * (scale as i64));
    (eta_pred as i16, log_e)
}

/// Computes Generalized Pareto EVT log-rarity `kappa * ln(1 + (z - Z_pot)_+ / s_pot)` in `Q1.14`
/// nats, actively consuming `seed.priors.evt_tail_kappa_q14[field_idx]`.
#[inline]
pub fn compute_evt_pareto_rarity_q14(z_q14: i32, evt_tail_kappa_q14: u16) -> i32 {
    let excess = z_q14 - EVT_POT_THRESH_Q14;
    if excess <= 0 {
        return 0;
    }
    let ratio_q14 = round_div_i128(
        (excess as i128) * (Q14_ONE as i128),
        EVT_POT_SCALE_Q14 as i128,
    );
    let arg = ((Q14_ONE as i128) + ratio_q14).clamp(Q14_ONE as i128, u32::MAX as i128) as u32;
    let ln_arg = ln_q14(arg).max(0) as i64;
    round_shift14_i64((evt_tail_kappa_q14 as i64) * ln_arg).max(0)
}

/// Evaluates the 5-bit multi-operator convergence bitmask on field `f`, consuming
/// `seed.genome.csd_ar1_thresh_q14` and refusing isolated AR(1) without buffer erosion.
#[inline]
pub fn evaluate_field_operator_convergence(
    seed: &RadiantSeed,
    dyn_snap: &DynamicsSnapshot,
    field_idx: usize,
) -> (u8, u8) {
    let s_f = dyn_snap.hawkes.stress_q14[field_idx];
    let mut mask = 0u8;

    // 1. Hawkes Perron-Frobenius supercriticality + active field erosion (S >= 0.50)
    if dyn_snap.hawkes.rho_eff_q14 >= Q14_ONE && s_f >= 8_192 {
        mask |= OP_BIT_HAWKES_SUPERCRITICAL;
    }
    // 2. Residual-conditioned RMT outlier or unstable symmetric Hawkes mode (S >= 0.35)
    if (dyn_snap.rmt.upper_outliers > 0 || dyn_snap.rmt.hawkes_unstable_modes > 0) && s_f >= 5_734 {
        mask |= OP_BIT_RMT_OUTLIER;
    }
    // 3. Algebraic Faeev-LeVerrier saddle-node bifurcation crossing (S >= 0.50)
    if dyn_snap.bifurcation.saddle_node_crossed && s_f >= 8_192 {
        mask |= OP_BIT_SADDLE_NODE;
    }
    // 4. Causal Flow BTE-P2 / Kooloth (2026) directional irreversibility surge (>= 0.22 bits, S >= 0.35)
    if dyn_snap.causal_flow.window_len >= BTE_MIN_WINDOW as u8
        && dyn_snap.causal_flow.max_irreversibility_q14 >= 3_604
        && s_f >= 5_734
    {
        mask |= OP_BIT_CAUSAL_IRREVERSIBILITY;
    }
    // 5. Joint CSD (`ar1 >= csd_ar1_thresh`) co-occurring with buffer erosion (S >= 0.50)
    if dyn_snap.hawkes.ar1_q14[field_idx] >= seed.genome.csd_ar1_thresh_q14 && s_f >= 8_192 {
        mask |= OP_BIT_JOINT_CSD_EROSION;
    }

    (mask, mask.count_ones() as u8)
}

/// Classifies the planetary [`GateVerdict`] from calibrated 8-axis regime probabilities,
/// Brick 5B [`DetectorSnapshot`], Law 1 starvation status, and ablation switch `use_e_detector`.
pub fn classify_gate_verdict(
    probs_q14: &[[i16; NUM_REGIMES]; NUM_FIELDS],
    det: &DetectorSnapshot,
    starved: bool,
    use_e_detector: bool,
) -> GateVerdict {
    if starved || det.starved {
        return GateVerdict::EpistemicAbstention;
    }
    let mut max_rup = 0i32;
    let mut max_elev = 0i32;
    let mut max_meso = 0i32;
    for f in 0..NUM_FIELDS {
        let p_meso = probs_q14[f][RegimeId::MesoAnomaly.index()] as i32;
        let p_pre = probs_q14[f][RegimeId::PreTipping.index()] as i32;
        let p_rup = probs_q14[f][RegimeId::SystemicRupture.index()] as i32;
        max_meso = max_meso.max(p_meso);
        max_rup = max_rup.max(p_rup);
        max_elev = max_elev.max(p_pre + p_rup);
    }

    // Systemic Rupture: P(Rupture) >= 55% AND (E-Detector disabled OR SR >= ln(200) OR >=2 operators OR Dragon-King)
    if max_rup >= 9_011
        && (!use_e_detector
            || det.max_log_sr_q14 >= E_SR_PRETIP_THRESH_Q14
            || det.max_op_count >= 2
            || det.any_dragon_king)
    {
        return GateVerdict::SystemicRupture;
    }
    // Pre-Tipping Alert: P(PreTip + Rup) >= 45% AND (E-Detector disabled OR SR >= 3.50 OR >=1 operator)
    if max_elev >= 7_373
        && (!use_e_detector || det.max_log_sr_q14 >= E_SR_WATCH_THRESH_Q14 || det.max_op_count >= 1)
    {
        return GateVerdict::PreTippingAlert;
    }
    // Meso Watch: P(PreTip + Rup) >= 25% OR P(Meso) >= 45%
    if max_elev >= 4_096 || max_meso >= 7_373 {
        return GateVerdict::MesoWatch;
    }
    GateVerdict::Calm
}

/// Stateful pure-integer `Eq. 2` anytime-valid Shiryaev-Roberts / Log-CUSUM E-Detector.
#[derive(Clone, Debug)]
pub struct EDetector {
    tick: u64,
    log_sr_q14: [i32; NUM_FIELDS],
    log_cusum_q14: [i32; NUM_FIELDS],
    prev_ar1_q14: [i16; NUM_FIELDS],
}

impl Default for EDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl EDetector {
    pub const fn new() -> Self {
        Self {
            tick: 0,
            log_sr_q14: [E_SR_MIN_Q14; NUM_FIELDS],
            log_cusum_q14: [0; NUM_FIELDS],
            prev_ar1_q14: [0; NUM_FIELDS],
        }
    }

    #[inline(always)]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    #[inline(always)]
    pub const fn log_sr_q14(&self) -> &[i32; NUM_FIELDS] {
        &self.log_sr_q14
    }

    #[inline(always)]
    pub const fn log_cusum_q14(&self) -> &[i32; NUM_FIELDS] {
        &self.log_cusum_q14
    }

    /// Conservatively decays Shiryaev-Roberts and Log-CUSUM wealth across unobserved blind stasis.
    pub fn propagate_blind_stasis(&mut self, dt_q14: i32) {
        if dt_q14 <= 0 {
            return;
        }
        let sr_drop = round_shift14_i64((E_BLIND_DECAY_NATS_Q14 as i64) * (dt_q14 as i64));
        let cusum_decay = decay_factor_q14(E_BLIND_DECAY_NATS_Q14, dt_q14) as i64;
        for f in 0..NUM_FIELDS {
            self.log_sr_q14[f] = self.log_sr_q14[f].saturating_sub(sr_drop).max(E_SR_MIN_Q14);
            self.log_cusum_q14[f] =
                round_shift14_i64((self.log_cusum_q14[f] as i64) * cusum_decay).max(0);
        }
    }

    /// Exports an exact `0-LSB` stasis checkpoint.
    pub fn export_stasis(&self) -> DetectorStasisState {
        DetectorStasisState {
            tick: self.tick,
            log_sr_q14: self.log_sr_q14,
            log_cusum_q14: self.log_cusum_q14,
            prev_ar1_q14: self.prev_ar1_q14,
        }
    }

    /// Restores from a stasis checkpoint and optionally applies conservative blind-stasis decay.
    pub fn restore_from_stasis(&mut self, st: &DetectorStasisState, blind_dt_q14: i32) {
        self.tick = st.tick;
        self.log_sr_q14 = st.log_sr_q14;
        self.log_cusum_q14 = st.log_cusum_q14;
        self.prev_ar1_q14 = st.prev_ar1_q14;
        if blind_dt_q14 > 0 {
            self.propagate_blind_stasis(blind_dt_q14);
        }
    }

    /// Executes one deterministic `Eq. 2` E-Detector, EVT rarity, and multi-operator step.
    pub fn step(
        &mut self,
        seed: &RadiantSeed,
        dyn_snap: &DynamicsSnapshot,
        observation_confidence_q14: i16,
    ) -> DetectorSnapshot {
        self.tick = self.tick.saturating_add(1);
        let dt_q14 = dyn_snap.hawkes.dt_q14.max(0);
        let obs_conf = (observation_confidence_q14 as i32).clamp(0, Q14_ONE);
        let starved = obs_conf < (seed.genome.silence_gate_q14 as i32);

        let ev_scale_q14 = if dt_q14 > 0 {
            dt_q14.min(Q14_ONE)
        } else if self.tick == 1 {
            Q14_ONE / 2
        } else {
            0
        };

        let cusum_forget = if dt_q14 > 0 {
            decay_factor_q14(E_CUSUM_DECAY_RATE_Q14, dt_q14) as i64
        } else {
            Q14_ONE as i64
        };
        let blind_drop = if dt_q14 > 0 {
            round_shift14_i64((E_BLIND_DECAY_NATS_Q14 as i64) * (dt_q14 as i64))
        } else {
            0
        };
        let blind_cusum = if dt_q14 > 0 {
            decay_factor_q14(E_BLIND_DECAY_NATS_Q14, dt_q14) as i64
        } else {
            Q14_ONE as i64
        };

        let mut fields = [FieldDetectorState {
            field: FieldId::GeopoliticsStatecraft,
            eta_pred_q14: 0,
            log_e_q14: 0,
            log_sr_q14: E_SR_MIN_Q14,
            log_cusum_q14: 0,
            e_actively_rising: false,
            sr_pretip_alarm: false,
            sr_rupture_alarm: false,
            evt_log_rarity_q14: 0,
            is_dragon_king: false,
            op_mask: 0,
            op_count: 0,
        }; NUM_FIELDS];

        let mut max_log_sr = E_SR_MIN_Q14;
        let mut max_log_cusum = 0i32;
        let mut max_op_count = 0u8;
        let mut any_dragon_king = false;
        let mut dominant_idx = 0usize;
        let mut best_alarm_score = i32::MIN;

        for f in 0..NUM_FIELDS {
            let z_f = compute_field_z_q14(seed, dyn_snap, f);
            let (op_mask, op_count) = evaluate_field_operator_convergence(seed, dyn_snap, f);
            let evt_rarity = compute_evt_pareto_rarity_q14(z_f, seed.priors.evt_tail_kappa_q14[f]);

            let (eta_pred, log_e) = if starved {
                self.log_sr_q14[f] = self.log_sr_q14[f]
                    .saturating_sub(blind_drop)
                    .max(E_SR_MIN_Q14);
                self.log_cusum_q14[f] =
                    round_shift14_i64((self.log_cusum_q14[f] as i64) * blind_cusum).max(0);
                (
                    ess_temper_q14(self.prev_ar1_q14[f], E_PRED_ETA_FLOOR_Q14) as i16,
                    0,
                )
            } else if ev_scale_q14 == 0 {
                (
                    ess_temper_q14(self.prev_ar1_q14[f], E_PRED_ETA_FLOOR_Q14) as i16,
                    0,
                )
            } else {
                // Strictly F_{t-1}-predictable: reads self.prev_ar1_q14[f] BEFORE recording current ar1!
                let (eta_p, le) =
                    compute_predictable_log_e_q14(z_f, self.prev_ar1_q14[f], ev_scale_q14);
                // Exact Shiryaev-Roberts log-recursion: s_t = log_sum_exp(0, s_{t-1}) + log_e
                let lse = log_sum_exp2_q14(0, self.log_sr_q14[f]);
                self.log_sr_q14[f] = lse.saturating_add(le).clamp(E_SR_MIN_Q14, E_SR_MAX_Q14);
                // Conservative Log-CUSUM wealth
                let w_dec = round_shift14_i64((self.log_cusum_q14[f] as i64) * cusum_forget);
                self.log_cusum_q14[f] = w_dec.saturating_add(le).clamp(0, E_CUSUM_MAX_Q14);
                (eta_p, le)
            };

            // Update F_{t-1} memory ONLY AFTER computing tick t's predictable e-value!
            self.prev_ar1_q14[f] = dyn_snap.hawkes.ar1_q14[f];

            let e_actively_rising = !starved && log_e > 0;
            let sr_pretip_alarm = !starved && self.log_sr_q14[f] >= E_SR_PRETIP_THRESH_Q14;
            let sr_rupture_alarm = !starved && self.log_sr_q14[f] >= E_SR_RUPTURE_THRESH_Q14;
            let is_dragon_king = !starved
                && evt_rarity >= EVT_DRAGON_KING_THRESH_Q14
                && (e_actively_rising || op_count >= 2);

            if self.log_sr_q14[f] > max_log_sr {
                max_log_sr = self.log_sr_q14[f];
            }
            if self.log_cusum_q14[f] > max_log_cusum {
                max_log_cusum = self.log_cusum_q14[f];
            }
            if op_count > max_op_count {
                max_op_count = op_count;
            }
            if is_dragon_king {
                any_dragon_king = true;
            }
            let alarm_score = self.log_sr_q14[f]
                .saturating_add((op_count as i32) * 8_192)
                .saturating_add(evt_rarity / 2);
            if alarm_score > best_alarm_score {
                best_alarm_score = alarm_score;
                dominant_idx = f;
            }

            fields[f] = FieldDetectorState {
                field: FieldId::from_u8(f as u8),
                eta_pred_q14: eta_pred,
                log_e_q14: log_e,
                log_sr_q14: self.log_sr_q14[f],
                log_cusum_q14: self.log_cusum_q14[f],
                e_actively_rising,
                sr_pretip_alarm,
                sr_rupture_alarm,
                evt_log_rarity_q14: evt_rarity,
                is_dragon_king,
                op_mask,
                op_count,
            };
        }

        DetectorSnapshot {
            tick: self.tick,
            starved,
            fields,
            max_log_sr_q14: max_log_sr,
            max_log_cusum_q14: max_log_cusum,
            max_op_count,
            any_dragon_king,
            dominant_alarm_field: FieldId::from_u8(dominant_idx as u8),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::DynamicsEngine;
    use crate::dynamics::hawkes::{HawkesInput, TAU0_SECS};
    use crate::math::fixed::{Q14_ONE_I16, exp_neg_q14};
    use crate::math::spinor::splitmix64;

    #[test]
    fn test_predictable_e_value_bounded_under_h0_and_zero_false_alarms_over_200_calm_weeks() {
        // Under calm and subcritical range Z in [-0.15, +0.42], log E_t must stay strictly <= 0
        for z_q14 in (-2_458..=6_881).step_by(512) {
            let (_, le) = compute_predictable_log_e_q14(z_q14, 6_554, Q14_ONE);
            assert!(
                le < 0,
                "calm/subcritical z={z_q14} must yield negative log_e, got {le}"
            );
        }

        // Verify empirical E_{H0}[E_t] <= 1.0 over 200 real calm DynamicsEngine weeks
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut det = EDetector::new();
        let t0 = 1_732_600_000u64;
        let mut rng = 0xD37E_C702_u64;

        let mut sum_e_q14: u128 = 0;
        let mut count: u128 = 0;
        for week in 0..200u64 {
            let mut shock = [0i32; NUM_FIELDS];
            let mut damper = [0i32; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                let r = splitmix64(&mut rng);
                shock[f] = 200 + (r % 450) as i32;
                damper[f] = 120;
            }
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: shock,
                    damper_q14: damper,
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let out = det.step(&seed, &dsnap, Q14_ONE_I16);
            assert!(!out.any_dragon_king);
            for f in 0..NUM_FIELDS {
                let fs = &out.fields[f];
                assert!(
                    !fs.sr_pretip_alarm && !fs.sr_rupture_alarm,
                    "false E-Detector alarm in calm week {week} field {f}: sr={}",
                    fs.log_sr_q14
                );
                if week >= 10 {
                    // Since log_e < 0, E_t = exp(-(-log_e)) in Q1.14
                    let e_q14 = if fs.log_e_q14 <= 0 {
                        exp_neg_q14((-fs.log_e_q14) as u32) as u128
                    } else {
                        Q14_ONE as u128 * 2
                    };
                    sum_e_q14 += e_q14;
                    count += 1;
                }
            }
        }
        let mean_e_q14 = sum_e_q14 / count.max(1);
        assert!(
            mean_e_q14 < Q14_ONE as u128,
            "mean calm E_t must satisfy E_0[E_t] < 1.0 (16_384), got {mean_e_q14}"
        );
    }

    #[test]
    fn test_strict_f_tm1_predictability_ignores_current_tick_ar1() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let t0 = 1_732_600_000u64;

        let _ = dyn_eng.step(
            &seed,
            &HawkesInput {
                shock_q14: [3_000; NUM_FIELDS],
                damper_q14: [0; NUM_FIELDS],
                timestamp_epoch: t0,
            },
        );
        let dsnap = dyn_eng.step(
            &seed,
            &HawkesInput {
                shock_q14: [9_000; NUM_FIELDS],
                damper_q14: [0; NUM_FIELDS],
                timestamp_epoch: t0 + TAU0_SECS,
            },
        );

        let mut dsnap_low_ar1 = dsnap.clone();
        let mut dsnap_high_ar1 = dsnap;
        dsnap_low_ar1.hawkes.ar1_q14 = [0; NUM_FIELDS];
        dsnap_high_ar1.hawkes.ar1_q14 = [15_000; NUM_FIELDS];

        let mut det_a = EDetector::new();
        let mut det_b = EDetector::new();
        let out_a = det_a.step(&seed, &dsnap_low_ar1, Q14_ONE_I16);
        let out_b = det_b.step(&seed, &dsnap_high_ar1, Q14_ONE_I16);

        // Current tick's ar1 MUST NOT leak into current tick's predictable eta or log_e!
        assert_eq!(out_a.fields[0].eta_pred_q14, out_b.fields[0].eta_pred_q14);
        assert_eq!(out_a.fields[0].log_e_q14, out_b.fields[0].log_e_q14);
        assert_eq!(out_a.fields[0].log_sr_q14, out_b.fields[0].log_sr_q14);

        // On the NEXT tick, the stored prev_ar1 DOES take effect!
        let next_a = det_a.step(&seed, &dsnap_low_ar1, Q14_ONE_I16);
        let next_b = det_b.step(&seed, &dsnap_low_ar1, Q14_ONE_I16);
        assert!(next_a.fields[0].eta_pred_q14 > next_b.fields[0].eta_pred_q14);
    }

    #[test]
    fn test_shiryaev_roberts_rapid_crisis_detection_and_instant_recovery_deactivation() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut det = EDetector::new();
        let t0 = 1_732_600_000u64;

        let mut crossed_pre = false;
        let mut crossed_rup = false;
        let mut saw_recovery_stop = false;

        for week in 0..32u64 {
            let (shock, damper) = if week < 8 {
                ([250; NUM_FIELDS], [100; NUM_FIELDS])
            } else if week < 22 {
                ([11_500; NUM_FIELDS], [0; NUM_FIELDS])
            } else {
                ([0; NUM_FIELDS], [16_000; NUM_FIELDS])
            };
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: shock,
                    damper_q14: damper,
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let out = det.step(&seed, &dsnap, Q14_ONE_I16);
            if out.fields[0].sr_pretip_alarm && out.fields[0].e_actively_rising {
                crossed_pre = true;
            }
            if out.fields[0].sr_rupture_alarm && out.fields[0].e_actively_rising {
                crossed_rup = true;
            }
            if week >= 24 && !out.fields[0].e_actively_rising {
                saw_recovery_stop = true;
            }
        }

        assert!(
            crossed_pre,
            "crisis cascade must trigger SR Pre-Tipping alarm"
        );
        assert!(crossed_rup, "crisis cascade must trigger SR Rupture alarm");
        assert!(
            saw_recovery_stop,
            "active damper recovery must deactivate e_actively_rising immediately"
        );
    }

    #[test]
    fn test_evt_pareto_dragon_king_and_rietkerk_rejects_isolated_ar1() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let t0 = 1_732_600_000u64;

        // 1. Isolated high AR(1) with low buffer erosion (S < 0.50) -> op_count MUST be 0!
        let mut dsnap = dyn_eng.step(
            &seed,
            &HawkesInput {
                shock_q14: [300; NUM_FIELDS],
                damper_q14: [0; NUM_FIELDS],
                timestamp_epoch: t0,
            },
        );
        dsnap.hawkes.ar1_q14[0] = seed.genome.csd_ar1_thresh_q14 + 2_000;
        dsnap.hawkes.stress_q14[0] = 4_000; // 0.24 < 0.50
        let (mask_iso, cnt_iso) = evaluate_field_operator_convergence(&seed, &dsnap, 0);
        assert_eq!(mask_iso, 0);
        assert_eq!(
            cnt_iso, 0,
            "isolated AR(1) without erosion must never flag CSD"
        );

        // 2. Joint CSD + buffer erosion (>= 0.50) activates OP_BIT_JOINT_CSD_EROSION
        dsnap.hawkes.stress_q14[0] = 9_000;
        let (mask_joint, cnt_joint) = evaluate_field_operator_convergence(&seed, &dsnap, 0);
        assert_ne!(mask_joint & OP_BIT_JOINT_CSD_EROSION, 0);
        assert_eq!(cnt_joint, 1);

        // 3. EVT Pareto tail rarity crosses EVT_DRAGON_KING_THRESH_Q14 at extreme stress Z = 1.50
        let r_calm = compute_evt_pareto_rarity_q14(2_000, seed.priors.evt_tail_kappa_q14[0]);
        assert_eq!(r_calm, 0);
        let r_dk = compute_evt_pareto_rarity_q14(24_576, seed.priors.evt_tail_kappa_q14[0]);
        assert!(
            r_dk >= EVT_DRAGON_KING_THRESH_Q14,
            "extreme Z=1.50 must cross Dragon-King threshold, got {r_dk}"
        );
    }

    #[test]
    fn test_starvation_halts_e_wealth_and_emits_epistemic_abstention() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut det = EDetector::new();
        let t0 = 1_732_600_000u64;

        // Build crisis SR wealth first
        let mut peak_sr = E_SR_MIN_Q14;
        for week in 0..14u64 {
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: [12_000; NUM_FIELDS],
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let out = det.step(&seed, &dsnap, Q14_ONE_I16);
            peak_sr = peak_sr.max(out.fields[0].log_sr_q14);
        }
        assert!(peak_sr > 0);

        // Now go completely dark (obs_conf = 0 < silence_gate_q14)
        let dsnap = dyn_eng.step(
            &seed,
            &HawkesInput {
                shock_q14: [12_000; NUM_FIELDS],
                damper_q14: [0; NUM_FIELDS],
                timestamp_epoch: t0 + 16 * TAU0_SECS,
            },
        );
        let out_dark = det.step(&seed, &dsnap, 0);
        assert!(out_dark.starved);
        assert_eq!(out_dark.fields[0].log_e_q14, 0);
        assert!(!out_dark.fields[0].e_actively_rising);
        assert!(out_dark.fields[0].log_sr_q14 < peak_sr);

        let high_probs = [[100, 100, 1_000, 15_184]; NUM_FIELDS];
        assert_eq!(
            classify_gate_verdict(&high_probs, &out_dark, true, true),
            GateVerdict::EpistemicAbstention
        );
    }

    #[test]
    fn test_detector_stasis_0lsb_roundtrip_and_blind_decay() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut det = EDetector::new();
        let t0 = 1_732_600_000u64;

        for week in 0..10u64 {
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: [11_000; NUM_FIELDS],
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            det.step(&seed, &dsnap, Q14_ONE_I16);
        }

        let st = det.export_stasis();
        let mut restored = EDetector::new();
        restored.restore_from_stasis(&st, 0);
        assert_eq!(restored.export_stasis(), st);

        let before = restored.log_sr_q14()[0];
        restored.restore_from_stasis(&st, 4 * Q14_ONE);
        assert!(restored.log_sr_q14()[0] < before);
    }
}
