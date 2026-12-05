//! THE RADIANT (`0.1.0` — Prime Radiant) — Inference: Regime Filtering, E-Detection & Online Calibration
//!
//! End-to-end pure-integer inference architecture (`Q1.14` / `Q1.28` / `i128`, zero runtime floats):
//! - `regime` (5A): Eq. 1 `GVB-FSIT` Student-$t_4$ continuous-time CTMC regime filter,
//!   conjugate Dirichlet epistemic precision, algebraic stability barrier & Law 1 (`<= 95%`).
//! - `detector` (5B): Eq. 2 strictly $\mathcal{F}_{t-1}$-predictable Student-$t_4$ Shiryaev-Roberts
//!   E-Detector, Generalized Pareto EVT Dragon-King rarity & 5-operator convergence gate.
//! - `calibrator` (5C): Eq. 3 Prior-Anchored Fixed-Share Hedge on 4 CTMC-filtered experts,
//!   Eq. 7 `PAV-4` Lipschitz monotone calibeating & Law-of-Total-Variance epistemic `sigma`.
//! - `mod` (5D): [`InferenceEngine`], [`InferenceSnapshot`], and `0-LSB` [`InferenceStasisState`]
//!   orchestrating Brick 3 (`EpistemicConsensus`) -> Brick 4 (`DynamicsSnapshot`) -> Brick 5.

pub mod calibrator;
pub mod detector;
pub mod regime;

pub use calibrator::{
    CalibratorSnapshot, CalibratorStasisState, EXPERT_PRIOR_WEIGHTS_Q14, FieldCalibrationState,
    NUM_EXPERTS, NUM_PAV4_STRATA, OnlineCalibrator, OperatorMask, brier_score_q14,
    capped_log_loss_q14, compute_epistemic_rupture_std_q14,
};
pub use detector::{
    DetectorSnapshot, DetectorStasisState, EDetector, FieldDetectorState, GateVerdict,
    classify_gate_verdict,
};
pub use regime::{
    FieldRegimeState, LAW1_MAX_PROB_Q14, RegimeFilter, RegimeId, RegimeSnapshot, RegimeStasisState,
    RegimeStepConfig,
};

use crate::dynamics::hawkes::TAU0_SECS;
use crate::dynamics::{DynamicsEngine, DynamicsSnapshot};
use crate::ingest::EpistemicConsensus;
use crate::math::fixed::{Q14_ONE, Q14_ONE_I16};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::{NUM_REGIMES, RadiantSeed};

use regime::round_div_i128;

/// Maximum blind-stasis elapsed horizon propagated on wake-up (`104` weeks = 2 years in `Q1.14`).
const MAX_BLIND_DT_Q14: i32 = 104 * Q14_ONE;

/// Unified Brick 5 planetary inference output emitted per tick by [`InferenceEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceSnapshot {
    pub tick: u64,
    pub dt_q14: i32,
    pub observation_confidence_q14: i16,
    pub starved: bool,
    pub mask: OperatorMask,
    pub regime: RegimeSnapshot,
    pub detector: DetectorSnapshot,
    pub calibrator: CalibratorSnapshot,
    pub verdict: GateVerdict,
    pub dominant_field: FieldId,
    /// Calibrated systemic rupture probability on the dominant axis (`Q1.14`, `<= 15_564`).
    pub systemic_rupture_prob_q14: i16,
    /// Exact Law-of-Total-Variance epistemic `sigma(P_Rupture)` on the dominant axis (`Q1.14`).
    pub systemic_rupture_std_q14: i16,
    /// Maximum 4-state normalized Shannon entropy across all 8 axes (aleatoric diagnostic only).
    pub max_shannon_entropy_q14: i16,
    /// Multi-operator warning count (`0..=5`) reported by Brick 4 `DynamicsSnapshot`.
    pub active_dynamics_warnings: u8,
}

impl InferenceSnapshot {
    /// Returns the calibrated 4-regime simplex (`sum == 16_384`, max `<= 15_564`) for `field_idx`.
    #[inline]
    pub fn field_probs_q14(&self, field_idx: usize) -> [i16; NUM_REGIMES] {
        self.calibrator.fields[field_idx].calibrated_probs_q14
    }

    /// Returns `(p_rupture, lower_1sigma, upper_1sigma)` in `Q1.14` for `field_idx`, guaranteed
    /// within `[0, LAW1_MAX_PROB_Q14]` for honest HUD uncertainty rendering.
    #[inline]
    pub fn field_rupture_interval_q14(&self, field_idx: usize) -> (i16, i16, i16) {
        let f = &self.calibrator.fields[field_idx];
        let p = f.calibrated_probs_q14[RegimeId::SystemicRupture.index()] as i32;
        let s = f.rupture_epistemic_std_q14 as i32;
        let lo = (p - s).max(0) as i16;
        let hi = (p + s).min(LAW1_MAX_PROB_Q14 as i32) as i16;
        (p as i16, lo, hi)
    }
}

/// Vault-serializable `0-LSB` stasis checkpoint for [`InferenceEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceStasisState {
    pub saved_utc_s: u64,
    pub mask: OperatorMask,
    pub regime: RegimeStasisState,
    pub detector: DetectorStasisState,
    pub calibrator: CalibratorStasisState,
}

/// Derives the effective `Q1.14` epistemic observation confidence from a Brick 3
/// [`EpistemicConsensus`] batch:
/// - Zero accepted claims (starvation or 100% noise/Byzantine rejection) -> `0` (Law 1 abstention).
/// - Active coordinated spectral Byzantine alarm -> halves surviving confidence conservatively.
#[inline]
pub fn consensus_confidence_q14(consensus: &EpistemicConsensus) -> i16 {
    if consensus.accepted_count == 0 {
        return 0;
    }
    let base = (consensus.confidence_q14 as i32).clamp(0, Q14_ONE);
    if consensus.spectral_byzantine_alarm {
        (base / 2) as i16
    } else {
        base as i16
    }
}

/// Stateful Brick 5 planetary inference orchestrator combining Eq. 1 (`RegimeFilter`),
/// Eq. 2 (`EDetector`), and Eq. 3 & 7 (`OnlineCalibrator`).
#[derive(Clone, Debug)]
pub struct InferenceEngine {
    regime: RegimeFilter,
    detector: EDetector,
    calibrator: OnlineCalibrator,
    mask: OperatorMask,
}

impl InferenceEngine {
    /// Constructs a full-featured [`InferenceEngine`] (`OperatorMask::FULL`) initialized from `seed`.
    pub fn from_seed(seed: &RadiantSeed) -> Self {
        Self::with_mask(seed, OperatorMask::FULL)
    }

    /// Constructs an [`InferenceEngine`] with an explicit [`OperatorMask`] for strict ablation.
    pub fn with_mask(seed: &RadiantSeed, mask: OperatorMask) -> Self {
        Self {
            regime: RegimeFilter::from_seed(seed),
            detector: EDetector::new(),
            calibrator: OnlineCalibrator::from_seed(seed),
            mask,
        }
    }

    #[inline(always)]
    pub const fn tick(&self) -> u64 {
        self.regime.tick()
    }

    #[inline(always)]
    pub const fn mask(&self) -> OperatorMask {
        self.mask
    }

    #[inline(always)]
    pub fn set_mask(&mut self, mask: OperatorMask) {
        self.mask = mask;
    }

    #[inline(always)]
    pub const fn regime(&self) -> &RegimeFilter {
        &self.regime
    }

    #[inline(always)]
    pub const fn detector(&self) -> &EDetector {
        &self.detector
    }

    #[inline(always)]
    pub const fn calibrator(&self) -> &OnlineCalibrator {
        &self.calibrator
    }

    /// Halves accumulated `PAV-4` Fisher precisions (invoked by Brick 7 Auto-Audit on regime drift).
    #[inline]
    pub fn halve_fisher_precisions(&mut self) {
        self.calibrator.halve_fisher_precisions();
    }

    /// Executes one deterministic Brick 5 step from an already computed Brick 4 [`DynamicsSnapshot`]
    /// and epistemic confidence `observation_confidence_q14` (`0..=16_384`).
    pub fn step_dynamics(
        &mut self,
        seed: &RadiantSeed,
        dyn_snap: &DynamicsSnapshot,
        observation_confidence_q14: i16,
    ) -> InferenceSnapshot {
        let obs_conf = observation_confidence_q14.clamp(0, Q14_ONE_I16);
        let reg_cfg = RegimeStepConfig {
            observation_confidence_q14: obs_conf,
            use_bifurcation_barrier: self.mask.use_bifurcation_cert,
        };

        let regime = self.regime.step(seed, dyn_snap, reg_cfg);
        let detector = self.detector.step(seed, dyn_snap, obs_conf);
        let calibrator = self
            .calibrator
            .step(seed, dyn_snap, &regime, &detector, obs_conf, self.mask);

        let starved = regime.starved || detector.starved;
        let mut probs = [[0i16; NUM_REGIMES]; NUM_FIELDS];
        let mut max_entropy = 0i16;
        for f in 0..NUM_FIELDS {
            probs[f] = calibrator.fields[f].calibrated_probs_q14;
            if calibrator.fields[f].shannon_entropy_q14 > max_entropy {
                max_entropy = calibrator.fields[f].shannon_entropy_q14;
            }
        }

        let verdict = classify_gate_verdict(&probs, &detector, starved, self.mask.use_e_detector);
        let dom = calibrator.dominant_field;
        let dom_rup_prob =
            calibrator.fields[dom.index()].calibrated_probs_q14[RegimeId::SystemicRupture.index()];
        let dom_rup_std = calibrator.fields[dom.index()].rupture_epistemic_std_q14;

        InferenceSnapshot {
            tick: regime.tick,
            dt_q14: regime.dt_q14,
            observation_confidence_q14: obs_conf,
            starved,
            mask: self.mask,
            regime,
            detector,
            calibrator,
            verdict,
            dominant_field: dom,
            systemic_rupture_prob_q14: dom_rup_prob,
            systemic_rupture_std_q14: dom_rup_std,
            max_shannon_entropy_q14: max_entropy,
            active_dynamics_warnings: dyn_snap.active_operator_warnings(),
        }
    }

    /// Executes the full end-to-end **Brick 3 -> Brick 4 -> Brick 5** pipeline from a corroborated
    /// [`EpistemicConsensus`], returning both the [`DynamicsSnapshot`] and [`InferenceSnapshot`].
    pub fn step_consensus(
        &mut self,
        seed: &RadiantSeed,
        dyn_eng: &mut DynamicsEngine,
        consensus: &EpistemicConsensus,
        now_utc_s: Option<u64>,
    ) -> (DynamicsSnapshot, InferenceSnapshot) {
        let dyn_snap = dyn_eng.step_consensus(seed, consensus, now_utc_s);
        let obs_conf = consensus_confidence_q14(consensus);
        let inf_snap = self.step_dynamics(seed, &dyn_snap, obs_conf);
        (dyn_snap, inf_snap)
    }

    /// Strictly causal online Fixed-Share Hedge + `PAV-4` Calibeating update for one field upon
    /// observing a realized ground-truth regime `outcome`.
    #[inline]
    pub fn observe_outcome(
        &mut self,
        field_idx: usize,
        snap: &InferenceSnapshot,
        outcome: RegimeId,
    ) {
        if field_idx >= NUM_FIELDS {
            return;
        }
        let fs = &snap.calibrator.fields[field_idx];
        self.calibrator.observe_outcome(
            field_idx,
            &fs.expert_probs_q14,
            &fs.calibrated_probs_q14,
            outcome,
            self.mask,
        );
    }

    /// Strictly causal online update across all 8 fields simultaneously.
    pub fn observe_all_outcomes(
        &mut self,
        snap: &InferenceSnapshot,
        outcomes: &[RegimeId; NUM_FIELDS],
    ) {
        for f in 0..NUM_FIELDS {
            self.observe_outcome(f, snap, outcomes[f]);
        }
    }

    /// Exports an exact `0-LSB` stasis checkpoint tagged with `saved_utc_s`.
    pub fn export_stasis(&self, saved_utc_s: u64) -> InferenceStasisState {
        InferenceStasisState {
            saved_utc_s,
            mask: self.mask,
            regime: self.regime.export_stasis(),
            detector: self.detector.export_stasis(),
            calibrator: self.calibrator.export_stasis(),
        }
    }

    /// Restores from an [`InferenceStasisState`] checkpoint and propagates exact `Q1.28` CTMC
    /// relaxation plus conservative E-Detector decay over `wake_utc_s - saved_utc_s`, returning
    /// the elapsed blind horizon `blind_dt_q14` (`Q1.14` weeks).
    pub fn restore_from_stasis(
        &mut self,
        seed: &RadiantSeed,
        st: &InferenceStasisState,
        wake_utc_s: u64,
    ) -> i32 {
        let elapsed_s = wake_utc_s.saturating_sub(st.saved_utc_s);
        let blind_dt_q14 = if elapsed_s == 0 {
            0
        } else {
            round_div_i128((elapsed_s as i128) * (Q14_ONE as i128), TAU0_SECS as i128)
                .clamp(0, MAX_BLIND_DT_Q14 as i128) as i32
        };
        self.mask = st.mask;
        self.regime
            .restore_from_stasis(seed, &st.regime, blind_dt_q14);
        self.detector
            .restore_from_stasis(&st.detector, blind_dt_q14);
        self.calibrator
            .restore_from_stasis(seed, &st.calibrator, blind_dt_q14);
        blind_dt_q14
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::hawkes::HawkesInput;
    use crate::ingest::{EpistemicBloc, IngestPipeline, RawClaim, SourceTier};

    #[test]
    fn test_end_to_end_brick3_to_brick5_honest_quorum_and_noise_abstention() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut ingest = IngestPipeline::new();
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf = InferenceEngine::from_seed(&seed);
        let t0 = 1_732_600_000u64;

        // 1. Pure sport/celebrity noise batch -> Brick 3 NoiseShield rejects 100% -> Law 1 Abstention!
        let noise_batch = vec![
            RawClaim {
                source_id: "tabloid_1".into(),
                host: "gossip.example".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::NorthAtlantic,
                timestamp_epoch: t0,
                text: "Champions League transfer rumor as football striker wins trophy".into(),
            },
            RawClaim {
                source_id: "tabloid_2".into(),
                host: "celebs.example".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::AsiaPacific,
                timestamp_epoch: t0,
                text: "Hollywood Oscars red carpet fashion scandal shocks celebrity fans".into(),
            },
        ];
        let cons_noise = ingest.process_batch(&seed, &noise_batch);
        assert_eq!(cons_noise.accepted_count, 0);
        let (_, snap_noise) = inf.step_consensus(&seed, &mut dyn_eng, &cons_noise, Some(t0));
        assert!(snap_noise.starved);
        assert_eq!(snap_noise.verdict, GateVerdict::EpistemicAbstention);

        // 2. Corroborated calm multi-bloc institutional telemetry over 18 weeks -> Calm + tight sigma!
        let mut last_snap = snap_noise;
        for week in 1..=18u64 {
            let ts = t0 + week * TAU0_SECS;
            let calm_batch = vec![
                RawClaim {
                    source_id: "esa_orb".into(),
                    host: "esa.int".into(),
                    tier: SourceTier::OfficialInstitutional,
                    bloc: EpistemicBloc::NorthAtlantic,
                    timestamp_epoch: ts,
                    text: "Central bank swap line stabilizes liquidity and averts sovereign credit contagion".into(),
                },
                RawClaim {
                    source_id: "bis_fin".into(),
                    host: "bis.org".into(),
                    tier: SourceTier::OfficialInstitutional,
                    bloc: EpistemicBloc::AsiaPacific,
                    timestamp_epoch: ts,
                    text: "Coordinated monetary buffer and fiscal stabilization accord restores market calm".into(),
                },
            ];
            let cons = ingest.process_batch(&seed, &calm_batch);
            assert!(cons.accepted_count >= 2);
            let (_, snap) = inf.step_consensus(&seed, &mut dyn_eng, &cons, Some(ts));
            last_snap = snap;
        }
        assert!(!last_snap.starved);
        assert_eq!(last_snap.verdict, GateVerdict::Calm);
        assert!(
            last_snap.systemic_rupture_prob_q14 <= 328, // <= 2.0%
            "calm corroborated Rupture too high: {}",
            last_snap.systemic_rupture_prob_q14
        );
        assert!(
            last_snap.systemic_rupture_std_q14 <= 492, // <= 3.0%
            "calm corroborated sigma too wide: {}",
            last_snap.systemic_rupture_std_q14
        );
    }

    #[test]
    fn test_end_to_end_crisis_verdict_progression_and_damper_recovery() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf = InferenceEngine::from_seed(&seed);
        let t0 = 1_732_600_000u64;

        let mut saw_calm = false;
        let mut saw_pretip = false;
        let mut saw_rupture = false;
        let mut final_verdict = GateVerdict::SystemicRupture;

        for week in 0..46u64 {
            let mut shock = [220i32; NUM_FIELDS];
            let mut damper = [0i32; NUM_FIELDS];
            if (8..20).contains(&week) {
                let ramp = ((week - 8) as i32) * 750;
                shock[0] = 3_000 + ramp;
                shock[1] = 2_800 + ramp;
                shock[2] = 2_600 + ramp;
                shock[6] = 2_500 + ramp;
            } else if (20..30).contains(&week) {
                shock = [12_500; NUM_FIELDS];
            } else if week >= 30 {
                damper = [15_000; NUM_FIELDS];
            }

            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: shock,
                    damper_q14: damper,
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let snap = inf.step_dynamics(&seed, &dsnap, Q14_ONE_I16);

            // Check Law 1 & HUD interval invariants on every axis at every single tick
            for f in 0..NUM_FIELDS {
                let p = snap.field_probs_q14(f);
                assert_eq!(p.iter().map(|&x| x as i32).sum::<i32>(), Q14_ONE);
                assert!(p.iter().all(|&x| (1..=LAW1_MAX_PROB_Q14).contains(&x)));
                let (pr, lo, hi) = snap.field_rupture_interval_q14(f);
                assert!(lo <= pr && pr <= hi && hi <= LAW1_MAX_PROB_Q14);
            }

            if week < 8 && snap.verdict == GateVerdict::Calm {
                saw_calm = true;
            }
            if snap.verdict == GateVerdict::PreTippingAlert {
                saw_pretip = true;
            }
            if snap.verdict == GateVerdict::SystemicRupture {
                saw_rupture = true;
            }
            final_verdict = snap.verdict;
        }

        assert!(saw_calm, "initial baseline must be Calm");
        assert!(saw_pretip, "progressive ramp must emit PreTippingAlert");
        assert!(
            saw_rupture,
            "supercritical cascade must emit SystemicRupture"
        );
        assert_eq!(
            final_verdict,
            GateVerdict::Calm,
            "damper intervention must restore Calm verdict"
        );
    }

    #[test]
    fn test_inference_stasis_0lsb_exact_roundtrip_and_blind_wakeup() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_a = InferenceEngine::from_seed(&seed);
        let t0 = 1_732_600_000u64;

        let mut last_dsnap = None;
        for week in 0..14u64 {
            let dsnap = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: [9_500; NUM_FIELDS],
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: t0 + week * TAU0_SECS,
                },
            );
            let snap = inf_a.step_dynamics(&seed, &dsnap, Q14_ONE_I16);
            if week >= 4 {
                inf_a.observe_all_outcomes(&snap, &[RegimeId::PreTipping; NUM_FIELDS]);
            }
            last_dsnap = Some(dsnap);
        }

        let save_ts = t0 + 13 * TAU0_SECS;
        let stasis = inf_a.export_stasis(save_ts);

        // 1. Zero-downtime restore must be 0-LSB identical on the next step
        let mut inf_b = InferenceEngine::from_seed(&seed);
        let dt_zero = inf_b.restore_from_stasis(&seed, &stasis, save_ts);
        assert_eq!(dt_zero, 0);
        assert_eq!(inf_b.export_stasis(save_ts), stasis);

        let next_dsnap = dyn_eng.step(
            &seed,
            &HawkesInput {
                shock_q14: [9_500; NUM_FIELDS],
                damper_q14: [0; NUM_FIELDS],
                timestamp_epoch: save_ts + TAU0_SECS,
            },
        );
        let snap_a = inf_a.step_dynamics(&seed, &next_dsnap, Q14_ONE_I16);
        let snap_b = inf_b.step_dynamics(&seed, &next_dsnap, Q14_ONE_I16);
        assert_eq!(snap_a, snap_b, "0-LSB stasis continuity violated");

        // 2. 12-week blind wake-up relaxes CTMC, decays Dirichlet N_eff, and decays E-Detector SR
        let mut inf_wake = InferenceEngine::from_seed(&seed);
        let pre_neff = stasis.regime.n_eff_q14[0];
        let pre_sr = stasis.detector.log_sr_q14[0];
        let blind_dt = inf_wake.restore_from_stasis(&seed, &stasis, save_ts + 12 * TAU0_SECS);
        assert_eq!(blind_dt, 12 * Q14_ONE);
        assert!(inf_wake.regime().n_eff_q14()[0] < pre_neff);
        assert!(inf_wake.detector().log_sr_q14()[0] < pre_sr);
        let _ = last_dsnap;
    }
}
