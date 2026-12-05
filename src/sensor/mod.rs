//! THE RADIANT (`0.1.0` — Prime Radiant) — Sensor: Closed-Loop Planetary Telemetry Orchestrator
//!
//! Unifies:
//! - Brick 8A (`bfp`): Constitutional Axioms (Laws 0..3), Local-Link Guard, Tier-1 `BFP-1`
//!   bilateral `SENTINEL x RADIANT` E-Detector, Tier-2 `BFP-RF` physical-SI intake & pure-integer
//!   50/60 Hz mains MLE decoder, and Tier-3 `BFP-UI` closed-ontology 6-dropdown ingress.
//! - Brick 8B (`tentacles`): 56 audited multi-bloc planetary feeds (`ureq 3.5.2` + `rustls`),
//!   proven pure-integer Lindley (1956) EIG foraging, 14 zero-crate polyglot parsers, and 256-bit
//!   `BLAKE3` anti-replay ring.
//! - Bricks 3..7 (`IngestPipeline` -> `DynamicsEngine` -> `InferenceEngine` -> `SecularEngine`
//!   -> `AutoAuditEngine` / `StratifiedVitterCoreset` / `RadiantVaultState`).
//!
//! Strict Law-2 Invariant: observations originating from `BFP-UI` or `BFP-RF` fallback channels
//! drive live dynamical, inferential, and secular telemetry while being permanently quarantined
//! from `StratifiedVitterCoreset` and `AutoAuditEngine` so fallback inputs can never mutate
//! calibrated model weights or trigger a Chrysalis molt.

pub mod bfp;
pub mod tentacles;

pub use bfp::{
    BfpDropDownSubmission, BfpEvidence, BfpGuardedObservation, BfpIngressController, BfpMagnitude,
    BfpMode, BfpPolarity, BfpRegion, BfpRejectReason, BfpRfBand, BfpRfFrame, BfpVectorId,
    BfpWakeReason, BlackForestGate, CONSTITUTION_LAW0_READ_ONLY_OBSERVER,
    CONSTITUTION_LAW1_MAX_CERTAINTY_Q14, CONSTITUTION_LAW2_BFP_EVOLUTION_QUARANTINE,
    CONSTITUTION_LAW2_ZERO_FREE_TEXT_BFP, FLAG_BFP_EVOLUTION_QUARANTINE, LinkState,
    SensorLivenessState, decode_mains_pcm_frame, probe_local_link_state,
};
pub use tentacles::{
    DedupRing, FeedFormat, FeedHealth, LindleyForagingFeedback, NetworkHealthState,
    SentinelFeedSpec, SentinelRuntimeState, SentinelSwarm, current_utc_epoch_secs,
    default_sentinel_feeds, lindley_eig_q14, parse_polyglot_payload,
};

use crate::dynamics::hawkes::HawkesInput;
use crate::dynamics::{DynamicsEngine, DynamicsSnapshot};
use crate::inference::regime::RegimeId;
use crate::inference::{InferenceEngine, InferenceSnapshot};
use crate::ingest::{EpistemicConsensus, IngestPipeline, RawClaim};
use crate::math::fixed::{Q14_ONE, Q14_ONE_I16};
use crate::ontology::mechanisms::NUM_CANONICAL_VARS;
use crate::ontology::taxonomy::NUM_FIELDS;
use crate::secular::{SecularEngine, SecularSnapshot};
use crate::seed::RadiantSeed;
use crate::vault::audit::{
    AutoAuditAction, AutoAuditEngine, AutoAuditOutcome, CoresetEpisode, StratifiedVitterCoreset,
};
use crate::vault::state::{RadiantVaultState, SEEN_HASH_RING_CAP};

#[inline]
const fn round_div_i64(num: i64, den: i64) -> i64 {
    if den == 0 {
        return 0;
    }
    let half = den.abs() / 2;
    if (num >= 0) == (den > 0) {
        (num + if den > 0 { half } else { -half }) / den
    } else {
        (num - if den > 0 { half } else { -half }) / den
    }
}

/// Complete telemetry packet emitted by one closed-loop step of [`RadiantLiveOrchestrator`].
#[derive(Clone, Debug)]
pub struct LiveTickReport {
    pub timestamp_utc_s: u64,
    pub claims_received: usize,
    pub consensus: EpistemicConsensus,
    pub dynamics: DynamicsSnapshot,
    pub inference: InferenceSnapshot,
    pub secular: SecularSnapshot,
    pub audit_outcome: Option<AutoAuditOutcome>,
    pub bfp_mode: BfpMode,
    pub bfp_wake_reason: BfpWakeReason,
    pub evolution_quarantined: bool,
    pub vault_flags: u32,
    pub molt_requested: bool,
}

/// End-to-end closed-loop sovereign planetary engine coordinating Bricks 3 through 8.
pub struct RadiantLiveOrchestrator {
    pub swarm: SentinelSwarm,
    pub gate: BlackForestGate,
    pub bfp_ui: BfpIngressController,
    pub ingest: IngestPipeline,
    pub dynamics: DynamicsEngine,
    pub inference: InferenceEngine,
    pub secular: SecularEngine,
    pub auto_audit: AutoAuditEngine,
    pub coreset: StratifiedVitterCoreset,
    pub last_step_utc_s: u64,
    pub generation: u64,
    pub last_molt_utc_s: u64,
    pub total_ticks: u64,
    pub total_bfp_quarantined_ticks: u64,
    pub molt_requested: bool,
}

impl RadiantLiveOrchestrator {
    /// Initializes a fresh closed-loop orchestrator with all 56 audited planetary feeds.
    pub fn new(seed: &RadiantSeed) -> Self {
        Self::with_feeds(seed, &default_sentinel_feeds())
    }

    /// Initializes a closed-loop orchestrator with a custom feed catalog (for tests / air-gap).
    pub fn with_feeds(seed: &RadiantSeed, specs: &[SentinelFeedSpec]) -> Self {
        let mut ingest = IngestPipeline::new();
        for spec in specs {
            if spec.is_domain_dedicated() {
                ingest
                    .ledger
                    .set_channel_prior(spec.id.clone(), spec.primary_field);
            }
        }
        Self {
            swarm: SentinelSwarm::new(specs),
            gate: BlackForestGate::new(),
            bfp_ui: BfpIngressController::new(),
            ingest,
            dynamics: DynamicsEngine::new(),
            inference: InferenceEngine::from_seed(seed),
            secular: SecularEngine::new(),
            auto_audit: AutoAuditEngine::new(),
            coreset: StratifiedVitterCoreset::new(),
            last_step_utc_s: 0,
            generation: 0,
            last_molt_utc_s: 0,
            total_ticks: 0,
            total_bfp_quarantined_ticks: 0,
            molt_requested: false,
        }
    }

    /// Polls up to `max_feeds` highest-EIG planetary feeds over HTTPS and advances the entire
    /// Bricks 3 -> 4 -> 5 -> 6 -> 7 closed loop.
    pub fn poll_and_step(&mut self, seed: &RadiantSeed, max_feeds: usize) -> LiveTickReport {
        let now_utc_s = current_utc_epoch_secs();
        let claims = self.swarm.poll_due(max_feeds);
        // Distinguish a genuinely quiet world (live online multi-bloc quorum returning 200/304
        // with zero new unseen headlines in this window) from true sensor starvation (offline
        // link, <2 healthy blocs, or 100% noise/Byzantine rejection).
        let fleet_liveness_conf_q14 = if self.swarm.link_state == LinkState::Online {
            let mut healthy_feeds = 0usize;
            let mut bloc_mask = 0u8;
            for f in &self.swarm.feeds {
                if f.health.is_healthy() {
                    healthy_feeds += 1;
                    bloc_mask |= 1u8 << ((f.spec.bloc as u8) & 7);
                }
            }
            let healthy_blocs = bloc_mask.count_ones() as i32;
            if healthy_feeds >= 3 && healthy_blocs >= 2 {
                (healthy_blocs * 2_048).min(12_288) as i16
            } else {
                0i16
            }
        } else {
            0i16
        };
        self.step_claims_internal(seed, &claims, now_utc_s, false, fleet_liveness_conf_q14)
    }

    /// Advances the closed loop over an explicit batch of [`RawClaim`]s (deterministic & testable
    /// offline). Setting `evolution_quarantined = true` enforces Law 2 by barring any mutation to
    /// `AutoAuditEngine` or `StratifiedVitterCoreset`.
    pub fn step_claims(
        &mut self,
        seed: &RadiantSeed,
        claims: &[RawClaim],
        now_utc_s: u64,
        evolution_quarantined: bool,
    ) -> LiveTickReport {
        self.step_claims_internal(seed, claims, now_utc_s, evolution_quarantined, 0)
    }

    fn step_claims_internal(
        &mut self,
        seed: &RadiantSeed,
        claims: &[RawClaim],
        now_utc_s: u64,
        evolution_quarantined: bool,
        quiet_liveness_conf_q14: i16,
    ) -> LiveTickReport {
        let consensus = self.ingest.process_batch(seed, claims);
        let liveness_floor = quiet_liveness_conf_q14.clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14);
        let obs_conf = if claims.is_empty() {
            liveness_floor
        } else if consensus.accepted_count == 0 {
            if consensus.rejected_byzantine_count > 0 {
                0i16
            } else {
                liveness_floor
            }
        } else {
            crate::inference::consensus_confidence_q14(&consensus).max(liveness_floor)
        };
        let hawkes_in = HawkesInput::from_consensus(&consensus, now_utc_s);
        let dyn_snap =
            self.dynamics
                .step_with_var_amplitudes(seed, &hawkes_in, None, Some(now_utc_s));

        self.finish_step(
            seed,
            claims.len(),
            consensus,
            hawkes_in,
            dyn_snap,
            obs_conf,
            now_utc_s,
            evolution_quarantined,
        )
    }

    /// Ingests a passive Tier-2 `BFP-RF` physical-SI frame (e.g., 50/60 Hz mains MLE decoder)
    /// into Bricks 3 -> 4 -> 5 -> 6 under strict Law-2 evolution quarantine.
    pub fn ingest_bfp_rf_frame(
        &mut self,
        seed: &RadiantSeed,
        frame: &BfpRfFrame,
    ) -> LiveTickReport {
        let claim = frame.to_raw_claim();
        let consensus = self
            .ingest
            .process_batch(seed, std::slice::from_ref(&claim));
        let (hawkes_in, var_amps) = frame.to_hawkes_input();
        let obs_conf = frame.snr_q14.clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14);
        let dyn_snap = self.dynamics.step_with_var_amplitudes(
            seed,
            &hawkes_in,
            Some(&var_amps),
            Some(frame.timestamp_s),
        );

        self.finish_step(
            seed,
            1,
            consensus,
            hawkes_in,
            dyn_snap,
            obs_conf,
            frame.timestamp_s,
            true,
        )
    }

    /// Ingests a closed-ontology Tier-3 `BFP-UI` 6-dropdown submission (zero free text), strictly
    /// gated by [`BlackForestGate`] and permanently evolution-quarantined per Law 2.
    pub fn ingest_bfp_ui_dropdown(
        &mut self,
        seed: &RadiantSeed,
        sub: BfpDropDownSubmission,
    ) -> Result<LiveTickReport, BfpRejectReason> {
        let obs = self
            .bfp_ui
            .submit_dropdown(&self.gate, seed, &mut self.ingest.ledger, sub)?;
        let obs_conf = obs
            .consensus
            .confidence_q14
            .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14);
        let dyn_snap = self.dynamics.step_with_var_amplitudes(
            seed,
            &obs.hawkes_input,
            Some(&obs.var_amplitudes_q14),
            Some(sub.timestamp_s),
        );

        Ok(self.finish_step(
            seed,
            1,
            obs.consensus,
            obs.hawkes_input,
            dyn_snap,
            obs_conf,
            sub.timestamp_s,
            true,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_step(
        &mut self,
        seed: &RadiantSeed,
        claims_received: usize,
        consensus: EpistemicConsensus,
        hawkes_in: HawkesInput,
        dyn_snap: DynamicsSnapshot,
        obs_conf: i16,
        now_utc_s: u64,
        evolution_quarantined: bool,
    ) -> LiveTickReport {
        let inf_snap = self.inference.step_dynamics(seed, &dyn_snap, obs_conf);
        let sec_snap = self.secular.step(seed, &dyn_snap, &inf_snap);

        let dt_secs = if self.last_step_utc_s == 0 {
            300
        } else {
            now_utc_s.saturating_sub(self.last_step_utc_s)
        };
        self.last_step_utc_s = now_utc_s;
        self.total_ticks = self.total_ticks.saturating_add(1);

        // Law 2 Evolution Quarantine: fallback inputs NEVER enter Coreset or AutoAudit.
        let audit_outcome = if evolution_quarantined {
            self.total_bfp_quarantined_ticks = self.total_bfp_quarantined_ticks.saturating_add(1);
            None
        } else {
            let mut realized_elevated = [0i16; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                let probs = inf_snap.calibrator.fields[f].calibrated_probs_q14;
                let p_elev = (probs[RegimeId::PreTipping.index()] as i32)
                    + (probs[RegimeId::SystemicRupture.index()] as i32);
                let is_elev = dyn_snap.hawkes.stress_q14[f] >= 8_192 || p_elev >= 8_192;
                realized_elevated[f] = if is_elev { Q14_ONE_I16 } else { 0 };
            }

            let out = self
                .auto_audit
                .record_and_audit(now_utc_s, &inf_snap, &realized_elevated);
            if AutoAuditEngine::apply_action_to_inference(out.action, &mut self.inference) {
                self.molt_requested = true;
            }

            // Record non-starved open episodes into the stratified Vitter Coreset for Eq. 12.
            if !inf_snap.starved {
                let dom = inf_snap.dominant_field;
                let fi = dom.index();
                let probs = inf_snap.calibrator.fields[fi].calibrated_probs_q14;
                let realized = argmax_regime(&probs);
                self.coreset.ingest(CoresetEpisode {
                    timestamp_s: now_utc_s,
                    field: dom,
                    realized,
                    shock_q14: hawkes_in.shock_q14[fi],
                    damper_q14: hawkes_in.damper_q14[fi],
                    stress_q14: dyn_snap.hawkes.stress_q14[fi],
                    rho_eff_q14: dyn_snap.hawkes.rho_eff_q14,
                    baseline_probs_q14: probs,
                });
            }

            Some(out)
        };

        // Symbiotic RADIANT -> SENTINEL Lindley EIG feedback.
        let mut field_unc = [0i16; NUM_FIELDS];
        for (f, dst) in field_unc.iter_mut().enumerate() {
            let sigma = inf_snap.calibrator.fields[f]
                .rupture_epistemic_std_q14
                .max(0) as i64;
            let ent = inf_snap.calibrator.fields[f].shannon_entropy_q14.max(0) as i64;
            let combined = (sigma * 2) + round_div_i64(ent, 4);
            *dst = combined.clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as i64) as i16;
        }
        let audit_e_q14 = self.auto_audit.global_e_q14();
        self.swarm.apply_lindley_foraging(LindleyForagingFeedback {
            field_uncertainty_q14: field_unc,
            byzantine_spectral_alarm: consensus.spectral_byzantine_alarm,
            audit_divergence_alert: audit_e_q14 >= 20 * Q14_ONE,
        });

        // Advance Tier-1 BFP-1 Bilateral E-Detector Gate from live swarm + brain health.
        let s_poison_q14 = compute_poison_score_q14(&consensus, claims_received);
        let s_alien_q14 = compute_alien_drift_q14(&consensus, claims_received);
        let s_cal_q14 =
            round_div_i64(audit_e_q14.max(0) as i64, 100).clamp(0, Q14_ONE as i64) as i16;
        let brain_rec_attempted = self.auto_audit.total_halvings > 0 || self.molt_requested;
        let liveness = self.swarm.build_liveness_state(
            dt_secs,
            s_poison_q14,
            s_alien_q14,
            s_cal_q14,
            brain_rec_attempted,
        );
        let (bfp_mode, bfp_wake_reason) = self.gate.evaluate(&liveness);

        let vault_flags = if evolution_quarantined {
            FLAG_BFP_EVOLUTION_QUARANTINE
        } else {
            0
        };

        LiveTickReport {
            timestamp_utc_s: now_utc_s,
            claims_received,
            consensus,
            dynamics: dyn_snap,
            inference: inf_snap,
            secular: sec_snap,
            audit_outcome,
            bfp_mode,
            bfp_wake_reason,
            evolution_quarantined,
            vault_flags,
            molt_requested: self.molt_requested,
        }
    }

    /// Exports an exact `0-LSB` [`RadiantVaultState`] checkpoint covering Bricks 4, 5, 6, 7 and
    /// the 256-bit `BLAKE3` anti-replay ring (`<= 256` hashes).
    pub fn export_vault_state(&self, now_utc_s: u64) -> RadiantVaultState {
        RadiantVaultState {
            saved_utc_s: now_utc_s,
            generation: self.generation,
            last_molt_utc_s: self.last_molt_utc_s,
            dynamics: self.dynamics.export_stasis(now_utc_s),
            inference: self.inference.export_stasis(now_utc_s),
            secular: self.secular.export_stasis(now_utc_s),
            auto_audit: self.auto_audit.clone(),
            coreset: self.coreset.clone(),
            seen_hashes: self.swarm.dedup.export_hashes_32(SEEN_HASH_RING_CAP),
        }
    }

    /// Restores Bricks 4, 5, 6, 7 and the 256-bit anti-replay ring with exact `Eq. 4c` stasis
    /// continuity across `wake_utc_s - state.saved_utc_s`.
    pub fn restore_vault_state(
        &mut self,
        seed: &RadiantSeed,
        state: &RadiantVaultState,
        wake_utc_s: u64,
    ) -> i32 {
        self.generation = state.generation;
        self.last_molt_utc_s = state.last_molt_utc_s;
        self.last_step_utc_s = wake_utc_s;
        let dt_q14 = self
            .dynamics
            .restore_from_stasis(seed, &state.dynamics, wake_utc_s);
        let _ = self
            .inference
            .restore_from_stasis(seed, &state.inference, wake_utc_s);
        let _ = self.secular.restore_from_stasis(&state.secular, wake_utc_s);
        self.auto_audit = state.auto_audit.clone();
        self.coreset = state.coreset.clone();
        self.swarm.dedup.seed_from_hashes_32(&state.seen_hashes);
        dt_q14
    }
}

fn argmax_regime(probs: &[i16; 4]) -> RegimeId {
    let mut best_i = 0usize;
    let mut best_v = probs[0];
    for (i, &v) in probs.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    RegimeId::from_u8(best_i as u8)
}

fn compute_poison_score_q14(consensus: &EpistemicConsensus, total_claims: usize) -> i16 {
    if total_claims == 0 {
        return 0;
    }
    let ratio = round_div_i64(
        (consensus.rejected_byzantine_count as i64) * (Q14_ONE as i64),
        total_claims as i64,
    );
    let alarm_floor = if consensus.spectral_byzantine_alarm {
        11_469 // 0.70 when Sylvester spectral Byzantine alarm fires
    } else {
        0
    };
    ratio.max(alarm_floor).clamp(0, Q14_ONE as i64) as i16
}

fn compute_alien_drift_q14(consensus: &EpistemicConsensus, total_claims: usize) -> i16 {
    let non_noise = total_claims.saturating_sub(consensus.rejected_noise_count);
    if non_noise < 3 {
        return 0;
    }
    if consensus.accepted_count == 0 {
        return 13_107; // 0.80 semantic/manifold rejection drift
    }
    let deficit = (Q14_ONE as i64) - (consensus.confidence_q14.max(0) as i64);
    round_div_i64(deficit, 2).clamp(0, Q14_ONE as i64) as i16
}

/// Ensures `AutoAuditAction` and `NUM_CANONICAL_VARS` stay wired cleanly in public API surface.
#[allow(dead_code)]
const _ASSERT_CANONICAL_DIM: usize = NUM_CANONICAL_VARS;
#[allow(dead_code)]
const _ASSERT_AUDIT_NONE: AutoAuditAction = AutoAuditAction::None;

// =========================================================================
// TESTS — END-TO-END CLOSED-LOOP VERIFICATION
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::truth_discovery::{EpistemicBloc, SourceTier};
    use crate::ontology::taxonomy::FieldId;
    use crate::sensor::bfp::{BFP_AIRGAP_ACTIVATION_SECS, sin_q14_from_phase_u32};

    #[test]
    fn test_live_orchestrator_end_to_end_claims_pipeline_and_lindley_feedback() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_795_900_000);
        let mut orch = RadiantLiveOrchestrator::new(&seed);

        let batch = vec![
            RawClaim {
                source_id: "isro_space".into(),
                host: "isro.gov.in".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::AsiaPacific,
                timestamp_epoch: 1_795_940_000,
                text: "ISRO reusable orbital launch vehicle cuts LEO payload cost to $140/kg".into(),
            },
            RawClaim {
                source_id: "esa_space".into(),
                host: "esa.int".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::NorthAtlantic,
                timestamp_epoch: 1_795_940_000,
                text: "ESA verifies reusable orbital booster lowering low Earth orbit launch cost to $140 per kg".into(),
            },
        ];

        let rep = orch.step_claims(&seed, &batch, 1_795_940_000, false);
        assert_eq!(rep.claims_received, 2);
        assert_eq!(rep.consensus.accepted_count, 2);
        assert!(rep.consensus.corroborated);
        assert_eq!(rep.consensus.c_leo_usd_per_kg, Some(140));
        assert!(!rep.evolution_quarantined);
        assert_eq!(rep.vault_flags, 0);
        assert!(rep.audit_outcome.is_some());
        assert_eq!(rep.bfp_mode, BfpMode::Dormant);
        assert_eq!(orch.coreset.total_seen, 1);
        assert_eq!(orch.total_bfp_quarantined_ticks, 0);
        assert!(
            orch.swarm
                .foraging
                .field_uncertainty_q14
                .iter()
                .any(|&u| u > 0),
            "Lindley foraging feedback must populate field uncertainties"
        );
    }

    #[test]
    fn test_live_orchestrator_law2_bfp_ui_and_bfp_rf_evolution_quarantine() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_795_900_000);
        let mut orch = RadiantLiveOrchestrator::new(&seed);

        let sub = BfpDropDownSubmission {
            region: BfpRegion::EastAsiaPacific,
            domain: FieldId::AiSpace,
            vector: BfpVectorId::EuvFoundryCutoff,
            polarity: BfpPolarity::Escalation,
            magnitude: BfpMagnitude::Continental,
            evidence: BfpEvidence::PhysicalMeasurement,
            timestamp_s: 1_795_950_000,
        };

        // 1. Sealed while gate is Dormant (Law 2).
        assert_eq!(
            orch.ingest_bfp_ui_dropdown(&seed, sub).unwrap_err(),
            BfpRejectReason::GateSealed
        );

        // 2. Unlock via sustained 72h air-gap.
        orch.gate.evaluate(&SensorLivenessState {
            link_state: Some(LinkState::LocalOffline),
            dt_secs: BFP_AIRGAP_ACTIVATION_SECS,
            ..Default::default()
        });
        assert!(orch.gate.is_active());

        // 3. Submit BFP-UI tuple -> updates dynamics/inference/secular, ZERO coreset/audit mutation!
        let rep_ui = orch
            .ingest_bfp_ui_dropdown(&seed, sub)
            .expect("unlocked gate must accept closed-ontology BFP-UI tuple");
        assert!(rep_ui.evolution_quarantined);
        assert_ne!(rep_ui.vault_flags & FLAG_BFP_EVOLUTION_QUARANTINE, 0);
        assert!(rep_ui.audit_outcome.is_none());
        assert_eq!(orch.coreset.total_seen, 0);
        assert_eq!(orch.total_bfp_quarantined_ticks, 1);

        // 4. Decode a real 49.750 Hz synchronous grid PCM drop & ingest via BFP-RF (also quarantined!).
        let fs = 8_000u32;
        let phase_inc = (((49_750u128 << 32) + 4_000_000) / 8_000_000u128) as u32;
        let mut phase = 0u32;
        let pcm: Vec<i16> = (0..4_000)
            .map(|_| {
                let s = ((11_000i64 * sin_q14_from_phase_u32(phase) as i64) >> 14) as i16;
                phase = phase.wrapping_add(phase_inc);
                s
            })
            .collect();
        let frame =
            decode_mains_pcm_frame(&pcm, fs, 50_000, BfpRegion::NorthAtlantic, 1_795_950_600)
                .expect("49.750 Hz mains drop must decode");
        let rep_rf = orch.ingest_bfp_rf_frame(&seed, &frame);
        assert!(rep_rf.evolution_quarantined);
        assert!(rep_rf.audit_outcome.is_none());
        assert_eq!(orch.coreset.total_seen, 0);
        assert_eq!(orch.total_bfp_quarantined_ticks, 2);
        assert!(rep_rf.dynamics.hawkes.excitation_q14[FieldId::EnergyMaterials.index()] > 0);
    }

    #[test]
    fn test_live_orchestrator_zero_lsb_vault_stasis_roundtrip() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_795_900_000);
        let mut orch = RadiantLiveOrchestrator::new(&seed);
        orch.generation = 7;
        orch.last_molt_utc_s = 1_795_000_000;

        // Populate anti-replay ring + run 2 open ticks
        assert!(
            orch.swarm
                .dedup
                .check_and_insert("noaa_gml_co2", "CO2 426.85 ppm")
        );
        assert!(
            orch.swarm
                .dedup
                .check_and_insert("jma_global_temp", "Temp +1.42 C")
        );
        let claim = RawClaim {
            source_id: "noaa_gml_co2".into(),
            host: "gml.noaa.gov".into(),
            tier: SourceTier::TelemetryPhysical,
            bloc: EpistemicBloc::MultilateralScientific,
            timestamp_epoch: 1_795_940_000,
            text: "NOAA Mauna Loa atmospheric climate CO2 concentration 426.85 ppm".into(),
        };
        let _ = orch.step_claims(&seed, &[claim], 1_795_940_000, false);

        let exported = orch.export_vault_state(1_795_940_000);
        assert_eq!(exported.generation, 7);
        assert_eq!(exported.seen_hashes.len(), 2);

        // Serialize -> deserialize through Brick 7 BLAKE3-sealed vault codec
        let bytes = exported.to_bytes();
        let decoded = RadiantVaultState::from_bytes(&bytes).expect("state must decode");

        // Restore into a brand-new orchestrator after 1 week stasis
        let wake_s = 1_795_940_000 + 7 * 86_400;
        let mut fresh = RadiantLiveOrchestrator::new(&seed);
        let dt_q14 = fresh.restore_vault_state(&seed, &decoded, wake_s);
        assert_eq!(dt_q14, Q14_ONE);
        assert_eq!(fresh.generation, 7);
        assert_eq!(fresh.coreset.total_seen, orch.coreset.total_seen);
        // Anti-replay ring MUST reject previously seen headlines after restore!
        assert!(
            !fresh
                .swarm
                .dedup
                .check_and_insert("noaa_gml_co2", "CO2 426.85 ppm")
        );
        assert!(
            !fresh
                .swarm
                .dedup
                .check_and_insert("jma_global_temp", "Temp +1.42 C")
        );
        assert!(
            fresh
                .swarm
                .dedup
                .check_and_insert("noaa_gml_co2", "CO2 427.10 ppm")
        );
    }
}
