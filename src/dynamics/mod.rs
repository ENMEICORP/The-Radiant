//! THE RADIANT (`0.1.0` — Prime Radiant) — Dynamics: Pure-Integer Multi-Operator Physics Engine
//!
//! Unified multi-operator dynamical physics engine operating strictly in pure integer arithmetic
//! (`Q1.14` / `Q1.28` / `i128`, zero runtime float, symmetric rounding everywhere, `[dst][src]`
//! matrix orientation law):
//!
//! - `hawkes` (4A, Eq. 4): Continuous-time `Q1.28` inhibitory multivariate Hawkes process via
//!   Ogata jump-anchor semigroup (`0 LSB` live/stasis drift), buffer-erosion hysteresis ODE,
//!   OLS-detrended CSD, continuous-time Ashwin-Wieczorek R-tipping, and Stepanov convexity jet.
//! - `rmt` (4B, Eq. 13): Residual-conditioned Random Matrix Theory (`(I + A_base)^{-1}` structural
//!   whitening), finite-sample Marchenko-Pastur + Tracy-Widom edges, Sylvester-bisection BBP
//!   spectral gap, Bendixson reactivity, and active-subspace CMS 2nd/3rd-moment certificates.
//! - `causal` (4C, Eq. 14 / Eq. 16 / Eq. 19): `BTE-P2` Effective Transfer Entropy with Kooloth
//!   (2026) directional irreversibility, subcritical coin-coupled Szegedy cascade walk and Pearl
//!   `do(Damper)` counterfactual ranking on the 80-node / 353-edge graph, and Brick 0 unified
//!   Faddeev-LeVerrier algebraic bifurcation certificates.

pub mod causal;
pub mod hawkes;
pub mod rmt;

pub use causal::{
    BTE_FAST_VOTE_MIN_WINDOW, BTE_MAX_WINDOW, BTE_MIN_WINDOW, BifurcationCertificate,
    CausalFlowSnapshot, DamperIntervention, PEARL_DAMPER_STEP_SCALE_Q14, PEARL_MIN_BASE_ENERGY_Q14,
    SZEGEDY_AMP_CAP_Q14, SZEGEDY_ETA_OVER_RHO_Q14, SZEGEDY_RETAIN_MIN_Q14, SZEGEDY_RETAIN_SPAN_Q14,
    SZEGEDY_WALK_STEPS, compute_bifurcation_certificate, compute_bifurcation_from_hawkes,
    compute_causal_flow_8x8, compute_causal_flow_8x8_slices, compute_causal_flow_from_hawkes,
    compute_transfer_entropy_q14, evaluate_pearl_do_dampers, evaluate_pearl_do_dampers_weighted,
    project_field_state_to_var_amplitudes, szegedy_cascade_walk, szegedy_coin_params_q14,
    szegedy_edge_lag_gain_q14,
};
pub use hawkes::{
    CSD_WINDOW, CsdMetrics, HawkesEngine, HawkesInput, HawkesStasisState, HawkesStepOutput,
    R_TIPPING_WARN_Q14, TAU0_SECS,
};
pub use rmt::{
    RMT_MIN_ACTIVE_FIELDS, RMT_MIN_WINDOW, SpectralRmtSnapshot, compute_residual_rmt_spectrum,
    compute_rmt_from_hawkes_step,
};

use crate::ingest::EpistemicConsensus;
use crate::math::fixed::Q14_ONE;
use crate::ontology::mechanisms::NUM_CANONICAL_VARS;
use crate::ontology::taxonomy::NUM_FIELDS;
use crate::seed::RadiantSeed;

/// Default number of counterfactual Pearl `do(Damper)` interventions surfaced per step.
pub const DEFAULT_PEARL_TOP_K: usize = 5;

/// Decoupled fast-timescale exogenous innovation cadence (`15 min = 900 s`) for live `BTE-P2`.
/// Keeps macro 1-week `HawkesEngine` history, `AR(1)` CSD, and Residual RMT 100% invariant.
pub const FAST_TE_CADENCE_SECS: u64 = 900;

/// Unified multi-operator physical diagnostic snapshot emitted by [`DynamicsEngine`].
///
/// Contains strictly physical/structural state and zero fabricated probabilities (calibrated
/// regime inference and Law 1 `<= 95%` epistemic humility belong to Brick 5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicsSnapshot {
    /// Continuous-time inhibitory Hawkes state, hysteresis stress, and OLS-detrended CSD (Eq. 4).
    pub hawkes: HawkesStepOutput,
    /// Structural-residual-conditioned RMT / BBP / CMS and Bendixson reactivity snapshot (Eq. 13).
    pub rmt: SpectralRmtSnapshot,
    /// `BTE-P2` `[dst][src]` transfer entropy and Kooloth (2026) directional irreversibility (Eq. 14).
    pub causal_flow: CausalFlowSnapshot,
    /// Faddeev-LeVerrier algebraic saddle-node & Newton/Sylvester Hopf certificate (Eq. 19).
    pub bifurcation: BifurcationCertificate,
    /// Ranked counterfactual Pearl `do(Damper)` interventions in mutilated graph `G_{\bar{D}}` (Eq. 16).
    pub dampers: Vec<DamperIntervention>,
}

impl DynamicsSnapshot {
    /// Counts how many independent dynamical operators (`0..=5`) concurrently flag structural
    /// stress or instability, enforcing multi-operator convergence rather than isolated AR(1):
    ///
    /// 1. Hawkes Perron-Frobenius supercriticality (`rho_eff >= 1.0`).
    /// 2. Residual-conditioned RMT bulk outlier or unstable symmetric Hawkes mode.
    /// 3. Algebraic saddle-node crossing (`det(I - A_eff) <= 0` or Descartes violation).
    /// 4. Causal directional irreversibility surge (`max |ETE[i][j] - ETE[j][i]| >= 0.20` bits).
    /// 5. Joint CSD (`ar1 >= 0.70`) co-occurring with buffer erosion (`stress >= 0.50`) on the same axis.
    pub fn active_operator_warnings(&self) -> u8 {
        let mut count = 0u8;
        if self.hawkes.rho_eff_q14 >= Q14_ONE {
            count += 1;
        }
        if self.rmt.upper_outliers > 0 || self.rmt.hawkes_unstable_modes > 0 {
            count += 1;
        }
        if self.bifurcation.saddle_node_crossed {
            count += 1;
        }
        let min_bte_win = if self.causal_flow.is_fast_scale {
            BTE_FAST_VOTE_MIN_WINDOW
        } else {
            BTE_MIN_WINDOW
        };
        if (self.causal_flow.window_len as usize) >= min_bte_win
            && self.causal_flow.max_irreversibility_q14 >= 3_277
        {
            count += 1;
        }
        if (0..NUM_FIELDS)
            .any(|f| self.hawkes.ar1_q14[f] >= 11_469 && self.hawkes.stress_q14[f] >= 8_192)
        {
            count += 1;
        }
        count
    }
}

/// Vault-serializable `Eq. 4c` stasis checkpoint for [`DynamicsEngine`].
/// Persisted 15-minute decoupled `BTE-P2` fast causal ring (`[P1]`) allowing `WARM x/32 15m`
/// to resume seamlessly across restarts within the `<= 16 h` (`BTE_MAX_WINDOW`) window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastTeStasisState {
    pub ring_q14: [[i32; BTE_MAX_WINDOW]; NUM_FIELDS],
    pub accum_q14: [i32; NUM_FIELDS],
    pub len: u8,
    pub pos: u8,
    pub bucket_idx: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicsStasisState {
    /// Exact `Q1.28` Hawkes continuous-time state and ring-buffer history.
    pub hawkes: HawkesStasisState,
    /// Configured top-K Pearl counterfactual damper cap preserved across stasis.
    pub pearl_top_k: u8,
    /// Optional 15-minute `BTE-P2` fast causal ring persisted via trailing Vault `FTR1` block.
    pub fast_te: Option<FastTeStasisState>,
}

/// End-to-end Brick 4 dynamical physics orchestrator combining `hawkes`, `rmt`, and `causal`.
#[derive(Clone, Debug)]
pub struct DynamicsEngine {
    hawkes: HawkesEngine,
    pearl_top_k: usize,
    fast_te_ring_q14: [[i32; BTE_MAX_WINDOW]; NUM_FIELDS],
    fast_te_accum_q14: [i32; NUM_FIELDS],
    fast_te_len: usize,
    fast_te_pos: usize,
    fast_te_bucket_idx: Option<u64>,
}

impl Default for DynamicsEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicsEngine {
    /// Creates a calm equilibrium engine with default `1 week` live cadence and `DEFAULT_PEARL_TOP_K`.
    pub fn new() -> Self {
        Self {
            hawkes: HawkesEngine::new(),
            pearl_top_k: DEFAULT_PEARL_TOP_K,
            fast_te_ring_q14: [[0; BTE_MAX_WINDOW]; NUM_FIELDS],
            fast_te_accum_q14: [0; NUM_FIELDS],
            fast_te_len: 0,
            fast_te_pos: 0,
            fast_te_bucket_idx: None,
        }
    }

    /// Creates a calm equilibrium engine with a custom live sampling cadence (seconds) and top-K
    /// counterfactual Pearl damper cap.
    pub fn with_sample_cadence_secs(cadence_secs: u64, pearl_top_k: usize) -> Self {
        Self {
            hawkes: HawkesEngine::with_sample_cadence_secs(cadence_secs),
            pearl_top_k,
            fast_te_ring_q14: [[0; BTE_MAX_WINDOW]; NUM_FIELDS],
            fast_te_accum_q14: [0; NUM_FIELDS],
            fast_te_len: 0,
            fast_te_pos: 0,
            fast_te_bucket_idx: None,
        }
    }

    fn clear_fast_te_ring(&mut self) {
        self.fast_te_ring_q14 = [[0; BTE_MAX_WINDOW]; NUM_FIELDS];
        self.fast_te_accum_q14 = [0; NUM_FIELDS];
        self.fast_te_len = 0;
        self.fast_te_pos = 0;
        self.fast_te_bucket_idx = None;
    }

    fn push_fast_te_slot(&mut self, values: [i32; NUM_FIELDS]) {
        for f in 0..NUM_FIELDS {
            self.fast_te_ring_q14[f][self.fast_te_pos] = values[f];
        }
        self.fast_te_pos = (self.fast_te_pos + 1) % BTE_MAX_WINDOW;
        if self.fast_te_len < BTE_MAX_WINDOW {
            self.fast_te_len += 1;
        }
    }

    fn update_fast_te_ring(&mut self, input: &HawkesInput, now_utc_s: u64) {
        let bucket = now_utc_s / FAST_TE_CADENCE_SECS;
        let mut net = [0i32; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            net[f] = input.shock_q14[f].saturating_sub(input.damper_q14[f]);
        }

        match self.fast_te_bucket_idx {
            None => {
                self.fast_te_bucket_idx = Some(bucket);
                self.fast_te_accum_q14 = net;
            }
            Some(prev) if bucket <= prev => {
                for f in 0..NUM_FIELDS {
                    self.fast_te_accum_q14[f] = self.fast_te_accum_q14[f].saturating_add(net[f]);
                }
            }
            Some(prev) => {
                let gap = bucket - prev;
                if gap > BTE_MAX_WINDOW as u64 {
                    // Long hiatus (> 16 h): reset stale fast ring to prevent mixed time-base bias.
                    self.clear_fast_te_ring();
                } else {
                    let completed = self.fast_te_accum_q14;
                    self.push_fast_te_slot(completed);
                    for _ in 1..gap {
                        self.push_fast_te_slot([0; NUM_FIELDS]);
                    }
                }
                self.fast_te_bucket_idx = Some(bucket);
                self.fast_te_accum_q14 = net;
            }
        }
    }

    fn compute_fast_causal_flow(&self) -> CausalFlowSnapshot {
        let n = self.fast_te_len.min(BTE_MAX_WINDOW);
        if n < BTE_FAST_VOTE_MIN_WINDOW {
            return CausalFlowSnapshot {
                window_len: n as u8,
                is_fast_scale: true,
                ..CausalFlowSnapshot::default()
            };
        }
        let mut ordered = [[0i32; BTE_MAX_WINDOW]; NUM_FIELDS];
        let start = if n == BTE_MAX_WINDOW {
            self.fast_te_pos
        } else {
            0
        };
        for f in 0..NUM_FIELDS {
            for i in 0..n {
                ordered[f][i] = self.fast_te_ring_q14[f][(start + i) % BTE_MAX_WINDOW];
            }
        }
        let slices: [&[i32]; NUM_FIELDS] = [
            &ordered[0][..n],
            &ordered[1][..n],
            &ordered[2][..n],
            &ordered[3][..n],
            &ordered[4][..n],
            &ordered[5][..n],
            &ordered[6][..n],
            &ordered[7][..n],
        ];
        compute_causal_flow_8x8_slices(&slices, n, true)
    }

    #[inline]
    pub const fn hawkes(&self) -> &HawkesEngine {
        &self.hawkes
    }

    #[inline]
    pub const fn tick(&self) -> u64 {
        self.hawkes.tick()
    }

    #[inline]
    pub const fn pearl_top_k(&self) -> usize {
        self.pearl_top_k
    }

    #[inline]
    pub fn set_pearl_top_k(&mut self, top_k: usize) {
        self.pearl_top_k = top_k;
    }

    /// Advances all Brick 4 physical operators in batch/hindcast mode.
    pub fn step(&mut self, seed: &RadiantSeed, input: &HawkesInput) -> DynamicsSnapshot {
        self.step_with_var_amplitudes(seed, input, None, None)
    }

    /// Advances all Brick 4 physical operators on a monotonic live wall clock (`now_utc_s`).
    pub fn step_at(
        &mut self,
        seed: &RadiantSeed,
        input: &HawkesInput,
        now_utc_s: u64,
    ) -> DynamicsSnapshot {
        self.step_with_var_amplitudes(seed, input, None, Some(now_utc_s))
    }

    /// Bridges a calibrated Brick 3 [`EpistemicConsensus`] directly into a complete Brick 4 step.
    pub fn step_consensus(
        &mut self,
        seed: &RadiantSeed,
        consensus: &EpistemicConsensus,
        now_utc_s: Option<u64>,
    ) -> DynamicsSnapshot {
        let input = HawkesInput::from_consensus(consensus, now_utc_s.unwrap_or(0));
        self.step_with_var_amplitudes(seed, &input, None, now_utc_s)
    }

    /// Advances the dynamical engine with optional explicit 80-variable activation amplitudes for
    /// Eq. 16 Pearl `do(Damper)` ranking and optional live wall-clock timestamp.
    pub fn step_with_var_amplitudes(
        &mut self,
        seed: &RadiantSeed,
        input: &HawkesInput,
        var_amplitudes_q14: Option<&[i32; NUM_CANONICAL_VARS]>,
        now_utc_s: Option<u64>,
    ) -> DynamicsSnapshot {
        let hawkes = match now_utc_s {
            Some(ts) => self.hawkes.step_at(seed, input, ts),
            None => self.hawkes.step(seed, input),
        };
        if let Some(ts) = now_utc_s {
            self.update_fast_te_ring(input, ts);
        }
        let rmt = compute_rmt_from_hawkes_step(seed, &hawkes);
        let macro_causal = compute_causal_flow_from_hawkes(&hawkes);
        let causal_flow = if (macro_causal.window_len as usize) >= BTE_MIN_WINDOW {
            macro_causal
        } else if now_utc_s.is_some() {
            self.compute_fast_causal_flow()
        } else {
            macro_causal
        };
        let bifurcation = compute_bifurcation_from_hawkes(&hawkes);

        let dampers = if self.pearl_top_k == 0 {
            Vec::new()
        } else {
            let projected;
            let amps = match var_amplitudes_q14 {
                Some(explicit) => explicit,
                None => {
                    projected = project_field_state_to_var_amplitudes(
                        seed,
                        &hawkes.excitation_q14,
                        &hawkes.stress_q14,
                    );
                    &projected
                }
            };
            evaluate_pearl_do_dampers_weighted(seed, amps, &hawkes.stress_q14, self.pearl_top_k)
        };

        DynamicsSnapshot {
            hawkes,
            rmt,
            causal_flow,
            bifurcation,
            dampers,
        }
    }

    /// Exports an exact `Q1.28` stasis checkpoint (`Eq. 4c`).
    pub fn export_stasis(&self, now_utc_s: u64) -> DynamicsStasisState {
        let fast_te = if self.fast_te_bucket_idx.is_some() || self.fast_te_len > 0 {
            Some(FastTeStasisState {
                ring_q14: self.fast_te_ring_q14,
                accum_q14: self.fast_te_accum_q14,
                len: self.fast_te_len.min(BTE_MAX_WINDOW) as u8,
                pos: (self.fast_te_pos % BTE_MAX_WINDOW) as u8,
                bucket_idx: self.fast_te_bucket_idx,
            })
        } else {
            None
        };
        DynamicsStasisState {
            hawkes: self.hawkes.export_stasis(now_utc_s),
            pearl_top_k: self.pearl_top_k.min(u8::MAX as usize) as u8,
            fast_te,
        }
    }

    /// Restores from an `Eq. 4c` stasis checkpoint with exact continuous-time semigroup propagation
    /// across `wake_utc_s - saved_utc_s`, returning elapsed stasis duration `dt_stasis_q14`.
    /// Seamlessly restores the fast 15-minute `BTE-P2` ring if hiatus `< 16 h`, else resets cleanly.
    pub fn restore_from_stasis(
        &mut self,
        seed: &RadiantSeed,
        st: &DynamicsStasisState,
        wake_utc_s: u64,
    ) -> i32 {
        self.pearl_top_k = st.pearl_top_k as usize;
        let hiatus_secs = wake_utc_s.saturating_sub(st.hawkes.saved_utc_s);
        let max_hiatus_secs = (BTE_MAX_WINDOW as u64) * FAST_TE_CADENCE_SECS;
        if let Some(ft) = &st.fast_te {
            if hiatus_secs < max_hiatus_secs {
                self.fast_te_ring_q14 = ft.ring_q14;
                self.fast_te_accum_q14 = ft.accum_q14;
                self.fast_te_len = (ft.len as usize).min(BTE_MAX_WINDOW);
                self.fast_te_pos = (ft.pos as usize) % BTE_MAX_WINDOW;
                self.fast_te_bucket_idx = ft.bucket_idx;
            } else {
                self.clear_fast_te_ring();
            }
        } else {
            self.clear_fast_te_ring();
        }
        self.hawkes
            .restore_from_stasis(seed, &st.hawkes, wake_utc_s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::{EpistemicBloc, IngestPipeline, RawClaim, SourceTier};
    use crate::ontology::taxonomy::FieldId;

    #[test]
    fn brick3_to_brick4_calm_noise_and_c_leo_relief_stays_subcritical() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_750_000_000);
        let mut ingest = IngestPipeline::new();
        let mut engine = DynamicsEngine::new();

        let batch = vec![
            RawClaim {
                source_id: "isro_feed".into(),
                host: "isro.gov.in".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::AsiaPacific,
                timestamp_epoch: 1_750_000_500,
                text: "ISRO reusable orbital rocket cuts LEO payload launch cost to $140/kg".into(),
            },
            RawClaim {
                source_id: "esa_feed".into(),
                host: "esa.int".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::NorthAtlantic,
                timestamp_epoch: 1_750_000_500,
                text: "ESA confirms reusable orbital booster drops low Earth orbit launch cost to $140 per kg".into(),
            },
            RawClaim {
                source_id: "sport_noise".into(),
                host: "sports.invalid".into(),
                tier: SourceTier::OpenWebSocial,
                bloc: EpistemicBloc::IndependentWire,
                timestamp_epoch: 1_750_000_500,
                text: "Manchester United wins 3-1 in Premier League derby with late penalty goal".into(),
            },
        ];

        let consensus = ingest.process_batch(&seed, &batch);
        assert_eq!(consensus.rejected_noise_count, 1);
        assert!(consensus.consensus_shock_q14 < 0);

        let snap = engine.step_consensus(&seed, &consensus, Some(1_750_000_500));
        assert!(
            snap.hawkes.excitation_q14[FieldId::AiSpace.index()] < 0,
            "beneficial C_LEO drop must create negative refractory cushion on AiSpace"
        );
        assert!(
            snap.hawkes.rho_eff_q14 < 11_469,
            "calm + C_LEO relief must stay strictly subcritical: rho={}",
            snap.hawkes.rho_eff_q14
        );
        assert!(!snap.bifurcation.saddle_node_crossed);
        assert_eq!(snap.rmt.upper_outliers, 0);
        assert!(snap.dampers.is_empty());
        assert_eq!(snap.active_operator_warnings(), 0);
    }

    #[test]
    fn brick3_to_brick4_sustained_crisis_activates_operators_and_pearl_dampers() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_750_000_000);
        let mut ingest = IngestPipeline::new();
        let mut engine = DynamicsEngine::new();

        // Feed corroborated systemic banking & sovereign liquidity shock from Brick 3 first.
        let crisis_batch = vec![
            RawClaim {
                source_id: "bis_wire".into(),
                host: "bis.org".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::NorthAtlantic,
                timestamp_epoch: 1_750_001_000,
                text: "Interbank liquidity freezes as sovereign bond yields spike 450 bps amid banking panic".into(),
            },
            RawClaim {
                source_id: "pboc_wire".into(),
                host: "pbc.gov.cn".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::AsiaPacific,
                timestamp_epoch: 1_750_001_000,
                text: "Central banks report acute interbank liquidity freeze and 450 bps sovereign yield surge".into(),
            },
        ];
        let cons = ingest.process_batch(&seed, &crisis_batch);
        assert!(cons.accepted_count == 2 && cons.corroborated);

        let mut last = engine.step_consensus(&seed, &cons, None);
        let rho_initial = last.hawkes.rho_eff_q14;

        // Sustain escalating banking + energy stress across 16 weekly steps.
        let mut shock = [0i32; NUM_FIELDS];
        shock[FieldId::EconomyMonetary.index()] = 18_000;
        shock[FieldId::EnergyMaterials.index()] = 14_000;
        let inp = HawkesInput::from_shocks(shock, [0; NUM_FIELDS], 0);
        for _ in 0..15 {
            last = engine.step(&seed, &inp);
        }

        assert_eq!(last.causal_flow.window_len as usize, 16);
        assert!(
            last.hawkes.rho_eff_q14 > rho_initial,
            "sustained stress must raise effective Hawkes spectral radius"
        );
        assert!(
            last.hawkes.stress_q14[FieldId::EconomyMonetary.index()] > 8_192,
            "Economy buffer erosion must exceed 0.50"
        );
        assert!(
            !last.dampers.is_empty(),
            "projected Pearl counterfactual dampers must activate under crisis"
        );
        assert!(
            last.dampers[0].field == FieldId::EconomyMonetary
                || last.dampers[0].field == FieldId::EnergyMaterials,
            "top damper must target Economy or Energy crisis axes: {:?}",
            last.dampers[0]
        );
        assert!(
            last.active_operator_warnings() >= 1,
            "sustained crisis must trigger multi-operator warning flags"
        );

        // Explicit variable-level activation (Banking V12) must surface D15 Swap Lines #1.
        let mut explicit_vars = [0i32; NUM_CANONICAL_VARS];
        explicit_vars[12] = 20_000;
        let explicit_snap = engine.step_with_var_amplitudes(
            &seed,
            &HawkesInput::zero(0),
            Some(&explicit_vars),
            None,
        );
        assert!(
            !explicit_snap.dampers.is_empty() && explicit_snap.dampers[0].damper_var_id == 15,
            "explicit V12 banking activation must rank D15 Swap Lines #1: {:?}",
            explicit_snap.dampers
        );
    }

    #[test]
    fn dynamics_stasis_roundtrip_is_bit_exact_zero_lsb_drift() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_750_000_000);
        let t0 = 1_750_000_000u64;
        let t_wake = t0 + 2 * TAU0_SECS;
        let t_next = t_wake + TAU0_SECS;

        let mut shock = [0i32; NUM_FIELDS];
        shock[FieldId::EconomyMonetary.index()] = 14_000;
        shock[FieldId::EnergyMaterials.index()] = 10_000;
        let inp0 = HawkesInput::from_shocks(shock, [0; NUM_FIELDS], t0);

        let mut continuous = DynamicsEngine::with_sample_cadence_secs(TAU0_SECS, 3);
        let mut stalled = DynamicsEngine::with_sample_cadence_secs(TAU0_SECS, 3);

        continuous.step_at(&seed, &inp0, t0);
        stalled.step_at(&seed, &inp0, t0);

        // Export stasis from `stalled` at t0, recreate fresh engine, and wake at t0 + 2 weeks.
        let checkpoint = stalled.export_stasis(t0);
        let mut restored = DynamicsEngine::new();
        let dt_stasis_q14 = restored.restore_from_stasis(&seed, &checkpoint, t_wake);
        assert_eq!(dt_stasis_q14, 2 * Q14_ONE);
        assert_eq!(restored.pearl_top_k(), 3);

        // Advance continuous engine silently across the exact same 2-week gap.
        continuous.step_at(&seed, &HawkesInput::zero(t_wake), t_wake);
        assert_eq!(
            restored.hawkes().excitation_q28(),
            continuous.hawkes().excitation_q28(),
            "0 LSB excitation drift required across Eq. 4c stasis"
        );
        assert_eq!(
            restored.hawkes().stress_q28(),
            continuous.hawkes().stress_q28(),
            "0 LSB stress drift required across Eq. 4c stasis"
        );

        // Subsequent shock at t0 + 3 weeks must produce bit-identical physical snapshots.
        let mut shock2 = [0i32; NUM_FIELDS];
        shock2[FieldId::ClimateWaterFood.index()] = 12_000;
        let inp2 = HawkesInput::from_shocks(shock2, [0; NUM_FIELDS], t_next);
        let snap_cont = continuous.step_at(&seed, &inp2, t_next);
        let snap_rest = restored.step_at(&seed, &inp2, t_next);
        assert_eq!(
            snap_rest.hawkes.excitation_q14,
            snap_cont.hawkes.excitation_q14
        );
        assert_eq!(snap_rest.hawkes.stress_q14, snap_cont.hawkes.stress_q14);
        assert_eq!(snap_rest.bifurcation, snap_cont.bifurcation);
        assert_eq!(snap_rest.dampers, snap_cont.dampers);
    }

    #[test]
    fn fast_15m_innovation_ring_unleashes_bte_p2_without_perturbing_macro_ar1() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_750_000_000);
        let mut eng = DynamicsEngine::new();
        let t0: u64 = 1_750_000_000 - (1_750_000_000 % FAST_TE_CADENCE_SECS);

        let mut rng: u64 = 0xA076_1D64_78BD_642F;
        let mut next_q14 = || -> i32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((rng >> 35) & 0x0FFF) as i32) + 256
        };

        let mut prev_eng = 0i32;
        let mut snap_warm = None;
        let mut snap_live = None;

        // 49 buckets of 15 min (~12.25 h << 1 week): macro history stays at len=1!
        for k in 0..=48u64 {
            let mut sh = [0i32; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                sh[f] = next_q14();
            }
            // Inject crisp lag-1 causal cascade ENG (2) -> ECO (1) across 15-min buckets
            if k > 0 {
                sh[FieldId::EconomyMonetary.index()] =
                    ((prev_eng * 3) + (sh[FieldId::EconomyMonetary.index()] >> 2)) >> 2;
            }
            prev_eng = sh[FieldId::EnergyMaterials.index()];
            let ts = t0 + k * FAST_TE_CADENCE_SECS + 60;
            let snap = eng.step_at(
                &seed,
                &HawkesInput::from_shocks(sh, [0; NUM_FIELDS], ts),
                ts,
            );
            if k == 10 {
                snap_warm = Some(snap);
            } else if k == 48 {
                snap_live = Some(snap);
            }
        }

        let warm = snap_warm.expect("warmup snapshot");
        assert!(warm.causal_flow.is_fast_scale);
        assert_eq!(warm.causal_flow.window_len, 10);
        assert_eq!(
            warm.causal_flow.max_te_q14, 0,
            "fast BTE-P2 must stay silent before BTE_FAST_VOTE_MIN_WINDOW (32)"
        );

        let live = snap_live.expect("mature fast snapshot");
        assert_eq!(
            live.hawkes.history_len, 1,
            "macro 1-week Hawkes history must remain untouched over 12 hours"
        );
        assert_eq!(
            live.hawkes.ar1_q14, [0; NUM_FIELDS],
            "fast 15m innovation ring must never corrupt macro AR(1) CSD"
        );
        assert!(live.causal_flow.is_fast_scale);
        assert_eq!(live.causal_flow.window_len, 48);
        assert_eq!(
            live.causal_flow.dominant_src as usize,
            FieldId::EnergyMaterials.index()
        );
        assert_eq!(
            live.causal_flow.dominant_dst as usize,
            FieldId::EconomyMonetary.index()
        );
        let fwd = live.causal_flow.te_matrix_q14[FieldId::EconomyMonetary.index()]
            [FieldId::EnergyMaterials.index()];
        let rev = live.causal_flow.te_matrix_q14[FieldId::EnergyMaterials.index()]
            [FieldId::EconomyMonetary.index()];
        assert!(
            fwd >= 2_458 && fwd > rev * 2,
            "expected clean ENG->ECO fast BTE-P2 contrast: fwd={fwd} rev={rev}"
        );
    }
}
