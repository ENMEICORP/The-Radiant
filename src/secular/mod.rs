//! Brick 6: Secular Psychohistory, Multi-Horizon Forecast Cones (`Eq. 26`) &
//! Planetary Civilization Calculus (`Eq. 22`).
//!
//! Orchestrates pure-integer secular projection downstream of Brick 4 (`DynamicsSnapshot`)
//! and Brick 5 (`InferenceSnapshot`):
//!
//! - [`horizons`] (Eq. 26): Exact `Q1.28` Chapman-Kolmogorov semigroup + Mori-Zwanzig memory
//!   kernel + Law-of-Total-Variance Gauss-Chebyshev cones across `1W .. 1000Y`.
//! - [`civilization`] (Eq. 22): 5-node Gauss-Chebyshev `T_0..T_4` Wright's Law `C_LEO(t)`,
//!   Sagan-Kardashev `K(t)` with planetary waste-heat thermodynamic limit and DICE climate
//!   damage, incremental `Q1.28` survival integration, and passive Law-0 counterfactual
//!   preservation calculus `V_preserve`.
//! - [`SecularEngine`]: Deterministic stateful facade preserving exact `Q1.28` telemetry EMAs,
//!   secular drift velocities, starvation audit counters, and `Eq. 4c` `0-LSB` stasis
//!   persistence ([`SecularStasisState`]) without altering exact Eq. 26 / Eq. 22 probabilities.

pub mod civilization;
pub mod horizons;

pub use civilization::{
    CIVILIZATION_HORIZON_YEARS, CivilizationHorizonCone, CivilizationSnapshot,
    LAW0_HORIZON_WEIGHTS_Q14, NUM_CIVILIZATION_HORIZONS, compute_civilization_cones,
};
pub use horizons::{
    FORECAST_HORIZON_LABELS, FORECAST_HORIZON_WEEKS, FieldHorizonForecast, HorizonConePoint,
    MultiHorizonSnapshot, NUM_FORECAST_HORIZONS, PlanetaryHorizonPoint,
    compute_multi_horizon_cones, ctmc_exp_weeks_q28, forecast_field_horizons,
};

use crate::dynamics::DynamicsSnapshot;
use crate::inference::InferenceSnapshot;
use crate::math::fixed::{Q14_ONE, Q28_ONE, exp_neg_q28, round_shift14_i64, round_shift28_i128};
use crate::seed::RadiantSeed;

/// Continuous-time EMA decay scale (`4.0` weeks) used strictly for telemetry smoothing
/// (`smoothed_acute_rupture_q14` and `smoothed_law0_v_preserve_q14`). Never alters exact
/// Eq. 26 / Eq. 22 forecast cones.
const TELEMETRY_EMA_TAU_WEEKS: u64 = 4;

/// Seconds per canonical week (`7 * 86_400`).
const SECONDS_PER_WEEK: u128 = 604_800;

/// Vault-serializable `0-LSB` stasis checkpoint for [`SecularEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecularStasisState {
    pub saved_utc_s: u64,
    pub tick: u64,
    /// Exact `Q1.28` continuous-time EMA of Eq. 26 acute rupture index.
    pub ema_acute_rupture_q28: i64,
    /// Exact `Q1.28` continuous-time EMA of Eq. 22 Law-0 `V_preserve`.
    pub ema_law0_v_preserve_q28: i64,
    /// Previous tick's `100Y` Kardashev mean (`Q1.14`) for secular drift velocity.
    pub prev_kardashev_100y_q14: i32,
    /// Previous tick's `100Y` survival mean (`Q1.14`) for secular drift velocity.
    pub prev_survival_100y_q14: i16,
    /// Peak observed Law-0 counterfactual preservation value (`Q1.14`) across history.
    pub peak_law0_v_preserve_q14: i16,
    /// Total ticks elapsed under upstream sensor-starvation epistemic abstention.
    pub cumulative_starved_ticks: u64,
}

/// Unified Brick 6 secular projection snapshot feeding Brick 7 audit/vault & Brick 8 HUD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecularSnapshot {
    pub tick: u64,
    /// Eq. 26 planetary & per-axis multi-horizon forecast cones (`1W .. 1000Y`).
    pub horizons: MultiHorizonSnapshot,
    /// Eq. 22 Gauss-Chebyshev `T_0..T_4` civilization cones (`K x C_LEO`) & Law-0 `V_preserve`.
    pub civilization: CivilizationSnapshot,
    /// Continuous-time `4W`-EMA smoothed acute rupture index (`Q1.14`, HUD anti-flicker).
    pub smoothed_acute_rupture_q14: i16,
    /// Continuous-time `4W`-EMA smoothed Law-0 `V_preserve` (`Q1.14`, HUD anti-flicker).
    pub smoothed_law0_v_preserve_q14: i16,
    /// Tick-over-tick velocity of the `100Y` Kardashev mean (`Q1.14`, `0` on tick 1).
    pub kardashev_100y_delta_q14: i32,
    /// Tick-over-tick velocity of the `100Y` survival mean (`Q1.14`, `0` on tick 1).
    pub survival_100y_delta_q14: i16,
    /// Historical peak Law-0 `V_preserve` observed since boot/genesis (`Q1.14`).
    pub peak_law0_v_preserve_q14: i16,
    /// Cumulative upstream sensor-starvation ticks recorded by the secular engine.
    pub cumulative_starved_ticks: u64,
}

impl SecularSnapshot {
    /// Returns the `100Y` mean Sagan-Kardashev index (`Q1.14`).
    #[inline]
    pub const fn kardashev_100y_q14(&self) -> i32 {
        self.civilization.horizons[4].kardashev_mean_q14
    }

    /// Returns the `1000Y` mean Sagan-Kardashev index (`Q1.14`).
    #[inline]
    pub const fn kardashev_1000y_q14(&self) -> i32 {
        self.civilization.horizons[5].kardashev_mean_q14
    }

    /// Returns the `50Y` Wright's Law mean orbital launch cost `C_LEO` (`$/kg`).
    #[inline]
    pub const fn c_leo_50y_usd(&self) -> u32 {
        self.civilization.horizons[3].c_leo_mean_usd
    }

    /// Returns `(mean, lo, hi)` for `100Y` bottleneck survival probability (`Q1.14`, Law-1 capped).
    #[inline]
    pub const fn survival_100y_interval_q14(&self) -> (i16, i16, i16) {
        let c = &self.civilization.horizons[4];
        (c.survival_mean_q14, c.survival_lo_q14, c.survival_hi_q14)
    }

    /// Returns `(mean, lo, hi)` for the planetary dominant-axis rupture cone at `horizon_idx`
    /// (`0=1W .. 7=1000Y`), clamped safely if out of bounds.
    #[inline]
    pub fn horizon_rupture_interval_q14(&self, horizon_idx: usize) -> (i16, i16, i16) {
        let idx = horizon_idx.min(NUM_FORECAST_HORIZONS - 1);
        let p = &self.horizons.planetary[idx];
        (
            p.dominant_rupture_mean_q14,
            p.dominant_rupture_lo_q14,
            p.dominant_rupture_hi_q14,
        )
    }
}

/// Deterministic pure-integer Brick 6 orchestrator with `Eq. 4c` `0-LSB` stasis persistence.
#[derive(Clone, Debug, Default)]
pub struct SecularEngine {
    tick: u64,
    ema_acute_rupture_q28: i64,
    ema_law0_v_preserve_q28: i64,
    prev_kardashev_100y_q14: i32,
    prev_survival_100y_q14: i16,
    peak_law0_v_preserve_q14: i16,
    cumulative_starved_ticks: u64,
}

impl SecularEngine {
    /// Creates a fresh [`SecularEngine`] initialized prior to tick 1.
    #[inline]
    pub const fn new() -> Self {
        Self {
            tick: 0,
            ema_acute_rupture_q28: 0,
            ema_law0_v_preserve_q28: 0,
            prev_kardashev_100y_q14: 0,
            prev_survival_100y_q14: 0,
            peak_law0_v_preserve_q14: 0,
            cumulative_starved_ticks: 0,
        }
    }

    /// Returns the number of secular ticks processed so far.
    #[inline]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Advances the secular engine by one physical step from Brick 4 [`DynamicsSnapshot`]
    /// and Brick 5 [`InferenceSnapshot`], producing an exact [`SecularSnapshot`].
    pub fn step(
        &mut self,
        seed: &RadiantSeed,
        dynamics: &DynamicsSnapshot,
        inference: &InferenceSnapshot,
    ) -> SecularSnapshot {
        let horizons = compute_multi_horizon_cones(seed, dynamics, inference);
        let civilization = compute_civilization_cones(seed, dynamics, &horizons);

        let acute_q14 = horizons.acute_rupture_index_q14 as i64;
        let law0_q14 = civilization.law0_v_preserve_q14 as i64;
        let k100 = civilization.horizons[4].kardashev_mean_q14;
        let s100 = civilization.horizons[4].survival_mean_q14;

        let (kardashev_100y_delta_q14, survival_100y_delta_q14) = if self.tick == 0 {
            self.ema_acute_rupture_q28 = acute_q14 << 14;
            self.ema_law0_v_preserve_q28 = law0_q14 << 14;
            (0, 0)
        } else {
            let dt_q14 = inference.dt_q14.max(0) as u64;
            let arg_q28 = (dt_q14 << 14) / TELEMETRY_EMA_TAU_WEEKS;
            let decay_q28 = exp_neg_q28(arg_q28);
            let alpha_q28 = Q28_ONE - decay_q28;

            let acute_keep =
                round_shift28_i128((self.ema_acute_rupture_q28 as i128) * (decay_q28 as i128));
            let acute_add = round_shift28_i128(((acute_q14 << 14) as i128) * (alpha_q28 as i128));
            self.ema_acute_rupture_q28 = (acute_keep + acute_add).clamp(0, Q28_ONE);

            let law0_keep =
                round_shift28_i128((self.ema_law0_v_preserve_q28 as i128) * (decay_q28 as i128));
            let law0_add = round_shift28_i128(((law0_q14 << 14) as i128) * (alpha_q28 as i128));
            self.ema_law0_v_preserve_q28 = (law0_keep + law0_add).clamp(0, Q28_ONE);

            (
                k100.saturating_sub(self.prev_kardashev_100y_q14),
                s100.saturating_sub(self.prev_survival_100y_q14),
            )
        };

        self.tick = self.tick.saturating_add(1);
        self.prev_kardashev_100y_q14 = k100;
        self.prev_survival_100y_q14 = s100;
        if civilization.law0_v_preserve_q14 > self.peak_law0_v_preserve_q14 {
            self.peak_law0_v_preserve_q14 = civilization.law0_v_preserve_q14;
        }
        if inference.starved {
            self.cumulative_starved_ticks = self.cumulative_starved_ticks.saturating_add(1);
        }

        SecularSnapshot {
            tick: self.tick,
            horizons,
            civilization,
            smoothed_acute_rupture_q14: round_shift14_i64(self.ema_acute_rupture_q28)
                .clamp(0, i16::MAX as i32) as i16,
            smoothed_law0_v_preserve_q14: round_shift14_i64(self.ema_law0_v_preserve_q28)
                .clamp(0, i16::MAX as i32) as i16,
            kardashev_100y_delta_q14,
            survival_100y_delta_q14,
            peak_law0_v_preserve_q14: self.peak_law0_v_preserve_q14,
            cumulative_starved_ticks: self.cumulative_starved_ticks,
        }
    }

    /// Exports an exact `0-LSB` vault-serializable stasis checkpoint.
    #[inline]
    pub const fn export_stasis(&self, saved_utc_s: u64) -> SecularStasisState {
        SecularStasisState {
            saved_utc_s,
            tick: self.tick,
            ema_acute_rupture_q28: self.ema_acute_rupture_q28,
            ema_law0_v_preserve_q28: self.ema_law0_v_preserve_q28,
            prev_kardashev_100y_q14: self.prev_kardashev_100y_q14,
            prev_survival_100y_q14: self.prev_survival_100y_q14,
            peak_law0_v_preserve_q14: self.peak_law0_v_preserve_q14,
            cumulative_starved_ticks: self.cumulative_starved_ticks,
        }
    }

    /// Restores [`SecularEngine`] from a stasis checkpoint following the canonical `Eq. 4c`
    /// interface shared with [`crate::dynamics::DynamicsEngine`] and
    /// [`crate::inference::InferenceEngine`].
    ///
    /// - When `wake_utc_s <= stasis.saved_utc_s`, restores `0-LSB` bit-exact state and returns `0`.
    /// - When `wake_utc_s > stasis.saved_utc_s`, relaxes telemetry EMAs analytically by
    ///   `exp(-dt_weeks / TELEMETRY_EMA_TAU_WEEKS)` and returns elapsed `dt_q14` (clamped to `520` wk).
    pub fn restore_from_stasis(&mut self, stasis: &SecularStasisState, wake_utc_s: u64) -> i32 {
        self.tick = stasis.tick;
        self.ema_acute_rupture_q28 = stasis.ema_acute_rupture_q28;
        self.ema_law0_v_preserve_q28 = stasis.ema_law0_v_preserve_q28;
        self.prev_kardashev_100y_q14 = stasis.prev_kardashev_100y_q14;
        self.prev_survival_100y_q14 = stasis.prev_survival_100y_q14;
        self.peak_law0_v_preserve_q14 = stasis.peak_law0_v_preserve_q14;
        self.cumulative_starved_ticks = stasis.cumulative_starved_ticks;

        if wake_utc_s <= stasis.saved_utc_s {
            return 0;
        }
        let dt_s = (wake_utc_s - stasis.saved_utc_s) as u128;
        let dt_q14 = ((dt_s * (Q14_ONE as u128) + (SECONDS_PER_WEEK >> 1)) / SECONDS_PER_WEEK)
            .min((520 * Q14_ONE) as u128) as i32;
        if dt_q14 > 0 {
            let arg_q28 = ((dt_q14 as u64) << 14) / TELEMETRY_EMA_TAU_WEEKS;
            let decay_q28 = exp_neg_q28(arg_q28);
            self.ema_acute_rupture_q28 =
                round_shift28_i128((self.ema_acute_rupture_q28 as i128) * (decay_q28 as i128))
                    .clamp(0, Q28_ONE);
            self.ema_law0_v_preserve_q28 =
                round_shift28_i128((self.ema_law0_v_preserve_q28 as i128) * (decay_q28 as i128))
                    .clamp(0, Q28_ONE);
        }
        dt_q14
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{DynamicsEngine, HawkesInput};
    use crate::inference::InferenceEngine;
    use crate::inference::regime::LAW1_MAX_PROB_Q14;
    use crate::math::fixed::Q14_ONE_I16;
    use crate::ontology::taxonomy::NUM_FIELDS;

    #[test]
    fn test_secular_engine_zero_lsb_stasis_roundtrip() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut dyn_cont = DynamicsEngine::new();
        let mut inf_cont = InferenceEngine::from_seed(&seed);
        let mut sec_cont = SecularEngine::new();

        let mut dyn_split = DynamicsEngine::new();
        let mut inf_split = InferenceEngine::from_seed(&seed);
        let mut sec_split = SecularEngine::new();

        let mut last_cont = None;
        let mut last_split = None;

        for step in 1..=12u64 {
            let ts = 1_700_000_000 + step * 604_800;
            let input = if (4..=8).contains(&step) {
                HawkesInput {
                    shock_q14: [12_500; NUM_FIELDS],
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: ts,
                }
            } else if step >= 9 {
                HawkesInput {
                    shock_q14: [0; NUM_FIELDS],
                    damper_q14: [8_192; NUM_FIELDS],
                    timestamp_epoch: ts,
                }
            } else {
                HawkesInput::zero(ts)
            };

            let dc = dyn_cont.step(&seed, &input);
            let ic = inf_cont.step_dynamics(&seed, &dc, Q14_ONE_I16);
            last_cont = Some(sec_cont.step(&seed, &dc, &ic));

            let ds = dyn_split.step(&seed, &input);
            let is_snap = inf_split.step_dynamics(&seed, &ds, Q14_ONE_I16);
            last_split = Some(sec_split.step(&seed, &ds, &is_snap));

            if step == 6 {
                let d_stasis = dyn_split.export_stasis(ts);
                let i_stasis = inf_split.export_stasis(ts);
                let s_stasis = sec_split.export_stasis(ts);

                dyn_split = DynamicsEngine::new();
                assert_eq!(dyn_split.restore_from_stasis(&seed, &d_stasis, ts), 0);

                inf_split = InferenceEngine::from_seed(&seed);
                assert_eq!(inf_split.restore_from_stasis(&seed, &i_stasis, ts), 0);

                sec_split = SecularEngine::new();
                assert_eq!(sec_split.restore_from_stasis(&s_stasis, ts), 0);
            }
        }

        assert_eq!(
            last_cont.unwrap(),
            last_split.unwrap(),
            "Full Brick 4 -> 5 -> 6 stasis roundtrip must be 0-LSB bit-exact"
        );

        // Also verify prolonged stasis relaxation (8 weeks => exp(-8/4) = exp(-2) ~ 0.1353).
        let stasis_now = sec_cont.export_stasis(1_800_000_000);
        let mut sec_delayed = SecularEngine::new();
        let dt_q14 = sec_delayed.restore_from_stasis(&stasis_now, 1_800_000_000 + 8 * 604_800);
        assert_eq!(dt_q14, 8 * Q14_ONE);
        assert!(sec_delayed.ema_acute_rupture_q28 < stasis_now.ema_acute_rupture_q28);
    }

    #[test]
    fn test_secular_engine_calm_crisis_recovery_lifecycle() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(&seed);
        let mut sec_eng = SecularEngine::new();

        // Phase 1: Calm baseline (4 weeks).
        let mut calm_snap = None;
        for w in 1..=4u64 {
            let ts = 1_700_000_000 + w * 604_800;
            let d = dyn_eng.step(&seed, &HawkesInput::zero(ts));
            let i = inf_eng.step_dynamics(&seed, &d, Q14_ONE_I16);
            calm_snap = Some(sec_eng.step(&seed, &d, &i));
        }
        let calm = calm_snap.unwrap();
        assert_eq!(calm.tick, 4);
        assert_eq!(calm.civilization.law0_v_preserve_q14, 0);
        assert_eq!(calm.smoothed_law0_v_preserve_q14, 0);
        assert!(calm.kardashev_100y_q14() > 12_800); // > 0.78
        assert!(calm.kardashev_1000y_q14() > 16_384); // > 1.00 mean with off-world upside

        // Phase 2: Sustained acute multi-axis crisis (12 weeks).
        let mut crisis_snap = None;
        for w in 5..=16u64 {
            let ts = 1_700_000_000 + w * 604_800;
            let d = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: [14_000; NUM_FIELDS],
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: ts,
                },
            );
            let i = inf_eng.step_dynamics(&seed, &d, Q14_ONE_I16);
            crisis_snap = Some(sec_eng.step(&seed, &d, &i));
        }
        let crisis = crisis_snap.unwrap();
        assert!(crisis.civilization.law0_v_preserve_q14 > 50);
        assert!(crisis.smoothed_law0_v_preserve_q14 > 0);
        assert!(crisis.peak_law0_v_preserve_q14 >= crisis.civilization.law0_v_preserve_q14);
        assert!(
            crisis.horizons.acute_rupture_index_q14 > calm.horizons.acute_rupture_index_q14 + 1_000
        );
        assert!(crisis.survival_100y_interval_q14().0 < calm.survival_100y_interval_q14().0);

        // Phase 3: Active damper recovery (16 weeks).
        let mut rec_snap = None;
        for w in 17..=32u64 {
            let ts = 1_700_000_000 + w * 604_800;
            let d = dyn_eng.step(
                &seed,
                &HawkesInput {
                    shock_q14: [0; NUM_FIELDS],
                    damper_q14: [12_000; NUM_FIELDS],
                    timestamp_epoch: ts,
                },
            );
            let i = inf_eng.step_dynamics(&seed, &d, Q14_ONE_I16);
            rec_snap = Some(sec_eng.step(&seed, &d, &i));
        }
        let rec = rec_snap.unwrap();
        assert!(rec.smoothed_acute_rupture_q14 < crisis.smoothed_acute_rupture_q14);
        assert!(rec.survival_100y_interval_q14().0 > crisis.survival_100y_interval_q14().0);
    }

    #[test]
    fn test_secular_engine_starvation_tracking_and_hud_accessors() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(&seed);
        let mut sec_eng = SecularEngine::new();

        // 2 observed calm ticks.
        let mut last_obs = None;
        for w in 1..=2u64 {
            let ts = 1_700_000_000 + w * 604_800;
            let d = dyn_eng.step(&seed, &HawkesInput::zero(ts));
            let i = inf_eng.step_dynamics(&seed, &d, Q14_ONE_I16);
            last_obs = Some(sec_eng.step(&seed, &d, &i));
        }
        let obs = last_obs.unwrap();
        assert_eq!(obs.cumulative_starved_ticks, 0);

        // 3 starved blackout ticks (observation_confidence == 0).
        let mut last_stv = None;
        for w in 3..=5u64 {
            let ts = 1_700_000_000 + w * 604_800;
            let d = dyn_eng.step(&seed, &HawkesInput::zero(ts));
            let i = inf_eng.step_dynamics(&seed, &d, 0);
            last_stv = Some(sec_eng.step(&seed, &d, &i));
        }
        let stv = last_stv.unwrap();
        assert_eq!(stv.cumulative_starved_ticks, 3);
        assert!(stv.horizons.starved);
        assert!(stv.civilization.starved);

        // Verify HUD accessors & strict Law-1 invariants across all horizons.
        let (s_m, s_lo, s_hi) = stv.survival_100y_interval_q14();
        assert!(s_lo <= s_m && s_m <= s_hi && s_hi <= LAW1_MAX_PROB_Q14);
        assert!(stv.c_leo_50y_usd() > 50 && stv.c_leo_50y_usd() < 1_000);

        for h in 0..NUM_FORECAST_HORIZONS {
            let (m, lo, hi) = stv.horizon_rupture_interval_q14(h);
            assert!(lo <= m && m <= hi && hi <= LAW1_MAX_PROB_Q14);
            assert!(
                stv.horizons.planetary[h].dominant_rupture_std_q14
                    > obs.horizons.planetary[h].dominant_rupture_std_q14,
                "starvation must widen planetary forecast cone at horizon h={h}"
            );
        }
    }
}
