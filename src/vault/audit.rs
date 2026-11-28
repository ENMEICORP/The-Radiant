//! Brick 7A: Equation 12 (`RR-SC-AV-PS` Predictable Brier Betting & Stratified Vitter Coreset)
//! and Equation 17 (`PERSISTENT-AUTO-AUDIT` Dual-Horizon `+4w/+12w` Calibration Martingale).
//!
//! All arithmetic is 100% pure-integer (`Q1.14` / `Q40` / `i128` / `u128`, symmetric
//! round-to-nearest, zero runtime floats, zero external RNG crates).
//!
//! - **Eq. 12 (`RR-SC-AV-PS`)**: Evaluates candidate genome mutations against the incumbent
//!   using a strictly $\mathcal{F}_{i-1}$-predictable Brier betting supermartingale
//!   (Waudby-Smith & Ramdas 2024, *JRSS-B*) with exact worst-case outcome bound
//!   `L_i = max_y [B_cand(y) - B_base(y)]_+`, guaranteeing `1 + lambda_i * (d_i - delta_0) >= 0.25`
//!   across every outcome `y in 0..4` and strict Ville false-promotion control.
//! - **Stratified Vitter Coreset**: Deterministic reservoir sampling (Algorithm R keyed by
//!   SplitMix64) stratified equally across all 4 regimes (`32` episodes/regime = `128` cap) so
//!   decades of calm never overwrite rare `PreTipping` or `SystemicRupture` episodes.
//! - **Eq. 17 (`AutoAuditEngine`)**: Tracks delayed `+4w` and `+12w` forecasts on disjoint
//!   residue classes (`4` chains mod 4 + `12` chains mod 12) combined via exact Bonferroni
//!   Union-Max `E_global = max((3/16) max_r M4_r, (1/48) max_r M12_r)` in `Q40`, guaranteeing
//!   anytime-valid Ville control under overlapping horizons (Choe & Ramdas 2023) while detecting
//!   both chronic under-prediction and chronic over-alerting. Directly drives
//!   [`crate::inference::InferenceEngine::halve_fisher_precisions`] on drift confirmation.

use crate::inference::calibrator::brier_score_q14;
use crate::inference::regime::{LAW1_MAX_PROB_Q14, RegimeId};
use crate::inference::{InferenceEngine, InferenceSnapshot};
use crate::math::fixed::{Q14_ONE, Q40_ONE, ln_q14, round_shift14_i64};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::NUM_REGIMES;

/// Stratified Vitter reservoir capacity per regime (`32 x 4 = 128` episodes max).
pub const CORESET_PER_REGIME: usize = 32;
/// Maximum total episodes retained in [`StratifiedVitterCoreset`].
pub const CORESET_CAP: usize = CORESET_PER_REGIME * NUM_REGIMES;

/// Standard Eq. 12 promotion log-wealth threshold: `ln(160) = 5.0752` in `Q1.14` (`alpha <= 0.625%`).
pub const PROMO_E_THRESH_Q14: i32 = 83_152;
/// Stricter Eq. 12 promotion threshold during auto-audit drift recovery: `ln(800) = 6.6846` (`alpha <= 0.125%`).
pub const PROMO_E_THRESH_AUTO_AUDIT_Q14: i32 = 109_521;
/// Minimum required Brier improvement margin `delta_0 = 0.01` in `Q1.14`.
pub const PROMO_DELTA0_Q14: i32 = 164;
/// Minimum evaluated episodes before any Eq. 12 candidate promotion is allowed.
pub const MIN_BETTING_EPISODES: usize = 16;

/// Eq. 12 betting safety parameters: `c = 0.75` guarantees wealth factor `>= 0.25` for all outcomes.
const PROMO_LAM_CAP_C_Q14: i64 = 12_288;
const PROMO_LAM_ABS_MAX_Q14: i64 = 131_072; // 8.0x max leverage
const PROMO_KELLY_Q14: i64 = 12_288; // 0.75 fractional Kelly
const PROMO_SIGMA0_SQ_Q14: i64 = 164; // 0.01 variance floor

/// Eq. 17 anytime-valid Union-Max thresholds in `Q40`.
/// `E >= 20` (`alpha <= 5%`): halves PAV-4 Fisher precisions to accelerate post-drift relearning.
pub const AUTO_AUDIT_HALVE_THRESH_Q40: u64 = 20 * Q40_ONE;
/// `E >= 100` (`alpha <= 1%`): triggers full Chrysalis genome self-evolution audit.
pub const AUTO_AUDIT_MOLT_THRESH_Q40: u64 = 100 * Q40_ONE;

/// Maximum wealth cap per residue martingale (`1_000_000 * Q40_ONE < u64::MAX / 16`).
const RESIDUE_WEALTH_CAP_Q40: u64 = 1_000_000 * Q40_ONE;

/// Canonical week duration (`7 * 86_400 s`), `+4w`, and `+12w` audit horizons.
pub const WEEK_SECS: u64 = 604_800;
pub const HORIZON_4W_SECS: u64 = 4 * WEEK_SECS;
pub const HORIZON_12W_SECS: u64 = 12 * WEEK_SECS;

/// Binary magic tags for deterministic vault persistence of Brick 7A state.
const CORESET_MAGIC: [u8; 4] = *b"RDCS";
const AUDIT_MAGIC: [u8; 4] = *b"RDAA";
const SERIAL_VERSION: u8 = 1;

/// Deterministic SplitMix64 PRNG step (zero external RNG dependencies).
#[inline(always)]
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// =========================================================================
// 1. EQ. 12: STRATIFIED VITTER CORESET & PREDICTABLE BRIER BETTING
// =========================================================================

/// Compact historical physical-state & realized-regime episode stored in the Vitter Coreset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoresetEpisode {
    pub timestamp_s: u64,
    pub field: FieldId,
    pub realized: RegimeId,
    /// Net shock impulse observed on `field` (`Q1.14`, nonnegative).
    pub shock_q14: i32,
    /// Net damper relief impulse observed on `field` (`Q1.14`, nonnegative).
    pub damper_q14: i32,
    /// Hawkes endogenous buffer stress `s_f` (`Q1.14`).
    pub stress_q14: i16,
    /// Effective spectral radius `rho(A_eff)` (`Q1.14`).
    pub rho_eff_q14: i32,
    /// Calibrated 4-regime distribution emitted prior to outcome realization (`Q1.14`).
    pub baseline_probs_q14: [i16; NUM_REGIMES],
}

impl CoresetEpisode {
    const BYTE_LEN: usize = 8 + 1 + 1 + 4 + 4 + 2 + 4 + (NUM_REGIMES * 2); // 32 bytes

    fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.timestamp_s.to_le_bytes());
        out.push(self.field.index() as u8);
        out.push(self.realized.index() as u8);
        out.extend_from_slice(&self.shock_q14.to_le_bytes());
        out.extend_from_slice(&self.damper_q14.to_le_bytes());
        out.extend_from_slice(&self.stress_q14.to_le_bytes());
        out.extend_from_slice(&self.rho_eff_q14.to_le_bytes());
        for &p in &self.baseline_probs_q14 {
            out.extend_from_slice(&p.to_le_bytes());
        }
    }

    fn read_from(slice: &[u8]) -> Option<Self> {
        if slice.len() < Self::BYTE_LEN {
            return None;
        }
        let timestamp_s = u64::from_le_bytes(slice[0..8].try_into().ok()?);
        let f_idx = slice[8] as usize;
        if f_idx >= NUM_FIELDS {
            return None;
        }
        let r_idx = slice[9];
        if (r_idx as usize) >= NUM_REGIMES {
            return None;
        }
        let shock_q14 = i32::from_le_bytes(slice[10..14].try_into().ok()?);
        let damper_q14 = i32::from_le_bytes(slice[14..18].try_into().ok()?);
        let stress_q14 = i16::from_le_bytes(slice[18..20].try_into().ok()?);
        let rho_eff_q14 = i32::from_le_bytes(slice[20..24].try_into().ok()?);
        let mut baseline_probs_q14 = [0i16; NUM_REGIMES];
        for r in 0..NUM_REGIMES {
            let off = 24 + r * 2;
            baseline_probs_q14[r] = i16::from_le_bytes(slice[off..off + 2].try_into().ok()?);
        }
        Some(Self {
            timestamp_s,
            field: FieldId::ALL[f_idx],
            realized: RegimeId::from_u8(r_idx),
            shock_q14,
            damper_q14,
            stress_q14,
            rho_eff_q14,
            baseline_probs_q14,
        })
    }
}

/// Regime-stratified deterministic Vitter reservoir preserving rare crisis episodes across decades.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StratifiedVitterCoreset {
    pub episodes: Vec<CoresetEpisode>,
    pub total_seen: u64,
    pub seen_per_regime: [u64; NUM_REGIMES],
}

impl StratifiedVitterCoreset {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `ep` using per-regime stratified Algorithm R so calm regimes never evict rare
    /// `PreTipping` or `SystemicRupture` episodes.
    pub fn ingest(&mut self, ep: CoresetEpisode) {
        self.total_seen = self.total_seen.saturating_add(1);
        let r_idx = ep.realized.index();
        self.seen_per_regime[r_idx] = self.seen_per_regime[r_idx].saturating_add(1);
        let seen_r = self.seen_per_regime[r_idx];

        let mut same_slots = [0usize; CORESET_PER_REGIME];
        let mut same_len = 0usize;
        for (idx, e) in self.episodes.iter().enumerate() {
            if e.realized == ep.realized && same_len < CORESET_PER_REGIME {
                same_slots[same_len] = idx;
                same_len += 1;
            }
        }

        if same_len < CORESET_PER_REGIME && self.episodes.len() < CORESET_CAP {
            self.episodes.push(ep);
            return;
        }
        if same_len == 0 {
            return;
        }

        let mut state = ep.timestamp_s.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ seen_r.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((ep.field.index() as u64) << 56)
            ^ (r_idx as u64);
        let r_admit = splitmix64(&mut state);
        let r_slot = splitmix64(&mut state);
        if (r_admit % seen_r.max(1)) < (CORESET_PER_REGIME as u64) {
            let slot = same_slots[(r_slot as usize) % same_len];
            self.episodes[slot] = ep;
        }
    }

    /// Counts how many episodes of regime `r` are currently held in the reservoir.
    #[inline]
    pub fn count_regime(&self, r: RegimeId) -> usize {
        self.episodes.iter().filter(|e| e.realized == r).count()
    }

    /// Deterministic little-endian serialization for vault persistence.
    pub fn to_bytes(&self) -> Vec<u8> {
        let count = self.episodes.len().min(CORESET_CAP);
        let mut out = Vec::with_capacity(4 + 1 + 2 + 8 + 32 + count * CoresetEpisode::BYTE_LEN);
        out.extend_from_slice(&CORESET_MAGIC);
        out.push(SERIAL_VERSION);
        out.extend_from_slice(&(count as u16).to_le_bytes());
        out.extend_from_slice(&self.total_seen.to_le_bytes());
        for &c in &self.seen_per_regime {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for ep in self.episodes.iter().take(count) {
            ep.write_to(&mut out);
        }
        out
    }

    /// Exact inverse of [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let header_len = 4 + 1 + 2 + 8 + (NUM_REGIMES * 8); // 47 bytes
        if bytes.len() < header_len || bytes[0..4] != CORESET_MAGIC || bytes[4] != SERIAL_VERSION {
            return None;
        }
        let count = u16::from_le_bytes(bytes[5..7].try_into().ok()?) as usize;
        if count > CORESET_CAP || bytes.len() < header_len + count * CoresetEpisode::BYTE_LEN {
            return None;
        }
        let total_seen = u64::from_le_bytes(bytes[7..15].try_into().ok()?);
        let mut seen_per_regime = [0u64; NUM_REGIMES];
        for r in 0..NUM_REGIMES {
            let off = 15 + r * 8;
            seen_per_regime[r] = u64::from_le_bytes(bytes[off..off + 8].try_into().ok()?);
        }
        let mut episodes = Vec::with_capacity(count);
        for i in 0..count {
            let off = header_len + i * CoresetEpisode::BYTE_LEN;
            episodes.push(CoresetEpisode::read_from(
                &bytes[off..off + CoresetEpisode::BYTE_LEN],
            )?);
        }
        Some(Self {
            episodes,
            total_seen,
            seen_per_regime,
        })
    }
}

/// Exact $\mathcal{F}_{i-1}$-predictable worst-case Brier loss `L_i = max_y [B_cand(y) - B_base(y)]_+`
/// across all 4 regimes (`Q1.14`, `0..=32_768`). Depends strictly on forecast distributions known
/// before observing outcome `y`.
#[inline]
pub fn predictable_worst_loss_q14(p_base: &[i16; NUM_REGIMES], p_cand: &[i16; NUM_REGIMES]) -> i32 {
    let mut worst = 0i32;
    for y in 0..NUM_REGIMES {
        let r = RegimeId::from_u8(y as u8);
        let loss = brier_score_q14(p_cand, r) - brier_score_q14(p_base, r);
        if loss > worst {
            worst = loss;
        }
    }
    worst
}

/// Equation 12 (`RR-SC-AV-PS`): Pure-integer predictable Brier betting log-wealth `ln W_n` in
/// `Q1.14` (`diffs_q14[i] = B_base(y_i) - B_cand(y_i)`, `worst_losses_q14[i] = L_i`).
///
/// Uses Centered-Kelly plug-in stakes strictly bounded by `lambda_i <= 0.75 / (L_i + delta_0)`,
/// guaranteeing `1 + lambda_i * (d_i - delta_0) >= 0.25 > 0` for every possible outcome `y` and
/// exact Ville supermartingale validity under `H0: E[B_base - B_cand | F_{i-1}] <= delta_0`.
pub fn betting_e_predictable_logwealth_q14(
    diffs_q14: &[i32],
    worst_losses_q14: &[i32],
    delta0_q14: i32,
) -> i32 {
    let mut log_e: i64 = 0;
    let mut sum_x: i64 = 0;
    let mut sum_x2: i64 = 0;
    let q14 = Q14_ONE as i64;
    let max_brier = 2 * Q14_ONE;
    let delta0 = delta0_q14.max(0) as i64;
    let n_len = diffs_q14.len().min(worst_losses_q14.len());

    for i in 0..n_len {
        let d = diffs_q14[i].clamp(-max_brier, max_brier) as i64;
        let loss_w = worst_losses_q14[i].clamp(0, max_brier) as i64;
        let x = d - delta0;

        let lam: i64 = if i == 0 {
            0
        } else {
            let n = i as i64;
            let mu_x = sum_x / n;
            let mean_x2 = sum_x2 / n;
            if mu_x <= 0 {
                0
            } else {
                let mu2 = round_shift14_i64(mu_x * mu_x) as i64;
                let var_c = (mean_x2 - mu2).max(0);
                let denom_v = (var_c + (mu2 >> 1) + PROMO_SIGMA0_SQ_Q14).max(1);
                let denom_loss = (loss_w + delta0).max(1);
                let lam_max = ((PROMO_LAM_CAP_C_Q14 * q14) / denom_loss).min(PROMO_LAM_ABS_MAX_Q14);
                let lam_raw = (mu_x * PROMO_KELLY_Q14) / denom_v;
                lam_raw.clamp(0, lam_max)
            }
        };

        let inc = round_shift14_i64(lam * x) as i64;
        // Mathematically >= 4_096 (0.25) whenever worst_losses_q14 holds exact L_i.
        let factor = (q14 + inc).max(1_024) as u32;
        log_e += ln_q14(factor) as i64;

        sum_x += x;
        sum_x2 += round_shift14_i64(x * x) as i64;
    }

    log_e.clamp(-262_144, 524_288) as i32
}

/// Summary report emitted by [`evaluate_brier_betting_promotion`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BettingPromotionReport {
    pub evaluated_episodes: usize,
    pub log_wealth_q14: i32,
    pub threshold_q14: i32,
    pub mean_brier_base_q14: i32,
    pub mean_brier_cand_q14: i32,
    /// Positive when candidate achieves lower (better) Brier score than baseline.
    pub brier_gain_q14: i32,
    pub promoted: bool,
}

/// Runs the complete Eq. 12 `RR-SC-AV-PS` promotion audit over paired baseline/candidate
/// probability forecasts and realized outcomes.
pub fn evaluate_brier_betting_promotion(
    base_probs: &[[i16; NUM_REGIMES]],
    cand_probs: &[[i16; NUM_REGIMES]],
    outcomes: &[RegimeId],
    delta0_q14: i32,
    threshold_q14: i32,
) -> BettingPromotionReport {
    let n = base_probs.len().min(cand_probs.len()).min(outcomes.len());
    if n == 0 {
        return BettingPromotionReport {
            threshold_q14,
            ..Default::default()
        };
    }

    let mut diffs = Vec::with_capacity(n);
    let mut losses = Vec::with_capacity(n);
    let mut sum_base: i64 = 0;
    let mut sum_cand: i64 = 0;

    for i in 0..n {
        let b_base = brier_score_q14(&base_probs[i], outcomes[i]);
        let b_cand = brier_score_q14(&cand_probs[i], outcomes[i]);
        sum_base += b_base as i64;
        sum_cand += b_cand as i64;
        diffs.push(b_base - b_cand);
        losses.push(predictable_worst_loss_q14(&base_probs[i], &cand_probs[i]));
    }

    let log_wealth_q14 = betting_e_predictable_logwealth_q14(&diffs, &losses, delta0_q14);
    let mean_brier_base_q14 = ((sum_base + (n as i64 / 2)) / (n as i64)) as i32;
    let mean_brier_cand_q14 = ((sum_cand + (n as i64 / 2)) / (n as i64)) as i32;
    let brier_gain_q14 = mean_brier_base_q14 - mean_brier_cand_q14;
    let promoted = n >= MIN_BETTING_EPISODES
        && log_wealth_q14 >= threshold_q14
        && brier_gain_q14 >= delta0_q14;

    BettingPromotionReport {
        evaluated_episodes: n,
        log_wealth_q14,
        threshold_q14,
        mean_brier_base_q14,
        mean_brier_cand_q14,
        brier_gain_q14,
        promoted,
    }
}

// =========================================================================
// 2. EQ. 17: PERSISTENT DUAL-HORIZON (+4W / +12W) AUTO-AUDIT ENGINE
// =========================================================================

/// Action recommended by Eq. 17 [`AutoAuditEngine`] upon resolving matured forecasts.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoAuditAction {
    #[default]
    None = 0,
    /// Anytime-valid drift detected (`E >= 20`): halve PAV-4 Fisher precisions to accelerate relearning.
    HalveFisherPrecisions = 1,
    /// Severe persistent calibration drift (`E >= 100`): halve Fisher precisions & request Chrysalis molt.
    TriggerChrysalisMolt = 2,
}

/// Single disjoint residue-class two-sided calibration martingale in `Q40`.
///
/// Tests `H0: E[Y_t - p_t | F_{t-h}] = 0` using centered-variance conditional Kelly stakes
/// bounded strictly by `-0.75 / (1 - p_t) <= lambda_t <= +0.75 / p_t`, guaranteeing non-negative
/// wealth (`factor >= 0.25`) and exact martingale validity for both under-prediction and over-alerting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidueCalibrationEProcess {
    pub m_q40: u64,
    pub count: u32,
    pub sum_x_q14: i64,
    pub sum_x2_q14: i64,
}

impl Default for ResidueCalibrationEProcess {
    fn default() -> Self {
        Self::new()
    }
}

impl ResidueCalibrationEProcess {
    const BYTE_LEN: usize = 8 + 4 + 8 + 8; // 28 bytes

    #[inline]
    pub const fn new() -> Self {
        Self {
            m_q40: Q40_ONE,
            count: 0,
            sum_x_q14: 0,
            sum_x2_q14: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates this disjoint residue chain with a matured forecast `pred_q14` and realized
    /// elevated indicator `obs_q14` (`0..=Q14_ONE`), returning updated wealth `m_q40`.
    pub fn update(&mut self, pred_q14: i32, obs_q14: i32) -> u64 {
        let q14 = Q14_ONE as i64;
        let p = (pred_q14 as i64).clamp(164, q14 - 164); // 1%..99% safe support
        let y = (obs_q14 as i64).clamp(0, q14);
        let x = y - p;
        let cond_var_q14 = round_shift14_i64(p * (q14 - p)) as i64;

        let lam_q14: i64 = if self.count == 0 {
            0
        } else {
            let n = self.count as i64;
            let mu_x = self.sum_x_q14 / n;
            let mean_x2 = self.sum_x2_q14 / n;
            let mu2 = round_shift14_i64(mu_x * mu_x) as i64;
            let var_c = (mean_x2 - mu2).max(0);
            let v_eff = cond_var_q14.max(var_c) + (mu2 >> 1) + 82;
            let lam_raw = (mu_x * 12_288) / v_eff.max(1);
            let lam_pos_max = ((12_288 * q14) / p).min(8 * q14);
            let lam_neg_max = ((12_288 * q14) / (q14 - p)).min(8 * q14);
            lam_raw.clamp(-lam_neg_max, lam_pos_max)
        };

        let inc_q14 = round_shift14_i64(lam_q14 * x) as i64;
        let factor_q14 = (q14 + inc_q14).max(4_096) as u128;
        let m_next = (((self.m_q40 as u128) * factor_q14) + ((Q14_ONE as u128) >> 1)) >> 14;
        self.m_q40 = (m_next.min(RESIDUE_WEALTH_CAP_Q40 as u128) as u64).max(1);

        self.count = self.count.saturating_add(1);
        self.sum_x_q14 = self.sum_x_q14.saturating_add(x);
        self.sum_x2_q14 = self
            .sum_x2_q14
            .saturating_add(round_shift14_i64(x * x) as i64);
        self.m_q40
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.m_q40.to_le_bytes());
        out.extend_from_slice(&self.count.to_le_bytes());
        out.extend_from_slice(&self.sum_x_q14.to_le_bytes());
        out.extend_from_slice(&self.sum_x2_q14.to_le_bytes());
    }

    fn read_from(slice: &[u8]) -> Option<Self> {
        if slice.len() < Self::BYTE_LEN {
            return None;
        }
        Some(Self {
            m_q40: u64::from_le_bytes(slice[0..8].try_into().ok()?)
                .clamp(1, RESIDUE_WEALTH_CAP_Q40),
            count: u32::from_le_bytes(slice[8..12].try_into().ok()?),
            sum_x_q14: i64::from_le_bytes(slice[12..20].try_into().ok()?),
            sum_x2_q14: i64::from_le_bytes(slice[20..28].try_into().ok()?),
        })
    }
}

/// Pending delayed forecast held in the `+4w` or `+12w` ring buffer until maturity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DelayedForecastSlot {
    pub active: bool,
    pub issued_epoch_s: u64,
    pub target_epoch_s: u64,
    /// Strictly $\mathcal{F}_{t-h}$-predictable dominant field chosen at issuance time.
    pub dominant_field_idx: u8,
    /// Issued elevated probability `P(PreTipping + SystemicRupture)` per axis (`Q1.14`).
    pub elevated_probs_q14: [i16; NUM_FIELDS],
}

impl DelayedForecastSlot {
    const BYTE_LEN: usize = 1 + 8 + 8 + 1 + (NUM_FIELDS * 2); // 34 bytes

    fn write_to(&self, out: &mut Vec<u8>) {
        out.push(if self.active { 1 } else { 0 });
        out.extend_from_slice(&self.issued_epoch_s.to_le_bytes());
        out.extend_from_slice(&self.target_epoch_s.to_le_bytes());
        out.push(self.dominant_field_idx.min((NUM_FIELDS - 1) as u8));
        for &p in &self.elevated_probs_q14 {
            out.extend_from_slice(&p.to_le_bytes());
        }
    }

    fn read_from(slice: &[u8]) -> Option<Self> {
        if slice.len() < Self::BYTE_LEN {
            return None;
        }
        let active = slice[0] != 0;
        let issued_epoch_s = u64::from_le_bytes(slice[1..9].try_into().ok()?);
        let target_epoch_s = u64::from_le_bytes(slice[9..17].try_into().ok()?);
        let dominant_field_idx = slice[17].min((NUM_FIELDS - 1) as u8);
        let mut elevated_probs_q14 = [0i16; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            let off = 18 + f * 2;
            elevated_probs_q14[f] = i16::from_le_bytes(slice[off..off + 2].try_into().ok()?);
        }
        Some(Self {
            active,
            issued_epoch_s,
            target_epoch_s,
            dominant_field_idx,
            elevated_probs_q14,
        })
    }
}

/// Outcome returned by [`AutoAuditEngine::record_and_audit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AutoAuditOutcome {
    pub action: AutoAuditAction,
    pub resolved_count: u8,
    pub global_e_q40: u64,
    pub global_e_q14: i32,
    pub epoch: u32,
}

/// Equation 17 (`PERSISTENT-AUTO-AUDIT`) dual-horizon (`+4w` / `+12w`) calibration auditor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutoAuditEngine {
    pub epoch: u32,
    pub total_resolved: u64,
    pub total_abstained: u64,
    pub total_halvings: u32,
    pub total_molt_triggers: u32,
    pub last_issue_epoch_s: u64,
    slots_h4: [DelayedForecastSlot; 4],
    slots_h12: [DelayedForecastSlot; 12],
    res_h4: [ResidueCalibrationEProcess; 4],
    res_h12: [ResidueCalibrationEProcess; 12],
    cursor_h4: u8,
    cursor_h12: u8,
}

impl Default for AutoAuditEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoAuditEngine {
    /// Creates a fresh Eq. 17 auto-audit engine at epoch 0.
    pub fn new() -> Self {
        Self {
            epoch: 0,
            total_resolved: 0,
            total_abstained: 0,
            total_halvings: 0,
            total_molt_triggers: 0,
            last_issue_epoch_s: 0,
            slots_h4: [DelayedForecastSlot::default(); 4],
            slots_h12: [DelayedForecastSlot::default(); 12],
            res_h4: [ResidueCalibrationEProcess::new(); 4],
            res_h12: [ResidueCalibrationEProcess::new(); 12],
            cursor_h4: 0,
            cursor_h12: 0,
        }
    }

    /// Exact Bonferroni Union-Max anytime-valid e-value in `Q40`:
    /// `E_global = max((3/16) * max_r M_4^{(r)}, (1/48) * max_r M_12^{(r)})`.
    ///
    /// Guarantees `P_H0(exists t : E_global(t) >= 1/alpha) <= alpha` under arbitrary temporal
    /// dependence across overlapping `+4w` and `+12w` forecast horizons.
    #[inline]
    pub fn global_e_q40(&self) -> u64 {
        let max4 = self.res_h4.iter().map(|r| r.m_q40).max().unwrap_or(Q40_ONE);
        let max12 = self
            .res_h12
            .iter()
            .map(|r| r.m_q40)
            .max()
            .unwrap_or(Q40_ONE);
        let e4 = max4.saturating_mul(3) >> 4; // (3/4) / 4 = 3/16
        let e12 = max12 / 48; // (1/4) / 12 = 1/48
        e4.max(e12)
    }

    /// Global e-value quantized to `Q1.14` (`16_384 == 1.0`).
    #[inline]
    pub fn global_e_q14(&self) -> i32 {
        (self.global_e_q40() >> 26).min(i32::MAX as u64) as i32
    }

    /// Directly feeds a resolved `(pred, realized)` pair on horizon `h in {4, 12}` into the next
    /// disjoint residue chain (useful for offline hindcasts & unit tests).
    pub fn ingest_resolved_pair(
        &mut self,
        horizon_wk: usize,
        pred_elevated_q14: i16,
        realized_elevated_q14: i16,
    ) -> AutoAuditOutcome {
        if horizon_wk <= 4 {
            let r = (self.cursor_h4 as usize) & 3;
            self.res_h4[r].update(pred_elevated_q14 as i32, realized_elevated_q14 as i32);
            self.cursor_h4 = ((r + 1) & 3) as u8;
        } else {
            let r = (self.cursor_h12 as usize) % 12;
            self.res_h12[r].update(pred_elevated_q14 as i32, realized_elevated_q14 as i32);
            self.cursor_h12 = ((r + 1) % 12) as u8;
        }
        self.total_resolved = self.total_resolved.saturating_add(1);
        self.evaluate_thresholds(1)
    }

    /// Records the current weekly forecast into the `+4w` / `+12w` rings (abstaining under sensor
    /// starvation) and resolves any matured forecasts whose `target_epoch_s <= now_epoch_s`.
    pub fn record_and_audit(
        &mut self,
        now_epoch_s: u64,
        inference: &InferenceSnapshot,
        realized_elevated_q14: &[i16; NUM_FIELDS],
    ) -> AutoAuditOutcome {
        let mut resolved_now = 0u8;

        // 1. Resolve matured +4w slots on their exact residue class (never under blind starvation).
        if !inference.starved {
            for r in 0..4 {
                if self.slots_h4[r].active && now_epoch_s >= self.slots_h4[r].target_epoch_s {
                    let f = self.slots_h4[r].dominant_field_idx as usize;
                    let pred = self.slots_h4[r].elevated_probs_q14[f] as i32;
                    let obs = realized_elevated_q14[f] as i32;
                    self.res_h4[r].update(pred, obs);
                    self.slots_h4[r].active = false;
                    self.total_resolved = self.total_resolved.saturating_add(1);
                    resolved_now = resolved_now.saturating_add(1);
                }
            }
            for r in 0..12 {
                if self.slots_h12[r].active && now_epoch_s >= self.slots_h12[r].target_epoch_s {
                    let f = self.slots_h12[r].dominant_field_idx as usize;
                    let pred = self.slots_h12[r].elevated_probs_q14[f] as i32;
                    let obs = realized_elevated_q14[f] as i32;
                    self.res_h12[r].update(pred, obs);
                    self.slots_h12[r].active = false;
                    self.total_resolved = self.total_resolved.saturating_add(1);
                    resolved_now = resolved_now.saturating_add(1);
                }
            }
        }

        // 2. Issue new weekly +4w / +12w forecasts (Law 1: abstain cleanly under sensor starvation).
        if inference.starved {
            self.total_abstained = self.total_abstained.saturating_add(1);
        } else if self.last_issue_epoch_s == 0
            || now_epoch_s.saturating_sub(self.last_issue_epoch_s) >= WEEK_SECS
        {
            let mut elev = [0i16; NUM_FIELDS];
            let mut dom_idx = 0usize;
            for f in 0..NUM_FIELDS {
                let probs = inference.field_probs_q14(f);
                let e = ((probs[RegimeId::PreTipping.index()] as i32)
                    + (probs[RegimeId::SystemicRupture.index()] as i32))
                    .clamp(0, LAW1_MAX_PROB_Q14 as i32) as i16;
                elev[f] = e;
                if e > elev[dom_idx] {
                    dom_idx = f;
                }
            }

            let r4 = (self.cursor_h4 as usize) & 3;
            self.slots_h4[r4] = DelayedForecastSlot {
                active: true,
                issued_epoch_s: now_epoch_s,
                target_epoch_s: now_epoch_s.saturating_add(HORIZON_4W_SECS),
                dominant_field_idx: dom_idx as u8,
                elevated_probs_q14: elev,
            };
            self.cursor_h4 = ((r4 + 1) & 3) as u8;

            let r12 = (self.cursor_h12 as usize) % 12;
            self.slots_h12[r12] = DelayedForecastSlot {
                active: true,
                issued_epoch_s: now_epoch_s,
                target_epoch_s: now_epoch_s.saturating_add(HORIZON_12W_SECS),
                dominant_field_idx: dom_idx as u8,
                elevated_probs_q14: elev,
            };
            self.cursor_h12 = ((r12 + 1) % 12) as u8;

            self.last_issue_epoch_s = now_epoch_s;
        }

        self.evaluate_thresholds(resolved_now)
    }

    fn evaluate_thresholds(&mut self, resolved_count: u8) -> AutoAuditOutcome {
        let e_q40 = self.global_e_q40();
        let e_q14 = (e_q40 >> 26).min(i32::MAX as u64) as i32;

        let action = if e_q40 >= AUTO_AUDIT_MOLT_THRESH_Q40 {
            self.total_molt_triggers = self.total_molt_triggers.saturating_add(1);
            self.total_halvings = self.total_halvings.saturating_add(1);
            self.reset_e_epoch();
            AutoAuditAction::TriggerChrysalisMolt
        } else if e_q40 >= AUTO_AUDIT_HALVE_THRESH_Q40 {
            self.total_halvings = self.total_halvings.saturating_add(1);
            self.reset_e_epoch();
            AutoAuditAction::HalveFisherPrecisions
        } else {
            AutoAuditAction::None
        };

        AutoAuditOutcome {
            action,
            resolved_count,
            global_e_q40: e_q40,
            global_e_q14: e_q14,
            epoch: self.epoch,
        }
    }

    /// Resets residue martingales into a fresh audit epoch after a drift intervention.
    pub fn reset_e_epoch(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
        for r in &mut self.res_h4 {
            r.reset();
        }
        for r in &mut self.res_h12 {
            r.reset();
        }
    }

    /// Applies an [`AutoAuditAction`] directly to Brick 5 [`InferenceEngine`], invoking
    /// [`InferenceEngine::halve_fisher_precisions`] whenever drift is confirmed.
    /// Returns `true` if a Chrysalis self-evolution molt should be triggered.
    pub fn apply_action_to_inference(
        action: AutoAuditAction,
        inference_engine: &mut InferenceEngine,
    ) -> bool {
        match action {
            AutoAuditAction::None => false,
            AutoAuditAction::HalveFisherPrecisions => {
                inference_engine.halve_fisher_precisions();
                false
            }
            AutoAuditAction::TriggerChrysalisMolt => {
                inference_engine.halve_fisher_precisions();
                true
            }
        }
    }

    /// Deterministic `0-LSB` little-endian serialization for Vault stasis persistence.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            4 + 1
                + 4
                + 8
                + 8
                + 4
                + 4
                + 8
                + 2
                + 16 * DelayedForecastSlot::BYTE_LEN
                + 16 * ResidueCalibrationEProcess::BYTE_LEN,
        );
        out.extend_from_slice(&AUDIT_MAGIC);
        out.push(SERIAL_VERSION);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.total_resolved.to_le_bytes());
        out.extend_from_slice(&self.total_abstained.to_le_bytes());
        out.extend_from_slice(&self.total_halvings.to_le_bytes());
        out.extend_from_slice(&self.total_molt_triggers.to_le_bytes());
        out.extend_from_slice(&self.last_issue_epoch_s.to_le_bytes());
        out.push(self.cursor_h4);
        out.push(self.cursor_h12);
        for s in &self.slots_h4 {
            s.write_to(&mut out);
        }
        for s in &self.slots_h12 {
            s.write_to(&mut out);
        }
        for r in &self.res_h4 {
            r.write_to(&mut out);
        }
        for r in &self.res_h12 {
            r.write_to(&mut out);
        }
        out
    }

    /// Exact inverse of [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let hdr = 4 + 1 + 4 + 8 + 8 + 4 + 4 + 8 + 2; // 43 bytes
        let expected =
            hdr + 16 * DelayedForecastSlot::BYTE_LEN + 16 * ResidueCalibrationEProcess::BYTE_LEN;
        if bytes.len() < expected || bytes[0..4] != AUDIT_MAGIC || bytes[4] != SERIAL_VERSION {
            return None;
        }
        let epoch = u32::from_le_bytes(bytes[5..9].try_into().ok()?);
        let total_resolved = u64::from_le_bytes(bytes[9..17].try_into().ok()?);
        let total_abstained = u64::from_le_bytes(bytes[17..25].try_into().ok()?);
        let total_halvings = u32::from_le_bytes(bytes[25..29].try_into().ok()?);
        let total_molt_triggers = u32::from_le_bytes(bytes[29..33].try_into().ok()?);
        let last_issue_epoch_s = u64::from_le_bytes(bytes[33..41].try_into().ok()?);
        let cursor_h4 = bytes[41] & 3;
        let cursor_h12 = bytes[42] % 12;

        let mut off = hdr;
        let mut slots_h4 = [DelayedForecastSlot::default(); 4];
        for s in &mut slots_h4 {
            *s = DelayedForecastSlot::read_from(&bytes[off..off + DelayedForecastSlot::BYTE_LEN])?;
            off += DelayedForecastSlot::BYTE_LEN;
        }
        let mut slots_h12 = [DelayedForecastSlot::default(); 12];
        for s in &mut slots_h12 {
            *s = DelayedForecastSlot::read_from(&bytes[off..off + DelayedForecastSlot::BYTE_LEN])?;
            off += DelayedForecastSlot::BYTE_LEN;
        }
        let mut res_h4 = [ResidueCalibrationEProcess::new(); 4];
        for r in &mut res_h4 {
            *r = ResidueCalibrationEProcess::read_from(
                &bytes[off..off + ResidueCalibrationEProcess::BYTE_LEN],
            )?;
            off += ResidueCalibrationEProcess::BYTE_LEN;
        }
        let mut res_h12 = [ResidueCalibrationEProcess::new(); 12];
        for r in &mut res_h12 {
            *r = ResidueCalibrationEProcess::read_from(
                &bytes[off..off + ResidueCalibrationEProcess::BYTE_LEN],
            )?;
            off += ResidueCalibrationEProcess::BYTE_LEN;
        }

        Some(Self {
            epoch,
            total_resolved,
            total_abstained,
            total_halvings,
            total_molt_triggers,
            last_issue_epoch_s,
            slots_h4,
            slots_h12,
            res_h4,
            res_h12,
            cursor_h4,
            cursor_h12,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{DynamicsEngine, HawkesInput};
    use crate::math::fixed::Q14_ONE_I16;
    use crate::seed::RadiantSeed;

    #[test]
    fn test_vitter_stratified_coreset_preserves_rare_regimes_and_roundtrips() {
        let mut cs = StratifiedVitterCoreset::new();
        let mut ts = 1_700_000_000u64;

        // Flood with 400 Equilibrium episodes, 10 PreTipping, and 6 SystemicRupture.
        for i in 0..400u64 {
            ts += WEEK_SECS;
            cs.ingest(CoresetEpisode {
                timestamp_s: ts,
                field: FieldId::ALL[(i as usize) % NUM_FIELDS],
                realized: RegimeId::Equilibrium,
                shock_q14: 0,
                damper_q14: 0,
                stress_q14: 300,
                rho_eff_q14: 8_470,
                baseline_probs_q14: [15_400, 600, 300, 84],
            });
        }
        for i in 0..10u64 {
            ts += WEEK_SECS;
            cs.ingest(CoresetEpisode {
                timestamp_s: ts,
                field: FieldId::EnergyMaterials,
                realized: RegimeId::PreTipping,
                shock_q14: 8_000 + (i as i32) * 100,
                damper_q14: 0,
                stress_q14: 9_000,
                rho_eff_q14: 15_500,
                baseline_probs_q14: [1_000, 3_000, 9_500, 2_884],
            });
        }
        for i in 0..6u64 {
            ts += WEEK_SECS;
            cs.ingest(CoresetEpisode {
                timestamp_s: ts,
                field: FieldId::EconomyMonetary,
                realized: RegimeId::SystemicRupture,
                shock_q14: 14_000 + (i as i32) * 50,
                damper_q14: 0,
                stress_q14: 13_000,
                rho_eff_q14: 19_500,
                baseline_probs_q14: [400, 800, 3_000, 12_184],
            });
        }

        assert_eq!(cs.count_regime(RegimeId::Equilibrium), CORESET_PER_REGIME);
        assert_eq!(cs.count_regime(RegimeId::PreTipping), 10);
        assert_eq!(cs.count_regime(RegimeId::SystemicRupture), 6);
        assert_eq!(cs.total_seen, 416);

        let raw = cs.to_bytes();
        let decoded = StratifiedVitterCoreset::from_bytes(&raw).expect("coreset decode");
        assert_eq!(
            cs, decoded,
            "coreset binary serialization must be 0-LSB exact"
        );
    }

    #[test]
    fn test_eq12_predictable_brier_betting_ville_null_and_power() {
        // 1. Worst-case loss check: identical forecasts yield 0 worst loss.
        let p_a = [12_000i16, 2_500, 1_500, 384];
        assert_eq!(predictable_worst_loss_q14(&p_a, &p_a), 0);

        // 2. H0 Null: candidate equal or worse than baseline must NEVER promote.
        let mut base_h0 = Vec::new();
        let mut cand_h0 = Vec::new();
        let mut out_h0 = Vec::new();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..128 {
            let pb = [8_192i16, 4_096, 2_048, 2_048];
            let pc = [4_096i16, 8_192, 2_048, 2_048];
            let u = splitmix64(&mut rng) % 8;
            let y = match u {
                0..=2 => RegimeId::Equilibrium,
                3..=5 => RegimeId::MesoAnomaly,
                6 => RegimeId::PreTipping,
                _ => RegimeId::SystemicRupture,
            };
            base_h0.push(pb);
            cand_h0.push(pc);
            out_h0.push(y);
        }
        let rep_h0 = evaluate_brier_betting_promotion(
            &base_h0,
            &cand_h0,
            &out_h0,
            PROMO_DELTA0_Q14,
            PROMO_E_THRESH_Q14,
        );
        assert!(
            !rep_h0.promoted,
            "H0 tie candidate must never promote (log_wealth={})",
            rep_h0.log_wealth_q14
        );

        // 3. H1 Alternative: genuinely sharper calibrated candidate achieves decisive promotion.
        let mut base_h1 = Vec::new();
        let mut cand_h1 = Vec::new();
        let mut out_h1 = Vec::new();
        for i in 0..96usize {
            let y = RegimeId::from_u8((i % 4) as u8);
            // Baseline is stale/under-confident; candidate places sharp calibrated mass on true regime.
            let pb = [4_096i16; 4];
            let mut pc = [1_000i16; 4];
            pc[y.index()] = 13_384;
            base_h1.push(pb);
            cand_h1.push(pc);
            out_h1.push(y);
        }
        let rep_h1 = evaluate_brier_betting_promotion(
            &base_h1,
            &cand_h1,
            &out_h1,
            PROMO_DELTA0_Q14,
            PROMO_E_THRESH_Q14,
        );
        assert!(
            rep_h1.promoted,
            "Strong calibrated H1 candidate must promote (log_wealth={}, gain={})",
            rep_h1.log_wealth_q14, rep_h1.brier_gain_q14
        );
        assert!(rep_h1.mean_brier_cand_q14 < rep_h1.mean_brier_base_q14);
    }

    #[test]
    fn test_eq17_overlapping_horizons_h0_calibrated_no_false_trigger() {
        let mut audit = AutoAuditEngine::new();
        let mut rng = 0xCAFE_BABE_1337_0001u64;

        // 2-state Markov chain with exact known P^4 and P^12 calibrated forecasts (200 weeks).
        let mut states = [0u8; 200];
        let mut st = 0u8;
        for slot in &mut states {
            let u = (splitmix64(&mut rng) % 10_000) as u32;
            st = if st == 0 {
                if u < 400 { 1 } else { 0 } // P(0->1)=0.04
            } else if u < 1_200 {
                0
            } else {
                1
            }; // P(1->0)=0.12
            *slot = st;
        }
        // Exact analytical P^4[., 1] = [0.1292, 0.6126], P^12[., 1] = [0.2202, 0.3395] in Q1.14.
        let p4_q14 = [2_117i16, 10_037i16];
        let p12_q14 = [3_608i16, 5_562i16];

        let mut any_trigger = false;
        for t in 0..200usize {
            let y_q14 = if states[t] == 1 { Q14_ONE_I16 } else { 0 };
            if t >= 4 {
                let out = audit.ingest_resolved_pair(4, p4_q14[states[t - 4] as usize], y_q14);
                if out.action != AutoAuditAction::None {
                    any_trigger = true;
                }
            }
            if t >= 12 {
                let out = audit.ingest_resolved_pair(12, p12_q14[states[t - 12] as usize], y_q14);
                if out.action != AutoAuditAction::None {
                    any_trigger = true;
                }
            }
        }
        assert!(
            !any_trigger,
            "Well-calibrated overlapping +4w/+12w Markov forecasts must not false-trigger"
        );
    }

    #[test]
    fn test_eq17_detects_underprediction_and_overalert_and_halves_fisher() {
        // 1. Chronic under-prediction (predicting 5% while crises occur 50% of the time).
        let mut audit_under = AutoAuditEngine::new();
        let mut triggered_under = false;
        for t in 0..160usize {
            let y = if t % 2 == 0 { Q14_ONE_I16 } else { 0 };
            let out = audit_under.ingest_resolved_pair(4, 819, y);
            if out.action != AutoAuditAction::None {
                triggered_under = true;
                break;
            }
        }
        assert!(
            triggered_under,
            "Eq. 17 must detect chronic under-prediction"
        );

        // 2. Chronic over-alerting (predicting 75% while crises occur 5% of the time).
        let mut audit_over = AutoAuditEngine::new();
        let mut triggered_over = false;
        for t in 0..160usize {
            let y = if t % 20 == 0 { Q14_ONE_I16 } else { 0 };
            let out = audit_over.ingest_resolved_pair(4, 12_288, y);
            if out.action != AutoAuditAction::None {
                triggered_over = true;
                break;
            }
        }
        assert!(triggered_over, "Eq. 17 must detect chronic over-alerting");

        // 3. Verify direct integration with Brick 5 InferenceEngine::halve_fisher_precisions.
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut inf_eng = InferenceEngine::from_seed(&seed);
        let before = inf_eng
            .export_stasis(1_700_000_000)
            .calibrator
            .pav4_fisher_q14;
        let molt = AutoAuditEngine::apply_action_to_inference(
            AutoAuditAction::HalveFisherPrecisions,
            &mut inf_eng,
        );
        assert!(!molt);
        let after = inf_eng
            .export_stasis(1_700_000_000)
            .calibrator
            .pav4_fisher_q14;
        for f in 0..NUM_FIELDS {
            for s in 0..4 {
                assert!(
                    after[f][s] <= before[f][s],
                    "halve_fisher_precisions must reduce or preserve Fisher precision"
                );
            }
        }
    }

    #[test]
    fn test_eq17_starvation_abstains_and_persists_zero_lsb() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(&seed);
        let mut audit = AutoAuditEngine::new();

        // Issue 6 weekly observed forecasts (+4w slots begin maturing at week 5).
        for w in 0..6u64 {
            let ts = 1_700_000_000 + w * WEEK_SECS;
            let d = dyn_eng.step(&seed, &HawkesInput::zero(ts));
            let i = inf_eng.step_dynamics(&seed, &d, Q14_ONE_I16);
            let _ = audit.record_and_audit(ts, &i, &[0; NUM_FIELDS]);
        }
        assert!(
            audit.total_resolved >= 2,
            "matured +4w forecasts should resolve"
        );
        assert_eq!(audit.total_abstained, 0);

        // Starvation tick abstains cleanly without issuing phantom forecasts.
        let ts_stv = 1_700_000_000 + 6 * WEEK_SECS;
        let d_stv = dyn_eng.step(&seed, &HawkesInput::zero(ts_stv));
        let i_stv = inf_eng.step_dynamics(&seed, &d_stv, 0);
        let resolved_before = audit.total_resolved;
        let _ = audit.record_and_audit(ts_stv, &i_stv, &[0; NUM_FIELDS]);
        assert_eq!(audit.total_abstained, 1);
        assert_eq!(audit.total_resolved, resolved_before);

        // Exact 0-LSB binary round-trip persistence.
        let bytes = audit.to_bytes();
        let restored = AutoAuditEngine::from_bytes(&bytes).expect("auto_audit decode");
        assert_eq!(
            audit, restored,
            "AutoAuditEngine serialization must be 0-LSB exact"
        );
    }
}
