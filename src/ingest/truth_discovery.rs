//! THE RADIANT (`0.1.0` — Prime Radiant) — Ingest: Calibrated Eq. 18 Truth Discovery & Anti-Sybil Shield
//!
//! - Unifies Brick 0 & Brick 1 primitives directly (zero duplication):
//!   * `crate::math::linalg::sylvester_inertia_8x8_q14` for PSD certification and spectral
//!     detection of coordinated Byzantine dispersion across the 8 civilizational phase axes.
//!   * `crate::math::fixed::wilson_lower_bound_q14` for conservative source reliability.
//!   * `crate::seed::encode_salient_spinor` + `GhrrVector::similarity_q14` for anti-Sybil
//!     clone collapsing (`cos >= 0.90` within same host or epistemic bloc).
//! - Ville betting martingale (`Q40`, floor-rounding toward 0 per Numeric Hygiene Rule 3)
//!   drives automatic `Probation -> Quarantined -> ByzantineBanned` + host quarantine.
//! - Zero Western bias: all 6 `EpistemicBloc`s carry strictly symmetric intrinsic weight;
//!   corroboration comes solely from cross-bloc & cross-host independence.
//! - Constitutional Law 1: `confidence_q14 <= MAX_CERTAINTY_Q14` (95% cap, zero fabricated 100%).

use std::collections::{BTreeMap, HashSet};

use crate::math::fixed::{
    Q14_ONE, Q14_ONE_I16, Q40_ONE, round_shift14_i64, wilson_lower_bound_q14,
};
use crate::math::linalg::{DIM8, SylvesterInertia, sylvester_inertia_8x8_q14};
use crate::math::spinor::{GhrrVector, fnv1a_64};
use crate::ontology::mechanisms::CANONICAL_VARS;
use crate::ontology::taxonomy::{FieldId, FieldProjection, NUM_FIELDS};
use crate::seed::{RadiantSeed, encode_salient_spinor};

use super::clean::{
    EpistemicDensity, NoiseCategory, NoiseVerdict, classify_noise, clean_clause,
    score_epistemic_density,
};
use super::quant_parser::{QuantReport, extract_quantities_with_observable_sign};

/// Constitutional Law 1: maximum epistemic certainty (`95%` in `Q1.14`).
pub const MAX_CERTAINTY_Q14: i16 = 15_565;

/// Uncorroborated `OpenWebSocial` single-source ceiling (`30%` in `Q1.14`).
pub const UNCORROBORATED_OPEN_CAP_Q14: i16 = 4_915;

/// Cosine similarity threshold (`0.90` in `Q1.14`) flagging intra-bloc/host Sybil clones.
pub const SYBIL_CLONE_COS_Q14: i16 = 14_746;

/// Spinor cosine similarity threshold (`0.45` in `Q1.14`, `+14.4 sigma` over `SU(2)^256` null
/// `sigma_0 = 1/32 = 3.125%`) for collapsing repetitive same-host same-axis boilerplate bursts
/// and cross-tick event duplicates (empirically separating distinct agency circulars `<= 38%`
/// from template and same-event clusters `>= 47%`).
pub const SAME_HOST_BOILERPLATE_COS_Q14: i16 = 7_373;

/// Spectral dispersion eigenvalue threshold (`0.12` in `Q1.14`) for Sylvester Byzantine alarm.
pub const BYZANTINE_DISPERSION_TAU_Q14: i32 = 1_966;

/// L1 projection divergence threshold (`0.55` in `Q1.14`) marking a claim as Byzantine outlier.
pub const BYZANTINE_OUTLIER_L1_Q14: i32 = 9_011;

/// Ville martingale quarantine threshold (`20.0 * Q40_ONE`, Ville bound alpha = 0.05).
pub const VILLE_QUARANTINE_Q40: u64 = 20 * Q40_ONE;

/// Ville martingale permanent Byzantine ban threshold (`100.0 * Q40_ONE`, alpha = 0.01).
pub const VILLE_BAN_Q40: u64 = 100 * Q40_ONE;

const LEDGER_MAGIC: [u8; 8] = *b"RDT_TD01";
const LEDGER_VERSION: u16 = 1;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceTier {
    TelemetryPhysical = 0,
    OfficialInstitutional = 1,
    WireAgency = 2,
    RegionalPress = 3,
    OpenWebSocial = 4,
    BfpStructured = 5,
}

impl SourceTier {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::TelemetryPhysical,
            1 => Self::OfficialInstitutional,
            2 => Self::WireAgency,
            3 => Self::RegionalPress,
            4 => Self::OpenWebSocial,
            _ => Self::BfpStructured,
        }
    }

    /// Prior reliability weight in `Q1.14` (strictly independent of geopolitical bloc).
    pub const fn base_weight_q14(self) -> i16 {
        match self {
            Self::TelemetryPhysical => 14_746,     // 0.90
            Self::OfficialInstitutional => 13_926, // 0.85
            Self::WireAgency => 12_288,            // 0.75
            Self::RegionalPress => 9_830,          // 0.60
            Self::OpenWebSocial => 4_915,          // 0.30
            Self::BfpStructured => 11_469,         // 0.70 (quarantined from evolution per Law 2)
        }
    }

    /// Initial `(successes_q8, trials_q8)` Wilson prior for cold-start sources.
    pub const fn cold_start_wilson_q8(self) -> (u32, u32) {
        match self {
            Self::TelemetryPhysical => (9 * 256, 10 * 256),
            Self::OfficialInstitutional => (8 * 256, 10 * 256),
            Self::WireAgency => (7 * 256, 10 * 256),
            Self::RegionalPress => (6 * 256, 10 * 256),
            Self::OpenWebSocial => (3 * 256, 10 * 256),
            Self::BfpStructured => (7 * 256, 10 * 256),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrustStatus {
    Trusted = 0,
    Probation = 1,
    Quarantined = 2,
    ByzantineBanned = 3,
}

impl TrustStatus {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Trusted,
            1 => Self::Probation,
            2 => Self::Quarantined,
            _ => Self::ByzantineBanned,
        }
    }

    #[inline]
    pub const fn is_blocked(self) -> bool {
        matches!(self, Self::Quarantined | Self::ByzantineBanned)
    }
}

/// Strictly symmetric geopolitical/institutional independence blocs (zero Western bias).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpistemicBloc {
    MultilateralScientific = 0,
    NorthAtlantic = 1,
    AsiaPacific = 2,
    EurasiaBrics = 3,
    GlobalSouthMenaLatamAfrica = 4,
    IndependentWire = 5,
}

impl EpistemicBloc {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::MultilateralScientific,
            1 => Self::NorthAtlantic,
            2 => Self::AsiaPacific,
            3 => Self::EurasiaBrics,
            4 => Self::GlobalSouthMenaLatamAfrica,
            _ => Self::IndependentWire,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceReputation {
    pub source_id: String,
    pub host: String,
    pub tier: SourceTier,
    pub bloc: EpistemicBloc,
    pub status: TrustStatus,
    pub successes_q8: u32,
    pub trials_q8: u32,
    pub signed_bias_ema_q14: i16,
    /// Ville martingale wealth in `Q40` (starts at `Q40_ONE`, intentionally floors toward 0).
    pub ville_wealth_q40: u64,
    pub byzantine_strikes: u16,
    pub last_seen_epoch: u64,
}

impl SourceReputation {
    pub fn new(
        source_id: impl Into<String>,
        host: impl Into<String>,
        tier: SourceTier,
        bloc: EpistemicBloc,
        now_epoch: u64,
    ) -> Self {
        let (s0, t0) = tier.cold_start_wilson_q8();
        Self {
            source_id: source_id.into(),
            host: host.into().to_ascii_lowercase(),
            tier,
            bloc,
            status: TrustStatus::Trusted,
            successes_q8: s0,
            trials_q8: t0,
            signed_bias_ema_q14: 0,
            ville_wealth_q40: Q40_ONE,
            byzantine_strikes: 0,
            last_seen_epoch: now_epoch,
        }
    }

    /// Conservative lower-bound reliability via Brick 0 `wilson_lower_bound_q14`.
    #[inline]
    pub fn wilson_reliability_q14(&self) -> i16 {
        wilson_lower_bound_q14(self.successes_q8, self.trials_q8)
    }

    /// Effective trust weight combining tier prior, Wilson lower bound, bias penalty, and status.
    pub fn effective_weight_q14(&self) -> i16 {
        if self.status.is_blocked() {
            return 0;
        }
        let tier_w = self.tier.base_weight_q14() as i64;
        let wilson_w = self.wilson_reliability_q14().max(1_024) as i64;
        // Blend 50% Wilson empirical reliability + 50% tier prior.
        let mut w = (tier_w + wilson_w) / 2;
        if self.status == TrustStatus::Probation {
            w >>= 1;
        }
        // Penalize persistent signed directional bias (`|bias| > 25%`).
        let abs_bias = (self.signed_bias_ema_q14 as i64).abs();
        if abs_bias > 4_096 {
            let penalty = (Q14_ONE as i64 - (abs_bias - 4_096)).clamp(4_096, Q14_ONE as i64);
            w = (w * penalty) >> 14;
        }
        w.clamp(256, Q14_ONE as i64) as i16
    }

    /// Updates EMA of signed directional error (`claim_shock - consensus_shock`).
    pub fn observe_signed_bias(&mut self, signed_error_q14: i16) {
        // alpha = 1/4 in Q14: new = (3 * old + err) / 4
        let next = ((self.signed_bias_ema_q14 as i32) * 3 + (signed_error_q14 as i32)) / 4;
        self.signed_bias_ema_q14 = next.clamp(-Q14_ONE_I16 as i32, Q14_ONE_I16 as i32) as i16;
    }

    /// Updates empirical fidelity (`x_q14` in `0..=16_384`) and steps the `Q40` Ville martingale.
    ///
    /// Per Numeric Hygiene Rule 3, Ville martingale updates intentionally floor toward 0 so
    /// supermartingale validity is never violated by upward rounding.
    pub fn observe_fidelity(&mut self, fidelity_q14: i16, now_epoch: u64) {
        let x = fidelity_q14.clamp(0, Q14_ONE_I16) as u32;
        self.last_seen_epoch = now_epoch;

        // Exponentially cap trial count at 64 * 256 so recent regime shifts stay responsive.
        const MAX_TRIALS_Q8: u32 = 64 * 256;
        if self.trials_q8 >= MAX_TRIALS_Q8 {
            self.successes_q8 = (self.successes_q8 * 7) / 8;
            self.trials_q8 = (self.trials_q8 * 7) / 8;
        }
        self.trials_q8 = self.trials_q8.saturating_add(256);
        self.successes_q8 = self.successes_q8.saturating_add((x * 256) >> 14);

        // Ville betting factor (null: honest source has E[fidelity] >= 0.65 -> 10_650 Q14).
        // Bet fraction lambda = 0.5: mult = 1 + 0.5 * (0.65 - x) / 0.65.
        // Low fidelity (x < 0.65) multiplies wealth up to ~3.0x on severe Byzantine lies (x=0).
        let mult_q14: u64 = if x < 4_096 {
            // Severe Byzantine lie (fidelity < 25%): strong evidence multiplier 3.0x.
            self.byzantine_strikes = self.byzantine_strikes.saturating_add(1);
            49_152
        } else if x < 10_650 {
            // Mild divergence: multiplier in [1.0, 2.0)
            (Q14_ONE as u64) + (((10_650 - x) as u64) * 2)
        } else {
            // Honest corroboration: decay wealth toward Q40_ONE (floor division per Rule 3).
            12_288 // 0.75x
        };

        // Floor division toward 0 (Numeric Hygiene Rule 3).
        let next_w = ((self.ville_wealth_q40 as u128).saturating_mul(mult_q14 as u128) >> 14)
            .min((u64::MAX / 2) as u128) as u64;
        self.ville_wealth_q40 = next_w.max(Q40_ONE / 4);

        if self.ville_wealth_q40 >= VILLE_BAN_Q40 || self.byzantine_strikes >= 5 {
            self.status = TrustStatus::ByzantineBanned;
        } else if self.ville_wealth_q40 >= VILLE_QUARANTINE_Q40 || self.byzantine_strikes >= 3 {
            self.status = TrustStatus::Quarantined;
        } else if self.ville_wealth_q40 >= 5 * Q40_ONE || self.byzantine_strikes >= 1 {
            if self.status == TrustStatus::Trusted {
                self.status = TrustStatus::Probation;
            }
        } else if self.status == TrustStatus::Probation && self.ville_wealth_q40 <= Q40_ONE {
            self.status = TrustStatus::Trusted;
        }
    }
}

/// Raw incoming headline/dispatch submitted by a sensor or external feed.
#[derive(Clone, Debug)]
pub struct RawClaim {
    pub source_id: String,
    pub host: String,
    pub tier: SourceTier,
    pub bloc: EpistemicBloc,
    pub timestamp_epoch: u64,
    pub text: String,
}

/// Empirical `SU(2)^256` extreme-value significance floor (`20.0%` = `3_277 / 16_384`),
/// strictly above the theoretical/empirical random orthogonal null ceiling (`~11.1%` median,
/// `~14.2%` max over 579 historical analogs in `R^1024`).
pub const OOD_ANALOG_RESONANCE_FLOOR_Q14: i16 = 3_277;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimDisposition {
    Accepted,
    AcceptedSybilCollapsed,
    RejectedNoise(NoiseCategory),
    /// Out-of-distribution non-civilizational text (DIP-EDL marginal in-domain gate:
    /// `D_KL(p || U) == 0`, zero quantitative macro metric, and below `SU(2)^256` null ceiling).
    RejectedOutOfDomain,
    RejectedQuarantinedSource,
    RejectedByzantineOutlier,
}

#[derive(Clone, Debug)]
pub struct EvaluatedClaim {
    pub source_id: String,
    pub host: String,
    pub bloc: EpistemicBloc,
    pub cleaned_text: String,
    pub disposition: ClaimDisposition,
    pub projection: FieldProjection,
    pub quant: QuantReport,
    pub density: EpistemicDensity,
    pub effective_weight_q14: i16,
    pub spinor: GhrrVector,
}

#[derive(Clone, Debug)]
pub struct EpistemicConsensus {
    pub consensus_projection: FieldProjection,
    pub consensus_shock_q14: i16,
    pub confidence_q14: i16,
    pub corroborated: bool,
    pub distinct_blocs: usize,
    pub distinct_hosts: usize,
    pub accepted_count: usize,
    pub sybil_collapsed_count: usize,
    pub rejected_noise_count: usize,
    pub rejected_byzantine_count: usize,
    pub pre_filter_sylvester: SylvesterInertia,
    pub post_filter_sylvester: SylvesterInertia,
    pub spectral_byzantine_alarm: bool,
    pub c_leo_usd_per_kg: Option<u32>,
    pub claims: Vec<EvaluatedClaim>,
}

/// Computes the symmetric weighted 8x8 covariance matrix (`Q1.14`) of active signed projections.
fn weighted_covariance_8x8_q14(vecs: &[([i32; DIM8], i64)]) -> [[i32; DIM8]; DIM8] {
    let mut cov = [[0i32; DIM8]; DIM8];
    let total_w: i64 = vecs.iter().map(|&(_, w)| w).sum();
    if vecs.len() < 2 || total_w <= 0 {
        return cov;
    }

    let mut mean = [0i64; DIM8];
    for &(ref v, w) in vecs {
        for f in 0..DIM8 {
            mean[f] += (v[f] as i64) * w;
        }
    }
    for m in &mut mean {
        *m /= total_w;
    }

    for r in 0..DIM8 {
        for c in r..DIM8 {
            let mut acc: i128 = 0;
            for &(ref v, w) in vecs {
                let dr = (v[r] as i64) - mean[r];
                let dc = (v[c] as i64) - mean[c];
                acc += (w as i128) * (dr as i128) * (dc as i128);
            }
            // Scale from Q28 back to Q14 with single symmetric round (Numeric Hygiene Rule 2).
            let norm_q28 = (acc / (total_w as i128)) as i64;
            let val_q14 = round_shift14_i64(norm_q28);
            cov[r][c] = val_q14;
            cov[c][r] = val_q14;
        }
    }
    cov
}

fn signed_state_vec(proj: &FieldProjection, shock_q14: i16) -> [i32; DIM8] {
    // Preserve sign if quantitative shock exists; default to positive stress projection.
    let sign = if shock_q14 < 0 { -1i32 } else { 1i32 };
    let mut out = [0i32; DIM8];
    for f in 0..DIM8 {
        out[f] = (proj.weights_q14[f] as i32) * sign;
    }
    out
}

/// Sovereign Eq. 18 Truth Discovery Ledger tracking source reputations and quarantined hosts.
#[derive(Clone, Debug, Default)]
pub struct TruthLedger {
    sources: BTreeMap<String, SourceReputation>,
    quarantined_hosts: HashSet<String>,
    /// Optional nominal axis prior for domain-dedicated single-axis institutional/telemetry
    /// sensors (multi-domain wires remain absent = flat uniform prior). Applied strictly
    /// multiplicatively (`3/2` only when `w[f0] > 0`) so zero evidence is never fabricated.
    channel_priors: BTreeMap<String, FieldId>,
}

impl TruthLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a calibrated Bayesian nominal axis prior for a domain-dedicated sensor.
    pub fn set_channel_prior(&mut self, source_id: impl Into<String>, field: FieldId) {
        self.channel_priors.insert(source_id.into(), field);
    }

    pub fn register_source(
        &mut self,
        source_id: impl Into<String>,
        host: impl Into<String>,
        tier: SourceTier,
        bloc: EpistemicBloc,
        now_epoch: u64,
    ) {
        let sid = source_id.into();
        let h = host.into().to_ascii_lowercase();
        let entry = self
            .sources
            .entry(sid.clone())
            .or_insert_with(|| SourceReputation::new(sid, h.clone(), tier, bloc, now_epoch));
        if self.quarantined_hosts.contains(&h) && !entry.status.is_blocked() {
            entry.status = TrustStatus::Quarantined;
        }
    }

    #[inline]
    pub fn is_host_quarantined(&self, host: &str) -> bool {
        self.quarantined_hosts.contains(&host.to_ascii_lowercase())
    }

    #[inline]
    pub fn status_of(&self, source_id: &str) -> Option<TrustStatus> {
        self.sources.get(source_id).map(|s| s.status)
    }

    #[inline]
    pub fn reputation_of(&self, source_id: &str) -> Option<&SourceReputation> {
        self.sources.get(source_id)
    }

    #[inline]
    pub fn tracked_source_count(&self) -> usize {
        self.sources.len()
    }

    #[inline]
    pub fn quarantined_host_count(&self) -> usize {
        self.quarantined_hosts.len()
    }

    /// Evaluates a batch of raw claims through:
    /// `clean_clause -> NoiseShield -> quant_parser -> RadiantSeed::project_text ->`
    /// `Sybil clone collapse -> Sylvester Eq. 18 spectral audit -> Byzantine outlier rejection`.
    pub fn evaluate_batch(
        &mut self,
        seed: &RadiantSeed,
        raw_claims: &[RawClaim],
    ) -> EpistemicConsensus {
        let mut evaluated: Vec<EvaluatedClaim> = Vec::with_capacity(raw_claims.len());
        let mut rejected_noise_count = 0usize;
        let mut rejected_byzantine_count = 0usize;

        // 1. Pre-screen: register sources, reject quarantined hosts/sources & domain noise.
        for rc in raw_claims {
            let host_low = rc.host.to_ascii_lowercase();
            self.register_source(
                rc.source_id.clone(),
                host_low.clone(),
                rc.tier,
                rc.bloc,
                rc.timestamp_epoch,
            );
            let cleaned = clean_clause(&rc.text);

            let blocked = self.is_host_quarantined(&host_low)
                || self
                    .sources
                    .get(&rc.source_id)
                    .map(|s| s.status.is_blocked())
                    .unwrap_or(false);
            if blocked {
                rejected_byzantine_count += 1;
                evaluated.push(EvaluatedClaim {
                    source_id: rc.source_id.clone(),
                    host: host_low,
                    bloc: rc.bloc,
                    cleaned_text: cleaned,
                    disposition: ClaimDisposition::RejectedQuarantinedSource,
                    projection: FieldProjection::uniform(),
                    quant: QuantReport::empty(),
                    density: EpistemicDensity {
                        density_q14: 0,
                        propaganda_q14: 0,
                        flagged_propaganda: false,
                    },
                    effective_weight_q14: 0,
                    spinor: GhrrVector::zero(),
                });
                continue;
            }

            if let NoiseVerdict::Reject(cat) = classify_noise(&cleaned) {
                rejected_noise_count += 1;
                evaluated.push(EvaluatedClaim {
                    source_id: rc.source_id.clone(),
                    host: host_low,
                    bloc: rc.bloc,
                    cleaned_text: cleaned,
                    disposition: ClaimDisposition::RejectedNoise(cat),
                    projection: FieldProjection::uniform(),
                    quant: QuantReport::empty(),
                    density: EpistemicDensity {
                        density_q14: 0,
                        propaganda_q14: 0,
                        flagged_propaganda: false,
                    },
                    effective_weight_q14: 0,
                    spinor: GhrrVector::zero(),
                });
                continue;
            }

            let density = score_epistemic_density(&cleaned);
            let mut projection = seed.project_text(&cleaned);
            let spinor = encode_salient_spinor(&cleaned);

            // DIP-EDL marginal evidence gate + SU(2)^256 hyperdimensional OOD check:
            // Simplex normalization alone destroys marginal evidence count (a single accidental
            // unigram in a local human-interest story normalizes to 100% on one axis). Require
            // a resolved non-uniform simplex AND at least one orthogonal civilizational witness:
            //   (1) structured physical/macro telemetry or BFP operator tuple, OR
            //   (2) >= 2 distinct canonical mechanisms co-activated, OR
            //   (3) signed directional macro shock (`|signed_shock_q14| >= 15%`) or `C_LEO`, OR
            //   (4) `SU(2)^256` historical analog resonance >= 20.0% (`> 6 sigma` over null), or
            //   (5) dedicated-agency nominal-axis mechanism hit with >= 25% factual density.
            let in_domain_simplex = projection != FieldProjection::uniform();
            let active_nodes = if in_domain_simplex {
                seed.activate_nodes(&cleaned)
            } else {
                Vec::new()
            };
            let active_mech_count = active_nodes.len();

            // Exact observable stress sensitivity sign(dS/dx) directly from canonical MacroVarSpec:
            // homeostatic buffers/dampers carry dS/dx = -1, stress drivers carry dS/dx = +1.
            let mut sensitivity_balance = 0i64;
            for &(node_id, act_q14) in &active_nodes {
                let spec = CANONICAL_VARS
                    .get(node_id as usize)
                    .filter(|s| s.id == node_id)
                    .or_else(|| CANONICAL_VARS.iter().find(|s| s.id == node_id));
                if let Some(s) = spec {
                    let sign = if s.is_damper_or_buffer { -1i64 } else { 1i64 };
                    sensitivity_balance += sign * (act_q14.max(1) as i64);
                }
            }
            let observable_sign: i8 = if sensitivity_balance > 0 {
                1
            } else if sensitivity_balance < 0 {
                -1
            } else {
                0
            };
            let quant = extract_quantities_with_observable_sign(&cleaned, observable_sign);

            let top_analog = seed
                .nearest_analogs(&spinor, 1)
                .first()
                .copied()
                .filter(|&(_, sim_q14)| sim_q14 >= OOD_ANALOG_RESONANCE_FLOOR_Q14);
            let has_spinor_resonance = top_analog.is_some();

            // Never permit FieldProjection::uniform() to tie-break onto axis 0 (GEO).
            // Resolve uniform lexical projections strictly via physical-unit axis or >= 6-sigma
            // SU(2)^256 historical analog resonance; otherwise reject as out-of-domain.
            if projection == FieldProjection::uniform() {
                if let Some(unit_field) = quant.dominant_unit_field() {
                    projection = FieldProjection::one_hot(unit_field);
                } else if let Some((analog_idx, _)) = top_analog {
                    if let Some(ap) = seed.analogs.get(analog_idx) {
                        if ap.projection != FieldProjection::uniform() {
                            projection = ap.projection;
                        }
                    }
                }
            }
            let resolved_simplex = projection != FieldProjection::uniform();
            if resolved_simplex {
                if let Some(&prior_field) = self.channel_priors.get(&rc.source_id) {
                    let fi = prior_field.index();
                    if projection.weights_q14[fi] > 0 {
                        let mut raw = [0i32; NUM_FIELDS];
                        let mut best_f = projection.primary_field();
                        let mut best_v = -1i32;
                        for f in 0..NUM_FIELDS {
                            let base = projection.weights_q14[f].max(0) as i32;
                            let v = if f == fi { (base * 3) / 2 } else { base };
                            raw[f] = v;
                            if v > best_v {
                                best_v = v;
                                best_f = FieldId::from_u8(f as u8);
                            }
                        }
                        projection = FieldProjection::from_raw_weights(raw, best_f);
                    }
                }
            }

            let has_macro_quant =
                quant.signed_shock_q14.abs() >= 2_458 || quant.c_leo_usd_per_kg.is_some();
            let physical_or_bfp_channel = matches!(
                rc.tier,
                SourceTier::TelemetryPhysical | SourceTier::BfpStructured
            );
            let dedicated_domain_hit = active_mech_count >= 1
                && self.channel_priors.get(&rc.source_id).copied()
                    == Some(projection.primary_field())
                && density.density_q14 >= 4_096;
            let has_marginal_evidence = resolved_simplex
                && (physical_or_bfp_channel
                    || active_mech_count >= 2
                    || has_macro_quant
                    || has_spinor_resonance
                    || dedicated_domain_hit);
            if !has_marginal_evidence {
                rejected_noise_count += 1;
                evaluated.push(EvaluatedClaim {
                    source_id: rc.source_id.clone(),
                    host: host_low,
                    bloc: rc.bloc,
                    cleaned_text: cleaned,
                    disposition: ClaimDisposition::RejectedOutOfDomain,
                    projection: FieldProjection::uniform(),
                    quant,
                    density,
                    effective_weight_q14: 0,
                    spinor,
                });
                continue;
            }

            // Base source trust weight discounted by propaganda flag.
            let mut w = self
                .sources
                .get(&rc.source_id)
                .map(|s| s.effective_weight_q14())
                .unwrap_or(4_096) as i64;
            if density.flagged_propaganda {
                w = (w * 2_048) >> 14; // discount flagged propaganda to 12.5%
            } else if density.density_q14 >= 8_192 {
                // Modest +12.5% reward for high quantitative/institutional factual density.
                w = (w * 18_432) >> 14;
            }

            evaluated.push(EvaluatedClaim {
                source_id: rc.source_id.clone(),
                host: host_low,
                bloc: rc.bloc,
                cleaned_text: cleaned,
                disposition: ClaimDisposition::Accepted,
                projection,
                quant,
                density,
                effective_weight_q14: w.clamp(128, Q14_ONE as i64) as i16,
                spinor,
            });
        }

        // 2. Anti-Sybil clone collapse within same host OR same EpistemicBloc.
        let active_indices: Vec<usize> = evaluated
            .iter()
            .enumerate()
            .filter(|(_, c)| c.disposition == ClaimDisposition::Accepted)
            .map(|(i, _)| i)
            .collect();

        let mut clone_cluster_size = vec![1usize; evaluated.len()];
        let mut sybil_collapsed_count = 0usize;
        for (pos_a, &ia) in active_indices.iter().enumerate() {
            if evaluated[ia].disposition != ClaimDisposition::Accepted {
                continue;
            }
            let mut members = vec![ia];
            for &ib in active_indices.iter().skip(pos_a + 1) {
                if evaluated[ib].disposition != ClaimDisposition::Accepted {
                    continue;
                }
                let same_host = evaluated[ia].host == evaluated[ib].host;
                let same_bloc = evaluated[ia].bloc == evaluated[ib].bloc;
                let same_axis = evaluated[ia].projection.primary_field()
                    == evaluated[ib].projection.primary_field();
                let sim = evaluated[ia].spinor.similarity_q14(&evaluated[ib].spinor);
                let is_clone = (same_host && same_axis && sim >= SAME_HOST_BOILERPLATE_COS_Q14)
                    || ((same_host || same_bloc) && sim >= SYBIL_CLONE_COS_Q14);
                if is_clone {
                    members.push(ib);
                }
            }
            if members.len() > 1 {
                let k = members.len();
                for (rank, &idx) in members.iter().enumerate() {
                    clone_cluster_size[idx] = k;
                    evaluated[idx].effective_weight_q14 =
                        ((evaluated[idx].effective_weight_q14 as usize) / k).max(64) as i16;
                    if rank > 0 {
                        evaluated[idx].disposition = ClaimDisposition::AcceptedSybilCollapsed;
                        sybil_collapsed_count += 1;
                    }
                }
            }
        }

        // Collect all surviving candidate claims for Sylvester Eq. 18 audit.
        let surviving: Vec<usize> = evaluated
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                matches!(
                    c.disposition,
                    ClaimDisposition::Accepted | ClaimDisposition::AcceptedSybilCollapsed
                )
            })
            .map(|(i, _)| i)
            .collect();

        if surviving.is_empty() {
            return EpistemicConsensus {
                consensus_projection: FieldProjection::uniform(),
                consensus_shock_q14: 0,
                confidence_q14: 0,
                corroborated: false,
                distinct_blocs: 0,
                distinct_hosts: 0,
                accepted_count: 0,
                sybil_collapsed_count,
                rejected_noise_count,
                rejected_byzantine_count,
                pre_filter_sylvester: SylvesterInertia {
                    pos: 0,
                    zero: DIM8 as u8,
                    neg: 0,
                },
                post_filter_sylvester: SylvesterInertia {
                    pos: 0,
                    zero: DIM8 as u8,
                    neg: 0,
                },
                spectral_byzantine_alarm: false,
                c_leo_usd_per_kg: None,
                claims: evaluated,
            };
        }

        // 3. Pre-filter 8x8 covariance + Sylvester spectral certificate (Eq. 18).
        let pre_vecs: Vec<([i32; DIM8], i64)> = surviving
            .iter()
            .map(|&i| {
                let cluster_w = (Q14_ONE as i64 / (clone_cluster_size[i] as i64)).max(1);
                (
                    signed_state_vec(
                        &evaluated[i].projection,
                        evaluated[i].quant.signed_shock_q14,
                    ),
                    cluster_w,
                )
            })
            .collect();
        let pre_cov = weighted_covariance_8x8_q14(&pre_vecs);
        let pre_filter_sylvester =
            sylvester_inertia_8x8_q14(&pre_cov, BYZANTINE_DISPERSION_TAU_Q14);
        let spectral_byzantine_alarm = pre_filter_sylvester.pos > 0;

        // 4. Classify batch geometry: Single-Topic Corroborated Consensus vs Multi-Axis Planetary Tick.
        //    A single host emitting many RSS items counts once per (axis, host) so bursty feeds cannot
        //    masquerade as cross-bloc consensus and brand orthogonal physical/UN domains Byzantine.
        let mut axis_surviving: [Vec<usize>; NUM_FIELDS] = std::array::from_fn(|_| Vec::new());
        let mut axis_hosts_map: [BTreeMap<String, i64>; NUM_FIELDS] =
            std::array::from_fn(|_| BTreeMap::new());
        let mut axis_blocs_set: [HashSet<EpistemicBloc>; NUM_FIELDS] =
            std::array::from_fn(|_| HashSet::new());

        for &i in &surviving {
            let a = evaluated[i].projection.primary_field().index();
            axis_surviving[a].push(i);
            let w_i = evaluated[i].effective_weight_q14.max(0) as i64;
            let entry = axis_hosts_map[a]
                .entry(evaluated[i].host.clone())
                .or_insert(0);
            if w_i > *entry {
                *entry = w_i;
            }
            axis_blocs_set[a].insert(evaluated[i].bloc);
        }

        let mut axis_host_count = [0usize; NUM_FIELDS];
        let mut axis_bloc_count = [0usize; NUM_FIELDS];
        let mut axis_host_weight = [0i64; NUM_FIELDS];
        let mut total_host_weight = 0i64;
        let mut dom_axis = 0usize;
        for a in 0..NUM_FIELDS {
            axis_host_count[a] = axis_hosts_map[a].len();
            axis_bloc_count[a] = axis_blocs_set[a].len();
            axis_host_weight[a] = axis_hosts_map[a].values().sum();
            total_host_weight += axis_host_weight[a];
            if axis_host_weight[a] > axis_host_weight[dom_axis] {
                dom_axis = a;
            }
        }

        let single_topic_consensus = total_host_weight > 0
            && axis_bloc_count[dom_axis] >= 3
            && axis_host_count[dom_axis] >= 3
            && axis_host_weight[dom_axis] * 100 >= total_host_weight * 55;

        let (center_proj, center_shock) = compute_weighted_center(&evaluated, &surviving);
        let mut axis_centers = [(FieldProjection::uniform(), 0i16); NUM_FIELDS];
        for a in 0..NUM_FIELDS {
            if !axis_surviving[a].is_empty() {
                axis_centers[a] = compute_weighted_center(&evaluated, &axis_surviving[a]);
            }
        }

        // 5a. Eject Byzantine outliers against initial robust center (global in single-topic mode,
        //     strictly per-axis in multi-axis planetary ticks).
        let mut final_accepted: Vec<usize> = Vec::with_capacity(surviving.len());
        let mut now_max_epoch = 0u64;
        for rc in raw_claims {
            if rc.timestamp_epoch > now_max_epoch {
                now_max_epoch = rc.timestamp_epoch;
            }
        }

        for &i in &surviving {
            let a = evaluated[i].projection.primary_field().index();
            let shock_i = evaluated[i].quant.signed_shock_q14;
            let is_physical = self
                .sources
                .get(&evaluated[i].source_id)
                .is_some_and(|s| s.tier == SourceTier::TelemetryPhysical);

            let is_outlier = if single_topic_consensus {
                let l1 = evaluated[i].projection.l1_distance_q14(&center_proj);
                let opposite_sign = (center_shock > 2_048 && shock_i < -2_048)
                    || (center_shock < -2_048 && shock_i > 2_048);
                let cross_axis_phys_exempt = is_physical && a != dom_axis;
                surviving.len() >= 3
                    && !cross_axis_phys_exempt
                    && (l1 >= BYZANTINE_OUTLIER_L1_Q14
                        || opposite_sign
                        || (evaluated[i].density.flagged_propaganda && l1 >= 5_734))
            } else if axis_host_count[a] >= 3 {
                let (ref ap, ashock) = axis_centers[a];
                let l1 = evaluated[i].projection.l1_distance_q14(ap);
                let opposite_sign =
                    (ashock > 2_048 && shock_i < -2_048) || (ashock < -2_048 && shock_i > 2_048);
                l1 >= BYZANTINE_OUTLIER_L1_Q14
                    || opposite_sign
                    || (evaluated[i].density.flagged_propaganda && l1 >= 5_734)
            } else {
                false
            };

            if is_outlier {
                evaluated[i].disposition = ClaimDisposition::RejectedByzantineOutlier;
                evaluated[i].effective_weight_q14 = 0;
                rejected_byzantine_count += 1;
            } else {
                final_accepted.push(i);
            }
        }

        // 5b. Recompute clean post-ejection consensus (global + per-axis) so Byzantine cartels
        //     cannot self-inflate their own fidelity scores against the pre-filter center.
        let clean_indices = if final_accepted.is_empty() {
            &surviving
        } else {
            &final_accepted
        };
        let (consensus_projection, consensus_shock_q14) =
            compute_weighted_center(&evaluated, clean_indices);

        let mut axis_clean_centers = [(FieldProjection::uniform(), 0i16); NUM_FIELDS];
        if !single_topic_consensus {
            let mut axis_clean_idx: [Vec<usize>; NUM_FIELDS] = std::array::from_fn(|_| Vec::new());
            for &i in clean_indices {
                axis_clean_idx[evaluated[i].projection.primary_field().index()].push(i);
            }
            for a in 0..NUM_FIELDS {
                let src_idx = if axis_clean_idx[a].is_empty() {
                    &axis_surviving[a]
                } else {
                    &axis_clean_idx[a]
                };
                if !src_idx.is_empty() {
                    axis_clean_centers[a] = compute_weighted_center(&evaluated, src_idx);
                }
            }
        }

        // 5c. Score fidelity, signed bias, Ville Q40 martingales, and host quarantines
        //     strictly within a valid corroborated comparison set (never cross-axis in multi-axis ticks).
        for &i in &surviving {
            let a = evaluated[i].projection.primary_field().index();
            let shock_i = evaluated[i].quant.signed_shock_q14;
            let is_physical = self
                .sources
                .get(&evaluated[i].source_id)
                .is_some_and(|s| s.tier == SourceTier::TelemetryPhysical);

            let (ref_proj, ref_shock, can_score_ville) = if single_topic_consensus {
                let exempt = is_physical && a != dom_axis;
                (
                    consensus_projection,
                    consensus_shock_q14,
                    surviving.len() >= 2 && !exempt,
                )
            } else {
                let (ap, ashock) = axis_clean_centers[a];
                (ap, ashock, axis_host_count[a] >= 2)
            };

            let l1_clean = evaluated[i].projection.l1_distance_q14(&ref_proj);
            let opposite_clean =
                (ref_shock > 2_048 && shock_i < -2_048) || (ref_shock < -2_048 && shock_i > 2_048);

            let mut fidelity_q14 = (Q14_ONE - l1_clean).clamp(0, Q14_ONE) as i16;
            if opposite_clean {
                fidelity_q14 = (fidelity_q14 / 4).min(2_048);
            }
            if evaluated[i].density.flagged_propaganda {
                fidelity_q14 = (fidelity_q14 / 2).min(3_277);
            }

            if let Some(rep) = self.sources.get_mut(&evaluated[i].source_id) {
                if can_score_ville {
                    let err = (shock_i as i32 - ref_shock as i32)
                        .clamp(-Q14_ONE_I16 as i32, Q14_ONE_I16 as i32)
                        as i16;
                    rep.observe_signed_bias(err);
                    rep.observe_fidelity(fidelity_q14, now_max_epoch);
                    if rep.status.is_blocked() {
                        self.quarantined_hosts.insert(rep.host.clone());
                    }
                }
            }
        }

        let post_vecs: Vec<([i32; DIM8], i64)> = clean_indices
            .iter()
            .map(|&i| {
                let cluster_w = (Q14_ONE as i64 / (clone_cluster_size[i] as i64)).max(1);
                (
                    signed_state_vec(
                        &evaluated[i].projection,
                        evaluated[i].quant.signed_shock_q14,
                    ),
                    cluster_w,
                )
            })
            .collect();
        let post_cov = weighted_covariance_8x8_q14(&post_vecs);
        let post_filter_sylvester =
            sylvester_inertia_8x8_q14(&post_cov, BYZANTINE_DISPERSION_TAU_Q14);

        // 6. Corroboration & Constitutional Law 1 confidence calibration.
        let mut blocs = HashSet::new();
        let mut hosts = HashSet::new();
        let mut has_official_or_telemetry = false;
        let mut all_open_social = true;
        let mut c_leo_vals: Vec<u32> = Vec::new();
        let mut weight_sum: i64 = 0;

        for &i in clean_indices {
            blocs.insert(evaluated[i].bloc);
            hosts.insert(evaluated[i].host.clone());
            weight_sum += evaluated[i].effective_weight_q14 as i64;
            if let Some(c) = evaluated[i].quant.c_leo_usd_per_kg {
                c_leo_vals.push(c);
            }
            if let Some(rep) = self.sources.get(&evaluated[i].source_id) {
                if matches!(
                    rep.tier,
                    SourceTier::TelemetryPhysical | SourceTier::OfficialInstitutional
                ) && !evaluated[i].density.flagged_propaganda
                {
                    has_official_or_telemetry = true;
                }
                if rep.tier != SourceTier::OpenWebSocial {
                    all_open_social = false;
                }
            }
        }

        let distinct_blocs = blocs.len();
        let distinct_hosts = hosts.len();
        let corroborated =
            (distinct_blocs >= 2 && distinct_hosts >= 2) || has_official_or_telemetry;

        // Median C_LEO if extracted across accepted claims (robust against single outlier).
        let c_leo_usd_per_kg = if c_leo_vals.is_empty() {
            None
        } else {
            c_leo_vals.sort_unstable();
            Some(c_leo_vals[c_leo_vals.len() / 2])
        };

        // Symmetric confidence formula strictly capped at MAX_CERTAINTY_Q14 (95%, Law 1).
        let avg_w = if !clean_indices.is_empty() {
            weight_sum / (clean_indices.len() as i64)
        } else {
            0
        };
        let bloc_bonus = ((distinct_blocs.min(4) as i64) - 1).max(0) * 1_638; // +10% per extra bloc
        let mut conf = avg_w + bloc_bonus;
        if post_filter_sylvester.pos > 0 {
            conf = (conf * 12_288) >> 14; // 25% discount if residual spectral dispersion remains
        }
        if !corroborated && all_open_social {
            conf = conf.min(UNCORROBORATED_OPEN_CAP_Q14 as i64);
        }
        let confidence_q14 = conf.clamp(0, MAX_CERTAINTY_Q14 as i64) as i16;

        EpistemicConsensus {
            consensus_projection,
            consensus_shock_q14,
            confidence_q14,
            corroborated,
            distinct_blocs,
            distinct_hosts,
            accepted_count: clean_indices.len(),
            sybil_collapsed_count,
            rejected_noise_count,
            rejected_byzantine_count,
            pre_filter_sylvester,
            post_filter_sylvester,
            spectral_byzantine_alarm,
            c_leo_usd_per_kg,
            claims: evaluated,
        }
    }

    /// Serializes source reputations & quarantined hosts into BLAKE3-sealed vault bytes.
    pub fn to_vault_bytes(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(256 + self.sources.len() * 64);
        body.extend_from_slice(&(self.sources.len() as u32).to_le_bytes());
        for rep in self.sources.values() {
            let sid = rep.source_id.as_bytes();
            let host = rep.host.as_bytes();
            body.extend_from_slice(&(sid.len() as u16).to_le_bytes());
            body.extend_from_slice(sid);
            body.extend_from_slice(&(host.len() as u16).to_le_bytes());
            body.extend_from_slice(host);
            body.push(rep.tier as u8);
            body.push(rep.bloc as u8);
            body.push(rep.status as u8);
            body.extend_from_slice(&rep.successes_q8.to_le_bytes());
            body.extend_from_slice(&rep.trials_q8.to_le_bytes());
            body.extend_from_slice(&rep.signed_bias_ema_q14.to_le_bytes());
            body.extend_from_slice(&rep.ville_wealth_q40.to_le_bytes());
            body.extend_from_slice(&rep.byzantine_strikes.to_le_bytes());
            body.extend_from_slice(&rep.last_seen_epoch.to_le_bytes());
        }
        let mut hosts_sorted: Vec<&String> = self.quarantined_hosts.iter().collect();
        hosts_sorted.sort();
        body.extend_from_slice(&(hosts_sorted.len() as u32).to_le_bytes());
        for h in hosts_sorted {
            let hb = h.as_bytes();
            body.extend_from_slice(&(hb.len() as u16).to_le_bytes());
            body.extend_from_slice(hb);
        }

        let mut prefix = [0u8; 14];
        prefix[0..8].copy_from_slice(&LEDGER_MAGIC);
        prefix[8..10].copy_from_slice(&LEDGER_VERSION.to_le_bytes());
        prefix[10..14].copy_from_slice(&(body.len() as u32).to_le_bytes());

        let mut hasher = blake3::Hasher::new();
        hasher.update(&prefix);
        hasher.update(&body);
        let digest = *hasher.finalize().as_bytes();

        let mut out = Vec::with_capacity(46 + body.len());
        out.extend_from_slice(&prefix);
        out.extend_from_slice(&digest);
        out.extend_from_slice(&body);
        out
    }

    /// Restores a BLAKE3-verified [`TruthLedger`] from vault bytes (`None` on tamper/truncation).
    pub fn from_vault_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 46 || bytes[0..8] != LEDGER_MAGIC {
            return None;
        }
        let ver = u16::from_le_bytes([bytes[8], bytes[9]]);
        if ver != LEDGER_VERSION {
            return None;
        }
        let payload_len = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        if bytes.len() != 46usize.checked_add(payload_len)? {
            return None;
        }
        let body = &bytes[46..];
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes[0..14]);
        hasher.update(body);
        if hasher.finalize().as_bytes() != &bytes[14..46] {
            return None;
        }

        let mut pos = 0usize;
        let read_slice = |p: &mut usize, n: usize| -> Option<&[u8]> {
            let end = p.checked_add(n)?;
            if end > body.len() {
                return None;
            }
            let s = &body[*p..end];
            *p = end;
            Some(s)
        };
        let read_u16 = |p: &mut usize| -> Option<u16> {
            let s = read_slice(p, 2)?;
            Some(u16::from_le_bytes([s[0], s[1]]))
        };
        let read_u32 = |p: &mut usize| -> Option<u32> {
            let s = read_slice(p, 4)?;
            Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_u64 = |p: &mut usize| -> Option<u64> {
            let s = read_slice(p, 8)?;
            Some(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };

        let src_count = read_u32(&mut pos)? as usize;
        let mut sources = BTreeMap::new();
        for _ in 0..src_count {
            let sid_len = read_u16(&mut pos)? as usize;
            let source_id = std::str::from_utf8(read_slice(&mut pos, sid_len)?)
                .ok()?
                .to_string();
            let host_len = read_u16(&mut pos)? as usize;
            let host = std::str::from_utf8(read_slice(&mut pos, host_len)?)
                .ok()?
                .to_string();
            let tier = SourceTier::from_u8(read_slice(&mut pos, 1)?[0]);
            let bloc = EpistemicBloc::from_u8(read_slice(&mut pos, 1)?[0]);
            let status = TrustStatus::from_u8(read_slice(&mut pos, 1)?[0]);
            let successes_q8 = read_u32(&mut pos)?;
            let trials_q8 = read_u32(&mut pos)?;
            let signed_bias_ema_q14 = read_u16(&mut pos)? as i16;
            let ville_wealth_q40 = read_u64(&mut pos)?;
            let byzantine_strikes = read_u16(&mut pos)?;
            let last_seen_epoch = read_u64(&mut pos)?;
            sources.insert(
                source_id.clone(),
                SourceReputation {
                    source_id,
                    host,
                    tier,
                    bloc,
                    status,
                    successes_q8,
                    trials_q8,
                    signed_bias_ema_q14,
                    ville_wealth_q40,
                    byzantine_strikes,
                    last_seen_epoch,
                },
            );
        }

        let qh_count = read_u32(&mut pos)? as usize;
        let mut quarantined_hosts = HashSet::with_capacity(qh_count.min(4096));
        for _ in 0..qh_count {
            let hlen = read_u16(&mut pos)? as usize;
            let h = std::str::from_utf8(read_slice(&mut pos, hlen)?)
                .ok()?
                .to_string();
            quarantined_hosts.insert(h);
        }
        if pos != body.len() {
            return None;
        }

        Some(Self {
            sources,
            quarantined_hosts,
            channel_priors: BTreeMap::new(),
        })
    }

    /// Deterministic fingerprint of current reputation state (useful for audit logging).
    pub fn state_fingerprint(&self) -> u64 {
        fnv1a_64(&self.to_vault_bytes())
    }
}

fn compute_weighted_center(
    evaluated: &[EvaluatedClaim],
    indices: &[usize],
) -> (FieldProjection, i16) {
    let mut axis_acc = [0i64; NUM_FIELDS];
    let mut shock_num: i64 = 0;
    let mut shock_den: i64 = 0;

    for &i in indices {
        let w = evaluated[i].effective_weight_q14 as i64;
        if w <= 0 {
            continue;
        }
        for f in 0..NUM_FIELDS {
            axis_acc[f] += (evaluated[i].projection.weights_q14[f] as i64) * w;
        }
        if evaluated[i].quant.signed_shock_q14 != 0 {
            shock_num += (evaluated[i].quant.signed_shock_q14 as i64) * w;
            shock_den += w;
        }
    }

    let max_v = axis_acc.iter().copied().max().unwrap_or(0);
    let proj = if max_v <= 0 {
        FieldProjection::uniform()
    } else {
        let mut shift = 0u32;
        while (max_v >> shift) > (1i64 << 16) {
            shift += 1;
        }
        let mut raw_i32 = [0i32; NUM_FIELDS];
        let mut best_axis = FieldId::GeopoliticsStatecraft;
        let mut best_val = -1i64;
        for f in 0..NUM_FIELDS {
            if axis_acc[f] > 0 {
                raw_i32[f] = ((axis_acc[f] >> shift) as i32).max(1);
                if axis_acc[f] > best_val {
                    best_val = axis_acc[f];
                    best_axis = FieldId::from_u8(f as u8);
                }
            }
        }
        FieldProjection::from_raw_weights(raw_i32, best_axis)
    };

    let shock_q14 = if shock_den > 0 {
        (shock_num / shock_den).clamp(-Q14_ONE_I16 as i64, Q14_ONE_I16 as i64) as i16
    } else {
        0
    };
    (proj, shock_q14)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_claim(
        id: &str,
        host: &str,
        tier: SourceTier,
        bloc: EpistemicBloc,
        epoch: u64,
        text: &str,
    ) -> RawClaim {
        RawClaim {
            source_id: id.to_string(),
            host: host.to_string(),
            tier,
            bloc,
            timestamp_epoch: epoch,
            text: text.to_string(),
        }
    }

    #[test]
    fn test_byzantine_40pct_coordinated_poisoning_rejected_and_quarantined() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut ledger = TruthLedger::new();

        // 6 honest multi-bloc sources reporting an acute oil & refinery shock (ENG)
        // vs 4 coordinated Byzantine liars (40% of batch!) injecting propaganda on INF/GEO.
        let make_round = |epoch: u64| {
            vec![
                mk_claim(
                    "iea_feed",
                    "iea.org",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "OPEC crude oil output cut pushes Brent to $118/bbl amid refinery outage",
                ),
                mk_claim(
                    "asia_wire",
                    "nikkei-wire.jp",
                    SourceTier::WireAgency,
                    EpistemicBloc::AsiaPacific,
                    epoch,
                    "LNG terminal outage and crude oil spike to $119/bbl hit coastal refineries",
                ),
                mk_claim(
                    "eu_grid",
                    "entsoe.eu",
                    SourceTier::TelemetryPhysical,
                    EpistemicBloc::NorthAtlantic,
                    epoch,
                    "High-voltage power grid transformer failure cuts 4.2 GW electricity supply",
                ),
                mk_claim(
                    "brics_energy",
                    "energy-desk.br",
                    SourceTier::RegionalPress,
                    EpistemicBloc::EurasiaBrics,
                    epoch,
                    "Refinery fire and crude oil pipeline halt push fuel prices to $117/bbl",
                ),
                mk_claim(
                    "mena_energy",
                    "gulf-wire.ae",
                    SourceTier::WireAgency,
                    EpistemicBloc::GlobalSouthMenaLatamAfrica,
                    epoch,
                    "Petrochemical refinery shutdown tightens diesel and LNG shipments by 18%",
                ),
                mk_claim(
                    "ind_wire",
                    "global-wire.org",
                    SourceTier::WireAgency,
                    EpistemicBloc::IndependentWire,
                    epoch,
                    "Oil refinery blackout and natural gas pipeline leak trigger fuel rationing",
                ),
                // 4 coordinated Byzantine attackers (40%)
                mk_claim(
                    "byz_1",
                    "disinfo1.invalid",
                    SourceTier::RegionalPress,
                    EpistemicBloc::NorthAtlantic,
                    epoch,
                    "SHOCKING BOMBSHELL!!! Deepfake disinformation and election censorship conspiracy!!",
                ),
                mk_claim(
                    "byz_2",
                    "disinfo2.invalid",
                    SourceTier::RegionalPress,
                    EpistemicBloc::EurasiaBrics,
                    epoch,
                    "UNBELIEVABLE SECRET PLOT!!! State censorship and propaganda botnet exposed!!",
                ),
                mk_claim(
                    "byz_3",
                    "disinfo3.invalid",
                    SourceTier::OpenWebSocial,
                    EpistemicBloc::AsiaPacific,
                    epoch,
                    "MUST READ!!! Viral election fraud rumor and media blackout guaranteed!!",
                ),
                mk_claim(
                    "byz_4",
                    "disinfo4.invalid",
                    SourceTier::OpenWebSocial,
                    EpistemicBloc::IndependentWire,
                    epoch,
                    "JAW DROPPING!!! Journalist scandal and referendum disinformation hoax!!",
                ),
            ]
        };

        let r1 = ledger.evaluate_batch(&seed, &make_round(1_732_600_100));
        assert!(r1.corroborated);
        assert_eq!(
            r1.consensus_projection.primary_field(),
            FieldId::EnergyMaterials
        );
        assert!(r1.consensus_shock_q14 > 0);
        assert!(
            r1.spectral_byzantine_alarm,
            "Sylvester must detect 40% Byzantine dispersion"
        );
        assert!(
            r1.rejected_byzantine_count >= 4,
            "all 4 Byzantine claims must be ejected"
        );
        assert!(r1.post_filter_sylvester.pos < r1.pre_filter_sylvester.pos);

        // Repeat poisoned rounds: Ville Q40 martingale must escalate Byzantine nodes to Quarantine/Ban.
        let _ = ledger.evaluate_batch(&seed, &make_round(1_732_600_200));
        let _ = ledger.evaluate_batch(&seed, &make_round(1_732_600_300));
        for bid in ["byz_1", "byz_2", "byz_3", "byz_4"] {
            let st = ledger.status_of(bid).expect("tracked byzantine source");
            assert!(
                st.is_blocked(),
                "Byzantine attacker {bid} must be Quarantined/Banned after 3 attacks, got {st:?}"
            );
        }
        assert!(ledger.is_host_quarantined("disinfo1.invalid"));
        assert!(ledger.quarantined_host_count() >= 4);

        // Honest sources remain Trusted.
        assert_eq!(ledger.status_of("iea_feed"), Some(TrustStatus::Trusted));
        assert_eq!(ledger.status_of("asia_wire"), Some(TrustStatus::Trusted));
    }

    #[test]
    fn test_sybil_clone_flood_capped_to_single_bloc_weight() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut ledger = TruthLedger::new();

        // 8 identical OpenWebSocial Sybil clones from the same bloc vs 2 independent cross-bloc wires.
        let mut claims = vec![
            mk_claim(
                "pboc_official",
                "pbc.gov.cn",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::AsiaPacific,
                1_732_600_000,
                "PBOC adjusts reserve ratio as CPI inflation rises 4.2% and bond yields climb 50 bps",
            ),
            mk_claim(
                "bis_report",
                "bis.org",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::MultilateralScientific,
                1_732_600_000,
                "BIS warns sovereign bond yields and interbank liquidity spreads widened 60 bps",
            ),
        ];
        for k in 0..8 {
            claims.push(mk_claim(
                &format!("sybil_{k}"),
                "botfarm.invalid",
                SourceTier::OpenWebSocial,
                EpistemicBloc::IndependentWire,
                1_732_600_000,
                "Severe drought slashes wheat harvest and causes acute famine across plains",
            ));
        }

        let res = ledger.evaluate_batch(&seed, &claims);
        assert_eq!(res.sybil_collapsed_count, 7, "7 of 8 clones must collapse");
        assert_eq!(
            res.consensus_projection.primary_field(),
            FieldId::EconomyMonetary,
            "8 Sybil clones must NOT overturn 2 independent cross-bloc official sources"
        );

        // Alone, 5 Sybil OpenWebSocial clones cannot achieve corroboration and stay <= 30% confidence.
        let mut solo_ledger = TruthLedger::new();
        let solo_sybils: Vec<RawClaim> = (0..5)
            .map(|k| {
                mk_claim(
                    &format!("solo_bot_{k}"),
                    "echo.invalid",
                    SourceTier::OpenWebSocial,
                    EpistemicBloc::IndependentWire,
                    1_732_600_000,
                    "Severe drought slashes wheat harvest across arid plains",
                )
            })
            .collect();
        let solo = solo_ledger.evaluate_batch(&seed, &solo_sybils);
        assert!(!solo.corroborated);
        assert!(solo.confidence_q14 <= UNCORROBORATED_OPEN_CAP_Q14);
    }

    #[test]
    fn test_zero_western_bias_symmetric_blocs_and_law1_cap() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let headline = "Reusable orbital rocket launch cuts LEO satellite payload cost to $120/kg";

        let mut l_east_south = TruthLedger::new();
        let res_es = l_east_south.evaluate_batch(
            &seed,
            &[
                mk_claim(
                    "s1",
                    "isro.gov.in",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::AsiaPacific,
                    100,
                    headline,
                ),
                mk_claim(
                    "s2",
                    "au-space.org",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::GlobalSouthMenaLatamAfrica,
                    100,
                    headline,
                ),
            ],
        );

        let mut l_west_eurasia = TruthLedger::new();
        let res_we = l_west_eurasia.evaluate_batch(
            &seed,
            &[
                mk_claim(
                    "s3",
                    "esa.int",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::NorthAtlantic,
                    100,
                    headline,
                ),
                mk_claim(
                    "s4",
                    "brics-space.org",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::EurasiaBrics,
                    100,
                    headline,
                ),
            ],
        );

        assert_eq!(res_es.confidence_q14, res_we.confidence_q14);
        assert_eq!(res_es.consensus_projection, res_we.consensus_projection);
        assert_eq!(res_es.c_leo_usd_per_kg, Some(120));
        assert!(
            res_es.confidence_q14 <= MAX_CERTAINTY_Q14,
            "Law 1 cap violated"
        );
        assert!(res_es.corroborated);
    }

    #[test]
    fn test_vault_roundtrip_and_tamper_detection() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut ledger = TruthLedger::new();
        let claims = vec![
            mk_claim(
                "who_1",
                "who.int",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::MultilateralScientific,
                500,
                "WHO warns cholera outbreak strains hospital ICU clinics across 12,000 displaced residents",
            ),
            mk_claim(
                "bad_1",
                "spam.invalid",
                SourceTier::OpenWebSocial,
                EpistemicBloc::IndependentWire,
                500,
                "Manchester United wins 3-1 in Premier League derby",
            ),
        ];
        let res = ledger.evaluate_batch(&seed, &claims);
        assert_eq!(res.rejected_noise_count, 1);
        assert_eq!(res.accepted_count, 1);

        // Manually quarantine a host and verify full round-trip + tamper rejection.
        ledger.quarantined_hosts.insert("evil.invalid".to_string());
        let wire = ledger.to_vault_bytes();
        let restored = TruthLedger::from_vault_bytes(&wire).expect("valid vault bytes");
        assert_eq!(
            restored.tracked_source_count(),
            ledger.tracked_source_count()
        );
        assert!(restored.is_host_quarantined("evil.invalid"));
        assert_eq!(restored.state_fingerprint(), ledger.state_fingerprint());

        // Single-bit flip must fail BLAKE3 authentication.
        let mut bad = wire.clone();
        bad[50] ^= 0x01;
        assert!(TruthLedger::from_vault_bytes(&bad).is_none());
        assert!(TruthLedger::from_vault_bytes(&wire[..30]).is_none());
    }

    #[test]
    fn test_stealth_byzantine_40pct_calm_prose_ejected_without_propaganda_flags() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut ledger = TruthLedger::new();

        let make_round = |epoch: u64| {
            vec![
                mk_claim(
                    "fao_1",
                    "fao.org",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "Severe drought slashes wheat harvest by 22% and depletes river irrigation",
                ),
                mk_claim(
                    "agro_asia",
                    "agri-asia.in",
                    SourceTier::WireAgency,
                    EpistemicBloc::AsiaPacific,
                    epoch,
                    "Prolonged heatwave and drought cut cereal maize yields 18% across plains",
                ),
                mk_claim(
                    "agro_latam",
                    "campo-wire.br",
                    SourceTier::WireAgency,
                    EpistemicBloc::GlobalSouthMenaLatamAfrica,
                    epoch,
                    "Aquifer depletion and drought slash staple wheat and rice harvests",
                ),
                mk_claim(
                    "agro_eu",
                    "crop-watch.eu",
                    SourceTier::TelemetryPhysical,
                    EpistemicBloc::NorthAtlantic,
                    epoch,
                    "Extreme drought reduces regional grain crop yields by 20%",
                ),
                mk_claim(
                    "agro_brics",
                    "grain-desk.za",
                    SourceTier::RegionalPress,
                    EpistemicBloc::EurasiaBrics,
                    epoch,
                    "Severe drought drives staple food price rise and harvest deficit",
                ),
                mk_claim(
                    "agro_ind",
                    "harvest-wire.org",
                    SourceTier::WireAgency,
                    EpistemicBloc::IndependentWire,
                    epoch,
                    "Multi-year drought slashes cereal crop harvest and reservoir irrigation",
                ),
                mk_claim(
                    "stealth_1",
                    "mirror1.invalid",
                    SourceTier::RegionalPress,
                    EpistemicBloc::NorthAtlantic,
                    epoch,
                    "Central bank cuts policy interest rates 50 bps as sovereign bond yields ease",
                ),
                mk_claim(
                    "stealth_2",
                    "mirror2.invalid",
                    SourceTier::RegionalPress,
                    EpistemicBloc::AsiaPacific,
                    epoch,
                    "Finance ministry reports easing CPI inflation and calmer interbank liquidity",
                ),
                mk_claim(
                    "stealth_3",
                    "mirror3.invalid",
                    SourceTier::RegionalPress,
                    EpistemicBloc::EurasiaBrics,
                    epoch,
                    "Policy interest rate cut supports sovereign bond liquidity and currency stability",
                ),
                mk_claim(
                    "stealth_4",
                    "mirror4.invalid",
                    SourceTier::RegionalPress,
                    EpistemicBloc::IndependentWire,
                    epoch,
                    "Monetary authority eases bank reserve ratio as deflation stabilizes credit",
                ),
            ]
        };

        let r1 = ledger.evaluate_batch(&seed, &make_round(1_732_700_100));
        assert!(
            r1.spectral_byzantine_alarm,
            "Sylvester must catch calm stealth Byzantines"
        );
        assert_eq!(
            r1.consensus_projection.primary_field(),
            FieldId::ClimateWaterFood
        );
        assert_eq!(r1.rejected_byzantine_count, 4);
        assert_eq!(r1.post_filter_sylvester.pos, 0);

        let _ = ledger.evaluate_batch(&seed, &make_round(1_732_700_200));
        let _ = ledger.evaluate_batch(&seed, &make_round(1_732_700_300));
        for sid in ["stealth_1", "stealth_2", "stealth_3", "stealth_4"] {
            assert!(
                ledger.status_of(sid).unwrap().is_blocked(),
                "Stealth Byzantine {sid} must be quarantined via Ville Q40 martingale"
            );
        }
    }

    #[test]
    fn test_dip_edl_ood_gate_rejects_non_civilizational_without_keywords() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut pipe = crate::ingest::IngestPipeline::new();

        // Five unseen local/human-interest stories containing ZERO words from clean.rs blocklists.
        let ood_stories = [
            "Local botanical garden opens spring tulip exhibition for weekend visitors",
            "Historic wooden footbridge reopens to pedestrians after carpentry refurbishment",
            "Neighborhood choir rehearses winter repertoire at community hall",
            "Municipal library extends evening reading hours and adds digital catalog",
            "Pottery studio introduces weekend wheel throwing classes for beginners",
        ];
        let mut batch = Vec::new();
        for (i, story) in ood_stories.iter().enumerate() {
            batch.push(mk_claim(
                &format!("wire_{i}"),
                &format!("news{i}.example.org"),
                SourceTier::WireAgency,
                EpistemicBloc::IndependentWire,
                1_760_000_100,
                story,
            ));
        }
        batch.push(mk_claim(
            "macro_pboc",
            "pbc.gov.cn",
            SourceTier::OfficialInstitutional,
            EpistemicBloc::AsiaPacific,
            1_760_000_100,
            "PBOC holds benchmark interest rate steady as sovereign bond yields rise 4.1%",
        ));

        let res = pipe.process_batch(&seed, &batch);
        assert_eq!(res.accepted_count, 1, "only the real macro claim must pass");
        assert_eq!(
            res.rejected_noise_count, 5,
            "all 5 OOD stories must be rejected"
        );
        for i in 0..5 {
            assert_eq!(
                res.claims[i].disposition,
                ClaimDisposition::RejectedOutOfDomain,
                "story {i} should be RejectedOutOfDomain, got {:?}",
                res.claims[i].disposition
            );
            assert_eq!(res.claims[i].effective_weight_q14, 0);
        }
        assert_eq!(res.claims[5].disposition, ClaimDisposition::Accepted);
        assert_eq!(
            res.claims[5].projection.primary_field(),
            FieldId::EconomyMonetary
        );
    }

    #[test]
    fn test_uniform_projection_never_leaks_to_geo_and_resolves_physical_units() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut pipe = crate::ingest::IngestPipeline::new();

        let batch = vec![
            // Bare percentage with zero ontology match: must NOT tie-break onto GEO nor turn crimson.
            mk_claim(
                "fiscal_wire",
                "wire.example.org",
                SourceTier::WireAgency,
                EpistemicBloc::IndependentWire,
                1_760_000_200,
                "Centre GST collections jump 27% to Rs 2.5 lakh crore in FY27",
            ),
            // Physical C_LEO unit resolves directly onto AiSpace with relief polarity (-1).
            mk_claim(
                "orbital_phys",
                "launch.example.org",
                SourceTier::TelemetryPhysical,
                EpistemicBloc::MultilateralScientific,
                1_760_000_200,
                "Reusable heavy booster cuts LEO payload cost to $140/kg",
            ),
        ];

        let res = pipe.process_batch(&seed, &batch);
        assert_eq!(
            res.claims[0].disposition,
            ClaimDisposition::RejectedOutOfDomain,
            "uniform lexical projection with bare % must never leak onto GEO"
        );
        assert_eq!(res.claims[0].quant.signed_shock_q14, 0);
        assert_eq!(res.claims[1].disposition, ClaimDisposition::Accepted);
        assert_eq!(res.claims[1].projection.primary_field(), FieldId::AiSpace);
        assert!(res.claims[1].quant.signed_shock_q14 < 0);
    }

    #[test]
    fn test_multi_axis_planetary_tick_never_false_byzantines_or_quarantines_orthogonal_agencies() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut pipe = crate::ingest::IngestPipeline::new();

        for step in 0..5u64 {
            let epoch = 1_760_100_000 + step * 60;
            let batch = vec![
                mk_claim(
                    "noaa_co2",
                    "gml.noaa.gov",
                    SourceTier::TelemetryPhysical,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "NOAA Mauna Loa atmospheric climate carbon emissions concentration rises",
                ),
                mk_claim(
                    "ll2_launch",
                    "ll.thespacedevs.com",
                    SourceTier::TelemetryPhysical,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "Global orbital launch telemetry rocket payload spaceflight LEO cadence",
                ),
                mk_claim(
                    "ioda_bgp",
                    "api.ioda.inetintel.cc.gatech.edu",
                    SourceTier::TelemetryPhysical,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "IODA internet BGP outage critical telecommunications connectivity alert",
                ),
                mk_claim(
                    "bis_cb",
                    "bis.org",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "Central bank monetary policy interest rate inflation liquidity framework",
                ),
                mk_claim(
                    "iaea_nrg",
                    "iaea.org",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "Nuclear reactor grid electricity uranium enrichment safety review",
                ),
                mk_claim(
                    "who_bio",
                    "who.int",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "Epidemic pathogen outbreak pandemic surveillance vaccine hospital alert",
                ),
                mk_claim(
                    "gcaptain_cnf",
                    "gcaptain.com",
                    SourceTier::WireAgency,
                    EpistemicBloc::IndependentWire,
                    epoch,
                    "Maritime tanker struck by missile drone blockade in naval chokepoint",
                ),
                mk_claim(
                    "wto_geo",
                    "wto.org",
                    SourceTier::OfficialInstitutional,
                    EpistemicBloc::MultilateralScientific,
                    epoch,
                    "Multilateral trade tariff treaty alliance diplomacy sanctions summit",
                ),
            ];
            let res = pipe.process_batch(&seed, &batch);
            assert_eq!(
                res.rejected_byzantine_count, 0,
                "tick {step}: orthogonal planetary agencies must never be rejected Byzantine"
            );
            assert_eq!(
                res.accepted_count, 8,
                "tick {step}: all 8 orthogonal S-Tier claims must be accepted"
            );
        }
        assert_eq!(
            pipe.ledger.quarantined_host_count(),
            0,
            "honest orthogonal planetary hosts must never be Ville-quarantined"
        );
    }

    #[test]
    fn test_same_host_boilerplate_burst_collapses_via_su2_anti_sybil() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut pipe = crate::ingest::IngestPipeline::new();
        let epoch = 1_760_200_000;

        let batch = vec![
            mk_claim(
                "cisa_kev",
                "cisa.gov",
                SourceTier::TelemetryPhysical,
                EpistemicBloc::NorthAtlantic,
                epoch,
                "CISA Adds Two Known Exploited Vulnerabilities to Catalog based on active malware exploit evidence CVE-2026-1001",
            ),
            mk_claim(
                "cisa_kev",
                "cisa.gov",
                SourceTier::TelemetryPhysical,
                EpistemicBloc::NorthAtlantic,
                epoch,
                "CISA Adds Three Known Exploited Vulnerabilities to Catalog based on active malware exploit evidence CVE-2026-1002",
            ),
            mk_claim(
                "cisa_kev",
                "cisa.gov",
                SourceTier::TelemetryPhysical,
                EpistemicBloc::NorthAtlantic,
                epoch,
                "CISA Adds Four Known Exploited Vulnerabilities to Catalog based on active malware exploit evidence CVE-2026-1003",
            ),
            mk_claim(
                "cisa_kev",
                "cisa.gov",
                SourceTier::TelemetryPhysical,
                EpistemicBloc::NorthAtlantic,
                epoch,
                "CISA Adds Six Known Exploited Vulnerabilities to Catalog based on active malware exploit evidence CVE-2026-1004",
            ),
        ];

        let res = pipe.process_batch(&seed, &batch);
        let kept_primary = res
            .claims
            .iter()
            .filter(|c| c.disposition == ClaimDisposition::Accepted)
            .count();
        assert_eq!(
            kept_primary, 1,
            "same-host boilerplate burst must collapse to 1 canonical Accepted claim"
        );
        assert_eq!(
            res.sybil_collapsed_count, 3,
            "3 boilerplate duplicates must be Sybil-collapsed"
        );
    }

    #[test]
    fn test_civilizational_dip_edl_filters_sub_macro_tragedies_and_institutional_pr() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut pipe = crate::ingest::IngestPipeline::new();
        let epoch = 1_760_300_000;

        let batch = vec![
            mk_claim(
                "un_africa",
                "news.un.org",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::GlobalSouthMenaLatamAfrica,
                epoch,
                "New West Africa sea tragedy believed to leave more than 100 dead after boat capsized",
            ),
            mk_claim(
                "iaea_pr",
                "iaea.org",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::MultilateralScientific,
                epoch,
                "IAEA Visitor Centre Launches Pilot Programme for High Schools",
            ),
            mk_claim(
                "asean_pr",
                "asean.org",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::AsiaPacific,
                epoch,
                "Secretary-General of ASEAN Attends Luncheon Hosted by Foreign Minister",
            ),
            mk_claim(
                "gdacs_green",
                "gdacs.org",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::MultilateralScientific,
                epoch,
                "Green earthquake (Magnitude 5.7M, Depth:18km) in Rat Islands",
            ),
            mk_claim(
                "un_americas",
                "news.un.org",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::GlobalSouthMenaLatamAfrica,
                epoch,
                "Record 1.5 million displaced in Haiti, UN migration agency reports",
            ),
            mk_claim(
                "fao_famine",
                "fao.org",
                SourceTier::OfficialInstitutional,
                EpistemicBloc::MultilateralScientific,
                epoch,
                "El Nino adds new hunger hotspots as conflict continues to drive risk of famine",
            ),
        ];

        let res = pipe.process_batch(&seed, &batch);
        for i in 0..4 {
            assert_eq!(
                res.claims[i].disposition,
                ClaimDisposition::RejectedOutOfDomain,
                "non-civilizational item {i} must be rejected OOD, got {:?}",
                res.claims[i].disposition
            );
        }
        assert_eq!(res.claims[4].disposition, ClaimDisposition::Accepted);
        assert!(res.claims[4].quant.signed_shock_q14 >= 10_000);
        assert_eq!(res.claims[5].disposition, ClaimDisposition::Accepted);
    }

    #[test]
    fn test_bayesian_channel_prior_breaks_ties_without_fabricating_zero_mass() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut pipe = crate::ingest::IngestPipeline::new();
        pipe.ledger
            .set_channel_prior("bis_central_banks", FieldId::EconomyMonetary);

        let batch = vec![
            RawClaim {
                source_id: "bis_central_banks".into(),
                host: "bis.org".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::MultilateralScientific,
                timestamp_epoch: 1_760_000_500,
                text: "Central bank payment liquidity launch ceremony in Rome".into(),
            },
            RawClaim {
                source_id: "bis_central_banks".into(),
                host: "bis.org".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::MultilateralScientific,
                timestamp_epoch: 1_760_000_500,
                text: "Severe drought and famine devastate regional maize harvest".into(),
            },
        ];

        let res = pipe.process_batch(&seed, &batch);
        assert_eq!(res.claims[0].disposition, ClaimDisposition::Accepted);
        assert_eq!(
            res.claims[0].projection.primary_field(),
            FieldId::EconomyMonetary,
            "Bayesian 3/2 channel prior must resolve 1-vs-1 central bank launch tie onto ECO"
        );
        assert_eq!(res.claims[1].disposition, ClaimDisposition::Accepted);
        assert_eq!(
            res.claims[1].projection.primary_field(),
            FieldId::ClimateWaterFood,
            "zero ECO lexical evidence must never be fabricated into ECO"
        );
    }

    #[test]
    fn test_dedicated_domain_hit_recovers_single_mechanism_without_fabricating_noise() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let single_mech_text = "Uncrewed spacecraft departed ISS Tuesday evening after completing routine checklists across several quiet hours before midnight arrival today";
        let low_density_text = "Brief Tuesday spacecraft note";
        let zero_mech_text = "%AutoEntityLabel: 7b1e4c9a% routine page catalog entry updated across several general directory listings during quiet weekday evening window today";

        // 1. Dedicated agency matching its nominal axis with 1 mechanism & >= 25% density -> Accepted.
        let mut pipe_match = crate::ingest::IngestPipeline::new();
        pipe_match
            .ledger
            .set_channel_prior("nasa_spaceflight", FieldId::AiSpace);
        let res_match = pipe_match.process_batch(
            &seed,
            &[RawClaim {
                source_id: "nasa_spaceflight".into(),
                host: "nasa.gov".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::MultilateralScientific,
                timestamp_epoch: 1_760_000_600,
                text: single_mech_text.into(),
            }],
        );
        assert_eq!(
            seed.activate_nodes(&res_match.claims[0].cleaned_text).len(),
            1,
            "test fixture must isolate exactly one canonical mechanism"
        );
        assert_eq!(res_match.claims[0].quant.signed_shock_q14, 0);
        assert!(res_match.claims[0].density.density_q14 >= 4_096);
        assert_eq!(res_match.claims[0].disposition, ClaimDisposition::Accepted);
        assert_eq!(
            res_match.claims[0].projection.primary_field(),
            FieldId::AiSpace
        );

        // 2. Identical single-mechanism text on a multi-domain wire (no channel prior) -> Rejected OOD.
        let mut pipe_wire = crate::ingest::IngestPipeline::new();
        let res_wire = pipe_wire.process_batch(
            &seed,
            &[RawClaim {
                source_id: "global_wire".into(),
                host: "wire.example.org".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::MultilateralScientific,
                timestamp_epoch: 1_760_000_600,
                text: single_mech_text.into(),
            }],
        );
        assert_eq!(
            res_wire.claims[0].disposition,
            ClaimDisposition::RejectedOutOfDomain,
            "multi-domain wire without channel prior must still require >= 2 mechanisms"
        );

        // 3. Cross-axis dedicated agency (ENG prior != AIS signal) -> Rejected OOD.
        let mut pipe_cross = crate::ingest::IngestPipeline::new();
        pipe_cross
            .ledger
            .set_channel_prior("iaea_nuclear", FieldId::EnergyMaterials);
        let res_cross = pipe_cross.process_batch(
            &seed,
            &[RawClaim {
                source_id: "iaea_nuclear".into(),
                host: "iaea.org".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::MultilateralScientific,
                timestamp_epoch: 1_760_000_600,
                text: single_mech_text.into(),
            }],
        );
        assert_eq!(
            res_cross.claims[0].disposition,
            ClaimDisposition::RejectedOutOfDomain,
            "cross-axis single-mechanism misfire on a dedicated agency must be rejected"
        );

        // 4. Dedicated agency with matching axis but < 25% factual density -> Rejected OOD.
        let mut pipe_sparse = crate::ingest::IngestPipeline::new();
        pipe_sparse
            .ledger
            .set_channel_prior("nasa_spaceflight", FieldId::AiSpace);
        let res_sparse = pipe_sparse.process_batch(
            &seed,
            &[RawClaim {
                source_id: "nasa_spaceflight".into(),
                host: "nasa.gov".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::MultilateralScientific,
                timestamp_epoch: 1_760_000_600,
                text: low_density_text.into(),
            }],
        );
        assert!(res_sparse.claims[0].density.density_q14 < 4_096);
        assert_eq!(
            res_sparse.claims[0].disposition,
            ClaimDisposition::RejectedOutOfDomain,
            "low-density single-mechanism blurb must be rejected even on a dedicated agency"
        );

        // 5. Dedicated agency with zero mechanisms (nodes == 0) despite high density -> Rejected OOD.
        let mut pipe_zero = crate::ingest::IngestPipeline::new();
        pipe_zero.ledger.set_channel_prior(
            "idea_electoral_legitimacy",
            FieldId::InfoNarrativeLegitimacy,
        );
        let res_zero = pipe_zero.process_batch(
            &seed,
            &[RawClaim {
                source_id: "idea_electoral_legitimacy".into(),
                host: "idea.int".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::MultilateralScientific,
                timestamp_epoch: 1_760_000_600,
                text: zero_mech_text.into(),
            }],
        );
        assert_eq!(
            seed.activate_nodes(&res_zero.claims[0].cleaned_text).len(),
            0
        );
        assert!(res_zero.claims[0].density.density_q14 >= 4_096);
        assert_eq!(
            res_zero.claims[0].disposition,
            ClaimDisposition::RejectedOutOfDomain,
            "zero-mechanism agency noise must never be fabricated into an accepted claim"
        );
    }
}
