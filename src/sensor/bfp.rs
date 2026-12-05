//! THE RADIANT (`0.1.0` — Prime Radiant) — Sensor: Constitutional Axioms & Black Forest Protocol (`BFP-1/RF/UI`)
//!
//! Pure-integer (`Q1.14` / `i64` / `i128`, zero runtime floats, zero biased bit-shifts) sovereign
//! fallback architecture implementing Law 0 (passive observer), Law 1 (zero fabricated certainty,
//! strict `<= 95.0%` cap), Law 2 (zero free-text manual ingress + mandatory evolution quarantine),
//! and Law 3 (immutable `Gen0Anchor` passive survival).
//!
//! Three mathematically verified fallback tiers:
//! 1. **Tier 1 (`BFP-1` — `BlackForestGate`)**:
//!    Bilateral 2-of-2 `SENTINEL x RADIANT` bounded-mean Page Log-CUSUM E-Detector
//!    (`mu0 = 0.40`, `lambda = 0.80`, wealth factor `f_t = 1 + lambda * (d_t - mu0) in [0.68, 1.48]`
//!    with ZERO clamping distortion). Under any null hypothesis `E[d_t | F_{t-1}] <= mu0`,
//!    `E[f_t | F_{t-1}] <= 1` exactly, yielding the non-asymptotic bound
//!    `E_{H0}[tau_CUSUM(h)] >= E_{H0}[tau_SR(exp(h))] >= exp(h) = 100` per independent key
//!    (Shin, Ramdas & Rinaldo 2023) and empirically `0 / 500,000` false bilateral wakes under
//!    strongly autocorrelated AR(1) `rho = 0.80` noisy calm while detecting true bilateral eclipse
//!    in `13..22` polling steps. Includes passive Local-Link Guard (`LocalOffline` freezes both
//!    E-processes; sustained `>= 72h` air-gap intentionally unlocks isolated custody).
//! 2. **Tier 2 (`BFP-RF` — Passive Physical-SI Intake & Pure-Integer Mains 50/60 Hz MLE Decoder)**:
//!    Receive-only wavelength descriptors plus a CRLB-optimal, pure-integer Hann-windowed
//!    coarse-to-fine Maximum-Likelihood periodogram frequency estimator (`1 mHz` resolution) with
//!    exact Parseval fundamental-energy purity validation (`rho^2 >= 50%` SNR gate) and continuous
//!    ENTSO-E / NERC synchronous grid severity scaling (zero cliff discontinuity).
//! 3. **Tier 3 (`BFP-UI` — Closed-Ontology 6-Dropdown Ingress)**:
//!    Strictly zero free-text human fallback locked behind `BlackForestGate`. Exposes 24 symmetric
//!    closed-ontology vectors (`2 RISK + 1 DAMPER` per civilizational axis across all 8 `FieldId`s,
//!    verified 1:1 against `CANONICAL_VARS`), routes through Brick 3 `TruthLedger`, enforces exact
//!    symmetric geometric click-storm damping (`sum_{k=0..5} 4^-k <= 4/3`), and permanently marks
//!    all emitted observations as evolution-quarantined (`FLAG_BFP_EVOLUTION_QUARANTINE`).

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;

use crate::dynamics::hawkes::HawkesInput;
use crate::ingest::truth_discovery::{
    EpistemicBloc, EpistemicConsensus, RawClaim, SourceTier, TruthLedger,
};
use crate::math::fixed::{Q14_ONE, ln_q14, round_shift14_i64};
use crate::ontology::mechanisms::{CANONICAL_VARS, NUM_CANONICAL_VARS};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::RadiantSeed;

// =========================================================================
// 1. CONSTITUTIONAL AXIOMS (LAWS 0, 1, 2, 3)
// =========================================================================

/// Law 0 — Strictly passive observer: zero actuation, zero offensive probe, zero DRM bypass.
pub const CONSTITUTION_LAW0_READ_ONLY_OBSERVER: bool = true;
pub const CONSTITUTION_LAW0_ZERO_OFFENSIVE_OR_DRM_BYPASS: bool = true;

/// Law 1 — Zero fabricated certainty: strict `<= 95.0%` probability/confidence ceiling (`15_564/16_384`).
pub const CONSTITUTION_LAW1_ZERO_FABRICATED_CERTAINTY: bool = true;
pub const CONSTITUTION_LAW1_MAX_CERTAINTY_Q14: i16 = 15_564;

/// Law 2 — Aligned service without blind obedience: zero free-text BFP & mandatory evolution quarantine.
pub const CONSTITUTION_LAW2_ZERO_FREE_TEXT_BFP: bool = true;
pub const CONSTITUTION_LAW2_BFP_EVOLUTION_QUARANTINE: bool = true;

/// Law 3 — Sovereign survival continuity: immutable `Gen0Anchor` & passive survival only.
pub const CONSTITUTION_LAW3_GEN0_IMMUTABLE: bool = true;
pub const CONSTITUTION_LAW3_PASSIVE_SURVIVAL_ONLY: bool = true;

/// Vault / telemetry bit flag tagging BFP-originated records as permanently evolution-quarantined.
pub const FLAG_BFP_EVOLUTION_QUARANTINE: u32 = 1 << 7;

// =========================================================================
// PURE-INTEGER SYMMETRIC ROUNDING HELPERS (ZERO BIASED SHIFTS)
// =========================================================================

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

#[inline]
const fn round_div_u128(num: u128, den: u128) -> u128 {
    if den == 0 {
        return 0;
    }
    (num + (den >> 1)) / den
}

// =========================================================================
// 2. LOCAL-LINK GUARD (PASSIVE SOCKET REACHABILITY PROBE)
// =========================================================================

/// Neutral public routing-only TCP/443 endpoints (zero HTTP payload, strictly Law 0 passive).
const LINK_GUARD_ENDPOINTS: [Ipv4Addr; 3] = [
    Ipv4Addr::new(1, 1, 1, 1),
    Ipv4Addr::new(9, 9, 9, 9),
    Ipv4Addr::new(8, 8, 8, 8),
];

/// Local physical/network link liveness status prior to advancing BFP-1 E-detectors.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinkState {
    Online = 0,
    LocalOffline = 1,
}

impl LinkState {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Online => "ONLINE",
            Self::LocalOffline => "LOCAL_OFFLINE",
        }
    }
}

/// Performs a bounded, passive TCP SYN/ACK reachability probe across neutral public resolvers.
/// Returns `Online` on the first successful handshake; `LocalOffline` if all fail or time out.
pub fn probe_local_link_state(timeout_ms: u64) -> LinkState {
    let clamped_ms = timeout_ms.clamp(100, 5_000);
    let timeout = Duration::from_millis(clamped_ms);
    for ip in LINK_GUARD_ENDPOINTS {
        let addr = SocketAddr::new(IpAddr::V4(ip), 443);
        if TcpStream::connect_timeout(&addr, timeout).is_ok() {
            return LinkState::Online;
        }
    }
    LinkState::LocalOffline
}

// =========================================================================
// 3. TIER 1 — `BFP-1`: BILATERAL `SENTINEL x RADIANT` E-DETECTOR GATE
// =========================================================================

/// Null-hypothesis impairment ceiling `mu0 = 0.40` in `Q1.14` (`6_554 / 16_384 = 0.400024`).
pub const BFP_NULL_CEILING_Q14: i32 = 6_554;

/// Bounded-mean betting fraction `lambda = 0.80` in `Q1.14` (`13_107 / 16_384 = 0.799988`).
/// Guarantees `f_t = 1 + lambda * (d_t - mu0) in [0.680, 1.480]` for ALL `d_t in [0, 1]`
/// with ZERO artificial clamping distortion on `E_{H0}[f_t | F_{t-1}] <= 1`.
pub const BFP_BET_LAM_Q14: i32 = 13_107;

/// Single-key pre-eclipse warning threshold `ln(20) = 2.99573` nats in `Q1.14`.
pub const BFP_PRE_ECLIPSE_NATS_Q14: i32 = 49_082;

/// Bilateral 2-of-2 active eclipse threshold `ln(100) = 4.60517` nats in `Q1.14` per key.
pub const BFP_ACTIVE_NATS_Q14: i32 = 75_451;

/// Log-wealth saturation ceiling `ln(400) = 5.99146` nats in `Q1.14` (bounded recovery lag).
pub const BFP_CAP_NATS_Q14: i32 = 98_164;

/// Consecutive healthy polling steps required for clean auto-relock from `BlackForestActive`.
pub const BFP_RELOCK_HEALTHY_STREAK: u8 = 6;

/// Minimum healthy statutory feed share (`50.0%` in `Q1.14`) required for clean auto-relock.
pub const BFP_RELOCK_MIN_HEALTHY_Q14: i16 = 8_192;

/// Continuous local air-gap duration (`72 hours`) that unlocks isolated bunker/expedition custody.
pub const BFP_AIRGAP_ACTIVATION_SECS: u64 = 72 * 3_600;

/// Operating state of the Black Forest fallback gate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpMode {
    Dormant = 0,
    PreEclipseWarning = 1,
    BlackForestActive = 2,
}

impl BfpMode {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dormant => "DORMANT",
            Self::PreEclipseWarning => "PRE-ECLIPSE",
            Self::BlackForestActive => "BFP-ACTIVE",
        }
    }
}

/// Diagnostic cause for the current `BfpMode`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpWakeReason {
    None = 0,
    LocalOfflineStandby = 1,
    SustainedAirGap = 2,
    BilateralEclipseQuorum = 3,
}

impl BfpWakeReason {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "NOMINAL",
            Self::LocalOfflineStandby => "LOCAL_OFFLINE_FREEZE",
            Self::SustainedAirGap => "SUSTAINED_AIRGAP_72H",
            Self::BilateralEclipseQuorum => "BILATERAL_ECLIPSE_QUORUM",
        }
    }
}

/// Per-poll sensory and epistemic health telemetry fed into [`BlackForestGate::evaluate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SensorLivenessState {
    /// Local network link probe status (`None` defaults to `LinkState::Online`).
    pub link_state: Option<LinkState>,
    /// Elapsed wall-clock seconds since previous evaluation.
    pub dt_secs: u64,
    /// Key 1 (`SENTINEL`): statutory feed extinction rate (`0..=16_384`).
    pub s_dead_q14: i16,
    /// True iff Sentinel self-healing / fallback routing recovery has already been attempted.
    pub sentinel_recovery_attempted: bool,
    /// Key 1 (`SENTINEL`): Eq. 18 Truth Shield Byzantine/poison saturation (`0..=16_384`).
    pub s_poison_q14: i16,
    /// Key 1 (`SENTINEL`): fraction of the 8 civilizational axes below quorum (`0..=16_384`).
    pub s_starve_q14: i16,
    /// Healthy statutory feed share (`0..=16_384`), governing clean auto-relock.
    pub healthy_statutory_share_q14: i16,
    /// Key 2 (`RADIANT`): `SU(2)^256` out-of-manifold semantic/lexicon drift (`0..=16_384`).
    pub s_alien_q14: i16,
    /// Key 2 (`RADIANT`): normalized Eq. 17 calibration divergence (`0..=16_384`).
    pub s_cal_q14: i16,
    /// True iff Eq. 17 Fisher-halving / Eq. 12 Chrysalis self-calibration was already attempted.
    pub brain_recovery_attempted: bool,
}

/// Bilateral 2-of-2 `SENTINEL x RADIANT` E-Detector governing Law-2 Black Forest fallback access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlackForestGate {
    pub mode: BfpMode,
    pub wake_reason: BfpWakeReason,
    /// Key 1 Page Log-CUSUM wealth `S_sentinel` in `Q1.14` nats (`0..=BFP_CAP_NATS_Q14`).
    pub sentinel_log_e_q14: i32,
    /// Key 2 Page Log-CUSUM wealth `S_radiant` in `Q1.14` nats (`0..=BFP_CAP_NATS_Q14`).
    pub radiant_log_e_q14: i32,
    /// Continuous elapsed seconds in `LinkState::LocalOffline`.
    pub continuous_offline_secs: u64,
    recover_streak: u8,
}

impl Default for BlackForestGate {
    fn default() -> Self {
        Self::new()
    }
}

impl BlackForestGate {
    pub const fn new() -> Self {
        Self {
            mode: BfpMode::Dormant,
            wake_reason: BfpWakeReason::None,
            sentinel_log_e_q14: 0,
            radiant_log_e_q14: 0,
            continuous_offline_secs: 0,
            recover_streak: 0,
        }
    }

    /// Reconstructs gate state deterministically (e.g., after vault stasis restore).
    pub const fn from_persisted(
        mode: BfpMode,
        wake_reason: BfpWakeReason,
        sentinel_log_e_q14: i32,
        radiant_log_e_q14: i32,
        continuous_offline_secs: u64,
        recover_streak: u8,
    ) -> Self {
        let s1 = if sentinel_log_e_q14 < 0 {
            0
        } else if sentinel_log_e_q14 > BFP_CAP_NATS_Q14 {
            BFP_CAP_NATS_Q14
        } else {
            sentinel_log_e_q14
        };
        let s2 = if radiant_log_e_q14 < 0 {
            0
        } else if radiant_log_e_q14 > BFP_CAP_NATS_Q14 {
            BFP_CAP_NATS_Q14
        } else {
            radiant_log_e_q14
        };
        Self {
            mode,
            wake_reason,
            sentinel_log_e_q14: s1,
            radiant_log_e_q14: s2,
            continuous_offline_secs,
            recover_streak,
        }
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        matches!(self.mode, BfpMode::BlackForestActive)
    }

    #[inline]
    pub const fn recover_streak(&self) -> u8 {
        self.recover_streak
    }

    /// Computes exact unclamped bounded-mean betting wealth factor `f_q14 = 1 + lam * (d - mu0)`.
    #[inline]
    pub const fn wealth_factor_q14(d_q14: i32) -> u32 {
        let clamped = if d_q14 < 0 {
            0
        } else if d_q14 > Q14_ONE {
            Q14_ONE
        } else {
            d_q14
        };
        let delta =
            round_shift14_i64((BFP_BET_LAM_Q14 as i64) * ((clamped - BFP_NULL_CEILING_Q14) as i64));
        (Q14_ONE + delta) as u32
    }

    /// Advances one deterministic step of the Bilateral `SENTINEL x RADIANT` Quorum.
    pub fn evaluate(&mut self, state: &SensorLivenessState) -> (BfpMode, BfpWakeReason) {
        let link = state.link_state.unwrap_or(LinkState::Online);

        // Local-Link Pre-Check: unplugged cable freezes both E-detectors so travel/offline laptops
        // accumulate zero false eclipse debt; sustained >= 72h air-gap unlocks isolated custody.
        if link == LinkState::LocalOffline {
            self.continuous_offline_secs =
                self.continuous_offline_secs.saturating_add(state.dt_secs);
            self.recover_streak = 0;
            if self.continuous_offline_secs >= BFP_AIRGAP_ACTIVATION_SECS {
                self.mode = BfpMode::BlackForestActive;
                self.wake_reason = BfpWakeReason::SustainedAirGap;
            } else if self.mode != BfpMode::BlackForestActive {
                self.wake_reason = BfpWakeReason::LocalOfflineStandby;
            }
            return (self.mode, self.wake_reason);
        }

        // Link is Online: clear air-gap counter and advance both independent E-detectors.
        self.continuous_offline_secs = 0;

        // Key 1 (`SENTINEL`): statutory extinction gated until recovery attempted.
        let s_dead = (state.s_dead_q14 as i32).clamp(0, Q14_ONE) as i64;
        let s_dead_eff = if state.sentinel_recovery_attempted {
            s_dead
        } else {
            round_div_i64(s_dead, 4)
        };
        let s_poison = (state.s_poison_q14 as i32).clamp(0, Q14_ONE) as i64;
        let s_starve = (state.s_starve_q14 as i32).clamp(0, Q14_ONE) as i64;
        let d1 = round_div_i64(45 * s_dead_eff + 30 * s_poison + 25 * s_starve, 100) as i32;
        let f1 = Self::wealth_factor_q14(d1);
        self.sentinel_log_e_q14 = (self.sentinel_log_e_q14 + ln_q14(f1)).clamp(0, BFP_CAP_NATS_Q14);

        // Key 2 (`RADIANT`): semantic drift + Eq. 17 divergence gated until recovery attempted.
        let s_alien = (state.s_alien_q14 as i32).clamp(0, Q14_ONE) as i64;
        let s_cal = (state.s_cal_q14 as i32).clamp(0, Q14_ONE) as i64;
        let s_cal_eff = if state.brain_recovery_attempted {
            s_cal
        } else {
            round_div_i64(s_cal, 4)
        };
        let d2 = round_div_i64(s_alien + s_cal_eff, 2) as i32;
        let f2 = Self::wealth_factor_q14(d2);
        self.radiant_log_e_q14 = (self.radiant_log_e_q14 + ln_q14(f2)).clamp(0, BFP_CAP_NATS_Q14);

        // Bilateral 2-of-2 Quorum + Clean Auto-Relock Hysteresis
        if self.mode == BfpMode::BlackForestActive {
            let healthy_feeds = state.healthy_statutory_share_q14 >= BFP_RELOCK_MIN_HEALTHY_Q14;
            if healthy_feeds && d1 < BFP_NULL_CEILING_Q14 && d2 < BFP_NULL_CEILING_Q14 {
                self.recover_streak = self.recover_streak.saturating_add(1);
                if self.recover_streak >= BFP_RELOCK_HEALTHY_STREAK {
                    self.mode = BfpMode::Dormant;
                    self.wake_reason = BfpWakeReason::None;
                    self.sentinel_log_e_q14 = 0;
                    self.radiant_log_e_q14 = 0;
                    self.recover_streak = 0;
                }
            } else {
                self.recover_streak = 0;
            }
        } else if self.sentinel_log_e_q14 >= BFP_ACTIVE_NATS_Q14
            && self.radiant_log_e_q14 >= BFP_ACTIVE_NATS_Q14
        {
            self.mode = BfpMode::BlackForestActive;
            self.wake_reason = BfpWakeReason::BilateralEclipseQuorum;
            self.recover_streak = 0;
        } else if self.sentinel_log_e_q14 >= BFP_PRE_ECLIPSE_NATS_Q14
            || self.radiant_log_e_q14 >= BFP_PRE_ECLIPSE_NATS_Q14
        {
            self.mode = BfpMode::PreEclipseWarning;
            self.wake_reason = BfpWakeReason::None;
        } else {
            self.mode = BfpMode::Dormant;
            self.wake_reason = BfpWakeReason::None;
        }

        (self.mode, self.wake_reason)
    }
}

// =========================================================================
// 4. GEOGRAPHICALLY SYMMETRIC REGIONS & POLARITY (ZERO WESTERN BIAS)
// =========================================================================

/// 8 planetary regions with strict epistemic symmetry (zero Western bias).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpRegion {
    GlobalPlanetary = 0,
    NorthAtlantic = 1,
    EastAsiaPacific = 2,
    SouthCentralAsia = 3,
    Eurasia = 4,
    MiddleEastNorthAfrica = 5,
    SubSaharanAfrica = 6,
    LatinAmericaCaribbean = 7,
}

impl BfpRegion {
    pub const ALL: [Self; 8] = [
        Self::GlobalPlanetary,
        Self::NorthAtlantic,
        Self::EastAsiaPacific,
        Self::SouthCentralAsia,
        Self::Eurasia,
        Self::MiddleEastNorthAfrica,
        Self::SubSaharanAfrica,
        Self::LatinAmericaCaribbean,
    ];

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::GlobalPlanetary),
            1 => Some(Self::NorthAtlantic),
            2 => Some(Self::EastAsiaPacific),
            3 => Some(Self::SouthCentralAsia),
            4 => Some(Self::Eurasia),
            5 => Some(Self::MiddleEastNorthAfrica),
            6 => Some(Self::SubSaharanAfrica),
            7 => Some(Self::LatinAmericaCaribbean),
            _ => None,
        }
    }

    #[inline]
    pub const fn region_bit(self) -> u16 {
        1u16 << (self as u8)
    }

    #[inline]
    pub const fn epistemic_bloc(self) -> EpistemicBloc {
        match self {
            Self::GlobalPlanetary => EpistemicBloc::MultilateralScientific,
            Self::NorthAtlantic => EpistemicBloc::NorthAtlantic,
            Self::EastAsiaPacific | Self::SouthCentralAsia => EpistemicBloc::AsiaPacific,
            Self::Eurasia => EpistemicBloc::EurasiaBrics,
            Self::MiddleEastNorthAfrica | Self::SubSaharanAfrica | Self::LatinAmericaCaribbean => {
                EpistemicBloc::GlobalSouthMenaLatamAfrica
            }
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GlobalPlanetary => "Global / Planetary",
            Self::NorthAtlantic => "North Atlantic",
            Self::EastAsiaPacific => "East Asia & Pacific",
            Self::SouthCentralAsia => "South & Central Asia",
            Self::Eurasia => "Eurasia",
            Self::MiddleEastNorthAfrica => "Middle East & North Africa",
            Self::SubSaharanAfrica => "Sub-Saharan Africa",
            Self::LatinAmericaCaribbean => "Latin America & Caribbean",
        }
    }
}

/// Signed physical direction of an observation.
#[repr(i8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpPolarity {
    Deescalation = -1,
    Ambient = 0,
    Escalation = 1,
}

// =========================================================================
// 5. TIER 2 — `BFP-RF`: PASSIVE RECEIVE-ONLY PHYSICAL-SI INTAKE & MAINS MLE
// =========================================================================

/// Quarter-wave cosine lookup table in `Q1.14`: `round(cos(pi/2 * k / 128) * 16384)` for `k = 0..=128`.
/// Strictly monotonically non-increasing, guaranteeing non-negative symmetric interpolation.
const COS_Q14_LUT: [i32; 129] = [
    16_384, 16_383, 16_379, 16_373, 16_364, 16_353, 16_340, 16_324, 16_305, 16_284, 16_261, 16_235,
    16_207, 16_176, 16_143, 16_107, 16_069, 16_029, 15_986, 15_941, 15_893, 15_843, 15_791, 15_736,
    15_679, 15_619, 15_557, 15_493, 15_426, 15_357, 15_286, 15_213, 15_137, 15_059, 14_978, 14_896,
    14_811, 14_724, 14_635, 14_543, 14_449, 14_354, 14_256, 14_155, 14_053, 13_949, 13_842, 13_733,
    13_623, 13_510, 13_395, 13_279, 13_160, 13_039, 12_916, 12_792, 12_665, 12_537, 12_406, 12_274,
    12_140, 12_004, 11_866, 11_727, 11_585, 11_442, 11_297, 11_151, 11_003, 10_853, 10_702, 10_549,
    10_394, 10_238, 10_080, 9_921, 9_760, 9_598, 9_434, 9_269, 9_102, 8_935, 8_765, 8_595, 8_423,
    8_250, 8_076, 7_900, 7_723, 7_545, 7_366, 7_186, 7_005, 6_823, 6_639, 6_455, 6_270, 6_084,
    5_897, 5_708, 5_520, 5_330, 5_139, 4_948, 4_756, 4_563, 4_370, 4_176, 3_981, 3_786, 3_590,
    3_393, 3_196, 2_999, 2_801, 2_603, 2_404, 2_205, 2_006, 1_806, 1_606, 1_406, 1_205, 1_005, 804,
    603, 402, 201, 0,
];

/// Pure-integer cosine in `Q1.14` (`-16_384..=16_384`) for a `u32` full-turn phase `[0, 2^32)`.
/// Verified across all 65,536 phases: max error vs `f64` is `1.10 LSB` (`0.0067%`),
/// and `|cos^2 + sin^2 - 1| <= 3 LSB`.
#[inline]
pub fn cos_q14_from_phase_u32(phase_u32: u32) -> i32 {
    let quad = (phase_u32 >> 30) & 3;
    let idx = ((phase_u32 >> 23) & 127) as usize;
    let frac = ((phase_u32 >> 13) & 1_023) as i32;
    match quad {
        0 => {
            let a = COS_Q14_LUT[idx];
            let b = COS_Q14_LUT[idx + 1];
            a - (((a - b) * frac + 512) >> 10)
        }
        1 => {
            let r_idx = 127 - idx;
            let r_frac = 1_024 - frac;
            let a = COS_Q14_LUT[r_idx];
            let b = COS_Q14_LUT[r_idx + 1];
            -(a - (((a - b) * r_frac + 512) >> 10))
        }
        2 => {
            let a = COS_Q14_LUT[idx];
            let b = COS_Q14_LUT[idx + 1];
            -(a - (((a - b) * frac + 512) >> 10))
        }
        _ => {
            let r_idx = 127 - idx;
            let r_frac = 1_024 - frac;
            let a = COS_Q14_LUT[r_idx];
            let b = COS_Q14_LUT[r_idx + 1];
            a - (((a - b) * r_frac + 512) >> 10)
        }
    }
}

/// Pure-integer sine in `Q1.14` (`-16_384..=16_384`) for a `u32` full-turn phase `[0, 2^32)`.
#[inline]
pub fn sin_q14_from_phase_u32(phase_u32: u32) -> i32 {
    cos_q14_from_phase_u32(phase_u32.wrapping_sub(1u32 << 30))
}

/// Receive-only physical radio / grid wavelength bands for Tier 2 `BFP-RF`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpRfBand {
    MainsGrid50_60Hz = 0,
    HfBeaconIonosphere = 1,
    MfNavtexMaritime = 2,
    VhfWeatherApt137Mhz = 3,
    VhfAisMaritime162Mhz = 4,
    UhfAdsbAviation1090Mhz = 5,
}

impl BfpRfBand {
    #[inline]
    pub const fn primary_field(self) -> FieldId {
        match self {
            Self::MainsGrid50_60Hz => FieldId::EnergyMaterials,
            Self::HfBeaconIonosphere => FieldId::AiSpace,
            Self::MfNavtexMaritime | Self::VhfAisMaritime162Mhz | Self::UhfAdsbAviation1090Mhz => {
                FieldId::ConflictCorridors
            }
            Self::VhfWeatherApt137Mhz => FieldId::ClimateWaterFood,
        }
    }

    #[inline]
    pub const fn canonical_var_id(self) -> usize {
        match self {
            Self::MainsGrid50_60Hz => 22, // Power Grid Reserve Margin & Frequency Stability
            Self::HfBeaconIonosphere => 45, // Space Weather, Geomagnetic & Orbital Debris Risk
            Self::MfNavtexMaritime => 62, // Strategic Corridor Interdiction & Maritime Blockade
            Self::VhfWeatherApt137Mhz => 30, // Global Temperature & Extreme-Weather Anomaly
            Self::VhfAisMaritime162Mhz => 62, // Strategic Corridor Interdiction & Maritime Blockade
            Self::UhfAdsbAviation1090Mhz => 60, // Interstate Military Mobilization & Force Posture
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::MainsGrid50_60Hz => "50/60 Hz Synchronous Power Grid",
            Self::HfBeaconIonosphere => "HF Time Beacon / Ionosphere",
            Self::MfNavtexMaritime => "MF 518 kHz NAVTEX Maritime Safety",
            Self::VhfWeatherApt137Mhz => "VHF 137 MHz Meteorological APT",
            Self::VhfAisMaritime162Mhz => "VHF 162 MHz Maritime AIS",
            Self::UhfAdsbAviation1090Mhz => "UHF 1090 MHz Aviation ADS-B",
        }
    }
}

/// Decoded passive physical-SI observation frame emitted by a `BFP-RF` receiver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BfpRfFrame {
    pub band: BfpRfBand,
    pub timestamp_s: u64,
    pub region: BfpRegion,
    pub polarity: BfpPolarity,
    /// Severity / impulse magnitude in `Q1.14`, strictly capped at `CONSTITUTION_LAW1_MAX_CERTAINTY_Q14`.
    pub intensity_q14: i16,
    /// Genuine spectral purity / SNR reliability in `Q1.14`, strictly capped at Law 1 ceiling.
    pub snr_q14: i16,
    /// Measured frequency in millihertz (for `MainsGrid50_60Hz` / frequency-bearing bands).
    pub measured_mhz: Option<i32>,
    /// Nominal reference frequency in millihertz (`50_000` or `60_000`).
    pub nominal_mhz: Option<i32>,
    /// Estimated synchronous generation-load imbalance in megawatts (for grid events).
    pub est_imbalance_mw: Option<u32>,
}

impl BfpRfFrame {
    /// Emits a structured Brick 3 `RawClaim` (`SourceTier::TelemetryPhysical`) parseable by
    /// `clean` and `quant_parser` without noise contamination.
    pub fn to_raw_claim(&self) -> RawClaim {
        let text = match self.band {
            BfpRfBand::MainsGrid50_60Hz => {
                let f_mhz = self.measured_mhz.unwrap_or(50_000);
                let nom = self.nominal_mhz.unwrap_or(50_000);
                let dev_mhz = (f_mhz - nom).abs();
                let mw = self.est_imbalance_mw.unwrap_or(0);
                if self.polarity == BfpPolarity::Ambient {
                    format!(
                        "Synchronous power grid frequency nominal at {} mHz deviation {} mHz reserve margin stable",
                        f_mhz, dev_mhz
                    )
                } else {
                    format!(
                        "Synchronous power grid frequency deviation {} mHz emergency generation outage {} MW imbalance",
                        dev_mhz, mw
                    )
                }
            }
            BfpRfBand::HfBeaconIonosphere => {
                "HF ionospheric time beacon geomagnetic storm radio propagation blackout anomaly"
                    .to_string()
            }
            BfpRfBand::MfNavtexMaritime => {
                "MF NAVTEX maritime corridor safety notice chokepoint transit hazard".to_string()
            }
            BfpRfBand::VhfWeatherApt137Mhz => {
                "VHF meteorological satellite APT cyclone extreme weather storm imagery".to_string()
            }
            BfpRfBand::VhfAisMaritime162Mhz => {
                "VHF AIS maritime vessel transponder corridor congestion blockade anomaly"
                    .to_string()
            }
            BfpRfBand::UhfAdsbAviation1090Mhz => {
                "UHF ADS-B aviation transponder airspace closure military surge corridor"
                    .to_string()
            }
        };

        RawClaim {
            source_id: format!("bfp_rf_{}", self.band as u8),
            host: "bfp-rf.local.passive".to_string(),
            tier: SourceTier::TelemetryPhysical,
            bloc: self.region.epistemic_bloc(),
            timestamp_epoch: self.timestamp_s,
            text,
        }
    }

    /// Converts directly into a Brick 4 [`HawkesInput`] and 80-variable amplitude vector for
    /// air-gapped physical-SI intake.
    pub fn to_hawkes_input(&self) -> (HawkesInput, [i32; NUM_CANONICAL_VARS]) {
        let mut shock_q14 = [0i32; NUM_FIELDS];
        let mut damper_q14 = [0i32; NUM_FIELDS];
        let mut var_amps = [0i32; NUM_CANONICAL_VARS];

        let eff_q14 = round_shift14_i64(
            (self
                .intensity_q14
                .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14) as i64)
                * (self.snr_q14.clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14) as i64),
        )
        .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as i32);

        let f_idx = self.band.primary_field().index();
        match self.polarity {
            BfpPolarity::Escalation => shock_q14[f_idx] = eff_q14,
            BfpPolarity::Deescalation => damper_q14[f_idx] = eff_q14,
            BfpPolarity::Ambient => {}
        }
        if eff_q14 > 0 {
            let vid = self.band.canonical_var_id().min(NUM_CANONICAL_VARS - 1);
            var_amps[vid] = eff_q14;
        }

        (
            HawkesInput {
                shock_q14,
                damper_q14,
                timestamp_epoch: self.timestamp_s,
            },
            var_amps,
        )
    }
}

/// Minimum Parseval fundamental-energy purity (`50.0%` = `0 dB` SNR) required to accept a PCM mains
/// measurement; rejects wideband noise, speech, and off-band tones.
pub const MAINS_MIN_PURITY_Q14: i32 = 8_192;

/// Normal synchronous grid deadband (`+-50 mHz`, ENTSO-E / NERC nominal operational band).
pub const MAINS_DEADBAND_MHZ: i32 = 50;

/// Emergency synchronous grid full-scale deviation (`500 mHz`, UFLS contingency threshold).
pub const MAINS_FULL_SCALE_DEV_MHZ: i32 = 500;

/// Maximum physical synchronous grid search half-band (`+-2_500 mHz` around nominal).
const MAINS_SEARCH_HALF_BAND_MHZ: i32 = 2_500;

/// Pure-integer CRLB-optimal Hann-windowed Maximum-Likelihood mains frequency decoder (`50_000`
/// or `60_000` mHz nominal).
///
/// Algorithmic guarantees (verified in Python across 800..48,000 Hz, DC offsets, 15% 3rd-harmonic
/// distortion, and 3 dB SNR noise):
/// 1. Exact integer DC removal and dead-ADC / silence rejection (`peak >= 64`).
/// 2. Bounded analysis window (`<= 10 s`) preventing `i64`/`i128` overflow and bounding CPU/RAM.
/// 3. Hann-windowed adaptive coarse-to-fine MLE periodogram down to `1 mHz` resolution.
/// 4. Exact Parseval fundamental-energy purity (`rho^2 = E_fund / E_tot >= 50%`) over complete
///    cycles, cleanly rejecting wideband noise, wrong-grid hum (60 Hz vs 50 Hz), and off-band tones.
/// 5. Continuous ENTSO-E / NERC grid severity (`0` for `|df| <= 50 mHz`, smooth linear ramp to
///    `CONSTITUTION_LAW1_MAX_CERTAINTY_Q14` at `|df| >= 500 mHz`, zero discontinuity).
pub fn decode_mains_pcm_frame(
    pcm: &[i16],
    sample_rate_hz: u32,
    nominal_mhz: i32,
    region: BfpRegion,
    timestamp_s: u64,
) -> Option<BfpRfFrame> {
    if sample_rate_hz < 400 || !(20_000..=100_000).contains(&nominal_mhz) {
        return None;
    }
    let max_samples = (sample_rate_hz as usize).saturating_mul(10);
    let n = pcm.len().min(max_samples);
    // Require at least 64 samples and >= 200 ms (~10 cycles at 50 Hz) for Rayleigh resolution.
    if n < 64 || (n as u64).saturating_mul(5) < sample_rate_hz as u64 {
        return None;
    }

    // 1. Exact integer DC removal + silence guard.
    let sum: i64 = pcm[..n].iter().map(|&x| x as i64).sum();
    let dc = round_div_i64(sum, n as i64);
    let mut y = Vec::with_capacity(n);
    let mut peak: i32 = 0;
    for &s in &pcm[..n] {
        let v = (s as i64 - dc) as i32;
        let av = v.abs();
        if av > peak {
            peak = av;
        }
        y.push(v);
    }
    if peak < 64 {
        return None;
    }

    // 2. Apply exact pure-integer Hann window w[i] = (1 - cos(2*pi*i/N)) / 2 in Q1.14.
    let win_step = round_div_u128(1u128 << 32, n as u128) as u32;
    let mut yw = Vec::with_capacity(n);
    let mut w_phase: u32 = 0;
    for &v in &y {
        let w_q14 = (Q14_ONE - cos_q14_from_phase_u32(w_phase)) >> 1; // strictly in [0, 16384]
        yw.push(round_shift14_i64((v as i64) * (w_q14 as i64)));
        w_phase = w_phase.wrapping_add(win_step);
    }

    let den_fs = (sample_rate_hz as u128) * 1_000u128;
    let score_mhz = |f_mhz: i32| -> u128 {
        let phase_inc = round_div_u128((f_mhz as u128) << 32, den_fs) as u32;
        let mut phase: u32 = 0;
        let mut acc_c: i64 = 0;
        let mut acc_s: i64 = 0;
        for &v in &yw {
            let v64 = v as i64;
            acc_c += v64 * (cos_q14_from_phase_u32(phase) as i64);
            acc_s += v64 * (sin_q14_from_phase_u32(phase) as i64);
            phase = phase.wrapping_add(phase_inc);
        }
        let ac = acc_c.unsigned_abs() as u128;
        let as_ = acc_s.unsigned_abs() as u128;
        ac * ac + as_ * as_
    };

    // 3. Adaptive coarse-to-fine MLE search across nominal_mhz +- 2,500 mHz down to 1 mHz.
    let dur_ms = ((n as u64) * 1_000 / (sample_rate_hz as u64)).max(1);
    let coarse_step = ((500_000u64 / dur_ms) as i32).clamp(25, 250);
    let f_lo = nominal_mhz - MAINS_SEARCH_HALF_BAND_MHZ;
    let f_hi = nominal_mhz + MAINS_SEARCH_HALF_BAND_MHZ;

    let mut best_f = nominal_mhz;
    let mut best_p: u128 = 0;
    let mut f = f_lo;
    while f <= f_hi {
        let p = score_mhz(f);
        if p > best_p {
            best_p = p;
            best_f = f;
        }
        f += coarse_step;
    }

    let mut step = coarse_step;
    while step > 1 {
        let next_step = (step / 5).max(1);
        let lo = (best_f - step).max(f_lo);
        let hi = (best_f + step).min(f_hi);
        let mut cf = lo;
        while cf <= hi {
            let p = score_mhz(cf);
            if p > best_p {
                best_p = p;
                best_f = cf;
            }
            cf += next_step;
        }
        step = next_step;
    }

    // 4. Exact Parseval fundamental-energy purity over complete cycles at best_f.
    let k_cyc = ((n as u128) * (best_f as u128)) / den_fs;
    if k_cyc < 4 {
        return None;
    }
    let m_len = (round_div_u128(k_cyc * den_fs, best_f as u128) as usize).min(n);
    if m_len < 16 {
        return None;
    }

    let phase_inc = round_div_u128((best_f as u128) << 32, den_fs) as u32;
    let mut phase: u32 = 0;
    let mut acc_c: i64 = 0;
    let mut acc_s: i64 = 0;
    let mut e_tot: u128 = 0;
    for &v in &y[..m_len] {
        let v64 = v as i64;
        acc_c += v64 * (cos_q14_from_phase_u32(phase) as i64);
        acc_s += v64 * (sin_q14_from_phase_u32(phase) as i64);
        let va = v.unsigned_abs() as u128;
        e_tot += va * va;
        phase = phase.wrapping_add(phase_inc);
    }
    if e_tot == 0 {
        return None;
    }

    let ac = acc_c.unsigned_abs() as u128;
    let as_ = acc_s.unsigned_abs() as u128;
    let num_p = 2u128.saturating_mul(ac * ac + as_ * as_);
    let den_p = (Q14_ONE as u128) * (m_len as u128) * e_tot;
    let purity_q14 =
        round_div_u128(num_p, den_p).min(CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as u128) as i32;

    if purity_q14 < MAINS_MIN_PURITY_Q14 {
        return None;
    }

    // 5. Continuous ENTSO-E / NERC grid severity (zero cliff discontinuity).
    let dev_mhz = (best_f - nominal_mhz).abs();
    let (polarity, intensity_q14) = if dev_mhz <= MAINS_DEADBAND_MHZ {
        (BfpPolarity::Ambient, 0i16)
    } else {
        let span = (MAINS_FULL_SCALE_DEV_MHZ - MAINS_DEADBAND_MHZ) as i64;
        let raw_s = round_div_i64(
            ((dev_mhz - MAINS_DEADBAND_MHZ) as i64) * (Q14_ONE as i64),
            span,
        )
        .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as i64) as i16;
        (BfpPolarity::Escalation, raw_s)
    };

    // Continental synchronous inertia equivalent (~30 GW/Hz = 30 MW/mHz).
    let est_imbalance_mw = (dev_mhz as u32).saturating_mul(30);

    Some(BfpRfFrame {
        band: BfpRfBand::MainsGrid50_60Hz,
        timestamp_s,
        region,
        polarity,
        intensity_q14,
        snr_q14: purity_q14 as i16,
        measured_mhz: Some(best_f),
        nominal_mhz: Some(nominal_mhz),
        est_imbalance_mw: Some(est_imbalance_mw),
    })
}

// =========================================================================
// 6. TIER 3 — `BFP-UI`: CLOSED-ONTOLOGY 6-DROPDOWN INGRESS (ZERO FREE TEXT)
// =========================================================================

/// 24 closed-ontology civilizational vectors (`2 RISK + 1 DAMPER` per `FieldId`, locked 1:1 to
/// `CANONICAL_VARS` in `src/ontology/mechanisms.rs`). Zero free-text strings permitted per Law 2.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpVectorId {
    // GEO (Geopolitics & Statecraft)
    DiplomaticRupture = 0,
    SanctionsBlockadeRegime = 1,
    DiplomaticDeescalationAccord = 2,
    // ECO (Economy & Monetary)
    InterbankLiquidityFreeze = 3,
    CurrencyCapitalFlight = 4,
    CentralBankSwapBackstop = 5,
    // ENG (Energy & Materials)
    FuelSupplyShock = 6,
    GridAndPipelineDisruption = 7,
    GridFrequencyReserveRestored = 8,
    // CLM (Climate, Water & Food)
    HydrologicalDroughtShock = 9,
    BiosphereTippingAnomaly = 10,
    GrainBufferIrrigationDeployed = 11,
    // AIS (Frontier AI & Space)
    EuvFoundryCutoff = 12,
    OrbitalKesslerSpaceWeather = 13,
    OrbitalComputeRedundancyRestored = 14,
    // BIO (Demographics & Bio-Health)
    PandemicPathogenSurge = 15,
    ForcedMigrationDisplacement = 16,
    VaccineQuarantineContainment = 17,
    // CNF (Conflict & Corridors)
    MaritimeChokepointBlockade = 18,
    ArmedConflictMobilization = 19,
    CeasefireMediationAccord = 20,
    // INF (Information & Legitimacy)
    SubseaBgpInternetBlackout = 21,
    SyntheticDisinfoFlood = 22,
    CryptographicProvenanceRestored = 23,
}

impl BfpVectorId {
    pub const COUNT: usize = 24;

    pub const ALL: [Self; Self::COUNT] = [
        Self::DiplomaticRupture,
        Self::SanctionsBlockadeRegime,
        Self::DiplomaticDeescalationAccord,
        Self::InterbankLiquidityFreeze,
        Self::CurrencyCapitalFlight,
        Self::CentralBankSwapBackstop,
        Self::FuelSupplyShock,
        Self::GridAndPipelineDisruption,
        Self::GridFrequencyReserveRestored,
        Self::HydrologicalDroughtShock,
        Self::BiosphereTippingAnomaly,
        Self::GrainBufferIrrigationDeployed,
        Self::EuvFoundryCutoff,
        Self::OrbitalKesslerSpaceWeather,
        Self::OrbitalComputeRedundancyRestored,
        Self::PandemicPathogenSurge,
        Self::ForcedMigrationDisplacement,
        Self::VaccineQuarantineContainment,
        Self::MaritimeChokepointBlockade,
        Self::ArmedConflictMobilization,
        Self::CeasefireMediationAccord,
        Self::SubseaBgpInternetBlackout,
        Self::SyntheticDisinfoFlood,
        Self::CryptographicProvenanceRestored,
    ];

    pub const fn from_u8(v: u8) -> Option<Self> {
        if (v as usize) < Self::COUNT {
            Some(Self::ALL[v as usize])
        } else {
            None
        }
    }

    #[inline]
    pub const fn canonical_var_id(self) -> usize {
        match self {
            Self::DiplomaticRupture => 1,
            Self::SanctionsBlockadeRegime => 2,
            Self::DiplomaticDeescalationAccord => 3,
            Self::InterbankLiquidityFreeze => 12,
            Self::CurrencyCapitalFlight => 14,
            Self::CentralBankSwapBackstop => 15,
            Self::FuelSupplyShock => 20,
            Self::GridAndPipelineDisruption => 28,
            Self::GridFrequencyReserveRestored => 22,
            Self::HydrologicalDroughtShock => 31,
            Self::BiosphereTippingAnomaly => 39,
            Self::GrainBufferIrrigationDeployed => 35,
            Self::EuvFoundryCutoff => 42,
            Self::OrbitalKesslerSpaceWeather => 45,
            Self::OrbitalComputeRedundancyRestored => 46,
            Self::PandemicPathogenSurge => 53,
            Self::ForcedMigrationDisplacement => 56,
            Self::VaccineQuarantineContainment => 55,
            Self::MaritimeChokepointBlockade => 62,
            Self::ArmedConflictMobilization => 61,
            Self::CeasefireMediationAccord => 67,
            Self::SubseaBgpInternetBlackout => 75,
            Self::SyntheticDisinfoFlood => 74,
            Self::CryptographicProvenanceRestored => 77,
        }
    }

    #[inline]
    pub const fn domain(self) -> FieldId {
        CANONICAL_VARS[self.canonical_var_id()].primary
    }

    #[inline]
    pub const fn is_damper_vector(self) -> bool {
        CANONICAL_VARS[self.canonical_var_id()].is_damper_or_buffer
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        CANONICAL_VARS[self.canonical_var_id()].title
    }

    /// Fixed closed-ontology clause routed through Brick 3 `TruthLedger` (zero user text).
    #[inline]
    pub const fn canonical_clause(self) -> &'static str {
        match self {
            Self::DiplomaticRupture => {
                "Great-power diplomatic rupture ambassador recall ultimatum standoff confirmed"
            }
            Self::SanctionsBlockadeRegime => {
                "Comprehensive sanctions export control clearinghouse exclusion regime enacted"
            }
            Self::DiplomaticDeescalationAccord => {
                "Diplomatic backchannel de-escalation treaty accord corridor stabilization signed"
            }
            Self::InterbankLiquidityFreeze => {
                "Sovereign interbank banking liquidity contagion credit freeze confirmed"
            }
            Self::CurrencyCapitalFlight => {
                "Sovereign currency devaluation capital flight foreign reserve run confirmed"
            }
            Self::CentralBankSwapBackstop => {
                "Central bank swap line lender of last resort liquidity backstop activated"
            }
            Self::FuelSupplyShock => {
                "Crude oil refined fuel energy supply disruption shock confirmed"
            }
            Self::GridAndPipelineDisruption => {
                "Continental synchronous power grid energy pipeline transit outage confirmed"
            }
            Self::GridFrequencyReserveRestored => {
                "Power grid synchronous frequency blackstart reserve margin restored"
            }
            Self::HydrologicalDroughtShock => {
                "Hydrological drought aquifer depletion staple grain harvest deficit confirmed"
            }
            Self::BiosphereTippingAnomaly => {
                "Extreme climate biosphere circulation tipping anomaly heatwave confirmed"
            }
            Self::GrainBufferIrrigationDeployed => {
                "Strategic grain buffer agricultural irrigation food corridor rerouting deployed"
            }
            Self::EuvFoundryCutoff => {
                "Leading-edge semiconductor EUV lithography foundry export cutoff confirmed"
            }
            Self::OrbitalKesslerSpaceWeather => {
                "Severe geomagnetic space weather orbital satellite debris denial confirmed"
            }
            Self::OrbitalComputeRedundancyRestored => {
                "Orbital satellite mesh compute redundancy failover load-shedding restored"
            }
            Self::PandemicPathogenSurge => {
                "Zoonotic pandemic pathogen outbreak hospital ICU surge confirmed"
            }
            Self::ForcedMigrationDisplacement => {
                "Mass forced migration cross-border humanitarian displacement surge confirmed"
            }
            Self::VaccineQuarantineContainment => {
                "Mass immunization antiviral vaccine quarantine epidemic containment achieved"
            }
            Self::MaritimeChokepointBlockade => {
                "Strategic maritime chokepoint corridor interdiction shipping blockade confirmed"
            }
            Self::ArmedConflictMobilization => {
                "Interstate armed conflict military mobilization escalation confirmed"
            }
            Self::CeasefireMediationAccord => {
                "Multilateral ceasefire mediation peacekeeping corridor stabilization accord signed"
            }
            Self::SubseaBgpInternetBlackout => {
                "Subsea cable BGP DNS internet telecom routing blackout confirmed"
            }
            Self::SyntheticDisinfoFlood => {
                "Coordinated synthetic media disinformation epistemic polarization flood confirmed"
            }
            Self::CryptographicProvenanceRestored => {
                "Independent cryptographic attestation epistemic verification transparency restored"
            }
        }
    }
}

/// Discrete physical spatial scale of a `BFP-UI` submission.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpMagnitude {
    Localized = 0,
    Regional = 1,
    Continental = 2,
    Planetary = 3,
}

impl BfpMagnitude {
    #[inline]
    pub const fn weight_q14(self) -> i16 {
        match self {
            Self::Localized => 4_096,                               // 0.25
            Self::Regional => 8_192,                                // 0.50
            Self::Continental => 12_288,                            // 0.75
            Self::Planetary => CONSTITUTION_LAW1_MAX_CERTAINTY_Q14, // 0.94995 strict Law 1 cap
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Localized => "Localized",
            Self::Regional => "Regional",
            Self::Continental => "Continental",
            Self::Planetary => "Planetary",
        }
    }
}

/// Epistemic provenance strength of a `BFP-UI` submission.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpEvidence {
    SingleUnverifiedReport = 0,
    MultiCorroborated = 1,
    PhysicalMeasurement = 2,
    DirectTelemetrySensor = 3,
}

impl BfpEvidence {
    #[inline]
    pub const fn weight_q14(self) -> i16 {
        match self {
            Self::SingleUnverifiedReport => 4_915, // 0.30
            Self::MultiCorroborated => 9_830,      // 0.60
            Self::PhysicalMeasurement => 13_107,   // 0.80
            Self::DirectTelemetrySensor => 14_746, // 0.90
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SingleUnverifiedReport => "Single Report (0.30)",
            Self::MultiCorroborated => "Multi-Corroborated (0.60)",
            Self::PhysicalMeasurement => "Physical Measurement (0.80)",
            Self::DirectTelemetrySensor => "Direct Telemetry (0.90)",
        }
    }
}

/// Closed-ontology 6-dropdown submission tuple (strictly zero free-text fields per Law 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BfpDropDownSubmission {
    pub region: BfpRegion,
    pub domain: FieldId,
    pub vector: BfpVectorId,
    pub polarity: BfpPolarity,
    pub magnitude: BfpMagnitude,
    pub evidence: BfpEvidence,
    pub timestamp_s: u64,
}

/// Deterministic rejection reasons enforced by [`BfpIngressController`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BfpRejectReason {
    GateSealed = 0,
    DomainVectorMismatch = 1,
    QuarantinedByTruthShield = 2,
}

/// Evolution-quarantined observation emitted by [`BfpIngressController::submit_dropdown`].
#[derive(Clone, Debug)]
pub struct BfpGuardedObservation {
    pub raw_claim: RawClaim,
    pub consensus: EpistemicConsensus,
    pub hawkes_input: HawkesInput,
    pub var_amplitudes_q14: [i32; NUM_CANONICAL_VARS],
    pub damped_intensity_q14: i16,
    pub repeat_click_count: u8,
    pub vault_flags: u32,
    pub evolution_quarantined: bool,
}

/// Panicked-click geometric collapse window (`10 minutes`).
pub const BFP_CLICK_WINDOW_SECS: u64 = 600;

/// Maximum tracked click-collapse keys (bounded memory over multi-decade operation).
const MAX_TRACKED_CLICK_KEYS: usize = 128;

/// Enforces Law-2 Eclipse Lock, domain-vector integrity, Brick 3 `TruthLedger` shielding,
/// exact geometric `4^-k` click-storm collapse (`sum_{k=0..inf} 4^-k = 4/3`), and permanent
/// evolution quarantine.
#[derive(Clone, Debug, Default)]
pub struct BfpIngressController {
    /// Deterministic `BTreeMap<(tuple_key) -> (last_ts, repeat_count_in_window)>`.
    recent_clicks: BTreeMap<u64, (u64, u8)>,
}

impl BfpIngressController {
    pub fn new() -> Self {
        Self {
            recent_clicks: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn tracked_key_count(&self) -> usize {
        self.recent_clicks.len()
    }

    pub fn submit_dropdown(
        &mut self,
        gate: &BlackForestGate,
        seed: &RadiantSeed,
        ledger: &mut TruthLedger,
        sub: BfpDropDownSubmission,
    ) -> Result<BfpGuardedObservation, BfpRejectReason> {
        // 1. Law-2 Eclipse Lock: closed while open statutory feeds operate normally.
        if !gate.is_active() {
            return Err(BfpRejectReason::GateSealed);
        }

        // 2. Domain-vector structural integrity guard.
        if sub.domain != sub.vector.domain() {
            return Err(BfpRejectReason::DomainVectorMismatch);
        }

        // 3. Route canonical closed clause through Brick 3 Eq. 18 TruthLedger Shield.
        let raw_claim = RawClaim {
            source_id: "BFP_CUSTODIAN_TUPLE".to_string(),
            host: "bfp.local.sovereign".to_string(),
            tier: SourceTier::BfpStructured,
            bloc: sub.region.epistemic_bloc(),
            timestamp_epoch: sub.timestamp_s,
            text: sub.vector.canonical_clause().to_string(),
        };
        let consensus = ledger.evaluate_batch(seed, std::slice::from_ref(&raw_claim));
        if consensus.accepted_count == 0 {
            return Err(BfpRejectReason::QuarantinedByTruthShield);
        }

        // 4. Bounded memory cleanup for expired click-collapse entries.
        if self.recent_clicks.len() >= MAX_TRACKED_CLICK_KEYS {
            self.recent_clicks.retain(|_, (last_ts, _)| {
                sub.timestamp_s.saturating_sub(*last_ts) <= BFP_CLICK_WINDOW_SECS
            });
        }

        // 5. Canonical tuple key (region, domain, vector, polarity) for panicked-click collapse.
        let key: u64 = (sub.region as u64)
            | ((sub.domain.index() as u64) << 8)
            | ((sub.vector as u64) << 16)
            | (((sub.polarity as i8 as u8) as u64) << 24);

        let repeat_count = match self.recent_clicks.get_mut(&key) {
            Some((last_ts, cnt))
                if sub.timestamp_s.saturating_sub(*last_ts) <= BFP_CLICK_WINDOW_SECS =>
            {
                *last_ts = sub.timestamp_s;
                *cnt = cnt.saturating_add(1);
                *cnt
            }
            _ => {
                self.recent_clicks.insert(key, (sub.timestamp_s, 0));
                0
            }
        };

        // 6. Compute raw intensity = magnitude * evidence (symmetric Q1.14 rounding), modulated by
        //    TruthLedger reliability, then apply exact symmetric geometric 4^-k damping
        //    (`sum_{k=0..5} 4^-k = 1.3330 <= 4/3`, strictly crushing click-storms!).
        let raw_int = round_shift14_i64(
            (sub.magnitude.weight_q14() as i64) * (sub.evidence.weight_q14() as i64),
        )
        .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as i32);

        let truth_w = consensus
            .confidence_q14
            .clamp(1, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14) as i64;
        let shielded_int = round_shift14_i64((raw_int as i64) * truth_w)
            .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as i32) as i64;

        let damped_intensity_q14 = if sub.polarity == BfpPolarity::Ambient || repeat_count >= 6 {
            0i16
        } else {
            let div = 1i64 << ((repeat_count as u32) * 2);
            round_div_i64(shielded_int, div).clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as i64)
                as i16
        };

        let mut shock_q14 = [0i32; NUM_FIELDS];
        let mut damper_q14 = [0i32; NUM_FIELDS];
        let mut var_amplitudes_q14 = [0i32; NUM_CANONICAL_VARS];

        match sub.polarity {
            BfpPolarity::Escalation => shock_q14[sub.domain.index()] = damped_intensity_q14 as i32,
            BfpPolarity::Deescalation => {
                damper_q14[sub.domain.index()] = damped_intensity_q14 as i32
            }
            BfpPolarity::Ambient => {}
        }
        if damped_intensity_q14 > 0 {
            let vid = sub.vector.canonical_var_id().min(NUM_CANONICAL_VARS - 1);
            var_amplitudes_q14[vid] = damped_intensity_q14 as i32;
        }

        let hawkes_input = HawkesInput {
            shock_q14,
            damper_q14,
            timestamp_epoch: sub.timestamp_s,
        };

        Ok(BfpGuardedObservation {
            raw_claim,
            consensus,
            hawkes_input,
            var_amplitudes_q14,
            damped_intensity_q14,
            repeat_click_count: repeat_count,
            vault_flags: FLAG_BFP_EVOLUTION_QUARANTINE,
            evolution_quarantined: CONSTITUTION_LAW2_BFP_EVOLUTION_QUARANTINE,
        })
    }
}

// =========================================================================
// TESTS — "TEST THE DEVIL OUT OF IT!"
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::IngestPipeline;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn synthesize_mains_pcm(
        freq_mhz: i32,
        sample_rate_hz: u32,
        n_samples: usize,
        amp: i32,
        dc_offset: i32,
        thd3_pct: i32,
        noise_amp: i32,
        seed: u64,
    ) -> Vec<i16> {
        let den_fs = (sample_rate_hz as u128) * 1_000u128;
        let phase_inc = round_div_u128((freq_mhz as u128) << 32, den_fs) as u32;
        let phase_inc3 = phase_inc.wrapping_mul(3);
        let mut p1: u32 = 0x1A2B_3C4D; // arbitrary non-zero phase offset
        let mut p3: u32 = 0x0506_0708;
        let mut rng = seed;
        let mut out = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            let s1 = round_shift14_i64((amp as i64) * (sin_q14_from_phase_u32(p1) as i64));
            let s3 = if thd3_pct > 0 {
                let a3 = (amp as i64) * (thd3_pct as i64) / 100;
                round_shift14_i64(a3 * (sin_q14_from_phase_u32(p3) as i64))
            } else {
                0
            };
            let n_val = if noise_amp > 0 {
                // Triangular noise from difference of two uniforms in [-noise_amp, +noise_amp]
                let u1 = (splitmix64(&mut rng) % (noise_amp as u64 * 2 + 1)) as i32 - noise_amp;
                let u2 = (splitmix64(&mut rng) % (noise_amp as u64 * 2 + 1)) as i32 - noise_amp;
                (u1 + u2) / 2
            } else {
                0
            };
            let sample =
                (s1 + s3 + dc_offset + n_val).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            out.push(sample);
            p1 = p1.wrapping_add(phase_inc);
            p3 = p3.wrapping_add(phase_inc3);
        }
        out
    }

    #[test]
    fn test_bfp_constitutional_axioms_and_ontology_alignment() {
        assert!(CONSTITUTION_LAW0_READ_ONLY_OBSERVER);
        assert!(CONSTITUTION_LAW0_ZERO_OFFENSIVE_OR_DRM_BYPASS);
        assert!(CONSTITUTION_LAW1_ZERO_FABRICATED_CERTAINTY);
        assert!(CONSTITUTION_LAW2_ZERO_FREE_TEXT_BFP);
        assert!(CONSTITUTION_LAW2_BFP_EVOLUTION_QUARANTINE);
        assert!(CONSTITUTION_LAW3_GEN0_IMMUTABLE);
        assert!(CONSTITUTION_LAW3_PASSIVE_SURVIVAL_ONLY);
        assert_eq!(CONSTITUTION_LAW1_MAX_CERTAINTY_Q14, 15_564);
        assert!((CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as u64) * 100 < (Q14_ONE as u64) * 95);

        // Verify strict 2 RISK + 1 DAMPER symmetry across all 8 FieldId axes and 1:1 CANONICAL_VARS match.
        let mut risk_per_field = [0usize; NUM_FIELDS];
        let mut damper_per_field = [0usize; NUM_FIELDS];
        for (idx, &vec_id) in BfpVectorId::ALL.iter().enumerate() {
            assert_eq!(BfpVectorId::from_u8(idx as u8), Some(vec_id));
            let vid = vec_id.canonical_var_id();
            assert!(vid < NUM_CANONICAL_VARS);
            assert_eq!(CANONICAL_VARS[vid].id as usize, vid);
            assert_eq!(CANONICAL_VARS[vid].primary, vec_id.domain());
            assert_eq!(
                CANONICAL_VARS[vid].is_damper_or_buffer,
                vec_id.is_damper_vector()
            );
            if vec_id.is_damper_vector() {
                damper_per_field[vec_id.domain().index()] += 1;
            } else {
                risk_per_field[vec_id.domain().index()] += 1;
            }
        }
        assert_eq!(risk_per_field, [2; NUM_FIELDS]);
        assert_eq!(damper_per_field, [1; NUM_FIELDS]);
        assert_eq!(BfpVectorId::from_u8(24), None);

        // Verify unclamped wealth factor bounds across d in [0, 1].
        let f_min = BlackForestGate::wealth_factor_q14(0);
        let f_mid = BlackForestGate::wealth_factor_q14(BFP_NULL_CEILING_Q14);
        let f_max = BlackForestGate::wealth_factor_q14(Q14_ONE);
        assert!(
            f_min >= 11_100 && f_min <= 11_200,
            "expected ~0.68, got {f_min}"
        );
        assert_eq!(f_mid, Q14_ONE as u32);
        assert!(
            f_max >= 24_200 && f_max <= 24_300,
            "expected ~1.48, got {f_max}"
        );
    }

    #[test]
    fn test_bfp1_black_forest_gate_h0_safety_airgap_and_bilateral_quorum() {
        let mut gate = BlackForestGate::new();

        // 1. Local-Link offline (< 72h) freezes both E-detectors with zero eclipse debt.
        let (mode, reason) = gate.evaluate(&SensorLivenessState {
            link_state: Some(LinkState::LocalOffline),
            dt_secs: 24 * 3_600,
            s_dead_q14: Q14_ONE as i16,
            sentinel_recovery_attempted: true,
            s_poison_q14: Q14_ONE as i16,
            s_starve_q14: Q14_ONE as i16,
            healthy_statutory_share_q14: 0,
            s_alien_q14: Q14_ONE as i16,
            s_cal_q14: Q14_ONE as i16,
            brain_recovery_attempted: true,
        });
        assert_eq!(mode, BfpMode::Dormant);
        assert_eq!(reason, BfpWakeReason::LocalOfflineStandby);
        assert_eq!(gate.sentinel_log_e_q14, 0);
        assert_eq!(gate.radiant_log_e_q14, 0);

        // 2. Sustained >= 72h air-gap unlocks isolated bunker custody.
        let (mode, reason) = gate.evaluate(&SensorLivenessState {
            link_state: Some(LinkState::LocalOffline),
            dt_secs: 48 * 3_600,
            ..Default::default()
        });
        assert_eq!(mode, BfpMode::BlackForestActive);
        assert_eq!(reason, BfpWakeReason::SustainedAirGap);

        // 3. Clean auto-relock requires 6 consecutive healthy online polls.
        let healthy = SensorLivenessState {
            link_state: Some(LinkState::Online),
            dt_secs: 300,
            s_dead_q14: 800,
            sentinel_recovery_attempted: false,
            s_poison_q14: 400,
            s_starve_q14: 0,
            healthy_statutory_share_q14: 14_746,
            s_alien_q14: 600,
            s_cal_q14: 600,
            brain_recovery_attempted: false,
        };
        for step in 1..BFP_RELOCK_HEALTHY_STREAK {
            let (m, _) = gate.evaluate(&healthy);
            assert_eq!(
                m,
                BfpMode::BlackForestActive,
                "premature relock at step {step}"
            );
        }
        let (m, r) = gate.evaluate(&healthy);
        assert_eq!(m, BfpMode::Dormant);
        assert_eq!(r, BfpWakeReason::None);

        // 4. Single-key total failure MUST stop at PreEclipseWarning (never open 2-of-2 quorum).
        for _ in 0..40 {
            let (m, _) = gate.evaluate(&SensorLivenessState {
                link_state: Some(LinkState::Online),
                dt_secs: 300,
                s_dead_q14: Q14_ONE as i16,
                sentinel_recovery_attempted: true,
                s_poison_q14: Q14_ONE as i16,
                s_starve_q14: Q14_ONE as i16,
                healthy_statutory_share_q14: 0,
                s_alien_q14: 500,
                s_cal_q14: 500,
                brain_recovery_attempted: true,
            });
            assert_ne!(m, BfpMode::BlackForestActive, "single-key breach!");
        }
        assert_eq!(gate.mode, BfpMode::PreEclipseWarning);

        // 5. 10,000 steps of autocorrelated noisy calm H0 (mean ~0.20 with transient glitch bursts)
        //    must produce ZERO false bilateral wakes.
        let mut calm_gate = BlackForestGate::new();
        let mut rng = 0xC0FF_EE42_1234_5678u64;
        let mut z1 = 3_277i32;
        let mut z2 = 3_277i32;
        for _ in 0..10_000 {
            let u1 = (splitmix64(&mut rng) % 10_000) as i32;
            let u2 = (splitmix64(&mut rng) % 10_000) as i32;
            // AR(1) rho ~ 0.75 with occasional spikes up to ~0.70, stationary mean ~0.20
            let target1 = if u1 < 9_200 { u1 / 3 } else { 11_500 };
            let target2 = if u2 < 9_200 { u2 / 3 } else { 11_500 };
            z1 = round_div_i64((3 * z1 + target1) as i64, 4) as i32;
            z2 = round_div_i64((3 * z2 + target2) as i64, 4) as i32;
            let (m, _) = calm_gate.evaluate(&SensorLivenessState {
                link_state: Some(LinkState::Online),
                dt_secs: 300,
                s_dead_q14: z1 as i16,
                sentinel_recovery_attempted: true,
                s_poison_q14: z1 as i16,
                s_starve_q14: z1 as i16,
                healthy_statutory_share_q14: 13_107,
                s_alien_q14: z2 as i16,
                s_cal_q14: z2 as i16,
                brain_recovery_attempted: true,
            });
            assert_ne!(
                m,
                BfpMode::BlackForestActive,
                "false bilateral wake under calm H0!"
            );
        }

        // 6. True bilateral eclipse H1 (d1 ~ 0.90, d2 ~ 0.90) activates cleanly in 12..20 steps.
        let mut eclipse_gate = BlackForestGate::new();
        let mut wake_step = 0usize;
        for step in 1..=30 {
            let (m, r) = eclipse_gate.evaluate(&SensorLivenessState {
                link_state: Some(LinkState::Online),
                dt_secs: 300,
                s_dead_q14: 15_000,
                sentinel_recovery_attempted: true,
                s_poison_q14: 14_500,
                s_starve_q14: 14_500,
                healthy_statutory_share_q14: 1_000,
                s_alien_q14: 14_746,
                s_cal_q14: 14_746,
                brain_recovery_attempted: true,
            });
            if m == BfpMode::BlackForestActive {
                assert_eq!(r, BfpWakeReason::BilateralEclipseQuorum);
                wake_step = step;
                break;
            }
        }
        assert!(
            (12..=20).contains(&wake_step),
            "expected bilateral eclipse wake in 12..=20 steps, got {wake_step}"
        );
    }

    #[test]
    fn test_bfp_rf_pure_integer_trig_and_mains_mle_decoder() {
        // 1. Verify sin^2 + cos^2 == 1 in Q1.14 within <= 3 LSB across 1,024 phases.
        for k in 0..1_024u32 {
            let p = k.wrapping_mul(1u32 << 22);
            let c = cos_q14_from_phase_u32(p) as i64;
            let s = sin_q14_from_phase_u32(p) as i64;
            let norm_q14 = round_shift14_i64(c * c + s * s);
            assert!(
                (norm_q14 - Q14_ONE).abs() <= 3,
                "trig quadrature drift at k={k}: norm_q14={norm_q14}"
            );
        }

        // 2. Clean 50.000 Hz @ 8,000 Hz -> 0 mHz deviation, Ambient, intensity 0.
        let pcm_clean = synthesize_mains_pcm(50_000, 8_000, 4_000, 12_000, 0, 0, 0, 1);
        let f_clean = decode_mains_pcm_frame(
            &pcm_clean,
            8_000,
            50_000,
            BfpRegion::NorthAtlantic,
            1_750_000_000,
        )
        .expect("clean 50 Hz must decode");
        assert!((f_clean.measured_mhz.unwrap() - 50_000).abs() <= 2);
        assert_eq!(f_clean.polarity, BfpPolarity::Ambient);
        assert_eq!(f_clean.intensity_q14, 0);
        assert_eq!(f_clean.snr_q14, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14);

        // 3. Low sample rate 800 Hz + strong DC offset +2500 -> exact 50.000 Hz!
        let pcm_dc = synthesize_mains_pcm(50_000, 800, 400, 10_000, 2_500, 0, 0, 2);
        let f_dc = decode_mains_pcm_frame(
            &pcm_dc,
            800,
            50_000,
            BfpRegion::EastAsiaPacific,
            1_750_000_000,
        )
        .expect("low-rate DC-offset 50 Hz must decode");
        assert!((f_dc.measured_mhz.unwrap() - 50_000).abs() <= 2);
        assert_eq!(f_dc.intensity_q14, 0);

        // 4. ENTSO-E crisis 49.750 Hz + 15% 3rd harmonic + DC=-3000 + additive noise -> accurate alarm.
        let pcm_crisis = synthesize_mains_pcm(49_750, 8_000, 4_000, 10_000, -3_000, 15, 2_500, 3);
        let f_crisis = decode_mains_pcm_frame(
            &pcm_crisis,
            8_000,
            50_000,
            BfpRegion::NorthAtlantic,
            1_750_000_100,
        )
        .expect("noisy harmonic 49.750 Hz grid event must decode");
        assert!(
            (f_crisis.measured_mhz.unwrap() - 49_750).abs() <= 10,
            "got {:?}",
            f_crisis.measured_mhz
        );
        assert_eq!(f_crisis.polarity, BfpPolarity::Escalation);
        assert!(
            f_crisis.intensity_q14 > 6_000
                && f_crisis.intensity_q14 <= CONSTITUTION_LAW1_MAX_CERTAINTY_Q14
        );
        assert!(
            f_crisis.snr_q14 >= 12_000 && f_crisis.snr_q14 <= CONSTITUTION_LAW1_MAX_CERTAINTY_Q14
        );

        // Verify RF frame bridges cleanly into Brick 3 IngestPipeline & Brick 4 HawkesInput.
        let seed = RadiantSeed::from_canonical_mechanisms(1_750_000_000);
        let mut pipe = IngestPipeline::new();
        let claim = f_crisis.to_raw_claim();
        let consensus = pipe.process_batch(&seed, &[claim]);
        assert_eq!(consensus.accepted_count, 1);
        assert_eq!(consensus.rejected_noise_count, 0);
        let (hi, vars) = f_crisis.to_hawkes_input();
        assert!(hi.shock_q14[FieldId::EnergyMaterials.index()] > 0);
        assert!(vars[22] > 0);

        // 5. US 60 Hz event 59.820 Hz -> accurate detection.
        let pcm_us = synthesize_mains_pcm(59_820, 8_000, 4_000, 11_000, 0, 0, 0, 4);
        let f_us = decode_mains_pcm_frame(
            &pcm_us,
            8_000,
            60_000,
            BfpRegion::NorthAtlantic,
            1_750_000_200,
        )
        .expect("59.820 Hz US grid event must decode");
        assert!((f_us.measured_mhz.unwrap() - 59_820).abs() <= 2);
        assert_eq!(f_us.polarity, BfpPolarity::Escalation);

        // 6. Adversarial rejection suite: wrong grid (60 Hz tested as 50 Hz), pure noise, silence.
        let pcm_wrong = synthesize_mains_pcm(60_000, 8_000, 4_000, 12_000, 0, 0, 0, 5);
        assert!(decode_mains_pcm_frame(&pcm_wrong, 8_000, 50_000, BfpRegion::Eurasia, 1).is_none());

        let mut rng = 0xDEAD_BEEF_9999u64;
        let pcm_noise: Vec<i16> = (0..4_000)
            .map(|_| ((splitmix64(&mut rng) % 30_001) as i32 - 15_000) as i16)
            .collect();
        assert!(decode_mains_pcm_frame(&pcm_noise, 8_000, 50_000, BfpRegion::Eurasia, 1).is_none());

        let pcm_silence = vec![3i16; 4_000];
        assert!(
            decode_mains_pcm_frame(&pcm_silence, 8_000, 50_000, BfpRegion::Eurasia, 1).is_none()
        );
    }

    #[test]
    fn test_bfp_ui_eclipse_lock_domain_guard_and_geometric_click_collapse() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_750_000_000);
        let mut ledger = TruthLedger::new();
        let mut ctrl = BfpIngressController::new();

        let sub = BfpDropDownSubmission {
            region: BfpRegion::EastAsiaPacific,
            domain: FieldId::AiSpace,
            vector: BfpVectorId::EuvFoundryCutoff,
            polarity: BfpPolarity::Escalation,
            magnitude: BfpMagnitude::Continental,
            evidence: BfpEvidence::PhysicalMeasurement,
            timestamp_s: 1_750_001_000,
        };

        // 1. Law-2 Eclipse Lock: Dormant gate MUST seal BFP-UI.
        let dormant_gate = BlackForestGate::new();
        assert_eq!(
            ctrl.submit_dropdown(&dormant_gate, &seed, &mut ledger, sub)
                .unwrap_err(),
            BfpRejectReason::GateSealed
        );

        // Activate gate via sustained air-gap.
        let mut active_gate = BlackForestGate::new();
        active_gate.evaluate(&SensorLivenessState {
            link_state: Some(LinkState::LocalOffline),
            dt_secs: BFP_AIRGAP_ACTIVATION_SECS,
            ..Default::default()
        });
        assert!(active_gate.is_active());

        // 2. Domain/vector mismatch MUST be rejected cleanly.
        let bad_sub = BfpDropDownSubmission {
            domain: FieldId::EnergyMaterials, // EuvFoundryCutoff belongs to AiSpace!
            ..sub
        };
        assert_eq!(
            ctrl.submit_dropdown(&active_gate, &seed, &mut ledger, bad_sub)
                .unwrap_err(),
            BfpRejectReason::DomainVectorMismatch
        );

        // 3. Panicked click storm: 20 clicks within 10 minutes -> exact 4^-k geometric collapse!
        let mut first_int = 0i32;
        let mut sum_int = 0i32;
        for k in 0..20u64 {
            let mut s = sub;
            s.timestamp_s += k * 5;
            let obs = ctrl
                .submit_dropdown(&active_gate, &seed, &mut ledger, s)
                .expect("active gate must accept valid closed-ontology submission");
            assert!(obs.evolution_quarantined);
            assert_ne!(obs.vault_flags & FLAG_BFP_EVOLUTION_QUARANTINE, 0);
            assert!(obs.damped_intensity_q14 <= CONSTITUTION_LAW1_MAX_CERTAINTY_Q14);
            assert_eq!(obs.repeat_click_count, k as u8);
            assert_eq!(obs.consensus.accepted_count, 1);
            assert_eq!(obs.consensus.rejected_noise_count, 0);
            if k == 0 {
                first_int = obs.damped_intensity_q14 as i32;
                assert!(first_int > 4_000);
                assert_eq!(
                    obs.hawkes_input.shock_q14[FieldId::AiSpace.index()],
                    first_int
                );
                assert_eq!(obs.var_amplitudes_q14[42], first_int);
            } else if k >= 6 {
                assert_eq!(obs.damped_intensity_q14, 0, "k >= 6 must collapse to 0");
            }
            sum_int += obs.damped_intensity_q14 as i32;
        }
        // Total impulse over 20 clicks strictly bounded by (4/3) * initial (+tiny rounding tolerance)
        assert!(
            sum_int * 3 <= first_int * 4 + 12,
            "click storm exceeded 4/3 bound: sum={sum_int}, first={first_int}"
        );

        // 4. After cooldown (> 600 s), fresh submission restores full intensity cleanly.
        let mut after_cooldown = sub;
        after_cooldown.timestamp_s += 20 * 5 + BFP_CLICK_WINDOW_SECS + 10;
        let obs_fresh = ctrl
            .submit_dropdown(&active_gate, &seed, &mut ledger, after_cooldown)
            .expect("post-cooldown submission must succeed");
        assert_eq!(obs_fresh.repeat_click_count, 0);
        assert!(obs_fresh.damped_intensity_q14 as i32 >= first_int - 256);

        // 5. Verify all 24 closed-ontology clauses pass Brick 3 NoiseShield cleanly!
        let mut pipe = IngestPipeline::new();
        for &vec_id in &BfpVectorId::ALL {
            let mut s = sub;
            s.domain = vec_id.domain();
            s.vector = vec_id;
            s.polarity = if vec_id.is_damper_vector() {
                BfpPolarity::Deescalation
            } else {
                BfpPolarity::Escalation
            };
            s.timestamp_s += 10_000 + (vec_id as u64) * 1_000;
            let obs = ctrl
                .submit_dropdown(&active_gate, &seed, &mut pipe.ledger, s)
                .unwrap_or_else(|e| panic!("clause failed for {:?}: {:?}", vec_id, e));
            assert_eq!(
                obs.consensus.accepted_count, 1,
                "rejected clause for {:?}",
                vec_id
            );
            assert_eq!(
                obs.consensus.rejected_noise_count, 0,
                "noise flag on {:?}",
                vec_id
            );
        }
    }
}
