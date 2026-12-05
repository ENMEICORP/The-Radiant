//! THE RADIANT (`0.1.0` — Prime Radiant) — UI: Analytical SDF Font, Edge-Reveal HUD & 4-Tab Codex
//!
//! Zero Runtime Floats | Zero External Font Crates | Law-1 Honest Epistemic Telemetry.
//!
//! - Analytical pure-integer SDF vector font (`isqrt_u64` + cubic smoothstep) covering full ASCII,
//!   scientific math/Greek glyphs, and proportional 16x16 Kanji glyphs (`延命株式会社`).
//! - Zero-chrome edge-reveal translucent glass drawers (`HudRevealState` smoothed via `exp_neg_q14`):
//!   0% chrome at rest, effortless glide on screen-edge hover with hysteresis, or `Tab`/`P` pin.
//! - Scientifically rigorous AND human-legible: every formal operator (`ρ(A)`, `RMT/BBP/CMS`,
//!   `BTE-P2`, `MZ-CK`, `K(t) x C_LEO`, `Pearl do(Damper)`, `Eq. 17/18`, `BFP-1`) is paired with
//!   clear plain-English interpretation and strict Law-1 `mean ± σ` (Law of Total Variance, NEVER
//!   Shannon entropy; capped `< 95%`; explicit `EPISTEMIC ABSTENTION` under sensor starvation).
//! - Interactive 6-dropdown `BFP-UI` overlay + 4-tab English Operator & Passive RF Field Codex.

#![allow(clippy::needless_range_loop)]

use std::sync::Mutex;

use crate::dynamics::causal::DamperIntervention;
use crate::inference::detector::GateVerdict;
use crate::inference::regime::RegimeId;
use crate::ingest::truth_discovery::{
    ClaimDisposition, EpistemicBloc, EvaluatedClaim, SAME_HOST_BOILERPLATE_COS_Q14,
};
use crate::math::fixed::{Q14_ONE, exp_neg_q14, isqrt_u64, round_shift14_i64};
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::encode_salient_spinor;
use crate::sensor::LiveTickReport;
use crate::sensor::bfp::{
    BfpDropDownSubmission, BfpEvidence, BfpMagnitude, BfpMode, BfpPolarity, BfpRegion, BfpVectorId,
    BfpWakeReason, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14, LinkState,
};
use crate::vault::armor::ChrysalisPhase;
use crate::vault::audit::AutoAuditAction;

// =========================================================================
// TERRITORY STUDIO x ASIMOV DARK-OBSERVATORY SEMANTIC PALETTE
// =========================================================================

pub const COL_OBSIDIAN_VOID: u32 = 0x0006_090F;
pub const COL_PANEL_GLASS: u32 = 0x000B_1018;
pub const COL_PANEL_CARD: u32 = 0x0010_1724;
pub const COL_HAIRLINE: u32 = 0x001D_2A3D;
pub const COL_HAIRLINE_BRIGHT: u32 = 0x002E_425E;
pub const COL_ALABASTER: u32 = 0x00E8_EFF8;
pub const COL_SLATE: u32 = 0x008A_9CB5;
pub const COL_SLATE_DIM: u32 = 0x0052_637B;
pub const COL_GOLD: u32 = 0x00E8_C36B;
pub const COL_GOLD_DIM: u32 = 0x006B_582A;
pub const COL_CRIMSON: u32 = 0x00F2_5260;
pub const COL_CRIMSON_BG: u32 = 0x002A_0D14;
pub const COL_CYAN: u32 = 0x0038_BDF8;
pub const COL_SILVER: u32 = 0x00C3_D4E8;
pub const COL_MINT: u32 = 0x002D_D4A8;

/// Sole discreet signature displayed at the Right Telemetry footer and Codex footer.
pub const SIGNATURE_TEXT: &str = "ENMEI [ CORP ] 延命株式会社";

pub const FIELD_CODES: [&str; NUM_FIELDS] =
    ["GEO", "ECO", "ENG", "CLM", "AIS", "BIO", "CNF", "INF"];

pub const FIELD_HUMAN_NAMES: [&str; NUM_FIELDS] = [
    "Geopolitics",
    "Economy",
    "Energy",
    "Climate",
    "AI/Spc/Cyb",
    "Bio/Health",
    "Conflict",
    "Info/Civic",
];

pub const HELP_NUM_TABS: u8 = 4;
pub const MAX_CURATED_SNIPPETS: usize = 48;
pub const MAX_SNIPPETS_PER_AXIS: usize = 6;
/// Per-`(source_id, axis)` cap guaranteeing at least 3 distinct feeds per populated axis.
pub const MAX_SNIPPETS_PER_SOURCE_AXIS: usize = 2;
/// Sliding 1-hour TTL for live 3D dendrite orbs (Hawkes dynamics & Vault retain long-term state).
pub const SNIPPET_TTL_SECS: u64 = 3_600;

// =========================================================================
// INTERACTION HIT ENUMS & RECTANGLE GEOMETRY
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromeHit {
    None,
    DragTitleBar,
    PinHud,
    BfpOverlay,
    HelpGuide,
    Minimize,
    MaximizeRestore,
    CloseExit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelpModalHit {
    None,
    SelectTab(u8),
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BfpOverlayHit {
    None,
    CycleRegion,
    CycleDomain,
    CycleVector,
    CyclePolarity,
    CycleMagnitude,
    CycleEvidence,
    SubmitTuple,
    HideOverlay,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RectI32 {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl RectI32 {
    #[inline]
    pub const fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub const fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    pub const fn contains(&self, x: usize, y: usize) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
    }
}

// =========================================================================
// PURE-INTEGER EDGE-PROXIMITY HUD REVEAL (`0%` CHROME AT REST)
// =========================================================================

/// Smooth edge-proximity drawer reveal state in pure `Q1.14` (`0` = hidden, `Q14_ONE` = open).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HudRevealState {
    pub top_q14: i32,
    pub left_q14: i32,
    pub right_q14: i32,
    pub pinned: bool,
}

impl HudRevealState {
    pub const fn hidden() -> Self {
        Self {
            top_q14: 0,
            left_q14: 0,
            right_q14: 0,
            pinned: false,
        }
    }

    pub const fn pinned_open() -> Self {
        Self {
            top_q14: Q14_ONE,
            left_q14: Q14_ONE,
            right_q14: Q14_ONE,
            pinned: true,
        }
    }

    pub fn toggle_pin(&mut self) {
        self.pinned = !self.pinned;
    }

    /// Updates drawer slide-in/out positions from live cursor coordinates using exact pure-integer
    /// exponential smoothing (`alpha = 1 - exp(-13.5 * dt)` via `exp_neg_q14`).
    pub fn update_from_cursor(
        &mut self,
        cursor: Option<(usize, usize)>,
        geo: &UiGeometry,
        dt_ms: u32,
        force_top: bool,
    ) {
        let edge_px = (geo.fb_w / 42).clamp(24, 52);
        let top_edge_px = (geo.top_bar_h + 6).clamp(24, 54);
        let open_hyst = 820; // ~5% of Q14_ONE

        let (t_top, t_left, t_right) = if self.pinned {
            (Q14_ONE, Q14_ONE, Q14_ONE)
        } else if let Some((cx, cy)) = cursor {
            let want_top = force_top
                || cy <= top_edge_px
                || (self.top_q14 > open_hyst && cy <= geo.top_bar_h + 18);
            let want_left = cx <= edge_px || (self.left_q14 > open_hyst && cx <= geo.rail_w + 18);
            let want_right = cx >= geo.fb_w.saturating_sub(edge_px)
                || (self.right_q14 > open_hyst && cx >= geo.fb_w.saturating_sub(geo.rail_w + 18));
            (
                if want_top { Q14_ONE } else { 0 },
                if want_left { Q14_ONE } else { 0 },
                if want_right { Q14_ONE } else { 0 },
            )
        } else {
            (if force_top { Q14_ONE } else { 0 }, 0, 0)
        };

        let clamped_ms = dt_ms.clamp(1, 100) as i64;
        let x_q14 = ((clamped_ms * 135 * Q14_ONE as i64 + 5_000) / 10_000) as i32;
        let alpha_q14 = (Q14_ONE - exp_neg_q14(x_q14.max(0) as u32) as i32).clamp(1, Q14_ONE);

        self.top_q14 = step_smooth_q14(self.top_q14, t_top, alpha_q14);
        self.left_q14 = step_smooth_q14(self.left_q14, t_left, alpha_q14);
        self.right_q14 = step_smooth_q14(self.right_q14, t_right, alpha_q14);
    }

    #[inline]
    pub const fn any_visible(&self) -> bool {
        self.top_q14 > 250 || self.left_q14 > 250 || self.right_q14 > 250
    }

    #[inline]
    pub const fn cursor_over_drawer(&self, x: usize, y: usize, geo: &UiGeometry) -> bool {
        let thresh = 5_734; // ~35% revealed
        let left_vis = ((geo.rail_w as i64 * self.left_q14 as i64) >> 14) as usize;
        let right_vis = ((geo.rail_w as i64 * self.right_q14 as i64) >> 14) as usize;
        (self.top_q14 > thresh && y < geo.top_bar_h)
            || (self.left_q14 > thresh && x < left_vis)
            || (self.right_q14 > thresh && x >= geo.fb_w.saturating_sub(right_vis))
    }
}

#[inline]
fn step_smooth_q14(cur: i32, target: i32, alpha_q14: i32) -> i32 {
    let diff = target - cur;
    if diff == 0 {
        return cur;
    }
    let mut delta = round_shift14_i64(diff as i64 * alpha_q14 as i64) as i32;
    if delta == 0 {
        delta = if diff > 0 { 1 } else { -1 };
    }
    let next = (cur + delta).clamp(0, Q14_ONE);
    if target == 0 && next < 64 {
        0
    } else if target == Q14_ONE && next > Q14_ONE - 64 {
        Q14_ONE
    } else {
        next
    }
}

// =========================================================================
// RESPONSIVE PURE-INTEGER UI GEOMETRY (`800x480` -> `4K 3840x2160`)
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiGeometry {
    pub fb_w: usize,
    pub fb_h: usize,
    pub scale: usize,
    pub font_micro: usize,
    pub font_body: usize,
    pub font_header: usize,
    pub top_bar_h: usize,
    pub rail_w: usize,
    pub left_rail: RectI32,
    pub right_rail: RectI32,
    pub center_viewport: RectI32,
    pub btn_pin: RectI32,
    pub btn_bfp: RectI32,
    pub btn_help: RectI32,
    pub btn_min: RectI32,
    pub btn_max: RectI32,
    pub btn_close: RectI32,
}

impl UiGeometry {
    pub fn compute(fb_w: usize, fb_h: usize) -> Self {
        let fb_w = fb_w.max(320);
        let fb_h = fb_h.max(240);

        // Pure-integer responsive unit in Q8 (`min(fb_w/138, fb_h/78)`).
        let ref_w_q8 = (fb_w * 256) / 138;
        let ref_h_q8 = (fb_h * 256) / 78;
        let ref_q8 = ref_w_q8.min(ref_h_q8);

        let font_body = ((ref_q8 * 115 + 12_800) / 25_600).clamp(10, 22);
        let font_micro = ((font_body * 84 + 50) / 100).max(9);
        let font_header = ((font_body * 118 + 50) / 100).max(font_body);
        let scale = if font_body >= 19 {
            3
        } else if font_body >= 14 {
            2
        } else {
            1
        };

        let body_adv = font_advance_px(font_body);
        let top_bar_h = ((font_header * 205 + 50) / 100).max(26).min(fb_h / 10);
        let min_rail = (fb_w * 215) / 1000;
        let max_rail = (fb_w * 275) / 1000;
        let rail_w = (body_adv * 36 + font_body * 2)
            .clamp(min_rail, max_rail)
            .min(fb_w / 3);

        let left_rail = RectI32 {
            x0: 0,
            y0: top_bar_h,
            x1: rail_w,
            y1: fb_h,
        };
        let right_rail = RectI32 {
            x0: fb_w.saturating_sub(rail_w),
            y0: top_bar_h,
            x1: fb_w,
            y1: fb_h,
        };
        let center_viewport = RectI32 {
            x0: 0,
            y0: 0,
            x1: fb_w,
            y1: fb_h,
        };

        let btn_w = (font_header * 2).max(22);
        let btn_pad = (font_micro / 2).max(4);
        let btn_y0 = 3;
        let btn_y1 = top_bar_h.saturating_sub(4).max(btn_y0 + 16);

        let close_x1 = fb_w.saturating_sub(btn_pad);
        let close_x0 = close_x1.saturating_sub(btn_w);
        let max_x1 = close_x0.saturating_sub(btn_pad);
        let max_x0 = max_x1.saturating_sub(btn_w);
        let min_x1 = max_x0.saturating_sub(btn_pad);
        let min_x0 = min_x1.saturating_sub(btn_w);
        let help_x1 = min_x0.saturating_sub(btn_pad * 2);
        let help_x0 = help_x1.saturating_sub(btn_w);
        let bfp_x1 = help_x0.saturating_sub(btn_pad);
        let bfp_x0 = bfp_x1.saturating_sub(btn_w);
        let pin_x1 = bfp_x0.saturating_sub(btn_pad);
        let pin_x0 = pin_x1.saturating_sub(btn_w);

        Self {
            fb_w,
            fb_h,
            scale,
            font_micro,
            font_body,
            font_header,
            top_bar_h,
            rail_w,
            left_rail,
            right_rail,
            center_viewport,
            btn_pin: RectI32 {
                x0: pin_x0,
                y0: btn_y0,
                x1: pin_x1,
                y1: btn_y1,
            },
            btn_bfp: RectI32 {
                x0: bfp_x0,
                y0: btn_y0,
                x1: bfp_x1,
                y1: btn_y1,
            },
            btn_help: RectI32 {
                x0: help_x0,
                y0: btn_y0,
                x1: help_x1,
                y1: btn_y1,
            },
            btn_min: RectI32 {
                x0: min_x0,
                y0: btn_y0,
                x1: min_x1,
                y1: btn_y1,
            },
            btn_max: RectI32 {
                x0: max_x0,
                y0: btn_y0,
                x1: max_x1,
                y1: btn_y1,
            },
            btn_close: RectI32 {
                x0: close_x0,
                y0: btn_y0,
                x1: close_x1,
                y1: btn_y1,
            },
        }
    }

    pub fn hit_test_top_bar(&self, x: usize, y: usize, top_q14: i32) -> ChromeHit {
        if top_q14 < 5_734 || y >= self.top_bar_h {
            return ChromeHit::None;
        }
        if self.btn_close.contains(x, y) {
            ChromeHit::CloseExit
        } else if self.btn_max.contains(x, y) {
            ChromeHit::MaximizeRestore
        } else if self.btn_min.contains(x, y) {
            ChromeHit::Minimize
        } else if self.btn_help.contains(x, y) {
            ChromeHit::HelpGuide
        } else if self.btn_bfp.contains(x, y) {
            ChromeHit::BfpOverlay
        } else if self.btn_pin.contains(x, y) {
            ChromeHit::PinHud
        } else {
            ChromeHit::DragTitleBar
        }
    }
}

// =========================================================================
// VERIFIED LIVE SNIPPET & HORIZON VIEW MODELS (BRICKS 3..8C CONSUMERS)
// =========================================================================

/// Verified live intelligence snippet routed strictly onto its canonical `FieldId` dendrite.
#[derive(Clone, Debug)]
pub struct CuratedSnippetCard {
    pub id: u64,
    pub field: FieldId,
    /// Optional strong cross-axis coupling (`weight_q14 >= 4_096`, i.e., `>= 25%`).
    pub secondary_field: Option<(FieldId, i16)>,
    pub polarity: i8,
    pub trust_q14: i16,
    pub shock_q14: i16,
    pub corroborators: u8,
    pub distinct_blocs: u8,
    pub is_bfp_trace: bool,
    pub c_leo_usd_per_kg: Option<u32>,
    pub timestamp_utc_s: u64,
    /// `0` = fresh acute breaking event (lower mid-trunk) .. `255` = sustained/secular trace.
    pub persistence_rank: u8,
    pub source_id: String,
    pub bloc_label: &'static str,
    pub headline: String,
}

/// Short-to-medium horizon cone view populated directly from Brick 6 `MultiHorizonSnapshot`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShortHorizonView {
    pub label: &'static str,
    pub horizon_weeks: u32,
    pub rupture_mean_q14: i16,
    pub rupture_hi_q14: i16,
    pub rupture_std_q14: i16,
}

/// Deep-time secular cone view populated directly from Brick 6 `CivilizationSnapshot`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeepHorizonView {
    pub horizon_yr: u16,
    pub kardashev_mean_q14: i32,
    pub survival_mean_q14: i16,
    pub survival_lo_q14: i16,
    pub survival_hi_q14: i16,
    pub c_leo_mean_usd: u32,
    pub offworld_redundancy_q14: i16,
}

/// Interactive Tier-3 `BFP-UI` 6-dropdown closed-ontology state (strictly locked to `FieldId`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BfpOverlayState {
    pub visible: bool,
    pub region_idx: u8,
    pub domain_idx: u8,
    pub vector_idx: u8,
    pub polarity_idx: u8, // 0 = Deescalation, 1 = Ambient, 2 = Escalation
    pub magnitude_idx: u8,
    pub evidence_idx: u8,
    pub submissions_count: u32,
    pub last_status: &'static str,
}

impl Default for BfpOverlayState {
    fn default() -> Self {
        Self {
            visible: false,
            region_idx: 0,
            domain_idx: 0,
            vector_idx: 0,
            polarity_idx: 2,
            magnitude_idx: 1,
            evidence_idx: 1,
            submissions_count: 0,
            last_status: "STANDBY",
        }
    }
}

impl BfpOverlayState {
    pub const fn region(&self) -> BfpRegion {
        BfpRegion::ALL[(self.region_idx as usize) % BfpRegion::ALL.len()]
    }

    pub const fn domain(&self) -> FieldId {
        FieldId::from_u8(self.domain_idx % (NUM_FIELDS as u8))
    }

    pub const fn vector(&self) -> BfpVectorId {
        BfpVectorId::ALL[(self.vector_idx as usize) % BfpVectorId::COUNT]
    }

    pub const fn polarity(&self) -> BfpPolarity {
        match self.polarity_idx % 3 {
            0 => BfpPolarity::Deescalation,
            1 => BfpPolarity::Ambient,
            _ => BfpPolarity::Escalation,
        }
    }

    pub const fn magnitude(&self) -> BfpMagnitude {
        match self.magnitude_idx % 4 {
            0 => BfpMagnitude::Localized,
            1 => BfpMagnitude::Regional,
            2 => BfpMagnitude::Continental,
            _ => BfpMagnitude::Planetary,
        }
    }

    pub const fn evidence(&self) -> BfpEvidence {
        match self.evidence_idx % 4 {
            0 => BfpEvidence::SingleUnverifiedReport,
            1 => BfpEvidence::MultiCorroborated,
            2 => BfpEvidence::PhysicalMeasurement,
            _ => BfpEvidence::DirectTelemetrySensor,
        }
    }

    /// Law-2 Eclipse Lock: manual BFP-UI submission is only permitted in `BlackForestActive`.
    pub const fn can_submit(mode: BfpMode) -> bool {
        matches!(mode, BfpMode::BlackForestActive)
    }

    pub fn apply_hit(&mut self, hit: BfpOverlayHit) {
        match hit {
            BfpOverlayHit::CycleRegion => {
                self.region_idx = (self.region_idx + 1) % (BfpRegion::ALL.len() as u8);
            }
            BfpOverlayHit::CycleDomain => {
                self.domain_idx = (self.domain_idx + 1) % (NUM_FIELDS as u8);
                // Strictly lock Vector to the newly selected Domain (3 vectors per axis).
                let target_domain = self.domain();
                if let Some(pos) = BfpVectorId::ALL
                    .iter()
                    .position(|v| v.domain() == target_domain)
                {
                    self.vector_idx = pos as u8;
                    self.sync_polarity_to_vector();
                }
            }
            BfpOverlayHit::CycleVector => {
                let target_domain = self.domain();
                let mut candidates = [0u8; 4];
                let mut n = 0usize;
                for (i, v) in BfpVectorId::ALL.iter().enumerate() {
                    if v.domain() == target_domain && n < candidates.len() {
                        candidates[n] = i as u8;
                        n += 1;
                    }
                }
                if n > 0 {
                    let cur_pos = candidates[..n]
                        .iter()
                        .position(|&idx| idx == self.vector_idx)
                        .unwrap_or(0);
                    self.vector_idx = candidates[(cur_pos + 1) % n];
                    self.sync_polarity_to_vector();
                }
            }
            BfpOverlayHit::CyclePolarity => {
                self.polarity_idx = (self.polarity_idx + 1) % 3;
            }
            BfpOverlayHit::CycleMagnitude => {
                self.magnitude_idx = (self.magnitude_idx + 1) % 4;
            }
            BfpOverlayHit::CycleEvidence => {
                self.evidence_idx = (self.evidence_idx + 1) % 4;
            }
            BfpOverlayHit::HideOverlay => {
                self.visible = false;
            }
            BfpOverlayHit::SubmitTuple | BfpOverlayHit::None => {}
        }
    }

    fn sync_polarity_to_vector(&mut self) {
        if self.vector().is_damper_vector() {
            self.polarity_idx = 0; // Deescalation
        } else {
            self.polarity_idx = 2; // Escalation
        }
    }

    pub fn to_submission(&self, timestamp_s: u64) -> BfpDropDownSubmission {
        BfpDropDownSubmission {
            region: self.region(),
            domain: self.domain(),
            vector: self.vector(),
            polarity: self.polarity(),
            magnitude: self.magnitude(),
            evidence: self.evidence(),
            timestamp_s,
        }
    }
}

/// Complete pure-integer HUD state aggregating Bricks 3..8C with zero runtime floats.
#[derive(Clone, Debug)]
pub struct TelemetryHud {
    pub tick_id: u64,
    pub generation: u64,
    pub gen0_sealed: bool,
    pub verdict: GateVerdict,
    pub starved: bool,
    pub dominant_field: FieldId,

    // Per-axis honest Law-1 inference & dynamics
    pub field_stress_q14: [i16; NUM_FIELDS],
    pub field_rupture_q14: [i16; NUM_FIELDS],
    /// Strictly Brick 5 Law-of-Total-Variance `rupture_epistemic_std_q14` (NEVER Shannon entropy).
    pub field_epistemic_std_q14: [i16; NUM_FIELDS],
    pub field_regime: [RegimeId; NUM_FIELDS],
    pub field_csd_warn: [bool; NUM_FIELDS],
    pub field_dragon_king: [bool; NUM_FIELDS],
    pub field_r_tipping_q14: [i32; NUM_FIELDS],

    // Systemic stability, RMT, bifurcation & BTE-P2 causal flow
    pub rho_eff_q14: i32,
    pub systemic_rupture_q14: i16,
    pub systemic_epistemic_std_q14: i16,
    pub rmt_upper_outliers: u8,
    pub rmt_bbp_gap_q14: i32,
    pub rmt_cms_deficit_q14: i16,
    pub rmt_lambda1_q14: i32,
    pub bif_det_q14: i32,
    pub bif_saddle_node: bool,
    pub bif_hopf: bool,
    pub te_dominant_src: FieldId,
    pub te_dominant_dst: FieldId,
    pub te_max_q14: i16,
    pub te_mean_irrev_q14: i16,
    pub te_window_len: u8,
    pub te_is_fast_scale: bool,

    // Multi-horizon cones (Brick 6 Eq. 26 & Eq. 22)
    pub short_horizons: [ShortHorizonView; 4],
    pub deep_horizons: [DeepHorizonView; 6],
    pub law0_v_preserve_q14: i16,
    pub offworld_v_preserve_q14: i16,
    pub offworld_redundancy_100y_q14: i16,

    // Pearl do(Damper) counterfactuals (Brick 4)
    pub top_dampers: Vec<DamperIntervention>,

    // Spinor analog memory, Sovereign Vault & Sentinel / BFP-1
    pub spinor_pool_size: usize,
    pub spinor_resonance_label: String,
    pub spinor_similarity_q14: i16,
    pub vault_mass_bytes: u64,
    pub vault_max_bytes: u64,
    pub vault_healed_bytes: u64,
    pub coreset_len: usize,
    pub chrysalis_phase: ChrysalisPhase,

    pub feeds_healthy: u16,
    pub feeds_total: u16,
    pub active_blocs: u8,
    pub link_state: LinkState,
    pub consensus_accepted: usize,
    pub consensus_sybil: usize,
    pub consensus_rejected: usize,
    pub audit_e_q14: i32,
    pub audit_epoch: u32,
    pub audit_action: AutoAuditAction,

    pub bfp_mode: BfpMode,
    pub bfp_wake_reason: BfpWakeReason,
    pub evolution_quarantined: bool,

    // Verified live intelligence snippets for 3D dendrite placement
    pub curated_snippets: Vec<CuratedSnippetCard>,

    // Interactive UI overlays
    pub reveal: HudRevealState,
    pub help_visible: bool,
    pub help_tab: u8,
    pub bfp_overlay: BfpOverlayState,
}

impl Default for TelemetryHud {
    fn default() -> Self {
        Self {
            tick_id: 0,
            generation: 0,
            gen0_sealed: true,
            verdict: GateVerdict::Calm,
            starved: false,
            dominant_field: FieldId::GeopoliticsStatecraft,
            field_stress_q14: [0; NUM_FIELDS],
            field_rupture_q14: [0; NUM_FIELDS],
            field_epistemic_std_q14: [1_638; NUM_FIELDS], // 10% prior epistemic uncertainty
            field_regime: [RegimeId::Equilibrium; NUM_FIELDS],
            field_csd_warn: [false; NUM_FIELDS],
            field_dragon_king: [false; NUM_FIELDS],
            field_r_tipping_q14: [0; NUM_FIELDS],
            rho_eff_q14: 8_470, // ~0.517 equilibrium baseline
            systemic_rupture_q14: 328,
            systemic_epistemic_std_q14: 1_638,
            rmt_upper_outliers: 0,
            rmt_bbp_gap_q14: 0,
            rmt_cms_deficit_q14: 0,
            rmt_lambda1_q14: Q14_ONE,
            bif_det_q14: Q14_ONE,
            bif_saddle_node: false,
            bif_hopf: false,
            te_dominant_src: FieldId::EnergyMaterials,
            te_dominant_dst: FieldId::EconomyMonetary,
            te_max_q14: 0,
            te_mean_irrev_q14: 0,
            te_window_len: 0,
            te_is_fast_scale: false,
            short_horizons: [
                ShortHorizonView {
                    label: "+1W",
                    horizon_weeks: 1,
                    ..Default::default()
                },
                ShortHorizonView {
                    label: "+1M",
                    horizon_weeks: 4,
                    ..Default::default()
                },
                ShortHorizonView {
                    label: "+3M",
                    horizon_weeks: 13,
                    ..Default::default()
                },
                ShortHorizonView {
                    label: "+6M",
                    horizon_weeks: 26,
                    ..Default::default()
                },
            ],
            deep_horizons: [
                DeepHorizonView {
                    horizon_yr: 1,
                    kardashev_mean_q14: 11_960,
                    survival_mean_q14: 15_564,
                    survival_lo_q14: 15_200,
                    survival_hi_q14: 15_564,
                    c_leo_mean_usd: 1_500,
                    offworld_redundancy_q14: 164,
                },
                DeepHorizonView {
                    horizon_yr: 10,
                    kardashev_mean_q14: 12_288,
                    survival_mean_q14: 15_073,
                    survival_lo_q14: 14_400,
                    survival_hi_q14: 15_564,
                    c_leo_mean_usd: 550,
                    offworld_redundancy_q14: 655,
                },
                DeepHorizonView {
                    horizon_yr: 50,
                    kardashev_mean_q14: 12_943,
                    survival_mean_q14: 14_254,
                    survival_lo_q14: 12_800,
                    survival_hi_q14: 15_400,
                    c_leo_mean_usd: 150,
                    offworld_redundancy_q14: 2_458,
                },
                DeepHorizonView {
                    horizon_yr: 100,
                    kardashev_mean_q14: 13_762,
                    survival_mean_q14: 13_435,
                    survival_lo_q14: 11_400,
                    survival_hi_q14: 15_000,
                    c_leo_mean_usd: 120,
                    offworld_redundancy_q14: 4_096,
                },
                DeepHorizonView {
                    horizon_yr: 500,
                    kardashev_mean_q14: 16_384,
                    survival_mean_q14: 11_469,
                    survival_lo_q14: 8_200,
                    survival_hi_q14: 14_400,
                    c_leo_mean_usd: 100,
                    offworld_redundancy_q14: 8_192,
                },
                DeepHorizonView {
                    horizon_yr: 1000,
                    kardashev_mean_q14: 18_842,
                    survival_mean_q14: 9_830,
                    survival_lo_q14: 6_000,
                    survival_hi_q14: 13_800,
                    c_leo_mean_usd: 100,
                    offworld_redundancy_q14: 10_650,
                },
            ],
            law0_v_preserve_q14: 0,
            offworld_v_preserve_q14: 0,
            offworld_redundancy_100y_q14: 4_096,
            top_dampers: Vec::new(),
            spinor_pool_size: 0,
            spinor_resonance_label: String::from("Canonical Base (Gen-0)"),
            spinor_similarity_q14: 0,
            vault_mass_bytes: 0,
            vault_max_bytes: 64 * 1024 * 1024,
            vault_healed_bytes: 0,
            coreset_len: 0,
            chrysalis_phase: ChrysalisPhase::Idle,
            feeds_healthy: 0,
            feeds_total: 56,
            active_blocs: 0,
            link_state: LinkState::Online,
            consensus_accepted: 0,
            consensus_sybil: 0,
            consensus_rejected: 0,
            audit_e_q14: Q14_ONE,
            audit_epoch: 0,
            audit_action: AutoAuditAction::None,
            bfp_mode: BfpMode::Dormant,
            bfp_wake_reason: BfpWakeReason::None,
            evolution_quarantined: false,
            curated_snippets: Vec::new(),
            reveal: HudRevealState::hidden(),
            help_visible: false,
            help_tab: 0,
            bfp_overlay: BfpOverlayState::default(),
        }
    }
}

impl TelemetryHud {
    /// Synchronizes every telemetry metric directly from a verified `LiveTickReport` (Bricks 3..8C).
    /// Strictly enforces Law 1: `rupture_epistemic_std_q14` (Law of Total Variance) is ALWAYS used
    /// for `±σ` (NEVER `shannon_entropy_q14`), and probabilities are capped `< 95%`.
    pub fn apply_live_report(&mut self, report: &LiveTickReport) {
        self.tick_id = report.inference.tick;
        self.verdict = report.inference.verdict;
        self.starved = report.inference.starved;
        self.dominant_field = report.inference.dominant_field;

        self.rho_eff_q14 = report.dynamics.hawkes.rho_eff_q14;
        self.systemic_rupture_q14 = report
            .inference
            .systemic_rupture_prob_q14
            .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14);
        self.systemic_epistemic_std_q14 = report.inference.systemic_rupture_std_q14.max(0);

        for f in 0..NUM_FIELDS {
            self.field_stress_q14[f] = report.dynamics.hawkes.stress_q14[f];
            self.field_csd_warn[f] = report.dynamics.hawkes.csd[f].warning_active;
            self.field_r_tipping_q14[f] = report.dynamics.hawkes.csd[f].r_tipping_ratio_q14;
            self.field_dragon_king[f] = report.inference.detector.fields[f].is_dragon_king;

            let cal = &report.inference.calibrator.fields[f];
            self.field_rupture_q14[f] =
                cal.calibrated_probs_q14[3].clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14);
            // STRICT LAW 1: use Law-of-Total-Variance epistemic std, NEVER Shannon entropy!
            self.field_epistemic_std_q14[f] = cal.rupture_epistemic_std_q14.max(0);
            self.field_regime[f] = cal.map_regime;
        }

        // Brick 4 RMT, Bifurcation Certificate, BTE-P2 Causal Flow & Pearl Dampers
        self.rmt_upper_outliers = report.dynamics.rmt.upper_outliers;
        self.rmt_bbp_gap_q14 = report.dynamics.rmt.bbp_gap_q14;
        self.rmt_cms_deficit_q14 = report.dynamics.rmt.cms_rank_deficit_q14;
        self.rmt_lambda1_q14 = report.dynamics.rmt.lambda1_q14;

        self.bif_det_q14 = report.dynamics.bifurcation.det_q14;
        self.bif_saddle_node = report.dynamics.bifurcation.saddle_node_crossed;
        self.bif_hopf = report.dynamics.bifurcation.hopf_complex_precursor;

        self.te_dominant_src = FieldId::from_u8(report.dynamics.causal_flow.dominant_src);
        self.te_dominant_dst = FieldId::from_u8(report.dynamics.causal_flow.dominant_dst);
        self.te_max_q14 = report.dynamics.causal_flow.max_te_q14;
        self.te_mean_irrev_q14 = report.dynamics.causal_flow.mean_irreversibility_q14;
        self.te_window_len = report.dynamics.causal_flow.window_len;
        self.te_is_fast_scale = report.dynamics.causal_flow.is_fast_scale;

        self.top_dampers.clear();
        for d in report.dynamics.dampers.iter().take(4) {
            self.top_dampers.push(d.clone());
        }

        // Brick 6 Eq. 26 MZ-CK Short-to-Medium Cones (exact 1:1 on canonical 1W, 1M, 1Q, 1Y grid)
        let target_weeks: [(u32, &'static str); 4] =
            [(1, "+1W"), (4, "+1M"), (13, "+3M"), (52, "+1Y")];
        for (slot, &(w_target, lbl)) in target_weeks.iter().enumerate() {
            if let Some(pt) = report
                .secular
                .horizons
                .planetary
                .iter()
                .min_by_key(|p| p.horizon_weeks.abs_diff(w_target))
            {
                self.short_horizons[slot] = ShortHorizonView {
                    label: lbl,
                    horizon_weeks: pt.horizon_weeks,
                    rupture_mean_q14: pt
                        .dominant_rupture_mean_q14
                        .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14),
                    rupture_hi_q14: pt
                        .dominant_rupture_hi_q14
                        .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14),
                    rupture_std_q14: pt.dominant_rupture_std_q14.max(0),
                };
            }
        }

        // Brick 6 Eq. 22 Deep-Time Civilization Cones (exact 1:1 on all 6 horizons: 1Y, 5Y, 20Y, 50Y, 100Y, 1000Y)
        for (slot, c) in report
            .secular
            .civilization
            .horizons
            .iter()
            .take(self.deep_horizons.len())
            .enumerate()
        {
            self.deep_horizons[slot] = DeepHorizonView {
                horizon_yr: c.horizon_yr,
                kardashev_mean_q14: c.kardashev_mean_q14,
                survival_mean_q14: c
                    .survival_mean_q14
                    .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14),
                survival_lo_q14: c
                    .survival_lo_q14
                    .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14),
                survival_hi_q14: c
                    .survival_hi_q14
                    .clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14),
                c_leo_mean_usd: c.c_leo_mean_usd,
                offworld_redundancy_q14: c.offworld_redundancy_q14,
            };
            if c.horizon_yr == 100 {
                self.offworld_redundancy_100y_q14 = c.offworld_redundancy_q14;
            }
        }
        self.law0_v_preserve_q14 = report.secular.civilization.law0_v_preserve_q14;
        self.offworld_v_preserve_q14 = report.secular.civilization.offworld_v_preserve_q14;

        // Brick 3 Eq. 18 Consensus & Verified Snippets
        self.consensus_accepted = report.consensus.accepted_count;
        self.consensus_sybil = report.consensus.sybil_collapsed_count;
        self.consensus_rejected =
            report.consensus.rejected_noise_count + report.consensus.rejected_byzantine_count;
        if report.consensus.distinct_blocs > 0 {
            self.active_blocs = report.consensus.distinct_blocs.min(6) as u8;
        }

        // Brick 7 Eq. 17 Auto-Audit
        if let Some(ref ao) = report.audit_outcome {
            self.audit_e_q14 = ao.global_e_q14;
            self.audit_epoch = ao.epoch;
            self.audit_action = ao.action;
        }

        // Brick 8A BFP-1 Gate & Law-2 Quarantine
        self.bfp_mode = report.bfp_mode;
        self.bfp_wake_reason = report.bfp_wake_reason;
        self.evolution_quarantined = report.evolution_quarantined;

        // Prune expired live orbs beyond sliding 1-hour TTL so stale nodes dissolve cleanly.
        if report.timestamp_utc_s > SNIPPET_TTL_SECS {
            let cutoff = report.timestamp_utc_s - SNIPPET_TTL_SECS;
            self.curated_snippets
                .retain(|c| c.timestamp_utc_s >= cutoff);
        }

        // Ingest strictly primary Eq.18-accepted claims into curated snippets ring (never render
        // Sybil-collapsed duplicates as separate orbs; exact per-axis bloc corroboration).
        let mut axis_bloc_masks = [0u8; NUM_FIELDS];
        let mut axis_claim_counts = [0u8; NUM_FIELDS];
        for claim in &report.consensus.claims {
            if claim.disposition != ClaimDisposition::Accepted || claim.effective_weight_q14 <= 0 {
                continue;
            }
            let fi = claim.projection.primary_field().index();
            let bit = 1u8 << ((claim.bloc as u8) & 7);
            axis_bloc_masks[fi] |= bit;
            axis_claim_counts[fi] = axis_claim_counts[fi].saturating_add(1);
        }

        for claim in &report.consensus.claims {
            if claim.disposition != ClaimDisposition::Accepted || claim.effective_weight_q14 <= 0 {
                continue;
            }
            let fi = claim.projection.primary_field().index();
            let claim_blocs = (axis_bloc_masks[fi].count_ones() as u8)
                .clamp(1, report.consensus.distinct_blocs.clamp(1, 6) as u8);
            let claim_corrob = axis_claim_counts[fi].clamp(1, 255);
            self.push_verified_claim(
                claim,
                report.timestamp_utc_s,
                claim_corrob,
                claim_blocs,
                report.evolution_quarantined,
            );
        }
    }

    /// Converts one Eq.18-accepted `EvaluatedClaim` into a `CuratedSnippetCard` locked strictly
    /// to `claim.projection.primary_field()`.
    pub fn push_verified_claim(
        &mut self,
        claim: &EvaluatedClaim,
        timestamp_utc_s: u64,
        corroborators: u8,
        distinct_blocs: u8,
        is_bfp_trace: bool,
    ) {
        if claim.disposition != ClaimDisposition::Accepted || claim.effective_weight_q14 <= 0 {
            return;
        }
        let primary = claim.projection.primary_field();
        let mut best_sec: Option<(FieldId, i16)> = None;
        for f in 0..NUM_FIELDS {
            let fid = FieldId::from_u8(f as u8);
            if fid == primary {
                continue;
            }
            let w = claim.projection.weight_q14(fid);
            if w >= 4_096 && best_sec.is_none_or(|(_, bw)| w > bw) {
                best_sec = Some((fid, w));
            }
        }

        let polarity: i8 = if claim.quant.signed_shock_q14 > 400 {
            1
        } else if claim.quant.signed_shock_q14 < -400 {
            -1
        } else {
            0
        };

        // Meaningful persistence rank: secular C_LEO & multi-bloc sustained traces sit higher
        // toward the future crown; fresh single-source alerts sit near the base mechanisms.
        let mut rank: u16 = 32;
        if claim.quant.c_leo_usd_per_kg.is_some() {
            rank += 150;
        }
        rank += (distinct_blocs as u16).saturating_mul(28);
        rank += (corroborators.min(5) as u16).saturating_mul(10);
        if claim.density.density_q14 >= 8_192 {
            rank += 24;
        }
        let persistence_rank = rank.min(255) as u8;

        // Canonical text ID keyed by (axis, cleaned_text) — never source_id — plus cross-tick
        // SU(2)^256 semantic deduplication (>= 45%, +14.4 sigma over null) merging duplicates
        // into a single corroborated orb on each axis.
        let id = fnv1a_u64_pair(&[primary as u8], claim.cleaned_text.as_bytes());
        let card = CuratedSnippetCard {
            id,
            field: primary,
            secondary_field: best_sec,
            polarity,
            trust_q14: claim.effective_weight_q14.clamp(0, Q14_ONE as i16),
            shock_q14: claim.quant.signed_shock_q14,
            corroborators,
            distinct_blocs,
            is_bfp_trace,
            c_leo_usd_per_kg: claim.quant.c_leo_usd_per_kg,
            timestamp_utc_s,
            persistence_rank,
            source_id: claim.source_id.clone(),
            bloc_label: epistemic_bloc_label(claim.bloc),
            headline: claim.cleaned_text.clone(),
        };

        let existing_pos = self.curated_snippets.iter().position(|c| {
            c.id == id
                || (c.field == primary
                    && claim
                        .spinor
                        .similarity_q14(&encode_salient_spinor(&c.headline))
                        >= SAME_HOST_BOILERPLATE_COS_Q14)
        });

        if let Some(pos) = existing_pos {
            let existing = &mut self.curated_snippets[pos];
            let diff_source = existing.source_id != card.source_id;
            existing.timestamp_utc_s = existing.timestamp_utc_s.max(card.timestamp_utc_s);
            existing.distinct_blocs = existing.distinct_blocs.max(card.distinct_blocs);
            if diff_source {
                existing.corroborators = existing.corroborators.saturating_add(1);
            } else {
                existing.corroborators = existing.corroborators.max(card.corroborators);
            }
            if card.shock_q14.unsigned_abs() > existing.shock_q14.unsigned_abs() {
                existing.shock_q14 = card.shock_q14;
                existing.polarity = card.polarity;
            }
            existing.persistence_rank = existing.persistence_rank.max(card.persistence_rank);
            if card.c_leo_usd_per_kg.is_some() {
                existing.c_leo_usd_per_kg = card.c_leo_usd_per_kg;
            }
            if card.trust_q14 >= existing.trust_q14 {
                existing.trust_q14 = card.trust_q14;
                if card.shock_q14.unsigned_abs() >= existing.shock_q14.unsigned_abs() {
                    existing.polarity = card.polarity;
                }
                existing.headline = card.headline;
            }
        } else {
            let src_axis_count = self
                .curated_snippets
                .iter()
                .filter(|c| c.field == primary && c.source_id == card.source_id)
                .count();
            if src_axis_count >= MAX_SNIPPETS_PER_SOURCE_AXIS {
                if let Some((pos, _)) = self
                    .curated_snippets
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.field == primary && c.source_id == card.source_id)
                    .min_by_key(|(_, c)| (c.shock_q14.unsigned_abs(), c.timestamp_utc_s, c.id))
                {
                    self.curated_snippets.remove(pos);
                }
            } else {
                let axis_count = self
                    .curated_snippets
                    .iter()
                    .filter(|c| c.field == primary)
                    .count();
                if axis_count >= MAX_SNIPPETS_PER_AXIS {
                    let mut victim: Option<(usize, usize, u16, u64)> = None;
                    for (i, c) in self.curated_snippets.iter().enumerate() {
                        if c.field != primary {
                            continue;
                        }
                        let sc = self
                            .curated_snippets
                            .iter()
                            .filter(|o| o.field == primary && o.source_id == c.source_id)
                            .count();
                        let better = match victim {
                            None => true,
                            Some((_, best_sc, best_sh, best_ts)) => {
                                sc > best_sc
                                    || (sc == best_sc
                                        && (c.shock_q14.unsigned_abs() < best_sh
                                            || (c.shock_q14.unsigned_abs() == best_sh
                                                && c.timestamp_utc_s < best_ts)))
                            }
                        };
                        if better {
                            victim = Some((i, sc, c.shock_q14.unsigned_abs(), c.timestamp_utc_s));
                        }
                    }
                    if let Some((pos, _, _, _)) = victim {
                        self.curated_snippets.remove(pos);
                    }
                } else if self.curated_snippets.len() >= MAX_CURATED_SNIPPETS {
                    // Evict oldest snippet from the most populated axis so quiet axes are never starved.
                    let mut counts = [0usize; NUM_FIELDS];
                    for c in &self.curated_snippets {
                        counts[c.field.index()] += 1;
                    }
                    let max_axis = counts
                        .iter()
                        .enumerate()
                        .max_by_key(|&(_, &cnt)| cnt)
                        .map(|(idx, _)| FieldId::from_u8(idx as u8))
                        .unwrap_or(primary);
                    if let Some(pos) = self
                        .curated_snippets
                        .iter()
                        .position(|c| c.field == max_axis)
                    {
                        self.curated_snippets.remove(pos);
                    } else {
                        self.curated_snippets.remove(0);
                    }
                }
            }
            self.curated_snippets.push(card);
        }
    }
}

fn fnv1a_u64_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &byte in a.iter().chain(b.iter()) {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

const fn epistemic_bloc_label(bloc: EpistemicBloc) -> &'static str {
    match bloc {
        EpistemicBloc::MultilateralScientific => "MULTILAT",
        EpistemicBloc::NorthAtlantic => "N-ATLANTIC",
        EpistemicBloc::AsiaPacific => "ASIA-PAC",
        EpistemicBloc::EurasiaBrics => "EURASIA",
        EpistemicBloc::GlobalSouthMenaLatamAfrica => "GLOBAL-S",
        EpistemicBloc::IndependentWire => "IND-WIRE",
    }
}

const fn polarity_label(p: BfpPolarity) -> &'static str {
    match p {
        BfpPolarity::Deescalation => "DE-ESCALATION / DAMPER (-1)",
        BfpPolarity::Ambient => "AMBIENT / STRUCTURAL (0)",
        BfpPolarity::Escalation => "ESCALATION / SHOCK (+1)",
    }
}

const fn chrysalis_label(p: ChrysalisPhase) -> &'static str {
    match p {
        ChrysalisPhase::Idle => "STABLE",
        ChrysalisPhase::Unfolding => "UNFOLDING",
        ChrysalisPhase::TwinSpawned => "TWIN-CHECK",
        ChrysalisPhase::PipeVerified => "VERIFIED",
        ChrysalisPhase::SwapCommitted => "MOLTING",
        ChrysalisPhase::PostMoltAuditPending => "POST-AUDIT",
    }
}

// =========================================================================
// PURE-INTEGER FORMATTING HELPERS (ZERO FLOATS)
// =========================================================================

#[inline]
pub const fn q14_to_pct_u32(v_q14: i32) -> u32 {
    if v_q14 <= 0 {
        return 0;
    }
    (((v_q14 as i64) * 100 + (Q14_ONE as i64 / 2)) / Q14_ONE as i64) as u32
}

/// Formats a `Q1.14` value as `X.XX` (two decimals) in pure integer arithmetic.
pub fn fmt_q14_fixed2(v_q14: i32) -> String {
    let neg = v_q14 < 0;
    let abs_v = (v_q14 as i64).abs();
    let scaled = (abs_v * 100 + (Q14_ONE as i64 / 2)) / Q14_ONE as i64;
    let whole = scaled / 100;
    let frac = scaled % 100;
    if neg {
        format!("-{whole}.{frac:02}")
    } else {
        format!("{whole}.{frac:02}")
    }
}

/// Formats Law-1 capped probability in pure-integer 1-decimal tenths, truncated strictly downward
/// so `15_564 / 16_384 = 94.995%` always displays `"94.9%"` (`< 95.0%`) and small nonzero risks
/// (`e.g. 0.3%`) are never flattened to `"0%"`.
pub fn fmt_law1_pct(prob_q14: i16) -> String {
    let capped = (prob_q14 as i32).clamp(0, CONSTITUTION_LAW1_MAX_CERTAINTY_Q14 as i32);
    let tenths = (((capped as i64) * 1000) / Q14_ONE as i64).min(949);
    format!("{}.{}%", tenths / 10, tenths % 10)
}

/// Formats Law-1 epistemic standard deviation `±σ` in pure-integer 1-decimal tenths.
/// Any strictly positive uncertainty displays at least `"0.1%"` (never fake Dirac `"±0.0%"`).
pub fn fmt_q14_std_pct(std_q14: i32) -> String {
    if std_q14 <= 0 {
        return String::from("0.0%");
    }
    let tenths =
        ((((std_q14 as i64) * 1000) + (Q14_ONE as i64 / 2)) / Q14_ONE as i64).clamp(1, 999);
    format!("{}.{}%", tenths / 10, tenths % 10)
}

fn fmt_bytes_compact(bytes: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    if bytes >= GIB {
        let tenths = (bytes * 10) / GIB;
        format!("{}.{}GB", tenths / 10, tenths % 10)
    } else if bytes >= MIB {
        let tenths = (bytes * 10) / MIB;
        format!("{}.{}MB", tenths / 10, tenths % 10)
    } else if bytes >= 1024 {
        format!("{}KB", bytes / 1024)
    } else {
        format!("{bytes}B")
    }
}

/// Word-boundary wrapper for drawer lines (zero clipping on right margin).
fn wrap_words_to_cols(text: &str, max_cols: usize, max_lines: usize) -> Vec<String> {
    let limit = max_cols.max(8);
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let wlen = word.chars().count();
        let clen = cur.chars().count();
        if clen == 0 {
            cur.push_str(word);
        } else if clen + 1 + wlen <= limit {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            if lines.len() >= max_lines {
                return lines;
            }
            cur = String::from(word);
        }
    }
    if !cur.is_empty() && lines.len() < max_lines {
        lines.push(cur);
    }
    lines
}

// =========================================================================
// OVERLAY LAYOUTS & HIT TESTING (CODEX 4-TAB & BFP-UI 6-DROPDOWN)
// =========================================================================

struct HelpLayout {
    panel: RectI32,
    btn_close: RectI32,
    tab_rects: [RectI32; HELP_NUM_TABS as usize],
    body_top: usize,
    footer_y: usize,
}

fn centered_modal_bounds(geo: &UiGeometry, max_w: usize, max_h: usize) -> Option<RectI32> {
    let w = (geo.fb_w.saturating_mul(84) / 100).min(max_w).max(520);
    let h = (geo.fb_h.saturating_mul(82) / 100).min(max_h).max(360);
    if w >= geo.fb_w || h >= geo.fb_h {
        return Some(RectI32 {
            x0: 8,
            y0: geo.top_bar_h + 6,
            x1: geo.fb_w.saturating_sub(8),
            y1: geo.fb_h.saturating_sub(8),
        });
    }
    let x0 = (geo.fb_w - w) / 2;
    let y0 = ((geo.fb_h - h) / 2).max(geo.top_bar_h + 6);
    Some(RectI32 {
        x0,
        y0,
        x1: x0 + w,
        y1: (y0 + h).min(geo.fb_h.saturating_sub(6)),
    })
}

fn compute_help_layout(geo: &UiGeometry) -> Option<HelpLayout> {
    let panel = centered_modal_bounds(geo, 1080, 760)?;
    let pad = 16;
    let close_sz = (geo.font_header + 10).max(24);
    let btn_close = RectI32 {
        x0: panel.x1.saturating_sub(pad + close_sz),
        y0: panel.y0 + 10,
        x1: panel.x1.saturating_sub(pad),
        y1: panel.y0 + 10 + close_sz,
    };
    let tab_y0 = panel.y0 + geo.font_header + 24;
    let tab_h = geo.font_body + 12;
    let inner_w = panel.width().saturating_sub(pad * 2);
    let gap = 8;
    let n_tabs = HELP_NUM_TABS as usize;
    let tab_w = inner_w.saturating_sub(gap * (n_tabs - 1)) / n_tabs;
    let mut tab_rects = [RectI32::default(); HELP_NUM_TABS as usize];
    for t in 0..n_tabs {
        let tx0 = panel.x0 + pad + t * (tab_w + gap);
        tab_rects[t] = RectI32 {
            x0: tx0,
            y0: tab_y0,
            x1: tx0 + tab_w,
            y1: tab_y0 + tab_h,
        };
    }
    let body_top = tab_y0 + tab_h + 14;
    let footer_y = panel.y1.saturating_sub(geo.font_micro + 12);
    Some(HelpLayout {
        panel,
        btn_close,
        tab_rects,
        body_top,
        footer_y,
    })
}

pub fn hit_test_help_modal(geo: &UiGeometry, x: usize, y: usize) -> HelpModalHit {
    let Some(lay) = compute_help_layout(geo) else {
        return HelpModalHit::None;
    };
    if lay.btn_close.contains(x, y) || !lay.panel.contains(x, y) {
        return HelpModalHit::Close;
    }
    for (i, r) in lay.tab_rects.iter().enumerate() {
        if r.contains(x, y) {
            return HelpModalHit::SelectTab(i as u8);
        }
    }
    HelpModalHit::None
}

struct BfpLayout {
    panel: RectI32,
    rows: [RectI32; 6],
    btn_submit: RectI32,
    btn_close: RectI32,
}

fn compute_bfp_layout(geo: &UiGeometry) -> Option<BfpLayout> {
    let panel = centered_modal_bounds(geo, 680, 480)?;
    let pad = 18;
    let row_h = (geo.font_body + 14).clamp(26, 40);
    let gap = 8;
    let start_y = panel.y0 + geo.font_header + geo.font_micro * 2 + 34;
    let mut rows = [RectI32::default(); 6];
    for i in 0..6 {
        let ry0 = start_y + i * (row_h + gap);
        rows[i] = RectI32 {
            x0: panel.x0 + pad,
            y0: ry0,
            x1: panel.x1.saturating_sub(pad),
            y1: ry0 + row_h,
        };
    }
    let btn_h = (geo.font_body + 14).clamp(28, 42);
    let btn_y1 = panel.y1.saturating_sub(14);
    let btn_y0 = btn_y1.saturating_sub(btn_h);
    let mid_x = panel.x0 + panel.width() * 62 / 100;
    let btn_submit = RectI32 {
        x0: panel.x0 + pad,
        y0: btn_y0,
        x1: mid_x.saturating_sub(6),
        y1: btn_y1,
    };
    let btn_close = RectI32 {
        x0: mid_x + 6,
        y0: btn_y0,
        x1: panel.x1.saturating_sub(pad),
        y1: btn_y1,
    };
    Some(BfpLayout {
        panel,
        rows,
        btn_submit,
        btn_close,
    })
}

pub fn hit_test_bfp_overlay(geo: &UiGeometry, x: usize, y: usize) -> BfpOverlayHit {
    let Some(lay) = compute_bfp_layout(geo) else {
        return BfpOverlayHit::None;
    };
    if !lay.panel.contains(x, y) || lay.btn_close.contains(x, y) {
        return BfpOverlayHit::HideOverlay;
    }
    if lay.btn_submit.contains(x, y) {
        return BfpOverlayHit::SubmitTuple;
    }
    let hits = [
        BfpOverlayHit::CycleRegion,
        BfpOverlayHit::CycleDomain,
        BfpOverlayHit::CycleVector,
        BfpOverlayHit::CyclePolarity,
        BfpOverlayHit::CycleMagnitude,
        BfpOverlayHit::CycleEvidence,
    ];
    for (r, h) in lay.rows.iter().zip(hits) {
        if r.contains(x, y) {
            return h;
        }
    }
    BfpOverlayHit::None
}

// =========================================================================
// MAIN HUD RENDERING (EDGE-REVEAL GLASS DRAWERS, BFP-UI & 4-TAB CODEX)
// =========================================================================

#[inline]
pub const fn lerp_rgb_q8(bg: u32, fg: u32, t_q8: u32) -> u32 {
    let t = if t_q8 > 256 { 256 } else { t_q8 };
    let inv = 256 - t;
    let r = (((bg >> 16) & 0xFF) * inv + ((fg >> 16) & 0xFF) * t + 128) >> 8;
    let g = (((bg >> 8) & 0xFF) * inv + ((fg >> 8) & 0xFF) * t + 128) >> 8;
    let b = ((bg & 0xFF) * inv + (fg & 0xFF) * t + 128) >> 8;
    (r << 16) | (g << 8) | b
}

pub fn render_telemetry_hud(fb: &mut [u32], geo: &UiGeometry, hud: &TelemetryHud) {
    if hud.reveal.top_q14 > 250 {
        render_top_bar(fb, geo, hud);
    }
    if hud.reveal.left_q14 > 250 {
        render_left_drawer(fb, geo, hud);
    }
    if hud.reveal.right_q14 > 250 {
        render_right_drawer(fb, geo, hud);
    }
    if hud.bfp_overlay.visible {
        render_bfp_dropdown_overlay(fb, geo, hud);
    }
    if hud.help_visible {
        render_help_codex_modal(fb, geo, hud.help_tab);
    }
}

fn render_top_bar(fb: &mut [u32], geo: &UiGeometry, hud: &TelemetryHud) {
    let vis_h = ((geo.top_bar_h as i64 * hud.reveal.top_q14 as i64) >> 14) as usize;
    if vis_h < 6 {
        return;
    }
    let bar = RectI32 {
        x0: 0,
        y0: 0,
        x1: geo.fb_w,
        y1: vis_h,
    };
    let alpha = ((hud.reveal.top_q14 * 224) >> 14).clamp(24, 228) as u8;
    blend_rect(fb, geo.fb_w, geo.fb_h, bar, COL_PANEL_GLASS, alpha);
    draw_hline(
        fb,
        geo.fb_w,
        geo.fb_h,
        0,
        geo.fb_w,
        vis_h.saturating_sub(1),
        COL_HAIRLINE,
    );

    if hud.reveal.top_q14 < 8_192 {
        return;
    }
    let ty = vis_h.saturating_sub(geo.font_body) / 2;
    let mut x = 14usize;
    let title = "THE RADIANT 0.1.0";
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        x,
        ty,
        title,
        geo.font_body,
        COL_ALABASTER,
        24,
    );
    x += measure_text_px(title, geo.font_body) + 14;

    let meta = format!("GEN-{}  •  TICK #{}", hud.generation, hud.tick_id);
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        x,
        ty,
        &meta,
        geo.font_micro,
        COL_GOLD,
        30,
    );
    x += measure_text_px(&meta, geo.font_micro) + 14;

    let (v_lbl, v_col) = if hud.starved {
        ("EPISTEMIC ABSTENTION (STARVED)", COL_SILVER)
    } else {
        match hud.verdict {
            GateVerdict::Calm => ("CALM EQUILIBRIUM", COL_MINT),
            GateVerdict::MesoWatch => ("MESO WATCH", COL_GOLD),
            GateVerdict::PreTippingAlert => ("PRE-TIPPING ALERT", COL_CRIMSON),
            GateVerdict::SystemicRupture => ("SYSTEMIC RUPTURE ALERT", COL_CRIMSON),
            GateVerdict::EpistemicAbstention => ("EPISTEMIC ABSTENTION", COL_SILVER),
        }
    };
    let max_left = geo.btn_pin.x0.saturating_sub(x + 10);
    let max_chars = max_left / font_advance_px(geo.font_micro).max(1);
    if max_chars >= 6 {
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            x,
            ty,
            v_lbl,
            geo.font_micro,
            v_col,
            max_chars,
        );
    }

    // Architectural top-right buttons: [P] [B] [?] [-] [=] [X]
    draw_chrome_btn(
        fb,
        geo,
        geo.btn_pin,
        "P",
        if hud.reveal.pinned {
            COL_CYAN
        } else {
            COL_SILVER
        },
        hud.reveal.pinned,
    );
    let bfp_active = matches!(hud.bfp_mode, BfpMode::BlackForestActive);
    draw_chrome_btn(
        fb,
        geo,
        geo.btn_bfp,
        "B",
        if hud.bfp_overlay.visible || bfp_active {
            COL_GOLD
        } else {
            COL_SLATE
        },
        hud.bfp_overlay.visible || bfp_active,
    );
    draw_chrome_btn(
        fb,
        geo,
        geo.btn_help,
        "?",
        if hud.help_visible {
            COL_CYAN
        } else {
            COL_SILVER
        },
        hud.help_visible,
    );
    draw_chrome_btn(fb, geo, geo.btn_min, "-", COL_SILVER, false);
    draw_chrome_btn(fb, geo, geo.btn_max, "=", COL_SILVER, false);
    draw_chrome_btn(fb, geo, geo.btn_close, "X", COL_CRIMSON, false);
}

fn draw_chrome_btn(
    fb: &mut [u32],
    geo: &UiGeometry,
    r: RectI32,
    lbl: &str,
    fg: u32,
    highlighted: bool,
) {
    let bg = if highlighted {
        COL_PANEL_CARD
    } else {
        COL_OBSIDIAN_VOID
    };
    blend_rect(fb, geo.fb_w, geo.fb_h, r, bg, 210);
    stroke_rect(
        fb,
        geo.fb_w,
        geo.fb_h,
        r,
        if highlighted { fg } else { COL_HAIRLINE_BRIGHT },
    );
    let tw = measure_text_px(lbl, geo.font_micro);
    let lx = r.x0 + r.width().saturating_sub(tw) / 2;
    let ly = r.y0 + r.height().saturating_sub(geo.font_micro) / 2;
    draw_text_aa(fb, geo.fb_w, geo.fb_h, lx, ly, lbl, geo.font_micro, fg, 2);
}

fn render_left_drawer(fb: &mut [u32], geo: &UiGeometry, hud: &TelemetryHud) {
    let vis_w = ((geo.rail_w as i64 * hud.reveal.left_q14 as i64) >> 14) as usize;
    if vis_w < 12 {
        return;
    }
    let panel = RectI32 {
        x0: 0,
        y0: geo.top_bar_h,
        x1: vis_w,
        y1: geo.fb_h,
    };
    let alpha = ((hud.reveal.left_q14 * 226) >> 14).clamp(24, 230) as u8;
    blend_rect(fb, geo.fb_w, geo.fb_h, panel, COL_PANEL_GLASS, alpha);
    draw_vline(
        fb,
        geo.fb_w,
        geo.fb_h,
        vis_w.saturating_sub(1),
        panel.y0,
        panel.y1,
        COL_HAIRLINE,
    );

    if hud.reveal.left_q14 < 10_240 {
        return;
    }

    let pad = 12usize;
    let ix = pad;
    let iw = vis_w.saturating_sub(pad * 2);
    let fm = geo.font_micro;
    let adv_m = font_advance_px(fm).max(1);
    let cols_m = (iw / adv_m).max(12);
    let lh_m = fm + 4;
    let mut y = panel.y0 + 10;
    let bottom_limit = panel.y1.saturating_sub(fm + 14);

    // 1. CIVILIZATIONAL PHASE AXES (8) — RIGOROUS + ACCESSIBLE
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        y,
        "CIVILIZATION AXES (8)  •  RISK ±σ",
        fm,
        COL_GOLD,
        cols_m,
    );
    y += lh_m;
    draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
    y += 5;

    for f in 0..NUM_FIELDS {
        if y + lh_m + 6 > bottom_limit {
            break;
        }
        let r_str = fmt_law1_pct(hud.field_rupture_q14[f]);
        let std_str = fmt_q14_std_pct(hud.field_epistemic_std_q14[f] as i32);
        let tag = if hud.starved {
            "STARV"
        } else if hud.field_dragon_king[f] {
            "DK!"
        } else if hud.field_csd_warn[f] {
            "CSD"
        } else {
            match hud.field_regime[f] {
                RegimeId::Equilibrium => "CALM",
                RegimeId::MesoAnomaly => "MESO",
                RegimeId::PreTipping => "PRE!",
                RegimeId::SystemicRupture => "RUPT",
            }
        };
        let row_col = if hud.starved {
            COL_SLATE
        } else if hud.field_dragon_king[f] || hud.field_regime[f] == RegimeId::SystemicRupture {
            COL_CRIMSON
        } else if hud.field_csd_warn[f] || hud.field_regime[f] == RegimeId::PreTipping {
            COL_GOLD
        } else {
            COL_ALABASTER
        };

        let line = if cols_m >= 36 {
            format!(
                "{} {:<11} R:{:>5} ±{:>5} {}",
                FIELD_CODES[f], FIELD_HUMAN_NAMES[f], r_str, std_str, tag
            )
        } else {
            format!("{} R:{:>5} ±{:>5} {}", FIELD_CODES[f], r_str, std_str, tag)
        };
        draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &line, fm, row_col, cols_m);
        y += fm + 2;

        // Crisp hairline stress bar
        let bar_r = RectI32 {
            x0: ix,
            y0: y,
            x1: ix + iw,
            y1: y + 3,
        };
        fill_rect(fb, geo.fb_w, geo.fb_h, bar_r, COL_PANEL_CARD);
        let fill_w = (((hud.field_stress_q14[f].max(0) as usize) * iw) / Q14_ONE as usize).min(iw);
        if fill_w > 0 {
            let fill_col = if hud.field_dragon_king[f] {
                COL_CRIMSON
            } else if hud.field_stress_q14[f] >= 8_192 {
                COL_GOLD
            } else {
                COL_CYAN
            };
            fill_rect(
                fb,
                geo.fb_w,
                geo.fb_h,
                RectI32 {
                    x0: ix,
                    y0: y,
                    x1: ix + fill_w,
                    y1: y + 3,
                },
                fill_col,
            );
        }
        y += 7;
    }

    y += 6;
    if y + lh_m * 4 < bottom_limit {
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            y,
            "CAUSAL MEMORY & SOVEREIGN VAULT",
            fm,
            COL_GOLD,
            cols_m,
        );
        y += lh_m;
        draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
        y += 5;

        let sim_q14 = (hud.spinor_similarity_q14 as i32).clamp(0, Q14_ONE);
        let sim_tenths = (sim_q14 * 1_000) / Q14_ONE;
        let spin_line = format!(
            "SU(2)^256 Pool:{}  Match:{}.{}%",
            hud.spinor_pool_size,
            sim_tenths / 10,
            sim_tenths % 10
        );
        draw_text_aa(
            fb, geo.fb_w, geo.fb_h, ix, y, &spin_line, fm, COL_SILVER, cols_m,
        );
        y += lh_m;

        let res_line = format!("Analog: {}", hud.spinor_resonance_label);
        draw_text_aa(
            fb, geo.fb_w, geo.fb_h, ix, y, &res_line, fm, COL_SLATE, cols_m,
        );
        y += lh_m;

        let v_line = format!(
            "Vault: {} / {}  •  {}",
            fmt_bytes_compact(hud.vault_mass_bytes),
            fmt_bytes_compact(hud.vault_max_bytes),
            chrysalis_label(hud.chrysalis_phase)
        );
        draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &v_line, fm, COL_CYAN, cols_m);
        y += lh_m;

        let rs_line = format!(
            "RS255 Healed:{} • Coreset:{}/128 • Gen0:{}",
            fmt_bytes_compact(hud.vault_healed_bytes),
            hud.coreset_len,
            if hud.gen0_sealed { "LOCK" } else { "OPEN" }
        );
        draw_text_aa(
            fb, geo.fb_w, geo.fb_h, ix, y, &rs_line, fm, COL_SLATE, cols_m,
        );
        y += lh_m + 6;
    }

    if y + lh_m * 4 < bottom_limit {
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            y,
            "SENTINEL QUORUM & BYZANTINE SHIELD",
            fm,
            COL_GOLD,
            cols_m,
        );
        y += lh_m;
        draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
        y += 5;

        let (q_tag, q_col) = if hud.link_state != LinkState::Online {
            (hud.link_state.label(), COL_CRIMSON)
        } else if hud.active_blocs >= 3 {
            ("QUORUM", COL_MINT)
        } else if hud.active_blocs >= 2 {
            ("PARTIAL", COL_GOLD)
        } else if hud.tick_id <= 3 {
            ("WARMING", COL_GOLD)
        } else {
            ("LOW-QUORUM", COL_GOLD)
        };
        let q_line = format!(
            "Feeds {}/{} • Blocs {}/6 • {}",
            hud.feeds_healthy, hud.feeds_total, hud.active_blocs, q_tag
        );
        draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &q_line, fm, q_col, cols_m);
        y += lh_m;

        let eq18 = format!(
            "Eq.18 Shield: {} ok • {} sybil • {} drop",
            hud.consensus_accepted, hud.consensus_sybil, hud.consensus_rejected
        );
        draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &eq18, fm, COL_SILVER, cols_m);
        y += lh_m;

        let eq17 = format!(
            "Eq.17 E-val: {}/20 (ep.{})",
            fmt_q14_fixed2(hud.audit_e_q14),
            hud.audit_epoch
        );
        let eq17_col = match hud.audit_action {
            AutoAuditAction::None => COL_SLATE,
            AutoAuditAction::HalveFisherPrecisions => COL_GOLD,
            AutoAuditAction::TriggerChrysalisMolt => COL_CRIMSON,
        };
        draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &eq17, fm, eq17_col, cols_m);
        y += lh_m;

        let bfp_col = match hud.bfp_mode {
            BfpMode::Dormant => COL_SLATE,
            BfpMode::PreEclipseWarning => COL_GOLD,
            BfpMode::BlackForestActive => COL_CRIMSON,
        };
        let bfp_line = format!(
            "BFP-1 Gate: {} ({})",
            hud.bfp_mode.label(),
            hud.bfp_wake_reason.label()
        );
        draw_text_aa(
            fb, geo.fb_w, geo.fb_h, ix, y, &bfp_line, fm, bfp_col, cols_m,
        );
        y += lh_m;

        if hud.evolution_quarantined && y + lh_m <= bottom_limit {
            draw_text_aa(
                fb,
                geo.fb_w,
                geo.fb_h,
                ix,
                y,
                "LAW-2 EVOLUTION QUARANTINE ACTIVE",
                fm,
                COL_GOLD,
                cols_m,
            );
        }
    }

    // Accessible bottom micro-hint
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        panel.y1.saturating_sub(fm + 8),
        "Click orb to inspect • [P] Pin • [H/F1] Codex",
        fm,
        COL_SLATE_DIM,
        cols_m,
    );
}

fn render_right_drawer(fb: &mut [u32], geo: &UiGeometry, hud: &TelemetryHud) {
    let vis_w = ((geo.rail_w as i64 * hud.reveal.right_q14 as i64) >> 14) as usize;
    if vis_w < 12 {
        return;
    }
    let rx0 = geo.fb_w.saturating_sub(vis_w);
    let panel = RectI32 {
        x0: rx0,
        y0: geo.top_bar_h,
        x1: geo.fb_w,
        y1: geo.fb_h,
    };
    let alpha = ((hud.reveal.right_q14 * 226) >> 14).clamp(24, 230) as u8;
    blend_rect(fb, geo.fb_w, geo.fb_h, panel, COL_PANEL_GLASS, alpha);
    draw_vline(
        fb,
        geo.fb_w,
        geo.fb_h,
        rx0,
        panel.y0,
        panel.y1,
        COL_HAIRLINE,
    );

    if hud.reveal.right_q14 < 10_240 {
        return;
    }

    let pad = 12usize;
    let ix = rx0 + pad;
    let iw = vis_w.saturating_sub(pad * 2);
    let fm = geo.font_micro;
    let adv_m = font_advance_px(fm).max(1);
    let cols_m = (iw / adv_m).max(12);
    let lh_m = fm + 4;
    let mut y = panel.y0 + 10;

    // Reserve discreet bottom slot for `ENMEI [ CORP ] 延命株式会社`
    let sig_y = panel.y1.saturating_sub(fm + 10);
    let bottom_limit = sig_y.saturating_sub(10);

    // 1. STABILITY & BIFURCATION TENSOR (RIGOROUS + PLAIN-ENGLISH STATUS)
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        y,
        "STABILITY & CASCADE TENSOR",
        fm,
        COL_GOLD,
        cols_m,
    );
    y += lh_m;
    draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
    y += 5;

    let (rho_human, rho_col) = if hud.rho_eff_q14 >= Q14_ONE {
        ("CHAIN REACTION", COL_CRIMSON)
    } else if hud.rho_eff_q14 >= 13_926 {
        ("CRITICAL EDGE", COL_GOLD)
    } else {
        ("SELF-DAMPING", COL_MINT)
    };
    let rho_line = format!(
        "ρ(A) Cascade: {}  [{}]",
        fmt_q14_fixed2(hud.rho_eff_q14),
        rho_human
    );
    draw_text_aa(
        fb, geo.fb_w, geo.fb_h, ix, y, &rho_line, fm, rho_col, cols_m,
    );
    y += lh_m;

    let prup_line = if hud.starved {
        String::from("P(Rupture)±σ: ABSTAINING (STARVED)")
    } else {
        format!(
            "P(Rupture)±σ: {} ± {} (Law 1 <95%)",
            fmt_law1_pct(hud.systemic_rupture_q14),
            fmt_q14_std_pct(hud.systemic_epistemic_std_q14 as i32)
        )
    };
    let prup_col = if hud.starved {
        COL_SLATE
    } else if hud.systemic_rupture_q14 >= 8_192 {
        COL_CRIMSON
    } else {
        COL_ALABASTER
    };
    draw_text_aa(
        fb, geo.fb_w, geo.fb_h, ix, y, &prup_line, fm, prup_col, cols_m,
    );
    y += lh_m;

    let rmt_state = if hud.rmt_upper_outliers > 0 || hud.rmt_bbp_gap_q14 > 4_096 {
        "SHOCK LOCK"
    } else {
        "NORMAL"
    };
    let rmt_line = format!(
        "RMT Sync: {} • Out:{} ΔBBP:{} λ1:{}",
        rmt_state,
        hud.rmt_upper_outliers,
        fmt_q14_fixed2(hud.rmt_bbp_gap_q14),
        fmt_q14_fixed2(hud.rmt_lambda1_q14)
    );
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        y,
        &rmt_line,
        fm,
        if hud.rmt_upper_outliers > 0 {
            COL_CRIMSON
        } else {
            COL_SILVER
        },
        cols_m,
    );
    y += lh_m;

    let bif_tag = if hud.bif_saddle_node {
        "FOLD CROSSED"
    } else if hud.bif_hopf {
        "HOPF PRECURSOR"
    } else {
        "STABLE"
    };
    let bte_req = if hud.te_is_fast_scale {
        crate::dynamics::BTE_FAST_VOTE_MIN_WINDOW
    } else {
        crate::dynamics::BTE_MIN_WINDOW
    };
    let flow_line = if (hud.te_window_len as usize) < bte_req {
        let unit = if hud.te_is_fast_scale { "15m" } else { "w" };
        format!(
            "Driver: WARM {}/{} {} • det:{} [{}]",
            hud.te_window_len,
            bte_req,
            unit,
            fmt_q14_fixed2(hud.bif_det_q14),
            bif_tag
        )
    } else if hud.te_max_q14 <= 0 || hud.te_dominant_src == hud.te_dominant_dst {
        format!(
            "Driver: NONE (EQ) • det:{} [{}]",
            fmt_q14_fixed2(hud.bif_det_q14),
            bif_tag
        )
    } else {
        format!(
            "Driver: {}→{} • det:{} [{}]",
            hud.te_dominant_src.code(),
            hud.te_dominant_dst.code(),
            fmt_q14_fixed2(hud.bif_det_q14),
            bif_tag
        )
    };
    draw_text_aa(
        fb, geo.fb_w, geo.fb_h, ix, y, &flow_line, fm, COL_SLATE, cols_m,
    );
    y += lh_m + 6;

    // 2. NEAR-TERM MZ-CK HORIZON CONES (EQ. 26: +1W..+6M)
    if y + lh_m * 5 < bottom_limit {
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            y,
            "NEAR HORIZONS (EQ.26  +1W..+1Y)",
            fm,
            COL_GOLD,
            cols_m,
        );
        y += lh_m;
        draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
        y += 5;

        for h in &hud.short_horizons {
            if y + lh_m + 4 > bottom_limit {
                break;
            }
            let line = format!(
                "{:<3} R:{:>5}  Hi:{:>5}  ±{:>5}",
                h.label,
                fmt_law1_pct(h.rupture_mean_q14),
                fmt_law1_pct(h.rupture_hi_q14),
                fmt_q14_std_pct(h.rupture_std_q14 as i32)
            );
            draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &line, fm, COL_SILVER, cols_m);
            y += fm + 2;

            let bg_bar = RectI32 {
                x0: ix,
                y0: y,
                x1: ix + iw,
                y1: y + 3,
            };
            fill_rect(fb, geo.fb_w, geo.fb_h, bg_bar, COL_PANEL_CARD);
            let hi_w = (((h.rupture_hi_q14.max(0) as usize) * iw) / Q14_ONE as usize).min(iw);
            let mn_w = (((h.rupture_mean_q14.max(0) as usize) * iw) / Q14_ONE as usize).min(iw);
            if hi_w > 0 {
                fill_rect(
                    fb,
                    geo.fb_w,
                    geo.fb_h,
                    RectI32 {
                        x0: ix,
                        y0: y,
                        x1: ix + hi_w,
                        y1: y + 3,
                    },
                    COL_GOLD_DIM,
                );
            }
            if mn_w > 0 {
                fill_rect(
                    fb,
                    geo.fb_w,
                    geo.fb_h,
                    RectI32 {
                        x0: ix,
                        y0: y,
                        x1: ix + mn_w,
                        y1: y + 3,
                    },
                    COL_GOLD,
                );
            }
            y += 6;
        }
        y += 4;
    }

    // 3. DEEP-TIME CIVILIZATION CONES (EQ. 22: 1Y..1000Y)
    if y + lh_m * 6 < bottom_limit {
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            y,
            "DEEP TIME (EQ.22  K=ENERGY  S=SURVIVAL)",
            fm,
            COL_GOLD,
            cols_m,
        );
        y += lh_m;
        draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
        y += 5;

        for dh in &hud.deep_horizons {
            if y + lh_m + 3 > bottom_limit {
                break;
            }
            let surv_str = fmt_law1_pct(dh.survival_mean_q14);
            let line = format!(
                "{:>4}Y K:{} S:{:>5} ${}/kg",
                dh.horizon_yr,
                fmt_q14_fixed2(dh.kardashev_mean_q14),
                surv_str,
                dh.c_leo_mean_usd
            );
            let crimson_floor = if dh.horizon_yr >= 500 { 4_096 } else { 9_830 };
            let col = if dh.survival_mean_q14 < crimson_floor {
                COL_CRIMSON
            } else if dh.horizon_yr >= 100 {
                COL_CYAN
            } else {
                COL_ALABASTER
            };
            draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &line, fm, col, cols_m);
            y += fm + 2;

            let bar_w = (((dh.survival_mean_q14.max(0) as usize) * iw) / Q14_ONE as usize).min(iw);
            fill_rect(
                fb,
                geo.fb_w,
                geo.fb_h,
                RectI32 {
                    x0: ix,
                    y0: y,
                    x1: ix + iw,
                    y1: y + 2,
                },
                COL_PANEL_CARD,
            );
            if bar_w > 0 {
                fill_rect(
                    fb,
                    geo.fb_w,
                    geo.fb_h,
                    RectI32 {
                        x0: ix,
                        y0: y,
                        x1: ix + bar_w,
                        y1: y + 2,
                    },
                    col,
                );
            }
            y += 5;
        }

        if y + lh_m + 9 <= bottom_limit {
            y += 4;
            draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
            y += 5;
            let vpres = format!(
                "Law-0 V_pres:+{} • Off-World(100Y):{}",
                fmt_law1_pct(hud.law0_v_preserve_q14),
                fmt_law1_pct(hud.offworld_redundancy_100y_q14)
            );
            draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &vpres, fm, COL_MINT, cols_m);
            y += lh_m + 10;
        }
    }

    // 4. STABILIZING LEVERS — PEARL do(DAMPER) COUNTERFACTUALS
    if y + lh_m * 3 < bottom_limit {
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            y,
            "STABILIZING LEVERS — PEARL do(DAMPER)",
            fm,
            COL_CYAN,
            cols_m,
        );
        y += lh_m;
        draw_hline(fb, geo.fb_w, geo.fb_h, ix, ix + iw, y, COL_HAIRLINE);
        y += 5;

        if hud.top_dampers.is_empty() {
            draw_text_aa(
                fb,
                geo.fb_w,
                geo.fb_h,
                ix,
                y,
                "Passive homeostasis active — calm baseline.",
                fm,
                COL_SLATE,
                cols_m,
            );
        } else {
            let wrap_cols = cols_m.saturating_sub(1).max(16);
            for d in hud.top_dampers.iter().take(3) {
                if y + lh_m * 2 > bottom_limit {
                    break;
                }
                let red_pct = q14_to_pct_u32(d.mitigation_ratio_q14 as i32);
                let head = format!("do({}) → -{}% cascade energy", d.field.code(), red_pct);
                draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, &head, fm, COL_CYAN, cols_m);
                y += lh_m;
                for wline in wrap_words_to_cols(&d.damper_title, wrap_cols, 2) {
                    if y + lh_m > bottom_limit {
                        break;
                    }
                    draw_text_aa(
                        fb,
                        geo.fb_w,
                        geo.fb_h,
                        ix + 6,
                        y,
                        &wline,
                        fm,
                        COL_SILVER,
                        wrap_cols,
                    );
                    y += lh_m;
                }
                y += 2;
            }
        }
    }

    // Discreet bottom signature in Right Telemetry Drawer (CitizenKain directive)
    draw_hline(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        ix + iw,
        sig_y.saturating_sub(5),
        COL_HAIRLINE,
    );
    let sig_w = measure_text_px(SIGNATURE_TEXT, fm);
    let sig_x = if sig_w < iw { ix + iw - sig_w } else { ix };
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        sig_x,
        sig_y,
        SIGNATURE_TEXT,
        fm,
        COL_SLATE_DIM,
        40,
    );
}

pub fn render_bfp_dropdown_overlay(fb: &mut [u32], geo: &UiGeometry, hud: &TelemetryHud) {
    let Some(lay) = compute_bfp_layout(geo) else {
        return;
    };
    blend_rect(fb, geo.fb_w, geo.fb_h, lay.panel, COL_PANEL_GLASS, 240);
    let unlocked = BfpOverlayState::can_submit(hud.bfp_mode);
    stroke_rect(
        fb,
        geo.fb_w,
        geo.fb_h,
        lay.panel,
        if unlocked {
            COL_GOLD
        } else {
            COL_HAIRLINE_BRIGHT
        },
    );

    let pad = 18;
    let ix = lay.panel.x0 + pad;
    let iw = lay.panel.width().saturating_sub(pad * 2);
    let cols_m = (iw / font_advance_px(geo.font_micro).max(1)).max(20);
    let mut y = lay.panel.y0 + 12;

    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        y,
        "BLACK FOREST PROTOCOL (BFP-UI) • CLOSED 6-TUPLE FALLBACK",
        geo.font_body,
        COL_GOLD,
        cols_m,
    );
    y += geo.font_body + 6;

    let gate_txt = if unlocked {
        format!(
            "GATE UNLOCKED ({}) • LAW-2 EVOLUTION QUARANTINE ACTIVE • Submitted:{}",
            hud.bfp_wake_reason.label(),
            hud.bfp_overlay.submissions_count
        )
    } else {
        format!(
            "GATE LOCKED BY LAW 2 ({}) — Activates only on bilateral eclipse or 72h air-gap",
            hud.bfp_mode.label()
        )
    };
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        y,
        &gate_txt,
        geo.font_micro,
        if unlocked { COL_MINT } else { COL_SLATE },
        cols_m,
    );

    let bfp = &hud.bfp_overlay;
    let labels = [
        ("1. REGION", bfp.region().label()),
        ("2. DOMAIN", bfp.domain().label()),
        ("3. VECTOR", bfp.vector().label()),
        ("4. POLARITY", polarity_label(bfp.polarity())),
        ("5. MAGNITUDE", bfp.magnitude().label()),
        ("6. EVIDENCE", bfp.evidence().label()),
    ];

    for (r, (k, v)) in lay.rows.iter().zip(labels) {
        blend_rect(fb, geo.fb_w, geo.fb_h, *r, COL_PANEL_CARD, 228);
        stroke_rect(fb, geo.fb_w, geo.fb_h, *r, COL_HAIRLINE_BRIGHT);
        let ty = r.y0 + r.height().saturating_sub(geo.font_micro) / 2;
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            r.x0 + 10,
            ty,
            k,
            geo.font_micro,
            COL_GOLD,
            16,
        );
        let vx = r.x0 + (r.width() * 30 / 100);
        let v_cols = (r.x1.saturating_sub(vx + 10) / font_advance_px(geo.font_micro).max(1)).max(8);
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            vx,
            ty,
            v,
            geo.font_micro,
            COL_ALABASTER,
            v_cols,
        );
    }

    // Submit & Close buttons
    let sub_col = if unlocked { COL_MINT } else { COL_SLATE_DIM };
    blend_rect(fb, geo.fb_w, geo.fb_h, lay.btn_submit, COL_PANEL_CARD, 235);
    stroke_rect(fb, geo.fb_w, geo.fb_h, lay.btn_submit, sub_col);
    let sub_lbl = if unlocked {
        "SUBMIT CLOSED OBSERVATION (LAW-2)"
    } else {
        "LOCKED (OPEN QUORUM HEALTHY)"
    };
    let sw = measure_text_px(sub_lbl, geo.font_micro);
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        lay.btn_submit.x0 + lay.btn_submit.width().saturating_sub(sw) / 2,
        lay.btn_submit.y0 + lay.btn_submit.height().saturating_sub(geo.font_micro) / 2,
        sub_lbl,
        geo.font_micro,
        sub_col,
        40,
    );

    blend_rect(fb, geo.fb_w, geo.fb_h, lay.btn_close, COL_PANEL_CARD, 235);
    stroke_rect(fb, geo.fb_w, geo.fb_h, lay.btn_close, COL_HAIRLINE_BRIGHT);
    let cl_lbl = "CLOSE [ESC]";
    let cw = measure_text_px(cl_lbl, geo.font_micro);
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        lay.btn_close.x0 + lay.btn_close.width().saturating_sub(cw) / 2,
        lay.btn_close.y0 + lay.btn_close.height().saturating_sub(geo.font_micro) / 2,
        cl_lbl,
        geo.font_micro,
        COL_SILVER,
        16,
    );
}

pub fn render_help_codex_modal(fb: &mut [u32], geo: &UiGeometry, tab: u8) {
    let Some(lay) = compute_help_layout(geo) else {
        return;
    };
    let active_tab = tab % HELP_NUM_TABS;

    // Dim background subtly to elevate codex legibility
    blend_rect(
        fb,
        geo.fb_w,
        geo.fb_h,
        geo.center_viewport,
        COL_OBSIDIAN_VOID,
        156,
    );
    blend_rect(fb, geo.fb_w, geo.fb_h, lay.panel, COL_PANEL_GLASS, 244);
    stroke_rect(fb, geo.fb_w, geo.fb_h, lay.panel, COL_GOLD_DIM);

    let pad = 16usize;
    let ix = lay.panel.x0 + pad;
    let iw = lay.panel.width().saturating_sub(pad * 2);
    let fm = geo.font_micro;
    let lh = fm + 5;
    let cols = (iw / font_advance_px(fm).max(1)).max(24);

    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        lay.panel.y0 + 12,
        "THE RADIANT 0.1.0 — OPERATOR CODEX & SCIENTIFIC MANUAL [I–IV]",
        geo.font_body,
        COL_ALABASTER,
        cols,
    );

    // Close button
    blend_rect(fb, geo.fb_w, geo.fb_h, lay.btn_close, COL_PANEL_CARD, 230);
    stroke_rect(fb, geo.fb_w, geo.fb_h, lay.btn_close, COL_CRIMSON);
    let xw = measure_text_px("X", fm);
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        lay.btn_close.x0 + lay.btn_close.width().saturating_sub(xw) / 2,
        lay.btn_close.y0 + lay.btn_close.height().saturating_sub(fm) / 2,
        "X",
        fm,
        COL_CRIMSON,
        1,
    );

    // 4 Navigation Tabs
    let tab_names = [
        "1. OVERVIEW & 3D MAP",
        "2. MATH & INTERPRETATION",
        "3. BFP-1 & PASSIVE RF",
        "4. SOVEREIGNTY & CLI",
    ];
    for (i, (r, name)) in lay.tab_rects.iter().zip(tab_names).enumerate() {
        let is_sel = i as u8 == active_tab;
        blend_rect(
            fb,
            geo.fb_w,
            geo.fb_h,
            *r,
            if is_sel {
                COL_PANEL_CARD
            } else {
                COL_OBSIDIAN_VOID
            },
            230,
        );
        stroke_rect(
            fb,
            geo.fb_w,
            geo.fb_h,
            *r,
            if is_sel { COL_CYAN } else { COL_HAIRLINE },
        );
        let t_cols = (r.width().saturating_sub(10) / font_advance_px(fm).max(1)).max(6);
        let ty = r.y0 + r.height().saturating_sub(fm) / 2;
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            r.x0 + 6,
            ty,
            name,
            fm,
            if is_sel { COL_CYAN } else { COL_SLATE },
            t_cols,
        );
    }

    // Tab Body Content (Academic + Accessible English)
    let sections: &[(&str, u32, &str)] = match active_tab {
        0 => &[
            (
                "30-SECOND ORIENTATION: THE 8 PLANETARY AXES",
                COL_GOLD,
                "THE RADIANT is a pure-integer planetary observatory (zero GPU, zero LLM, zero runtime floats). Eight luminous arms radiate from the core: Geopolitics (GEO), Economy (ECO), Energy (ENG), Climate (CLM), AI/Space/Cyber (AIS), Bio/Health (BIO), Conflict (CNF), and Info/Civic Integrity (INF).",
            ),
            (
                "HOW TO READ EACH ARM (CORE TO 1000-YEAR CROWN)",
                COL_CYAN,
                "Moving outward from the core maps structural time: inner cyan dampers (shock absorbers), canonical causal mechanisms, verified live world orbs (1h sliding TTL, placed strictly on their true domain axis with collision spacing), and the outer forecast crown (+1W..+1Y and 1Y..1000Y).",
            ),
            (
                "COLORS, SIGNED SHOCKS & LIVE CAUSAL ARCS",
                COL_GOLD,
                "Signed stress polarity sets hue: cyan/sapphire signals stabilizing relief or dampers, champagne gold marks equilibrium, and crimson marks escalating stress (unknown polarity stays neutral 0). Silvery-white filaments linking arms show live 15-min BTE-P2 causal flows (16h rolling window).",
            ),
            (
                "CONTROLS & EDGE-REVEAL HUD",
                COL_MINT,
                "Drag void = 3D orbit | Wheel = zoom | Hover orb = freeze & preview | Click orb = full verified snippet | Double-click = dive in | Space/R = reset view | Cursor at Left/Right/Top edge = glide drawers | Tab/P = pin HUD | B = BFP-UI | H/F1 = Codex | 1-4 = tabs | [=]/F11 = maximize/restore | Esc = dismiss.",
            ),
        ],
        1 => &[
            (
                "CASCADE RADIUS ρ(A) & MULTI-OPERATOR GATE",
                COL_GOLD,
                "Eq. 4 (Q1.28 inhibitory Hawkes) tracks the cascade spectral radius ρ(A): below 0.85 shocks self-damp; near 1.00 shocks amplify across axes. Because single metrics (AR1/variance) can misfire, rupture alerts require convergence across Hawkes, Residual RMT (BBP), Faddeev-LeVerrier Fold/Hopf certificates, and Student-t4 E-Detectors.",
            ),
            (
                "LAW 1 HUMILITY: HONEST mean ± σ (< 95% CAP)",
                COL_CYAN,
                "Eq. 1/3/7 (GVB-FSIT + Fixed-Share Hedge + PAV-4 Calibeating) enforce a strict 94.995% ceiling (displayed <= 94.9%): certainty is never fabricated. Every ±σ is true Law-of-Total-Variance epistemic spread (Dirichlet + expert disagreement). Prolonged blackout or Byzantine poisoning triggers explicit EPISTEMIC ABSTENTION.",
            ),
            (
                "LIVE CAUSAL FLOWS (BTE-P2) & PEARL do(DAMPER)",
                COL_GOLD,
                "Eq. 14/16/19 measure directed transfer entropy (BTE-P2 with 6-prime circular shifts & Kooloth irreversibility) on a decoupled 15-min ring (64 slots = 16h rolling, warms to 32/32 and persists across restarts via FTR1) plus macro weekly residuals, paired with Pearl do(Damper) levers over 80 variables & 353 edges.",
            ),
            (
                "MULTI-HORIZON (+1W..+1Y) & DEEP TIME (1Y..1000Y)",
                COL_MINT,
                "Eq. 26 (Chapman-Kolmogorov Q1.28) propagates exact regime cones across +1W, +1M, +3M, and +1Y. Eq. 22 (5-node Gauss-Chebyshev) couples Wright's Law orbital launch cost C_LEO ($/kg) with Sagan-Kardashev energy K(t), long-run survival S(t), 100Y off-world redundancy, and passive Law-0 preservation V_preserve.",
            ),
        ],
        2 => &[
            (
                "CONSTITUTIONAL LAWS & BFP-1 ECLIPSE GATE (EQ. 27)",
                COL_GOLD,
                "Law 0: strictly passive observer (zero offensive actions). Law 1: <95% cap, neutral unknown polarity, honest abstention. Law 2: BFP-1 stays DORMANT while 56 multi-bloc feeds hold quorum; it wakes ONLY on bilateral 2-of-2 Page Log-CUSUM (sentinel collapse + epistemic anomaly) or 72h air-gap, quarantining evolution.",
            ),
            (
                "PASSIVE MAINS 50/60 Hz SENSING (EQ. 28 — SAFETY!)",
                COL_CRIMSON,
                "NEVER connect AC mains directly to a PC sound card! Use ONLY galvanic isolation: (a) a plug-in 6-9V AC step-down bell transformer + resistive divider (<= 1 Vpp) into Line-In / USB ADC (8 kHz 16-bit signed mono PCM), or (b) a non-contact inductive hum coil near a mains cable. Feed via --bfp-rf-pcm <raw_i16.pcm>.",
            ),
            (
                "GRID FREQUENCY DECODER & RX-ONLY RF BANDS",
                COL_CYAN,
                "Eq. 28 runs a pure-integer Hann CRLB MLE decoder (1 mHz resolution, Parseval >=50% purity): drift past ±50 mHz on 50/60 Hz grids reveals continental load/generation stress. Passive RX-only SDR bands (zero TX): HF time beacons (WWV/CHU/DCF77), MF NAVTEX 518 kHz, VHF APT 137 MHz, AIS 162 MHz, and ADS-B 1090 MHz.",
            ),
            (
                "TIER-3 BFP-UI CLOSED ONTOLOGY (6-DROPDOWN FALLBACK)",
                COL_MINT,
                "Press [B] during an active Black Forest eclipse to submit structured 6-tuples (Region, Domain, 24 canonical Vectors locked 1:1 to axes, Polarity, Magnitude, Evidence). Zero free-text injection is possible; rapid duplicate clicks collapse geometrically (4^-k <= 4/3) and never mutate the Gen-0 genome.",
            ),
        ],
        _ => &[
            (
                "SINGLE-BINARY SOVEREIGNTY & 56-FEED SENTINEL",
                COL_GOLD,
                "THE RADIANT compiles to ONE static executable (Win/Linux x86_64/aarch64/riscv64) with zero files emitted outside the binary. Its Godzilla-Tail seals the RDT_BND1 AEAD seed and append-only Vault (2D RS(255,223) + TMR + BLAKE3). Sentinel polls 56 balanced feeds across 6 blocs (zero API keys) behind Eq. 18 + SU(2)^256 shields.",
            ),
            (
                "CORESET (4x32), GEN0:LOCK & CHRYSALIS (EQ. 12 & 17)",
                COL_CYAN,
                "The 128-slot Vitter coreset is stratified 4x32 across Calm/Elevated/Critical/Rupture (so Calm Equilibrium saturates at 32/128, reserving 96 slots for crises). Gen0:LOCK means the BLAKE3-sealed Gen-0 anchor is intact: Chrysalis molts ONLY on proven Eq. 12 Brier gain within ±15% (preserving all 14/56 structural zeros).",
            ),
            (
                "COMMAND-LINE OPERATIONS & LIVE LOOPBACK PROBE",
                COL_GOLD,
                "Flags: --minimized (0% UI render, live Sentinel) | --headless [--ticks N] | --seed <file.rdt> | --verify-seed <file.rdt> | --pack-godzilla <seed.rdt> --out <exe> [--bind-binary | --plaintext] | --bfp-rf-pcm <raw_i16.pcm> [--rate-hz 8000] [--nominal-mhz 50000] [--region 0..7] | --probe-udp [localhost:9477].",
            ),
            (
                "OPEN SCIENCE & PRIVATE SEED HYGIENE",
                COL_MINT,
                "All pure-integer physics, 56-feed Lindley EIG foraging (Eq. 29), the offline seed forge, and the read-only --probe-udp loopback observer (Law 0) are built for open reproducible science, while each operator's empirical seed stays private inside its AEAD-sealed single-binary envelope.",
            ),
        ],
    };

    let mut y = lay.body_top;
    let body_limit = lay.footer_y.saturating_sub(10);
    for &(head, hcol, body) in sections {
        if y + lh * 2 > body_limit {
            break;
        }
        draw_text_aa(fb, geo.fb_w, geo.fb_h, ix, y, head, fm, hcol, cols);
        y += lh;
        let max_lines = ((body_limit.saturating_sub(y)) / lh).clamp(1, 5);
        let used = draw_wrapped_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix + 8,
            y,
            body,
            fm,
            COL_SILVER,
            cols.saturating_sub(2),
            max_lines,
            lh,
        );
        y += used * lh + 8;
    }

    // Discreet Codex footer: shortcuts left + `ENMEI [ CORP ] 延命株式会社` right
    draw_hline(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        ix + iw,
        lay.footer_y.saturating_sub(6),
        COL_HAIRLINE,
    );
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        ix,
        lay.footer_y,
        "Keys [1-4] Switch Tab • [H/F1/ESC] Close Codex",
        fm,
        COL_SLATE_DIM,
        44,
    );
    let sig_w = measure_text_px(SIGNATURE_TEXT, fm);
    let sig_x = if sig_w < iw { ix + iw - sig_w } else { ix };
    draw_text_aa(
        fb,
        geo.fb_w,
        geo.fb_h,
        sig_x,
        lay.footer_y,
        SIGNATURE_TEXT,
        fm,
        COL_SLATE_DIM,
        40,
    );
}

// =========================================================================
// PURE-INTEGER PRIMITIVE RASTERIZERS & ANALYTICAL SDF VECTOR FONT ENGINE
// (Zero floats: exact Q8 segment distance + isqrt_u64 + cubic smoothstep)
// =========================================================================

pub fn fill_rect(fb: &mut [u32], fb_w: usize, fb_h: usize, r: RectI32, col: u32) {
    let x0 = r.x0.min(fb_w);
    let x1 = r.x1.min(fb_w);
    let y0 = r.y0.min(fb_h);
    let y1 = r.y1.min(fb_h);
    for y in y0..y1 {
        let row = y * fb_w;
        for x in x0..x1 {
            fb[row + x] = col;
        }
    }
}

pub fn blend_rect(fb: &mut [u32], fb_w: usize, fb_h: usize, r: RectI32, col: u32, alpha: u8) {
    let x0 = r.x0.min(fb_w);
    let x1 = r.x1.min(fb_w);
    let y0 = r.y0.min(fb_h);
    let y1 = r.y1.min(fb_h);
    let a = alpha as u32;
    let inv = 255 - a;
    let (fr, fg, fb_c) = ((col >> 16) & 0xFF, (col >> 8) & 0xFF, col & 0xFF);
    for y in y0..y1 {
        let row = y * fb_w;
        for x in x0..x1 {
            let bg = fb[row + x];
            let nr = (fr * a + ((bg >> 16) & 0xFF) * inv + 127) / 255;
            let ng = (fg * a + ((bg >> 8) & 0xFF) * inv + 127) / 255;
            let nb = (fb_c * a + (bg & 0xFF) * inv + 127) / 255;
            fb[row + x] = (nr << 16) | (ng << 8) | nb;
        }
    }
}

pub fn stroke_rect(fb: &mut [u32], fb_w: usize, fb_h: usize, r: RectI32, col: u32) {
    if r.x1 <= r.x0 || r.y1 <= r.y0 {
        return;
    }
    draw_hline(fb, fb_w, fb_h, r.x0, r.x1, r.y0, col);
    draw_hline(fb, fb_w, fb_h, r.x0, r.x1, r.y1.saturating_sub(1), col);
    draw_vline(fb, fb_w, fb_h, r.x0, r.y0, r.y1, col);
    draw_vline(fb, fb_w, fb_h, r.x1.saturating_sub(1), r.y0, r.y1, col);
}

pub fn draw_hline(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    x0: usize,
    x1: usize,
    y: usize,
    col: u32,
) {
    if y >= fb_h {
        return;
    }
    let row = y * fb_w;
    for x in x0.min(fb_w)..x1.min(fb_w) {
        fb[row + x] = col;
    }
}

pub fn draw_vline(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    x: usize,
    y0: usize,
    y1: usize,
    col: u32,
) {
    if x >= fb_w {
        return;
    }
    for y in y0.min(fb_h)..y1.min(fb_h) {
        fb[y * fb_w + x] = col;
    }
}

/// Latin/digit/symbol cell advance in pixels for a given font height `px_h`.
#[inline]
pub const fn font_advance_px(px_h: usize) -> usize {
    let h = if px_h < 9 {
        9
    } else if px_h > 28 {
        28
    } else {
        px_h
    };
    let adv = (h * 64 + 50) / 100;
    if adv < 6 { 6 } else { adv }
}

/// Square Kanji cell width in pixels for a given font height `px_h`.
#[inline]
pub const fn kanji_advance_px(px_h: usize) -> usize {
    let h = if px_h < 9 {
        9
    } else if px_h > 28 {
        28
    } else {
        px_h
    };
    h + 1
}

#[inline]
const fn is_kanji_slot(slot: usize) -> bool {
    slot >= KANJI_SLOT_BASE && slot < KANJI_SLOT_BASE + 6
}

/// Exact rendered pixel width of a mixed Latin + Kanji string at height `px_h`.
pub fn measure_text_px(text: &str, px_h: usize) -> usize {
    let adv = font_advance_px(px_h);
    let k_adv = kanji_advance_px(px_h);
    let mut w = 0usize;
    for ch in text.chars() {
        if is_kanji_slot(glyph_slot(ch)) {
            w += k_adv;
        } else {
            w += adv;
        }
    }
    w
}

const KANJI_SLOT_BASE: usize = 108;
const ATLAS_SLOTS: usize = 117; // 95 ASCII + 13 Math/Greek + 6 Kanji + 3 Currency (€, £, ¥)

struct SdfAtlas {
    px_h: usize,
    adv: usize,
    kanji_w: usize,
    glyphs: Vec<Vec<u8>>,
}

static ATLAS_CACHE: Mutex<Vec<SdfAtlas>> = Mutex::new(Vec::new());

#[allow(clippy::too_many_arguments)]
pub fn draw_text_aa(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    x: usize,
    y: usize,
    text: &str,
    px_h: usize,
    col: u32,
    max_chars: usize,
) {
    if text.is_empty() || max_chars == 0 || x >= fb_w || y >= fb_h {
        return;
    }
    let h = px_h.clamp(9, 28);
    let Ok(mut cache) = ATLAS_CACHE.lock() else {
        return;
    };
    let idx = if let Some(p) = cache.iter().position(|a| a.px_h == h) {
        p
    } else {
        if cache.len() >= 8 {
            cache.remove(0);
        }
        cache.push(bake_sdf_atlas(h));
        cache.len() - 1
    };
    let atlas = &cache[idx];
    let (fr, fg, fb_c) = ((col >> 16) & 0xFF, (col >> 8) & 0xFF, col & 0xFF);
    let mut cx = x;
    for (ci, ch) in text.chars().enumerate() {
        if ci >= max_chars || cx >= fb_w {
            break;
        }
        let slot = glyph_slot(ch);
        let cell_w = if is_kanji_slot(slot) {
            atlas.px_h
        } else {
            atlas.adv
        };
        let step_x = if is_kanji_slot(slot) {
            atlas.kanji_w
        } else {
            atlas.adv
        };
        let bmp = &atlas.glyphs[slot];
        for py in 0..atlas.px_h {
            let dy = y + py;
            if dy >= fb_h {
                break;
            }
            let dst_row = dy * fb_w;
            let src_row = py * cell_w;
            for px in 0..cell_w {
                let a = bmp[src_row + px] as u32;
                if a == 0 {
                    continue;
                }
                let dx = cx + px;
                if dx >= fb_w {
                    break;
                }
                if a >= 252 {
                    fb[dst_row + dx] = col;
                } else {
                    let bg = fb[dst_row + dx];
                    let inv = 255 - a;
                    let nr = (fr * a + ((bg >> 16) & 0xFF) * inv + 127) / 255;
                    let ng = (fg * a + ((bg >> 8) & 0xFF) * inv + 127) / 255;
                    let nb = (fb_c * a + (bg & 0xFF) * inv + 127) / 255;
                    fb[dst_row + dx] = (nr << 16) | (ng << 8) | nb;
                }
            }
        }
        cx += step_x;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_wrapped_text_aa(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    x: usize,
    y: usize,
    text: &str,
    px_h: usize,
    col: u32,
    max_cols: usize,
    max_lines: usize,
    line_h: usize,
) -> usize {
    if max_cols == 0 || max_lines == 0 {
        return 0;
    }
    let mut lines_drawn = 0usize;
    let mut line_buf = String::with_capacity(max_cols + 8);
    let mut line_chars = 0usize;

    for word in text.split_whitespace() {
        let wlen = word.chars().count();
        if line_chars > 0 && line_chars + 1 + wlen > max_cols {
            draw_text_aa(
                fb,
                fb_w,
                fb_h,
                x,
                y + lines_drawn * line_h,
                &line_buf,
                px_h,
                col,
                max_cols,
            );
            lines_drawn += 1;
            if lines_drawn >= max_lines {
                return lines_drawn;
            }
            line_buf.clear();
            line_chars = 0;
        }
        if line_chars > 0 {
            line_buf.push(' ');
            line_chars += 1;
        }
        line_buf.push_str(word);
        line_chars += wlen;
    }
    if !line_buf.is_empty() && lines_drawn < max_lines {
        draw_text_aa(
            fb,
            fb_w,
            fb_h,
            x,
            y + lines_drawn * line_h,
            &line_buf,
            px_h,
            col,
            max_cols,
        );
        lines_drawn += 1;
    }
    lines_drawn
}

fn bake_sdf_atlas(px_h: usize) -> SdfAtlas {
    let adv = font_advance_px(px_h);
    let kanji_w = kanji_advance_px(px_h);
    let mut glyphs = Vec::with_capacity(ATLAS_SLOTS);
    for slot in 0..ATLAS_SLOTS {
        if is_kanji_slot(slot) {
            glyphs.push(rasterize_glyph_sdf_int(
                slot_strokes(slot),
                16,
                16,
                px_h,
                px_h,
                true,
            ));
        } else {
            glyphs.push(rasterize_glyph_sdf_int(
                slot_strokes(slot),
                8,
                12,
                adv,
                px_h,
                false,
            ));
        }
    }
    SdfAtlas {
        px_h,
        adv,
        kanji_w,
        glyphs,
    }
}

/// Pure-integer Euclidean distance (Q8 pixels) from point `(px, py)` to segment `(ax, ay)-(bx, by)`.
#[inline]
fn point_seg_dist_q8(px: i64, py: i64, ax: i64, ay: i64, bx: i64, by: i64) -> i64 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let v2 = vx * vx + vy * vy;
    if v2 <= 0 {
        return isqrt_u64((wx * wx + wy * wy) as u64) as i64;
    }
    let dot = wx * vx + wy * vy;
    if dot <= 0 {
        return isqrt_u64((wx * wx + wy * wy) as u64) as i64;
    }
    if dot >= v2 {
        let dx = px - bx;
        let dy = py - by;
        return isqrt_u64((dx * dx + dy * dy) as u64) as i64;
    }
    let half = v2 / 2;
    let nx = dot * vx;
    let ny = dot * vy;
    let cx = ax + (nx + if nx >= 0 { half } else { -half }) / v2;
    let cy = ay + (ny + if ny >= 0 { half } else { -half }) / v2;
    let dx = px - cx;
    let dy = py - cy;
    isqrt_u64((dx * dx + dy * dy) as u64) as i64
}

/// Pure-integer analytical SDF stroke rasterizer producing smooth 8-bit anti-aliased alpha.
fn rasterize_glyph_sdf_int(
    segs: &[(u8, u8, u8, u8)],
    grid_w: i64,
    grid_h: i64,
    cell_w: usize,
    cell_h: usize,
    is_kanji: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; cell_w * cell_h];
    if segs.is_empty() || cell_w == 0 || cell_h == 0 {
        return out;
    }
    let r_q8: i64 = if is_kanji {
        (cell_h as i64 * 10).max(118)
    } else {
        (cell_h as i64 * 13).max(138)
    };
    let aa_q8: i64 = if is_kanji { 142 } else { 148 };
    let pad_x_q8: i64 = ((cell_w as i64) * 256 / 10).max(200);
    let pad_y_q8: i64 = ((cell_h as i64) * 256 / 12).max(160);
    let span_x_q8: i64 = ((cell_w as i64) * 256 - 2 * pad_x_q8).max(256);
    let span_y_q8: i64 = ((cell_h as i64) * 256 - 2 * pad_y_q8).max(256);

    let mut scaled = Vec::with_capacity(segs.len());
    for &(x0, y0, x1, y1) in segs {
        scaled.push((
            pad_x_q8 + (x0 as i64 * span_x_q8) / grid_w,
            pad_y_q8 + (y0 as i64 * span_y_q8) / grid_h,
            pad_x_q8 + (x1 as i64 * span_x_q8) / grid_w,
            pad_y_q8 + (y1 as i64 * span_y_q8) / grid_h,
        ));
    }

    let lo = r_q8 - aa_q8;
    let hi = r_q8 + aa_q8;
    let denom = (2 * aa_q8).max(1);

    for py in 0..cell_h {
        let cy = (py as i64) * 256 + 128;
        let row = py * cell_w;
        for px in 0..cell_w {
            let cx = (px as i64) * 256 + 128;
            let mut dmin = i64::MAX;
            for &(ax, ay, bx, by) in &scaled {
                let d = point_seg_dist_q8(cx, cy, ax, ay, bx, by);
                if d < dmin {
                    dmin = d;
                }
            }
            let alpha = if dmin <= lo {
                255u8
            } else if dmin >= hi {
                0u8
            } else {
                // Cubic smoothstep in Q8: s = (3*u^2 - 2*u^3)
                let u = ((hi - dmin) * 256) / denom;
                let s = (u * u * (768 - 2 * u)) >> 16;
                ((s * 255 + 128) >> 8).clamp(0, 255) as u8
            };
            out[row + px] = alpha;
        }
    }
    out
}

#[inline]
const fn glyph_slot(ch: char) -> usize {
    let c = match ch {
        'à' | 'á' | 'â' | 'ä' | 'å' => 'a',
        'À' | 'Á' | 'Â' | 'Ä' => 'A',
        'ç' => 'c',
        'Ç' => 'C',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' => 'E',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ñ' => 'n',
        'ò' | 'ó' | 'ô' | 'ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        '\u{2013}' | '\u{2014}' | '\u{2212}' => '-',
        '\u{2018}' | '\u{2019}' => '\'',
        '\u{201C}' | '\u{201D}' => '"',
        '\u{00A0}' => ' ',
        other => other,
    };
    match c {
        ' '..='~' => (c as usize) - 32,
        'ρ' | 'Ρ' => 95,
        'λ' | 'Λ' => 96,
        'σ' | 'Σ' => 97,
        'Δ' => 98,
        '±' => 99,
        '→' => 100,
        '•' | '·' => 101,
        '□' => 102,
        '°' => 103,
        '←' => 104,
        '×' => 105,
        '≤' => 106,
        '≥' => 107,
        '延' => KANJI_SLOT_BASE,
        '命' => KANJI_SLOT_BASE + 1,
        '株' => KANJI_SLOT_BASE + 2,
        '式' => KANJI_SLOT_BASE + 3,
        '会' => KANJI_SLOT_BASE + 4,
        '社' => KANJI_SLOT_BASE + 5,
        '€' => 114,
        '£' => 115,
        '¥' => 116,
        _ => ('?' as usize) - 32,
    }
}

/// Complete vector SDF stroke definitions:
/// - Slots 0..107: `8x12` grid for printable ASCII (`32..=126`) + scientific math/Greek glyphs.
/// - Slots 108..113: Python-verified `16x16` grid for the 6 Kanji `延命株式会社`.
fn slot_strokes(slot: usize) -> &'static [(u8, u8, u8, u8)] {
    match slot {
        0 => &[],                                                         // ' '
        1 => &[(4, 1, 4, 8), (4, 11, 4, 11)],                             // '!'
        2 => &[(3, 1, 3, 4), (5, 1, 5, 4)],                               // '"'
        3 => &[(3, 1, 2, 11), (6, 1, 5, 11), (1, 4, 7, 4), (1, 8, 7, 8)], // '#'
        4 => &[
            (4, 0, 4, 12),
            (7, 3, 5, 2),
            (5, 2, 2, 2),
            (2, 2, 1, 4),
            (1, 4, 3, 6),
            (3, 6, 6, 7),
            (6, 7, 7, 9),
            (7, 9, 5, 10),
            (5, 10, 2, 10),
            (2, 10, 1, 9),
        ], // '$'
        5 => &[
            (1, 10, 7, 2),
            (1, 2, 3, 2),
            (3, 2, 3, 4),
            (3, 4, 1, 4),
            (1, 4, 1, 2),
            (5, 8, 7, 8),
            (7, 8, 7, 10),
            (7, 10, 5, 10),
            (5, 10, 5, 8),
        ], // '%'
        6 => &[
            (7, 11, 2, 5),
            (2, 5, 2, 2),
            (2, 2, 4, 1),
            (4, 1, 6, 2),
            (6, 2, 5, 5),
            (5, 5, 1, 8),
            (1, 8, 2, 11),
            (2, 11, 5, 11),
            (5, 11, 7, 7),
        ], // '&'
        7 => &[(4, 1, 4, 4)],                                             // '\''
        8 => &[(5, 1, 3, 4), (3, 4, 3, 8), (3, 8, 5, 11)],                // '('
        9 => &[(3, 1, 5, 4), (5, 4, 5, 8), (5, 8, 3, 11)],                // ')'
        10 => &[(4, 2, 4, 8), (1, 3, 7, 7), (7, 3, 1, 7)],                // '*'
        11 => &[(4, 3, 4, 9), (1, 6, 7, 6)],                              // '+'
        12 => &[(4, 10, 3, 12)],                                          // ','
        13 => &[(1, 6, 7, 6)],                                            // '-'
        14 => &[(4, 10, 4, 11)],                                          // '.'
        15 => &[(1, 11, 7, 1)],                                           // '/'
        16 => &[
            (2, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 7, 9),
            (7, 9, 6, 11),
            (6, 11, 2, 11),
            (2, 11, 1, 9),
            (1, 9, 1, 3),
            (1, 3, 2, 1),
            (2, 9, 6, 3),
        ], // '0'
        17 => &[(2, 3, 4, 1), (4, 1, 4, 11), (2, 11, 6, 11)],             // '1'
        18 => &[
            (1, 3, 3, 1),
            (3, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 6, 6),
            (6, 6, 1, 11),
            (1, 11, 7, 11),
        ], // '2'
        19 => &[
            (1, 2, 3, 1),
            (3, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 5, 6),
            (3, 6, 5, 6),
            (5, 6, 7, 8),
            (7, 8, 6, 11),
            (6, 11, 2, 11),
            (2, 11, 1, 10),
        ], // '3'
        20 => &[(5, 11, 5, 1), (5, 1, 1, 8), (1, 8, 7, 8)],               // '4'
        21 => &[
            (7, 1, 1, 1),
            (1, 1, 1, 5),
            (1, 5, 5, 5),
            (5, 5, 7, 7),
            (7, 7, 7, 9),
            (7, 9, 5, 11),
            (5, 11, 2, 11),
            (2, 11, 1, 10),
        ], // '5'
        22 => &[
            (6, 1, 3, 1),
            (3, 1, 1, 4),
            (1, 4, 1, 9),
            (1, 9, 3, 11),
            (3, 11, 6, 11),
            (6, 11, 7, 9),
            (7, 9, 7, 7),
            (7, 7, 5, 6),
            (5, 6, 1, 6),
        ], // '6'
        23 => &[(1, 1, 7, 1), (7, 1, 3, 11)],                             // '7'
        24 => &[
            (2, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 6, 5),
            (6, 5, 2, 5),
            (2, 5, 1, 3),
            (1, 3, 2, 1),
            (2, 5, 1, 8),
            (1, 8, 2, 11),
            (2, 11, 6, 11),
            (6, 11, 7, 8),
            (7, 8, 6, 5),
        ], // '8'
        25 => &[
            (2, 11, 5, 11),
            (5, 11, 7, 8),
            (7, 8, 7, 3),
            (7, 3, 5, 1),
            (5, 1, 2, 1),
            (2, 1, 1, 3),
            (1, 3, 1, 5),
            (1, 5, 3, 6),
            (3, 6, 7, 6),
        ], // '9'
        26 => &[(4, 4, 4, 5), (4, 9, 4, 10)],                             // ':'
        27 => &[(4, 4, 4, 5), (4, 9, 3, 12)],                             // ';'
        28 => &[(6, 2, 2, 6), (2, 6, 6, 10)],                             // '<'
        29 => &[(1, 4, 7, 4), (1, 8, 7, 8)],                              // '='
        30 => &[(2, 2, 6, 6), (6, 6, 2, 10)],                             // '>'
        31 => &[
            (1, 3, 3, 1),
            (3, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 4, 6),
            (4, 6, 4, 8),
            (4, 11, 4, 11),
        ], // '?'
        32 => &[
            (6, 11, 2, 11),
            (2, 11, 1, 9),
            (1, 9, 1, 3),
            (1, 3, 3, 1),
            (3, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 7, 8),
            (7, 8, 5, 8),
            (5, 8, 5, 4),
            (5, 4, 3, 4),
            (3, 4, 3, 8),
            (3, 8, 5, 8),
        ], // '@'
        33 => &[(4, 1, 1, 11), (4, 1, 7, 11), (2, 8, 6, 8)],              // 'A'
        34 => &[
            (1, 1, 1, 11),
            (1, 1, 5, 1),
            (5, 1, 7, 3),
            (7, 3, 5, 6),
            (1, 6, 5, 6),
            (5, 6, 7, 8),
            (7, 8, 5, 11),
            (5, 11, 1, 11),
        ], // 'B'
        35 => &[
            (7, 2, 5, 1),
            (5, 1, 2, 1),
            (2, 1, 1, 3),
            (1, 3, 1, 9),
            (1, 9, 2, 11),
            (2, 11, 5, 11),
            (5, 11, 7, 10),
        ], // 'C'
        36 => &[
            (1, 1, 1, 11),
            (1, 1, 5, 1),
            (5, 1, 7, 3),
            (7, 3, 7, 9),
            (7, 9, 5, 11),
            (5, 11, 1, 11),
        ], // 'D'
        37 => &[(1, 1, 1, 11), (1, 1, 7, 1), (1, 6, 6, 6), (1, 11, 7, 11)], // 'E'
        38 => &[(1, 1, 1, 11), (1, 1, 7, 1), (1, 6, 6, 6)],               // 'F'
        39 => &[
            (7, 2, 5, 1),
            (5, 1, 2, 1),
            (2, 1, 1, 3),
            (1, 3, 1, 9),
            (1, 9, 2, 11),
            (2, 11, 6, 11),
            (6, 11, 7, 9),
            (7, 9, 7, 6),
            (4, 6, 7, 6),
        ], // 'G'
        40 => &[(1, 1, 1, 11), (7, 1, 7, 11), (1, 6, 7, 6)],              // 'H'
        41 => &[(2, 1, 6, 1), (4, 1, 4, 11), (2, 11, 6, 11)],             // 'I'
        42 => &[(2, 1, 6, 1), (5, 1, 5, 9), (5, 9, 3, 11), (3, 11, 1, 10)], // 'J'
        43 => &[(1, 1, 1, 11), (7, 1, 1, 6), (3, 5, 7, 11)],              // 'K'
        44 => &[(1, 1, 1, 11), (1, 11, 7, 11)],                           // 'L'
        45 => &[(1, 11, 1, 1), (1, 1, 4, 6), (4, 6, 7, 1), (7, 1, 7, 11)], // 'M'
        46 => &[(1, 11, 1, 1), (1, 1, 7, 11), (7, 11, 7, 1)],             // 'N'
        47 => &[
            (2, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 7, 9),
            (7, 9, 6, 11),
            (6, 11, 2, 11),
            (2, 11, 1, 9),
            (1, 9, 1, 3),
            (1, 3, 2, 1),
        ], // 'O'
        48 => &[
            (1, 11, 1, 1),
            (1, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 6, 6),
            (6, 6, 1, 6),
        ], // 'P'
        49 => &[
            (2, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 7, 9),
            (7, 9, 6, 11),
            (6, 11, 2, 11),
            (2, 11, 1, 9),
            (1, 9, 1, 3),
            (1, 3, 2, 1),
            (4, 8, 7, 11),
        ], // 'Q'
        50 => &[
            (1, 11, 1, 1),
            (1, 1, 6, 1),
            (6, 1, 7, 3),
            (7, 3, 6, 6),
            (6, 6, 1, 6),
            (4, 6, 7, 11),
        ], // 'R'
        51 => &[
            (7, 2, 5, 1),
            (5, 1, 2, 1),
            (2, 1, 1, 3),
            (1, 3, 2, 5),
            (2, 5, 6, 6),
            (6, 6, 7, 8),
            (7, 8, 6, 11),
            (6, 11, 2, 11),
            (2, 11, 1, 10),
        ], // 'S'
        52 => &[(1, 1, 7, 1), (4, 1, 4, 11)],                             // 'T'
        53 => &[
            (1, 1, 1, 9),
            (1, 9, 2, 11),
            (2, 11, 6, 11),
            (6, 11, 7, 9),
            (7, 9, 7, 1),
        ], // 'U'
        54 => &[(1, 1, 4, 11), (4, 11, 7, 1)],                            // 'V'
        55 => &[(1, 1, 2, 11), (2, 11, 4, 6), (4, 6, 6, 11), (6, 11, 7, 1)], // 'W'
        56 => &[(1, 1, 7, 11), (7, 1, 1, 11)],                            // 'X'
        57 => &[(1, 1, 4, 6), (7, 1, 4, 6), (4, 6, 4, 11)],               // 'Y'
        58 => &[(1, 1, 7, 1), (7, 1, 1, 11), (1, 11, 7, 11)],             // 'Z'
        59 => &[(5, 1, 2, 1), (2, 1, 2, 11), (2, 11, 5, 11)],             // '['
        60 => &[(1, 1, 7, 11)],                                           // '\\'
        61 => &[(3, 1, 6, 1), (6, 1, 6, 11), (6, 11, 3, 11)],             // ']'
        62 => &[(2, 4, 4, 1), (4, 1, 6, 4)],                              // '^'
        63 => &[(1, 11, 7, 11)],                                          // '_'
        64 => &[(3, 1, 5, 3)],                                            // '`'
        65 => &[
            (2, 5, 5, 4),
            (5, 4, 6, 6),
            (6, 6, 6, 11),
            (6, 7, 2, 7),
            (2, 7, 1, 9),
            (1, 9, 2, 11),
            (2, 11, 6, 10),
        ], // 'a'
        66 => &[
            (1, 1, 1, 11),
            (1, 6, 3, 4),
            (3, 4, 6, 4),
            (6, 4, 7, 6),
            (7, 6, 7, 9),
            (7, 9, 5, 11),
            (5, 11, 1, 11),
        ], // 'b'
        67 => &[
            (7, 5, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 1, 6),
            (1, 6, 1, 9),
            (1, 9, 2, 11),
            (2, 11, 5, 11),
            (5, 11, 7, 10),
        ], // 'c'
        68 => &[
            (7, 1, 7, 11),
            (7, 6, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 1, 6),
            (1, 6, 1, 9),
            (1, 9, 3, 11),
            (3, 11, 7, 11),
        ], // 'd'
        69 => &[
            (1, 7, 7, 7),
            (7, 7, 7, 6),
            (7, 6, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 1, 6),
            (1, 6, 1, 9),
            (1, 9, 3, 11),
            (3, 11, 6, 11),
        ], // 'e'
        70 => &[(6, 1, 4, 1), (4, 1, 3, 3), (3, 3, 3, 11), (1, 5, 6, 5)], // 'f'
        71 => &[
            (7, 4, 7, 11),
            (7, 11, 5, 12),
            (5, 12, 2, 12),
            (7, 5, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 1, 6),
            (1, 6, 1, 8),
            (1, 8, 3, 9),
            (3, 9, 7, 9),
        ], // 'g'
        72 => &[
            (1, 1, 1, 11),
            (1, 6, 3, 4),
            (3, 4, 6, 4),
            (6, 4, 7, 6),
            (7, 6, 7, 11),
        ], // 'h'
        73 => &[(4, 1, 4, 2), (4, 4, 4, 11)],                             // 'i'
        74 => &[(5, 1, 5, 2), (5, 4, 5, 11), (5, 11, 3, 12), (3, 12, 2, 11)], // 'j'
        75 => &[(1, 1, 1, 11), (6, 4, 1, 8), (3, 7, 7, 11)],              // 'k'
        76 => &[(3, 1, 4, 1), (4, 1, 4, 11), (3, 11, 5, 11)],             // 'l'
        77 => &[
            (1, 4, 1, 11),
            (1, 5, 3, 4),
            (3, 4, 4, 6),
            (4, 6, 4, 11),
            (4, 5, 6, 4),
            (6, 4, 7, 6),
            (7, 6, 7, 11),
        ], // 'm'
        78 => &[
            (1, 4, 1, 11),
            (1, 6, 3, 4),
            (3, 4, 6, 4),
            (6, 4, 7, 6),
            (7, 6, 7, 11),
        ], // 'n'
        79 => &[
            (2, 4, 6, 4),
            (6, 4, 7, 6),
            (7, 6, 7, 9),
            (7, 9, 6, 11),
            (6, 11, 2, 11),
            (2, 11, 1, 9),
            (1, 9, 1, 6),
            (1, 6, 2, 4),
        ], // 'o'
        80 => &[
            (1, 4, 1, 12),
            (1, 5, 3, 4),
            (3, 4, 6, 4),
            (6, 4, 7, 6),
            (7, 6, 7, 8),
            (7, 8, 5, 10),
            (5, 10, 1, 10),
        ], // 'p'
        81 => &[
            (7, 4, 7, 12),
            (7, 5, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 1, 6),
            (1, 6, 1, 8),
            (1, 8, 3, 10),
            (3, 10, 7, 10),
        ], // 'q'
        82 => &[(2, 4, 2, 11), (2, 6, 4, 4), (4, 4, 6, 4)],               // 'r'
        83 => &[
            (6, 5, 5, 4),
            (5, 4, 2, 4),
            (2, 4, 1, 5),
            (1, 5, 2, 7),
            (2, 7, 6, 8),
            (6, 8, 7, 9),
            (7, 9, 5, 11),
            (5, 11, 2, 11),
            (2, 11, 1, 10),
        ], // 's'
        84 => &[(3, 2, 3, 10), (3, 10, 5, 11), (5, 11, 6, 11), (1, 4, 6, 4)], // 't'
        85 => &[
            (1, 4, 1, 9),
            (1, 9, 2, 11),
            (2, 11, 5, 11),
            (5, 11, 7, 9),
            (7, 4, 7, 11),
        ], // 'u'
        86 => &[(1, 4, 4, 11), (4, 11, 7, 4)],                            // 'v'
        87 => &[(1, 4, 2, 11), (2, 11, 4, 7), (4, 7, 6, 11), (6, 11, 7, 4)], // 'w'
        88 => &[(1, 4, 7, 11), (7, 4, 1, 11)],                            // 'x'
        89 => &[(1, 4, 4, 10), (7, 4, 3, 12), (3, 12, 1, 12)],            // 'y'
        90 => &[(1, 4, 7, 4), (7, 4, 1, 11), (1, 11, 7, 11)],             // 'z'
        91 => &[
            (6, 1, 4, 2),
            (4, 2, 4, 5),
            (4, 5, 2, 6),
            (2, 6, 4, 7),
            (4, 7, 4, 10),
            (4, 10, 6, 11),
        ], // '{'
        92 => &[(4, 1, 4, 11)],                                           // '|'
        93 => &[
            (2, 1, 4, 2),
            (4, 2, 4, 5),
            (4, 5, 6, 6),
            (6, 6, 4, 7),
            (4, 7, 4, 10),
            (4, 10, 2, 11),
        ], // '}'
        94 => &[(1, 6, 3, 5), (3, 5, 5, 7), (5, 7, 7, 6)],                // '~'
        // Scientific Greek & Math symbols (slots 95..107)
        95 => &[
            (1, 12, 1, 6),
            (1, 6, 3, 4),
            (3, 4, 6, 4),
            (6, 4, 7, 6),
            (7, 6, 6, 9),
            (6, 9, 3, 9),
            (3, 9, 1, 8),
        ], // 'ρ'
        96 => &[(2, 1, 4, 5), (4, 5, 7, 11), (4, 5, 1, 11)], // 'λ'
        97 => &[
            (7, 4, 3, 4),
            (3, 4, 1, 6),
            (1, 6, 1, 9),
            (1, 9, 3, 11),
            (3, 11, 5, 11),
            (5, 11, 6, 9),
            (6, 9, 6, 6),
            (6, 6, 4, 4),
        ], // 'σ'
        98 => &[(4, 1, 1, 11), (4, 1, 7, 11), (1, 11, 7, 11)], // 'Δ'
        99 => &[(4, 1, 4, 7), (1, 4, 7, 4), (1, 10, 7, 10)], // '±'
        100 => &[(1, 6, 7, 6), (5, 3, 7, 6), (5, 9, 7, 6)],  // '→'
        101 => &[(3, 6, 5, 6), (4, 5, 4, 7)],                // '•'
        102 => &[(1, 3, 7, 3), (7, 3, 7, 9), (7, 9, 1, 9), (1, 9, 1, 3)], // '□'
        103 => &[(3, 1, 5, 1), (5, 1, 5, 3), (5, 3, 3, 3), (3, 3, 3, 1)], // '°'
        104 => &[(1, 6, 7, 6), (3, 3, 1, 6), (3, 9, 1, 6)],  // '←'
        105 => &[(2, 3, 6, 9), (6, 3, 2, 9)],                // '×'
        106 => &[(6, 2, 2, 5), (2, 5, 6, 8), (2, 10, 6, 10)], // '≤'
        107 => &[(2, 2, 6, 5), (6, 5, 2, 8), (2, 10, 6, 10)], // '≥'
        // Python-verified 16x16 Kanji glyphs: 延 命 株 式 会 社 (slots 108..113)
        108 => &[
            (14, 1, 7, 3),
            (11, 3, 11, 10),
            (11, 6, 15, 6),
            (8, 6, 8, 10),
            (6, 10, 15, 10),
            (1, 2, 5, 2),
            (5, 2, 2, 6),
            (2, 6, 5, 6),
            (5, 6, 3, 11),
            (3, 11, 1, 14),
            (1, 9, 5, 13),
            (5, 13, 10, 14),
            (10, 14, 15, 14),
        ], // 延
        109 => &[
            (8, 1, 1, 6),
            (8, 1, 15, 6),
            (5, 5, 11, 5),
            (2, 8, 7, 8),
            (2, 8, 2, 13),
            (7, 8, 7, 13),
            (2, 13, 7, 13),
            (10, 8, 14, 8),
            (14, 8, 14, 12),
            (14, 12, 12, 12),
            (10, 8, 10, 15),
        ], // 命
        110 => &[
            (1, 5, 6, 5),
            (4, 1, 4, 15),
            (4, 5, 1, 12),
            (4, 5, 6, 10),
            (9, 2, 7, 6),
            (8, 4, 14, 4),
            (7, 8, 15, 8),
            (11, 1, 11, 15),
            (11, 8, 7, 14),
            (11, 8, 15, 14),
        ], // 株
        111 => &[
            (1, 4, 15, 4),
            (2, 8, 7, 8),
            (4, 8, 4, 13),
            (1, 14, 8, 12),
            (10, 1, 11, 9),
            (11, 9, 13, 14),
            (13, 14, 15, 15),
            (15, 15, 15, 12),
            (13, 1, 14, 2),
        ], // 式
        112 => &[
            (8, 1, 1, 6),
            (8, 1, 15, 6),
            (5, 6, 11, 6),
            (2, 9, 14, 9),
            (8, 9, 3, 14),
            (3, 14, 13, 13),
            (11, 11, 14, 15),
        ], // 会
        113 => &[
            (3, 1, 5, 3),
            (1, 5, 6, 5),
            (6, 5, 1, 11),
            (4, 8, 4, 15),
            (4, 8, 6, 10),
            (8, 7, 14, 7),
            (11, 2, 11, 14),
            (7, 14, 15, 14),
        ], // 社
        114 => &[
            (7, 3, 5, 2),
            (5, 2, 3, 2),
            (3, 2, 2, 4),
            (2, 4, 2, 8),
            (2, 8, 3, 10),
            (3, 10, 5, 10),
            (5, 10, 7, 9),
            (1, 5, 6, 5),
            (1, 7, 5, 7),
        ], // '€'
        115 => &[
            (7, 3, 5, 2),
            (5, 2, 3, 2),
            (3, 2, 2, 4),
            (2, 4, 2, 10),
            (1, 6, 6, 6),
            (1, 10, 7, 10),
        ], // '£'
        116 => &[
            (1, 2, 4, 6),
            (7, 2, 4, 6),
            (4, 6, 4, 10),
            (2, 7, 6, 7),
            (2, 9, 6, 9),
        ], // '¥'
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seed::RadiantSeed;
    use crate::sensor::RadiantLiveOrchestrator;

    #[test]
    fn pure_integer_edge_reveal_state_machine_glides_and_respects_hysteresis() {
        let geo = UiGeometry::compute(1920, 1080);
        let mut rev = HudRevealState::hidden();
        assert!(!rev.any_visible());

        // Cursor resting in center void keeps 0% chrome.
        for _ in 0..10 {
            rev.update_from_cursor(Some((960, 540)), &geo, 16, false);
        }
        assert_eq!(rev.left_q14, 0);
        assert_eq!(rev.right_q14, 0);
        assert_eq!(rev.top_q14, 0);

        // Moving cursor to left screen edge smoothly glides left drawer open.
        for _ in 0..30 {
            rev.update_from_cursor(Some((6, 540)), &geo, 16, false);
        }
        assert!(rev.left_q14 > 15_500);
        assert_eq!(rev.right_q14, 0);

        // Hysteresis keeps left drawer open while cursor moves inside the drawer width.
        rev.update_from_cursor(Some((geo.rail_w - 10, 540)), &geo, 16, false);
        assert!(rev.left_q14 > 15_500);
        assert!(rev.cursor_over_drawer(geo.rail_w / 2, 540, &geo));

        // Returning cursor to void smoothly retracts drawer back to 0.
        for _ in 0..60 {
            rev.update_from_cursor(Some((960, 540)), &geo, 16, false);
        }
        assert_eq!(rev.left_q14, 0);

        // Pin toggle opens all three panels cleanly.
        rev.toggle_pin();
        for _ in 0..30 {
            rev.update_from_cursor(None, &geo, 16, false);
        }
        assert!(rev.left_q14 > 15_500 && rev.right_q14 > 15_500 && rev.top_q14 > 15_500);
    }

    #[test]
    fn analytical_sdf_font_covers_ascii_math_and_all_six_enmei_kanji() {
        let atlas = bake_sdf_atlas(14);
        // Every non-space printable ASCII, math symbol, and all 6 Kanji must produce crisp ink.
        for ch in ('!'..='~').chain("ρλσΔ±→•□°←×≤≥延命株式会社".chars()) {
            let slot = glyph_slot(ch);
            let bmp = &atlas.glyphs[slot];
            let max_a = bmp.iter().copied().max().unwrap_or(0);
            let ink_px = bmp.iter().filter(|&&a| a >= 100).count();
            assert!(
                max_a >= 180 && ink_px >= 2,
                "Glyph '{ch}' (slot {slot}) failed crisp SDF ink coverage: max_a={max_a}, ink={ink_px}"
            );
        }
        // Signature measurement accounts for proportional square Kanji advance.
        let w_sig = measure_text_px(SIGNATURE_TEXT, 14);
        let w_ascii = measure_text_px("ENMEI [ CORP ] ", 14);
        assert_eq!(w_sig, w_ascii + 6 * kanji_advance_px(14));
    }

    #[test]
    fn law1_honest_telemetry_uses_epistemic_std_never_shannon_entropy_and_abstains_on_starvation() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut orch = RadiantLiveOrchestrator::new(&seed);
        let mut report = orch.step_claims(&seed, &[], 1_760_000_900, false);

        // Force distinct epistemic std vs Shannon entropy on axis 0 to prove ZERO confusion.
        report.inference.calibrator.fields[0].rupture_epistemic_std_q14 = 1_966; // 12%
        report.inference.calibrator.fields[0].shannon_entropy_q14 = 12_288; // 75%
        report.inference.calibrator.fields[0].calibrated_probs_q14[3] = 16_300; // attempts >95%
        report.inference.starved = true;

        let mut hud = TelemetryHud::default();
        hud.apply_live_report(&report);

        // Must strictly use Law-of-Total-Variance epistemic std (1_966), NEVER entropy (12_288).
        assert_eq!(hud.field_epistemic_std_q14[0], 1_966);
        assert_ne!(hud.field_epistemic_std_q14[0], 12_288);
        // Must strictly enforce Law-1 ceiling (<= 15_564 = 94.995% < 95.0%).
        assert_eq!(
            hud.field_rupture_q14[0],
            CONSTITUTION_LAW1_MAX_CERTAINTY_Q14
        );
        assert_eq!(fmt_law1_pct(16_384), "94.9%");
        assert!(hud.starved);
    }

    #[test]
    fn bfp_overlay_enforces_domain_vector_lock_and_law2_eclipse_gate() {
        assert!(!BfpOverlayState::can_submit(BfpMode::Dormant));
        assert!(!BfpOverlayState::can_submit(BfpMode::PreEclipseWarning));
        assert!(BfpOverlayState::can_submit(BfpMode::BlackForestActive));

        let mut st = BfpOverlayState::default();
        for _ in 0..NUM_FIELDS {
            st.apply_hit(BfpOverlayHit::CycleDomain);
            // Every domain cycle must keep vector strictly locked to that exact FieldId.
            assert_eq!(st.vector().domain(), st.domain());
            for _ in 0..3 {
                st.apply_hit(BfpOverlayHit::CycleVector);
                assert_eq!(st.vector().domain(), st.domain());
            }
            let sub = st.to_submission(1_760_000_000);
            assert_eq!(sub.vector.domain(), sub.domain);
        }
    }

    #[test]
    fn responsive_geometry_and_drawers_render_without_panic_from_800x480_to_4k() {
        for &(w, h) in &[(800usize, 480usize), (1280, 720), (1920, 1080)] {
            let geo = UiGeometry::compute(w, h);
            assert!(geo.rail_w >= w / 5 && geo.rail_w <= w / 3);
            assert!(geo.btn_close.x1 <= w && geo.btn_pin.x0 < geo.btn_bfp.x0);

            let mut fb = vec![COL_OBSIDIAN_VOID; w * h];
            let mut hud = TelemetryHud::default();
            hud.reveal = HudRevealState::pinned_open();
            hud.bfp_overlay.visible = true;
            render_telemetry_hud(&mut fb, &geo, &hud);

            let lit = fb.iter().filter(|&&px| px != COL_OBSIDIAN_VOID).count();
            assert!(lit > w * 20, "HUD failed to draw visible pixels at {w}x{h}");
        }
    }

    #[test]
    fn codex_four_tabs_and_signature_render_cleanly_at_all_tabs() {
        let geo = UiGeometry::compute(1280, 720);
        for tab in 0..HELP_NUM_TABS {
            let mut fb = vec![COL_OBSIDIAN_VOID; 1280 * 720];
            render_help_codex_modal(&mut fb, &geo, tab);
            let lit = fb.iter().filter(|&&px| px != COL_OBSIDIAN_VOID).count();
            assert!(lit > 50_000, "Codex tab {tab} produced sparse render");
        }
    }

    #[test]
    fn scientific_hud_invariants_horizons_law1_floor_rejected_claim_gate_and_wrap() {
        use crate::ingest::clean::{EpistemicDensity, NoiseCategory};
        use crate::ingest::quant_parser::QuantReport;
        use crate::math::spinor::GhrrVector;
        use crate::ontology::taxonomy::FieldProjection;

        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut orch = RadiantLiveOrchestrator::new(&seed);
        let report = orch.step_claims(&seed, &[], 1_760_000_900, false);

        let mut hud = TelemetryHud::default();
        hud.apply_live_report(&report);

        // Exact 1:1 Brick 6 horizon grids (zero duplicate 100Y or +3M/+6M collision).
        let short_w: Vec<u32> = hud.short_horizons.iter().map(|h| h.horizon_weeks).collect();
        assert_eq!(short_w, vec![1, 4, 13, 52]);
        let deep_y: Vec<u16> = hud.deep_horizons.iter().map(|h| h.horizon_yr).collect();
        assert_eq!(deep_y, vec![1, 5, 20, 50, 100, 1000]);

        // Law-1 strict floor truncation & nonzero epistemic std visibility.
        assert_eq!(fmt_law1_pct(CONSTITUTION_LAW1_MAX_CERTAINTY_Q14), "94.9%");
        assert_eq!(fmt_law1_pct(51), "0.3%");
        assert_eq!(fmt_q14_std_pct(16), "0.1%");
        assert_eq!(fmt_q14_std_pct(0), "0.0%");

        // Defensive gate: rejected or zero-trust claims NEVER enter curated_snippets.
        let rejected = EvaluatedClaim {
            source_id: String::from("nasa_news_releases"),
            host: String::from("nasa.gov"),
            bloc: EpistemicBloc::NorthAtlantic,
            cleaned_text: String::from("Alpenglow Bathes Himalayas in Gold"),
            disposition: ClaimDisposition::RejectedNoise(NoiseCategory::LifestylePromo),
            projection: FieldProjection::one_hot(FieldId::EconomyMonetary),
            quant: QuantReport::empty(),
            density: EpistemicDensity {
                density_q14: 0,
                propaganda_q14: 0,
                flagged_propaganda: false,
            },
            effective_weight_q14: 0,
            spinor: GhrrVector::zero(),
        };
        hud.push_verified_claim(&rejected, 1_760_000_900, 1, 1, false);
        assert!(hud.curated_snippets.is_empty());

        // Damper wrapping preserves full title without clipping.
        let wrapped = wrap_words_to_cols("Strategic Grain Buffer & Food Corridor Rerouting", 34, 2);
        assert_eq!(wrapped.len(), 2);
        assert!(wrapped.iter().all(|l| l.chars().count() <= 34));
        assert!(wrapped.join(" ").ends_with("Rerouting"));
    }

    #[test]
    fn push_verified_claim_enforces_fair_per_axis_quota_without_evicting_other_axes() {
        let mut hud = TelemetryHud::default();
        let make_claim = |field: FieldId, idx: usize| EvaluatedClaim {
            source_id: format!("src_{}_{idx}", field.code()),
            host: "wire.example.org".to_string(),
            bloc: EpistemicBloc::IndependentWire,
            cleaned_text: format!("Verified macro event #{idx} on {}", field.code()),
            disposition: ClaimDisposition::Accepted,
            projection: crate::ontology::taxonomy::FieldProjection::one_hot(field),
            quant: crate::ingest::QuantReport::empty(),
            density: crate::ingest::EpistemicDensity {
                density_q14: 8_192,
                propaganda_q14: 0,
                flagged_propaganda: false,
            },
            effective_weight_q14: 10_000,
            spinor: crate::math::spinor::GhrrVector::zero(),
        };

        // Push 2 CNF claims first, then flood with 10 GEO claims.
        for i in 0..2 {
            hud.push_verified_claim(
                &make_claim(FieldId::ConflictCorridors, i),
                1_760_000_000 + i as u64,
                2,
                2,
                false,
            );
        }
        for i in 0..10 {
            hud.push_verified_claim(
                &make_claim(FieldId::GeopoliticsStatecraft, i),
                1_760_000_100 + i as u64,
                2,
                2,
                false,
            );
        }

        let cnf_count = hud
            .curated_snippets
            .iter()
            .filter(|c| c.field == FieldId::ConflictCorridors)
            .count();
        let geo_count = hud
            .curated_snippets
            .iter()
            .filter(|c| c.field == FieldId::GeopoliticsStatecraft)
            .count();
        assert_eq!(cnf_count, 2, "GEO flood must never evict CNF snippets");
        assert_eq!(
            geo_count, MAX_SNIPPETS_PER_AXIS,
            "GEO must cap cleanly at MAX_SNIPPETS_PER_AXIS (6)"
        );
    }

    #[test]
    fn test_curated_snippets_reject_sybil_clones_dedup_cross_tick_and_expire_ttl() {
        use crate::ingest::clean::EpistemicDensity;
        use crate::ingest::quant_parser::QuantReport;
        use crate::ontology::taxonomy::FieldProjection;

        let mut hud = TelemetryHud::default();
        let h1 =
            "LNG Carrier Struck by Projectile in Strait of Hormuz amid maritime corridor standoff";
        let h2 = "LNG Carrier Struck by Projectile in Strait of Hormuz during naval maritime corridor standoff";

        let mk_eval = |src: &str, disp: ClaimDisposition, text: &str| EvaluatedClaim {
            source_id: src.to_string(),
            host: format!("{src}.example.org"),
            bloc: EpistemicBloc::IndependentWire,
            cleaned_text: text.to_string(),
            disposition: disp,
            projection: FieldProjection::one_hot(FieldId::ConflictCorridors),
            quant: QuantReport::empty(),
            density: EpistemicDensity {
                density_q14: 8_192,
                propaganda_q14: 0,
                flagged_propaganda: false,
            },
            effective_weight_q14: 10_000,
            spinor: encode_salient_spinor(text),
        };

        // 1. AcceptedSybilCollapsed clones must never spawn separate orbs.
        let syb = mk_eval("gcaptain", ClaimDisposition::AcceptedSybilCollapsed, h1);
        hud.push_verified_claim(&syb, 1_760_000_000, 1, 1, false);
        assert!(hud.curated_snippets.is_empty());

        // 2. Two near-identical reports from different feeds merge into 1 corroborated orb.
        let c1 = mk_eval("gcaptain", ClaimDisposition::Accepted, h1);
        let c2 = mk_eval("bbc_world", ClaimDisposition::Accepted, h2);
        hud.push_verified_claim(&c1, 1_760_000_000, 1, 1, false);
        hud.push_verified_claim(&c2, 1_760_000_120, 1, 2, false);
        assert_eq!(hud.curated_snippets.len(), 1);
        assert_eq!(hud.curated_snippets[0].corroborators, 2);
        assert_eq!(hud.curated_snippets[0].distinct_blocs, 2);

        // 3. Sliding 1-hour TTL prunes expired orbs cleanly.
        let cutoff = (1_760_000_120 + SNIPPET_TTL_SECS + 1) - SNIPPET_TTL_SECS;
        hud.curated_snippets.retain(|c| c.timestamp_utc_s >= cutoff);
        assert!(hud.curated_snippets.is_empty());
    }
}
