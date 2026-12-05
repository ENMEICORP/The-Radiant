//! THE RADIANT (`0.1.0` — Prime Radiant) — UI: Pure-Integer 3D Prime Radiant Engine & CRT Optics
//!
//! Zero GPU | Zero Runtime Floats | Zero Wireframes | 100% Deterministic `Q1.14` CPU HDR.
//!
//! - Synchronized volumetric 3D spiral-nebula mantle (3,200 bioluminescent motes locked strictly
//!   to the rotation and wave-breathing of all 8 civilizational dendrites).
//! - Elongated 4-zone dendrite anatomy (`0 -> 1000Y`, `70.67°` min 3D inter-axis angle, `48°+`
//!   nearest-axis safety margin):
//!     * Zone 1A (`s ∈ [0.06, 0.16]`): Base Homeostatic Dampers (glacial cyan, Pearl-weighted).
//!     * Zone 1B (`s ∈ [0.17, 0.30]`): Canonical Structural Mechanisms (80 variables).
//!     * Zone 2  (`s ∈ [0.34, 0.66]`): Verified Live Snippets locked strictly to `FieldId` with
//!                                     deterministic per-axis anti-collision spacing.
//!     * Zone 3  (`s ∈ [0.68, 1.00]`): Branching Possible Futures (`+1W..1000Y`, Bricks 4..6).
//! - Dense, razor-fine silvery-white botanical `BTE-P2` transfer-entropy filaments (`[dst][src]`
//!   oriented `src -> dst`, multi-tendril vascular sub-pixel splats) + cyan Pearl damper roots.
//! - Pure-integer 2-pass separable `[1,4,6,4,1]` 1/4-res Gaussian bloom + bilinear upsample +
//!   Python-verified pure-integer ACES Narkowicz filmic LUT (`<= 1/255 LSB` vs `f64`).
//! - Cinema-grade pure-integer CRT power-on (`750 ms`) and power-off (`450 ms`) post-process.

#![allow(clippy::needless_range_loop)]

use std::sync::OnceLock;

use crate::math::fixed::{Q14_ONE, isqrt_u64, round_shift14_i64};
use crate::ontology::mechanisms::NUM_CANONICAL_VARS;
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::{MechanisticNode, RadiantSeed};
use crate::sensor::LiveTickReport;
use crate::sensor::bfp::{cos_q14_from_phase_u32, sin_q14_from_phase_u32};
use crate::ui::telemetry::{
    COL_ALABASTER, COL_CRIMSON, COL_CRIMSON_BG, COL_CYAN, COL_GOLD, COL_HAIRLINE_BRIGHT, COL_MINT,
    COL_OBSIDIAN_VOID, COL_PANEL_CARD, COL_SILVER, FIELD_CODES, FIELD_HUMAN_NAMES, RectI32,
    TelemetryHud, blend_rect, draw_text_aa, draw_wrapped_text_aa, fmt_law1_pct, font_advance_px,
    measure_text_px, q14_to_pct_u32, stroke_rect,
};
use crate::vault::armor::ChrysalisPhase;

// =========================================================================
// PURE-INTEGER 3D CONSTANTS & ANATOMICAL ZONE BOUNDS (`Q1.14`)
// =========================================================================

pub const CAM_Z_MIN_Q14: i32 = 13_926; // 0.85
pub const CAM_Z_DEFAULT_Q14: i32 = 50_790; // 3.10 (frames elongated 0..1000Y dendrites cleanly)
pub const CAM_Z_MAX_Q14: i32 = 104_858; // 6.40

/// Elongated dendrite radial bounds (`r = 0.24 + 1.88 * s` -> `0.24 .. 2.12`).
pub const DENDRITE_R0_Q14: i32 = 3_932; // 0.24
pub const DENDRITE_RSPAN_Q14: i32 = 30_802; // 1.88

/// Strict disjoint anatomical zones along `s ∈ [0, Q14_ONE]`:
pub const ZONE_DAMPER_S_MIN_Q14: i32 = 983; // 0.06
pub const ZONE_DAMPER_S_MAX_Q14: i32 = 2_621; // 0.16
pub const ZONE_MECH_S_MIN_Q14: i32 = 2_785; // 0.17
pub const ZONE_MECH_S_MAX_Q14: i32 = 4_915; // 0.30
pub const ZONE_SNIPPET_S_MIN_Q14: i32 = 5_571; // 0.34
pub const ZONE_SNIPPET_S_MAX_Q14: i32 = 10_813; // 0.66
pub const ZONE_FUTURE_S_MIN_Q14: i32 = 11_141; // 0.68

/// Maximum transverse tube radius for base & snippet nodes (`0.082` -> guaranteed `48°+` margin).
pub const MAX_NODE_RPERP_Q14: i32 = 1_343;
/// Minimum longitudinal spacing between two snippets on the same axis (`0.032`).
pub const MIN_SNIPPET_DS_Q14: i32 = 524;
/// Minimum directed BTE-P2 transfer entropy (`0.150` bits = `2_458 / 16_384`) to render
/// silvery-white botanical filaments (strictly above the 95th-percentile 56-pair null
/// extreme-value bound `0.145` bits at `N = 64`, eliminating calm phantom bridges).
pub const TE_UI_NOISE_FLOOR_Q14: i16 = 2_458;

/// Golden angle in `u32` full-turn phase units (`2^32 * (2 - phi) ≈ 1_640_531_527`).
const GOLDEN_ANGLE_PHASE: u32 = 1_640_531_527;

/// CRT optical transition durations (milliseconds).
pub const CRT_POWER_ON_MS: u32 = 750;
pub const CRT_POWER_OFF_MS: u32 = 450;

// =========================================================================
// PURE-INTEGER 3D VECTOR & QUATERNION ALGEBRA (`Q1.14`, ZERO FLOATS)
// =========================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vec3Q14 {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl Vec3Q14 {
    #[inline]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn add(self, o: Self) -> Self {
        Self {
            x: self.x + o.x,
            y: self.y + o.y,
            z: self.z + o.z,
        }
    }

    #[inline]
    pub const fn sub(self, o: Self) -> Self {
        Self {
            x: self.x - o.x,
            y: self.y - o.y,
            z: self.z - o.z,
        }
    }

    #[inline]
    pub fn scale_q14(self, s_q14: i32) -> Self {
        Self {
            x: round_shift14_i64(self.x as i64 * s_q14 as i64) as i32,
            y: round_shift14_i64(self.y as i64 * s_q14 as i64) as i32,
            z: round_shift14_i64(self.z as i64 * s_q14 as i64) as i32,
        }
    }

    #[inline]
    pub fn dot_q14(self, o: Self) -> i32 {
        let sum =
            self.x as i64 * o.x as i64 + self.y as i64 * o.y as i64 + self.z as i64 * o.z as i64;
        round_shift14_i64(sum) as i32
    }

    #[inline]
    pub fn cross_q14(self, o: Self) -> Self {
        Self {
            x: round_shift14_i64(self.y as i64 * o.z as i64 - self.z as i64 * o.y as i64) as i32,
            y: round_shift14_i64(self.z as i64 * o.x as i64 - self.x as i64 * o.z as i64) as i32,
            z: round_shift14_i64(self.x as i64 * o.y as i64 - self.y as i64 * o.x as i64) as i32,
        }
    }

    #[inline]
    pub fn len_q14(self) -> i32 {
        let l2 = (self.x as i64 * self.x as i64
            + self.y as i64 * self.y as i64
            + self.z as i64 * self.z as i64) as u64;
        isqrt_u64(l2) as i32
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let l = self.len_q14() as i64;
        if l <= 0 {
            return Self::new(Q14_ONE, 0, 0);
        }
        let div_round = |v: i32| -> i32 {
            let num = v as i64 * Q14_ONE as i64;
            let half = l / 2;
            ((num + if num >= 0 { half } else { -half }) / l) as i32
        };
        Self::new(div_round(self.x), div_round(self.y), div_round(self.z))
    }

    #[inline]
    pub fn lerp_q14(self, to: Self, t_q14: i32) -> Self {
        let inv = Q14_ONE - t_q14;
        Self {
            x: round_shift14_i64(self.x as i64 * inv as i64 + to.x as i64 * t_q14 as i64) as i32,
            y: round_shift14_i64(self.y as i64 * inv as i64 + to.y as i64 * t_q14 as i64) as i32,
            z: round_shift14_i64(self.z as i64 * inv as i64 + to.z as i64 * t_q14 as i64) as i32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuatQ14 {
    pub w: i32,
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl Default for QuatQ14 {
    fn default() -> Self {
        Self::identity()
    }
}

impl QuatQ14 {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            w: Q14_ONE,
            x: 0,
            y: 0,
            z: 0,
        }
    }

    /// Builds a unit quaternion from an axis (Q1.14) and angle in `u32` full-turn phase units.
    pub fn from_axis_phase(axis: Vec3Q14, angle_phase: u32) -> Self {
        let n = axis.normalized();
        let half = angle_phase >> 1;
        let s = sin_q14_from_phase_u32(half);
        let c = cos_q14_from_phase_u32(half);
        Self {
            w: c,
            x: round_shift14_i64(n.x as i64 * s as i64) as i32,
            y: round_shift14_i64(n.y as i64 * s as i64) as i32,
            z: round_shift14_i64(n.z as i64 * s as i64) as i32,
        }
        .normalized()
    }

    pub fn mul(self, r: Self) -> Self {
        let w = round_shift14_i64(
            self.w as i64 * r.w as i64
                - self.x as i64 * r.x as i64
                - self.y as i64 * r.y as i64
                - self.z as i64 * r.z as i64,
        ) as i32;
        let x = round_shift14_i64(
            self.w as i64 * r.x as i64 + self.x as i64 * r.w as i64 + self.y as i64 * r.z as i64
                - self.z as i64 * r.y as i64,
        ) as i32;
        let y = round_shift14_i64(
            self.w as i64 * r.y as i64 - self.x as i64 * r.z as i64
                + self.y as i64 * r.w as i64
                + self.z as i64 * r.x as i64,
        ) as i32;
        let z = round_shift14_i64(
            self.w as i64 * r.z as i64 + self.x as i64 * r.y as i64 - self.y as i64 * r.x as i64
                + self.z as i64 * r.w as i64,
        ) as i32;
        Self { w, x, y, z }.normalized()
    }

    pub fn normalized(self) -> Self {
        let l2 = (self.w as i64 * self.w as i64
            + self.x as i64 * self.x as i64
            + self.y as i64 * self.y as i64
            + self.z as i64 * self.z as i64) as u64;
        let l = isqrt_u64(l2) as i64;
        if l <= 0 {
            return Self::identity();
        }
        let div_round = |v: i32| -> i32 {
            let num = v as i64 * Q14_ONE as i64;
            let half = l / 2;
            ((num + if num >= 0 { half } else { -half }) / l) as i32
        };
        Self {
            w: div_round(self.w),
            x: div_round(self.x),
            y: div_round(self.y),
            z: div_round(self.z),
        }
    }

    pub fn to_mat3_q14(self) -> [[i32; 3]; 3] {
        let (w, x, y, z) = (self.w as i64, self.x as i64, self.y as i64, self.z as i64);
        let xx = round_shift14_i64(x * x);
        let yy = round_shift14_i64(y * y);
        let zz = round_shift14_i64(z * z);
        let xy = round_shift14_i64(x * y);
        let xz = round_shift14_i64(x * z);
        let yz = round_shift14_i64(y * z);
        let wx = round_shift14_i64(w * x);
        let wy = round_shift14_i64(w * y);
        let wz = round_shift14_i64(w * z);
        let one = Q14_ONE;
        [
            [one - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), one - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), one - 2 * (xx + yy)],
        ]
    }
}

#[inline]
fn rot_mat3_q14(m: &[[i32; 3]; 3], v: Vec3Q14) -> Vec3Q14 {
    Vec3Q14 {
        x: round_shift14_i64(
            m[0][0] as i64 * v.x as i64 + m[0][1] as i64 * v.y as i64 + m[0][2] as i64 * v.z as i64,
        ) as i32,
        y: round_shift14_i64(
            m[1][0] as i64 * v.x as i64 + m[1][1] as i64 * v.y as i64 + m[1][2] as i64 * v.z as i64,
        ) as i32,
        z: round_shift14_i64(
            m[2][0] as i64 * v.x as i64 + m[2][1] as i64 * v.y as i64 + m[2][2] as i64 * v.z as i64,
        ) as i32,
    }
}

/// Pure-integer hyperbolic Shoemake arcball projection in `Q1.14`.
fn arcball_project_q14(nx_q14: i32, ny_q14: i32) -> Vec3Q14 {
    let r2 = round_shift14_i64(nx_q14 as i64 * nx_q14 as i64 + ny_q14 as i64 * ny_q14 as i64);
    let half_one = Q14_ONE / 2;
    let z = if r2 <= half_one {
        let diff = ((Q14_ONE - r2).max(0) as u64) << 14;
        isqrt_u64(diff) as i32
    } else {
        let denom = isqrt_u64((r2 as u64) << 14).max(1) as i64;
        ((half_one as i64 * Q14_ONE as i64) / denom) as i32
    };
    Vec3Q14::new(nx_q14, ny_q14, z).normalized()
}

/// Pure-integer Fibonacci sphere unit vector (`Q1.14`).
fn fibonacci_sphere_point_q14(idx: usize, total: usize) -> Vec3Q14 {
    let t = total.max(1) as i64;
    let y_q14 = Q14_ONE - (((2 * idx as i64 + 1) * Q14_ONE as i64) / t) as i32;
    let y2_q28 = (y_q14 as i64 * y_q14 as i64).min((Q14_ONE as i64) * (Q14_ONE as i64));
    let r_q14 = isqrt_u64(((Q14_ONE as i64 * Q14_ONE as i64 - y2_q28).max(0)) as u64) as i32;
    let phi = (idx as u32).wrapping_mul(GOLDEN_ANGLE_PHASE);
    let c = cos_q14_from_phase_u32(phi);
    let s = sin_q14_from_phase_u32(phi);
    Vec3Q14::new(
        round_shift14_i64(c as i64 * r_q14 as i64) as i32,
        y_q14,
        round_shift14_i64(s as i64 * r_q14 as i64) as i32,
    )
    .normalized()
}

/// Quadratic lifted great-circle Bezier curve (`u_q14 ∈ [0, Q14_ONE]`).
#[inline]
fn great_circle_bezier_q14(a: Vec3Q14, b: Vec3Q14, lift_q14: i32, u_q14: i32) -> Vec3Q14 {
    let mid_sum = a.add(b);
    let ctrl = if mid_sum.len_q14() > 256 {
        mid_sum.normalized().scale_q14(lift_q14)
    } else {
        Vec3Q14::new(0, lift_q14, 0)
    };
    let inv = Q14_ONE - u_q14;
    let w0 = round_shift14_i64(inv as i64 * inv as i64) as i32;
    let w1 = round_shift14_i64(2 * inv as i64 * u_q14 as i64) as i32;
    let w2 = round_shift14_i64(u_q14 as i64 * u_q14 as i64) as i32;
    a.scale_q14(w0).add(ctrl.scale_q14(w1)).add(b.scale_q14(w2))
}

#[inline]
fn stream_basis_q14(a: Vec3Q14, b: Vec3Q14) -> (Vec3Q14, Vec3Q14) {
    let dir = b.sub(a).normalized();
    let ref_v = if dir.y.abs() < 13_926 {
        Vec3Q14::new(0, Q14_ONE, 0)
    } else {
        Vec3Q14::new(Q14_ONE, 0, 0)
    };
    let u = ref_v.cross_q14(dir).normalized();
    let v = dir.cross_q14(u).normalized();
    (u, v)
}

// =========================================================================
// PYTHON-VERIFIED PURE-INTEGER ACES NARKOWICZ + GAMMA 1/2.2 FILMIC LUT
// =========================================================================

struct FilmicLut {
    ethereal_r: [u8; 1024],
    ethereal_g: [u8; 1024],
    ethereal_b: [u8; 1024],
}

fn filmic_lut() -> &'static FilmicLut {
    static LUT: OnceLock<FilmicLut> = OnceLock::new();
    LUT.get_or_init(|| {
        // Ethereal ACES LUT calibrated to reference optics: x = i / 260, dyadic gamma 353/512 ≈ 1/1.45
        // (1/2 + 1/8 + 1/16 + 1/512 = 0.689453 vs 1/1.45 = 0.689655 -> < 0.2 LSB), anchored on obsidian void.
        let base_r = (COL_OBSIDIAN_VOID >> 16) & 0xFF;
        let base_g = (COL_OBSIDIAN_VOID >> 8) & 0xFF;
        let base_b = COL_OBSIDIAN_VOID & 0xFF;
        let mut ethereal_r = [0u8; 1024];
        let mut ethereal_g = [0u8; 1024];
        let mut ethereal_b = [0u8; 1024];
        ethereal_r[0] = base_r as u8;
        ethereal_g[0] = base_g as u8;
        ethereal_b[0] = base_b as u8;
        for i in 1..1024usize {
            let x = i as u64;
            // Rational ACES with x = i / 260: num = i*(251*i + 780), den = i*(243*i + 15340) + 946400
            let num = x * (251 * x + 780);
            let den = x * (243 * x + 15_340) + 946_400;
            let y_q24 = ((num * 16_777_216 + den / 2) / den).min(16_777_216);
            let s_q12 = isqrt_u64(y_q24);
            let e4 = isqrt_u64(s_q12 << 12);
            let e8 = isqrt_u64(e4 << 12);
            let e16 = isqrt_u64(e8 << 12);
            let e32 = isqrt_u64(e16 << 12);
            let e64 = isqrt_u64(e32 << 12);
            let e128 = isqrt_u64(e64 << 12);
            let e256 = isqrt_u64(e128 << 12);
            let e512 = isqrt_u64(e256 << 12);
            let g = (s_q12 * e8 + 2_048) >> 12;
            let g = (g * e16 + 2_048) >> 12;
            let g = (g * e512 + 2_048) >> 12;
            ethereal_r[i] =
                (base_r as u64 + (((255 - base_r as u64) * g + 2_048) >> 12)).min(255) as u8;
            ethereal_g[i] =
                (base_g as u64 + (((255 - base_g as u64) * g + 2_048) >> 12)).min(255) as u8;
            ethereal_b[i] =
                (base_b as u64 + (((255 - base_b as u64) * g + 2_048) >> 12)).min(255) as u8;
        }
        FilmicLut {
            ethereal_r,
            ethereal_g,
            ethereal_b,
        }
    })
}

#[inline]
const fn mix_hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

// =========================================================================
// 8 CANONICAL TENTACLE FRAMES (`70.67°` MIN SEPARATION, `<= 2 LSB` ORTHO)
// =========================================================================

#[derive(Clone, Copy, Debug)]
pub struct TentacleFrame {
    pub axis: Vec3Q14,
    pub u: Vec3Q14,
    pub v: Vec3Q14,
}

/// Python-verified staggered dual-ring `±28°` orthonormal frames for `FieldId` `0..7`.
pub const TENTACLE_FRAMES: [TentacleFrame; NUM_FIELDS] = [
    TentacleFrame {
        axis: Vec3Q14::new(14_467, 7_692, 0),
        u: Vec3Q14::new(0, 0, -16_384),
        v: Vec3Q14::new(-7_692, 14_467, 0),
    },
    TentacleFrame {
        axis: Vec3Q14::new(10_230, -7_693, 10_230),
        u: Vec3Q14::new(11_585, 0, -11_585),
        v: Vec3Q14::new(5_440, 14_466, 5_440),
    },
    TentacleFrame {
        axis: Vec3Q14::new(0, 7_692, 14_467),
        u: Vec3Q14::new(16_384, 0, 0),
        v: Vec3Q14::new(0, 14_467, -7_692),
    },
    TentacleFrame {
        axis: Vec3Q14::new(-10_230, -7_693, 10_230),
        u: Vec3Q14::new(11_585, 0, 11_585),
        v: Vec3Q14::new(-5_440, 14_466, 5_440),
    },
    TentacleFrame {
        axis: Vec3Q14::new(-14_467, 7_692, 0),
        u: Vec3Q14::new(0, 0, 16_384),
        v: Vec3Q14::new(7_692, 14_467, 0),
    },
    TentacleFrame {
        axis: Vec3Q14::new(-10_230, -7_693, -10_230),
        u: Vec3Q14::new(-11_585, 0, 11_585),
        v: Vec3Q14::new(-5_440, 14_466, -5_440),
    },
    TentacleFrame {
        axis: Vec3Q14::new(0, 7_692, -14_467),
        u: Vec3Q14::new(-16_384, 0, 0),
        v: Vec3Q14::new(0, 14_467, 7_692),
    },
    TentacleFrame {
        axis: Vec3Q14::new(10_230, -7_693, -10_230),
        u: Vec3Q14::new(-11_585, 0, -11_585),
        v: Vec3Q14::new(5_440, 14_466, -5_440),
    },
];

// =========================================================================
// VOLUMETRIC MANTLE, VOID DUST, DENDRITE PHYSICS & CRT TRANSITIONS
// =========================================================================

#[derive(Clone, Copy, Debug)]
struct MantleMote {
    base_dir: Vec3Q14,
    radius_q14: i32,
    arm_idx: u8,
    phase: u32,
    tier: u8,
}

fn build_nebular_mantle() -> Vec<MantleMote> {
    let mut motes = Vec::with_capacity(2_100);
    let mut rng = 0x5241_4449_414E_5431_u64;
    let mut next_q14 = || -> i32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng & 0x3FFF) as i32
    };

    for i in 0..2_100usize {
        let g = (next_q14() + next_q14() + next_q14()) / 3;
        // Pure-integer g^1.25 = g * isqrt(isqrt(g)) on a tighter, airier 2,100-mote living core
        // (~25% smaller radius, zero dense clump, crisp sparkling antique-gold grains).
        let g_half = isqrt_u64((g as u64) << 14);
        let g_quarter = isqrt_u64(g_half << 14) as i32;
        let g125 = round_shift14_i64(g as i64 * g_quarter as i64) as i32;
        let r_q14 = 260 + round_shift14_i64(g125 as i64 * 5_240) as i32; // 0.016 .. 0.336

        let arm_idx = i % NUM_FIELDS;
        let arm_dir = TENTACLE_FRAMES[arm_idx].axis;
        let rand_dir = fibonacci_sphere_point_q14(i, 2_100);
        let pull = ((r_q14 * 3) / 2).clamp(1_638, 10_240);
        let base_dir = rand_dir.lerp_q14(arm_dir, pull).normalized();

        let tier = if r_q14 < 2_294 {
            0
        } else if r_q14 < 4_424 {
            1
        } else if i % 3 == 0 {
            2
        } else {
            3
        };
        let phase = (next_q14() as u32) << 18;
        motes.push(MantleMote {
            base_dir,
            radius_q14: r_q14,
            arm_idx: arm_idx as u8,
            phase,
            tier,
        });
    }
    motes
}

#[derive(Clone, Copy, Debug)]
struct VoidDust {
    pos: Vec3Q14,
    rgb: [u16; 3],
    phase: u32,
}

fn build_deep_void_dust() -> Vec<VoidDust> {
    let mut pts = Vec::with_capacity(560);
    let mut rng = 0x5241_4449_414E_5432_u64;
    let mut next_q14 = || -> i32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng & 0x3FFF) as i32
    };
    for i in 0..560usize {
        let dir = fibonacci_sphere_point_q14(i, 560);
        let rad_q14 = 26_214 + round_shift14_i64(next_q14() as i64 * 32_768) as i32; // 1.6..3.6
        let phase = (next_q14() as u32) << 18;
        let rgb = if i % 7 == 0 {
            [86, 66, 32]
        } else if i % 11 == 0 {
            [34, 76, 108]
        } else {
            [36, 48, 66]
        };
        pts.push(VoidDust {
            pos: dir.scale_q14(rad_q14),
            rgb,
            phase,
        });
    }
    pts
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrondBranch {
    EquilibriumTrunk,
    KardashevGold,
    DamperCyan,
    EscalationCrimson,
}

#[derive(Clone, Copy, Debug)]
struct ArmPhysics {
    stress_q14: i32,
    rupture_q14: i32,
    epistemic_std_q14: i32,
    r_tipping_q14: i32,
    damper_energy_q14: i32,
    is_anomaly: bool,
    csd_warn: bool,
    /// Wave phase advance per millisecond (`u32` phase units/ms).
    wave_phase_per_ms: u32,
}

impl Default for ArmPhysics {
    fn default() -> Self {
        Self {
            stress_q14: 983,
            rupture_q14: 164,
            epistemic_std_q14: 2_458,
            r_tipping_q14: 0,
            damper_energy_q14: 2_458,
            is_anomaly: false,
            csd_warn: false,
            wave_phase_per_ms: 150_000,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SecularVisualState {
    kardashev_1000y_q14: i32,
    offworld_redundancy_q14: i32,
    v_preserve_q14: i32,
    offworld_v_preserve_q14: i32,
    cone_width_6m_q14: i32,
}

impl Default for SecularVisualState {
    fn default() -> Self {
        Self {
            kardashev_1000y_q14: 18_022,
            offworld_redundancy_q14: 4_096,
            v_preserve_q14: 0,
            offworld_v_preserve_q14: 1_311,
            cone_width_6m_q14: 3_277,
        }
    }
}

/// Evaluates a point along dendrite `f` at longitudinal coordinate `s_q14 ∈ [0, Q14_ONE]`.
#[inline]
fn eval_tentacle_point_q14(
    f: usize,
    s_q14: i32,
    branch: FrondBranch,
    time_ms: u64,
    arm: &ArmPhysics,
    sec: &SecularVisualState,
) -> Vec3Q14 {
    let fr = &TENTACLE_FRAMES[f % NUM_FIELDS];
    let s = s_q14.clamp(0, Q14_ONE);
    let radial = DENDRITE_R0_Q14 + round_shift14_i64(DENDRITE_RSPAN_Q14 as i64 * s as i64) as i32;

    // Gentle organic harmonic sway (strictly bounded <= 0.14*s^1.5 to preserve 48°+ axis margin)
    let t_phase = (time_ms.wrapping_mul(arm.wave_phase_per_ms as u64)) as u32;
    let s_phase = (s as u32).wrapping_mul(240_000); // ~5.75 rad graceful full S-wave along dendrite
    let axis_shift = (f as u32).wrapping_mul(536_870_912); // f * 45 deg
    let phase = s_phase.wrapping_sub(t_phase).wrapping_add(axis_shift);
    let phase2 = s_phase
        .wrapping_mul(2)
        .wrapping_sub(t_phase.wrapping_add(t_phase >> 2))
        .wrapping_add(axis_shift);
    let phase_v = (s_phase - (s_phase >> 2))
        .wrapping_sub(t_phase)
        .wrapping_add(axis_shift)
        .wrapping_add(820_000_000);

    // Smooth s^1.5 envelope (graceful early undulation while staying well inside 48deg+ zone margin)
    let sqrt_s = isqrt_u64((s as u64) << 14) as i32;
    let s15 = round_shift14_i64(s as i64 * sqrt_s as i64) as i32;
    let sway_amp = 3_450 + (arm.stress_q14.clamp(0, Q14_ONE) >> 3); // ~0.21 .. 0.33 sinuous organic wave
    let sway = round_shift14_i64(s15 as i64 * sway_amp as i64) as i32;

    let mut off_u = round_shift14_i64(sin_q14_from_phase_u32(phase) as i64 * sway as i64) as i32
        + (round_shift14_i64(cos_q14_from_phase_u32(phase2) as i64 * sway as i64) as i32 >> 2);
    let mut off_v = round_shift14_i64(cos_q14_from_phase_u32(phase_v) as i64 * sway as i64) as i32
        + (round_shift14_i64(sin_q14_from_phase_u32(phase2) as i64 * sway as i64) as i32 >> 3);

    // Branching unfurls smoothly exclusively in the Possible Futures Crown (`s > 0.62`, i.e., 10_158)
    let b = if s > 10_158 {
        (((s - 10_158) as i64 * Q14_ONE as i64) / (Q14_ONE - 10_158) as i64)
            .clamp(0, Q14_ONE as i64) as i32
    } else {
        0
    };
    let b2 = round_shift14_i64(b as i64 * b as i64) as i32;
    let mut extra_r = 0i32;

    match branch {
        FrondBranch::EquilibriumTrunk => {}
        FrondBranch::KardashevGold => {
            let spread = 4_260 + (sec.cone_width_6m_q14 >> 2) + (sec.offworld_redundancy_q14 >> 3);
            off_u += round_shift14_i64(b2 as i64 * spread as i64) as i32;
            let k_excess = (sec.kardashev_1000y_q14 - 11_469).clamp(0, 14_000);
            extra_r = round_shift14_i64(b as i64 * (1_800 + (k_excess >> 2)) as i64) as i32;
        }
        FrondBranch::DamperCyan => {
            let reach =
                3_932 + (((arm.damper_energy_q14 + sec.v_preserve_q14).clamp(0, Q14_ONE)) >> 2);
            off_v += round_shift14_i64(b2 as i64 * reach as i64) as i32;
            off_u -= round_shift14_i64(b2 as i64 * 1_400) as i32;
            let v_reach = (arm.damper_energy_q14 + sec.offworld_v_preserve_q14).clamp(0, Q14_ONE);
            extra_r = round_shift14_i64(b as i64 * (900 + (v_reach >> 2)) as i64) as i32;
        }
        FrondBranch::EscalationCrimson => {
            let drv = arm
                .rupture_q14
                .max((arm.stress_q14 * 7) / 10)
                .clamp(0, Q14_ONE);
            let amp = 2_950 + ((drv * 5) >> 4);
            let curl_amp = 650 + (arm.r_tipping_q14.clamp(0, Q14_ONE) >> 4);
            let curl =
                round_shift14_i64(sin_q14_from_phase_u32(phase2) as i64 * curl_amp as i64) as i32;
            off_u -= round_shift14_i64(b2 as i64 * amp as i64) as i32;
            off_v -= round_shift14_i64(b2 as i64 * ((amp * 62) / 100) as i64) as i32
                + round_shift14_i64(b as i64 * curl as i64) as i32;
            extra_r = round_shift14_i64(b as i64 * (480 + ((drv * 3) >> 3)) as i64) as i32;
        }
    }

    fr.axis
        .scale_q14(radial + extra_r)
        .add(fr.u.scale_q14(off_u))
        .add(fr.v.scale_q14(off_v))
}

#[inline]
fn particle_agitation_jiggle_q14(
    stress_q14: i32,
    is_anomaly: bool,
    seed_id: u32,
    time_ms: u64,
) -> Vec3Q14 {
    let raw = if is_anomaly {
        stress_q14.max(12_288)
    } else {
        stress_q14.max(0)
    };
    // Subtle living 3D organic shimmer even in calm equilibrium (amp = 24 Q14 ≈ 0.0015 units),
    // smoothly intensifying up to 132 Q14 under elevated stress or Dragon-King anomalies.
    let amp: i32 = if raw < 4_260 {
        22 + ((raw * 14) >> 12)
    } else {
        let gain = (((raw - 4_260) as i64 * Q14_ONE as i64) / 12_124).clamp(0, 19_660) as i32;
        let g2 = round_shift14_i64(gain as i64 * gain as i64) as i32;
        38 + ((g2 * 82) >> 14) + if is_anomaly { 16 } else { 0 }
    };
    let phi = mix_hash_u32(seed_id.wrapping_mul(1_234_567_891));
    let w1 = 2_200_000u32.saturating_add((raw.clamp(0, Q14_ONE) as u32) * 140);
    let w2 = 3_600_000u32.saturating_add((raw.clamp(0, Q14_ONE) as u32) * 210);
    let t1 = (time_ms as u32).wrapping_mul(w1).wrapping_add(phi);
    let t2 = (time_ms as u32)
        .wrapping_mul(w2)
        .wrapping_add(phi.wrapping_mul(3));
    Vec3Q14::new(
        round_shift14_i64(sin_q14_from_phase_u32(t1) as i64 * amp as i64) as i32
            + (round_shift14_i64(cos_q14_from_phase_u32(t2) as i64 * amp as i64) as i32 >> 2),
        round_shift14_i64(
            cos_q14_from_phase_u32(t1.wrapping_add(1_073_741_824)) as i64 * amp as i64,
        ) as i32,
        round_shift14_i64(sin_q14_from_phase_u32(t2.wrapping_add(715_827_882)) as i64 * amp as i64)
            as i32,
    )
}

// =========================================================================
// PARTICLE, BOTANICAL BTE-P2 ARC & CRT TRANSITION TYPES
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleKind {
    BaseDamper,
    StructuralMechanism,
    VerifiedSnippet,
}

#[derive(Clone, Debug)]
pub struct RadiantParticle {
    pub kind: ParticleKind,
    pub id: u64,
    pub field: FieldId,
    pub polarity: i8,
    pub is_damper: bool,
    pub is_dragon_king: bool,
    pub stress_q14: i32,
    pub epistemic_std_q14: i16,
    pub trust_q14: i16,
    pub corroborators: u8,
    pub pos_world: Vec3Q14,
    pub screen_x: i32,
    pub screen_y: i32,
    pub screen_depth_q14: i32,
    pub hit_radius_px: i32,
    pub visible: bool,
    pub short_tag: String,
    pub title: String,
    pub detail: String,
    pub source_badge: String,
    pub arm_s_q14: i32,
    pub branch: FrondBranch,
    pub local_offset: Vec3Q14,
}

/// Directed silvery-white botanical BTE-P2 entropy bridge (`src -> dst`) or cyan Pearl damper root.
#[derive(Clone, Copy, Debug)]
pub struct BotanicalTransferBridge {
    pub src_field: FieldId,
    pub dst_field: FieldId,
    pub src_pos: Vec3Q14,
    pub dst_pos: Vec3Q14,
    pub weight_q14: i16,
    pub is_damper_root: bool,
    pub src_particle: Option<usize>,
    pub dst_particle: Option<usize>,
}

/// Pure-integer CRT power-on / power-off optical state machine (zero impact when `Live`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrtPhase {
    PowerOn { elapsed_ms: u32 },
    Live,
    PowerOff { elapsed_ms: u32 },
    Off,
}

impl CrtPhase {
    pub const fn start_power_on() -> Self {
        Self::PowerOn { elapsed_ms: 0 }
    }

    pub fn trigger_power_off(&mut self) {
        if !matches!(self, Self::PowerOff { .. } | Self::Off) {
            *self = Self::PowerOff { elapsed_ms: 0 };
        }
    }

    pub fn skip_power_on(&mut self) {
        if matches!(self, Self::PowerOn { .. }) {
            *self = Self::Live;
        }
    }

    pub fn advance(&mut self, dt_ms: u32) {
        match *self {
            Self::PowerOn { elapsed_ms } => {
                let next = elapsed_ms.saturating_add(dt_ms);
                if next >= CRT_POWER_ON_MS {
                    *self = Self::Live;
                } else {
                    *self = Self::PowerOn { elapsed_ms: next };
                }
            }
            Self::PowerOff { elapsed_ms } => {
                let next = elapsed_ms.saturating_add(dt_ms);
                if next >= CRT_POWER_OFF_MS {
                    *self = Self::Off;
                } else {
                    *self = Self::PowerOff { elapsed_ms: next };
                }
            }
            Self::Live | Self::Off => {}
        }
    }

    #[inline]
    pub const fn is_finished_off(self) -> bool {
        matches!(self, Self::Off)
    }
}

/// Applies cinema-grade pure-integer CRT power-on or power-off phosphor optics in-place.
/// Strictly zero-cost immediate return when `phase == CrtPhase::Live`.
pub fn apply_crt_transition(
    fb: &mut [u32],
    scratch: &mut Vec<u32>,
    fb_w: usize,
    fb_h: usize,
    phase: CrtPhase,
) {
    if fb_w < 8 || fb_h < 8 || fb.len() < fb_w * fb_h {
        return;
    }
    match phase {
        CrtPhase::Live => {}
        CrtPhase::Off => {
            fb[..fb_w * fb_h].fill(COL_OBSIDIAN_VOID);
        }
        CrtPhase::PowerOn { elapsed_ms } => {
            // Stage 1 (0..160 ms): horizontal phosphor slit snaps open from center
            // Stage 2 (160..580 ms): smooth cubic-out vertical aperture opens exposing live scene
            // Stage 3 (580..750 ms): gentle settling bloom fade
            let (half_w_q14, half_h_q14, flash_q8) = if elapsed_ms < 160 {
                let u = ((elapsed_ms as i64 * Q14_ONE as i64) / 160) as i32;
                let u2 = round_shift14_i64(u as i64 * u as i64) as i32;
                let hw = 256 + round_shift14_i64(u2 as i64 * (Q14_ONE - 256) as i64) as i32;
                let hh = 120 + (u >> 6);
                (hw, hh, 210u32)
            } else if elapsed_ms < 580 {
                let u = (((elapsed_ms - 160) as i64 * Q14_ONE as i64) / 420) as i32;
                let inv = Q14_ONE - u;
                let inv2 = round_shift14_i64(inv as i64 * inv as i64) as i32;
                let inv3 = round_shift14_i64(inv2 as i64 * inv as i64) as i32;
                let ease = Q14_ONE - inv3; // cubic-out
                let hh = 180 + round_shift14_i64(ease as i64 * (Q14_ONE - 180) as i64) as i32;
                let flash = ((inv as u32 * 165) >> 14).min(180);
                (Q14_ONE, hh, flash)
            } else {
                let rem = (CRT_POWER_ON_MS - elapsed_ms) as u32;
                let flash = (rem * 55) / 170;
                (Q14_ONE, Q14_ONE, flash)
            };
            render_crt_aperture(fb, scratch, fb_w, fb_h, half_w_q14, half_h_q14, flash_q8);
        }
        CrtPhase::PowerOff { elapsed_ms } => {
            // Stage 1 (0..250 ms): smooth cubic-in vertical collapse into bright horizontal slit
            // Stage 2 (250..390 ms): rapid horizontal collapse into center phosphor ember
            // Stage 3 (390..450 ms): ember decay to obsidian void
            if elapsed_ms >= 390 {
                let rem = (CRT_POWER_OFF_MS - elapsed_ms) as u32;
                let ember = (rem * 255) / 60;
                fb[..fb_w * fb_h].fill(COL_OBSIDIAN_VOID);
                draw_crt_ember_dot(fb, fb_w, fb_h, ember);
                return;
            }
            let (half_w_q14, half_h_q14, flash_q8) = if elapsed_ms < 250 {
                let u = ((elapsed_ms as i64 * Q14_ONE as i64) / 250) as i32;
                let u2 = round_shift14_i64(u as i64 * u as i64) as i32;
                let u3 = round_shift14_i64(u2 as i64 * u as i64) as i32;
                let hh = (Q14_ONE - u3).max(160);
                let flash = ((u as u32 * 185) >> 14).min(200);
                (Q14_ONE, hh, flash)
            } else {
                let u = (((elapsed_ms - 250) as i64 * Q14_ONE as i64) / 140) as i32;
                let u2 = round_shift14_i64(u as i64 * u as i64) as i32;
                let hw = (Q14_ONE - u2).max(160);
                (hw, 150, 235u32)
            };
            render_crt_aperture(fb, scratch, fb_w, fb_h, half_w_q14, half_h_q14, flash_q8);
        }
    }
}

fn render_crt_aperture(
    fb: &mut [u32],
    scratch: &mut Vec<u32>,
    fb_w: usize,
    fb_h: usize,
    half_w_q14: i32,
    half_h_q14: i32,
    flash_q8: u32,
) {
    let n = fb_w * fb_h;
    if half_w_q14 >= Q14_ONE && half_h_q14 >= Q14_ONE {
        if flash_q8 == 0 {
            return;
        }
        // Subtle warm-alabaster settling bloom pulse without copying buffer
        for px in &mut fb[..n] {
            let r = (((*px >> 16) & 0xFF) + ((flash_q8 * 3) >> 2)).min(255);
            let g = (((*px >> 8) & 0xFF) + ((flash_q8 * 3) >> 2)).min(255);
            let b = ((*px & 0xFF) + flash_q8).min(255);
            *px = (r << 16) | (g << 8) | b;
        }
        return;
    }

    if scratch.len() < n {
        scratch.resize(n, COL_OBSIDIAN_VOID);
    }
    scratch[..n].copy_from_slice(&fb[..n]);
    fb[..n].fill(COL_OBSIDIAN_VOID);

    let win_w = (((fb_w as i64 * half_w_q14 as i64) >> 14) as usize).clamp(2, fb_w);
    let win_h = (((fb_h as i64 * half_h_q14 as i64) >> 14) as usize).clamp(2, fb_h);
    let x0 = (fb_w - win_w) / 2;
    let y0 = (fb_h - win_h) / 2;
    let x1 = x0 + win_w;
    let y1 = y0 + win_h;

    for dy in y0..y1 {
        let sy = ((dy - y0) * fb_h) / win_h;
        let src_row = sy.min(fb_h - 1) * fb_w;
        let dst_row = dy * fb_w;
        let on_v_edge = dy == y0 || dy + 1 == y1;
        for dx in x0..x1 {
            let sx = ((dx - x0) * fb_w) / win_w;
            let base = scratch[src_row + sx.min(fb_w - 1)];
            let (mut r, mut g, mut b) = ((base >> 16) & 0xFF, (base >> 8) & 0xFF, base & 0xFF);
            if on_v_edge {
                // Crisp alabaster-cyan horizontal phosphor scan edge
                r = (r + 130 + (flash_q8 >> 1)).min(255);
                g = (g + 165 + (flash_q8 >> 1)).min(255);
                b = (b + 205 + (flash_q8 >> 1)).min(255);
            } else if flash_q8 > 0 {
                // Subtle chromatic phosphor lift during rapid aperture sweep
                let chroma = if dx <= x0 + 2 { 32 } else { 0 };
                r = (r + ((flash_q8 * 7) >> 3)).min(255);
                g = (g + ((flash_q8 * 8) >> 3)).min(255);
                b = (b + flash_q8 + chroma).min(255);
            }
            fb[dst_row + dx] = (r << 16) | (g << 8) | b;
        }
    }
}

fn draw_crt_ember_dot(fb: &mut [u32], fb_w: usize, fb_h: usize, intensity: u32) {
    let cx = fb_w / 2;
    let cy = fb_h / 2;
    for dy in -3i32..=3 {
        let py = cy as i32 + dy;
        if py < 0 || py >= fb_h as i32 {
            continue;
        }
        for dx in -3i32..=3 {
            let px = cx as i32 + dx;
            if px < 0 || px >= fb_w as i32 {
                continue;
            }
            let d2 = (dx * dx + dy * dy) as u32;
            if d2 <= 9 {
                let falloff = (10 - d2) * intensity / 10;
                let r = ((falloff * 235) / 255).min(255);
                let g = ((falloff * 244) / 255).min(255);
                let b = falloff.min(255);
                fb[py as usize * fb_w + px as usize] = (r << 16) | (g << 8) | b;
            }
        }
    }
}

// =========================================================================
// PRIME RADIANT 3D OBSERVATORY ENGINE (PURE INTEGER, 60 FPS)
// =========================================================================

pub struct PrimeRadiant {
    pub orientation: QuatQ14,
    /// Gentle cosmic drift per millisecond in phase units (`x, y, z`).
    pub drift_phase_per_ms: [i32; 3],
    pub z_cam_q14: i32,
    pub target_z_cam_q14: i32,
    pub focus_pos: Vec3Q14,
    pub target_focus_pos: Vec3Q14,
    pub time_ms: u64,
    pub dragging: bool,
    pub last_mouse: (usize, usize),
    pub cursor_pos: (usize, usize),
    pub particles: Vec<RadiantParticle>,
    pub bridges: Vec<BotanicalTransferBridge>,
    pub hovered_particle: Option<usize>,
    pub selected_particle: Option<usize>,
    pub crt_phase: CrtPhase,
    pub chrysalis_phase: ChrysalisPhase,
    drag_moved: bool,
    mantle: Vec<MantleMote>,
    void_dust: Vec<VoidDust>,
    arms: [ArmPhysics; NUM_FIELDS],
    secular: SecularVisualState,
    rho_eff_q14: i32,
    spinor_coherence_q14: i32,
    hdr_buf: Vec<[u16; 3]>,
    bloom_a: Vec<[u16; 3]>,
    bloom_b: Vec<[u16; 3]>,
    crt_scratch: Vec<u32>,
    last_synced_tick: u64,
    last_snippet_count: usize,
}

impl Default for PrimeRadiant {
    fn default() -> Self {
        Self::new()
    }
}

impl PrimeRadiant {
    pub fn new() -> Self {
        Self {
            orientation: QuatQ14::from_axis_phase(
                Vec3Q14::new(3_604, 16_384, 2_294),
                355_000_000, // ~30 deg pleasing initial 3D perspective
            ),
            drift_phase_per_ms: [1_200, 10_500, 750],
            z_cam_q14: CAM_Z_DEFAULT_Q14,
            target_z_cam_q14: CAM_Z_DEFAULT_Q14,
            focus_pos: Vec3Q14::default(),
            target_focus_pos: Vec3Q14::default(),
            time_ms: 0,
            dragging: false,
            last_mouse: (0, 0),
            cursor_pos: (0, 0),
            particles: Vec::with_capacity(128),
            bridges: Vec::with_capacity(16),
            hovered_particle: None,
            selected_particle: None,
            crt_phase: CrtPhase::start_power_on(),
            chrysalis_phase: ChrysalisPhase::Idle,
            drag_moved: false,
            mantle: build_nebular_mantle(),
            void_dust: build_deep_void_dust(),
            arms: [ArmPhysics::default(); NUM_FIELDS],
            secular: SecularVisualState::default(),
            rho_eff_q14: 8_470,
            spinor_coherence_q14: 5_734,
            hdr_buf: Vec::new(),
            bloom_a: Vec::new(),
            bloom_b: Vec::new(),
            crt_scratch: Vec::new(),
            last_synced_tick: u64::MAX,
            last_snippet_count: usize::MAX,
        }
    }

    pub fn reset_view(&mut self) {
        self.target_focus_pos = Vec3Q14::default();
        self.target_z_cam_q14 = CAM_Z_DEFAULT_Q14;
        self.selected_particle = None;
    }

    pub fn clear_selection(&mut self) {
        self.selected_particle = None;
    }

    /// Synchronizes all 8 dendrites, all 80 base dampers & mechanisms, all verified live snippets,
    /// and all silvery-white botanical BTE-P2 transfer bridges strictly from `RadiantSeed`,
    /// `LiveTickReport`, and `TelemetryHud`.
    pub fn sync_from_state(
        &mut self,
        seed: &RadiantSeed,
        report: Option<&LiveTickReport>,
        hud: &TelemetryHud,
    ) {
        if self.last_synced_tick == hud.tick_id
            && self.last_snippet_count == hud.curated_snippets.len()
            && !self.particles.is_empty()
        {
            return;
        }
        self.last_synced_tick = hud.tick_id;
        self.last_snippet_count = hud.curated_snippets.len();

        let prev_sel = self
            .selected_particle
            .and_then(|i| self.particles.get(i))
            .map(|p| (p.kind, p.id));

        self.rho_eff_q14 = hud.rho_eff_q14.clamp(0, 29_491);
        self.spinor_coherence_q14 = (hud.spinor_similarity_q14 as i32).clamp(0, Q14_ONE);
        self.chrysalis_phase = hud.chrysalis_phase;

        let k1000 = hud
            .deep_horizons
            .last()
            .map(|h| h.kardashev_mean_q14)
            .unwrap_or(18_022);
        let cone6m = hud
            .short_horizons
            .last()
            .map(|h| h.rupture_std_q14 as i32 * 2)
            .unwrap_or(3_277)
            .clamp(1_200, Q14_ONE);
        self.secular = SecularVisualState {
            kardashev_1000y_q14: k1000.clamp(10_000, 36_000),
            offworld_redundancy_q14: (hud.offworld_redundancy_100y_q14 as i32).clamp(0, Q14_ONE),
            v_preserve_q14: (hud.law0_v_preserve_q14 as i32).clamp(0, Q14_ONE),
            offworld_v_preserve_q14: (hud.offworld_v_preserve_q14 as i32).clamp(0, Q14_ONE),
            cone_width_6m_q14: cone6m,
        };

        for f in 0..NUM_FIELDS {
            let stress_q14 = (hud.field_stress_q14[f] as i32).clamp(0, 20_000);
            let rupture_q14 = (hud.field_rupture_q14[f] as i32).clamp(0, Q14_ONE);
            let std_q14 = (hud.field_epistemic_std_q14[f] as i32).clamp(400, Q14_ONE);
            let mut damper_e = 2_458i32;
            for d in &hud.top_dampers {
                if d.field.index() == f {
                    damper_e =
                        damper_e.max(5_734 + ((d.mitigation_ratio_q14 as i32 * 10_650) >> 14));
                }
            }
            let is_anom = hud.field_dragon_king[f];
            let speed = 130_000u32
                + ((stress_q14.max(0) as u32) * 9)
                + ((rupture_q14.max(0) as u32) * 7)
                + if is_anom { 65_000 } else { 0 };
            self.arms[f] = ArmPhysics {
                stress_q14,
                rupture_q14,
                epistemic_std_q14: std_q14,
                r_tipping_q14: hud.field_r_tipping_q14[f].clamp(0, Q14_ONE),
                damper_energy_q14: damper_e.clamp(0, Q14_ONE),
                is_anomaly: is_anom,
                csd_warn: hud.field_csd_warn[f],
                wave_phase_per_ms: speed,
            };
        }

        self.particles.clear();
        self.bridges.clear();

        // -----------------------------------------------------------------
        // ZONE 1: BASE DAMPERS (`[0.06..0.16]`) & MECHANISMS (`[0.17..0.30]`)
        // Strictly anchored on `node.primary: FieldId`!
        // -----------------------------------------------------------------
        let n_vars = seed.nodes.len().min(NUM_CANONICAL_VARS);
        let mut damper_totals = [0usize; NUM_FIELDS];
        let mut mech_totals = [0usize; NUM_FIELDS];
        for n in seed.nodes.iter().take(n_vars) {
            let f = n.primary.index();
            if n.is_damper {
                damper_totals[f] += 1;
            } else {
                mech_totals[f] += 1;
            }
        }
        let mut damper_seen = [0usize; NUM_FIELDS];
        let mut mech_seen = [0usize; NUM_FIELDS];
        let mut strongest_esc: Option<(i32, usize)> = None;

        for (id, node) in seed.nodes.iter().take(n_vars).enumerate() {
            let f_idx = node.primary.index();
            let fr = &TENTACLE_FRAMES[f_idx];
            let field_stress = hud.field_stress_q14[f_idx] as i32;
            let ranked_damper_boost = hud
                .top_dampers
                .iter()
                .find(|d| d.damper_var_id as usize == id)
                .map(|d| (d.mitigation_ratio_q14 as i32).max(4_096))
                .unwrap_or(0);
            let combined_stress = field_stress.max(ranked_damper_boost);
            let is_anom =
                !node.is_damper && hud.field_dragon_king[f_idx] && combined_stress >= 8_192;
            let polarity: i8 = if node.is_damper {
                -1
            } else if combined_stress >= 6_554 || is_anom {
                1
            } else {
                0
            };

            let (kind, arm_s_q14, slot, total_in_band) = if node.is_damper {
                let s = damper_seen[f_idx];
                damper_seen[f_idx] += 1;
                let tot = damper_totals[f_idx].max(1);
                let span = ZONE_DAMPER_S_MAX_Q14 - ZONE_DAMPER_S_MIN_Q14;
                let pos_s =
                    ZONE_DAMPER_S_MIN_Q14 + (((2 * s + 1) as i32 * span) / (2 * tot as i32));
                (ParticleKind::BaseDamper, pos_s, s, tot)
            } else {
                let s = mech_seen[f_idx];
                mech_seen[f_idx] += 1;
                let tot = mech_totals[f_idx].max(1);
                let span = ZONE_MECH_S_MAX_Q14 - ZONE_MECH_S_MIN_Q14;
                let pos_s = ZONE_MECH_S_MIN_Q14 + (((2 * s + 1) as i32 * span) / (2 * tot as i32));
                (ParticleKind::StructuralMechanism, pos_s, s, tot)
            };

            // Crisp helical collar around dendrite trunk (`r_perp <= 0.068`, well inside 0.082 ceiling)
            let ang = (slot as u32)
                .wrapping_mul(GOLDEN_ANGLE_PHASE)
                .wrapping_add((f_idx as u32).wrapping_mul(300_000_000));
            let ring_r = if node.is_damper {
                540 + ((slot % 2) as i32) * 260 // 0.033 .. 0.049
            } else {
                580 + ((slot % 3) as i32) * 240 // 0.035 .. 0.065
            };
            let _ = total_in_band;
            let local_offset =
                fr.u.scale_q14(
                    round_shift14_i64(cos_q14_from_phase_u32(ang) as i64 * ring_r as i64) as i32,
                )
                .add(fr.v.scale_q14(round_shift14_i64(
                    sin_q14_from_phase_u32(ang) as i64 * ring_r as i64,
                ) as i32));

            let branch = FrondBranch::EquilibriumTrunk;
            let pos = eval_tentacle_point_q14(
                f_idx,
                arm_s_q14,
                branch,
                self.time_ms,
                &self.arms[f_idx],
                &self.secular,
            )
            .add(local_offset);

            let title = seed_node_title(seed, node).to_string();
            let role_txt = if node.is_damper {
                "Base Homeostatic Damper (-1): structural shock absorber evaluated passively by Pearl do(Damper)."
            } else if is_anom {
                "Escalating Anomaly Node (+1): active endogenous criticality along civilizational axis."
            } else if polarity > 0 {
                "Elevated Structural Variable (+1): absorbing active shock energy at dendrite base."
            } else {
                "Canonical Structural Variable: baseline mechanism anchoring civilizational dynamics."
            };
            let rup_str = fmt_law1_pct(hud.field_rupture_q14[f_idx]);
            let std_pct = q14_to_pct_u32(hud.field_epistemic_std_q14[f_idx] as i32);

            let p_idx = self.particles.len();
            if polarity > 0 && strongest_esc.is_none_or(|(best, _)| combined_stress > best) {
                strongest_esc = Some((combined_stress, p_idx));
            }
            self.particles.push(RadiantParticle {
                kind,
                id: id as u64,
                field: node.primary,
                polarity,
                is_damper: node.is_damper,
                is_dragon_king: is_anom,
                stress_q14: combined_stress,
                epistemic_std_q14: hud.field_epistemic_std_q14[f_idx],
                trust_q14: Q14_ONE as i16,
                corroborators: hud.active_blocs.max(1),
                pos_world: pos,
                screen_x: 0,
                screen_y: 0,
                screen_depth_q14: Q14_ONE,
                hit_radius_px: 13,
                visible: false,
                short_tag: compact_tag(&title, 22),
                title,
                detail: format!(
                    "{role_txt} Axis {} ({}) risk {} ±{}%.",
                    FIELD_CODES[f_idx], FIELD_HUMAN_NAMES[f_idx], rup_str, std_pct
                ),
                source_badge: format!(
                    "{} • {}",
                    FIELD_CODES[f_idx],
                    if node.is_damper {
                        "BASE DAMPER"
                    } else {
                        "MECHANISM"
                    }
                ),
                arm_s_q14,
                branch,
                local_offset,
            });
        }

        // -----------------------------------------------------------------
        // ZONE 2: VERIFIED LIVE SNIPPETS (`[0.34..0.66]`)
        // STRICT AXIS LOCK (`card.field`) + ANTI-COLLISION SPACING PER AXIS!
        // -----------------------------------------------------------------
        let mut by_field: [Vec<usize>; NUM_FIELDS] = core::array::from_fn(|_| Vec::new());
        for (ci, card) in hud.curated_snippets.iter().enumerate() {
            by_field[card.field.index()].push(ci);
        }

        for f_idx in 0..NUM_FIELDS {
            let idxs = &mut by_field[f_idx];
            if idxs.is_empty() {
                continue;
            }
            // Deterministic sort: fresh acute signals lower (`0.35`), sustained/secular higher (`0.65`)
            idxs.sort_by_key(|&ci| {
                let c = &hud.curated_snippets[ci];
                (c.persistence_rank, c.timestamp_utc_s, c.id)
            });
            let count = idxs.len();
            let fr = &TENTACLE_FRAMES[f_idx];

            // Compute non-overlapping longitudinal s_q14 across [ZONE_SNIPPET_S_MIN_Q14..MAX]
            let span = ZONE_SNIPPET_S_MAX_Q14 - ZONE_SNIPPET_S_MIN_Q14;
            let mut s_positions = Vec::with_capacity(count);
            for (rank_i, &ci) in idxs.iter().enumerate() {
                let c = &hud.curated_snippets[ci];
                // Blend persistence rank with uniform slot guarantee so spacing is always readable
                let target_s = ZONE_SNIPPET_S_MIN_Q14 + ((c.persistence_rank as i32 * span) / 255);
                let uniform_s = ZONE_SNIPPET_S_MIN_Q14
                    + (((2 * rank_i + 1) as i32 * span) / (2 * count as i32));
                let blended = (target_s + uniform_s * 2) / 3;
                s_positions.push(blended.clamp(ZONE_SNIPPET_S_MIN_Q14, ZONE_SNIPPET_S_MAX_Q14));
            }
            // Forward anti-collision pass: enforce strict `Δs >= MIN_SNIPPET_DS_Q14` (0.032)
            let max_step = if count > 1 {
                (span / (count as i32 - 1)).min(MIN_SNIPPET_DS_Q14)
            } else {
                MIN_SNIPPET_DS_Q14
            };
            for i in 1..count {
                if s_positions[i] < s_positions[i - 1] + max_step {
                    s_positions[i] = s_positions[i - 1] + max_step;
                }
            }
            // Backward clamp pass if last exceeded upper Zone 2 boundary
            if let Some(&last) = s_positions.last() {
                if last > ZONE_SNIPPET_S_MAX_Q14 {
                    let excess = last - ZONE_SNIPPET_S_MAX_Q14;
                    for s in &mut s_positions {
                        *s = (*s - excess).max(ZONE_SNIPPET_S_MIN_Q14);
                    }
                    // Final forward spacing check within exact zone bounds
                    for i in 1..count {
                        if s_positions[i] < s_positions[i - 1] + max_step {
                            s_positions[i] =
                                (s_positions[i - 1] + max_step).min(ZONE_SNIPPET_S_MAX_Q14);
                        }
                    }
                }
            }

            for (rank_i, &ci) in idxs.iter().enumerate() {
                let card = &hud.curated_snippets[ci];
                let arm_s_q14 = s_positions[rank_i];

                // Transverse placement strictly inside MAX_NODE_RPERP_Q14 (<= 0.082)
                let ring_r = 680 + ((rank_i % 3) as i32) * 260; // 0.041 .. 0.073
                let mut local_offset = if let Some((sec_f, _w)) = card.secondary_field {
                    // Gently bias azimuth toward secondary axis while keeping strict tube containment
                    let sec_ax = TENTACLE_FRAMES[sec_f.index()].axis;
                    let du = sec_ax.dot_q14(fr.u);
                    let dv = sec_ax.dot_q14(fr.v);
                    let n2d =
                        isqrt_u64((du as i64 * du as i64 + dv as i64 * dv as i64) as u64) as i64;
                    if n2d > 64 {
                        let cu = ((du as i64 * ring_r as i64) / n2d) as i32;
                        let cv = ((dv as i64 * ring_r as i64) / n2d) as i32;
                        fr.u.scale_q14(cu).add(fr.v.scale_q14(cv))
                    } else {
                        let ang = (rank_i as u32).wrapping_mul(GOLDEN_ANGLE_PHASE);
                        fr.u.scale_q14(round_shift14_i64(
                            cos_q14_from_phase_u32(ang) as i64 * ring_r as i64,
                        ) as i32)
                            .add(fr.v.scale_q14(round_shift14_i64(
                                sin_q14_from_phase_u32(ang) as i64 * ring_r as i64,
                            ) as i32))
                    }
                } else {
                    let ang = (rank_i as u32)
                        .wrapping_mul(GOLDEN_ANGLE_PHASE)
                        .wrapping_add(700_000_000);
                    fr.u.scale_q14(round_shift14_i64(
                        cos_q14_from_phase_u32(ang) as i64 * ring_r as i64,
                    ) as i32)
                        .add(fr.v.scale_q14(round_shift14_i64(
                            sin_q14_from_phase_u32(ang) as i64 * ring_r as i64,
                        ) as i32))
                };

                // Hard tube safety clamp (guaranteed <= MAX_NODE_RPERP_Q14)
                let perp_len = local_offset.len_q14();
                if perp_len > MAX_NODE_RPERP_Q14 {
                    let scale =
                        ((MAX_NODE_RPERP_Q14 as i64 * Q14_ONE as i64) / perp_len as i64) as i32;
                    local_offset = local_offset.scale_q14(scale);
                }

                let branch = FrondBranch::EquilibriumTrunk;
                let pos = eval_tentacle_point_q14(
                    f_idx,
                    arm_s_q14,
                    branch,
                    self.time_ms,
                    &self.arms[f_idx],
                    &self.secular,
                )
                .add(local_offset);

                let trust_pct = q14_to_pct_u32(card.trust_q14 as i32);
                let cleo_note = card
                    .c_leo_usd_per_kg
                    .map(|c| format!(" • C_LEO ${c}/kg"))
                    .unwrap_or_default();
                let sec_note = card
                    .secondary_field
                    .map(|(sf, _)| format!("→{}", sf.code()))
                    .unwrap_or_default();

                self.particles.push(RadiantParticle {
                    kind: ParticleKind::VerifiedSnippet,
                    id: card.id,
                    field: card.field,
                    polarity: card.polarity,
                    is_damper: card.polarity < 0,
                    is_dragon_king: card.polarity > 0 && card.shock_q14 >= 12_000,
                    stress_q14: (card.shock_q14.max(0) as i32)
                        .max(hud.field_stress_q14[f_idx] as i32),
                    epistemic_std_q14: hud.field_epistemic_std_q14[f_idx],
                    trust_q14: card.trust_q14,
                    corroborators: card.corroborators,
                    pos_world: pos,
                    screen_x: 0,
                    screen_y: 0,
                    screen_depth_q14: Q14_ONE,
                    hit_radius_px: 15,
                    visible: false,
                    short_tag: compact_tag(&card.headline, 24),
                    title: format!(
                        "{}{} ({}) • {}% Trust{}",
                        FIELD_CODES[f_idx],
                        sec_note,
                        FIELD_HUMAN_NAMES[f_idx],
                        trust_pct,
                        cleo_note
                    ),
                    detail: card.headline.clone(),
                    source_badge: format!(
                        "{} • {} • {}x BLOC{}",
                        card.source_id,
                        card.bloc_label,
                        card.distinct_blocs,
                        if card.is_bfp_trace { " • BFP" } else { "" }
                    ),
                    arm_s_q14,
                    branch,
                    local_offset,
                });
            }
        }

        // -----------------------------------------------------------------
        // BOTANICAL SILVERY-WHITE BTE-P2 ENTROPY BRIDGES (EXACT `[dst][src]`)
        // -----------------------------------------------------------------
        if let Some(rep) = report {
            let te_mat = &rep.dynamics.causal_flow.te_matrix_q14;
            let mut flows: Vec<(i16, usize, usize)> = Vec::new();
            for dst in 0..NUM_FIELDS {
                for src in 0..NUM_FIELDS {
                    if src == dst {
                        continue;
                    }
                    let te = te_mat[dst][src];
                    if te >= TE_UI_NOISE_FLOOR_Q14 {
                        flows.push((te, src, dst));
                    }
                }
            }
            flows.sort_by(|a, b| b.0.cmp(&a.0));
            for (te, src, dst) in flows.into_iter().take(8) {
                let src_pos = eval_tentacle_point_q14(
                    src,
                    7_864, // s = 0.48 mid-trunk
                    FrondBranch::EquilibriumTrunk,
                    self.time_ms,
                    &self.arms[src],
                    &self.secular,
                );
                let dst_pos = eval_tentacle_point_q14(
                    dst,
                    8_520, // s = 0.52 mid-trunk
                    FrondBranch::EquilibriumTrunk,
                    self.time_ms,
                    &self.arms[dst],
                    &self.secular,
                );
                self.bridges.push(BotanicalTransferBridge {
                    src_field: FieldId::from_u8(src as u8),
                    dst_field: FieldId::from_u8(dst as u8),
                    src_pos,
                    dst_pos,
                    weight_q14: te,
                    is_damper_root: false,
                    src_particle: None,
                    dst_particle: None,
                });
            }
        }

        // Glacial-cyan Pearl do(Damper) preservation roots from ranked base dampers
        if let Some((_, esc_idx)) = strongest_esc {
            for d in hud.top_dampers.iter().take(2) {
                if let Some(did) = self.particles.iter().position(|p| {
                    p.kind == ParticleKind::BaseDamper && p.id == d.damper_var_id as u64
                }) {
                    self.bridges.push(BotanicalTransferBridge {
                        src_field: self.particles[did].field,
                        dst_field: self.particles[esc_idx].field,
                        src_pos: self.particles[did].pos_world,
                        dst_pos: self.particles[esc_idx].pos_world,
                        weight_q14: d.mitigation_ratio_q14.max(4_096),
                        is_damper_root: true,
                        src_particle: Some(did),
                        dst_particle: Some(esc_idx),
                    });
                }
            }
        }

        self.selected_particle = prev_sel.and_then(|(k, id)| {
            self.particles
                .iter()
                .position(|p| p.kind == k && p.id == id)
        });
    }

    /// Advances pure-integer orbital physics, CRT transition, and synchronized core/dendrite time.
    pub fn update(&mut self, dt_ms: u32) {
        let step_ms = dt_ms.clamp(1, 50);
        self.crt_phase.advance(step_ms);

        // Auto-freeze cosmic drift when zoomed in or hovering a node for effortless clicking.
        let frozen = self.dragging
            || self.hovered_particle.is_some()
            || self.selected_particle.is_some()
            || self.z_cam_q14 < 34_406;

        let time_step = if frozen { step_ms / 4 } else { step_ms };
        self.time_ms = self.time_ms.wrapping_add(time_step as u64);

        if !frozen {
            let rx = (self.drift_phase_per_ms[0] as i64 * step_ms as i64) as u32;
            let ry = (self.drift_phase_per_ms[1] as i64 * step_ms as i64) as u32;
            let rz = (self.drift_phase_per_ms[2] as i64 * step_ms as i64) as u32;
            let qx = QuatQ14::from_axis_phase(Vec3Q14::new(Q14_ONE, 0, 0), rx);
            let qy = QuatQ14::from_axis_phase(Vec3Q14::new(0, Q14_ONE, 0), ry);
            let qz = QuatQ14::from_axis_phase(Vec3Q14::new(0, 0, Q14_ONE), rz);
            self.orientation = qy.mul(qx).mul(qz).mul(self.orientation);
        }

        // Smooth pure-integer camera zoom & focus convergence (~16% per 16ms frame)
        let alpha_q14 = ((step_ms as i32 * 160).min(8_192)).max(256);
        let dz =
            round_shift14_i64((self.target_z_cam_q14 - self.z_cam_q14) as i64 * alpha_q14 as i64)
                as i32;
        self.z_cam_q14 = (self.z_cam_q14 + dz).clamp(CAM_Z_MIN_Q14, CAM_Z_MAX_Q14);
        self.focus_pos = self.focus_pos.lerp_q14(self.target_focus_pos, alpha_q14);
    }

    pub fn on_mouse_wheel(&mut self, delta_120ths: i32) {
        self.crt_phase.skip_power_on();
        // +120 zooms in (~10%), -120 zooms out
        let step = (delta_120ths as i64 * 4_400) / 120;
        self.target_z_cam_q14 =
            (self.target_z_cam_q14 - step as i32).clamp(CAM_Z_MIN_Q14, CAM_Z_MAX_Q14);
    }

    pub fn on_mouse_down(&mut self, x: usize, y: usize, _vp: RectI32) {
        self.crt_phase.skip_power_on();
        self.dragging = true;
        self.drag_moved = false;
        self.last_mouse = (x, y);
        self.cursor_pos = (x, y);
    }

    pub fn on_mouse_double_click(&mut self, x: usize, y: usize, _vp: RectI32) {
        self.crt_phase.skip_power_on();
        if let Some(idx) = self.pick_particle_at(x as i32, y as i32) {
            self.selected_particle = Some(idx);
            self.target_focus_pos = self.particles[idx].pos_world;
            self.target_z_cam_q14 = 24_576; // 1.50 close inspection dive
        } else {
            self.reset_view();
        }
    }

    pub fn on_mouse_move(&mut self, x: usize, y: usize, vp: RectI32) {
        self.cursor_pos = (x, y);
        if self.dragging {
            let dx = x as i32 - self.last_mouse.0 as i32;
            let dy = y as i32 - self.last_mouse.1 as i32;
            if dx.abs() + dy.abs() >= 3 {
                self.drag_moved = true;
            }
            let min_dim = vp.width().min(vp.height()).max(120) as i64;
            let cx = (vp.x0 + vp.width() / 2) as i64;
            let cy = (vp.y0 + vp.height() / 2) as i64;

            let p0 = arcball_project_q14(
                (((self.last_mouse.0 as i64 - cx) * 2 * Q14_ONE as i64) / min_dim) as i32,
                (((cy - self.last_mouse.1 as i64) * 2 * Q14_ONE as i64) / min_dim) as i32,
            );
            let p1 = arcball_project_q14(
                (((x as i64 - cx) * 2 * Q14_ONE as i64) / min_dim) as i32,
                (((cy - y as i64) * 2 * Q14_ONE as i64) / min_dim) as i32,
            );
            let axis = p0.cross_q14(p1);
            let sin_len = axis.len_q14();
            if sin_len > 32 {
                // Small-angle exact phase conversion: delta_phase ≈ sin_len * (2^32 / (2*pi*16384))
                let delta_phase =
                    ((sin_len as u64).saturating_mul(62_500)).min(1_073_741_824) as u32;
                let dq = QuatQ14::from_axis_phase(axis, delta_phase);
                self.orientation = dq.mul(self.orientation);
            }
            self.last_mouse = (x, y);
        } else {
            self.hovered_particle = self.pick_particle_at(x as i32, y as i32);
        }
    }

    pub fn on_mouse_up(&mut self, x: usize, y: usize) {
        let was_click = self.dragging && !self.drag_moved;
        self.dragging = false;
        self.drag_moved = false;
        if was_click {
            self.selected_particle = self.pick_particle_at(x as i32, y as i32);
        }
    }

    pub fn pick_particle_at(&self, sx: i32, sy: i32) -> Option<usize> {
        let mut best: Option<(i64, usize)> = None;
        for (i, p) in self.particles.iter().enumerate() {
            if !p.visible {
                continue;
            }
            let dx = (p.screen_x - sx) as i64;
            let dy = (p.screen_y - sy) as i64;
            let d2 = dx * dx + dy * dy;
            let r = (p.hit_radius_px as i64).max(10);
            if d2 <= r * r {
                // Favor closest pixel distance, breaking ties toward front depth
                let score = d2 * 16 + (p.screen_depth_q14.max(0) as i64 >> 10);
                if best.is_none_or(|(bs, _)| score < bs) {
                    best = Some((score, i));
                }
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Renders the complete 3D Prime Radiant nebula, synchronized mantle, elongated dendrites,
    /// silvery-white botanical BTE-P2 filaments, HDR Gaussian bloom + ACES, hover/click lenses,
    /// and CRT power-on / power-off optics into `fb`.
    pub fn render(&mut self, fb: &mut [u32], geo: &crate::ui::telemetry::UiGeometry) {
        let vp = geo.center_viewport;
        let vw = vp.width();
        let vh = vp.height();
        if vw < 8 || vh < 8 || fb.len() < geo.fb_w * geo.fb_h {
            return;
        }
        if matches!(self.crt_phase, CrtPhase::Off) {
            fb[..geo.fb_w * geo.fb_h].fill(COL_OBSIDIAN_VOID);
            return;
        }

        let n = vw * vh;
        if self.hdr_buf.len() != n {
            self.hdr_buf.resize(n, [0, 0, 0]);
        } else {
            self.hdr_buf.fill([0, 0, 0]);
        }

        self.animate_particle_positions();

        let m = self.orientation.to_mat3_q14();
        let cx_q8 = (vw as i64) << 7; // vw/2 in Q8
        let cy_q8 = (vh as i64) << 7;
        let fov_px = ((vw.min(vh) as i64) * 112) / 100;

        self.render_void_dust(&m, vw, vh, cx_q8, cy_q8, fov_px);
        self.render_synchronized_nebular_mantle(&m, vw, vh, cx_q8, cy_q8, fov_px);
        self.render_elongated_dendrite_plumes(&m, vw, vh, cx_q8, cy_q8, fov_px);
        self.render_botanical_te_and_damper_bridges(&m, vw, vh, cx_q8, cy_q8, fov_px);
        self.render_particles(&m, vw, vh, cx_q8, cy_q8, fov_px);
        self.tonemap_aces_with_bloom(fb, geo.fb_w, vp);

        // Hover preview pill (only when not showing full click inspector on same orb)
        if let Some(hi) = self.hovered_particle {
            if self.selected_particle != Some(hi) {
                self.render_hover_tag(fb, geo, hi);
            }
        }
        self.render_selected_particle_inspector(fb, geo, vp);
    }

    /// Applies CRT power-on / power-off optical pass across the entire composited frame (scene+HUD).
    pub fn apply_crt_postprocess(&mut self, fb: &mut [u32], fb_w: usize, fb_h: usize) {
        apply_crt_transition(fb, &mut self.crt_scratch, fb_w, fb_h, self.crt_phase);
    }

    fn animate_particle_positions(&mut self) {
        for p in &mut self.particles {
            let f_idx = p.field.index();
            let base = eval_tentacle_point_q14(
                f_idx,
                p.arm_s_q14,
                p.branch,
                self.time_ms,
                &self.arms[f_idx],
                &self.secular,
            );
            let jig = if p.is_damper {
                Vec3Q14::default()
            } else {
                particle_agitation_jiggle_q14(
                    p.stress_q14,
                    p.is_dragon_king,
                    p.id as u32,
                    self.time_ms,
                )
            };
            p.pos_world = base.add(p.local_offset).add(jig);
        }

        for br in &mut self.bridges {
            if let (Some(si), Some(di)) = (br.src_particle, br.dst_particle) {
                if si < self.particles.len() && di < self.particles.len() {
                    br.src_pos = self.particles[si].pos_world;
                    br.dst_pos = self.particles[di].pos_world;
                }
            } else {
                let sf = br.src_field.index();
                let df = br.dst_field.index();
                br.src_pos = eval_tentacle_point_q14(
                    sf,
                    7_864,
                    FrondBranch::EquilibriumTrunk,
                    self.time_ms,
                    &self.arms[sf],
                    &self.secular,
                );
                br.dst_pos = eval_tentacle_point_q14(
                    df,
                    8_520,
                    FrondBranch::EquilibriumTrunk,
                    self.time_ms,
                    &self.arms[df],
                    &self.secular,
                );
            }
        }
    }

    /// Projects a world point `pt` into Q8 viewport coordinates `(sx_q8, sy_q8, z_eye_q14)`.
    #[inline]
    fn project_q8(
        &self,
        m: &[[i32; 3]; 3],
        pt: Vec3Q14,
        cx_q8: i64,
        cy_q8: i64,
        fov_px: i64,
    ) -> Option<(i32, i32, i32)> {
        let rel = pt.sub(self.focus_pos);
        let cam = rot_mat3_q14(m, rel);
        let z_eye = self.z_cam_q14 - cam.z;
        if z_eye < 3_277 {
            return None;
        }
        let sx_q8 = cx_q8 + ((cam.x as i64 * fov_px * 256) / z_eye as i64);
        let sy_q8 = cy_q8 - ((cam.y as i64 * fov_px * 256) / z_eye as i64);
        Some((sx_q8 as i32, sy_q8 as i32, z_eye))
    }

    fn render_void_dust(
        &mut self,
        m: &[[i32; 3]; 3],
        vw: usize,
        vh: usize,
        cx_q8: i64,
        cy_q8: i64,
        fov_px: i64,
    ) {
        let t_phase = (self.time_ms as u32).wrapping_mul(220_000);
        for i in 0..self.void_dust.len() {
            let d = self.void_dust[i];
            if let Some((sx, sy, z_eye)) = self.project_q8(m, d.pos, cx_q8, cy_q8, fov_px) {
                if z_eye > 120_000 {
                    continue;
                }
                let tw = 160
                    + ((sin_q14_from_phase_u32(d.phase.wrapping_add(t_phase)).abs() * 96) >> 14)
                        as u32;
                splat_bilinear_q8(&mut self.hdr_buf, vw, vh, sx, sy, scale_rgb_q8(d.rgb, tw));
            }
        }
    }

    /// Volumetric core mantle STRICTLY synchronized with the 8 dendrites' rotation & wave phase.
    fn render_synchronized_nebular_mantle(
        &mut self,
        m: &[[i32; 3]; 3],
        vw: usize,
        vh: usize,
        cx_q8: i64,
        cy_q8: i64,
        fov_px: i64,
    ) {
        // Lively dual-harmonic organic heartbeat synced with `rho_eff_q14`
        let breath_phase = (self.time_ms as u32).wrapping_mul(420_000);
        let breath_sub = (self.time_ms as u32).wrapping_mul(690_000);
        let breath_q14 = Q14_ONE
            + ((sin_q14_from_phase_u32(breath_phase) * (640 + (self.rho_eff_q14 >> 4))) >> 14)
            + ((cos_q14_from_phase_u32(breath_sub) * 210) >> 14);

        for i in 0..self.mantle.len() {
            let mote = self.mantle[i];
            let arm = &self.arms[mote.arm_idx as usize];
            let fr = &TENTACLE_FRAMES[mote.arm_idx as usize];
            // Lively orbital drift & per-mote radial flutter coupled to linked dendrite wave
            let arm_wave = (self.time_ms.wrapping_mul(arm.wave_phase_per_ms as u64)) as u32;
            let orbit_drift = (self.time_ms as u32).wrapping_mul(360_000);
            let p = mote.phase.wrapping_sub(arm_wave).wrapping_add(orbit_drift);
            let flutter = (sin_q14_from_phase_u32(p.wrapping_mul(2)) * 290) >> 14;
            let swirl_amp = 285 + (mote.radius_q14 >> 3);
            let r_eff = (round_shift14_i64(mote.radius_q14 as i64 * breath_q14 as i64) as i32
                + flutter)
                .max(180);

            let world = mote
                .base_dir
                .scale_q14(r_eff)
                .add(fr.u.scale_q14(round_shift14_i64(
                    cos_q14_from_phase_u32(p) as i64 * swirl_amp as i64,
                ) as i32))
                .add(fr.v.scale_q14(round_shift14_i64(
                    sin_q14_from_phase_u32(p) as i64 * swirl_amp as i64,
                ) as i32));

            if let Some((sx, sy, z_eye)) = self.project_q8(m, world, cx_q8, cy_q8, fov_px) {
                let depth_q8 = if z_eye < self.z_cam_q14 + 2_294 {
                    235u32 // 0.92 front
                } else {
                    108u32 // 0.42 back
                };
                // Radial warmth falloff & calm exposure prevent white-out core clipping
                let radial_warmth_q8 =
                    (294i32 - ((mote.radius_q14 * 422) >> 14)).clamp(90, 294) as u32;
                let calm_glow_q8 =
                    152u32 + ((self.rho_eff_q14.clamp(0, Q14_ONE) as u32 * 88) >> 14);
                let base_col = match mote.tier {
                    0 => [218u16, 168, 78], // antique bronze-gold core stardust
                    1 => [186, 142, 68],
                    2 => {
                        if arm.stress_q14 > 8_500 {
                            [240, 74, 68]
                        } else {
                            [66, 148, 212] // glacial sapphire preservation mist
                        }
                    }
                    _ => [146, 124, 84],
                };
                let tw = 128u32
                    + ((sin_q14_from_phase_u32(p.wrapping_mul(3).wrapping_add(arm_wave)).abs()
                        * 128)
                        >> 14) as u32;
                let att = (((((depth_q8 * tw) >> 8) * radial_warmth_q8) >> 8) * calm_glow_q8) >> 8;
                splat_bilinear_q8(
                    &mut self.hdr_buf,
                    vw,
                    vh,
                    sx,
                    sy,
                    scale_rgb_q8(base_col, att),
                );
            }
        }
    }

    /// Renders all 8 elongated dendrites from base through mid-trunk into branching 1W..1000Y futures.
    fn render_elongated_dendrite_plumes(
        &mut self,
        m: &[[i32; 3]; 3],
        vw: usize,
        vh: usize,
        cx_q8: i64,
        cy_q8: i64,
        fov_px: i64,
    ) {
        let t_ms = self.time_ms;

        for f in 0..NUM_FIELDS {
            let arm = self.arms[f];
            let fr = &TENTACLE_FRAMES[f];
            let sec = self.secular;
            let stress = arm.stress_q14.clamp(0, Q14_ONE);
            let rup = arm.rupture_q14.clamp(0, Q14_ONE);
            let t_wave = (t_ms.wrapping_mul(arm.wave_phase_per_ms as u64)) as u32;

            // Gentle outward cosmic drift rate in Q14 per second (~0.055..0.130)
            let flow_q14_per_s =
                900u64 + ((stress as u64 * 1_230) >> 14) + if arm.csd_warn { 450 } else { 0 };
            let flow_base_q14 = ((t_ms * flow_q14_per_s) / 1_000) as i32;

            // 1. Flowing organic equilibrium trunk (132 volumetric motes, non-planar 7-layer sheath)
            let trunk_blend_q8 = (((stress * 204 + rup * 154) >> 14).clamp(0, 256)) as u32;
            let trunk_col = [
                ((210u32 * (256 - trunk_blend_q8) + 320u32 * trunk_blend_q8) >> 8) as u16,
                ((158u32 * (256 - trunk_blend_q8) + 68u32 * trunk_blend_q8) >> 8) as u16,
                ((66u32 * (256 - trunk_blend_q8) + 78u32 * trunk_blend_q8) >> 8) as u16,
            ];
            const TRUNK_MOTES: usize = 132;
            for k in 0..TRUNK_MOTES {
                let h = mix_hash_u32((f as u32).wrapping_mul(977).wrapping_add(k as u32 * 31));
                let jitter_u = (h & 0xFF) as i32; // breaks robotic periodicity
                let u_q14 = ((k as i32 * Q14_ONE) / TRUNK_MOTES as i32
                    + flow_base_q14
                    + (f as i32 * 1_802)
                    + jitter_u)
                    & (Q14_ONE - 1);
                let s_q14 = 164 + ((u_q14 * 8_192) >> 14); // 0.01 .. 0.51
                let base = eval_tentacle_point_q14(
                    f,
                    s_q14,
                    FrondBranch::EquilibriumTrunk,
                    t_ms,
                    &arm,
                    &sec,
                );
                // 7-layer volumetric radius + non-planar 3D axial micro-dispersion
                let layer_q14 = (((k % 7) as i32 * 2 + 1) * Q14_ONE) / 14;
                let sqrt_layer = isqrt_u64((layer_q14 as u64) << 14) as i32;
                let taper = Q14_ONE - ((s_q14 * 78) / 100);
                let r_j =
                    round_shift14_i64((155 + ((taper * 690) >> 14)) as i64 * sqrt_layer as i64)
                        as i32;
                let ang = (k as u32)
                    .wrapping_mul(GOLDEN_ANGLE_PHASE)
                    .wrapping_add((s_q14 as u32).wrapping_mul(180_000))
                    .wrapping_sub(t_wave >> 2)
                    .wrapping_add(h << 14);
                let axial_jit = (((h >> 16) & 0xFF) as i32 - 128) * 2;
                let pt = base
                    .add(fr.axis.scale_q14(axial_jit))
                    .add(fr.u.scale_q14(round_shift14_i64(
                        cos_q14_from_phase_u32(ang) as i64 * r_j as i64,
                    ) as i32))
                    .add(fr.v.scale_q14(round_shift14_i64(
                        sin_q14_from_phase_u32(ang) as i64 * r_j as i64,
                    ) as i32));
                if let Some((sx, sy, z_eye)) = self.project_q8(m, pt, cx_q8, cy_q8, fov_px) {
                    let sin_env = sin_q14_from_phase_u32((u_q14 as u32) << 17).abs(); // sin(pi*u)
                    let env_q8 = (isqrt_u64((sin_env as u64) << 14) >> 6).min(256) as u32;
                    let core_boost_q8 = (294i32 - ((layer_q14 * 140) >> 14)).clamp(140, 294) as u32;
                    let depth_q8 = if z_eye < self.z_cam_q14 + 2_950 {
                        192u32
                    } else {
                        76u32
                    };
                    let att = ((((env_q8 * core_boost_q8) >> 8) * depth_q8) >> 8).min(290);
                    splat_bilinear_q8(
                        &mut self.hdr_buf,
                        vw,
                        vh,
                        sx,
                        sy,
                        scale_rgb_q8(trunk_col, att),
                    );
                }
            }

            // 2. Three celestial future fronds (Antique Gold / Glacial Sapphire / Garnet Ruby)
            //    + 2 curling gossamer wisps per frond, flowing organically from s=0.05..1.00.
            let gold_gain =
                (168u32 + ((sec.kardashev_1000y_q14.clamp(0, 24_576) as u32) >> 7)).clamp(150, 285);
            let cyan_gain = (166u32
                + (((arm.damper_energy_q14
                    + sec.v_preserve_q14
                    + (sec.offworld_v_preserve_q14 >> 1))
                    .clamp(0, Q14_ONE) as u32
                    * 150)
                    >> 14))
                .clamp(148, 315);
            let crim_gain = (168u32
                + (((rup * 220 + stress * 150) >> 14).max(0) as u32)
                + if arm.is_anomaly { 105 } else { 0 }
                + if arm.csd_warn { 50 } else { 0 })
            .clamp(158, 345);
            let crim_max_s =
                (11_800 + ((rup.max((stress * 8) / 10) * 4_584) >> 14)).clamp(11_800, Q14_ONE);

            let fronds: [(FrondBranch, [u16; 3], i32, u32, bool, u32); 3] = [
                (
                    FrondBranch::KardashevGold,
                    scale_rgb_q8([238, 182, 74], gold_gain),
                    Q14_ONE,
                    0,
                    false,
                    256,
                ),
                (
                    FrondBranch::DamperCyan,
                    scale_rgb_q8([54, 214, 310], cyan_gain),
                    15_728,
                    1_431_655_765, // 120 deg
                    false,
                    272,
                ),
                (
                    FrondBranch::EscalationCrimson,
                    scale_rgb_q8([345, 58, 76], crim_gain),
                    crim_max_s,
                    2_863_311_530, // 240 deg
                    true,
                    302,
                ),
            ];

            let unc_q14 = arm.epistemic_std_q14.clamp(0, Q14_ONE);
            for (bi, &(branch, col, max_s, strand_phi, is_crim, speed_q8)) in
                fronds.iter().enumerate()
            {
                const FROND_MOTES: usize = 116;
                let branch_flow = ((flow_base_q14 as i64 * speed_q8 as i64) >> 8) as i32;
                for k in 0..FROND_MOTES {
                    let h = mix_hash_u32(
                        (f as u32)
                            .wrapping_mul(1_301)
                            .wrapping_add((bi as u32) * 409)
                            .wrapping_add(k as u32 * 53),
                    );
                    let jitter_u = (h & 0xFF) as i32;
                    let u_q14 = ((k as i32 * Q14_ONE) / FROND_MOTES as i32
                        + branch_flow
                        + (f as i32 * 2_130)
                        + jitter_u)
                        & (Q14_ONE - 1);
                    let s_q14 = 820 + (((u_q14 as i64 * (max_s - 820) as i64) >> 14) as i32);
                    let mut pt = eval_tentacle_point_q14(f, s_q14, branch, t_ms, &arm, &sec);

                    // Graceful wide Sophon-style organic plume fanning starting at s = 0.28 (4_588)
                    let fan_q14 = if s_q14 > 4_588 {
                        (((s_q14 - 4_588) as i64 * Q14_ONE as i64) / (Q14_ONE - 4_588) as i64)
                            .clamp(0, Q14_ONE as i64) as i32
                    } else {
                        0
                    };
                    let fan2 = round_shift14_i64(fan_q14 as i64 * fan_q14 as i64) as i32;
                    // Gentle volumetric plume offset per frond color so plumes fan into airy 3D mist
                    let (plume_u, plume_v) = match branch {
                        FrondBranch::KardashevGold => (
                            round_shift14_i64(fan2 as i64 * 3_100) as i32,
                            round_shift14_i64(
                                fan2 as i64
                                    * ((sin_q14_from_phase_u32(
                                        (s_q14 as u32)
                                            .wrapping_mul(140_000)
                                            .wrapping_sub(t_wave >> 1),
                                    ) * 1_400)
                                        >> 14) as i64,
                            ) as i32,
                        ),
                        FrondBranch::DamperCyan => (
                            -round_shift14_i64(fan2 as i64 * 1_450) as i32,
                            round_shift14_i64(fan2 as i64 * 3_300) as i32,
                        ),
                        FrondBranch::EscalationCrimson => (
                            -round_shift14_i64(fan2 as i64 * 2_950) as i32,
                            -round_shift14_i64(fan2 as i64 * 2_100) as i32,
                        ),
                        FrondBranch::EquilibriumTrunk => (0, 0),
                    };

                    // Elongate distal tendrils smoothly (+28% reach) + fine sinuous ribbon undulation
                    let out_ext = round_shift14_i64(fan_q14 as i64 * 6_800) as i32;
                    let ribbon_ph = (s_q14 as u32)
                        .wrapping_mul(310_000)
                        .wrapping_sub(t_wave)
                        .wrapping_add(strand_phi);
                    let rib_u = round_shift14_i64(
                        fan2 as i64 * ((sin_q14_from_phase_u32(ribbon_ph) * 2_100) >> 14) as i64,
                    ) as i32;
                    let rib_v = round_shift14_i64(
                        fan2 as i64
                            * ((cos_q14_from_phase_u32(ribbon_ph.wrapping_add(900_000_000))
                                * 2_100)
                                >> 14) as i64,
                    ) as i32;

                    // Fine 9-layer volumetric sheath (sleek silk threads + subtle ambient mist)
                    let spread_idx_q14 = (((k % 9) as i32 * 2 + 1) * Q14_ONE) / 18;
                    let sqrt_sp = isqrt_u64((spread_idx_q14 as u64) << 14) as i32;
                    let sheath_base = 220
                        + round_shift14_i64(
                            (760 + ((unc_q14 * 1_100) >> 14)) as i64 * fan_q14 as i64,
                        ) as i32;
                    let sheath_r = round_shift14_i64(sheath_base as i64 * sqrt_sp as i64) as i32;
                    let twist = (s_q14 as u32)
                        .wrapping_mul(320_000)
                        .wrapping_sub(t_wave)
                        .wrapping_add(strand_phi)
                        .wrapping_add((k as u32).wrapping_mul(GOLDEN_ANGLE_PHASE))
                        .wrapping_add(h << 12);
                    let axial_jit = (((h >> 16) & 0xFF) as i32 - 128) * 2;
                    pt = pt
                        .add(fr.axis.scale_q14(out_ext + axial_jit))
                        .add(fr.u.scale_q14(rib_u))
                        .add(fr.v.scale_q14(rib_v))
                        .add(fr.u.scale_q14(
                            plume_u
                                + round_shift14_i64(
                                    cos_q14_from_phase_u32(twist) as i64 * sheath_r as i64,
                                ) as i32,
                        ))
                        .add(fr.v.scale_q14(
                            plume_v
                                + round_shift14_i64(
                                    sin_q14_from_phase_u32(twist) as i64 * sheath_r as i64,
                                ) as i32,
                        ));

                    if is_crim && fan_q14 > 1_600 {
                        let jig = particle_agitation_jiggle_q14(
                            stress.max(rup),
                            arm.is_anomaly,
                            (f * 53 + k) as u32,
                            t_ms,
                        );
                        pt = pt.add(jig);
                    }

                    if let Some((sx, sy, z_eye)) = self.project_q8(m, pt, cx_q8, cy_q8, fov_px) {
                        let tw = 176u32
                            + ((sin_q14_from_phase_u32(
                                (k as u32).wrapping_mul(730_000_000).wrapping_sub(t_wave),
                            )
                            .abs()
                                * 80)
                                >> 14) as u32;
                        let sin_env = sin_q14_from_phase_u32((u_q14 as u32) << 17).abs();
                        let env_q8 = (isqrt_u64((sin_env as u64) << 14) >> 6).min(256) as u32;
                        let tail_q8 = (256i32 - ((u_q14 * 90) >> 14)).clamp(150, 256) as u32;
                        let core_q8 =
                            (294i32 - ((spread_idx_q14 * 140) >> 14)).clamp(140, 294) as u32;
                        let depth_q8 = if z_eye < self.z_cam_q14 + 3_277 {
                            232u32
                        } else {
                            82u32
                        };
                        let att = (((((((env_q8 * tail_q8) >> 8) * core_q8) >> 8) * tw) >> 8)
                            * depth_q8)
                            >> 8;
                        splat_bilinear_q8(
                            &mut self.hdr_buf,
                            vw,
                            vh,
                            sx,
                            sy,
                            scale_rgb_q8(col, att),
                        );
                    }
                }

                // 3. Two delicate curling dotted filigree wisps per frond (Sophon signature!)
                for wisp_i in 0..2usize {
                    let s_root = if wisp_i == 0 { 7_400 } else { 10_200 };
                    if s_root >= max_s {
                        continue;
                    }
                    let dir_sign: i32 = if wisp_i == 0 { 1 } else { -1 };
                    const WISP_MOTES: usize = 44;
                    let base_az = (f as u32)
                        .wrapping_mul(536_870_912)
                        .wrapping_add((bi as u32).wrapping_mul(1_431_655_765))
                        .wrapping_add((wisp_i as u32).wrapping_mul(2_147_483_648));
                    for wk in 0..WISP_MOTES {
                        let hw = mix_hash_u32(
                            (f as u32)
                                .wrapping_mul(733)
                                .wrapping_add((bi as u32) * 197)
                                .wrapping_add((wisp_i as u32) * 89)
                                .wrapping_add(wk as u32 * 29),
                        );
                        let wu_q14 = ((wk as i32 * Q14_ONE) / WISP_MOTES as i32
                            + ((flow_base_q14 * 218) >> 8)
                            + (wisp_i as i32 * 6_062)
                            + ((hw & 0x3F) as i32))
                            & (Q14_ONE - 1);
                        let s_w = (s_root + ((wu_q14 * 5_400) >> 14)).min(max_s);
                        let anchor = eval_tentacle_point_q14(f, s_w, branch, t_ms, &arm, &sec);
                        let wu_sqrt = isqrt_u64((wu_q14 as u64) << 14) as i32;
                        let wu15 = round_shift14_i64(wu_q14 as i64 * wu_sqrt as i64) as i32;
                        let fan_amp = round_shift14_i64(
                            wu15 as i64 * (3_600 + ((unc_q14 * 1_400) >> 14)) as i64,
                        ) as i32;
                        // Long graceful outward reach (+30%) with delicate sinuous S-wave along the dotted trail
                        let out_reach = round_shift14_i64(wu_q14 as i64 * 7_600) as i32;
                        let w_wave = (wu_q14 as u32)
                            .wrapping_mul(185_000)
                            .wrapping_sub(t_wave >> 1)
                            .wrapping_add(base_az);
                        let sin_rip =
                            round_shift14_i64(sin_q14_from_phase_u32(w_wave) as i64 * 1_450) as i32;
                        let cos_rip =
                            round_shift14_i64(cos_q14_from_phase_u32(w_wave) as i64 * 1_100) as i32;
                        let sweep_az = base_az
                            .wrapping_add((wu_q14 as u32).wrapping_mul(22_000))
                            .wrapping_sub(t_wave >> 2);
                        let mist_u = ((hw >> 8) & 0xFF) as i32 - 128;
                        let mist_v = ((hw >> 16) & 0xFF) as i32 - 128;
                        let pt = anchor
                            .add(fr.axis.scale_q14(out_reach))
                            .add(fr.u.scale_q14(
                                dir_sign
                                    * round_shift14_i64(
                                        cos_q14_from_phase_u32(sweep_az) as i64 * fan_amp as i64,
                                    ) as i32
                                    + round_shift14_i64(wu_q14 as i64 * sin_rip as i64) as i32
                                    + mist_u,
                            ))
                            .add(fr.v.scale_q14(
                                dir_sign
                                    * round_shift14_i64(
                                        sin_q14_from_phase_u32(sweep_az) as i64 * fan_amp as i64,
                                    ) as i32
                                    + round_shift14_i64(wu_q14 as i64 * cos_rip as i64) as i32
                                    + mist_v,
                            ));
                        if let Some((sx, sy, z_eye)) = self.project_q8(m, pt, cx_q8, cy_q8, fov_px)
                        {
                            let sin_env = sin_q14_from_phase_u32((wu_q14 as u32) << 17).abs();
                            let env_q8 = (isqrt_u64((sin_env as u64) << 14) >> 6).min(256) as u32;
                            let tail_fade =
                                (256i32 - ((wu_q14 * 120) >> 14)).clamp(110, 256) as u32;
                            let depth_q8 = if z_eye < self.z_cam_q14 + 3_277 {
                                182u32
                            } else {
                                62u32
                            };
                            let att = (((env_q8 * tail_fade) >> 8) * depth_q8) >> 8;
                            splat_bilinear_q8(
                                &mut self.hdr_buf,
                                vw,
                                vh,
                                sx,
                                sy,
                                scale_rgb_q8(col, att),
                            );
                        }
                    }
                }
            }
        }
    }

    /// Renders dense, razor-fine silvery-white botanical BTE-P2 entropy filaments (`src -> dst`)
    /// and glacial-cyan Pearl `do(Damper)` preservation roots.
    fn render_botanical_te_and_damper_bridges(
        &mut self,
        m: &[[i32; 3]; 3],
        vw: usize,
        vh: usize,
        cx_q8: i64,
        cy_q8: i64,
        fov_px: i64,
    ) {
        for bi in 0..self.bridges.len() {
            let br = self.bridges[bi];
            let a = br.src_pos;
            let b = br.dst_pos;
            let lift = (a.len_q14().max(b.len_q14()) + 4_500).clamp(16_384, 36_000);
            let (bu, bv) = stream_basis_q14(a, b);
            let strength_q8 = (128 + ((br.weight_q14.max(0) as u32 * 140) >> 14)).clamp(110, 290);

            if br.is_damper_root {
                // Glacial-cyan Pearl do(Damper) preservation root from base damper to escalation
                let base_col = [56u16, 232, 336];
                let motes = 56usize;
                for k in 0..motes {
                    let u_raw = ((k as u64 * Q14_ONE as u64) / motes as u64 + (self.time_ms * 2))
                        % Q14_ONE as u64;
                    let u_q14 = u_raw as i32;
                    let env = sin_q14_from_phase_u32((u_q14 as u32) << 17).max(0); // sin(pi * u)
                    let swirl_r = 160 + ((env * 280) >> 14);
                    let ang = (u_q14 as u32)
                        .wrapping_mul(240_000)
                        .wrapping_add((bi as u32) << 28);
                    let pt = great_circle_bezier_q14(a, b, lift, u_q14)
                        .add(bu.scale_q14(round_shift14_i64(
                            cos_q14_from_phase_u32(ang) as i64 * swirl_r as i64,
                        ) as i32))
                        .add(bv.scale_q14(round_shift14_i64(
                            sin_q14_from_phase_u32(ang) as i64 * swirl_r as i64,
                        ) as i32));
                    if let Some((sx, sy, z_eye)) = self.project_q8(m, pt, cx_q8, cy_q8, fov_px) {
                        let depth_q8 = if z_eye < self.z_cam_q14 + 3_200 {
                            256u32
                        } else {
                            110u32
                        };
                        let att = ((((env as u32) >> 6) * strength_q8) >> 8) * depth_q8 >> 8;
                        splat_bilinear_q8(
                            &mut self.hdr_buf,
                            vw,
                            vh,
                            sx,
                            sy,
                            scale_rgb_q8(base_col, att),
                        );
                    }
                }
            } else {
                // Botanical silvery-white BTE-P2 entropy bundle: 1 fine main vascular stem + 2 delicate lateral tendrils
                let silver_white = [232u16, 240, 255];
                let tendrils: [(usize, i32, i32); 3] = [
                    (64, 0, 220),    // Main central hair-thin vascular filament
                    (28, 380, 140),  // Upper delicate botanical offshoot
                    (28, -380, 140), // Lower delicate botanical offshoot
                ];
                for (ti, &(motes, lat_bias, gain_mul)) in tendrils.iter().enumerate() {
                    for k in 0..motes {
                        // Gentle directional travel from src -> dst
                        let travel = (self.time_ms.wrapping_mul(3) >> 1) + (bi as u64 * 1_900);
                        let u_q14 = (((k as u64 * Q14_ONE as u64) / motes as u64 + travel)
                            % Q14_ONE as u64) as i32;
                        let env = sin_q14_from_phase_u32((u_q14 as u32) << 17).max(0); // sin(pi*u)
                        let env2 = round_shift14_i64(env as i64 * env as i64) as i32;

                        // Fine organic botanical curvature (zero thick messy ribbons!)
                        let curv_phase = (u_q14 as u32)
                            .wrapping_mul(320_000)
                            .wrapping_add((ti as u32).wrapping_mul(1_431_655_765))
                            .wrapping_add((bi as u32).wrapping_mul(700_000_000));
                        let fine_amp = if ti == 0 { 110 } else { 220 };
                        let off_u = round_shift14_i64(env2 as i64 * lat_bias as i64) as i32
                            + round_shift14_i64(
                                sin_q14_from_phase_u32(curv_phase) as i64
                                    * ((env * fine_amp) >> 14) as i64,
                            ) as i32;
                        let off_v = round_shift14_i64(
                            cos_q14_from_phase_u32(curv_phase) as i64
                                * ((env * fine_amp) >> 14) as i64,
                        ) as i32;

                        let pt = great_circle_bezier_q14(a, b, lift, u_q14)
                            .add(bu.scale_q14(off_u))
                            .add(bv.scale_q14(off_v));
                        if let Some((sx, sy, z_eye)) = self.project_q8(m, pt, cx_q8, cy_q8, fov_px)
                        {
                            let depth_q8 = if z_eye < self.z_cam_q14 + 3_200 {
                                256u32
                            } else {
                                108u32
                            };
                            let shimmer = 188
                                + ((sin_q14_from_phase_u32(curv_phase.wrapping_mul(2)).abs() * 68)
                                    >> 14) as u32;
                            let e_q8 = ((env as u32) >> 6).min(256);
                            let att = (((((e_q8 * strength_q8) >> 8) * gain_mul as u32) >> 8)
                                * ((depth_q8 * shimmer) >> 8))
                                >> 8;
                            splat_bilinear_q8(
                                &mut self.hdr_buf,
                                vw,
                                vh,
                                sx,
                                sy,
                                scale_rgb_q8(silver_white, att),
                            );
                        }
                    }
                }
            }
        }
    }

    fn render_particles(
        &mut self,
        m: &[[i32; 3]; 3],
        vw: usize,
        vh: usize,
        cx_q8: i64,
        cy_q8: i64,
        fov_px: i64,
    ) {
        let hovered = self.hovered_particle;
        let selected = self.selected_particle;

        for i in 0..self.particles.len() {
            let p_world = self.particles[i].pos_world;
            if let Some((sx_q8, sy_q8, z_eye)) = self.project_q8(m, p_world, cx_q8, cy_q8, fov_px) {
                let sx_px = sx_q8 >> 8;
                let sy_px = sy_q8 >> 8;
                let in_view = sx_px >= -16
                    && sx_px < vw as i32 + 16
                    && sy_px >= -16
                    && sy_px < vh as i32 + 16;
                self.particles[i].screen_x = sx_px;
                self.particles[i].screen_y = sy_px;
                self.particles[i].screen_depth_q14 = z_eye;
                self.particles[i].visible = in_view;
                if !in_view {
                    continue;
                }

                let p = &self.particles[i];
                let is_hov = hovered == Some(i);
                let is_sel = selected == Some(i);
                let is_hi = is_hov || is_sel;
                let front = z_eye < self.z_cam_q14 + 4_096;
                let depth_q8: u32 = if front { 236 } else { 88 };
                let mech_stressed = p.kind == ParticleKind::StructuralMechanism
                    && !p.is_damper
                    && p.stress_q14 >= 6_554;
                let agitated = p.is_dragon_king || p.polarity > 0 || mech_stressed;

                let col: [u16; 3] = match p.kind {
                    // Delicate glacial sapphire base damper (no opaque cyan collar around core)
                    ParticleKind::BaseDamper => [48, 186, 268],
                    ParticleKind::VerifiedSnippet => {
                        if p.polarity > 0 {
                            [355, 58, 76] // Garnet ruby acute shock
                        } else if p.polarity < 0 {
                            [54, 218, 295] // Glacial sapphire stabilizing trace
                        } else {
                            [242, 186, 80] // Antique champagne-gold verified star
                        }
                    }
                    ParticleKind::StructuralMechanism => {
                        if p.is_dragon_king {
                            [370, 58, 78]
                        } else if p.polarity > 0 {
                            [325, 72, 82]
                        } else {
                            [228, 174, 76]
                        }
                    }
                };
                // Razor-fine pinpoint stardust stars (radius=2 default, never clunky cotton balls)
                let radius: i32 = if is_hi || p.is_dragon_king {
                    4
                } else if p.polarity > 0
                    || (p.kind == ParticleKind::StructuralMechanism
                        && !p.is_damper
                        && p.stress_q14 >= 8_192)
                {
                    3
                } else {
                    2
                };
                let base_gain: u32 = if is_hi {
                    275
                } else if p.kind == ParticleKind::BaseDamper {
                    155
                } else if p.kind == ParticleKind::VerifiedSnippet {
                    215
                } else {
                    175
                };
                let gain = (base_gain * depth_q8) >> 8;
                splat_soft_orb_hdr_q8(
                    &mut self.hdr_buf,
                    vw,
                    vh,
                    sx_q8,
                    sy_q8,
                    radius,
                    scale_rgb_q8(col, gain),
                );

                // Delicate rotating stardust reticle on hovered or selected star
                if is_hi {
                    let ret_col = if is_sel {
                        [275u16, 224, 132]
                    } else {
                        [196u16, 220, 255]
                    };
                    let rot_phase = (self.time_ms as u32).wrapping_mul(380_000);
                    draw_stardust_ring_hdr_q8(
                        &mut self.hdr_buf,
                        vw,
                        vh,
                        sx_q8,
                        sy_q8,
                        11 * 256,
                        14,
                        rot_phase,
                        ret_col,
                    );
                    if is_sel {
                        draw_stardust_ring_hdr_q8(
                            &mut self.hdr_buf,
                            vw,
                            vh,
                            sx_q8,
                            sy_q8,
                            16 * 256,
                            18,
                            0u32.wrapping_sub(rot_phase >> 1),
                            scale_rgb_q8(ret_col, 148),
                        );
                    }
                }

                // Subtle expanding ruby stardust pulse on front-facing agitated / Dragon-King nodes
                if front && agitated {
                    let phase_q8 = (((self.time_ms * 192) / 1_000) as u32
                        + (p.id as u32).wrapping_mul(43))
                        & 0xFF;
                    let max_r = if p.is_dragon_king { 18u32 } else { 11u32 };
                    let pulse_r_q8 = (6 * 256 + max_r * phase_q8) as i32;
                    let fade_q8 =
                        ((256 - phase_q8) * if p.is_dragon_king { 220 } else { 135 }) >> 8;
                    draw_stardust_ring_hdr_q8(
                        &mut self.hdr_buf,
                        vw,
                        vh,
                        sx_q8,
                        sy_q8,
                        pulse_r_q8,
                        if p.is_dragon_king { 16 } else { 12 },
                        (self.time_ms as u32)
                            .wrapping_mul(310_000)
                            .wrapping_add(p.id as u32),
                        scale_rgb_q8([300, 52, 64], fade_q8),
                    );
                }
            } else {
                self.particles[i].visible = false;
            }
        }
    }

    /// 2-pass separable `[1,4,6,4,1]` 1/4-res Gaussian bloom + pure-integer bilinear upsample +
    /// Python-verified ACES Narkowicz filmic LUT (`<= 1/255 LSB` vs `f64`).
    fn tonemap_aces_with_bloom(&mut self, fb: &mut [u32], fb_w: usize, vp: RectI32) {
        let vw = vp.width();
        let vh = vp.height();
        let bw = (vw / 4).max(1);
        let bh = (vh / 4).max(1);
        let bn = bw * bh;
        if self.bloom_a.len() != bn {
            self.bloom_a.resize(bn, [0, 0, 0]);
            self.bloom_b.resize(bn, [0, 0, 0]);
        }

        // 4x4 thresholded bloom downsample (max > 48, (3*avg + max)/6 -> airy optical halo, zero haze mud)
        for by in 0..bh {
            let y0 = by * 4;
            let y1 = (y0 + 4).min(vh);
            for bx in 0..bw {
                let x0 = bx * 4;
                let x1 = (x0 + 4).min(vw);
                let mut acc = [0u32; 3];
                let mut max_c = [0u16; 3];
                let mut cnt = 0u32;
                for y in y0..y1 {
                    let row = y * vw;
                    for x in x0..x1 {
                        let px = self.hdr_buf[row + x];
                        acc[0] += px[0] as u32;
                        acc[1] += px[1] as u32;
                        acc[2] += px[2] as u32;
                        if px[0] > max_c[0] {
                            max_c[0] = px[0];
                        }
                        if px[1] > max_c[1] {
                            max_c[1] = px[1];
                        }
                        if px[2] > max_c[2] {
                            max_c[2] = px[2];
                        }
                        cnt += 1;
                    }
                }
                if cnt > 0 && (max_c[0] > 48 || max_c[1] > 48 || max_c[2] > 48) {
                    let avg0 = acc[0] / cnt;
                    let avg1 = acc[1] / cnt;
                    let avg2 = acc[2] / cnt;
                    self.bloom_a[by * bw + bx] = [
                        ((avg0 * 3 + max_c[0] as u32) / 6).min(u16::MAX as u32) as u16,
                        ((avg1 * 3 + max_c[1] as u32) / 6).min(u16::MAX as u32) as u16,
                        ((avg2 * 3 + max_c[2] as u32) / 6).min(u16::MAX as u32) as u16,
                    ];
                } else {
                    self.bloom_a[by * bw + bx] = [0, 0, 0];
                }
            }
        }

        // 2 passes of separable 5-tap [1,4,6,4,1] Gaussian blur
        for _ in 0..2 {
            for y in 0..bh {
                let row = y * bw;
                for x in 0..bw {
                    let x_m2 = x.saturating_sub(2);
                    let x_m1 = x.saturating_sub(1);
                    let x_p1 = (x + 1).min(bw - 1);
                    let x_p2 = (x + 2).min(bw - 1);
                    let mut out = [0u16; 3];
                    for ch in 0..3 {
                        let s = self.bloom_a[row + x_m2][ch] as u32
                            + 4 * self.bloom_a[row + x_m1][ch] as u32
                            + 6 * self.bloom_a[row + x][ch] as u32
                            + 4 * self.bloom_a[row + x_p1][ch] as u32
                            + self.bloom_a[row + x_p2][ch] as u32;
                        out[ch] = ((s + 8) >> 4).min(u16::MAX as u32) as u16;
                    }
                    self.bloom_b[row + x] = out;
                }
            }
            for y in 0..bh {
                let y_m2 = y.saturating_sub(2) * bw;
                let y_m1 = y.saturating_sub(1) * bw;
                let y_0 = y * bw;
                let y_p1 = (y + 1).min(bh - 1) * bw;
                let y_p2 = (y + 2).min(bh - 1) * bw;
                for x in 0..bw {
                    let mut out = [0u16; 3];
                    for ch in 0..3 {
                        let s = self.bloom_b[y_m2 + x][ch] as u32
                            + 4 * self.bloom_b[y_m1 + x][ch] as u32
                            + 6 * self.bloom_b[y_0 + x][ch] as u32
                            + 4 * self.bloom_b[y_p1 + x][ch] as u32
                            + self.bloom_b[y_p2 + x][ch] as u32;
                        out[ch] = ((s + 8) >> 4).min(u16::MAX as u32) as u16;
                    }
                    self.bloom_a[y_0 + x] = out;
                }
            }
        }

        let luts = filmic_lut();
        let max_bx = bw.saturating_sub(1);
        let max_by = bh.saturating_sub(1);

        for y in 0..vh {
            let dst_row = (vp.y0 + y) * fb_w + vp.x0;
            let src_row = y * vw;
            let fy_q8 = (y * 64).saturating_sub(96);
            let by0 = (fy_q8 >> 8).min(max_by);
            let by1 = (by0 + 1).min(max_by);
            let wy = (fy_q8 & 0xFF) as u32;
            let iwy = 256 - wy;
            let row0 = by0 * bw;
            let row1 = by1 * bw;

            for x in 0..vw {
                let fx_q8 = (x * 64).saturating_sub(96);
                let bx0 = (fx_q8 >> 8).min(max_bx);
                let bx1 = (bx0 + 1).min(max_bx);
                let wx = (fx_q8 & 0xFF) as u32;
                let iwx = 256 - wx;

                let p00 = self.bloom_a[row0 + bx0];
                let p10 = self.bloom_a[row0 + bx1];
                let p01 = self.bloom_a[row1 + bx0];
                let p11 = self.bloom_a[row1 + bx1];

                let bl0 = (((p00[0] as u32 * iwx + p10[0] as u32 * wx) * iwy
                    + (p01[0] as u32 * iwx + p11[0] as u32 * wx) * wy)
                    >> 16) as usize;
                let bl1 = (((p00[1] as u32 * iwx + p10[1] as u32 * wx) * iwy
                    + (p01[1] as u32 * iwx + p11[1] as u32 * wx) * wy)
                    >> 16) as usize;
                let bl2 = (((p00[2] as u32 * iwx + p10[2] as u32 * wx) * iwy
                    + (p01[2] as u32 * iwx + p11[2] as u32 * wx) * wy)
                    >> 16) as usize;

                let hdr = self.hdr_buf[src_row + x];
                let r = luts.ethereal_r[(hdr[0] as usize + bl0).min(1023)] as u32;
                let g = luts.ethereal_g[(hdr[1] as usize + bl1).min(1023)] as u32;
                let b = luts.ethereal_b[(hdr[2] as usize + bl2).min(1023)] as u32;
                fb[dst_row + x] = (r << 16) | (g << 8) | b;
            }
        }
    }

    fn render_hover_tag(&self, fb: &mut [u32], geo: &crate::ui::telemetry::UiGeometry, idx: usize) {
        let Some(p) = self.particles.get(idx) else {
            return;
        };
        if !p.visible {
            return;
        }
        let fm = geo.font_micro;
        let label = format!("[{}] {}", FIELD_CODES[p.field.index()], p.short_tag);
        let tw = measure_text_px(&label, fm) + 12;
        let th = fm + 8;
        let x0 = (p.screen_x + 14).clamp(8, geo.fb_w.saturating_sub(tw + 8) as i32) as usize;
        let y0 = (p.screen_y - th as i32 / 2).clamp(
            geo.top_bar_h as i32 + 6,
            geo.fb_h.saturating_sub(th + 8) as i32,
        ) as usize;
        let pill = RectI32 {
            x0,
            y0,
            x1: x0 + tw,
            y1: y0 + th,
        };
        let col = particle_ui_color(p);
        blend_rect(fb, geo.fb_w, geo.fb_h, pill, COL_PANEL_CARD, 215);
        stroke_rect(fb, geo.fb_w, geo.fb_h, pill, col);
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            x0 + 6,
            y0 + 4,
            &label,
            fm,
            COL_ALABASTER,
            32,
        );
    }

    fn render_selected_particle_inspector(
        &self,
        fb: &mut [u32],
        geo: &crate::ui::telemetry::UiGeometry,
        vp: RectI32,
    ) {
        let Some(si) = self.selected_particle else {
            return;
        };
        let Some(p) = self.particles.get(si) else {
            return;
        };

        let pad = geo.font_micro.max(10);
        let fm = geo.font_micro;
        let lh_m = fm + 4;
        let adv = font_advance_px(fm).max(1);
        let max_card_w = (vp.width().saturating_sub(pad * 2)).min(740);
        let card_h = (geo.font_body + lh_m * 4 + 24).min(vp.height() / 3);
        let cx0 = vp.x0 + vp.width().saturating_sub(max_card_w) / 2;
        let card = RectI32 {
            x0: cx0,
            y0: vp.y1.saturating_sub(card_h + pad),
            x1: cx0 + max_card_w,
            y1: vp.y1.saturating_sub(pad),
        };
        let bg = if p.is_dragon_king {
            COL_CRIMSON_BG
        } else {
            COL_PANEL_CARD
        };
        let border = particle_ui_color(p);
        blend_rect(fb, geo.fb_w, geo.fb_h, card, bg, 230);
        stroke_rect(fb, geo.fb_w, geo.fb_h, card, border);

        let ix = card.x0 + 12;
        let iw = card.width().saturating_sub(24);
        let cols_b = (iw / font_advance_px(geo.font_body).max(1)).max(16);
        let cols_m = (iw / adv).max(20);
        let mut cy = card.y0 + 9;
        let tip_y = card.y1.saturating_sub(fm + 7);

        let state_lbl = match p.kind {
            ParticleKind::VerifiedSnippet => "VERIFIED LIVE SNIPPET",
            ParticleKind::BaseDamper => "BASE HOMEOSTATIC DAMPER (-1)",
            ParticleKind::StructuralMechanism => {
                if p.is_dragon_king {
                    "CIVILIZATIONAL ANOMALY (+1)"
                } else if p.polarity > 0 {
                    "ACTIVE ESCALATION NODE (+1)"
                } else {
                    "STRUCTURAL MECHANISM NODE"
                }
            }
        };
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            cy,
            &format!("{state_lbl}  •  {}", p.source_badge),
            fm,
            if p.kind == ParticleKind::VerifiedSnippet {
                COL_MINT
            } else {
                border
            },
            cols_m,
        );
        cy += lh_m + 2;
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            cy,
            &p.title,
            geo.font_body,
            COL_ALABASTER,
            cols_b,
        );
        cy += geo.font_body + 6;
        let max_lines = (tip_y.saturating_sub(cy + 4) / lh_m.max(1)).clamp(1, 4);
        let _ = draw_wrapped_text_aa(
            fb, geo.fb_w, geo.fb_h, ix, cy, &p.detail, fm, COL_SILVER, cols_m, max_lines, lh_m,
        );
        draw_text_aa(
            fb,
            geo.fb_w,
            geo.fb_h,
            ix,
            tip_y,
            "Double-click orb to dive in • [Space/R] Reset • Click void or [ESC] dismiss",
            fm,
            COL_HAIRLINE_BRIGHT,
            cols_m,
        );
    }
}

// =========================================================================
// PURE-INTEGER HDR SUB-PIXEL SPLATTING & HELPERS
// =========================================================================

fn seed_node_title<'a>(seed: &'a RadiantSeed, node: &MechanisticNode) -> &'a str {
    let start = node.title_off as usize;
    let end = start.saturating_add(node.title_len as usize);
    seed.string_pool
        .get(start..end)
        .and_then(|b| core::str::from_utf8(b).ok())
        .unwrap_or("Structural Variable")
}

#[inline]
fn particle_ui_color(p: &RadiantParticle) -> u32 {
    if p.is_damper {
        COL_CYAN
    } else if p.is_dragon_king || p.polarity > 0 {
        COL_CRIMSON
    } else {
        COL_GOLD
    }
}

#[inline]
const fn clamp_hdr_u16(v: u32) -> u16 {
    if v > 4095 { 4095 } else { v as u16 }
}

#[inline]
const fn scale_rgb_q8(rgb: [u16; 3], s_q8: u32) -> [u16; 3] {
    [
        clamp_hdr_u16((rgb[0] as u32 * s_q8) >> 8),
        clamp_hdr_u16((rgb[1] as u32 * s_q8) >> 8),
        clamp_hdr_u16((rgb[2] as u32 * s_q8) >> 8),
    ]
}

fn compact_tag(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("..");
            break;
        }
        out.push(ch);
    }
    out
}

/// Sub-pixel pure-integer bilinear additive HDR splat (`sx_q8`, `sy_q8` in Q8 pixels).
#[inline]
fn splat_bilinear_q8(
    buf: &mut [[u16; 3]],
    w: usize,
    h: usize,
    sx_q8: i32,
    sy_q8: i32,
    rgb: [u16; 3],
) {
    let x0 = sx_q8 >> 8;
    let y0 = sy_q8 >> 8;
    if x0 < 0 || y0 < 0 || x0 as usize + 1 >= w || y0 as usize + 1 >= h {
        return;
    }
    let fx = (sx_q8 & 0xFF) as u32;
    let fy = (sy_q8 & 0xFF) as u32;
    let ifx = 256 - fx;
    let ify = 256 - fy;
    let weights = [
        (ifx * ify) >> 8,
        (fx * ify) >> 8,
        (ifx * fy) >> 8,
        (fx * fy) >> 8,
    ];
    let ux = x0 as usize;
    let uy = y0 as usize;
    let idxs = [
        uy * w + ux,
        uy * w + ux + 1,
        (uy + 1) * w + ux,
        (uy + 1) * w + ux + 1,
    ];
    for k in 0..4 {
        let wt = weights[k];
        if wt == 0 {
            continue;
        }
        let px = &mut buf[idxs[k]];
        px[0] = px[0]
            .saturating_add(((rgb[0] as u32 * wt) >> 8) as u16)
            .min(4095);
        px[1] = px[1]
            .saturating_add(((rgb[1] as u32 * wt) >> 8) as u16)
            .min(4095);
        px[2] = px[2]
            .saturating_add(((rgb[2] as u32 * wt) >> 8) as u16)
            .min(4095);
    }
}

/// Circular soft Gaussian-like HDR orb splat in pure integer Q8 pixel coordinates.
fn splat_soft_orb_hdr_q8(
    buf: &mut [[u16; 3]],
    w: usize,
    h: usize,
    sx_q8: i32,
    sy_q8: i32,
    radius_px: i32,
    rgb: [u16; 3],
) {
    let cx = sx_q8 >> 8;
    let cy = sy_q8 >> 8;
    let r2_max = (radius_px * radius_px).max(1);
    for dy in -radius_px..=radius_px {
        let py = cy + dy;
        if py < 0 || py >= h as i32 {
            continue;
        }
        let row = py as usize * w;
        for dx in -radius_px..=radius_px {
            let px = cx + dx;
            if px < 0 || px >= w as i32 {
                continue;
            }
            let d2 = dx * dx + dy * dy;
            if d2 > r2_max {
                continue;
            }
            // Smooth quadratic core falloff ((r^2 - d^2) / r^2)^2 in Q8
            let lin = ((r2_max - d2) as u32 * 256) / r2_max as u32;
            let wt = (lin * lin) >> 8;
            let cell = &mut buf[row + px as usize];
            cell[0] = cell[0]
                .saturating_add(((rgb[0] as u32 * wt) >> 8) as u16)
                .min(4095);
            cell[1] = cell[1]
                .saturating_add(((rgb[1] as u32 * wt) >> 8) as u16)
                .min(4095);
            cell[2] = cell[2]
                .saturating_add(((rgb[2] as u32 * wt) >> 8) as u16)
                .min(4095);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_stardust_ring_hdr_q8(
    buf: &mut [[u16; 3]],
    w: usize,
    h: usize,
    cx_q8: i32,
    cy_q8: i32,
    radius_q8: i32,
    motes: usize,
    rot_phase: u32,
    rgb: [u16; 3],
) {
    if motes == 0 {
        return;
    }
    let step = (u32::MAX / motes as u32).wrapping_add(1);
    for k in 0..motes {
        let ang = rot_phase.wrapping_add((k as u32).wrapping_mul(step));
        let c = cos_q14_from_phase_u32(ang) as i64;
        let s = sin_q14_from_phase_u32(ang) as i64;
        let px_q8 = cx_q8 + ((c * radius_q8 as i64) >> 14) as i32;
        let py_q8 = cy_q8 + ((s * radius_q8 as i64) >> 14) as i32;
        let tw = 166u32
            + ((sin_q14_from_phase_u32(
                (k as u32)
                    .wrapping_mul(980_000_000)
                    .wrapping_add(rot_phase << 1),
            )
            .abs()
                * 90)
                >> 14) as u32;
        splat_bilinear_q8(buf, w, h, px_q8, py_q8, scale_rgb_q8(rgb, tw));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensor::RadiantLiveOrchestrator;
    use crate::ui::telemetry::{CuratedSnippetCard, UiGeometry};

    #[test]
    fn quat_q14_preserves_unit_norm_over_1000_rotations() {
        let mut q = QuatQ14::identity();
        let dq = QuatQ14::from_axis_phase(Vec3Q14::new(4_915, 13_107, 3_277), 12_000_000);
        for _ in 0..1_000 {
            q = dq.mul(q);
        }
        let l2 = (q.w as i64 * q.w as i64
            + q.x as i64 * q.x as i64
            + q.y as i64 * q.y as i64
            + q.z as i64 * q.z as i64) as u64;
        let norm = isqrt_u64(l2) as i32;
        assert!(
            (norm - Q14_ONE).abs() <= 3,
            "QuatQ14 norm drifted: {norm} vs {Q14_ONE}"
        );
    }

    #[test]
    fn exact_axis_and_disjoint_four_zone_alignment_theorem_for_all_80_vars_and_8_axis_snippets() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut hud = TelemetryHud::default();

        // Inject 2 verified live snippets per axis across ALL 8 FieldIds (including cross-axis hints)
        for f in 0..NUM_FIELDS {
            let fid = FieldId::from_u8(f as u8);
            let sec = FieldId::from_u8(((f + 1) % NUM_FIELDS) as u8);
            for k in 0..2u8 {
                hud.curated_snippets.push(CuratedSnippetCard {
                    id: (f as u64) * 100 + k as u64,
                    field: fid,
                    secondary_field: if k == 1 { Some((sec, 5_000)) } else { None },
                    polarity: if k == 0 { 1 } else { -1 },
                    trust_q14: 13_500,
                    shock_q14: 7_000,
                    corroborators: 3,
                    distinct_blocs: 3,
                    is_bfp_trace: false,
                    c_leo_usd_per_kg: if f == 4 { Some(1_250) } else { None },
                    timestamp_utc_s: 1_760_000_000 + k as u64 * 600,
                    persistence_rank: if k == 0 { 40 } else { 210 },
                    source_id: format!("src_{f}_{k}"),
                    bloc_label: "MULTILAT",
                    headline: format!("Verified event on axis {} item {k}", FIELD_CODES[f]),
                });
            }
        }

        let mut rad = PrimeRadiant::new();
        rad.sync_from_state(&seed, None, &hud);

        let mut snippet_count = 0usize;
        let mut damper_count = 0usize;
        let mut mech_count = 0usize;

        for p in &rad.particles {
            let own_f = p.field.index();
            // 1. Strict disjoint longitudinal zones!
            match p.kind {
                ParticleKind::BaseDamper => {
                    damper_count += 1;
                    assert!(
                        p.arm_s_q14 >= ZONE_DAMPER_S_MIN_Q14
                            && p.arm_s_q14 <= ZONE_DAMPER_S_MAX_Q14,
                        "Damper {} out of base zone: s={}",
                        p.id,
                        p.arm_s_q14
                    );
                }
                ParticleKind::StructuralMechanism => {
                    mech_count += 1;
                    assert!(
                        p.arm_s_q14 >= ZONE_MECH_S_MIN_Q14 && p.arm_s_q14 <= ZONE_MECH_S_MAX_Q14,
                        "Mechanism {} out of mech zone: s={}",
                        p.id,
                        p.arm_s_q14
                    );
                }
                ParticleKind::VerifiedSnippet => {
                    snippet_count += 1;
                    assert!(
                        p.arm_s_q14 >= ZONE_SNIPPET_S_MIN_Q14
                            && p.arm_s_q14 <= ZONE_SNIPPET_S_MAX_Q14,
                        "Snippet {} out of mid-trunk zone: s={}",
                        p.id,
                        p.arm_s_q14
                    );
                }
            }
            // 2. Hard tube radius ceiling!
            assert!(
                p.local_offset.len_q14() <= MAX_NODE_RPERP_Q14 + 4,
                "Particle {} exceeded tube radius: {}",
                p.id,
                p.local_offset.len_q14()
            );
            // 3. Geometric nearest-axis proof in 3D world space!
            let dir = p.pos_world.normalized();
            let own_dot = dir.dot_q14(TENTACLE_FRAMES[own_f].axis);
            assert!(
                own_dot > 15_400,
                "Particle {} on axis {} misaligned: cos={own_dot}",
                p.id,
                FIELD_CODES[own_f]
            );
            for other_f in 0..NUM_FIELDS {
                if other_f == own_f {
                    continue;
                }
                let other_dot = dir.dot_q14(TENTACLE_FRAMES[other_f].axis);
                assert!(
                    own_dot > other_dot + 6_000,
                    "Particle {} insufficient angular separation from axis {}: own={own_dot}, other={other_dot}",
                    p.id,
                    FIELD_CODES[other_f]
                );
            }
        }
        assert_eq!(snippet_count, 16);
        assert!(damper_count >= 16);
        assert_eq!(damper_count + mech_count, NUM_CANONICAL_VARS);
    }

    #[test]
    fn same_axis_snippet_anti_collision_guarantees_readable_3d_spacing() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut hud = TelemetryHud::default();

        // Blast 8 simultaneous snippets onto the exact same axis (GEO) with identical timestamp
        for k in 0..8u64 {
            hud.curated_snippets.push(CuratedSnippetCard {
                id: 500 + k,
                field: FieldId::GeopoliticsStatecraft,
                secondary_field: None,
                polarity: 1,
                trust_q14: 13_000,
                shock_q14: 8_000,
                corroborators: 2,
                distinct_blocs: 2,
                is_bfp_trace: false,
                c_leo_usd_per_kg: None,
                timestamp_utc_s: 1_760_000_000,
                persistence_rank: 100,
                source_id: format!("geo_burst_{k}"),
                bloc_label: "MULTILAT",
                headline: format!("Simultaneous geopolitical event #{k}"),
            });
        }

        let mut rad = PrimeRadiant::new();
        rad.sync_from_state(&seed, None, &hud);

        let geo_snips: Vec<&RadiantParticle> = rad
            .particles
            .iter()
            .filter(|p| p.kind == ParticleKind::VerifiedSnippet)
            .collect();
        assert_eq!(geo_snips.len(), 8);

        for i in 0..geo_snips.len() {
            for j in (i + 1)..geo_snips.len() {
                let d_q14 = geo_snips[i].pos_world.sub(geo_snips[j].pos_world).len_q14();
                assert!(
                    d_q14 >= 492, // >= 0.030 world units guaranteed separation
                    "Snippets {i} and {j} collided on GEO: dist_q14={d_q14}"
                );
            }
        }
    }

    #[test]
    fn bte_p2_botanical_filaments_strictly_respect_dst_src_orientation_and_noise_floor() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let mut orch = RadiantLiveOrchestrator::new(&seed);
        let mut report = orch.step_claims(&seed, &[], 1_760_000_900, false);

        // Zero out TE matrix except ONE strong directed edge: ENG (src=2) -> ECO (dst=1)
        report.dynamics.causal_flow.te_matrix_q14 = [[0; NUM_FIELDS]; NUM_FIELDS];
        report.dynamics.causal_flow.te_matrix_q14[1][2] = 4_800; // [dst=ECO][src=ENG]
        // Also place a sub-noise-floor entry that must be filtered out
        report.dynamics.causal_flow.te_matrix_q14[0][3] = TE_UI_NOISE_FLOOR_Q14 - 1;

        let mut hud = TelemetryHud::default();
        hud.apply_live_report(&report);

        let mut rad = PrimeRadiant::new();
        rad.sync_from_state(&seed, Some(&report), &hud);

        let te_bridges: Vec<&BotanicalTransferBridge> =
            rad.bridges.iter().filter(|b| !b.is_damper_root).collect();
        assert_eq!(te_bridges.len(), 1);
        assert_eq!(te_bridges[0].src_field, FieldId::EnergyMaterials);
        assert_eq!(te_bridges[0].dst_field, FieldId::EconomyMonetary);
        assert_eq!(te_bridges[0].weight_q14, 4_800);
    }

    #[test]
    fn pure_integer_aces_lut_is_monotone_and_matches_filmic_curve() {
        let luts = filmic_lut();
        assert_eq!(luts.ethereal_r[0], ((COL_OBSIDIAN_VOID >> 16) & 0xFF) as u8);
        assert_eq!(luts.ethereal_g[0], ((COL_OBSIDIAN_VOID >> 8) & 0xFF) as u8);
        assert_eq!(luts.ethereal_b[0], (COL_OBSIDIAN_VOID & 0xFF) as u8);
        assert!(luts.ethereal_r[1023] >= 245);
        for lut in [&luts.ethereal_r, &luts.ethereal_g, &luts.ethereal_b] {
            for i in 1..1024 {
                assert!(
                    lut[i] >= lut[i - 1],
                    "Ethereal ACES LUT non-monotone at {i}: {} < {}",
                    lut[i],
                    lut[i - 1]
                );
            }
        }
        // Known mid-tone sanity check (x=1.0 -> index 260 -> ACES 0.8038 -> y^(1/1.45)=0.8602 -> R≈220)
        assert!(
            (luts.ethereal_r[260] as i32 - 220).abs() <= 2,
            "ethereal_r[260]={}",
            luts.ethereal_r[260]
        );
    }

    #[test]
    fn crt_power_on_and_power_off_transitions_render_cleanly_without_panic() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let hud = TelemetryHud::default();
        let geo = UiGeometry::compute(800, 480);
        let mut rad = PrimeRadiant::new();
        rad.sync_from_state(&seed, None, &hud);

        let mut fb = vec![COL_OBSIDIAN_VOID; 800 * 480];
        // Power-on sequence through to Live
        for step in 0..25 {
            rad.render(&mut fb, &geo);
            rad.apply_crt_postprocess(&mut fb, 800, 480);
            if step == 5 {
                let lit = fb.iter().filter(|&&p| p != COL_OBSIDIAN_VOID).count();
                assert!(lit > 100, "CRT power-on beam should illuminate center");
            }
            rad.update(35);
        }
        assert_eq!(rad.crt_phase, CrtPhase::Live);
        let live_lit = fb.iter().filter(|&&p| p != COL_OBSIDIAN_VOID).count();
        assert!(
            live_lit > 2_000,
            "Live Prime Radiant nebula must render visibly"
        );

        // Trigger CRT power-off sequence and verify clean collapse to Off
        rad.crt_phase.trigger_power_off();
        for _ in 0..20 {
            rad.render(&mut fb, &geo);
            rad.apply_crt_postprocess(&mut fb, 800, 480);
            rad.update(30);
        }
        assert!(rad.crt_phase.is_finished_off());
    }
}
