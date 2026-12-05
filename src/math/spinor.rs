//! THE RADIANT (`0.1.0` — Prime Radiant) — Math: GHRR `SU(2)^256` Integer Spinor Algebra & Light-Cone Resonator
//!
//! Layout is 64-byte aligned Structure-of-Arrays (`[i16; 1024]` split into 4x256 `w, x, y, z`
//! channels) so both SIMD vertical quaternion binding and contiguous dot products operate
//! without horizontal shuffles or heap allocations.
//! I hope it works first pass
//! Determinism invariant: ZERO `f32`/`f64` transcendental ops (`sin`/`cos`/`sqrt`). All trig
//! uses a compile-time `i128` `Q40` fixed-point Taylor `const fn` LUT; norms use integer `isqrt`.

#![allow(clippy::needless_range_loop)]

pub const SPINOR_DIM: usize = 256;
pub const SPINOR_COMPONENTS: usize = SPINOR_DIM * 4;

/// Fixed-point `Q1.14` unit (`1.0 == 16384`).
pub const Q14_ONE: i16 = 16_384;
pub const Q14_ONE_I64: i64 = 16_384;
pub const Q28_ONE_I64: i64 = 16_384 * 16_384;

/// Full-circle LUT resolution (`4096` steps = `0.08789°` per step).
pub const TRIG_PERIOD: usize = 4096;
const TRIG_QUARTER: usize = TRIG_PERIOD / 4; // 1024

/// Compile-time `Q40` `π = round(π * 2^40)` computed in pure `i128`.
const Q40_SHIFT: u32 = 40;
const Q40_ONE: i128 = 1_i128 << Q40_SHIFT;
const Q40_PI: i128 = (3_141_592_653_589_793_238_i128 * Q40_ONE) / 1_000_000_000_000_000_000_i128;
const Q40_PI_HALF: i128 = Q40_PI / 2;

/// Pure-integer `const fn` sine over `[0, π/2]` in `Q40`, rounded to `Q1.14`.
const fn const_sin_q14_quarter(idx: usize) -> i16 {
    if idx == 0 {
        return 0;
    }
    if idx >= TRIG_QUARTER {
        return Q14_ONE;
    }

    // Use complementary angle on (π/4, π/2] so series argument stays <= π/4. If problem look up form more angles.
    let use_cos = idx > (TRIG_QUARTER / 2);
    let eff_idx = if use_cos { TRIG_QUARTER - idx } else { idx };

    let x = (eff_idx as i128 * Q40_PI_HALF) / (TRIG_QUARTER as i128);
    let x2 = (x * x) >> Q40_SHIFT;

    let mut sum: i128;
    let mut term: i128;

    if use_cos {
        term = Q40_ONE;
        sum = term;
        let mut k: i128 = 1;
        while k <= 6 {
            let denom = (2 * k - 1) * (2 * k);
            term = -((term * x2) >> Q40_SHIFT) / denom;
            sum += term;
            k += 1;
        }
    } else {
        term = x;
        sum = term;
        let mut k: i128 = 1;
        while k <= 6 {
            let denom = (2 * k) * (2 * k + 1);
            term = -((term * x2) >> Q40_SHIFT) / denom;
            sum += term;
            k += 1;
        }
    }

    let shift = Q40_SHIFT - 14; // 26
    let rounded = (sum + (1_i128 << (shift - 1))) >> shift;
    if rounded > Q14_ONE as i128 {
        Q14_ONE
    } else if rounded < 0 {
        0
    } else {
        rounded as i16
    }
}

const fn build_sin_quarter_lut() -> [i16; TRIG_QUARTER + 1] {
    let mut lut = [0_i16; TRIG_QUARTER + 1];
    let mut i = 0;
    while i <= TRIG_QUARTER {
        lut[i] = const_sin_q14_quarter(i);
        i += 1;
    }
    lut
}

static SIN_QUARTER_LUT: [i16; TRIG_QUARTER + 1] = build_sin_quarter_lut();

/// Deterministic `Q1.14` sine for discrete phase `angle` (mod `4096`).
#[inline(always)]
pub fn sin_q14(angle: u32) -> i16 {
    let a = (angle as usize) & (TRIG_PERIOD - 1);
    if a < TRIG_QUARTER {
        SIN_QUARTER_LUT[a]
    } else if a < TRIG_QUARTER * 2 {
        SIN_QUARTER_LUT[TRIG_QUARTER * 2 - a]
    } else if a < TRIG_QUARTER * 3 {
        -SIN_QUARTER_LUT[a - TRIG_QUARTER * 2]
    } else {
        -SIN_QUARTER_LUT[TRIG_PERIOD - a]
    }
}

/// Deterministic `Q1.14` cosine for discrete phase `angle` (mod `4096`).
#[inline(always)]
pub fn cos_q14(angle: u32) -> i16 {
    sin_q14(angle.wrapping_add(TRIG_QUARTER as u32))
}

/// Deterministic integer square root (`floor(sqrt(n))`).
#[inline]
pub const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let shift = (64 - n.leading_zeros()).div_ceil(2);
    let mut x = 1_u64 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// SplitMix64 PRNG step for deterministic symbol seeding.
#[inline(always)]
pub const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic 64-bit FNV-1a hash for byte labels.
#[inline]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
        i += 1;
    }
    h
}

/// `SU(2)^256` non-commutative spinor vector in `Q1.14` fixed-point.
///
/// Memory layout (`2048` bytes, 64-byte aligned):
/// - `data[0..256]`   -> `w`
/// - `data[256..512]` -> `x`
/// - `data[512..768]` -> `y`
/// - `data[768..1024]`-> `z`
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GhrrVector {
    pub data: [i16; SPINOR_COMPONENTS],
}

impl Default for GhrrVector {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl GhrrVector {
    /// Zero spinor (additive zero for bundling accumulators, NOT a unit `SU(2)` state).
    #[inline]
    pub const fn zero() -> Self {
        Self {
            data: [0; SPINOR_COMPONENTS],
        }
    }

    /// Multiplicative identity `(1, 0, 0, 0)` across all 256 `SU(2)` spinors.
    #[inline]
    pub const fn identity() -> Self {
        let mut v = Self::zero();
        let mut i = 0;
        while i < SPINOR_DIM {
            v.data[i] = Q14_ONE;
            i += 1;
        }
        v
    }

    #[inline(always)]
    pub fn w(&self) -> &[i16] {
        &self.data[0..SPINOR_DIM]
    }
    #[inline(always)]
    pub fn x(&self) -> &[i16] {
        &self.data[SPINOR_DIM..SPINOR_DIM * 2]
    }
    #[inline(always)]
    pub fn y(&self) -> &[i16] {
        &self.data[SPINOR_DIM * 2..SPINOR_DIM * 3]
    }
    #[inline(always)]
    pub fn z(&self) -> &[i16] {
        &self.data[SPINOR_DIM * 3..SPINOR_COMPONENTS]
    }

    #[inline(always)]
    pub fn w_mut(&mut self) -> &mut [i16] {
        &mut self.data[0..SPINOR_DIM]
    }
    #[inline(always)]
    pub fn x_mut(&mut self) -> &mut [i16] {
        &mut self.data[SPINOR_DIM..SPINOR_DIM * 2]
    }
    #[inline(always)]
    pub fn y_mut(&mut self) -> &mut [i16] {
        &mut self.data[SPINOR_DIM * 2..SPINOR_DIM * 3]
    }
    #[inline(always)]
    pub fn z_mut(&mut self) -> &mut [i16] {
        &mut self.data[SPINOR_DIM * 3..SPINOR_COMPONENTS]
    }

    /// Deterministically sample a quasi-unit `SU(2)^256` vector via Hopf coordinates.
    pub fn from_seed_u64(mut seed: u64) -> Self {
        let mut out = Self::zero();
        for i in 0..SPINOR_DIM {
            let r = splitmix64(&mut seed);
            let theta = (r & 0x03FF) as u32; // [0..1023] quarter-wave
            let alpha = ((r >> 12) & 0x0FFF) as u32; // [0..4095]
            let beta = ((r >> 24) & 0x0FFF) as u32; // [0..4095]

            let r1 = cos_q14(theta) as i64;
            let r2 = sin_q14(theta) as i64;

            let w = (r1 * cos_q14(alpha) as i64) >> 14;
            let x = (r1 * sin_q14(alpha) as i64) >> 14;
            let y = (r2 * cos_q14(beta) as i64) >> 14;
            let z = (r2 * sin_q14(beta) as i64) >> 14;

            let (nw, nx, ny, nz) = normalize_quat_i64(w, x, y, z);
            out.data[i] = nw;
            out.data[SPINOR_DIM + i] = nx;
            out.data[SPINOR_DIM * 2 + i] = ny;
            out.data[SPINOR_DIM * 3 + i] = nz;
        }
        out
    }

    /// Deterministic symbol vector from label bytes.
    #[inline]
    pub fn from_label(label: &[u8]) -> Self {
        Self::from_seed_u64(fnv1a_64(label))
    }

    /// Spinor inverse / conjugate `q^* = (w, -x, -y, -z)`.
    #[inline]
    pub fn conjugate(&self) -> Self {
        let mut out = *self;
        for i in SPINOR_DIM..SPINOR_COMPONENTS {
            out.data[i] = out.data[i].saturating_neg();
        }
        out
    }

    /// Non-commutative causal binding `self ⊗ rhs` (`SU(2)` quaternion product per channel).
    pub fn bind(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        let (aw, ax, ay, az) = (self.w(), self.x(), self.y(), self.z());
        let (bw, bx, by, bz) = (rhs.w(), rhs.x(), rhs.y(), rhs.z());

        for i in 0..SPINOR_DIM {
            let (w1, x1, y1, z1) = (aw[i] as i64, ax[i] as i64, ay[i] as i64, az[i] as i64);
            let (w2, x2, y2, z2) = (bw[i] as i64, bx[i] as i64, by[i] as i64, bz[i] as i64);

            let rw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
            let rx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
            let ry = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
            let rz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;

            out.data[i] = round_shift14(rw);
            out.data[SPINOR_DIM + i] = round_shift14(rx);
            out.data[SPINOR_DIM * 2 + i] = round_shift14(ry);
            out.data[SPINOR_DIM * 3 + i] = round_shift14(rz);
        }
        out
    }

    /// Right unbind `(A ⊗ B) ⊘ B = (A ⊗ B) ⊗ B^* ≈ A`.
    #[inline]
    pub fn unbind_right(&self, rhs: &Self) -> Self {
        self.bind(&rhs.conjugate())
    }

    /// Left unbind `A ⊘ (A ⊗ B) = A^* ⊗ (A ⊗ B) ≈ B`.
    #[inline]
    pub fn unbind_left(&self, lhs: &Self) -> Self {
        lhs.conjugate().bind(self)
    }

    /// Phase-shift / temporal permutation across the 256 spinor slots (cyclic channel roll).
    /// Useful for representing lag horizons (`t + k`) orthogonally without extra parameters.
    pub fn permute_channels(&self, shift: usize) -> Self {
        let k = shift & (SPINOR_DIM - 1);
        if k == 0 {
            return *self;
        }
        let mut out = Self::zero();
        for i in 0..SPINOR_DIM {
            let dst = (i + k) & (SPINOR_DIM - 1);
            out.data[dst] = self.data[i];
            out.data[SPINOR_DIM + dst] = self.data[SPINOR_DIM + i];
            out.data[SPINOR_DIM * 2 + dst] = self.data[SPINOR_DIM * 2 + i];
            out.data[SPINOR_DIM * 3 + dst] = self.data[SPINOR_DIM * 3 + i];
        }
        out
    }

    /// Inverse cyclic channel permutation.
    #[inline]
    pub fn unpermute_channels(&self, shift: usize) -> Self {
        let k = shift & (SPINOR_DIM - 1);
        self.permute_channels((SPINOR_DIM - k) & (SPINOR_DIM - 1))
    }

    /// Apply a global `SU(2)` polarity / phase rotation by `angle` (`0..4096`) to all channels.
    /// Negated polarity (`angle = 2048`) cleanly flips `(w, x, y, z) -> (-w, -x, -y, -z)`.
    pub fn rotate_phase(&self, angle: u32) -> Self {
        let c = cos_q14(angle) as i64;
        let s = sin_q14(angle) as i64;
        let mut out = Self::zero();
        for i in 0..SPINOR_DIM {
            let w = self.data[i] as i64;
            let x = self.data[SPINOR_DIM + i] as i64;
            let y = self.data[SPINOR_DIM * 2 + i] as i64;
            let z = self.data[SPINOR_DIM * 3 + i] as i64;
            // Left-multiply by unit quaternion (cos, sin, 0, 0).
            out.data[i] = round_shift14(c * w - s * x);
            out.data[SPINOR_DIM + i] = round_shift14(c * x + s * w);
            out.data[SPINOR_DIM * 2 + i] = round_shift14(c * y - s * z);
            out.data[SPINOR_DIM * 3 + i] = round_shift14(c * z + s * y);
        }
        out
    }

    /// Project every `SU(2)` channel back onto the `Q1.14` unit hypersphere.
    pub fn normalize(&mut self) {
        for i in 0..SPINOR_DIM {
            let (nw, nx, ny, nz) = normalize_quat_i64(
                self.data[i] as i64,
                self.data[SPINOR_DIM + i] as i64,
                self.data[SPINOR_DIM * 2 + i] as i64,
                self.data[SPINOR_DIM * 3 + i] as i64,
            );
            self.data[i] = nw;
            self.data[SPINOR_DIM + i] = nx;
            self.data[SPINOR_DIM * 2 + i] = ny;
            self.data[SPINOR_DIM * 3 + i] = nz;
        }
    }

    /// Raw inner product `sum_{k=0..1024} self.data[k] * rhs.data[k]` in `i64`.
    /// Dispatches to AVX2 on supported `x86_64` CPUs while staying bit-exact with scalar.
    #[inline]
    pub fn dot_raw(&self, rhs: &Self) -> i64 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` feature verified above; both arrays are 1024 i16s, 64B aligned.
                return unsafe { dot_raw_avx2(&self.data, &rhs.data) };
            }
        }
        dot_raw_scalar(&self.data, &rhs.data)
    }

    /// Normalized spinor similarity in `Q1.14` (`[-16384, +16384]`).
    #[inline]
    pub fn similarity_q14(&self, rhs: &Self) -> i16 {
        let raw = self.dot_raw(rhs);
        // `256 * (16384^2) = 2^36`; `2^36 >> 22 = 2^14 = 16384`.
        let half = 1_i64 << 21;
        let scaled = if raw >= 0 {
            (raw + half) >> 22
        } else {
            -(((-raw) + half) >> 22)
        };
        scaled.clamp(-(Q14_ONE_I64), Q14_ONE_I64) as i16
    }

    /// Superpose weighted spinor vectors (`(vector, weight_q14)`) and re-project onto `SU(2)^256`.
    pub fn bundle_weighted(items: &[(&Self, i16)]) -> Self {
        let mut acc = [0_i64; SPINOR_COMPONENTS];
        for &(vec, weight) in items {
            let w = weight as i64;
            if w == 0 {
                continue;
            }
            for k in 0..SPINOR_COMPONENTS {
                acc[k] += (vec.data[k] as i64) * w;
            }
        }
        let mut out = Self::zero();
        for i in 0..SPINOR_DIM {
            let (nw, nx, ny, nz) = normalize_quat_i64(
                acc[i] >> 14,
                acc[SPINOR_DIM + i] >> 14,
                acc[SPINOR_DIM * 2 + i] >> 14,
                acc[SPINOR_DIM * 3 + i] >> 14,
            );
            out.data[i] = nw;
            out.data[SPINOR_DIM + i] = nx;
            out.data[SPINOR_DIM * 2 + i] = ny;
            out.data[SPINOR_DIM * 3 + i] = nz;
        }
        out
    }

    /// Unweighted majority superposition across spinor vectors.
    pub fn bundle(items: &[&Self]) -> Self {
        let mut acc = [0_i64; SPINOR_COMPONENTS];
        for &vec in items {
            for k in 0..SPINOR_COMPONENTS {
                acc[k] += vec.data[k] as i64;
            }
        }
        let mut out = Self::zero();
        for i in 0..SPINOR_DIM {
            let (nw, nx, ny, nz) = normalize_quat_i64(
                acc[i],
                acc[SPINOR_DIM + i],
                acc[SPINOR_DIM * 2 + i],
                acc[SPINOR_DIM * 3 + i],
            );
            out.data[i] = nw;
            out.data[SPINOR_DIM + i] = nx;
            out.data[SPINOR_DIM * 2 + i] = ny;
            out.data[SPINOR_DIM * 3 + i] = nz;
        }
        out
    }
}

/// Sorcery dancfloor.
#[derive(Clone, Debug)]
pub struct SpinorAccumulator {
    acc: [i64; SPINOR_COMPONENTS],
}

impl Default for SpinorAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl SpinorAccumulator {
    #[inline]
    pub const fn new() -> Self {
        Self {
            acc: [0; SPINOR_COMPONENTS],
        }
    }

    #[inline]
    pub fn add_weighted(&mut self, vec: &GhrrVector, weight_q14: i32) {
        if weight_q14 == 0 {
            return;
        }
        let w = weight_q14 as i64;
        for k in 0..SPINOR_COMPONENTS {
            self.acc[k] += (vec.data[k] as i64) * w;
        }
    }

    #[inline]
    pub fn add_unit(&mut self, vec: &GhrrVector) {
        for k in 0..SPINOR_COMPONENTS {
            self.acc[k] += (vec.data[k] as i64) * Q14_ONE_I64;
        }
    }

    pub fn finalize(&self) -> GhrrVector {
        let mut out = GhrrVector::zero();
        for i in 0..SPINOR_DIM {
            let (nw, nx, ny, nz) = normalize_quat_i64(
                self.acc[i] >> 14,
                self.acc[SPINOR_DIM + i] >> 14,
                self.acc[SPINOR_DIM * 2 + i] >> 14,
                self.acc[SPINOR_DIM * 3 + i] >> 14,
            );
            out.data[i] = nw;
            out.data[SPINOR_DIM + i] = nx;
            out.data[SPINOR_DIM * 2 + i] = ny;
            out.data[SPINOR_DIM * 3 + i] = nz;
        }
        out
    }
}

/// Minkowski interval squared using `(-, +, +, +)` signature:
/// `ds^2 = -(c * dt)^2 + dx_sq`.
///
/// - `ds^2 < 0`: **timelike** (causally reachable inside the light cone)
/// - `ds^2 == 0`: **lightlike** (on the causal horizon)
/// - `ds^2 > 0`: **spacelike** (acausal, strictly gated out)
#[inline(always)]
pub const fn minkowski_interval_sq(dt: i64, dx_sq: i64, c_speed: i64) -> i128 {
    let ct = (c_speed as i128) * (dt as i128);
    -(ct * ct) + (dx_sq as i128)
}

/// Causal Minkowski light-cone gate.
///
/// Returns `Q1.14` causal coupling `[0..=16384]` when `dt > 0` and `ds^2 < 0`
/// (`16384` deep inside the light-cone, smoothly decaying to `0` at the horizon).
/// Returns `0` for acausal (`dt <= 0` or `ds^2 >= 0`) pairs.
pub fn minkowski_gate_q14(dt: i64, spatial_dist_q14: i64, c_speed_q14: i64) -> i16 {
    if dt <= 0 || c_speed_q14 <= 0 {
        return 0;
    }
    let dx_sq = (spatial_dist_q14 as i128) * (spatial_dist_q14 as i128);
    let ct = (c_speed_q14 as i128) * (dt as i128);
    let ct_sq = ct * ct;
    let ds_sq = -ct_sq + dx_sq;
    if ds_sq >= 0 || ct_sq <= 0 {
        return 0;
    }
    // Normalized timelike fraction `(-ds^2) / (c*dt)^2` in Q1.14.
    let causal_margin = ((-ds_sq) * (Q14_ONE_I64 as i128)) / ct_sq;
    causal_margin.clamp(0, Q14_ONE_I64 as i128) as i16
}

/// Resonator factorization output for recovering two bound factors `A ⊗ B ≈ composite`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResonatorMatch {
    pub left_idx: usize,
    pub right_idx: usize,
    pub left_sim_q14: i16,
    pub right_sim_q14: i16,
    pub combined_sim_q14: i16,
    pub iterations: usize,
}

/// Resonator network that factorizes a composite `GhrrVector` (`C ≈ A ⊗ B`)
/// over discrete `left_codebook` and `right_codebook` atom banks using
/// iterative integer projection without floating-point ops.
pub fn resonator_factorize_pair(
    composite: &GhrrVector,
    left_codebook: &[GhrrVector],
    right_codebook: &[GhrrVector],
    max_iters: usize,
) -> Option<ResonatorMatch> {
    if left_codebook.is_empty() || right_codebook.is_empty() || max_iters == 0 {
        return None;
    }

    // Initialize right estimate as normalized superposition of right codebook.
    let mut b_acc = SpinorAccumulator::new();
    for item in right_codebook {
        b_acc.add_unit(item);
    }
    let mut b_hat = b_acc.finalize();

    let mut best_l = 0usize;
    let mut best_r = 0usize;
    let mut best_l_sim = i16::MIN;
    let mut best_r_sim = i16::MIN;
    let mut iters_used = 0usize;

    for iter in 0..max_iters {
        iters_used = iter + 1;
        let prev_l = best_l;
        let prev_r = best_r;

        // 1. Estimate A ≈ C ⊘ B_hat, then project onto left_codebook.
        let a_est = composite.unbind_right(&b_hat);
        let mut a_proj = SpinorAccumulator::new();
        best_l = 0;
        best_l_sim = i16::MIN;
        for (idx, atom) in left_codebook.iter().enumerate() {
            let sim = a_est.similarity_q14(atom);
            if sim > best_l_sim {
                best_l_sim = sim;
                best_l = idx;
            }
            if sim > 0 {
                // Quadratic sharpening `sim^2 >> 14` suppresses cross-talk noise.
                let sharp = ((sim as i32) * (sim as i32)) >> 14;
                a_proj.add_weighted(atom, sharp.max(1));
            }
        }
        let a_hat = if best_l_sim > 0 {
            a_proj.finalize()
        } else {
            left_codebook[best_l]
        };

        // 2. Estimate B ≈ A_hat^* ⊗ C, then project onto right_codebook.
        let b_est = composite.unbind_left(&a_hat);
        let mut b_proj = SpinorAccumulator::new();
        best_r = 0;
        best_r_sim = i16::MIN;
        for (idx, atom) in right_codebook.iter().enumerate() {
            let sim = b_est.similarity_q14(atom);
            if sim > best_r_sim {
                best_r_sim = sim;
                best_r = idx;
            }
            if sim > 0 {
                let sharp = ((sim as i32) * (sim as i32)) >> 14;
                b_proj.add_weighted(atom, sharp.max(1));
            }
        }
        b_hat = if best_r_sim > 0 {
            b_proj.finalize()
        } else {
            right_codebook[best_r]
        };

        if iter > 0
            && best_l == prev_l
            && best_r == prev_r
            && best_l_sim > 12_000
            && best_r_sim > 12_000
        {
            break;
        }
    }

    let reconstructed = left_codebook[best_l].bind(&right_codebook[best_r]);
    let combined_sim_q14 = composite.similarity_q14(&reconstructed);

    Some(ResonatorMatch {
        left_idx: best_l,
        right_idx: best_r,
        left_sim_q14: best_l_sim,
        right_sim_q14: best_r_sim,
        combined_sim_q14,
        iterations: iters_used,
    })
}

#[inline(always)]
fn round_shift14(val: i64) -> i16 {
    let half = 1_i64 << 13;
    let shifted = if val >= 0 {
        (val + half) >> 14
    } else {
        -(((-val) + half) >> 14)
    };
    shifted.clamp(-32_767, 32_767) as i16
}

#[inline]
fn normalize_quat_i64(w: i64, x: i64, y: i64, z: i64) -> (i16, i16, i16, i16) {
    // Downscale huge accumulator values before squaring to prevent i64 overflow.
    let max_abs = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
    if max_abs == 0 {
        return (Q14_ONE, 0, 0, 0);
    }
    let preshift = if max_abs > (1 << 28) {
        (64 - (max_abs as u64).leading_zeros()).saturating_sub(28)
    } else {
        0
    };
    let (ws, xs, ys, zs) = (w >> preshift, x >> preshift, y >> preshift, z >> preshift);
    let norm_sq = (ws as i128) * (ws as i128)
        + (xs as i128) * (xs as i128)
        + (ys as i128) * (ys as i128)
        + (zs as i128) * (zs as i128);
    if norm_sq == 0 {
        return (Q14_ONE, 0, 0, 0);
    }
    let norm = isqrt_u64(norm_sq.min(u64::MAX as i128) as u64) as i64;
    if norm == 0 {
        return (Q14_ONE, 0, 0, 0);
    }
    let div_round = |v: i64| -> i16 {
        let num = v * Q14_ONE_I64;
        let q = if num >= 0 {
            (num + norm / 2) / norm
        } else {
            -(((-num) + norm / 2) / norm)
        };
        q.clamp(-(Q14_ONE_I64), Q14_ONE_I64) as i16
    };
    (div_round(ws), div_round(xs), div_round(ys), div_round(zs))
}

#[inline]
fn dot_raw_scalar(a: &[i16; SPINOR_COMPONENTS], b: &[i16; SPINOR_COMPONENTS]) -> i64 {
    let mut sum = 0_i64;
    for i in 0..SPINOR_COMPONENTS {
        sum += (a[i] as i64) * (b[i] as i64);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_raw_avx2(a: &[i16; SPINOR_COMPONENTS], b: &[i16; SPINOR_COMPONENTS]) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi32_epi64,
        _mm256_extracti128_si256, _mm256_load_si256, _mm256_madd_epi16, _mm256_setzero_si256,
        _mm256_storeu_si256,
    };

    let mut acc_lo = _mm256_setzero_si256();
    let mut acc_hi = _mm256_setzero_si256();
    let mut i = 0usize;

    // 1024 i16s / 16 per AVX2 load = 64 iterations, 64-byte aligned.
    while i < SPINOR_COMPONENTS {
        // SAFETY: `a` and `b` are 64-byte aligned arrays of 1024 `i16` elements (`i + 16 <= 1024`).
        unsafe {
            let va = _mm256_load_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_load_si256(b.as_ptr().add(i).cast::<__m256i>());
            let prod32 = _mm256_madd_epi16(va, vb);
            let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod32));
            let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(prod32));
            acc_lo = _mm256_add_epi64(acc_lo, lo64);
            acc_hi = _mm256_add_epi64(acc_hi, hi64);
        }
        i += 16;
    }

    let total = _mm256_add_epi64(acc_lo, acc_hi);
    let mut lanes = [0_i64; 4];
    // SAFETY: `lanes` is valid writable 32-byte buffer.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), total);
    }
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trig_lut_pythagorean_identity() {
        for a in 0..TRIG_PERIOD as u32 {
            let s = sin_q14(a) as i64;
            let c = cos_q14(a) as i64;
            let mag_sq = s * s + c * c;
            let err = (mag_sq - Q28_ONE_I64).abs();
            // Max quantization error <= 2 * 16384 (~0.00012).
            assert!(err <= 2 * Q14_ONE_I64, "angle {a}: mag_sq={mag_sq}");
        }
        assert_eq!(sin_q14(0), 0);
        assert_eq!(cos_q14(0), Q14_ONE);
        assert_eq!(sin_q14(1024), Q14_ONE);
        assert_eq!(cos_q14(1024), 0);
        assert_eq!(sin_q14(2048), 0);
        assert_eq!(cos_q14(2048), -Q14_ONE);
        assert_eq!(sin_q14(3072), -Q14_ONE);
        assert_eq!(cos_q14(3072), 0);
    }

    #[test]
    fn non_commutative_binding_and_unbinding() {
        let drought = GhrrVector::from_label(b"DROUGHT");
        let wheat = GhrrVector::from_label(b"WHEAT_HARVEST");

        let ab = drought.bind(&wheat);
        let ba = wheat.bind(&drought);

        // Non-commutative: order MUST matter. tricky.
        assert_ne!(ab, ba);
        let cross_sim = ab.similarity_q14(&ba);
        assert!(
            cross_sim < 6_500 && cross_sim > 1_500,
            "unexpected SU(2) cross similarity: {cross_sim}"
        );

        // Exact right/left unbinding.
        let recovered_drought = ab.unbind_right(&wheat);
        let recovered_wheat = ab.unbind_left(&drought);
        assert!(recovered_drought.similarity_q14(&drought) > 16_200);
        assert!(recovered_wheat.similarity_q14(&wheat) > 16_200);
        // Wrong-order unbinding should yield noise.
        assert!(ba.unbind_right(&wheat).similarity_q14(&drought) < 6_500);
    }

    #[test]
    fn scalar_and_avx2_dot_bit_exact() {
        let a = GhrrVector::from_label(b"FRANCE_1914");
        let b = GhrrVector::from_label(b"MOBILIZATION");
        let scalar = dot_raw_scalar(&a.data, &b.data);
        assert_eq!(a.dot_raw(&b), scalar);
        assert_eq!(a.similarity_q14(&a) > 16_300, true);
    }

    #[test]
    fn minkowski_lightcone_gating() {
        assert!(minkowski_interval_sq(10, 25, 1) < 0);
        assert_eq!(minkowski_interval_sq(5, 25, 1), 0);
        assert!(minkowski_interval_sq(2, 25, 1) > 0);

        // Acausal (dt <= 0 or outside cone) returns 0.
        assert_eq!(minkowski_gate_q14(0, 0, Q14_ONE_I64), 0);
        assert_eq!(minkowski_gate_q14(-3, 0, Q14_ONE_I64), 0);
        assert_eq!(minkowski_gate_q14(1, Q14_ONE_I64 * 2, Q14_ONE_I64), 0);

        // Deep inside past light-cone approaches full Q1.14 coupling.
        let deep = minkowski_gate_q14(100, Q14_ONE_I64, Q14_ONE_I64);
        assert!(deep > 16_000, "deep lightcone={deep}");
    }

    #[test]
    fn resonator_factorizes_bound_pair() {
        let mut causes = Vec::new();
        let mut effects = Vec::new();
        for i in 0..16_u64 {
            causes.push(GhrrVector::from_seed_u64(0x1000 + i));
            effects.push(GhrrVector::from_seed_u64(0x2000 + i));
        }

        let target_c = 5;
        let target_e = 11;
        let composite = causes[target_c].bind(&effects[target_e]);

        let m = resonator_factorize_pair(&composite, &causes, &effects, 12)
            .expect("resonator should converge");
        assert_eq!(m.left_idx, target_c);
        assert_eq!(m.right_idx, target_e);
        assert!(m.combined_sim_q14 > 16_200, "sim={}", m.combined_sim_q14);
    }
}
