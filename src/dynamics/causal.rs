//! THE RADIANT (`0.1.0` — Prime Radiant) — Dynamics: Transfer Entropy (`BTE-P2`), Pearl `do(Damper)` & Bifurcation
//!
//! Pure-integer (`Q1.14` / `Q1.28` / `i128`, zero runtime float, symmetric rounding everywhere)
//! causal and structural diagnostics operating on the 8-axis phase state (`[dst][src]` matrix law)
//! and the 80-variable / 353-edge canonical civilizational mechanism graph:
//!
//! 1. **Eq. 14 (`BTE-P2` + Directional Irreversibility)**:
//!    - 2-bin median-symbolized Effective Transfer Entropy accumulated in `i128` (`Q1.28` exact
//!      `log2` table with `< 2e-9` bit error) BEFORE symmetric division by transition count `m`.
//!    - Debiased by `max(active conditional Miller-Madow bias, mean over 6 prime circular shifts
//!      {3, 5, 7, 11, 13, 17})` to suppress finite-sample and AR(1)-autocorrelation false positives.
//!    - Lightweight pairwise directional irreversibility `|ETE[dst][src] - ETE[src][dst]|`
//!      (Kooloth et al., *Commun. Earth Environ.* 7:250, Feb. 2026) and net causal outflow per axis.
//!
//! 2. **Eq. 16 (Pearl `do(Damper)` + Subcritical Szegedy Cascade Walk)**:
//!    - Operates on the 80-node / 353-edge graph in `RadiantSeed`, actively consuming
//!      `seed.genome.szegedy_coin_bias_q14` as a conservative lazy-coin retention parameter.
//!    - By Perron-Frobenius on the positive lag-weighted subgraph (`rho(M+_80) = 1.84107`),
//!      coupling `prop_scale = (1 - retain) * (0.85 / 1.85)` guarantees strict subcriticality
//!      (`rho_op <= 0.977 < 1.0`) across the entire admissible domain of `szegedy_coin_bias_q14`.
//!    - Counterfactual interventions are evaluated in Pearl's mutilated graph `G_{\bar{D}}` under
//!      an L2-conservative intervention budget `a_d = sqrt(S_med / S_d)` and quadratic Hawkes-stress
//!      energy weighting.
//!
//! 3. **Eq. 19 (Unified Algebraic Bifurcation Certificate)**:
//!    - Delegates directly to Brick 0 `linalg::faddeev_leverrier_8x8_q14` on `H = I - A_eff`.
//!    - Tracks real saddle-node loss of stability (`det_q14 <= 0 || !descartes_all_positive`) and
//!      classical Newton inequalities / cubic Sylvester discriminant violations
//!      (`newton_sylvester_violations > 0`) certifying complex-conjugate eigenvalue pairs (Hopf /
//!      rotational oscillatory precursors).

use crate::dynamics::hawkes::{CSD_WINDOW, HawkesStepOutput};
use crate::math::fixed::{LN2_Q14, Q14_ONE, isqrt_u128, log2_u64_q14, round_shift14_i64};
use crate::math::linalg::faddeev_leverrier_8x8_q14;
use crate::ontology::mechanisms::NUM_CANONICAL_VARS;
use crate::ontology::taxonomy::{FieldId, NUM_FIELDS};
use crate::seed::RadiantSeed;

/// Minimum time-series length required for `BTE-P2` effective transfer entropy.
pub const BTE_MIN_WINDOW: usize = 8;

/// Maximum time-series length processed on stack for `BTE-P2` symbolization.
pub const BTE_MAX_WINDOW: usize = 64;

/// Minimum fast-scale innovation window before BTE-P2 participates in multi-operator gating
/// (controls extreme-value null tail across all 56 directed pairs).
pub const BTE_FAST_VOTE_MIN_WINDOW: usize = 32;

/// Default number of discrete steps in the subcritical Szegedy cascade walk.
pub const SZEGEDY_WALK_STEPS: usize = 6;

/// Minimum local coin retention (`0.5500` in `Q1.14`) at `szegedy_coin_bias_q14 = 0`.
pub const SZEGEDY_RETAIN_MIN_Q14: i32 = 9_011;

/// Span of local coin retention (`0.3000` in `Q1.14`), mapping `[0, Q14_ONE]` to `[0.55, 0.85]`
/// (`0.7000` = `11_469` at Gen-0 `szegedy_coin_bias_q14 = 8_192`).
pub const SZEGEDY_RETAIN_SPAN_Q14: i32 = 4_915;

/// Subcritical propagation budget ratio `eta / rho_bound = 0.85 / 1.85 = 0.45947` in `Q1.14`.
///
/// Verified against the exact positive lag-weighted 80-node / 353-edge spectral radius
/// `rho(M+_80) = 1.84107`, ensuring `rho(retain * I + prop * M+_80) <= 0.977 < 1.0` for all
/// `szegedy_coin_bias_q14 in [0, Q14_ONE]`.
pub const SZEGEDY_ETA_OVER_RHO_Q14: i32 = 7_528;

/// Per-step damper attenuation factor (`0.5000` in `Q1.14`) during Pearl `do(D = a_d)` rollouts,
/// preventing step-1 floor clipping so competing dampers preserve strict differential ranking.
pub const PEARL_DAMPER_STEP_SCALE_Q14: i32 = 8_192;

/// Amplitude saturation ceiling (`2.0` in `Q1.14`) for Szegedy cascade nodes.
pub const SZEGEDY_AMP_CAP_Q14: i32 = 2 * Q14_ONE;

/// Minimum baseline cascade energy (`Q1.14`) required before surfacing Pearl damper rankings.
pub const PEARL_MIN_BASE_ENERGY_Q14: i32 = 512;

/// Six coprime circular shifts used for Marschinski-Kantz surrogate debiasing in `BTE-P2`.
const BTE_PRIME_SHIFTS: [usize; 6] = [3, 5, 7, 11, 13, 17];

/// Exact `round(log2(k) * 2^28)` lookup table for `k in 0..=64` (max error `< 1.65e-9` bits).
const LOG2_INT_Q28: [i64; 65] = [
    0,
    0,
    268_435_456,
    425_460_132,
    536_870_912,
    623_287_827,
    693_895_588,
    753_593_599,
    805_306_368,
    850_920_263,
    891_723_283,
    928_634_104,
    962_331_044,
    993_329_223,
    1_022_029_055,
    1_048_747_959,
    1_073_741_824,
    1_097_219_952,
    1_119_355_719,
    1_140_294_359,
    1_160_158_739,
    1_179_053_730,
    1_197_069_560,
    1_214_284_416,
    1_230_766_500,
    1_246_575_654,
    1_261_764_679,
    1_276_380_395,
    1_290_464_511,
    1_304_054_344,
    1_317_183_415,
    1_329_881_946,
    1_342_177_280,
    1_354_094_236,
    1_365_655_408,
    1_376_881_426,
    1_387_791_175,
    1_398_401_990,
    1_408_729_815,
    1_418_789_355,
    1_428_594_195,
    1_438_156_915,
    1_447_489_186,
    1_456_601_854,
    1_465_505_016,
    1_474_208_090,
    1_482_719_872,
    1_491_048_591,
    1_499_201_956,
    1_507_187_197,
    1_515_011_110,
    1_522_680_083,
    1_530_200_135,
    1_537_576_939,
    1_544_815_851,
    1_551_921_931,
    1_558_899_967,
    1_565_754_491,
    1_572_489_800,
    1_579_109_969,
    1_585_618_871,
    1_592_020_182,
    1_598_317_402,
    1_604_513_862,
    1_610_612_736,
];

/// Exact round-half-away-from-zero division for `i128` with positive denominator `den > 0`.
#[inline]
const fn div_round_i128(num: i128, den: i128) -> i128 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

#[inline]
fn log2_count_q28(count: usize) -> i128 {
    if count < LOG2_INT_Q28.len() {
        LOG2_INT_Q28[count] as i128
    } else {
        ((log2_u64_q14(count as u64) as i64) << 14) as i128
    }
}

// =========================================================================
// 1. EQ. 14 — EFFECTIVE TRANSFER ENTROPY (BTE-P2) & DIRECTIONAL IRREVERSIBILITY
// =========================================================================

/// Pairwise 8-axis causal information flow and directional irreversibility snapshot.
///
/// Follows the strict `[dst][src]` matrix orientation law: `te_matrix_q14[dst][src]` stores
/// `ETE(src -> dst)` in `Q1.14` bits (`0..=Q14_ONE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CausalFlowSnapshot {
    /// Effective window length used (`0` when fewer than `BTE_MIN_WINDOW` samples are available).
    pub window_len: u8,
    /// `[dst][src]` Effective Transfer Entropy matrix (`Q1.14` bits, diagonal `0`).
    pub te_matrix_q14: [[i16; NUM_FIELDS]; NUM_FIELDS],
    /// Net directional outflow per axis: `sum_{d != f} (TE[d][f] - TE[f][d])` (`Q1.14` bits).
    /// Positive values identify causal sources/epicenters; negative values identify sinks.
    pub net_outflow_q14: [i32; NUM_FIELDS],
    /// Mean off-diagonal Effective Transfer Entropy across all 56 directed pairs (`Q1.14` bits).
    pub mean_te_q14: i16,
    /// Maximum directed Effective Transfer Entropy across all 56 pairs (`Q1.14` bits).
    pub max_te_q14: i16,
    /// Mean pairwise directional irreversibility across the 28 unordered pairs (`Q1.14` bits):
    /// `mean_{i < j} |TE[i][j] - TE[j][i]|` (Kooloth et al., *Commun. Earth Environ.* 7:250, 2026).
    pub mean_irreversibility_q14: i16,
    /// Peak pairwise directional irreversibility `max_{i < j} |TE[i][j] - TE[j][i]|` (`Q1.14` bits).
    pub max_irreversibility_q14: i16,
    /// Source axis index (`0..8`) of the peak directed transfer pair.
    pub dominant_src: u8,
    /// Destination axis index (`0..8`) of the peak directed transfer pair.
    pub dominant_dst: u8,
    /// `true` when computed on the decoupled fast-timescale (15-min) exogenous innovation ring
    /// rather than the macro 1-week Hawkes residual history.
    pub is_fast_scale: bool,
}

/// Median-splits a time series into `{0, 1}` symbols on the stack.
///
/// Returns `false` if the series is constant (zero information content).
fn symbolize_2bin_stack(series: &[i32], out: &mut [u8; BTE_MAX_WINDOW]) -> bool {
    let n = series.len();
    if n < BTE_MIN_WINDOW || n > BTE_MAX_WINDOW {
        return false;
    }
    let mut sorted = [0i32; BTE_MAX_WINDOW];
    let mut mn = i32::MAX;
    let mut mx = i32::MIN;
    for i in 0..n {
        let v = series[i];
        sorted[i] = v;
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    if mn == mx {
        return false;
    }
    sorted[..n].sort_unstable();
    let med = sorted[n / 2];
    let has_strictly_above = mx > med;
    for i in 0..n {
        out[i] = if has_strictly_above {
            (series[i] > med) as u8
        } else {
            (series[i] >= med) as u8
        };
    }
    true
}

/// Computes plug-in 2-bin Transfer Entropy `TE(src -> dst)` and active conditional Miller-Madow
/// finite-sample bias in `Q1.14` bits, using full `i128` accumulation in `Q1.28` before dividing
/// by the transition count `m = n - 1`.
fn te_2bin_plugin_q14(sx: &[u8], sy: &[u8], shift: usize) -> (i32, i32) {
    let n = sx.len();
    if n < BTE_MIN_WINDOW || sy.len() != n {
        return (0, 0);
    }
    let m = n - 1;
    let mut c3 = [0usize; 8];
    let mut c_ij = [0usize; 4];
    let mut c_jk = [0usize; 4];
    let mut c_j = [0usize; 2];

    for t in 0..m {
        let i = (sy[t + 1] & 1) as usize;
        let j = (sy[t] & 1) as usize;
        let k = (sx[(t + shift) % n] & 1) as usize;
        c3[(i << 2) | (j << 1) | k] += 1;
        c_ij[(i << 1) | j] += 1;
        c_jk[(j << 1) | k] += 1;
        c_j[j] += 1;
    }

    let mut acc_q28: i128 = 0;
    for i in 0..2usize {
        for j in 0..2usize {
            let log_cj = if c_j[j] > 0 {
                log2_count_q28(c_j[j])
            } else {
                continue;
            };
            let log_cij = if c_ij[(i << 1) | j] > 0 {
                log2_count_q28(c_ij[(i << 1) | j])
            } else {
                continue;
            };
            for k in 0..2usize {
                let c = c3[(i << 2) | (j << 1) | k];
                if c > 0 {
                    let term =
                        log2_count_q28(c) + log_cj - log_cij - log2_count_q28(c_jk[(j << 1) | k]);
                    acc_q28 += (c as i128) * term;
                }
            }
        }
    }

    let te_q14 = if acc_q28 > 0 {
        let mean_q28 = div_round_i128(acc_q28, m as i128);
        div_round_i128(mean_q28, Q14_ONE as i128).clamp(0, Q14_ONE as i128) as i32
    } else {
        0
    };

    // Active conditional degrees of freedom: sum_j max(0, r_j - 1) * max(0, cx_j - 1).
    let mut dof: i128 = 0;
    for j in 0..2usize {
        if c_j[j] == 0 {
            continue;
        }
        let r_j = (c_ij[j] > 0) as i128 + (c_ij[2 | j] > 0) as i128;
        let cx_j = (c_jk[j << 1] > 0) as i128 + (c_jk[(j << 1) | 1] > 0) as i128;
        if r_j > 1 && cx_j > 1 {
            dof += (r_j - 1) * (cx_j - 1);
        }
    }

    let mm_bias_q14 = if dof > 0 {
        let num = dof * (Q14_ONE as i128) * (Q14_ONE as i128);
        let den = 2 * (m as i128) * (LN2_Q14 as i128);
        div_round_i128(num, den).clamp(0, Q14_ONE as i128) as i32
    } else {
        0
    };

    (te_q14, mm_bias_q14)
}

/// Computes `BTE-P2` Effective Transfer Entropy `ETE(src -> dst)` in `Q1.14` bits (`0..=Q14_ONE`).
///
/// Debiases raw 2-bin Transfer Entropy against `max(active conditional Miller-Madow, mean over
/// 6 prime circular shifts {3, 5, 7, 11, 13, 17})`.
pub fn compute_transfer_entropy_q14(src: &[i32], dst: &[i32]) -> i16 {
    let n = src.len().min(dst.len()).min(BTE_MAX_WINDOW);
    if n < BTE_MIN_WINDOW {
        return 0;
    }
    let mut sx = [0u8; BTE_MAX_WINDOW];
    let mut sy = [0u8; BTE_MAX_WINDOW];
    if !symbolize_2bin_stack(&src[..n], &mut sx) || !symbolize_2bin_stack(&dst[..n], &mut sy) {
        return 0;
    }

    let (raw, mm_bias) = te_2bin_plugin_q14(&sx[..n], &sy[..n], 0);
    if raw <= 0 {
        return 0;
    }

    let mut surr_sum: i128 = 0;
    let mut surr_cnt: i128 = 0;
    for &p in &BTE_PRIME_SHIFTS {
        let sh = p % n;
        if sh <= 1 || sh == n - 1 {
            continue;
        }
        surr_sum += te_2bin_plugin_q14(&sx[..n], &sy[..n], sh).0 as i128;
        surr_cnt += 1;
    }
    let surr_mean = if surr_cnt > 0 {
        div_round_i128(surr_sum, surr_cnt) as i32
    } else {
        0
    };
    let null_est = mm_bias.max(surr_mean);
    (raw - null_est).clamp(0, Q14_ONE) as i16
}

/// Computes the full `8x8` `[dst][src]` `BTE-P2` matrix and Kooloth (2026) directional
/// irreversibility diagnostics over `history_len` chronologically ordered samples per axis.
pub fn compute_causal_flow_8x8(
    series_q14: &[[i32; CSD_WINDOW]; NUM_FIELDS],
    history_len: usize,
) -> CausalFlowSnapshot {
    let n = history_len.min(CSD_WINDOW);
    let slices: [&[i32]; NUM_FIELDS] = [
        &series_q14[0][..n],
        &series_q14[1][..n],
        &series_q14[2][..n],
        &series_q14[3][..n],
        &series_q14[4][..n],
        &series_q14[5][..n],
        &series_q14[6][..n],
        &series_q14[7][..n],
    ];
    compute_causal_flow_8x8_slices(&slices, n, false)
}

/// Computes pairwise 8-axis Effective Transfer Entropy (`BTE-P2`) and Kooloth (2026)
/// directional irreversibility over slices up to `BTE_MAX_WINDOW` (`64`) samples.
pub fn compute_causal_flow_8x8_slices(
    series_q14: &[&[i32]; NUM_FIELDS],
    history_len: usize,
    is_fast_scale: bool,
) -> CausalFlowSnapshot {
    let mut n = history_len.min(BTE_MAX_WINDOW);
    for s in series_q14 {
        n = n.min(s.len());
    }
    if n < BTE_MIN_WINDOW {
        return CausalFlowSnapshot {
            is_fast_scale,
            ..CausalFlowSnapshot::default()
        };
    }

    let mut sym = [[0u8; BTE_MAX_WINDOW]; NUM_FIELDS];
    let mut valid = [false; NUM_FIELDS];
    for f in 0..NUM_FIELDS {
        valid[f] = symbolize_2bin_stack(&series_q14[f][..n], &mut sym[f]);
    }

    let mut te = [[0i16; NUM_FIELDS]; NUM_FIELDS];
    let mut te_sum: i128 = 0;
    let mut max_te: i16 = 0;
    let mut dom_src: u8 = 0;
    let mut dom_dst: u8 = 0;

    for dst in 0..NUM_FIELDS {
        if !valid[dst] {
            continue;
        }
        for src in 0..NUM_FIELDS {
            if src == dst || !valid[src] {
                continue;
            }
            let (raw, mm_bias) = te_2bin_plugin_q14(&sym[src][..n], &sym[dst][..n], 0);
            let ete = if raw <= 0 {
                0i16
            } else {
                let mut surr_sum: i128 = 0;
                let mut surr_cnt: i128 = 0;
                for &p in &BTE_PRIME_SHIFTS {
                    let sh = p % n;
                    if sh <= 1 || sh == n - 1 {
                        continue;
                    }
                    surr_sum += te_2bin_plugin_q14(&sym[src][..n], &sym[dst][..n], sh).0 as i128;
                    surr_cnt += 1;
                }
                let surr_mean = if surr_cnt > 0 {
                    div_round_i128(surr_sum, surr_cnt) as i32
                } else {
                    0
                };
                (raw - mm_bias.max(surr_mean)).clamp(0, Q14_ONE) as i16
            };

            te[dst][src] = ete;
            te_sum += ete as i128;
            if ete > max_te {
                max_te = ete;
                dom_src = src as u8;
                dom_dst = dst as u8;
            }
        }
    }

    let mut net_outflow = [0i32; NUM_FIELDS];
    let mut irrev_sum: i128 = 0;
    let mut max_irrev: i16 = 0;
    for i in 0..NUM_FIELDS {
        for j in (i + 1)..NUM_FIELDS {
            let te_ij = te[i][j] as i32; // j -> i
            let te_ji = te[j][i] as i32; // i -> j
            let diff = te_ji - te_ij;
            net_outflow[i] += diff;
            net_outflow[j] -= diff;
            let abs_diff = diff.abs().min(Q14_ONE) as i16;
            irrev_sum += abs_diff as i128;
            if abs_diff > max_irrev {
                max_irrev = abs_diff;
            }
        }
    }

    let directed_pairs = (NUM_FIELDS * (NUM_FIELDS - 1)) as i128; // 56
    let unordered_pairs = (NUM_FIELDS * (NUM_FIELDS - 1) / 2) as i128; // 28

    CausalFlowSnapshot {
        window_len: n as u8,
        te_matrix_q14: te,
        net_outflow_q14: net_outflow,
        mean_te_q14: div_round_i128(te_sum, directed_pairs).clamp(0, Q14_ONE as i128) as i16,
        max_te_q14: max_te,
        mean_irreversibility_q14: div_round_i128(irrev_sum, unordered_pairs)
            .clamp(0, Q14_ONE as i128) as i16,
        max_irreversibility_q14: max_irrev,
        dominant_src: dom_src,
        dominant_dst: dom_dst,
        is_fast_scale,
    }
}

/// Computes the 8-axis `BTE-P2` causal flow directly from OLS-detrended Hawkes residuals.
///
/// Operating on `step.detrended_residuals_q14` eliminates spurious transfer entropy caused by
/// shared linear secular ramps while preserving true lagged causal coupling.
#[inline]
pub fn compute_causal_flow_from_hawkes(step: &HawkesStepOutput) -> CausalFlowSnapshot {
    compute_causal_flow_8x8(&step.detrended_residuals_q14, step.history_len)
}

// =========================================================================
// 2. EQ. 16 — PEARL `do(Damper)` & SUBCRITICAL SZEGEDY CASCADE WALK
// =========================================================================

/// Ranked counterfactual policy/structural damper intervention under Pearl's `do(D = a_d)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DamperIntervention {
    /// Canonical node ID (`0..80`) in `RadiantSeed::nodes`.
    pub damper_var_id: u16,
    /// Human-readable canonical variable title from the seed string pool.
    pub damper_title: String,
    /// Primary phase axis of the damper.
    pub field: FieldId,
    /// L2-conservative intervention amplitude `a_d = sqrt(S_med / S_d)` in `Q1.14`.
    pub budget_amp_q14: i32,
    /// Baseline stress-weighted non-damper cascade energy without intervention (`Q1.14`).
    pub baseline_energy_q14: i32,
    /// Post-intervention stress-weighted non-damper cascade energy under `do(D = a_d)` (`Q1.14`).
    pub mitigated_energy_q14: i32,
    /// Absolute energy reduction `baseline - mitigated` (`Q1.14`, strictly positive).
    pub mitigation_delta_q14: i32,
    /// Relative energy reduction `(baseline - mitigated) / baseline` in `Q1.14` (`0..=Q14_ONE`).
    pub mitigation_ratio_q14: i16,
}

/// Derives the `(retain_q14, prop_scale_q14)` pair of the Szegedy cascade operator from
/// `seed.genome.szegedy_coin_bias_q14`.
///
/// Guarantees strict subcriticality `rho(retain * I + prop_scale * M+_80) < 1` across the entire
/// `[0, Q14_ONE]` interval by coupling propagation budget proportionally to `(1 - retain)`.
#[inline]
pub const fn szegedy_coin_params_q14(coin_bias_q14: i16) -> (i32, i32) {
    let clamped = if coin_bias_q14 < 0 {
        0
    } else if (coin_bias_q14 as i32) > Q14_ONE {
        Q14_ONE
    } else {
        coin_bias_q14 as i32
    };
    let retain_q14 = SZEGEDY_RETAIN_MIN_Q14
        + round_shift14_i64((clamped as i64) * (SZEGEDY_RETAIN_SPAN_Q14 as i64));
    let prop_scale_q14 =
        round_shift14_i64(((Q14_ONE - retain_q14) as i64) * (SZEGEDY_ETA_OVER_RHO_Q14 as i64));
    (retain_q14, prop_scale_q14)
}

/// Physical lag-bucket attenuation applied to directed mechanistic edges:
/// `0 (weeks) -> 1.00`, `1 (quarters) -> 0.75`, `2 (years) -> 0.50`, `3 (decades) -> 0.25`.
#[inline]
pub const fn szegedy_edge_lag_gain_q14(weight_q14: i16, lag_bucket: u8) -> i32 {
    const LAG_MULT_Q14: [i64; 4] = [16_384, 12_288, 8_192, 4_096];
    let w = if weight_q14 > 0 { weight_q14 as i64 } else { 0 };
    round_shift14_i64(w * LAG_MULT_Q14[(lag_bucket & 3) as usize])
}

/// Projects an 8-axis Hawkes state (`excitation_q14`, `stress_q14`) onto the 80 canonical
/// variables, exciting non-damper nodes on their primary axis and zeroing damper nodes so the
/// resulting vector can be fed directly into `evaluate_pearl_do_dampers_weighted`.
pub fn project_field_state_to_var_amplitudes(
    seed: &RadiantSeed,
    excitation_q14: &[i32; NUM_FIELDS],
    stress_q14: &[i16; NUM_FIELDS],
) -> [i32; NUM_CANONICAL_VARS] {
    let mut amps = [0i32; NUM_CANONICAL_VARS];
    let n_vars = NUM_CANONICAL_VARS.min(seed.nodes.len());
    for i in 0..n_vars {
        let node = &seed.nodes[i];
        if node.is_damper {
            continue;
        }
        let f = node.primary.index();
        let exc = excitation_q14[f].max(0) as i64;
        let stress = (stress_q14[f] as i64).max(0);
        // Combine positive excitation with 0.5 * buffer-erosion stress, symmetrically rounded.
        let combined = exc + round_shift14_i64(stress * (Q14_ONE as i64 / 2)) as i64;
        amps[i] = combined.clamp(0, SZEGEDY_AMP_CAP_Q14 as i64) as i32;
    }
    amps
}

/// Runs a subcritical damped Szegedy cascade walk on the 80-node / 353-edge seed graph.
///
/// Actively consumes `seed.genome.szegedy_coin_bias_q14`. When `forced_damper` is `Some((id, a))`,
/// clamps that damper node to at least `a` at every step while allowing endogenous dampers to react.
pub fn szegedy_cascade_walk(
    seed: &RadiantSeed,
    initial_amp: &[i32; NUM_CANONICAL_VARS],
    steps: usize,
    forced_damper: Option<(usize, i32)>,
) -> [i32; NUM_CANONICAL_VARS] {
    szegedy_cascade_walk_impl(seed, initial_amp, steps, forced_damper, false)
}

fn szegedy_cascade_walk_impl(
    seed: &RadiantSeed,
    initial_amp: &[i32; NUM_CANONICAL_VARS],
    steps: usize,
    forced_damper: Option<(usize, i32)>,
    mute_auto_dampers: bool,
) -> [i32; NUM_CANONICAL_VARS] {
    let (retain_q14, prop_scale_q14) = szegedy_coin_params_q14(seed.genome.szegedy_coin_bias_q14);
    let n_vars = NUM_CANONICAL_VARS.min(seed.nodes.len());
    let mut cur = *initial_amp;

    if mute_auto_dampers {
        for i in 0..n_vars {
            if seed.nodes[i].is_damper {
                cur[i] = 0;
            }
        }
    }
    if let Some((did, amp)) = forced_damper {
        if did < n_vars {
            let clamped = amp.clamp(0, SZEGEDY_AMP_CAP_Q14);
            cur[did] = if mute_auto_dampers {
                clamped
            } else {
                cur[did].max(clamped)
            };
        }
    }

    for _ in 0..steps {
        let mut next = [0i32; NUM_CANONICAL_VARS];
        for i in 0..NUM_CANONICAL_VARS {
            next[i] = round_shift14_i64((cur[i] as i64) * (retain_q14 as i64));
        }

        for edge in &seed.edges {
            let src = edge.src as usize;
            let dst = edge.dst as usize;
            if src >= n_vars || dst >= n_vars || cur[src] <= 64 {
                continue;
            }
            // In Pearl's mutilated graph G_{\bar{D}}, cut all incoming edges to dampers so
            // spontaneous auto-damping cannot mask the marginal causal effect of do(D = a_d).
            if mute_auto_dampers && seed.nodes[dst].is_damper {
                continue;
            }
            let src_is_damper = seed.nodes[src].is_damper;
            let flow = if src_is_damper && edge.polarity < 0 {
                let gain = if mute_auto_dampers {
                    (edge.weight_q14 as i32).max(0) as i64
                } else {
                    szegedy_edge_lag_gain_q14(edge.weight_q14, edge.lag_bucket) as i64
                };
                let raw = round_shift14_i64((cur[src] as i64) * gain) as i64;
                if mute_auto_dampers {
                    round_shift14_i64(raw * (PEARL_DAMPER_STEP_SCALE_Q14 as i64))
                } else {
                    raw as i32
                }
            } else {
                let lag_gain = szegedy_edge_lag_gain_q14(edge.weight_q14, edge.lag_bucket) as i64;
                let raw = round_shift14_i64((cur[src] as i64) * lag_gain) as i64;
                round_shift14_i64(raw * (prop_scale_q14 as i64))
            };

            if edge.polarity >= 0 {
                next[dst] = next[dst].saturating_add(flow);
            } else {
                next[dst] = next[dst].saturating_sub(flow);
            }
        }

        for v in &mut next {
            *v = (*v).clamp(0, SZEGEDY_AMP_CAP_Q14);
        }
        if let Some((did, amp)) = forced_damper {
            if did < n_vars {
                let clamped = amp.clamp(0, SZEGEDY_AMP_CAP_Q14);
                next[did] = if mute_auto_dampers {
                    clamped
                } else {
                    next[did].max(clamped)
                };
            }
        }
        cur = next;
    }

    cur
}

/// Computes quadratic Hawkes-stress-weighted energy over all non-damper variables using a single
/// exact `i128` symmetric shift at the end to prevent per-node rounding drift.
fn weighted_non_damper_energy_q14(
    seed: &RadiantSeed,
    amps: &[i32; NUM_CANONICAL_VARS],
    current_amp: &[i32; NUM_CANONICAL_VARS],
    field_stress_q14: &[i16; NUM_FIELDS],
) -> i32 {
    let mut sum: i128 = 0;
    let n_vars = NUM_CANONICAL_VARS.min(seed.nodes.len());
    for i in 0..n_vars {
        let a = amps[i];
        if !seed.nodes[i].is_damper && a > 0 {
            let sf = (field_stress_q14[seed.nodes[i].primary.index()] as i64).max(0);
            let sf_sq_q14 = round_shift14_i64(sf * sf) as i64;
            let stress_quad_q14 = 4_i64 * sf_sq_q14;
            let w_node = (Q14_ONE as i64 / 2) + stress_quad_q14 + (current_amp[i].max(0) as i64);
            sum += (a as i128) * (w_node as i128);
        }
    }
    div_round_i128(sum, Q14_ONE as i128).clamp(0, i32::MAX as i128) as i32
}

/// Evaluates counterfactual Pearl `do(Damper = a_d)` interventions without field stress weighting.
#[inline]
pub fn evaluate_pearl_do_dampers(
    seed: &RadiantSeed,
    current_amp: &[i32; NUM_CANONICAL_VARS],
    top_k: usize,
) -> Vec<DamperIntervention> {
    evaluate_pearl_do_dampers_weighted(seed, current_amp, &[0i16; NUM_FIELDS], top_k)
}

/// Evaluates and ranks counterfactual Pearl `do(Damper = a_d)` interventions in the mutilated graph
/// `G_{\bar{D}}` with L2-conservative budget `a_d = sqrt(S_med / S_d)` and quadratic Hawkes-stress
/// energy weighting.
pub fn evaluate_pearl_do_dampers_weighted(
    seed: &RadiantSeed,
    current_amp: &[i32; NUM_CANONICAL_VARS],
    field_stress_q14: &[i16; NUM_FIELDS],
    top_k: usize,
) -> Vec<DamperIntervention> {
    if top_k == 0 {
        return Vec::new();
    }
    let n_vars = NUM_CANONICAL_VARS.min(seed.nodes.len());
    let base_state = szegedy_cascade_walk_impl(seed, current_amp, SZEGEDY_WALK_STEPS, None, true);
    let base_energy =
        weighted_non_damper_energy_q14(seed, &base_state, current_amp, field_stress_q14);
    if base_energy < PEARL_MIN_BASE_ENERGY_Q14 {
        return Vec::new();
    }

    // Outgoing negative damper strength S_d strictly onto non-damper targets.
    let mut s_neg = [0i64; NUM_CANONICAL_VARS];
    for edge in &seed.edges {
        let src = edge.src as usize;
        let dst = edge.dst as usize;
        if edge.polarity < 0
            && src < n_vars
            && dst < n_vars
            && seed.nodes[src].is_damper
            && !seed.nodes[dst].is_damper
        {
            s_neg[src] += (edge.weight_q14 as i64).max(0);
        }
    }

    let mut active_sums = [0i64; NUM_CANONICAL_VARS];
    let mut n_dampers = 0usize;
    for idx in 0..n_vars {
        if seed.nodes[idx].is_damper && s_neg[idx] > 0 {
            active_sums[n_dampers] = s_neg[idx];
            n_dampers += 1;
        }
    }
    if n_dampers == 0 {
        return Vec::new();
    }
    active_sums[..n_dampers].sort_unstable();
    let s_med = active_sums[n_dampers / 2].max(4_096) as u128;

    let mut ranked = Vec::with_capacity(n_dampers);
    for idx in 0..n_vars {
        if !seed.nodes[idx].is_damper || s_neg[idx] == 0 {
            continue;
        }
        let sd = s_neg[idx].max(4_096) as u128;
        // L2-conservative budget in Q1.14: sqrt((S_med / S_d) * 2^28) = round(Q14 * sqrt(S_med/S_d)).
        let ratio_q28 = ((s_med << 28) + sd / 2) / sd;
        let amp_d = isqrt_u128(ratio_q28).min(SZEGEDY_AMP_CAP_Q14 as u128) as i32;

        let mit_state = szegedy_cascade_walk_impl(
            seed,
            current_amp,
            SZEGEDY_WALK_STEPS,
            Some((idx, amp_d)),
            true,
        );
        let mit_energy =
            weighted_non_damper_energy_q14(seed, &mit_state, current_amp, field_stress_q14);

        if base_energy > mit_energy {
            let delta = base_energy - mit_energy;
            let ratio_q14 = div_round_i128((delta as i128) * (Q14_ONE as i128), base_energy as i128)
                .clamp(0, Q14_ONE as i128) as i16;
            ranked.push(DamperIntervention {
                damper_var_id: idx as u16,
                damper_title: seed.node_title(idx).unwrap_or("Damper").to_string(),
                field: seed.nodes[idx].primary,
                budget_amp_q14: amp_d,
                baseline_energy_q14: base_energy,
                mitigated_energy_q14: mit_energy,
                mitigation_delta_q14: delta,
                mitigation_ratio_q14: ratio_q14,
            });
        }
    }

    ranked.sort_by(|a, b| {
        b.mitigation_delta_q14
            .cmp(&a.mitigation_delta_q14)
            .then_with(|| a.damper_var_id.cmp(&b.damper_var_id))
    });
    ranked.truncate(top_k);
    ranked
}

// =========================================================================
// 3. EQ. 19 — ALGEBRAIC BIFURCATION CERTIFICATE (UNIFIED ON BRICK 0 LINALG)
// =========================================================================

/// Exact integer algebraic bifurcation certificate for the Hawkes stability matrix `H = I - A_eff`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BifurcationCertificate {
    /// Exact determinant `det(I - A_eff)` in `Q1.14` (crosses `<= 0` at real saddle-node onset).
    pub det_q14: i32,
    /// `true` iff all elementary symmetric coefficients `e_1..e_8` of `H = I - A_eff` are strictly
    /// positive (necessary Descartes stability condition for real positive eigenvalues).
    pub descartes_all_positive: bool,
    /// Count of classical Newton inequality (`a_k^2 >= a_{k-1} a_{k+1}`) and cubic Sylvester
    /// discriminant (`D_3 >= 0`) violations on the normalized characteristic polynomial of `H`.
    /// Non-zero counts certify complex-conjugate eigenvalue pairs (oscillatory / Hopf coupling).
    pub newton_sylvester_violations: u8,
    /// Real saddle-node bifurcation indicator: `det_q14 <= 0 || !descartes_all_positive`.
    pub saddle_node_crossed: bool,
    /// Complex-eigenvalue / oscillatory Hopf precursor indicator: `newton_sylvester_violations > 0`.
    pub hopf_complex_precursor: bool,
    /// Direct Perron-Frobenius spectral margin `Q14_ONE - rho_eff_q14` (`> 0` subcritical).
    pub spectral_margin_q14: i32,
}

/// Computes the Eq. 19 algebraic bifurcation certificate for `H = I - A_eff` via Brick 0's
/// `linalg::faddeev_leverrier_8x8_q14`.
pub fn compute_bifurcation_certificate(
    a_eff_q14: &[[i32; NUM_FIELDS]; NUM_FIELDS],
    rho_eff_q14: i32,
) -> BifurcationCertificate {
    let mut h_q14 = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    for dst in 0..NUM_FIELDS {
        for src in 0..NUM_FIELDS {
            let eye = if dst == src { Q14_ONE } else { 0 };
            h_q14[dst][src] = eye - a_eff_q14[dst][src];
        }
    }
    let cert = faddeev_leverrier_8x8_q14(&h_q14);
    let saddle_node_crossed = cert.det_q14 <= 0 || !cert.descartes_all_positive;
    let hopf_complex_precursor = cert.jensen_polya_violations > 0;
    BifurcationCertificate {
        det_q14: cert.det_q14,
        descartes_all_positive: cert.descartes_all_positive,
        newton_sylvester_violations: cert.jensen_polya_violations,
        saddle_node_crossed,
        hopf_complex_precursor,
        spectral_margin_q14: Q14_ONE - rho_eff_q14,
    }
}

/// Convenience wrapper computing the Eq. 19 bifurcation certificate directly from a Hawkes step.
#[inline]
pub fn compute_bifurcation_from_hawkes(step: &HawkesStepOutput) -> BifurcationCertificate {
    compute_bifurcation_certificate(&step.a_eff_q14, step.rho_eff_q14)
}

// =========================================================================
// UNIT TESTS — PURE-INTEGER VERIFICATION OF EQ. 14, EQ. 16 & EQ. 19
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::hawkes::detrend_and_ar1_q14;
    use crate::math::linalg::spectral_radius_8x8_q14;

    /// Deterministic pure-integer PRNG (SplitMix64-style step) returning signed Q1.14 noise.
    struct DetRng(u64);
    impl DetRng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Approximate Gaussian via sum of 6 centered uniform draws in Q1.14.
        fn next_normal_q14(&mut self) -> i32 {
            let mut acc = 0i64;
            for _ in 0..6 {
                let u = ((self.next_u64() >> 48) as i64) - 32_768; // [-32768, 32767]
                acc += u;
            }
            // Std of sum of 6 U(-32768, 32768) is sqrt(6/12)*65536 = 46341; scale to ~Q14_ONE.
            div_round_i128((acc as i128) * (Q14_ONE as i128), 46_341) as i32
        }
    }

    #[test]
    fn eq14_bte_p2_suppresses_white_noise_ar1_common_shock_and_constants() {
        // Constant series must produce strictly zero TE with no division by zero.
        let flat = [4_096i32; CSD_WINDOW];
        let ramp: [i32; CSD_WINDOW] = core::array::from_fn(|t| (t as i32) * 512);
        assert_eq!(compute_transfer_entropy_q14(&flat, &ramp), 0);
        assert_eq!(compute_transfer_entropy_q14(&ramp, &flat), 0);
        assert_eq!(compute_transfer_entropy_q14(&ramp[..5], &ramp[..5]), 0);

        let mut rng = DetRng(0xCAFE_BABE_2026_1127);
        let trials = 120usize;
        let mut wn_sum: i64 = 0;
        let mut ar_sum: i64 = 0;
        let mut sym_asym_sum: i64 = 0;

        for _ in 0..trials {
            let mut x = [0i32; CSD_WINDOW];
            let mut y = [0i32; CSD_WINDOW];
            for t in 0..CSD_WINDOW {
                x[t] = rng.next_normal_q14();
                y[t] = rng.next_normal_q14();
            }
            wn_sum += compute_transfer_entropy_q14(&x, &y) as i64;

            // Strongly autocorrelated independent AR(1) (phi = 0.80 = 13_107 in Q1.14).
            let mut ax = [0i32; CSD_WINDOW];
            let mut ay = [0i32; CSD_WINDOW];
            for t in 1..CSD_WINDOW {
                ax[t] = round_shift14_i64(ax[t - 1] as i64 * 13_107) + rng.next_normal_q14();
                ay[t] = round_shift14_i64(ay[t - 1] as i64 * 13_107) + rng.next_normal_q14();
            }
            ar_sum += compute_transfer_entropy_q14(&ax, &ay) as i64;

            // Instantaneous shared shock (zero lagged causality, symmetric).
            let mut sx = [0i32; CSD_WINDOW];
            let mut sy = [0i32; CSD_WINDOW];
            for t in 0..CSD_WINDOW {
                let z = rng.next_normal_q14();
                sx[t] = z + round_shift14_i64(rng.next_normal_q14() as i64 * 6_554);
                sy[t] = z + round_shift14_i64(rng.next_normal_q14() as i64 * 6_554);
            }
            let f = compute_transfer_entropy_q14(&sx, &sy) as i64;
            let r = compute_transfer_entropy_q14(&sy, &sx) as i64;
            sym_asym_sum += (f - r).abs();
        }

        let wn_mean = wn_sum / trials as i64;
        let ar_mean = ar_sum / trials as i64;
        let sym_asym_mean = sym_asym_sum / trials as i64;
        assert!(
            wn_mean < 983, // < 0.060 bits
            "white-noise BTE mean too high: {wn_mean}"
        );
        assert!(
            ar_mean < 1_147, // < 0.070 bits
            "independent AR(1) BTE mean too high: {ar_mean}"
        );
        assert!(
            sym_asym_mean < 1_147, // < 0.070 bits
            "common-shock directional asymmetry too high: {sym_asym_mean}"
        );
    }

    #[test]
    fn eq14_bte_p2_detects_directed_cascade_orientation_and_kooloth_irreversibility() {
        let mut rng = DetRng(0xDEC0_DE42_0001_9999);
        let trials = 40usize;
        let mut fwd_01_sum: i64 = 0;
        let mut rev_10_sum: i64 = 0;
        let mut casc_irrev_sum: i64 = 0;
        let mut null_irrev_sum: i64 = 0;
        let mut src0_outflow_sum: i64 = 0;
        let mut sink3_outflow_sum: i64 = 0;

        for _ in 0..trials {
            let mut null_s = [[0i32; CSD_WINDOW]; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                for t in 0..CSD_WINDOW {
                    null_s[f][t] = rng.next_normal_q14();
                }
            }
            let null_snap = compute_causal_flow_8x8(&null_s, CSD_WINDOW);
            null_irrev_sum += null_snap.max_irreversibility_q14 as i64;

            // Directed cascade 0 -> 1 -> 2 -> 3 overlaid on a shared linear secular ramp.
            let mut raw_s = [[0i32; CSD_WINDOW]; NUM_FIELDS];
            let mut det_s = [[0i32; CSD_WINDOW]; NUM_FIELDS];
            for f in 0..NUM_FIELDS {
                for t in 0..CSD_WINDOW {
                    raw_s[f][t] = rng.next_normal_q14();
                }
            }
            for t in 1..CSD_WINDOW {
                // Strong causal transmission (0.90 = 14_746) + small innovation (0.30 = 4_915).
                raw_s[1][t] = round_shift14_i64(raw_s[0][t - 1] as i64 * 14_746)
                    + round_shift14_i64(rng.next_normal_q14() as i64 * 4_915);
                raw_s[2][t] = round_shift14_i64(raw_s[1][t - 1] as i64 * 14_746)
                    + round_shift14_i64(rng.next_normal_q14() as i64 * 4_915);
                raw_s[3][t] = round_shift14_i64(raw_s[2][t - 1] as i64 * 14_746)
                    + round_shift14_i64(rng.next_normal_q14() as i64 * 4_915);
            }
            // Add shared linear ramp to every axis, then OLS-detrend as HawkesStepOutput does.
            for f in 0..NUM_FIELDS {
                for t in 0..CSD_WINDOW {
                    raw_s[f][t] += (t as i32) * 3_277;
                }
                let (_, _, resid) = detrend_and_ar1_q14(&raw_s[f]);
                det_s[f] = resid;
            }
            let casc_snap = compute_causal_flow_8x8(&det_s, CSD_WINDOW);
            assert_eq!(casc_snap.window_len as usize, CSD_WINDOW);
            // Verify strict [dst][src] orientation: TE[dst=1][src=0] >> TE[dst=0][src=1].
            fwd_01_sum += casc_snap.te_matrix_q14[1][0] as i64;
            rev_10_sum += casc_snap.te_matrix_q14[0][1] as i64;
            casc_irrev_sum += casc_snap.max_irreversibility_q14 as i64;
            src0_outflow_sum += casc_snap.net_outflow_q14[0] as i64;
            sink3_outflow_sum += casc_snap.net_outflow_q14[3] as i64;
        }

        let fwd_mean = fwd_01_sum / trials as i64;
        let rev_mean = rev_10_sum / trials as i64;
        assert!(
            fwd_mean > 4_915, // > 0.30 bits
            "directed causal BTE 0->1 too weak: {fwd_mean}"
        );
        assert!(
            fwd_mean > rev_mean * 5,
            "causal directionality failed: fwd={fwd_mean}, rev={rev_mean}"
        );
        assert!(
            casc_irrev_sum > null_irrev_sum * 2 - null_irrev_sum / 4,
            "Kooloth directional irreversibility did not separate cascade ({casc_irrev_sum}) from null ({null_irrev_sum})"
        );
        assert!(
            src0_outflow_sum > 0 && sink3_outflow_sum < 0,
            "net outflow signs wrong: src0={src0_outflow_sum}, sink3={sink3_outflow_sum}"
        );
    }

    #[test]
    fn eq16_szegedy_coin_bias_is_active_and_strictly_subcritical_across_domain() {
        let mut seed = RadiantSeed::from_canonical_mechanisms(0);
        let mut init = [0i32; NUM_CANONICAL_VARS];
        init[12] = Q14_ONE; // Banking liquidity shock
        init[20] = Q14_ONE; // Crude oil shock
        init[34] = Q14_ONE; // Food price shock

        // Verify genome.szegedy_coin_bias_q14 is actively consumed (zero dead fields).
        seed.genome.szegedy_coin_bias_q14 = 0;
        let w_low = szegedy_cascade_walk(&seed, &init, SZEGEDY_WALK_STEPS, None);
        seed.genome.szegedy_coin_bias_q14 = Q14_ONE as i16;
        let w_high = szegedy_cascade_walk(&seed, &init, SZEGEDY_WALK_STEPS, None);
        assert_ne!(
            w_low, w_high,
            "szegedy_coin_bias_q14 must actively alter cascade trajectory"
        );

        // Verify strict subcritical contraction on the full 80-var / 353-edge graph across
        // the entire admissible coin_bias range (no runaway amplification even over 64 steps).
        let init_sum: i64 = init.iter().map(|&v| v as i64).sum();
        for cb in [0i16, 4_096, 8_192, 12_288, Q14_ONE as i16] {
            seed.genome.szegedy_coin_bias_q14 = cb;
            let s16 = szegedy_cascade_walk(&seed, &init, 16, None);
            let s64 = szegedy_cascade_walk(&seed, &init, 64, None);
            let l1_16: i64 = s16.iter().map(|&v| v as i64).sum();
            let l1_64: i64 = s64.iter().map(|&v| v as i64).sum();
            assert!(
                l1_64 < l1_16 && l1_64 < init_sum,
                "Szegedy walk failed subcritical contraction at coin_bias={cb}: init={init_sum}, l1_16={l1_16}, l1_64={l1_64}"
            );
        }
    }

    #[test]
    fn eq16_pearl_do_dampers_domain_sharp_across_all_canonical_crises() {
        let seed = RadiantSeed::from_canonical_mechanisms(0);

        let check =
            |name: &str, nodes: &[(usize, i32)], stress_field: FieldId, expected_top1: &[u16]| {
                let mut amp = [0i32; NUM_CANONICAL_VARS];
                for &(id, val) in nodes {
                    amp[id] = val;
                }
                let mut stress = [0i16; NUM_FIELDS];
                stress[stress_field.index()] = 14_000;
                let ranked = evaluate_pearl_do_dampers_weighted(&seed, &amp, &stress, 4);
                assert!(!ranked.is_empty(), "{name}: empty Pearl ranking");
                assert!(
                    expected_top1.contains(&ranked[0].damper_var_id),
                    "{name}: expected top-1 in {expected_top1:?}, got D{} ({})",
                    ranked[0].damper_var_id,
                    ranked[0].damper_title
                );
                ranked
            };

        // 1. Banking / Liquidity (Eco) -> D15 Central-Bank Swap Lines
        check(
            "Banking",
            &[(10, 14_000), (12, 18_000), (14, 12_000), (18, 15_000)],
            FieldId::EconomyMonetary,
            &[15],
        );
        // 2. Oil / Gas Energy Shock (Ene) -> D26 Demand Destruction or D23 Strategic Petroleum
        let ene_rank = check(
            "Energy",
            &[(20, 18_000), (21, 16_000), (27, 15_000), (28, 16_000)],
            FieldId::EnergyMaterials,
            &[22, 23, 25, 26, 29],
        );
        assert!(
            ene_rank.iter().take(2).any(|d| d.damper_var_id == 23),
            "Energy shock should rank D23 SPR in top 2"
        );
        // 3. Food / Drought Crisis (Cli) -> D35 Strategic Grain Buffer
        check(
            "Food/Climate",
            &[(31, 15_000), (32, 16_000), (34, 18_000), (37, 14_000)],
            FieldId::ClimateWaterFood,
            &[35],
        );
        // 4. Pandemic Outbreak V53 (Dem) -> D55 Vaccine/Quarantine strictly beats D58 Surveillance
        let pan_rank = check(
            "Pandemic",
            &[(53, 20_000)],
            FieldId::DemographicsBioHealth,
            &[55],
        );
        assert!(
            pan_rank.len() >= 2
                && pan_rank[0].mitigation_delta_q14 > pan_rank[1].mitigation_delta_q14,
            "Pandemic D55 must strictly beat #2 without step-1 clipping: {pan_rank:?}"
        );
        // 5. AI Flash-Cascade & Cyber (AiS) -> D47 AI Alignment & D46 Compute Redundancy
        let ai_rank = check(
            "AI/Cyber",
            &[(44, 16_000), (48, 18_000), (41, 14_000), (42, 14_000)],
            FieldId::AiSpace,
            &[47, 46],
        );
        assert_eq!(ai_rank[0].field, FieldId::AiSpace);
        // 6a. Orbital Debris & Space-Domain Conflict (AiS/Con) -> D09 Global Commons & Orbital Governance
        {
            let mut amp = [0i32; NUM_CANONICAL_VARS];
            amp[45] = 16_000;
            amp[69] = 18_000;
            amp[62] = 14_000;
            let mut stress = [0i16; NUM_FIELDS];
            stress[FieldId::AiSpace.index()] = 14_000;
            stress[FieldId::ConflictCorridors.index()] = 12_000;
            let r = evaluate_pearl_do_dampers_weighted(&seed, &amp, &stress, 4);
            assert!(
                !r.is_empty() && r[0].damper_var_id == 9,
                "Orbital governance crisis should rank D09 #1, got {r:?}"
            );
        }
        // 6b. Critical Minerals & Biosphere Tipping Bottleneck (Eng/Clm) -> D49 Reusable Launch (C_LEO)
        {
            let mut amp = [0i32; NUM_CANONICAL_VARS];
            amp[24] = 18_000;
            amp[39] = 18_000;
            let mut stress = [0i16; NUM_FIELDS];
            stress[FieldId::EnergyMaterials.index()] = 12_000;
            stress[FieldId::ClimateWaterFood.index()] = 12_000;
            let r = evaluate_pearl_do_dampers_weighted(&seed, &amp, &stress, 4);
            assert!(
                !r.is_empty() && r[0].damper_var_id == 49,
                "Off-world resource/biosphere bottleneck should rank D49 (C_LEO) #1, got {r:?}"
            );
        }
        // 7. Interstate War & Blockade (Con) -> D63 Deterrence / D67 Ceasefire Mediation (both top 3)
        let war_rank = check(
            "War",
            &[(60, 16_000), (61, 20_000), (62, 16_000)],
            FieldId::ConflictCorridors,
            &[63, 67],
        );
        assert!(
            war_rank.iter().take(3).any(|d| d.damper_var_id == 67),
            "War crisis should keep D67 Ceasefire Mediation in top 3: {war_rank:?}"
        );
        // 8. Diplomatic Rupture (Geo) -> D00 Alliance Cohesion
        check(
            "Geopolitics",
            &[(1, 18_000), (2, 16_000), (4, 16_000), (5, 14_000)],
            FieldId::GeopoliticsStatecraft,
            &[0, 3],
        );
        // 9. Disinformation & Civil Unrest (Inf) -> D77 Independent Verification
        check(
            "Infosphere",
            &[(72, 16_000), (73, 18_000), (74, 18_000), (75, 14_000)],
            FieldId::InfoNarrativeLegitimacy,
            &[77, 71],
        );
    }

    #[test]
    fn eq16_pearl_l2_budget_invariance_and_stress_reweighting() {
        let seed = RadiantSeed::from_canonical_mechanisms(0);
        // Dual balanced crisis: Banking (V12) + Food (V34).
        let mut amp = [0i32; NUM_CANONICAL_VARS];
        amp[12] = 16_384;
        amp[34] = 16_384;

        let mut eco_stress = [0i16; NUM_FIELDS];
        eco_stress[FieldId::EconomyMonetary.index()] = 15_000;
        let mut cli_stress = [0i16; NUM_FIELDS];
        cli_stress[FieldId::ClimateWaterFood.index()] = 15_000;

        let r_eco = evaluate_pearl_do_dampers_weighted(&seed, &amp, &eco_stress, 3);
        let r_cli = evaluate_pearl_do_dampers_weighted(&seed, &amp, &cli_stress, 3);
        assert_eq!(
            r_eco[0].damper_var_id, 15,
            "Eco stress must prioritize D15 Swap Lines"
        );
        assert_eq!(
            r_cli[0].damper_var_id, 35,
            "Cli stress must prioritize D35 Grain Buffer"
        );

        // Verify L2 conservative budget scales inversely with outgoing negative weight:
        // D55 has 1 outgoing negative edge (12_600) while D15 has 3 (32_800), so a_55 > a_15.
        let all = evaluate_pearl_do_dampers(&seed, &[8_192; NUM_CANONICAL_VARS], 30);
        let b15 = all
            .iter()
            .find(|d| d.damper_var_id == 15)
            .unwrap()
            .budget_amp_q14;
        let b55 = all
            .iter()
            .find(|d| d.damper_var_id == 55)
            .unwrap()
            .budget_amp_q14;
        assert!(
            b55 > b15,
            "L2 conservative budget must give smaller-degree damper larger unit amplitude: b55={b55}, b15={b15}"
        );

        // Verify field-to-variable projection populates only non-dampers.
        let mut exc = [0i32; NUM_FIELDS];
        exc[FieldId::AiSpace.index()] = Q14_ONE;
        let proj = project_field_state_to_var_amplitudes(&seed, &exc, &[0i16; NUM_FIELDS]);
        for (idx, node) in seed.nodes.iter().enumerate() {
            if node.is_damper {
                assert_eq!(proj[idx], 0, "projection must leave damper {idx} zeroed");
            } else if node.primary == FieldId::AiSpace {
                assert_eq!(proj[idx], Q14_ONE);
            }
        }
    }

    #[test]
    fn eq19_bifurcation_certificate_separates_calm_saddle_node_and_hopf() {
        let seed = RadiantSeed::from_canonical_mechanisms(0);

        // 1. Calm canonical equilibrium A_base (rho ~ 0.517): stable real margin.
        let mut a_calm = [[0i32; NUM_FIELDS]; NUM_FIELDS];
        let mut a_full = [[0i32; NUM_FIELDS]; NUM_FIELDS];
        for dst in 0..NUM_FIELDS {
            for src in 0..NUM_FIELDS {
                a_calm[dst][src] = seed.genome.hawkes_base_q14[dst][src] as i32;
                a_full[dst][src] =
                    a_calm[dst][src] + seed.genome.hawkes_stress_gain_q14[dst][src] as i32;
            }
        }
        let rho_calm = spectral_radius_8x8_q14(&a_calm);
        let cert_calm = compute_bifurcation_certificate(&a_calm, rho_calm);
        assert!(
            cert_calm.det_q14 > 0,
            "calm det(I - A_base) must be positive"
        );
        assert!(
            cert_calm.descartes_all_positive,
            "calm Descartes coefficients must be positive"
        );
        assert!(!cert_calm.saddle_node_crossed);
        assert!(cert_calm.spectral_margin_q14 > 0);

        // 2. Supercritical saddle-node A_base + A_stress (rho ~ 1.199): real stability lost.
        let rho_full = spectral_radius_8x8_q14(&a_full);
        let cert_full = compute_bifurcation_certificate(&a_full, rho_full);
        assert!(
            cert_full.saddle_node_crossed,
            "supercritical full-stress Hawkes must trigger saddle_node_crossed: {cert_full:?}"
        );
        assert!(cert_full.spectral_margin_q14 < 0);

        // 3. Unstable Hopf rotational pair: eig(H) = -0.05 +- 0.45i has det(H) > 0,
        //    yet Newton/Sylvester violations cleanly catch the complex-conjugate instability.
        let mut a_hopf = [[0i32; NUM_FIELDS]; NUM_FIELDS];
        a_hopf[0][0] = 17_203; // 1.05
        a_hopf[1][1] = 17_203; // 1.05
        a_hopf[0][1] = -7_373; // -0.45
        a_hopf[1][0] = 7_373; // +0.45
        for f in 2..NUM_FIELDS {
            a_hopf[f][f] = 4_915; // 0.30
        }
        let cert_hopf = compute_bifurcation_certificate(&a_hopf, 18_710);
        assert!(
            cert_hopf.det_q14 > 0,
            "conjugate pair product keeps det(H) positive in Hopf test"
        );
        assert!(
            cert_hopf.hopf_complex_precursor && cert_hopf.newton_sylvester_violations > 0,
            "Newton/Sylvester inequalities must detect Hopf complex pair: {cert_hopf:?}"
        );
    }

    #[test]
    fn bte_p2_64_sample_fast_scale_detects_directed_cascade_and_rejects_null() {
        let mut s = [[0i32; BTE_MAX_WINDOW]; NUM_FIELDS];
        let mut state: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_u = || -> i32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) & 0x3FFF) as i32
        };
        for f in 0..NUM_FIELDS {
            for t in 0..BTE_MAX_WINDOW {
                s[f][t] = next_u();
            }
        }
        // Inject exact lag-1 directed coupling: ENG (2) -> ECO (1)
        for t in 1..BTE_MAX_WINDOW {
            s[1][t] = ((s[2][t - 1] * 3) + (s[1][t] >> 2)) >> 2;
        }
        let slices: [&[i32]; NUM_FIELDS] = [&s[0], &s[1], &s[2], &s[3], &s[4], &s[5], &s[6], &s[7]];
        let flow = compute_causal_flow_8x8_slices(&slices, BTE_MAX_WINDOW, true);
        assert_eq!(flow.window_len as usize, BTE_MAX_WINDOW);
        assert!(flow.is_fast_scale);
        assert_eq!(flow.dominant_src, 2);
        assert_eq!(flow.dominant_dst, 1);
        assert!(
            flow.te_matrix_q14[1][2] >= 3_277,
            "expected strong ENG->ECO ETE >= 0.20 bits, got {}",
            flow.te_matrix_q14[1][2]
        );
        assert!(
            flow.te_matrix_q14[1][2] > flow.te_matrix_q14[2][1] * 3,
            "expected sharp directional contrast: fwd={} rev={}",
            flow.te_matrix_q14[1][2],
            flow.te_matrix_q14[2][1]
        );
    }
}
