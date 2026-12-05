//! THE RADIANT (`0.1.0` — Prime Radiant) — Benchmark: Strict Out-of-Sample Pure-Integer Ablation (`M0..M6`)
//!
//! Executes a deterministic, zero-float, zero-leakage out-of-sample evaluation of Brick 5
//! (`InferenceEngine`) driven by the real Brick 4 (`DynamicsEngine`) and canonical 80-variable /
//! 353-edge `RadiantSeed`:
//! - **15 training episodes** (`seeds 1_000..1_015`) fit online Fixed-Share Hedge weights and
//!   `PAV-4` isotonic calibeating tilts across 8 distinct planetary dynamical regimes.
//! - **15 unseen test episodes** (`seeds 7_000..7_015`, disjoint random seeds and permuted active
//!   fields) evaluate frozen parameters strictly out-of-sample across:
//!   1. `calm` (stationary subcritical background fluctuations)
//!   2. `ar1_trap` (Rietkerk 2025 isolated single-axis AR(1) red-noise trap)
//!   3. `transient_fakeout` (loud single-axis subcritical exogenous burst + rapid damping)
//!   4. `meso_recover` (localized single-axis stress + active damper recovery)
//!   5. `progressive_tip` (slow 20-week multi-axis tipping ramp -> saddle-node rupture -> recovery)
//!   6. `coupled_lockin` (6-axis synchronous moderate-shock collective bifurcation)
//!   7. `dragon_king` (abrupt 4-axis exogenous mega-shock -> immediate systemic rupture -> recovery)
//!   8. `starvation` (sensor blackout testing Law 1 epistemic abstention & sigma inflation)

use the_radiant::dynamics::hawkes::{HawkesInput, TAU0_SECS};
use the_radiant::dynamics::{DynamicsEngine, DynamicsSnapshot};
use the_radiant::inference::calibrator::{
    NUM_EXPERTS, NUM_PAV4_STRATA, brier_score_q14, capped_log_loss_q14,
};
use the_radiant::inference::{
    GateVerdict, InferenceEngine, LAW1_MAX_PROB_Q14, OperatorMask, RegimeId,
};
use the_radiant::math::fixed::{Q14_ONE, Q14_ONE_I16, exp_neg_q14, round_shift14_i64};
use the_radiant::math::spinor::splitmix64;
use the_radiant::ontology::taxonomy::NUM_FIELDS;
use the_radiant::seed::{NUM_REGIMES, RadiantSeed};

const EPOCH_BASE: u64 = 1_732_600_000;
const WARMUP_TICKS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EpisodeKind {
    Calm,
    Ar1Trap,
    TransientFakeout,
    MesoRecover,
    ProgressiveTip,
    CoupledLockin,
    DragonKing,
    Starvation,
}

const EPISODE_SUITE: [EpisodeKind; 15] = [
    EpisodeKind::Calm,
    EpisodeKind::Calm,
    EpisodeKind::Ar1Trap,
    EpisodeKind::Ar1Trap,
    EpisodeKind::TransientFakeout,
    EpisodeKind::TransientFakeout,
    EpisodeKind::MesoRecover,
    EpisodeKind::MesoRecover,
    EpisodeKind::ProgressiveTip,
    EpisodeKind::ProgressiveTip,
    EpisodeKind::CoupledLockin,
    EpisodeKind::CoupledLockin,
    EpisodeKind::DragonKing,
    EpisodeKind::DragonKing,
    EpisodeKind::Starvation,
];

struct EpisodeData {
    kind: EpisodeKind,
    snaps: Vec<DynamicsSnapshot>,
    obs_conf_q14: Vec<i16>,
    y_true: Vec<[RegimeId; NUM_FIELDS]>,
}

/// Pure-integer symmetric round-to-nearest `num / den` (`den > 0`).
#[inline]
const fn round_div_u128(num: u128, den: u128) -> u128 {
    if den == 0 {
        0
    } else {
        (num + (den >> 1)) / den
    }
}

/// Deterministic integer PRNG returning uniform `[lo, hi]` inclusive.
#[inline]
fn rng_range_i32(state: &mut u64, lo: i32, hi: i32) -> i32 {
    let span = (hi - lo).max(0) as u64 + 1;
    lo + (splitmix64(state) % span) as i32
}

/// Deterministic approximately Gaussian integer draw via sum of 4 centered uniforms (`std ~ sigma_q14`).
#[inline]
fn rng_normal_q14(state: &mut u64, sigma_q14: i32) -> i32 {
    let mut acc = 0i64;
    for _ in 0..4 {
        let u = ((splitmix64(state) >> 48) as i64) - 32_768; // [-32768, 32767]
        acc += u;
    }
    // Std of sum of 4 U(-32768, 32768) is 65536 / sqrt(3) = 37_837
    let scaled = (acc as i128) * (sigma_q14 as i128);
    let den = 37_837i128;
    let half = den >> 1;
    if scaled >= 0 {
        ((scaled + half) / den) as i32
    } else {
        (-((-scaled + half) / den)) as i32
    }
}

/// Deterministic Fisher-Yates permutation of the 8 planetary axes.
fn permute_fields(state: &mut u64) -> [usize; NUM_FIELDS] {
    let mut perm = [0, 1, 2, 3, 4, 5, 6, 7];
    for i in (1..NUM_FIELDS).rev() {
        let j = (splitmix64(state) as usize) % (i + 1);
        perm.swap(i, j);
    }
    perm
}

/// Generates one deterministic episode driven through the real Brick 4 [`DynamicsEngine`] and
/// attaches objective physical ground-truth labels `y_true` strictly independent of Brick 5.
fn generate_episode(seed: &RadiantSeed, kind: EpisodeKind, seed_val: u64) -> EpisodeData {
    let mut rng = seed_val.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
    let perm = permute_fields(&mut rng);
    let (f0, f1, f2, f3, f4, f5) = (perm[0], perm[1], perm[2], perm[3], perm[4], perm[5]);

    let mut dyn_eng = DynamicsEngine::new();
    let mut snaps = Vec::with_capacity(72);
    let mut obs_conf_q14 = Vec::with_capacity(72);

    let len = match kind {
        EpisodeKind::Calm
        | EpisodeKind::Ar1Trap
        | EpisodeKind::ProgressiveTip
        | EpisodeKind::CoupledLockin => 70usize,
        EpisodeKind::TransientFakeout | EpisodeKind::MesoRecover => 65usize,
        EpisodeKind::DragonKing => 60usize,
        EpisodeKind::Starvation => 55usize,
    };

    let calm_noise = rng_range_i32(&mut rng, 410, 900); // 2.5%..5.5%
    let mut ar_state_q14: i32 = 0;

    for t in 0..len {
        let mut shock = [0i32; NUM_FIELDS];
        let mut damper = [0i32; NUM_FIELDS];
        let mut conf = 15_073i16; // ~92% nominal corroborated quorum

        match kind {
            EpisodeKind::Calm => {
                for f in 0..NUM_FIELDS {
                    shock[f] = (410 + rng_normal_q14(&mut rng, calm_noise)).abs();
                    damper[f] = (164 + rng_normal_q14(&mut rng, 246)).abs();
                }
                conf = rng_range_i32(&mut rng, 13_926, 15_728) as i16;
            }
            EpisodeKind::Ar1Trap => {
                // High persistent AR(1) ~ 0.86 on one axis, subcritical moderate amplitude
                ar_state_q14 = round_shift14_i64(14_090 * (ar_state_q14 as i64))
                    + rng_normal_q14(&mut rng, 1_966);
                for f in 0..NUM_FIELDS {
                    shock[f] = (410 + rng_normal_q14(&mut rng, 492)).abs();
                    damper[f] = (164 + rng_normal_q14(&mut rng, 164)).abs();
                }
                if t >= 15 {
                    let drift = (2_949 + ar_state_q14).max(0);
                    shock[f0] += drift;
                }
                conf = 14_746;
            }
            EpisodeKind::TransientFakeout => {
                // Abrupt loud single-axis burst (subcritical), followed by immediate damping
                for f in 0..NUM_FIELDS {
                    shock[f] = (410 + rng_normal_q14(&mut rng, 492)).abs();
                    damper[f] = (164 + rng_normal_q14(&mut rng, 164)).abs();
                }
                if (20..25).contains(&t) {
                    shock[f0] += rng_range_i32(&mut rng, 13_926, 17_203);
                } else if (25..33).contains(&t) {
                    damper[f0] += 7_373;
                }
                conf = 14_746;
            }
            EpisodeKind::MesoRecover => {
                for f in 0..NUM_FIELDS {
                    shock[f] = (410 + rng_normal_q14(&mut rng, 492)).abs();
                    damper[f] = (164 + rng_normal_q14(&mut rng, 164)).abs();
                }
                if (18..32).contains(&t) {
                    shock[f0] += rng_range_i32(&mut rng, 5_243, 7_373);
                } else if (32..44).contains(&t) {
                    damper[f0] += 9_011;
                }
                conf = 14_746;
            }
            EpisodeKind::ProgressiveTip => {
                for f in 0..NUM_FIELDS {
                    shock[f] = (410 + rng_normal_q14(&mut rng, 410)).abs();
                }
                if (15..35).contains(&t) {
                    let ramp = ((t - 15) as i32) * Q14_ONE / 20;
                    shock[f0] += 2_294 + round_shift14_i64(9_500 * (ramp as i64));
                    shock[f1] += 1_802 + round_shift14_i64(8_500 * (ramp as i64));
                    shock[f2] += 1_475 + round_shift14_i64(7_800 * (ramp as i64));
                } else if (35..48).contains(&t) {
                    shock[f0] += 12_288;
                    shock[f1] += 11_469;
                    shock[f2] += 10_650;
                    shock[f3] += 9_011;
                } else if t >= 48 {
                    damper = [11_469; NUM_FIELDS];
                }
            }
            EpisodeKind::CoupledLockin => {
                // Collective 6-axis synchronous moderate-shock bifurcation
                for f in 0..NUM_FIELDS {
                    shock[f] = (328 + rng_normal_q14(&mut rng, 328)).abs();
                }
                if (16..30).contains(&t) {
                    let ramp = ((t - 16) as i32) * Q14_ONE / 14;
                    let add = 1_311 + round_shift14_i64(4_588 * (ramp as i64));
                    for fi in [f0, f1, f2, f3, f4, f5] {
                        shock[fi] += add;
                    }
                } else if (30..46).contains(&t) {
                    let common = rng_range_i32(&mut rng, 5_000, 6_900);
                    for fi in [f0, f1, f2, f3, f4, f5] {
                        shock[fi] += common + rng_range_i32(&mut rng, 0, 1_311);
                    }
                } else if t >= 46 {
                    damper = [10_650; NUM_FIELDS];
                }
            }
            EpisodeKind::DragonKing => {
                for f in 0..NUM_FIELDS {
                    shock[f] = (410 + rng_normal_q14(&mut rng, 410)).abs();
                }
                if (20..34).contains(&t) {
                    shock[f0] += 15_565;
                    shock[f1] += 14_746;
                    shock[f2] += 13_926;
                    shock[f3] += 13_107;
                } else if t >= 34 {
                    damper = [12_288; NUM_FIELDS];
                }
            }
            EpisodeKind::Starvation => {
                for f in 0..NUM_FIELDS {
                    shock[f] = (492 + rng_normal_q14(&mut rng, 492)).abs();
                    damper[f] = (164 + rng_normal_q14(&mut rng, 164)).abs();
                }
                conf = if (22..38).contains(&t) { 819 } else { 14_746 };
            }
        }

        let inp = HawkesInput {
            shock_q14: shock,
            damper_q14: damper,
            timestamp_epoch: EPOCH_BASE + (t as u64) * TAU0_SECS,
        };
        snaps.push(dyn_eng.step(seed, &inp));
        obs_conf_q14.push(conf);
    }

    // Objective physical ground-truth labels (100% independent of Brick 5!)
    let mut rup_mask = vec![[false; NUM_FIELDS]; len];
    let mut y_true = vec![[RegimeId::Equilibrium; NUM_FIELDS]; len];
    for t in 0..len {
        let sn = &snaps[t];
        let n_extreme = sn
            .hawkes
            .excitation_q14
            .iter()
            .filter(|&&e| e >= 45_875) // >= 2.80
            .count();
        for f in 0..NUM_FIELDS {
            let s_f = sn.hawkes.stress_q14[f] as i32;
            let e_f = sn.hawkes.excitation_q14[f];
            let bif_rup = (sn.hawkes.rho_eff_q14 >= Q14_ONE || sn.bifurcation.saddle_node_crossed)
                && (s_f >= 9_011 || e_f >= 36_045);
            let dk_rup = n_extreme >= 3 && e_f >= 52_429 && s_f >= 9_830;
            if bif_rup || dk_rup {
                rup_mask[t][f] = true;
                y_true[t][f] = RegimeId::SystemicRupture;
            }
        }
    }
    for t in 0..len {
        let sn = &snaps[t];
        for f in 0..NUM_FIELDS {
            if y_true[t][f] == RegimeId::SystemicRupture {
                continue;
            }
            let s_f = sn.hawkes.stress_q14[f] as i32;
            let e_f = sn.hawkes.excitation_q14[f];
            let horizon_end = (t + 13).min(len);
            let impending = ((t + 1)..horizon_end).any(|k| rup_mask[k][f]);
            if (sn.hawkes.rho_eff_q14 >= 13_435 && s_f >= 7_864) || (impending && s_f >= 5_243) {
                y_true[t][f] = RegimeId::PreTipping;
            } else if s_f >= 3_604 || e_f >= 13_107 {
                y_true[t][f] = RegimeId::MesoAnomaly;
            }
        }
    }

    EpisodeData {
        kind,
        snaps,
        obs_conf_q14,
        y_true,
    }
}

/// Pure-integer exact Mann-Whitney U AUROC scaled by `10_000` (`0..=10_000`), exact tie handling.
fn compute_auroc_x10000(samples: &mut [(i16, bool)]) -> u64 {
    samples.sort_unstable_by_key(|&(score, _)| score);
    let n = samples.len();
    let total_pos = samples.iter().filter(|&&(_, pos)| pos).count() as u128;
    let total_neg = (n as u128).saturating_sub(total_pos);
    if total_pos == 0 || total_neg == 0 {
        return 0;
    }

    let mut sum_rank_pos_x2: u128 = 0;
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        while j + 1 < n && samples[j + 1].0 == samples[i].0 {
            j += 1;
        }
        // Average 1-based rank * 2 for tie block [i..=j] is (i + 1) + (j + 1) = i + j + 2
        let avg_rank_x2 = (i + j + 2) as u128;
        let pos_in_block = samples[i..=j].iter().filter(|&&(_, p)| p).count() as u128;
        sum_rank_pos_x2 += pos_in_block * avg_rank_x2;
        i = j + 1;
    }
    let u_x2 = sum_rank_pos_x2.saturating_sub(total_pos * (total_pos + 1));
    round_div_u128(u_x2 * 10_000, 2 * total_pos * total_neg) as u64
}

/// Pure-integer 10-bin Expected Calibration Error (ECE) scaled by `10_000`.
fn compute_ece_x10000(samples: &[(i32, bool)]) -> u64 {
    let n = samples.len() as u128;
    if n == 0 {
        return 0;
    }
    let mut bin_cnt = [0u128; 10];
    let mut bin_sum_p = [0u128; 10];
    let mut bin_sum_y = [0u128; 10];
    for &(p_q14, y) in samples {
        let p = p_q14.clamp(0, Q14_ONE) as u128;
        let b = ((p * 10) / (Q14_ONE as u128)).min(9) as usize;
        bin_cnt[b] += 1;
        bin_sum_p[b] += p;
        if y {
            bin_sum_y[b] += Q14_ONE as u128;
        }
    }
    let mut weighted_err_q14: u128 = 0;
    for b in 0..10 {
        if bin_cnt[b] > 0 {
            let diff = bin_sum_p[b].abs_diff(bin_sum_y[b]);
            weighted_err_q14 += diff;
        }
    }
    round_div_u128(weighted_err_q14 * 10_000, n * (Q14_ONE as u128)) as u64
}

fn fmt_x10000(v: u64) -> String {
    format!("{}.{:04}", v / 10_000, v % 10_000)
}

fn fmt_pct_x100(v_q14: u64) -> String {
    let pct_x100 = round_div_u128((v_q14 as u128) * 10_000, Q14_ONE as u128) as u64;
    format!("{:2}.{:02}%", pct_x100 / 100, pct_x100 % 100)
}

fn fmt_pct_x10(v_q14: u64) -> String {
    let pct_x10 = round_div_u128((v_q14 as u128) * 1_000, Q14_ONE as u128) as u64;
    format!("{:4}.{}%", pct_x10 / 10, pct_x10 % 10)
}

struct AblationSpec {
    label: &'static str,
    mask: OperatorMask,
}

const ABLATIONS: [AblationSpec; 7] = [
    AblationSpec {
        label: "M0: Hawkes GVB-FSIT only",
        mask: OperatorMask::HAWKES_ONLY,
    },
    AblationSpec {
        label: "M1: + RMT/BBP/CMS",
        mask: OperatorMask {
            use_rmt: true,
            use_causal_bte: false,
            use_bifurcation_cert: false,
            use_e_detector: false,
            use_fixed_share_hedge: false,
            use_calibeating_pav4: false,
        },
    },
    AblationSpec {
        label: "M2: + Causal BTE-P2/Kooloth",
        mask: OperatorMask {
            use_rmt: true,
            use_causal_bte: true,
            use_bifurcation_cert: false,
            use_e_detector: false,
            use_fixed_share_hedge: false,
            use_calibeating_pav4: false,
        },
    },
    AblationSpec {
        label: "M3: + Faddeev-LeVerrier Cert",
        mask: OperatorMask {
            use_rmt: true,
            use_causal_bte: true,
            use_bifurcation_cert: true,
            use_e_detector: false,
            use_fixed_share_hedge: false,
            use_calibeating_pav4: false,
        },
    },
    AblationSpec {
        label: "M4: + E-Detector t4 & Gate",
        mask: OperatorMask {
            use_rmt: true,
            use_causal_bte: true,
            use_bifurcation_cert: true,
            use_e_detector: true,
            use_fixed_share_hedge: false,
            use_calibeating_pav4: false,
        },
    },
    AblationSpec {
        label: "M5: + Fixed-Share Hedge",
        mask: OperatorMask {
            use_rmt: true,
            use_causal_bte: true,
            use_bifurcation_cert: true,
            use_e_detector: true,
            use_fixed_share_hedge: true,
            use_calibeating_pav4: false,
        },
    },
    AblationSpec {
        label: "M6: + Calibeating PAV-4 (FULL)",
        mask: OperatorMask::FULL,
    },
];

fn main() {
    let seed = RadiantSeed::from_canonical_mechanisms(EPOCH_BASE);
    let silence_gate = seed.genome.silence_gate_q14;

    let mut train_eps = Vec::with_capacity(EPISODE_SUITE.len());
    let mut test_eps = Vec::with_capacity(EPISODE_SUITE.len());
    for (i, &kind) in EPISODE_SUITE.iter().enumerate() {
        train_eps.push(generate_episode(&seed, kind, 1_000 + i as u64));
        test_eps.push(generate_episode(&seed, kind, 7_000 + i as u64));
    }

    println!(
        "========================================================================================================================"
    );
    println!(
        "THE RADIANT — BRICK 5 STRICT OUT-OF-SAMPLE PURE-INTEGER ABLATION BENCHMARK (15 train -> 15 unseen test episodes)"
    );
    println!(
        "Engine: Brick 4 DynamicsEngine (80 vars / 353 edges) -> Brick 5 InferenceEngine (0 floats, Law 1 <= 95.0%)"
    );
    println!(
        "========================================================================================================================"
    );
    println!(
        "{:<31} | {:>6} | {:>6} | {:>6} | {:>7} | {:>5} | {:>6} | {:>6} | {:>6} | {:>13}",
        "Model",
        "Brier",
        "LogL",
        "ECE",
        "AUROC_R",
        "LeadW",
        "CalmFP",
        "FakeR%",
        "LockR%",
        "Rup% +- sig"
    );
    println!(
        "------------------------------------------------------------------------------------------------------------------------"
    );

    for spec in &ABLATIONS {
        // 1. Online calibration training strictly on the 15 training episodes
        let mut trained_w = [[0i16; NUM_EXPERTS]; NUM_FIELDS];
        let mut trained_tilt = [[0i16; NUM_PAV4_STRATA]; NUM_FIELDS];
        let mut trained_fisher = [[0i32; NUM_PAV4_STRATA]; NUM_FIELDS];
        let init_eng = InferenceEngine::with_mask(&seed, spec.mask);
        let init_st = init_eng.export_stasis(0);
        trained_w.copy_from_slice(&init_st.calibrator.expert_weights_q14);

        for ep in &train_eps {
            let mut eng = InferenceEngine::with_mask(&seed, spec.mask);
            let mut st = eng.export_stasis(0);
            st.calibrator.expert_weights_q14 = trained_w;
            st.calibrator.pav4_tilt_q14 = trained_tilt;
            st.calibrator.pav4_fisher_q14 = trained_fisher;
            eng.restore_from_stasis(&seed, &st, 0);

            for t in 0..ep.snaps.len() {
                let snap = eng.step_dynamics(&seed, &ep.snaps[t], ep.obs_conf_q14[t]);
                if t >= WARMUP_TICKS && ep.obs_conf_q14[t] >= silence_gate {
                    eng.observe_all_outcomes(&snap, &ep.y_true[t]);
                }
            }
            let end_st = eng.export_stasis(0);
            trained_w = end_st.calibrator.expert_weights_q14;
            trained_tilt = end_st.calibrator.pav4_tilt_q14;
            trained_fisher = end_st.calibrator.pav4_fisher_q14;
        }

        // 2. Strictly Out-of-Sample Frozen Evaluation on the 15 unseen test episodes
        let mut brier_sum: u128 = 0;
        let mut nll_sum: u128 = 0;
        let mut eval_cnt: u128 = 0;
        let mut auroc_rup: Vec<(i16, bool)> = Vec::with_capacity(8_000);
        let mut ece_elev: Vec<(i32, bool)> = Vec::with_capacity(8_000);

        let mut calm_fp: u64 = 0;
        let mut calm_tot: u64 = 0;
        let mut fake_rup_sum: u128 = 0;
        let mut fake_rup_cnt: u128 = 0;
        let mut ar1_rup_sum: u128 = 0;
        let mut ar1_rup_cnt: u128 = 0;
        let mut lock_rup_sum: u128 = 0;
        let mut lock_rup_cnt: u128 = 0;
        let mut rup_p_sum: u128 = 0;
        let mut rup_sig_sum: u128 = 0;
        let mut rup_cnt: u128 = 0;

        let mut calm_eq_sum: u128 = 0;
        let mut calm_rup_sum: u128 = 0;
        let mut calm_sig_sum: u128 = 0;
        let mut calm_cell_cnt: u128 = 0;
        let mut calm_e_sum: u128 = 0;
        let mut calm_e_cnt: u128 = 0;

        let mut starve_norm_sig_sum: u128 = 0;
        let mut starve_norm_cnt: u128 = 0;
        let mut starve_dark_sig_sum: u128 = 0;
        let mut starve_dark_cnt: u128 = 0;

        let mut lead_sum_x10: u64 = 0;
        let mut lead_cnt: u64 = 0;
        let mut law1_breaches: u64 = 0;

        for ep in &test_eps {
            let mut eng = InferenceEngine::with_mask(&seed, spec.mask);
            let mut st = eng.export_stasis(0);
            st.calibrator.expert_weights_q14 = trained_w;
            st.calibrator.pav4_tilt_q14 = trained_tilt;
            st.calibrator.pav4_fisher_q14 = trained_fisher;
            eng.restore_from_stasis(&seed, &st, 0);

            let mut first_pre: Option<usize> = None;
            let mut first_rup_true: Option<usize> = None;

            for t in 0..ep.snaps.len() {
                let snap = eng.step_dynamics(&seed, &ep.snaps[t], ep.obs_conf_q14[t]);

                // Strict Law 1 audit on every single output
                for f in 0..NUM_FIELDS {
                    let p = snap.field_probs_q14(f);
                    let s: i32 = p.iter().map(|&x| x as i32).sum();
                    if s != Q14_ONE || p.iter().any(|&x| x < 1 || x > LAW1_MAX_PROB_Q14) {
                        law1_breaches += 1;
                    }
                }

                if ep.kind == EpisodeKind::Starvation {
                    if (12..22).contains(&t) {
                        for f in 0..NUM_FIELDS {
                            starve_norm_sig_sum +=
                                snap.calibrator.fields[f].rupture_epistemic_std_q14 as u128;
                            starve_norm_cnt += 1;
                        }
                    } else if (28..38).contains(&t) {
                        for f in 0..NUM_FIELDS {
                            starve_dark_sig_sum +=
                                snap.calibrator.fields[f].rupture_epistemic_std_q14 as u128;
                            starve_dark_cnt += 1;
                        }
                    }
                    continue;
                }

                if ep.kind == EpisodeKind::ProgressiveTip || ep.kind == EpisodeKind::CoupledLockin {
                    if first_rup_true.is_none() && ep.y_true[t].contains(&RegimeId::SystemicRupture)
                    {
                        first_rup_true = Some(t);
                    }
                    if first_pre.is_none()
                        && t >= 15
                        && matches!(
                            snap.verdict,
                            GateVerdict::PreTippingAlert | GateVerdict::SystemicRupture
                        )
                    {
                        first_pre = Some(t);
                    }
                }

                if t < WARMUP_TICKS {
                    continue;
                }

                for f in 0..NUM_FIELDS {
                    let p = snap.field_probs_q14(f);
                    let y = ep.y_true[t][f];
                    brier_sum += brier_score_q14(&p, y) as u128;
                    nll_sum += capped_log_loss_q14(&p, y, 10 * Q14_ONE) as u128;
                    eval_cnt += 1;

                    let p_rup = p[RegimeId::SystemicRupture.index()];
                    let p_elev = (p[RegimeId::PreTipping.index()] as i32) + (p_rup as i32);
                    auroc_rup.push((p_rup, y == RegimeId::SystemicRupture));
                    ece_elev.push((p_elev, y >= RegimeId::PreTipping));

                    if y == RegimeId::SystemicRupture {
                        rup_p_sum += p_rup as u128;
                        rup_sig_sum += snap.calibrator.fields[f].rupture_epistemic_std_q14 as u128;
                        rup_cnt += 1;
                        if ep.kind == EpisodeKind::CoupledLockin {
                            lock_rup_sum += p_rup as u128;
                            lock_rup_cnt += 1;
                        }
                    }
                }

                if matches!(
                    ep.kind,
                    EpisodeKind::Calm | EpisodeKind::Ar1Trap | EpisodeKind::TransientFakeout
                ) {
                    calm_tot += 1;
                    if snap.verdict == GateVerdict::SystemicRupture {
                        calm_fp += 1;
                    }
                    let max_r = (0..NUM_FIELDS)
                        .map(|f| snap.field_probs_q14(f)[RegimeId::SystemicRupture.index()] as u128)
                        .max()
                        .unwrap_or(0);
                    if ep.kind == EpisodeKind::TransientFakeout {
                        fake_rup_sum += max_r;
                        fake_rup_cnt += 1;
                    } else if ep.kind == EpisodeKind::Ar1Trap {
                        ar1_rup_sum += max_r;
                        ar1_rup_cnt += 1;
                    } else if ep.kind == EpisodeKind::Calm {
                        for f in 0..NUM_FIELDS {
                            let fs = &snap.calibrator.fields[f];
                            calm_eq_sum += fs.calibrated_probs_q14[0] as u128;
                            calm_rup_sum += fs.calibrated_probs_q14[3] as u128;
                            calm_sig_sum += fs.rupture_epistemic_std_q14 as u128;
                            calm_cell_cnt += 1;

                            let le = snap.detector.fields[f].log_e_q14;
                            let e_q14 = if le <= 0 {
                                exp_neg_q14((-le) as u32) as u128
                            } else {
                                Q14_ONE as u128 * 2
                            };
                            calm_e_sum += e_q14;
                            calm_e_cnt += 1;
                        }
                    }
                }
            }

            if (ep.kind == EpisodeKind::ProgressiveTip || ep.kind == EpisodeKind::CoupledLockin)
                && let Some(tr) = first_rup_true
            {
                let lead = first_pre.map(|tp| tr.saturating_sub(tp)).unwrap_or(0) as u64;
                lead_sum_x10 += lead * 10;
                lead_cnt += 1;
            }
        }

        let brier_x10000 = round_div_u128(brier_sum * 10_000, eval_cnt * (Q14_ONE as u128)) as u64;
        let nll_x10000 = round_div_u128(nll_sum * 10_000, eval_cnt * (Q14_ONE as u128)) as u64;
        let ece_x10000 = compute_ece_x10000(&ece_elev);
        let auroc_x10000 = compute_auroc_x10000(&mut auroc_rup);
        let lead_x10 = round_div_u128(lead_sum_x10 as u128, lead_cnt.max(1) as u128) as u64;
        let fp_pct_x10 = round_div_u128((calm_fp as u128) * 1_000, calm_tot.max(1) as u128) as u64;
        let fake_mean_q14 = round_div_u128(fake_rup_sum, fake_rup_cnt.max(1)) as u64;
        let lock_mean_q14 = round_div_u128(lock_rup_sum, lock_rup_cnt.max(1)) as u64;
        let rup_mean_q14 = round_div_u128(rup_p_sum, rup_cnt.max(1)) as u64;
        let rup_sig_q14 = round_div_u128(rup_sig_sum, rup_cnt.max(1)) as u64;

        println!(
            "{:<31} | {:>6} | {:>6} | {:>6} | {:>7} | {:>3}.{} | {:>3}.{}% | {:>6} | {:>6} | {} +- {}",
            spec.label,
            fmt_x10000(brier_x10000),
            fmt_x10000(nll_x10000),
            fmt_x10000(ece_x10000),
            fmt_x10000(auroc_x10000),
            lead_x10 / 10,
            lead_x10 % 10,
            fp_pct_x10 / 10,
            fp_pct_x10 % 10,
            fmt_pct_x100(fake_mean_q14),
            fmt_pct_x10(lock_mean_q14),
            fmt_pct_x10(rup_mean_q14),
            fmt_pct_x10(rup_sig_q14).trim(),
        );

        assert_eq!(
            law1_breaches, 0,
            "Law 1 invariant breached {} times in {}",
            law1_breaches, spec.label
        );

        if spec.mask == OperatorMask::FULL {
            let calm_eq_q14 = round_div_u128(calm_eq_sum, calm_cell_cnt.max(1)) as u64;
            let calm_rup_q14 = round_div_u128(calm_rup_sum, calm_cell_cnt.max(1)) as u64;
            let calm_sig_q14 = round_div_u128(calm_sig_sum, calm_cell_cnt.max(1)) as u64;
            let ar1_mean_q14 = round_div_u128(ar1_rup_sum, ar1_rup_cnt.max(1)) as u64;
            let calm_e_x10000 =
                round_div_u128(calm_e_sum * 10_000, calm_e_cnt.max(1) * (Q14_ONE as u128)) as u64;
            let st_norm_q14 = round_div_u128(starve_norm_sig_sum, starve_norm_cnt.max(1)) as u64;
            let st_dark_q14 = round_div_u128(starve_dark_sig_sum, starve_dark_cnt.max(1)) as u64;

            println!(
                "------------------------------------------------------------------------------------------------------------------------"
            );
            println!(
                "FULL Diagnostics | Calm: P(Eq)={} | P(Rup)={} +- {} | AR1-Trap max P(Rup)={}",
                fmt_pct_x10(calm_eq_q14).trim(),
                fmt_pct_x100(calm_rup_q14),
                fmt_pct_x100(calm_sig_q14),
                fmt_pct_x100(ar1_mean_q14),
            );
            println!(
                "FULL Diagnostics | H0 Calm Mean E_t = {} (<= 1.0000) | Starvation sigma: {} -> {} | Law-1 Breaches: {}",
                fmt_x10000(calm_e_x10000),
                fmt_pct_x100(st_norm_q14),
                fmt_pct_x100(st_dark_q14),
                law1_breaches,
            );
            let mut mean_w = [0i64; NUM_EXPERTS];
            let mut mean_t = [0i64; NUM_PAV4_STRATA];
            for f in 0..NUM_FIELDS {
                for k in 0..NUM_EXPERTS {
                    mean_w[k] += trained_w[f][k] as i64;
                }
                for m in 0..NUM_PAV4_STRATA {
                    mean_t[m] += trained_tilt[f][m] as i64;
                }
            }
            println!(
                "FULL Learned     | Mean Hedge w (Q1.14): [{}, {}, {}, {}] | Mean PAV-4 tilts (Q1.14): [{}, {}, {}, {}]",
                mean_w[0] / NUM_FIELDS as i64,
                mean_w[1] / NUM_FIELDS as i64,
                mean_w[2] / NUM_FIELDS as i64,
                mean_w[3] / NUM_FIELDS as i64,
                mean_t[0] / NUM_FIELDS as i64,
                mean_t[1] / NUM_FIELDS as i64,
                mean_t[2] / NUM_FIELDS as i64,
                mean_t[3] / NUM_FIELDS as i64,
            );
        }
    }
    let _ = Q14_ONE_I16;
    let _ = NUM_REGIMES;
    println!(
        "========================================================================================================================"
    );
}
