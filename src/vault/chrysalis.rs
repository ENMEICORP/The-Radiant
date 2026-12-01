//! Brick 7C: Sovereign Self-Evolution (`Chrysalis`), Immutable `Gen0Anchor` Drift-Clip,
//! Single-Binary `Godzilla-Tail` Envelope (`--pack-godzilla`), and Crash-Safe Atomic Molt.
//!
//! Architecture invariants:
//! - **Immutable Genesis (`Gen0Anchor`)**: `generation == 0` sealed seeds cannot be mutated
//!   in place. Derived candidates (`generation >= 1`) must preserve `gen0_anchor.verify_digest()`,
//!   stay strictly within `+-15%` of `Gen0Anchor` across all mutable genome parameters, keep
//!   all structural zeros (`14/56` zero Hawkes couplings) permanently zero, and remain strictly
//!   subcritical in equilibrium (`rho(A_base) < 0.85`).
//! - **Strict Ville Gate (`Eq. 12`)**: No candidate genome is ever promoted unless it strictly
//!   beats the incumbent on the regime-stratified Vitter coreset under the predictable Brier
//!   betting supermartingale (`ln(160)` nominal, `ln(800)` during Eq. 17 auto-audit drift).
//! - **Single-Binary `Godzilla-Tail` Envelope**:
//!   `[Static Binary] | [3x TMR ArmorSuperblock (384B)] | [frame_count u64 (8B)] |`
//!   `[2D-RS(255,223)+TMR Seed SuperFrames] | [4 KiB RS+BLAKE3 Vault Sectors (<= 10 GiB)] |`
//!   `[3x TMR TailAnchor (192B) @ EOF]`.
//!   `frame_count` is cross-derived from `ArmorSuperblock::seed_len` (`3x TMR + BLAKE3`),
//!   eliminating any non-TMR single point of failure in the critical envelope geometry.
//! - **Crash-Safe Atomic Self-Molt & Zero Stray Files**: Staged rewrites verify full tail &
//!   seed decodability before swapping via `.radiant.tomb` / `.radiant.molt.tmp`, with automatic
//!   crash recovery and post-molt sidecar cleanup.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::dynamics::{DynamicsEngine, HawkesInput};
use crate::inference::InferenceEngine;
use crate::math::fixed::{Q14_ONE, Q14_ONE_I16, round_shift14_i64};
use crate::ontology::taxonomy::NUM_FIELDS;
use crate::seed::{NUM_REGIMES, RadiantSeed, SeedError};
use crate::vault::armor::{
    ArmorError, ArmorSuperblock, ChrysalisPhase, EncodedSuperFrame, HealReport, MAX_VAULT_BYTES,
    SECTOR_SIZE, SUPERBLOCK_SIZE, SUPERFRAME_DIR_BYTES, SUPERFRAME_PAYLOAD_CAP,
    SUPERFRAME_TOTAL_SECTORS, TAIL_TMR_SIZE, TailAnchor,
};
use crate::vault::audit::{
    AUTO_AUDIT_MOLT_THRESH_Q40, BettingPromotionReport, MIN_BETTING_EPISODES, PROMO_DELTA0_Q14,
    PROMO_E_THRESH_AUTO_AUDIT_Q14, PROMO_E_THRESH_Q14, StratifiedVitterCoreset,
    evaluate_brier_betting_promotion,
};
use crate::vault::crypto::{
    CryptoError, SecretBytes, hash_executable_prefix, is_binary_bound_envelope,
    is_encrypted_envelope, open_binary_bound_envelope, open_encrypted_envelope,
    seal_binary_bound_envelope, zeroize_bytes,
};
use crate::vault::state::VaultStateError;

/// Exact on-disk byte size of one 2D-RS(255,223)+TMR SuperFrame (`3*8224 + 255*4096 = 1_069_152 B`).
pub const SUPERFRAME_DISK_BYTES: u64 =
    (SUPERFRAME_DIR_BYTES as u64 * 3) + (SUPERFRAME_TOTAL_SECTORS as u64 * SECTOR_SIZE as u64);

/// Periodic secular self-evolution check interval (`548` days ~ `18` months).
pub const PERIODIC_MOLT_INTERVAL_SECS: u64 = 548 * 86_400;

/// Maximum permissible equilibrium Hawkes spectral radius (`0.85 = 13_926` in `Q1.14`) for any
/// evolved candidate genome (hard subcriticality safety invariant).
pub const MAX_BASE_SPECTRAL_RADIUS_Q14: i32 = 13_926;

/// Maximum permitted relative drift from `Gen0Anchor`: `+-15%` (`2_458 / 16_384`).
const GEN0_DRIFT_FRAC_Q14: i64 = 2_458;

/// Minimum absolute leeway on near-zero prior log-odds entries (`0.0625` nats = `1_024` Q1.14).
const GEN0_LOGODDS_MIN_BAND_Q14: i32 = 1_024;

/// Seed SuperFrame armor flags tag (`'S'`).
pub const SEED_SUPERFRAME_FLAGS: u32 = 0x53;
/// SuperFrame flags for a binary-bound (`RDT_BND1`) zero-prompt encrypted seed.
pub const SEED_BOUND_SUPERFRAME_FLAGS: u32 = SEED_SUPERFRAME_FLAGS | 0x0100;

/// Encryption / packaging mode detected inside an attached Godzilla-Tail seed payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedTailMode {
    PublicPlaintext,
    BinaryBound,
    PassphraseEncrypted,
}

/// Errors emitted by Chrysalis self-evolution, Godzilla envelope I/O, or atomic molt operations.
#[derive(Debug)]
pub enum ChrysalisError {
    Io(io::Error),
    Armor(ArmorError),
    Seed(SeedError),
    VaultState(VaultStateError),
    Gen0AnchorTampered,
    SupercriticalBaseGenome { rho_q14: i32 },
    NoTailAttached,
    CorruptStagedImage(&'static str),
    Crypto(CryptoError),
}

impl From<io::Error> for ChrysalisError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<ArmorError> for ChrysalisError {
    fn from(e: ArmorError) -> Self {
        Self::Armor(e)
    }
}

impl From<SeedError> for ChrysalisError {
    fn from(e: SeedError) -> Self {
        Self::Seed(e)
    }
}

impl From<VaultStateError> for ChrysalisError {
    fn from(e: VaultStateError) -> Self {
        Self::VaultState(e)
    }
}

impl From<CryptoError> for ChrysalisError {
    fn from(e: CryptoError) -> Self {
        Self::Crypto(e)
    }
}

// =========================================================================
// 1. GEN0 ANCHOR INVARIANT GUARD & DRIFT-CLIP (+-15%, ZERO LOCK, SUBCRITICAL)
// =========================================================================

#[inline]
fn clip_i16_within_gen0(val: i16, anchor: i16, min_lo: i16, max_hi: i16) -> i16 {
    if anchor == 0 {
        return 0;
    }
    let a = anchor as i64;
    let delta = round_shift14_i64(a.abs() * GEN0_DRIFT_FRAC_Q14).max(1) as i64;
    let lo = (a - delta).max(min_lo as i64);
    let hi = (a + delta).min(max_hi as i64);
    (val as i64).clamp(lo, hi) as i16
}

#[inline]
fn clip_logodds_within_gen0(val: i32, anchor: i32) -> i32 {
    let delta = (round_shift14_i64((anchor as i64).abs() * GEN0_DRIFT_FRAC_Q14))
        .max(GEN0_LOGODDS_MIN_BAND_Q14);
    let lo = anchor.saturating_sub(delta).max(-80_000);
    let hi = anchor.saturating_add(delta).min(80_000);
    val.clamp(lo, hi)
}

/// Enforces all hard evolutionary safety invariants on a candidate [`RadiantSeed`]:
///
/// 1. `cand.gen0_anchor.verify_digest()` must pass (immutable BLAKE3 genesis seal).
/// 2. `cand.ensure_mutable_for_evolution()` must pass (`generation >= 1`).
/// 3. All mutable genome fields are strictly clipped within `+-15%` of `Gen0Anchor`.
/// 4. All structural zeros in `Gen0Anchor::hawkes_base_q14` and `hawkes_stress_gain_q14`
///    remain strictly `0` (preserving ontological sparsity `14/56`).
/// 5. Equilibrium spectral radius `rho(A_base)` must remain strictly subcritical (`< 0.85`).
pub fn validate_and_clip_candidate_to_gen0(cand: &mut RadiantSeed) -> Result<i32, ChrysalisError> {
    if !cand.gen0_anchor.verify_digest() {
        return Err(ChrysalisError::Gen0AnchorTampered);
    }
    cand.ensure_mutable_for_evolution()?;

    let a = &cand.gen0_anchor;
    let g = &mut cand.genome;

    for dst in 0..NUM_FIELDS {
        for src in 0..NUM_FIELDS {
            g.hawkes_base_q14[dst][src] = clip_i16_within_gen0(
                g.hawkes_base_q14[dst][src],
                a.hawkes_base_q14[dst][src],
                0,
                Q14_ONE_I16,
            );
            g.hawkes_stress_gain_q14[dst][src] = clip_i16_within_gen0(
                g.hawkes_stress_gain_q14[dst][src],
                a.hawkes_stress_gain_q14[dst][src],
                0,
                Q14_ONE_I16,
            );
        }
        for r in 0..NUM_REGIMES {
            g.regime_prior_logodds_q14[dst][r] = clip_logodds_within_gen0(
                g.regime_prior_logodds_q14[dst][r],
                a.regime_prior_logodds_q14[dst][r],
            );
        }
    }

    g.csd_ar1_thresh_q14 =
        clip_i16_within_gen0(g.csd_ar1_thresh_q14, a.csd_ar1_thresh_q14, 4_096, 15_564);
    g.szegedy_coin_bias_q14 = clip_i16_within_gen0(
        g.szegedy_coin_bias_q14,
        a.szegedy_coin_bias_q14,
        2_048,
        14_336,
    );
    g.silence_gate_q14 = clip_i16_within_gen0(g.silence_gate_q14, a.silence_gate_q14, 512, 12_288);

    // Verify equilibrium subcriticality directly through Brick 4 Hawkes physics.
    let calm_probe = DynamicsEngine::new().step(cand, &HawkesInput::zero(1_700_000_000));
    let rho_q14 = calm_probe.hawkes.rho_eff_q14;
    if rho_q14 >= MAX_BASE_SPECTRAL_RADIUS_Q14 {
        return Err(ChrysalisError::SupercriticalBaseGenome { rho_q14 });
    }
    Ok(rho_q14)
}

// =========================================================================
// 2. EQ. 12 TRIGGER POLICY & CORESET-VALIDATED GENOME SELF-EVOLUTION
// =========================================================================

/// Reason why a Chrysalis self-evolution cycle was initiated.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChrysalisTrigger {
    #[default]
    None = 0,
    ManualArchitectRequest = 1,
    AutoAuditDrift = 2,
    PeriodicSecularMolt = 3,
}

/// Evaluates whether a Chrysalis evolution audit should trigger on the current cycle.
pub fn evaluate_chrysalis_trigger(
    now_utc_s: u64,
    last_molt_utc_s: u64,
    coreset_len: usize,
    auto_audit_e_q40: u64,
    auto_audit_molt_pending: bool,
    manual_request: bool,
) -> ChrysalisTrigger {
    if manual_request && coreset_len >= MIN_BETTING_EPISODES {
        return ChrysalisTrigger::ManualArchitectRequest;
    }
    if (auto_audit_molt_pending || auto_audit_e_q40 >= AUTO_AUDIT_MOLT_THRESH_Q40)
        && coreset_len >= MIN_BETTING_EPISODES
    {
        return ChrysalisTrigger::AutoAuditDrift;
    }
    if coreset_len >= MIN_BETTING_EPISODES
        && now_utc_s.saturating_sub(last_molt_utc_s) >= PERIODIC_MOLT_INTERVAL_SECS
    {
        return ChrysalisTrigger::PeriodicSecularMolt;
    }
    ChrysalisTrigger::None
}

/// Generates a deterministic, `Gen0Anchor`-clipped candidate [`RadiantSeed`] guided by
/// realized-regime residuals in the [`StratifiedVitterCoreset`].
pub fn propose_candidate_genome(
    base: &RadiantSeed,
    coreset: &StratifiedVitterCoreset,
    proposal_index: u32,
) -> Result<RadiantSeed, ChrysalisError> {
    let mut cand = base.clone();
    cand.generation = base.generation.saturating_add(1);
    cand.genome.generation = cand.generation;

    // Accumulate signed regime residuals (observed indicator - baseline prob) per field & regime.
    let mut grad_logodds = [[0i64; NUM_REGIMES]; NUM_FIELDS];
    let mut counts = [0i64; NUM_FIELDS];
    for ep in &coreset.episodes {
        let f = ep.field.index();
        let y = ep.realized.index();
        counts[f] += 1;
        for r in 0..NUM_REGIMES {
            let target = if r == y { Q14_ONE as i64 } else { 0 };
            grad_logodds[f][r] += target - (ep.baseline_probs_q14[r] as i64);
        }
    }

    // Deterministic step-size & perturbation schedule indexed by proposal_index.
    let step_scale_q14: i64 = match proposal_index % 4 {
        0 => 4_096,  // 0.25x empirical residual step
        1 => 8_192,  // 0.50x empirical residual step
        2 => 12_288, // 0.75x empirical residual step
        _ => 6_144,  // 0.375x + mild Hawkes coupling tilt
    };

    for f in 0..NUM_FIELDS {
        if counts[f] > 0 {
            for r in 0..NUM_REGIMES {
                let mean_err = grad_logodds[f][r] / counts[f];
                let step = round_shift14_i64(mean_err * step_scale_q14);
                cand.genome.regime_prior_logodds_q14[f][r] =
                    cand.genome.regime_prior_logodds_q14[f][r].saturating_add(step);
            }
        }
    }

    // Mild deterministic coupling exploration on proposal_index >= 1 (respecting all structural zeros).
    if proposal_index > 0 {
        let mult_q14: i64 = match proposal_index % 3 {
            1 => 17_039, // +4%
            2 => 15_729, // -4%
            _ => 16_712, // +2%
        };
        for dst in 0..NUM_FIELDS {
            for src in 0..NUM_FIELDS {
                let base_v = cand.genome.hawkes_base_q14[dst][src];
                if base_v != 0 {
                    cand.genome.hawkes_base_q14[dst][src] =
                        round_shift14_i64((base_v as i64) * mult_q14) as i16;
                }
            }
        }
    }

    let _ = validate_and_clip_candidate_to_gen0(&mut cand)?;
    Ok(cand)
}

/// Evaluates `cand` against `base` on the chronological sequence of [`StratifiedVitterCoreset`]
/// episodes by replaying physical impulses through Brick 4 + Brick 5 and running the Eq. 12
/// predictable Brier betting supermartingale.
pub fn evaluate_candidate_on_coreset(
    base: &RadiantSeed,
    cand: &RadiantSeed,
    coreset: &StratifiedVitterCoreset,
    delta0_q14: i32,
    threshold_q14: i32,
) -> Result<BettingPromotionReport, ChrysalisError> {
    let mut eps = coreset.episodes.clone();
    eps.sort_by_key(|e| e.timestamp_s);

    let mut dyn_base = DynamicsEngine::new();
    let mut inf_base = InferenceEngine::from_seed(base);
    let mut dyn_cand = DynamicsEngine::new();
    let mut inf_cand = InferenceEngine::from_seed(cand);

    let mut base_probs = Vec::with_capacity(eps.len());
    let mut cand_probs = Vec::with_capacity(eps.len());
    let mut outcomes = Vec::with_capacity(eps.len());

    for ep in &eps {
        let mut input = HawkesInput::zero(ep.timestamp_s);
        let f = ep.field.index();
        input.shock_q14[f] = ep.shock_q14.max(0);
        input.damper_q14[f] = ep.damper_q14.max(0);

        let db = dyn_base.step(base, &input);
        let ib = inf_base.step_dynamics(base, &db, Q14_ONE_I16);

        let dc = dyn_cand.step(cand, &input);
        let ic = inf_cand.step_dynamics(cand, &dc, Q14_ONE_I16);

        base_probs.push(ib.field_probs_q14(f));
        cand_probs.push(ic.field_probs_q14(f));
        outcomes.push(ep.realized);
    }

    Ok(evaluate_brier_betting_promotion(
        &base_probs,
        &cand_probs,
        &outcomes,
        delta0_q14,
        threshold_q14,
    ))
}

/// Outcome of a complete Chrysalis evolution evaluation cycle.
#[derive(Clone, Debug)]
pub struct EvolutionOutcome {
    pub trigger: ChrysalisTrigger,
    pub proposals_tested: u32,
    pub best_report: BettingPromotionReport,
    pub promoted_seed: Option<RadiantSeed>,
}

/// Runs a multi-proposal Eq. 12 self-evolution cycle against `coreset`, promoting a candidate
/// **only** if it satisfies every `Gen0Anchor` safety guard AND strictly crosses the Ville
/// predictable Brier betting threshold (`ln(160)` nominal, `ln(800)` under Auto-Audit drift).
pub fn run_chrysalis_evolution(
    base: &RadiantSeed,
    coreset: &StratifiedVitterCoreset,
    trigger: ChrysalisTrigger,
    num_proposals: u32,
) -> Result<EvolutionOutcome, ChrysalisError> {
    let threshold = if trigger == ChrysalisTrigger::AutoAuditDrift {
        PROMO_E_THRESH_AUTO_AUDIT_Q14
    } else {
        PROMO_E_THRESH_Q14
    };

    let mut best_report = BettingPromotionReport {
        threshold_q14: threshold,
        ..Default::default()
    };
    let mut best_seed: Option<RadiantSeed> = None;
    let mut tested = 0u32;

    for idx in 0..num_proposals.max(1) {
        let cand = match propose_candidate_genome(base, coreset, idx) {
            Ok(c) => c,
            Err(_) => continue,
        };
        let rep = evaluate_candidate_on_coreset(base, &cand, coreset, PROMO_DELTA0_Q14, threshold)?;
        tested += 1;
        if tested == 1 || rep.log_wealth_q14 > best_report.log_wealth_q14 {
            best_report = rep;
            if rep.promoted {
                best_seed = Some(cand);
            }
        } else if rep.promoted && best_seed.is_none() {
            best_report = rep;
            best_seed = Some(cand);
        }
    }

    Ok(EvolutionOutcome {
        trigger,
        proposals_tested: tested,
        best_report,
        promoted_seed: best_seed,
    })
}

// =========================================================================
// 3. SINGLE-BINARY GODZILLA-TAIL ENVELOPE (--pack-godzilla & IN-PLACE VAULT)
// =========================================================================

/// Verified geometry of a Godzilla-Tail appended to a standalone Radiant executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachedTailLayout {
    pub anchor: TailAnchor,
    pub superblock: ArmorSuperblock,
    pub frame_count: usize,
    pub frames_offset: u64,
    pub tail_tmr_diffs: usize,
    pub superblock_tmr_diffs: usize,
}

/// Locates and TMR+BLAKE3 verifies the attached Godzilla-Tail at EOF of `bin_path`.
/// Returns `Ok(None)` if `bin_path` is a plain unpacked executable with no tail.
pub fn locate_self_tail(bin_path: &Path) -> Result<Option<AttachedTailLayout>, ChrysalisError> {
    let mut f = File::open(bin_path)?;
    let file_len = f.metadata()?.len();
    if file_len < TAIL_TMR_SIZE as u64 {
        return Ok(None);
    }

    f.seek(SeekFrom::End(-(TAIL_TMR_SIZE as i64)))?;
    let mut tail_buf = [0u8; TAIL_TMR_SIZE];
    f.read_exact(&mut tail_buf)?;
    let (anchor, tail_diffs) = match TailAnchor::decode_tmr(&tail_buf) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };

    let sb_end = anchor
        .superblock_offset
        .saturating_add(SUPERBLOCK_SIZE as u64 * 3)
        .saturating_add(8);
    if sb_end > file_len {
        return Err(ChrysalisError::Armor(ArmorError::InvalidGeometry(
            "superblock out of bounds",
        )));
    }

    f.seek(SeekFrom::Start(anchor.superblock_offset))?;
    let mut sb_copies = [[0u8; SUPERBLOCK_SIZE]; 3];
    for c in &mut sb_copies {
        f.read_exact(c)?;
    }
    let (sb, sb_diffs) = ArmorSuperblock::decode_tmr(&sb_copies)?;

    // Derive frame_count strictly from TMR+BLAKE3-protected sb.seed_len (zero non-TMR SPOF).
    if sb.seed_len == 0 || (sb.seed_len % SUPERFRAME_DISK_BYTES) != 0 {
        return Err(ChrysalisError::Armor(ArmorError::InvalidGeometry(
            "seed_len is not a nonzero multiple of SUPERFRAME_DISK_BYTES",
        )));
    }
    let frame_count = (sb.seed_len / SUPERFRAME_DISK_BYTES) as usize;
    let frames_offset = sb.seed_offset;
    let expected_vault_end = sb.vault_offset.saturating_add(sb.vault_bytes);
    if frames_offset != sb_end
        || frames_offset.saturating_add(sb.seed_len) != sb.vault_offset
        || expected_vault_end.saturating_add(TAIL_TMR_SIZE as u64) > file_len
    {
        return Err(ChrysalisError::Armor(ArmorError::InvalidGeometry(
            "inconsistent Godzilla-Tail section bounds",
        )));
    }

    Ok(Some(AttachedTailLayout {
        anchor,
        superblock: sb,
        frame_count,
        frames_offset,
        tail_tmr_diffs: tail_diffs,
        superblock_tmr_diffs: sb_diffs,
    }))
}

fn read_superframes(
    bin_path: &Path,
    layout: &AttachedTailLayout,
) -> Result<Vec<EncodedSuperFrame>, ChrysalisError> {
    let f = File::open(bin_path)?;
    let mut r = BufReader::with_capacity(2 * 1024 * 1024, f);
    r.seek(SeekFrom::Start(layout.frames_offset))?;
    let mut frames = Vec::with_capacity(layout.frame_count);
    for _ in 0..layout.frame_count {
        let mut dir_tmr = [[0u8; SUPERFRAME_DIR_BYTES]; 3];
        for d in &mut dir_tmr {
            r.read_exact(d)?;
        }
        let mut sectors = vec![[0u8; SECTOR_SIZE]; SUPERFRAME_TOTAL_SECTORS];
        for s in &mut sectors {
            r.read_exact(s)?;
        }
        frames.push(EncodedSuperFrame { dir_tmr, sectors });
    }
    Ok(frames)
}

/// Extracts, 2D-RS(255,223)+TMR heals, and `BLAKE3`-verifies the embedded [`RadiantSeed`] from
/// a Godzilla-packed executable.
pub fn extract_armored_seed(
    bin_path: &Path,
) -> Result<(RadiantSeed, AttachedTailLayout, Vec<HealReport>), ChrysalisError> {
    let layout = locate_self_tail(bin_path)?.ok_or(ChrysalisError::NoTailAttached)?;
    let mut frames = read_superframes(bin_path, &layout)?;
    let (seed, reports) = RadiantSeed::decode_armored_frames(&mut frames)?;
    if seed.blake3_digest() != layout.superblock.seed_blake3 {
        return Err(ChrysalisError::Seed(SeedError::DigestMismatch));
    }
    Ok((seed, layout, reports))
}

/// Reads all append-only `4096`-byte Vault sectors stored in the Godzilla-Tail.
pub fn read_raw_vault_sectors(
    bin_path: &Path,
    layout: &AttachedTailLayout,
) -> Result<Vec<[u8; SECTOR_SIZE]>, ChrysalisError> {
    let n_sectors = (layout.superblock.vault_bytes / (SECTOR_SIZE as u64)) as usize;
    let mut sectors = Vec::with_capacity(n_sectors);
    if n_sectors == 0 {
        return Ok(sectors);
    }
    let mut f = File::open(bin_path)?;
    f.seek(SeekFrom::Start(layout.superblock.vault_offset))?;
    for _ in 0..n_sectors {
        let mut buf = [0u8; SECTOR_SIZE];
        f.read_exact(&mut buf)?;
        sectors.push(buf);
    }
    Ok(sectors)
}

/// Assembles a complete single-binary Godzilla-Tail image in memory:
/// `[static_bin] | [3x TMR Superblock] | [frame_count] | [2D-RS Seed] | [Vault] | [3x TMR Tail]`.
pub fn assemble_godzilla_image(
    static_bin: &[u8],
    seed: &RadiantSeed,
    vault_sectors: &[[u8; SECTOR_SIZE]],
    phase: ChrysalisPhase,
    epoch_audits: u64,
) -> Result<Vec<u8>, ChrysalisError> {
    let vault_bytes = (vault_sectors.len() as u64).saturating_mul(SECTOR_SIZE as u64);
    if vault_bytes > MAX_VAULT_BYTES {
        return Err(ChrysalisError::Armor(ArmorError::VaultCapReached {
            current: 0,
            attempted: vault_bytes,
            cap: MAX_VAULT_BYTES,
        }));
    }

    let frames = seed.encode_armored_frames(0, SEED_SUPERFRAME_FLAGS)?;
    let seed_len = (frames.len() as u64).saturating_mul(SUPERFRAME_DISK_BYTES);
    let static_end = static_bin.len() as u64;
    let superblock_offset = static_end;
    let frames_offset = superblock_offset + (SUPERBLOCK_SIZE as u64 * 3) + 8;

    let mut sb = ArmorSuperblock::new(
        seed.generation,
        frames_offset,
        seed_len,
        seed.blake3_digest(),
    );
    sb.vault_bytes = vault_bytes;
    sb.chrysalis_phase = phase;
    sb.epoch_audits = epoch_audits;

    let total_tail_bytes =
        (SUPERBLOCK_SIZE as u64 * 3) + 8 + seed_len + vault_bytes + (TAIL_TMR_SIZE as u64);
    let anchor = TailAnchor {
        static_binary_end: static_end,
        superblock_offset,
        total_tail_bytes,
        generation: seed.generation,
    };

    let sb_bytes = sb.to_bytes();
    let tail_tmr = anchor.encode_tmr();
    let total_len = (static_end + total_tail_bytes) as usize;
    let mut out = Vec::with_capacity(total_len);

    out.extend_from_slice(static_bin);
    for _ in 0..3 {
        out.extend_from_slice(&sb_bytes);
    }
    out.extend_from_slice(&(frames.len() as u64).to_le_bytes());
    for frame in &frames {
        for d in &frame.dir_tmr {
            out.extend_from_slice(d);
        }
        for s in &frame.sectors {
            out.extend_from_slice(s);
        }
    }
    for sec in vault_sectors {
        out.extend_from_slice(sec);
    }
    out.extend_from_slice(&tail_tmr);

    Ok(out)
}

/// Packs `seed` and `vault_sectors` onto `static_bin_path` (stripping any prior Godzilla-Tail
/// automatically so re-packing is idempotent), writes `output_path`, and verifies the tail.
pub fn pack_godzilla_file(
    static_bin_path: &Path,
    output_path: &Path,
    seed: &RadiantSeed,
    vault_sectors: &[[u8; SECTOR_SIZE]],
) -> Result<AttachedTailLayout, ChrysalisError> {
    let static_end = match locate_self_tail(static_bin_path)? {
        Some(layout) => layout.anchor.static_binary_end as usize,
        None => fs::metadata(static_bin_path)?.len() as usize,
    };
    let mut static_bin = vec![0u8; static_end];
    {
        let mut f = File::open(static_bin_path)?;
        f.read_exact(&mut static_bin)?;
    }

    let img = assemble_godzilla_image(&static_bin, seed, vault_sectors, ChrysalisPhase::Idle, 0)?;
    {
        let mut out = File::create(output_path)?;
        out.write_all(&img)?;
        out.sync_all()?;
    }
    locate_self_tail(output_path)?.ok_or(ChrysalisError::CorruptStagedImage(
        "packed output missing tail",
    ))
}

/// Appends new `4096`-byte Vault sectors in-place inside a Godzilla-packed executable (zero
/// external files created), enforcing the strict `10 GiB` cap and updating `3x TMR TailAnchor`
/// and `3x TMR ArmorSuperblock` with `sync_all()` barriers.
pub fn append_raw_vault_sectors(
    bin_path: &Path,
    new_sectors: &[[u8; SECTOR_SIZE]],
) -> Result<AttachedTailLayout, ChrysalisError> {
    let mut layout = locate_self_tail(bin_path)?.ok_or(ChrysalisError::NoTailAttached)?;
    if new_sectors.is_empty() {
        return Ok(layout);
    }
    let add_bytes = (new_sectors.len() as u64).saturating_mul(SECTOR_SIZE as u64);
    layout.superblock.check_append_capacity(add_bytes)?;

    let append_offset = layout
        .superblock
        .vault_offset
        .saturating_add(layout.superblock.vault_bytes);
    layout.superblock.record_vault_append(add_bytes)?;
    layout.anchor.total_tail_bytes = layout.anchor.total_tail_bytes.saturating_add(add_bytes);

    let sb_bytes = layout.superblock.to_bytes();
    let tail_tmr = layout.anchor.encode_tmr();

    // Fast path: direct in-place append when file is not image-locked by the host OS.
    if let Ok(mut f) = OpenOptions::new().read(true).write(true).open(bin_path) {
        // Step 1: Write new 4 KiB sectors + trailing 3x TMR TailAnchor at new EOF, then fsync.
        f.seek(SeekFrom::Start(append_offset))?;
        for sec in new_sectors {
            f.write_all(sec)?;
        }
        f.write_all(&tail_tmr)?;
        f.sync_all()?;

        // Step 2: Update 3x TMR ArmorSuperblock with updated vault_bytes, then fsync.
        f.seek(SeekFrom::Start(layout.anchor.superblock_offset))?;
        for _ in 0..3 {
            f.write_all(&sb_bytes)?;
        }
        f.sync_all()?;

        return Ok(layout);
    }

    // Live-executable fallback (Win32 ERROR_SHARING_VIOLATION / Linux ETXTBSY):
    // Stage updated binary into `.radiant.tomb`, verify tail, and atomically rename-swap.
    let mut prefix = vec![0u8; append_offset as usize];
    {
        let mut src_f = File::open(bin_path)?;
        src_f.read_exact(&mut prefix)?;
    }
    let sb_off = layout.anchor.superblock_offset as usize;
    for copy_i in 0..3 {
        let off = sb_off + copy_i * SUPERBLOCK_SIZE;
        prefix[off..off + SUPERBLOCK_SIZE].copy_from_slice(&sb_bytes);
    }

    let mut staged = Vec::with_capacity(prefix.len() + (add_bytes as usize) + TAIL_TMR_SIZE);
    staged.extend_from_slice(&prefix);
    for sec in new_sectors {
        staged.extend_from_slice(sec);
    }
    staged.extend_from_slice(&tail_tmr);

    let tomb = write_tomb_checkpoint(bin_path, &staged)?;
    let old = sidecar_path(bin_path, ".radiant.old");
    let _ = fs::remove_file(&old);
    if bin_path.exists() {
        fs::rename(bin_path, &old)?;
    }
    if let Err(e) = fs::rename(&tomb, bin_path) {
        if old.exists() && !bin_path.exists() {
            let _ = fs::rename(&old, bin_path);
        }
        return Err(ChrysalisError::Io(e));
    }
    // Succeeds immediately on Linux; on Windows cleaned automatically at next startup.
    let _ = fs::remove_file(&old);

    locate_self_tail(bin_path)?.ok_or(ChrysalisError::CorruptStagedImage(
        "post-swap executable failed tail verification",
    ))
}

// =========================================================================
// 4. CRASH-SAFE TOMB CHECKPOINT & ATOMIC SELF-MOLT (ZERO STRAY FILES)
// =========================================================================

fn sidecar_path(base_exe: &Path, suffix: &str) -> PathBuf {
    let mut s = base_exe.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

/// Writes a verified staged Godzilla image to `<target>.radiant.tomb` with `sync_all()` so
/// power loss mid-swap can recover cleanly on next boot.
pub fn write_tomb_checkpoint(
    target_exe: &Path,
    staged_image: &[u8],
) -> Result<PathBuf, ChrysalisError> {
    let tomb = sidecar_path(target_exe, ".radiant.tomb");
    {
        let mut f = File::create(&tomb)?;
        f.write_all(staged_image)?;
        f.sync_all()?;
    }
    // Verify the tomb image is a valid, self-contained Godzilla envelope before trusting it.
    if locate_self_tail(&tomb)?.is_none() {
        let _ = fs::remove_file(&tomb);
        return Err(ChrysalisError::CorruptStagedImage(
            "tomb checkpoint failed TailAnchor verification",
        ));
    }
    Ok(tomb)
}

/// Checks for an interrupted molt `.radiant.tomb` sidecar on boot; if valid, restores it
/// atomically onto `target_exe` and removes the tomb. Returns `true` if recovery occurred.
pub fn recover_from_tomb(target_exe: &Path) -> Result<bool, ChrysalisError> {
    let tomb = sidecar_path(target_exe, ".radiant.tomb");
    if !tomb.exists() {
        return Ok(false);
    }
    if locate_self_tail(&tomb)?.is_none() {
        let _ = fs::remove_file(&tomb);
        return Ok(false);
    }
    let old = sidecar_path(target_exe, ".radiant.old");
    let _ = fs::remove_file(&old);
    if target_exe.exists() {
        let _ = fs::rename(target_exe, &old);
    }
    fs::rename(&tomb, target_exe)?;
    let _ = fs::remove_file(&old);
    Ok(true)
}

/// Removes any transient molt/tomb/old sidecars next to `current_exe` to strictly enforce
/// the zero-stray-files sovereign binary law.
pub fn cleanup_stale_sidecars(current_exe: &Path) {
    for suffix in &[".radiant.old", ".radiant.molt.tmp", ".radiant.tomb"] {
        let p = sidecar_path(current_exe, suffix);
        if p.exists() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Atomically replaces `target_exe` with a verified `staged_image` (crash-safe via tomb +
/// verified `extract_armored_seed`), leaving zero stray sidecars on disk.
pub fn commit_atomic_self_molt(
    target_exe: &Path,
    staged_image: &[u8],
) -> Result<AttachedTailLayout, ChrysalisError> {
    let tomb = write_tomb_checkpoint(target_exe, staged_image)?;
    // Full 2D-RS + BLAKE3 verification of the staged seed before touching target_exe.
    let _ = extract_armored_seed(&tomb)?;

    let old = sidecar_path(target_exe, ".radiant.old");
    let _ = fs::remove_file(&old);
    if target_exe.exists() {
        fs::rename(target_exe, &old)?;
    }
    if let Err(e) = fs::rename(&tomb, target_exe) {
        // Rollback cleanly if swap failed.
        if old.exists() && !target_exe.exists() {
            let _ = fs::rename(&old, target_exe);
        }
        return Err(ChrysalisError::Io(e));
    }
    let _ = fs::remove_file(&old);
    cleanup_stale_sidecars(target_exe);

    locate_self_tail(target_exe)?.ok_or(ChrysalisError::CorruptStagedImage(
        "post-molt executable failed tail verification",
    ))
}

/// Encodes an arbitrary byte payload (`RDT_SD01`, `RDT_BND1`, or `RDT_ENC1`) into one or more
/// `2D-RS(255,223) + TMR` SuperFrames.
pub fn encode_raw_armored_frames(
    payload: &[u8],
    base_seq: u64,
    flags: u32,
) -> Result<Vec<EncodedSuperFrame>, ChrysalisError> {
    if payload.is_empty() {
        return Err(ChrysalisError::Seed(SeedError::EmptyPayload));
    }
    let mut frames = Vec::with_capacity(payload.len().div_ceil(SUPERFRAME_PAYLOAD_CAP).max(1));
    for (idx, chunk) in payload.chunks(SUPERFRAME_PAYLOAD_CAP).enumerate() {
        let seq =
            base_seq.saturating_add((idx as u64).saturating_mul(SUPERFRAME_TOTAL_SECTORS as u64));
        frames.push(EncodedSuperFrame::encode(chunk, seq, flags)?);
    }
    Ok(frames)
}

/// Heals and decodes one or more `2D-RS(255,223) + TMR` SuperFrames into the exact payload bytes.
pub fn decode_raw_armored_frames(
    frames: &mut [EncodedSuperFrame],
) -> Result<(Vec<u8>, Vec<HealReport>), ChrysalisError> {
    if frames.is_empty() {
        return Err(ChrysalisError::Seed(SeedError::EmptyPayload));
    }
    let mut reports = Vec::with_capacity(frames.len());
    let mut raw = Vec::new();
    for frame in frames.iter_mut() {
        let report = frame.verify_and_heal()?;
        let payload = frame.decode_payload()?;
        reports.push(report);
        raw.extend_from_slice(&payload);
    }
    Ok((raw, reports))
}

/// Computes the exact executable prefix BLAKE3 digest matching `hash_executable_prefix`.
fn digest_static_bin_slice(static_bin: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key("THE RADIANT EXECUTABLE CODE DIGEST v1");
    hasher.update(static_bin);
    *hasher.finalize().as_bytes()
}

/// Assembles a zero-prompt binary-bound (`RDT_BND1`) Godzilla-Tail single-binary image:
/// the `RDT_SD01` seed is AEAD-encrypted (`ChaCha20-Poly1305`) to `BLAKE3(static_bin)` +
/// `release_seal`, then wrapped inside `2D-RS(255,223) + TMR` SuperFrames with zero plaintext
/// left in the executable image.
pub fn assemble_godzilla_image_bound(
    static_bin: &[u8],
    seed: &RadiantSeed,
    vault_sectors: &[[u8; SECTOR_SIZE]],
    phase: ChrysalisPhase,
    epoch_audits: u64,
    release_seal: &[u8; 32],
) -> Result<Vec<u8>, ChrysalisError> {
    let vault_bytes = (vault_sectors.len() as u64).saturating_mul(SECTOR_SIZE as u64);
    if vault_bytes > MAX_VAULT_BYTES {
        return Err(ChrysalisError::Armor(ArmorError::VaultCapReached {
            current: 0,
            attempted: vault_bytes,
            cap: MAX_VAULT_BYTES,
        }));
    }

    let code_digest = digest_static_bin_slice(static_bin);
    let mut seed_plain = seed.to_bytes();
    let envelope = seal_binary_bound_envelope(&seed_plain, &code_digest, release_seal)?;
    zeroize_bytes(&mut seed_plain);

    let env_digest = *blake3::hash(&envelope).as_bytes();
    let frames = encode_raw_armored_frames(&envelope, 0, SEED_BOUND_SUPERFRAME_FLAGS)?;
    let seed_len = (frames.len() as u64).saturating_mul(SUPERFRAME_DISK_BYTES);
    let static_end = static_bin.len() as u64;
    let superblock_offset = static_end;
    let frames_offset = superblock_offset + (SUPERBLOCK_SIZE as u64 * 3) + 8;

    let mut sb = ArmorSuperblock::new(seed.generation, frames_offset, seed_len, env_digest);
    sb.vault_bytes = vault_bytes;
    sb.chrysalis_phase = phase;
    sb.epoch_audits = epoch_audits;

    let total_tail_bytes =
        (SUPERBLOCK_SIZE as u64 * 3) + 8 + seed_len + vault_bytes + (TAIL_TMR_SIZE as u64);
    let anchor = TailAnchor {
        static_binary_end: static_end,
        superblock_offset,
        total_tail_bytes,
        generation: seed.generation,
    };

    let sb_bytes = sb.to_bytes();
    let tail_tmr = anchor.encode_tmr();
    let total_len = (static_end + total_tail_bytes) as usize;
    let mut out = Vec::with_capacity(total_len);

    out.extend_from_slice(static_bin);
    for _ in 0..3 {
        out.extend_from_slice(&sb_bytes);
    }
    out.extend_from_slice(&(frames.len() as u64).to_le_bytes());
    for frame in &frames {
        for d in &frame.dir_tmr {
            out.extend_from_slice(d);
        }
        for s in &frame.sectors {
            out.extend_from_slice(s);
        }
    }
    for sec in vault_sectors {
        out.extend_from_slice(sec);
    }
    out.extend_from_slice(&tail_tmr);
    Ok(out)
}

/// Packs `seed` as a zero-prompt binary-bound (`RDT_BND1`) encrypted Godzilla-Tail onto
/// `static_bin_path`, writes `output_path`, and verifies full 2D-RS + AEAD extraction.
pub fn pack_godzilla_bound_file(
    static_bin_path: &Path,
    output_path: &Path,
    seed: &RadiantSeed,
    vault_sectors: &[[u8; SECTOR_SIZE]],
    release_seal: &[u8; 32],
) -> Result<AttachedTailLayout, ChrysalisError> {
    let static_end = match locate_self_tail(static_bin_path)? {
        Some(layout) => layout.anchor.static_binary_end as usize,
        None => fs::metadata(static_bin_path)?.len() as usize,
    };
    let mut static_bin = vec![0u8; static_end];
    {
        let mut f = File::open(static_bin_path)?;
        f.read_exact(&mut static_bin)?;
    }

    let img = assemble_godzilla_image_bound(
        &static_bin,
        seed,
        vault_sectors,
        ChrysalisPhase::Idle,
        0,
        release_seal,
    )?;
    {
        let mut out = File::create(output_path)?;
        out.write_all(&img)?;
        out.sync_all()?;
    }
    let (_verified_seed, layout, _reports, mode) =
        extract_seed_auto(output_path, release_seal, None)?;
    if mode != SeedTailMode::BinaryBound {
        return Err(ChrysalisError::CorruptStagedImage(
            "expected RDT_BND1 tail mode",
        ));
    }
    Ok(layout)
}

/// Heals and extracts a seed from any Godzilla-packed binary, automatically handling
/// `RDT_BND1` (zero-prompt binary-bound AEAD), `RDT_ENC1` (passphrase AEAD), and
/// `RDT_SD01` (public open-source plaintext). Plaintext decrypted buffers live strictly
/// inside RAM-locked [`SecretBytes`] and are volatile-zeroized on drop.
pub fn extract_seed_auto(
    bin_path: &Path,
    release_seal: &[u8; 32],
    passphrase: Option<&[u8]>,
) -> Result<
    (
        RadiantSeed,
        AttachedTailLayout,
        Vec<HealReport>,
        SeedTailMode,
    ),
    ChrysalisError,
> {
    let layout = locate_self_tail(bin_path)?.ok_or(ChrysalisError::NoTailAttached)?;
    let mut frames = read_superframes(bin_path, &layout)?;
    let (raw_payload, reports) = decode_raw_armored_frames(&mut frames)?;

    if is_binary_bound_envelope(&raw_payload) {
        if *blake3::hash(&raw_payload).as_bytes() != layout.superblock.seed_blake3 {
            return Err(ChrysalisError::Seed(SeedError::DigestMismatch));
        }
        let code_digest = hash_executable_prefix(bin_path, layout.anchor.static_binary_end)?;
        let secret: SecretBytes =
            open_binary_bound_envelope(&raw_payload, &code_digest, release_seal)?;
        let seed = RadiantSeed::from_bytes(secret.as_slice())?;
        return Ok((seed, layout, reports, SeedTailMode::BinaryBound));
    }

    if is_encrypted_envelope(&raw_payload) {
        if *blake3::hash(&raw_payload).as_bytes() != layout.superblock.seed_blake3 {
            return Err(ChrysalisError::Seed(SeedError::DigestMismatch));
        }
        let pass = passphrase.ok_or(ChrysalisError::Crypto(CryptoError::EmptyPassphrase))?;
        let secret: SecretBytes = open_encrypted_envelope(&raw_payload, pass)?;
        let seed = RadiantSeed::from_bytes(secret.as_slice())?;
        return Ok((seed, layout, reports, SeedTailMode::PassphraseEncrypted));
    }

    let seed = RadiantSeed::from_bytes(&raw_payload)?;
    if seed.blake3_digest() != layout.superblock.seed_blake3 {
        return Err(ChrysalisError::Seed(SeedError::DigestMismatch));
    }
    Ok((seed, layout, reports, SeedTailMode::PublicPlaintext))
}

/// Crash-safe atomic self-molt supporting `RDT_BND1`, `RDT_ENC1`, and `RDT_SD01` images.
pub fn commit_atomic_self_molt_auto(
    target_exe: &Path,
    staged_image: &[u8],
    release_seal: &[u8; 32],
    passphrase: Option<&[u8]>,
) -> Result<AttachedTailLayout, ChrysalisError> {
    let tomb = write_tomb_checkpoint(target_exe, staged_image)?;
    let _ = extract_seed_auto(&tomb, release_seal, passphrase)?;

    let old = sidecar_path(target_exe, ".radiant.old");
    let _ = fs::remove_file(&old);
    if target_exe.exists() {
        fs::rename(target_exe, &old)?;
    }
    if let Err(e) = fs::rename(&tomb, target_exe) {
        if old.exists() && !target_exe.exists() {
            let _ = fs::rename(&old, target_exe);
        }
        return Err(ChrysalisError::Io(e));
    }
    let _ = fs::remove_file(&old);
    cleanup_stale_sidecars(target_exe);

    locate_self_tail(target_exe)?.ok_or(ChrysalisError::CorruptStagedImage(
        "post-molt executable failed tail verification",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::regime::RegimeId;
    use crate::ontology::taxonomy::FieldId;
    use crate::secular::SecularEngine;
    use crate::vault::audit::{AutoAuditEngine, CoresetEpisode, WEEK_SECS};
    use crate::vault::state::RadiantVaultState;

    fn unique_temp_path(tag: &str) -> PathBuf {
        let pid = std::process::id();
        std::env::temp_dir().join(format!("the_radiant_chrysalis_{tag}_{pid}.bin"))
    }

    #[test]
    fn test_gen0_anchor_drift_clip_structural_zeros_and_subcriticality() {
        let mut seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);

        // 1. Sealed Gen0 cannot be mutated directly in place.
        assert!(matches!(
            validate_and_clip_candidate_to_gen0(&mut seed),
            Err(ChrysalisError::Seed(SeedError::Gen0SealedImmutable))
        ));

        // 2. Tampering 1 bit in Gen0Anchor digest is caught immediately.
        let mut tampered = seed.clone();
        tampered.generation = 1;
        tampered.gen0_anchor.sealed_blake3[0] ^= 0x01;
        assert!(matches!(
            validate_and_clip_candidate_to_gen0(&mut tampered),
            Err(ChrysalisError::Gen0AnchorTampered)
        ));

        // 3. Derived Gen1 candidate: excessive drift (> +-15%) is clipped & structural zeros stay 0.
        let mut cand = seed.clone();
        cand.generation = 1;
        cand.genome.generation = 1;
        let mut zero_coord = None;
        let mut nonzero_coord = None;
        for dst in 0..NUM_FIELDS {
            for src in 0..NUM_FIELDS {
                if cand.gen0_anchor.hawkes_base_q14[dst][src] == 0 && zero_coord.is_none() {
                    zero_coord = Some((dst, src));
                    cand.genome.hawkes_base_q14[dst][src] = 4_000; // illicitly try to break sparsity
                } else if cand.gen0_anchor.hawkes_base_q14[dst][src] > 500
                    && nonzero_coord.is_none()
                {
                    nonzero_coord = Some((dst, src));
                    cand.genome.hawkes_base_q14[dst][src] = 16_000; // illicitly try +300% drift
                }
            }
        }
        cand.genome.csd_ar1_thresh_q14 = 16_384; // way above +15%
        let rho = validate_and_clip_candidate_to_gen0(&mut cand).expect("clipped candidate valid");
        assert!(rho < MAX_BASE_SPECTRAL_RADIUS_Q14);

        let (zd, zs) = zero_coord.expect("canonical ontology has structural zeros");
        assert_eq!(
            cand.genome.hawkes_base_q14[zd][zs], 0,
            "structural zeros in Gen0Anchor must remain strictly 0"
        );
        let (nd, ns) = nonzero_coord.expect("canonical ontology has nonzero couplings");
        let a_val = cand.gen0_anchor.hawkes_base_q14[nd][ns] as i64;
        let max_allowed = a_val + round_shift14_i64(a_val * GEN0_DRIFT_FRAC_Q14) as i64;
        assert!(
            (cand.genome.hawkes_base_q14[nd][ns] as i64) <= max_allowed,
            "nonzero coupling must be strictly clipped within +15% of Gen0Anchor"
        );
    }

    #[test]
    fn test_eq12_evolution_rejects_noisy_candidate_and_checks_triggers() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut cs = StratifiedVitterCoreset::new();
        for w in 0..40u64 {
            cs.ingest(CoresetEpisode {
                timestamp_s: 1_700_000_000 + w * WEEK_SECS,
                field: FieldId::ALL[(w as usize) % NUM_FIELDS],
                realized: RegimeId::Equilibrium,
                shock_q14: 0,
                damper_q14: 0,
                stress_q14: 200,
                rho_eff_q14: 8_470,
                baseline_probs_q14: [15_400, 600, 300, 84],
            });
        }

        // On pure calm equilibrium where Gen0 is already calibrated, Chrysalis must NOT promote.
        let outcome = run_chrysalis_evolution(&seed, &cs, ChrysalisTrigger::PeriodicSecularMolt, 3)
            .expect("evolution run");
        assert!(outcome.proposals_tested >= 1);
        assert!(
            outcome.promoted_seed.is_none(),
            "calibrated Gen0 on calm coreset must not spuriously promote"
        );

        // Verify trigger priority logic.
        assert_eq!(
            evaluate_chrysalis_trigger(1_700_000_000, 1_700_000_000, 8, 0, true, true),
            ChrysalisTrigger::None,
            "below MIN_BETTING_EPISODES no trigger may fire"
        );
        assert_eq!(
            evaluate_chrysalis_trigger(1_700_000_000, 1_700_000_000, 32, 0, false, true),
            ChrysalisTrigger::ManualArchitectRequest
        );
        assert_eq!(
            evaluate_chrysalis_trigger(
                1_700_000_000,
                1_700_000_000,
                32,
                AUTO_AUDIT_MOLT_THRESH_Q40,
                false,
                false
            ),
            ChrysalisTrigger::AutoAuditDrift
        );
        assert_eq!(
            evaluate_chrysalis_trigger(
                1_700_000_000 + PERIODIC_MOLT_INTERVAL_SECS,
                1_700_000_000,
                32,
                0,
                false,
                false
            ),
            ChrysalisTrigger::PeriodicSecularMolt
        );
    }

    #[test]
    fn test_godzilla_pack_extract_and_2d_rs_tmr_heavy_bitrot_healing() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let static_bin: Vec<u8> = (0..65_536u32)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let img =
            assemble_godzilla_image(&static_bin, &seed, &[], ChrysalisPhase::Idle, 42).unwrap();

        let path = unique_temp_path("bitrot");
        fs::write(&path, &img).unwrap();

        let layout = locate_self_tail(&path).unwrap().expect("tail located");
        assert_eq!(layout.anchor.static_binary_end, static_bin.len() as u64);
        assert_eq!(layout.superblock.epoch_audits, 42);

        // Inject catastrophic multi-layer corruption directly on disk:
        // 1. Destroy 1 full copy of TailAnchor (64 bytes)
        // 2. Destroy 1 full copy of ArmorSuperblock (128 bytes)
        // 3. Destroy 1 full copy of SuperFrameDirectory (8_224 bytes)
        // 4. Wipe 3 ENTIRE 4096-byte data sectors of the Seed SuperFrame (12_288 bytes!)
        let mut disk = fs::read(&path).unwrap();
        let file_len = disk.len();
        for b in &mut disk[file_len - 64..file_len] {
            *b ^= 0xFF;
        }
        let sb_off = layout.anchor.superblock_offset as usize;
        for b in &mut disk[sb_off..sb_off + SUPERBLOCK_SIZE] {
            *b ^= 0xAA;
        }
        let fr_off = layout.frames_offset as usize;
        for b in &mut disk[fr_off..fr_off + SUPERFRAME_DIR_BYTES] {
            *b ^= 0x55;
        }
        let sec0_off = fr_off + SUPERFRAME_DIR_BYTES * 3;
        for s in [0usize, 17, 42] {
            let start = sec0_off + s * SECTOR_SIZE;
            for b in &mut disk[start..start + SECTOR_SIZE] {
                *b = 0x00;
            }
        }
        fs::write(&path, &disk).unwrap();

        // Extract & heal: TMR + 2D-RS vertical erasure rebuild must recover bit-exact RadiantSeed!
        let (healed_seed, healed_layout, reports) =
            extract_armored_seed(&path).expect("full 2D-RS + TMR recovery");
        assert_eq!(healed_seed.blake3_digest(), seed.blake3_digest());
        assert!(healed_layout.tail_tmr_diffs > 0);
        assert!(healed_layout.superblock_tmr_diffs > 0);
        assert!(reports[0].tmr_dir_disagreements > 0);
        assert_eq!(reports[0].vertical_sectors_rebuilt, 3);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_in_place_vault_append_and_atomic_self_molt_zero_stray_files() {
        let seed_gen0 = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let static_bin: Vec<u8> = (0..16_384u32).map(|i| (i & 0xFF) as u8).collect();

        // Build two distinct RadiantVaultState checkpoints.
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(&seed_gen0);
        let mut sec_eng = SecularEngine::new();
        let ts1 = 1_700_604_800u64;
        let d1 = dyn_eng.step(&seed_gen0, &HawkesInput::zero(ts1));
        let i1 = inf_eng.step_dynamics(&seed_gen0, &d1, Q14_ONE_I16);
        let _ = sec_eng.step(&seed_gen0, &d1, &i1);
        let ckpt1 = RadiantVaultState {
            saved_utc_s: ts1,
            generation: 0,
            last_molt_utc_s: 0,
            dynamics: dyn_eng.export_stasis(ts1),
            inference: inf_eng.export_stasis(ts1),
            secular: sec_eng.export_stasis(ts1),
            auto_audit: AutoAuditEngine::new(),
            coreset: StratifiedVitterCoreset::new(),
            seen_hashes: vec![*blake3::hash(b"batch1").as_bytes()],
        };
        let sec1 = ckpt1.to_vault_sectors(1).unwrap();

        let src_bin = unique_temp_path("static");
        let packed = unique_temp_path("packed");
        fs::write(&src_bin, &static_bin).unwrap();
        let _ = pack_godzilla_file(&src_bin, &packed, &seed_gen0, &sec1).unwrap();

        // Step 1: Append checkpoint #2 in-place inside the single packed binary.
        let ts2 = ts1 + WEEK_SECS;
        let d2 = dyn_eng.step(&seed_gen0, &HawkesInput::zero(ts2));
        let i2 = inf_eng.step_dynamics(&seed_gen0, &d2, Q14_ONE_I16);
        let _ = sec_eng.step(&seed_gen0, &d2, &i2);
        let ckpt2 = RadiantVaultState {
            saved_utc_s: ts2,
            generation: 0,
            last_molt_utc_s: 0,
            dynamics: dyn_eng.export_stasis(ts2),
            inference: inf_eng.export_stasis(ts2),
            secular: sec_eng.export_stasis(ts2),
            auto_audit: AutoAuditEngine::new(),
            coreset: StratifiedVitterCoreset::new(),
            seen_hashes: vec![
                *blake3::hash(b"batch1").as_bytes(),
                *blake3::hash(b"batch2").as_bytes(),
            ],
        };
        let sec2 = ckpt2.to_vault_sectors(10).unwrap();
        let layout_after = append_raw_vault_sectors(&packed, &sec2).unwrap();
        assert_eq!(
            layout_after.superblock.vault_bytes,
            ((sec1.len() + sec2.len()) * SECTOR_SIZE) as u64
        );

        let mut raw_secs = read_raw_vault_sectors(&packed, &layout_after).unwrap();
        let (latest, _) =
            RadiantVaultState::decode_latest_from_vault_sectors(&mut raw_secs).unwrap();
        assert_eq!(
            latest, ckpt2,
            "in-place appended checkpoint #2 must decode 0-LSB"
        );

        // Verify static executable prefix remained bit-for-bit untouched.
        let mut prefix = vec![0u8; static_bin.len()];
        File::open(&packed)
            .unwrap()
            .read_exact(&mut prefix)
            .unwrap();
        assert_eq!(prefix, static_bin);

        // Step 2: Atomic self-molt to Gen1 + verify zero stray sidecars + tomb crash recovery.
        let mut seed_gen1 = seed_gen0.clone();
        seed_gen1.generation = 1;
        seed_gen1.genome.generation = 1;
        let _ = validate_and_clip_candidate_to_gen0(&mut seed_gen1).unwrap();
        let staged =
            assemble_godzilla_image(&static_bin, &seed_gen1, &sec2, ChrysalisPhase::Idle, 1)
                .unwrap();

        let post_molt = commit_atomic_self_molt(&packed, &staged).unwrap();
        assert_eq!(post_molt.superblock.generation, 1);
        assert!(!sidecar_path(&packed, ".radiant.tomb").exists());
        assert!(!sidecar_path(&packed, ".radiant.old").exists());
        assert!(!sidecar_path(&packed, ".radiant.molt.tmp").exists());

        // Simulate crash mid-swap: write tomb, delete target, then recover_from_tomb().
        let _ = write_tomb_checkpoint(&packed, &staged).unwrap();
        fs::remove_file(&packed).unwrap();
        assert!(recover_from_tomb(&packed).unwrap());
        let (rec_seed, _, _) = extract_armored_seed(&packed).unwrap();
        assert_eq!(rec_seed.generation, 1);
        assert!(!sidecar_path(&packed, ".radiant.tomb").exists());

        let _ = fs::remove_file(&src_bin);
        let _ = fs::remove_file(&packed);
    }

    #[test]
    fn godzilla_binary_bound_pack_heal_and_code_tamper_rejection() {
        let base_path = unique_temp_path("bnd_base");
        let packed_path = unique_temp_path("bnd_packed");
        let _ = fs::remove_file(&base_path);
        let _ = fs::remove_file(&packed_path);

        let fake_exe = vec![0x90u8; 16_384];
        fs::write(&base_path, &fake_exe).unwrap();

        let mut seed = RadiantSeed::from_canonical_mechanisms(1_796_000_000);
        seed.seal_gen0_anchor();
        let seal = crate::vault::crypto::compile_time_release_seal();

        let layout = pack_godzilla_bound_file(&base_path, &packed_path, &seed, &[], &seal).unwrap();
        let disk = fs::read(&packed_path).unwrap();

        // Zero plaintext `RDT_SD01` magic anywhere inside the packed executable!
        assert!(
            !disk.windows(8).any(|w| w == b"RDT_SD01"),
            "plaintext RDT_SD01 magic must NEVER appear in binary-bound Godzilla executable"
        );

        // Corrupt 4 bytes inside the armored ciphertext SuperFrame -> 2D-RS heals & AEAD still opens!
        let mut healed_img = disk.clone();
        let corrupt_off = layout.superblock.seed_offset as usize + (SUPERBLOCK_SIZE * 4) + 128;
        if corrupt_off + 4 < healed_img.len() {
            healed_img[corrupt_off] ^= 0xFF;
            healed_img[corrupt_off + 1] ^= 0xAA;
            healed_img[corrupt_off + 2] ^= 0x55;
            healed_img[corrupt_off + 3] ^= 0x33;
        }
        fs::write(&packed_path, &healed_img).unwrap();
        let (opened_seed, _l2, _rep, mode) = extract_seed_auto(&packed_path, &seal, None).unwrap();
        assert_eq!(mode, SeedTailMode::BinaryBound);
        assert_eq!(opened_seed.blake3_digest(), seed.blake3_digest());

        // Flip 1 single bit in the executable code prefix -> binary-binding MUST reject!
        let mut tampered_exe = disk;
        tampered_exe[42] ^= 0x01;
        fs::write(&packed_path, &tampered_exe).unwrap();
        let err = extract_seed_auto(&packed_path, &seal, None).unwrap_err();
        assert!(matches!(
            err,
            ChrysalisError::Crypto(CryptoError::AuthenticationFailed)
        ));

        let _ = fs::remove_file(&base_path);
        let _ = fs::remove_file(&packed_path);
    }

    #[test]
    fn godzilla_binary_bound_survives_vault_append_and_self_molt() {
        let base_path = unique_temp_path("bnd_molt_base");
        let live_path = unique_temp_path("bnd_molt_live");
        let _ = fs::remove_file(&base_path);
        let _ = fs::remove_file(&live_path);

        let fake_exe = vec![0xCCu8; 8_192];
        fs::write(&base_path, &fake_exe).unwrap();

        let mut seed0 = RadiantSeed::from_canonical_mechanisms(1_796_000_000);
        seed0.seal_gen0_anchor();
        let seal = crate::vault::crypto::compile_time_release_seal();

        pack_godzilla_bound_file(&base_path, &live_path, &seed0, &[], &seal).unwrap();

        // Append a Vault state sector -> code prefix unchanged -> still unlocks zero-prompt!
        let dyn_e = crate::dynamics::DynamicsEngine::new();
        let inf_e = crate::inference::InferenceEngine::from_seed(&seed0);
        let sec_e = SecularEngine::new();
        let vs = RadiantVaultState {
            saved_utc_s: 1_796_000_000,
            generation: 0,
            last_molt_utc_s: 0,
            dynamics: dyn_e.export_stasis(1_796_000_000),
            inference: inf_e.export_stasis(1_796_000_000),
            secular: sec_e.export_stasis(1_796_000_000),
            auto_audit: AutoAuditEngine::new(),
            coreset: crate::vault::audit::StratifiedVitterCoreset::new(),
            seen_hashes: Vec::new(),
        };
        let sectors = vs.to_vault_sectors(1).unwrap();
        let _ = append_raw_vault_sectors(&live_path, &sectors).unwrap();
        let (s_after_append, layout_a, _, mode_a) =
            extract_seed_auto(&live_path, &seal, None).unwrap();
        assert_eq!(mode_a, SeedTailMode::BinaryBound);
        assert_eq!(s_after_append.blake3_digest(), seed0.blake3_digest());
        assert_eq!(
            layout_a.superblock.vault_bytes as usize,
            sectors.len() * SECTOR_SIZE
        );

        // Atomic self-molt to generation 1 bound to the same executable code prefix
        let mut seed1 = seed0.clone();
        seed1.generation = 1;
        let staged = assemble_godzilla_image_bound(
            &fake_exe,
            &seed1,
            &sectors,
            ChrysalisPhase::Idle,
            1,
            &seal,
        )
        .unwrap();
        commit_atomic_self_molt_auto(&live_path, &staged, &seal, None).unwrap();

        let (s_after_molt, _, _, mode_m) = extract_seed_auto(&live_path, &seal, None).unwrap();
        assert_eq!(mode_m, SeedTailMode::BinaryBound);
        assert_eq!(s_after_molt.generation, 1);

        let _ = fs::remove_file(&base_path);
        let _ = fs::remove_file(&live_path);
        cleanup_stale_sidecars(&live_path);
    }
}
