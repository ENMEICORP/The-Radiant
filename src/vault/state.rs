//! THE RADIANT (`0.1.0` — Prime Radiant) — Vault: Crash-Tolerant Multi-Sector Stasis & `FTR1` Persistence
//!
//! Encapsulates the complete live runtime state of The Radiant across all dynamical,
//! epistemic, secular, and evolutionary subsystems into a deterministic, `BLAKE3-256`-sealed
//! binary image (`RDST` v1), fragmented across `4096`-byte append-only Vault sectors protected
//! by Brick 0 `16`-way `RS(255,223)` + `BLAKE3` sector armor:
//!
//! - **Brick 4 (`DynamicsStasisState`)**: Exact `Q1.28` Hawkes excitation/stress + 24-week ring.
//! - **Brick 5 (`InferenceStasisState`)**: `OperatorMask`, `Q1.28` GVB-FSIT posteriors,
//!   Shiryaev-Roberts / CUSUM logs, Fixed-Share Hedge expert ensemble & PAV-4 Fisher states.
//! - **Brick 6 (`SecularStasisState`)**: Exact `Q1.28` telemetry EMAs, secular velocities, peaks.
//! - **Brick 7A (`AutoAuditEngine` + `StratifiedVitterCoreset`)**: Persistent `+4w/+12w`
//!   disjoint residue martingales & regime-stratified Vitter reservoir.
//! - **Anti-Replay Ring (`seen_hashes`)**: Bounded `<= 2,048` BLAKE3 LRU claim anti-replay ring.
//!
//! **Crash-Tolerant Reverse Scan**: Each `4 KiB` sector carries a `16`-byte fragment header
//! (`RDSF` + `checkpoint_id` + `chunk_idx` + `total_chunks`). On boot, sectors are RS-healed
//! and scanned in reverse order; the newest complete `checkpoint_id` passing full `BLAKE3-256`
//! verification is restored. If power fails mid-append, the partial tail checkpoint is cleanly
//! skipped and the prior intact checkpoint is recovered with `0-LSB` fidelity.

use std::collections::BTreeMap;

use crate::dynamics::causal::BTE_MAX_WINDOW;
use crate::dynamics::hawkes::{CSD_WINDOW, HawkesStasisState};
use crate::dynamics::{DynamicsStasisState, FastTeStasisState};
use crate::inference::InferenceStasisState;
use crate::inference::calibrator::{
    CalibratorStasisState, NUM_EXPERTS, NUM_PAV4_STRATA, OperatorMask,
};
use crate::inference::detector::DetectorStasisState;
use crate::inference::regime::RegimeStasisState;
use crate::ontology::taxonomy::NUM_FIELDS;
use crate::secular::SecularStasisState;
use crate::seed::NUM_REGIMES;
use crate::vault::armor::{
    ArmorError, SECTOR_SIZE, VAULT_SECTOR_DATA_CAP, decode_vault_sector, encode_vault_sector,
};
use crate::vault::audit::{AutoAuditEngine, StratifiedVitterCoreset};

/// Vault sector flags bit designating a Radiant live-state fragment (`RDSF`).
pub const VAULT_STATE_SECTOR_FLAGS: u32 = 0x0000_0004;

/// Maximum entries retained in the anti-replay seen-hash ring (`2,048 x 32 = 64 KiB`, 1:1 with `DEDUP_RING_CAP`).
pub const SEEN_HASH_RING_CAP: usize = 2_048;

/// Maximum sectors allowed for a single serialized state checkpoint (`32 x 3518 B ~ 112 KiB`).
pub const MAX_STATE_CHUNKS: usize = 32;

const STATE_MAGIC: [u8; 4] = *b"RDST";
const STATE_VERSION: u16 = 1;
const STATE_HEADER_LEN: usize = 16;
const FAST_TE_EXT_MAGIC: [u8; 4] = *b"FTR1";

const FRAG_MAGIC: [u8; 4] = *b"RDSF";
const FRAG_HEADER_LEN: usize = 16;
const FRAG_DATA_CAP: usize = VAULT_SECTOR_DATA_CAP - FRAG_HEADER_LEN; // 3518 bytes

/// Errors returned while decoding or encoding [`RadiantVaultState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VaultStateError {
    Truncated,
    InvalidMagic,
    UnsupportedVersion(u16),
    HashMismatch,
    CorruptSubpayload(&'static str),
    PayloadTooLarge(usize),
    Armor(ArmorError),
}

impl From<ArmorError> for VaultStateError {
    fn from(e: ArmorError) -> Self {
        Self::Armor(e)
    }
}

/// Complete `0-LSB` persistent snapshot of all live Radiant engines for Vault stasis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadiantVaultState {
    pub saved_utc_s: u64,
    pub generation: u64,
    pub last_molt_utc_s: u64,
    pub dynamics: DynamicsStasisState,
    pub inference: InferenceStasisState,
    pub secular: SecularStasisState,
    pub auto_audit: AutoAuditEngine,
    pub coreset: StratifiedVitterCoreset,
    /// LRU anti-replay digest ring (`len <= SEEN_HASH_RING_CAP`).
    pub seen_hashes: Vec<[u8; 32]>,
}

/// Telemetry emitted when restoring [`RadiantVaultState`] from append-only Vault sectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaultStateLoadReport {
    pub checkpoint_id: u64,
    pub chunks_used: u16,
    pub raw_bytes_len: usize,
    pub repaired_rs_bytes: usize,
    pub corrupted_sectors_skipped: usize,
    pub incomplete_checkpoints_skipped: usize,
}

/// Zero-alloc little-endian cursor for strict bounds-checked binary decoding.
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], VaultStateError> {
        let end = self.pos.checked_add(n).ok_or(VaultStateError::Truncated)?;
        if end > self.buf.len() {
            return Err(VaultStateError::Truncated);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, VaultStateError> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, VaultStateError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, VaultStateError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, VaultStateError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_i16(&mut self) -> Result<i16, VaultStateError> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32, VaultStateError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64, VaultStateError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

#[inline]
fn pack_operator_mask(m: &OperatorMask) -> u8 {
    let mut b = 0u8;
    if m.use_rmt {
        b |= 1 << 0;
    }
    if m.use_causal_bte {
        b |= 1 << 1;
    }
    if m.use_bifurcation_cert {
        b |= 1 << 2;
    }
    if m.use_e_detector {
        b |= 1 << 3;
    }
    if m.use_fixed_share_hedge {
        b |= 1 << 4;
    }
    if m.use_calibeating_pav4 {
        b |= 1 << 5;
    }
    b
}

#[inline]
fn unpack_operator_mask(b: u8) -> OperatorMask {
    OperatorMask {
        use_rmt: (b & (1 << 0)) != 0,
        use_causal_bte: (b & (1 << 1)) != 0,
        use_bifurcation_cert: (b & (1 << 2)) != 0,
        use_e_detector: (b & (1 << 3)) != 0,
        use_fixed_share_hedge: (b & (1 << 4)) != 0,
        use_calibeating_pav4: (b & (1 << 5)) != 0,
    }
}

impl RadiantVaultState {
    /// Checks whether `digest` is already present in the bounded anti-replay ring.
    #[inline]
    pub fn has_seen_hash(&self, digest: &[u8; 32]) -> bool {
        self.seen_hashes.iter().any(|h| h == digest)
    }

    /// Inserts `digest` into the bounded anti-replay ring (`<= SEEN_HASH_RING_CAP`).
    /// Returns `true` if the digest was new, or `false` if already seen (replay rejected).
    pub fn record_seen_hash(&mut self, digest: [u8; 32]) -> bool {
        if let Some(pos) = self.seen_hashes.iter().position(|h| h == &digest) {
            self.seen_hashes.remove(pos);
            self.seen_hashes.push(digest);
            return false;
        }
        if self.seen_hashes.len() >= SEEN_HASH_RING_CAP {
            let overflow = self.seen_hashes.len() + 1 - SEEN_HASH_RING_CAP;
            self.seen_hashes.drain(0..overflow);
        }
        self.seen_hashes.push(digest);
        true
    }

    /// Encodes the entire live state into a deterministic, `BLAKE3-256`-sealed byte image (`RDST`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let audit_bytes = self.auto_audit.to_bytes();
        let coreset_bytes = self.coreset.to_bytes();
        let hash_count = self.seen_hashes.len().min(SEEN_HASH_RING_CAP);

        let mut body =
            Vec::with_capacity(3_200 + audit_bytes.len() + coreset_bytes.len() + hash_count * 32);

        // 1. Metadata
        body.extend_from_slice(&self.saved_utc_s.to_le_bytes());
        body.extend_from_slice(&self.generation.to_le_bytes());
        body.extend_from_slice(&self.last_molt_utc_s.to_le_bytes());

        // 2. Brick 4 DynamicsStasisState
        body.push(self.dynamics.pearl_top_k);
        let h = &self.dynamics.hawkes;
        body.extend_from_slice(&h.saved_utc_s.to_le_bytes());
        body.extend_from_slice(&h.tick.to_le_bytes());
        for &v in &h.excitation_q28 {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &h.stress_q28 {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for row in &h.history_q14 {
            for &v in row {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        body.push(h.history_len);
        body.push(h.history_pos);
        body.extend_from_slice(&h.history_accum_q28.to_le_bytes());

        // 3. Brick 5 InferenceStasisState
        let inf = &self.inference;
        body.extend_from_slice(&inf.saved_utc_s.to_le_bytes());
        body.push(pack_operator_mask(&inf.mask));

        // 3a. RegimeStasisState
        body.extend_from_slice(&inf.regime.tick.to_le_bytes());
        for row in &inf.regime.probs_q28 {
            for &v in row {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &v in &inf.regime.n_eff_q14 {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &inf.regime.prev_z_q14 {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &inf.regime.prev_ar1_q14 {
            body.extend_from_slice(&v.to_le_bytes());
        }

        // 3b. DetectorStasisState
        body.extend_from_slice(&inf.detector.tick.to_le_bytes());
        for &v in &inf.detector.log_sr_q14 {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &inf.detector.log_cusum_q14 {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &inf.detector.prev_ar1_q14 {
            body.extend_from_slice(&v.to_le_bytes());
        }

        // 3c. CalibratorStasisState
        for exp in &inf.calibrator.expert_probs_q28 {
            for row in exp {
                for &v in row {
                    body.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        for row in &inf.calibrator.expert_weights_q14 {
            for &v in row {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        for row in &inf.calibrator.pav4_tilt_q14 {
            for &v in row {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        for row in &inf.calibrator.pav4_fisher_q14 {
            for &v in row {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }

        // 4. Brick 6 SecularStasisState
        let sec = &self.secular;
        body.extend_from_slice(&sec.saved_utc_s.to_le_bytes());
        body.extend_from_slice(&sec.tick.to_le_bytes());
        body.extend_from_slice(&sec.ema_acute_rupture_q28.to_le_bytes());
        body.extend_from_slice(&sec.ema_law0_v_preserve_q28.to_le_bytes());
        body.extend_from_slice(&sec.prev_kardashev_100y_q14.to_le_bytes());
        body.extend_from_slice(&sec.prev_survival_100y_q14.to_le_bytes());
        body.extend_from_slice(&sec.peak_law0_v_preserve_q14.to_le_bytes());
        body.extend_from_slice(&sec.cumulative_starved_ticks.to_le_bytes());

        // 5. Brick 7A AutoAuditEngine + StratifiedVitterCoreset
        body.extend_from_slice(&(audit_bytes.len() as u32).to_le_bytes());
        body.extend_from_slice(&audit_bytes);
        body.extend_from_slice(&(coreset_bytes.len() as u32).to_le_bytes());
        body.extend_from_slice(&coreset_bytes);

        // 6. Anti-replay seen hashes ring
        body.extend_from_slice(&(hash_count as u16).to_le_bytes());
        for h_digest in self.seen_hashes.iter().take(hash_count) {
            body.extend_from_slice(h_digest);
        }

        // 7. Optional backward-compatible trailing fast 15-min BTE-P2 ring (`FTR1`)
        if let Some(ft) = &self.dynamics.fast_te {
            body.extend_from_slice(&FAST_TE_EXT_MAGIC);
            body.push(ft.len);
            body.push(ft.pos);
            match ft.bucket_idx {
                Some(b) => {
                    body.push(1);
                    body.extend_from_slice(&b.to_le_bytes());
                }
                None => {
                    body.push(0);
                    body.extend_from_slice(&0u64.to_le_bytes());
                }
            }
            for &v in &ft.accum_q14 {
                body.extend_from_slice(&v.to_le_bytes());
            }
            for row in &ft.ring_q14 {
                for &v in row {
                    body.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        // Assemble framed RDST image + trailing BLAKE3-256 seal
        let mut out = Vec::with_capacity(STATE_HEADER_LEN + body.len() + 32);
        out.extend_from_slice(&STATE_MAGIC);
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&((self.generation & 0xFFFF_FFFF) as u32).to_le_bytes());
        out.extend_from_slice(&body);
        let seal = *blake3::hash(&out).as_bytes();
        out.extend_from_slice(&seal);
        out
    }

    /// Decodes and `BLAKE3-256` verifies a raw `RDST` image produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VaultStateError> {
        if bytes.len() < STATE_HEADER_LEN + 32 {
            return Err(VaultStateError::Truncated);
        }
        if bytes[0..4] != STATE_MAGIC {
            return Err(VaultStateError::InvalidMagic);
        }
        let ver = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        if ver != STATE_VERSION {
            return Err(VaultStateError::UnsupportedVersion(ver));
        }
        let body_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let expected_total = STATE_HEADER_LEN
            .checked_add(body_len)
            .and_then(|v| v.checked_add(32))
            .ok_or(VaultStateError::Truncated)?;
        if bytes.len() < expected_total {
            return Err(VaultStateError::Truncated);
        }
        let seal_off = STATE_HEADER_LEN + body_len;
        let computed = blake3::hash(&bytes[..seal_off]);
        if computed.as_bytes() != &bytes[seal_off..seal_off + 32] {
            return Err(VaultStateError::HashMismatch);
        }

        let mut r = ByteReader::new(&bytes[STATE_HEADER_LEN..seal_off]);

        // 1. Metadata
        let saved_utc_s = r.read_u64()?;
        let generation = r.read_u64()?;
        let last_molt_utc_s = r.read_u64()?;

        // 2. Brick 4 DynamicsStasisState
        let pearl_top_k = r.read_u8()?;
        let hawkes_saved_utc_s = r.read_u64()?;
        let hawkes_tick = r.read_u64()?;
        let mut excitation_q28 = [0i64; NUM_FIELDS];
        for v in &mut excitation_q28 {
            *v = r.read_i64()?;
        }
        let mut stress_q28 = [0i64; NUM_FIELDS];
        for v in &mut stress_q28 {
            *v = r.read_i64()?;
        }
        let mut history_q14 = [[0i32; CSD_WINDOW]; NUM_FIELDS];
        for row in &mut history_q14 {
            for v in row.iter_mut() {
                *v = r.read_i32()?;
            }
        }
        let history_len = r.read_u8()?;
        let history_pos = r.read_u8()?;
        let history_accum_q28 = r.read_i64()?;

        let mut dynamics = DynamicsStasisState {
            hawkes: HawkesStasisState {
                saved_utc_s: hawkes_saved_utc_s,
                tick: hawkes_tick,
                excitation_q28,
                stress_q28,
                history_q14,
                history_len,
                history_pos,
                history_accum_q28,
            },
            pearl_top_k,
            fast_te: None,
        };

        // 3. Brick 5 InferenceStasisState
        let inf_saved_utc_s = r.read_u64()?;
        let mask = unpack_operator_mask(r.read_u8()?);

        // 3a. RegimeStasisState
        let reg_tick = r.read_u64()?;
        let mut probs_q28 = [[0i64; NUM_REGIMES]; NUM_FIELDS];
        for row in &mut probs_q28 {
            for v in row.iter_mut() {
                *v = r.read_i64()?;
            }
        }
        let mut n_eff_q14 = [0i32; NUM_FIELDS];
        for v in &mut n_eff_q14 {
            *v = r.read_i32()?;
        }
        let mut prev_z_q14 = [0i32; NUM_FIELDS];
        for v in &mut prev_z_q14 {
            *v = r.read_i32()?;
        }
        let mut reg_prev_ar1_q14 = [0i16; NUM_FIELDS];
        for v in &mut reg_prev_ar1_q14 {
            *v = r.read_i16()?;
        }

        // 3b. DetectorStasisState
        let det_tick = r.read_u64()?;
        let mut log_sr_q14 = [0i32; NUM_FIELDS];
        for v in &mut log_sr_q14 {
            *v = r.read_i32()?;
        }
        let mut log_cusum_q14 = [0i32; NUM_FIELDS];
        for v in &mut log_cusum_q14 {
            *v = r.read_i32()?;
        }
        let mut det_prev_ar1_q14 = [0i16; NUM_FIELDS];
        for v in &mut det_prev_ar1_q14 {
            *v = r.read_i16()?;
        }

        // 3c. CalibratorStasisState
        let mut expert_probs_q28 = [[[0i64; NUM_REGIMES]; NUM_FIELDS]; NUM_EXPERTS];
        for exp in &mut expert_probs_q28 {
            for row in exp.iter_mut() {
                for v in row.iter_mut() {
                    *v = r.read_i64()?;
                }
            }
        }
        let mut expert_weights_q14 = [[0i16; NUM_EXPERTS]; NUM_FIELDS];
        for row in &mut expert_weights_q14 {
            for v in row.iter_mut() {
                *v = r.read_i16()?;
            }
        }
        let mut pav4_tilt_q14 = [[0i16; NUM_PAV4_STRATA]; NUM_FIELDS];
        for row in &mut pav4_tilt_q14 {
            for v in row.iter_mut() {
                *v = r.read_i16()?;
            }
        }
        let mut pav4_fisher_q14 = [[0i32; NUM_PAV4_STRATA]; NUM_FIELDS];
        for row in &mut pav4_fisher_q14 {
            for v in row.iter_mut() {
                *v = r.read_i32()?;
            }
        }

        let inference = InferenceStasisState {
            saved_utc_s: inf_saved_utc_s,
            mask,
            regime: RegimeStasisState {
                tick: reg_tick,
                probs_q28,
                n_eff_q14,
                prev_z_q14,
                prev_ar1_q14: reg_prev_ar1_q14,
            },
            detector: DetectorStasisState {
                tick: det_tick,
                log_sr_q14,
                log_cusum_q14,
                prev_ar1_q14: det_prev_ar1_q14,
            },
            calibrator: CalibratorStasisState {
                expert_probs_q28,
                expert_weights_q14,
                pav4_tilt_q14,
                pav4_fisher_q14,
            },
        };

        // 4. Brick 6 SecularStasisState
        let secular = SecularStasisState {
            saved_utc_s: r.read_u64()?,
            tick: r.read_u64()?,
            ema_acute_rupture_q28: r.read_i64()?,
            ema_law0_v_preserve_q28: r.read_i64()?,
            prev_kardashev_100y_q14: r.read_i32()?,
            prev_survival_100y_q14: r.read_i16()?,
            peak_law0_v_preserve_q14: r.read_i16()?,
            cumulative_starved_ticks: r.read_u64()?,
        };

        // 5. Brick 7A AutoAuditEngine + StratifiedVitterCoreset
        let audit_len = r.read_u32()? as usize;
        let audit_slice = r.take(audit_len)?;
        let auto_audit = AutoAuditEngine::from_bytes(audit_slice)
            .ok_or(VaultStateError::CorruptSubpayload("AutoAuditEngine"))?;

        let coreset_len = r.read_u32()? as usize;
        let coreset_slice = r.take(coreset_len)?;
        let coreset = StratifiedVitterCoreset::from_bytes(coreset_slice).ok_or(
            VaultStateError::CorruptSubpayload("StratifiedVitterCoreset"),
        )?;

        // 6. Seen hashes ring
        let hash_count = (r.read_u16()? as usize).min(SEEN_HASH_RING_CAP);
        let mut seen_hashes = Vec::with_capacity(hash_count);
        for _ in 0..hash_count {
            let h_bytes: [u8; 32] = r.take(32)?.try_into().unwrap();
            seen_hashes.push(h_bytes);
        }

        // 7. Optional backward-compatible trailing fast 15-min BTE-P2 ring (`FTR1`)
        if r.remaining() > 0 {
            let tag = r.take(4)?;
            if tag != FAST_TE_EXT_MAGIC {
                return Err(VaultStateError::CorruptSubpayload("FastTeStasisState"));
            }
            let len = r.read_u8()?;
            let pos = r.read_u8()?;
            let has_bucket = r.read_u8()?;
            let raw_bucket = r.read_u64()?;
            let bucket_idx = if has_bucket != 0 {
                Some(raw_bucket)
            } else {
                None
            };
            let mut accum_q14 = [0i32; NUM_FIELDS];
            for v in &mut accum_q14 {
                *v = r.read_i32()?;
            }
            let mut ring_q14 = [[0i32; BTE_MAX_WINDOW]; NUM_FIELDS];
            for row in &mut ring_q14 {
                for v in row.iter_mut() {
                    *v = r.read_i32()?;
                }
            }
            dynamics.fast_te = Some(FastTeStasisState {
                ring_q14,
                accum_q14,
                len,
                pos,
                bucket_idx,
            });
        }

        Ok(Self {
            saved_utc_s,
            generation,
            last_molt_utc_s,
            dynamics,
            inference,
            secular,
            auto_audit,
            coreset,
            seen_hashes,
        })
    }

    /// Encodes this checkpoint into one or more `4096`-byte `16`-way `RS(255,223)` + `BLAKE3`
    /// append-only Vault sectors carrying self-identifying `RDSF` fragment headers.
    pub fn to_vault_sectors(
        &self,
        base_seq: u64,
    ) -> Result<Vec<[u8; SECTOR_SIZE]>, VaultStateError> {
        let raw = self.to_bytes();
        let total_chunks = raw.len().div_ceil(FRAG_DATA_CAP).max(1);
        if total_chunks > MAX_STATE_CHUNKS {
            return Err(VaultStateError::PayloadTooLarge(raw.len()));
        }

        // Deterministic checkpoint ID derived from BLAKE3 digest + base_seq.
        let digest = blake3::hash(&raw);
        let hash_u64 = u64::from_le_bytes(digest.as_bytes()[0..8].try_into().unwrap());
        let checkpoint_id = hash_u64 ^ base_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);

        let mut sectors = Vec::with_capacity(total_chunks);
        let mut frag_buf = Vec::with_capacity(VAULT_SECTOR_DATA_CAP);

        for (idx, chunk) in raw.chunks(FRAG_DATA_CAP).enumerate() {
            frag_buf.clear();
            frag_buf.extend_from_slice(&FRAG_MAGIC);
            frag_buf.extend_from_slice(&checkpoint_id.to_le_bytes());
            frag_buf.extend_from_slice(&(idx as u16).to_le_bytes());
            frag_buf.extend_from_slice(&(total_chunks as u16).to_le_bytes());
            frag_buf.extend_from_slice(chunk);

            let seq = base_seq.saturating_add(idx as u64);
            let sector = encode_vault_sector(&frag_buf, seq, VAULT_STATE_SECTOR_FLAGS)?;
            sectors.push(sector);
        }

        Ok(sectors)
    }

    /// Crash-tolerant reverse scanner over an append-only Vault sector slice:
    ///
    /// - RS-heals and `BLAKE3`-verifies every sector in-place (tolerating up to `16 x 16 = 256`
    ///   corrupted bytes per sector).
    /// - Cleanly skips unrecoverable/torn sectors (e.g., mid-append power loss).
    /// - Reassembles fragments grouped by `checkpoint_id` in descending chronological `seq` order,
    ///   returning the newest complete checkpoint passing full `RDST` + `BLAKE3-256` verification.
    pub fn decode_latest_from_vault_sectors(
        sectors: &mut [[u8; SECTOR_SIZE]],
    ) -> Option<(Self, VaultStateLoadReport)> {
        struct PendingCheckpoint {
            max_seq: u64,
            total_chunks: u16,
            chunks: Vec<Option<Vec<u8>>>,
        }

        let mut total_rs_repaired = 0usize;
        let mut corrupted_skipped = 0usize;
        let mut groups: BTreeMap<u64, PendingCheckpoint> = BTreeMap::new();

        for sector in sectors.iter_mut() {
            match decode_vault_sector(sector) {
                Ok((seq, flags, payload, repaired)) => {
                    total_rs_repaired = total_rs_repaired.saturating_add(repaired);
                    if (flags & VAULT_STATE_SECTOR_FLAGS) == 0 || payload.len() < FRAG_HEADER_LEN {
                        continue;
                    }
                    if payload[0..4] != FRAG_MAGIC {
                        continue;
                    }
                    let checkpoint_id = u64::from_le_bytes(payload[4..12].try_into().unwrap());
                    let chunk_idx = u16::from_le_bytes(payload[12..14].try_into().unwrap());
                    let total_chunks = u16::from_le_bytes(payload[14..16].try_into().unwrap());
                    if total_chunks == 0
                        || (total_chunks as usize) > MAX_STATE_CHUNKS
                        || chunk_idx >= total_chunks
                    {
                        continue;
                    }

                    let entry = groups
                        .entry(checkpoint_id)
                        .or_insert_with(|| PendingCheckpoint {
                            max_seq: seq,
                            total_chunks,
                            chunks: vec![None; total_chunks as usize],
                        });
                    if entry.total_chunks != total_chunks {
                        continue;
                    }
                    if seq > entry.max_seq {
                        entry.max_seq = seq;
                    }
                    entry.chunks[chunk_idx as usize] = Some(payload[FRAG_HEADER_LEN..].to_vec());
                }
                Err(_) => {
                    corrupted_skipped = corrupted_skipped.saturating_add(1);
                }
            }
        }

        // Order candidate checkpoints from newest (`max_seq` descending) to oldest.
        let mut ordered: Vec<(u64, PendingCheckpoint)> = groups.into_iter().collect();
        ordered.sort_by(|a, b| b.1.max_seq.cmp(&a.1.max_seq).then_with(|| b.0.cmp(&a.0)));

        let mut incomplete_skipped = 0usize;
        for (ckpt_id, pending) in ordered {
            if pending.chunks.iter().any(|c| c.is_none()) {
                incomplete_skipped = incomplete_skipped.saturating_add(1);
                continue;
            }
            let total_len: usize = pending
                .chunks
                .iter()
                .map(|c| c.as_ref().map_or(0, Vec::len))
                .sum();
            let mut assembled = Vec::with_capacity(total_len);
            for part in &pending.chunks {
                assembled.extend_from_slice(part.as_ref().unwrap());
            }
            if let Ok(state) = Self::from_bytes(&assembled) {
                return Some((
                    state,
                    VaultStateLoadReport {
                        checkpoint_id: ckpt_id,
                        chunks_used: pending.total_chunks,
                        raw_bytes_len: assembled.len(),
                        repaired_rs_bytes: total_rs_repaired,
                        corrupted_sectors_skipped: corrupted_skipped,
                        incomplete_checkpoints_skipped: incomplete_skipped,
                    },
                ));
            }
            incomplete_skipped = incomplete_skipped.saturating_add(1);
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{DynamicsEngine, HawkesInput};
    use crate::inference::InferenceEngine;
    use crate::inference::regime::RegimeId;
    use crate::math::fixed::Q14_ONE_I16;
    use crate::ontology::taxonomy::FieldId;
    use crate::secular::SecularEngine;
    use crate::seed::RadiantSeed;
    use crate::vault::audit::{CORESET_CAP, CoresetEpisode, WEEK_SECS};

    fn build_rich_vault_state(
        generation: u64,
        n_coreset: usize,
        n_hashes: usize,
    ) -> RadiantVaultState {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(&seed);
        let mut sec_eng = SecularEngine::new();
        let mut audit = AutoAuditEngine::new();
        let mut coreset = StratifiedVitterCoreset::new();

        let mut last_ts = 1_700_000_000u64;
        for w in 1..=10u64 {
            last_ts = 1_700_000_000 + w * WEEK_SECS;
            let input = if w >= 5 {
                HawkesInput {
                    shock_q14: [10_500; NUM_FIELDS],
                    damper_q14: [0; NUM_FIELDS],
                    timestamp_epoch: last_ts,
                }
            } else {
                HawkesInput::zero(last_ts)
            };
            let d = dyn_eng.step(&seed, &input);
            let i = inf_eng.step_dynamics(&seed, &d, Q14_ONE_I16);
            let _ = sec_eng.step(&seed, &d, &i);
            let _ = audit.record_and_audit(last_ts, &i, &[0; NUM_FIELDS]);
        }

        for k in 0..n_coreset {
            coreset.ingest(CoresetEpisode {
                timestamp_s: last_ts + (k as u64) * 3_600,
                field: FieldId::ALL[k % NUM_FIELDS],
                realized: RegimeId::from_u8((k % NUM_REGIMES) as u8),
                shock_q14: (k as i32) * 120,
                damper_q14: 0,
                stress_q14: ((k * 97) % 16_000) as i16,
                rho_eff_q14: 8_470 + (k as i32) * 40,
                baseline_probs_q14: [10_000, 3_000, 2_000, 1_384],
            });
        }

        let mut seen_hashes = Vec::with_capacity(n_hashes);
        for k in 0..n_hashes {
            let h = *blake3::hash(&k.to_le_bytes()).as_bytes();
            seen_hashes.push(h);
        }

        RadiantVaultState {
            saved_utc_s: last_ts,
            generation,
            last_molt_utc_s: last_ts.saturating_sub(86_400),
            dynamics: dyn_eng.export_stasis(last_ts),
            inference: inf_eng.export_stasis(last_ts),
            secular: sec_eng.export_stasis(last_ts),
            auto_audit: audit,
            coreset,
            seen_hashes,
        }
    }

    #[test]
    fn test_vault_state_raw_zero_lsb_roundtrip_and_tamper_detection() {
        let state = build_rich_vault_state(3, 32, 24);
        let raw = state.to_bytes();
        let decoded = RadiantVaultState::from_bytes(&raw).expect("valid RDST decode");
        assert_eq!(
            state, decoded,
            "RDST binary roundtrip must be 0-LSB bit-exact"
        );

        // Flip 1 single bit in the body -> BLAKE3 seal must reject immediately.
        let mut tampered = raw.clone();
        tampered[STATE_HEADER_LEN + 17] ^= 0x01;
        assert_eq!(
            RadiantVaultState::from_bytes(&tampered),
            Err(VaultStateError::HashMismatch)
        );
    }

    #[test]
    fn test_vault_state_multi_sector_rs_bitrot_self_healing() {
        // Max-size realistic state (~75 KiB => ~22 sectors of 4096 bytes each).
        let state = build_rich_vault_state(7, CORESET_CAP, SEEN_HASH_RING_CAP);
        let mut sectors = state.to_vault_sectors(100).expect("sector encode");
        assert!(
            sectors.len() >= 4,
            "full state with 128 coreset + 2048 hashes should span >= 4 vault sectors, got {}",
            sectors.len()
        );

        // Inject heavy bit-rot: 12 distinct bytes corrupted in EVERY sector (well within RS t=16 per lane).
        for (s_idx, sec) in sectors.iter_mut().enumerate() {
            for k in 0..12usize {
                let pos = 32 + k * 257 + (s_idx * 13);
                sec[pos % 4080] ^= 0xA5;
            }
        }

        let (restored, rep) = RadiantVaultState::decode_latest_from_vault_sectors(&mut sectors)
            .expect("RS-healed multi-sector decode");
        assert_eq!(state, restored, "RS-healed state must be 0-LSB identical");
        assert!(
            rep.repaired_rs_bytes >= sectors.len() * 12,
            "expected >= {} repaired bytes, got {}",
            sectors.len() * 12,
            rep.repaired_rs_bytes
        );
        assert_eq!(rep.corrupted_sectors_skipped, 0);
    }

    #[test]
    fn test_vault_state_crash_tolerant_fallback_on_partial_tail_append() {
        let ckpt1 = build_rich_vault_state(1, 48, 64);
        let ckpt2 = build_rich_vault_state(2, 96, 128);

        let mut log = ckpt1.to_vault_sectors(10).expect("ckpt1 encode");
        let mut ckpt2_secs = ckpt2.to_vault_sectors(20).expect("ckpt2 encode");
        assert!(ckpt2_secs.len() >= 2);

        // Simulate power failure mid-append: keep chunk 0 of ckpt2, destroy chunk 1 completely.
        for b in &mut ckpt2_secs[1] {
            *b = 0xFF;
        }
        log.push(ckpt2_secs[0]);
        log.push(ckpt2_secs[1]);

        let (restored, rep) = RadiantVaultState::decode_latest_from_vault_sectors(&mut log)
            .expect("crash-tolerant fallback to ckpt1");
        assert_eq!(
            restored, ckpt1,
            "must atomically fall back to latest complete checkpoint #1"
        );
        assert_eq!(rep.corrupted_sectors_skipped, 1);
        assert_eq!(rep.incomplete_checkpoints_skipped, 1);
    }

    #[test]
    fn test_vault_state_latest_checkpoint_wins_and_seen_hash_ring() {
        let mut ckpt1 = build_rich_vault_state(1, 16, 4);
        let ckpt2 = build_rich_vault_state(2, 24, 8);

        let mut log = ckpt1.to_vault_sectors(1).expect("ckpt1");
        log.extend(ckpt2.to_vault_sectors(10).expect("ckpt2"));

        let (latest, _) =
            RadiantVaultState::decode_latest_from_vault_sectors(&mut log).expect("latest decode");
        assert_eq!(latest.generation, 2);
        assert_eq!(latest, ckpt2);

        // Verify anti-replay ring deduplication and strict cap <= SEEN_HASH_RING_CAP.
        ckpt1.seen_hashes.clear();
        for i in 0..(SEEN_HASH_RING_CAP as u32 + 16) {
            let d = *blake3::hash(&i.to_le_bytes()).as_bytes();
            assert!(ckpt1.record_seen_hash(d));
            assert!(
                !ckpt1.record_seen_hash(d),
                "duplicate digest must be rejected"
            );
        }
        assert_eq!(ckpt1.seen_hashes.len(), SEEN_HASH_RING_CAP);
    }

    #[test]
    fn test_vault_state_ftr1_fast_te_roundtrip_hiatus_and_legacy_compat() {
        use crate::dynamics::FAST_TE_CADENCE_SECS;
        use crate::seed::RadiantSeed;

        let mut ckpt = build_rich_vault_state(3, 18, 6);
        ckpt.dynamics.fast_te = None;
        let legacy_bytes = ckpt.to_bytes();
        let legacy_dec = RadiantVaultState::from_bytes(&legacy_bytes).expect("legacy decode");
        assert_eq!(legacy_dec.dynamics.fast_te, None);

        let mut ring_q14 = [[0i32; BTE_MAX_WINDOW]; NUM_FIELDS];
        for f in 0..NUM_FIELDS {
            for k in 0..14usize {
                ring_q14[f][k] = ((f as i32 + 1) * 317) - ((k as i32) * 19);
            }
        }
        let ft = FastTeStasisState {
            ring_q14,
            accum_q14: [120, -240, 360, 0, 512, -90, 777, 42],
            len: 14,
            pos: 14,
            bucket_idx: Some(1_955_555),
        };
        ckpt.dynamics.fast_te = Some(ft.clone());

        let ftr1_bytes = ckpt.to_bytes();
        assert_eq!(ftr1_bytes.len(), legacy_bytes.len() + 2_095);
        let mut sectors = ckpt.to_vault_sectors(1).expect("ftr1 sectors");
        let (decoded, _) =
            RadiantVaultState::decode_latest_from_vault_sectors(&mut sectors).expect("ftr1 decode");
        assert_eq!(decoded, ckpt);
        assert_eq!(decoded.dynamics.fast_te.as_ref(), Some(&ft));

        let seed = RadiantSeed::from_canonical_mechanisms(1_760_000_000);
        let saved_ts = decoded.dynamics.hawkes.saved_utc_s;
        let mut dyn_eng = DynamicsEngine::new();

        // Hiatus < 16 h: exact 0-LSB resume of fast 15-min BTE-P2 ring.
        dyn_eng.restore_from_stasis(&seed, &decoded.dynamics, saved_ts + 3_600);
        assert_eq!(dyn_eng.export_stasis(saved_ts + 3_600).fast_te, Some(ft));

        // Hiatus >= 16 h: clean reset prevents stale mixed time-base bias.
        let stale_ts = saved_ts + (BTE_MAX_WINDOW as u64) * FAST_TE_CADENCE_SECS;
        dyn_eng.restore_from_stasis(&seed, &decoded.dynamics, stale_ts);
        assert_eq!(dyn_eng.export_stasis(stale_ts).fast_te, None);
    }
}
