//! THE RADIANT (`0.1.0` — Prime Radiant) — Vault: 2D `RS(255,223)` + `BLAKE3-256` + `3x TMR` Storage Armor
//!
//! 100% pure Rust, deterministic, zero C/C++ cross-toolchain dependencies across all 5 Pentarchy
//! targets (`x86_64`, `aarch64`, `riscv64gc` static `+crt-static`).
//!
//! Frame Geometry:
//! - Hardware Sector: `4096` bytes (`16` byte-interleaved `RS(255,223)` codewords = `4080`B + `16`B tag)
//!   carrying `3568` raw payload bytes (`16 * 223`) and healing up to `256`-byte contiguous bursts.
//! - SuperFrame: `223` data sectors (`795,664`B payload) + `32` vertical `RS(255,223)` parity sectors
//!   + `3x TMR` Merkle-protected `SuperFrameDirectory`, healing up to `32` ENTIRE DEAD 4KiB sectors.
//! - Vault Sector: Self-contained `4096`B append-only record (`2`B len + `<=3534`B data + `32`B `BLAKE3`).
//! - Global Envelope: `[Static Binary] [Armored Seed] [Append-Only Vault] [3x TMR TailAnchor (192B)]`.

#![allow(clippy::needless_range_loop)]

use std::fmt;

/// Universal safe disk cap expanded to `10 GiB`, 4 was too short for the future (64-bit targets, 4 KiB-aligned).
pub const MAX_VAULT_BYTES: u64 = 10_u64 * 1024 * 1024 * 1024;

pub const SECTOR_SIZE: usize = 4096;
pub const SECTOR_INTERLEAVE: usize = 16;
pub const RS_N: usize = 255;
pub const RS_K: usize = 223;
pub const RS_PARITY: usize = RS_N - RS_K; // 32
pub const SECTOR_RS_BYTES: usize = SECTOR_INTERLEAVE * RS_N; // 4080
pub const SECTOR_PAYLOAD_BYTES: usize = SECTOR_INTERLEAVE * RS_K; // 3568
pub const VAULT_SECTOR_DATA_CAP: usize = SECTOR_PAYLOAD_BYTES - 34; // 2B len + 3534B data + 32B BLAKE3

pub const SUPERFRAME_DATA_SECTORS: usize = RS_K; // 223
pub const SUPERFRAME_PARITY_SECTORS: usize = RS_PARITY; // 32
pub const SUPERFRAME_TOTAL_SECTORS: usize = RS_N; // 255
pub const SUPERFRAME_PAYLOAD_CAP: usize = SUPERFRAME_DATA_SECTORS * SECTOR_PAYLOAD_BYTES; // 795,664

pub const SUPERBLOCK_SIZE: usize = 128;
pub const TAIL_ANCHOR_SIZE: usize = 64;
pub const TAIL_TMR_SIZE: usize = TAIL_ANCHOR_SIZE * 3; // 192 bytes at EOF

const SUPERBLOCK_MAGIC: [u8; 8] = *b"SPHN_SB1";
const TAIL_MAGIC: [u8; 8] = *b"SPHN_TL1";
const FRAME_DIR_MAGIC: [u8; 8] = *b"SPHN_FD1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArmorError {
    InvalidGeometry(&'static str),
    CorruptMagic,
    HashMismatch,
    TooManyErrors,
    SectorNeedsVerticalRebuild,
    VaultCapReached {
        current: u64,
        attempted: u64,
        cap: u64,
    },
    UnrecoverableSuperblock,
    UnrecoverableTailAnchor,
}

impl fmt::Display for ArmorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry(msg) => write!(f, "invalid armor geometry: {msg}"),
            Self::CorruptMagic => write!(f, "corrupt armor magic"),
            Self::HashMismatch => write!(f, "BLAKE3 integrity mismatch"),
            Self::TooManyErrors => write!(f, "exceeded RS(255,223) correction capacity"),
            Self::SectorNeedsVerticalRebuild => {
                write!(f, "sector requires 2D vertical erasure rebuild")
            }
            Self::VaultCapReached {
                current,
                attempted,
                cap,
            } => {
                write!(
                    f,
                    "10 GiB vault cap reached (current={current}, add={attempted}, cap={cap})"
                )
            }
            Self::UnrecoverableSuperblock => {
                write!(f, "all 3x TMR superblock copies damaged beyond repair")
            }
            Self::UnrecoverableTailAnchor => {
                write!(f, "tail anchor missing or damaged beyond 3x TMR repair")
            }
        }
    }
}

impl std::error::Error for ArmorError {}

// ===============================================================================
// 1. GF(2^8) (0x11D) + Erasure-Augmented RS(255, 223) Codec (Compile-Time Tables)
// ===============================================================================

const GF_PRIM_POLY: u16 = 0x11D;

const fn build_gf_tables() -> ([u8; 512], [u8; 256]) {
    let mut exp = [0_u8; 512];
    let mut log = [0_u8; 256];
    let mut x: u16 = 1;
    let mut i = 0usize;
    while i < 255 {
        exp[i] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if (x & 0x100) != 0 {
            x ^= GF_PRIM_POLY;
        }
        i += 1;
    }
    let mut j = 255usize;
    while j < 512 {
        exp[j] = exp[j - 255];
        j += 1;
    }
    (exp, log)
}

const GF_TABLES: ([u8; 512], [u8; 256]) = build_gf_tables();
const GF_EXP: [u8; 512] = GF_TABLES.0;
const GF_LOG: [u8; 256] = GF_TABLES.1;

#[inline(always)]
const fn gf_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        GF_EXP[GF_LOG[a as usize] as usize + GF_LOG[b as usize] as usize]
    }
}

#[inline(always)]
const fn gf_div(a: u8, b: u8) -> u8 {
    if a == 0 {
        return 0;
    }
    let diff = (GF_LOG[a as usize] as i32) - (GF_LOG[b as usize] as i32);
    let idx = if diff < 0 { diff + 255 } else { diff };
    GF_EXP[idx as usize]
}

const fn build_rs_generator() -> [u8; RS_PARITY + 1] {
    let mut g = [0_u8; RS_PARITY + 1];
    g[0] = 1;
    let mut deg = 0usize;
    let mut root_idx = 0usize;
    while root_idx < RS_PARITY {
        let root = GF_EXP[root_idx];
        let mut i = deg + 1;
        while i > 0 {
            g[i] = g[i - 1] ^ gf_mul(g[i], root);
            i -= 1;
        }
        g[0] = gf_mul(g[0], root);
        deg += 1;
        root_idx += 1;
    }
    g
}

static RS_GEN: [u8; RS_PARITY + 1] = build_rs_generator();

/// Encode a `223`-byte message into a systematic `255`-byte `RS(255, 223)` codeword.
pub fn rs_encode(msg: &[u8; RS_K], cw: &mut [u8; RS_N]) {
    cw[..RS_K].copy_from_slice(msg);
    cw[RS_K..].fill(0);

    for i in 0..RS_K {
        let feedback = cw[i] ^ cw[RS_K];
        if feedback != 0 {
            for j in 0..(RS_PARITY - 1) {
                let g_coeff = RS_GEN[RS_PARITY - 1 - j];
                cw[RS_K + j] = cw[RS_K + j + 1] ^ gf_mul(feedback, g_coeff);
            }
            cw[RS_N - 1] = gf_mul(feedback, RS_GEN[0]);
        } else {
            for j in 0..(RS_PARITY - 1) {
                cw[RS_K + j] = cw[RS_K + j + 1];
            }
            cw[RS_N - 1] = 0;
        }
    }
}

/// Compute `32` syndromes `S_j = C(alpha^j)` (`j = 0..32`) for a `255`-byte codeword.
#[inline]
pub fn rs_syndromes(cw: &[u8; RS_N]) -> [u8; RS_PARITY] {
    let mut syn = [0_u8; RS_PARITY];
    for j in 0..RS_PARITY {
        let root = GF_EXP[j];
        let mut acc = 0_u8;
        for i in 0..RS_N {
            acc = gf_mul(acc, root) ^ cw[i];
        }
        syn[j] = acc;
    }
    syn
}

/// Decode and repair a `255`-byte `RS(255, 223)` codeword in-place (`2*v + e <= 32`).
pub fn rs_decode_with_erasures(
    cw: &mut [u8; RS_N],
    erasures: &[usize],
) -> Result<usize, ArmorError> {
    if erasures.len() > RS_PARITY {
        return Err(ArmorError::TooManyErrors);
    }
    for &pos in erasures {
        if pos >= RS_N {
            return Err(ArmorError::InvalidGeometry("erasure index >= 255"));
        }
    }

    let syn = rs_syndromes(cw);
    if syn.iter().all(|&s| s == 0) {
        return Ok(0);
    }

    let mut err_loc = [0_u8; RS_PARITY + 1];
    let mut old_loc = [0_u8; RS_PARITY + 1];
    err_loc[0] = 1;

    for &pos in erasures {
        let x_k = GF_EXP[RS_N - 1 - pos];
        for j in (1..=RS_PARITY).rev() {
            err_loc[j] ^= gf_mul(err_loc[j - 1], x_k);
        }
    }

    let e = erasures.len();
    old_loc[..=e].copy_from_slice(&err_loc[..=e]);

    let mut l_deg = e;
    let mut m: usize = 1;
    let mut b: u8 = 1;

    for n in e..RS_PARITY {
        let mut disc = syn[n];
        for i in 1..=l_deg {
            disc ^= gf_mul(err_loc[i], syn[n - i]);
        }

        if disc == 0 {
            m += 1;
        } else {
            let scale = gf_div(disc, b);
            let mut next_loc = err_loc;
            for i in 0..=(RS_PARITY - m) {
                next_loc[i + m] ^= gf_mul(scale, old_loc[i]);
            }
            if 2 * l_deg <= n + e {
                let new_l = n + 1 - l_deg + e;
                if new_l > RS_PARITY {
                    return Err(ArmorError::TooManyErrors);
                }
                old_loc.copy_from_slice(&err_loc);
                b = disc;
                l_deg = new_l;
                m = 1;
            } else {
                m += 1;
            }
            err_loc = next_loc;
        }
    }

    if l_deg == 0 || (2 * l_deg - e) > RS_PARITY {
        return Err(ArmorError::TooManyErrors);
    }

    let mut found_positions = [0usize; RS_PARITY];
    let mut found_count = 0usize;
    for pos in 0..RS_N {
        let x_inv = GF_EXP[(pos + 1) % RS_N];
        let mut val = 0_u8;
        let mut pow = 1_u8;
        for j in 0..=l_deg {
            val ^= gf_mul(err_loc[j], pow);
            pow = gf_mul(pow, x_inv);
        }
        if val == 0 {
            if found_count >= RS_PARITY {
                return Err(ArmorError::TooManyErrors);
            }
            found_positions[found_count] = pos;
            found_count += 1;
        }
    }

    if found_count != l_deg {
        return Err(ArmorError::TooManyErrors);
    }

    let mut omega = [0_u8; RS_PARITY];
    for i in 0..RS_PARITY {
        let mut acc = 0_u8;
        for j in 0..=i.min(l_deg) {
            acc ^= gf_mul(syn[i - j], err_loc[j]);
        }
        omega[i] = acc;
    }

    let mut repaired = 0usize;
    for idx in 0..found_count {
        let pos = found_positions[idx];
        let x_k = GF_EXP[RS_N - 1 - pos];
        let x_inv = GF_EXP[(pos + 1) % RS_N];

        let mut num = 0_u8;
        let mut pow = 1_u8;
        for j in 0..RS_PARITY {
            num ^= gf_mul(omega[j], pow);
            pow = gf_mul(pow, x_inv);
        }
        num = gf_mul(num, x_k);

        let mut den = 0_u8;
        let x_inv_sq = gf_mul(x_inv, x_inv);
        let mut pow_even = 1_u8;
        let mut j = 1usize;
        while j <= l_deg {
            den ^= gf_mul(err_loc[j], pow_even);
            pow_even = gf_mul(pow_even, x_inv_sq);
            j += 2;
        }
        if den == 0 {
            return Err(ArmorError::TooManyErrors);
        }

        let mag = gf_div(num, den);
        if mag != 0 {
            cw[pos] ^= mag;
            repaired += 1;
        }
    }

    let verify = rs_syndromes(cw);
    if verify.iter().any(|&s| s != 0) {
        return Err(ArmorError::TooManyErrors);
    }

    Ok(repaired)
}

// ==========================================================================================
// 2. 3x TMR Bitwise Majority Voter, 4 KiB Interleaved Sector Codec, & Vault Sectors
// ==========================================================================================

/// Triple Modular Redundancy bitwise voter: `out[i] = (a & b) | (b & c) | (a & c)`.
pub fn tmr_vote_bytes(a: &[u8], b: &[u8], c: &[u8], out: &mut [u8]) -> usize {
    let n = a.len().min(b.len()).min(c.len()).min(out.len());
    let mut disagreements = 0usize;
    for i in 0..n {
        let v = (a[i] & b[i]) | (b[i] & c[i]) | (a[i] & c[i]);
        out[i] = v;
        if a[i] != v || b[i] != v || c[i] != v {
            disagreements += 1;
        }
    }
    disagreements
}

/// Encode up to `3568` payload bytes into a 4 KiB 16-way byte-interleaved `RS(255, 223)` sector.
pub fn encode_sector(
    payload: &[u8],
    seq: u64,
    flags: u32,
) -> Result<([u8; SECTOR_SIZE], [u8; 32]), ArmorError> {
    if payload.len() > SECTOR_PAYLOAD_BYTES {
        return Err(ArmorError::InvalidGeometry(
            "sector payload exceeds 3568 bytes",
        ));
    }

    let mut padded = [0_u8; SECTOR_PAYLOAD_BYTES];
    padded[..payload.len()].copy_from_slice(payload);

    let mut sector = [0_u8; SECTOR_SIZE];
    let mut msg = [0_u8; RS_K];
    let mut cw = [0_u8; RS_N];

    for lane in 0..SECTOR_INTERLEAVE {
        for j in 0..RS_K {
            msg[j] = padded[j * SECTOR_INTERLEAVE + lane];
        }
        rs_encode(&msg, &mut cw);
        for j in 0..RS_N {
            sector[j * SECTOR_INTERLEAVE + lane] = cw[j];
        }
    }

    sector[4080..4088].copy_from_slice(&seq.to_le_bytes());
    sector[4088..4092].copy_from_slice(&flags.to_le_bytes());
    sector[4092..4096].copy_from_slice(&(payload.len() as u32).to_le_bytes());

    let digest = *blake3::hash(&sector).as_bytes();
    Ok((sector, digest))
}

#[inline]
pub fn sector_header(sector: &[u8; SECTOR_SIZE]) -> (u64, u32, usize) {
    let seq = u64::from_le_bytes(sector[4080..4088].try_into().unwrap());
    let flags = u32::from_le_bytes(sector[4088..4092].try_into().unwrap());
    let len = u32::from_le_bytes(sector[4092..4096].try_into().unwrap()) as usize;
    (seq, flags, len.min(SECTOR_PAYLOAD_BYTES))
}

#[inline]
pub fn sector_payload_bytes(sector: &[u8; SECTOR_SIZE], out: &mut [u8]) -> usize {
    let (_, _, len) = sector_header(sector);
    let copy_len = len.min(out.len());
    out[..copy_len].copy_from_slice(&sector[..copy_len]);
    copy_len
}

/// Fast-path verify `BLAKE3-256`; if damaged, heal via horizontal 16-way interleaved `RS(255, 223)`.
pub fn heal_sector_horizontal(
    sector: &mut [u8; SECTOR_SIZE],
    expected_hash: &[u8; 32],
) -> Result<usize, ArmorError> {
    if blake3::hash(sector).as_bytes() == expected_hash {
        return Ok(0);
    }

    let mut cw = [0_u8; RS_N];
    let mut total_repaired = 0usize;

    for lane in 0..SECTOR_INTERLEAVE {
        for j in 0..RS_N {
            cw[j] = sector[j * SECTOR_INTERLEAVE + lane];
        }
        match rs_decode_with_erasures(&mut cw, &[]) {
            Ok(repaired) => {
                if repaired > 0 {
                    for j in 0..RS_N {
                        sector[j * SECTOR_INTERLEAVE + lane] = cw[j];
                    }
                    total_repaired += repaired;
                }
            }
            Err(_) => return Err(ArmorError::SectorNeedsVerticalRebuild),
        }
    }

    if blake3::hash(sector).as_bytes() != expected_hash {
        return Err(ArmorError::SectorNeedsVerticalRebuild);
    }

    Ok(total_repaired)
}

/// Encode up to `VAULT_SECTOR_DATA_CAP` (`3534` bytes) into a self-contained, self-verifying
/// `4096`-byte append-only Vault sector (`16`-way `RS(255,223)` + embedded `BLAKE3-256` seal).
pub fn encode_vault_sector(
    data: &[u8],
    seq: u64,
    flags: u32,
) -> Result<[u8; SECTOR_SIZE], ArmorError> {
    if data.len() > VAULT_SECTOR_DATA_CAP {
        return Err(ArmorError::InvalidGeometry(
            "vault sector data exceeds 3534 bytes",
        ));
    }
    let mut inner = [0_u8; SECTOR_PAYLOAD_BYTES];
    inner[0..2].copy_from_slice(&(data.len() as u16).to_le_bytes());
    inner[2..2 + data.len()].copy_from_slice(data);
    let seal = *blake3::hash(&inner[..SECTOR_PAYLOAD_BYTES - 32]).as_bytes();
    inner[SECTOR_PAYLOAD_BYTES - 32..SECTOR_PAYLOAD_BYTES].copy_from_slice(&seal);

    let (sector, _) = encode_sector(&inner, seq, flags)?;
    Ok(sector)
}

/// Horizontally RS-heal and `BLAKE3-256` verify a `4096`-byte append-only Vault sector.
/// Returns `(seq, flags, payload_bytes, rs_bytes_repaired)`.
pub fn decode_vault_sector(
    sector: &mut [u8; SECTOR_SIZE],
) -> Result<(u64, u32, Vec<u8>, usize), ArmorError> {
    let mut cw = [0_u8; RS_N];
    let mut total_repaired = 0usize;

    for lane in 0..SECTOR_INTERLEAVE {
        for j in 0..RS_N {
            cw[j] = sector[j * SECTOR_INTERLEAVE + lane];
        }
        let repaired = rs_decode_with_erasures(&mut cw, &[])?;
        if repaired > 0 {
            for j in 0..RS_N {
                sector[j * SECTOR_INTERLEAVE + lane] = cw[j];
            }
            total_repaired += repaired;
        }
    }

    let (seq, flags, _) = sector_header(sector);
    let expected_seal = &sector[SECTOR_PAYLOAD_BYTES - 32..SECTOR_PAYLOAD_BYTES];
    if blake3::hash(&sector[..SECTOR_PAYLOAD_BYTES - 32]).as_bytes() != expected_seal {
        return Err(ArmorError::HashMismatch);
    }

    let data_len = u16::from_le_bytes([sector[0], sector[1]]) as usize;
    if data_len > VAULT_SECTOR_DATA_CAP {
        return Err(ArmorError::InvalidGeometry("corrupt vault sector length"));
    }

    Ok((seq, flags, sector[2..2 + data_len].to_vec(), total_repaired))
}

// ============================================================================
// 3. 2D Orthogonal SuperFrame (Heals up to 32 ENTIRE DEAD 4 KiB Sectors)
// ============================================================================

pub const SUPERFRAME_DIR_BYTES: usize = 8224;

#[derive(Clone, Debug)]
pub struct SuperFrameDirectory {
    pub base_seq: u64,
    pub payload_len: u32,
    pub flags: u32,
    pub sector_hashes: [[u8; 32]; SUPERFRAME_TOTAL_SECTORS],
}

impl SuperFrameDirectory {
    pub fn to_bytes(&self) -> [u8; SUPERFRAME_DIR_BYTES] {
        let mut buf = [0_u8; SUPERFRAME_DIR_BYTES];
        buf[0..8].copy_from_slice(&FRAME_DIR_MAGIC);
        buf[8..16].copy_from_slice(&self.base_seq.to_le_bytes());
        buf[16..20].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[20..24].copy_from_slice(&self.flags.to_le_bytes());
        for i in 0..SUPERFRAME_TOTAL_SECTORS {
            let off = 32 + i * 32;
            buf[off..off + 32].copy_from_slice(&self.sector_hashes[i]);
        }
        let seal = *blake3::hash(&buf[..8192]).as_bytes();
        buf[8192..8224].copy_from_slice(&seal);
        buf
    }

    pub fn from_bytes(buf: &[u8; SUPERFRAME_DIR_BYTES]) -> Result<Self, ArmorError> {
        if buf[0..8] != FRAME_DIR_MAGIC {
            return Err(ArmorError::CorruptMagic);
        }
        let expected = &buf[8192..8224];
        if blake3::hash(&buf[..8192]).as_bytes() != expected {
            return Err(ArmorError::HashMismatch);
        }
        let base_seq = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let payload_len = u32::from_le_bytes(buf[16..20].try_into().unwrap());
        let flags = u32::from_le_bytes(buf[20..24].try_into().unwrap());
        let mut sector_hashes = [[0_u8; 32]; SUPERFRAME_TOTAL_SECTORS];
        for i in 0..SUPERFRAME_TOTAL_SECTORS {
            let off = 32 + i * 32;
            sector_hashes[i].copy_from_slice(&buf[off..off + 32]);
        }
        Ok(Self {
            base_seq,
            payload_len,
            flags,
            sector_hashes,
        })
    }
}

#[derive(Clone, Debug)]
pub struct EncodedSuperFrame {
    pub dir_tmr: [[u8; SUPERFRAME_DIR_BYTES]; 3],
    pub sectors: Vec<[u8; SECTOR_SIZE]>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HealReport {
    pub tmr_dir_disagreements: usize,
    pub horizontal_bytes_healed: usize,
    pub vertical_sectors_rebuilt: usize,
}

impl EncodedSuperFrame {
    /// Encode up to `795,664` bytes into a full 2D CCSDS-armored `SuperFrame`.
    pub fn encode(payload: &[u8], base_seq: u64, flags: u32) -> Result<Self, ArmorError> {
        if payload.len() > SUPERFRAME_PAYLOAD_CAP {
            return Err(ArmorError::InvalidGeometry(
                "payload exceeds SuperFrame 795,664 byte cap",
            ));
        }

        let mut sectors = vec![[0_u8; SECTOR_SIZE]; SUPERFRAME_TOTAL_SECTORS];
        let mut hashes = [[0_u8; 32]; SUPERFRAME_TOTAL_SECTORS];

        for s in 0..SUPERFRAME_DATA_SECTORS {
            let start = s * SECTOR_PAYLOAD_BYTES;
            let end = (start + SECTOR_PAYLOAD_BYTES).min(payload.len());
            let slice = if start < payload.len() {
                &payload[start..end]
            } else {
                &[]
            };
            let (sec, digest) = encode_sector(slice, base_seq + s as u64, flags)?;
            sectors[s] = sec;
            hashes[s] = digest;
        }

        let mut col_msg = [0_u8; RS_K];
        let mut col_cw = [0_u8; RS_N];
        for col in 0..SECTOR_SIZE {
            for r in 0..SUPERFRAME_DATA_SECTORS {
                col_msg[r] = sectors[r][col];
            }
            rs_encode(&col_msg, &mut col_cw);
            for p in 0..SUPERFRAME_PARITY_SECTORS {
                sectors[SUPERFRAME_DATA_SECTORS + p][col] = col_cw[RS_K + p];
            }
        }

        for p in SUPERFRAME_DATA_SECTORS..SUPERFRAME_TOTAL_SECTORS {
            hashes[p] = *blake3::hash(&sectors[p]).as_bytes();
        }

        let dir = SuperFrameDirectory {
            base_seq,
            payload_len: payload.len() as u32,
            flags,
            sector_hashes: hashes,
        };
        let dir_bytes = dir.to_bytes();

        Ok(Self {
            dir_tmr: [dir_bytes, dir_bytes, dir_bytes],
            sectors,
        })
    }

    /// Verify and self-heal this `SuperFrame` in-place.
    pub fn verify_and_heal(&mut self) -> Result<HealReport, ArmorError> {
        if self.sectors.len() != SUPERFRAME_TOTAL_SECTORS {
            return Err(ArmorError::InvalidGeometry(
                "SuperFrame must contain 255 sectors",
            ));
        }

        let mut report = HealReport::default();

        let mut voted_dir = [0_u8; SUPERFRAME_DIR_BYTES];
        report.tmr_dir_disagreements = tmr_vote_bytes(
            &self.dir_tmr[0],
            &self.dir_tmr[1],
            &self.dir_tmr[2],
            &mut voted_dir,
        );
        let dir = SuperFrameDirectory::from_bytes(&voted_dir)?;
        if report.tmr_dir_disagreements > 0 {
            self.dir_tmr = [voted_dir, voted_dir, voted_dir];
        }

        let mut dead_sectors = Vec::new();
        for idx in 0..SUPERFRAME_TOTAL_SECTORS {
            if idx < SUPERFRAME_DATA_SECTORS {
                match heal_sector_horizontal(&mut self.sectors[idx], &dir.sector_hashes[idx]) {
                    Ok(repaired) => report.horizontal_bytes_healed += repaired,
                    Err(ArmorError::SectorNeedsVerticalRebuild) => dead_sectors.push(idx),
                    Err(e) => return Err(e),
                }
            } else if blake3::hash(&self.sectors[idx]).as_bytes() != &dir.sector_hashes[idx] {
                dead_sectors.push(idx);
            }
        }

        if dead_sectors.is_empty() {
            return Ok(report);
        }
        if dead_sectors.len() > SUPERFRAME_PARITY_SECTORS {
            return Err(ArmorError::TooManyErrors);
        }

        let mut col_cw = [0_u8; RS_N];
        for col in 0..SECTOR_SIZE {
            for r in 0..SUPERFRAME_TOTAL_SECTORS {
                col_cw[r] = self.sectors[r][col];
            }
            rs_decode_with_erasures(&mut col_cw, &dead_sectors)?;
            for &dead in &dead_sectors {
                self.sectors[dead][col] = col_cw[dead];
            }
        }

        for &dead in &dead_sectors {
            if blake3::hash(&self.sectors[dead]).as_bytes() != &dir.sector_hashes[dead] {
                return Err(ArmorError::HashMismatch);
            }
        }
        report.vertical_sectors_rebuilt = dead_sectors.len();

        Ok(report)
    }

    /// Decode and return the exact verified payload bytes after running `verify_and_heal`.
    pub fn decode_payload(&mut self) -> Result<Vec<u8>, ArmorError> {
        self.verify_and_heal()?;
        let dir = SuperFrameDirectory::from_bytes(&self.dir_tmr[0])?;
        let target_len = dir.payload_len as usize;
        if target_len > SUPERFRAME_PAYLOAD_CAP {
            return Err(ArmorError::InvalidGeometry("corrupt payload_len"));
        }

        let mut out = Vec::with_capacity(target_len);
        let mut remaining = target_len;
        for s in 0..SUPERFRAME_DATA_SECTORS {
            if remaining == 0 {
                break;
            }
            let take = remaining.min(SECTOR_PAYLOAD_BYTES);
            out.extend_from_slice(&self.sectors[s][..take]);
            remaining -= take;
        }
        Ok(out)
    }
}

// ============================================================================
// 4. 3x TMR Superblock, Godzilla x Phoenix TailAnchor, & Chrysalis Safeguards
// ============================================================================

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChrysalisPhase {
    Idle = 0,
    Unfolding = 1,
    TwinSpawned = 2,
    PipeVerified = 3,
    SwapCommitted = 4,
    PostMoltAuditPending = 5,
}

impl ChrysalisPhase {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Unfolding,
            2 => Self::TwinSpawned,
            3 => Self::PipeVerified,
            4 => Self::SwapCommitted,
            5 => Self::PostMoltAuditPending,
            _ => Self::Idle,
        }
    }
}

/// Global Root Superblock (`128` bytes, stored `3x TMR`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmorSuperblock {
    pub generation: u64,
    pub seed_offset: u64,
    pub seed_len: u64,
    pub seed_blake3: [u8; 32],
    pub vault_offset: u64,
    pub vault_bytes: u64,
    pub max_vault_bytes: u64,
    pub chrysalis_phase: ChrysalisPhase,
    pub epoch_audits: u64,
}

impl ArmorSuperblock {
    pub fn new(generation: u64, seed_offset: u64, seed_len: u64, seed_blake3: [u8; 32]) -> Self {
        let vault_offset = seed_offset + seed_len;
        Self {
            generation,
            seed_offset,
            seed_len,
            seed_blake3,
            vault_offset,
            vault_bytes: 0,
            max_vault_bytes: MAX_VAULT_BYTES,
            chrysalis_phase: ChrysalisPhase::Idle,
            epoch_audits: 0,
        }
    }

    /// Enforce strict `10 GiB` Vault cap before any in-place tail append.
    pub fn check_append_capacity(&self, additional_bytes: u64) -> Result<u64, ArmorError> {
        let next = self.vault_bytes.saturating_add(additional_bytes);
        if next > self.max_vault_bytes || next > MAX_VAULT_BYTES {
            return Err(ArmorError::VaultCapReached {
                current: self.vault_bytes,
                attempted: additional_bytes,
                cap: self.max_vault_bytes.min(MAX_VAULT_BYTES),
            });
        }
        Ok(next)
    }

    /// Advance `vault_bytes` atomically after writing `4 KiB`-aligned Vault sectors.
    pub fn record_vault_append(&mut self, added_bytes: u64) -> Result<u64, ArmorError> {
        let next = self.check_append_capacity(added_bytes)?;
        self.vault_bytes = next;
        Ok(next)
    }

    pub fn to_bytes(&self) -> [u8; SUPERBLOCK_SIZE] {
        let mut buf = [0_u8; SUPERBLOCK_SIZE];
        buf[0..8].copy_from_slice(&SUPERBLOCK_MAGIC);
        buf[8..16].copy_from_slice(&self.generation.to_le_bytes());
        buf[16..24].copy_from_slice(&self.seed_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.seed_len.to_le_bytes());
        buf[32..64].copy_from_slice(&self.seed_blake3);
        buf[64..72].copy_from_slice(&self.vault_offset.to_le_bytes());
        buf[72..80].copy_from_slice(&self.vault_bytes.to_le_bytes());
        buf[80..88].copy_from_slice(&self.max_vault_bytes.to_le_bytes());
        buf[88] = self.chrysalis_phase as u8;
        buf[89..96].copy_from_slice(&self.epoch_audits.to_le_bytes()[..7]);
        let seal = *blake3::hash(&buf[..96]).as_bytes();
        buf[96..128].copy_from_slice(&seal);
        buf
    }

    pub fn from_bytes(buf: &[u8; SUPERBLOCK_SIZE]) -> Result<Self, ArmorError> {
        if buf[0..8] != SUPERBLOCK_MAGIC {
            return Err(ArmorError::CorruptMagic);
        }
        if blake3::hash(&buf[..96]).as_bytes() != &buf[96..128] {
            return Err(ArmorError::HashMismatch);
        }
        let mut epoch_buf = [0_u8; 8];
        epoch_buf[..7].copy_from_slice(&buf[89..96]);
        Ok(Self {
            generation: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            seed_offset: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            seed_len: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            seed_blake3: buf[32..64].try_into().unwrap(),
            vault_offset: u64::from_le_bytes(buf[64..72].try_into().unwrap()),
            vault_bytes: u64::from_le_bytes(buf[72..80].try_into().unwrap()),
            max_vault_bytes: u64::from_le_bytes(buf[80..88].try_into().unwrap()),
            chrysalis_phase: ChrysalisPhase::from_u8(buf[88]),
            epoch_audits: u64::from_le_bytes(epoch_buf),
        })
    }

    pub fn decode_tmr(copies: &[[u8; SUPERBLOCK_SIZE]; 3]) -> Result<(Self, usize), ArmorError> {
        let mut voted = [0_u8; SUPERBLOCK_SIZE];
        let diffs = tmr_vote_bytes(&copies[0], &copies[1], &copies[2], &mut voted);
        let parsed = Self::from_bytes(&voted).map_err(|_| ArmorError::UnrecoverableSuperblock)?;
        Ok((parsed, diffs))
    }
}

/// Self-locating `64`-byte `Godzilla x Phoenix` Footer written `3x TMR` (`192` bytes) at `EOF`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailAnchor {
    pub static_binary_end: u64,
    pub superblock_offset: u64,
    pub total_tail_bytes: u64,
    pub generation: u64,
}

impl TailAnchor {
    pub fn to_bytes(&self) -> [u8; TAIL_ANCHOR_SIZE] {
        let mut buf = [0_u8; TAIL_ANCHOR_SIZE];
        buf[0..8].copy_from_slice(&TAIL_MAGIC);
        buf[8..16].copy_from_slice(&self.static_binary_end.to_le_bytes());
        buf[16..24].copy_from_slice(&self.superblock_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.total_tail_bytes.to_le_bytes());
        buf[32..40].copy_from_slice(&self.generation.to_le_bytes());
        let seal = *blake3::hash(&buf[..40]).as_bytes();
        buf[40..64].copy_from_slice(&seal[..24]);
        buf
    }

    pub fn from_bytes(buf: &[u8; TAIL_ANCHOR_SIZE]) -> Result<Self, ArmorError> {
        if buf[0..8] != TAIL_MAGIC {
            return Err(ArmorError::CorruptMagic);
        }
        let seal = *blake3::hash(&buf[..40]).as_bytes();
        if seal[..24] != buf[40..64] {
            return Err(ArmorError::HashMismatch);
        }
        Ok(Self {
            static_binary_end: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            superblock_offset: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            total_tail_bytes: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            generation: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        })
    }

    pub fn encode_tmr(&self) -> [u8; TAIL_TMR_SIZE] {
        let single = self.to_bytes();
        let mut out = [0_u8; TAIL_TMR_SIZE];
        out[0..64].copy_from_slice(&single);
        out[64..128].copy_from_slice(&single);
        out[128..192].copy_from_slice(&single);
        out
    }

    pub fn decode_tmr(tail: &[u8; TAIL_TMR_SIZE]) -> Result<(Self, usize), ArmorError> {
        let mut voted = [0_u8; TAIL_ANCHOR_SIZE];
        let diffs = tmr_vote_bytes(&tail[0..64], &tail[64..128], &tail[128..192], &mut voted);
        let parsed = Self::from_bytes(&voted).map_err(|_| ArmorError::UnrecoverableTailAnchor)?;
        Ok((parsed, diffs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rs_255_223_heals_16_random_errors() {
        let mut msg = [0_u8; RS_K];
        for i in 0..RS_K {
            msg[i] = ((i * 73 + 19) & 0xFF) as u8;
        }
        let mut cw = [0_u8; RS_N];
        rs_encode(&msg, &mut cw);
        let original = cw;

        for k in 0..16 {
            cw[k * 15] ^= (0xA5 + k as u8).max(1);
        }

        let repaired = rs_decode_with_erasures(&mut cw, &[]).expect("16 errors must heal");
        assert_eq!(repaired, 16);
        assert_eq!(cw, original);
    }

    #[test]
    fn rs_255_223_heals_32_known_erasures() {
        let mut msg = [0_u8; RS_K];
        for i in 0..RS_K {
            msg[i] = (i as u8).wrapping_mul(37);
        }
        let mut cw = [0_u8; RS_N];
        rs_encode(&msg, &mut cw);
        let original = cw;

        let mut erasures = Vec::new();
        for k in 0..32 {
            let pos = k * 7 + 3;
            cw[pos] = 0x00;
            erasures.push(pos);
        }

        rs_decode_with_erasures(&mut cw, &erasures).expect("32 erasures must heal");
        assert_eq!(cw, original);
    }

    #[test]
    fn rs_255_223_heals_mixed_errors_and_erasures() {
        let msg = [0x5C_u8; RS_K];
        let mut cw = [0_u8; RS_N];
        rs_encode(&msg, &mut cw);
        let original = cw;

        let erasures: Vec<usize> = (0..10).map(|k| k * 2).collect();
        for &e in &erasures {
            cw[e] = 0xFF;
        }
        for v in 0..11 {
            cw[40 + v * 17] ^= 0x3C;
        }

        rs_decode_with_erasures(&mut cw, &erasures).expect("mixed 2v+e<=32 must heal");
        assert_eq!(cw, original);
    }

    #[test]
    fn superframe_2d_heals_bursts_and_32_dead_4k_sectors() {
        let payload_len = 500_000;
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761)) >> 24) as u8)
            .collect();

        let mut frame = EncodedSuperFrame::encode(&payload, 100, 0x01).unwrap();

        frame.dir_tmr[0][10..60].fill(0xAA);
        frame.dir_tmr[1][200..300].fill(0x55);
        frame.dir_tmr[2][5000..5200].fill(0x00);

        frame.sectors[5][100..300].fill(0xDE);

        for k in 0..32 {
            let dead_idx = (k * 7) + 12;
            frame.sectors[dead_idx].fill(0x00);
        }

        let report = frame
            .verify_and_heal()
            .expect("2D product code must resurrect all 32 dead sectors");
        assert!(report.tmr_dir_disagreements > 0);
        assert!(report.horizontal_bytes_healed > 0);
        assert_eq!(report.vertical_sectors_rebuilt, 32);

        let recovered = frame.decode_payload().unwrap();
        assert_eq!(recovered, payload);
    }

    #[test]
    fn vault_sector_4k_heals_burst_and_verifies_blake3() {
        let msg = b"CORROBORATED_MULTI_CONTINENT_SHOCK_EPISODE_DATA".repeat(40);
        let mut sec = encode_vault_sector(&msg, 77, 0x02).unwrap();
        sec[512..712].fill(0xEE); // 200-byte contiguous burst
        let (seq, flags, decoded, repaired) = decode_vault_sector(&mut sec).unwrap();
        assert_eq!(seq, 77);
        assert_eq!(flags, 0x02);
        assert!(repaired >= 100);
        assert_eq!(decoded, msg);
    }

    #[test]
    fn tmr_superblock_and_tail_anchor_and_10gb_cap() {
        let mut sb = ArmorSuperblock::new(7, 10_000_000, 2_500_000, [0x42; 32]);
        assert!(sb.check_append_capacity(MAX_VAULT_BYTES).is_ok());
        assert!(matches!(
            sb.check_append_capacity(MAX_VAULT_BYTES + 1),
            Err(ArmorError::VaultCapReached { .. })
        ));
        assert!(sb.record_vault_append(4096).is_ok());

        let raw = sb.to_bytes();
        let mut copies = [raw, raw, raw];
        for b in &mut copies[0][0..32] {
            *b ^= 0xFF;
        }
        for b in &mut copies[1][32..72] {
            *b ^= 0x55;
        }
        for b in &mut copies[2][72..128] {
            *b ^= 0xAA;
        }

        let (healed, diffs) = ArmorSuperblock::decode_tmr(&copies).unwrap();
        assert_eq!(diffs, 128);
        assert_eq!(healed, sb);

        let anchor = TailAnchor {
            static_binary_end: 8_400_000,
            superblock_offset: 8_400_000,
            total_tail_bytes: 12_000_000,
            generation: 7,
        };
        let mut tmr_tail = anchor.encode_tmr();
        tmr_tail[0..20].fill(0x11);
        tmr_tail[84..108].fill(0x22);
        tmr_tail[172..192].fill(0x33);

        let (healed_anchor, _) = TailAnchor::decode_tmr(&tmr_tail).unwrap();
        assert_eq!(healed_anchor, anchor);
    }
}
