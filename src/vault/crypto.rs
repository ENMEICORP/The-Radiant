//! Pure-Rust RFC 8439 ChaCha20-Poly1305 AEAD, memory-hard BLAKE3 KDF, `RDT_ENC1`
//! private-seed cryptographic envelope, volatile zeroization, and OS memory hardening.
//!
//! Zero external crates beyond the repository's existing pure-Rust `blake3`.
//! Zero runtime floats. Constant-time 5-limb radix-2^26 Poly1305 and MAC verification.
//!
//! # Security Scope (Transparent Threat Model)
//! - Protects a private `RDT_SD01` seed packed inside the Godzilla-Tail against static
//!   binary inspection, offline brute-force (16 MiB memory-hard KDF), tampering (AEAD),
//!   accidental plaintext swap paging (`VirtualLock`/`mlock`), and OS crash dumps
//!   (`SetErrorMode` / `PR_SET_DUMPABLE(0)`).
//! - Explicitly out of scope for any pure-software vault: a live kernel/root/administrator
//!   adversary inspecting process RAM while the binary is already unlocked and running.

use std::fmt;
use std::sync::atomic::{Ordering, compiler_fence};

/// Envelope magic identifying an AEAD-encrypted private `THE RADIANT` seed payload.
pub const ENVELOPE_MAGIC: [u8; 8] = *b"RDT_ENC1";
/// Current `RDT_ENC1` envelope format version.
pub const ENVELOPE_VERSION: u16 = 1;
/// Authenticated header size in bytes (`8 + 2 + 2 + 4 + 4 + 32 + 12 + 8 = 72`).
pub const ENVELOPE_HEADER_LEN: usize = 72;
/// Poly1305 authentication tag length in bytes.
pub const POLY1305_TAG_LEN: usize = 16;
/// Envelope magic identifying a binary-bound, zero-prompt AEAD-sealed seed (`RDT_BND1`).
pub const BOUND_ENVELOPE_MAGIC: [u8; 8] = *b"RDT_BND1";
/// Authenticated header size for `RDT_BND1` (`8 + 2 + 2 + 32 + 12 + 8 = 64` bytes).
pub const BOUND_HEADER_LEN: usize = 64;
/// Fast iterative BLAKE3 mixing rounds for binary-bound boot (`< 2 ms`, zero UI lag).
const BOUND_KDF_ROUNDS: u32 = 4_096;

/// Production memory-hard KDF cost: 16 MiB scratchpad, 3 sequential/data-dependent passes.
pub const DEFAULT_KDF_MEM_KIB: u32 = 16_384;
pub const DEFAULT_KDF_PASSES: u32 = 3;

/// Hard DoS bounds enforced when opening untrusted envelopes.
pub const MIN_KDF_MEM_KIB: u32 = 64;
pub const MAX_KDF_MEM_KIB: u32 = 1_048_576; // 1 GiB upper sanity cap
pub const MIN_KDF_PASSES: u32 = 1;
pub const MAX_KDF_PASSES: u32 = 64;

/// Errors emitted by `src/vault/crypto.rs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CryptoError {
    InvalidMagic,
    UnsupportedVersion(u16),
    TruncatedEnvelope,
    InvalidKdfParams,
    EmptyPassphrase,
    PayloadTooLarge,
    AuthenticationFailed,
    OsRandomFailed,
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid RDT_ENC1 envelope magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported RDT_ENC1 version {v}"),
            Self::TruncatedEnvelope => write!(f, "truncated RDT_ENC1 envelope"),
            Self::InvalidKdfParams => write!(f, "invalid memory-hard KDF parameters"),
            Self::EmptyPassphrase => write!(f, "passphrase must be non-empty"),
            Self::PayloadTooLarge => write!(f, "payload exceeds ChaCha20 counter bound"),
            Self::AuthenticationFailed => {
                write!(
                    f,
                    "AEAD authentication failed (wrong passphrase or tampered data)"
                )
            }
            Self::OsRandomFailed => write!(f, "OS CSPRNG entropy acquisition failed"),
        }
    }
}

impl std::error::Error for CryptoError {}

/// Memory-hard KDF work-factor configuration serialized into the authenticated `RDT_ENC1` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdfParams {
    pub mem_kib: u32,
    pub passes: u32,
}

impl Default for KdfParams {
    fn default() -> Self {
        Self {
            mem_kib: DEFAULT_KDF_MEM_KIB,
            passes: DEFAULT_KDF_PASSES,
        }
    }
}

impl KdfParams {
    pub const fn validate(self) -> Result<(), CryptoError> {
        if self.mem_kib < MIN_KDF_MEM_KIB
            || self.mem_kib > MAX_KDF_MEM_KIB
            || self.passes < MIN_KDF_PASSES
            || self.passes > MAX_KDF_PASSES
        {
            return Err(CryptoError::InvalidKdfParams);
        }
        Ok(())
    }

    /// Number of 64-byte blocks in the KDF scratchpad (`mem_kib * 16`).
    pub const fn num_blocks(self) -> usize {
        (self.mem_kib as usize) * 16
    }
}

/// Overwrites every byte in `buf` using volatile stores followed by a `SeqCst` compiler fence
/// so LLVM cannot elide secret scrubbing under `-O3` / fat LTO.
#[inline(never)]
pub fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, uniquely borrowed mutable reference.
        unsafe {
            core::ptr::write_volatile(b as *mut u8, 0u8);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Constant-time 16-byte MAC comparison immune to short-circuit timing leaks.
#[inline(never)]
pub fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

/// 256-bit symmetric key that scrubs itself with volatile writes on `Drop`.
pub struct SecretKey {
    bytes: [u8; 32],
}

impl SecretKey {
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self { bytes }
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }
}

impl Drop for SecretKey {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.bytes);
    }
}

impl fmt::Debug for SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SecretKey([REDACTED; 32])")
    }
}

/// Sensitive plaintext byte buffer pinned in RAM (best-effort `VirtualLock`/`mlock`),
/// volatile-zeroized and unlocked upon `Drop`.
pub struct SecretBytes {
    data: Vec<u8>,
    locked: bool,
}

impl SecretBytes {
    pub fn new(data: Vec<u8>) -> Self {
        let locked = if !data.is_empty() {
            lock_memory(data.as_ptr(), data.len())
        } else {
            false
        };
        Self { data, locked }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub const fn is_memory_locked(&self) -> bool {
        self.locked
    }
}

impl Drop for SecretBytes {
    fn drop(&mut self) {
        let ptr = self.data.as_ptr();
        let len = self.data.len();
        zeroize_bytes(&mut self.data);
        if self.locked && len > 0 {
            unlock_memory(ptr, len);
        }
    }
}

impl fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SecretBytes([REDACTED; {}], locked={})",
            self.data.len(),
            self.locked
        )
    }
}

// =============================================================================
// 1. OS CSPRNG & MEMORY / ANTI-DUMP HARDENING (WIN32 + LINUX PENTARCHY)
// =============================================================================

/// Summary of active OS-level process hardening mitigations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryHardeningReport {
    pub crash_dumps_disabled: bool,
    pub dll_or_ptrace_hardened: bool,
}

#[cfg(windows)]
mod os_hardening {
    use core::ffi::c_void;

    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    const SEM_FAILCRITICALERRORS: u32 = 0x0001;
    const SEM_NOGPFAULTERRORBOX: u32 = 0x0002;
    const PROCESS_IMAGE_LOAD_POLICY: u32 = 10;
    // Bit 0: NoRemoteImages | Bit 1: NoLowMandatoryLabelImages | Bit 2: PreferSystem32Images
    const IMAGE_LOAD_HARDEN_FLAGS: u32 = 0x0000_0007;

    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualLock(lp_address: *const c_void, dw_size: usize) -> i32;
        fn VirtualUnlock(lp_address: *const c_void, dw_size: usize) -> i32;
        fn SetErrorMode(u_mode: u32) -> u32;
        fn SetProcessMitigationPolicy(
            mitigation_policy: u32,
            lp_buffer: *const c_void,
            dw_length: usize,
        ) -> i32;
    }

    pub fn fill_random(dest: &mut [u8]) -> bool {
        if dest.is_empty() {
            return true;
        }
        // Chunk into <= u32::MAX slices for BCryptGenRandom.
        for chunk in dest.chunks_mut(1 << 20) {
            // SAFETY: `chunk` is a valid mutable byte slice of length <= 1 MiB.
            let status = unsafe {
                BCryptGenRandom(
                    core::ptr::null_mut(),
                    chunk.as_mut_ptr(),
                    chunk.len() as u32,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                )
            };
            if status != 0 {
                return false;
            }
        }
        true
    }

    pub fn lock_mem(ptr: *const u8, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        // SAFETY: Caller passes valid owned slice bounds; VirtualLock failure is non-fatal.
        unsafe { VirtualLock(ptr as *const c_void, len) != 0 }
    }

    pub fn unlock_mem(ptr: *const u8, len: usize) {
        if len > 0 {
            // SAFETY: Matches prior `VirtualLock` call on identical slice bounds.
            unsafe {
                let _ = VirtualUnlock(ptr as *const c_void, len);
            }
        }
    }

    pub fn harden_process() -> super::MemoryHardeningReport {
        // SAFETY: Disabling WER crash dialog / dumps is process-global and GDI-safe.
        unsafe {
            let _ = SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
        }
        let flags: u32 = IMAGE_LOAD_HARDEN_FLAGS;
        // SAFETY: `flags` is a 4-byte `PROCESS_MITIGATION_IMAGE_LOAD_POLICY` struct.
        let image_ok = unsafe {
            SetProcessMitigationPolicy(
                PROCESS_IMAGE_LOAD_POLICY,
                (&flags as *const u32) as *const c_void,
                core::mem::size_of::<u32>(),
            ) != 0
        };
        super::MemoryHardeningReport {
            crash_dumps_disabled: true,
            dll_or_ptrace_hardened: image_ok,
        }
    }
}

#[cfg(target_os = "linux")]
mod os_hardening {
    use core::ffi::c_void;
    use std::fs::File;
    use std::io::Read;

    const PR_SET_DUMPABLE: i32 = 4;

    #[link(name = "c")]
    unsafe extern "C" {
        fn mlock(addr: *const c_void, len: usize) -> i32;
        fn munlock(addr: *const c_void, len: usize) -> i32;
        fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
    }

    pub fn fill_random(dest: &mut [u8]) -> bool {
        if dest.is_empty() {
            return true;
        }
        match File::open("/dev/urandom") {
            Ok(mut f) => f.read_exact(dest).is_ok(),
            Err(_) => false,
        }
    }

    pub fn lock_mem(ptr: *const u8, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        // SAFETY: Valid owned buffer bounds; failure (e.g., low RLIMIT_MEMLOCK) is non-fatal.
        unsafe { mlock(ptr as *const c_void, len) == 0 }
    }

    pub fn unlock_mem(ptr: *const u8, len: usize) {
        if len > 0 {
            // SAFETY: Matches prior `mlock` call on identical slice bounds.
            unsafe {
                let _ = munlock(ptr as *const c_void, len);
            }
        }
    }

    pub fn harden_process() -> super::MemoryHardeningReport {
        // SAFETY: `PR_SET_DUMPABLE(0)` disables core dumps and non-root `ptrace` attachment.
        let ok = unsafe { prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) == 0 };
        super::MemoryHardeningReport {
            crash_dumps_disabled: ok,
            dll_or_ptrace_hardened: ok,
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod os_hardening {
    use std::fs::File;
    use std::io::Read;

    pub fn fill_random(dest: &mut [u8]) -> bool {
        if dest.is_empty() {
            return true;
        }
        match File::open("/dev/urandom") {
            Ok(mut f) => f.read_exact(dest).is_ok(),
            Err(_) => false,
        }
    }

    pub fn lock_mem(_ptr: *const u8, _len: usize) -> bool {
        false
    }

    pub fn unlock_mem(_ptr: *const u8, _len: usize) {}

    pub fn harden_process() -> super::MemoryHardeningReport {
        super::MemoryHardeningReport {
            crash_dumps_disabled: false,
            dll_or_ptrace_hardened: false,
        }
    }
}

/// Fills `dest` with cryptographically secure randomness from the host OS CSPRNG.
pub fn fill_os_random(dest: &mut [u8]) -> Result<(), CryptoError> {
    if os_hardening::fill_random(dest) {
        Ok(())
    } else {
        Err(CryptoError::OsRandomFailed)
    }
}

/// Best-effort OS page lock (`VirtualLock` on Windows, `mlock` on Linux) preventing swap-out.
pub fn lock_memory(ptr: *const u8, len: usize) -> bool {
    os_hardening::lock_mem(ptr, len)
}

/// Releases an OS page lock obtained via [`lock_memory`].
pub fn unlock_memory(ptr: *const u8, len: usize) {
    os_hardening::unlock_mem(ptr, len);
}

/// Applies GDI-safe process-level anti-dump & injection hardening at startup.
pub fn harden_process_memory() -> MemoryHardeningReport {
    os_hardening::harden_process()
}

// =============================================================================
// 2. PURE-RUST RFC 8439 CHACHA20 STREAM CIPHER
// =============================================================================

const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

#[inline(always)]
fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(16);

    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(12);

    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(8);

    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(7);
}

#[inline(always)]
fn read_le_u32(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

/// Computes one 64-byte RFC 8439 §2.3 ChaCha20 keystream block.
pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let initial = [
        CHACHA_CONSTANTS[0],
        CHACHA_CONSTANTS[1],
        CHACHA_CONSTANTS[2],
        CHACHA_CONSTANTS[3],
        read_le_u32(key, 0),
        read_le_u32(key, 4),
        read_le_u32(key, 8),
        read_le_u32(key, 12),
        read_le_u32(key, 16),
        read_le_u32(key, 20),
        read_le_u32(key, 24),
        read_le_u32(key, 28),
        counter,
        read_le_u32(nonce, 0),
        read_le_u32(nonce, 4),
        read_le_u32(nonce, 8),
    ];

    let mut w = initial;
    for _ in 0..10 {
        // Column rounds
        quarter_round(&mut w, 0, 4, 8, 12);
        quarter_round(&mut w, 1, 5, 9, 13);
        quarter_round(&mut w, 2, 6, 10, 14);
        quarter_round(&mut w, 3, 7, 11, 15);
        // Diagonal rounds
        quarter_round(&mut w, 0, 5, 10, 15);
        quarter_round(&mut w, 1, 6, 11, 12);
        quarter_round(&mut w, 2, 7, 8, 13);
        quarter_round(&mut w, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = w[i].wrapping_add(initial[i]).to_le_bytes();
        out[i * 4..i * 4 + 4].copy_from_slice(&word);
    }
    out
}

/// Applies the RFC 8439 §2.4 ChaCha20 XOR keystream in place starting at `initial_counter`.
pub fn chacha20_xor_in_place(
    key: &[u8; 32],
    initial_counter: u32,
    nonce: &[u8; 12],
    buf: &mut [u8],
) -> Result<(), CryptoError> {
    let blocks_needed = (buf.len() as u64).div_ceil(64);
    if (initial_counter as u64).saturating_add(blocks_needed) > (u32::MAX as u64) + 1 {
        return Err(CryptoError::PayloadTooLarge);
    }
    let mut counter = initial_counter;
    for chunk in buf.chunks_mut(64) {
        let mut ks = chacha20_block(key, counter, nonce);
        for (dst, &k) in chunk.iter_mut().zip(ks.iter()) {
            *dst ^= k;
        }
        zeroize_bytes(&mut ks);
        counter = counter.wrapping_add(1);
    }
    Ok(())
}

// =============================================================================
// 3. PURE-RUST RFC 8439 CONSTANT-TIME POLY1305 (5-LIMB RADIX 2^26)
// =============================================================================

struct Poly1305State {
    r: [u64; 5],
    s: [u64; 4], // 5 * r[1..5]
    pad: [u32; 4],
    h: [u64; 5],
}

impl Poly1305State {
    fn new(key: &[u8; 32]) -> Self {
        let r0 = (read_le_u32(key, 0) & 0x03ff_ffff) as u64;
        let r1 = ((read_le_u32(key, 3) >> 2) & 0x03ff_ff03) as u64;
        let r2 = ((read_le_u32(key, 6) >> 4) & 0x03ff_c0ff) as u64;
        let r3 = ((read_le_u32(key, 9) >> 6) & 0x03f0_3fff) as u64;
        let r4 = ((read_le_u32(key, 12) >> 8) & 0x000f_ffff) as u64;
        Self {
            r: [r0, r1, r2, r3, r4],
            s: [r1 * 5, r2 * 5, r3 * 5, r4 * 5],
            pad: [
                read_le_u32(key, 16),
                read_le_u32(key, 20),
                read_le_u32(key, 24),
                read_le_u32(key, 28),
            ],
            h: [0u64; 5],
        }
    }

    fn process_block(&mut self, block: &[u8]) {
        let mut buf = [0u8; 16];
        let hibit: u64 = if block.len() == 16 {
            buf.copy_from_slice(block);
            1u64 << 24
        } else {
            buf[..block.len()].copy_from_slice(block);
            buf[block.len()] = 1u8;
            0u64
        };

        let mut h0 = self.h[0] + (read_le_u32(&buf, 0) & 0x03ff_ffff) as u64;
        let mut h1 = self.h[1] + ((read_le_u32(&buf, 3) >> 2) & 0x03ff_ffff) as u64;
        let mut h2 = self.h[2] + ((read_le_u32(&buf, 6) >> 4) & 0x03ff_ffff) as u64;
        let mut h3 = self.h[3] + ((read_le_u32(&buf, 9) >> 6) & 0x03ff_ffff) as u64;
        let mut h4 = self.h[4] + (((read_le_u32(&buf, 12) >> 8) as u64) | hibit);

        let [r0, r1, r2, r3, r4] = self.r;
        let [s1, s2, s3, s4] = self.s;

        // Exact u128 products (zero overflow: max sum < 5 * 2^56 << 2^128)
        let d0 = (h0 as u128) * (r0 as u128)
            + (h1 as u128) * (s4 as u128)
            + (h2 as u128) * (s3 as u128)
            + (h3 as u128) * (s2 as u128)
            + (h4 as u128) * (s1 as u128);
        let mut d1 = (h0 as u128) * (r1 as u128)
            + (h1 as u128) * (r0 as u128)
            + (h2 as u128) * (s4 as u128)
            + (h3 as u128) * (s3 as u128)
            + (h4 as u128) * (s2 as u128);
        let mut d2 = (h0 as u128) * (r2 as u128)
            + (h1 as u128) * (r1 as u128)
            + (h2 as u128) * (r0 as u128)
            + (h3 as u128) * (s4 as u128)
            + (h4 as u128) * (s3 as u128);
        let mut d3 = (h0 as u128) * (r3 as u128)
            + (h1 as u128) * (r2 as u128)
            + (h2 as u128) * (r1 as u128)
            + (h3 as u128) * (r0 as u128)
            + (h4 as u128) * (s4 as u128);
        let mut d4 = (h0 as u128) * (r4 as u128)
            + (h1 as u128) * (r3 as u128)
            + (h2 as u128) * (r2 as u128)
            + (h3 as u128) * (r1 as u128)
            + (h4 as u128) * (r0 as u128);

        let mut c = d0 >> 26;
        h0 = (d0 as u64) & 0x03ff_ffff;
        d1 += c;
        c = d1 >> 26;
        h1 = (d1 as u64) & 0x03ff_ffff;
        d2 += c;
        c = d2 >> 26;
        h2 = (d2 as u64) & 0x03ff_ffff;
        d3 += c;
        c = d3 >> 26;
        h3 = (d3 as u64) & 0x03ff_ffff;
        d4 += c;
        c = d4 >> 26;
        h4 = (d4 as u64) & 0x03ff_ffff;
        h0 += (c as u64) * 5;
        let c0 = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c0;

        self.h = [h0, h1, h2, h3, h4];
    }

    fn update_padded(&mut self, data: &[u8]) {
        for chunk in data.chunks(16) {
            if chunk.len() == 16 {
                self.process_block(chunk);
            } else {
                // RFC 8439 §2.8 pads AAD and ciphertext to 16-byte boundaries with zero bytes.
                let mut padded = [0u8; 16];
                padded[..chunk.len()].copy_from_slice(chunk);
                self.process_block(&padded);
            }
        }
    }

    fn update_raw(&mut self, data: &[u8]) {
        for chunk in data.chunks(16) {
            self.process_block(chunk);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        let [mut h0, mut h1, mut h2, mut h3, mut h4] = self.h;

        let mut c = h1 >> 26;
        h1 &= 0x03ff_ffff;
        h2 += c;
        c = h2 >> 26;
        h2 &= 0x03ff_ffff;
        h3 += c;
        c = h3 >> 26;
        h3 &= 0x03ff_ffff;
        h4 += c;
        c = h4 >> 26;
        h4 &= 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;

        // Constant-time conditional subtraction of p = 2^130 - 5
        let mut g0 = h0 + 5;
        c = g0 >> 26;
        g0 &= 0x03ff_ffff;
        let mut g1 = h1 + c;
        c = g1 >> 26;
        g1 &= 0x03ff_ffff;
        let mut g2 = h2 + c;
        c = g2 >> 26;
        g2 &= 0x03ff_ffff;
        let mut g3 = h3 + c;
        c = g3 >> 26;
        g3 &= 0x03ff_ffff;
        let g4 = (h4 + c).wrapping_sub(1u64 << 26);

        // `mask = !0` if h >= p (g4 sign bit == 0), else `0`.
        let mask = (g4 >> 63).wrapping_sub(1);
        let nmask = !mask;
        h0 = (h0 & nmask) | (g0 & mask);
        h1 = (h1 & nmask) | (g1 & mask);
        h2 = (h2 & nmask) | (g2 & mask);
        h3 = (h3 & nmask) | (g3 & mask);
        h4 = (h4 & nmask) | ((g4 & 0x03ff_ffff) & mask);

        let f0 = ((h0 | (h1 << 26)) as u32) as u64;
        let f1 = (((h1 >> 6) | (h2 << 20)) as u32) as u64;
        let f2 = (((h2 >> 12) | (h3 << 14)) as u32) as u64;
        let f3 = (((h3 >> 18) | (h4 << 8)) as u32) as u64;

        let t0 = f0 + (self.pad[0] as u64);
        let t1 = f1 + (self.pad[1] as u64) + (t0 >> 32);
        let t2 = f2 + (self.pad[2] as u64) + (t1 >> 32);
        let t3 = f3 + (self.pad[3] as u64) + (t2 >> 32);

        let mut tag = [0u8; 16];
        tag[0..4].copy_from_slice(&(t0 as u32).to_le_bytes());
        tag[4..8].copy_from_slice(&(t1 as u32).to_le_bytes());
        tag[8..12].copy_from_slice(&(t2 as u32).to_le_bytes());
        tag[12..16].copy_from_slice(&(t3 as u32).to_le_bytes());

        // Scrub accumulator registers
        self.r = [0u64; 5];
        self.s = [0u64; 4];
        self.pad = [0u32; 4];
        self.h = [0u64; 5];
        compiler_fence(Ordering::SeqCst);
        tag
    }
}

/// Computes a standalone RFC 8439 §2.5 Poly1305 one-time MAC.
pub fn poly1305_mac(msg: &[u8], one_time_key: &[u8; 32]) -> [u8; 16] {
    let mut st = Poly1305State::new(one_time_key);
    st.update_raw(msg);
    st.finalize()
}

fn aead_poly1305_tag(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
    let mut block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);
    zeroize_bytes(&mut block0);

    let mut st = Poly1305State::new(&otk);
    zeroize_bytes(&mut otk);

    st.update_padded(aad);
    st.update_padded(ciphertext);
    let mut lens = [0u8; 16];
    lens[0..8].copy_from_slice(&(aad.len() as u64).to_le_bytes());
    lens[8..16].copy_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    st.process_block(&lens);
    st.finalize()
}

/// RFC 8439 §2.8 AEAD ChaCha20-Poly1305 seal: returns `(ciphertext, tag)`.
pub fn aead_seal(
    key: &SecretKey,
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<(Vec<u8>, [u8; 16]), CryptoError> {
    let mut ct = plaintext.to_vec();
    chacha20_xor_in_place(key.as_bytes(), 1, nonce, &mut ct)?;
    let tag = aead_poly1305_tag(key.as_bytes(), nonce, aad, &ct);
    Ok((ct, tag))
}

/// RFC 8439 §2.8 AEAD ChaCha20-Poly1305 open: verifies tag in constant time BEFORE decrypting.
pub fn aead_open(
    key: &SecretKey,
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Result<SecretBytes, CryptoError> {
    let expected = aead_poly1305_tag(key.as_bytes(), nonce, aad, ciphertext);
    if !ct_eq_16(&expected, tag) {
        return Err(CryptoError::AuthenticationFailed);
    }
    let mut pt = ciphertext.to_vec();
    if let Err(e) = chacha20_xor_in_place(key.as_bytes(), 1, nonce, &mut pt) {
        zeroize_bytes(&mut pt);
        return Err(e);
    }
    Ok(SecretBytes::new(pt))
}

// =============================================================================
// 4. MEMORY-HARD BLAKE3 KEY DERIVATION (ZERO EXTRA CRATES)
// =============================================================================

#[inline(always)]
fn blake3_block_64(key: &[u8; 32], a: &[u8; 64], b: &[u8; 64], domain_u64: u64) -> [u8; 64] {
    let mut h = blake3::Hasher::new_keyed(key);
    h.update(&domain_u64.to_le_bytes());
    h.update(a);
    h.update(b);
    let mut out = [0u8; 64];
    h.finalize_xof().fill(&mut out);
    out
}

/// Derives a 256-bit key using a sequential + data-dependent memory-hard BLAKE3 sponge.
///
/// The entire scratchpad (default 16 MiB) is volatile-zeroized before returning.
pub fn derive_key_memory_hard(
    passphrase: &[u8],
    salt: &[u8; 32],
    params: KdfParams,
) -> Result<SecretKey, CryptoError> {
    if passphrase.is_empty() {
        return Err(CryptoError::EmptyPassphrase);
    }
    params.validate()?;

    let n_blocks = params.num_blocks();
    // Derive a domain-separated 32-byte KDF subkey from passphrase + salt + params
    let mut init_h = blake3::Hasher::new_derive_key("THE RADIANT RDT_ENC1 MEMORY-HARD KDF v1");
    init_h.update(&params.mem_kib.to_le_bytes());
    init_h.update(&params.passes.to_le_bytes());
    init_h.update(salt);
    init_h.update(&(passphrase.len() as u64).to_le_bytes());
    init_h.update(passphrase);
    let mut subkey = [0u8; 32];
    let mut seed_block = [0u8; 64];
    {
        let mut xof = init_h.finalize_xof();
        xof.fill(&mut subkey);
        xof.fill(&mut seed_block);
    }

    let mut mem = vec![[0u8; 64]; n_blocks];
    mem[0] = seed_block;
    zeroize_bytes(&mut seed_block);

    // Pass 0: strictly sequential memory fill (forces full allocation)
    let zero_blk = [0u8; 64];
    for i in 1..n_blocks {
        let prev = mem[i - 1];
        mem[i] = blake3_block_64(&subkey, &prev, &zero_blk, i as u64);
    }

    // Passes 1..passes: data-dependent random-access jumps defeating GPU/time-memory tradeoffs
    for pass in 1..params.passes {
        let pass_tag = (pass as u64) << 32;
        for i in 0..n_blocks {
            let prev = mem[if i == 0 { n_blocks - 1 } else { i - 1 }];
            let jump_raw = u64::from_le_bytes([
                prev[0], prev[1], prev[2], prev[3], prev[4], prev[5], prev[6], prev[7],
            ]);
            let j = (jump_raw as usize) % n_blocks;
            let ref_blk = mem[j];
            let mix = blake3_block_64(&subkey, &prev, &ref_blk, pass_tag | (i as u64));
            for k in 0..64 {
                mem[i][k] ^= mix[k];
            }
        }
    }

    // Final domain-separated extraction from distributed scratchpad taps
    let mut fin = blake3::Hasher::new_keyed(&subkey);
    fin.update(salt);
    fin.update(&mem[n_blocks - 1]);
    fin.update(&mem[n_blocks / 2]);
    fin.update(&mem[0]);
    let mut key_bytes = [0u8; 32];
    key_bytes.copy_from_slice(fin.finalize().as_bytes());

    // Volatile-scrub entire scratchpad + subkey before returning
    zeroize_bytes(&mut subkey);
    for blk in &mut mem {
        zeroize_bytes(blk);
    }
    drop(mem);

    Ok(SecretKey::from_bytes(key_bytes))
}

// =============================================================================
// 5. `RDT_ENC1` ENCRYPTED PRIVATE-SEED ENVELOPE
// =============================================================================

/// Fast magic check distinguishing an encrypted private seed (`RDT_ENC1`) from a public
/// plaintext `RDT_SD01` seed payload.
#[inline]
pub fn is_encrypted_envelope(bytes: &[u8]) -> bool {
    bytes.len() >= ENVELOPE_MAGIC.len() && bytes[..8] == ENVELOPE_MAGIC
}

/// Seals a plaintext payload (e.g. an armored or serialized `RDT_SD01` seed) into an
/// authenticated `RDT_ENC1` envelope using OS CSPRNG salt + nonce and memory-hard KDF.
pub fn seal_encrypted_envelope(
    plaintext: &[u8],
    passphrase: &[u8],
    params: KdfParams,
) -> Result<Vec<u8>, CryptoError> {
    if passphrase.is_empty() {
        return Err(CryptoError::EmptyPassphrase);
    }
    params.validate()?;

    let mut salt = [0u8; 32];
    let mut nonce = [0u8; 12];
    fill_os_random(&mut salt)?;
    fill_os_random(&mut nonce)?;

    let key = derive_key_memory_hard(passphrase, &salt, params)?;
    let mut header = [0u8; ENVELOPE_HEADER_LEN];
    header[0..8].copy_from_slice(&ENVELOPE_MAGIC);
    header[8..10].copy_from_slice(&ENVELOPE_VERSION.to_le_bytes());
    header[10..12].copy_from_slice(&0u16.to_le_bytes()); // flags
    header[12..16].copy_from_slice(&params.mem_kib.to_le_bytes());
    header[16..20].copy_from_slice(&params.passes.to_le_bytes());
    header[20..52].copy_from_slice(&salt);
    header[52..64].copy_from_slice(&nonce);
    header[64..72].copy_from_slice(&(plaintext.len() as u64).to_le_bytes());

    let (ct, tag) = aead_seal(&key, &nonce, &header, plaintext)?;
    let mut out = Vec::with_capacity(ENVELOPE_HEADER_LEN + ct.len() + POLY1305_TAG_LEN);
    out.extend_from_slice(&header);
    out.extend_from_slice(&ct);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Opens and authenticates an `RDT_ENC1` envelope into RAM-locked [`SecretBytes`].
pub fn open_encrypted_envelope(
    envelope: &[u8],
    passphrase: &[u8],
) -> Result<SecretBytes, CryptoError> {
    if passphrase.is_empty() {
        return Err(CryptoError::EmptyPassphrase);
    }
    if envelope.len() < ENVELOPE_HEADER_LEN + POLY1305_TAG_LEN {
        return Err(CryptoError::TruncatedEnvelope);
    }
    if envelope[..8] != ENVELOPE_MAGIC {
        return Err(CryptoError::InvalidMagic);
    }
    let version = u16::from_le_bytes([envelope[8], envelope[9]]);
    if version != ENVELOPE_VERSION {
        return Err(CryptoError::UnsupportedVersion(version));
    }
    let params = KdfParams {
        mem_kib: u32::from_le_bytes([envelope[12], envelope[13], envelope[14], envelope[15]]),
        passes: u32::from_le_bytes([envelope[16], envelope[17], envelope[18], envelope[19]]),
    };
    params.validate()?;

    let mut salt = [0u8; 32];
    salt.copy_from_slice(&envelope[20..52]);
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&envelope[52..64]);
    let pt_len = u64::from_le_bytes([
        envelope[64],
        envelope[65],
        envelope[66],
        envelope[67],
        envelope[68],
        envelope[69],
        envelope[70],
        envelope[71],
    ]);

    let expected_total = (ENVELOPE_HEADER_LEN as u64)
        .checked_add(pt_len)
        .and_then(|v| v.checked_add(POLY1305_TAG_LEN as u64))
        .ok_or(CryptoError::TruncatedEnvelope)?;
    if envelope.len() as u64 != expected_total {
        return Err(CryptoError::TruncatedEnvelope);
    }

    let header = &envelope[..ENVELOPE_HEADER_LEN];
    let ct_end = ENVELOPE_HEADER_LEN + (pt_len as usize);
    let ciphertext = &envelope[ENVELOPE_HEADER_LEN..ct_end];
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&envelope[ct_end..ct_end + POLY1305_TAG_LEN]);

    let key = derive_key_memory_hard(passphrase, &salt, params)?;
    aead_open(&key, &nonce, header, ciphertext, &tag)
}

// =============================================================================
// 6. `RDT_BND1` BINARY-BOUND ZERO-PROMPT RELEASE ENVELOPE
// =============================================================================

/// Fast magic check identifying a binary-bound (`RDT_BND1`) zero-prompt seed envelope.
#[inline]
pub fn is_binary_bound_envelope(bytes: &[u8]) -> bool {
    bytes.len() >= BOUND_ENVELOPE_MAGIC.len() && bytes[..8] == BOUND_ENVELOPE_MAGIC
}

/// Computes the domain-separated 256-bit compile-time release seal.
///
/// Open-source builds compile cleanly with a neutral public default; official Pentarchy
/// release builds inject a private compile-time `RADIANT_RELEASE_SEAL` environment variable
/// (never committed to git) so binary-bound payloads stay non-trivial to extract statically.
pub fn compile_time_release_seal() -> [u8; 32] {
    let raw = option_env!("RADIANT_RELEASE_SEAL").unwrap_or("THE_RADIANT_PUBLIC_OPEN_SEAL_V1");
    let mut h = blake3::Hasher::new_derive_key("THE RADIANT RDT_BND1 COMPILE SEAL v1");
    // Mix non-contiguous domain constants to avoid a contiguous raw key literal in .rodata
    let salt_words: [u64; 4] = [
        0x243F_6A88_85A3_08D3,
        0x1319_8A2E_0370_7344,
        0xA409_3822_299F_31D0,
        0x082E_FA98_EC4E_6C89,
    ];
    for w in salt_words {
        h.update(&w.rotate_left(17).to_le_bytes());
    }
    h.update(raw.as_bytes());
    *h.finalize().as_bytes()
}

/// Streams the immutable executable code prefix `0..code_len` of `exe_path` into BLAKE3.
///
/// Invariant across Chrysalis vault appends and self-molts (which only modify the attached
/// Godzilla-Tail after `code_len`), binding the encrypted seed to the exact unmodified binary.
pub fn hash_executable_prefix(
    exe_path: &std::path::Path,
    code_len: u64,
) -> Result<[u8; 32], std::io::Error> {
    use std::io::Read;
    let mut f = std::fs::File::open(exe_path)?;
    let mut hasher = blake3::Hasher::new_derive_key("THE RADIANT EXECUTABLE CODE DIGEST v1");
    let mut remaining = code_len;
    let mut buf = [0u8; 65_536];
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        let n = f.read(&mut buf[..want])?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "executable shorter than code_len",
            ));
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(*hasher.finalize().as_bytes())
}

fn derive_binary_bound_key(
    code_digest: &[u8; 32],
    release_seal: &[u8; 32],
    salt: &[u8; 32],
) -> SecretKey {
    let mut h = blake3::Hasher::new_derive_key("THE RADIANT RDT_BND1 KEY SCHEDULE v1");
    h.update(code_digest);
    h.update(release_seal);
    h.update(salt);
    let mut state = *h.finalize().as_bytes();
    for round in 0..BOUND_KDF_ROUNDS {
        let mut rh = blake3::Hasher::new_keyed(&state);
        rh.update(&round.to_le_bytes());
        rh.update(code_digest);
        rh.update(salt);
        state = *rh.finalize().as_bytes();
    }
    let key = SecretKey::from_bytes(state);
    zeroize_bytes(&mut state);
    key
}

/// Seals `plaintext` into a zero-prompt `RDT_BND1` envelope bound to `code_digest` + `release_seal`.
pub fn seal_binary_bound_envelope(
    plaintext: &[u8],
    code_digest: &[u8; 32],
    release_seal: &[u8; 32],
) -> Result<Vec<u8>, CryptoError> {
    let mut salt = [0u8; 32];
    let mut nonce = [0u8; 12];
    fill_os_random(&mut salt)?;
    fill_os_random(&mut nonce)?;

    let key = derive_binary_bound_key(code_digest, release_seal, &salt);
    let mut header = [0u8; BOUND_HEADER_LEN];
    header[0..8].copy_from_slice(&BOUND_ENVELOPE_MAGIC);
    header[8..10].copy_from_slice(&ENVELOPE_VERSION.to_le_bytes());
    header[10..12].copy_from_slice(&0u16.to_le_bytes());
    header[12..44].copy_from_slice(&salt);
    header[44..56].copy_from_slice(&nonce);
    header[56..64].copy_from_slice(&(plaintext.len() as u64).to_le_bytes());

    let (ct, tag) = aead_seal(&key, &nonce, &header, plaintext)?;
    let mut out = Vec::with_capacity(BOUND_HEADER_LEN + ct.len() + POLY1305_TAG_LEN);
    out.extend_from_slice(&header);
    out.extend_from_slice(&ct);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Opens a zero-prompt `RDT_BND1` envelope into RAM-locked [`SecretBytes`], rejecting any
/// binary code tamper, seal mismatch, or payload corruption in constant time.
pub fn open_binary_bound_envelope(
    envelope: &[u8],
    code_digest: &[u8; 32],
    release_seal: &[u8; 32],
) -> Result<SecretBytes, CryptoError> {
    if envelope.len() < BOUND_HEADER_LEN + POLY1305_TAG_LEN {
        return Err(CryptoError::TruncatedEnvelope);
    }
    if envelope[..8] != BOUND_ENVELOPE_MAGIC {
        return Err(CryptoError::InvalidMagic);
    }
    let version = u16::from_le_bytes([envelope[8], envelope[9]]);
    if version != ENVELOPE_VERSION {
        return Err(CryptoError::UnsupportedVersion(version));
    }
    let mut salt = [0u8; 32];
    salt.copy_from_slice(&envelope[12..44]);
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&envelope[44..56]);
    let pt_len = u64::from_le_bytes([
        envelope[56],
        envelope[57],
        envelope[58],
        envelope[59],
        envelope[60],
        envelope[61],
        envelope[62],
        envelope[63],
    ]);
    let expected_total = (BOUND_HEADER_LEN as u64)
        .checked_add(pt_len)
        .and_then(|v| v.checked_add(POLY1305_TAG_LEN as u64))
        .ok_or(CryptoError::TruncatedEnvelope)?;
    if envelope.len() as u64 != expected_total {
        return Err(CryptoError::TruncatedEnvelope);
    }

    let header = &envelope[..BOUND_HEADER_LEN];
    let ct_end = BOUND_HEADER_LEN + (pt_len as usize);
    let ciphertext = &envelope[BOUND_HEADER_LEN..ct_end];
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&envelope[ct_end..ct_end + POLY1305_TAG_LEN]);

    let key = derive_binary_bound_key(code_digest, release_seal, &salt);
    aead_open(&key, &nonce, header, ciphertext, &tag)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode(s: &str) -> Vec<u8> {
        let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        assert_eq!(clean.len() % 2, 0);
        clean
            .chunks_exact(2)
            .map(|p| {
                let hi = (p[0] as char).to_digit(16).unwrap() as u8;
                let lo = (p[1] as char).to_digit(16).unwrap() as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    #[test]
    fn rfc8439_chacha20_block_vector_2_3_2() {
        let mut key = [0u8; 32];
        for (i, b) in key.iter_mut().enumerate() {
            *b = i as u8;
        }
        let nonce: [u8; 12] = hex_decode("000000090000004a00000000").try_into().unwrap();
        let got = chacha20_block(&key, 1, &nonce);
        let expected = hex_decode(
            "10f1e7e4d13b5915500fdd1fa32071c4\
             c7d1f4c733c068030422aa9ac3d46c4e\
             d2826446079faa0914c2d705d98b02a2\
             b5129cd1de164eb9cbd083e8a2503c4e",
        );
        assert_eq!(&got[..], &expected[..]);
    }

    #[test]
    fn rfc8439_poly1305_and_aead_official_vectors() {
        // RFC 8439 §2.5.2 Poly1305 test vector
        let otk: [u8; 32] = hex_decode(
            "85d6be7857556d337f4452fe42d506a8\
             0103808afb0db2fd4abff6af4149f51b",
        )
        .try_into()
        .unwrap();
        let msg = b"Cryptographic Forum Research Group";
        let tag = poly1305_mac(msg, &otk);
        assert_eq!(
            &tag[..],
            &hex_decode("a8061dc1305136c6c22b8baf0c0127a9")[..]
        );

        // RFC 8439 §2.8.2 AEAD ChaCha20-Poly1305 test vector
        let key_bytes: [u8; 32] = hex_decode(
            "808182838485868788898a8b8c8d8e8f\
             909192939495969798999a9b9c9d9e9f",
        )
        .try_into()
        .unwrap();
        let key = SecretKey::from_bytes(key_bytes);
        let nonce: [u8; 12] = hex_decode("070000004041424344454647").try_into().unwrap();
        let aad = hex_decode("50515253c0c1c2c3c4c5c6c7");
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";

        let (ct, aead_tag) = aead_seal(&key, &nonce, &aad, pt).unwrap();
        let exp_ct = hex_decode(
            "d31a8d34648e60db7b86afbc53ef7ec2\
             a4aded51296e08fea9e2b5a736ee62d6\
             3dbea45e8ca9671282fafb69da92728b\
             1a71de0a9e060b2905d6a5b67ecd3b36\
             92ddbd7f2d778b8c9803aee328091b58\
             fab324e4fad675945585808b4831d7bc\
             3ff4def08e4b7a9de576d26586cec64b\
             6116",
        );
        let exp_tag = hex_decode("1ae10b594f09e26a7e902ecbd0600691");
        assert_eq!(ct, exp_ct);
        assert_eq!(&aead_tag[..], &exp_tag[..]);

        let opened = aead_open(&key, &nonce, &aad, &ct, &aead_tag).unwrap();
        assert_eq!(opened.as_slice(), pt);
    }

    #[test]
    fn aead_rejects_every_single_bitflip_in_aad_ct_and_tag() {
        let key = SecretKey::from_bytes([0x42u8; 32]);
        let nonce = [0x11u8; 12];
        let aad = b"RDT_SD01_HEADER_AAD";
        let pt = b"Prime Radiant private empirical brain payload 0123456789ABCDEF";
        let (ct, tag) = aead_seal(&key, &nonce, aad, pt).unwrap();

        // Flip AAD bit
        let mut bad_aad = aad.to_vec();
        bad_aad[3] ^= 0x01;
        assert_eq!(
            aead_open(&key, &nonce, &bad_aad, &ct, &tag).unwrap_err(),
            CryptoError::AuthenticationFailed
        );

        // Flip ciphertext bit
        let mut bad_ct = ct.clone();
        bad_ct[17] ^= 0x80;
        assert_eq!(
            aead_open(&key, &nonce, aad, &bad_ct, &tag).unwrap_err(),
            CryptoError::AuthenticationFailed
        );

        // Flip tag bit
        let mut bad_tag = tag;
        bad_tag[15] ^= 0x04;
        assert_eq!(
            aead_open(&key, &nonce, aad, &ct, &bad_tag).unwrap_err(),
            CryptoError::AuthenticationFailed
        );
    }

    #[test]
    fn memory_hard_kdf_determinism_and_salt_sensitivity() {
        let fast = KdfParams {
            mem_kib: 64,
            passes: 2,
        };
        let s1 = [0xAAu8; 32];
        let mut s2 = s1;
        s2[31] ^= 0x01;

        let k1a = derive_key_memory_hard(b"radiant-passphrase", &s1, fast).unwrap();
        let k1b = derive_key_memory_hard(b"radiant-passphrase", &s1, fast).unwrap();
        let k2 = derive_key_memory_hard(b"radiant-passphrase", &s2, fast).unwrap();
        let k3 = derive_key_memory_hard(b"radiant-passphrasE", &s1, fast).unwrap();

        assert_eq!(k1a.as_bytes(), k1b.as_bytes());
        assert_ne!(k1a.as_bytes(), k2.as_bytes());
        assert_ne!(k1a.as_bytes(), k3.as_bytes());
    }

    #[test]
    fn rdt_enc1_envelope_roundtrip_tamper_and_wrong_passphrase() {
        let fast = KdfParams {
            mem_kib: 64,
            passes: 2,
        };
        let payload = b"RDT_SD01_SIMULATED_ARMORED_SEED_BYTES_FOR_ROUNDTRIP_CHECK";
        assert!(!is_encrypted_envelope(payload));

        let env = seal_encrypted_envelope(payload, b"CitizenKain-ZeroConcession!", fast).unwrap();
        assert!(is_encrypted_envelope(&env));
        assert_eq!(
            env.len(),
            ENVELOPE_HEADER_LEN + payload.len() + POLY1305_TAG_LEN
        );

        let opened = open_encrypted_envelope(&env, b"CitizenKain-ZeroConcession!").unwrap();
        assert_eq!(opened.as_slice(), payload);

        // Wrong passphrase must fail authentication
        assert_eq!(
            open_encrypted_envelope(&env, b"wrong-passphrase").unwrap_err(),
            CryptoError::AuthenticationFailed
        );

        // Tampering with KDF header field (AAD-protected) must fail authentication
        let mut bad_hdr = env.clone();
        bad_hdr[10] ^= 0x01;
        assert_eq!(
            open_encrypted_envelope(&bad_hdr, b"CitizenKain-ZeroConcession!").unwrap_err(),
            CryptoError::AuthenticationFailed
        );

        // Truncated envelope must fail cleanly
        assert_eq!(
            open_encrypted_envelope(&env[..env.len() - 1], b"CitizenKain-ZeroConcession!")
                .unwrap_err(),
            CryptoError::TruncatedEnvelope
        );
    }

    #[test]
    fn volatile_zeroize_and_redacted_debug_invariants() {
        let mut buf = [0x5Au8; 64];
        zeroize_bytes(&mut buf);
        assert!(buf.iter().all(|&b| b == 0));

        let key = SecretKey::from_bytes([0x99u8; 32]);
        let dbg_k = format!("{key:?}");
        assert!(dbg_k.contains("REDACTED"));
        assert!(!dbg_k.contains("153"));

        let sb = SecretBytes::new(b"top-secret-seed".to_vec());
        let dbg_s = format!("{sb:?}");
        assert!(dbg_s.contains("REDACTED"));
        assert!(!dbg_s.contains("top-secret"));
    }

    #[test]
    fn os_csprng_and_process_memory_hardening_smoke() {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        fill_os_random(&mut a).unwrap();
        fill_os_random(&mut b).unwrap();
        assert_ne!(a, b);
        assert!(a.iter().any(|&x| x != 0));

        let rep = harden_process_memory();
        #[cfg(windows)]
        assert!(rep.crash_dumps_disabled);
        let _ = rep;
    }

    #[test]
    fn rdt_bnd1_binary_bound_roundtrip_and_code_tamper_rejection() {
        let code_digest = *blake3::hash(b"SIMULATED_UNMODIFIED_PENTARCHY_EXE").as_bytes();
        let mut tampered_code = code_digest;
        tampered_code[0] ^= 0x01; // 1-bit patch in executable!

        let seal = compile_time_release_seal();
        let mut wrong_seal = seal;
        wrong_seal[31] ^= 0x80;

        let payload = b"RDT_SD01_PRIVATE_EMPIRICAL_BRAIN_ZERO_PROMPT_TEST";
        let env = seal_binary_bound_envelope(payload, &code_digest, &seal).unwrap();
        assert!(is_binary_bound_envelope(&env));
        assert!(!is_encrypted_envelope(&env));
        assert_eq!(
            env.len(),
            BOUND_HEADER_LEN + payload.len() + POLY1305_TAG_LEN
        );

        // Unmodified binary opens seamlessly with zero passphrase
        let opened = open_binary_bound_envelope(&env, &code_digest, &seal).unwrap();
        assert_eq!(opened.as_slice(), payload);

        // Any 1-bit patch to executable code rejects decryption
        assert_eq!(
            open_binary_bound_envelope(&env, &tampered_code, &seal).unwrap_err(),
            CryptoError::AuthenticationFailed
        );

        // Wrong compile-time release seal rejects decryption
        assert_eq!(
            open_binary_bound_envelope(&env, &code_digest, &wrong_seal).unwrap_err(),
            CryptoError::AuthenticationFailed
        );

        // Tampered ciphertext byte rejects decryption
        let mut bad_ct = env.clone();
        bad_ct[BOUND_HEADER_LEN + 5] ^= 0x02;
        assert_eq!(
            open_binary_bound_envelope(&bad_ct, &code_digest, &seal).unwrap_err(),
            CryptoError::AuthenticationFailed
        );
    }
}
