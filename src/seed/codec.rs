//! THE RADIANT (`0.1.0` — Prime Radiant) — Seed: `RADIANT_SD1` Binary Codec & 2D-RS(255,223) Framing
//!
//! - Framed Little-Endian wire format (`RDT_SD01`, 46-byte header + BLAKE3-256 over prefix + body).
//! - Strict Zero-Leak Serialization Law: `to_bytes()` rebuilds a sanitized `string_pool` containing
//!   only Layer-2 canonical strings and surfaceable analog labels; `InternalSubstrate` spinors are
//!   serialized with `(label_off = 0, label_len = 0)` and zero private bytes ever enter the stream.
//! - Anti-OOM bounds checks, `Gen0Anchor::verify_digest()`, CSR integrity, and UTF-8 validation.
//! - Multi-frame 2D CCSDS RS(255,223) + TMR armor via `EncodedSuperFrame`.

use crate::math::spinor::{GhrrVector, SPINOR_DIM};
use crate::ontology::mechanisms::NUM_CANONICAL_VARS;
use crate::ontology::taxonomy::{
    CorpusProvenance, FieldId, FieldProjection, NUM_FIELDS, sanitize_surface_label,
};
use crate::vault::armor::{
    EncodedSuperFrame, HealReport, SUPERFRAME_PAYLOAD_CAP, SUPERFRAME_TOTAL_SECTORS,
};

use super::{
    AnalogKind, AnalogPrototype, EmpiricalPriors, Gen0Anchor, LexiconEntry, MechanisticEdge,
    MechanisticNode, NUM_REGIMES, Posting, RADIANT_SEED_MAGIC, RADIANT_SEED_VERSION, RadiantGenome,
    RadiantSeed, SeedError, push_str,
};

/// Fixed binary header size: `magic(8) + version(2) + payload_len(4) + blake3(32) = 46`.
pub const SEED_HEADER_LEN: usize = 46;
const SPINOR_BYTE_LEN: usize = SPINOR_DIM * 4 * 2; // 2,048 bytes

// ---------------------------------------------------------------------------
// Low-level Little-Endian Writer / Bounded Reader
// ---------------------------------------------------------------------------

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn i8(&mut self, v: i8) {
        self.buf.push(v as u8);
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    fn spinor(&mut self, v: &GhrrVector) {
        for &c in v.w() {
            self.i16(c);
        }
        for &c in v.x() {
            self.i16(c);
        }
        for &c in v.y() {
            self.i16(c);
        }
        for &c in v.z() {
            self.i16(c);
        }
    }

    fn projection(&mut self, p: &FieldProjection) {
        for &w in &p.weights_q14 {
            self.i16(w);
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], SeedError> {
        let end = self.pos.checked_add(n).ok_or(SeedError::Truncated)?;
        if end > self.data.len() {
            return Err(SeedError::Truncated);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, SeedError> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, SeedError> {
        Ok(self.take(1)?[0] as i8)
    }

    fn u16(&mut self) -> Result<u16, SeedError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16, SeedError> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, SeedError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, SeedError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, SeedError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i64(&mut self) -> Result<i64, SeedError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn check_count(&self, count: usize, item_bytes: usize) -> Result<(), SeedError> {
        let need = count.checked_mul(item_bytes).ok_or(SeedError::Truncated)?;
        if need > self.remaining() {
            return Err(SeedError::Truncated);
        }
        Ok(())
    }

    fn spinor(&mut self) -> Result<GhrrVector, SeedError> {
        self.check_count(1, SPINOR_BYTE_LEN)?;
        let mut v = GhrrVector::zero();
        for c in v.w_mut() {
            *c = self.i16()?;
        }
        for c in v.x_mut() {
            *c = self.i16()?;
        }
        for c in v.y_mut() {
            *c = self.i16()?;
        }
        for c in v.z_mut() {
            *c = self.i16()?;
        }
        Ok(v)
    }

    fn projection(&mut self) -> Result<FieldProjection, SeedError> {
        let mut weights_q14 = [0i16; NUM_FIELDS];
        for w in &mut weights_q14 {
            *w = self.i16()?;
        }
        Ok(FieldProjection { weights_q14 })
    }
}

fn validate_utf8_range(pool: &[u8], off: u32, len: u16) -> Result<(), SeedError> {
    if len == 0 {
        return Ok(());
    }
    let start = off as usize;
    let end = start
        .checked_add(len as usize)
        .ok_or(SeedError::InvalidStringRange)?;
    if end > pool.len() {
        return Err(SeedError::InvalidStringRange);
    }
    std::str::from_utf8(&pool[start..end]).map_err(|_| SeedError::InvalidStringRange)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// RadiantSeed Serialization & 2D-RS Armor API
// ---------------------------------------------------------------------------

impl RadiantSeed {
    /// Serializes this seed into the canonical BLAKE3-framed `RDT_SD01` binary format.
    ///
    /// Enforces the Zero-Leak Law by rebuilding a fresh `string_pool` containing strictly
    /// Layer-2 canonical text and sanitized surfaceable analog labels (`InternalSubstrate`
    /// analogs always emit `label_off = 0, label_len = 0` with zero private bytes).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut clean_pool = Vec::with_capacity(self.string_pool.len());

        // Remap Layer-2 node titles, edge evidence, and surfaceable analog labels only.
        let mut node_spans: Vec<(u32, u16)> = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let s = self.str_slice(n.title_off, n.title_len);
            node_spans.push(push_str(&mut clean_pool, s));
        }
        let mut edge_spans: Vec<(u32, u16)> = Vec::with_capacity(self.edges.len());
        for e in &self.edges {
            let s = self.str_slice(e.evidence_off, e.evidence_len);
            edge_spans.push(push_str(&mut clean_pool, s));
        }
        let mut analog_spans: Vec<(u32, u16)> = Vec::with_capacity(self.analogs.len());
        for a in &self.analogs {
            if a.kind.is_surfaceable() && a.provenance.is_surfaceable() && a.label_len > 0 {
                if let Some(clean) =
                    sanitize_surface_label(self.str_slice(a.label_off, a.label_len), a.provenance)
                {
                    analog_spans.push(push_str(&mut clean_pool, clean));
                } else {
                    analog_spans.push((0, 0));
                }
            } else {
                analog_spans.push((0, 0));
            }
        }

        let est_cap = 32 * 1024
            + self.nodes.len() * (SPINOR_BYTE_LEN + 32)
            + self.analogs.len() * (SPINOR_BYTE_LEN + 40)
            + self.edges.len() * 18
            + self.lexicon.len() * 16
            + self.postings.len() * 4
            + clean_pool.len();
        let mut w = Writer::with_capacity(est_cap);

        // Header metadata
        w.u64(self.generation);
        w.u64(self.created_epoch);

        // RadiantGenome
        let g = &self.genome;
        w.u64(g.generation);
        w.u32(g.flags);
        for row in &g.hawkes_base_q14 {
            for &v in row {
                w.i16(v);
            }
        }
        for row in &g.hawkes_stress_gain_q14 {
            for &v in row {
                w.i16(v);
            }
        }
        w.i16(g.csd_ar1_thresh_q14);
        w.i16(g.szegedy_coin_bias_q14);
        w.i16(g.silence_gate_q14);
        for row in &g.regime_prior_logodds_q14 {
            for &v in row {
                w.i32(v);
            }
        }
        w.spinor(&g.psi_anchor);
        w.spinor(&g.polarity_anchor);
        for c in &g.field_centroids {
            w.spinor(c);
        }

        // EmpiricalPriors
        let p = &self.priors;
        for &v in &p.annual_crisis_rate_q14 {
            w.i16(v);
        }
        for &v in &p.baseline_vol_q14 {
            w.i16(v);
        }
        for &v in &p.mean_lead_quarters_q8 {
            w.u16(v);
        }
        for &v in &p.evt_tail_kappa_q14 {
            w.u16(v);
        }
        for &v in &p.recovery_alpha_q14 {
            w.i16(v);
        }
        for &v in &p.concentration_hhi_q14 {
            w.i16(v);
        }
        for f in &p.ctmc_q_emp_q28 {
            for r in f {
                for &v in r {
                    w.i64(v);
                }
            }
        }
        w.u16(p.epoch_compute_doubling_months_q8);
        w.i32(p.temp_slope_mk_per_decade);
        w.i32(p.kardashev_base_q14);
        w.u32(p.c_leo_base_usd);
        w.i16(p.c_leo_learning_rate_q14);
        for &v in &p.hysteresis_gamma_q14 {
            w.i16(v);
        }

        // Gen0Anchor
        let a0 = &self.gen0_anchor;
        for row in &a0.hawkes_base_q14 {
            for &v in row {
                w.i16(v);
            }
        }
        for row in &a0.hawkes_stress_gain_q14 {
            for &v in row {
                w.i16(v);
            }
        }
        for &v in &a0.recovery_alpha_q14 {
            w.i16(v);
        }
        for f in &a0.ctmc_q_emp_q28 {
            for r in f {
                for &v in r {
                    w.i64(v);
                }
            }
        }
        w.i16(a0.csd_ar1_thresh_q14);
        w.i16(a0.szegedy_coin_bias_q14);
        w.i16(a0.silence_gate_q14);
        for row in &a0.regime_prior_logodds_q14 {
            for &v in row {
                w.i32(v);
            }
        }
        w.bytes(&a0.sealed_blake3);

        // Layer-2 MechanisticNodes
        w.u32(self.nodes.len() as u32);
        for (n, &(title_off, title_len)) in self.nodes.iter().zip(&node_spans) {
            w.u16(n.id);
            w.u8(n.primary.index() as u8);
            w.projection(&n.projection);
            w.u8(u8::from(n.is_damper));
            w.i16(n.baseline_state_q14);
            w.u32(title_off);
            w.u16(title_len);
            w.u32(n.edge_start);
            w.u16(n.edge_count);
            w.spinor(&n.spinor);
        }

        // Layer-2 MechanisticEdges
        w.u32(self.edges.len() as u32);
        for (e, &(evidence_off, evidence_len)) in self.edges.iter().zip(&edge_spans) {
            w.u16(e.src);
            w.u16(e.dst);
            w.i8(e.polarity);
            w.u8(e.lag_bucket);
            w.i16(e.weight_q14);
            w.i16(e.phase_q12);
            w.u32(evidence_off);
            w.u16(evidence_len);
        }

        // Analogs (zero-leak spans)
        w.u32(self.analogs.len() as u32);
        for (an, &(label_off, label_len)) in self.analogs.iter().zip(&analog_spans) {
            w.u64(an.ref_hash);
            w.u8(an.primary.index() as u8);
            w.projection(&an.projection);
            w.u8(an.provenance as u8);
            w.u8(an.kind as u8);
            w.i16(an.era_year);
            w.i16(an.severity_q14);
            w.u32(label_off);
            w.u16(label_len);
            w.spinor(&an.spinor);
        }

        // Precision-gated Lexicon & Postings
        w.u32(self.lexicon.len() as u32);
        for le in &self.lexicon {
            w.u64(le.token_hash);
            w.u32(le.post_start);
            w.u16(le.post_count);
            w.u16(le.idf_q8);
        }
        w.u32(self.postings.len() as u32);
        for po in &self.postings {
            w.u16(po.var_id);
            w.i16(po.weight_q14);
        }

        // Sanitized string_pool
        w.u32(clean_pool.len() as u32);
        w.bytes(&clean_pool);

        // Assemble framed header + BLAKE3-256 over prefix[0..14] || body
        let body = w.buf;
        let mut prefix = [0u8; 14];
        prefix[0..8].copy_from_slice(&RADIANT_SEED_MAGIC);
        prefix[8..10].copy_from_slice(&RADIANT_SEED_VERSION.to_le_bytes());
        prefix[10..14].copy_from_slice(&(body.len() as u32).to_le_bytes());

        let mut hasher = blake3::Hasher::new();
        hasher.update(&prefix);
        hasher.update(&body);
        let digest = *hasher.finalize().as_bytes();

        let mut out = Vec::with_capacity(SEED_HEADER_LEN + body.len());
        out.extend_from_slice(&prefix);
        out.extend_from_slice(&digest);
        out.extend_from_slice(&body);
        out
    }

    /// Returns the canonical BLAKE3-256 digest of this seed's framed `RDT_SD01` wire image.
    pub fn blake3_digest(&self) -> [u8; 32] {
        let bytes = self.to_bytes();
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[14..SEED_HEADER_LEN]);
        digest
    }

    /// Deserializes and strictly validates a framed `RDT_SD01` binary image.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SeedError> {
        if bytes.len() < SEED_HEADER_LEN {
            return Err(SeedError::Truncated);
        }
        if bytes[0..8] != RADIANT_SEED_MAGIC {
            return Err(SeedError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != RADIANT_SEED_VERSION {
            return Err(SeedError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let expected_total = SEED_HEADER_LEN
            .checked_add(payload_len)
            .ok_or(SeedError::Truncated)?;
        if bytes.len() < expected_total {
            return Err(SeedError::Truncated);
        }
        if bytes.len() > expected_total {
            return Err(SeedError::DigestMismatch);
        }

        let body = &bytes[SEED_HEADER_LEN..expected_total];
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes[0..14]);
        hasher.update(body);
        let computed = *hasher.finalize().as_bytes();
        if computed != bytes[14..SEED_HEADER_LEN] {
            return Err(SeedError::DigestMismatch);
        }

        let mut r = Reader::new(body);
        let generation = r.u64()?;
        let created_epoch = r.u64()?;

        // RadiantGenome
        let g_generation = r.u64()?;
        let g_flags = r.u32()?;
        let mut hawkes_base_q14 = [[0i16; NUM_FIELDS]; NUM_FIELDS];
        for row in &mut hawkes_base_q14 {
            for v in row {
                *v = r.i16()?;
            }
        }
        let mut hawkes_stress_gain_q14 = [[0i16; NUM_FIELDS]; NUM_FIELDS];
        for row in &mut hawkes_stress_gain_q14 {
            for v in row {
                *v = r.i16()?;
            }
        }
        let csd_ar1_thresh_q14 = r.i16()?;
        let szegedy_coin_bias_q14 = r.i16()?;
        let silence_gate_q14 = r.i16()?;
        let mut regime_prior_logodds_q14 = [[0i32; NUM_REGIMES]; NUM_FIELDS];
        for row in &mut regime_prior_logodds_q14 {
            for v in row {
                *v = r.i32()?;
            }
        }
        let psi_anchor = r.spinor()?;
        let polarity_anchor = r.spinor()?;
        let mut field_centroids = [GhrrVector::zero(); NUM_FIELDS];
        for c in &mut field_centroids {
            *c = r.spinor()?;
        }
        let genome = RadiantGenome {
            generation: g_generation,
            flags: g_flags,
            hawkes_base_q14,
            hawkes_stress_gain_q14,
            csd_ar1_thresh_q14,
            szegedy_coin_bias_q14,
            silence_gate_q14,
            regime_prior_logodds_q14,
            psi_anchor,
            polarity_anchor,
            field_centroids,
        };

        // EmpiricalPriors
        let mut annual_crisis_rate_q14 = [0i16; NUM_FIELDS];
        for v in &mut annual_crisis_rate_q14 {
            *v = r.i16()?;
        }
        let mut baseline_vol_q14 = [0i16; NUM_FIELDS];
        for v in &mut baseline_vol_q14 {
            *v = r.i16()?;
        }
        let mut mean_lead_quarters_q8 = [0u16; NUM_FIELDS];
        for v in &mut mean_lead_quarters_q8 {
            *v = r.u16()?;
        }
        let mut evt_tail_kappa_q14 = [0u16; NUM_FIELDS];
        for v in &mut evt_tail_kappa_q14 {
            *v = r.u16()?;
        }
        let mut recovery_alpha_q14 = [0i16; NUM_FIELDS];
        for v in &mut recovery_alpha_q14 {
            *v = r.i16()?;
        }
        let mut concentration_hhi_q14 = [0i16; NUM_FIELDS];
        for v in &mut concentration_hhi_q14 {
            *v = r.i16()?;
        }
        let mut ctmc_q_emp_q28 = [[[0i64; NUM_REGIMES]; NUM_REGIMES]; NUM_FIELDS];
        for f in &mut ctmc_q_emp_q28 {
            for row in f {
                for v in row {
                    *v = r.i64()?;
                }
            }
        }
        let epoch_compute_doubling_months_q8 = r.u16()?;
        let temp_slope_mk_per_decade = r.i32()?;
        let kardashev_base_q14 = r.i32()?;
        let c_leo_base_usd = r.u32()?;
        let c_leo_learning_rate_q14 = r.i16()?;
        let mut hysteresis_gamma_q14 = [0i16; NUM_FIELDS];
        for v in &mut hysteresis_gamma_q14 {
            *v = r.i16()?;
        }
        let priors = EmpiricalPriors {
            annual_crisis_rate_q14,
            baseline_vol_q14,
            mean_lead_quarters_q8,
            evt_tail_kappa_q14,
            recovery_alpha_q14,
            concentration_hhi_q14,
            ctmc_q_emp_q28,
            epoch_compute_doubling_months_q8,
            temp_slope_mk_per_decade,
            kardashev_base_q14,
            c_leo_base_usd,
            c_leo_learning_rate_q14,
            hysteresis_gamma_q14,
        };

        // Gen0Anchor
        let mut a0_hawkes_base_q14 = [[0i16; NUM_FIELDS]; NUM_FIELDS];
        for row in &mut a0_hawkes_base_q14 {
            for v in row {
                *v = r.i16()?;
            }
        }
        let mut a0_hawkes_stress_gain_q14 = [[0i16; NUM_FIELDS]; NUM_FIELDS];
        for row in &mut a0_hawkes_stress_gain_q14 {
            for v in row {
                *v = r.i16()?;
            }
        }
        let mut a0_recovery_alpha_q14 = [0i16; NUM_FIELDS];
        for v in &mut a0_recovery_alpha_q14 {
            *v = r.i16()?;
        }
        let mut a0_ctmc_q_emp_q28 = [[[0i64; NUM_REGIMES]; NUM_REGIMES]; NUM_FIELDS];
        for f in &mut a0_ctmc_q_emp_q28 {
            for row in f {
                for v in row {
                    *v = r.i64()?;
                }
            }
        }
        let a0_csd_ar1_thresh_q14 = r.i16()?;
        let a0_szegedy_coin_bias_q14 = r.i16()?;
        let a0_silence_gate_q14 = r.i16()?;
        let mut a0_regime_prior_logodds_q14 = [[0i32; NUM_REGIMES]; NUM_FIELDS];
        for row in &mut a0_regime_prior_logodds_q14 {
            for v in row {
                *v = r.i32()?;
            }
        }
        let mut sealed_blake3 = [0u8; 32];
        sealed_blake3.copy_from_slice(r.take(32)?);
        let gen0_anchor = Gen0Anchor {
            hawkes_base_q14: a0_hawkes_base_q14,
            hawkes_stress_gain_q14: a0_hawkes_stress_gain_q14,
            recovery_alpha_q14: a0_recovery_alpha_q14,
            ctmc_q_emp_q28: a0_ctmc_q_emp_q28,
            csd_ar1_thresh_q14: a0_csd_ar1_thresh_q14,
            szegedy_coin_bias_q14: a0_szegedy_coin_bias_q14,
            silence_gate_q14: a0_silence_gate_q14,
            regime_prior_logodds_q14: a0_regime_prior_logodds_q14,
            sealed_blake3,
        };
        if !gen0_anchor.verify_digest() {
            return Err(SeedError::DigestMismatch);
        }

        // Layer-2 MechanisticNodes
        let node_count = r.u32()? as usize;
        if node_count != NUM_CANONICAL_VARS {
            return Err(SeedError::InvalidNodeCount(node_count));
        }
        r.check_count(node_count, SPINOR_BYTE_LEN + 34)?;
        let mut nodes = Vec::with_capacity(node_count);
        for _ in 0..node_count {
            let id = r.u16()?;
            let primary = FieldId::from_u8(r.u8()?);
            let projection = r.projection()?;
            let is_damper = r.u8()? != 0;
            let baseline_state_q14 = r.i16()?;
            let title_off = r.u32()?;
            let title_len = r.u16()?;
            let edge_start = r.u32()?;
            let edge_count = r.u16()?;
            let spinor = r.spinor()?;
            nodes.push(MechanisticNode {
                id,
                primary,
                projection,
                is_damper,
                baseline_state_q14,
                title_off,
                title_len,
                edge_start,
                edge_count,
                spinor,
            });
        }

        // Layer-2 MechanisticEdges
        let edge_count = r.u32()? as usize;
        r.check_count(edge_count, 16)?;
        let mut edges = Vec::with_capacity(edge_count);
        for _ in 0..edge_count {
            edges.push(MechanisticEdge {
                src: r.u16()?,
                dst: r.u16()?,
                polarity: r.i8()?,
                lag_bucket: r.u8()?,
                weight_q14: r.i16()?,
                phase_q12: r.i16()?,
                evidence_off: r.u32()?,
                evidence_len: r.u16()?,
            });
        }

        // Analogs
        let analog_count = r.u32()? as usize;
        r.check_count(analog_count, SPINOR_BYTE_LEN + 37)?;
        let mut analogs = Vec::with_capacity(analog_count);
        for _ in 0..analog_count {
            analogs.push(AnalogPrototype {
                ref_hash: r.u64()?,
                primary: FieldId::from_u8(r.u8()?),
                projection: r.projection()?,
                provenance: CorpusProvenance::from_u8(r.u8()?),
                kind: AnalogKind::from_u8(r.u8()?),
                era_year: r.i16()?,
                severity_q14: r.i16()?,
                label_off: r.u32()?,
                label_len: r.u16()?,
                spinor: r.spinor()?,
            });
        }

        // Lexicon & Postings
        let lex_count = r.u32()? as usize;
        r.check_count(lex_count, 16)?;
        let mut lexicon = Vec::with_capacity(lex_count);
        for _ in 0..lex_count {
            lexicon.push(LexiconEntry {
                token_hash: r.u64()?,
                post_start: r.u32()?,
                post_count: r.u16()?,
                idf_q8: r.u16()?,
            });
        }

        let post_count = r.u32()? as usize;
        r.check_count(post_count, 4)?;
        let mut postings = Vec::with_capacity(post_count);
        for _ in 0..post_count {
            postings.push(Posting {
                var_id: r.u16()?,
                weight_q14: r.i16()?,
            });
        }

        // String pool
        let pool_len = r.u32()? as usize;
        let string_pool = r.take(pool_len)?.to_vec();
        if r.remaining() != 0 {
            return Err(SeedError::Truncated);
        }

        // Validate CSR ranges, UTF-8 slices, and Zero-Leak invariant on InternalSubstrate.
        for n in &nodes {
            let edge_end = (n.edge_start as usize)
                .checked_add(n.edge_count as usize)
                .ok_or(SeedError::Truncated)?;
            if edge_end > edges.len() {
                return Err(SeedError::Truncated);
            }
            validate_utf8_range(&string_pool, n.title_off, n.title_len)?;
        }
        for e in &edges {
            validate_utf8_range(&string_pool, e.evidence_off, e.evidence_len)?;
        }
        for an in &analogs {
            if !an.kind.is_surfaceable() || !an.provenance.is_surfaceable() {
                if an.label_len != 0 {
                    return Err(SeedError::InvalidStringRange);
                }
            } else {
                validate_utf8_range(&string_pool, an.label_off, an.label_len)?;
            }
        }
        for le in &lexicon {
            let post_end = (le.post_start as usize)
                .checked_add(le.post_count as usize)
                .ok_or(SeedError::Truncated)?;
            if post_end > postings.len() {
                return Err(SeedError::Truncated);
            }
        }

        Ok(Self {
            generation,
            created_epoch,
            genome,
            priors,
            gen0_anchor,
            nodes,
            edges,
            analogs,
            lexicon,
            postings,
            string_pool,
        })
    }

    /// Encodes the framed `RDT_SD01` seed into one or more 2D RS(255,223) + TMR SuperFrames.
    pub fn encode_armored_frames(
        &self,
        base_seq: u64,
        flags: u32,
    ) -> Result<Vec<EncodedSuperFrame>, SeedError> {
        let raw = self.to_bytes();
        let mut frames = Vec::with_capacity(raw.len().div_ceil(SUPERFRAME_PAYLOAD_CAP).max(1));
        for (idx, chunk) in raw.chunks(SUPERFRAME_PAYLOAD_CAP).enumerate() {
            let seq = base_seq
                .saturating_add((idx as u64).saturating_mul(SUPERFRAME_TOTAL_SECTORS as u64));
            frames.push(EncodedSuperFrame::encode(chunk, seq, flags)?);
        }
        Ok(frames)
    }

    /// Heals and decodes a sequence of 2D RS(255,223) + TMR SuperFrames back into a verified seed.
    pub fn decode_armored_frames(
        frames: &mut [EncodedSuperFrame],
    ) -> Result<(Self, Vec<HealReport>), SeedError> {
        if frames.is_empty() {
            return Err(SeedError::EmptyPayload);
        }
        let mut reports = Vec::with_capacity(frames.len());
        let mut raw = Vec::new();
        for frame in frames.iter_mut() {
            let report = frame.verify_and_heal()?;
            let payload = frame.decode_payload()?;
            reports.push(report);
            raw.extend_from_slice(&payload);
        }
        let seed = Self::from_bytes(&raw)?;
        Ok((seed, reports))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::fixed::Q14_ONE;
    use crate::math::spinor::fnv1a_64;
    use crate::seed::{MAX_MARGIN_COS_Q14, encode_salient_spinor};

    fn assert_spinor_eq(a: &GhrrVector, b: &GhrrVector) {
        assert_eq!(a.w(), b.w());
        assert_eq!(a.x(), b.x());
        assert_eq!(a.y(), b.y());
        assert_eq!(a.z(), b.z());
    }

    #[test]
    fn test_codec_roundtrip_and_digest_determinism() {
        let mut seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let pub_proto = AnalogPrototype {
            ref_hash: fnv1a_64(b"1973_oil_embargo"),
            primary: FieldId::EnergyMaterials,
            projection: FieldProjection::one_hot(FieldId::EnergyMaterials),
            provenance: CorpusProvenance::OpenEmpirical,
            kind: AnalogKind::HistoricalCrisis,
            era_year: 1973,
            severity_q14: 13_107,
            label_off: 0,
            label_len: 0,
            spinor: encode_salient_spinor("crude oil embargo refinery fuel price shock"),
        };
        assert!(seed.try_push_analog_max_margin(pub_proto, "1973 Oil Embargo", MAX_MARGIN_COS_Q14));

        let b1 = seed.to_bytes();
        let b2 = seed.to_bytes();
        assert_eq!(b1, b2, "wire serialization must be bit-deterministic");

        let digest = seed.blake3_digest();
        assert_eq!(&b1[14..SEED_HEADER_LEN], &digest);

        let decoded = RadiantSeed::from_bytes(&b1).expect("round-trip decode");
        assert_eq!(decoded.generation, seed.generation);
        assert_eq!(decoded.created_epoch, seed.created_epoch);
        assert_eq!(decoded.priors, seed.priors);
        assert_eq!(decoded.gen0_anchor, seed.gen0_anchor);
        assert_eq!(decoded.genome.hawkes_base_q14, seed.genome.hawkes_base_q14);
        assert_eq!(
            decoded.genome.hawkes_stress_gain_q14,
            seed.genome.hawkes_stress_gain_q14
        );
        assert_spinor_eq(&decoded.genome.psi_anchor, &seed.genome.psi_anchor);
        assert_spinor_eq(
            &decoded.genome.polarity_anchor,
            &seed.genome.polarity_anchor,
        );
        for f in 0..NUM_FIELDS {
            assert_spinor_eq(
                &decoded.genome.field_centroids[f],
                &seed.genome.field_centroids[f],
            );
        }
        assert_eq!(decoded.nodes.len(), NUM_CANONICAL_VARS);
        assert_eq!(decoded.edges.len(), seed.edges.len());
        assert_eq!(decoded.lexicon, seed.lexicon);
        assert_eq!(decoded.postings, seed.postings);
        assert_eq!(decoded.analogs.len(), 1);
        assert_eq!(decoded.analog_label(0), Some("1973 Oil Embargo"));
        assert_spinor_eq(&decoded.analogs[0].spinor, &seed.analogs[0].spinor);
        assert_eq!(decoded.blake3_digest(), digest);

        // Behavioral equivalence across round-trip.
        let q = "Yemen war blocks food and medicine";
        assert_eq!(decoded.project_text(q), seed.project_text(q));
        assert_eq!(decoded.project_text(q).sum_q14(), Q14_ONE);
    }

    #[test]
    fn test_codec_tamper_truncation_and_anchor_rejection() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let bytes = seed.to_bytes();

        // Bad magic
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            RadiantSeed::from_bytes(&bad_magic),
            Err(SeedError::InvalidMagic)
        ));

        // Unsupported version
        let mut bad_ver = bytes.clone();
        bad_ver[8..10].copy_from_slice(&99u16.to_le_bytes());
        assert!(matches!(
            RadiantSeed::from_bytes(&bad_ver),
            Err(SeedError::UnsupportedVersion(99))
        ));

        // Truncations across header and body
        for cut in [0usize, 7, 14, 45, 46, bytes.len() / 2, bytes.len() - 1] {
            assert!(
                matches!(
                    RadiantSeed::from_bytes(&bytes[..cut]),
                    Err(SeedError::Truncated)
                ),
                "expected Truncated at cut={cut}"
            );
        }

        // Trailing garbage byte
        let mut extra = bytes.clone();
        extra.push(0x42);
        assert!(matches!(
            RadiantSeed::from_bytes(&extra),
            Err(SeedError::DigestMismatch)
        ));

        // Single-bit flips across header digest, genome, nodes, and string pool
        for pos in [14usize, 45, 46, 256, bytes.len() / 3, bytes.len() - 1] {
            let mut flipped = bytes.clone();
            flipped[pos] ^= 0x01;
            assert!(
                matches!(
                    RadiantSeed::from_bytes(&flipped),
                    Err(SeedError::DigestMismatch)
                ),
                "expected DigestMismatch at bit flip pos={pos}"
            );
        }

        // Forged external digest over a tampered Gen0Anchor must still fail anchor verification.
        let mut tampered = seed.clone();
        tampered.gen0_anchor.csd_ar1_thresh_q14 ^= 1;
        let forged_bytes = tampered.to_bytes();
        assert!(matches!(
            RadiantSeed::from_bytes(&forged_bytes),
            Err(SeedError::DigestMismatch)
        ));
    }

    #[test]
    fn test_codec_zero_leak_internal_substrate() {
        let mut seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);

        // Deliberately inject private & orphan strings directly into `string_pool` and attach
        // one to an `InternalSubstrate` analog to simulate an adversarial/buggy producer.
        let secret_attached = "PRIVATE_CORPUS_DO_NOT_LEAK_9941";
        let secret_orphan = "ORPHAN_SECRET_STR_7721";
        let (off, len) = push_str(&mut seed.string_pool, secret_attached);
        let _ = push_str(&mut seed.string_pool, secret_orphan);

        let spinor = encode_salient_spinor("orbital launch propulsion reusable stage telemetry");
        seed.analogs.push(AnalogPrototype {
            ref_hash: fnv1a_64(b"private_substrate_item"),
            primary: FieldId::AiSpace,
            projection: FieldProjection::one_hot(FieldId::AiSpace),
            provenance: CorpusProvenance::InternalSubstrate,
            kind: AnalogKind::InternalSubstrate,
            era_year: 2025,
            severity_q14: 8_192,
            label_off: off,
            label_len: len,
            spinor,
        });

        let wire = seed.to_bytes();
        assert!(
            !wire
                .windows(secret_attached.len())
                .any(|w| w == secret_attached.as_bytes()),
            "CRITICAL: InternalSubstrate label leaked into wire stream!"
        );
        assert!(
            !wire
                .windows(secret_orphan.len())
                .any(|w| w == secret_orphan.as_bytes()),
            "CRITICAL: orphan string leaked into wire stream!"
        );

        let decoded = RadiantSeed::from_bytes(&wire).expect("zero-leak decode");
        assert_eq!(decoded.analogs.len(), 1);
        assert_eq!(decoded.analogs[0].label_off, 0);
        assert_eq!(decoded.analogs[0].label_len, 0);
        assert_eq!(decoded.analog_label(0), None);
        assert_spinor_eq(&decoded.analogs[0].spinor, &spinor);
        let nearest = decoded.nearest_analogs(&spinor, 1);
        assert_eq!(nearest[0].0, 0);
        assert!(nearest[0].1 > 16_000);
    }

    #[test]
    fn test_codec_armored_2d_rs_heals_catastrophic_damage() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let expected_digest = seed.blake3_digest();

        // Empty slice must return EmptyPayload
        assert!(matches!(
            RadiantSeed::decode_armored_frames(&mut []),
            Err(SeedError::EmptyPayload)
        ));

        let mut frames = seed
            .encode_armored_frames(1_000, 0x0001)
            .expect("armored encode");
        assert!(!frames.is_empty());

        // Inflict severe multi-layer physical damage on Frame 0:
        // 1. Corrupt 1 of 3 TMR directory copies.
        for b in frames[0].dir_tmr[1].iter_mut().take(32) {
            *b ^= 0xA5;
        }
        // 2. Corrupt scattered horizontal bytes in 4 data sectors.
        for s in [1usize, 5, 11, 19] {
            for k in 0..8 {
                frames[0].sectors[s][64 + k * 13] ^= 0x5A;
            }
        }
        // 3. Completely obliterate 8 full 4 KiB sectors (32 KiB total erasure).
        for dead in [2usize, 7, 14, 23, 35, 50, 77, 110] {
            frames[0].sectors[dead].fill(0xFF);
        }

        let (healed, reports) =
            RadiantSeed::decode_armored_frames(&mut frames).expect("2D-RS must heal all damage");
        assert_eq!(healed.blake3_digest(), expected_digest);
        assert!(reports[0].tmr_dir_disagreements > 0);
        assert!(reports[0].vertical_sectors_rebuilt >= 8);
    }
}
