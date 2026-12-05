//! THE RADIANT (`0.1.0` — Prime Radiant) — Seed: `RADIANT_SD1` Civilizational Schema, Lexicon & Spinor API
//!
//! - Zero Dead Fields Law: every Layer-1/2/3 field has an active runtime consumer in Bricks 3-8.
//! - Zero Earth-Map / Zero Geo-Bias: dimensionless `concentration_hhi_q14` replaces maps.
//! - Precision-Gated Lexicon: canonical anchors (`idf_q8 = 512`) protected; empirical tokens
//!   require `>= 65%` single-axis purity (`idf_q8 <= 384`, eliminating V9 IDF inversion).
//! - ONE unified `encode_salient_spinor` (`tokenize_salient`, retains 2-3 char anchors).
//! - Zero-leak `InternalSubstrate` separation + immutable BLAKE3-sealed `Gen0Anchor`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::math::fixed::{CANONICAL_CTMC_Q_Q28, Q14_ONE};
use crate::math::spinor::{GhrrVector, SpinorAccumulator, fnv1a_64};
use crate::ontology::mechanisms::{
    BASE_HAWKES_EQUILIBRIUM_Q14, CANONICAL_EDGES, CANONICAL_VARS, NUM_CANONICAL_VARS,
    STRESS_HAWKES_GAIN_Q14,
};
use crate::ontology::taxonomy::{
    CorpusProvenance, FieldId, FieldProjection, NUM_FIELDS, sanitize_surface_label,
    tokenize_salient,
};
use crate::vault::armor::ArmorError;

mod codec;
mod query;

pub const RADIANT_SEED_MAGIC: [u8; 8] = *b"RDT_SD01";
pub const RADIANT_SEED_VERSION: u16 = 1;
pub const NUM_REGIMES: usize = 4;
pub const SALIENT_SPINOR_MAX_TOKENS: usize = 32;
pub const MAX_MARGIN_COS_Q14: i16 = 13_926; // 0.850
pub const DEFAULT_MIN_AXIS_PURITY_Q14: i16 = 10_650; // 65%

pub const FLAG_GEN0_SEALED: u32 = 1 << 0;
pub const FLAG_ARXIV_DISTILLED: u32 = 1 << 1;
pub const FLAG_EMPIRICAL_GROUNDED: u32 = 1 << 2;
pub const FLAG_GUTENBERG_SUBSTRATE: u32 = 1 << 3;
pub const FLAG_EXTRA_SUBSTRATE: u32 = 1 << 4;

#[derive(Debug)]
pub enum SeedError {
    Armor(ArmorError),
    InvalidMagic,
    UnsupportedVersion(u16),
    Truncated,
    DigestMismatch,
    Gen0SealedImmutable,
    InvalidNodeCount(usize),
    InvalidStringRange,
    EmptyPayload,
}

impl fmt::Display for SeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Armor(e) => write!(f, "armor error: {e:?}"),
            Self::InvalidMagic => write!(f, "invalid RADIANT_SD1 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported RADIANT_SD1 version {v}"),
            Self::Truncated => write!(f, "truncated RADIANT_SD1 binary stream"),
            Self::DigestMismatch => write!(f, "BLAKE3-256 digest mismatch on RADIANT_SD1"),
            Self::Gen0SealedImmutable => write!(f, "Gen-0 seed is sealed and immutable"),
            Self::InvalidNodeCount(n) => write!(f, "expected {NUM_CANONICAL_VARS} nodes, got {n}"),
            Self::InvalidStringRange => write!(f, "string_pool range invalid or non-UTF8"),
            Self::EmptyPayload => write!(f, "empty armored superframe sequence"),
        }
    }
}

impl std::error::Error for SeedError {}
impl From<ArmorError> for SeedError {
    fn from(e: ArmorError) -> Self {
        Self::Armor(e)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmpiricalPriors {
    pub annual_crisis_rate_q14: [i16; NUM_FIELDS],
    pub baseline_vol_q14: [i16; NUM_FIELDS],
    pub mean_lead_quarters_q8: [u16; NUM_FIELDS],
    pub evt_tail_kappa_q14: [u16; NUM_FIELDS],
    pub recovery_alpha_q14: [i16; NUM_FIELDS],
    pub concentration_hhi_q14: [i16; NUM_FIELDS],
    pub ctmc_q_emp_q28: [[[i64; NUM_REGIMES]; NUM_REGIMES]; NUM_FIELDS],
    pub epoch_compute_doubling_months_q8: u16,
    pub temp_slope_mk_per_decade: i32,
    pub kardashev_base_q14: i32,
    pub c_leo_base_usd: u32,
    pub c_leo_learning_rate_q14: i16,
    pub hysteresis_gamma_q14: [i16; NUM_FIELDS],
}

impl Default for EmpiricalPriors {
    fn default() -> Self {
        Self {
            annual_crisis_rate_q14: [655, 623, 492, 573, 410, 328, 737, 655],
            baseline_vol_q14: [2458, 2294, 2621, 2130, 2785, 1966, 2621, 2458],
            mean_lead_quarters_q8: [1024, 1536, 768, 1280, 1024, 2048, 768, 1536],
            evt_tail_kappa_q14: [
                29_491, 32_768, 27_853, 31_130, 24_576, 26_214, 24_576, 29_491,
            ],
            recovery_alpha_q14: [4915, 5734, 4588, 3604, 4260, 3277, 4588, 4096],
            concentration_hhi_q14: [4096, 3604, 5243, 3932, 6881, 3277, 4915, 3768],
            ctmc_q_emp_q28: [CANONICAL_CTMC_Q_Q28; NUM_FIELDS],
            epoch_compute_doubling_months_q8: 1536,
            temp_slope_mk_per_decade: 200,
            kardashev_base_q14: 11_960,
            c_leo_base_usd: 1_500,
            c_leo_learning_rate_q14: 2_949,
            hysteresis_gamma_q14: [2458, 3277, 2130, 1311, 2785, 1638, 2949, 2621],
        }
    }
}

#[derive(Clone, Debug)]
pub struct RadiantGenome {
    pub generation: u64,
    pub flags: u32,
    pub hawkes_base_q14: [[i16; NUM_FIELDS]; NUM_FIELDS],
    pub hawkes_stress_gain_q14: [[i16; NUM_FIELDS]; NUM_FIELDS],
    pub csd_ar1_thresh_q14: i16,
    pub szegedy_coin_bias_q14: i16,
    pub silence_gate_q14: i16,
    pub regime_prior_logodds_q14: [[i32; NUM_REGIMES]; NUM_FIELDS],
    pub psi_anchor: GhrrVector,
    pub polarity_anchor: GhrrVector,
    pub field_centroids: [GhrrVector; NUM_FIELDS],
}

impl Default for RadiantGenome {
    fn default() -> Self {
        let mut centroids = [GhrrVector::identity(); NUM_FIELDS];
        for f in FieldId::ALL {
            centroids[f.index()] = GhrrVector::from_label(f.label().as_bytes());
        }
        Self {
            generation: 0,
            flags: FLAG_GEN0_SEALED,
            hawkes_base_q14: BASE_HAWKES_EQUILIBRIUM_Q14,
            hawkes_stress_gain_q14: STRESS_HAWKES_GAIN_Q14,
            csd_ar1_thresh_q14: 11_469,
            szegedy_coin_bias_q14: 8_192,
            silence_gate_q14: 3_277,
            regime_prior_logodds_q14: [[12_288, -8_192, -24_576, -49_152]; NUM_FIELDS],
            psi_anchor: GhrrVector::from_label(b"RADIANT_SD1_PSI_ANCHOR"),
            polarity_anchor: GhrrVector::from_label(b"RADIANT_SD1_POLARITY_ANCHOR"),
            field_centroids: centroids,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gen0Anchor {
    pub hawkes_base_q14: [[i16; NUM_FIELDS]; NUM_FIELDS],
    pub hawkes_stress_gain_q14: [[i16; NUM_FIELDS]; NUM_FIELDS],
    pub recovery_alpha_q14: [i16; NUM_FIELDS],
    pub ctmc_q_emp_q28: [[[i64; NUM_REGIMES]; NUM_REGIMES]; NUM_FIELDS],
    pub csd_ar1_thresh_q14: i16,
    pub szegedy_coin_bias_q14: i16,
    pub silence_gate_q14: i16,
    pub regime_prior_logodds_q14: [[i32; NUM_REGIMES]; NUM_FIELDS],
    pub sealed_blake3: [u8; 32],
}

impl Gen0Anchor {
    pub fn snapshot(genome: &RadiantGenome, priors: &EmpiricalPriors) -> Self {
        let mut a = Self {
            hawkes_base_q14: genome.hawkes_base_q14,
            hawkes_stress_gain_q14: genome.hawkes_stress_gain_q14,
            recovery_alpha_q14: priors.recovery_alpha_q14,
            ctmc_q_emp_q28: priors.ctmc_q_emp_q28,
            csd_ar1_thresh_q14: genome.csd_ar1_thresh_q14,
            szegedy_coin_bias_q14: genome.szegedy_coin_bias_q14,
            silence_gate_q14: genome.silence_gate_q14,
            regime_prior_logodds_q14: genome.regime_prior_logodds_q14,
            sealed_blake3: [0u8; 32],
        };
        a.sealed_blake3 = a.compute_digest();
        a
    }

    pub fn compute_digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(1536);
        buf.extend_from_slice(b"RADIANT_GEN0_ANCHOR_V1");
        for row in &self.hawkes_base_q14 {
            for &v in row {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for row in &self.hawkes_stress_gain_q14 {
            for &v in row {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &v in &self.recovery_alpha_q14 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for f in &self.ctmc_q_emp_q28 {
            for r in f {
                for &v in r {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        buf.extend_from_slice(&self.csd_ar1_thresh_q14.to_le_bytes());
        buf.extend_from_slice(&self.szegedy_coin_bias_q14.to_le_bytes());
        buf.extend_from_slice(&self.silence_gate_q14.to_le_bytes());
        for row in &self.regime_prior_logodds_q14 {
            for &v in row {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        *blake3::hash(&buf).as_bytes()
    }

    #[inline]
    pub fn verify_digest(&self) -> bool {
        self.sealed_blake3 == self.compute_digest()
    }
}

#[derive(Clone, Debug)]
pub struct MechanisticNode {
    pub id: u16,
    pub primary: FieldId,
    pub projection: FieldProjection,
    pub is_damper: bool,
    pub baseline_state_q14: i16,
    pub title_off: u32,
    pub title_len: u16,
    pub edge_start: u32,
    pub edge_count: u16,
    pub spinor: GhrrVector,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MechanisticEdge {
    pub src: u16,
    pub dst: u16,
    pub polarity: i8,
    pub lag_bucket: u8,
    pub weight_q14: i16,
    pub phase_q12: i16,
    pub evidence_off: u32,
    pub evidence_len: u16,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnalogKind {
    HistoricalCrisis = 0,
    ScientificMechanism = 1,
    CuratedWorldEvent = 2,
    InternalSubstrate = 3,
}

impl AnalogKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::HistoricalCrisis,
            1 => Self::ScientificMechanism,
            2 => Self::CuratedWorldEvent,
            _ => Self::InternalSubstrate,
        }
    }

    #[inline]
    pub const fn is_surfaceable(self) -> bool {
        !matches!(self, Self::InternalSubstrate)
    }
}

#[derive(Clone, Debug)]
pub struct AnalogPrototype {
    pub ref_hash: u64,
    pub primary: FieldId,
    pub projection: FieldProjection,
    pub provenance: CorpusProvenance,
    pub kind: AnalogKind,
    pub era_year: i16,
    pub severity_q14: i16,
    pub label_off: u32,
    pub label_len: u16,
    pub spinor: GhrrVector,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LexiconEntry {
    pub token_hash: u64,
    pub post_start: u32,
    pub post_count: u16,
    pub idf_q8: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Posting {
    pub var_id: u16,
    pub weight_q14: i16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalHop {
    pub src_id: u16,
    pub dst_id: u16,
    pub src_title: String,
    pub dst_title: String,
    pub polarity: i8,
    pub lag_bucket: u8,
    pub phase_q12: i16,
    pub weight_q14: i16,
    pub evidence: String,
}

#[derive(Clone, Debug)]
pub struct RadiantSeed {
    pub generation: u64,
    pub created_epoch: u64,
    pub genome: RadiantGenome,
    pub priors: EmpiricalPriors,
    pub gen0_anchor: Gen0Anchor,
    pub nodes: Vec<MechanisticNode>,
    pub edges: Vec<MechanisticEdge>,
    pub analogs: Vec<AnalogPrototype>,
    pub lexicon: Vec<LexiconEntry>,
    pub postings: Vec<Posting>,
    pub string_pool: Vec<u8>,
}

/// ONE unified `SU(2)^256` salient spinor encoder shared identically by offline forge,
/// live sentinel ingest, and Brick 7 curated world-event consolidation.
pub fn encode_salient_spinor(text: &str) -> GhrrVector {
    let tokens = tokenize_salient(text);
    if tokens.is_empty() {
        return GhrrVector::zero();
    }
    let mut acc = SpinorAccumulator::new();
    for tok in tokens.iter().take(SALIENT_SPINOR_MAX_TOKENS) {
        acc.add_unit(&GhrrVector::from_label(tok.as_bytes()));
    }
    acc.finalize()
}

/// Precision-gated lexicon builder protecting canonical single-axis anchors (`idf_q8 = 512`)
/// and pruning diffuse cross-axis empirical tokens (`purity < 65%`), preventing IDF inversion.
pub fn build_precision_gated_lexicon(
    canonical_raw: Vec<(u64, u16, i16)>,
    corpus_raw: Vec<(u64, u16, i16)>,
    min_axis_purity_q14: i16,
) -> (Vec<LexiconEntry>, Vec<Posting>) {
    let mut canon_map: BTreeMap<u64, HashMap<u16, i16>> = BTreeMap::new();
    for (h, vid, w) in canonical_raw {
        if (vid as usize) < NUM_CANONICAL_VARS && w > 0 {
            let e = canon_map.entry(h).or_default().entry(vid).or_insert(0);
            if w > *e {
                *e = w;
            }
        }
    }

    let mut final_map: BTreeMap<u64, (u16, Vec<Posting>)> = BTreeMap::new();
    for (h, merged) in &canon_map {
        let mut posts: Vec<Posting> = merged
            .iter()
            .map(|(&var_id, &weight_q14)| Posting { var_id, weight_q14 })
            .collect();
        posts.sort_by(|a, b| {
            b.weight_q14
                .cmp(&a.weight_q14)
                .then_with(|| a.var_id.cmp(&b.var_id))
        });
        let idf_q8 = (512usize / posts.len().max(1)).clamp(192, 512) as u16;
        final_map.insert(*h, (idf_q8, posts));
    }

    let mut corpus_map: BTreeMap<u64, HashMap<u16, i16>> = BTreeMap::new();
    for (h, vid, w) in corpus_raw {
        if !canon_map.contains_key(&h) && (vid as usize) < NUM_CANONICAL_VARS && w > 0 {
            let e = corpus_map.entry(h).or_default().entry(vid).or_insert(0);
            if w > *e {
                *e = w;
            }
        }
    }

    let purity_floor = min_axis_purity_q14.clamp(0, Q14_ONE as i16) as i64;
    for (h, merged) in corpus_map {
        let mut axis_mass = [0i64; NUM_FIELDS];
        let mut total_mass = 0i64;
        for (&vid, &w) in &merged {
            axis_mass[CANONICAL_VARS[vid as usize].primary.index()] += w as i64;
            total_mass += w as i64;
        }
        if total_mass <= 0 {
            continue;
        }
        let mut best_axis = 0usize;
        let mut best_mass = axis_mass[0];
        for f in 1..NUM_FIELDS {
            if axis_mass[f] > best_mass {
                best_mass = axis_mass[f];
                best_axis = f;
            }
        }
        if best_mass * (Q14_ONE as i64) < purity_floor * total_mass {
            continue;
        }
        let mut posts: Vec<Posting> = merged
            .into_iter()
            .filter(|&(vid, _)| CANONICAL_VARS[vid as usize].primary.index() == best_axis)
            .map(|(var_id, weight_q14)| Posting { var_id, weight_q14 })
            .collect();
        posts.sort_by(|a, b| {
            b.weight_q14
                .cmp(&a.weight_q14)
                .then_with(|| a.var_id.cmp(&b.var_id))
        });
        posts.truncate(3);
        if !posts.is_empty() {
            let idf_q8 = (384usize / posts.len()).clamp(128, 384) as u16;
            final_map.insert(h, (idf_q8, posts));
        }
    }

    let mut lexicon = Vec::with_capacity(final_map.len());
    let mut postings = Vec::new();
    for (token_hash, (idf_q8, posts)) in final_map {
        let post_start = postings.len() as u32;
        let post_count = posts.len() as u16;
        postings.extend(posts);
        lexicon.push(LexiconEntry {
            token_hash,
            post_start,
            post_count,
            idf_q8,
        });
    }
    (lexicon, postings)
}

pub(crate) fn push_str(pool: &mut Vec<u8>, s: &str) -> (u32, u16) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    let off = pool.len() as u32;
    pool.extend_from_slice(&bytes[..len]);
    (off, len as u16)
}

impl RadiantSeed {
    pub fn from_canonical_mechanisms(created_epoch: u64) -> Self {
        let mut string_pool = Vec::with_capacity(32 * 1024);
        let mut edges_by_src: Vec<Vec<MechanisticEdge>> = vec![Vec::new(); NUM_CANONICAL_VARS];

        for spec in CANONICAL_EDGES {
            let (evidence_off, evidence_len) = push_str(&mut string_pool, spec.evidence);
            edges_by_src[spec.src as usize].push(MechanisticEdge {
                src: spec.src,
                dst: spec.dst,
                polarity: spec.polarity,
                lag_bucket: spec.lag_bucket,
                weight_q14: spec.weight_q14,
                phase_q12: spec.phase_q12(),
                evidence_off,
                evidence_len,
            });
        }

        let mut nodes = Vec::with_capacity(NUM_CANONICAL_VARS);
        let mut edges = Vec::with_capacity(CANONICAL_EDGES.len());
        let mut canonical_raw = Vec::with_capacity(1024);

        for spec in CANONICAL_VARS {
            let (title_off, title_len) = push_str(&mut string_pool, spec.title);
            let edge_start = edges.len() as u32;
            let mut node_edges = std::mem::take(&mut edges_by_src[spec.id as usize]);
            node_edges.sort_by(|a, b| {
                b.weight_q14
                    .cmp(&a.weight_q14)
                    .then_with(|| a.dst.cmp(&b.dst))
            });
            let edge_count = node_edges.len() as u16;
            edges.extend(node_edges);

            let spinor = encode_salient_spinor(&format!("{} {}", spec.title, spec.keywords));
            for tok in spec.keywords.split_whitespace() {
                canonical_raw.push((fnv1a_64(tok.as_bytes()), spec.id, Q14_ONE as i16));
            }
            nodes.push(MechanisticNode {
                id: spec.id,
                primary: spec.primary,
                projection: spec.projection(),
                is_damper: spec.is_damper_or_buffer,
                baseline_state_q14: if spec.is_damper_or_buffer {
                    8_192
                } else {
                    2_048
                },
                title_off,
                title_len,
                edge_start,
                edge_count,
                spinor,
            });
        }

        let (lexicon, postings) =
            build_precision_gated_lexicon(canonical_raw, Vec::new(), DEFAULT_MIN_AXIS_PURITY_Q14);
        let genome = RadiantGenome::default();
        let priors = EmpiricalPriors::default();
        let gen0_anchor = Gen0Anchor::snapshot(&genome, &priors);
        Self {
            generation: 0,
            created_epoch,
            genome,
            priors,
            gen0_anchor,
            nodes,
            edges,
            analogs: Vec::new(),
            lexicon,
            postings,
            string_pool,
        }
    }

    pub fn seal_gen0_anchor(&mut self) {
        self.genome.flags |= FLAG_GEN0_SEALED;
        self.gen0_anchor = Gen0Anchor::snapshot(&self.genome, &self.priors);
    }

    #[inline]
    pub fn is_gen0_sealed(&self) -> bool {
        self.generation == 0 && (self.genome.flags & FLAG_GEN0_SEALED) != 0
    }

    pub fn ensure_mutable_for_evolution(&self) -> Result<(), SeedError> {
        if self.is_gen0_sealed() {
            return Err(SeedError::Gen0SealedImmutable);
        }
        Ok(())
    }

    #[inline]
    pub fn str_slice(&self, off: u32, len: u16) -> &str {
        let start = off as usize;
        let end = start.saturating_add(len as usize);
        if end <= self.string_pool.len() {
            std::str::from_utf8(&self.string_pool[start..end]).unwrap_or("")
        } else {
            ""
        }
    }

    #[inline]
    pub fn node_title(&self, id: usize) -> Option<&str> {
        let n = self.nodes.get(id)?;
        Some(self.str_slice(n.title_off, n.title_len))
    }

    #[inline]
    pub fn node_edges(&self, id: usize) -> &[MechanisticEdge] {
        let Some(n) = self.nodes.get(id) else {
            return &[];
        };
        let start = n.edge_start as usize;
        let end = start.saturating_add(n.edge_count as usize);
        if end <= self.edges.len() {
            &self.edges[start..end]
        } else {
            &[]
        }
    }

    pub fn analog_label(&self, idx: usize) -> Option<&str> {
        let a = self.analogs.get(idx)?;
        if !a.kind.is_surfaceable() || !a.provenance.is_surfaceable() || a.label_len == 0 {
            return None;
        }
        sanitize_surface_label(self.str_slice(a.label_off, a.label_len), a.provenance)
    }

    pub fn try_push_analog_max_margin(
        &mut self,
        mut proto: AnalogPrototype,
        label: &str,
        max_cos_q14: i16,
    ) -> bool {
        if self.analogs.iter().any(|a| a.ref_hash == proto.ref_hash) {
            return false;
        }
        if self
            .analogs
            .iter()
            .any(|e| proto.spinor.similarity_q14(&e.spinor) > max_cos_q14)
        {
            return false;
        }
        if proto.kind.is_surfaceable() && proto.provenance.is_surfaceable() {
            if let Some(clean) = sanitize_surface_label(label, proto.provenance) {
                let (off, len) = push_str(&mut self.string_pool, clean);
                proto.label_off = off;
                proto.label_len = len;
            } else {
                proto.label_off = 0;
                proto.label_len = 0;
            }
        } else {
            proto.label_off = 0;
            proto.label_len = 0;
        }
        self.analogs.push(proto);
        true
    }

    pub fn nearest_analogs(&self, query: &GhrrVector, top_k: usize) -> Vec<(usize, i16)> {
        self.nearest_analogs_excluding(query, &[], top_k)
    }

    pub fn nearest_analogs_excluding(
        &self,
        query: &GhrrVector,
        exclude_hashes: &[u64],
        top_k: usize,
    ) -> Vec<(usize, i16)> {
        if top_k == 0 || self.analogs.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(usize, i16)> = self
            .analogs
            .iter()
            .enumerate()
            .filter(|(_, p)| !exclude_hashes.contains(&p.ref_hash))
            .map(|(idx, p)| (idx, query.similarity_q14(&p.spinor)))
            .collect();
        scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spinor_eq(a: &GhrrVector, b: &GhrrVector) -> bool {
        a.w() == b.w() && a.x() == b.x() && a.y() == b.y() && a.z() == b.z()
    }

    #[test]
    fn encode_salient_spinor_parity_and_3char_anchor_sensitivity() {
        let base = encode_salient_spinor("shock crisis");
        for anchor in [
            "war", "oil", "gdp", "fed", "imf", "lng", "cpi", "WHO", "euv", "bgp", "leo", "ai",
        ] {
            let with_a = encode_salient_spinor(&format!("{anchor} shock crisis"));
            assert!(
                base.similarity_q14(&with_a) < 16_000,
                "anchor `{anchor}` dropped"
            );
        }
        assert!(spinor_eq(
            &encode_salient_spinor("oil lng pipeline crisis"),
            &encode_salient_spinor("crisis pipeline lng oil")
        ));
        assert!(spinor_eq(
            &encode_salient_spinor("the and for 2026"),
            &GhrrVector::zero()
        ));
    }

    #[test]
    fn max_margin_dedup_self_echo_and_zero_leak_substrate() {
        let mut seed = RadiantSeed::from_canonical_mechanisms(1_764_150_000);
        let s1 = encode_salient_spinor("OPEC crude oil refinery embargo diesel shock");
        let p1 = AnalogPrototype {
            ref_hash: fnv1a_64(b"evt_oil_1973"),
            primary: FieldId::EnergyMaterials,
            projection: FieldProjection::one_hot(FieldId::EnergyMaterials),
            provenance: CorpusProvenance::OpenEmpirical,
            kind: AnalogKind::HistoricalCrisis,
            era_year: 1973,
            severity_q14: 13_500,
            label_off: 0,
            label_len: 0,
            spinor: s1.clone(),
        };
        assert!(seed.try_push_analog_max_margin(
            p1.clone(),
            "1973 Oil Embargo Shock",
            MAX_MARGIN_COS_Q14
        ));
        assert!(!seed.try_push_analog_max_margin(p1, "dup", MAX_MARGIN_COS_Q14));
        let p_near = AnalogPrototype {
            ref_hash: fnv1a_64(b"evt_oil_near"),
            primary: FieldId::EnergyMaterials,
            projection: FieldProjection::one_hot(FieldId::EnergyMaterials),
            provenance: CorpusProvenance::LiveTelemetry,
            kind: AnalogKind::CuratedWorldEvent,
            era_year: 2026,
            severity_q14: 12_000,
            label_off: 0,
            label_len: 0,
            spinor: encode_salient_spinor("OPEC crude oil refinery embargo diesel shock"),
        };
        assert!(!seed.try_push_analog_max_margin(p_near, "Near Dup", MAX_MARGIN_COS_Q14));

        let secret = "SECRET_PRIVATE_SUBSTRATE_DO_NOT_LEAK";
        let p_priv = AnalogPrototype {
            ref_hash: fnv1a_64(b"priv_sub_01"),
            primary: FieldId::AiSpace,
            projection: FieldProjection::one_hot(FieldId::AiSpace),
            provenance: CorpusProvenance::InternalSubstrate,
            kind: AnalogKind::InternalSubstrate,
            era_year: 2026,
            severity_q14: 6_000,
            label_off: 0,
            label_len: 0,
            spinor: encode_salient_spinor(
                "Reusable orbital launch vehicle cislunar propellant depot",
            ),
        };
        assert!(seed.try_push_analog_max_margin(p_priv, secret, MAX_MARGIN_COS_Q14));
        assert_eq!(seed.analog_label(0), Some("1973 Oil Embargo Shock"));
        assert_eq!(seed.analog_label(1), None);
        assert!(
            !seed
                .string_pool
                .windows(secret.len())
                .any(|w| w == secret.as_bytes())
        );

        assert_eq!(seed.nearest_analogs(&s1, 2)[0].0, 0);
        let live = seed.nearest_analogs_excluding(&s1, &[fnv1a_64(b"evt_oil_1973")], 2);
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].0, 1);
    }

    #[test]
    fn precision_gated_lexicon_and_gen0_immutability() {
        let canon = vec![(fnv1a_64(b"war"), 61, Q14_ONE as i16)];
        let mut corpus = vec![(fnv1a_64(b"war"), 32, Q14_ONE as i16)];
        for k in 0u32..50 {
            let h = fnv1a_64(format!("noisy_diffuse_{k}").as_bytes());
            for f in 0u16..5 {
                corpus.push((h, f * 10, 4_000));
            }
        }
        for k in 0u32..10 {
            corpus.push((fnv1a_64(format!("sharp_space_{k}").as_bytes()), 49, 14_000));
        }
        let (lex, posts) =
            build_precision_gated_lexicon(canon, corpus, DEFAULT_MIN_AXIS_PURITY_Q14);
        assert_eq!(lex.len(), 11);
        let war_e = lex
            .iter()
            .find(|e| e.token_hash == fnv1a_64(b"war"))
            .unwrap();
        assert_eq!(war_e.idf_q8, 512);
        assert_eq!(posts[war_e.post_start as usize].var_id, 61);
        for k in 0u32..10 {
            let e = lex
                .iter()
                .find(|e| e.token_hash == fnv1a_64(format!("sharp_space_{k}").as_bytes()))
                .unwrap();
            assert!(e.idf_q8 <= 384 && e.idf_q8 < war_e.idf_q8);
        }

        let mut seed = RadiantSeed::from_canonical_mechanisms(1_764_150_000);
        assert!(seed.is_gen0_sealed());
        assert!(matches!(
            seed.ensure_mutable_for_evolution(),
            Err(SeedError::Gen0SealedImmutable)
        ));
        assert!(seed.gen0_anchor.verify_digest());
        seed.generation = 1;
        seed.genome.generation = 1;
        assert!(seed.ensure_mutable_for_evolution().is_ok());
        seed.genome.csd_ar1_thresh_q14 = 12_000;
        assert_eq!(seed.gen0_anchor.csd_ar1_thresh_q14, 11_469);
    }
}
