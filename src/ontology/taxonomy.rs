//! THE RADIANT (`0.1.0` — Prime Radiant) — Ontology: 8-Axis Phase-Space Manifold & Multilingual Tokenizer
//!
//! Pure-integer (`Q1.14`), scale-invariant 8-axis civilizational manifold
//! (`Delta^7 x R_+^8`) spanning terrestrial, orbital, and multi-planetary
//! horizons (`1W..1000Y+`).
//!
//! Design Laws:
//! - ZERO Earth-map parochialism (no hard-coded continents, borders, or lat/lon).
//! - ZERO geo-bias & ZERO Western bias (balanced global institutional anchors,
//!   first-class Latin/Cyrillic/Arabic/Devanagari/CJK/Kana/Hangul script parity).
//! - ZERO floats in core math (exact `Q1.14` simplex via Hamilton largest-remainder).
//! - ONE unified multilingual tokenizer & salient-anchor gate across forge, live
//!   ingest, and `SU(2)^256` spinor encoding.

use std::collections::HashSet;
use std::fmt;

use crate::math::fixed::{Q14_ONE, Q14_ONE_I16, isqrt_u64, normalized_shannon_entropy_q14};

/// Number of invariant civilizational phase axes.
pub const NUM_FIELDS: usize = 8;

/// The 8 scale-invariant civilizational phase axes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FieldId {
    /// Governance, Geopolitics, Treaties & Institutional Statecraft.
    GeopoliticsStatecraft = 0,
    /// Economy, Capital Allocation, Credit & Monetary Plumbing.
    EconomyMonetary = 1,
    /// Energy Flux, Exergy, Grids & Critical Materials.
    EnergyMaterials = 2,
    /// Climate, Biosphere, Water, Agriculture & Closed-Loop Sustenance.
    ClimateWaterFood = 3,
    /// Frontier AI, Computation & Spaceflight / Off-World Infrastructure.
    AiSpace = 4,
    /// Demographics, Longevity, Biosecurity & Public Health.
    DemographicsBioHealth = 5,
    /// Kinetic Conflict, Deterrence & Corridor / Logistics Friction.
    ConflictCorridors = 6,
    /// Information Integrity, Epistemic Signal & Institutional Legitimacy.
    InfoNarrativeLegitimacy = 7,
}

impl FieldId {
    pub const ALL: [FieldId; NUM_FIELDS] = [
        Self::GeopoliticsStatecraft,
        Self::EconomyMonetary,
        Self::EnergyMaterials,
        Self::ClimateWaterFood,
        Self::AiSpace,
        Self::DemographicsBioHealth,
        Self::ConflictCorridors,
        Self::InfoNarrativeLegitimacy,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::GeopoliticsStatecraft,
            1 => Self::EconomyMonetary,
            2 => Self::EnergyMaterials,
            3 => Self::ClimateWaterFood,
            4 => Self::AiSpace,
            5 => Self::DemographicsBioHealth,
            6 => Self::ConflictCorridors,
            _ => Self::InfoNarrativeLegitimacy,
        }
    }

    pub fn from_code(code: &str) -> Option<Self> {
        match code.trim().to_ascii_uppercase().as_str() {
            "GEO" | "GOV" => Some(Self::GeopoliticsStatecraft),
            "ECO" => Some(Self::EconomyMonetary),
            "ENG" => Some(Self::EnergyMaterials),
            "CLM" => Some(Self::ClimateWaterFood),
            "AIS" | "AI" | "SPACE" | "SI" => Some(Self::AiSpace),
            "BIO" => Some(Self::DemographicsBioHealth),
            "CNF" => Some(Self::ConflictCorridors),
            "INF" => Some(Self::InfoNarrativeLegitimacy),
            _ => None,
        }
    }

    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::GeopoliticsStatecraft => "GEO",
            Self::EconomyMonetary => "ECO",
            Self::EnergyMaterials => "ENG",
            Self::ClimateWaterFood => "CLM",
            Self::AiSpace => "AIS",
            Self::DemographicsBioHealth => "BIO",
            Self::ConflictCorridors => "CNF",
            Self::InfoNarrativeLegitimacy => "INF",
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GeopoliticsStatecraft => "Governance, Geopolitics & Statecraft",
            Self::EconomyMonetary => "Economy, Capital & Monetary Plumbing",
            Self::EnergyMaterials => "Energy Flux & Critical Materials",
            Self::ClimateWaterFood => "Climate, Biosphere, Water & Food",
            Self::AiSpace => "Frontier AI, Compute & Spaceflight",
            Self::DemographicsBioHealth => "Demographics, Longevity & Bio-Health",
            Self::ConflictCorridors => "Conflict, Deterrence & Corridor Friction",
            Self::InfoNarrativeLegitimacy => "Information, Epistemics & Legitimacy",
        }
    }

    #[inline]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::GeopoliticsStatecraft => "Statecraft",
            Self::EconomyMonetary => "Economy",
            Self::EnergyMaterials => "Energy",
            Self::ClimateWaterFood => "Climate & Food",
            Self::AiSpace => "AI & Space",
            Self::DemographicsBioHealth => "Bio & Demo",
            Self::ConflictCorridors => "Conflict",
            Self::InfoNarrativeLegitimacy => "Legitimacy",
        }
    }
}

impl fmt::Display for FieldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Three-tier architectural stratification of `RADIANT_SD1`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SeedLayer {
    /// Layer 1: Empirical phase priors, CTMC generators, HHI concentration & Gen-0 anchors.
    EmpiricalPriors = 1,
    /// Layer 2: Directed civilizational mechanistic causal graph (72 nodes / 260 edges).
    MechanisticCausal = 2,
    /// Layer 3: Zero-leak `SU(2)^256` holographic spinor substrate & historical analogs.
    InternalSubstrate = 3,
}

impl SeedLayer {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::EmpiricalPriors,
            2 => Self::MechanisticCausal,
            _ => Self::InternalSubstrate,
        }
    }

    #[inline]
    pub const fn allows_causal_walk(self) -> bool {
        matches!(self, Self::MechanisticCausal)
    }

    #[inline]
    pub const fn allows_surface_display(self) -> bool {
        !matches!(self, Self::InternalSubstrate)
    }
}

/// Strict provenance boundary enforcing open-source / private-substrate separation.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CorpusProvenance {
    /// Live corroborated sentinel telemetry and curated vault episodes.
    LiveTelemetry = 0,
    /// Open empirical datasets and scientific preprints.
    OpenEmpirical = 1,
    /// Canonical Layer-2 civilizational causal mechanisms and historical archetypes.
    CanonicalMechanism = 2,
    /// Optional local `--extra-corpus` zero-leak holographic substrate (never surfaced).
    InternalSubstrate = 3,
}

impl CorpusProvenance {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::LiveTelemetry,
            1 => Self::OpenEmpirical,
            2 => Self::CanonicalMechanism,
            _ => Self::InternalSubstrate,
        }
    }

    #[inline]
    pub const fn is_surfaceable(self) -> bool {
        !matches!(self, Self::InternalSubstrate)
    }
}

/// Returns `Some(clean)` only if `provenance` is surfaceable and `raw` passes
/// strict zero-leak, anti-contamination, and HUD control-character hygiene.
pub fn sanitize_surface_label(raw: &str, provenance: CorpusProvenance) -> Option<&str> {
    if !provenance.is_surfaceable() {
        return None;
    }
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return None;
    }
    if s.starts_with("[GeoPlace")
        || s.starts_with("[Gen-")
        || s.contains("[GeoPlace ")
        || s.contains("[Gen-1 ")
        || looks_like_raw_arxiv_id(s)
    {
        return None;
    }
    Some(s)
}

/// Detects raw modern (`YYMM.NNNNN[vN]`) or legacy (`archive/YYMMNNN`) ArXiv identifiers
/// so bare database keys never leak as human-readable telemetry labels.
pub fn looks_like_raw_arxiv_id(s: &str) -> bool {
    let t = s
        .trim()
        .trim_start_matches("arXiv:")
        .trim_start_matches("arxiv:");
    let bytes = t.as_bytes();
    if bytes.len() >= 9
        && bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && bytes[4] == b'.'
        && bytes[5..9].iter().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    if let Some((prefix, rest)) = t.split_once('/') {
        let valid_prefix = !prefix.is_empty()
            && prefix.len() <= 16
            && prefix
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b == b'-' || b == b'.');
        let valid_num = rest.len() >= 7 && rest.as_bytes()[..7].iter().all(|b| b.is_ascii_digit());
        if valid_prefix && valid_num {
            return true;
        }
    }
    false
}

/// Exact L1-normalized projection onto the 8-axis civilizational simplex `Delta^7`
/// in `Q1.14` fixed-point (`weights_q14[i] >= 0`, `sum(weights_q14) == 16_384`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldProjection {
    pub weights_q14: [i16; NUM_FIELDS],
}

impl FieldProjection {
    #[inline]
    pub const fn one_hot(field: FieldId) -> Self {
        let mut w = [0i16; NUM_FIELDS];
        w[field.index()] = Q14_ONE_I16;
        Self { weights_q14: w }
    }

    #[inline]
    pub const fn uniform() -> Self {
        Self {
            weights_q14: [2048; NUM_FIELDS],
        }
    }

    #[inline]
    pub const fn weight_q14(&self, field: FieldId) -> i16 {
        self.weights_q14[field.index()]
    }

    #[inline]
    pub fn sum_q14(&self) -> i32 {
        let mut s = 0i32;
        for &w in &self.weights_q14 {
            s += w as i32;
        }
        s
    }

    /// Deterministically projects nonnegative raw weights onto the exact `Q1.14`
    /// simplex (`sum == 16_384`) using Hamilton largest-remainder apportionment
    /// (`< 1 LSB` error on every axis; zero overflow across full `i32` range).
    /// Falls back to `one_hot(fallback)` if all entries are `<= 0`.
    pub fn from_raw_weights(raw: [i32; NUM_FIELDS], fallback: FieldId) -> Self {
        let mut clamped = [0u64; NUM_FIELDS];
        let mut total = 0u64;
        for i in 0..NUM_FIELDS {
            if raw[i] > 0 {
                clamped[i] = raw[i] as u64;
                total += clamped[i];
            }
        }
        if total == 0 {
            return Self::one_hot(fallback);
        }

        let mut out = [0i16; NUM_FIELDS];
        let mut rem = [0u64; NUM_FIELDS];
        let mut assigned = 0i32;
        for i in 0..NUM_FIELDS {
            let num = clamped[i] * (Q14_ONE as u64);
            let q = (num / total) as i32;
            rem[i] = num % total;
            out[i] = q as i16;
            assigned += q;
        }

        let leftover = (Q14_ONE - assigned) as usize;
        let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
        for i in 1..NUM_FIELDS {
            let key = order[i];
            let mut j = i;
            while j > 0 {
                let prev = order[j - 1];
                let swap =
                    rem[key] > rem[prev] || (rem[key] == rem[prev] && clamped[key] > clamped[prev]);
                if swap {
                    order[j] = prev;
                    j -= 1;
                } else {
                    break;
                }
            }
            order[j] = key;
        }
        for &idx in order.iter().take(leftover) {
            out[idx] += 1;
        }

        Self { weights_q14: out }
    }

    /// Convex combination `(1 - alpha) * self + alpha * other` re-projected onto `Delta^7`.
    pub fn blend_q14(&self, other: &Self, alpha_q14: i32) -> Self {
        let a = alpha_q14.clamp(0, Q14_ONE);
        if a == 0 {
            return *self;
        }
        if a == Q14_ONE {
            return *other;
        }
        let inv = Q14_ONE - a;
        let mut raw = [0i32; NUM_FIELDS];
        for i in 0..NUM_FIELDS {
            let w0 = self.weights_q14[i].max(0) as i32;
            let w1 = other.weights_q14[i].max(0) as i32;
            raw[i] = w0 * inv + w1 * a;
        }
        Self::from_raw_weights(raw, self.primary_field())
    }

    pub fn primary_field(&self) -> FieldId {
        let mut best_i = 0usize;
        let mut best_w = self.weights_q14[0];
        for i in 1..NUM_FIELDS {
            if self.weights_q14[i] > best_w {
                best_w = self.weights_q14[i];
                best_i = i;
            }
        }
        FieldId::from_u8(best_i as u8)
    }

    pub fn secondary_field(&self) -> Option<(FieldId, i16)> {
        let primary = self.primary_field().index();
        let mut best_i = None;
        let mut best_w = 0i16;
        for i in 0..NUM_FIELDS {
            if i != primary && self.weights_q14[i] > best_w {
                best_w = self.weights_q14[i];
                best_i = Some(i);
            }
        }
        best_i.map(|i| (FieldId::from_u8(i as u8), best_w))
    }

    /// Bhattacharyya affinity `sum_i sqrt(p_i * q_i)` in `Q1.14` (`[0, 16_384]`).
    /// Exact identity `overlap(p, p) == 16_384`; zero for orthogonal axes.
    pub fn coupled_overlap_q14(&self, other: &Self) -> i16 {
        let mut acc = 0u64;
        for i in 0..NUM_FIELDS {
            let a = self.weights_q14[i].max(0) as u64;
            let b = other.weights_q14[i].max(0) as u64;
            if a > 0 && b > 0 {
                acc += isqrt_u64(a * b);
            }
        }
        acc.min(Q14_ONE as u64) as i16
    }

    /// Total variation distance `0.5 * sum_i |p_i - q_i|` in `Q1.14` (`[0, 16_384]`).
    pub fn l1_distance_q14(&self, other: &Self) -> i32 {
        let mut acc = 0i32;
        for i in 0..NUM_FIELDS {
            acc += (self.weights_q14[i] as i32 - other.weights_q14[i] as i32).abs();
        }
        (acc / 2).clamp(0, Q14_ONE)
    }

    /// Normalized Shannon entropy `H(p) / ln(8)` in `Q1.14` (`[0, 16_384]`).
    #[inline]
    pub fn entropy_q14(&self) -> i16 {
        normalized_shannon_entropy_q14(&self.weights_q14)
    }

    /// Zero-geo-bias phase-space prior computed via strict word-boundary phrase matching
    /// on folded text. Never matches partial substrings (`"war"` inside `"software"`).
    pub fn prior_from_text(text: &str, fallback: FieldId) -> Self {
        let folded = normalize_folded(text);
        if folded.is_empty() {
            return Self::one_hot(fallback);
        }
        let mut raw = [0i32; NUM_FIELDS];
        let compounds = matched_compound_phrases_folded(&folded);
        for &(field, _phrase) in &compounds {
            raw[field.index()] += 200;
        }
        for &(field, phrases) in FIELD_LEXICON {
            let idx = field.index();
            let has_other_compound = compounds.iter().any(|&(cf, _)| cf != field);
            let masked_owned = if has_other_compound {
                let mut cur = folded.clone();
                for &(cf, cphrase) in &compounds {
                    if cf != field {
                        cur = strip_phrase_boundary(&cur, cphrase);
                    }
                }
                Some(cur)
            } else {
                None
            };
            let scan = masked_owned.as_deref().unwrap_or(&folded);
            for &phrase in phrases {
                if !phrase.contains(' ') && contains_phrase_boundary(scan, phrase) {
                    raw[idx] += 100;
                }
            }
        }
        Self::from_raw_weights(raw, fallback)
    }
}

/// Checks whether space-normalized lowercase `haystack` contains `needle` aligned
/// on exact word boundaries on both sides (UTF-8 safe; `"war"` never matches `"software"`).
/// Returns every multi-word compound phrase in `FIELD_LEXICON` matching `text` on word boundaries.
pub fn matched_compound_phrases(text: &str) -> Vec<(FieldId, &'static str)> {
    let folded = normalize_folded(text);
    if folded.is_empty() {
        return Vec::new();
    }
    matched_compound_phrases_folded(&folded)
}

fn matched_compound_phrases_folded(folded: &str) -> Vec<(FieldId, &'static str)> {
    let mut out = Vec::new();
    for &(field, phrases) in FIELD_LEXICON {
        for &phrase in phrases {
            if phrase.contains(' ') && contains_phrase_boundary(folded, phrase) {
                out.push((field, phrase));
            }
        }
    }
    out
}

/// Replaces every word-boundary occurrence of `needle` inside `haystack` with a single space.
///
/// Strictly UTF-8 safe: operates exclusively on valid char-boundary byte indices.
pub fn strip_phrase_boundary(haystack: &str, needle: &str) -> String {
    if needle.is_empty() || haystack.len() < needle.len() {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    let mut search = 0usize;
    while search <= haystack.len() {
        let Some(rel) = haystack[search..].find(needle) else {
            break;
        };
        let start = search + rel;
        let end = start + needle.len();
        let left_ok = haystack[..start]
            .chars()
            .next_back()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        let right_ok = haystack[end..]
            .chars()
            .next()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        if left_ok && right_ok {
            out.push_str(&haystack[cursor..start]);
            out.push(' ');
            cursor = end;
            search = end;
        } else {
            let step = haystack[start..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
            search = start + step;
        }
    }
    out.push_str(&haystack[cursor..]);
    out
}

pub fn contains_phrase_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let hb = haystack.as_bytes();
    let mut start = 0usize;
    while start + needle.len() <= hb.len() {
        if let Some(rel) = haystack[start..].find(needle) {
            let pos = start + rel;
            let end = pos + needle.len();
            let left_ok = pos == 0 || hb[pos - 1] == b' ';
            let right_ok = end == hb.len() || hb[end] == b' ';
            if left_ok && right_ok {
                return true;
            }
            let step = haystack[pos..].chars().next().map_or(1, char::len_utf8);
            start = pos + step;
        } else {
            break;
        }
    }
    false
}

/// Scale-invariant, zero-geo-bias, globally balanced 8-axis civilizational prior lexicon.
/// Strictly excludes country/city names so geography never biases `GEO`.
const FIELD_LEXICON: &[(FieldId, &[&str])] = &[
    (
        FieldId::GeopoliticsStatecraft,
        &[
            "treaty",
            "sovereignty",
            "diplomacy",
            "diplomatic",
            "sanction",
            "sanctions",
            "alliance",
            "summit",
            "embassy",
            "bilateral",
            "multilateral",
            "jurisdiction",
            "parliament",
            "federation",
            "coalition",
            "statecraft",
            "tariff",
            "tariffs",
            "export control",
            "export controls",
            "nonproliferation",
            "annexation",
            "secession",
            "geopolitical",
            "governance",
            "veto",
            "united nations",
            "african union",
            "asean",
            "brics",
            "mercosur",
            "wto",
            "sco",
        ],
    ),
    (
        FieldId::EconomyMonetary,
        &[
            "gdp",
            "inflation",
            "cpi",
            "ppi",
            "recession",
            "depression",
            "sovereign debt",
            "bond yield",
            "central bank",
            "interest rate",
            "liquidity",
            "credit crunch",
            "bank run",
            "banking crisis",
            "currency",
            "devaluation",
            "exchange rate",
            "hyperinflation",
            "stagflation",
            "default",
            "insolvency",
            "fiscal",
            "deficit",
            "monetary",
            "quantitative easing",
            "swap line",
            "repo",
            "capital flight",
            "trade deficit",
            "supply chain",
            "manufacturing",
            "unemployment",
            "remittance",
            "fed",
            "ecb",
            "pboc",
            "boj",
            "rbi",
            "imf",
            "market crash",
            "systemic risk",
        ],
    ),
    (
        FieldId::EnergyMaterials,
        &[
            "oil",
            "crude",
            "petroleum",
            "natural gas",
            "lng",
            "pipeline",
            "refinery",
            "opec",
            "electricity",
            "power grid",
            "grid",
            "blackout",
            "brownout",
            "nuclear power",
            "reactor",
            "uranium",
            "enrichment",
            "fusion",
            "tokamak",
            "solar",
            "wind",
            "battery",
            "lithium",
            "cobalt",
            "rare earth",
            "copper",
            "polysilicon",
            "coal",
            "hydropower",
            "hydroelectric",
            "renewable power",
            "power transmission",
            "high voltage",
            "interconnector",
            "turbine",
            "geothermal",
            "hydrogen",
            "exergy",
            "megawatt",
            "gigawatt",
            "terawatt",
            "kwh",
            "mwh",
            "gwh",
            "twh",
            "transformer",
            "substation",
            "fuel reserve",
            "strategic reserve",
            "mining",
            "smelter",
            "iea",
        ],
    ),
    (
        FieldId::ClimateWaterFood,
        &[
            "climate",
            "warming",
            "temperature anomaly",
            "drought",
            "flood",
            "wildfire",
            "heatwave",
            "hurricane",
            "cyclone",
            "monsoon",
            "glacier",
            "permafrost",
            "sea level",
            "acidification",
            "el nino",
            "la nina",
            "desertification",
            "aquifer",
            "groundwater",
            "reservoir",
            "irrigation",
            "famine",
            "hunger",
            "malnutrition",
            "undernourishment",
            "harvest",
            "crop failure",
            "cereal",
            "grain",
            "wheat",
            "rice",
            "maize",
            "fertilizer",
            "ammonia",
            "potash",
            "food",
            "food security",
            "food price",
            "biosphere",
            "ecosystem",
            "biodiversity",
            "co2",
            "methane",
            "emissions",
            "carbon",
            "life support",
            "fao",
        ],
    ),
    (
        FieldId::AiSpace,
        &[
            "ai",
            "artificial intelligence",
            "agi",
            "superintelligence",
            "frontier model",
            "neural network",
            "llm",
            "foundation model",
            "training run",
            "compute cluster",
            "datacenter",
            "data center",
            "gpu",
            "tpu",
            "semiconductor",
            "foundry",
            "lithography",
            "euv",
            "wafer",
            "silicon",
            "hbm",
            "chip",
            "supercomputer",
            "quantum computing",
            "post quantum",
            "qubit",
            "photonic",
            "cyberattack",
            "ransomware",
            "scada",
            "cybernetic",
            "robotics",
            "alignment",
            "compute",
            "spaceflight",
            "space agency",
            "orbital",
            "orbit",
            "leo",
            "meo",
            "geostationary",
            "launch vehicle",
            "rocket",
            "reusable launch",
            "payload",
            "launch cost",
            "spacecraft",
            "satellite",
            "constellation",
            "space station",
            "iss",
            "tiangong",
            "lunar",
            "cislunar",
            "mars",
            "interplanetary",
            "asteroid",
            "propellant",
            "deep space",
            "spaceport",
            "orbital debris",
            "kessler",
            "solar storm",
            "geomagnetic",
            "cme",
            "space weather",
            "propulsion",
            "nasa",
            "cnsa",
            "isro",
            "jaxa",
            "roscosmos",
            "kardashev",
            "off world",
        ],
    ),
    (
        FieldId::DemographicsBioHealth,
        &[
            "pandemic",
            "epidemic",
            "outbreak",
            "pathogen",
            "virus",
            "bacteria",
            "influenza",
            "avian flu",
            "h5n1",
            "coronavirus",
            "mpox",
            "ebola",
            "dengue",
            "cholera",
            "malaria",
            "zoonotic",
            "sanitation",
            "youth bulge",
            "antimicrobial",
            "vaccine",
            "vaccination",
            "immunization",
            "public health",
            "hospital",
            "icu",
            "mortality",
            "life expectancy",
            "fertility",
            "birth rate",
            "aging",
            "median age",
            "population",
            "demographic",
            "migration",
            "longevity",
            "biotech",
            "genomics",
            "crispr",
            "synthetic biology",
            "biosafety",
            "biosecurity",
            "clinical trial",
            "pharmaceutical",
            "medicine",
            "cdc",
            "fda",
            "ema",
            "nmpa",
            "paho",
            "dna",
            "rna",
            "mrna",
        ],
    ),
    (
        FieldId::ConflictCorridors,
        &[
            "war",
            "warfare",
            "armed conflict",
            "battle",
            "invasion",
            "airstrike",
            "missile",
            "artillery",
            "drone",
            "uav",
            "naval",
            "warship",
            "submarine",
            "blockade",
            "embargo",
            "siege",
            "ceasefire",
            "escalation",
            "deterrence",
            "nuclear weapon",
            "warhead",
            "icbm",
            "hypersonic",
            "asat",
            "anti satellite",
            "insurgency",
            "militia",
            "coup",
            "civil war",
            "casualty",
            "mobilization",
            "munitions",
            "air defense",
            "chokepoint",
            "strait",
            "maritime corridor",
            "shipping lane",
            "freight",
            "tanker",
            "piracy",
            "sabotage",
            "subsea cable",
            "undersea cable",
            "corridor disruption",
            "orbital denial",
            "sea denial",
            "coastal denial",
            "military deployment",
            "naval standoff",
            "kinetic weapon",
            "patrol frigate",
        ],
    ),
    (
        FieldId::InfoNarrativeLegitimacy,
        &[
            "disinformation",
            "misinformation",
            "propaganda",
            "censorship",
            "deepfake",
            "botnet",
            "bgp",
            "dns",
            "internet outage",
            "telecom outage",
            "narrative",
            "polarization",
            "legitimacy",
            "institutional trust",
            "protest",
            "demonstration",
            "riot",
            "civil unrest",
            "general strike",
            "labor strike",
            "hunger strike",
            "uprising",
            "revolution",
            "martial law",
            "election",
            "referendum",
            "surveillance",
            "press freedom",
            "epistemic",
            "information warfare",
            "elite overproduction",
            "social cohesion",
            "constitutional",
            "austerity",
            "information operations",
            "troll farm",
            "fact check",
            "media freedom",
            "press censorship",
            "public trust",
            "public opinion",
            "voter turnout",
            "ballot counting",
            "election recount",
            "journalist",
            "whistleblower",
            "telecom shutdown",
            "internet blackout",
        ],
    ),
];

// =========================================================================
// UNIFIED DETERMINISTIC MULTILINGUAL TOKENIZER & SALIENT ANCHOR GATE
// =========================================================================

/// Tokenizes `text` into deduplicated, script-normalized, stopword-filtered query
/// tokens preserving encounter order. Case-guards uppercase acronyms
/// (`WHO`, `UN`, `EU`, `ESA`, `AU`) while filtering lowercase homograph stopwords.
pub fn tokenize_query(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    tokenize_multilingual_with_flags(text, |tok, keep_acronym| {
        if (keep_acronym || !is_stopword(tok)) && seen.insert(tok.to_string()) {
            out.push(tok.to_string());
        }
    });
    out
}

/// Unified saliency tokenizer shared by seed forging, live ingest, and `SU(2)^256`
/// spinor encoding. Guarantees 100% parity between offline forge and live inference:
/// - Keeps non-stopword tokens with `>= 4` Unicode scalar values.
/// - Keeps all CJK / Kana / Hangul tokens (unigrams or overlapping bigrams).
/// - Keeps critical 2-3 char civilizational anchors (`is_salient_anchor`), including
///   uppercase `WHO`/`UN`/`EU`/`ESA`/`AU` while excluding lowercase homographs
///   and short boilerplate (`fig`, `tab`, `ref`, `foo`, `bar`).
pub fn tokenize_salient(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    tokenize_multilingual_with_flags(text, |tok, keep_acronym| {
        if !keep_acronym && is_stopword(tok) {
            return;
        }
        let salient =
            keep_acronym || tok.chars().count() >= 4 || is_cjk_token(tok) || is_salient_anchor(tok);
        if salient && seen.insert(tok.to_string()) {
            out.push(tok.to_string());
        }
    });
    out
}

/// Streaming multilingual tokenizer emitting script-normalized words (`len >= 2`,
/// non-numeric across Latin, Cyrillic, Greek, Arabic, Indic) and overlapping
/// CJK/Kana/Hangul bigrams (or single CJK char).
pub fn tokenize_multilingual_into<F: FnMut(&str)>(text: &str, mut emit: F) {
    tokenize_multilingual_with_flags(text, |tok, _| emit(tok));
}

fn tokenize_multilingual_with_flags<F: FnMut(&str, bool)>(text: &str, mut emit: F) {
    let mut word_buf = String::with_capacity(32);
    let mut raw_buf = String::with_capacity(32);
    let mut cjk_run: Vec<char> = Vec::with_capacity(16);

    let flush_word = |buf: &mut String, raw: &mut String, emit: &mut F| {
        if buf.chars().count() >= 2 && !buf.bytes().all(|b| b.is_ascii_digit()) {
            let keep_acronym = matches!(raw.as_str(), "WHO" | "UN" | "EU" | "ESA" | "AU");
            emit(buf.as_str(), keep_acronym);
        }
        buf.clear();
        raw.clear();
    };

    let flush_cjk = |run: &mut Vec<char>, emit: &mut F| {
        if run.is_empty() {
            return;
        }
        if run.len() == 1 {
            let mut tmp = [0u8; 4];
            emit(run[0].encode_utf8(&mut tmp), false);
        } else {
            let mut bg = String::with_capacity(8);
            for w in run.windows(2) {
                bg.clear();
                bg.push(w[0]);
                bg.push(w[1]);
                emit(bg.as_str(), false);
            }
        }
        run.clear();
    };

    for ch in text.chars() {
        if is_cjk_or_kana(ch) {
            flush_word(&mut word_buf, &mut raw_buf, &mut emit);
            cjk_run.push(ch);
            continue;
        }
        if is_ignorable_diacritic(ch) {
            // Strip NFD combining accents and Arabic harakat/tatweel without splitting words.
            continue;
        }
        flush_cjk(&mut cjk_run, &mut emit);
        if ch.is_alphanumeric() {
            raw_buf.push(ch);
            push_folded_char(ch, &mut word_buf);
        } else if is_script_combining_mark(ch) && !word_buf.is_empty() {
            // Keep Indic/Thai vowel matras and viramas glued inside their syllable.
            raw_buf.push(ch);
            word_buf.push(ch);
        } else {
            flush_word(&mut word_buf, &mut raw_buf, &mut emit);
        }
    }
    flush_word(&mut word_buf, &mut raw_buf, &mut emit);
    flush_cjk(&mut cjk_run, &mut emit);
}

/// Folds accents/diacritics, normalizes NFD & Arabic harakat, and lowercases `text`,
/// collapsing non-word delimiter runs into single ASCII spaces.
pub fn normalize_folded(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_ignorable_diacritic(ch) {
            continue;
        }
        if ch.is_alphanumeric() {
            push_folded_char(ch, &mut out);
        } else if is_script_combining_mark(ch) && !out.is_empty() && !out.ends_with(' ') {
            out.push(ch);
        } else if !out.ends_with(' ') && !out.is_empty() {
            out.push(' ');
        }
    }
    out.trim().to_string()
}

#[inline]
pub fn is_cjk_or_kana(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x3040..=0x30FF // Hiragana + Katakana
        | 0x3400..=0x4DBF // CJK Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
    )
}

#[inline]
fn is_ignorable_diacritic(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F // Latin/Greek/Cyrillic NFD Combining Diacritical Marks
        | 0x0640 // Arabic Tatweel (kashida)
        | 0x064B..=0x065F // Arabic Harakat / Tashkil vowel marks
        | 0x0670 // Arabic Superscript Alef
    )
}

#[inline]
fn is_script_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0900..=0x0903 // Devanagari Chandrabindu / Anusvara / Visarga
        | 0x093A..=0x094F // Devanagari vowel matras & virama
        | 0x0951..=0x0957 // Devanagari stress / vowel signs
        | 0x0962..=0x0963 // Devanagari vocalic signs
        | 0x0981..=0x0983 // Bengali signs
        | 0x09BC..=0x09CD // Bengali matras & virama
        | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E // Thai combining vowels & tone marks
    )
}

#[inline]
fn is_cjk_token(tok: &str) -> bool {
    tok.chars().next().is_some_and(is_cjk_or_kana)
}

#[inline]
fn push_folded_char(ch: char, out: &mut String) {
    if ch == 'ß' || ch == 'ẞ' {
        out.push_str("ss");
        return;
    }
    let folded = match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => {
            Some('a')
        }
        'ç' | 'ć' | 'č' | 'Ç' | 'Ć' | 'Č' => Some('c'),
        'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' => Some('e'),
        'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => Some('i'),
        'ł' | 'Ł' => Some('l'),
        'ñ' | 'ń' | 'Ñ' | 'Ń' => Some('n'),
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => {
            Some('o')
        }
        'š' | 'ś' | 'Š' | 'Ś' => Some('s'),
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => Some('u'),
        'ý' | 'ÿ' | 'Ý' | 'Ÿ' => Some('y'),
        'ž' | 'ź' | 'ż' | 'Ž' | 'Ź' | 'Ż' => Some('z'),
        // Arabic Alef / Alef Maksura canonical folding
        'أ' | 'إ' | 'آ' | 'ٱ' => Some('ا'),
        'ى' => Some('ي'),
        _ => None,
    };
    if let Some(c) = folded {
        out.push(c);
    } else {
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
}

/// High-precision, globally balanced whitelist of 2-3 character civilizational
/// domain anchors retained by `tokenize_salient` and `encode_salient_spinor`.
#[inline]
pub fn is_salient_anchor(w: &str) -> bool {
    matches!(
        w,
        // GEO
        "un" | "eu" | "au" | "g7" | "g20" | "wto" | "icj" | "sco" | "law"
        // ECO (global central banks & reserve/trade currencies)
        | "gdp" | "cpi" | "ppi" | "fed" | "ecb" | "boj" | "boe" | "rbi" | "imf" | "bis"
        | "fx" | "usd" | "eur" | "cny" | "jpy" | "inr" | "krw" | "brl" | "rub" | "chf"
        | "m2" | "tax" | "vat" | "ipo" | "cds"
        // ENG
        | "oil" | "gas" | "lng" | "lpg" | "wti" | "iea" | "nuc" | "ore"
        | "kwh" | "mwh" | "gwh" | "twh"
        // CLM
        | "co2" | "ch4" | "n2o" | "h2o" | "fao" | "wmo" | "ice" | "sea" | "dam" | "soy"
        // AIS (AI & Space)
        | "ai" | "agi" | "asi" | "llm" | "gpu" | "tpu" | "npu" | "cpu" | "hbm" | "pue"
        | "euv" | "duv" | "fab" | "2nm" | "3nm" | "5nm"
        | "leo" | "meo" | "geo" | "iss" | "esa" | "jpl" | "eva" | "orb" | "sat"
        | "ion" | "cme" | "emp"
        // BIO
        | "who" | "cdc" | "fda" | "ema" | "dna" | "rna" | "hiv" | "flu" | "tb"
        | "icu" | "tfr" | "vax" | "lab"
        // CNF
        | "war" | "uav" | "sam" | "mil" | "arm" | "jet" | "sub" | "f35" | "j20"
        // INF
        | "bgp" | "dns" | "isp" | "vpn" | "bot" | "ban"
    )
}

/// Multilingual functional & academic-boilerplate stopwords.
/// Never drops unambiguous civilizational anchors (`war`, `oil`, `gdp`, `fed`,
/// `imf`, `lng`, `cpi`, `euv`, `bgp`, `leo`, `ai`, etc.). Lowercase homographs
/// (`who`, `un`, `eu`, `esa`, `au`) are filtered here and rescued when uppercase.
#[inline]
pub fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        // English
        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "are" | "was" | "were"
        | "what" | "which" | "who" | "whom" | "whose" | "when" | "where" | "why" | "how"
        | "into" | "onto" | "upon" | "about" | "over" | "under" | "between" | "through"
        | "during" | "before" | "after" | "above" | "below" | "such" | "than" | "then"
        | "there" | "their" | "they" | "them" | "these" | "those" | "been" | "being"
        | "have" | "has" | "had" | "will" | "would" | "could" | "should" | "may" | "might"
        | "can" | "not" | "but" | "also" | "its" | "his" | "her" | "our" | "your" | "all"
        | "any" | "some" | "more" | "most" | "other" | "only" | "very" | "much" | "many"
        | "one" | "two" | "three" | "here" | "does" | "did" | "doing" | "done" | "just"
        | "now" | "new" | "out" | "off" | "yet" | "nor" | "too" | "own" | "same" | "each"
        | "both" | "few" | "while" | "until" | "since" | "because" | "although" | "though"
        | "whether" | "still" | "even" | "well" | "back" | "down" | "way" | "per" | "via"
        // Academic boilerplate
        | "eq" | "et" | "al" | "fig" | "tab" | "ref" | "sec" | "vol" | "pp" | "vs"
        // French
        | "les" | "des" | "un" | "une" | "dans" | "pour" | "par" | "sur" | "avec" | "est"
        | "sont" | "au" | "aux" | "que" | "qui" | "plus" | "pas" | "mais" | "cette" | "nous"
        | "vous" | "ils" | "elles" | "leur" | "leurs" | "comme" | "sans" | "sous" | "tout"
        | "tous" | "etre"
        // Spanish / Portuguese
        | "los" | "las" | "del" | "con" | "por" | "para" | "una" | "unos" | "unas" | "como"
        | "pero" | "mas" | "sus" | "entre" | "sobre" | "desde" | "hasta" | "este" | "esta"
        | "estos" | "estas" | "esa" | "ese" | "son" | "fue" | "ser" | "dos" | "das" | "com"
        | "nao" | "uma" | "eu"
        // German (German past tense "war" intentionally omitted to preserve English CNF anchor)
        | "der" | "die" | "und" | "mit" | "von" | "den" | "dem" | "ein" | "eine"
        | "einer" | "einem" | "einen" | "ist" | "sind" | "nicht" | "auch" | "auf" | "fur"
        | "aus" | "bei" | "nach" | "uber" | "durch" | "wie" | "oder" | "als" | "nur"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::spinor::splitmix64;

    #[test]
    fn field_id_bijection_and_ai_space_aliases() {
        for (idx, &f) in FieldId::ALL.iter().enumerate() {
            assert_eq!(f.index(), idx);
            assert_eq!(FieldId::from_u8(idx as u8), f);
            assert_eq!(FieldId::from_code(f.code()), Some(f));
            assert_eq!(f.to_string(), f.code());
            assert!(!f.label().is_empty());
            assert!(!f.short_label().is_empty());
        }
        assert_eq!(FieldId::from_code(" ais "), Some(FieldId::AiSpace));
        assert_eq!(FieldId::from_code("SPACE"), Some(FieldId::AiSpace));
        assert_eq!(FieldId::from_code("AI"), Some(FieldId::AiSpace));
        assert_eq!(FieldId::from_code("SI"), Some(FieldId::AiSpace));
        assert_eq!(FieldId::AiSpace.short_label(), "AI & Space");
        assert_eq!(FieldId::from_code("INVALID"), None);
    }

    #[test]
    fn field_projection_simplex_invariants_torture() {
        let z = FieldProjection::from_raw_weights([0; NUM_FIELDS], FieldId::AiSpace);
        assert_eq!(z, FieldProjection::one_hot(FieldId::AiSpace));
        assert_eq!(z.sum_q14(), Q14_ONE);
        assert_eq!(z.entropy_q14(), 0);
        assert_eq!(z.secondary_field(), None);

        let neg = FieldProjection::from_raw_weights([-9; NUM_FIELDS], FieldId::ConflictCorridors);
        assert_eq!(neg, FieldProjection::one_hot(FieldId::ConflictCorridors));

        let maxv =
            FieldProjection::from_raw_weights([i32::MAX; NUM_FIELDS], FieldId::EconomyMonetary);
        assert_eq!(maxv, FieldProjection::uniform());
        assert_eq!(maxv.sum_q14(), Q14_ONE);
        assert_eq!(maxv.entropy_q14(), Q14_ONE_I16);

        let three = FieldProjection::from_raw_weights([1, 1, 1, 0, 0, 0, 0, 0], FieldId::AiSpace);
        assert_eq!(three.weights_q14, [5462, 5461, 5461, 0, 0, 0, 0, 0]);
        assert_eq!(three.sum_q14(), Q14_ONE);
        assert_eq!(
            three.secondary_field(),
            Some((FieldId::EconomyMonetary, 5461))
        );

        for &a in &FieldId::ALL {
            let pa = FieldProjection::one_hot(a);
            assert_eq!(pa.coupled_overlap_q14(&pa), Q14_ONE_I16);
            assert_eq!(pa.l1_distance_q14(&pa), 0);
            for &b in &FieldId::ALL {
                if a != b {
                    let pb = FieldProjection::one_hot(b);
                    assert_eq!(pa.coupled_overlap_q14(&pb), 0);
                    assert_eq!(pa.l1_distance_q14(&pb), Q14_ONE);
                }
            }
        }

        let mut rng = 0x51A7_E202_6000_0001u64;
        for _ in 0..2_000 {
            let mut raw_a = [0i32; NUM_FIELDS];
            let mut raw_b = [0i32; NUM_FIELDS];
            for i in 0..NUM_FIELDS {
                raw_a[i] = ((splitmix64(&mut rng) % 20_000) as i32) - 4_000;
                raw_b[i] = ((splitmix64(&mut rng) % 20_000) as i32) - 4_000;
            }
            let fb_a = FieldId::from_u8((splitmix64(&mut rng) % 8) as u8);
            let fb_b = FieldId::from_u8((splitmix64(&mut rng) % 8) as u8);
            let pa = FieldProjection::from_raw_weights(raw_a, fb_a);
            let pb = FieldProjection::from_raw_weights(raw_b, fb_b);

            assert_eq!(pa.sum_q14(), Q14_ONE);
            assert_eq!(pb.sum_q14(), Q14_ONE);
            for &w in &pa.weights_q14 {
                assert!(w >= 0 && w <= Q14_ONE_I16);
            }

            let total: u128 = raw_a.iter().filter(|&&x| x > 0).map(|&x| x as u128).sum();
            if total > 0 {
                for i in 0..NUM_FIELDS {
                    let c = raw_a[i].max(0) as u128;
                    let exact_num = c * (Q14_ONE as u128);
                    let got_num = (pa.weights_q14[i] as u128) * total;
                    let diff = exact_num.abs_diff(got_num);
                    assert!(
                        diff < total,
                        "Hamilton error >= 1 LSB: diff={diff}, total={total}"
                    );
                }
            }

            assert_eq!(pa.coupled_overlap_q14(&pa), Q14_ONE_I16);
            let ov_ab = pa.coupled_overlap_q14(&pb);
            let ov_ba = pb.coupled_overlap_q14(&pa);
            assert_eq!(ov_ab, ov_ba);
            assert!(ov_ab >= 0 && ov_ab <= Q14_ONE_I16);

            assert_eq!(pa.blend_q14(&pb, 0), pa);
            assert_eq!(pa.blend_q14(&pb, Q14_ONE), pb);
            let mid = pa.blend_q14(&pb, Q14_ONE / 2);
            assert_eq!(mid.sum_q14(), Q14_ONE);
            assert!(mid.entropy_q14() >= 0 && mid.entropy_q14() <= Q14_ONE_I16);
        }
    }

    #[test]
    fn zero_geo_bias_global_balance_and_word_boundary_prior() {
        let p = FieldProjection::prior_from_text(
            "Yemen war blocks food and medicine",
            FieldId::GeopoliticsStatecraft,
        );
        assert_eq!(p.weight_q14(FieldId::GeopoliticsStatecraft), 0);
        assert!(p.weight_q14(FieldId::ConflictCorridors) > 0);
        assert!(p.weight_q14(FieldId::ClimateWaterFood) > 0);
        assert!(p.weight_q14(FieldId::DemographicsBioHealth) > 0);
        assert_eq!(p.sum_q14(), Q14_ONE);

        let benign = FieldProjection::prior_from_text(
            "Software award looks forward to fresh soil rain and said nothing",
            FieldId::InfoNarrativeLegitimacy,
        );
        assert_eq!(
            benign,
            FieldProjection::one_hot(FieldId::InfoNarrativeLegitimacy)
        );

        assert!(contains_phrase_boundary(
            "forward deployed war footing",
            "war"
        ));
        assert!(!contains_phrase_boundary("forward deployed warning", "war"));
        assert!(contains_phrase_boundary("предвойна война кризис", "война"));
        assert!(!contains_phrase_boundary("предвойна кризис", "война"));

        // Global zero-Western-bias parity across space agencies & central banks.
        let space_non_west = FieldProjection::prior_from_text(
            "ISRO and CNSA expand reusable launch cadence to Tiangong and lunar orbit",
            FieldId::EconomyMonetary,
        );
        assert_eq!(space_non_west.primary_field(), FieldId::AiSpace);

        let ai = FieldProjection::prior_from_text(
            "Frontier model training run expands GPU compute cluster with EUV lithography",
            FieldId::EconomyMonetary,
        );
        assert_eq!(ai.primary_field(), FieldId::AiSpace);

        let eco_global = FieldProjection::prior_from_text(
            "PBOC and RBI expand liquidity swap line amid currency volatility",
            FieldId::GeopoliticsStatecraft,
        );
        assert_eq!(eco_global.primary_field(), FieldId::EconomyMonetary);
    }

    #[test]
    fn multilingual_global_scripts_cjk_and_salient_anchors() {
        // NFC and NFD decomposed accents must fold identically.
        assert_eq!(
            normalize_folded("Énergie nucléaire à coût réduit; Straße & naïve façade!"),
            "energie nucleaire a cout reduit strasse naive facade"
        );
        assert_eq!(
            normalize_folded("E\u{0301}nergie nucle\u{0301}aire"),
            "energie nucleaire"
        );

        // Arabic vocalized harakat & Alef variants must fold identically to unvocalized text.
        assert_eq!(
            normalize_folded("طَاقَة نَوَوِيَّة أزمة"),
            normalize_folded("طاقة نووية ازمة")
        );
        let ar_toks = tokenize_salient("طَاقَة نَوَوِيَّة أزمة");
        assert_eq!(ar_toks, vec!["طاقة", "نووية", "ازمة"]);

        // Devanagari combining vowel matras/virama stay glued inside intact words.
        let hi_toks = tokenize_salient("ऊर्जा संकट");
        assert_eq!(hi_toks, vec!["ऊर्जा", "संकट"]);

        // Cyrillic intact tokenization.
        let ru_toks = tokenize_salient("Энергетика космос");
        assert_eq!(ru_toks, vec!["энергетика", "космос"]);

        let q = tokenize_query("WHO warns WHO; oil and oil shock");
        assert_eq!(q, vec!["who", "warns", "oil", "shock"]);

        let cjk = tokenize_salient("半導体供給網とEUV危機 核");
        assert!(cjk.contains(&"半導".to_string()));
        assert!(cjk.contains(&"導体".to_string()));
        assert!(cjk.contains(&"危機".to_string()));
        assert!(cjk.contains(&"euv".to_string()));
        assert!(cjk.contains(&"核".to_string()));

        let salient = tokenize_salient(
            "WHO warns H5N1 flu: war oil gas gdp fed imf rbi lng cpi euv bgp leo ai gpu dna rna co2 uav; UN EU ESA AU fig tab ref foo bar 2026",
        );
        for must_keep in [
            "who", "warns", "h5n1", "flu", "war", "oil", "gas", "gdp", "fed", "imf", "rbi", "lng",
            "cpi", "euv", "bgp", "leo", "ai", "gpu", "dna", "rna", "co2", "uav", "un", "eu", "esa",
            "au",
        ] {
            assert!(
                salient.iter().any(|t| t == must_keep),
                "missing critical anchor `{must_keep}` in {salient:?}"
            );
        }
        for must_drop in ["fig", "tab", "ref", "foo", "bar", "2026"] {
            assert!(
                !salient.iter().any(|t| t == must_drop),
                "boilerplate `{must_drop}` leaked into {salient:?}"
            );
        }

        let prose =
            tokenize_salient("Analysts who studied un projet au soleil avec esa crisis eu acho");
        for stop in ["who", "un", "au", "avec", "esa", "eu"] {
            assert!(
                !prose.iter().any(|t| t == stop),
                "lowercase stopword `{stop}` leaked into {prose:?}"
            );
        }
        assert!(prose.contains(&"analysts".to_string()));
        assert!(prose.contains(&"studied".to_string()));
        assert!(prose.contains(&"crisis".to_string()));
    }

    #[test]
    fn provenance_zero_leak_and_label_sanitization() {
        assert!(!CorpusProvenance::InternalSubstrate.is_surfaceable());
        assert_eq!(
            sanitize_surface_label("Any private text", CorpusProvenance::InternalSubstrate),
            None
        );
        assert_eq!(
            sanitize_surface_label("  ", CorpusProvenance::OpenEmpirical),
            None
        );
        assert_eq!(
            sanitize_surface_label("line1\nline2", CorpusProvenance::LiveTelemetry),
            None
        );
        assert_eq!(
            sanitize_surface_label("[GeoPlace 123]", CorpusProvenance::OpenEmpirical),
            None
        );
        assert_eq!(
            sanitize_surface_label("[Gen-1 seed]", CorpusProvenance::OpenEmpirical),
            None
        );
        assert_eq!(
            sanitize_surface_label("2511.04321v2", CorpusProvenance::OpenEmpirical),
            None
        );
        assert_eq!(
            sanitize_surface_label("arXiv:2401.12345", CorpusProvenance::OpenEmpirical),
            None
        );
        assert_eq!(
            sanitize_surface_label("cond-mat/0501234", CorpusProvenance::OpenEmpirical),
            None
        );
        assert_eq!(
            sanitize_surface_label(
                "  Orbital Launch Cost Collapse  ",
                CorpusProvenance::CanonicalMechanism
            ),
            Some("Orbital Launch Cost Collapse")
        );
    }

    #[test]
    fn compound_specificity_and_anti_sport_immunity() {
        // "information warfare" (INF) must suppress bare "warfare" (CNF).
        let inf = FieldProjection::prior_from_text(
            "Foreign information warfare operation targets voter turnout",
            FieldId::EconomyMonetary,
        );
        assert_eq!(inf.primary_field(), FieldId::InfoNarrativeLegitimacy);
        assert_eq!(inf.weight_q14(FieldId::ConflictCorridors), 0);

        // "anti satellite" + "orbital denial" (CNF) must suppress bare "satellite"/"orbital" (AIS).
        let cnf = FieldProjection::prior_from_text(
            "Anti-satellite kinetic weapon test raises orbital denial fears",
            FieldId::EconomyMonetary,
        );
        assert_eq!(cnf.primary_field(), FieldId::ConflictCorridors);
        assert_eq!(cnf.weight_q14(FieldId::AiSpace), 0);

        // Bare "strike" in sports must NOT trigger INF (returns fallback untouched).
        let sport_a = FieldProjection::prior_from_text(
            "Baseball pitcher throws third strike in championship inning",
            FieldId::GeopoliticsStatecraft,
        );
        let sport_b = FieldProjection::prior_from_text(
            "Baseball pitcher throws third strike in championship inning",
            FieldId::InfoNarrativeLegitimacy,
        );
        assert_ne!(sport_a, sport_b);
    }

    #[test]
    fn seed_layer_invariants() {
        assert!(!SeedLayer::EmpiricalPriors.allows_causal_walk());
        assert!(SeedLayer::EmpiricalPriors.allows_surface_display());
        assert!(SeedLayer::MechanisticCausal.allows_causal_walk());
        assert!(SeedLayer::MechanisticCausal.allows_surface_display());
        assert!(!SeedLayer::InternalSubstrate.allows_causal_walk());
        assert!(!SeedLayer::InternalSubstrate.allows_surface_display());
        assert_eq!(SeedLayer::from_u8(1), SeedLayer::EmpiricalPriors);
        assert_eq!(SeedLayer::from_u8(2), SeedLayer::MechanisticCausal);
        assert_eq!(SeedLayer::from_u8(99), SeedLayer::InternalSubstrate);
    }
}
