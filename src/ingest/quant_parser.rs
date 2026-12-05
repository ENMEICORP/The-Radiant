//! THE RADIANT (`0.1.0` — Prime Radiant) — Ingest: Pure-Integer Signed Quantitative Magnitude Extractor
//!
//! - Zero floats (`f32`/`f64`): decimal strings like `"+4.25%"`, `"$118.50/bbl"`, `"+1.8°C"`,
//!   and `"2.3 million"` are parsed directly into scaled integer milli-units (`value_milli: i64`).
//! - Zero Earth-map / geographic bias: severity depends strictly on physical magnitude and
//!   causal polarity (identical events in Sudan, Germany, or Japan yield bit-identical scores).
//! - Direct Eq. 26 telemetry feed: extracts orbital launch cost `c_leo_usd_per_kg` (`$/kg` to LEO).

use crate::math::fixed::{Q14_ONE, Q14_ONE_I16, log2_u64_q14};
use crate::ontology::taxonomy::{FieldId, contains_phrase_boundary, normalize_folded};

use super::clean::clean_clause;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantUnit {
    Percent,
    BasisPoints,
    UsdPerBarrel,
    PricePerMwh,
    PricePerMmbtu,
    UsdPerKgLeo,
    PowerMegawatts,
    EnergyTwh,
    MassTonnes,
    OilBpd,
    TempCelsiusDelta,
    SeismicMagnitude,
    HumanCount,
    CurrencyUsd,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantMeasurement {
    pub unit: QuantUnit,
    /// Value scaled by `1_000` (e.g., `4.25%` -> `4_250`, `$150/kg` -> `150_000`).
    pub value_milli: i64,
    /// Causal stress polarity: `+1` aggravation/stress, `-1` relief/buffer, `0` neutral.
    pub polarity: i8,
    /// Calibrated magnitude in `0..=16_384` (`Q1.14`).
    pub severity_q14: i16,
    /// Dimensionless physical-unit axis hint (never geographic).
    pub unit_field_hint: Option<FieldId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantReport {
    pub measurements: Vec<QuantMeasurement>,
    pub max_severity_q14: i16,
    pub signed_shock_q14: i16,
    pub c_leo_usd_per_kg: Option<u32>,
}

impl QuantReport {
    pub const fn empty() -> Self {
        Self {
            measurements: Vec::new(),
            max_severity_q14: 0,
            signed_shock_q14: 0,
            c_leo_usd_per_kg: None,
        }
    }

    /// Returns the physical-unit axis hint of the highest-severity measurement carrying one
    /// (strictly physical/unit-grounded, never geographic).
    pub fn dominant_unit_field(&self) -> Option<FieldId> {
        let mut best_sev = -1i16;
        let mut best_field = None;
        for m in &self.measurements {
            if let Some(f) = m.unit_field_hint {
                if m.severity_q14 > best_sev {
                    best_sev = m.severity_q14;
                    best_field = Some(f);
                }
            }
        }
        best_field
    }
}

/// Irreversible acute hazard & crisis cues grounded in UNDRR-ISC HIPs & PLOVER conflict classes.
/// Always carry positive stress polarity (+1) even when paired with a downward verb (e.g. "blackout cuts").
const ACUTE_HAZARD_CUES: &[&str] = &[
    "shortage",
    "deficit",
    "outage",
    "blackout",
    "default",
    "defaults",
    "drought",
    "famine",
    "flood",
    "collapse",
    "collapses",
    "slump",
    "slumps",
    "recession",
    "killed",
    "dead",
    "casualties",
    "displaced",
    "refugees",
    "infected",
    "hospitalized",
    "evacuated",
    "wounded",
    "destroy",
    "destroys",
    "destroyed",
    "loss",
    "losses",
    "crisis",
    "sanctions",
    "embargo",
    "attack",
    "attacks",
    "strike",
    "strikes",
    "breach",
    "outbreak",
    "epidemic",
    "hyperinflation",
];

/// Continuous stress-level observables (dS/dx > 0; Correa et al. Fed FS & physical climate metrics):
/// rising yields stress (+1), falling yields relief (-1).
const LEVEL_STRESS_CUES: &[&str] = &[
    "inflation",
    "devaluation",
    "warming",
    "anomaly",
    "hike",
    "hikes",
    "tighten",
    "tightens",
];

/// De-escalation, recovery, and homeostatic buffer cues (PLOVER cooperation / Correa FS+).
const RELIEF_BUFFER_CUES: &[&str] = &[
    "ease",
    "eases",
    "eased",
    "cool",
    "cools",
    "cooled",
    "stabilize",
    "stabilizes",
    "rebound",
    "rebounds",
    "recover",
    "recovers",
    "recovery",
    "restore",
    "restores",
    "surplus",
    "truce",
    "ceasefire",
    "cheaper",
    "affordable",
    "buffer",
    "resilience",
    "vaccine",
    "immunization",
    "deescalate",
    "relief",
    "cushion",
    "dampen",
];

/// Pure upward directional operators sign(dx) = +1 (never stress on their own without dS/dx).
const DELTA_UP_VERBS: &[&str] = &[
    "surge",
    "surges",
    "surged",
    "spike",
    "spikes",
    "spiked",
    "jump",
    "jumps",
    "jumped",
    "climb",
    "climbs",
    "climbed",
    "soar",
    "soars",
    "soared",
    "rise",
    "rises",
    "rose",
    "increase",
    "increases",
    "increased",
    "grew",
    "grow",
    "grows",
    "widen",
    "widens",
    "above",
];

/// Pure downward directional operators sign(dx) = -1 (never stress on their own without dS/dx).
const DELTA_DOWN_VERBS: &[&str] = &[
    "plunge",
    "plunges",
    "plunged",
    "slash",
    "slashes",
    "slashed",
    "cut",
    "cuts",
    "drop",
    "drops",
    "dropped",
    "fall",
    "falls",
    "fell",
    "decline",
    "declines",
    "declined",
    "shrink",
    "shrinks",
    "shrank",
    "contract",
    "contracts",
    "contracted",
];
const LEO_CONTEXT_CUES: &[&str] = &[
    "leo",
    "orbit",
    "orbital",
    "launch",
    "rocket",
    "payload",
    "spaceflight",
    "booster",
    "spacecraft",
    "satellite",
    "cislunar",
    "reusable",
    "isro",
    "cnsa",
    "nasa",
    "esa",
    "jaxa",
];

const TEMP_CONTEXT_CUES: &[&str] = &[
    "warming",
    "temperature",
    "anomaly",
    "climate",
    "heatwave",
    "celsius",
    "preindustrial",
    "arctic",
    "ocean",
];

const COST_REDUCTION_CUES: &[&str] = &[
    "lower", "lowers", "lowered", "cut", "cuts", "slash", "slashes", "drop", "drops", "reduce",
    "reduces", "reduced", "cheaper", "down to", "falls to",
];

/// Pure integer concave saturation: `floor(16_384 * x / (x + half_scale))` in `0..=16_384`.
#[inline]
fn hill_q14(x: u64, half_scale: u64) -> i16 {
    if x == 0 {
        return 0;
    }
    let hs = half_scale.max(1) as u128;
    let xu = x as u128;
    let num = xu.saturating_mul(Q14_ONE as u128);
    let den = xu.saturating_add(hs);
    ((num / den).min(Q14_ONE as u128)) as i16
}

/// Logarithmic severity for large positive counts (people, MW, USD):
/// maps `10^min_dec..10^max_dec` smoothly into `2_048..16_384` using `log2_u64_q14`.
fn log_decade_q14(val: u64, base_val: u64, span_decades_q14: i32) -> i16 {
    if val == 0 {
        return 0;
    }
    let l_val = log2_u64_q14(val.max(1));
    let l_base = log2_u64_q14(base_val.max(1));
    let diff = (l_val - l_base).max(0) as i64;
    // 1 decade = log2(10) ~ 3.32193 -> 54_426 in Q14.
    let denom = ((span_decades_q14 as i64) * 54_426) >> 14;
    if denom <= 0 {
        return Q14_ONE_I16;
    }
    let scaled = 2_458 + ((diff * (Q14_ONE as i64 - 2_458)) / denom);
    scaled.clamp(1_024, Q14_ONE as i64) as i16
}

/// Parses an integer or decimal numeric prefix into `(value_milli, consumed_bytes, had_currency)`.
fn parse_numeric_prefix(tok: &str) -> Option<(i64, usize, Option<char>)> {
    let bytes = tok.as_bytes();
    let mut i = 0usize;
    let mut sign = 1i64;
    let mut currency = None;

    // Optional leading sign / currency symbol (e.g. "-$4.5", "+1.8", "€85", "£12", "¥5").
    while i < bytes.len() {
        let ch = tok[i..].chars().next()?;
        match ch {
            '+' => {
                sign = 1;
                i += 1;
            }
            '-' | '−' => {
                sign = -1;
                i += ch.len_utf8();
            }
            '$' | '€' | '£' | '¥' => {
                currency = Some(ch);
                i += ch.len_utf8();
            }
            '(' | '[' => {
                i += 1;
            }
            _ => break,
        }
    }

    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
        return None;
    }

    let mut int_part: i64 = 0;
    let mut digits = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            int_part = int_part
                .saturating_mul(10)
                .saturating_add((b - b'0') as i64);
            digits += 1;
            i += 1;
        } else if b == b',' && i + 3 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            i += 1;
        } else {
            break;
        }
    }
    if digits == 0 {
        return None;
    }

    let mut frac_milli: i64 = 0;
    if i < bytes.len() && bytes[i] == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
        i += 1;
        let mut scale = 100i64;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            if scale > 0 {
                frac_milli += ((bytes[i] - b'0') as i64) * scale;
                scale /= 10;
            }
            i += 1;
        }
    }

    let mag = int_part.saturating_mul(1_000).saturating_add(frac_milli);
    Some((mag.saturating_mul(sign), i, currency))
}

/// Checks if a scale suffix/word multiplies the number (`k`, `m`/`million`, `b`/`billion`, `t`/`trillion`).
fn parse_scale_word(w: &str) -> Option<i64> {
    match w {
        "k" | "thousand" | "thousands" => Some(1_000),
        "m" | "mn" | "mln" | "million" | "millions" => Some(1_000_000),
        "b" | "bn" | "bln" | "billion" | "billions" => Some(1_000_000_000),
        "t" | "tn" | "trillion" | "trillions" => Some(1_000_000_000_000),
        _ => None,
    }
}

/// Strips trailing punctuation from a token slice for unit matching.
fn trim_unit_word(s: &str) -> String {
    s.trim_matches(|c: char| !c.is_alphanumeric() && c != '%' && c != '/' && c != '°')
        .to_ascii_lowercase()
}

fn local_polarity(
    folded_clause: &str,
    unit: QuantUnit,
    value_milli: i64,
    observable_sign: i8,
) -> i8 {
    // 1. Intrinsically signed physical units (human casualties, climate delta, orbital C_LEO).
    if matches!(
        unit,
        QuantUnit::HumanCount | QuantUnit::TempCelsiusDelta | QuantUnit::SeismicMagnitude
    ) {
        return if value_milli >= 0 { 1 } else { -1 };
    }
    if unit == QuantUnit::UsdPerKgLeo {
        let lower_cost = COST_REDUCTION_CUES
            .iter()
            .any(|&c| contains_phrase_boundary(folded_clause, c));
        if lower_cost || value_milli <= 500_000 {
            return -1;
        }
        return 1;
    }

    // 2. Irreversible acute hazards vs explicit de-escalation / relief buffers.
    let acute_hits = ACUTE_HAZARD_CUES
        .iter()
        .filter(|&&c| contains_phrase_boundary(folded_clause, c))
        .count();
    let relief_hits = RELIEF_BUFFER_CUES
        .iter()
        .filter(|&&c| contains_phrase_boundary(folded_clause, c))
        .count();
    if acute_hits > relief_hits {
        return 1;
    }
    if relief_hits > acute_hits {
        return -1;
    }

    // 3. Continuous state-variable signed derivative: sign(dS) = sign(dS/dx) * sign(dx).
    let up_hits = DELTA_UP_VERBS
        .iter()
        .filter(|&&c| contains_phrase_boundary(folded_clause, c))
        .count();
    let down_clause = crate::ontology::taxonomy::strip_phrase_boundary(
        &crate::ontology::taxonomy::strip_phrase_boundary(folded_clause, "cut-off"),
        "cut off",
    );
    let down_hits = DELTA_DOWN_VERBS
        .iter()
        .filter(|&&c| contains_phrase_boundary(&down_clause, c))
        .count();
    let delta_sign: i8 = if up_hits > down_hits {
        1
    } else if down_hits > up_hits || (up_hits == 0 && value_milli < 0) {
        -1
    } else {
        0
    };

    let level_stress_hits = LEVEL_STRESS_CUES
        .iter()
        .filter(|&&c| contains_phrase_boundary(folded_clause, c))
        .count();
    let ds_dx: i8 = if observable_sign != 0 {
        observable_sign.signum()
    } else if matches!(
        unit,
        QuantUnit::UsdPerBarrel | QuantUnit::PricePerMwh | QuantUnit::PricePerMmbtu
    ) || level_stress_hits > 0
    {
        1
    } else {
        0
    };

    if ds_dx != 0 && delta_sign != 0 {
        ds_dx * delta_sign
    } else if level_stress_hits > 0 {
        1
    } else {
        // Law 1: never fabricate stress polarity when observable sensitivity dS/dx is unknown.
        0
    }
}

fn calibrate_severity(
    unit: QuantUnit,
    value_milli: i64,
    is_fatal_human: bool,
) -> (i16, Option<FieldId>) {
    let abs_m = value_milli.unsigned_abs();
    let abs_whole = abs_m / 1_000;
    match unit {
        QuantUnit::Percent => {
            // 1% -> 2,340; 6% -> 8,192; 25% -> 13,212.
            (hill_q14(abs_m, 6_000), None)
        }
        QuantUnit::BasisPoints => {
            // 25bps -> 3,276; 100bps -> 8,192; 300bps -> 12,288.
            (hill_q14(abs_m, 100_000), Some(FieldId::EconomyMonetary))
        }
        QuantUnit::UsdPerBarrel => {
            // Calibrated around equilibrium ~$70/bbl; above $70/bbl stress rises steeply.
            let excess = abs_whole.saturating_sub(65);
            let sev = if excess == 0 {
                2_048
            } else {
                2_048 + ((hill_q14(excess, 45) as i32 * 14_336) >> 14)
            };
            (sev.clamp(0, Q14_ONE) as i16, Some(FieldId::EnergyMaterials))
        }
        QuantUnit::PricePerMwh => {
            // Wholesale power: $50/MWh calm, $120/MWh high, $300+/MWh crisis.
            let excess = abs_whole.saturating_sub(40);
            let sev = 2_048 + ((hill_q14(excess, 90) as i32 * 14_336) >> 14);
            (sev.clamp(0, Q14_ONE) as i16, Some(FieldId::EnergyMaterials))
        }
        QuantUnit::PricePerMmbtu => {
            // LNG / gas: $4/MMBtu calm, $15/MMBtu high, $35+/MMBtu acute.
            let excess = abs_m.saturating_sub(4_000);
            let sev = 2_048 + ((hill_q14(excess, 12_000) as i32 * 14_336) >> 14);
            (sev.clamp(0, Q14_ONE) as i16, Some(FieldId::EnergyMaterials))
        }
        QuantUnit::UsdPerKgLeo => {
            // Wright's Law C_LEO milestones: $1,500/kg baseline -> $100/kg transformative threshold.
            // Lower $/kg produces a stronger positive civilization-capability signal magnitude.
            let sev = if abs_whole <= 100 {
                14_746
            } else if abs_whole <= 300 {
                11_469
            } else if abs_whole <= 1_000 {
                8_192
            } else {
                4_915
            };
            (sev, Some(FieldId::AiSpace))
        }
        QuantUnit::PowerMegawatts => {
            // 10 MW -> ~2,458; 1,000 MW (1 GW) -> ~8,192; 100 GW -> ~13,926.
            (
                log_decade_q14(abs_whole.max(1), 10, 5 * Q14_ONE),
                Some(FieldId::EnergyMaterials),
            )
        }
        QuantUnit::EnergyTwh => {
            // 1 TWh -> ~4,915; 10 TWh -> ~8,192; 100+ TWh -> ~12,288+.
            (
                log_decade_q14(abs_m.max(1), 500, 4 * Q14_ONE),
                Some(FieldId::EnergyMaterials),
            )
        }
        QuantUnit::MassTonnes => {
            // 1,000 t -> ~4,915; 1 Mt -> ~9,830; 50 Mt -> ~13,926.
            (log_decade_q14(abs_whole.max(1), 100, 7 * Q14_ONE), None)
        }
        QuantUnit::OilBpd => {
            // 100k bpd -> ~5,734; 1M bpd -> ~9,830; 10M bpd -> ~13,926.
            (
                log_decade_q14(abs_whole.max(1), 10_000, 4 * Q14_ONE),
                Some(FieldId::EnergyMaterials),
            )
        }
        QuantUnit::TempCelsiusDelta => {
            // +1.5°C -> 8,192; +2.0°C -> 9,362; +3.0°C -> 10,922.
            (hill_q14(abs_m, 1_500), Some(FieldId::ClimateWaterFood))
        }
        QuantUnit::SeismicMagnitude => {
            // Civilizational Gutenberg-Richter Mw above M5.5:
            // routine M <= 5.5 -> 0; M6.0 -> ~2,730 (17%); M6.8 -> ~5,605 (34%); M7.4 -> ~7,075 (43%).
            let excess = abs_m.saturating_sub(5_500);
            (hill_q14(excess, 2_500), Some(FieldId::ClimateWaterFood))
        }
        QuantUnit::HumanCount => {
            // Civilizational macro-scale demographic threshold (base = 500 effective persons, 5 decades):
            // local episodic tragedies (<= 100 dead) -> 0%; 500 casualties -> ~14%;
            // 250k displaced -> ~54%; 1.5M displaced -> ~70%; 10M+ -> ~86%.
            let eff = if is_fatal_human {
                abs_whole.saturating_mul(5)
            } else {
                abs_whole
            };
            if eff <= 500 {
                (0, None)
            } else {
                (log_decade_q14(eff, 500, 5 * Q14_ONE), None)
            }
        }
        QuantUnit::CurrencyUsd => {
            // $10M -> ~4,096; $1B -> ~8,192; $100B -> ~12,288; $1T -> ~14,746.
            (
                log_decade_q14(abs_whole.max(1), 1_000_000, 7 * Q14_ONE),
                Some(FieldId::EconomyMonetary),
            )
        }
    }
}

/// Extracts all physical, economic, demographic, and orbital quantities from `raw`
/// using strictly pure-integer `i64` / `Q1.14` arithmetic (zero floats, zero geo bias).
pub fn extract_quantities(raw: &str) -> QuantReport {
    extract_quantities_with_observable_sign(raw, 0)
}

/// Extracts quantitative measurements with an explicit observable stress-sensitivity sign
/// `observable_sign = sign(dS/dx)` in `{-1, 0, +1}` (from canonical `MacroVarSpec::is_damper_or_buffer`).
pub fn extract_quantities_with_observable_sign(raw: &str, observable_sign: i8) -> QuantReport {
    let cleaned = clean_clause(raw);
    if cleaned.is_empty() {
        return QuantReport::empty();
    }
    let folded = normalize_folded(&cleaned);
    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    if tokens.is_empty() {
        return QuantReport::empty();
    }

    let leo_ctx = LEO_CONTEXT_CUES
        .iter()
        .any(|&c| contains_phrase_boundary(&folded, c));
    let temp_ctx = TEMP_CONTEXT_CUES
        .iter()
        .any(|&c| contains_phrase_boundary(&folded, c));
    let official_green_bg = contains_phrase_boundary(&folded, "green earthquake")
        || contains_phrase_boundary(&folded, "green flood")
        || contains_phrase_boundary(&folded, "green forest fire")
        || contains_phrase_boundary(&folded, "green normal");
    let seismic_ctx = !official_green_bg
        && (contains_phrase_boundary(&folded, "earthquake")
            || contains_phrase_boundary(&folded, "seismic")
            || contains_phrase_boundary(&folded, "quake")
            || contains_phrase_boundary(&folded, "aftershock"));

    let mut measurements = Vec::new();
    let mut c_leo_usd_per_kg: Option<u32> = None;

    let mut idx = 0usize;
    while idx < tokens.len() {
        let tok = tokens[idx];
        let prev_unit_tok = if idx > 0 {
            trim_unit_word(tokens[idx - 1])
        } else {
            String::new()
        };

        // 0. Physical seismic moment magnitude prefix ("M5.20", "Mw6.8") under seismic context.
        if seismic_ctx {
            let trimmed_tok = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '.');
            let mag_rest = trimmed_tok
                .strip_prefix("Mw")
                .or_else(|| trimmed_tok.strip_prefix("mw"))
                .or_else(|| trimmed_tok.strip_prefix('M'))
                .or_else(|| trimmed_tok.strip_prefix('m'));
            if let Some(rest) = mag_rest {
                if let Some((mag_milli, c_len, None)) = parse_numeric_prefix(rest) {
                    if c_len == rest.len() && (3_000..=10_000).contains(&mag_milli) {
                        let (severity_q14, unit_field_hint) =
                            calibrate_severity(QuantUnit::SeismicMagnitude, mag_milli, false);
                        let polarity = local_polarity(
                            &folded,
                            QuantUnit::SeismicMagnitude,
                            mag_milli,
                            observable_sign,
                        );
                        measurements.push(QuantMeasurement {
                            unit: QuantUnit::SeismicMagnitude,
                            value_milli: mag_milli,
                            polarity,
                            severity_q14,
                            unit_field_hint,
                        });
                        idx += 1;
                        continue;
                    }
                }
            }
        }

        let Some((mut val_milli, consumed, currency)) = parse_numeric_prefix(tok) else {
            idx += 1;
            continue;
        };

        let tail_raw = &tok[consumed..];
        let tail = trim_unit_word(tail_raw);

        // 0b. GDACS / bulletin form "(Magnitude 7.4M, ...)" before 'm' is scaled as million.
        if seismic_ctx
            && currency.is_none()
            && prev_unit_tok == "magnitude"
            && (tail.is_empty() || tail == "m")
            && (3_000..=10_000).contains(&val_milli)
        {
            let (severity_q14, unit_field_hint) =
                calibrate_severity(QuantUnit::SeismicMagnitude, val_milli, false);
            let polarity = local_polarity(
                &folded,
                QuantUnit::SeismicMagnitude,
                val_milli,
                observable_sign,
            );
            measurements.push(QuantMeasurement {
                unit: QuantUnit::SeismicMagnitude,
                value_milli: val_milli,
                polarity,
                severity_q14,
                unit_field_hint,
            });
            idx += 1;
            continue;
        }
        let next1 = tokens
            .get(idx + 1)
            .map(|s| trim_unit_word(s))
            .unwrap_or_default();
        let next2 = tokens
            .get(idx + 2)
            .map(|s| trim_unit_word(s))
            .unwrap_or_default();
        let next3 = tokens
            .get(idx + 3)
            .map(|s| trim_unit_word(s))
            .unwrap_or_default();

        // Apply inline scale suffix (e.g. "$50B", "2.5M", "100k") or next-word scale ("2.3 million").
        let mut unit_word = tail.as_str();
        let mut after_scale_next1 = next1.as_str();
        let mut after_scale_next2 = next2.as_str();
        let mut advance = 1usize;

        if let Some(mult) = parse_scale_word(&tail) {
            val_milli = val_milli.saturating_mul(mult);
            unit_word = "";
        } else if tail.is_empty() {
            if let Some(mult) = parse_scale_word(&next1) {
                val_milli = val_milli.saturating_mul(mult);
                after_scale_next1 = next2.as_str();
                after_scale_next2 = next3.as_str();
                advance = 2;
            }
        }

        // Match explicit unit from attached tail or following 1..3 tokens.
        let mut matched: Option<(QuantUnit, i64, bool)> = None;

        // 1. Percent
        if unit_word == "%"
            || unit_word == "pct"
            || (unit_word.is_empty()
                && matches!(after_scale_next1, "%" | "percent" | "pct" | "percentage"))
        {
            matched = Some((QuantUnit::Percent, val_milli, false));
        }
        // 2. Basis points
        else if matches!(unit_word, "bps" | "bp")
            || (unit_word.is_empty()
                && (matches!(after_scale_next1, "bps" | "bp")
                    || (after_scale_next1 == "basis"
                        && matches!(after_scale_next2, "point" | "points"))))
        {
            matched = Some((QuantUnit::BasisPoints, val_milli, false));
        }
        // 3. $/kg to LEO (Eq. 26 C_LEO)
        else if (unit_word == "/kg" || (after_scale_next1 == "per" && after_scale_next2 == "kg"))
            && (currency.is_some() || leo_ctx)
            && leo_ctx
        {
            let usd = (val_milli.unsigned_abs() / 1_000).min(u32::MAX as u64) as u32;
            if usd > 0 {
                c_leo_usd_per_kg = Some(usd);
                matched = Some((QuantUnit::UsdPerKgLeo, val_milli, false));
            }
        }
        // 4. $/bbl crude oil
        else if matches!(unit_word, "/bbl" | "bbl" | "/barrel")
            || (after_scale_next1 == "per" && matches!(after_scale_next2, "barrel" | "bbl"))
            || (after_scale_next1 == "a" && after_scale_next2 == "barrel")
        {
            matched = Some((QuantUnit::UsdPerBarrel, val_milli, false));
        }
        // 5. $/MWh wholesale power
        else if matches!(unit_word, "/mwh")
            || (after_scale_next1 == "per" && after_scale_next2 == "mwh")
        {
            matched = Some((QuantUnit::PricePerMwh, val_milli, false));
        }
        // 6. $/MMBtu LNG / gas
        else if matches!(unit_word, "/mmbtu")
            || (after_scale_next1 == "per" && after_scale_next2 == "mmbtu")
        {
            matched = Some((QuantUnit::PricePerMmbtu, val_milli, false));
        }
        // 7. Temperature anomaly °C
        else if (unit_word == "°c"
            || (unit_word == "c"
                && temp_ctx
                && (tail_raw.contains('°')
                    || tok.starts_with('+')
                    || tok.starts_with('-')
                    || tok.contains('.'))))
            || (unit_word.is_empty()
                && (matches!(after_scale_next1, "°c" | "celsius")
                    || (after_scale_next1 == "c" && temp_ctx)
                    || (after_scale_next1 == "degrees" && after_scale_next2 == "celsius")))
        {
            // Guard against mistaking bare years like "2026" for temperature.
            if val_milli.unsigned_abs() <= 100_000 {
                matched = Some((QuantUnit::TempCelsiusDelta, val_milli, false));
            }
        }
        // 8. Electrical power (MW / GW / TW)
        else if matches!(unit_word, "mw" | "gw" | "tw")
            || (unit_word.is_empty()
                && matches!(
                    after_scale_next1,
                    "mw" | "megawatt"
                        | "megawatts"
                        | "gw"
                        | "gigawatt"
                        | "gigawatts"
                        | "tw"
                        | "terawatt"
                        | "terawatts"
                ))
        {
            let u = if !unit_word.is_empty() {
                unit_word
            } else {
                after_scale_next1
            };
            let mw_milli = match u {
                "gw" | "gigawatt" | "gigawatts" => val_milli.saturating_mul(1_000),
                "tw" | "terawatt" | "terawatts" => val_milli.saturating_mul(1_000_000),
                _ => val_milli,
            };
            matched = Some((QuantUnit::PowerMegawatts, mw_milli, false));
        }
        // 9. Electrical energy (GWh / TWh)
        else if matches!(unit_word, "twh" | "gwh")
            || (unit_word.is_empty() && matches!(after_scale_next1, "twh" | "gwh"))
        {
            let u = if !unit_word.is_empty() {
                unit_word
            } else {
                after_scale_next1
            };
            let twh_milli = if u == "gwh" {
                val_milli / 1_000
            } else {
                val_milli
            };
            matched = Some((QuantUnit::EnergyTwh, twh_milli, false));
        }
        // 10. Oil flow (bpd / mbpd / barrels per day)
        else if matches!(unit_word, "bpd" | "mbpd")
            || (unit_word.is_empty()
                && (matches!(after_scale_next1, "bpd" | "mbpd")
                    || (after_scale_next1 == "barrels" && after_scale_next2 == "per")))
        {
            let u = if !unit_word.is_empty() {
                unit_word
            } else {
                after_scale_next1
            };
            let bpd_milli = if u == "mbpd" {
                val_milli.saturating_mul(1_000_000)
            } else {
                val_milli
            };
            matched = Some((QuantUnit::OilBpd, bpd_milli, false));
        }
        // 11. Commodity mass (kt / Mt / tonnes / tons)
        else if matches!(unit_word, "mt" | "kt")
            || (unit_word.is_empty()
                && matches!(
                    after_scale_next1,
                    "mt" | "kt" | "tonnes" | "tonne" | "tons" | "metric"
                ))
        {
            let u = if !unit_word.is_empty() {
                unit_word
            } else {
                after_scale_next1
            };
            let t_milli = match u {
                "mt" => val_milli.saturating_mul(1_000_000),
                "kt" => val_milli.saturating_mul(1_000),
                _ => val_milli,
            };
            matched = Some((QuantUnit::MassTonnes, t_milli, false));
        }
        // 12. Human casualties / displacement / infections (zero geographic bias)
        else if unit_word.is_empty()
            && matches!(
                after_scale_next1,
                "killed"
                    | "dead"
                    | "deaths"
                    | "casualties"
                    | "fatalities"
                    | "wounded"
                    | "injured"
                    | "displaced"
                    | "refugees"
                    | "evacuated"
                    | "infected"
                    | "hospitalized"
                    | "cases"
                    | "people"
                    | "civilians"
                    | "residents"
                    | "soldiers"
            )
        {
            let prev_word = if idx > 0 {
                trim_unit_word(tokens[idx - 1])
            } else {
                String::new()
            };
            let fatal = matches!(
                after_scale_next1,
                "killed" | "dead" | "deaths" | "casualties" | "fatalities"
            ) || matches!(prev_word.as_str(), "killed" | "killing" | "dead");
            let human_ctx = !matches!(after_scale_next1, "people" | "residents")
                || matches!(
                    prev_word.as_str(),
                    "displaces"
                        | "displaced"
                        | "killing"
                        | "killed"
                        | "evacuated"
                        | "leaves"
                        | "affects"
                        | "affected"
                )
                || matches!(
                    after_scale_next2,
                    "displaced" | "killed" | "evacuated" | "without" | "homeless" | "fled"
                );
            if human_ctx && val_milli > 0 {
                matched = Some((QuantUnit::HumanCount, val_milli, fatal));
            }
        }
        // 13. Explicit currency macro amounts ($50B, €12 billion, $400 million)
        else if currency.is_some() && val_milli.unsigned_abs() >= 1_000_000_000 {
            // Only macro amounts >= $1M (1_000_000 * 1_000 milli) trigger CurrencyUsd
            matched = Some((QuantUnit::CurrencyUsd, val_milli, false));
        }

        if let Some((unit, norm_milli, is_fatal)) = matched {
            let (severity_q14, unit_field_hint) = calibrate_severity(unit, norm_milli, is_fatal);
            let polarity = local_polarity(&folded, unit, norm_milli, observable_sign);
            measurements.push(QuantMeasurement {
                unit,
                value_milli: norm_milli,
                polarity,
                severity_q14,
                unit_field_hint,
            });
        }

        idx += advance;
    }

    if measurements.is_empty() {
        return QuantReport::empty();
    }

    let mut max_sev = 0i16;
    let mut signed_sum = 0i64;
    for m in &measurements {
        if m.severity_q14 > max_sev {
            max_sev = m.severity_q14;
        }
        signed_sum += (m.severity_q14 as i64) * (m.polarity as i64);
    }
    let avg_signed = signed_sum / (measurements.len() as i64);
    let signed_shock_q14 = avg_signed.clamp(-(Q14_ONE as i64), Q14_ONE as i64) as i16;

    QuantReport {
        measurements,
        max_severity_q14: max_sev,
        signed_shock_q14,
        c_leo_usd_per_kg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percent_bps_energy_and_macro_currency() {
        let r1 = extract_quantities(
            "RBI hikes policy interest rate by 75 bps as core CPI inflation surges 6.25%",
        );
        assert_eq!(r1.measurements.len(), 2);
        assert_eq!(r1.measurements[0].unit, QuantUnit::BasisPoints);
        assert_eq!(r1.measurements[0].value_milli, 75_000);
        assert_eq!(r1.measurements[1].unit, QuantUnit::Percent);
        assert_eq!(r1.measurements[1].value_milli, 6_250);
        assert!(r1.max_severity_q14 >= 8_000);
        assert!(r1.signed_shock_q14 > 0);

        let r2 = extract_quantities(
            "Crude oil jumps to $118.50/bbl while LNG spikes to $16.5/MMBtu and 4.5 GW blackout hits grid",
        );
        assert_eq!(r2.measurements.len(), 3);
        assert_eq!(r2.measurements[0].unit, QuantUnit::UsdPerBarrel);
        assert_eq!(r2.measurements[0].value_milli, 118_500);
        assert_eq!(r2.measurements[1].unit, QuantUnit::PricePerMmbtu);
        assert_eq!(r2.measurements[1].value_milli, 16_500);
        assert_eq!(r2.measurements[2].unit, QuantUnit::PowerMegawatts);
        assert_eq!(r2.measurements[2].value_milli, 4_500_000); // 4,500 MW in milli-MW

        let r3 = extract_quantities("IMF approves $12.5 billion emergency bailout package");
        assert_eq!(r3.measurements.len(), 1);
        assert_eq!(r3.measurements[0].unit, QuantUnit::CurrencyUsd);
        assert_eq!(r3.measurements[0].value_milli, 12_500_000_000_000);
    }

    #[test]
    fn test_c_leo_orbital_cost_and_relief_polarity() {
        let r = extract_quantities(
            "ISRO reusable orbital rocket launch cuts LEO satellite payload cost to $150/kg",
        );
        assert_eq!(r.c_leo_usd_per_kg, Some(150));
        assert_eq!(r.measurements.len(), 1);
        assert_eq!(r.measurements[0].unit, QuantUnit::UsdPerKgLeo);
        assert_eq!(
            r.measurements[0].polarity, -1,
            "lower C_LEO is positive capability buffer"
        );
        assert!(r.signed_shock_q14 < 0);

        let r2 = extract_quantities(
            "Commercial heavy-lift booster drops payload launch cost to $80 per kg in low Earth orbit",
        );
        assert_eq!(r2.c_leo_usd_per_kg, Some(80));
        assert!(r2.max_severity_q14 > r.max_severity_q14);
    }

    #[test]
    fn test_zero_geo_bias_and_monotonic_human_climate_scaling() {
        // Bit-identical quantitative parsing regardless of country mentioned.
        let sudan = extract_quantities(
            "Flood displaces 250,000 people and destroys 1.4 Mt of wheat in Sudan",
        );
        let germany = extract_quantities(
            "Flood displaces 250,000 people and destroys 1.4 Mt of wheat in Germany",
        );
        let japan = extract_quantities(
            "Flood displaces 250,000 people and destroys 1.4 Mt of wheat in Japan",
        );
        assert_eq!(sudan, germany);
        assert_eq!(germany, japan);
        assert_eq!(sudan.measurements.len(), 2);

        // Monotonic severity scaling for human counts & climate anomaly.
        let small = extract_quantities("Border skirmish leaves 20 casualties");
        let medium = extract_quantities("Artillery barrage leaves 500 casualties");
        let large = extract_quantities("Civil war displaces 2.3 million refugees");
        assert!(small.max_severity_q14 < medium.max_severity_q14);
        assert!(medium.max_severity_q14 < large.max_severity_q14);

        let t1 = extract_quantities("Global temperature warming anomaly reaches +1.5°C");
        let t2 = extract_quantities("Global temperature warming anomaly reaches +2.4°C");
        assert_eq!(t1.measurements[0].unit, QuantUnit::TempCelsiusDelta);
        assert_eq!(t1.measurements[0].value_milli, 1_500);
        assert!(t2.max_severity_q14 > t1.max_severity_q14);
    }

    #[test]
    fn test_rejects_bare_years_codes_and_survives_overflow_torture() {
        let bare = extract_quantities("In 2026 G20 and Q3 report notes H5N1 and F-16 patrols");
        assert!(
            bare.measurements.is_empty(),
            "bare years/codes falsely parsed: {bare:?}"
        );

        let giant = extract_quantities(
            "Extreme test $999999999 trillion deficit and 999999999999% hyperinflation",
        );
        assert!(!giant.measurements.is_empty());
        assert!(giant.max_severity_q14 <= Q14_ONE_I16);
        assert!(giant.signed_shock_q14.abs() <= Q14_ONE_I16);
    }

    #[test]
    fn test_signed_derivative_polarity_and_positive_growth_neutrality() {
        // Unknown observable with bare upward verb -> Law-1 neutral (0), never fabricated crimson (+1).
        let gst = extract_quantities("Centre GST collections jump 27% in fiscal year");
        assert_eq!(gst.measurements.len(), 1);
        assert_eq!(gst.measurements[0].polarity, 0);
        assert_eq!(gst.signed_shock_q14, 0);
        assert_eq!(gst.dominant_unit_field(), None);

        // Homeostatic buffer/capacity observable (dS/dx = -1): jump -> relief (-1), plunge -> stress (+1).
        let cap_up =
            extract_quantities_with_observable_sign("Renewable grid capacity jumps 25%", -1);
        assert_eq!(cap_up.measurements[0].polarity, -1);
        assert!(cap_up.signed_shock_q14 < 0);

        let harvest_down = extract_quantities_with_observable_sign("Grain reserves plunge 25%", -1);
        assert_eq!(harvest_down.measurements[0].polarity, 1);
        assert!(harvest_down.signed_shock_q14 > 0);

        // Stress-level observable (dS/dx = +1): drop -> relief (-1), surge -> stress (+1).
        let infl_down = extract_quantities_with_observable_sign("Core CPI inflation drops 2.1%", 1);
        assert_eq!(infl_down.measurements[0].polarity, -1);
        assert!(infl_down.signed_shock_q14 < 0);

        // Irreversible acute hazard overrides downward verb ("blackout cuts").
        let blackout = extract_quantities_with_observable_sign(
            "Grid blackout cuts transmission supply by 40%",
            1,
        );
        assert_eq!(blackout.measurements[0].polarity, 1);
        assert!(blackout.signed_shock_q14 > 0);
    }

    #[test]
    fn test_celsius_rocket_designation_guard_and_seismic_magnitude() {
        // Rocket designation "6C" must never parse as +6°C global warming.
        let rocket = extract_quantities(
            "Global orbital launch telemetry mission Long March 6C | 4 satellites status Success spaceflight LEO cadence",
        );
        assert!(
            rocket.measurements.is_empty(),
            "Long March 6C falsely parsed as quantity: {rocket:?}"
        );

        // Space-separated JMA Celsius anomaly must parse cleanly onto ClimateWaterFood.
        let jma =
            extract_quantities("JMA global surface temperature climate anomaly +0.78 C (2026-10)");
        assert_eq!(jma.measurements.len(), 1);
        assert_eq!(jma.measurements[0].unit, QuantUnit::TempCelsiusDelta);
        assert_eq!(jma.measurements[0].value_milli, 780);
        assert_eq!(jma.dominant_unit_field(), Some(FieldId::ClimateWaterFood));

        // Official GDACS "Green earthquake" certified zero-impact background emits no seismic crisis shock.
        let gdacs_green = extract_quantities(
            "Green earthquake (Magnitude 5.7M, Depth:18km) in Rat Islands 03/12/2026",
        );
        assert!(
            gdacs_green.measurements.is_empty(),
            "GDACS Green background quake must not emit crisis shock: {gdacs_green:?}"
        );

        // Significant non-Green USGS M6.80 & GDACS Orange M7.4M scale monotonically on CLM.
        let usgs = extract_quantities(
            "Seismic earthquake magnitude M6.80 infrastructure shock near coastal fault",
        );
        assert_eq!(usgs.measurements.len(), 1);
        assert_eq!(usgs.measurements[0].unit, QuantUnit::SeismicMagnitude);
        assert_eq!(usgs.measurements[0].value_milli, 6_800);
        assert!(usgs.max_severity_q14 >= 4_500);
        assert_eq!(usgs.dominant_unit_field(), Some(FieldId::ClimateWaterFood));

        let gdacs_orange = extract_quantities(
            "Orange earthquake (Magnitude 7.4M, Depth:10km) affecting populated basin",
        );
        assert_eq!(gdacs_orange.measurements.len(), 1);
        assert_eq!(
            gdacs_orange.measurements[0].unit,
            QuantUnit::SeismicMagnitude
        );
        assert!(gdacs_orange.max_severity_q14 > usgs.max_severity_q14);

        // Sub-civilizational local tragedy (100 dead) stays 0% shock vs 1.5M displaced crisis (>= 60%).
        let boat =
            extract_quantities("West Africa sea tragedy believed to leave more than 100 dead");
        assert_eq!(boat.max_severity_q14, 0);
        let haiti = extract_quantities(
            "Record 1.5 million displaced in Haiti, UN migration agency reports",
        );
        assert!(haiti.max_severity_q14 >= 10_000);

        // Monetary relief "$7.4M" near "earthquake" must remain CurrencyUsd, not SeismicMagnitude.
        let aid = extract_quantities("Emergency $7.4M earthquake recovery grant approved");
        assert_eq!(aid.measurements.len(), 1);
        assert_eq!(aid.measurements[0].unit, QuantUnit::CurrencyUsd);
    }

    #[test]
    fn bond_auction_cutoff_yield_stays_law1_neutral() {
        let r = extract_quantities_with_observable_sign(
            "Government Stock - Auction Results: Cut-off 7.06% GS 2041 Implicit Yield at cut-off 7.5394%",
            -1,
        );
        assert_eq!(
            r.signed_shock_q14, 0,
            "threshold noun phrase 'cut-off' must never fire DELTA_DOWN_VERBS 'cut'"
        );
    }
}
