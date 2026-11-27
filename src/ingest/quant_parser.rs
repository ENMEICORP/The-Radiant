//! Zero-Geo-Bias Pure-Integer Quantitative Magnitude Extractor (`Q1.14` / `i64`)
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
}

const STRESS_CUES: &[&str] = &[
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
    "plunge",
    "plunges",
    "plunged",
    "slump",
    "slumps",
    "collapse",
    "collapses",
    "slash",
    "slashes",
    "slashed",
    "cut",
    "cuts",
    "shortage",
    "deficit",
    "outage",
    "blackout",
    "drop",
    "drops",
    "dropped",
    "fall",
    "falls",
    "fell",
    "default",
    "defaults",
    "inflation",
    "devaluation",
    "drought",
    "famine",
    "flood",
    "warming",
    "anomaly",
    "above",
    "hike",
    "hikes",
    "tighten",
    "tightens",
    "widen",
    "widens",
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
];

const RELIEF_CUES: &[&str] = &[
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
    "threshold",
    "global",
    "surface",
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

fn local_polarity(folded_clause: &str, unit: QuantUnit, value_milli: i64) -> i8 {
    // Human casualties / displacement are always acute stress (+1).
    if matches!(unit, QuantUnit::HumanCount | QuantUnit::TempCelsiusDelta) {
        return if value_milli >= 0 { 1 } else { -1 };
    }
    // Orbital launch cost C_LEO: cost reduction is a positive civilizational buffer (-1 stress).
    if unit == QuantUnit::UsdPerKgLeo {
        let lower_cost = COST_REDUCTION_CUES
            .iter()
            .any(|&c| contains_phrase_boundary(folded_clause, c));
        if lower_cost || value_milli <= 500_000 {
            return -1;
        }
        return 1;
    }

    let stress_hits = STRESS_CUES
        .iter()
        .filter(|&&c| contains_phrase_boundary(folded_clause, c))
        .count();
    let relief_hits = RELIEF_CUES
        .iter()
        .filter(|&&c| contains_phrase_boundary(folded_clause, c))
        .count();

    if stress_hits > relief_hits {
        1
    } else if relief_hits > stress_hits {
        -1
    } else if value_milli < 0 {
        1
    } else if stress_hits > 0 {
        1
    } else {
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
        QuantUnit::HumanCount => {
            // Fatalities/casualties weighted 10x per capita relative to displacement/evacuation.
            let eff = if is_fatal_human {
                abs_whole.saturating_mul(10)
            } else {
                abs_whole
            };
            (log_decade_q14(eff.max(1), 10, 6 * Q14_ONE), None)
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

    let mut measurements = Vec::new();
    let mut c_leo_usd_per_kg: Option<u32> = None;

    let mut idx = 0usize;
    while idx < tokens.len() {
        let tok = tokens[idx];
        let Some((mut val_milli, consumed, currency)) = parse_numeric_prefix(tok) else {
            idx += 1;
            continue;
        };

        let tail_raw = &tok[consumed..];
        let tail = trim_unit_word(tail_raw);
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
        else if matches!(unit_word, "°c" | "c") && (tail_raw.contains('°') || temp_ctx)
            || (unit_word.is_empty()
                && (matches!(after_scale_next1, "°c" | "celsius")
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
            let polarity = local_polarity(&folded, unit, norm_milli);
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
}
