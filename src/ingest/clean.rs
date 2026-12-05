//! THE RADIANT (`0.1.0` — Prime Radiant) — Ingest: Clause Sanitizer, Anti-Noise Shield & Epistemic Density
//!
//! - Pure UTF-8 word-boundary cleaning (`clean_clause`): strips HTML tags/entities, URLs,
//!   wire datelines/prefixes (`BREAKING:`, `REUTERS -`, `UPDATE 2-`), and truncates strictly
//!   on valid UTF-8 word boundaries (Latin, Arabic, Devanagari, Cyrillic, CJK safe).
//! - Ruthless `NoiseShield` (`classify_noise`): blocks sports, celebrity births/weddings,
//!   entertainment, recipes, and clickbait *before* ontology projection, while preserving
//!   real civilizational events via a strict hard-macro override (e.g. war, famine, blackout).
//! - Pure integer `Q1.14` epistemic density vs sensationalism/propaganda scoring for Eq. 18.

use crate::math::fixed::Q14_ONE_I16;
use crate::ontology::taxonomy::{contains_phrase_boundary, normalize_folded};

/// Maximum cleaned clause length in Unicode scalar characters (truncated on word boundary).
pub const MAX_CLAUSE_CHARS: usize = 384;

/// Minimum alphabetic characters required for a clause to carry non-trivial semantic content.
pub const MIN_ALPHA_CHARS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NoiseCategory {
    EmptyOrTrivial,
    Sports,
    CelebrityEntertainment,
    LifestylePromo,
    SelfEchoBoilerplate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseVerdict {
    Pass,
    Reject(NoiseCategory),
}

impl NoiseVerdict {
    #[inline]
    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }
}

/// Pure `Q1.14` epistemic quality assessment for a cleaned clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpistemicDensity {
    /// Factual/informational density in `0..=16_384`.
    pub density_q14: i16,
    /// Sensationalism / propaganda / clickbait intensity in `0..=16_384`.
    pub propaganda_q14: i16,
    /// True if hard propaganda/clickbait heuristics triggered.
    pub flagged_propaganda: bool,
}

const WIRE_PREFIXES: &[&str] = &[
    "breaking news:",
    "breaking:",
    "urgent:",
    "exclusive:",
    "flash:",
    "alert:",
    "live updates:",
    "live:",
    "analysis:",
    "opinion:",
    "editorial:",
    "explainer:",
    "factbox:",
    "reuters -",
    "reuters:",
    "(reuters) -",
    "(reuters)",
    "afp -",
    "afp:",
    "(afp) -",
    "(afp)",
    "ap -",
    "(ap) -",
    "xinhua -",
    "pti -",
];

/// Hard civilizational macro triggers that override sport/celebrity keyword rejection
/// (e.g. "Earthquake collapses stadium", "Nations boycott Olympics after military invasion").
const HARD_MACRO_OVERRIDES: &[&str] = &[
    "war",
    "warfare",
    "invasion",
    "airstrike",
    "airstrikes",
    "missile",
    "missiles",
    "artillery",
    "blockade",
    "sanctions",
    "embargo",
    "nuclear",
    "warhead",
    "coup",
    "insurgency",
    "famine",
    "pandemic",
    "epidemic",
    "outbreak",
    "cholera",
    "ebola",
    "earthquake",
    "tsunami",
    "wildfire",
    "cyclone",
    "hurricane",
    "drought",
    "blackout",
    "central bank",
    "interest rate",
    "sovereign debt",
    "sovereign default",
    "hyperinflation",
    "recession",
    "inflation",
    "bank run",
    "massacre",
    "casualties",
    "refugees",
    "terrorist",
    "cyberattack",
    "ransomware",
    "orbital launch",
    "spacecraft",
    "satellite",
];

const SPORTS_PHRASES: &[&str] = &[
    "premier league",
    "champions league",
    "europa league",
    "la liga",
    "serie a",
    "bundesliga",
    "ligue 1",
    "world cup",
    "euro 20",
    "copa america",
    "fifa",
    "uefa",
    "nba",
    "nfl",
    "mlb",
    "nhl",
    "ncaa",
    "formula one",
    "formula 1",
    "grand prix",
    "pole position",
    "grand slam",
    "wimbledon",
    "roland garros",
    "super bowl",
    "world series",
    "stanley cup",
    "playoff",
    "playoffs",
    "quarterfinal",
    "quarterfinals",
    "semifinal",
    "semifinals",
    "penalty kick",
    "penalty goal",
    "corner kick",
    "stoppage time",
    "hat trick",
    "goalkeeper",
    "midfielder",
    "striker",
    "pitcher",
    "inning",
    "touchdown",
    "quarterback",
    "basketball",
    "baseball",
    "football club",
    "soccer",
    "cricket",
    "rugby",
    "tennis",
    "golf",
    "boxing",
    "ufc",
    "mma",
    "olympic",
    "olympics",
    "sprinter",
    "marathon",
    "referee",
    "coach",
    "transfer window",
    "manchester united",
    "real madrid",
    "barcelona fc",
    "bayern munich",
    "paris saint germain",
    "championship",
    "overtime win",
    "qualifying session",
    "batting average",
    "free throw",
];

const CELEBRITY_PHRASES: &[&str] = &[
    "celebrity",
    "hollywood",
    "bollywood",
    "actress",
    "actor",
    "pop star",
    "pop singer",
    "rapper",
    "supermodel",
    "fashion model",
    "influencer",
    "reality tv",
    "red carpet",
    "box office",
    "film premiere",
    "movie premiere",
    "album release",
    "stadium tour",
    "concert tour",
    "grammy",
    "grammys",
    "oscars",
    "academy awards",
    "emmys",
    "golden globes",
    "met gala",
    "fashion week",
    "gives birth",
    "gave birth",
    "newborn baby",
    "baby boy",
    "baby girl",
    "twin boys",
    "twin girls",
    "welcomes baby",
    "welcoming baby",
    "welcome newborn",
    "baby bump",
    "maternity shoot",
    "surprise wedding",
    "celebrity couple",
    "divorce filing",
    "dating rumors",
    "paparazzi",
    "sitcom",
    "soap opera",
    "k pop",
    "royal wedding",
    "royal baby",
];

const LIFESTYLE_PROMO_PHRASES: &[&str] = &[
    "recipe",
    "recipes",
    "sourdough",
    "vegan bistro",
    "celebrity chef",
    "horoscope",
    "zodiac",
    "astrology",
    "tarot",
    "skincare routine",
    "makeup tutorial",
    "weight loss tips",
    "dating advice",
    "click here",
    "subscribe now",
    "sign up for our newsletter",
    "sponsored content",
    "promo code",
    "discount code",
    "black friday deals",
    "cyber monday deals",
    "top 10 tips",
    "best gifts for",
    "crossword puzzle",
    "wordle hints",
    // Scenic photography, image-of-the-day & nature-gallery prose (prevents "gold" sunset leaks into ECO)
    "alpenglow",
    "image of the day",
    "photo of the day",
    "picture of the day",
    "astronomy picture",
    "sunlight illuminated",
    "low angle sunlight",
    "valleys fell into shadow",
    "golden hour",
    "skywatching",
    "stargazing guide",
    "night sky guide",
    "photo gallery",
    "travel guide",
    // Private bereavement, obituaries, human-interest profiles & cultural reviews (non-civilizational)
    "widow",
    "widower",
    "obituary",
    "funeral service",
    "memorial service",
    "family mourns",
    "laid to rest",
    "personal essay",
    "book review",
    "film review",
    "movie review",
    "restaurant review",
];

const SELF_ECHO_PHRASES: &[&str] = &[
    "radiant_sd1",
    "gen0anchor",
    "hawkes_base_q14",
    "sylvester_inertia",
    "internal_substrate",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "all rights reserved",
    "javascript is disabled",
    "enable cookies",
];

const PROPAGANDA_MARKERS: &[&str] = &[
    "shocking",
    "bombshell",
    "you wont believe",
    "miracle",
    "must read",
    "exposed",
    "destroyed",
    "humiliated",
    "obliterated",
    "secret plot",
    "they dont want you to know",
    "wake up",
    "total collapse imminent",
    "guaranteed",
    "clickbait",
    "unbelievable",
    "jaw dropping",
];

const INSTITUTIONAL_FACT_MARKERS: &[&str] = &[
    "pboc",
    "rbi",
    "boj",
    "ecb",
    "fed",
    "bis",
    "imf",
    "wto",
    "who",
    "cdc",
    "fda",
    "ema",
    "nmpa",
    "paho",
    "fao",
    "opec",
    "iea",
    "iaea",
    "isro",
    "cnsa",
    "jaxa",
    "roscosmos",
    "nasa",
    "esa",
    "asean",
    "brics",
    "sco",
    "un",
    "au",
    "ministry",
    "commission",
    "central bank",
    "report",
    "data",
    "index",
    "quarter",
    "percent",
    "billion",
    "million",
    "megawatt",
    "gigawatt",
    "tonnes",
    "barrels",
];

fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(rel_semi) = input[i..].find(';') {
                if rel_semi > 1 && rel_semi <= 10 {
                    let ent = &input[i + 1..i + rel_semi];
                    let decoded = match ent {
                        "amp" => Some('&'),
                        "lt" => Some('<'),
                        "gt" => Some('>'),
                        "quot" => Some('"'),
                        "apos" | "#39" | "#x27" => Some('\''),
                        "nbsp" => Some(' '),
                        "ndash" | "mdash" | "#8211" | "#8212" => Some('-'),
                        "lsquo" | "rsquo" | "#8216" | "#8217" => Some('\''),
                        "ldquo" | "rdquo" | "#8220" | "#8221" => Some('"'),
                        _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                            u32::from_str_radix(&ent[2..], 16)
                                .ok()
                                .and_then(char::from_u32)
                        }
                        _ if ent.starts_with('#') => {
                            ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                        }
                        _ => None,
                    };
                    if let Some(ch) = decoded {
                        out.push(ch);
                        i += rel_semi + 1;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn strip_urls_and_handles(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for tok in input.split_whitespace() {
        let low = tok.to_ascii_lowercase();
        if low.starts_with("http://")
            || low.starts_with("https://")
            || low.starts_with("www.")
            || (tok.starts_with('@') && tok.len() > 1)
        {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        if let Some(stripped) = tok.strip_prefix('#') {
            if !stripped.is_empty() {
                out.push_str(stripped);
            }
        } else {
            out.push_str(tok);
        }
    }
    out
}

fn strip_wire_prefixes(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim_start_matches(|c: char| {
            c.is_whitespace() || c == '-' || c == ':' || c == '|' || c == '—' || c == '–'
        });
        let low = trimmed.to_ascii_lowercase();

        // Handle "UPDATE 1-", "UPDATE 2:", "WRAPUP 3-" style wire tags on word boundary.
        let mut advanced = false;
        for tag in ["update ", "wrapup ", "corrects ", "refile-"] {
            if low.starts_with(tag) {
                if let Some(sep) = trimmed.find(['-', ':']) {
                    if sep <= 18 {
                        s = &trimmed[sep + 1..];
                        advanced = true;
                        break;
                    }
                }
            }
        }
        if advanced {
            continue;
        }

        let mut matched = false;
        for &pref in WIRE_PREFIXES {
            if low.starts_with(pref) {
                let rest = &trimmed[pref.len()..];
                let boundary_ok = rest
                    .chars()
                    .next()
                    .map(|c| !c.is_alphanumeric())
                    .unwrap_or(true);
                if boundary_ok {
                    s = rest;
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            return trimmed.trim_end();
        }
    }
}

/// Truncates `s` to at most `max_chars` Unicode scalar values strictly on a word boundary
/// (never splitting an ASCII/UTF-8 word or a multi-byte UTF-8 codepoint).
pub fn truncate_word_boundary(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    let mut byte_limit = None;
    for (count, (idx, _)) in s.char_indices().enumerate() {
        if count == max_chars {
            byte_limit = Some(idx);
            break;
        }
    }
    let Some(limit) = byte_limit else {
        return s;
    };
    let head = &s[..limit];
    // If the next character is already non-alphanumeric, `head` ends cleanly on a word boundary.
    if s[limit..]
        .chars()
        .next()
        .map(|c| !c.is_alphanumeric())
        .unwrap_or(true)
    {
        return head.trim_end();
    }
    // Backtrack to the last whitespace boundary; if none exists (e.g. solid CJK), keep `head`.
    if let Some(ws) = head.rfind(char::is_whitespace) {
        if ws > 0 {
            return head[..ws].trim_end();
        }
    }
    head.trim_end()
}

/// Cleans raw headline/wire text into a normalized, UTF-8 word-boundary-safe clause.
pub fn clean_clause(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let no_tags = strip_html_tags(raw);
    let decoded = decode_html_entities(&no_tags);
    // Replace control chars / tabs / newlines with spaces.
    let flat: String = decoded
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let no_urls = strip_urls_and_handles(&flat);
    let stripped = strip_wire_prefixes(&no_urls);
    truncate_word_boundary(stripped, MAX_CLAUSE_CHARS).to_string()
}

/// Detects sports scores like `"3-1"` or `"2-0"` surrounded by word boundaries.
fn has_sports_score_pattern(s: &str) -> bool {
    for tok in s.split_whitespace() {
        let clean = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
        if let Some((a, b)) = clean.split_once('-') {
            if !a.is_empty()
                && !b.is_empty()
                && a.len() <= 2
                && b.len() <= 2
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit())
            {
                // Avoid flagging year ranges or tiny codes by pairing with sports context in caller.
                return true;
            }
        }
    }
    false
}

/// Ruthless pre-projection noise gate blocking sports, celebrity births/weddings,
/// lifestyle/recipes, clickbait, and self-echo boilerplate.
///
/// Real civilizational disasters/conflicts override sport/celebrity rejections
/// (e.g., "Earthquake collapses stadium", "Nations boycott Olympics after war invasion").
pub fn classify_noise(raw: &str) -> NoiseVerdict {
    let cleaned = clean_clause(raw);
    let alpha_count = cleaned.chars().filter(|c| c.is_alphabetic()).count();
    if alpha_count < MIN_ALPHA_CHARS {
        return NoiseVerdict::Reject(NoiseCategory::EmptyOrTrivial);
    }

    let folded = normalize_folded(&cleaned);
    if folded.is_empty() {
        return NoiseVerdict::Reject(NoiseCategory::EmptyOrTrivial);
    }

    // 1. Self-echo & web-scraper boilerplate are unconditionally rejected.
    for &p in SELF_ECHO_PHRASES {
        if contains_phrase_boundary(&folded, p) {
            return NoiseVerdict::Reject(NoiseCategory::SelfEchoBoilerplate);
        }
    }

    // Check hard civilizational override before domain noise gates.
    let hard_override = HARD_MACRO_OVERRIDES
        .iter()
        .any(|&p| contains_phrase_boundary(&folded, p));

    // 2. Sports filter (includes score-pattern boost when combined with win/defeat/beats/vs).
    let mut sport_hits = 0u32;
    for &p in SPORTS_PHRASES {
        if contains_phrase_boundary(&folded, p) {
            sport_hits += 1;
        }
    }
    if has_sports_score_pattern(&cleaned)
        && (contains_phrase_boundary(&folded, "wins")
            || contains_phrase_boundary(&folded, "beats")
            || contains_phrase_boundary(&folded, "defeats")
            || contains_phrase_boundary(&folded, "draw")
            || contains_phrase_boundary(&folded, "derby"))
    {
        sport_hits += 1;
    }
    if sport_hits > 0 && !hard_override {
        return NoiseVerdict::Reject(NoiseCategory::Sports);
    }

    // 3. Celebrity births, weddings, awards, and entertainment filter.
    let celeb_hit = CELEBRITY_PHRASES
        .iter()
        .any(|&p| contains_phrase_boundary(&folded, p));
    if celeb_hit && !hard_override {
        return NoiseVerdict::Reject(NoiseCategory::CelebrityEntertainment);
    }

    // 4. Lifestyle, recipes, horoscopes, and promotional spam filter.
    let promo_hit = LIFESTYLE_PROMO_PHRASES
        .iter()
        .any(|&p| contains_phrase_boundary(&folded, p));
    if promo_hit && !hard_override {
        return NoiseVerdict::Reject(NoiseCategory::LifestylePromo);
    }

    NoiseVerdict::Pass
}

/// Pure integer `Q1.14` epistemic density & sensationalism/propaganda scorer.
pub fn score_epistemic_density(raw: &str) -> EpistemicDensity {
    let cleaned = clean_clause(raw);
    if cleaned.is_empty() {
        return EpistemicDensity {
            density_q14: 0,
            propaganda_q14: 0,
            flagged_propaganda: false,
        };
    }

    let folded = normalize_folded(&cleaned);
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    let word_count = words.len();

    // Quantitative tokens (digits, %, $, currency/unit markers) boost factual density.
    let quant_tokens = words
        .iter()
        .filter(|w| w.bytes().any(|b| b.is_ascii_digit()))
        .count();

    // Institutional / mechanistic markers boost factual density.
    let inst_hits = INSTITUTIONAL_FACT_MARKERS
        .iter()
        .filter(|&&m| contains_phrase_boundary(&folded, m))
        .count();

    // Base informational richness from word count (peaks around 12..24 words -> 6_144 Q14).
    let len_q14 = ((word_count.min(24) as i32) * 256).min(6_144);
    let quant_q14 = ((quant_tokens.min(4) as i32) * 1_536).min(6_144);
    let inst_q14 = ((inst_hits.min(4) as i32) * 1_280).min(5_120);

    // Propaganda / sensationalism indicators:
    // (a) excessive ALL-CAPS words (>= 4 chars, excluding known short acronyms <= 4 chars)
    let caps_words = words
        .iter()
        .filter(|w| {
            let alpha: Vec<char> = w.chars().filter(|c| c.is_alphabetic()).collect();
            alpha.len() >= 5 && alpha.iter().all(|c| c.is_uppercase())
        })
        .count();
    // (b) exclamation/question spam
    let bang_count = cleaned.bytes().filter(|&b| b == b'!').count();
    let multi_q = cleaned.contains("??");
    // (c) explicit sensationalist lexicon hits
    let prop_hits = PROPAGANDA_MARKERS
        .iter()
        .filter(|&&m| contains_phrase_boundary(&folded, m))
        .count();

    let mut prop_q14 = (prop_hits as i32) * 4_096;
    if caps_words >= 2 {
        prop_q14 += ((caps_words as i32) - 1) * 2_560;
    }
    if bang_count >= 2 {
        prop_q14 += (bang_count as i32) * 1_536;
    } else if bang_count == 1 {
        prop_q14 += 1_024;
    }
    if multi_q {
        prop_q14 += 2_048;
    }
    let propaganda_q14 = prop_q14.clamp(0, Q14_ONE_I16 as i32) as i16;
    let flagged_propaganda = propaganda_q14 >= 6_554; // >= 40%

    // Penalize factual density when propaganda intensity is high.
    let raw_density = (len_q14 + quant_q14 + inst_q14) - (propaganda_q14 as i32 / 2);
    let density_q14 = raw_density.clamp(0, Q14_ONE_I16 as i32) as i16;

    EpistemicDensity {
        density_q14,
        propaganda_q14,
        flagged_propaganda,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_clause_html_wire_prefixes_and_utf8_word_boundaries() {
        let raw = "<b>BREAKING:</b> UPDATE 2-REUTERS - PBOC &amp; RBI cut rates by 25bps &mdash; see https://example.com/news @agency #Macro";
        let cleaned = clean_clause(raw);
        assert_eq!(cleaned, "PBOC & RBI cut rates by 25bps - see Macro");

        // Multi-byte UTF-8 word boundary truncation must never split words or panic.
        let fr = "Énergie nucléaire à coût réduit et réseaux électriques haute tension européens";
        let trunc = truncate_word_boundary(fr, 22);
        assert!(trunc.chars().count() <= 22);
        assert_eq!(trunc, "Énergie nucléaire à");

        // Arabic, Devanagari, and CJK pass cleanly through clean_clause.
        let multi = "<b>URGENT:</b> طاقة نووية ऊर्जा संकट 半導体供給網危機";
        let cm = clean_clause(multi);
        assert!(cm.contains("طاقة نووية"));
        assert!(cm.contains("ऊर्जा संकट"));
        assert!(cm.contains("半導体供給網危機"));
    }

    #[test]
    fn test_ruthless_sport_celebrity_and_lifestyle_shield() {
        let must_reject = [
            // Celebrity births & weddings (even containing "clinic" or "hospital"!)
            (
                "Hollywood actress gives birth to healthy baby girl in private maternity clinic",
                NoiseCategory::CelebrityEntertainment,
            ),
            (
                "Celebrity couple announces newborn baby boy ahead of red carpet film premiere",
                NoiseCategory::CelebrityEntertainment,
            ),
            (
                "Pop singer and actor welcome newborn baby girl after surprise wedding",
                NoiseCategory::CelebrityEntertainment,
            ),
            (
                "Pop star announces summer stadium tour and album release dates after Grammy win",
                NoiseCategory::CelebrityEntertainment,
            ),
            (
                "Supermodel divorces Hollywood actor amid paparazzi dating rumors",
                NoiseCategory::CelebrityEntertainment,
            ),
            // Sports (even containing "United", "strike", "youth", "graduates")
            (
                "Manchester United wins 3-1 in Premier League derby with late penalty goal",
                NoiseCategory::Sports,
            ),
            (
                "Baseball pitcher throws third consecutive strike in playoff inning",
                NoiseCategory::Sports,
            ),
            (
                "Star striker signs five-year contract during summer transfer window",
                NoiseCategory::Sports,
            ),
            (
                "Youth soccer academy graduates advance to regional cup semifinals",
                NoiseCategory::Sports,
            ),
            (
                "Formula One driver grabs pole position in rainy qualifying session",
                NoiseCategory::Sports,
            ),
            (
                "Tennis champion advances to Wimbledon quarterfinals after three-set win",
                NoiseCategory::Sports,
            ),
            (
                "World Cup referee awards corner kick during stoppage time thriller",
                NoiseCategory::Sports,
            ),
            (
                "NBA basketball guard scores 40 points in overtime win",
                NoiseCategory::Sports,
            ),
            // Lifestyle / recipes / spam / self-echo
            (
                "Renowned chef opens vegan bistro serving artisanal pasta and sourdough",
                NoiseCategory::LifestylePromo,
            ),
            (
                "Your weekly zodiac horoscope and tarot dating advice for November",
                NoiseCategory::LifestylePromo,
            ),
            (
                "Subscribe now for top 10 tips and Black Friday deals promo code",
                NoiseCategory::LifestylePromo,
            ),
            (
                "Alpenglow Bathes Himalayas in Gold - Low-angle sunlight illuminated the highest peaks while the surrounding valleys fell into shadow.",
                NoiseCategory::LifestylePromo,
            ),
            (
                "NASA Image of the Day: Golden Hour Skywatching Photo Gallery",
                NoiseCategory::LifestylePromo,
            ),
            (
                "Widow of local harbor fisherman reflects on fifty quiet years in coastal town",
                NoiseCategory::LifestylePromo,
            ),
            (
                "Autumn book review and personal essay explore vintage neighborhood architecture",
                NoiseCategory::LifestylePromo,
            ),
            (
                "Please enable cookies and review our privacy policy to continue",
                NoiseCategory::SelfEchoBoilerplate,
            ),
            ("   !!!   ", NoiseCategory::EmptyOrTrivial),
        ];

        for (headline, expected_cat) in must_reject {
            let v = classify_noise(headline);
            assert_eq!(
                v,
                NoiseVerdict::Reject(expected_cat),
                "NoiseShield failed on {headline:?}: got {v:?}"
            );
        }
    }

    #[test]
    fn test_hard_macro_override_and_real_dispatches_pass() {
        let must_pass = [
            "Yemen war blocks food and medicine",
            "Sudan civil war displaces millions and halts grain harvest",
            "Nations announce Olympic boycott following cross-border military invasion",
            "Severe earthquake collapses municipal football stadium killing hundreds",
            "PBOC and RBI hold policy interest rates steady as CPI inflation climbs 4.2%",
            "ISRO reusable orbital launch test lowers LEO satellite payload cost to $150/kg",
            "Grid blackout hits regional refineries after high-voltage transformer outage",
            "WHO warns avian flu outbreak strains hospital ICU capacity",
            "Central banks increase gold reserves by 14% amid sovereign debt and currency volatility",
            "Himalayan glacier melt accelerates flood risk across regional hydropower and grain basins",
            "War widows and displaced civilians face severe food blockade amid ongoing military conflict",
        ];
        for headline in must_pass {
            assert_eq!(
                classify_noise(headline),
                NoiseVerdict::Pass,
                "False rejection on real macro dispatch: {headline:?}"
            );
        }
    }

    #[test]
    fn test_epistemic_density_factual_vs_propaganda() {
        let factual = score_epistemic_density(
            "PBOC report shows CPI inflation rose 3.4 percent while sovereign bond yields hit 4.8 percent in Q3",
        );
        let propaganda = score_epistemic_density(
            "SHOCKING BOMBSHELL!!! TOTAL COLLAPSE IMMINENT — YOU WONT BELIEVE THIS SECRET PLOT!!",
        );
        assert!(!factual.flagged_propaganda);
        assert!(factual.density_q14 >= 8_192, "got {:?}", factual);
        assert!(propaganda.flagged_propaganda, "got {:?}", propaganda);
        assert!(propaganda.propaganda_q14 > factual.propaganda_q14);
        assert!(factual.density_q14 > propaganda.density_q14);
    }
}
