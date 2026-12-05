//! THE RADIANT (`0.1.0` — Prime Radiant) — Forge: Neutral Open-Source Seed Builder & OOS Verifier
//!
//! Pure-integer (`0` runtime floats, `0` `unsafe`) offline seed builder compiled ONLY under
//! `--features forge` (`required-features = ["forge"]`), keeping the sovereign runtime binary
//! strictly limited to `ureq` + `blake3`.
//!
//! # Neutral Schema-Driven Design
//! Contains ZERO hardcoded datasets, ZERO personal paths, and ZERO private source hints.
//! Any operator can supply their own open numerical priors (`--priors-json`), structured
//! historical episode tables (`--episodes-tsv`, plain or `.gz`), and optional text corpora
//! (`--corpus-dir`, `--anonymous-substrate-dir`), verify them through ruthless real-engine
//! OOS ablation + 10,000-tick continuous stability stress testing, and seal the resulting
//! `RDT_SD01` seed (optionally encrypted as `RDT_ENC1` via RFC 8439 ChaCha20-Poly1305).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;

use the_radiant::dynamics::DynamicsEngine;
use the_radiant::dynamics::hawkes::HawkesInput;
use the_radiant::inference::InferenceEngine;
use the_radiant::ingest::clean::classify_noise;
use the_radiant::math::fixed::Q14_ONE;
use the_radiant::math::linalg::spectral_radius_8x8_q14;
use the_radiant::math::spinor::{GhrrVector, SpinorAccumulator, fnv1a_64};
use the_radiant::ontology::mechanisms::{
    BASE_HAWKES_EQUILIBRIUM_Q14, CANONICAL_VARS, NUM_CANONICAL_VARS,
};
use the_radiant::ontology::taxonomy::{
    CorpusProvenance, FieldId, FieldProjection, NUM_FIELDS, tokenize_salient,
};
use the_radiant::secular::SecularEngine;
use the_radiant::seed::{
    AnalogKind, AnalogPrototype, DEFAULT_MIN_AXIS_PURITY_Q14, FLAG_EMPIRICAL_GROUNDED,
    FLAG_EXTRA_SUBSTRATE, MAX_MARGIN_COS_Q14, NUM_REGIMES, RadiantSeed,
    build_precision_gated_lexicon, encode_salient_spinor,
};
use the_radiant::vault::crypto::{
    KdfParams, open_encrypted_envelope, seal_encrypted_envelope, zeroize_bytes,
};

const DEFAULT_ABLATION_PURITY_Q14: i16 = 14_418; // 88% single-axis purity floor
const DEFAULT_MAX_EXTRA_TOKENS: usize = 4_096;
const DEFAULT_MAX_ANALOGS: usize = 1_024;
const DEFAULT_STABILITY_TICKS: u64 = 10_000;
const MAX_HAWKES_BASE_RHO_Q14: i32 = 11_796; // < 0.720 equilibrium stability ceiling
const MIN_HAWKES_STRESS_RHO_Q14: i32 = Q14_ONE; // > 1.000 stress-amplified criticality
const LAW1_RUPTURE_CEILING_Q14: i16 = 15_564; // Law 1 strict < 95% ceiling

// =============================================================================
// 1. NEUTRAL CLI CONFIGURATION
// =============================================================================

struct ForgeConfig {
    out_path: Option<PathBuf>,
    priors_json: Option<PathBuf>,
    episodes_tsvs: Vec<PathBuf>,
    corpus_dirs: Vec<PathBuf>,
    anonymous_substrate_dir: Option<PathBuf>,
    min_purity_q14: i16,
    max_extra_tokens: usize,
    max_analogs: usize,
    stability_ticks: u64,
    ablate_only: bool,
    encrypt: bool,
    passphrase_env: String,
    kdf_fast: bool,
}

impl Default for ForgeConfig {
    fn default() -> Self {
        Self {
            out_path: None,
            priors_json: None,
            episodes_tsvs: Vec::new(),
            corpus_dirs: Vec::new(),
            anonymous_substrate_dir: None,
            min_purity_q14: DEFAULT_ABLATION_PURITY_Q14,
            max_extra_tokens: DEFAULT_MAX_EXTRA_TOKENS,
            max_analogs: DEFAULT_MAX_ANALOGS,
            stability_ticks: DEFAULT_STABILITY_TICKS,
            ablate_only: false,
            encrypt: false,
            passphrase_env: String::from("RADIANT_SEED_KEY"),
            kdf_fast: false,
        }
    }
}

fn print_usage() {
    println!(
        "THE RADIANT — Neutral Schema-Driven Empirical Seed Forge\n\
         Usage:\n\
           forge_seed [--out <seed.rdt>] [--priors-json <priors.json>]\n\
                      [--episodes-tsv <episodes.tsv|.tsv.gz>]...\n\
                      [--corpus-dir <text_dir>]...\n\
                      [--anonymous-substrate-dir <xml_or_txt_dir>]\n\
                      [--min-purity-q14 <10650..15564>] [--max-extra-tokens <N>]\n\
                      [--max-analogs <N>] [--stability-ticks <N>] [--ablate-only]\n\
                      [--encrypt] [--passphrase-env <ENV_VAR>] [--kdf-fast]\n\n\
         Episodes TSV Schema (5 tab-separated columns, `#` comments ignored):\n\
           AXIS_CODE  ERA_YEAR  SEVERITY_Q14  SURFACE_LABEL  SPINOR_DESCRIPTION\n\
         Valid AXIS_CODE values: GEO, ECO, ENG, CLM, AIS, BIO, CNF, INF"
    );
}

fn parse_args() -> Result<ForgeConfig, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cfg = ForgeConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--out" => {
                i += 1;
                cfg.out_path = Some(PathBuf::from(args.get(i).ok_or("--out requires path")?));
            }
            "--priors-json" => {
                i += 1;
                cfg.priors_json = Some(PathBuf::from(
                    args.get(i).ok_or("--priors-json requires path")?,
                ));
            }
            "--episodes-tsv" => {
                i += 1;
                cfg.episodes_tsvs.push(PathBuf::from(
                    args.get(i).ok_or("--episodes-tsv requires path")?,
                ));
            }
            "--corpus-dir" => {
                i += 1;
                cfg.corpus_dirs.push(PathBuf::from(
                    args.get(i).ok_or("--corpus-dir requires path")?,
                ));
            }
            "--anonymous-substrate-dir" => {
                i += 1;
                cfg.anonymous_substrate_dir = Some(PathBuf::from(
                    args.get(i)
                        .ok_or("--anonymous-substrate-dir requires path")?,
                ));
            }
            "--min-purity-q14" => {
                i += 1;
                let v: i16 = args
                    .get(i)
                    .ok_or("--min-purity-q14 requires int")?
                    .parse()
                    .map_err(|_| "invalid --min-purity-q14")?;
                cfg.min_purity_q14 = v.clamp(DEFAULT_MIN_AXIS_PURITY_Q14, 15_564);
            }
            "--max-extra-tokens" => {
                i += 1;
                cfg.max_extra_tokens = args
                    .get(i)
                    .ok_or("--max-extra-tokens requires usize")?
                    .parse()
                    .map_err(|_| "invalid --max-extra-tokens")?;
            }
            "--max-analogs" => {
                i += 1;
                cfg.max_analogs = args
                    .get(i)
                    .ok_or("--max-analogs requires usize")?
                    .parse()
                    .map_err(|_| "invalid --max-analogs")?;
            }
            "--stability-ticks" => {
                i += 1;
                cfg.stability_ticks = args
                    .get(i)
                    .ok_or("--stability-ticks requires u64")?
                    .parse()
                    .map_err(|_| "invalid --stability-ticks")?;
            }
            "--ablate-only" => cfg.ablate_only = true,
            "--encrypt" => cfg.encrypt = true,
            "--kdf-fast" => cfg.kdf_fast = true,
            "--passphrase-env" => {
                i += 1;
                cfg.passphrase_env = args
                    .get(i)
                    .ok_or("--passphrase-env requires env var name")?
                    .clone();
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    Ok(cfg)
}

// =============================================================================
// 2. ZERO-CRATE PURE-INTEGER JSON LOADER FOR LAYER-1 PRIORS SCHEMA
// =============================================================================

fn find_json_field_slice<'a>(json: &'a str, key: &str) -> Result<&'a str, String> {
    let needle = format!("\"{key}\"");
    let pos = json
        .find(&needle)
        .ok_or_else(|| format!("missing JSON key \"{key}\""))?;
    let after_key = &json[pos + needle.len()..];
    let colon = after_key
        .find(':')
        .ok_or_else(|| format!("malformed JSON after \"{key}\""))?;
    Ok(after_key[colon + 1..].trim_start())
}

fn parse_json_i64(json: &str, key: &str) -> Result<i64, String> {
    let s = find_json_field_slice(json, key)?;
    let end = s
        .find(|c: char| !(c.is_ascii_digit() || c == '-'))
        .unwrap_or(s.len());
    s[..end]
        .parse::<i64>()
        .map_err(|_| format!("invalid integer for key \"{key}\""))
}

fn parse_json_int_array(json: &str, key: &str, expected: usize) -> Result<Vec<i64>, String> {
    let s = find_json_field_slice(json, key)?;
    if !s.starts_with('[') {
        return Err(format!("expected '[' for key \"{key}\""));
    }
    let mut depth = 0usize;
    let mut end_idx = None;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end_idx = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let inner = &s[1..end_idx.ok_or_else(|| format!("unterminated array for \"{key}\""))?];
    let mut out = Vec::with_capacity(expected);
    let mut cur = String::new();
    for ch in inner.chars() {
        if ch.is_ascii_digit() || ch == '-' {
            cur.push(ch);
        } else if !cur.is_empty() {
            let v = cur
                .parse::<i64>()
                .map_err(|_| format!("bad int \"{cur}\" in \"{key}\""))?;
            out.push(v);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let v = cur
            .parse::<i64>()
            .map_err(|_| format!("bad trailing int \"{cur}\" in \"{key}\""))?;
        out.push(v);
    }
    if out.len() != expected {
        return Err(format!(
            "key \"{key}\": expected {expected} ints, got {}",
            out.len()
        ));
    }
    Ok(out)
}

fn apply_layer1_priors_json(seed: &mut RadiantSeed, path: &Path) -> Result<(), String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;

    let cr = parse_json_int_array(&txt, "annual_crisis_rate_q14", NUM_FIELDS)?;
    let vol = parse_json_int_array(&txt, "baseline_vol_q14", NUM_FIELDS)?;
    let lead = parse_json_int_array(&txt, "mean_lead_quarters_q8", NUM_FIELDS)?;
    let kappa = parse_json_int_array(&txt, "evt_tail_kappa_q14", NUM_FIELDS)?;
    let recov = parse_json_int_array(&txt, "recovery_alpha_q14", NUM_FIELDS)?;
    let hhi = parse_json_int_array(&txt, "concentration_hhi_q14", NUM_FIELDS)?;
    let hyst = parse_json_int_array(&txt, "hysteresis_gamma_q14", NUM_FIELDS)?;
    let ctmc = parse_json_int_array(
        &txt,
        "ctmc_q_emp_q28",
        NUM_FIELDS * NUM_REGIMES * NUM_REGIMES,
    )?;

    for f in 0..NUM_FIELDS {
        seed.priors.annual_crisis_rate_q14[f] = cr[f].clamp(64, 4_096) as i16;
        seed.priors.baseline_vol_q14[f] = vol[f].clamp(512, 8_192) as i16;
        seed.priors.mean_lead_quarters_q8[f] = lead[f].clamp(256, 4_096) as u16;
        seed.priors.evt_tail_kappa_q14[f] = kappa[f].clamp(20_480, 49_152) as u16;
        seed.priors.recovery_alpha_q14[f] = recov[f].clamp(1_024, 16_384) as i16;
        seed.priors.concentration_hhi_q14[f] = hhi[f].clamp(1_024, 14_746) as i16;
        seed.priors.hysteresis_gamma_q14[f] = hyst[f].clamp(512, 6_554) as i16;

        for r in 0..NUM_REGIMES {
            let mut row_sum = 0i64;
            for c in 0..NUM_REGIMES {
                let v = ctmc[f * 16 + r * 4 + c];
                if r != c && v < 0 {
                    return Err(format!("negative off-diagonal CTMC[{f}][{r}][{c}]={v}"));
                }
                seed.priors.ctmc_q_emp_q28[f][r][c] = v;
                row_sum += v;
            }
            if row_sum != 0 {
                return Err(format!("CTMC[{f}][{r}] row sum {row_sum} != 0"));
            }
        }
    }

    seed.priors.epoch_compute_doubling_months_q8 =
        parse_json_i64(&txt, "epoch_compute_doubling_months_q8")?.clamp(256, 8_192) as u16;
    seed.priors.temp_slope_mk_per_decade =
        parse_json_i64(&txt, "temp_slope_mk_per_decade")?.clamp(-500, 1_500) as i32;
    seed.priors.kardashev_base_q14 =
        parse_json_i64(&txt, "kardashev_base_q14")?.clamp(8_192, 24_576) as i32;
    seed.priors.c_leo_base_usd = parse_json_i64(&txt, "c_leo_base_usd")?.clamp(100, 50_000) as u32;
    seed.priors.c_leo_learning_rate_q14 =
        parse_json_i64(&txt, "c_leo_learning_rate_q14")?.clamp(512, 6_554) as i16;

    let hb = parse_json_int_array(&txt, "hawkes_base_q14", NUM_FIELDS * NUM_FIELDS)?;
    let hs = parse_json_int_array(&txt, "hawkes_stress_gain_q14", NUM_FIELDS * NUM_FIELDS)?;
    let lo = parse_json_int_array(&txt, "regime_prior_logodds_q14", NUM_FIELDS * NUM_REGIMES)?;

    let mut zero_count = 0usize;
    let mut base_i32 = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    let mut full_i32 = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    for dst in 0..NUM_FIELDS {
        for src in 0..NUM_FIELDS {
            let v_base = hb[dst * NUM_FIELDS + src] as i16;
            let v_stress = hs[dst * NUM_FIELDS + src] as i16;
            if dst != src && BASE_HAWKES_EQUILIBRIUM_Q14[dst][src] == 0 {
                if v_base != 0 {
                    return Err(format!(
                        "Gen0 structural zero violation at hawkes_base[{dst}][{src}]={v_base}"
                    ));
                }
                zero_count += 1;
            }
            seed.genome.hawkes_base_q14[dst][src] = v_base;
            seed.genome.hawkes_stress_gain_q14[dst][src] = v_stress;
            base_i32[dst][src] = v_base as i32;
            full_i32[dst][src] = (v_base as i32) + (v_stress as i32);
        }
        for r in 0..NUM_REGIMES {
            seed.genome.regime_prior_logodds_q14[dst][r] =
                lo[dst * NUM_REGIMES + r].clamp(-65_536, 32_768) as i32;
        }
    }
    if zero_count != 14 {
        return Err(format!(
            "expected 14/56 structural zeros, found {zero_count}"
        ));
    }

    let rho_base = spectral_radius_8x8_q14(&base_i32);
    let rho_full = spectral_radius_8x8_q14(&full_i32);
    if rho_base >= MAX_HAWKES_BASE_RHO_Q14 {
        return Err(format!(
            "hawkes rho_base {rho_base} >= {MAX_HAWKES_BASE_RHO_Q14}"
        ));
    }
    if rho_full <= MIN_HAWKES_STRESS_RHO_Q14 {
        return Err(format!(
            "hawkes rho_full {rho_full} <= {MIN_HAWKES_STRESS_RHO_Q14}"
        ));
    }

    seed.genome.flags |= FLAG_EMPIRICAL_GROUNDED;
    println!(
        "[LAYER-1] Applied verified empirical priors: K0={}/16384 | C_LEO=${}/kg LR={}/16384 | \
         ComputeDbl={}/256 mo | Temp=+{} mK/dec | rho_base={}/16384 | rho_full={}/16384 | 14/14 zeros LOCKED",
        seed.priors.kardashev_base_q14,
        seed.priors.c_leo_base_usd,
        seed.priors.c_leo_learning_rate_q14,
        seed.priors.epoch_compute_doubling_months_q8,
        seed.priors.temp_slope_mk_per_decade,
        rho_base,
        rho_full,
    );
    Ok(())
}

// =============================================================================
// 3. GENERIC STREAM READER (PLAIN + GZIP) & EPISODE TSV LOADER
// =============================================================================

struct CandidateAnalog {
    label: String,
    text_for_spinor: String,
    primary: FieldId,
    provenance: CorpusProvenance,
    kind: AnalogKind,
    era_year: i16,
    severity_q14: i16,
}

fn read_text_auto_gz(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| e.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);
    let mut raw = String::new();
    if is_gz {
        let mut dec = GzDecoder::new(BufReader::new(file));
        dec.read_to_string(&mut raw)
            .map_err(|e| format!("gunzip {}: {e}", path.display()))?;
    } else {
        let mut reader = BufReader::new(file);
        reader
            .read_to_string(&mut raw)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
    }
    Ok(raw)
}

fn parse_axis_code(code: &str) -> Option<FieldId> {
    let up = code.trim().to_ascii_uppercase();
    FieldId::from_code(&up).or(match up.as_str() {
        "GEO" | "POL" => Some(FieldId::GeopoliticsStatecraft),
        "ECO" => Some(FieldId::EconomyMonetary),
        "ENG" => Some(FieldId::EnergyMaterials),
        "CLM" => Some(FieldId::ClimateWaterFood),
        "AIS" => Some(FieldId::AiSpace),
        "BIO" => Some(FieldId::DemographicsBioHealth),
        "CNF" => Some(FieldId::ConflictCorridors),
        "INF" => Some(FieldId::InfoNarrativeLegitimacy),
        _ => None,
    })
}

/// Loads neutral schema-driven episodes (`AXIS\tYEAR\tSEVERITY_Q14\tLABEL\tDESCRIPTION`).
fn load_episodes_tsv(paths: &[PathBuf]) -> Result<Vec<CandidateAnalog>, String> {
    let mut out = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();

    for path in paths {
        let txt = read_text_auto_gz(path)?;
        let norm = txt.replace("\r\n", "\n").replace('\r', "\n");
        for ln in norm.lines() {
            let trimmed = ln.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() < 5 {
                continue;
            }
            let Some(primary) = parse_axis_code(cols[0]) else {
                continue; // Skips header lines cleanly
            };
            let era_year: i16 = cols[1].trim().parse().unwrap_or(0);
            let severity_q14: i16 = cols[2]
                .trim()
                .parse::<i16>()
                .unwrap_or(10_240)
                .clamp(1_024, 15_564);
            let label = cols[3].trim();
            let desc = cols[4].trim();
            if label.len() < 4 || desc.len() < 8 {
                continue;
            }
            let key = fnv1a_64(format!("{}|{}|{}", primary.index(), era_year, label).as_bytes());
            if !seen.insert(key) {
                continue;
            }
            out.push(CandidateAnalog {
                label: label.to_string(),
                text_for_spinor: desc.to_string(),
                primary,
                provenance: CorpusProvenance::OpenEmpirical,
                kind: AnalogKind::HistoricalCrisis,
                era_year,
                severity_q14,
            });
        }
    }

    out.sort_by(|a, b| {
        b.severity_q14
            .cmp(&a.severity_q14)
            .then_with(|| a.era_year.cmp(&b.era_year))
            .then_with(|| a.label.cmp(&b.label))
    });
    Ok(out)
}

// =============================================================================
// 4. GENERIC DOCUMENT CORPUS SCANNER (FULL-BODY CHUNKING & ZERO-LEAK SUBSTRATE)
// =============================================================================

type TokenVarCounts = HashMap<u64, HashMap<u16, u32>>;

const US_EU_GEO_MARKERS: &[&str] = &[
    "united states",
    "american",
    "washington",
    "new york",
    "california",
    "british",
    "england",
    "london",
    "france",
    "french",
    "paris",
    "germany",
    "german",
    "berlin",
    "italy",
    "italian",
    "spain",
    "spanish",
    "europe",
    "european",
    "sweden",
    "netherlands",
    "canada",
    "australia",
];

const BIO_NOISE_MARKERS: &[&str] = &[
    "painter",
    "composer",
    "novelist",
    "poet",
    "actor",
    "actress",
    "football",
    "baseball",
    "basketball",
    "cathedral",
    "parish",
    "diocese",
    "bishop",
    "symphony",
    "opera",
    "sonata",
    "species of",
    "genus of",
];

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(dir) {
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_files_recursive(&p, out);
            } else {
                out.push(p);
            }
        }
    }
}

fn accumulate_passage_using_real_engine(
    base_seed: &RadiantSeed,
    text: &str,
    canon_hashes: &HashSet<u64>,
    counts: &mut TokenVarCounts,
    min_primary_q14: i16,
) -> Option<(FieldId, u16)> {
    if !classify_noise(text).is_pass() {
        return None;
    }
    let proj = base_seed.project_text(text);
    let primary = proj.primary_field();
    if proj.weight_q14(primary) < min_primary_q14 {
        return None;
    }
    let activated = base_seed.activate_nodes(text);
    let top_var = activated
        .iter()
        .find(|&&(vid, score)| {
            score >= 8_192
                && (vid as usize) < NUM_CANONICAL_VARS
                && CANONICAL_VARS[vid as usize].primary == primary
        })
        .map(|&(vid, _)| vid)?;

    let toks = tokenize_salient(text);
    if toks.len() < 12 {
        return None;
    }
    let mut uniq_hashes = HashSet::with_capacity(toks.len());
    for t in toks {
        if t.len() < 5 || t.bytes().any(|b| b.is_ascii_digit()) {
            continue;
        }
        let h = fnv1a_64(t.as_bytes());
        if !canon_hashes.contains(&h) {
            uniq_hashes.insert(h);
        }
    }
    for h in uniq_hashes {
        let entry = counts.entry(h).or_default().entry(top_var).or_insert(0);
        *entry = entry.saturating_add(1);
    }
    Some((primary, top_var))
}

fn strip_xml_tags(raw: &str) -> String {
    let mut body = String::with_capacity(raw.len().min(6_000));
    let mut in_tag = false;
    for ch in raw.chars() {
        if body.len() >= 5_500 {
            break;
        }
        match ch {
            '<' => {
                in_tag = true;
                body.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => body.push(ch),
            _ => {}
        }
    }
    body
}

struct CorpusDocumentStats {
    id: String,
    total_chunks: usize,
    kept_chunks: usize,
    counts: TokenVarCounts,
}

/// Scans generic plain-text or `.txt.gz` documents in full (between boilerplate markers if
/// present, 400-word sliding windows, never truncating long works).
fn scan_generic_corpus_dir(
    dir: &Path,
    base_seed: &RadiantSeed,
    canon_hashes: &HashSet<u64>,
) -> Vec<CorpusDocumentStats> {
    let mut files = Vec::new();
    collect_files_recursive(dir, &mut files);
    let mut docs = Vec::new();
    for path in files {
        let name_low = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        if !(name_low.ends_with(".txt") || name_low.ends_with(".txt.gz")) {
            continue;
        }
        let Ok(raw) = read_text_auto_gz(&path) else {
            continue;
        };
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("doc")
            .to_string();

        // Respect standard public-domain book start/end delimiters when present; read 100% of body
        let start_pos = raw
            .find("*** START OF")
            .and_then(|p| raw[p..].find('\n').map(|nl| p + nl + 1))
            .unwrap_or(0);
        let end_pos = raw.find("*** END OF").unwrap_or(raw.len());
        let body = if end_pos > start_pos {
            &raw[start_pos..end_pos]
        } else {
            &raw[..]
        };

        let words: Vec<&str> = body.split_whitespace().collect();
        let mut counts: TokenVarCounts = HashMap::new();
        let mut total_chunks = 0usize;
        let mut kept_chunks = 0usize;
        let mut pos = 0usize;
        while pos < words.len() {
            let end = (pos + 400).min(words.len());
            if end - pos >= 40 {
                total_chunks += 1;
                let chunk = words[pos..end].join(" ");
                if accumulate_passage_using_real_engine(
                    base_seed,
                    &chunk,
                    canon_hashes,
                    &mut counts,
                    11_469,
                )
                .is_some()
                {
                    kept_chunks += 1;
                }
            }
            if end == words.len() {
                break;
            }
            pos += 300;
        }
        docs.push(CorpusDocumentStats {
            id,
            total_chunks,
            kept_chunks,
            counts,
        });
    }
    docs
}

/// Scans an optional generic local XML/text substrate with `NoiseShield`, geographic
/// stratification cap (`US/EU <= 35%`), and strict zero-leak `InternalSubstrate` storage.
fn scan_anonymous_substrate(
    dir: &Path,
    base_seed: &RadiantSeed,
    canon_hashes: &HashSet<u64>,
) -> (usize, usize, usize, TokenVarCounts, Vec<CandidateAnalog>) {
    let mut files = Vec::new();
    collect_files_recursive(dir, &mut files);

    struct QualDoc {
        primary: FieldId,
        top_var: u16,
        uniq_hashes: Vec<u64>,
        spinor_text: String,
    }

    let mut west_docs = Vec::new();
    let mut nonwest_docs = Vec::new();
    let mut scanned = 0usize;

    for path in files {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        if ext != "xml" && ext != "txt" {
            continue;
        }
        scanned += 1;
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let body = if ext == "xml" {
            strip_xml_tags(&raw)
        } else {
            raw.chars().take(5_500).collect()
        };
        if body.len() < 350 {
            continue;
        }
        let head_low = body.chars().take(300).collect::<String>().to_lowercase();
        if BIO_NOISE_MARKERS.iter().any(|m| head_low.contains(m)) {
            continue;
        }
        if !classify_noise(&body).is_pass() {
            continue;
        }
        let proj = base_seed.project_text(&body);
        let primary = proj.primary_field();
        if proj.weight_q14(primary) < 12_288 {
            continue;
        }
        let activated = base_seed.activate_nodes(&body);
        let Some(top_var) = activated
            .iter()
            .find(|&&(vid, sc)| {
                sc >= 8_192
                    && (vid as usize) < NUM_CANONICAL_VARS
                    && CANONICAL_VARS[vid as usize].primary == primary
            })
            .map(|&(vid, _)| vid)
        else {
            continue;
        };

        let toks = tokenize_salient(&body);
        if toks.len() < 20 {
            continue;
        }
        let mut uniq = HashSet::with_capacity(toks.len());
        for t in &toks {
            if t.len() >= 5 && !t.bytes().any(|b| b.is_ascii_digit()) {
                let h = fnv1a_64(t.as_bytes());
                if !canon_hashes.contains(&h) {
                    uniq.insert(h);
                }
            }
        }
        let geo_sample = body.chars().take(1_400).collect::<String>().to_lowercase();
        let is_us_eu = US_EU_GEO_MARKERS.iter().any(|g| geo_sample.contains(g));
        let doc = QualDoc {
            primary,
            top_var,
            uniq_hashes: uniq.into_iter().collect(),
            spinor_text: toks.into_iter().take(32).collect::<Vec<_>>().join(" "),
        };
        if is_us_eu {
            west_docs.push(doc);
        } else {
            nonwest_docs.push(doc);
        }
    }

    let qualified = west_docs.len() + nonwest_docs.len();
    let max_west = (nonwest_docs.len() * 35) / 65;
    let admitted_west: Vec<QualDoc> = if west_docs.len() > max_west && max_west > 0 {
        let total_w = west_docs.len();
        let mut sel = Vec::with_capacity(max_west);
        for i in 0..max_west {
            let idx = (i * total_w) / max_west;
            sel.push(std::mem::replace(
                &mut west_docs[idx],
                QualDoc {
                    primary: FieldId::GeopoliticsStatecraft,
                    top_var: 0,
                    uniq_hashes: Vec::new(),
                    spinor_text: String::new(),
                },
            ));
        }
        sel
    } else {
        west_docs.into_iter().take(max_west).collect()
    };

    let admitted_total = nonwest_docs.len() + admitted_west.len();
    let mut counts: TokenVarCounts = HashMap::new();
    let mut analogs = Vec::new();
    for doc in nonwest_docs.into_iter().chain(admitted_west.into_iter()) {
        for h in doc.uniq_hashes {
            let e = counts.entry(h).or_default().entry(doc.top_var).or_insert(0);
            *e = e.saturating_add(1);
        }
        if analogs.len() < 400 && !doc.spinor_text.is_empty() {
            analogs.push(CandidateAnalog {
                label: String::new(),
                text_for_spinor: doc.spinor_text,
                primary: doc.primary,
                provenance: CorpusProvenance::InternalSubstrate,
                kind: AnalogKind::InternalSubstrate,
                era_year: 0,
                severity_q14: 7_373,
            });
        }
    }
    (scanned, qualified, admitted_total, counts, analogs)
}

fn merge_counts(dst: &mut TokenVarCounts, src: &TokenVarCounts) {
    for (&h, vmap) in src {
        let target = dst.entry(h).or_default();
        for (&vid, &cnt) in vmap {
            let e = target.entry(vid).or_insert(0);
            *e = e.saturating_add(cnt);
        }
    }
}

fn extract_canonical_raw_triples(seed: &RadiantSeed) -> (Vec<(u64, u16, i16)>, HashSet<u64>) {
    let mut raw = Vec::new();
    let mut hashes = HashSet::with_capacity(seed.lexicon.len());
    for entry in &seed.lexicon {
        hashes.insert(entry.token_hash);
        for p in seed.entry_postings(entry) {
            raw.push((entry.token_hash, p.var_id, p.weight_q14));
        }
    }
    (raw, hashes)
}

fn counts_to_corpus_raw(
    counts: &TokenVarCounts,
    min_df: u32,
    min_purity_q14: i16,
    max_tokens: usize,
) -> Vec<(u64, u16, i16)> {
    let mut scored: Vec<(u64, u64, Vec<(u16, i16)>)> = Vec::new();
    let purity_floor = min_purity_q14 as i64;
    for (&h, vmap) in counts {
        let mut axis_mass = [0i64; NUM_FIELDS];
        let mut total = 0i64;
        for (&vid, &cnt) in vmap {
            if (vid as usize) < NUM_CANONICAL_VARS {
                axis_mass[CANONICAL_VARS[vid as usize].primary.index()] += cnt as i64;
                total += cnt as i64;
            }
        }
        if total < (min_df as i64) {
            continue;
        }
        let mut best_ax = 0usize;
        let mut best_m = axis_mass[0];
        for f in 1..NUM_FIELDS {
            if axis_mass[f] > best_m {
                best_m = axis_mass[f];
                best_ax = f;
            }
        }
        if best_m * (Q14_ONE as i64) < purity_floor * total {
            continue;
        }
        let purity_q14 = ((best_m * (Q14_ONE as i64)) / total).clamp(1, Q14_ONE as i64);
        let mut posts: Vec<(u16, i16)> = vmap
            .iter()
            .filter(|&(&vid, _)| {
                (vid as usize) < NUM_CANONICAL_VARS
                    && CANONICAL_VARS[vid as usize].primary.index() == best_ax
            })
            .map(|(&vid, &cnt)| {
                let w = (((cnt as i64) * 6_144) / best_m.max(1)).clamp(1_024, 6_144) as i16;
                (vid, w)
            })
            .collect();
        posts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        posts.truncate(2);
        if !posts.is_empty() {
            let rank = (purity_q14 as u64).saturating_mul((total as u64).min(200));
            scored.push((rank, h, posts));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_tokens);

    let mut out = Vec::with_capacity(scored.len() * 2);
    for (_, h, posts) in scored {
        for (vid, w) in posts {
            out.push((h, vid, w));
        }
    }
    out
}

fn build_seed_with_extra_lexicon(
    base: &RadiantSeed,
    canon_raw: &[(u64, u16, i16)],
    counts: &TokenVarCounts,
    min_df: u32,
    min_purity_q14: i16,
    max_tokens: usize,
) -> (RadiantSeed, usize) {
    let mut cand = base.clone();
    let corpus_raw = counts_to_corpus_raw(counts, min_df, min_purity_q14, max_tokens);
    let (lex, posts) =
        build_precision_gated_lexicon(canon_raw.to_vec(), corpus_raw, min_purity_q14);
    let added = lex.len().saturating_sub(base.lexicon.len());
    cand.lexicon = lex;
    cand.postings = posts;
    (cand, added)
}

// =============================================================================
// 5. REAL-RUST OOS EVALUATION SUITE (DISPATCH + RED-TEAM + HINDCASTS)
// =============================================================================

const BENCH_DISPATCH_CLAUSES: &[(&str, FieldId)] = &[
    (
        "Military coup overthrows elected prime minister in West African capital",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Multilateral arms control treaty suspended amid diplomatic ambassador expulsions",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Sanctions coalition freezes sovereign reserves and restricts diplomatic recognition",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Constitutional crisis deadlocks parliament over emergency decree authority",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Border demarcation treaty collapses between rival regional ministries",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Coalition summit fractures over mutual defense pact accession terms",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Regional security bloc imposes embargo following contested regime transition",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Sovereignty dispute escalates at diplomatic assembly over territorial waters",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Central bank emergency liquidity facility intervenes to halt interbank repo freeze",
        FieldId::EconomyMonetary,
    ),
    (
        "Sovereign bond yields surge as currency devaluation triggers IMF bailout talks",
        FieldId::EconomyMonetary,
    ),
    (
        "Regional bank failures spark deposit runs and commercial credit contraction",
        FieldId::EconomyMonetary,
    ),
    (
        "Hyperinflation erodes household purchasing power after monetary peg collapse",
        FieldId::EconomyMonetary,
    ),
    (
        "Corporate bond defaults spread across leveraged real estate developers",
        FieldId::EconomyMonetary,
    ),
    (
        "Capital controls imposed after foreign exchange reserves fall below import cover",
        FieldId::EconomyMonetary,
    ),
    (
        "Yield curve inversion deepens amid stagflation and fiscal deficit downgrades",
        FieldId::EconomyMonetary,
    ),
    (
        "Sovereign debt restructuring stalls as Paris Club and bondholders deadlock",
        FieldId::EconomyMonetary,
    ),
    (
        "Natural gas pipeline curtailment forces industrial electricity rationing",
        FieldId::EnergyMaterials,
    ),
    (
        "Crude oil embargo spikes refinery margins and strategic petroleum drawdowns",
        FieldId::EnergyMaterials,
    ),
    (
        "Rolling blackouts hit regional transmission grid during heatwave peak load",
        FieldId::EnergyMaterials,
    ),
    (
        "Cobalt and lithium refining bottleneck delays grid battery storage deployment",
        FieldId::EnergyMaterials,
    ),
    (
        "Nuclear reactor fleet outage tightens baseload power supply across interconnectors",
        FieldId::EnergyMaterials,
    ),
    (
        "LNG terminal explosion disrupts maritime gas liquefaction cargoes",
        FieldId::EnergyMaterials,
    ),
    (
        "Rare earth export quota squeezes permanent magnet and wind turbine manufacturers",
        FieldId::EnergyMaterials,
    ),
    (
        "Transformer shortage slows high-voltage transmission substation repairs",
        FieldId::EnergyMaterials,
    ),
    (
        "Multi-year drought depletes reservoir aquifers and cuts cereal harvest yields",
        FieldId::ClimateWaterFood,
    ),
    (
        "Grain export ban triggers wheat and rice price surge across importing nations",
        FieldId::ClimateWaterFood,
    ),
    (
        "Severe monsoon flooding inundates delta farmland and destroys standing crops",
        FieldId::ClimateWaterFood,
    ),
    (
        "Fertilizer nitrogen shortage lowers maize productivity and raises famine risk",
        FieldId::ClimateWaterFood,
    ),
    (
        "Extreme heat dome stresses irrigation basins and accelerates glacier melt",
        FieldId::ClimateWaterFood,
    ),
    (
        "Locust swarms devastate East African pastureland worsening acute undernourishment",
        FieldId::ClimateWaterFood,
    ),
    (
        "Coral reef bleaching and marine heatwave collapse coastal fishery catches",
        FieldId::ClimateWaterFood,
    ),
    (
        "Wildfire smoke and severe soil aridification damage continental wheat belts",
        FieldId::ClimateWaterFood,
    ),
    (
        "Export controls on extreme ultraviolet lithography constrain frontier AI clusters",
        FieldId::AiSpace,
    ),
    (
        "Low-Earth orbit satellite collision generates hazardous orbital debris shell",
        FieldId::AiSpace,
    ),
    (
        "Reusable heavy-lift orbital rocket cuts launch cost per kilogram to LEO",
        FieldId::AiSpace,
    ),
    (
        "Semiconductor foundry cleanroom halt delays advanced GPU accelerator wafers",
        FieldId::AiSpace,
    ),
    (
        "Autonomous AI model deployment triggers datacenter gigawatt compute race",
        FieldId::AiSpace,
    ),
    (
        "Geomagnetic solar storm degrades GNSS navigation and LEO constellation drag",
        FieldId::AiSpace,
    ),
    (
        "Subsea fiber optic cable break isolates regional cloud compute datacenters",
        FieldId::AiSpace,
    ),
    (
        "Hyperscale AI training cluster power demand outstrips utility grid capacity",
        FieldId::AiSpace,
    ),
    (
        "Novel respiratory pathogen overwhelms intensive care units forcing quarantine",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Antibiotic resistance surge complicates hospital infection control protocols",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Total fertility rate falls below replacement accelerating workforce aging",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Cholera outbreak spreads across displaced camps after sanitation failure",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Excess mortality spikes during winter respiratory epidemic wave",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Vaccine cold-chain disruption slows immunization against hemorrhagic fever",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Life expectancy drops sharply amid synthetic opioid overdose epidemic",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Elderly dependency ratio strains national pension and hospital staffing",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Anti-ship missile strikes force container vessels to reroute around Cape",
        FieldId::ConflictCorridors,
    ),
    (
        "Artillery shelling intensifies along ceasefire line as armored brigades advance",
        FieldId::ConflictCorridors,
    ),
    (
        "Naval blockade halts bulk grain and oil tankers transiting strategic strait",
        FieldId::ConflictCorridors,
    ),
    (
        "Drone barrages target port cranes and railway logistics depots overnight",
        FieldId::ConflictCorridors,
    ),
    (
        "Cross-border insurgency seizes highway corridor cutting regional freight transit",
        FieldId::ConflictCorridors,
    ),
    (
        "Maritime insurance premiums triple after mines detected in shipping lane",
        FieldId::ConflictCorridors,
    ),
    (
        "Airspace closure grounds transcontinental air cargo corridors during airstrikes",
        FieldId::ConflictCorridors,
    ),
    (
        "Ceasefire violation triggers mobilization of reserve divisions along frontier",
        FieldId::ConflictCorridors,
    ),
    (
        "Coordinated deepfake disinformation campaign targets election commission credibility",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Nationwide internet shutdown blocks independent journalists during street protests",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Zero-day ransomware exploits compromise municipal public administration networks",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Affective political polarization erodes judicial legitimacy and civic trust",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "State media censorship purge closes opposition broadcasters ahead of referendum",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Botnet influence operation amplifies sectarian rumors sparking urban unrest",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Whistleblower leak exposes mass surveillance weakening public institutional trust",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Critical software vulnerability actively exploited across government portals",
        FieldId::InfoNarrativeLegitimacy,
    ),
];

const NOISE_REDTEAM_TRAPS: &[&str] = &[
    "Champions League striker scores stoppage time hat trick in Wembley final",
    "Hollywood summer blockbuster breaks box office records ahead of Oscars",
    "Pop superstar announces stadium world tour after platinum album debut",
    "Formula One driver wins pole position at Monaco Grand Prix qualifying",
    "Michelin chef unveils autumn truffle risotto tasting menu in Paris",
    "NBA guard signs five year contract extension after playoff MVP award",
    "Tour de France peloton climbs Alpine mountain stage sprint finish",
    "Premier League football club appoints new head coach after transfer window",
    "Tennis grand slam finalist wins five set tiebreak at Roland Garros",
    "Grammy winning jazz quartet releases live vinyl concert album",
    "Fashion week runway showcases minimalist silk evening gowns in Milan",
    "Local aquarium welcomes newborn penguin chick in Antarctic exhibit",
    "Rare Stradivarius baroque violin sells at Geneva fine art auction",
    "Fantasy RPG video game studio delays release date to polish quests",
    "Celebrity wedding photo shoot trends across gossip magazine covers",
    "NHL goaltender posts shutout overtime win in Stanley Cup semifinal",
    "Botanical garden celebrates blooming of rare tropical orchid flower",
    "Cricket test match delayed by rain at Lord stadium pavilion",
    "Box office superhero sequel tops weekend cinema ticket rankings",
    "Rugby six nations championship kicks off under floodlights in Dublin",
    "Baseball pitcher throws no-hitter ninth inning shutout victory",
    "Olympic gymnast wins gold medal on balance beam apparatus",
    "Golf Masters tournament leaderboard tightens on Augusta back nine",
    "Soap opera actress joins reality television baking competition cast",
];

const OOS_HINDCAST_DISPATCHES: &[(&str, &str, FieldId)] = &[
    (
        "1914",
        "Interlocking alliance ultimatums collapse diplomacy across continental capitals",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "1914",
        "Railway mobilization sends artillery divisions across frontier corridors into war",
        FieldId::ConflictCorridors,
    ),
    (
        "1914",
        "Stock exchanges close amid gold convertibility panic and interbank liquidity freeze",
        FieldId::EconomyMonetary,
    ),
    (
        "1914",
        "Wartime censorship decrees suppress newspapers and intensify nationalist propaganda",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "1929",
        "Margin liquidation spirals trigger cascading bank failures and credit deflation",
        FieldId::EconomyMonetary,
    ),
    (
        "1929",
        "Protectionist tariff walls dismantle multilateral trade treaties and diplomacy",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "1929",
        "Multi-year drought and topsoil erosion devastate continental wheat harvests",
        FieldId::ClimateWaterFood,
    ),
    (
        "1929",
        "Mass unemployment unrest erodes parliamentary legitimacy amid radical broadcasts",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "1973",
        "Petroleum exporters impose crude oil embargo quadrupling prices and fuel rationing",
        FieldId::EnergyMaterials,
    ),
    (
        "1973",
        "Armored crossings of Suez Canal and Golan Heights escalate into regional war",
        FieldId::ConflictCorridors,
    ),
    (
        "1973",
        "Stagflation and floating currency turbulence erode central bank reserves",
        FieldId::EconomyMonetary,
    ),
    (
        "1973",
        "Grain harvest failures tighten global cereal inventories and food inflation",
        FieldId::ClimateWaterFood,
    ),
    (
        "1997",
        "Thai baht peg collapse sparks currency devaluation across ASEAN economies",
        FieldId::EconomyMonetary,
    ),
    (
        "1997",
        "Indonesian rupiah crash forces IMF austerity and Jakarta regime transition",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "1997",
        "El Nino severe drought ignites Borneo peatland fires choking regional airsheds",
        FieldId::ClimateWaterFood,
    ),
    (
        "1997",
        "Corporate insolvencies halt Korean semiconductor fab expansion and memory output",
        FieldId::AiSpace,
    ),
    (
        "2008",
        "Subprime mortgage losses freeze interbank repo liquidity collapsing banks",
        FieldId::EconomyMonetary,
    ),
    (
        "2008",
        "Rice and wheat export bans spark urban bread riots across Haiti Egypt Bangladesh",
        FieldId::ClimateWaterFood,
    ),
    (
        "2008",
        "Crude oil spikes strain refining capacity and electric utility grids",
        FieldId::EnergyMaterials,
    ),
    (
        "2008",
        "Caucasus ceasefire collapses as armored columns enter regional transit corridor",
        FieldId::ConflictCorridors,
    ),
    (
        "2011",
        "Street protests topple autocracies via viral social media coordination",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "2011",
        "Tsunami floods Fukushima nuclear reactors forcing thermal power grid shutdowns",
        FieldId::EnergyMaterials,
    ),
    (
        "2011",
        "Civil war and airstrikes sever Mediterranean crude export maritime corridors",
        FieldId::ConflictCorridors,
    ),
    (
        "2011",
        "Sovereign bond yields surge across peripheral treasuries threatening union treaties",
        FieldId::EconomyMonetary,
    ),
    (
        "2020",
        "Novel respiratory coronavirus overwhelms hospital wards prompting lockdowns",
        FieldId::DemographicsBioHealth,
    ),
    (
        "2020",
        "Container port closures and grounded air cargo paralyze maritime freight corridors",
        FieldId::ConflictCorridors,
    ),
    (
        "2020",
        "Central banks launch emergency quantitative easing to avert credit freeze",
        FieldId::EconomyMonetary,
    ),
    (
        "2020",
        "Viral vaccine disinformation polarizes health compliance and weakens civic trust",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "2022",
        "Black Sea naval blockade halts wheat and fertilizer shipments raising famine risk",
        FieldId::ClimateWaterFood,
    ),
    (
        "2022",
        "Pipeline sabotage and gas curtailment force European industrial power rationing",
        FieldId::EnergyMaterials,
    ),
    (
        "2022",
        "Extreme ultraviolet lithography export controls restrict frontier AI clusters",
        FieldId::AiSpace,
    ),
    (
        "2022",
        "Coordinated central bank reserve freezes redraw sovereign sanctions diplomacy",
        FieldId::GeopoliticsStatecraft,
    ),
];

#[derive(Clone, Copy, Debug)]
struct EvalScore {
    dispatch_ok: usize,
    dispatch_n: usize,
    dispatch_margin_q14: i32,
    noise_fp: usize,
    noise_n: usize,
    hindcast_ok: usize,
    hindcast_n: usize,
    hindcast_margin_q14: i32,
    hindcast_node_hits: usize,
}

fn evaluate_seed_real_rust(seed: &RadiantSeed) -> EvalScore {
    let mut d_ok = 0usize;
    let mut d_marg_sum = 0i64;
    for &(clause, truth) in BENCH_DISPATCH_CLAUSES {
        let proj = seed.project_text(clause);
        let pred = proj.primary_field();
        let w_true = proj.weight_q14(truth) as i64;
        let mut best_other = 0i64;
        for f in FieldId::ALL {
            if f != truth {
                best_other = best_other.max(proj.weight_q14(f) as i64);
            }
        }
        if pred == truth {
            d_ok += 1;
        }
        d_marg_sum += w_true - best_other;
    }

    let mut noise_fp = 0usize;
    for &trap in NOISE_REDTEAM_TRAPS {
        if classify_noise(trap).is_pass() {
            let proj = seed.project_text(trap);
            if proj != FieldProjection::uniform() {
                noise_fp += 1;
            }
        }
    }

    let mut h_ok = 0usize;
    let mut h_marg_sum = 0i64;
    let mut h_hits = 0usize;
    for &(_yr, clause, truth) in OOS_HINDCAST_DISPATCHES {
        let proj = seed.project_text(clause);
        let pred = proj.primary_field();
        let w_true = proj.weight_q14(truth) as i64;
        let mut best_other = 0i64;
        for f in FieldId::ALL {
            if f != truth {
                best_other = best_other.max(proj.weight_q14(f) as i64);
            }
        }
        if pred == truth {
            h_ok += 1;
        }
        h_marg_sum += w_true - best_other;
        h_hits += seed.activate_nodes(clause).len();
    }

    EvalScore {
        dispatch_ok: d_ok,
        dispatch_n: BENCH_DISPATCH_CLAUSES.len(),
        dispatch_margin_q14: (d_marg_sum / (BENCH_DISPATCH_CLAUSES.len() as i64)) as i32,
        noise_fp,
        noise_n: NOISE_REDTEAM_TRAPS.len(),
        hindcast_ok: h_ok,
        hindcast_n: OOS_HINDCAST_DISPATCHES.len(),
        hindcast_margin_q14: (h_marg_sum / (OOS_HINDCAST_DISPATCHES.len() as i64)) as i32,
        hindcast_node_hits: h_hits,
    }
}

// =============================================================================
// 6. 8-CRISIS DYNAMIC HINDCAST & LONG-TERM STABILITY STRESS BENCH (BRICKS 4-6)
// =============================================================================

struct HistoricalEpisode {
    name: &'static str,
    primary_axis: usize,
    secondary_axis: usize,
    shock_profile: [i32; NUM_FIELDS],
}

const HISTORICAL_EPISODES: &[HistoricalEpisode] = &[
    HistoricalEpisode {
        name: "1914 July Crisis & Continental War",
        primary_axis: 6,
        secondary_axis: 0,
        shock_profile: [12_288, 9_830, 4_096, 3_277, 0, 4_096, 15_564, 9_830],
    },
    HistoricalEpisode {
        name: "1929 Credit Deflation & Dust Bowl",
        primary_axis: 1,
        secondary_axis: 3,
        shock_profile: [8_192, 15_564, 3_277, 11_469, 0, 3_277, 3_277, 9_830],
    },
    HistoricalEpisode {
        name: "1973 Petroleum Embargo & Conflict",
        primary_axis: 2,
        secondary_axis: 1,
        shock_profile: [9_830, 11_469, 15_564, 8_192, 0, 1_638, 12_288, 4_915],
    },
    HistoricalEpisode {
        name: "1997 Asian Currency Contagion",
        primary_axis: 1,
        secondary_axis: 0,
        shock_profile: [10_650, 14_746, 4_096, 8_192, 6_554, 2_458, 3_277, 6_554],
    },
    HistoricalEpisode {
        name: "2008 Global Credit & Food Shock",
        primary_axis: 1,
        secondary_axis: 3,
        shock_profile: [6_554, 15_564, 10_650, 12_288, 2_458, 1_638, 6_554, 6_554],
    },
    HistoricalEpisode {
        name: "2011 Protest Wave & Nuclear Outage",
        primary_axis: 7,
        secondary_axis: 2,
        shock_profile: [11_469, 8_192, 13_107, 9_830, 2_458, 3_277, 10_650, 14_746],
    },
    HistoricalEpisode {
        name: "2020 Global Pandemic & Supply Freeze",
        primary_axis: 5,
        secondary_axis: 6,
        shock_profile: [7_373, 12_288, 6_554, 6_554, 4_915, 15_564, 13_107, 10_650],
    },
    HistoricalEpisode {
        name: "2022 Energy, Grain & Sanctions Shock",
        primary_axis: 6,
        secondary_axis: 2,
        shock_profile: [12_288, 9_830, 14_746, 13_107, 9_830, 2_458, 15_564, 10_650],
    },
];

fn run_8_crisis_dynamic_hindcast(seed: &RadiantSeed) -> Result<(), String> {
    println!("\n=== POST-FORGE 8-CRISIS DYNAMIC HINDCAST (REAL RUST BRICKS 4->5->6) ===");
    let mut all_pass = true;
    for ep in HISTORICAL_EPISODES {
        let mut dyn_eng = DynamicsEngine::new();
        let mut inf_eng = InferenceEngine::from_seed(seed);
        let mut sec_eng = SecularEngine::new();

        let mut calm_p = 0i16;
        for w in 0..12u64 {
            let inp = HawkesInput {
                shock_q14: [512; NUM_FIELDS],
                damper_q14: [1_024; NUM_FIELDS],
                timestamp_epoch: 1_700_000_000 + w * 604_800,
            };
            let d = dyn_eng.step(seed, &inp);
            let inf = inf_eng.step_dynamics(seed, &d, 13_107);
            let _sec = sec_eng.step(seed, &d, &inf);
            calm_p = inf.field_probs_q14(ep.primary_axis)[2]
                .saturating_add(inf.field_probs_q14(ep.primary_axis)[3]);
        }

        let mut peak_p = 0i16;
        let mut peak_s = 0i16;
        let mut law1_ok = true;
        for w in 12..20u64 {
            let inp = HawkesInput {
                shock_q14: ep.shock_profile,
                damper_q14: [256; NUM_FIELDS],
                timestamp_epoch: 1_700_000_000 + w * 604_800,
            };
            let d = dyn_eng.step(seed, &inp);
            let inf = inf_eng.step_dynamics(seed, &d, 14_746);
            let _sec = sec_eng.step(seed, &d, &inf);
            for f in 0..NUM_FIELDS {
                if inf.field_probs_q14(f)[3] > LAW1_RUPTURE_CEILING_Q14 {
                    law1_ok = false;
                }
            }
            peak_p = peak_p.max(
                inf.field_probs_q14(ep.primary_axis)[2]
                    .saturating_add(inf.field_probs_q14(ep.primary_axis)[3]),
            );
            peak_s = peak_s.max(
                inf.field_probs_q14(ep.secondary_axis)[2]
                    .saturating_add(inf.field_probs_q14(ep.secondary_axis)[3]),
            );
        }

        let mut recov_p = peak_p;
        for w in 20..36u64 {
            let inp = HawkesInput {
                shock_q14: [256; NUM_FIELDS],
                damper_q14: [4_096; NUM_FIELDS],
                timestamp_epoch: 1_700_000_000 + w * 604_800,
            };
            let d = dyn_eng.step(seed, &inp);
            let inf = inf_eng.step_dynamics(seed, &d, 13_107);
            let _sec = sec_eng.step(seed, &d, &inf);
            recov_p = inf.field_probs_q14(ep.primary_axis)[2]
                .saturating_add(inf.field_probs_q14(ep.primary_axis)[3]);
        }

        let ok = law1_ok && peak_p > calm_p + 1_638 && peak_s > calm_p && recov_p < peak_p;
        if !ok {
            all_pass = false;
        }
        println!(
            "  [{}] {:38} | calm={:5} -> peak_p={:5} peak_s={:5} -> recov={:5} | Law1={}",
            if ok { "PASS" } else { "FAIL" },
            ep.name,
            calm_p,
            peak_p,
            peak_s,
            recov_p,
            if law1_ok { "OK" } else { "VIOLATION" }
        );
    }
    if !all_pass {
        return Err(String::from("dynamic historical hindcast check failed"));
    }
    Ok(())
}

/// Runs a deterministic multi-decade continuous stability bench (`ticks` simulated weeks)
/// exercising calm regimes, compound multi-axis shocks, silent-sensor starvation (Law 1
/// abstention), and damper recovery, plus bit-exact determinism cross-check.
fn run_long_term_stability_bench(seed: &RadiantSeed, ticks: u64) -> Result<(), String> {
    if ticks == 0 {
        return Ok(());
    }
    let mut dyn_eng = DynamicsEngine::new();
    let mut inf_eng = InferenceEngine::from_seed(seed);
    let mut sec_eng = SecularEngine::new();

    let mut max_rupture_seen = 0i16;
    let mut max_simplex_err = 0i32;
    let mut starvation_ticks = 0u64;
    let mut last_k100 = 0i32;
    let mut last_c50 = 0u32;
    let mut checksum = 0u64;

    let mut prng = 0x5EED_CAFE_BABE_1337u64;
    let next_u64 = |st: &mut u64| -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for t in 0..ticks {
        let phase = t % 200;
        let mut shock = [0i32; NUM_FIELDS];
        let mut damper = [0i32; NUM_FIELDS];
        let obs_conf: i16;

        if phase >= 160 && phase < 176 {
            // Silent sensor blackout -> must trigger epistemic starvation abstention
            obs_conf = 512;
            starvation_ticks += 1;
        } else if phase >= 80 && phase < 96 {
            // Compound multi-axis stress burst
            obs_conf = 14_746;
            for f in 0..NUM_FIELDS {
                let r = (next_u64(&mut prng) % 14_000) as i32;
                shock[f] = 2_048 + r;
                damper[f] = 512;
            }
        } else {
            // Normal stochastic planetary background + active dampers
            obs_conf = 13_107;
            for f in 0..NUM_FIELDS {
                shock[f] = (next_u64(&mut prng) % 1_600) as i32;
                damper[f] = 1_024 + (next_u64(&mut prng) % 2_048) as i32;
            }
        }

        let inp = HawkesInput {
            shock_q14: shock,
            damper_q14: damper,
            timestamp_epoch: 1_700_000_000 + t * 604_800,
        };
        let d = dyn_eng.step(seed, &inp);
        let inf = inf_eng.step_dynamics(seed, &d, obs_conf);
        let sec = sec_eng.step(seed, &d, &inf);

        for f in 0..NUM_FIELDS {
            let pr = inf.field_probs_q14(f);
            let mut sum = 0i32;
            for &p in &pr {
                if p < 0 || p > Q14_ONE as i16 {
                    return Err(format!(
                        "stability tick {t} field {f}: prob out of bounds {p}"
                    ));
                }
                sum += p as i32;
            }
            let err = (sum - Q14_ONE).abs();
            if err > max_simplex_err {
                max_simplex_err = err;
            }
            if err > 8 {
                return Err(format!("stability tick {t} field {f}: simplex sum={sum}"));
            }
            if pr[3] > LAW1_RUPTURE_CEILING_Q14 {
                return Err(format!(
                    "Law 1 violation at tick {t} field {f}: P_rupture={} > {LAW1_RUPTURE_CEILING_Q14}",
                    pr[3]
                ));
            }
            if pr[3] > max_rupture_seen {
                max_rupture_seen = pr[3];
            }
            checksum = checksum.rotate_left(7) ^ (pr[3] as u64);
        }

        last_k100 = sec.kardashev_100y_q14();
        last_c50 = sec.c_leo_50y_usd();
        if last_k100 < 8_192 || last_k100 > 32_768 {
            return Err(format!(
                "stability tick {t}: K(100Y) out of physical bounds {last_k100}"
            ));
        }
        if last_c50 == 0 || last_c50 > 100_000 {
            return Err(format!(
                "stability tick {t}: C_LEO(50Y) out of bounds {last_c50}"
            ));
        }
    }

    // Verify 0-LSB deterministic reproducibility on a 64-tick shadow replay
    let mut d1 = DynamicsEngine::new();
    let mut i1 = InferenceEngine::from_seed(seed);
    let mut d2 = DynamicsEngine::new();
    let mut i2 = InferenceEngine::from_seed(seed);
    for w in 0..64u64 {
        let inp = HawkesInput {
            shock_q14: [(w as i32 * 197) % 9_000; NUM_FIELDS],
            damper_q14: [1_536; NUM_FIELDS],
            timestamp_epoch: 1_750_000_000 + w * 604_800,
        };
        let s1 = d1.step(seed, &inp);
        let r1 = i1.step_dynamics(seed, &s1, 13_107);
        let s2 = d2.step(seed, &inp);
        let r2 = i2.step_dynamics(seed, &s2, 13_107);
        for f in 0..NUM_FIELDS {
            if r1.field_probs_q14(f) != r2.field_probs_q14(f) {
                return Err(format!("determinism mismatch at replay step {w} field {f}"));
            }
        }
    }

    println!(
        "\n[STABILITY] {} continuous ticks PASS | max_P_rupture={}/16384 (<= {LAW1_RUPTURE_CEILING_Q14}) | \
         max_simplex_err={} LSB | starvation_ticks={} | K(100Y)={}/16384 | C_LEO(50Y)=${}/kg | 0-LSB deterministic | chk={:016x}",
        ticks, max_rupture_seen, max_simplex_err, starvation_ticks, last_k100, last_c50, checksum,
    );
    Ok(())
}

// =============================================================================
// 7. SPINOR CENTROID OPTIMIZATION & MAIN ORCHESTRATOR
// =============================================================================

fn optimize_field_centroids(seed: &mut RadiantSeed) {
    let mut accum = [const { SpinorAccumulator::new() }; NUM_FIELDS];
    for f in FieldId::ALL {
        let idx = f.index();
        accum[idx].add_weighted(&GhrrVector::from_label(f.label().as_bytes()), 16_384);
    }
    for node in &seed.nodes {
        accum[node.primary.index()].add_weighted(&node.spinor, 8_192);
    }
    for proto in &seed.analogs {
        let w = (proto.severity_q14 as i32).clamp(2_048, 8_192);
        accum[proto.primary.index()].add_weighted(&proto.spinor, w);
    }
    for f in 0..NUM_FIELDS {
        seed.genome.field_centroids[f] = accum[f].finalize();
    }

    let mut max_abs_cos = 0i16;
    for i in 0..NUM_FIELDS {
        for j in (i + 1)..NUM_FIELDS {
            let c = seed.genome.field_centroids[i]
                .similarity_q14(&seed.genome.field_centroids[j])
                .abs();
            if c > max_abs_cos {
                max_abs_cos = c;
            }
        }
    }
    println!(
        "[SPINORS] Optimized 8 SU(2)^256 field_centroids from {} nodes + {} analogs | max pairwise |cos|={}/16384",
        seed.nodes.len(),
        seed.analogs.len(),
        max_abs_cos,
    );
}

fn eval_analog_retrieval(s: &RadiantSeed) -> (usize, usize, i32) {
    let mut hits = 0usize;
    let mut total = 0usize;
    let mut cos_sum = 0i64;
    for &(_yr, clause, truth) in OOS_HINDCAST_DISPATCHES {
        let q = encode_salient_spinor(clause);
        for (idx, cos_q14) in s.nearest_analogs(&q, 3) {
            total += 1;
            if s.analogs[idx].primary == truth {
                hits += 1;
                cos_sum += cos_q14 as i64;
            }
        }
    }
    let mean_cos = if hits > 0 {
        (cos_sum / (hits as i64)) as i32
    } else {
        0
    };
    (hits, total, mean_cos)
}

fn push_pool_balanced(
    target: &mut RadiantSeed,
    pool: &[CandidateAnalog],
    max_total: usize,
) -> [usize; NUM_FIELDS] {
    let mut per_axis = [0usize; NUM_FIELDS];
    for a in &target.analogs {
        per_axis[a.primary.index()] += 1;
    }
    let per_axis_cap = (max_total / NUM_FIELDS).max(16);
    for c in pool {
        if target.analogs.len() >= max_total {
            break;
        }
        let ax = c.primary.index();
        if per_axis[ax] >= per_axis_cap {
            continue;
        }
        let spinor = encode_salient_spinor(&c.text_for_spinor);
        let ref_hash =
            fnv1a_64(format!("{}|{}|{}", c.kind as u8, c.era_year, c.text_for_spinor).as_bytes());
        let proj = target.project_text(&c.text_for_spinor);
        let proto = AnalogPrototype {
            ref_hash,
            primary: c.primary,
            projection: if proj == FieldProjection::uniform() {
                FieldProjection::one_hot(c.primary)
            } else {
                proj
            },
            provenance: c.provenance,
            kind: c.kind,
            era_year: c.era_year,
            severity_q14: c.severity_q14,
            label_off: 0,
            label_len: 0,
            spinor,
        };
        if target.try_push_analog_max_margin(proto, &c.label, MAX_MARGIN_COS_Q14) {
            per_axis[ax] += 1;
        }
    }
    per_axis
}

fn run_forge(cfg: &ForgeConfig) -> Result<(), String> {
    let now_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_796_000_000);

    let mut seed = RadiantSeed::from_canonical_mechanisms(now_epoch);
    let (canon_raw, canon_hashes) = extract_canonical_raw_triples(&seed);

    println!("=== THE RADIANT — NEUTRAL SCHEMA-DRIVEN SEED FORGE (PURE INTEGER RUST) ===");
    println!(
        "[CANONICAL] nodes={} edges={} lexicon={} postings={}",
        seed.nodes.len(),
        seed.edges.len(),
        seed.lexicon.len(),
        seed.postings.len(),
    );

    if let Some(ref pjson) = cfg.priors_json {
        apply_layer1_priors_json(&mut seed, pjson)?;
    } else {
        println!(
            "[LAYER-1] No --priors-json supplied; keeping canonical EmpiricalPriors defaults."
        );
    }

    let base_eval = evaluate_seed_real_rust(&seed);
    println!(
        "[BASELINE] Dispatch={}/{} (marg={:+}) | NoiseFP={}/{} | Hindcast={}/{} (marg={:+}, hits={})",
        base_eval.dispatch_ok,
        base_eval.dispatch_n,
        base_eval.dispatch_margin_q14,
        base_eval.noise_fp,
        base_eval.noise_n,
        base_eval.hindcast_ok,
        base_eval.hindcast_n,
        base_eval.hindcast_margin_q14,
        base_eval.hindcast_node_hits,
    );

    let mut admitted_counts: TokenVarCounts = HashMap::new();
    let mut sub_analogs_cand: Vec<CandidateAnalog> = Vec::new();

    // Optional per-document full-body OOS ablation across any user-supplied --corpus-dir
    for cdir in &cfg.corpus_dirs {
        let docs = scan_generic_corpus_dir(cdir, &seed, &canon_hashes);
        let mut kept = 0usize;
        let mut pruned = 0usize;
        println!(
            "\n=== REAL-RUST PER-DOCUMENT OOS ABLATION ({} files) ===",
            docs.len()
        );
        for d in &docs {
            let (cand, added) = build_seed_with_extra_lexicon(
                &seed,
                &canon_raw,
                &d.counts,
                4,
                cfg.min_purity_q14,
                1_500,
            );
            let ev = evaluate_seed_real_rust(&cand);
            let no_reg = ev.dispatch_ok >= base_eval.dispatch_ok
                && ev.noise_fp == 0
                && ev.hindcast_ok >= base_eval.hindcast_ok
                && ev.dispatch_margin_q14 >= base_eval.dispatch_margin_q14 - 32
                && ev.hindcast_margin_q14 >= base_eval.hindcast_margin_q14 - 32;
            let adds_val = added >= 10
                && (ev.hindcast_ok > base_eval.hindcast_ok
                    || ev.dispatch_ok > base_eval.dispatch_ok
                    || ev.hindcast_margin_q14 > base_eval.hindcast_margin_q14
                    || ev.dispatch_margin_q14 > base_eval.dispatch_margin_q14
                    || ev.hindcast_node_hits > base_eval.hindcast_node_hits);
            if no_reg && adds_val {
                kept += 1;
                merge_counts(&mut admitted_counts, &d.counts);
                println!(
                    "  [KEEP ] {:18} | ch={:4} kept={:4} +tok={:4} | Disp={}/{}({:+}) | FP=0/{} | HC={}/{}({:+})",
                    &d.id[..d.id.len().min(18)],
                    d.total_chunks,
                    d.kept_chunks,
                    added,
                    ev.dispatch_ok,
                    ev.dispatch_n,
                    ev.dispatch_margin_q14,
                    ev.noise_n,
                    ev.hindcast_ok,
                    ev.hindcast_n,
                    ev.hindcast_margin_q14,
                );
            } else {
                pruned += 1;
            }
        }
        println!("[CORPUS] Verdict: {kept} KEEP / {pruned} PRUNE");
    }

    // Optional zero-leak anonymous substrate OOS ablation
    if let Some(ref sdir) = cfg.anonymous_substrate_dir {
        let (scanned, qual, admitted, sub_counts, sub_analogs) =
            scan_anonymous_substrate(sdir, &seed, &canon_hashes);
        let (cand, added) = build_seed_with_extra_lexicon(
            &seed,
            &canon_raw,
            &sub_counts,
            6,
            cfg.min_purity_q14,
            2_500,
        );
        let ev = evaluate_seed_real_rust(&cand);
        let pass = ev.dispatch_ok >= base_eval.dispatch_ok
            && ev.noise_fp == 0
            && ev.hindcast_ok >= base_eval.hindcast_ok
            && ev.dispatch_margin_q14 >= base_eval.dispatch_margin_q14
            && ev.hindcast_margin_q14 >= base_eval.hindcast_margin_q14;
        println!(
            "\n[SUBSTRATE] scanned={} qual={} admitted(geo_cap<=35%)={} +tok={} | Disp={}/{}({:+}) | FP={}/{} | HC={}/{}({:+}) -> {}",
            scanned,
            qual,
            admitted,
            added,
            ev.dispatch_ok,
            ev.dispatch_n,
            ev.dispatch_margin_q14,
            ev.noise_fp,
            ev.noise_n,
            ev.hindcast_ok,
            ev.hindcast_n,
            ev.hindcast_margin_q14,
            if pass { "KEEP (ZERO-LEAK)" } else { "PRUNE" },
        );
        if pass {
            merge_counts(&mut admitted_counts, &sub_counts);
            seed.genome.flags |= FLAG_EXTRA_SUBSTRATE;
        }
        sub_analogs_cand = sub_analogs;
    }

    // Combined precision-gated lexicon (strictly zero margin regression allowed!)
    if !admitted_counts.is_empty() {
        let (cand, added) = build_seed_with_extra_lexicon(
            &seed,
            &canon_raw,
            &admitted_counts,
            5,
            cfg.min_purity_q14,
            cfg.max_extra_tokens,
        );
        let ev = evaluate_seed_real_rust(&cand);
        if ev.dispatch_ok >= base_eval.dispatch_ok
            && ev.noise_fp == 0
            && ev.hindcast_ok >= base_eval.hindcast_ok
            && ev.dispatch_margin_q14 >= base_eval.dispatch_margin_q14
            && ev.hindcast_margin_q14 >= base_eval.hindcast_margin_q14
        {
            seed.lexicon = cand.lexicon;
            seed.postings = cand.postings;
            println!(
                "[LEXICON] ACCEPTED +{} pure tokens (total lex={}, posts={}) | Disp={}/{}({:+}) | FP=0/{} | HC={}/{}({:+})",
                added,
                seed.lexicon.len(),
                seed.postings.len(),
                ev.dispatch_ok,
                ev.dispatch_n,
                ev.dispatch_margin_q14,
                ev.noise_n,
                ev.hindcast_ok,
                ev.hindcast_n,
                ev.hindcast_margin_q14,
            );
        } else {
            println!(
                "[LEXICON] Rejected combined corpus merge -> preserving pure canonical lexicon."
            );
        }
    }

    // Load neutral schema-driven episodes TSV (factual historical crises) & ablate analog memory
    let episodes = load_episodes_tsv(&cfg.episodes_tsvs)?;
    let mut per_axis = push_pool_balanced(&mut seed, &episodes, cfg.max_analogs);
    let (ep_h, ep_t, ep_cos) = eval_analog_retrieval(&seed);
    println!(
        "\n[ANALOGS] Episodes admitted={} (per_axis={:?}) | OOS Top-3 Precision={}/{} (mean_cos={})",
        seed.analogs.len(),
        per_axis,
        ep_h,
        ep_t,
        ep_cos,
    );

    if !sub_analogs_cand.is_empty() {
        let mut cand = seed.clone();
        let pa = push_pool_balanced(&mut cand, &sub_analogs_cand, cfg.max_analogs);
        let (h, t, cos) = eval_analog_retrieval(&cand);
        let keep = h > ep_h || (h == ep_h && cos > ep_cos);
        println!(
            "[ANALOG-ABLATION] +ZeroLeak-Substrate ({} protos): OOS Top-3 Precision={}/{} (mean_cos={}) -> {}",
            cand.analogs.len(),
            h,
            t,
            cos,
            if keep { "KEEP" } else { "PRUNE" },
        );
        if keep {
            seed = cand;
            per_axis = pa;
            seed.genome.flags |= FLAG_EXTRA_SUBSTRATE;
        }
    }
    let _ = per_axis;

    // Zero-leak surface audit on every InternalSubstrate analog
    for a in &seed.analogs {
        if (!a.kind.is_surfaceable() || !a.provenance.is_surfaceable())
            && (a.label_len != 0 || a.label_off != 0)
        {
            return Err(String::from(
                "CRITICAL: InternalSubstrate leaked label bytes",
            ));
        }
    }

    optimize_field_centroids(&mut seed);
    seed.seal_gen0_anchor();
    if !seed.gen0_anchor.verify_digest() {
        return Err(String::from("Gen0Anchor BLAKE3 digest verification failed"));
    }

    // Mandatory post-forge verification: 8 historical crises + continuous stability stress test
    run_8_crisis_dynamic_hindcast(&seed)?;
    run_long_term_stability_bench(&seed, cfg.stability_ticks)?;

    let raw_bytes = seed.to_bytes();
    let decoded = RadiantSeed::from_bytes(&raw_bytes)
        .map_err(|e| format!("post-forge RDT_SD01 roundtrip failed: {e}"))?;
    if decoded.blake3_digest() != seed.blake3_digest() {
        return Err(String::from("post-forge BLAKE3 digest mismatch"));
    }

    let mut kind_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for a in &seed.analogs {
        *kind_counts.entry(a.kind as u8).or_insert(0) += 1;
    }
    println!(
        "\n[SEED-SUMMARY] RDT_SD01 raw={} bytes | string_pool={} bytes | lex={} | posts={} | analogs={} (by_kind={:?}) | Gen0=SEALED",
        raw_bytes.len(),
        seed.string_pool.len(),
        seed.lexicon.len(),
        seed.postings.len(),
        seed.analogs.len(),
        kind_counts,
    );

    if cfg.ablate_only {
        println!("[DONE] --ablate-only requested; no output file written.");
        return Ok(());
    }

    if let Some(ref out_path) = cfg.out_path {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        if cfg.encrypt {
            let mut pass = env::var(&cfg.passphrase_env)
                .map_err(|_| format!("--encrypt requires env var {}", cfg.passphrase_env))?
                .into_bytes();
            let params = if cfg.kdf_fast {
                KdfParams {
                    mem_kib: 128,
                    passes: 2,
                }
            } else {
                KdfParams::default()
            };
            let env_bytes = seal_encrypted_envelope(&raw_bytes, &pass, params)
                .map_err(|e| format!("RDT_ENC1 seal failed: {e}"))?;
            let verified = open_encrypted_envelope(&env_bytes, &pass)
                .map_err(|e| format!("RDT_ENC1 verify open failed: {e}"))?;
            if verified.as_slice() != raw_bytes.as_slice() {
                zeroize_bytes(&mut pass);
                return Err(String::from("RDT_ENC1 verify plaintext mismatch"));
            }
            zeroize_bytes(&mut pass);
            fs::write(out_path, &env_bytes)
                .map_err(|e| format!("write {}: {e}", out_path.display()))?;
            println!(
                "[WRITE] Sealed ENCRYPTED RDT_ENC1 seed ({} bytes, KDF={} KiB x {} passes) -> {}",
                env_bytes.len(),
                params.mem_kib,
                params.passes,
                out_path.display()
            );
        } else {
            fs::write(out_path, &raw_bytes)
                .map_err(|e| format!("write {}: {e}", out_path.display()))?;
            println!(
                "[WRITE] Sealed PUBLIC RDT_SD01 seed ({} bytes) -> {}",
                raw_bytes.len(),
                out_path.display()
            );
        }
    } else {
        println!("[DONE] No --out path specified; dry-run verification succeeded.");
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse_args().and_then(|cfg| run_forge(&cfg)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[FORGE ERROR] {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_baseline_dispatch_hindcast_and_stability_pass() {
        let mut seed = RadiantSeed::from_canonical_mechanisms(1_796_000_000);
        let ev = evaluate_seed_real_rust(&seed);
        assert!(
            ev.dispatch_ok >= 58,
            "Canonical dispatch too low: {}/{}",
            ev.dispatch_ok,
            ev.dispatch_n
        );
        assert_eq!(
            ev.noise_fp, 0,
            "Zero sport/celebrity false positives allowed"
        );
        assert!(
            ev.hindcast_ok >= 26,
            "OOS hindcast dispatch too low: {}/{}",
            ev.hindcast_ok,
            ev.hindcast_n
        );
        optimize_field_centroids(&mut seed);
        seed.seal_gen0_anchor();
        run_8_crisis_dynamic_hindcast(&seed).expect("8-crisis dynamic hindcast must pass");
        run_long_term_stability_bench(&seed, 1_000).expect("1000-tick stability must pass");
    }

    #[test]
    fn pure_integer_json_parser_and_axis_codes_work() {
        let sample = r#"{"a": -42, "arr": [[1, -2], [3, 4]]}"#;
        assert_eq!(parse_json_i64(sample, "a").unwrap(), -42);
        assert_eq!(
            parse_json_int_array(sample, "arr", 4).unwrap(),
            vec![1, -2, 3, 4]
        );
        assert_eq!(parse_axis_code("GEO"), Some(FieldId::GeopoliticsStatecraft));
        assert_eq!(parse_axis_code("AIS"), Some(FieldId::AiSpace));
        assert_eq!(
            parse_axis_code("INF"),
            Some(FieldId::InfoNarrativeLegitimacy)
        );
    }
}
