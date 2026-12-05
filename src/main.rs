//! THE RADIANT (`0.1.0` — Prime Radiant) — Runtime: Sovereign Single-Binary Entry Point
//!
//! Pure-integer (`0` runtime floats, `0` `unsafe`) planetary & multi-planetary psychohistory
//! observatory integrating Bricks 0 through 8:
//!   - Startup OS memory hardening (`SetErrorMode`/`ProcessImageLoadPolicy` Win32, `PR_SET_DUMPABLE` Linux)
//!   - Crash-safe `.radiant.tomb` recovery & stale-sidecar hygiene (zero stray files emitted)
//!   - Transparent Godzilla-Tail seed extraction (`RDT_BND1` zero-prompt binary-bound AEAD,
//!     `RDT_ENC1` passphrase AEAD, and `RDT_SD01` open-source plaintext) with 2D-RS(255,223) healing
//!   - Exact `Eq. 4c` Vault stasis resumption & append-only self-tail checkpointing
//!   - Background low-priority 56-source multi-bloc Sentinel + `BFP-1`/`BFP-RF`/`BFP-UI` orchestrator
//!   - 60 FPS pure-integer 3D Prime Radiant + CRT optics + edge-reveal HUD + 4-tab Codex UI

#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

use std::env;
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use the_radiant::inference::detector::GateVerdict;
use the_radiant::ingest::truth_discovery::{ClaimDisposition, OOD_ANALOG_RESONANCE_FLOOR_Q14};
use the_radiant::math::fixed::Q14_ONE;
use the_radiant::math::linalg::spectral_radius_8x8_q14;
use the_radiant::ontology::mechanisms::BASE_HAWKES_EQUILIBRIUM_Q14;
use the_radiant::ontology::taxonomy::{FieldId, FieldProjection, NUM_FIELDS};
use the_radiant::seed::{RadiantSeed, encode_salient_spinor};
use the_radiant::sensor::bfp::{BfpDropDownSubmission, BfpRegion, decode_mains_pcm_frame};
use the_radiant::sensor::{LiveTickReport, RadiantLiveOrchestrator};
use the_radiant::ui::platform::{
    PlatformEvent, PlatformHotkey, PlatformWindow, attach_parent_console_if_present,
    set_current_thread_below_normal_priority,
};
use the_radiant::ui::radiant::PrimeRadiant;
use the_radiant::ui::telemetry::{
    BfpOverlayHit, BfpOverlayState, ChromeHit, HelpModalHit, TelemetryHud, UiGeometry,
    hit_test_bfp_overlay, hit_test_help_modal, render_bfp_dropdown_overlay,
    render_help_codex_modal, render_telemetry_hud,
};
use the_radiant::vault::armor::{ChrysalisPhase, MAX_VAULT_BYTES, SECTOR_SIZE};
use the_radiant::vault::chrysalis::{
    AttachedTailLayout, ChrysalisError, SeedTailMode, append_raw_vault_sectors,
    cleanup_stale_sidecars, extract_seed_auto, pack_godzilla_bound_file, pack_godzilla_file,
    read_raw_vault_sectors, recover_from_tomb,
};
use the_radiant::vault::crypto::{
    compile_time_release_seal, harden_process_memory, is_encrypted_envelope,
    open_encrypted_envelope, zeroize_bytes,
};
use the_radiant::vault::state::RadiantVaultState;

const WINDOW_TITLE: &str = "THE RADIANT — Prime Radiant Observatory";
const LIVE_POLL_INTERVAL_SECS: u64 = 60;
const STARTUP_POLL_FEEDS: usize = 16;
const STEADY_POLL_FEEDS: usize = 8;
const VAULT_CHECKPOINT_INTERVAL_TICKS: u64 = 12;
const TARGET_FRAME_MS: u64 = 16;

// =============================================================================
// 1. CLI PARSING
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct CliConfig {
    pack_seed_path: Option<PathBuf>,
    pack_out_path: Option<PathBuf>,
    pack_base_bin_path: Option<PathBuf>,
    pack_plaintext: bool,
    verify_seed_path: Option<PathBuf>,
    external_seed_path: Option<PathBuf>,
    bfp_rf_pcm_path: Option<PathBuf>,
    bfp_rate_hz: u32,
    bfp_nominal_mhz: i32,
    bfp_region_idx: u8,
    headless: bool,
    headless_ticks: u64,
    start_minimized: bool,
    passphrase_env: String,
    probe_udp_addr: Option<SocketAddr>,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            pack_seed_path: None,
            pack_out_path: None,
            pack_base_bin_path: None,
            pack_plaintext: false,
            verify_seed_path: None,
            external_seed_path: None,
            bfp_rf_pcm_path: None,
            bfp_rate_hz: 8_000,
            bfp_nominal_mhz: 50_000,
            bfp_region_idx: 0,
            headless: false,
            headless_ticks: 1,
            start_minimized: false,
            passphrase_env: String::from("RADIANT_SEED_KEY"),
            probe_udp_addr: None,
        }
    }
}

fn print_help() {
    println!(
        "THE RADIANT (Prime Radiant Observatory) — Sovereign Single Binary\n\
         Usage:\n\
           the-radiant                               Launch 60 FPS Prime Radiant observatory\n\
           the-radiant --minimized                   Launch minimized (0% UI render, live Sentinel)\n\
           the-radiant --headless [--ticks <N>]      Run headless closed-loop telemetry cycles\n\
           the-radiant --seed <path.rdt>             Dev/open-source fallback seed when unpacked\n\
           the-radiant --verify-seed <path.rdt>      Verify Gen0Anchor, structural zeros & stability\n\
           the-radiant --bfp-rf-pcm <raw_i16.pcm>    Decode passive 50/60 Hz mains/RF PCM frame\n\
                       [--rate-hz <8000>] [--nominal-mhz <50000>] [--region <0..7>]\n\
           the-radiant --pack-godzilla <seed.rdt> --out <packed_exe> [--base-bin <bin>] [--bind-binary | --plaintext]\n\
                       Embeds 2D-RS(255,223)+TMR seed into standalone single-binary Godzilla-Tail\n\
                       (--bind-binary default: zero-prompt RDT_BND1 ChaCha20-Poly1305 AEAD)\n\
           the-radiant --passphrase-env <VAR>        Env var for RDT_ENC1 passphrase seeds\n\
           the-radiant --probe-udp [localhost:9477]  Opt-in loopback UDP live ingest telemetry probe"
    );
}

fn parse_cli(args: &[String]) -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "--pack-godzilla" => {
                i += 1;
                cfg.pack_seed_path = Some(PathBuf::from(
                    args.get(i).ok_or("--pack-godzilla requires <seed.rdt>")?,
                ));
            }
            "--out" => {
                i += 1;
                cfg.pack_out_path = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires <output_exe>")?,
                ));
            }
            "--base-bin" => {
                i += 1;
                cfg.pack_base_bin_path = Some(PathBuf::from(
                    args.get(i).ok_or("--base-bin requires <target_bin>")?,
                ));
            }
            "--bind-binary" => cfg.pack_plaintext = false,
            "--plaintext" => cfg.pack_plaintext = true,
            "--verify-seed" => {
                i += 1;
                cfg.verify_seed_path = Some(PathBuf::from(
                    args.get(i).ok_or("--verify-seed requires <seed.rdt>")?,
                ));
            }
            "--seed" => {
                i += 1;
                cfg.external_seed_path = Some(PathBuf::from(
                    args.get(i).ok_or("--seed requires <seed.rdt>")?,
                ));
            }
            "--bfp-rf-pcm" => {
                i += 1;
                cfg.bfp_rf_pcm_path = Some(PathBuf::from(
                    args.get(i).ok_or("--bfp-rf-pcm requires <file.pcm>")?,
                ));
            }
            "--rate-hz" => {
                i += 1;
                cfg.bfp_rate_hz = args
                    .get(i)
                    .ok_or("--rate-hz requires u32")?
                    .parse()
                    .map_err(|_| "invalid --rate-hz")?;
            }
            "--nominal-mhz" => {
                i += 1;
                cfg.bfp_nominal_mhz = args
                    .get(i)
                    .ok_or("--nominal-mhz requires i32")?
                    .parse()
                    .map_err(|_| "invalid --nominal-mhz")?;
            }
            "--region" => {
                i += 1;
                cfg.bfp_region_idx = args
                    .get(i)
                    .ok_or("--region requires u8")?
                    .parse()
                    .map_err(|_| "invalid --region")?;
            }
            "--headless" => cfg.headless = true,
            "--ticks" => {
                i += 1;
                cfg.headless_ticks = args
                    .get(i)
                    .ok_or("--ticks requires u64")?
                    .parse()
                    .map_err(|_| "invalid --ticks")?;
            }
            "--minimized" => cfg.start_minimized = true,
            "--passphrase-env" => {
                i += 1;
                cfg.passphrase_env = args
                    .get(i)
                    .ok_or("--passphrase-env requires env var name")?
                    .clone();
            }
            "--probe-udp" => {
                let target = if let Some(next) = args.get(i + 1) {
                    if !next.starts_with("--") {
                        i += 1;
                        parse_loopback_udp_addr(next).ok_or_else(|| {
                            format!(
                                "--probe-udp requires a loopback target (loopback-ip:port or localhost:port), got: {next}"
                            )
                        })?
                    } else {
                        default_probe_addr()
                    }
                } else {
                    default_probe_addr()
                };
                cfg.probe_udp_addr = Some(target);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    Ok(cfg)
}

const DEFAULT_PROBE_PORT: u16 = 9477;

fn default_probe_addr() -> SocketAddr {
    SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, DEFAULT_PROBE_PORT))
}

fn parse_loopback_udp_addr(addr: &str) -> Option<SocketAddr> {
    if let Ok(sa) = addr.parse::<SocketAddr>() {
        return (sa.ip().is_loopback() && sa.port() > 0).then_some(sa);
    }
    if let Some(port_str) = addr.strip_prefix("localhost:") {
        let port = port_str.parse::<u16>().ok()?;
        if port > 0 {
            return Some(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)));
        }
    }
    None
}

fn open_probe_socket(addr: Option<SocketAddr>) -> Option<(UdpSocket, SocketAddr)> {
    let dst = addr?;
    if !dst.ip().is_loopback() || dst.port() == 0 {
        return None;
    }
    let bind_addr = match dst {
        SocketAddr::V4(_) => SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        SocketAddr::V6(_) => SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 0, 0, 0)),
    };
    let sock = UdpSocket::bind(bind_addr).ok()?;
    let _ = sock.set_nonblocking(true);
    Some((sock, dst))
}

fn json_escape_str(s: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(s.len().min(max_chars) + 8);
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r#"\\"#),
            '\n' | '\r' | '\t' => out.push(' '),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn emit_live_probe_tick(
    probe: Option<&(UdpSocket, SocketAddr)>,
    seed: &RadiantSeed,
    orch: &RadiantLiveOrchestrator,
    rep: &LiveTickReport,
    vault_mass_bytes: u64,
) {
    let Some((sock, dst)) = probe else {
        return;
    };

    let mut healthy = 0usize;
    let mut bloc_mask = 0u8;
    let mut unhealthy = Vec::new();
    for f in &orch.swarm.feeds {
        if f.health.is_healthy() {
            healthy += 1;
            bloc_mask |= 1u8 << ((f.spec.bloc as u8) & 7);
        } else {
            unhealthy.push(format!("{}:{:?}", f.spec.id, f.health));
        }
    }

    let (mut n_acc, mut n_syb, mut n_ood, mut n_noise, mut n_byz, mut n_quar) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for c in &rep.consensus.claims {
        match c.disposition {
            ClaimDisposition::Accepted => n_acc += 1,
            ClaimDisposition::AcceptedSybilCollapsed => n_syb += 1,
            ClaimDisposition::RejectedOutOfDomain => n_ood += 1,
            ClaimDisposition::RejectedNoise(_) => n_noise += 1,
            ClaimDisposition::RejectedByzantineOutlier => n_byz += 1,
            ClaimDisposition::RejectedQuarantinedSource => n_quar += 1,
        }
    }

    let mut bad_json = String::new();
    for (idx, item) in unhealthy.iter().take(18).enumerate() {
        if idx > 0 {
            bad_json.push(',');
        }
        bad_json.push('"');
        bad_json.push_str(&json_escape_str(item, 48));
        bad_json.push('"');
    }

    let cf = &rep.dynamics.causal_flow;
    let tick_msg = format!(
        r#"{{"kind":"tick","tick":{},"feeds_ok":{},"feeds_tot":{},"blocs":{},"raw":{},"acc":{},"syb":{},"ood":{},"noise":{},"byz":{},"quar":{},"rho":{},"te_win":{},"te_fast":{},"te_max":{},"te_src":"{}","te_dst":"{}","vault_kb":{},"coreset":{},"unhealthy_n":{},"unhealthy":[{}]}}"#,
        rep.inference.tick,
        healthy,
        orch.swarm.feeds.len(),
        bloc_mask.count_ones(),
        rep.consensus.claims.len(),
        n_acc,
        n_syb,
        n_ood,
        n_noise,
        n_byz,
        n_quar,
        rep.dynamics.hawkes.rho_eff_q14,
        cf.window_len,
        cf.is_fast_scale,
        cf.max_te_q14,
        FieldId::from_u8(cf.dominant_src).code(),
        FieldId::from_u8(cf.dominant_dst).code(),
        vault_mass_bytes / 1024,
        orch.coreset.episodes.len(),
        unhealthy.len(),
        bad_json,
    );
    let _ = sock.send_to(tick_msg.as_bytes(), *dst);

    for c in &rep.consensus.claims {
        let disp_str = match c.disposition {
            ClaimDisposition::Accepted => String::from("ACCEPT"),
            ClaimDisposition::AcceptedSybilCollapsed => String::from("SYBIL"),
            ClaimDisposition::RejectedOutOfDomain => String::from("DROP_OOD"),
            ClaimDisposition::RejectedNoise(cat) => format!("DROP_NOISE({cat:?})"),
            ClaimDisposition::RejectedByzantineOutlier => String::from("DROP_BYZ"),
            ClaimDisposition::RejectedQuarantinedSource => String::from("DROP_QUAR"),
        };
        let is_unif = c.projection == FieldProjection::uniform();
        let axis = if is_unif {
            "UNIF"
        } else {
            c.projection.primary_field().code()
        };
        let nodes = seed.activate_nodes(&c.cleaned_text).len();
        let su2 = seed
            .nearest_analogs(&c.spinor, 1)
            .first()
            .map(|&(_, s)| s)
            .unwrap_or(0);
        let claim_msg = format!(
            r#"{{"kind":"claim","tick":{},"disp":"{}","src":"{}","bloc":"{:?}","axis":"{}","w":{},"qsev":{},"shock":{},"dens":{},"nodes":{},"su2":{},"text":"{}"}}"#,
            rep.inference.tick,
            json_escape_str(&disp_str, 32),
            json_escape_str(&c.source_id, 36),
            c.bloc,
            axis,
            c.effective_weight_q14,
            c.quant.max_severity_q14,
            c.quant.signed_shock_q14,
            c.density.density_q14,
            nodes,
            su2,
            json_escape_str(&c.cleaned_text, 200),
        );
        let _ = sock.send_to(claim_msg.as_bytes(), *dst);
    }
}

fn now_utc_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_796_000_000)
}

// =============================================================================
// 2. SEED LOADING, VERIFICATION & GODZILLA-TAIL PACKING
// =============================================================================

fn load_seed_file(path: &Path, passphrase_env: &str) -> Result<RadiantSeed, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if is_encrypted_envelope(&raw) {
        let mut pass = env::var(passphrase_env)
            .map_err(|_| format!("encrypted seed requires env var {passphrase_env}"))?
            .into_bytes();
        let opened = open_encrypted_envelope(&raw, &pass)
            .map_err(|e| format!("failed to open RDT_ENC1 seed: {e}"))?;
        zeroize_bytes(&mut pass);
        RadiantSeed::from_bytes(opened.as_slice())
            .map_err(|e| format!("corrupt decrypted RDT_SD01 seed: {e}"))
    } else {
        RadiantSeed::from_bytes(&raw).map_err(|e| format!("corrupt RDT_SD01 seed: {e}"))
    }
}

fn verify_seed_invariants(seed: &RadiantSeed) -> Result<(i32, i32), String> {
    if !seed.gen0_anchor.verify_digest() {
        return Err(String::from("Gen0Anchor BLAKE3 digest mismatch"));
    }
    let mut base_i32 = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    let mut full_i32 = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    let mut zeros = 0usize;
    for dst in 0..NUM_FIELDS {
        for src in 0..NUM_FIELDS {
            let b = seed.genome.hawkes_base_q14[dst][src] as i32;
            let g = seed.genome.hawkes_stress_gain_q14[dst][src] as i32;
            if dst != src && BASE_HAWKES_EQUILIBRIUM_Q14[dst][src] == 0 {
                if b != 0 {
                    return Err(format!(
                        "Gen0 structural zero violated at [{dst}][{src}]={b}"
                    ));
                }
                zeros += 1;
            }
            base_i32[dst][src] = b;
            full_i32[dst][src] = b + g;
        }
    }
    if zeros != 14 {
        return Err(format!("expected 14/56 structural zeros, found {zeros}"));
    }
    let rho_base = spectral_radius_8x8_q14(&base_i32);
    let rho_full = spectral_radius_8x8_q14(&full_i32);
    if rho_base >= 13_926 {
        return Err(format!("supercritical equilibrium rho_base={rho_base}"));
    }
    if rho_full <= Q14_ONE {
        return Err(format!("non-critical stress rho_full={rho_full}"));
    }
    Ok((rho_base, rho_full))
}

fn cmd_pack_godzilla(current_exe: &Path, cfg: &CliConfig) -> Result<(), String> {
    let seed_path = cfg
        .pack_seed_path
        .as_ref()
        .ok_or("--pack-godzilla missing seed path")?;
    let out_path = cfg
        .pack_out_path
        .as_ref()
        .ok_or("--pack-godzilla requires --out <packed_exe>")?;

    let seed = load_seed_file(seed_path, &cfg.passphrase_env)?;
    let (rho_base, rho_full) = verify_seed_invariants(&seed)?;
    let seal = compile_time_release_seal();

    let base_bin = cfg.pack_base_bin_path.as_deref().unwrap_or(current_exe);
    let layout = if cfg.pack_plaintext {
        pack_godzilla_file(base_bin, out_path, &seed, &[])
            .map_err(|e| format!("pack_godzilla_file failed: {e:?}"))?
    } else {
        pack_godzilla_bound_file(base_bin, out_path, &seed, &[], &seal)
            .map_err(|e| format!("pack_godzilla_bound_file failed: {e:?}"))?
    };

    let mode_str = if cfg.pack_plaintext {
        "PUBLIC RDT_SD01 (2D-RS armored)"
    } else {
        "ZERO-PROMPT RDT_BND1 (ChaCha20-Poly1305 + 2D-RS armored)"
    };
    println!(
        "[PACK-GODZILLA] OK -> {}\n  mode={} | code={} B | tail={} B | gen={} | analogs={} | lex={} | rho_base={}/16384 | rho_full={}/16384",
        out_path.display(),
        mode_str,
        layout.anchor.static_binary_end,
        layout.anchor.total_tail_bytes,
        seed.generation,
        seed.analogs.len(),
        seed.lexicon.len(),
        rho_base,
        rho_full,
    );
    Ok(())
}

struct LoadedRuntimeBrain {
    seed: RadiantSeed,
    attached_layout: Option<AttachedTailLayout>,
    tail_mode: Option<SeedTailMode>,
    healed_bytes: u64,
    restored_state: Option<RadiantVaultState>,
    next_vault_seq: u64,
}

fn boot_runtime_brain(current_exe: &Path, cfg: &CliConfig) -> Result<LoadedRuntimeBrain, String> {
    let seal = compile_time_release_seal();
    let mut env_pass = env::var(&cfg.passphrase_env).ok().map(String::into_bytes);

    let extracted = extract_seed_auto(current_exe, &seal, env_pass.as_deref());
    if let Some(ref mut p) = env_pass {
        zeroize_bytes(p);
    }

    match extracted {
        Ok((seed, layout, reports, mode)) => {
            let _ = verify_seed_invariants(&seed)?;
            let mut healed = 0u64;
            for r in &reports {
                healed = healed
                    .saturating_add(r.horizontal_bytes_healed as u64)
                    .saturating_add(
                        (r.vertical_sectors_rebuilt as u64).saturating_mul(SECTOR_SIZE as u64),
                    );
            }
            let mut restored_state = None;
            let mut next_vault_seq = 1u64;
            if let Ok(mut sectors) = read_raw_vault_sectors(current_exe, &layout) {
                next_vault_seq = (sectors.len() as u64).saturating_add(1);
                if let Some((vs, load_rep)) =
                    RadiantVaultState::decode_latest_from_vault_sectors(&mut sectors)
                {
                    healed = healed.saturating_add(load_rep.repaired_rs_bytes as u64);
                    restored_state = Some(vs);
                }
            }
            Ok(LoadedRuntimeBrain {
                seed,
                attached_layout: Some(layout),
                tail_mode: Some(mode),
                healed_bytes: healed,
                restored_state,
                next_vault_seq,
            })
        }
        Err(ChrysalisError::NoTailAttached) => {
            let seed = if let Some(ref ext_path) = cfg.external_seed_path {
                let s = load_seed_file(ext_path, &cfg.passphrase_env)?;
                let _ = verify_seed_invariants(&s)?;
                s
            } else {
                let mut s = RadiantSeed::from_canonical_mechanisms(now_utc_secs());
                s.seal_gen0_anchor();
                s
            };
            Ok(LoadedRuntimeBrain {
                seed,
                attached_layout: None,
                tail_mode: None,
                healed_bytes: 0,
                restored_state: None,
                next_vault_seq: 1,
            })
        }
        Err(tail_err) => {
            if let Some(ref ext_path) = cfg.external_seed_path {
                eprintln!(
                    "[BOOT WARN] Attached Godzilla-Tail unlock failed ({tail_err:?}); loading explicit --seed."
                );
                let seed = load_seed_file(ext_path, &cfg.passphrase_env)?;
                let _ = verify_seed_invariants(&seed)?;
                Ok(LoadedRuntimeBrain {
                    seed,
                    attached_layout: None,
                    tail_mode: None,
                    healed_bytes: 0,
                    restored_state: None,
                    next_vault_seq: 1,
                })
            } else {
                Err(format!(
                    "[BOOT ERROR] Attached Godzilla-Tail failed authentication/integrity check: {tail_err:?}"
                ))
            }
        }
    }
}

// =============================================================================
// 3. SHARED TELEMETRY & BACKGROUND SENTINEL / VAULT ORCHESTRATOR
// =============================================================================

enum UiCommand {
    SubmitBfpDropdown(BfpDropDownSubmission),
}

struct SharedState {
    hud: TelemetryHud,
    latest_report: Option<LiveTickReport>,
    commands: Vec<UiCommand>,
}

fn decode_pcm_file_i16_le(path: &Path) -> Result<Vec<i16>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read PCM {}: {e}", path.display()))?;
    if bytes.len() < 128 {
        return Err(String::from("PCM file too short (< 64 i16 samples)"));
    }
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        samples.push(i16::from_le_bytes([pair[0], pair[1]]));
    }
    Ok(samples)
}

fn sync_hud_from_tick(
    hud: &mut TelemetryHud,
    seed: &RadiantSeed,
    orch: &RadiantLiveOrchestrator,
    report: &LiveTickReport,
    vault_mass_bytes: u64,
    vault_healed_bytes: u64,
) {
    hud.apply_live_report(report);
    hud.generation = seed.generation;
    hud.gen0_sealed = seed.is_gen0_sealed();
    hud.spinor_pool_size = seed.analogs.len();
    hud.coreset_len = orch.coreset.episodes.len();
    hud.vault_mass_bytes = vault_mass_bytes;
    hud.vault_max_bytes = MAX_VAULT_BYTES;
    hud.vault_healed_bytes = vault_healed_bytes;
    hud.chrysalis_phase = ChrysalisPhase::Idle;
    hud.feeds_total = orch.swarm.feeds.len() as u16;
    hud.link_state = orch.swarm.link_state;
    // Truthful live feed & geopolitical bloc quorum from per-feed runtime states (zero fabricated 56/56).
    let mut healthy_feeds = 0usize;
    let mut healthy_bloc_mask = 0u8;
    for feed in &orch.swarm.feeds {
        if feed.health.is_healthy() {
            healthy_feeds += 1;
            healthy_bloc_mask |= 1u8 << ((feed.spec.bloc as u8) & 7);
        }
    }
    hud.feeds_healthy = healthy_feeds.min(u16::MAX as usize) as u16;
    hud.active_blocs = hud
        .active_blocs
        .max(healthy_bloc_mask.count_ones().min(6) as u8);

    // Match verified live snippets against historical SU(2)^256 analog memory under the
    // empirical R^1024 extreme-value significance gate (`>= 20.0%`, > 6.4 sigma above null).
    let mut best_match: Option<(usize, i16)> = None;
    for s in hud.curated_snippets.iter().rev().take(16) {
        let q = encode_salient_spinor(&s.headline);
        if let Some(&(idx, sim_q14)) = seed.nearest_analogs(&q, 1).first() {
            if best_match.is_none_or(|(_, bsim)| sim_q14 > bsim) {
                best_match = Some((idx, sim_q14));
            }
        }
    }
    if let Some((idx, sim_q14)) = best_match {
        hud.spinor_similarity_q14 = sim_q14.max(0);
        hud.spinor_resonance_label = format_analog_resonance_label(sim_q14, seed.analog_label(idx));
    } else {
        hud.spinor_similarity_q14 = 0;
        hud.spinor_resonance_label = format_analog_resonance_label(0, None);
    }
}

fn format_analog_resonance_label(sim_q14: i16, candidate: Option<&str>) -> String {
    if sim_q14 >= OOD_ANALOG_RESONANCE_FLOOR_Q14 {
        if let Some(lbl) = candidate {
            let trimmed = lbl.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    String::from("Baseline Equilibrium (no close analog)")
}

fn persist_vault_checkpoint(
    current_exe: &Path,
    has_tail: bool,
    orch: &RadiantLiveOrchestrator,
    next_seq: &mut u64,
    vault_mass_bytes: &mut u64,
) {
    if !has_tail {
        return;
    }
    let state = orch.export_vault_state(now_utc_secs());
    match state.to_vault_sectors(*next_seq) {
        Ok(sectors) => match append_raw_vault_sectors(current_exe, &sectors) {
            Ok(layout) => {
                *next_seq = next_seq.saturating_add(sectors.len() as u64);
                *vault_mass_bytes = layout.superblock.vault_bytes;
            }
            Err(e) => eprintln!("[VAULT WARN] append_raw_vault_sectors failed: {e:?}"),
        },
        Err(e) => eprintln!("[VAULT WARN] to_vault_sectors failed: {e:?}"),
    }
}

fn init_hud_from_brain(brain: &LoadedRuntimeBrain) -> TelemetryHud {
    let mut hud = TelemetryHud::default();
    hud.generation = brain.seed.generation;
    hud.gen0_sealed = brain.seed.is_gen0_sealed();
    hud.spinor_pool_size = brain.seed.analogs.len();
    hud.vault_mass_bytes = brain
        .attached_layout
        .as_ref()
        .map(|l| l.superblock.vault_bytes)
        .unwrap_or(0);
    hud.vault_max_bytes = MAX_VAULT_BYTES;
    hud.vault_healed_bytes = brain.healed_bytes;
    hud.spinor_resonance_label = match brain.tail_mode {
        Some(SeedTailMode::BinaryBound) => String::from("Empirical Brain (RDT_BND1 Sealed)"),
        Some(SeedTailMode::PassphraseEncrypted) => {
            String::from("Empirical Brain (RDT_ENC1 Sealed)")
        }
        Some(SeedTailMode::PublicPlaintext) => String::from("Empirical Brain (RDT_SD01 Armored)"),
        None => String::from("Canonical / External Seed"),
    };
    hud
}

// =============================================================================
// 4. HEADLESS / BFP-RF / OBSERVATORY EXECUTION MODES
// =============================================================================

fn run_headless(
    current_exe: &Path,
    cfg: &CliConfig,
    brain: LoadedRuntimeBrain,
) -> Result<(), String> {
    let has_tail = brain.attached_layout.is_some();
    let mut next_seq = brain.next_vault_seq;
    let mut vault_mass = brain
        .attached_layout
        .as_ref()
        .map(|l| l.superblock.vault_bytes)
        .unwrap_or(0);
    let mut orch = RadiantLiveOrchestrator::new(&brain.seed);
    if let Some(ref vs) = brain.restored_state {
        let dt_q14 = orch.restore_vault_state(&brain.seed, vs, now_utc_secs());
        println!(
            "[VAULT] Resumed Eq. 4c stasis (gen={}, dt={}/16384 wk, coreset={})",
            vs.generation,
            dt_q14,
            orch.coreset.episodes.len()
        );
    }

    // Optional BFP-RF passive mains/RF PCM frame ingestion
    if let Some(ref pcm_path) = cfg.bfp_rf_pcm_path {
        let pcm = decode_pcm_file_i16_le(pcm_path)?;
        let region = BfpRegion::from_u8(cfg.bfp_region_idx).unwrap_or(BfpRegion::ALL[0]);
        let frame = decode_mains_pcm_frame(
            &pcm,
            cfg.bfp_rate_hz,
            cfg.bfp_nominal_mhz,
            region,
            now_utc_secs(),
        )
        .ok_or("failed to decode mains/RF PCM frame (insufficient SNR or invalid rate)")?;
        let rep = orch.ingest_bfp_rf_frame(&brain.seed, &frame);
        println!(
            "[BFP-RF] Decoded mains/RF frame -> verdict={} | dominant={} | quarantined={} | snr={}/16384",
            rep.inference.verdict.label(),
            rep.inference.dominant_field.code(),
            rep.evolution_quarantined,
            frame.snr_q14,
        );
    }

    let probe_sock = open_probe_socket(cfg.probe_udp_addr);
    let ticks = cfg.headless_ticks.max(1);
    for t in 0..ticks {
        let max_feeds = if t == 0 {
            STARTUP_POLL_FEEDS
        } else {
            STEADY_POLL_FEEDS
        };
        let rep = orch.poll_and_step(&brain.seed, max_feeds);
        emit_live_probe_tick(probe_sock.as_ref(), &brain.seed, &orch, &rep, vault_mass);
        println!(
            "[LIVE tick={}] verdict={} | dominant={} | P_sys={}/16384 ±{} | rho={}/16384 | claims={} | blocs={} | bfp={} | K(100Y)={}/16384 | C_LEO(50Y)=${}/kg",
            rep.inference.tick,
            rep.inference.verdict.label(),
            rep.inference.dominant_field.code(),
            rep.inference.systemic_rupture_prob_q14,
            rep.inference.systemic_rupture_std_q14,
            rep.dynamics.hawkes.rho_eff_q14,
            rep.claims_received,
            rep.consensus.distinct_blocs,
            rep.bfp_mode.label(),
            rep.secular.kardashev_100y_q14(),
            rep.secular.c_leo_50y_usd(),
        );
        if t + 1 < ticks {
            thread::sleep(Duration::from_secs(LIVE_POLL_INTERVAL_SECS));
        }
    }

    persist_vault_checkpoint(current_exe, has_tail, &orch, &mut next_seq, &mut vault_mass);
    if has_tail {
        println!(
            "[VAULT] Checkpointed self-tail cleanly (vault={} bytes, {} sectors)",
            vault_mass,
            vault_mass / (SECTOR_SIZE as u64)
        );
    }
    Ok(())
}

fn run_observatory_ui(
    current_exe: PathBuf,
    cfg: &CliConfig,
    brain: LoadedRuntimeBrain,
) -> Result<(), String> {
    let has_tail = brain.attached_layout.is_some();
    let initial_vault_mass = brain
        .attached_layout
        .as_ref()
        .map(|l| l.superblock.vault_bytes)
        .unwrap_or(0);
    let healed_bytes = brain.healed_bytes;
    let initial_next_seq = brain.next_vault_seq;
    let restored_state = brain.restored_state.clone();
    let bfp_pcm_opt = cfg.bfp_rf_pcm_path.clone();
    let bfp_rate_hz = cfg.bfp_rate_hz;
    let bfp_nominal_mhz = cfg.bfp_nominal_mhz;
    let bfp_region_idx = cfg.bfp_region_idx;

    let initial_hud = init_hud_from_brain(&brain);
    let seed = Arc::new(brain.seed);
    let shared = Arc::new(Mutex::new(SharedState {
        hud: initial_hud,
        latest_report: None,
        commands: Vec::new(),
    }));
    let shutdown = Arc::new(AtomicBool::new(false));

    // Spawn low-priority background Sentinel + Vault + BFP worker thread
    let worker_seed = Arc::clone(&seed);
    let worker_shared = Arc::clone(&shared);
    let worker_shutdown = Arc::clone(&shutdown);
    let worker_exe = current_exe.clone();
    let worker_probe_addr = cfg.probe_udp_addr;
    let worker = thread::spawn(move || {
        let worker_probe = open_probe_socket(worker_probe_addr);
        set_current_thread_below_normal_priority();
        let mut orch = RadiantLiveOrchestrator::new(&worker_seed);
        let mut next_seq = initial_next_seq;
        let mut vault_mass = initial_vault_mass;
        if let Some(ref vs) = restored_state {
            let _ = orch.restore_vault_state(&worker_seed, vs, now_utc_secs());
        }

        if let Some(ref pcm_path) = bfp_pcm_opt {
            if let Ok(pcm) = decode_pcm_file_i16_le(pcm_path) {
                let region = BfpRegion::from_u8(bfp_region_idx).unwrap_or(BfpRegion::ALL[0]);
                if let Some(frame) = decode_mains_pcm_frame(
                    &pcm,
                    bfp_rate_hz,
                    bfp_nominal_mhz,
                    region,
                    now_utc_secs(),
                ) {
                    let rep = orch.ingest_bfp_rf_frame(&worker_seed, &frame);
                    if let Ok(mut st) = worker_shared.lock() {
                        sync_hud_from_tick(
                            &mut st.hud,
                            &worker_seed,
                            &orch,
                            &rep,
                            vault_mass,
                            healed_bytes,
                        );
                        st.latest_report = Some(rep);
                    }
                }
            }
        }

        let mut last_poll = Instant::now() - Duration::from_secs(LIVE_POLL_INTERVAL_SECS);
        let mut ticks_since_ckpt = 0u64;
        let mut first_poll = true;

        while !worker_shutdown.load(Ordering::Relaxed) {
            // 1. Drain interactive BFP-UI commands immediately
            let pending_cmds: Vec<UiCommand> = worker_shared
                .lock()
                .map(|mut st| std::mem::take(&mut st.commands))
                .unwrap_or_default();

            for cmd in pending_cmds {
                match cmd {
                    UiCommand::SubmitBfpDropdown(sub) => {
                        match orch.ingest_bfp_ui_dropdown(&worker_seed, sub) {
                            Ok(rep) => {
                                if let Ok(mut st) = worker_shared.lock() {
                                    st.hud.bfp_overlay.submissions_count =
                                        st.hud.bfp_overlay.submissions_count.saturating_add(1);
                                    st.hud.bfp_overlay.last_status = "ACCEPTED (LAW-2 QUARANTINED)";
                                    sync_hud_from_tick(
                                        &mut st.hud,
                                        &worker_seed,
                                        &orch,
                                        &rep,
                                        vault_mass,
                                        healed_bytes,
                                    );
                                    st.latest_report = Some(rep);
                                }
                            }
                            Err(_) => {
                                if let Ok(mut st) = worker_shared.lock() {
                                    st.hud.bfp_overlay.last_status = "GATE LOCKED (DORMANT/RATE)";
                                }
                            }
                        }
                    }
                }
            }

            // 2. Periodic 56-source Lindley-EIG live planetary polling
            if last_poll.elapsed() >= Duration::from_secs(LIVE_POLL_INTERVAL_SECS) {
                let batch = if first_poll {
                    first_poll = false;
                    STARTUP_POLL_FEEDS
                } else {
                    STEADY_POLL_FEEDS
                };
                let rep = orch.poll_and_step(&worker_seed, batch);
                emit_live_probe_tick(worker_probe.as_ref(), &worker_seed, &orch, &rep, vault_mass);
                last_poll = Instant::now();
                ticks_since_ckpt = ticks_since_ckpt.saturating_add(1);

                let first_live_capture = has_tail
                    && vault_mass == 0
                    && (rep.consensus.accepted_count > 0 || !orch.coreset.episodes.is_empty());
                if ticks_since_ckpt >= VAULT_CHECKPOINT_INTERVAL_TICKS || first_live_capture {
                    persist_vault_checkpoint(
                        &worker_exe,
                        has_tail,
                        &orch,
                        &mut next_seq,
                        &mut vault_mass,
                    );
                    ticks_since_ckpt = 0;
                }

                if let Ok(mut st) = worker_shared.lock() {
                    sync_hud_from_tick(
                        &mut st.hud,
                        &worker_seed,
                        &orch,
                        &rep,
                        vault_mass,
                        healed_bytes,
                    );
                    st.latest_report = Some(rep);
                }
            }

            thread::sleep(Duration::from_millis(250));
        }

        // Clean final Vault stasis checkpoint into self-tail before exiting
        persist_vault_checkpoint(&worker_exe, has_tail, &orch, &mut next_seq, &mut vault_mass);
    });

    // Open sovereign Win32 / Linux X11 / ANSI window on main thread
    let mut win = PlatformWindow::create(WINDOW_TITLE, cfg.start_minimized, false)?;
    let mut radiant = PrimeRadiant::new();
    let mut fb = vec![0u32; win.width.saturating_mul(win.height).max(1)];
    let mut last_frame = Instant::now();
    let mut flashed_critical = false;

    loop {
        let dt_ms = (last_frame.elapsed().as_millis() as u32).clamp(1, 100);
        last_frame = Instant::now();

        let events = win.poll_events();
        let hotkeys = win.poll_hotkeys();
        let mut geo = UiGeometry::compute(win.width, win.height);

        // Lock shared UI state briefly to process input + grab latest snapshot
        let (hud_snap, report_snap, should_flash) = {
            let mut st = shared
                .lock()
                .map_err(|_| String::from("shared telemetry mutex poisoned"))?;

            for hk in hotkeys {
                match hk {
                    PlatformHotkey::TogglePinHud => st.hud.reveal.toggle_pin(),
                    PlatformHotkey::ToggleCodex => {
                        st.hud.help_visible = !st.hud.help_visible;
                    }
                    PlatformHotkey::ToggleBfpOverlay => {
                        st.hud.bfp_overlay.visible = !st.hud.bfp_overlay.visible;
                    }
                    PlatformHotkey::ToggleMaximize => win.toggle_maximize(),
                    PlatformHotkey::ResetOrbit => radiant.reset_view(),
                    PlatformHotkey::CodexTab(t) => {
                        st.hud.help_visible = true;
                        st.hud.help_tab = t;
                    }
                }
            }

            for ev in events {
                match ev {
                    PlatformEvent::CloseRequested => {
                        radiant.crt_phase.trigger_power_off();
                        shutdown.store(true, Ordering::Relaxed);
                    }
                    PlatformEvent::KeyEscape => {
                        if st.hud.help_visible {
                            st.hud.help_visible = false;
                        } else if st.hud.bfp_overlay.visible {
                            st.hud.bfp_overlay.visible = false;
                        } else if radiant.selected_particle.is_some() {
                            radiant.clear_selection();
                        } else {
                            radiant.crt_phase.trigger_power_off();
                            shutdown.store(true, Ordering::Relaxed);
                        }
                    }
                    PlatformEvent::Resized { width, height } => {
                        win.width = width.max(1);
                        win.height = height.max(1);
                        sync_viewport_buffers(win.width, win.height, &mut geo, &mut fb);
                    }
                    PlatformEvent::Minimized => {}
                    PlatformEvent::MouseMove { x, y } => {
                        radiant.on_mouse_move(x, y, geo.center_viewport);
                    }
                    PlatformEvent::MouseDown { x, y } => {
                        if st.hud.help_visible {
                            match hit_test_help_modal(&geo, x, y) {
                                HelpModalHit::SelectTab(t) => st.hud.help_tab = t,
                                HelpModalHit::Close => st.hud.help_visible = false,
                                HelpModalHit::None => {}
                            }
                        } else if st.hud.bfp_overlay.visible {
                            let hit = hit_test_bfp_overlay(&geo, x, y);
                            match hit {
                                BfpOverlayHit::SubmitTuple => {
                                    if BfpOverlayState::can_submit(st.hud.bfp_mode) {
                                        let sub = st.hud.bfp_overlay.to_submission(now_utc_secs());
                                        st.commands.push(UiCommand::SubmitBfpDropdown(sub));
                                        st.hud.bfp_overlay.last_status = "DISPATCHED...";
                                    } else {
                                        st.hud.bfp_overlay.last_status = "LOCKED (BFP-1 DORMANT)";
                                    }
                                }
                                BfpOverlayHit::HideOverlay => {
                                    st.hud.bfp_overlay.visible = false;
                                }
                                other => st.hud.bfp_overlay.apply_hit(other),
                            }
                        } else {
                            match geo.hit_test_top_bar(x, y, st.hud.reveal.top_q14) {
                                ChromeHit::DragTitleBar => win.begin_title_bar_drag(),
                                ChromeHit::PinHud => st.hud.reveal.toggle_pin(),
                                ChromeHit::BfpOverlay => {
                                    st.hud.bfp_overlay.visible = !st.hud.bfp_overlay.visible;
                                }
                                ChromeHit::HelpGuide => {
                                    st.hud.help_visible = !st.hud.help_visible;
                                }
                                ChromeHit::Minimize => win.minimize(),
                                ChromeHit::MaximizeRestore => win.toggle_maximize(),
                                ChromeHit::CloseExit => {
                                    radiant.crt_phase.trigger_power_off();
                                    shutdown.store(true, Ordering::Relaxed);
                                }
                                ChromeHit::None => {
                                    if !st.hud.reveal.cursor_over_drawer(x, y, &geo) {
                                        radiant.on_mouse_down(x, y, geo.center_viewport);
                                    }
                                }
                            }
                        }
                    }
                    PlatformEvent::MouseUp { x, y } => {
                        radiant.on_mouse_up(x, y);
                    }
                    PlatformEvent::MouseDoubleClick { x, y } => {
                        if geo.hit_test_top_bar(x, y, st.hud.reveal.top_q14)
                            == ChromeHit::DragTitleBar
                        {
                            win.toggle_maximize();
                        } else if !st.hud.help_visible && !st.hud.bfp_overlay.visible {
                            radiant.on_mouse_double_click(x, y, geo.center_viewport);
                        }
                    }
                    PlatformEvent::MouseWheel { delta_120ths } => {
                        if !st.hud.help_visible && !st.hud.bfp_overlay.visible {
                            radiant.on_mouse_wheel(delta_120ths);
                        }
                    }
                }
            }

            // Keep UiGeometry and framebuffer strictly synchronized with win.width/win.height
            // across synchronous OS resize transitions (e.g., [=] button / F11 toggle_maximize).
            sync_viewport_buffers(win.width, win.height, &mut geo, &mut fb);

            let cursor = win.cursor_client_pos();
            let force_top = st.hud.help_visible || st.hud.bfp_overlay.visible;
            st.hud
                .reveal
                .update_from_cursor(cursor, &geo, dt_ms, force_top);

            let is_critical = matches!(
                st.hud.verdict,
                GateVerdict::PreTippingAlert | GateVerdict::SystemicRupture
            );
            let flash = is_critical && win.is_minimized() && !flashed_critical;
            if is_critical {
                flashed_critical = true;
            } else {
                flashed_critical = false;
            }

            (st.hud.clone(), st.latest_report.clone(), flash)
        };

        if should_flash {
            win.flash_taskbar_on_alert();
        }

        if radiant.crt_phase.is_finished_off() {
            break;
        }

        // Instant zero-CPU render halt while minimized
        if win.is_minimized() {
            win.sleep_ms(100);
            continue;
        }

        sync_viewport_buffers(win.width, win.height, &mut geo, &mut fb);

        radiant.sync_from_state(&seed, report_snap.as_ref(), &hud_snap);
        radiant.update(dt_ms);
        radiant.render(&mut fb, &geo);
        render_telemetry_hud(&mut fb, &geo, &hud_snap);
        if hud_snap.bfp_overlay.visible {
            render_bfp_dropdown_overlay(&mut fb, &geo, &hud_snap);
        }
        if hud_snap.help_visible {
            render_help_codex_modal(&mut fb, &geo, hud_snap.help_tab);
        }
        radiant.apply_crt_postprocess(&mut fb, geo.fb_w, geo.fb_h);
        win.present(&fb, geo.fb_w, geo.fb_h);

        let spent_ms = last_frame.elapsed().as_millis() as u64;
        if spent_ms < TARGET_FRAME_MS {
            win.sleep_ms((TARGET_FRAME_MS - spent_ms) as u32);
        }
    }

    shutdown.store(true, Ordering::Relaxed);
    let _ = worker.join();
    Ok(())
}

fn sync_viewport_buffers(width: usize, height: usize, geo: &mut UiGeometry, fb: &mut Vec<u32>) {
    let w = width.max(1);
    let h = height.max(1);
    if geo.fb_w != w || geo.fb_h != h {
        *geo = UiGeometry::compute(w, h);
    }
    let target_len = w.saturating_mul(h);
    if fb.len() != target_len {
        fb.resize(target_len, 0);
    }
}

#[cfg(test)]
mod viewport_sync_tests {
    use super::*;

    #[test]
    fn maximize_restore_resyncs_geometry_and_framebuffer_without_oob() {
        let mut geo = UiGeometry::compute(1920, 1040);
        let mut fb = vec![0u32; 1920 * 1040];

        // Simulate synchronous SW_RESTORE shrink triggered by [=] / F11.
        sync_viewport_buffers(1536, 832, &mut geo, &mut fb);
        assert_eq!((geo.fb_w, geo.fb_h, fb.len()), (1536, 832, 1536 * 832));
        for tab in 0..4 {
            render_help_codex_modal(&mut fb, &geo, tab);
        }

        // Simulate re-maximizing back to workspace resolution.
        sync_viewport_buffers(1920, 1040, &mut geo, &mut fb);
        assert_eq!((geo.fb_w, geo.fb_h, fb.len()), (1920, 1040, 1920 * 1040));
        render_help_codex_modal(&mut fb, &geo, 0);
    }
}

fn run_app() -> Result<(), String> {
    // 1. OS memory / anti-dump hardening immediately on process start
    let _hardening = harden_process_memory();

    let current_exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let _ = recover_from_tomb(&current_exe);
    cleanup_stale_sidecars(&current_exe);

    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = parse_cli(&args)?;

    // 2. Offline utility modes
    if let Some(ref vpath) = cfg.verify_seed_path {
        let seed = load_seed_file(vpath, &cfg.passphrase_env)?;
        let (rho_base, rho_full) = verify_seed_invariants(&seed)?;
        println!(
            "[VERIFY-SEED] PASS | gen={} | nodes={} | edges={} | lex={} | analogs={} | rho_base={}/16384 | rho_full={}/16384 | Gen0=VERIFIED",
            seed.generation,
            seed.nodes.len(),
            seed.edges.len(),
            seed.lexicon.len(),
            seed.analogs.len(),
            rho_base,
            rho_full,
        );
        return Ok(());
    }

    if cfg.pack_seed_path.is_some() {
        return cmd_pack_godzilla(&current_exe, &cfg);
    }

    // 3. Boot sovereign runtime brain (Godzilla-Tail auto-unlock -> fallback seed -> canonical)
    let brain = boot_runtime_brain(&current_exe, &cfg)?;

    if cfg.headless {
        run_headless(&current_exe, &cfg, brain)
    } else {
        run_observatory_ui(current_exe, &cfg, brain)
    }
}

fn sibling_old_sidecar_path(exe: &Path) -> PathBuf {
    let mut s = exe.as_os_str().to_os_string();
    s.push(".radiant.old");
    PathBuf::from(s)
}

#[cfg(windows)]
fn spawn_windows_old_reaper(current_exe: &Path) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let old = sibling_old_sidecar_path(current_exe);
    if !old.exists() {
        return;
    }
    let _ = std::process::Command::new(current_exe)
        .arg("--reap-sidecar")
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

fn main() -> ExitCode {
    // Internal zero-console post-exit reaper for Win32 SEC_IMAGE-locked `.radiant.old`.
    if env::args().nth(1).as_deref() == Some("--reap-sidecar") {
        if let Ok(exe) = env::current_exe() {
            let old = sibling_old_sidecar_path(&exe);
            for _ in 0..125 {
                if !old.exists() || std::fs::remove_file(&old).is_ok() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        return ExitCode::SUCCESS;
    }

    if env::args_os().len() > 1 {
        let _ = attach_parent_console_if_present();
    }
    let code = match run_app() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[THE RADIANT ERROR] {e}");
            ExitCode::FAILURE
        }
    };
    #[cfg(windows)]
    if let Ok(exe) = env::current_exe() {
        spawn_windows_old_reaper(&exe);
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parser_handles_pack_headless_and_bfp_flags() {
        let a: Vec<String> = [
            "--pack-godzilla",
            "in.rdt",
            "--out",
            "out.exe",
            "--bind-binary",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_cli(&a).unwrap();
        assert_eq!(cfg.pack_seed_path, Some(PathBuf::from("in.rdt")));
        assert_eq!(cfg.pack_out_path, Some(PathBuf::from("out.exe")));
        assert!(!cfg.pack_plaintext);

        let b: Vec<String> = [
            "--headless",
            "--ticks",
            "3",
            "--bfp-rf-pcm",
            "mains.pcm",
            "--nominal-mhz",
            "60000",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg_b = parse_cli(&b).unwrap();
        assert!(cfg_b.headless);
        assert_eq!(cfg_b.headless_ticks, 3);
        assert_eq!(cfg_b.bfp_nominal_mhz, 60_000);
    }

    #[test]
    fn canonical_seed_invariants_verify_cleanly() {
        let mut s = RadiantSeed::from_canonical_mechanisms(1_796_000_000);
        s.seal_gen0_anchor();
        let (rb, rf) = verify_seed_invariants(&s).unwrap();
        assert!(rb < 11_796 && rf > Q14_ONE);
    }

    #[test]
    fn analog_resonance_gate_suppresses_orthogonal_null_noise() {
        // 10.0% (1_638 Q14) is below the R^1024 null ceiling (median 11.1%, max 14.2%)
        assert_eq!(
            format_analog_resonance_label(1_638, Some("Falkland Islands (1982)")),
            "Baseline Equilibrium (no close analog)"
        );
        assert_eq!(
            format_analog_resonance_label(OOD_ANALOG_RESONANCE_FLOOR_Q14 - 1, Some("Egypt (1954)")),
            "Baseline Equilibrium (no close analog)"
        );
        // True >= 20.0% resonance surfaces the historical crisis cleanly
        assert_eq!(
            format_analog_resonance_label(
                OOD_ANALOG_RESONANCE_FLOOR_Q14,
                Some("Global coral bleaching marine heatwave fishery stress (2023)")
            ),
            "Global coral bleaching marine heatwave fishery stress (2023)"
        );
    }

    #[test]
    fn probe_udp_cli_enforces_loopback_only_law0() {
        let bare = parse_cli(&["--probe-udp".to_string()]).expect("bare --probe-udp");
        assert_eq!(bare.probe_udp_addr, Some(default_probe_addr()));

        let custom_target = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 9555));
        let custom = parse_cli(&["--probe-udp".to_string(), custom_target.to_string()])
            .expect("explicit loopback --probe-udp");
        assert_eq!(custom.probe_udp_addr, Some(custom_target));

        let local_name = parse_cli(&["--probe-udp".to_string(), "localhost:9556".to_string()])
            .expect("localhost --probe-udp");
        assert_eq!(
            local_name.probe_udp_addr,
            Some(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 9556)))
        );

        let remote_target = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(8, 8, 8, 8), 9477));
        let remote = parse_cli(&["--probe-udp".to_string(), remote_target.to_string()]);
        assert!(remote.is_err(), "non-loopback UDP probe must be rejected");
        assert_eq!(json_escape_str("A \"quote\"\nB", 32), r#"A \"quote\" B"#);
    }
}
