//! THE RADIANT (`0.1.0` — Prime Radiant) — Build: Procedural Astrolabe Icon Generator
//!
//! Renders the 8-axis wireframe astrolabe emblem (Champagne Gold `#EACB94`, Glacial Cyan
//! `#7DD3FC`, Coral Crimson `#EF4444`) with 4x4 SSAA at 16x16, 32x32, and 64x64 using pure
//! Rust stdlib only (ZERO external crates, 100% offline, cross-platform Pentarchy safe):
//!   - Always writes `radiant_icon_64.rgba` (for Linux X11 `_NET_WM_ICON`),
//!     `radiant_icon_64.dib` (for Win32 runtime `CreateIconFromResourceEx`), and
//!     `radiant_icon.ico` into `OUT_DIR`.
//!   - When the compilation TARGET is Windows MSVC (`CARGO_CFG_TARGET_OS == "windows"` and
//!     `CARGO_CFG_TARGET_ENV == "msvc"`), emits a spec-compliant Win32 binary `.res` file
//!     (`RT_ICON` 16/32/64 + `RT_GROUP_ICON` #1) and passes it directly to `link.exe` via
//!     `cargo:rustc-link-arg-bin=the-radiant=<path>.res` so Windows Explorer and the taskbar
//!     display the embedded icon natively without `rc.exe` or external crates.

use std::env;
use std::f32::consts::{FRAC_PI_4, PI};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR must be set by Cargo");
    let out = Path::new(&out_dir);

    let rgba_16 = render_wireframe(16);
    let rgba_32 = render_wireframe(32);
    let rgba_64 = render_wireframe(64);

    let dib_16 = build_ico_dib(16, &rgba_16);
    let dib_32 = build_ico_dib(32, &rgba_32);
    let dib_64 = build_ico_dib(64, &rgba_64);

    fs::write(out.join("radiant_icon_64.rgba"), &rgba_64).expect("write radiant_icon_64.rgba");
    fs::write(out.join("radiant_icon_64.dib"), &dib_64).expect("write radiant_icon_64.dib");

    let entries: [(u32, &[u8]); 3] = [(16, &dib_16), (32, &dib_32), (64, &dib_64)];
    write_ico(&out.join("radiant_icon.ico"), &entries).expect("write radiant_icon.ico");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "windows" && target_env == "msvc" {
        let res_path = out.join("radiant_icon.res");
        write_win32_icon_res(&res_path, &entries).expect("write radiant_icon.res");
        println!("cargo:rustc-link-arg-bin=the-radiant=/STACK:8388608");
        println!(
            "cargo:rustc-link-arg-bin=the-radiant={}",
            res_path.display()
        );
    }
}

#[inline]
fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > 0.0 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn oct_vertex(i: usize, radius: f32) -> (f32, f32) {
    let angle = -PI * 0.5 + (i as f32) * FRAC_PI_4;
    (radius * angle.cos(), radius * angle.sin())
}

/// 8-axis wireframe astrolabe (Champagne Gold / Glacial Cyan / Coral Crimson).
fn sample_radiant_wireframe(x: f32, y: f32, r_line: f32) -> Option<(u8, u8, u8)> {
    let r_outer = 0.88;
    let r_inner = 0.34;

    let mut d_gold = f32::MAX;
    let mut d_cyan = f32::MAX;
    let mut d_crimson = f32::MAX;

    for i in 0..8 {
        let p0 = oct_vertex(i, r_outer);
        let p1 = oct_vertex((i + 1) % 8, r_outer);
        let p2 = oct_vertex((i + 2) % 8, r_outer);
        let p3 = oct_vertex((i + 3) % 8, r_outer);

        // 1. Outer octagon frame + {8/2} octagram in Champagne Gold
        d_gold = d_gold.min(sd_segment(x, y, p0.0, p0.1, p1.0, p1.1));
        d_gold = d_gold.min(sd_segment(x, y, p0.0, p0.1, p2.0, p2.1));

        // 2. Interlaced {8/3} long chords in Glacial Cyan
        d_cyan = d_cyan.min(sd_segment(x, y, p0.0, p0.1, p3.0, p3.1));

        // 3. Central diamond (even vertices) in Champagne Gold & rotated square (odd) in Cyan
        let c0 = oct_vertex(i, r_inner);
        let c2 = oct_vertex((i + 2) % 8, r_inner);
        if i % 2 == 0 {
            d_gold = d_gold.min(sd_segment(x, y, c0.0, c0.1, c2.0, c2.1));
        } else {
            d_cyan = d_cyan.min(sd_segment(x, y, c0.0, c0.1, c2.0, c2.1));
        }

        // 4. Coral Crimson cascade needles on all 8 vertices
        let tip_in = oct_vertex(i, r_outer * 0.64);
        d_crimson = d_crimson.min(sd_segment(x, y, p0.0, p0.1, tip_in.0, tip_in.1));
    }

    if d_crimson <= r_line {
        Some((239, 68, 68)) // Coral Crimson (#EF4444)
    } else if d_gold <= r_line {
        Some((234, 203, 148)) // Champagne Gold (#EACB94)
    } else if d_cyan <= r_line {
        Some((125, 211, 252)) // Glacial Cyan (#7DD3FC)
    } else {
        None
    }
}

fn render_wireframe(size: u32) -> Vec<u8> {
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    let samples = 4u32;
    let inv_s = 1.0 / (size * samples) as f32;
    // Slight stroke thickening at tiny 16x16 taskbar scale so lines stay legible
    let r_line = if size <= 16 {
        0.048
    } else if size <= 32 {
        0.030
    } else {
        0.022
    };

    for y in 0..size {
        for x in 0..size {
            let (mut r, mut g, mut b, mut a) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for sy in 0..samples {
                for sx in 0..samples {
                    let nx = ((x * samples + sx) as f32 + 0.5) * inv_s * 2.0 - 1.0;
                    let ny = ((y * samples + sy) as f32 + 0.5) * inv_s * 2.0 - 1.0;
                    if let Some((cr, cg, cb)) = sample_radiant_wireframe(nx, ny, r_line) {
                        r += cr as f32;
                        g += cg as f32;
                        b += cb as f32;
                        a += 255.0;
                    }
                }
            }
            let idx = ((y * size + x) * 4) as usize;
            if a > 0.0 {
                let hits = a / 255.0;
                pixels[idx] = (r / hits).round().clamp(0.0, 255.0) as u8;
                pixels[idx + 1] = (g / hits).round().clamp(0.0, 255.0) as u8;
                pixels[idx + 2] = (b / hits).round().clamp(0.0, 255.0) as u8;
                pixels[idx + 3] = (a / (samples * samples) as f32).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    pixels
}

fn build_ico_dib(size: u32, rgba: &[u8]) -> Vec<u8> {
    let and_row = size.div_ceil(32) * 4;
    let and_mask_size = (and_row * size) as usize;
    let xor_size = (size * size * 4) as usize;
    let mut buf = Vec::with_capacity(40 + xor_size + and_mask_size);

    // BITMAPINFOHEADER (40 bytes)
    buf.extend_from_slice(&40u32.to_le_bytes());
    buf.extend_from_slice(&(size as i32).to_le_bytes());
    buf.extend_from_slice(&((size * 2) as i32).to_le_bytes()); // XOR + AND combined height
    buf.extend_from_slice(&1u16.to_le_bytes()); // planes
    buf.extend_from_slice(&32u16.to_le_bytes()); // bpp
    buf.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    buf.extend_from_slice(&((xor_size + and_mask_size) as u32).to_le_bytes());
    buf.extend_from_slice(&[0u8; 16]);

    // Bottom-up BGRA XOR bitmap
    for y in (0..size).rev() {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            buf.push(rgba[idx + 2]);
            buf.push(rgba[idx + 1]);
            buf.push(rgba[idx]);
            buf.push(rgba[idx + 3]);
        }
    }
    // 1-bpp AND transparency mask (0 = use alpha channel on 32-bpp DIB)
    buf.resize(buf.len() + and_mask_size, 0u8);
    buf
}

fn write_ico(path: &Path, entries: &[(u32, &[u8])]) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    // ICONDIR (6 bytes)
    f.write_all(&[0, 0, 1, 0])?;
    f.write_all(&(entries.len() as u16).to_le_bytes())?;

    let mut offset = 6u32 + (entries.len() as u32) * 16;
    for &(size, dib) in entries {
        let dim = if size >= 256 { 0u8 } else { size as u8 };
        f.write_all(&[dim, dim, 0, 0])?;
        f.write_all(&1u16.to_le_bytes())?; // planes
        f.write_all(&32u16.to_le_bytes())?; // bitcount
        f.write_all(&(dib.len() as u32).to_le_bytes())?;
        f.write_all(&offset.to_le_bytes())?;
        offset += dib.len() as u32;
    }
    for &(_, dib) in entries {
        f.write_all(dib)?;
    }
    Ok(())
}

fn push_res_entry(out: &mut Vec<u8>, res_type: u16, res_id: u16, data: &[u8]) {
    // 32-byte Win32 RES32 header (ordinal type & ordinal name)
    out.extend_from_slice(&(data.len() as u32).to_le_bytes()); // DataSize
    out.extend_from_slice(&32u32.to_le_bytes()); // HeaderSize
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.extend_from_slice(&res_type.to_le_bytes());
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.extend_from_slice(&res_id.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
    out.extend_from_slice(&0x1030u16.to_le_bytes()); // MOVEABLE | PURE | DISCARDABLE
    out.extend_from_slice(&0x0409u16.to_le_bytes()); // en-US
    out.extend_from_slice(&0u32.to_le_bytes()); // Version
    out.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    out.extend_from_slice(data);
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

/// Emits a pure-Rust Win32 binary `.res` archive (`RT_ICON` + `RT_GROUP_ICON` #1).
fn write_win32_icon_res(path: &Path, entries: &[(u32, &[u8])]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(32_768);
    // Mandatory 32-byte empty RES32 magic prefix
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);

    // Emit RT_ICON (type = 3) resources with IDs 1..=N
    let mut grp = Vec::with_capacity(6 + entries.len() * 14);
    grp.extend_from_slice(&0u16.to_le_bytes()); // reserved
    grp.extend_from_slice(&1u16.to_le_bytes()); // type = icon
    grp.extend_from_slice(&(entries.len() as u16).to_le_bytes());

    for (idx, &(size, dib)) in entries.iter().enumerate() {
        let icon_id = (idx as u16) + 1;
        push_res_entry(&mut out, 3, icon_id, dib);

        let dim = if size >= 256 { 0u8 } else { size as u8 };
        grp.push(dim);
        grp.push(dim);
        grp.push(0); // color count
        grp.push(0); // reserved
        grp.extend_from_slice(&1u16.to_le_bytes()); // planes
        grp.extend_from_slice(&32u16.to_le_bytes()); // bpp
        grp.extend_from_slice(&(dib.len() as u32).to_le_bytes());
        grp.extend_from_slice(&icon_id.to_le_bytes()); // nID
    }

    // Emit RT_GROUP_ICON (type = 14) resource with ID = 1
    push_res_entry(&mut out, 14, 1, &grp);

    let mut f = File::create(path)?;
    f.write_all(&out)?;
    Ok(())
}
