//! THE RADIANT (`0.1.0` — Prime Radiant) — UI: Zero-Crate OS Platform Layer (Win32 GDI & Linux X11/ANSI)
//!
//! Strictly Pure-Integer, Zero Audio, Zero Runtime Floats, Pentarchy Static Matrix Compliant:
//! - Windows (`x86_64/aarch64-pc-windows-msvc`, `+crt-static`, Win11 Pro N safe):
//!   * Launches maximized to the exact monitor work area (`rcWork`, respecting the taskbar).
//!   * Modern frameless-client `WS_THICKFRAME | WS_CAPTION` window with exact `WM_NCCALCSIZE`
//!     maximized-overscan clamping, 8-edge/corner `WM_NCHITTEST` resizing, Aero Snap support,
//!     and `BLACK_BRUSH` flicker-free resizing.
//!   * Screen-edge detection & anti-loss clamping (`WM_MOVING`, `WM_EXITSIZEMOVE`,
//!     `WM_DISPLAYCHANGE`): strictly contains the window within `rcWork` on single-screen hosts
//!     (+ soft magnetic edge snap) and rescues windows if external monitors disconnect.
//!   * Halts all rendering immediately upon minimize (`IsIconic` / `SIZE_MINIMIZED`) while
//!     background Sentinel / Inference / Secular / Chrysalis threads continue running.
//! - Linux (`x86_64/aarch64/riscv64-unknown-linux-musl`, 100% safe Rust, zero C/Xlib):
//!   * Pure-Rust X11 Unix-socket client (`$DISPLAY` + `~/.Xauthority` + scanline-chunked
//!     `PutImage`) with automatic fallback to 24-bit ANSI half-block observatory or headless mode.

#![allow(clippy::needless_range_loop)]

use std::fmt::Write as _;

/// Default logical canvas width when no native monitor work area is reported.
pub const DEFAULT_FRAME_WIDTH: usize = 1280;
/// Default logical canvas height when no native monitor work area is reported.
pub const DEFAULT_FRAME_HEIGHT: usize = 720;
/// Minimum interactive window width preserving HUD legibility.
pub const MIN_WINDOW_WIDTH: usize = 800;
/// Minimum interactive window height preserving HUD legibility.
pub const MIN_WINDOW_HEIGHT: usize = 480;
/// Maximum supported framebuffer width (4K UHD ceiling).
pub const MAX_WINDOW_WIDTH: usize = 3840;
/// Maximum supported framebuffer height (4K UHD ceiling).
pub const MAX_WINDOW_HEIGHT: usize = 2160;
/// Outer edge resize grip thickness in physical pixels when restored.
pub const RESIZE_BORDER_PX: i32 = 6;
/// Gentle magnetic snap threshold near work-area screen edges (pixels).
pub const EDGE_SNAP_PX: i32 = 10;
/// Minimum vertical title-bar strip kept reachable on multi-monitor desktops.
pub const MIN_VISIBLE_TITLE_PX: i32 = 48;
/// Minimum horizontal window strip kept reachable on multi-monitor desktops.
pub const MIN_VISIBLE_EDGE_PX: i32 = 200;
/// Canonical Win32 / X11 wheel delta corresponding to one detent notch.
pub const WHEEL_DELTA_NOTCH: i32 = 120;

/// Build-time 64x64 RGBA wireframe astrolabe generated procedurally by `build.rs` (Pentarchy-wide).
pub const RADIANT_ICON_64_RGBA: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/radiant_icon_64.rgba"));

/// Build-time 64x64 Win32 32-bpp DIB generated procedurally by `build.rs` (fallback window icon).
#[cfg(windows)]
const RADIANT_ICON_64_DIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/radiant_icon_64.dib"));

/// Encodes an RGBA square icon into the EWMH `_NET_WM_ICON` `CARDINAL` payload
/// (`[width: u32, height: u32, ARGB32 pixels...]`) for pure-Rust X11 window managers.
pub fn build_x11_net_wm_icon_payload(size: u32, rgba: &[u8]) -> Vec<u8> {
    let px_count = (size as usize).saturating_mul(size as usize);
    let mut out = Vec::with_capacity((2 + px_count) * 4);
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    for i in 0..px_count {
        let off = i * 4;
        if off + 3 < rgba.len() {
            let argb: u32 = ((rgba[off + 3] as u32) << 24)
                | ((rgba[off] as u32) << 16)
                | ((rgba[off + 1] as u32) << 8)
                | (rgba[off + 2] as u32);
            out.extend_from_slice(&argb.to_le_bytes());
        } else {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    out
}

/// Pure-integer OS input and lifecycle events (strictly zero floating-point fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlatformEvent {
    MouseMove {
        x: usize,
        y: usize,
    },
    MouseDown {
        x: usize,
        y: usize,
    },
    MouseUp {
        x: usize,
        y: usize,
    },
    MouseDoubleClick {
        x: usize,
        y: usize,
    },
    /// Wheel scroll delta in 120ths of a notch (`+120` = 1 notch zoom in, `-120` = 1 notch out).
    MouseWheel {
        delta_120ths: i32,
    },
    KeyEscape,
    Resized {
        width: usize,
        height: usize,
    },
    Minimized,
    CloseRequested,
}

/// Instrument hotkeys mapped uniformly across Windows virtual keys and Linux X11 keysyms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlatformHotkey {
    TogglePinHud,
    ToggleCodex,
    ToggleBfpOverlay,
    ToggleMaximize,
    ResetOrbit,
    CodexTab(u8),
}

/// Pure-integer rectangle in virtual desktop screen coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl ScreenRect {
    #[inline]
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    #[inline]
    pub const fn width(self) -> i32 {
        if self.right > self.left {
            self.right - self.left
        } else {
            0
        }
    }

    #[inline]
    pub const fn height(self) -> i32 {
        if self.bottom > self.top {
            self.bottom - self.top
        } else {
            0
        }
    }
}

/// Native 8-direction resize hit-test classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeZone {
    Client,
    Left,
    Right,
    Top,
    Bottom,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// Maps Win32 virtual-key codes to Prime Radiant instrument hotkeys (non-repeating).
#[inline]
pub const fn translate_vk_hotkey(vk: usize) -> Option<PlatformHotkey> {
    match vk {
        0x09 | 0x50 => Some(PlatformHotkey::TogglePinHud), // Tab / P
        0x48 | 0x70 => Some(PlatformHotkey::ToggleCodex),  // H / F1
        0x42 => Some(PlatformHotkey::ToggleBfpOverlay),    // B
        0x7A => Some(PlatformHotkey::ToggleMaximize),      // F11
        0x20 | 0x52 => Some(PlatformHotkey::ResetOrbit),   // Space / R
        0x31 => Some(PlatformHotkey::CodexTab(0)),         // 1
        0x32 => Some(PlatformHotkey::CodexTab(1)),         // 2
        0x33 => Some(PlatformHotkey::CodexTab(2)),         // 3
        0x34 => Some(PlatformHotkey::CodexTab(3)),         // 4
        _ => None,
    }
}

/// Maps X11 KeySyms to Prime Radiant instrument hotkeys.
#[inline]
pub const fn translate_x11_keysym(keysym: u32) -> Option<PlatformHotkey> {
    match keysym {
        0xFF09 | 0x0070 | 0x0050 => Some(PlatformHotkey::TogglePinHud), // Tab / p / P
        0x0068 | 0x0048 | 0xFFBE => Some(PlatformHotkey::ToggleCodex),  // h / H / F1
        0x0062 | 0x0042 => Some(PlatformHotkey::ToggleBfpOverlay),      // b / B
        0xFFC8 => Some(PlatformHotkey::ToggleMaximize),                 // F11
        0x0020 | 0x0072 | 0x0052 => Some(PlatformHotkey::ResetOrbit),   // Space / r / R
        0x0031 => Some(PlatformHotkey::CodexTab(0)),
        0x0032 => Some(PlatformHotkey::CodexTab(1)),
        0x0033 => Some(PlatformHotkey::CodexTab(2)),
        0x0034 => Some(PlatformHotkey::CodexTab(3)),
        _ => None,
    }
}

/// Computes a balanced centered 80%-workspace restored rectangle strictly inside `work`.
pub const fn compute_restored_rect(work: ScreenRect) -> ScreenRect {
    let work_w = work.width();
    let work_h = work.height();
    let min_w = if work_w < MIN_WINDOW_WIDTH as i32 {
        work_w
    } else {
        MIN_WINDOW_WIDTH as i32
    };
    let min_h = if work_h < MIN_WINDOW_HEIGHT as i32 {
        work_h
    } else {
        MIN_WINDOW_HEIGHT as i32
    };

    let mut w = (work_w * 4) / 5;
    if w < min_w {
        w = min_w;
    }
    if w > MAX_WINDOW_WIDTH as i32 {
        w = MAX_WINDOW_WIDTH as i32;
    }
    if w > work_w {
        w = work_w;
    }

    let mut h = (work_h * 4) / 5;
    if h < min_h {
        h = min_h;
    }
    if h > MAX_WINDOW_HEIGHT as i32 {
        h = MAX_WINDOW_HEIGHT as i32;
    }
    if h > work_h {
        h = work_h;
    }

    let left = work.left + (work_w - w) / 2;
    let top = work.top + (work_h - h) / 2;
    ScreenRect::new(left, top, left + w, top + h)
}

/// Detects screen work-area edges, applies optional gentle magnetic snap, and enforces strict
/// anti-loss clamping so a window can never disappear off-screen on single- or multi-monitor hosts.
pub const fn clamp_rect_to_work_area(
    rect: ScreenRect,
    work: ScreenRect,
    single_monitor: bool,
    apply_edge_snap: bool,
) -> ScreenRect {
    let work_w = work.width();
    let work_h = work.height();
    if work_w <= 0 || work_h <= 0 {
        return rect;
    }

    let min_w = if work_w < MIN_WINDOW_WIDTH as i32 {
        work_w
    } else {
        MIN_WINDOW_WIDTH as i32
    };
    let min_h = if work_h < MIN_WINDOW_HEIGHT as i32 {
        work_h
    } else {
        MIN_WINDOW_HEIGHT as i32
    };

    let mut w = rect.width();
    if w < min_w {
        w = min_w;
    }
    if w > work_w {
        w = work_w;
    }
    if w > MAX_WINDOW_WIDTH as i32 {
        w = MAX_WINDOW_WIDTH as i32;
    }

    let mut h = rect.height();
    if h < min_h {
        h = min_h;
    }
    if h > work_h {
        h = work_h;
    }
    if h > MAX_WINDOW_HEIGHT as i32 {
        h = MAX_WINDOW_HEIGHT as i32;
    }

    let mut left = rect.left;
    let mut top = rect.top;

    if apply_edge_snap {
        let dl = left - work.left;
        let dr = (left + w) - work.right;
        if dl >= -EDGE_SNAP_PX && dl <= EDGE_SNAP_PX {
            left = work.left;
        } else if dr >= -EDGE_SNAP_PX && dr <= EDGE_SNAP_PX {
            left = work.right - w;
        }

        let dt = top - work.top;
        let db = (top + h) - work.bottom;
        if dt >= -EDGE_SNAP_PX && dt <= EDGE_SNAP_PX {
            top = work.top;
        } else if db >= -EDGE_SNAP_PX && db <= EDGE_SNAP_PX {
            top = work.bottom - h;
        }
    }

    if single_monitor {
        // Strict 4-edge containment on single-screen hosts: zero pixels can escape `work`.
        if left < work.left {
            left = work.left;
        }
        if left + w > work.right {
            left = work.right - w;
        }
        if top < work.top {
            top = work.top;
        }
        if top + h > work.bottom {
            top = work.bottom - h;
        }
    } else {
        // Multi-monitor reachability guard: keep title bar and horizontal drag grip reachable.
        if top < work.top {
            top = work.top;
        }
        let max_top = work.bottom - MIN_VISIBLE_TITLE_PX;
        if top > max_top {
            top = if max_top >= work.top {
                max_top
            } else {
                work.top
            };
        }
        let min_vis_x = if w < MIN_VISIBLE_EDGE_PX {
            w
        } else {
            MIN_VISIBLE_EDGE_PX
        };
        if left + w < work.left + min_vis_x {
            left = work.left + min_vis_x - w;
        }
        if left > work.right - min_vis_x {
            left = work.right - min_vis_x;
        }
    }

    ScreenRect::new(left, top, left + w, top + h)
}

/// Classifies local window coordinates `(x, y)` into native 8-edge/corner resize zones.
/// Maximized windows always return `Client` to preserve Fitts's Law on corner controls.
pub const fn hit_test_resize_zone(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    border_px: i32,
    is_maximized: bool,
) -> ResizeZone {
    if is_maximized || w <= border_px * 2 || h <= border_px * 2 {
        return ResizeZone::Client;
    }
    // Preserve comfortable click targets on top-right window control buttons (`[P][B][?][-][=][X]`).
    let top_right_chrome = y >= 0 && y < 38 && x >= w - 220 && x < w;
    let b_top = if top_right_chrome { 2 } else { border_px };
    let b_right = if top_right_chrome { 2 } else { border_px };

    let on_left = x < border_px;
    let on_right = x >= w - b_right;
    let on_top = y < b_top;
    let on_bottom = y >= h - border_px;

    match (on_left, on_right, on_top, on_bottom) {
        (true, false, true, false) => ResizeZone::TopLeft,
        (false, true, true, false) => ResizeZone::TopRight,
        (true, false, false, true) => ResizeZone::BottomLeft,
        (false, true, false, true) => ResizeZone::BottomRight,
        (true, false, false, false) => ResizeZone::Left,
        (false, true, false, false) => ResizeZone::Right,
        (false, false, true, false) => ResizeZone::Top,
        (false, false, false, true) => ResizeZone::Bottom,
        _ => ResizeZone::Client,
    }
}

/// Lowers current worker thread priority so background sensing never starves desktop UX.
pub fn set_current_thread_below_normal_priority() {
    #[cfg(windows)]
    unsafe {
        let _ = win32::SetThreadPriority(
            win32::GetCurrentThread(),
            win32::THREAD_PRIORITY_BELOW_NORMAL,
        );
    }
}

/// Attaches to an existing parent console on Windows when invoked with CLI flags under
/// `windows_subsystem = "windows"`, while guaranteeing zero console window on GUI launch.
pub fn attach_parent_console_if_present() -> bool {
    #[cfg(windows)]
    unsafe {
        win32::AttachConsole(win32::ATTACH_PARENT_PROCESS) != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

// =========================================================================
// PURE-RUST X11 PROTOCOL CODEC & ANSI 24-BIT OBSERVATORY (100% SAFE RUST)
// Compiled and unit-tested cross-platform; zero C/Xlib link dependencies.
// =========================================================================

/// Decoded X11 connection setup metadata from server reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X11ServerInfo {
    pub root_window: u32,
    pub root_visual: u32,
    pub root_depth: u8,
    pub screen_width: u16,
    pub screen_height: u16,
    pub rid_base: u32,
    pub rid_mask: u32,
    pub max_request_words: u16,
}

/// Parses an X11 `$DISPLAY` string (e.g. `":0"`, `":1.0"`, `"unix:0"`) into display number `n`.
pub fn parse_x11_display_number(display: &str) -> Option<u32> {
    let trimmed = display.trim();
    let after_colon = if let Some(rest) = trimmed.strip_prefix(':') {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("unix:") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("localhost:") {
        rest
    } else {
        return None;
    };
    let num_str = after_colon.split('.').next()?;
    if num_str.is_empty() {
        return None;
    }
    num_str.parse::<u32>().ok()
}

/// Parses binary `~/.Xauthority` content for a `MIT-MAGIC-COOKIE-1` entry matching `display_num`.
pub fn parse_xauthority_cookie(bytes: &[u8], display_num: u32) -> Option<(Vec<u8>, Vec<u8>)> {
    let target_disp = display_num.to_string();
    let mut pos = 0usize;
    let mut fallback_cookie: Option<(Vec<u8>, Vec<u8>)> = None;

    while pos + 2 <= bytes.len() {
        let _family = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]);
        pos += 2;

        let read_field = |p: &mut usize| -> Option<&[u8]> {
            if *p + 2 > bytes.len() {
                return None;
            }
            let len = u16::from_be_bytes([bytes[*p], bytes[*p + 1]]) as usize;
            *p += 2;
            if *p + len > bytes.len() {
                return None;
            }
            let slice = &bytes[*p..*p + len];
            *p += len;
            Some(slice)
        };

        let _addr = read_field(&mut pos)?;
        let disp = read_field(&mut pos)?;
        let name = read_field(&mut pos)?;
        let data = read_field(&mut pos)?;

        if name == b"MIT-MAGIC-COOKIE-1" && !data.is_empty() {
            if disp == target_disp.as_bytes() || disp.is_empty() {
                return Some((name.to_vec(), data.to_vec()));
            }
            if fallback_cookie.is_none() {
                fallback_cookie = Some((name.to_vec(), data.to_vec()));
            }
        }
    }
    fallback_cookie
}

/// Encodes an X11R6 little-endian (`'l'`) connection setup handshake packet.
pub fn build_x11_setup_request(auth_name: &[u8], auth_data: &[u8]) -> Vec<u8> {
    let pad4 = |n: usize| (4 - (n & 3)) & 3;
    let mut buf = Vec::with_capacity(12 + auth_name.len() + auth_data.len() + 8);
    buf.push(b'l'); // Little-endian byte order
    buf.push(0);
    buf.extend_from_slice(&11u16.to_le_bytes()); // X11 major
    buf.extend_from_slice(&0u16.to_le_bytes()); // minor
    buf.extend_from_slice(&(auth_name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(auth_data.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(auth_name);
    buf.resize(buf.len() + pad4(auth_name.len()), 0);
    buf.extend_from_slice(auth_data);
    buf.resize(buf.len() + pad4(auth_data.len()), 0);
    buf
}

/// Parses an X11 connection setup success body (bytes following the 8-byte header).
pub fn parse_x11_setup_body(body: &[u8]) -> Option<X11ServerInfo> {
    if body.len() < 32 {
        return None;
    }
    let u16_at = |off: usize| -> Option<u16> {
        let s = body.get(off..off + 2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    };
    let u32_at = |off: usize| -> Option<u32> {
        let s = body.get(off..off + 4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };

    let rid_base = u32_at(4)?;
    let rid_mask = u32_at(8)?;
    let vendor_len = u16_at(16)? as usize;
    let max_request_words = u16_at(18)?;
    let num_screens = *body.get(20)?;
    let num_formats = *body.get(21)? as usize;
    if num_screens == 0 {
        return None;
    }

    let vendor_padded = (vendor_len + 3) & !3;
    let screen_off = 32 + vendor_padded + num_formats * 8;
    if screen_off + 40 > body.len() {
        return None;
    }
    let root_window = u32_at(screen_off)?;
    let screen_width = u16_at(screen_off + 20)?;
    let screen_height = u16_at(screen_off + 22)?;
    let root_visual = u32_at(screen_off + 32)?;
    let root_depth = *body.get(screen_off + 38)?;

    Some(X11ServerInfo {
        root_window,
        root_visual,
        root_depth,
        screen_width,
        screen_height,
        rid_base,
        rid_mask,
        max_request_words,
    })
}

/// Computes the maximum scanline strip height that keeps a core X11 `PutImage` request strictly
/// within `max_request_words` (zero reliance on `BIG-REQUESTS`).
#[inline]
pub const fn x11_max_strip_rows(fb_w: usize, max_request_words: u16) -> usize {
    if fb_w == 0 {
        return 0;
    }
    let max_w = if max_request_words > 8 {
        (max_request_words as usize) - 6
    } else {
        1
    };
    let rows = max_w / fb_w;
    if rows == 0 { 1 } else { rows }
}

/// Encodes one X11 `PutImage` (opcode 72, format `ZPixmap = 2`) horizontal scanline strip packet.
pub fn build_x11_put_image_strip(
    drawable: u32,
    gc: u32,
    fb: &[u32],
    fb_w: usize,
    y_start: usize,
    strip_h: usize,
    depth: u8,
) -> Vec<u8> {
    let pixel_count = fb_w.saturating_mul(strip_h);
    let data_bytes = pixel_count.saturating_mul(4);
    let total_words = (24 + data_bytes) / 4;
    let mut pkt = Vec::with_capacity(24 + data_bytes);
    pkt.push(72); // PutImage
    pkt.push(2); // ZPixmap
    pkt.extend_from_slice(&(total_words as u16).to_le_bytes());
    pkt.extend_from_slice(&drawable.to_le_bytes());
    pkt.extend_from_slice(&gc.to_le_bytes());
    pkt.extend_from_slice(&(fb_w as u16).to_le_bytes());
    pkt.extend_from_slice(&(strip_h as u16).to_le_bytes());
    pkt.extend_from_slice(&0i16.to_le_bytes()); // dst_x
    pkt.extend_from_slice(&(y_start as i16).to_le_bytes()); // dst_y
    pkt.push(0); // left_pad
    pkt.push(depth);
    pkt.extend_from_slice(&0u16.to_le_bytes());

    let start = y_start.saturating_mul(fb_w);
    let end = start.saturating_add(pixel_count).min(fb.len());
    for &px in &fb[start..end] {
        // 0x00RRGGBB in little-endian matches standard X11 24/32-bit ZPixmap BGRX layout.
        pkt.extend_from_slice(&px.to_le_bytes());
    }
    let expected = 24 + data_bytes;
    if pkt.len() < expected {
        pkt.resize(expected, 0);
    }
    pkt
}

/// Downsamples an `0x00RRGGBB` framebuffer into a 24-bit TrueColor ANSI half-block (`▀`) frame
/// for SSH / Linux TTY observatory fallback (100% pure integer, zero allocations per pixel).
pub fn render_ansi_halfblock_frame(
    fb: &[u32],
    fb_w: usize,
    fb_h: usize,
    cols: usize,
    rows: usize,
) -> String {
    if fb_w == 0 || fb_h == 0 || cols == 0 || rows == 0 || fb.len() < fb_w * fb_h {
        return String::new();
    }
    let mut out = String::with_capacity(cols * rows * 20 + 64);
    out.push_str("\x1b[H");
    let sub_h = rows * 2;
    for r in 0..rows {
        let y_top = ((r * 2) * fb_h) / sub_h;
        let y_bot = (((r * 2) + 1) * fb_h) / sub_h;
        let y_top = y_top.min(fb_h - 1);
        let y_bot = y_bot.min(fb_h - 1);
        for c in 0..cols {
            let x = ((c * fb_w) / cols).min(fb_w - 1);
            let top_px = fb[y_top * fb_w + x];
            let bot_px = fb[y_bot * fb_w + x];
            let (tr, tg, tb) = ((top_px >> 16) & 0xFF, (top_px >> 8) & 0xFF, top_px & 0xFF);
            let (br, bg, bb) = ((bot_px >> 16) & 0xFF, (bot_px >> 8) & 0xFF, bot_px & 0xFF);
            let _ = write!(out, "\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m\u{2580}");
        }
        out.push_str("\x1b[0m");
        if r + 1 < rows {
            out.push('\n');
        }
    }
    out
}

// =========================================================================
// WINDOWS NATIVE WIN32 GDI LAYER (AUDITED FFI — ZERO AUDIO, ZERO FLOATS)
// =========================================================================

#[cfg(windows)]
mod win32 {
    use core::ffi::c_void;

    pub type HWND = *mut c_void;
    pub type HDC = *mut c_void;
    pub type HINSTANCE = *mut c_void;
    pub type HICON = *mut c_void;
    pub type HCURSOR = *mut c_void;
    pub type HBRUSH = *mut c_void;
    pub type HGDIOBJ = *mut c_void;
    pub type HANDLE = *mut c_void;
    pub type HMONITOR = *mut c_void;
    pub type LRESULT = isize;
    pub type WPARAM = usize;
    pub type LPARAM = isize;
    pub type UINT = u32;
    pub type DWORD = u32;
    pub type LONG = i32;
    pub type WORD = u16;
    pub type BOOL = i32;

    pub const WS_CAPTION: DWORD = 0x00C0_0000;
    pub const WS_THICKFRAME: DWORD = 0x0004_0000;
    pub const WS_SYSMENU: DWORD = 0x0008_0000;
    pub const WS_MINIMIZEBOX: DWORD = 0x0002_0000;
    pub const WS_MAXIMIZEBOX: DWORD = 0x0001_0000;
    pub const WS_CLIPCHILDREN: DWORD = 0x0200_0000;
    pub const CS_DBLCLKS: UINT = 0x0008;
    pub const CS_HREDRAW: UINT = 0x0002;
    pub const CS_VREDRAW: UINT = 0x0001;
    pub const IDC_ARROW: *const u16 = 32512 as *const u16;
    pub const BLACK_BRUSH: i32 = 4;

    pub const WM_DESTROY: UINT = 0x0002;
    pub const WM_SIZE: UINT = 0x0005;
    pub const WM_CLOSE: UINT = 0x0010;
    pub const WM_ERASEBKGND: UINT = 0x0014;
    pub const WM_GETMINMAXINFO: UINT = 0x0024;
    pub const WM_DISPLAYCHANGE: UINT = 0x007E;
    pub const WM_NCCALCSIZE: UINT = 0x0083;
    pub const WM_NCHITTEST: UINT = 0x0084;
    pub const WM_NCLBUTTONDOWN: UINT = 0x00A1;
    pub const WM_KEYDOWN: UINT = 0x0100;
    pub const WM_MOUSEMOVE: UINT = 0x0200;
    pub const WM_LBUTTONDOWN: UINT = 0x0201;
    pub const WM_LBUTTONUP: UINT = 0x0202;
    pub const WM_LBUTTONDBLCLK: UINT = 0x0203;
    pub const WM_MOUSEWHEEL: UINT = 0x020A;
    pub const WM_MOVING: UINT = 0x0216;
    pub const WM_EXITSIZEMOVE: UINT = 0x0232;

    pub const SIZE_MINIMIZED: WPARAM = 1;
    pub const VK_ESCAPE: WPARAM = 0x1B;

    pub const HTCLIENT: LRESULT = 1;
    pub const HTCAPTION: WPARAM = 2;
    pub const HTLEFT: LRESULT = 10;
    pub const HTRIGHT: LRESULT = 11;
    pub const HTTOP: LRESULT = 12;
    pub const HTTOPLEFT: LRESULT = 13;
    pub const HTTOPRIGHT: LRESULT = 14;
    pub const HTBOTTOM: LRESULT = 15;
    pub const HTBOTTOMLEFT: LRESULT = 16;
    pub const HTBOTTOMRIGHT: LRESULT = 17;

    pub const PM_REMOVE: UINT = 0x0001;
    pub const SW_MAXIMIZE: i32 = 3;
    pub const SW_MINIMIZE: i32 = 6;
    pub const SW_RESTORE: i32 = 9;
    pub const SM_CXSCREEN: i32 = 0;
    pub const SM_CYSCREEN: i32 = 1;
    pub const SM_CMONITORS: i32 = 80;
    pub const SPI_GETWORKAREA: UINT = 0x0030;
    pub const MONITOR_DEFAULTTONEAREST: DWORD = 2;
    pub const SWP_NOZORDER: UINT = 0x0004;
    pub const SWP_FRAMECHANGED: UINT = 0x0020;
    pub const SWP_NOACTIVATE: UINT = 0x0010;
    pub const DIB_RGB_COLORS: UINT = 0;
    pub const SRCCOPY: DWORD = 0x00CC_0020;
    pub const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct POINT {
        pub x: LONG,
        pub y: LONG,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct RECT {
        pub left: LONG,
        pub top: LONG,
        pub right: LONG,
        pub bottom: LONG,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MONITORINFO {
        pub cb_size: DWORD,
        pub rc_monitor: RECT,
        pub rc_work: RECT,
        pub dw_flags: DWORD,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MINMAXINFO {
        pub pt_reserved: POINT,
        pub pt_max_size: POINT,
        pub pt_max_position: POINT,
        pub pt_min_track_size: POINT,
        pub pt_max_track_size: POINT,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct NCCALCSIZE_PARAMS {
        pub rgrc: [RECT; 3],
        pub lppos: *mut c_void,
    }

    #[repr(C)]
    pub struct MSG {
        pub hwnd: HWND,
        pub message: UINT,
        pub w_param: WPARAM,
        pub l_param: LPARAM,
        pub time: DWORD,
        pub pt: POINT,
    }

    #[repr(C)]
    pub struct WNDCLASSEXW {
        pub cb_size: UINT,
        pub style: UINT,
        pub lpfn_wnd_proc: unsafe extern "system" fn(HWND, UINT, WPARAM, LPARAM) -> LRESULT,
        pub cb_cls_extra: i32,
        pub cb_wnd_extra: i32,
        pub h_instance: HINSTANCE,
        pub h_icon: HICON,
        pub h_cursor: HCURSOR,
        pub hbr_background: HBRUSH,
        pub lpsz_menu_name: *const u16,
        pub lpsz_class_name: *const u16,
        pub h_icon_sm: HICON,
    }

    #[repr(C)]
    pub struct BITMAPINFOHEADER {
        pub bi_size: DWORD,
        pub bi_width: LONG,
        pub bi_height: LONG,
        pub bi_planes: WORD,
        pub bi_bit_count: WORD,
        pub bi_compression: DWORD,
        pub bi_size_image: DWORD,
        pub bi_x_pels_per_meter: LONG,
        pub bi_y_pels_per_meter: LONG,
        pub bi_clr_used: DWORD,
        pub bi_clr_important: DWORD,
    }

    #[repr(C)]
    pub struct BITMAPINFO {
        pub bmi_header: BITMAPINFOHEADER,
        pub bmi_colors: [u32; 1],
    }

    pub const ATTACH_PARENT_PROCESS: DWORD = u32::MAX;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetModuleHandleW(lp_module_name: *const u16) -> HINSTANCE;
        pub fn GetCurrentThread() -> HANDLE;
        pub fn SetThreadPriority(h_thread: HANDLE, n_priority: i32) -> BOOL;
        pub fn Sleep(dw_milliseconds: DWORD);
        pub fn AttachConsole(dw_process_id: DWORD) -> BOOL;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        pub fn SetProcessDPIAware() -> BOOL;
        pub fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) -> WORD;
        pub fn CreateWindowExW(
            dw_ex_style: DWORD,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: DWORD,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: HWND,
            h_menu: HANDLE,
            h_instance: HINSTANCE,
            lp_param: *mut c_void,
        ) -> HWND;
        pub fn DefWindowProcW(h_wnd: HWND, msg: UINT, w_param: WPARAM, l_param: LPARAM) -> LRESULT;
        pub fn PeekMessageW(
            lp_msg: *mut MSG,
            h_wnd: HWND,
            w_msg_filter_min: UINT,
            w_msg_filter_max: UINT,
            w_remove_msg: UINT,
        ) -> BOOL;
        pub fn TranslateMessage(lp_msg: *const MSG) -> BOOL;
        pub fn DispatchMessageW(lp_msg: *const MSG) -> LRESULT;
        pub fn LoadCursorW(h_instance: HINSTANCE, lp_cursor_name: *const u16) -> HCURSOR;
        pub fn LoadIconW(h_instance: HINSTANCE, lp_icon_name: *const u16) -> HICON;
        pub fn CreateIconFromResourceEx(
            presbits: *const u8,
            dw_res_size: DWORD,
            f_icon: BOOL,
            dw_ver: DWORD,
            cx_desired: i32,
            cy_desired: i32,
            flags: UINT,
        ) -> HICON;
        pub fn GetDC(h_wnd: HWND) -> HDC;
        pub fn ReleaseDC(h_wnd: HWND, h_dc: HDC) -> i32;
        pub fn ShowWindow(h_wnd: HWND, n_cmd_show: i32) -> BOOL;
        pub fn IsIconic(h_wnd: HWND) -> BOOL;
        pub fn IsZoomed(h_wnd: HWND) -> BOOL;
        pub fn FlashWindow(h_wnd: HWND, b_invert: BOOL) -> BOOL;
        pub fn SetWindowPos(
            h_wnd: HWND,
            h_wnd_insert_after: HWND,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: UINT,
        ) -> BOOL;
        pub fn GetWindowRect(h_wnd: HWND, lp_rect: *mut RECT) -> BOOL;
        pub fn GetClientRect(h_wnd: HWND, lp_rect: *mut RECT) -> BOOL;
        pub fn GetSystemMetrics(n_index: i32) -> i32;
        pub fn SystemParametersInfoW(
            ui_action: UINT,
            ui_param: UINT,
            pv_param: *mut c_void,
            f_win_ini: UINT,
        ) -> BOOL;
        pub fn MonitorFromWindow(hwnd: HWND, dw_flags: DWORD) -> HMONITOR;
        pub fn MonitorFromRect(lprc: *const RECT, dw_flags: DWORD) -> HMONITOR;
        pub fn GetMonitorInfoW(h_monitor: HMONITOR, lpmi: *mut MONITORINFO) -> BOOL;
        pub fn GetCursorPos(lp_point: *mut POINT) -> BOOL;
        pub fn ScreenToClient(h_wnd: HWND, lp_point: *mut POINT) -> BOOL;
        pub fn ReleaseCapture() -> BOOL;
        pub fn SendMessageW(h_wnd: HWND, msg: UINT, w_param: WPARAM, l_param: LPARAM) -> LRESULT;
        pub fn DestroyWindow(h_wnd: HWND) -> BOOL;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        pub fn GetStockObject(i: i32) -> HGDIOBJ;
        pub fn StretchDIBits(
            hdc: HDC,
            x_dest: i32,
            y_dest: i32,
            dest_width: i32,
            dest_height: i32,
            x_src: i32,
            y_src: i32,
            src_width: i32,
            src_height: i32,
            lp_bits: *const c_void,
            lpbmi: *const BITMAPINFO,
            i_usage: UINT,
            rop: DWORD,
        ) -> i32;
    }
}

#[cfg(windows)]
static EVENT_QUEUE: std::sync::Mutex<Vec<PlatformEvent>> = std::sync::Mutex::new(Vec::new());
#[cfg(windows)]
static HOTKEY_QUEUE: std::sync::Mutex<Vec<PlatformHotkey>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
#[inline]
fn rect_to_screen(r: win32::RECT) -> ScreenRect {
    ScreenRect::new(r.left, r.top, r.right, r.bottom)
}

#[cfg(windows)]
#[inline]
fn screen_to_rect(r: ScreenRect) -> win32::RECT {
    win32::RECT {
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
    }
}

#[cfg(windows)]
unsafe fn query_monitor_work_area(hwnd: win32::HWND) -> (ScreenRect, ScreenRect) {
    let mut mi = win32::MONITORINFO {
        cb_size: core::mem::size_of::<win32::MONITORINFO>() as u32,
        ..Default::default()
    };
    let hmon = unsafe { win32::MonitorFromWindow(hwnd, win32::MONITOR_DEFAULTTONEAREST) };
    if !hmon.is_null() && unsafe { win32::GetMonitorInfoW(hmon, &mut mi) } != 0 {
        return (rect_to_screen(mi.rc_work), rect_to_screen(mi.rc_monitor));
    }
    let fallback = unsafe { query_primary_work_area() };
    (fallback, fallback)
}

#[cfg(windows)]
unsafe fn query_primary_work_area() -> ScreenRect {
    let mut work = win32::RECT::default();
    let ok = unsafe {
        win32::SystemParametersInfoW(
            win32::SPI_GETWORKAREA,
            0,
            (&mut work as *mut win32::RECT).cast(),
            0,
        )
    };
    if ok != 0 && work.right > work.left && work.bottom > work.top {
        rect_to_screen(work)
    } else {
        let sw =
            unsafe { win32::GetSystemMetrics(win32::SM_CXSCREEN) }.max(MIN_WINDOW_WIDTH as i32);
        let sh =
            unsafe { win32::GetSystemMetrics(win32::SM_CYSCREEN) }.max(MIN_WINDOW_HEIGHT as i32);
        ScreenRect::new(0, 0, sw, sh)
    }
}

#[cfg(windows)]
unsafe fn enforce_window_in_monitor_bounds(hwnd: win32::HWND, apply_snap: bool) {
    if unsafe { win32::IsIconic(hwnd) != 0 || win32::IsZoomed(hwnd) != 0 } {
        return;
    }
    let mut cur = win32::RECT::default();
    if unsafe { win32::GetWindowRect(hwnd, &mut cur) } == 0 {
        return;
    }
    let single_monitor = unsafe { win32::GetSystemMetrics(win32::SM_CMONITORS) } <= 1;
    let (work, _) = unsafe { query_monitor_work_area(hwnd) };
    let cur_sr = rect_to_screen(cur);
    let clamped = clamp_rect_to_work_area(cur_sr, work, single_monitor, apply_snap);
    if clamped != cur_sr {
        let _ = unsafe {
            win32::SetWindowPos(
                hwnd,
                core::ptr::null_mut(),
                clamped.left,
                clamped.top,
                clamped.width(),
                clamped.height(),
                win32::SWP_NOZORDER | win32::SWP_NOACTIVATE,
            )
        };
    }
}

#[cfg(windows)]
unsafe extern "system" fn radiant_wnd_proc(
    hwnd: win32::HWND,
    msg: win32::UINT,
    w_param: win32::WPARAM,
    l_param: win32::LPARAM,
) -> win32::LRESULT {
    let client_xy = |lp: isize| {
        (
            ((lp as i16) as i32).max(0) as usize,
            (((lp >> 16) as i16) as i32).max(0) as usize,
        )
    };
    match msg {
        win32::WM_ERASEBKGND => 1,
        win32::WM_NCCALCSIZE => {
            if w_param != 0 && l_param != 0 {
                if unsafe { win32::IsZoomed(hwnd) } != 0 {
                    let (work, _) = unsafe { query_monitor_work_area(hwnd) };
                    let params = l_param as *mut win32::NCCALCSIZE_PARAMS;
                    unsafe {
                        (*params).rgrc[0] = screen_to_rect(work);
                    }
                }
            }
            0
        }
        win32::WM_GETMINMAXINFO => {
            if l_param != 0 {
                let (work, mon) = unsafe { query_monitor_work_area(hwnd) };
                let mmi = l_param as *mut win32::MINMAXINFO;
                unsafe {
                    (*mmi).pt_max_position.x = work.left - mon.left;
                    (*mmi).pt_max_position.y = work.top - mon.top;
                    (*mmi).pt_max_size.x = work.width().min(MAX_WINDOW_WIDTH as i32);
                    (*mmi).pt_max_size.y = work.height().min(MAX_WINDOW_HEIGHT as i32);
                    (*mmi).pt_min_track_size.x =
                        (MIN_WINDOW_WIDTH as i32).min(work.width().max(320));
                    (*mmi).pt_min_track_size.y =
                        (MIN_WINDOW_HEIGHT as i32).min(work.height().max(240));
                    (*mmi).pt_max_track_size.x = MAX_WINDOW_WIDTH as i32;
                    (*mmi).pt_max_track_size.y = MAX_WINDOW_HEIGHT as i32;
                }
            }
            0
        }
        win32::WM_NCHITTEST => {
            let zoomed = unsafe { win32::IsZoomed(hwnd) != 0 };
            if zoomed {
                return win32::HTCLIENT;
            }
            let sx = (l_param as i16) as i32;
            let sy = ((l_param >> 16) as i16) as i32;
            let mut wr = win32::RECT::default();
            if unsafe { win32::GetWindowRect(hwnd, &mut wr) } == 0 {
                return win32::HTCLIENT;
            }
            let zone = hit_test_resize_zone(
                sx - wr.left,
                sy - wr.top,
                wr.right - wr.left,
                wr.bottom - wr.top,
                RESIZE_BORDER_PX,
                false,
            );
            match zone {
                ResizeZone::Client => win32::HTCLIENT,
                ResizeZone::Left => win32::HTLEFT,
                ResizeZone::Right => win32::HTRIGHT,
                ResizeZone::Top => win32::HTTOP,
                ResizeZone::Bottom => win32::HTBOTTOM,
                ResizeZone::TopLeft => win32::HTTOPLEFT,
                ResizeZone::TopRight => win32::HTTOPRIGHT,
                ResizeZone::BottomLeft => win32::HTBOTTOMLEFT,
                ResizeZone::BottomRight => win32::HTBOTTOMRIGHT,
            }
        }
        win32::WM_MOVING => {
            if l_param != 0 {
                let r_ptr = l_param as *mut win32::RECT;
                let proposed = unsafe { *r_ptr };
                let single_monitor = unsafe { win32::GetSystemMetrics(win32::SM_CMONITORS) } <= 1;
                let mut mi = win32::MONITORINFO {
                    cb_size: core::mem::size_of::<win32::MONITORINFO>() as u32,
                    ..Default::default()
                };
                let hmon =
                    unsafe { win32::MonitorFromRect(&proposed, win32::MONITOR_DEFAULTTONEAREST) };
                let work =
                    if !hmon.is_null() && unsafe { win32::GetMonitorInfoW(hmon, &mut mi) } != 0 {
                        rect_to_screen(mi.rc_work)
                    } else {
                        unsafe { query_primary_work_area() }
                    };
                let clamped =
                    clamp_rect_to_work_area(rect_to_screen(proposed), work, single_monitor, true);
                unsafe {
                    *r_ptr = screen_to_rect(clamped);
                }
                return 1;
            }
            0
        }
        win32::WM_EXITSIZEMOVE | win32::WM_DISPLAYCHANGE => {
            if unsafe { win32::IsZoomed(hwnd) != 0 } {
                let (work, _) = unsafe { query_monitor_work_area(hwnd) };
                let _ = unsafe {
                    win32::SetWindowPos(
                        hwnd,
                        core::ptr::null_mut(),
                        work.left,
                        work.top,
                        work.width().min(MAX_WINDOW_WIDTH as i32),
                        work.height().min(MAX_WINDOW_HEIGHT as i32),
                        win32::SWP_NOZORDER | win32::SWP_FRAMECHANGED | win32::SWP_NOACTIVATE,
                    )
                };
            } else {
                unsafe { enforce_window_in_monitor_bounds(hwnd, true) };
            }
            0
        }
        win32::WM_CLOSE | win32::WM_DESTROY => {
            if let Ok(mut q) = EVENT_QUEUE.lock() {
                q.push(PlatformEvent::CloseRequested);
            }
            0
        }
        win32::WM_KEYDOWN => {
            let is_repeat = (l_param & (1_isize << 30)) != 0;
            if w_param == win32::VK_ESCAPE {
                if !is_repeat {
                    if let Ok(mut q) = EVENT_QUEUE.lock() {
                        q.push(PlatformEvent::KeyEscape);
                    }
                }
            } else if !is_repeat {
                if let Some(hk) = translate_vk_hotkey(w_param) {
                    if let Ok(mut hq) = HOTKEY_QUEUE.lock() {
                        hq.push(hk);
                    }
                }
            }
            0
        }
        win32::WM_SIZE => {
            if w_param == win32::SIZE_MINIMIZED {
                if let Ok(mut q) = EVENT_QUEUE.lock() {
                    q.push(PlatformEvent::Minimized);
                }
            } else {
                let w = (l_param & 0xFFFF) as usize;
                let h = ((l_param >> 16) & 0xFFFF) as usize;
                if w > 0 && h > 0 {
                    if let Ok(mut q) = EVENT_QUEUE.lock() {
                        q.push(PlatformEvent::Resized {
                            width: w.min(MAX_WINDOW_WIDTH),
                            height: h.min(MAX_WINDOW_HEIGHT),
                        });
                    }
                }
            }
            0
        }
        win32::WM_MOUSEMOVE => {
            let (x, y) = client_xy(l_param);
            if let Ok(mut q) = EVENT_QUEUE.lock() {
                q.push(PlatformEvent::MouseMove { x, y });
            }
            0
        }
        win32::WM_LBUTTONDOWN => {
            let (x, y) = client_xy(l_param);
            if let Ok(mut q) = EVENT_QUEUE.lock() {
                q.push(PlatformEvent::MouseDown { x, y });
            }
            0
        }
        win32::WM_LBUTTONUP => {
            let (x, y) = client_xy(l_param);
            if let Ok(mut q) = EVENT_QUEUE.lock() {
                q.push(PlatformEvent::MouseUp { x, y });
            }
            0
        }
        win32::WM_LBUTTONDBLCLK => {
            let (x, y) = client_xy(l_param);
            if let Ok(mut q) = EVENT_QUEUE.lock() {
                q.push(PlatformEvent::MouseDoubleClick { x, y });
            }
            0
        }
        win32::WM_MOUSEWHEEL => {
            let delta_120ths = ((w_param >> 16) as i16) as i32;
            if let Ok(mut q) = EVENT_QUEUE.lock() {
                q.push(PlatformEvent::MouseWheel { delta_120ths });
            }
            0
        }
        _ => unsafe { win32::DefWindowProcW(hwnd, msg, w_param, l_param) },
    }
}

// =========================================================================
// LINUX PURE-RUST X11 CLIENT + ANSI/HEADLESS FALLBACK (100% SAFE RUST)
// =========================================================================

#[cfg(all(unix, not(windows)))]
mod unix_backend {
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::path::PathBuf;

    use super::{
        DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, MAX_WINDOW_HEIGHT, MAX_WINDOW_WIDTH,
        PlatformEvent, PlatformHotkey, RADIANT_ICON_64_RGBA, WHEEL_DELTA_NOTCH, X11ServerInfo, build_x11_net_wm_icon_payload, build_x11_put_image_strip,
        build_x11_setup_request, parse_x11_display_number, parse_x11_setup_body,
        parse_xauthority_cookie, render_ansi_halfblock_frame, translate_x11_keysym,
        x11_max_strip_rows,
    };

    pub enum UnixDisplay {
        X11(X11Client),
        AnsiTty { cols: usize, rows: usize },
        Headless,
    }

    pub struct X11Client {
        stream: UnixStream,
        info: X11ServerInfo,
        win_id: u32,
        gc_id: u32,
        wm_delete_atom: u32,
        pub width: usize,
        pub height: usize,
        pub cursor_pos: Option<(usize, usize)>,
        pub minimized: bool,
        read_buf: Vec<u8>,
        pending_hotkeys: Vec<PlatformHotkey>,
    }

    impl X11Client {
        pub fn connect(title: &str) -> Option<Self> {
            let disp = std::env::var("DISPLAY").ok()?;
            let disp_num = parse_x11_display_number(&disp)?;
            let sock_path = format!("/tmp/.X11-unix/X{disp_num}");
            let mut stream = UnixStream::connect(&sock_path).ok()?;

            let (auth_name, auth_data) = load_xauthority(disp_num).unwrap_or_default();
            let setup_req = build_x11_setup_request(&auth_name, &auth_data);
            stream.write_all(&setup_req).ok()?;

            let mut hdr = [0u8; 8];
            stream.read_exact(&mut hdr).ok()?;
            if hdr[0] != 1 {
                return None;
            }
            let extra_words = u16::from_le_bytes([hdr[6], hdr[7]]) as usize;
            let mut body = vec![0u8; extra_words * 4];
            stream.read_exact(&mut body).ok()?;
            let info = parse_x11_setup_body(&body)?;

            let win_id = info.rid_base | (1 & info.rid_mask);
            let gc_id = info.rid_base | (2 & info.rid_mask);
            let width =
                (info.screen_width as usize).clamp(DEFAULT_FRAME_WIDTH / 2, MAX_WINDOW_WIDTH);
            let height =
                (info.screen_height as usize).clamp(DEFAULT_FRAME_HEIGHT / 2, MAX_WINDOW_HEIGHT);

            // CreateWindow (opcode 1) with Black background + EventMask
            let event_mask: u32 = 0x0000_0001 // KeyPress
                | 0x0000_0004 // ButtonPress
                | 0x0000_0008 // ButtonRelease
                | 0x0000_0040 // PointerMotion
                | 0x0002_0000; // StructureNotify
            let value_mask: u32 = 0x0000_0002 | 0x0000_0800; // BackgroundPixel | EventMask
            let mut cw = Vec::with_capacity(40);
            cw.push(1); // CreateWindow
            cw.push(info.root_depth);
            cw.extend_from_slice(&10u16.to_le_bytes()); // 10 words = 40 bytes
            cw.extend_from_slice(&win_id.to_le_bytes());
            cw.extend_from_slice(&info.root_window.to_le_bytes());
            cw.extend_from_slice(&0i16.to_le_bytes()); // x
            cw.extend_from_slice(&0i16.to_le_bytes()); // y
            cw.extend_from_slice(&(width as u16).to_le_bytes());
            cw.extend_from_slice(&(height as u16).to_le_bytes());
            cw.extend_from_slice(&0u16.to_le_bytes()); // border_width
            cw.extend_from_slice(&1u16.to_le_bytes()); // InputOutput
            cw.extend_from_slice(&info.root_visual.to_le_bytes());
            cw.extend_from_slice(&value_mask.to_le_bytes());
            cw.extend_from_slice(&0u32.to_le_bytes()); // black pixel
            cw.extend_from_slice(&event_mask.to_le_bytes());
            stream.write_all(&cw).ok()?;

            // CreateGC (opcode 55)
            let mut gc = Vec::with_capacity(16);
            gc.push(55);
            gc.push(0);
            gc.extend_from_slice(&4u16.to_le_bytes());
            gc.extend_from_slice(&gc_id.to_le_bytes());
            gc.extend_from_slice(&win_id.to_le_bytes());
            gc.extend_from_slice(&0u32.to_le_bytes());
            stream.write_all(&gc).ok()?;

            // Set WM_NAME (atom 39, type STRING = 31)
            set_x11_string_prop(&mut stream, win_id, 39, 31, title.as_bytes()).ok()?;

            // Request WM_DELETE_WINDOW protocol cleanly (best-effort)
            let wm_protocols = intern_atom(&mut stream, b"WM_PROTOCOLS").unwrap_or(0);
            let wm_delete_atom = intern_atom(&mut stream, b"WM_DELETE_WINDOW").unwrap_or(0);
            if wm_protocols != 0 && wm_delete_atom != 0 {
                let mut cp = Vec::with_capacity(28);
                cp.push(18); // ChangeProperty
                cp.push(0); // Replace
                cp.extend_from_slice(&7u16.to_le_bytes());
                cp.extend_from_slice(&win_id.to_le_bytes());
                cp.extend_from_slice(&wm_protocols.to_le_bytes());
                cp.extend_from_slice(&4u32.to_le_bytes()); // ATOM
                cp.push(32); // format
                cp.extend_from_slice(&[0, 0, 0]);
                cp.extend_from_slice(&1u32.to_le_bytes());
                cp.extend_from_slice(&wm_delete_atom.to_le_bytes());
                let _ = stream.write_all(&cp);
            }

            // Set EWMH _NET_WM_ICON (64x64 procedural astrolabe, type CARDINAL = 6, format 32)
            let net_wm_icon = intern_atom(&mut stream, b"_NET_WM_ICON").unwrap_or(0);
            if net_wm_icon != 0 && RADIANT_ICON_64_RGBA.len() == 64 * 64 * 4 {
                let payload = build_x11_net_wm_icon_payload(64, RADIANT_ICON_64_RGBA);
                let data_words = (payload.len() / 4) as u32;
                let req_words = 6u32.saturating_add(data_words);
                if req_words <= (info.max_request_words as u32) && req_words <= (u16::MAX as u32) {
                    let mut cp = Vec::with_capacity(24 + payload.len());
                    cp.push(18); // ChangeProperty
                    cp.push(0); // Replace
                    cp.extend_from_slice(&(req_words as u16).to_le_bytes());
                    cp.extend_from_slice(&win_id.to_le_bytes());
                    cp.extend_from_slice(&net_wm_icon.to_le_bytes());
                    cp.extend_from_slice(&6u32.to_le_bytes()); // CARDINAL
                    cp.push(32); // format = 32-bit
                    cp.extend_from_slice(&[0, 0, 0]);
                    cp.extend_from_slice(&data_words.to_le_bytes());
                    cp.extend_from_slice(&payload);
                    let _ = stream.write_all(&cp);
                }
            }

            // MapWindow (opcode 8)
            let mut mw = [0u8; 8];
            mw[0] = 8;
            mw[2..4].copy_from_slice(&2u16.to_le_bytes());
            mw[4..8].copy_from_slice(&win_id.to_le_bytes());
            stream.write_all(&mw).ok()?;
            let _ = stream.flush();
            let _ = stream.set_nonblocking(true);

            Some(Self {
                stream,
                info,
                win_id,
                gc_id,
                wm_delete_atom,
                width,
                height,
                cursor_pos: None,
                minimized: false,
                read_buf: Vec::with_capacity(256),
                pending_hotkeys: Vec::new(),
            })
        }

        pub fn poll_events(&mut self) -> Vec<PlatformEvent> {
            let mut tmp = [0u8; 512];
            loop {
                match self.stream.read(&mut tmp) {
                    Ok(0) => {
                        return vec![PlatformEvent::CloseRequested];
                    }
                    Ok(n) => self.read_buf.extend_from_slice(&tmp[..n]),
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }

            let mut out = Vec::new();
            while self.read_buf.len() >= 32 {
                let ev: Vec<u8> = self.read_buf.drain(..32).collect();
                let code = ev[0] & 0x7F;
                match code {
                    2 => {
                        // KeyPress: minimal evdev keycode mapping for core hotkeys & Esc
                        let keycode = ev[1];
                        if keycode == 9 {
                            out.push(PlatformEvent::KeyEscape);
                        } else if let Some(ks) = evdev_keycode_to_keysym(keycode) {
                            if let Some(hk) = translate_x11_keysym(ks) {
                                self.pending_hotkeys.push(hk);
                            }
                        }
                    }
                    4 => {
                        // ButtonPress
                        let btn = ev[1];
                        let x = i16::from_le_bytes([ev[24], ev[25]]).max(0) as usize;
                        let y = i16::from_le_bytes([ev[26], ev[27]]).max(0) as usize;
                        self.cursor_pos = Some((x, y));
                        match btn {
                            1 => out.push(PlatformEvent::MouseDown { x, y }),
                            4 => out.push(PlatformEvent::MouseWheel {
                                delta_120ths: WHEEL_DELTA_NOTCH,
                            }),
                            5 => out.push(PlatformEvent::MouseWheel {
                                delta_120ths: -WHEEL_DELTA_NOTCH,
                            }),
                            _ => {}
                        }
                    }
                    5 => {
                        // ButtonRelease
                        if ev[1] == 1 {
                            let x = i16::from_le_bytes([ev[24], ev[25]]).max(0) as usize;
                            let y = i16::from_le_bytes([ev[26], ev[27]]).max(0) as usize;
                            self.cursor_pos = Some((x, y));
                            out.push(PlatformEvent::MouseUp { x, y });
                        }
                    }
                    6 => {
                        // MotionNotify
                        let x = i16::from_le_bytes([ev[24], ev[25]]).max(0) as usize;
                        let y = i16::from_le_bytes([ev[26], ev[27]]).max(0) as usize;
                        self.cursor_pos = Some((x, y));
                        out.push(PlatformEvent::MouseMove { x, y });
                    }
                    18 => {
                        // UnmapNotify (minimized / hidden)
                        self.minimized = true;
                        out.push(PlatformEvent::Minimized);
                    }
                    19 => {
                        // MapNotify (restored)
                        self.minimized = false;
                    }
                    22 => {
                        // ConfigureNotify
                        let w = u16::from_le_bytes([ev[16], ev[17]]) as usize;
                        let h = u16::from_le_bytes([ev[18], ev[19]]) as usize;
                        if w > 0 && h > 0 && (w != self.width || h != self.height) {
                            self.width = w.min(MAX_WINDOW_WIDTH);
                            self.height = h.min(MAX_WINDOW_HEIGHT);
                            out.push(PlatformEvent::Resized {
                                width: self.width,
                                height: self.height,
                            });
                        }
                    }
                    33 => {
                        // ClientMessage (WM_DELETE_WINDOW)
                        let atom = u32::from_le_bytes([ev[12], ev[13], ev[14], ev[15]]);
                        if self.wm_delete_atom != 0 && atom == self.wm_delete_atom {
                            out.push(PlatformEvent::CloseRequested);
                        }
                    }
                    _ => {}
                }
            }
            out
        }

        pub fn take_hotkeys(&mut self) -> Vec<PlatformHotkey> {
            core::mem::take(&mut self.pending_hotkeys)
        }

        pub fn present(&mut self, fb: &[u32], fb_w: usize, fb_h: usize) {
            if self.minimized || fb_w == 0 || fb_h == 0 || fb.len() < fb_w * fb_h {
                return;
            }
            let max_rows = x11_max_strip_rows(fb_w, self.info.max_request_words);
            let mut y = 0usize;
            while y < fb_h {
                let rows = max_rows.min(fb_h - y);
                let pkt = build_x11_put_image_strip(
                    self.win_id,
                    self.gc_id,
                    fb,
                    fb_w,
                    y,
                    rows,
                    self.info.root_depth,
                );
                if self.stream.write_all(&pkt).is_err() {
                    break;
                }
                y += rows;
            }
            let _ = self.stream.flush();
        }
    }

    fn load_xauthority(disp_num: u32) -> Option<(Vec<u8>, Vec<u8>)> {
        let path = std::env::var("XAUTHORITY")
            .map(PathBuf::from)
            .ok()
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| PathBuf::from(h).join(".Xauthority"))
            })?;
        let bytes = std::fs::read(path).ok()?;
        parse_xauthority_cookie(&bytes, disp_num)
    }

    fn set_x11_string_prop(
        stream: &mut UnixStream,
        win_id: u32,
        prop: u32,
        ty: u32,
        val: &[u8],
    ) -> std::io::Result<()> {
        let pad = (4 - (val.len() & 3)) & 3;
        let words = (24 + val.len() + pad) / 4;
        let mut pkt = Vec::with_capacity(24 + val.len() + pad);
        pkt.push(18); // ChangeProperty
        pkt.push(0); // Replace
        pkt.extend_from_slice(&(words as u16).to_le_bytes());
        pkt.extend_from_slice(&win_id.to_le_bytes());
        pkt.extend_from_slice(&prop.to_le_bytes());
        pkt.extend_from_slice(&ty.to_le_bytes());
        pkt.push(8);
        pkt.extend_from_slice(&[0, 0, 0]);
        pkt.extend_from_slice(&(val.len() as u32).to_le_bytes());
        pkt.extend_from_slice(val);
        pkt.resize(pkt.len() + pad, 0);
        stream.write_all(&pkt)
    }

    fn intern_atom(stream: &mut UnixStream, name: &[u8]) -> Option<u32> {
        let pad = (4 - (name.len() & 3)) & 3;
        let words = (8 + name.len() + pad) / 4;
        let mut pkt = Vec::with_capacity(8 + name.len() + pad);
        pkt.push(16); // InternAtom
        pkt.push(0); // only_if_exists = false
        pkt.extend_from_slice(&(words as u16).to_le_bytes());
        pkt.extend_from_slice(&(name.len() as u16).to_le_bytes());
        pkt.extend_from_slice(&0u16.to_le_bytes());
        pkt.extend_from_slice(name);
        pkt.resize(pkt.len() + pad, 0);
        stream.write_all(&pkt).ok()?;
        stream.flush().ok()?;
        let mut reply = [0u8; 32];
        stream.read_exact(&mut reply).ok()?;
        if reply[0] != 1 {
            return None;
        }
        Some(u32::from_le_bytes([
            reply[8], reply[9], reply[10], reply[11],
        ]))
    }

    const fn evdev_keycode_to_keysym(kc: u8) -> Option<u32> {
        match kc {
            23 => Some(0xFF09), // Tab
            33 => Some(0x0070), // p
            43 => Some(0x0068), // h
            67 => Some(0xFFBE), // F1
            56 => Some(0x0062), // b
            95 => Some(0xFFC8), // F11
            65 => Some(0x0020), // Space
            27 => Some(0x0072), // r
            10 => Some(0x0031), // 1
            11 => Some(0x0032), // 2
            12 => Some(0x0033), // 3
            13 => Some(0x0034), // 4
            _ => None,
        }
    }

    pub fn open_display(title: &str, headless: bool) -> (UnixDisplay, usize, usize) {
        if headless {
            return (
                UnixDisplay::Headless,
                DEFAULT_FRAME_WIDTH,
                DEFAULT_FRAME_HEIGHT,
            );
        }
        if let Some(x11) = X11Client::connect(title) {
            let (w, h) = (x11.width, x11.height);
            return (UnixDisplay::X11(x11), w, h);
        }
        if std::env::var("TERM").is_ok() {
            return (
                UnixDisplay::AnsiTty { cols: 96, rows: 28 },
                DEFAULT_FRAME_WIDTH,
                DEFAULT_FRAME_HEIGHT,
            );
        }
        (
            UnixDisplay::Headless,
            DEFAULT_FRAME_WIDTH,
            DEFAULT_FRAME_HEIGHT,
        )
    }

    pub fn present_ansi(fb: &[u32], fb_w: usize, fb_h: usize, cols: usize, rows: usize) {
        let frame = render_ansi_halfblock_frame(fb, fb_w, fb_h, cols, rows);
        if !frame.is_empty() {
            let mut stdout = std::io::stdout().lock();
            let _ = stdout.write_all(frame.as_bytes());
            let _ = stdout.flush();
        }
    }
}

// =========================================================================
// UNIFIED CROSS-PLATFORM WINDOW HANDLE
// =========================================================================

pub struct PlatformWindow {
    pub width: usize,
    pub height: usize,
    pub is_maximized: bool,
    pub is_headless: bool,
    #[cfg(windows)]
    hwnd: win32::HWND,
    #[cfg(all(unix, not(windows)))]
    unix_display: unix_backend::UnixDisplay,
}

impl PlatformWindow {
    /// Creates a modern workspace-maximized observatory window (unless `start_minimized` or
    /// `headless` is explicitly requested).
    pub fn create(title: &str, start_minimized: bool, headless: bool) -> Result<Self, String> {
        #[cfg(windows)]
        {
            if headless {
                return Ok(Self {
                    width: DEFAULT_FRAME_WIDTH,
                    height: DEFAULT_FRAME_HEIGHT,
                    is_maximized: false,
                    is_headless: true,
                    hwnd: core::ptr::null_mut(),
                });
            }
            unsafe {
                let _ = win32::SetProcessDPIAware();
                let h_inst = win32::GetModuleHandleW(core::ptr::null());
                let class_name: Vec<u16> = "ENMEI_THE_RADIANT_WND\0".encode_utf16().collect();
                let title_w: Vec<u16> = format!("{title}\0").encode_utf16().collect();

                let mut h_icon = win32::LoadIconW(h_inst, 1usize as *const u16);
                if h_icon.is_null() {
                    h_icon = win32::CreateIconFromResourceEx(
                        RADIANT_ICON_64_DIB.as_ptr(),
                        RADIANT_ICON_64_DIB.len() as win32::DWORD,
                        1,
                        0x0003_0000,
                        64,
                        64,
                        0,
                    );
                }
                let wc = win32::WNDCLASSEXW {
                    cb_size: core::mem::size_of::<win32::WNDCLASSEXW>() as u32,
                    style: win32::CS_HREDRAW | win32::CS_VREDRAW | win32::CS_DBLCLKS,
                    lpfn_wnd_proc: radiant_wnd_proc,
                    cb_cls_extra: 0,
                    cb_wnd_extra: 0,
                    h_instance: h_inst,
                    h_icon,
                    h_cursor: win32::LoadCursorW(core::ptr::null_mut(), win32::IDC_ARROW),
                    hbr_background: win32::GetStockObject(win32::BLACK_BRUSH),
                    lpsz_menu_name: core::ptr::null(),
                    lpsz_class_name: class_name.as_ptr(),
                    h_icon_sm: h_icon,
                };
                let _ = win32::RegisterClassExW(&wc);

                let primary_work = query_primary_work_area();
                let restored = compute_restored_rect(primary_work);
                let style = win32::WS_CAPTION
                    | win32::WS_THICKFRAME
                    | win32::WS_SYSMENU
                    | win32::WS_MINIMIZEBOX
                    | win32::WS_MAXIMIZEBOX
                    | win32::WS_CLIPCHILDREN;

                let hwnd = win32::CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    title_w.as_ptr(),
                    style,
                    restored.left,
                    restored.top,
                    restored.width(),
                    restored.height(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    h_inst,
                    core::ptr::null_mut(),
                );
                if hwnd.is_null() {
                    return Err("CreateWindowExW failed".into());
                }

                // Launch directly maximized to the workspace (respecting taskbar), unless minimized.
                let show_cmd = if start_minimized {
                    win32::SW_MINIMIZE
                } else {
                    win32::SW_MAXIMIZE
                };
                let _ = win32::ShowWindow(hwnd, show_cmd);
                let _ = win32::SetWindowPos(
                    hwnd,
                    core::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    win32::SWP_NOZORDER
                        | win32::SWP_FRAMECHANGED
                        | win32::SWP_NOACTIVATE
                        | 0x0001 // SWP_NOSIZE
                        | 0x0002, // SWP_NOMOVE
                );

                let mut cr = win32::RECT::default();
                let (w, h) = if win32::GetClientRect(hwnd, &mut cr) != 0
                    && cr.right > cr.left
                    && cr.bottom > cr.top
                {
                    (
                        ((cr.right - cr.left) as usize).clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH),
                        ((cr.bottom - cr.top) as usize).clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT),
                    )
                } else {
                    (
                        (primary_work.width() as usize).clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH),
                        (primary_work.height() as usize)
                            .clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT),
                    )
                };
                let is_maximized = win32::IsZoomed(hwnd) != 0;

                return Ok(Self {
                    width: w,
                    height: h,
                    is_maximized,
                    is_headless: false,
                    hwnd,
                });
            }
        }
        #[cfg(all(unix, not(windows)))]
        {
            let _ = start_minimized;
            let (unix_display, width, height) = unix_backend::open_display(title, headless);
            let is_headless = matches!(unix_display, unix_backend::UnixDisplay::Headless);
            Ok(Self {
                width,
                height,
                is_maximized: true,
                is_headless,
                unix_display,
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = (title, start_minimized, headless);
            Ok(Self {
                width: DEFAULT_FRAME_WIDTH,
                height: DEFAULT_FRAME_HEIGHT,
                is_maximized: false,
                is_headless: true,
            })
        }
    }

    pub fn poll_events(&mut self) -> Vec<PlatformEvent> {
        #[cfg(windows)]
        {
            if self.hwnd.is_null() {
                return Vec::new();
            }
            unsafe {
                let mut msg = core::mem::zeroed::<win32::MSG>();
                while win32::PeekMessageW(&mut msg, core::ptr::null_mut(), 0, 0, win32::PM_REMOVE)
                    != 0
                {
                    let _ = win32::TranslateMessage(&msg);
                    let _ = win32::DispatchMessageW(&msg);
                }
                self.is_maximized = win32::IsZoomed(self.hwnd) != 0;
            }
            if let Ok(mut q) = EVENT_QUEUE.lock() {
                for ev in q.iter() {
                    if let PlatformEvent::Resized { width, height } = *ev {
                        self.width = width.clamp(320, MAX_WINDOW_WIDTH);
                        self.height = height.clamp(240, MAX_WINDOW_HEIGHT);
                    }
                }
                return core::mem::take(&mut *q);
            }
            Vec::new()
        }
        #[cfg(all(unix, not(windows)))]
        {
            if let unix_backend::UnixDisplay::X11(ref mut x11) = self.unix_display {
                let evs = x11.poll_events();
                self.width = x11.width;
                self.height = x11.height;
                return evs;
            }
            Vec::new()
        }
        #[cfg(not(any(windows, unix)))]
        {
            Vec::new()
        }
    }

    pub fn poll_hotkeys(&mut self) -> Vec<PlatformHotkey> {
        #[cfg(windows)]
        {
            if let Ok(mut hq) = HOTKEY_QUEUE.lock() {
                return core::mem::take(&mut *hq);
            }
            Vec::new()
        }
        #[cfg(all(unix, not(windows)))]
        {
            if let unix_backend::UnixDisplay::X11(ref mut x11) = self.unix_display {
                return x11.take_hotkeys();
            }
            Vec::new()
        }
        #[cfg(not(any(windows, unix)))]
        {
            Vec::new()
        }
    }

    /// Live cursor position in client coordinates (`None` outside window or when minimized).
    pub fn cursor_client_pos(&self) -> Option<(usize, usize)> {
        #[cfg(windows)]
        {
            if self.hwnd.is_null() || self.is_minimized() {
                return None;
            }
            unsafe {
                let mut pt = win32::POINT::default();
                if win32::GetCursorPos(&mut pt) == 0 {
                    return None;
                }
                if win32::ScreenToClient(self.hwnd, &mut pt) == 0 {
                    return None;
                }
                if pt.x >= 0
                    && pt.y >= 0
                    && (pt.x as usize) < self.width
                    && (pt.y as usize) < self.height
                {
                    return Some((pt.x as usize, pt.y as usize));
                }
            }
            None
        }
        #[cfg(all(unix, not(windows)))]
        {
            if let unix_backend::UnixDisplay::X11(ref x11) = self.unix_display {
                return x11.cursor_pos;
            }
            None
        }
        #[cfg(not(any(windows, unix)))]
        {
            None
        }
    }

    /// Returns `true` when minimized (caller MUST halt rendering while keeping engines alive).
    pub fn is_minimized(&self) -> bool {
        #[cfg(windows)]
        {
            if self.hwnd.is_null() {
                return true;
            }
            return unsafe { win32::IsIconic(self.hwnd) != 0 };
        }
        #[cfg(all(unix, not(windows)))]
        {
            match self.unix_display {
                unix_backend::UnixDisplay::X11(ref x11) => x11.minimized,
                unix_backend::UnixDisplay::AnsiTty { .. } => false,
                unix_backend::UnixDisplay::Headless => true,
            }
        }
        #[cfg(not(any(windows, unix)))]
        {
            true
        }
    }

    pub fn minimize(&self) {
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            unsafe {
                let _ = win32::ShowWindow(self.hwnd, win32::SW_MINIMIZE);
            }
        }
    }

    pub fn flash_taskbar_on_alert(&self) {
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            unsafe {
                let _ = win32::FlashWindow(self.hwnd, 1);
            }
        }
    }

    /// Toggles cleanly between workspace-maximized and centered 80% restored state via native Win32.
    pub fn toggle_maximize(&mut self) {
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            unsafe {
                if win32::IsZoomed(self.hwnd) != 0 {
                    let _ = win32::ShowWindow(self.hwnd, win32::SW_RESTORE);
                    enforce_window_in_monitor_bounds(self.hwnd, false);
                    self.is_maximized = false;
                } else {
                    let _ = win32::ShowWindow(self.hwnd, win32::SW_MAXIMIZE);
                    self.is_maximized = true;
                }
                let mut cr = win32::RECT::default();
                if win32::GetClientRect(self.hwnd, &mut cr) != 0
                    && cr.right > cr.left
                    && cr.bottom > cr.top
                {
                    self.width = ((cr.right - cr.left) as usize).clamp(320, MAX_WINDOW_WIDTH);
                    self.height = ((cr.bottom - cr.top) as usize).clamp(240, MAX_WINDOW_HEIGHT);
                }
            }
        }
        #[cfg(not(windows))]
        {
            self.is_maximized = !self.is_maximized;
        }
    }

    /// Initiates native OS window drag (supports Windows 11 drag-to-unmaximize and Aero Snap).
    pub fn begin_title_bar_drag(&self) {
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            unsafe {
                let _ = win32::ReleaseCapture();
                let _ =
                    win32::SendMessageW(self.hwnd, win32::WM_NCLBUTTONDOWN, win32::HTCAPTION, 0);
            }
        }
    }

    /// Blits a `0x00RRGGBB` framebuffer to the native surface. Strictly no-ops when minimized.
    pub fn present(&mut self, fb: &[u32], fb_w: usize, fb_h: usize) {
        if self.is_headless
            || self.is_minimized()
            || fb_w == 0
            || fb_h == 0
            || fb.len() < fb_w * fb_h
        {
            return;
        }
        #[cfg(windows)]
        {
            if self.hwnd.is_null() {
                return;
            }
            unsafe {
                let hdc = win32::GetDC(self.hwnd);
                if hdc.is_null() {
                    return;
                }
                let bmi = win32::BITMAPINFO {
                    bmi_header: win32::BITMAPINFOHEADER {
                        bi_size: core::mem::size_of::<win32::BITMAPINFOHEADER>() as u32,
                        bi_width: fb_w as i32,
                        bi_height: -(fb_h as i32), // top-down DIB
                        bi_planes: 1,
                        bi_bit_count: 32,
                        bi_compression: 0,
                        bi_size_image: (fb_w * fb_h * 4) as u32,
                        bi_x_pels_per_meter: 0,
                        bi_y_pels_per_meter: 0,
                        bi_clr_used: 0,
                        bi_clr_important: 0,
                    },
                    bmi_colors: [0],
                };
                let _ = win32::StretchDIBits(
                    hdc,
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    0,
                    0,
                    fb_w as i32,
                    fb_h as i32,
                    fb.as_ptr().cast(),
                    &bmi,
                    win32::DIB_RGB_COLORS,
                    win32::SRCCOPY,
                );
                let _ = win32::ReleaseDC(self.hwnd, hdc);
            }
        }
        #[cfg(all(unix, not(windows)))]
        {
            match self.unix_display {
                unix_backend::UnixDisplay::X11(ref mut x11) => x11.present(fb, fb_w, fb_h),
                unix_backend::UnixDisplay::AnsiTty { cols, rows } => {
                    unix_backend::present_ansi(fb, fb_w, fb_h, cols, rows);
                }
                unix_backend::UnixDisplay::Headless => {}
            }
        }
    }

    pub fn sleep_ms(&self, ms: u32) {
        #[cfg(windows)]
        unsafe {
            win32::Sleep(ms);
        }
        #[cfg(not(windows))]
        {
            std::thread::sleep(std::time::Duration::from_millis(ms as u64));
        }
    }
}

impl Drop for PlatformWindow {
    fn drop(&mut self) {
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            unsafe {
                let _ = win32::DestroyWindow(self.hwnd);
            }
            self.hwnd = core::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_monitor_clamp_prevents_window_loss_and_snaps_cleanly() {
        let work = ScreenRect::new(0, 0, 1920, 1040);

        // Extreme negative / off-screen coordinates must be strictly contained inside work area.
        let lost_left = ScreenRect::new(-900, -400, 100, 300);
        let c1 = clamp_rect_to_work_area(lost_left, work, true, true);
        assert_eq!(c1.left, 0);
        assert_eq!(c1.top, 0);
        assert!(c1.right <= work.right && c1.bottom <= work.bottom);
        assert!(c1.width() >= MIN_WINDOW_WIDTH as i32);
        assert!(c1.height() >= MIN_WINDOW_HEIGHT as i32);

        // Extreme bottom-right escape must stay strictly within work bounds (respecting taskbar).
        let lost_right = ScreenRect::new(1800, 950, 3000, 1750);
        let c2 = clamp_rect_to_work_area(lost_right, work, true, true);
        assert_eq!(c2.right, 1920);
        assert_eq!(c2.bottom, 1040);
        assert!(c2.left >= 0 && c2.top >= 0);

        // Gentle magnetic edge snap within EDGE_SNAP_PX (10 px) snaps flush to screen border.
        let near_edge = ScreenRect::new(7, 8, 1287, 728);
        let snapped = clamp_rect_to_work_area(near_edge, work, true, true);
        assert_eq!(snapped.left, 0);
        assert_eq!(snapped.top, 0);

        // Beyond EDGE_SNAP_PX stays free.
        let free_pos = ScreenRect::new(50, 40, 1330, 760);
        let free_res = clamp_rect_to_work_area(free_pos, work, true, true);
        assert_eq!(free_res, free_pos);
    }

    #[test]
    fn multi_monitor_rescue_keeps_title_bar_reachable_when_monitor_unplugs() {
        let primary_work = ScreenRect::new(0, 0, 1920, 1040);
        // Window stranded on a disconnected secondary monitor at x=2400..3600.
        let stranded = ScreenRect::new(2400, -120, 3600, 680);
        let rescued = clamp_rect_to_work_area(stranded, primary_work, false, true);
        assert!(rescued.top >= primary_work.top);
        assert!(rescued.top <= primary_work.bottom - MIN_VISIBLE_TITLE_PX);
        assert!(rescued.left <= primary_work.right - MIN_VISIBLE_EDGE_PX);
        assert!(rescued.right >= primary_work.left + MIN_VISIBLE_EDGE_PX);
    }

    #[test]
    fn restored_rect_centers_80_percent_inside_workspace() {
        let work = ScreenRect::new(0, 40, 1920, 1080);
        let r = compute_restored_rect(work);
        assert_eq!(r.width(), 1536);
        assert_eq!(r.height(), 832);
        assert!(r.left >= work.left && r.right <= work.right);
        assert!(r.top >= work.top && r.bottom <= work.bottom);
        assert_eq!(r.left - work.left, work.right - r.right);
    }

    #[test]
    fn eight_edge_resize_hit_test_and_fitts_chrome_protection() {
        let (w, h, b) = (1280, 720, RESIZE_BORDER_PX);
        // Maximized must always yield Client (Fitts's Law for edge drawers & corner buttons).
        assert_eq!(
            hit_test_resize_zone(0, 0, w, h, b, true),
            ResizeZone::Client
        );
        assert_eq!(
            hit_test_resize_zone(w - 1, h - 1, w, h, b, true),
            ResizeZone::Client
        );

        // Restored: all 8 zones detected accurately.
        assert_eq!(
            hit_test_resize_zone(1, 1, w, h, b, false),
            ResizeZone::TopLeft
        );
        assert_eq!(
            hit_test_resize_zone(w - 1, 1, w, h, b, false),
            ResizeZone::TopRight
        );
        assert_eq!(
            hit_test_resize_zone(1, h - 1, w, h, b, false),
            ResizeZone::BottomLeft
        );
        assert_eq!(
            hit_test_resize_zone(w - 1, h - 1, w, h, b, false),
            ResizeZone::BottomRight
        );
        assert_eq!(
            hit_test_resize_zone(2, 360, w, h, b, false),
            ResizeZone::Left
        );
        assert_eq!(
            hit_test_resize_zone(w - 3, 360, w, h, b, false),
            ResizeZone::Right
        );
        assert_eq!(
            hit_test_resize_zone(400, 3, w, h, b, false),
            ResizeZone::Top
        );
        assert_eq!(
            hit_test_resize_zone(400, h - 3, w, h, b, false),
            ResizeZone::Bottom
        );
        assert_eq!(
            hit_test_resize_zone(640, 360, w, h, b, false),
            ResizeZone::Client
        );

        // Top-right chrome button strip (e.g. close button 4px from top/right) stays Client.
        assert_eq!(
            hit_test_resize_zone(w - 4, 4, w, h, b, false),
            ResizeZone::Client
        );
    }

    #[test]
    fn hotkey_mapping_is_consistent_across_windows_and_x11() {
        assert_eq!(
            translate_vk_hotkey(0x09),
            Some(PlatformHotkey::TogglePinHud)
        );
        assert_eq!(
            translate_vk_hotkey(0x50),
            Some(PlatformHotkey::TogglePinHud)
        );
        assert_eq!(translate_vk_hotkey(0x48), Some(PlatformHotkey::ToggleCodex));
        assert_eq!(
            translate_vk_hotkey(0x42),
            Some(PlatformHotkey::ToggleBfpOverlay)
        );
        assert_eq!(
            translate_vk_hotkey(0x7A),
            Some(PlatformHotkey::ToggleMaximize)
        );
        assert_eq!(translate_vk_hotkey(0x34), Some(PlatformHotkey::CodexTab(3)));

        assert_eq!(translate_x11_keysym(0xFF09), translate_vk_hotkey(0x09));
        assert_eq!(translate_x11_keysym(0x0068), translate_vk_hotkey(0x48));
        assert_eq!(translate_x11_keysym(0x0062), translate_vk_hotkey(0x42));
        assert_eq!(translate_x11_keysym(0xFFC8), translate_vk_hotkey(0x7A));
        assert_eq!(translate_x11_keysym(0x0034), translate_vk_hotkey(0x34));
    }

    #[test]
    fn pure_rust_x11_codec_and_xauthority_parse_cleanly() {
        assert_eq!(parse_x11_display_number(":0"), Some(0));
        assert_eq!(parse_x11_display_number(":2.0"), Some(2));
        assert_eq!(parse_x11_display_number("unix:1"), Some(1));
        assert_eq!(parse_x11_display_number("invalid"), None);

        // Synthesize binary .Xauthority entry for display "0".
        let mut xauth = Vec::new();
        xauth.extend_from_slice(&256u16.to_be_bytes()); // FamilyLocal
        let push_field = |buf: &mut Vec<u8>, b: &[u8]| {
            buf.extend_from_slice(&(b.len() as u16).to_be_bytes());
            buf.extend_from_slice(b);
        };
        push_field(&mut xauth, b"observatory");
        push_field(&mut xauth, b"0");
        push_field(&mut xauth, b"MIT-MAGIC-COOKIE-1");
        let cookie = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        push_field(&mut xauth, &cookie);

        let (name, data) = parse_xauthority_cookie(&xauth, 0).expect("xauth cookie");
        assert_eq!(name, b"MIT-MAGIC-COOKIE-1");
        assert_eq!(data, cookie);

        let req = build_x11_setup_request(&name, &data);
        assert_eq!(req[0], b'l');
        assert_eq!(req.len() % 4, 0);

        // Synthesize minimal X11 setup reply body (0 vendor, 0 formats, 1 screen).
        let mut body = vec![0u8; 32 + 40];
        body[4..8].copy_from_slice(&0x0020_0000u32.to_le_bytes()); // rid_base
        body[8..12].copy_from_slice(&0x001F_FFFFu32.to_le_bytes()); // rid_mask
        body[18..20].copy_from_slice(&65535u16.to_le_bytes()); // max_request_words
        body[20] = 1; // num_screens
        body[32..36].copy_from_slice(&0x0000_0042u32.to_le_bytes()); // root_window
        body[52..54].copy_from_slice(&1920u16.to_le_bytes());
        body[54..56].copy_from_slice(&1080u16.to_le_bytes());
        body[64..68].copy_from_slice(&0x0000_0021u32.to_le_bytes()); // visual
        body[70] = 24; // depth

        let info = parse_x11_setup_body(&body).expect("setup reply");
        assert_eq!(info.root_window, 0x42);
        assert_eq!(info.screen_width, 1920);
        assert_eq!(info.screen_height, 1080);
        assert_eq!(info.root_depth, 24);

        // Scanline chunking strictly stays within core X11 max_request_words (no BIG-REQUESTS).
        let max_rows = x11_max_strip_rows(3840, info.max_request_words);
        assert!(max_rows >= 1);
        assert!((24 + 3840 * max_rows * 4) / 4 <= info.max_request_words as usize);

        let fb = vec![0x00E8_C36Bu32; 16 * 4];
        let pkt = build_x11_put_image_strip(1, 2, &fb, 16, 0, 4, 24);
        assert_eq!(pkt[0], 72);
        assert_eq!(pkt.len(), 24 + 16 * 4 * 4);
    }

    #[test]
    fn ansi_halfblock_fallback_renders_valid_truecolor_escape_sequences() {
        let fb = vec![0x00E8_C36B, 0x0038_BDF8, 0x0010_141C, 0x00F4_3F5E];
        let frame = render_ansi_halfblock_frame(&fb, 2, 2, 2, 1);
        assert!(frame.starts_with("\x1b[H"));
        assert!(frame.contains("232;195;107"));
        assert!(frame.contains("16;20;28"));
        assert!(frame.contains('\u{2580}'));
        assert!(frame.ends_with("\x1b[0m"));
    }

    #[test]
    fn procedural_astrolabe_icon_and_x11_ewmh_encoding() {
        assert_eq!(RADIANT_ICON_64_RGBA.len(), 64 * 64 * 4);
        let lit_pixels = RADIANT_ICON_64_RGBA
            .chunks_exact(4)
            .filter(|px| px[3] > 0)
            .count();
        assert!(
            lit_pixels >= 256 && lit_pixels <= 3_500,
            "astrolabe wireframe must have crisp non-empty geometry: lit={lit_pixels}"
        );
        let ewmh = build_x11_net_wm_icon_payload(64, RADIANT_ICON_64_RGBA);
        assert_eq!(ewmh.len(), (2 + 64 * 64) * 4);
        assert_eq!(u32::from_le_bytes([ewmh[0], ewmh[1], ewmh[2], ewmh[3]]), 64);
        assert_eq!(u32::from_le_bytes([ewmh[4], ewmh[5], ewmh[6], ewmh[7]]), 64);
    }
}
