#!/usr/bin/env python3
"""THE RADIANT — Ruthless Automated Architectural Ledger & Reverse-Dep Auditor.

Scans `src/` and `tests/` directly from disk + Git to generate `docs/ARCHITECT_LEDGER.md`.
Zero manual drift: detects orphan `.rs` files, float leaks, unexpected `unsafe`,
reverse module dependencies (`used_by`), public API surfaces, and compact `--summary` status reports.
"""
from __future__ import annotations
import argparse
import hashlib
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
TESTS_DIR = ROOT / "tests"
OUT_MD = ROOT / "docs" / "ARCHITECT_LEDGER.md"

# Modules explicitly permitted to hold audited SIMD `unsafe` blocks (AVX2 intrinsics only).
SIMD_UNSAFE_ALLOWLIST = {"src/math/spinor.rs", "src/math/linalg.rs"}
# Modules explicitly permitted to hold audited OS Win32 FFI `unsafe` blocks only.
OS_FFI_ALLOWLIST = {"src/ui/platform.rs", "src/vault/crypto.rs"}

# SHA-256 prefixes of forbidden legacy tokens (kept hashed for clean open-source hygiene).
FORBIDDEN_TOKEN_HASHES = {
    "6e7f7692",  # legacy reference check
}


def run_git(*args: str) -> str:
    res = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return res.stdout.strip()


_RUST_LEX_RE = re.compile(
    r'//[^\n]*'
    r'|/\*[\s\S]*?\*/'
    r'|b?r(#*)"[\s\S]*?"\1'
    r'|b?"(?:\\.|[^"\\])*"'
    r"|b?'(?:\\.|[^'\\])'"
)


def strip_comments_and_strings(src: str) -> str:
    return _RUST_LEX_RE.sub(lambda m: "\n" * m.group(0).count("\n"), src)


def rel_posix(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def module_path_for(p: Path) -> str:
    rel = p.relative_to(SRC_DIR).as_posix()
    if rel == "lib.rs":
        return "crate"
    if rel == "main.rs":
        return "bin::main"
    if rel.startswith("bin/"):
        return "bin::" + Path(rel).stem
    if rel.endswith("/mod.rs"):
        return "crate::" + rel[:-7].replace("/", "::")
    return "crate::" + rel[:-3].replace("/", "::")


def discover_wired_src_files() -> set[str]:
    """Walk `mod foo;` declarations from `src/lib.rs`, `src/main.rs`, and `src/bin/*.rs`."""
    wired: set[str] = set()
    queue: list[Path] = []
    for entry in [SRC_DIR / "lib.rs", SRC_DIR / "main.rs"]:
        if entry.exists():
            queue.append(entry)
    bin_dir = SRC_DIR / "bin"
    if bin_dir.exists():
        for b in sorted(bin_dir.glob("*.rs")):
            queue.append(b)

    while queue:
        cur = queue.pop(0)
        rp = rel_posix(cur)
        if rp in wired:
            continue
        wired.add(rp)
        txt = cur.read_text(encoding="utf-8")
        clean = strip_comments_and_strings(txt)
        # Match `mod name;` or `pub mod name;` or `pub(crate) mod name;`
        mods = re.findall(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*;", clean)
        parent_dir = cur.parent if cur.name in ("lib.rs", "main.rs", "mod.rs") else cur.parent / cur.stem
        for m in mods:
            c1 = parent_dir / f"{m}.rs"
            c2 = parent_dir / m / "mod.rs"
            if c1.exists():
                queue.append(c1)
            elif c2.exists():
                queue.append(c2)
    return wired


def extract_crate_deps(src: str) -> set[str]:
    deps: set[str] = set()
    clean = strip_comments_and_strings(src)
    # Remove #[cfg(test)] tail for runtime dependency graph (keep test deps separate)
    mt = re.search(r"(?m)^#\[cfg\(test\)\]", clean)
    runtime = clean[: mt.start()] if mt else clean
    for m in re.finditer(r"\b(?:crate|the_radiant)::([a-zA-Z0-9_]+)(?:::([a-zA-Z0-9_]+))?", runtime):
        first, second = m.group(1), m.group(2)
        if second and second[0].islower():
            deps.add(f"crate::{first}::{second}")
        else:
            deps.add(f"crate::{first}")
    return deps


def extract_pub_symbols(src: str) -> list[str]:
    mt = re.search(r"(?m)^#\[cfg\(test\)\]", src)
    body = src[: mt.start()] if mt else src
    syms: list[str] = []
    for m in re.finditer(
        r"(?m)^\s*pub(?:\(crate\))?\s+(?:const\s+)?(struct|enum|fn|type)\s+([a-zA-Z0-9_]+)",
        body,
    ):
        kind, name = m.group(1), m.group(2)
        syms.append(f"{kind} {name}")
    return syms


def audit_file(p: Path) -> dict:
    raw = p.read_bytes()
    txt = raw.decode("utf-8")
    clean = strip_comments_and_strings(txt)
    lines = txt.splitlines()
    tests = len(re.findall(r"(?m)^\s*#\[test\]", txt))
    mt_f = re.search(r"(?m)^#\[cfg\(test\)\]", clean)
    rt_clean = clean[: mt_f.start()] if mt_f else clean
    has_float = bool(re.search(r"\b(f32|f64)\b", rt_clean) or re.search(r"\d+\.\d+", rt_clean))
    unsafe_cnt = len(re.findall(r"\bunsafe\b", clean))
    rp = rel_posix(p)
    unsafe_flag = unsafe_cnt > 0 and rp not in SIMD_UNSAFE_ALLOWLIST and rp not in OS_FFI_ALLOWLIST
    sha8 = hashlib.sha256(raw).hexdigest()[:8]
    return {
        "path": rp,
        "mod": module_path_for(p) if p.is_relative_to(SRC_DIR) else f"test::{p.stem}",
        "lines": len(lines),
        "bytes": len(raw),
        "sha8": sha8,
        "tests": tests,
        "has_float": has_float,
        "unsafe_cnt": unsafe_cnt,
        "unsafe_flag": unsafe_flag,
        "deps": sorted(extract_crate_deps(txt)),
        "pubs": extract_pub_symbols(txt),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="Print ultra-compact live repository summary")
    ap.add_argument("--check", action="store_true", help="Fail non-zero on any audit violation")
    args = ap.parse_args()

    src_files = sorted(SRC_DIR.rglob("*.rs")) if SRC_DIR.exists() else []
    test_files = sorted(TESTS_DIR.rglob("*.rs")) if TESTS_DIR.exists() else []
    wired = discover_wired_src_files()
    orphans = [rel_posix(p) for p in src_files if rel_posix(p) not in wired]

    records = [audit_file(p) for p in src_files + test_files]
    by_mod = {r["mod"]: r["path"] for r in records}

    # Build reverse-dependency index: module -> list of files that import it
    used_by: dict[str, set[str]] = defaultdict(set)
    for r in records:
        for dep in r["deps"]:
            used_by[dep].add(r["path"])
            # Also credit parent module if `crate::a::b` matches `crate::a`
            parts = dep.split("::")
            if len(parts) == 3:
                used_by["::".join(parts[:2])].add(r["path"])

    violations: list[str] = []
    for o in orphans:
        violations.append(f"ORPHAN `.rs` FILE NOT WIRED BY `mod`: {o}")
    for r in records:
        if r["has_float"]:
            violations.append(f"FLOAT VIOLATION in {r['path']}")
        if r["unsafe_flag"]:
            violations.append(f"UNAUDITED `unsafe` ({r['unsafe_cnt']}x) in {r['path']}")

    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    head = run_git("rev-parse", "--short", "HEAD")
    tags = run_git("tag", "-l", "brick-*", "--sort=creatordate").splitlines()
    recent_commits = run_git("log", "-n", "6", "--oneline").splitlines()
    dirty = run_git("status", "--short").splitlines()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    total_lines = sum(r["lines"] for r in records)
    total_tests = sum(r["tests"] for r in records)
    lib_tests = sum(r["tests"] for r in records if r["path"].startswith("src/"))
    int_tests = sum(r["tests"] for r in records if r["path"].startswith("tests/"))

    # Write full docs/ARCHITECT_LEDGER.md
    md: list[str] = [
        "# THE RADIANT — Automated Architectural Ledger",
        "",
        f"- **Generated**: `{now_utc}` by `tools/radiant_ledger.py` (100% disk+Git derived, zero manual drift)",
        f"- **Git**: `{branch}@{head}` | **Sealed Tags**: `{', '.join(tags) if tags else 'none'}` | **Working Tree**: `{'CLEAN' if not dirty else f'{len(dirty)} dirty'}`",
        f"- **Footprint**: `{len(src_files)}` src files, `{len(test_files)}` integration tests, `{total_lines}` Rust lines, **`{total_tests}` `#[test]`** (`{lib_tests}` lib + `{int_tests}` integration)",
        f"- **Audit Status**: **{'PASS (0 violations)' if not violations else f'FAIL ({len(violations)} violations)'}**",
        "",
    ]
    if violations:
        md.append("## Violations (MUST FIX)")
        for v in violations:
            md.append(f"- `{v}`")
        md.append("")

    md.append("## 1. Module Inventory & Impact Matrix (`used_by`)")
    md.append("")
    md.append("| File | Module | Lines | KB | SHA8 | Tests | Audit | Used By (Impact Blast Radius) |")
    md.append("|---|---|---:|---:|---|---:|---|---|")
    for r in records:
        kb = f"{r['bytes'] / 1024:.1f}"
        aud = "OK"
        if r["has_float"]:
            aud = "FLOAT!"
        elif r["unsafe_flag"]:
            aud = "UNSAFE!"
        elif r["unsafe_cnt"] > 0:
            tag = "FFI" if r["path"] in OS_FFI_ALLOWLIST else "SIMD"
            aud = f"{tag}({r['unsafe_cnt']})"
        impact = sorted(u for u in used_by.get(r["mod"], set()) if u != r["path"])
        impact_str = ", ".join(f"`{x}`" for x in impact) if impact else "*(leaf / entry)*"
        md.append(
            f"| `{r['path']}` | `{r['mod']}` | {r['lines']} | {kb} | `{r['sha8']}` | {r['tests']} | {aud} | {impact_str} |"
        )

    md.append("")
    md.append("## 2. Public API Surface by Module (Anti-Guessing Reference)")
    md.append("")
    for r in records:
        if r["pubs"]:
            shown = ", ".join(f"`{s}`" for s in r["pubs"][:24])
            more = f" *(+{len(r['pubs']) - 24} more)*" if len(r["pubs"]) > 24 else ""
            md.append(f"- **`{r['path']}`**: {shown}{more}")

    md.append("")
    md.append("## 3. Recent Sealed History")
    md.append("")
    for c in recent_commits:
        md.append(f"- `{c}`")
    md.append("")

    OUT_MD.write_bytes(("\n".join(md)).encode("utf-8"))

    if args.summary:
        print(f"=== THE RADIANT LIVE STATUS ({branch}@{head} | tags: {', '.join(tags)}) ===")
        print(f"Audit: {'PASS (0 violations)' if not violations else f'FAIL ({len(violations)})'} | Rust: {len(src_files)} src + {len(test_files)} tests | {total_lines}L | {total_tests} tests ({lib_tests} lib + {int_tests} int)")
        for r in records:
            imp = sorted(u for u in used_by.get(r["mod"], set()) if u != r["path"])
            imp_s = f" <- used by [{', '.join(imp)}]" if imp else ""
            print(f"  {r['path']:32s} {r['lines']:4d}L {r['bytes']/1024:5.1f}KB #{r['sha8']} t={r['tests']:2d}{imp_s}")
        if violations:
            print("VIOLATIONS:")
            for v in violations:
                print("  !", v)
    else:
        print(f"Generated {OUT_MD} ({len(md)} lines) — Audit: {'PASS' if not violations else 'FAIL'}")
        if violations:
            for v in violations:
                print("  VIOLATION:", v)

    return 1 if (args.check and violations) else 0


if __name__ == "__main__":
    raise SystemExit(main())
