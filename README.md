# THE RADIANT (`0.1.0` — Prime Radiant)

**A Pure-Integer, Deterministic Planetary & Multi-Planetary Dynamical Observatory**  
*Zero GPU • Zero LLM • Zero Runtime Floats • Two Runtime Crates (`ureq`, `blake3`) • Single Static Armored Binary*

Author: **E. Martin** ([ENMEI [ CORP ]](https://enmeicorp.pages.dev/) • [ORCID `0009-0001-6712-314X`](https://orcid.org/0009-0001-6712-314X) • `enmeicorp@proton.me`)  
License: **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE) • [`NOTICE`](NOTICE) • [`CITATION.cff`](CITATION.cff))  
Paper: **[Scientific Paper (PDF)](docs/paper/the_radiant_v010.pdf)** • [`LaTeX Source`](docs/paper/the_radiant_v010.tex) • [![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24924998.svg)](https://doi.org/10.5281/zenodo.24924998)  
DOI: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24923070.svg)](https://doi.org/10.5281/zenodo.24923070)

![THE RADIANT 0.1.0 — Prime Radiant Pure-Integer Observatory](docs/assets/prime_radiant_v010.png)

*Live 60 FPS pure-integer CPU rendering (`THE RADIANT 0.1.0`: 8-axis phase manifold, `56`-feed `6`-bloc quorum, `579` `SU(2)^256` causal analogs, `1W..1000Y+` Mori-Zwanzig & Kardashev trajectories, and Pearl `do(Damper)` levers).*

---

## 1. Mission & Constitutional Laws

**THE RADIANT** is a sovereign dynamical-systems observatory tracking coupled planetary and multi-planetary stress across an eight-axis civilizational phase manifold ($\Delta^7 \times \mathbb{R}_+^8$) from **one week to one millennium (`1W .. 1000Y+`)**. Every dynamical operator, spectral certificate, variational filter, causal estimator, cryptographic primitive, storage-armor codec, and 60 FPS 3D CPU renderer executes strictly in **pure-integer fixed-point arithmetic** (`Q1.14`, `Q1.28`, `Q40`, `i128`, `u128`) with symmetric round-to-nearest rounding and **zero `f32`/`f64` runtime operations** across all five Pentarchy targets.

- **Law 0 — Strictly Passive Observer**: Zero offensive or active network intervention. Honest `RADIANT_USER_AGENT` (zero browser spoofing); optional `--probe-udp` diagnostics strictly restricted to loopback (`127.0.0.1` / `localhost`).
- **Law 1 — Epistemic Humility**: All probabilities are capped strictly below `95.0%` (`<= 15_564 / 16_384 = 94.995%`, displayed `<= 94.9%`). Uncertainty reports true `mean ± σ` via the Law of Total Variance (never Shannon entropy). Unknown `dS/dx` remains strictly neutral (`0`), shocks preserve signed polarity end-to-end, and sensor starvation or Byzantine poisoning triggers explicit **epistemic abstention**.
- **Law 2 — Multi-Decade Resilience**: Balanced 56-feed multi-bloc open ingestion (`6` blocs, `0` API keys) backed by air-gapped Black Forest protocols (`BFP-1` / `BFP-RF` / `BFP-UI`) under strict evolutionary quarantine, self-healing `2D RS(255,223)` + `3× TMR` + `BLAKE3-256` single-binary storage armor, and zero stray files emitted outside the executable.

---

## 2. Eight-Axis Phase Manifold ($\Delta^7 \times \mathbb{R}_+^8$)

Zero Earth maps and zero geographic bias: identical physical events anywhere on Earth produce bit-identical scores across **80 canonical variables** (`10` per axis) and **353 directed causal edges** (`[dst][src]` matrix orientation):

`0: GEO` Geopolitics & Statecraft • `1: ECO` Economy & Monetary Plumbing • `2: ENG` Energy & Critical Materials • `3: CLM` Climate, Water & Food • `4: AIS` Frontier AI, Space (`C_LEO`) & Autonomous Cyber • `5: BIO` Demographics, Biosecurity & Health • `6: CNF` Conflict & Maritime Corridors • `7: INF` Information Integrity & Civic/Electoral Legitimacy.

---

## 3. Canonical Mathematical Architecture (17 Verified Equations)

Every equation below maps **1-to-1** to its pure-integer Rust module and the built-in 4-tab Operator Codex (`[H/F1]`):

| Eq. | Operator / Mechanism | Rust Implementation |
| :---: | :--- | :--- |
| **Eq. 1** | `GVB-FSIT` Student-$t_4$ Continuous-Time CTMC Regime Filter | `src/inference/regime.rs` |
| **Eq. 2** | Anytime-Valid $\mathcal{F}_{t-1}$-Predictable Student-$t_4$ Shiryaev-Roberts `E-Detector`, EVT Tail & Convergence Gate | `src/inference/detector.rs` |
| **Eq. 3** | Prior-Anchored Fixed-Share Hedge across 4 CTMC-Filtered Experts | `src/inference/calibrator.rs` |
| **Eq. 4** | Continuous-Time Inhibitory Multivariate Hawkes Process (`Q1.28`, `Eq. 4c` exact stasis wake-up) | `src/dynamics/hawkes.rs` |
| **Eq. 7** | Online Isotonic `PAV-4` Lipschitz Calibeating & Law-of-Total-Variance `±σ` | `src/inference/calibrator.rs` |
| **Eq. 12** | `RR-SC-AV-PS` Centered-Kelly Brier Betting & `4×32` Stratified Vitter Coreset | `src/vault/audit.rs`, `src/vault/chrysalis.rs` |
| **Eq. 13** | Residual-Conditioned Random Matrix Theory (`(I + A_base)^{-1}` BBP/CMS) & `Eq. 13c` Stepanov Jet | `src/dynamics/rmt.rs`, `src/dynamics/hawkes.rs` |
| **Eq. 14** | Effective Transfer Entropy (`BTE-P2`, 6-prime circular shifts) & Kooloth Irreversibility | `src/dynamics/causal.rs`, `src/dynamics/mod.rs` |
| **Eq. 16** | Unconstrained Pearl `do(Damper)` Counterfactuals & Subcritical Szegedy Cascade Walk | `src/dynamics/causal.rs` |
| **Eq. 17** | `PERSISTENT-AUTO-AUDIT` Bonferroni Dual-Horizon (`+4w / +12w`) Calibration Martingale | `src/vault/audit.rs` |
| **Eq. 18** | Calibrated Byzantine Truth Discovery & `SU(2)^256` Anti-Sybil Shield (`+14.4σ` threshold) | `src/ingest/truth_discovery.rs`, `src/ingest/clean.rs` |
| **Eq. 19** | Unified Algebraic Bifurcation Certificate (Faddeev-LeVerrier Fold/Hopf & Sylvester Inertia) | `src/dynamics/causal.rs`, `src/math/linalg.rs` |
| **Eq. 22** | `CPC-KARDASHEV` + `LAW0-PRESERVE`: 5-Node Gauss-Chebyshev Cones (`K(t) × C_LEO(t)`) & `V_preserve` | `src/secular/civilization.rs` |
| **Eq. 26** | `MZ-CK` Mori-Zwanzig Chapman-Kolmogorov Multi-Horizon Forecast Cones (`1W .. 1000Y+`) | `src/secular/horizons.rs` |
| **Eq. 27** | Bilateral `BFP-1` Unclamped Bounded-Mean Page Log-CUSUM Eclipse Gate | `src/sensor/bfp.rs` |
| **Eq. 28** | Pure-Integer CRLB-Optimal Hann-Windowed Mains 50/60 Hz MLE Decoder (`1 mHz`, Parseval gate) | `src/sensor/bfp.rs` |
| **Eq. 29** | Submodular Cross-Bloc Lindley Expected Information Gain (EIG) Sentinel Foraging (`56` feeds) | `src/sensor/tentacles.rs` |
---

## 4. Reproducible Benchmarks, Monte Carlo Proofs & Live Verification

### 4.1 Out-of-Sample Dynamical Ablation (`M0..M6`, `cargo run --release --bin benchmark`)

`15` training $\rightarrow$ `15` strictly unseen multi-regime test episodes (`0-LSB` bit-identical, zero private data):

| Model Stage | Brier | LogL | ECE | AUROC (Rup) | Lead (wk) | Calm FP | Fake Rup% | Lock Rup% | Rup% ± σ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Hawkes `GVB-FSIT` only | 0.0850 | 0.1746 | 0.0158 | 0.9975 | 6.3 | 0.0% | 2.31% | 50.4% | 62.2% ± 11.9% |
| `M1`: + RMT / BBP / CMS | 0.0915 | 0.1886 | 0.0155 | 0.9973 | 6.8 | 0.0% | 1.88% | 46.2% | 54.7% ± 16.7% |
| `M2`: + Causal `BTE-P2` / Kooloth | 0.0905 | 0.1857 | 0.0142 | 0.9974 | 6.8 | 0.0% | 1.84% | 46.9% | 55.7% ± 16.0% |
| `M3`: + Faddeev-LeVerrier Cert | 0.0895 | 0.1823 | 0.0150 | 0.9978 | 6.5 | 0.0% | 1.12% | 52.1% | 56.9% ± 17.7% |
| `M4`: + Student-$t_4$ `E-Detector` & Gate | 0.0833 | 0.1742 | 0.0136 | 0.9976 | 6.5 | 0.0% | 1.11% | 77.1% | 74.9% ± 17.7% |
| `M5`: + Fixed-Share Hedge | 0.0821 | 0.1712 | 0.0137 | 0.9977 | 6.8 | 0.0% | 1.16% | 77.5% | 75.4% ± 17.1% |
| **`M6`: + Isotonic `PAV-4` (FULL)** | **0.0816** | **0.1702** | **0.0134** | **0.9977** | **6.8** | **0.0%** | **1.07%** | **77.6%** | **75.5% ± 17.1%** |

- `Calm`: `P(Eq) = 94.4%`, `P(Rup) = 0.01% ± 0.23%`, `AR(1)-Trap max P(Rup) = 0.27%`
- `H0 Calm Mean E_t = 0.2706 (<= 1.0000)` • `Starvation σ`: `0.22% -> 13.37%` • `Law-1 Breaches: 0`

### 4.2 Gate 1 — 224-Clause 8×8 Axis Dispatch Matrix (`cargo test --test gate1_dispatch -- --nocapture`)

Reproducible directly on the **public canonical seed** (`28` global multi-institution clauses $\times$ `8` axes + `16` sport/celebrity noise probes):
- **Global Accuracy**: **`222 / 224 (99.1%)`** — `ECO/ENG/CLM/AIS/BIO/INF`: `28/28 (100.0%)`, `GEO`: `27/28 (96.4%)`, `CNF`: `27/28 (96.4%)`, `0` GEO bleed, `16/16` noise rejected.

### 4.3 Monte Carlo & Signal Stress Proofs (`docs/PROOFS_BRICK5_BENCHMARK.md`, `docs/PROOFS_BRICK8_SENSOR_BFP.md`)

- **Eq. 27 (`BFP-1` Monte Carlo, `N = 500,000` steps/regime)**: **`0 / 500,000` (`0.000%`)** false wakes under harsh AR(1) ($\rho = 0.80$) calm; `1 / 500,000` at boundary IID $H_0$ (`1`-key $\mathrm{ARL}_0 = 7,246$); true eclipse detection in `22 / 15 / 13` steps ($d = 0.70 / 0.85 / 0.95$).
- **Eq. 28 (50/60 Hz CRLB MLE Decoder)**: `65,536`-phase pure-integer trig LUT parity `<= 1.10 LSB` (`0.0067%`); `1 mHz` error on `49.550 Hz @ 48 kHz` with `15%` 3rd harmonic + DC offset; `14 mHz` even under `3 dB` noise; `100%` rejection of wrong grid, white noise, silence, and `400 Hz` interference.
- **Eq. 29 (Lindley EIG Foraging)**: `<= 3.655 LSB` across `2,000` grid points; `5,000`-minute tight-bottleneck simulation (`2` feeds/min across `56` feeds) achieves **`3.28×`** crisis focus with **`0` starved feeds** (min `138` polls/feed).
- **Live Endurance & Audited Flight**: `14-hour` continuous flight (`TICK #1 -> #496`, `56/56` feeds, `6/6` blocs `QUORUM`, `872 KB` Vault $\approx 60\text{ KB/h} \Rightarrow \sim 19\text{ yr}$ inside `10 GiB`, `0` crashes, `0 B` RS255 corruption) + `10-tick` live probe (`160` accepted claims balanced across all 8 axes, `~98.1%` verified live routing accuracy).
---

## 5. Key Observatory HUD Invariants

1. **`Coreset: 32/128` (`4x32` Stratified Vitter Reservoir — Eq. 12)**: Reserves `32` slots per regime (`Calm`, `Elevated`, `Critical`, `Rupture`). In Calm Equilibrium, Stratum 0 saturates at `32/128` (refreshed via Algorithm R) while reserving `96` slots for crisis regimes.
2. **`Driver: WARM N/32 15m` (16-Hour Rolling `BTE-P2` Ring — Eq. 14 & `FTR1`)**: Decoupled 15-minute innovation ring (`64` slots = `16 h`, warms at `32/32`) persisted backward-compatibly in the armored Vault (`FTR1`: `< 16 h` bit-exact resume, `>= 16 h` clean reset).
3. **`Gen0:LOCK` (Chrysalis Quarantine & `Gen0Anchor` — Eq. 12 & 17)**: `BLAKE3`-sealed genesis anchor is intact; evolution is quarantined during `BFP` / manual / RF fallback and any molt requires proven Eq. 12 OOS Brier gain strictly within `+-15%` while preserving all `14/56` structural zeros.

---

## 6. Air-Gapped Reviewer Verification Suite (`< 15 s`, 100% Offline)

```bash
python3 tools/radiant_ledger.py --check --summary                   # 0 floats, 0 unaudited unsafe, 0 orphans
RUSTFLAGS="-D warnings" cargo check --all-targets --features forge  # 0 warnings across all targets
cargo test && cargo test --features forge --bin forge_seed          # 206 pure-integer unit/int/forge tests
cargo test --test gate1_dispatch -- --nocapture                     # 222/224 (99.1%) 8x8 axis matrix
cargo run --release --bin benchmark                                 # 0-LSB M0..M6 out-of-sample ablation
```

*(On Windows PowerShell 7, replace `python3` with `py` and set `$env:RUSTFLAGS="-D warnings"`.)*

---

## 7. CLI Reference & Pentarchy Static Matrix

```text
the-radiant                               Launch 60 FPS Prime Radiant observatory
the-radiant --minimized                   Launch minimized (0% UI render, live Sentinel)
the-radiant --headless [--ticks <N>]      Run headless closed-loop telemetry cycles
the-radiant --seed <path.rdt>             Load external seed when unpacked
the-radiant --verify-seed <path.rdt>      Verify Gen0Anchor, structural zeros & stability
the-radiant --bfp-rf-pcm <raw_i16.pcm>    Decode passive 50/60 Hz mains/RF PCM frame
            [--rate-hz <8000>] [--nominal-mhz <50000>] [--region <0..7>]
the-radiant --pack-godzilla <seed.rdt> --out <packed_exe> [--base-bin <bin>] [--bind-binary | --plaintext]
            Embeds 2D-RS(255,223)+TMR seed into standalone single-binary Godzilla-Tail
            (--bind-binary default: zero-prompt RDT_BND1 ChaCha20-Poly1305 AEAD)
the-radiant --passphrase-env <VAR>        Env var for RDT_ENC1 passphrase seeds
the-radiant --probe-udp [localhost:9477]  Opt-in loopback UDP live ingest telemetry probe
```

Side-terminal live observer (pure Python stdlib, zero disk writes): `python3 tools/live_probe.py --host 127.0.0.1 --port 9477`.

**Pentarchy Static Targets (`.cargo/config.toml`, `+crt-static`)**:
`x86_64-pc-windows-msvc` | `aarch64-pc-windows-msvc` | `x86_64-unknown-linux-musl` | `aarch64-unknown-linux-musl` | `riscv64gc-unknown-linux-musl`.

Official releases provide sealed `the-radiant` executables (`RDT_BND1` AEAD bound to each binary's `BLAKE3` prefix, zero plaintext `RDT_SD01` magic in tail). Anyone can forge custom sovereign seeds from public corpora via `cargo build --release --features forge --bin forge_seed`.

---

## 8. License & Citation

Licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Commercial dual-licensing for closed-source integration is available from **ENMEI [ CORP ]** ([`https://enmeicorp.pages.dev/`](https://enmeicorp.pages.dev/) • `enmeicorp@proton.me`).

```bibtex
@software{martin_2026_the_radiant,
  author       = {Martin, E.},
  title        = {{THE RADIANT (0.1.0 -- Prime Radiant): A Pure-Integer Deterministic Planetary \& Multi-Planetary Dynamical Observatory}},
  year         = {2026},
  version      = {0.1.0},
  publisher    = {ENMEI [ CORP ]},
  doi          = {10.5281/zenodo.24923070},
  url          = {https://github.com/ENMEICORP/The-Radiant},
  license      = {AGPL-3.0-only}
}
```