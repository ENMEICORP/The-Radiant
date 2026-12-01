# Brick 8A–8C Scientific Proof & Verification Report (`BFP-1/RF/UI` & Multi-Bloc Lindley Sentinel)

**Program:** THE RADIANT (`0.1.0` — Prime Radiant)
**Brick:** Brick 8A–8C (`src/sensor/{bfp,tentacles,mod}.rs`)
**Git Seal:** `master@69fcaf9` | Tag `brick-8a-c-sentinel-bfp`
**Arithmetic:** 100% pure-integer deterministic fixed-point (`Q1.14`, `i64`, `u64`, `u128`; zero runtime `f32`/`f64`, zero biased right-shifts throughout)
**Verification Commands:** `cargo test` (`150/150` passed, `0` warnings) | `py tools/radiant_ledger.py --check --summary` (`Audit: PASS (0 violations)`)

---

## 1. Mathematical Equations & Guarantees Verified

### 1.1 Eq. 27 — Bilateral `BFP-1` Unclamped Bounded-Mean E-Detector (`src/sensor/bfp.rs`)

- **Bilateral 2-of-2 Quorum Architecture:** Opening Tier-3 fallback access (`BlackForestActive`) requires BOTH independent impairment channels — Key 1 (`SENTINEL`: feed extinction, Byzantine saturation, axis starvation) and Key 2 (`RADIANT`: semantic out-of-manifold drift, Eq. 17 calibration divergence) — to cross the active log-wealth threshold simultaneously (or a verified continuous `>= 72 h` local link air-gap). Local link loss `< 72 h` freezes both E-detectors so unplugged laptops accumulate zero false eclipse debt.
- **Zero-Clamp Wealth Factor:** For bounded impairment score $d_t \in [0, 1]$ (`0..=16_384`), null ceiling $\mu_0 = 6\_554 / 16\_384 \approx 0.4000$, and betting fraction $\lambda = 13\_107 / 16\_384 \approx 0.8000$:
  $$f_t = 1 + \lambda (d_t - \mu_0) \in [0.6800,\; 1.4800] \quad (\text{exact } Q1.14:\; [11\_141,\; 24\_248])$$
  Because $f_t > 0.25$ and $f_t < 2.0$ across the entire support $d_t \in [0, 1]$, **no lower or upper clamp is ever applied**, preserving the exact supermartingale inequality under any null process satisfying $\mathbb{E}[d_t \mid \mathcal{F}_{t-1}] \le \mu_0$:
  $$\mathbb{E}_{H_0}\!\left[f_t \mid \mathcal{F}_{t-1}\right] = 1 + \lambda\left(\mathbb{E}[d_t \mid \mathcal{F}_{t-1}] - \mu_0\right) \le 1$$
- **Non-Asymptotic Average Run Length Guarantee (Shin, Ramdas & Rinaldo 2023):** Let $S_t = \max(0, S_{t-1} + \ln f_t)$ denote the Page Log-CUSUM and $R_t = (1 + R_{t-1}) f_t$ ($R_0 = 0$) the corresponding Shiryaev-Roberts E-detector. Since $1 + R \ge \max(1, R)$ for all $R \ge 0$, induction gives $R_t \ge \exp(S_t)$ pathwise for all $t \ge 1$, hence $\tau_{\mathrm{CUSUM}}(h) \ge \tau_{\mathrm{SR}}(e^h)$ almost surely and:
  $$\mathbb{E}_{H_0}\!\left[\tau_{\mathrm{CUSUM}}(h)\right] \ge \mathbb{E}_{H_0}\!\left[\tau_{\mathrm{SR}}(e^h)\right] \ge e^h = 100 \quad \text{at } h = \ln(100) \approx 4.60517 \text{ nats } (75\_451\text{ in }Q1.14)$$
  Pre-eclipse warning fires at $\ln(20) \approx 2.99573$ nats (`49_082`); log-wealth caps at $\ln(400) \approx 5.99146$ nats (`98_164`); clean auto-relock requires `6` consecutive healthy online polls (`healthy_statutory_share >= 50%`, $d_1 < \mu_0$, $d_2 < \mu_0$).

#### Python Monte Carlo Verification (`N = 500,000` steps per regime)

| Calibration $(\mu_0, \lambda, h)$ | Boundary IID $H_0$ 1-Key $\mathrm{ARL}_0$ | Boundary IID $H_0$ 2-Key False Wakes | Harsh AR(1) $\rho=0.80$ Calm ($\mathbb{E}[d]=0.20$) 2-Key False Wakes | True Eclipse $H_1$ Delay ($d = 0.70 / 0.85 / 0.95$) |
| :--- | :---: | :---: | :---: | :---: |
| Legacy blind baseline $(0.35, 1.50, 3.500)$ | `840` | `32 / 500,000` | `32 / 500,000` ($\max S_1 = 18.00$) | `9 / 7 / 6` steps |
| Intermediate $(0.40, 1.00, 4.605)$ | `5,208` | `4 / 500,000` | `0 / 500,000` ($\max S_1 = 7.69$) | `18 / 13 / 11` steps |
| **Sealed Radiant Eq. 27 $(0.40, 0.80, 4.605)$** | **`7,246`** | **`1 / 500,000`** | **`0 / 500,000` (`0.000%`, $\max S_1 = 6.51$)** | **`22 / 15 / 13` steps** |

---

### 1.2 Eq. 28 — Pure-Integer CRLB-Optimal Mains 50/60 Hz MLE Decoder (`src/sensor/bfp.rs`)

- **Defects Falsified in Legacy Zero-Crossing:** Unfiltered integer-sample zero-crossing fails completely at `15 dB` SNR wideband noise (spurious crossings), suffers `17 mHz` bias under `15%` 3rd harmonic distortion, breaks under ADC DC offset, and had a cliff discontinuity at `50 mHz`.
- **Pure-Integer Trig LUT (`COS_Q14_LUT`):** 129-entry monotonically non-increasing quarter-wave cosine table $\mathrm{round}(16\_384 \cos(\frac{\pi k}{256}))$ for $k \in \{0..128\}$ with non-negative symmetric 10-bit interpolation over `u32` modulo-$2^{32}$ phase. Verified across all `65,536` phases:
  - Maximum trig error vs `f64`: **`1.10 LSB`** (`0.0067%`)
  - Maximum quadrature norm drift $|c^2 + s^2 - 1|$: **`<= 3 LSB`**
- **Hann-Windowed Coarse-to-Fine MLE Periodogram (Rife & Boorstyn 1974):**
  After exact integer DC subtraction and silence gating (`peak >= 64`), the bounded window (`<= 10 s`, overflow-free in `i64`/`u128`) applies an integer Hann window $w[n] = \frac{1 - \cos(2\pi n/N)}{2}$ and maximizes $P(f) = C_w(f)^2 + S_w(f)^2$ across $f_0 \pm 2.5\text{ Hz}$ down to **`1 mHz`** resolution.
- **Exact Parseval Fundamental-Energy Purity Gate:** Over the largest integer-cycle subwindow $M$ at $\hat{f}_{\mathrm{MLE}}$:
  $$\rho^2 = \frac{E_{\mathrm{fund}}}{E_{\mathrm{tot}}} = \frac{2(C^2 + S^2)}{Q_{14} \cdot M \cdot \sum_{n=0}^{M-1} y[n]^2} \ge 0.50 \quad (\texttt{MAINS\_MIN\_PURITY\_Q14} = 8\_192,\; \text{Law-1 capped at } 15\_564)$$
- **Continuous ENTSO-E / NERC Severity:** `0` within $| \Delta f | \le 50\text{ mHz}$ normal deadband; continuous linear ramp over `50..500 mHz` up to Law-1 ceiling `15_564` (zero discontinuity), paired with continental synchronous inertia equivalent (`~30 MW/mHz`).

#### Python 11-Case Signal Stress Verification (Pure Integer vs Ground Truth)

| Test Case | Estimated $\hat{f}$ (mHz) | Error | Purity (`Q1.14`) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| Clean `50.000 Hz` @ `8,000 Hz` | `50,000` | `0 mHz` | `15,564` | Ambient (`sev = 0`) |
| Low-rate `50.000 Hz` @ `800 Hz` + `DC = +2,500` | `50,000` | `0 mHz` | `15,564` | Ambient (`sev = 0`) |
| ENTSO-E drop `49.750 Hz` + `15 dB` noise | `49,754` | `4 mHz` | `15,564` | Escalation (`sev = 7,136`) |
| Brutal `3 dB` noise `49.750 Hz` (`noise_std = 0.5*amp`) | `49,764` | `14 mHz` | `10,994` (`67.1%`) | Escalation (`sev = 6,772`) |
| Crisis `49.550 Hz` @ `48 kHz` + `15%` 3rd harm + `DC = -4,000` | `49,551` | `1 mHz` | `15,564` | Escalation (`sev = 14,527`) |
| US `60.000 Hz` clean / `59.820 Hz` event | `59,999` / `59,820` | `1 / 0 mHz` | `15,564` | Ambient / Escalation |
| Wrong grid (`60 Hz` tested as `50 Hz`) | `None` | — | — | **Rejected (100%)** |
| Pure white noise / Silence / `50 Hz + 400 Hz` interference | `None` | — | — | **Rejected (3/3)** |

---

### 1.3 Eq. 29 — Submodular Cross-Bloc Lindley Information Foraging (`src/sensor/tentacles.rs`)

- **Bayesian Expected Information Gain (Lindley 1956) with Submodular Bloc Diversity:**
  For sensor $i$ on civilizational axis $f \in \{0..7\}$ and epistemic bloc $b \in \{0..5\}$, with domain epistemic uncertainty $u_f$, clamped staleness ratio $s_i = \min(4, \Delta t_i / T_{\mathrm{eff}, i})$, tier prior weight $w_{\mathrm{tier}}$, empirical reliability $r_i \in [0.10, 0.95]$, and sweep bloc saturation count $n_b$:
  $$v_{i,\mathrm{eff}} = \max(u_f, 0.05) + \frac{s_i}{4}, \qquad \mathrm{EIG}(i) = \frac{4}{4 + n_b} \cdot \frac{1}{2}\ln\!\left(1 + 4\,w_{\mathrm{tier}}\,r_i^2\,v_{i,\mathrm{eff}}\right)$$
  paired with polite adaptive cadence compression $T_{\mathrm{eff}} = \max\!\left(300\text{s},\; \mathrm{round}\!\left(\frac{T_{\mathrm{nom}}}{1 + 2 u_f}\right)\right)$ and a bounded `1.5x` corroboration boost for physical/institutional telemetry during Byzantine or Eq. 17 calibration alarms.
- **Verified Numerical & Long-Term Scheduling Properties:**
  - Exact `Q1.14` parity vs `f64` across `2,000` grid points: **`<= 3.655 LSB`** (`0.022%`).
  - Strict monotonicity and strict concavity verified (`EIG(0.10) = 4,844`, `EIG(0.50) = 8,222`, `EIG(0.95) = 10,860`).
  - Submodular greedy selection ($g(k) = \sum_{j=0}^{k-1} \frac{4}{4+j}$ concave) enforces cross-bloc independence per poll sweep.
  - **5,000-Minute Tight-Bottleneck Anti-Starvation Proof** (`2` feeds/min budget across `56` feeds, `CNF` permanently at $u=0.95$, all others at $u=0.05$):
    - Crisis focus ratio: **`3.28x`** (`454.0` avg polls/feed on crisis axis vs `138.4` on calm axes).
    - Minimum polls received by ANY feed: **`138`** (**ZERO starved feeds**; max revisit gap `62.0 min`).

---

## 2. Planetary Catalog Symmetry, Clause Fidelity & Law-2 Quarantine

- **56 Audited Zero-API-Key Feeds (Zero Western Bias):**
  - **Per-Axis Coverage (`>= 5` independent feeds on all 8 axes):** `GEO: 10`, `ECO: 9`, `CLM: 8`, `AIS: 7` (incl. Launch Library 2 multi-nation orbital launch cadence + NOAA SWPC Kp/alerts), `CNF: 7`, `ENG: 5`, `BIO: 5`, `INF: 5`.
  - **Per-Bloc Symmetry (6 `EpistemicBloc`s):** `MultilateralScientific: 21 (37.5%)`, `NorthAtlantic: 16 (28.6% < 35%)`, `AsiaPacific: 6 (10.7%)`, `GlobalSouthMenaLatamAfrica: 5 (8.9%)`, `IndependentWire: 5 (8.9%)`, `EurasiaBrics: 3 (5.4%)` → **`71.4%` multilateral / non-NorthAtlantic majority**.
- **640-Byte Factual Clause Preservation:** All 14 zero-crate polyglot parsers (`NoaaCo2Csv`, `JmaTempCsv`, `NoaaKpJson`, `LaunchLibraryJson`, `UsgsGeoJson`, `NoaaSwpcJson`, `EcbEurofxXml`, `TreasuryDebtJson`, `BcbSgsJson`, `NasaEonetJson`, `CisaKevJson`, `InfraBgpJson`, `GpsJamCsv`, `RssOrAtomXml`, `PolyglotJson`) preserve headline + lead factual body up to `640` UTF-8 bytes at char/word boundaries (never dropping `> 220`-char institutional summaries) so Brick 3 `quant_parser` and `NoiseShield` receive full numerical and contextual evidence.
- **Tier-3 `BFP-UI` Closed Ontology & Law-2 Quarantine:**
  - `24` closed-ontology vectors (`2 RISK + 1 DAMPER` per axis across all 8 `FieldId`s), verified 1:1 against `CANONICAL_VARS` (`primary`, `is_damper_or_buffer`).
  - Geometric panicked-click damping $\sum_{k=0}^{5} \mathrm{round}(x / 4^k) / x = 1.33301 \le 4/3$, collapsing $k \ge 6$ to `0`.
  - `RadiantLiveOrchestrator` (`src/sensor/mod.rs`) proves via integration test that both `BFP-UI` and `BFP-RF` observations advance Bricks 4–6 while leaving `StratifiedVitterCoreset` and `AutoAuditEngine` strictly untouched (`FLAG_BFP_EVOLUTION_QUARANTINE`), and preserves `0-LSB` `RadiantVaultState` stasis continuity with lossless 256-bit `BLAKE3` `seen_hashes`.
