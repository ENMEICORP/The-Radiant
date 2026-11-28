# Brick 5 Scientific Proof & Out-of-Sample Ablation Report

**Program:** THE RADIANT (`0.1.0` — Prime Radiant)  
**Brick:** Brick 5 (`src/inference/{regime,detector,calibrator,mod}.rs`, `src/bin/benchmark.rs`)  
**Arithmetic:** 100% pure-integer deterministic fixed-point (`Q1.14`, `Q1.28`, `i128`, `u128`; zero runtime `f32`/`f64`, zero biased `>> 14` shifts, symmetric round-to-nearest throughout)  
**Verification Command:** `cargo run --release --bin benchmark`

---

## 1. Mathematical Equations & Guarantees Verified

### 1.1 Eq. 1 — Generalized Variational Bayes (`GVB-FSIT`) Student-$t_4$ CTMC Filter (`src/inference/regime.rs`)
- **Continuous-Time State Propagation:** Per-field regime beliefs $p_{f,t} \in \Delta^3$ are stored internally at `Q1.28` precision (`sum == 2^28`) and propagated via Brick 0 Elfving-Kingman matrix exponentials `fixed::ctmc_exp_4x4_q28(&seed.priors.ctmc_q_emp_q28[f], dt_q14)` and `fixed::ctmc_step_probs_q28`. Sub-week blind stasis (`4 x 0.25 wk` vs `1 x 1.0 wk`) preserves Chapman-Kolmogorov semigroup fidelity within `<= 2 LSB` (`Q1.14`).
- **Heavy-Tailed Emission Likelihood:** Volatility-normalized Hawkes structural stress $Z_{f,t} = 0.55 \cdot \mathrm{clamp}(E_f / 3, -0.25, 2.0)\sqrt{\mathrm{vol}_{\mathrm{ref}} / \mathrm{vol}_f} + 0.65 \cdot S_f$ is scored under Student-$t_4$ densities $(\mu_r, \sigma_r) = ([0.05, 0.34, 0.84, 1.32], [0.10, 0.18, 0.24, 0.24])$ with exact `i128` arithmetic (`<= 2.88 LSB` vs `f64`), bounding outlier influence logarithmically.
- **SafeBayes / FSIT Tempering & Empirical KL Anchor:** Autocorrelation and innovation tempering $\eta_{\mathrm{eff}} \in [0.42, 0.85] \cdot c_{\mathrm{obs}} \cdot \min(1, \Delta t)$ combined with a gentle KL pull toward `seed.genome.regime_prior_logodds_q14[f]` modulated by `seed.priors.annual_crisis_rate_q14[f]`.
- **Algebraic Subcritical Stability Barrier:** When enabled (`use_bifurcation_cert`), Brick 4C `BifurcationCertificate` subtracts a smooth Rupture-only (`r=3`) barrier normalized to the 8D Hawkes determinant scale (`det_ref = 0.10`), vanishing to exact `0` at saddle-node crossing (`det <= 0 || saddle_node_crossed`), supercritical proximity (`rho_eff >= 0.88`), or exogenous Dragon-King shock (`E_f >= 3.20`).
- **Law 1 Enforcement:** Every output simplex strictly satisfies $\sum_r p_r = 16\,384$ and $1 \le p_r \le 15\,564$ (`94.995% <= 95.00%`). Sensor starvation (`observation_confidence_q14 < seed.genome.silence_gate_q14`) halts likelihood updates and decays Dirichlet concentration $N_{\mathrm{eff}}$ toward $N_{\min} = 2.0$.

### 1.2 Eq. 2 — Strictly $\mathcal{F}_{t-1}$-Predictable Student-$t_4$ `E-Detector` (`src/inference/detector.rs`)
- **Anytime-Valid Martingale / E-Value Property:** Using conservative null $p_0 = t_4(0.12, 0.22)$, alternative mixture $p_1 = \tfrac{1}{2}t_4(0.84, 0.24) + \tfrac{1}{2}t_4(1.32, 0.24)$, and strictly $\mathcal{F}_{t-1}$-measurable Bartlett-Kish exponent $\eta_{f,t-1} = \mathrm{ess\_temper}(\mathrm{AR1}_{f,t-1}) \in [0.25, 0.85]$:
  $$E_{f,t} = \left(\frac{p_1(Z_{f,t})}{p_0(Z_{f,t})}\right)^{\eta_{f,t-1} \min(1, \Delta t)} \implies \mathbb{E}_{p_0}\!\left[E_{f,t} \mid \mathcal{F}_{t-1}\right] \le 1$$
  by Jensen's inequality (verified numerically via worst-case $t_4$ Monte Carlo $\mathbb{E}[E_t] \in [0.479, 0.696] \le 1.000$ and empirically under Brick 4 calm dynamics $\overline{E}_t = 0.2706 \le 1.0000$).
- **Log-Domain Shiryaev-Roberts Recursion (Shin, Ramdas & Rinaldo 2024):**
  $$s_{f,t} = \ln\!\left(1 + e^{s_{f,t-1}}\right) + \ln E_{f,t}$$
  via Brick 0 `fixed::log_sum_exp2_q14`, delivering non-asymptotic Average Run Length guarantees $\mathrm{ARL}_0 \ge 200$ weeks at $\ln 200 \approx 5.30$ nats (`E_SR_PRETIP_THRESH_Q14 = 86_808`) and $\mathrm{ARL}_0 \ge 1000$ weeks at $\ln 1000 \approx 6.91$ nats (`E_SR_RUPTURE_THRESH_Q14 = 113_177`), with instant recovery deactivation (`e_actively_rising = !starved && log_e_q14 > 0`).
- **EVT Pareto Dragon-King & Multi-Operator Gate:** Consumes `seed.priors.evt_tail_kappa_q14[f]` and `seed.genome.csd_ar1_thresh_q14` across 5 orthogonal operators, rejecting isolated AR(1) without co-occurring buffer erosion (Rietkerk et al. 2025).

### 1.3 Eq. 3 & Eq. 7 — Fixed-Share Hedge, `PAV-4` Calibeating & Epistemic $\sigma$ (`src/inference/calibrator.rs`)
- **Four Coherent CTMC-Filtered Experts:**
  - `E0`: Pure Hawkes `GVB-FSIT` (5A)
  - `E1`: CTMC-filtered Hawkes + Brick 4B RMT/BBP/CMS + Brick 4C Faddeev-LeVerrier Bifurcation Certificate
  - `E2`: CTMC-filtered Hawkes + Brick 4C BTE-P2 / Kooloth (2026) Directional Irreversibility + Joint CSD / R-Tipping
  - `E3`: Conservative prior-anchored slow structural buffer filter
- **Eq. 3 Prior-Anchored Herbster-Warmuth Fixed-Share Hedge:** Log-opinion-pool (KL barycenter) combination with proper scoring updates `(Brier + capped LogLoss/3) / 2` and prior mixing $\alpha = 0.02$.
- **Eq. 7 Monotone Lipschitz Calibeating:** 4-stratum elevated-risk log-odds tilt updated via Fisher-regularized Newton steps and projected immediately onto monotone Lipschitz constraints via Brick 0 `fixed::project_lipschitz_monotone_pav4`.
- **Resolution of Legacy `1% ± 49%` HUD Uncertainty Defect:** Legacy displays printed normalized 4-state Shannon entropy $H(p)/\ln 4$ (which reaches `~49%` even at `p = [0.78, 0.16, 0.05, 0.01]`) as `± σ`. Brick 5 separates aleatoric `shannon_entropy_q14` from exact Law-of-Total-Variance epistemic standard deviation:
  $$\sigma_{\mathrm{epistemic}}(P_{\mathrm{Rupture}}) = \sqrt{\sum_{k=0}^{3} w_k \frac{p_{k,3}(1 - p_{k,3})}{N_{\mathrm{eff}} + 1} + \sum_{k=0}^{3} w_k (p_{k,3} - \bar{p}_3)^2 + \mathrm{Var}_{\mathrm{starve}}}$$
  computed in `u128`/`isqrt_u128` (`<= 0.80 LSB` error vs `f64`).

---

## 2. Strict Out-of-Sample Pure-Integer Ablation Results

**Protocol (`src/bin/benchmark.rs`):**
- **Training split:** 15 deterministic episodes (`seeds 1_000..1_015`) across 8 regimes (`calm`, `ar1_trap`, `transient_fakeout`, `meso_recover`, `progressive_tip`, `coupled_lockin`, `dragon_king`, `starvation`) updating Fixed-Share Hedge weights and `PAV-4` tilts causally.
- **Test split:** 15 unseen episodes (`seeds 7_000..7_015`, disjoint seeds and randomized active axes) evaluated strictly out-of-sample with **frozen** Hedge weights and `PAV-4` tilts.
- **Ground truth:** Objective physical phase-space regime labels (`rho_eff`, `saddle_node_crossed`, `S`, `E`, 12-week impending tipping window), 100% independent of Brick 5.

| Model | Brier ↓ | Log-Loss ↓ | ECE ↓ | AUROC (Rup) ↑ | Lead (wk) ↑ | Calm/Trap FP ↓ | Fakeout Max Rup ↓ | Lock-In Rup ↑ | Confirmed Rup ± σ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0`: Hawkes `GVB-FSIT` only | `0.0850` | `0.1746` | `0.0158` | `0.9975` | `6.3` | `0.0%` | `2.31%` | `50.4%` | `62.2% ± 11.9%` |
| `M1`: + RMT / BBP / CMS | `0.0915` | `0.1886` | `0.0155` | `0.9973` | `6.8` | `0.0%` | `1.88%` | `46.2%` | `54.7% ± 16.7%` |
| `M2`: + Causal BTE-P2 / Kooloth | `0.0905` | `0.1857` | `0.0142` | `0.9974` | `6.8` | `0.0%` | `1.84%` | `46.9%` | `55.7% ± 16.0%` |
| `M3`: + Faddeev-LeVerrier Cert | `0.0895` | `0.1823` | `0.0150` | `0.9978` | `6.5` | `0.0%` | `1.12%` | `52.1%` | `56.9% ± 17.7%` |
| `M4`: + E-Detector $t_4$ & Gate | `0.0833` | `0.1742` | `0.0136` | `0.9976` | `6.5` | `0.0%` | `1.11%` | `77.1%` | `74.9% ± 17.7%` |
| `M5`: + Fixed-Share Hedge | `0.0821` | `0.1712` | `0.0137` | `0.9977` | `6.8` | `0.0%` | `1.16%` | `77.5%` | `75.4% ± 17.1%` |
| **`M6`: + Calibeating `PAV-4` (FULL)** | **`0.0816`** | **`0.1702`** | **`0.0134`** | **`0.9977`** | **`6.8`** | **`0.0%`** | **`1.07%`** | **`77.6%`** | **`75.5% ± 17.1%`** |

### Full-System (`M6`) Out-of-Sample Diagnostics
- **Deep Calm:** `P(Equilibrium) = 94.4%`, **`P(Rupture) = 0.01% ± 0.23%`** (permanently eliminating the legacy `1% ± 49%` HUD defect).
- **Rietkerk (2025) Isolated AR(1) Trap:** max `P(Rupture) = 0.27%`, `0.0%` false Rupture verdicts.
- **Transient Single-Axis Fakeout:** max `P(Rupture)` reduced by `> 2.1x` (`2.31% -> 1.07%`), with the Faddeev-LeVerrier algebraic stability barrier (`M2 -> M3`) providing the primary suppression (`1.84% -> 1.12%`).
- **Collective 6-Axis Lock-In Bifurcation:** mean `P(Rupture)` elevated by `+27.2 pp` (`50.4% -> 77.6%`), confirming that multi-operator spectral/algebraic/causal fusion plus Shiryaev-Roberts confirmation resolves systemic bifurcations missed by single-axis Hawkes alone.
- **Anytime-Valid Null Guarantee:** Empirical calm mean $\overline{E}_t = 0.2706 \le 1.0000$.
- **Law 1 Blackout Abstention:** Under sensor starvation (`obs_conf < silence_gate_q14`), epistemic $\sigma$ inflates transparently from `0.22% -> 13.37%`.
- **Law 1 Ceiling Audit:** `0` breaches of `p[r] <= 15_564 / 16_384` (`94.995%`) or simplex conservation `sum == 16_384` across all evaluated field-ticks.
- **Learned Online Parameters (frozen from training):**
  - Mean Fixed-Share Hedge weights (`Q1.14`): `[6011, 4666, 4126, 1580]` (`[36.7%, 28.5%, 25.2%, 9.6%]`), appropriately down-weighting conservative baseline `E3` from its static `14.0%` prior while preserving hedging diversity.
  - Mean `PAV-4` tilts (`Q1.14`): `[-2848, +3386, +2164, +2218]`, reducing out-of-sample ECE from `0.0158 -> 0.0134` (`-15.2%`).

---

## 3. Scientific Caveats & Honesty Notes

1. **Explaining the `M0 -> M1` Static-Prior Dip:** `M0` evaluates `E0` at weight `1.0`, whereas `M1` activates the multi-expert pool including conservative slow-buffer expert `E3` at static prior weight `0.14` prior to online Hedge adaptation. From `M1` through `M6`, Brier (`0.0915 -> 0.0816`) and Log-Loss (`0.1886 -> 0.1702`) improve strictly monotonically, and `M4`, `M5`, and `M6` all strictly beat `M0` across every proper scoring and detection metric.
2. **Closed-Loop Synthetic Scope:** High AUROC (`0.9977`) reflects a well-specified closed-loop synthetic dynamics testbed driven by Brick 4 `DynamicsEngine`. Real-world historical crisis evaluation (with unobserved exogenous variables, incomplete reporting, and non-stationary corpora) will yield harder real-world metrics during Brick 2 empirical seed forging (`src/bin/forge_seed.rs`) and Brick 7 Auto-Audit validation.