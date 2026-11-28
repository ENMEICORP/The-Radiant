# THE RADIANT — Automated Architectural Ledger

- **Generated**: `2026-11-28 10:03 UTC` by `tools/radiant_ledger.py` (100% disk+Git derived, zero manual drift)
- **Git**: `master@9c8a6c9` | **Sealed Tags**: `brick-0-math, brick-1-ontology-seed, brick-3-ingest` | **Working Tree**: `3 dirty`
- **Footprint**: `22` src files, `1` integration tests, `19776` Rust lines, **`88` `#[test]`** (`84` lib + `4` integration)
- **Audit Status**: **PASS (0 violations)**

## 1. Module Inventory & Impact Matrix (`used_by`)

| File | Module | Lines | KB | SHA8 | Tests | Audit | Used By (Impact Blast Radius) |
|---|---|---:|---:|---|---:|---|---|
| `src/dynamics/causal.rs` | `crate::dynamics::causal` | 1266 | 50.9 | `37538441` | 6 | OK | *(leaf / entry)* |
| `src/dynamics/hawkes.rs` | `crate::dynamics::hawkes` | 1236 | 50.0 | `a513f619` | 8 | OK | `src/dynamics/causal.rs`, `src/dynamics/rmt.rs` |
| `src/dynamics/mod.rs` | `crate::dynamics` | 444 | 17.8 | `5ded75ab` | 3 | OK | `src/dynamics/causal.rs`, `src/dynamics/rmt.rs` |
| `src/dynamics/rmt.rs` | `crate::dynamics::rmt` | 767 | 29.3 | `2037179a` | 6 | OK | *(leaf / entry)* |
| `src/ingest/clean.rs` | `crate::ingest::clean` | 864 | 25.2 | `5f6e8604` | 4 | OK | *(leaf / entry)* |
| `src/ingest/mod.rs` | `crate::ingest` | 98 | 3.8 | `08aa5236` | 1 | OK | `src/dynamics/hawkes.rs`, `src/dynamics/mod.rs` |
| `src/ingest/quant_parser.rs` | `crate::ingest::quant_parser` | 864 | 28.3 | `d100f7f0` | 4 | OK | *(leaf / entry)* |
| `src/ingest/truth_discovery.rs` | `crate::ingest::truth_discovery` | 1444 | 53.7 | `ae963425` | 5 | OK | *(leaf / entry)* |
| `src/lib.rs` | `crate` | 12 | 0.4 | `1279102d` | 0 | OK | *(leaf / entry)* |
| `src/main.rs` | `bin::main` | 3 | 0.1 | `840508f9` | 0 | OK | *(leaf / entry)* |
| `src/math/fixed.rs` | `crate::math::fixed` | 866 | 28.9 | `8e1b9e50` | 7 | OK | `src/dynamics/causal.rs`, `src/dynamics/hawkes.rs`, `src/dynamics/mod.rs`, `src/dynamics/rmt.rs`, `src/ingest/clean.rs`, `src/ingest/quant_parser.rs`, `src/ingest/truth_discovery.rs`, `src/math/linalg.rs`, `src/ontology/mechanisms.rs`, `src/ontology/taxonomy.rs`, `src/seed/mod.rs`, `src/seed/query.rs`, `tests/gate1_dispatch.rs` |
| `src/math/linalg.rs` | `crate::math::linalg` | 801 | 28.1 | `67cd292a` | 5 | SIMD(5) | `src/dynamics/causal.rs`, `src/dynamics/hawkes.rs`, `src/dynamics/rmt.rs`, `src/ingest/truth_discovery.rs` |
| `src/math/mod.rs` | `crate::math` | 3 | 0.0 | `c74bf284` | 0 | OK | `src/dynamics/causal.rs`, `src/dynamics/hawkes.rs`, `src/dynamics/mod.rs`, `src/dynamics/rmt.rs`, `src/ingest/clean.rs`, `src/ingest/quant_parser.rs`, `src/ingest/truth_discovery.rs`, `src/math/linalg.rs`, `src/ontology/mechanisms.rs`, `src/ontology/taxonomy.rs`, `src/seed/codec.rs`, `src/seed/mod.rs`, `src/seed/query.rs`, `tests/gate1_dispatch.rs` |
| `src/math/spinor.rs` | `crate::math::spinor` | 834 | 27.1 | `2d16d856` | 5 | SIMD(4) | `src/ingest/truth_discovery.rs`, `src/seed/codec.rs`, `src/seed/mod.rs`, `src/seed/query.rs` |
| `src/ontology/mechanisms.rs` | `crate::ontology::mechanisms` | 3906 | 86.4 | `1e940db7` | 5 | OK | `src/dynamics/causal.rs`, `src/dynamics/hawkes.rs`, `src/dynamics/mod.rs`, `src/seed/codec.rs`, `src/seed/mod.rs`, `src/seed/query.rs` |
| `src/ontology/mod.rs` | `crate::ontology` | 2 | 0.0 | `41f38888` | 0 | OK | `src/dynamics/causal.rs`, `src/dynamics/hawkes.rs`, `src/dynamics/mod.rs`, `src/dynamics/rmt.rs`, `src/ingest/clean.rs`, `src/ingest/quant_parser.rs`, `src/ingest/truth_discovery.rs`, `src/ontology/mechanisms.rs`, `src/seed/codec.rs`, `src/seed/mod.rs`, `src/seed/query.rs`, `tests/gate1_dispatch.rs` |
| `src/ontology/taxonomy.rs` | `crate::ontology::taxonomy` | 1582 | 53.1 | `c3de3b28` | 7 | OK | `src/dynamics/causal.rs`, `src/dynamics/hawkes.rs`, `src/dynamics/mod.rs`, `src/dynamics/rmt.rs`, `src/ingest/clean.rs`, `src/ingest/quant_parser.rs`, `src/ingest/truth_discovery.rs`, `src/ontology/mechanisms.rs`, `src/seed/codec.rs`, `src/seed/mod.rs`, `src/seed/query.rs`, `tests/gate1_dispatch.rs` |
| `src/seed/codec.rs` | `crate::seed::codec` | 1058 | 35.1 | `b8ef57a8` | 4 | OK | *(leaf / entry)* |
| `src/seed/mod.rs` | `crate::seed` | 782 | 26.6 | `32bcf169` | 3 | OK | `src/dynamics/causal.rs`, `src/dynamics/hawkes.rs`, `src/dynamics/mod.rs`, `src/dynamics/rmt.rs`, `src/ingest/mod.rs`, `src/ingest/truth_discovery.rs`, `tests/gate1_dispatch.rs` |
| `src/seed/query.rs` | `crate::seed::query` | 763 | 28.8 | `af23080b` | 5 | OK | *(leaf / entry)* |
| `src/vault/armor.rs` | `crate::vault::armor` | 1044 | 34.6 | `319bc2ff` | 6 | OK | `src/seed/codec.rs`, `src/seed/mod.rs` |
| `src/vault/mod.rs` | `crate::vault` | 1 | 0.0 | `e110536e` | 0 | OK | `src/seed/codec.rs`, `src/seed/mod.rs` |
| `tests/gate1_dispatch.rs` | `test::gate1_dispatch` | 1136 | 42.1 | `f0868217` | 4 | OK | *(leaf / entry)* |

## 2. Public API Surface by Module (Anti-Guessing Reference)

- **`src/dynamics/causal.rs`**: `struct CausalFlowSnapshot`, `fn compute_transfer_entropy_q14`, `fn compute_causal_flow_8x8`, `fn compute_causal_flow_from_hawkes`, `struct DamperIntervention`, `fn szegedy_coin_params_q14`, `fn szegedy_edge_lag_gain_q14`, `fn project_field_state_to_var_amplitudes`, `fn szegedy_cascade_walk`, `fn evaluate_pearl_do_dampers`, `fn evaluate_pearl_do_dampers_weighted`, `struct BifurcationCertificate`, `fn compute_bifurcation_certificate`, `fn compute_bifurcation_from_hawkes`
- **`src/dynamics/hawkes.rs`**: `struct HawkesInput`, `fn zero`, `fn from_shocks`, `fn from_consensus`, `fn has_activity`, `struct CsdMetrics`, `struct HawkesStepOutput`, `struct HawkesStasisState`, `struct HawkesEngine`, `fn new`, `fn with_sample_cadence_secs`, `fn tick`, `fn excitation_q28`, `fn excitation_q14`, `fn stress_q28`, `fn stress_q14`, `fn history_len`, `fn step`, `fn step_at`, `fn export_stasis`, `fn restore_from_stasis`, `fn field_relaxation_rates_q14`, `fn baseline_mu_q14`, `fn evolve_free_state_q28` *(+4 more)*
- **`src/dynamics/mod.rs`**: `struct DynamicsSnapshot`, `fn active_operator_warnings`, `struct DynamicsStasisState`, `struct DynamicsEngine`, `fn new`, `fn with_sample_cadence_secs`, `fn hawkes`, `fn tick`, `fn pearl_top_k`, `fn set_pearl_top_k`, `fn step`, `fn step_at`, `fn step_consensus`, `fn step_with_var_amplitudes`, `fn export_stasis`, `fn restore_from_stasis`
- **`src/dynamics/rmt.rs`**: `struct SpectralRmtSnapshot`, `fn compute_rmt_from_hawkes_step`, `fn compute_residual_rmt_spectrum`, `fn solve_structural_residuals_q14`, `fn finite_sample_mp_tw_edges_q14`, `fn icbrt_u128`
- **`src/ingest/clean.rs`**: `enum NoiseCategory`, `enum NoiseVerdict`, `fn is_pass`, `struct EpistemicDensity`, `fn truncate_word_boundary`, `fn clean_clause`, `fn classify_noise`, `fn score_epistemic_density`
- **`src/ingest/mod.rs`**: `struct IngestPipeline`, `fn new`, `fn process_batch`
- **`src/ingest/quant_parser.rs`**: `enum QuantUnit`, `struct QuantMeasurement`, `struct QuantReport`, `fn empty`, `fn extract_quantities`
- **`src/ingest/truth_discovery.rs`**: `enum SourceTier`, `fn from_u8`, `fn base_weight_q14`, `fn cold_start_wilson_q8`, `enum TrustStatus`, `fn from_u8`, `fn is_blocked`, `enum EpistemicBloc`, `fn from_u8`, `struct SourceReputation`, `fn new`, `fn wilson_reliability_q14`, `fn effective_weight_q14`, `fn observe_signed_bias`, `fn observe_fidelity`, `struct RawClaim`, `enum ClaimDisposition`, `struct EvaluatedClaim`, `struct EpistemicConsensus`, `struct TruthLedger`, `fn new`, `fn register_source`, `fn is_host_quarantined`, `fn status_of` *(+7 more)*
- **`src/math/fixed.rs`**: `fn round_shift14_i64`, `fn round_shift14_i128`, `fn round_shift28_i128`, `fn isqrt_u64`, `fn isqrt_u128`, `fn sqrt_q14`, `fn ln_q14`, `fn log2_q14`, `fn log2_u64_q14`, `fn exp_neg_q28`, `fn exp_neg_q14`, `fn decay_factor_q28`, `fn decay_factor_q14`, `fn log_sum_exp2_q14`, `fn softmax_q14`, `fn normalize_probs_q14`, `fn normalized_shannon_entropy_q14`, `fn ctmc_exp_4x4_q28`, `fn ctmc_step_probs_q28`, `fn ctmc_exp_4x4_q14`, `fn wilson_lower_bound_q14`, `fn project_lipschitz_monotone_pav4`, `fn chebyshev_t4_moments_q14`
- **`src/math/linalg.rs`**: `struct SylvesterInertia`, `struct CharacteristicCert`, `fn matvec_8x8_q14`, `fn matvec_8x8_q14_scalar`, `fn matvec_8x8_q28`, `fn spectral_radius_8x8_q14`, `fn spectral_radius_8x8_i16_q14`, `fn sylvester_inertia_8x8_q14`, `fn sylvester_kth_eigenvalue_q14`, `fn faddeev_leverrier_8x8_q14`
- **`src/math/spinor.rs`**: `fn sin_q14`, `fn cos_q14`, `fn isqrt_u64`, `fn splitmix64`, `fn fnv1a_64`, `struct GhrrVector`, `fn zero`, `fn identity`, `fn w`, `fn x`, `fn y`, `fn z`, `fn w_mut`, `fn x_mut`, `fn y_mut`, `fn z_mut`, `fn from_seed_u64`, `fn from_label`, `fn conjugate`, `fn bind`, `fn unbind_right`, `fn unbind_left`, `fn permute_channels`, `fn unpermute_channels` *(+15 more)*
- **`src/ontology/mechanisms.rs`**: `struct MacroVarSpec`, `fn projection`, `struct CausalEdgeSpec`, `fn phase_q12`, `fn physical_lag_phase_q12`, `fn effective_hawkes_matrix_q14`, `fn field_vars`, `fn field_dampers`, `fn canonical_var`, `fn canonical_field_edge_counts`
- **`src/ontology/taxonomy.rs`**: `enum FieldId`, `fn index`, `fn from_u8`, `fn from_code`, `fn code`, `fn label`, `fn short_label`, `enum SeedLayer`, `fn from_u8`, `fn allows_causal_walk`, `fn allows_surface_display`, `enum CorpusProvenance`, `fn from_u8`, `fn is_surfaceable`, `fn sanitize_surface_label`, `fn looks_like_raw_arxiv_id`, `struct FieldProjection`, `fn one_hot`, `fn uniform`, `fn weight_q14`, `fn sum_q14`, `fn from_raw_weights`, `fn blend_q14`, `fn primary_field` *(+15 more)*
- **`src/seed/codec.rs`**: `fn to_bytes`, `fn blake3_digest`, `fn from_bytes`, `fn encode_armored_frames`, `fn decode_armored_frames`
- **`src/seed/mod.rs`**: `enum SeedError`, `struct EmpiricalPriors`, `struct RadiantGenome`, `struct Gen0Anchor`, `fn snapshot`, `fn compute_digest`, `fn verify_digest`, `struct MechanisticNode`, `struct MechanisticEdge`, `enum AnalogKind`, `fn from_u8`, `fn is_surfaceable`, `struct AnalogPrototype`, `struct LexiconEntry`, `struct Posting`, `struct CausalHop`, `struct RadiantSeed`, `fn encode_salient_spinor`, `fn build_precision_gated_lexicon`, `fn push_str`, `fn from_canonical_mechanisms`, `fn seal_gen0_anchor`, `fn is_gen0_sealed`, `fn ensure_mutable_for_evolution` *(+7 more)*
- **`src/seed/query.rs`**: `fn lookup_token_hash`, `fn lookup_token`, `fn entry_postings`, `fn lookup_token_fuzzy`, `fn activate_nodes`, `fn project_text`, `fn trace_causal_cascade_from_nodes`, `fn trace_causal_cascade_from_field`, `fn trace_causal_cascade`
- **`src/vault/armor.rs`**: `enum ArmorError`, `fn rs_encode`, `fn rs_syndromes`, `fn rs_decode_with_erasures`, `fn tmr_vote_bytes`, `fn encode_sector`, `fn sector_header`, `fn sector_payload_bytes`, `fn heal_sector_horizontal`, `fn encode_vault_sector`, `fn decode_vault_sector`, `struct SuperFrameDirectory`, `fn to_bytes`, `fn from_bytes`, `struct EncodedSuperFrame`, `struct HealReport`, `fn encode`, `fn verify_and_heal`, `fn decode_payload`, `enum ChrysalisPhase`, `fn from_u8`, `struct ArmorSuperblock`, `fn new`, `fn check_append_capacity` *(+9 more)*

## 3. Recent Sealed History

- `9c8a6c9 feat(brick-4a-4b): add exact Ogata Q1.28 inhibitory Hawkes & residual-conditioned RMT/BBP/CMS (79/79 green)`
- `375f0da feat(brick-3): seal sovereign ingest pipeline (clean/NoiseShield, zero-geo quant_parser, Eq.18 Sylvester/Ville TruthLedger)`
- `cb4ec58 chore(ledger): add automated architectural ledger, orphan detector & reverse-dep auditor`
- `262d1a9 feat(brick-1): seal ontology, RADIANT_SD1 seed/query/codec, and 224-clause Gate 1 (99.1%)`
- `1dd39d8 Brick 0 sealed: pure-integer Pentarchy math kernel (23 torture tests green)`
