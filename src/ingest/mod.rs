//! THE RADIANT (`0.1.0` — Prime Radiant) — Ingest: Sovereign Ingestion Pipeline & Truth Discovery Shield
//!
//! - `clean`: UTF-8 word-boundary clause sanitizer, ruthless sport/celebrity `NoiseShield`,
//!   and `Q1.14` epistemic density vs propaganda scoring.
//! - `quant_parser`: zero-geo-bias pure-integer physical & orbital (`C_LEO`) magnitude parser.
//! - `truth_discovery`: calibrated Eq. 18 Byzantine Shield unified on Brick 0
//!   `linalg::sylvester_inertia_8x8_q14`, `fixed::wilson_lower_bound_q14`, and `Q40` Ville martingales.

pub mod clean;
pub mod quant_parser;
pub mod truth_discovery;

pub use clean::{
    EpistemicDensity, NoiseCategory, NoiseVerdict, classify_noise, clean_clause,
    score_epistemic_density,
};
pub use quant_parser::{QuantMeasurement, QuantReport, QuantUnit, extract_quantities};
pub use truth_discovery::{
    ClaimDisposition, EpistemicBloc, EpistemicConsensus, EvaluatedClaim, MAX_CERTAINTY_Q14,
    RawClaim, SourceReputation, SourceTier, TrustStatus, TruthLedger,
};

use crate::seed::RadiantSeed;

/// End-to-end ingestion controller wrapping [`TruthLedger`] for streaming sensor batches.
#[derive(Clone, Debug, Default)]
pub struct IngestPipeline {
    pub ledger: TruthLedger,
}

impl IngestPipeline {
    pub fn new() -> Self {
        Self {
            ledger: TruthLedger::new(),
        }
    }

    pub fn process_batch(&mut self, seed: &RadiantSeed, claims: &[RawClaim]) -> EpistemicConsensus {
        self.ledger.evaluate_batch(seed, claims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::taxonomy::FieldId;

    #[test]
    fn test_end_to_end_ingest_pipeline_filters_noise_and_extracts_c_leo() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_732_600_000);
        let mut pipe = IngestPipeline::new();
        let batch = vec![
            RawClaim {
                source_id: "isro_feed".into(),
                host: "isro.gov.in".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::AsiaPacific,
                timestamp_epoch: 1_732_600_500,
                text: "<b>BREAKING:</b> ISRO reusable orbital rocket cuts LEO payload launch cost to $140/kg".into(),
            },
            RawClaim {
                source_id: "esa_feed".into(),
                host: "esa.int".into(),
                tier: SourceTier::OfficialInstitutional,
                bloc: EpistemicBloc::NorthAtlantic,
                timestamp_epoch: 1_732_600_500,
                text: "ESA confirms reusable orbital booster drops low Earth orbit launch cost to $140 per kg".into(),
            },
            RawClaim {
                source_id: "tabloid_1".into(),
                host: "gossip.invalid".into(),
                tier: SourceTier::OpenWebSocial,
                bloc: EpistemicBloc::IndependentWire,
                timestamp_epoch: 1_732_600_500,
                text: "Hollywood actress gives birth to healthy baby girl in private maternity clinic".into(),
            },
            RawClaim {
                source_id: "sport_1".into(),
                host: "sports.invalid".into(),
                tier: SourceTier::OpenWebSocial,
                bloc: EpistemicBloc::IndependentWire,
                timestamp_epoch: 1_732_600_500,
                text: "Manchester United wins 3-1 in Premier League derby with late penalty goal".into(),
            },
        ];

        let out = pipe.process_batch(&seed, &batch);
        assert_eq!(out.rejected_noise_count, 2);
        assert_eq!(out.accepted_count, 2);
        assert!(out.corroborated);
        assert_eq!(out.consensus_projection.primary_field(), FieldId::AiSpace);
        assert_eq!(out.c_leo_usd_per_kg, Some(140));
        assert!(
            out.consensus_shock_q14 < 0,
            "lower C_LEO is positive capability relief"
        );
    }
}
