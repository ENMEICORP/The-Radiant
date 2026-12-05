//! THE RADIANT (`0.1.0` — Prime Radiant) — Ontology: 80-Node Civilizational Mechanistic Graph & Hawkes Priors
//!
//! Pure-integer (`Q1.14`), scale-invariant 80-node (`10` per phase axis) and
//! 353-edge directed civilizational mechanism graph spanning terrestrial,
//! orbital, and secular horizons (`1W..1000Y+`).
//!
//! Design Laws:
//! - Matrix Orientation Law `[dst][src]`: `y[dst] = sum_src A[dst][src] * x[src]`.
//! - ZERO cross-axis single-token keyword collisions across all 80 canonical variables.
//! - ZERO Earth-map strait/city names and ZERO Western institutional bias.
//! - Sparse calm equilibrium (`14/56` non-causal off-diagonals = `0`, `rho(A_base) = 0.517 < 0.70`)
//!   preventing cold-window rank-1 RMT cross-splash, transitioning smoothly to
//!   supercriticality under buffer erosion (`rho(A_base + A_stress) = 1.199 > 1.05`).

use crate::math::fixed::{Q14_ONE, round_shift14_i64};
use crate::ontology::taxonomy::{FieldId, FieldProjection, NUM_FIELDS};

pub const VARS_PER_FIELD: usize = 10;
pub const NUM_CANONICAL_VARS: usize = NUM_FIELDS * VARS_PER_FIELD;
pub const NUM_CANONICAL_EDGES: usize = 353;

#[derive(Clone, Copy, Debug)]
pub struct MacroVarSpec {
    pub id: u16,
    pub primary: FieldId,
    pub secondary: Option<FieldId>,
    /// True for homeostatic dampers, buffers, or civilizational enablers (`C_LEO`, swap lines, etc.).
    pub is_damper_or_buffer: bool,
    pub title: &'static str,
    pub keywords: &'static str,
}

impl MacroVarSpec {
    /// Exact 70/30 `Q1.14` simplex projection (`sum == 16_384`), or one-hot if no secondary field.
    pub fn projection(&self) -> FieldProjection {
        let mut raw = [0i32; NUM_FIELDS];
        raw[self.primary.index()] = 700;
        if let Some(sec) = self.secondary {
            if sec != self.primary {
                raw[sec.index()] = 300;
            }
        }
        FieldProjection::from_raw_weights(raw, self.primary)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CausalEdgeSpec {
    pub src: u16,
    pub dst: u16,
    /// `+1` = amplifying / reinforcing, `-1` = damping / eroding.
    pub polarity: i8,
    /// Physical lag bucket: `0` = days..weeks, `1` = months, `2` = 1..5y, `3` = decades..secular.
    pub lag_bucket: u8,
    /// Edge coupling strength in `Q1.14` (`16_384 = 1.0`).
    pub weight_q14: i16,
    pub evidence: &'static str,
}

impl CausalEdgeSpec {
    #[inline]
    pub const fn phase_q12(&self) -> i16 {
        physical_lag_phase_q12(self.polarity, self.lag_bucket)
    }
}

/// Maps causal polarity and physical lag bucket into an `SU(2)` Q12 phase angle (`0..4096`):
/// excitatory (`+1`) occupies `[0, 1536]`, inhibitory (`-1`) occupies `[2048, 2816]`.
#[inline]
pub const fn physical_lag_phase_q12(polarity: i8, lag_bucket: u8) -> i16 {
    let lag = (lag_bucket & 3) as i16;
    if polarity > 0 {
        (lag * 512) & 4095
    } else if polarity < 0 {
        (2048 + lag * 256) & 4095
    } else {
        1024
    }
}

const fn v(
    id: u16,
    primary: FieldId,
    secondary: Option<FieldId>,
    is_damper_or_buffer: bool,
    title: &'static str,
    keywords: &'static str,
) -> MacroVarSpec {
    MacroVarSpec {
        id,
        primary,
        secondary,
        is_damper_or_buffer,
        title,
        keywords,
    }
}

const fn e(
    src: u16,
    dst: u16,
    polarity: i8,
    lag_bucket: u8,
    weight_q14: i16,
    evidence: &'static str,
) -> CausalEdgeSpec {
    CausalEdgeSpec {
        src,
        dst,
        polarity,
        lag_bucket,
        weight_q14,
        evidence,
    }
}

pub const CANONICAL_VARS: &[MacroVarSpec] = &[
    v(
        0,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::ConflictCorridors),
        true,
        "Alliance Cohesion & Treaty Architecture",
        "alliance treaty pact accord coalition confederation",
    ),
    v(
        1,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::ConflictCorridors),
        false,
        "Great-Power Diplomatic Rupture",
        "diplomatic rupture ultimatum ambassador recall envoy expulsion standoff",
    ),
    v(
        2,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::EconomyMonetary),
        false,
        "Sanctions & Export Control Regime",
        "sanctions blacklist clearinghouse exclusion divestment",
    ),
    v(
        3,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::ConflictCorridors),
        true,
        "Diplomatic Backchannel & De-escalation Off-Ramps",
        "backchannel summit mediation deescalation talks",
    ),
    v(
        4,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::ConflictCorridors),
        false,
        "Sovereign Territorial & Jurisdiction Escalation",
        "annexation territorial dispute sovereignty demarcation secession",
    ),
    v(
        5,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::EconomyMonetary),
        false,
        "Trade Bloc Fragmentation & Tariff Barriers",
        "tariff customs decoupling protectionism bilateral duties",
    ),
    v(
        6,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::InfoNarrativeLegitimacy),
        true,
        "State Administrative Capacity & Institutional Solvency",
        "statecraft governance administration bureaucracy solvency",
    ),
    v(
        7,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::EconomyMonetary),
        true,
        "Multilateral Arbitration & International Law",
        "multilateral wto asean brics sco arbitration jurisprudence unsc unga",
    ),
    v(
        8,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::ConflictCorridors),
        false,
        "Strategic Alignment & Sphere Rivalry",
        "sphere geopolitical rivalry realignment hegemony geostrategic",
    ),
    v(
        9,
        FieldId::GeopoliticsStatecraft,
        Some(FieldId::AiSpace),
        true,
        "Global Commons, Maritime & Orbital Governance",
        "commons charter jurisdiction regulatory framework stewardship",
    ),
    v(
        10,
        FieldId::EconomyMonetary,
        None,
        false,
        "Private Credit-to-GDP Gap & Leverage",
        "credit boom leverage household debt corporate shadow banking",
    ),
    v(
        11,
        FieldId::EconomyMonetary,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Sovereign Debt Stress & Yield Spreads",
        "sovereign bond spread default fiscal deficit downgrade",
    ),
    v(
        12,
        FieldId::EconomyMonetary,
        None,
        false,
        "Banking Liquidity & Interbank Contagion",
        "bank interbank liquidity insolvency crunch depositor",
    ),
    v(
        13,
        FieldId::EconomyMonetary,
        Some(FieldId::EnergyMaterials),
        false,
        "Consumer Price Inflation & Wage-Price Spiral",
        "inflation cpi ppi stagflation hyperinflation deflation",
    ),
    v(
        14,
        FieldId::EconomyMonetary,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Currency Devaluation & Capital Flight",
        "currency devaluation fx forex exchange remittance",
    ),
    v(
        15,
        FieldId::EconomyMonetary,
        None,
        true,
        "Central-Bank Swap Lines & Lender of Last Resort",
        "swap fed ecb pboc boj rbi bis lender repo",
    ),
    v(
        16,
        FieldId::EconomyMonetary,
        None,
        true,
        "Policy Rate Tightening & Macroprudential Buffers",
        "interest tightening macroprudential monetary basel",
    ),
    v(
        17,
        FieldId::EconomyMonetary,
        Some(FieldId::EnergyMaterials),
        true,
        "Global Trade Volume & Supply-Chain Throughput",
        "container throughput inventory logistics manufacturing exports",
    ),
    v(
        18,
        FieldId::EconomyMonetary,
        None,
        false,
        "Asset Valuation Bubble & Margin Fragility",
        "bubble equities deleveraging selloff panic valuation",
    ),
    v(
        19,
        FieldId::EconomyMonetary,
        Some(FieldId::AiSpace),
        true,
        "Productive Capex, R&D & Total Factor Productivity",
        "capex productivity investment gdp recession growth",
    ),
    v(
        20,
        FieldId::EnergyMaterials,
        Some(FieldId::EconomyMonetary),
        false,
        "Crude Oil & Refined Fuel Supply Shock",
        "crude oil petroleum opec refinery diesel kerosene",
    ),
    v(
        21,
        FieldId::EnergyMaterials,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Natural Gas & LNG Bottleneck Stress",
        "gas lng terminal liquefaction pipeline methane",
    ),
    v(
        22,
        FieldId::EnergyMaterials,
        Some(FieldId::AiSpace),
        true,
        "Power Grid Reserve Margin & Frequency Stability",
        "grid transformer substation frequency dispatch megawatt voltage transmission interconnector",
    ),
    v(
        23,
        FieldId::EnergyMaterials,
        Some(FieldId::EconomyMonetary),
        true,
        "Strategic Petroleum & Fuel Reserve Release",
        "spr petroleum drawdown fuel iea",
    ),
    v(
        24,
        FieldId::EnergyMaterials,
        Some(FieldId::AiSpace),
        false,
        "Critical Minerals & Refining Concentration",
        "lithium copper cobalt neodymium gallium graphite refining ore",
    ),
    v(
        25,
        FieldId::EnergyMaterials,
        Some(FieldId::ClimateWaterFood),
        true,
        "Nuclear & Firm Baseload Generation Capacity",
        "nuclear reactor uranium baseload hydro hydroelectric hydropower geothermal electricity turbine renewable",
    ),
    v(
        26,
        FieldId::EnergyMaterials,
        Some(FieldId::EconomyMonetary),
        true,
        "Energy Demand Destruction & Fuel Substitution",
        "substitution conservation efficiency curtailment electrification",
    ),
    v(
        27,
        FieldId::EnergyMaterials,
        Some(FieldId::EconomyMonetary),
        false,
        "Industrial Energy Input Cost Shock",
        "petrochemical smelting blackout brownout kilowatt kwh mwh",
    ),
    v(
        28,
        FieldId::EnergyMaterials,
        Some(FieldId::ConflictCorridors),
        false,
        "Energy Pipeline & Fuel Transit Disruption",
        "midstream bottleneck upstream extraction",
    ),
    v(
        29,
        FieldId::EnergyMaterials,
        Some(FieldId::AiSpace),
        true,
        "Grid Storage, Fusion & Exergy Abundance",
        "fusion tokamak battery solar wind hvdc hydrogen exergy terawatt gigawatt",
    ),
    v(
        30,
        FieldId::ClimateWaterFood,
        None,
        false,
        "Global Temperature & Extreme-Weather Anomaly",
        "temperature anomaly heatwave nino nina flood cyclone wildfire",
    ),
    v(
        31,
        FieldId::ClimateWaterFood,
        Some(FieldId::EnergyMaterials),
        false,
        "Hydrological Drought & Aquifer Depletion",
        "drought aquifer depletion river basin reservoir watershed aridity",
    ),
    v(
        32,
        FieldId::ClimateWaterFood,
        Some(FieldId::EconomyMonetary),
        false,
        "Staple Grain Harvest & Yield Deficit",
        "wheat maize rice cereal harvest crop famine frost orchard soybean",
    ),
    v(
        33,
        FieldId::ClimateWaterFood,
        Some(FieldId::EnergyMaterials),
        false,
        "Nitrogen & Potash Fertilizer Supply Shock",
        "fertilizer ammonia urea potash phosphate agronomist",
    ),
    v(
        34,
        FieldId::ClimateWaterFood,
        Some(FieldId::InfoNarrativeLegitimacy),
        false,
        "Global Food Price & Caloric Affordability Stress",
        "food caloric undernourishment malnutrition hunger affordability",
    ),
    v(
        35,
        FieldId::ClimateWaterFood,
        Some(FieldId::EconomyMonetary),
        true,
        "Strategic Grain Buffer & Food Corridor Rerouting",
        "grain fao granary silo",
    ),
    v(
        36,
        FieldId::ClimateWaterFood,
        None,
        true,
        "Agricultural Irrigation & Crop Resilience Buffer",
        "irrigation desalination cultivar agronomy soil",
    ),
    v(
        37,
        FieldId::ClimateWaterFood,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Agricultural Export Restrictions & Food Hoarding",
        "hoarding agriculture agricultural quota staple",
    ),
    v(
        38,
        FieldId::ClimateWaterFood,
        Some(FieldId::EconomyMonetary),
        false,
        "Coastal & Biosphere Infrastructure Disruption",
        "hurricane storm glacier inundation coastal climate",
    ),
    v(
        39,
        FieldId::ClimateWaterFood,
        Some(FieldId::AiSpace),
        false,
        "Biosphere Tipping Points & Closed-Loop Ecology",
        "permafrost carbon emissions acidification biodiversity ecosystem biosphere",
    ),
    v(
        40,
        FieldId::AiSpace,
        Some(FieldId::EconomyMonetary),
        false,
        "Frontier AI Training Compute & Scaling (FLOPs)",
        "frontier ai agi superintelligence training flop llm neural",
    ),
    v(
        41,
        FieldId::AiSpace,
        Some(FieldId::EnergyMaterials),
        false,
        "GW-Scale Datacenter Power & Thermal Load",
        "datacenter cluster gpu tpu npu cooling pue",
    ),
    v(
        42,
        FieldId::AiSpace,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Leading-Edge EUV & Semiconductor Foundry Concentration",
        "euv duv lithography foundry semiconductor wafer fab hbm silicon nanometer",
    ),
    v(
        43,
        FieldId::AiSpace,
        Some(FieldId::ConflictCorridors),
        false,
        "Planetary Fiber & Orbital Satellite Comms Backbone",
        "fiber optical backbone constellation leo meo telemetry",
    ),
    v(
        44,
        FieldId::AiSpace,
        Some(FieldId::ConflictCorridors),
        false,
        "Autonomous Cyber & Critical-Infra Intrusion",
        "cyberattack ransomware scada intrusion malware exploit",
    ),
    v(
        45,
        FieldId::AiSpace,
        Some(FieldId::EnergyMaterials),
        false,
        "Space Weather, Geomagnetic & Orbital Debris Risk",
        "geomagnetic coronal flare cme magnetosphere debris kessler",
    ),
    v(
        46,
        FieldId::AiSpace,
        Some(FieldId::EnergyMaterials),
        true,
        "Compute & Orbital Redundancy / Load-Shedding",
        "failover diversification redundancy chiplet architecture quantum qubit cryptography photonic",
    ),
    v(
        47,
        FieldId::AiSpace,
        Some(FieldId::InfoNarrativeLegitimacy),
        true,
        "AI Alignment, Safety Verification & Circuit-Breakers",
        "alignment interpretability safeguards robotics cybernetic",
    ),
    v(
        48,
        FieldId::AiSpace,
        Some(FieldId::EconomyMonetary),
        false,
        "Algorithmic Flash-Cascade & Automated Escalation",
        "algorithmic flash automated autonomous compute inference microchip",
    ),
    v(
        49,
        FieldId::AiSpace,
        Some(FieldId::EnergyMaterials),
        true,
        "Reusable Orbital Launch (C_LEO) & Off-World Logistics",
        "reusable launch rocket payload spaceflight orbit orbital spacecraft satellite iss tiangong lunar cislunar mars propellant asteroid kardashev nasa cnsa isro esa jaxa roscosmos",
    ),
    v(
        50,
        FieldId::DemographicsBioHealth,
        Some(FieldId::EconomyMonetary),
        false,
        "Demographic Aging & Dependency-Ratio Burden",
        "aging population dependency pension geriatric",
    ),
    v(
        51,
        FieldId::DemographicsBioHealth,
        Some(FieldId::EconomyMonetary),
        false,
        "Fertility Decline & Labor-Force Contraction",
        "fertility tfr demographic natality reproduction",
    ),
    v(
        52,
        FieldId::DemographicsBioHealth,
        Some(FieldId::InfoNarrativeLegitimacy),
        false,
        "Youth Bulge & Unabsorbed Cohort Strain",
        "bulge cohort graduate demography workforce",
    ),
    v(
        53,
        FieldId::DemographicsBioHealth,
        Some(FieldId::EconomyMonetary),
        false,
        "Zoonotic & Pandemic Pathogen Emergence",
        "pandemic epidemic outbreak h5n1 avian flu pathogen virus mpox ebola dengue cholera malaria measles polio tuberculosis coronavirus influenza zoonotic fever mosquito",
    ),
    v(
        54,
        FieldId::DemographicsBioHealth,
        None,
        true,
        "Public Health & Hospital Surge Capacity",
        "hospital icu clinical clinic medicine healthcare nurse pediatric asthma sepsis patient pharmacy insulin sanitation maternal neonatal",
    ),
    v(
        55,
        FieldId::DemographicsBioHealth,
        None,
        true,
        "Vaccine, Antiviral & Quarantine Containment",
        "vaccine vaccination antiviral quarantine immunization who cdc fda ema nmpa paho",
    ),
    v(
        56,
        FieldId::DemographicsBioHealth,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Forced Migration & Cross-Border Displacement",
        "refugee displacement migration asylum",
    ),
    v(
        57,
        FieldId::DemographicsBioHealth,
        None,
        false,
        "Antimicrobial Resistance & Chronic Morbidity",
        "antimicrobial amr antibiotic morbidity mortality",
    ),
    v(
        58,
        FieldId::DemographicsBioHealth,
        Some(FieldId::AiSpace),
        true,
        "Epidemiological Surveillance & Biosecurity",
        "wastewater epidemiology biosecurity biosafety",
    ),
    v(
        59,
        FieldId::DemographicsBioHealth,
        Some(FieldId::AiSpace),
        true,
        "Genomics, Longevity & Synthetic Biology Resilience",
        "genomics crispr synbio mrna dna rna longevity biotech pharmaceutical",
    ),
    v(
        60,
        FieldId::ConflictCorridors,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Interstate Military Mobilization & Force Posture",
        "mobilization troop military naval warship battalion brigade infantry garrison",
    ),
    v(
        61,
        FieldId::ConflictCorridors,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Active Armed Conflict & Battle-Death Intensity",
        "war warfare conflict invasion artillery airstrike missile battle casualty",
    ),
    v(
        62,
        FieldId::ConflictCorridors,
        Some(FieldId::EnergyMaterials),
        false,
        "Strategic Corridor Interdiction & Maritime Blockade",
        "chokepoint strait blockade maritime corridor shipping tanker piracy",
    ),
    v(
        63,
        FieldId::ConflictCorridors,
        Some(FieldId::GeopoliticsStatecraft),
        true,
        "Nuclear & Strategic Deterrence Stability",
        "deterrence warhead icbm thermonuclear triad parity",
    ),
    v(
        64,
        FieldId::ConflictCorridors,
        Some(FieldId::GeopoliticsStatecraft),
        true,
        "Arms-Control & Crisis-Hotline Guardrails",
        "disarmament hotline deconfliction",
    ),
    v(
        65,
        FieldId::ConflictCorridors,
        Some(FieldId::EconomyMonetary),
        false,
        "Precision Munitions & Defense-Industrial Attrition",
        "munitions shells defense attrition hypersonic",
    ),
    v(
        66,
        FieldId::ConflictCorridors,
        Some(FieldId::InfoNarrativeLegitimacy),
        false,
        "Insurgency, Separatism & Internal Armed Violence",
        "insurgency rebel militia coup guerrilla siege",
    ),
    v(
        67,
        FieldId::ConflictCorridors,
        Some(FieldId::GeopoliticsStatecraft),
        true,
        "Ceasefire Mediation & Peacekeeping Interposition",
        "ceasefire truce armistice peacekeeping",
    ),
    v(
        68,
        FieldId::ConflictCorridors,
        Some(FieldId::AiSpace),
        false,
        "Asymmetric Drone Swarms & Anti-Access Denial",
        "drone uav swarm salvo asymmetric",
    ),
    v(
        69,
        FieldId::ConflictCorridors,
        Some(FieldId::AiSpace),
        false,
        "Orbital, Space-Domain & Subsea Corridor Denial",
        "asat antisatellite sabotage submarine jamming interdiction minefield denial frigate skirmish conscription gunfire",
    ),
    v(
        70,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Elite Overproduction & Intra-Elite Factionalism",
        "elite overproduction factionalism succession",
    ),
    v(
        71,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::GeopoliticsStatecraft),
        true,
        "Institutional Legitimacy & Civic Trust",
        "legitimacy civic cohesion trust distrust credibility",
    ),
    v(
        72,
        FieldId::InfoNarrativeLegitimacy,
        None,
        false,
        "Affective Polarization & Echo-Chamber Sorting",
        "polarization partisan radicalization sectarianism",
    ),
    v(
        73,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::GeopoliticsStatecraft),
        false,
        "Mass Protest & Civil-Unrest Mobilization",
        "protest demonstration riot walkout uprising unrest revolution rally boycott dissent dissident",
    ),
    v(
        74,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::AiSpace),
        false,
        "Coordinated Disinformation & Synthetic Media Flood",
        "disinformation misinformation propaganda deepfake botnet narrative troll rumor media viral",
    ),
    v(
        75,
        FieldId::InfoNarrativeLegitimacy,
        None,
        false,
        "Censorship, BGP/DNS Outages & Epistemic Fracture",
        "censorship bgp dns internet telecom crackdown epistemic firewall surveillance",
    ),
    v(
        76,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::GeopoliticsStatecraft),
        true,
        "Constitutional Checks & Electoral Legitimacy",
        "constitutional election referendum ballot voter electoral recount polling",
    ),
    v(
        77,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::AiSpace),
        true,
        "Independent Verification & Epistemic Transparency",
        "audit transparency press provenance journalist reporter newspaper broadcaster whistleblower factcheck editorial graft scandal",
    ),
    v(
        78,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::EconomyMonetary),
        false,
        "Popular Fiscal Grievance & Living-Standard Squeeze",
        "austerity grievance inequality hardship",
    ),
    v(
        79,
        FieldId::InfoNarrativeLegitimacy,
        Some(FieldId::AiSpace),
        true,
        "Open Science, Archival Memory & Collective Intelligence",
        "replication archival scientific consensus",
    ),
];

pub const CANONICAL_EDGES: &[CausalEdgeSpec] = &[
    e(
        0,
        1,
        -1,
        1,
        9200,
        "Strong alliance cohesion deters sudden diplomatic rupture",
    ),
    e(
        0,
        4,
        -1,
        1,
        9800,
        "Treaty commitments raise cost of territorial annexation",
    ),
    e(
        0,
        60,
        -1,
        1,
        8800,
        "Credible collective security lowers opportunistic mobilization",
    ),
    e(
        0,
        63,
        1,
        2,
        8600,
        "Extended treaty umbrellas reinforce strategic deterrence stability",
    ),
    e(
        0,
        7,
        1,
        2,
        7400,
        "Durable treaty frameworks anchor multilateral arbitration",
    ),
    e(
        1,
        0,
        -1,
        1,
        9400,
        "Great-power diplomatic crises test and fracture alliance cohesion",
    ),
    e(
        1,
        2,
        1,
        0,
        11800,
        "Great-power diplomatic rupture triggers sanctions and export controls",
    ),
    e(
        1,
        5,
        1,
        1,
        10200,
        "Diplomatic breakdown accelerates trade bloc fragmentation",
    ),
    e(
        1,
        8,
        1,
        1,
        9600,
        "Great-power standoff intensifies regional sphere competition",
    ),
    e(
        1,
        60,
        1,
        0,
        11400,
        "Diplomatic rupture drives interstate military mobilization (COW)",
    ),
    e(
        1,
        64,
        -1,
        0,
        10600,
        "Envoy recall erodes arms-control and crisis-hotline guardrails",
    ),
    e(
        1,
        9,
        -1,
        2,
        8400,
        "Diplomatic breakdown stalls maritime and orbital commons treaties",
    ),
    e(
        2,
        5,
        1,
        1,
        10400,
        "Sanctions regimes fragment trade blocs and clearing networks",
    ),
    e(
        2,
        14,
        1,
        0,
        10800,
        "Financial sanctions trigger FX reserve drain and currency devaluation",
    ),
    e(
        2,
        17,
        -1,
        1,
        9600,
        "Export controls and sanctions compress global trade throughput",
    ),
    e(
        2,
        20,
        1,
        0,
        10600,
        "Energy embargoes tighten crude oil and refined fuel supply",
    ),
    e(
        2,
        21,
        1,
        0,
        11200,
        "Pipeline and LNG sanctions trigger natural gas bottleneck stress",
    ),
    e(
        2,
        24,
        1,
        1,
        10000,
        "Mineral export controls exacerbate critical refining concentration",
    ),
    e(
        2,
        42,
        1,
        1,
        11400,
        "Lithography export controls intensify leading-edge foundry bottlenecks",
    ),
    e(
        2,
        33,
        1,
        1,
        9400,
        "Potash and ammonia sanctions tighten global fertilizer supply",
    ),
    e(
        3,
        1,
        -1,
        0,
        10800,
        "Diplomatic backchannels absorb crises before formal rupture",
    ),
    e(
        3,
        60,
        -1,
        0,
        10200,
        "Summit mediation halts military force buildup",
    ),
    e(
        3,
        61,
        -1,
        0,
        9600,
        "Track-II off-ramps shorten active armed conflict intensity",
    ),
    e(
        3,
        67,
        1,
        0,
        11000,
        "Diplomatic mediation directly enables ceasefire agreements",
    ),
    e(
        3,
        64,
        1,
        1,
        9000,
        "Sustained talks restore crisis-hotline and arms-control guardrails",
    ),
    e(
        4,
        1,
        1,
        0,
        11000,
        "Territorial annexation claims precipitate diplomatic rupture",
    ),
    e(
        4,
        60,
        1,
        0,
        12400,
        "Border and sovereignty disputes drive military mobilization (COW)",
    ),
    e(
        4,
        61,
        1,
        0,
        11800,
        "Territorial escalation triggers interstate armed conflict",
    ),
    e(
        4,
        56,
        1,
        1,
        9200,
        "Border instability generates cross-border displacement",
    ),
    e(
        5,
        13,
        1,
        1,
        8800,
        "Tariff barriers pass through into consumer price inflation",
    ),
    e(
        5,
        17,
        -1,
        1,
        11200,
        "Trade bloc fragmentation contracts supply-chain throughput",
    ),
    e(
        5,
        19,
        -1,
        2,
        8600,
        "Protectionism slows cross-border R&D and productivity diffusion",
    ),
    e(
        5,
        37,
        1,
        1,
        9400,
        "Trade protectionism normalizes agricultural export bans",
    ),
    e(
        5,
        24,
        1,
        1,
        8600,
        "Bloc decoupling raises critical mineral processing concentration",
    ),
    e(
        6,
        11,
        -1,
        2,
        9800,
        "Strong tax administration and fiscal solvency reduce sovereign default risk",
    ),
    e(
        6,
        54,
        1,
        2,
        9000,
        "Administrative state capacity funds public health surge infrastructure",
    ),
    e(
        6,
        66,
        -1,
        2,
        10600,
        "Effective state capacity deters insurgency and internal breakdown (Seshat)",
    ),
    e(
        6,
        71,
        1,
        2,
        10400,
        "Competent public administration sustains civic trust and legitimacy",
    ),
    e(
        6,
        36,
        1,
        2,
        7800,
        "State infrastructure capacity sustains irrigation and water works",
    ),
    e(
        7,
        3,
        1,
        1,
        8800,
        "Multilateral venues keep diplomatic backchannels open during crises",
    ),
    e(
        7,
        5,
        -1,
        1,
        9600,
        "Multilateral arbitration dampens retaliatory tariff spirals",
    ),
    e(
        7,
        4,
        -1,
        2,
        8200,
        "International law adjudication lowers territorial escalation",
    ),
    e(
        7,
        9,
        1,
        2,
        9600,
        "Multilateral bodies anchor global maritime and orbital commons",
    ),
    e(
        7,
        15,
        1,
        2,
        8600,
        "Multilateral BIS/IMF cooperation anchors cross-border swap networks",
    ),
    e(
        7,
        37,
        -1,
        1,
        8800,
        "WTO/FAO frameworks discourage food export hoarding",
    ),
    e(
        7,
        17,
        1,
        1,
        8400,
        "Predictable trade arbitration supports global supply throughput",
    ),
    e(
        8,
        4,
        1,
        1,
        9200,
        "Sphere-of-influence rivalry fuels regional territorial disputes",
    ),
    e(
        8,
        60,
        1,
        1,
        9400,
        "Bloc competition elevates forward military posture",
    ),
    e(
        8,
        66,
        1,
        1,
        9800,
        "External patron rivalry sustains proxy insurgencies (UCDP)",
    ),
    e(
        8,
        74,
        1,
        1,
        8600,
        "Geopolitical rivalry drives cross-border disinformation campaigns",
    ),
    e(
        9,
        45,
        -1,
        2,
        9400,
        "Orbital traffic and debris treaties limit Kessler cascade risk",
    ),
    e(
        9,
        69,
        -1,
        2,
        9600,
        "Space and subsea commons treaties deter ASAT and cable sabotage",
    ),
    e(
        9,
        49,
        1,
        2,
        8200,
        "Clear orbital licensing regimes accelerate commercial space logistics",
    ),
    e(
        9,
        62,
        -1,
        2,
        8400,
        "Maritime commons law lowers strategic strait interdiction",
    ),
    e(
        10,
        12,
        1,
        1,
        12600,
        "Excess private credit-to-GDP predicts systemic banking crises (JST R.6)",
    ),
    e(
        10,
        18,
        1,
        1,
        11800,
        "Leverage booms inflate asset valuation bubbles and margin fragility",
    ),
    e(
        10,
        11,
        1,
        2,
        9200,
        "Private debt overhang migrates onto sovereign balance sheets",
    ),
    e(
        10,
        13,
        1,
        1,
        8200,
        "Rapid credit expansion overheats aggregate demand and CPI",
    ),
    e(
        11,
        12,
        1,
        0,
        11400,
        "Sovereign bond spread blowouts impair domestic bank collateral (doom loop)",
    ),
    e(
        11,
        14,
        1,
        0,
        11200,
        "Fiscal default risk accelerates capital flight and currency depreciation",
    ),
    e(
        11,
        6,
        -1,
        2,
        9800,
        "Sovereign debt distress erodes state administrative capacity",
    ),
    e(
        11,
        54,
        -1,
        2,
        8600,
        "Fiscal crises force austerity cuts to public hospital capacity",
    ),
    e(
        11,
        66,
        1,
        2,
        9200,
        "Sovereign fiscal collapse elevates internal insurgency and coup hazard",
    ),
    e(
        11,
        78,
        1,
        1,
        10800,
        "Sovereign debt austerity intensifies popular fiscal grievance",
    ),
    e(
        12,
        15,
        1,
        0,
        11800,
        "Interbank freezes trigger emergency central-bank swap activation",
    ),
    e(
        12,
        17,
        -1,
        0,
        11200,
        "Interbank liquidity freeze chokes trade finance and supply chains",
    ),
    e(
        12,
        18,
        1,
        0,
        11600,
        "Banking contagion triggers forced equity deleveraging",
    ),
    e(
        12,
        19,
        -1,
        1,
        12000,
        "Credit crunch collapses productive capex and GDP growth (JST R.6)",
    ),
    e(
        12,
        11,
        1,
        1,
        10400,
        "Bank bailouts expand sovereign fiscal deficits",
    ),
    e(
        12,
        78,
        1,
        1,
        10200,
        "Banking crises drive unemployment and living-standard squeeze",
    ),
    e(
        13,
        14,
        1,
        1,
        9800,
        "Persistent inflation erodes real exchange rates and FX reserves",
    ),
    e(
        13,
        16,
        1,
        0,
        11200,
        "CPI inflation triggers central-bank policy rate tightening",
    ),
    e(
        13,
        34,
        1,
        0,
        9600,
        "Broad inflation compounds household caloric affordability stress",
    ),
    e(
        13,
        78,
        1,
        0,
        11800,
        "Consumer price erosion directly drives living-standard grievance",
    ),
    e(
        13,
        71,
        -1,
        1,
        8800,
        "Prolonged purchasing-power loss erodes institutional trust",
    ),
    e(
        14,
        13,
        1,
        0,
        11200,
        "Currency devaluation imports immediate CPI and fuel inflation",
    ),
    e(
        14,
        11,
        1,
        0,
        10600,
        "FX depreciation raises foreign-denominated sovereign debt burden",
    ),
    e(
        14,
        34,
        1,
        0,
        9800,
        "Devaluation spikes local staple food import prices",
    ),
    e(
        14,
        21,
        1,
        1,
        7800,
        "FX reserve drain impairs LNG and fuel import financing",
    ),
    e(
        15,
        12,
        -1,
        0,
        12400,
        "Central-bank swap lines arrest interbank liquidity freezes",
    ),
    e(
        15,
        14,
        -1,
        0,
        10600,
        "Cross-currency liquidity facilities stabilize FX reserve drains",
    ),
    e(
        15,
        18,
        -1,
        0,
        9800,
        "Lender-of-last-resort backstops halt disorderly margin cascades",
    ),
    e(
        15,
        17,
        1,
        1,
        8400,
        "Multi-currency swap lines keep trade finance flowing",
    ),
    e(
        16,
        10,
        -1,
        1,
        10600,
        "Macroprudential capital ratios curb private leverage booms",
    ),
    e(
        16,
        13,
        -1,
        1,
        10800,
        "Policy rate tightening anchors inflation expectations",
    ),
    e(
        16,
        18,
        -1,
        1,
        9600,
        "Higher real rates deflate speculative valuation bubbles",
    ),
    e(
        16,
        11,
        1,
        1,
        8200,
        "Rapid rate hikes increase sovereign debt service spreads",
    ),
    e(
        16,
        19,
        -1,
        1,
        7400,
        "Tighter monetary conditions temporarily slow capital expenditure",
    ),
    e(
        17,
        13,
        -1,
        1,
        9400,
        "High supply-chain throughput relieves goods inflation",
    ),
    e(
        17,
        19,
        1,
        1,
        10200,
        "Global trade volume raises industrial specialization and TFP",
    ),
    e(
        17,
        35,
        1,
        1,
        8800,
        "Unblocked maritime trade allows rapid staple grain rerouting",
    ),
    e(
        17,
        42,
        -1,
        1,
        8200,
        "Open semiconductor supply chains ease foundry bottlenecks",
    ),
    e(
        18,
        12,
        1,
        0,
        11200,
        "Margin-call asset crashes trigger banking insolvency cascades (1929/2008)",
    ),
    e(
        18,
        19,
        -1,
        1,
        9800,
        "Equity panics freeze venture and industrial capital formation",
    ),
    e(
        18,
        48,
        1,
        0,
        9200,
        "Asset volatility amplifies algorithmic flash-cascade feedback",
    ),
    e(
        19,
        11,
        -1,
        2,
        10200,
        "Sustained GDP/TFP growth lowers sovereign debt-to-GDP ratios",
    ),
    e(
        19,
        29,
        1,
        2,
        10800,
        "Industrial capex scales grid storage, renewables, and fusion",
    ),
    e(
        19,
        40,
        1,
        2,
        10600,
        "Frontier R&D capex finances exponential AI training compute",
    ),
    e(
        19,
        49,
        1,
        2,
        11200,
        "Aerospace capex drives reusable launch learning curves (C_LEO)",
    ),
    e(
        19,
        52,
        -1,
        2,
        9400,
        "Productive investment and employment absorb growing youth cohorts",
    ),
    e(
        19,
        59,
        1,
        2,
        9800,
        "Biotech R&D investment advances genomics and longevity medicine",
    ),
    e(
        19,
        78,
        -1,
        2,
        9600,
        "Productivity growth lifts real wages and eases fiscal grievance",
    ),
    e(
        19,
        6,
        1,
        2,
        8600,
        "Expanding tax base reinforces state administrative solvency",
    ),
    e(
        20,
        0,
        -1,
        1,
        8200,
        "Acute crude oil shocks strain energy-importing treaty alliances",
    ),
    e(
        20,
        13,
        1,
        0,
        12200,
        "Crude oil supply shocks rapidly pass into headline CPI (1973/1979)",
    ),
    e(
        20,
        27,
        1,
        0,
        11400,
        "Refined fuel shortages drive industrial energy input cost spikes",
    ),
    e(
        20,
        17,
        -1,
        0,
        9800,
        "Bunker and aviation fuel shocks slow global freight throughput",
    ),
    e(
        20,
        33,
        1,
        1,
        8800,
        "Hydrocarbon shocks raise agricultural fuel and input costs",
    ),
    e(
        20,
        26,
        1,
        1,
        9600,
        "High oil prices induce demand destruction and fuel substitution",
    ),
    e(
        20,
        23,
        1,
        0,
        10200,
        "Severe oil disruptions trigger coordinated strategic reserve releases",
    ),
    e(
        21,
        8,
        1,
        1,
        9200,
        "Pipeline and LNG leverage intensifies geopolitical sphere rivalry",
    ),
    e(
        21,
        27,
        1,
        0,
        11800,
        "LNG and pipeline shortfalls force petrochemical and smelting curtailment",
    ),
    e(
        21,
        33,
        1,
        0,
        12000,
        "Natural gas is primary feedstock for Haber-Bosch ammonia fertilizer",
    ),
    e(
        21,
        22,
        -1,
        0,
        9800,
        "Gas peaking shortages compress power grid reserve margins",
    ),
    e(
        21,
        13,
        1,
        0,
        10400,
        "Heating and electricity gas spikes lift consumer inflation (2022)",
    ),
    e(
        21,
        26,
        1,
        1,
        9200,
        "Gas scarcity accelerates industrial conservation and fuel switching",
    ),
    e(
        22,
        27,
        -1,
        0,
        11200,
        "Adequate grid reserve margins prevent industrial blackouts",
    ),
    e(
        22,
        41,
        -1,
        1,
        8600,
        "High reserve margin absorbs GW-scale datacenter load growth safely",
    ),
    e(
        22,
        54,
        1,
        0,
        8400,
        "Stable firm electricity keeps hospitals and cold-chains operational",
    ),
    e(
        22,
        43,
        1,
        0,
        7800,
        "Reliable grid power sustains telecom backbones and landing stations",
    ),
    e(
        23,
        20,
        -1,
        0,
        10800,
        "Strategic reserve releases dampen acute crude oil price spikes",
    ),
    e(
        23,
        28,
        -1,
        0,
        8400,
        "Emergency fuel stocks cushion temporary midstream transit outages",
    ),
    e(
        24,
        2,
        1,
        1,
        9000,
        "Critical mineral concentration invites export-control weaponization",
    ),
    e(
        24,
        29,
        -1,
        2,
        9800,
        "Lithium, copper, and rare-earth bottlenecks slow grid storage buildout",
    ),
    e(
        24,
        42,
        1,
        1,
        9200,
        "Gallium, germanium, and silicon concentration threatens chip fabs",
    ),
    e(
        24,
        65,
        1,
        1,
        8600,
        "Critical mineral refining chokepoints constrain munitions production",
    ),
    e(
        24,
        27,
        1,
        1,
        8400,
        "Mineral refining bottlenecks raise industrial input costs",
    ),
    e(
        25,
        22,
        1,
        2,
        11800,
        "Nuclear, hydro, and geothermal baseload raises grid frequency stability",
    ),
    e(
        25,
        21,
        -1,
        2,
        9600,
        "Firm non-gas baseload reduces dependence on LNG imports",
    ),
    e(
        25,
        39,
        -1,
        3,
        10400,
        "Low-carbon firm baseload reduces secular carbon emissions",
    ),
    e(
        25,
        41,
        -1,
        2,
        9200,
        "Dedicated firm baseload relieves datacenter grid congestion",
    ),
    e(
        26,
        20,
        -1,
        1,
        9800,
        "Demand destruction and efficiency rebalance tight crude markets",
    ),
    e(
        26,
        21,
        -1,
        1,
        9600,
        "Fuel substitution eases natural gas storage deficits",
    ),
    e(
        26,
        22,
        1,
        1,
        9000,
        "Peak efficiency lowers load strain on grid reserve margins",
    ),
    e(
        27,
        13,
        1,
        0,
        10800,
        "Industrial power and smelting shocks pass through to goods CPI",
    ),
    e(
        27,
        17,
        -1,
        1,
        10200,
        "Factory curtailment contracts global manufacturing throughput",
    ),
    e(
        27,
        19,
        -1,
        1,
        9600,
        "Persistent energy cost shocks depress productive industrial capex",
    ),
    e(
        27,
        78,
        1,
        1,
        9400,
        "Utility bill shocks and layoffs fuel popular fiscal grievance",
    ),
    e(
        28,
        20,
        1,
        0,
        11600,
        "Pipeline and midstream outages immediately tighten crude oil supply",
    ),
    e(
        28,
        21,
        1,
        0,
        12000,
        "Gas transit disruptions cause acute LNG/pipeline bottlenecks",
    ),
    e(
        28,
        27,
        1,
        0,
        9800,
        "Fuel transit bottlenecks raise downstream industrial energy costs",
    ),
    e(
        29,
        22,
        1,
        2,
        11200,
        "Grid-scale storage and HVDC expand dispatchable reserve margin",
    ),
    e(
        29,
        27,
        -1,
        2,
        10800,
        "Exergy abundance compresses industrial electricity costs",
    ),
    e(
        29,
        39,
        -1,
        3,
        11600,
        "Clean solar, storage, and fusion bend secular carbon trajectory",
    ),
    e(
        29,
        49,
        1,
        3,
        9800,
        "Abundant low-cost exergy powers propellant synthesis and spaceflight",
    ),
    e(
        29,
        19,
        1,
        3,
        10400,
        "Declining energy cost per unit output lifts long-run TFP (Kardashev)",
    ),
    e(
        29,
        36,
        1,
        2,
        9200,
        "Cheap firm power enables large-scale desalination and irrigation",
    ),
    e(
        30,
        31,
        1,
        1,
        11800,
        "Temperature anomalies intensify hydrological drought and evaporation",
    ),
    e(
        30,
        32,
        1,
        1,
        11400,
        "Extreme heatwaves and floods depress staple cereal yields (OWID)",
    ),
    e(
        30,
        38,
        1,
        1,
        11600,
        "Warming amplifies coastal storm surge and extreme weather damage",
    ),
    e(
        30,
        39,
        1,
        3,
        11200,
        "Sustained warming pushes permafrost and ocean ecosystems toward tipping",
    ),
    e(
        30,
        22,
        -1,
        0,
        9200,
        "Extreme heatwaves spike peak cooling load and erode grid margins",
    ),
    e(
        30,
        53,
        1,
        2,
        8600,
        "Warming expands vector-borne and zoonotic pathogen range",
    ),
    e(
        31,
        32,
        1,
        1,
        12400,
        "Aquifer depletion and drought directly cause staple harvest failure",
    ),
    e(
        31,
        25,
        -1,
        1,
        8800,
        "River basin drought curtails hydropower and thermal reactor cooling",
    ),
    e(
        31,
        38,
        1,
        1,
        9000,
        "Low river levels disrupt inland waterway and canal transport",
    ),
    e(
        31,
        56,
        1,
        2,
        9400,
        "Multi-year hydrological collapse drives climate displacement",
    ),
    e(
        31,
        66,
        1,
        2,
        8200,
        "Water scarcity exacerbates pastoral and internal resource insurgency",
    ),
    e(
        32,
        34,
        1,
        0,
        12600,
        "Staple wheat, rice, and maize deficits spike global food prices",
    ),
    e(
        32,
        37,
        1,
        0,
        11200,
        "Harvest failures trigger protective grain export bans and hoarding",
    ),
    e(
        32,
        56,
        1,
        1,
        9600,
        "Acute famine risk accelerates cross-border humanitarian displacement",
    ),
    e(
        32,
        57,
        1,
        1,
        8800,
        "Severe undernourishment raises chronic morbidity and child mortality",
    ),
    e(
        33,
        32,
        1,
        1,
        11600,
        "Nitrogen and potash shortages directly depress next-season cereal yield",
    ),
    e(
        33,
        34,
        1,
        1,
        10200,
        "Fertilizer input spikes pass rapidly into food price indices",
    ),
    e(
        34,
        13,
        1,
        0,
        10000,
        "Food price shocks drive headline CPI in developing and emerging economies",
    ),
    e(
        34,
        78,
        1,
        0,
        11600,
        "Caloric affordability squeeze triggers acute living-standard grievance",
    ),
    e(
        34,
        73,
        1,
        0,
        11200,
        "Sudden staple food inflation precipitates mass protest and unrest (2011)",
    ),
    e(
        34,
        66,
        1,
        1,
        9200,
        "Prolonged food stress fuels insurgency recruitment and civil unrest",
    ),
    e(
        34,
        57,
        1,
        1,
        9600,
        "Malnutrition increases susceptibility to infectious and chronic morbidity",
    ),
    e(
        35,
        34,
        -1,
        0,
        11200,
        "Strategic grain reserves dampen acute caloric price spikes",
    ),
    e(
        35,
        37,
        -1,
        1,
        8800,
        "Transparent FAO buffer stocks reduce panic export hoarding",
    ),
    e(
        35,
        56,
        -1,
        1,
        8400,
        "Emergency food stocks mitigate famine-driven displacement",
    ),
    e(
        36,
        31,
        -1,
        2,
        10400,
        "Efficient irrigation and desalination cushion hydrological drought",
    ),
    e(
        36,
        32,
        -1,
        2,
        11200,
        "Drought-tolerant cultivars and agronomy stabilize staple yields",
    ),
    e(
        36,
        35,
        1,
        2,
        8600,
        "Cold storage and resilience reduce post-harvest grain losses",
    ),
    e(
        37,
        34,
        1,
        0,
        11800,
        "Grain export bans amplify global food price spikes (2008/2022)",
    ),
    e(
        37,
        5,
        1,
        1,
        8800,
        "Agricultural hoarding escalates broader bilateral trade restrictions",
    ),
    e(
        37,
        1,
        1,
        1,
        7800,
        "Food export cutoffs strain bilateral diplomatic relations",
    ),
    e(
        38,
        17,
        -1,
        0,
        10400,
        "Coastal storm surge and flooding disrupt port and supply throughput",
    ),
    e(
        38,
        22,
        -1,
        0,
        9200,
        "Cyclones and wildfires damage power transmission lines and substations",
    ),
    e(
        38,
        11,
        1,
        2,
        8200,
        "Repeated climate disasters expand fiscal reconstruction deficits",
    ),
    e(
        39,
        30,
        1,
        3,
        11800,
        "Permafrost methane and biosphere feedback amplify warming trajectory",
    ),
    e(
        39,
        32,
        1,
        3,
        10200,
        "Ecosystem and pollinator collapse erodes secular agricultural yield",
    ),
    e(
        39,
        53,
        1,
        2,
        8400,
        "Habitat fragmentation raises zoonotic spillover frequency",
    ),
    e(
        40,
        41,
        1,
        1,
        12200,
        "Exponential AI training FLOPs drive GW-scale datacenter power surge (Epoch)",
    ),
    e(
        40,
        42,
        1,
        1,
        11000,
        "Frontier model scaling intensifies leading-edge EUV and HBM demand",
    ),
    e(
        40,
        48,
        1,
        1,
        10200,
        "Higher autonomous capability increases decision-compression risk",
    ),
    e(
        40,
        19,
        1,
        2,
        10600,
        "Frontier AI diffusion lifts R&D efficiency and total factor productivity",
    ),
    e(
        40,
        49,
        1,
        2,
        9200,
        "AI guidance, materials design, and robotics accelerate spaceflight",
    ),
    e(
        40,
        59,
        1,
        2,
        10800,
        "AI protein folding and genomics accelerate biomedical therapeutics",
    ),
    e(
        40,
        74,
        1,
        0,
        10400,
        "Generative frontier models lower marginal cost of synthetic disinformation",
    ),
    e(
        40,
        44,
        1,
        1,
        9600,
        "Autonomous agent capabilities lower barrier to automated cyber exploits",
    ),
    e(
        41,
        22,
        -1,
        1,
        10800,
        "Concentrated GW datacenter load compresses regional grid reserve margins",
    ),
    e(
        41,
        25,
        1,
        2,
        9600,
        "Hyperscale power demand catalyzes nuclear and firm baseload builds",
    ),
    e(
        41,
        29,
        1,
        2,
        9400,
        "AI energy demand accelerates grid storage and fusion investment",
    ),
    e(
        41,
        27,
        1,
        1,
        8600,
        "Datacenter load competition tightens industrial electricity tariffs",
    ),
    e(
        42,
        40,
        -1,
        1,
        10400,
        "EUV/foundry bottlenecks cap frontier AI compute deployment",
    ),
    e(
        42,
        17,
        -1,
        1,
        10800,
        "Semiconductor foundry disruptions ripple across global manufacturing",
    ),
    e(
        42,
        65,
        1,
        1,
        8600,
        "Leading-edge chip scarcity bottlenecks precision defense electronics",
    ),
    e(
        42,
        1,
        1,
        1,
        8400,
        "Extreme foundry concentration heightens strategic diplomatic tension",
    ),
    e(
        43,
        17,
        1,
        0,
        9600,
        "Reliable subsea fiber and LEO constellations anchor global trade logistics",
    ),
    e(
        43,
        75,
        -1,
        0,
        10200,
        "Redundant orbital satellite comms circumvent terrestrial internet blackouts",
    ),
    e(
        43,
        12,
        -1,
        0,
        8200,
        "Continuous optical settlement telemetry prevents payment freezes",
    ),
    e(
        44,
        22,
        -1,
        0,
        10400,
        "SCADA cyber intrusions degrade power grid stability and substations",
    ),
    e(
        44,
        12,
        1,
        0,
        10000,
        "Ransomware against clearing banks triggers interbank liquidity stress",
    ),
    e(
        44,
        75,
        1,
        0,
        10600,
        "Critical cyberattacks cause telecom and BGP/DNS infrastructure outages",
    ),
    e(
        44,
        60,
        1,
        0,
        8800,
        "State-backed critical-infra intrusions escalate military posture",
    ),
    e(
        45,
        22,
        -1,
        0,
        10600,
        "Severe geomagnetic CME storms induce GIC surges in HV transformers",
    ),
    e(
        45,
        43,
        -1,
        0,
        11400,
        "Solar storms and Kessler debris degrade orbital satellite constellations",
    ),
    e(
        45,
        49,
        -1,
        1,
        10800,
        "Orbital debris cascades threaten LEO launch windows and space stations",
    ),
    e(
        46,
        41,
        -1,
        1,
        9800,
        "Grid-aware load shedding cushions datacenter peak power shocks",
    ),
    e(
        46,
        42,
        -1,
        2,
        10400,
        "Multi-region fab diversification reduces single-node foundry fragility",
    ),
    e(
        46,
        43,
        1,
        1,
        9600,
        "Multi-orbit and subsea path redundancy strengthens global comms",
    ),
    e(
        46,
        44,
        -1,
        1,
        9400,
        "Air-gapped failover architecture limits critical-infra ransomware blast",
    ),
    e(
        47,
        48,
        -1,
        1,
        11400,
        "Safety verification and circuit-breakers arrest algorithmic flash cascades",
    ),
    e(
        47,
        44,
        -1,
        1,
        9400,
        "Alignment safeguards and red-teaming curb autonomous exploit misuse",
    ),
    e(
        47,
        74,
        -1,
        1,
        8600,
        "Provenance safeguards reduce unchecked synthetic disinformation floods",
    ),
    e(
        47,
        58,
        1,
        1,
        9000,
        "AI bio-guardrails strengthen dual-use biosafety screening",
    ),
    e(
        48,
        18,
        1,
        0,
        11000,
        "Algorithmic trading feedback loops trigger intraday flash crashes",
    ),
    e(
        48,
        60,
        1,
        0,
        9800,
        "Automated decision compression increases crisis miscalculation risk",
    ),
    e(
        48,
        68,
        1,
        0,
        9200,
        "Autonomous swarm escalation outpaces human-in-the-loop deconfliction",
    ),
    e(
        49,
        43,
        1,
        2,
        11600,
        "Low C_LEO launch costs enable dense global LEO satellite backbones",
    ),
    e(
        49,
        46,
        1,
        2,
        9800,
        "Rapid reusable launch cadence enables fast orbital asset replenishment",
    ),
    e(
        49,
        19,
        1,
        3,
        10400,
        "Sub-$100/kg orbital logistics unlocks cislunar and off-world industry",
    ),
    e(
        49,
        24,
        -1,
        3,
        8600,
        "Secular off-world/asteroid extraction relieves terrestrial mineral limits",
    ),
    e(
        49,
        39,
        -1,
        3,
        9000,
        "Space Earth-observation and off-world industry relieve biosphere load",
    ),
    e(
        49,
        79,
        1,
        2,
        8400,
        "Orbital observatories and planetary telemetry expand open science",
    ),
    e(
        50,
        11,
        1,
        3,
        10800,
        "Aging dependency ratios drive structural pension and healthcare deficits",
    ),
    e(
        50,
        19,
        -1,
        3,
        9600,
        "Rapid population aging slows aggregate labor-force productivity growth",
    ),
    e(
        50,
        51,
        1,
        3,
        8800,
        "Aging age-structure shrinks reproductive cohorts over decades",
    ),
    e(
        50,
        54,
        -1,
        2,
        9200,
        "Rising geriatric morbidity strains hospital and ICU surge margins",
    ),
    e(
        51,
        50,
        1,
        3,
        12200,
        "Sustained sub-replacement fertility directly drives aging ratios (OWID)",
    ),
    e(
        51,
        52,
        -1,
        3,
        11000,
        "Secular fertility decline gradually unwinds demographic youth bulges",
    ),
    e(
        51,
        19,
        -1,
        3,
        10400,
        "Shrinking working-age cohorts constrain long-run economic growth",
    ),
    e(
        51,
        13,
        1,
        2,
        8200,
        "Structural labor shortages create persistent wage-push inflation",
    ),
    e(
        52,
        70,
        1,
        2,
        10200,
        "Unabsorbed graduate cohorts feed elite overproduction (Turchin)",
    ),
    e(
        52,
        73,
        1,
        2,
        10800,
        "Youth bulges with weak employment correlate with mass unrest",
    ),
    e(
        52,
        66,
        1,
        2,
        9600,
        "Large unabsorbed youth cohorts lower insurgency recruitment costs",
    ),
    e(
        52,
        56,
        1,
        2,
        8800,
        "Demographic cohort pressure amplifies cross-border migration flows",
    ),
    e(
        53,
        54,
        -1,
        0,
        12200,
        "Pandemic surges rapidly saturate hospital and ICU surge capacity",
    ),
    e(
        53,
        17,
        -1,
        0,
        11600,
        "Pandemic lockdowns and absenteeism disrupt global supply chains (2020)",
    ),
    e(
        53,
        12,
        1,
        0,
        9200,
        "Sudden pandemic economic halts trigger corporate liquidity crunches",
    ),
    e(
        53,
        11,
        1,
        1,
        10200,
        "Emergency pandemic fiscal rescue expands sovereign debt",
    ),
    e(
        53,
        72,
        1,
        1,
        8800,
        "Prolonged public-health emergencies deepen affective polarization",
    ),
    e(
        53,
        74,
        1,
        0,
        8600,
        "Novel outbreaks attract waves of health disinformation",
    ),
    e(
        54,
        53,
        -1,
        0,
        9600,
        "Robust clinical triage capacity limits epidemic amplification",
    ),
    e(
        54,
        57,
        -1,
        1,
        10400,
        "Adequate medical infrastructure lowers chronic and AMR mortality",
    ),
    e(
        54,
        71,
        1,
        1,
        8800,
        "Reliable healthcare delivery reinforces institutional civic trust",
    ),
    e(
        55,
        53,
        -1,
        0,
        12600,
        "Rapid vaccines, antivirals, and containment break transmission chains",
    ),
    e(
        55,
        54,
        1,
        0,
        10400,
        "Immunization prevents hospital and ICU saturation during outbreaks",
    ),
    e(
        55,
        17,
        1,
        1,
        8800,
        "Effective outbreak containment restores global trade and mobility",
    ),
    e(
        56,
        4,
        1,
        1,
        8400,
        "Large sudden displacement waves strain border governance",
    ),
    e(
        56,
        72,
        1,
        1,
        9200,
        "Unmanaged migration surges are mobilized into affective polarization",
    ),
    e(
        56,
        54,
        -1,
        1,
        8600,
        "Acute refugee inflows strain local clinical and sanitation capacity",
    ),
    e(
        57,
        54,
        -1,
        2,
        9600,
        "Antimicrobial resistance raises length-of-stay and clinical burden",
    ),
    e(
        57,
        19,
        -1,
        2,
        8800,
        "Rising chronic morbidity reduces healthy working-age labor participation",
    ),
    e(
        58,
        53,
        -1,
        0,
        11200,
        "Wastewater and genomic biosurveillance enable early pathogen interdiction",
    ),
    e(
        58,
        55,
        1,
        0,
        10600,
        "Early pathogen sequencing accelerates mRNA/antiviral development",
    ),
    e(
        59,
        55,
        1,
        1,
        11400,
        "mRNA, CRISPR, and synthetic biology compress vaccine lead times",
    ),
    e(
        59,
        57,
        -1,
        2,
        11000,
        "Novel phage/genomic therapeutics counter antimicrobial resistance",
    ),
    e(
        59,
        50,
        -1,
        3,
        10600,
        "Longevity and cellular repair extend healthy working lifespan",
    ),
    e(
        59,
        58,
        1,
        2,
        9400,
        "Biotech sequencing lowers cost of continuous global biosurveillance",
    ),
    e(
        60,
        61,
        1,
        0,
        12200,
        "Large-scale military mobilization dramatically raises war onset hazard (COW)",
    ),
    e(
        60,
        1,
        1,
        0,
        10600,
        "Force buildup hardens ultimatums and accelerates diplomatic rupture",
    ),
    e(
        60,
        62,
        1,
        0,
        9800,
        "Naval deployments raise maritime strait interdiction risk",
    ),
    e(
        60,
        11,
        1,
        1,
        9000,
        "Sustained mobilization expands defense fiscal deficits",
    ),
    e(
        60,
        14,
        1,
        0,
        8600,
        "War-scare mobilization triggers regional capital flight",
    ),
    e(
        61,
        65,
        1,
        0,
        12400,
        "High-intensity combat rapidly depletes precision munitions stocks",
    ),
    e(
        61,
        1,
        1,
        0,
        12000,
        "Active interstate warfare shatters bilateral diplomatic relations",
    ),
    e(
        61,
        2,
        1,
        0,
        11600,
        "Armed invasion triggers broad international sanctions regimes",
    ),
    e(
        61,
        20,
        1,
        0,
        11400,
        "Major armed conflicts disrupt crude oil production and refining",
    ),
    e(
        61,
        28,
        1,
        0,
        11600,
        "Kinetic warfare damages energy pipelines and transit corridors",
    ),
    e(
        61,
        32,
        1,
        1,
        10400,
        "Warfare destroys cropland, labor, and grain export ports",
    ),
    e(
        61,
        56,
        1,
        0,
        12400,
        "Active battle intensity drives immediate mass refugee displacement (UCDP)",
    ),
    e(
        61,
        54,
        -1,
        0,
        10600,
        "Warfare damages hospitals and overwhelms trauma care capacity",
    ),
    e(
        61,
        11,
        1,
        1,
        11000,
        "War financing swells sovereign deficits and debt burdens (JST)",
    ),
    e(
        61,
        13,
        1,
        1,
        10200,
        "Wartime supply destruction and fiscal expansion drive CPI inflation",
    ),
    e(
        61,
        75,
        1,
        0,
        10400,
        "Active conflict triggers wartime censorship and telecom blackouts",
    ),
    e(
        61,
        74,
        1,
        0,
        10000,
        "Belligerents escalate coordinated wartime information operations",
    ),
    e(
        62,
        20,
        1,
        0,
        12600,
        "Maritime strait blockade causes immediate global crude oil shock",
    ),
    e(
        62,
        21,
        1,
        0,
        12000,
        "Corridor interdiction stalls global LNG tanker shipments",
    ),
    e(
        62,
        28,
        1,
        0,
        12400,
        "Naval blockade directly severs maritime energy transit corridors",
    ),
    e(
        62,
        17,
        -1,
        0,
        12200,
        "Chokepoint interdiction collapses container throughput and raises freight rates",
    ),
    e(
        62,
        34,
        1,
        0,
        10200,
        "Maritime grain corridor blockades drive global food price spikes",
    ),
    e(
        62,
        13,
        1,
        1,
        9800,
        "Shipping rerouting and insurance surges pass through into CPI",
    ),
    e(
        63,
        61,
        -1,
        1,
        11400,
        "Stable second-strike deterrence inhibits direct great-power warfare",
    ),
    e(
        63,
        60,
        -1,
        1,
        9400,
        "Credible strategic parity moderates reckless force mobilization",
    ),
    e(
        64,
        3,
        1,
        0,
        9200,
        "Crisis hotlines provide immediate channels for diplomatic off-ramps",
    ),
    e(
        64,
        60,
        -1,
        0,
        10200,
        "Military hotlines and deconfliction prevent accidental escalation",
    ),
    e(
        64,
        63,
        1,
        2,
        10600,
        "Arms-control verification stabilizes strategic deterrence parity",
    ),
    e(
        64,
        69,
        -1,
        1,
        9200,
        "Deconfliction protocols curb ASAT and subsea brinkmanship",
    ),
    e(
        65,
        61,
        -1,
        1,
        8600,
        "Severe munitions exhaustion forces operational pauses in combat",
    ),
    e(
        65,
        11,
        1,
        1,
        9400,
        "Defense-industrial surge drives sustained sovereign borrowing",
    ),
    e(
        65,
        24,
        1,
        1,
        8800,
        "Munitions surge competes for copper, tungsten, and critical minerals",
    ),
    e(
        66,
        6,
        -1,
        1,
        11200,
        "Protracted insurgency erodes state administrative capacity and tax base",
    ),
    e(
        66,
        56,
        1,
        0,
        11600,
        "Civil war and internal violence generate large refugee flows (UCDP)",
    ),
    e(
        66,
        28,
        1,
        0,
        9600,
        "Insurgent attacks target pipelines and extractive infrastructure",
    ),
    e(
        66,
        71,
        -1,
        1,
        10400,
        "Internal armed violence shatters civic trust and institutional legitimacy",
    ),
    e(
        66,
        32,
        1,
        1,
        9800,
        "Rural conflict disrupts planting cycles and precipitates famine",
    ),
    e(
        67,
        61,
        -1,
        0,
        12400,
        "Ceasefire and peacekeeping interposition halt active combat deaths",
    ),
    e(
        67,
        62,
        -1,
        0,
        10400,
        "Armistice agreements reopen interdicted maritime and trade corridors",
    ),
    e(
        67,
        56,
        -1,
        1,
        9200,
        "Durable truces stem further cross-border displacement",
    ),
    e(
        68,
        62,
        1,
        0,
        11400,
        "Low-cost drone swarms enable asymmetric maritime corridor denial",
    ),
    e(
        68,
        28,
        1,
        0,
        10600,
        "Long-range UAV strikes threaten refineries and energy pipelines",
    ),
    e(
        68,
        65,
        1,
        0,
        9800,
        "Asymmetric swarms exhaust high-cost air-defense interceptor stocks",
    ),
    e(
        69,
        43,
        -1,
        0,
        12000,
        "ASAT jamming and subsea sabotage degrade orbital and fiber comms",
    ),
    e(
        69,
        45,
        1,
        0,
        11600,
        "Kinetic ASAT intercepts generate persistent LEO Kessler debris",
    ),
    e(
        69,
        49,
        -1,
        1,
        10600,
        "Orbital denial threatens commercial spaceflight and station safety",
    ),
    e(
        69,
        75,
        1,
        0,
        10000,
        "Subsea cable cutting and satellite jamming cause telecom outages",
    ),
    e(
        70,
        72,
        1,
        2,
        11400,
        "Elite overproduction intensifies intra-elite polarization (Turchin)",
    ),
    e(
        70,
        71,
        -1,
        2,
        10400,
        "Factional elite infighting erodes broad institutional legitimacy",
    ),
    e(
        70,
        6,
        -1,
        2,
        9800,
        "Succession deadlock paralyzes state administrative governance",
    ),
    e(
        70,
        66,
        1,
        2,
        9200,
        "Counter-elite mobilization increases coup and civil conflict hazard",
    ),
    e(
        71,
        0,
        1,
        2,
        8600,
        "Domestic civic legitimacy sustains credible long-term alliances",
    ),
    e(
        71,
        73,
        -1,
        1,
        11600,
        "High civic trust channels grievances away from violent unrest",
    ),
    e(
        71,
        6,
        1,
        2,
        11000,
        "Institutional legitimacy underpins tax compliance and state capacity",
    ),
    e(
        71,
        66,
        -1,
        2,
        10800,
        "Broad public legitimacy starves insurgencies of popular support",
    ),
    e(
        71,
        76,
        1,
        2,
        10000,
        "Civic trust reinforces constitutional checks and peaceful transitions",
    ),
    e(
        71,
        55,
        1,
        1,
        9400,
        "Public trust raises voluntary vaccine and containment compliance",
    ),
    e(
        72,
        71,
        -1,
        1,
        11200,
        "Affective polarization corrodes cross-partisan institutional trust",
    ),
    e(
        72,
        73,
        1,
        1,
        10600,
        "Echo-chamber radicalization lowers threshold for street mobilization",
    ),
    e(
        72,
        76,
        -1,
        2,
        10400,
        "Severe polarization weakens constitutional guardrails and norms",
    ),
    e(
        72,
        1,
        1,
        1,
        8200,
        "Domestic polarization narrows diplomatic compromise space",
    ),
    e(
        73,
        6,
        -1,
        0,
        9600,
        "Sustained mass unrest disrupts administrative governance",
    ),
    e(
        73,
        17,
        -1,
        0,
        9000,
        "General walkouts and port protests slow supply-chain throughput",
    ),
    e(
        73,
        66,
        1,
        1,
        10400,
        "Escalating violent crackdowns on protests can tip into civil conflict",
    ),
    e(
        73,
        75,
        1,
        0,
        9800,
        "Mass uprisings often trigger state internet shutdowns and censorship",
    ),
    e(
        73,
        14,
        1,
        0,
        8600,
        "Acute political upheaval accelerates short-term capital flight",
    ),
    e(
        74,
        72,
        1,
        0,
        11600,
        "Coordinated disinformation amplifies affective polarization",
    ),
    e(
        74,
        71,
        -1,
        1,
        10400,
        "Synthetic media floods corrode epistemic and institutional trust",
    ),
    e(
        74,
        55,
        -1,
        0,
        9000,
        "Health disinformation depresses vaccination and quarantine uptake",
    ),
    e(
        74,
        18,
        1,
        0,
        8200,
        "Viral market spoofing can spark intraday equity panic",
    ),
    e(
        75,
        71,
        -1,
        1,
        10200,
        "Media crackdowns and censorship erode long-run civic legitimacy",
    ),
    e(
        75,
        17,
        -1,
        0,
        8800,
        "BGP/DNS and telecom outages interrupt digital commerce and logistics",
    ),
    e(
        75,
        79,
        -1,
        2,
        10600,
        "Epistemic fracture and censorship impair open scientific replication",
    ),
    e(
        76,
        71,
        1,
        2,
        11400,
        "Accountable constitutional checks sustain durable civic legitimacy",
    ),
    e(
        76,
        70,
        -1,
        2,
        9600,
        "Transparent institutional mobility dampens intra-elite factionalism",
    ),
    e(
        76,
        66,
        -1,
        2,
        10200,
        "Peaceful electoral transfer mechanisms sharply reduce coup/civil war risk",
    ),
    e(
        76,
        6,
        1,
        2,
        9400,
        "Rule-of-law checks protect bureaucratic competence from capture",
    ),
    e(
        77,
        74,
        -1,
        1,
        11200,
        "Cryptographic provenance and independent audits blunt disinformation",
    ),
    e(
        77,
        75,
        -1,
        1,
        9800,
        "Independent press and open telemetry counter epistemic fracture",
    ),
    e(
        77,
        71,
        1,
        1,
        10200,
        "Institutional transparency builds durable public trust",
    ),
    e(
        77,
        10,
        -1,
        2,
        8400,
        "Financial audit transparency curbs hidden shadow-banking leverage",
    ),
    e(
        78,
        51,
        1,
        3,
        9600,
        "Chronic living-standard and housing squeeze depresses fertility rates",
    ),
    e(
        78,
        73,
        1,
        0,
        12000,
        "Living-standard squeeze is primary trigger of mass protests",
    ),
    e(
        78,
        72,
        1,
        1,
        10400,
        "Persistent inequality and austerity widen affective polarization",
    ),
    e(
        78,
        71,
        -1,
        1,
        10600,
        "Chronic fiscal grievance erodes institutional legitimacy",
    ),
    e(
        78,
        5,
        1,
        1,
        8800,
        "Domestic economic grievance drives populist tariff protectionism",
    ),
    e(
        79,
        77,
        1,
        2,
        10800,
        "Open scientific replication reinforces independent verification norms",
    ),
    e(
        79,
        47,
        1,
        2,
        10200,
        "Open peer review advances AI alignment and safety verification",
    ),
    e(
        79,
        59,
        1,
        2,
        10400,
        "Open scientific archives accelerate genomic and biomedical progress",
    ),
    e(
        79,
        19,
        1,
        3,
        10000,
        "Cumulative archival knowledge compounds long-run total factor productivity",
    ),
    e(
        79,
        36,
        1,
        2,
        8600,
        "Open agronomy and climate data spread drought-resilient cultivars",
    ),
];
/// Sparse calm-equilibrium Hawkes coupling matrix in `Q1.14` (`16_384 = 1.0`).
/// Matrix Orientation Law `[dst][src]`: row = receiving target axis, col = source axis.
/// `14/56` non-causal off-diagonals are strictly `0` (`rho = 0.5170 < 0.70`),
/// preventing cold-window rank-1 RMT cross-splash in equilibrium.
pub const BASE_HAWKES_EQUILIBRIUM_Q14: [[i16; NUM_FIELDS]; NUM_FIELDS] = [
    // GEO   ECO   ENG   CLM   AIS   BIO   CNF   INF
    [3800, 750, 550, 0, 350, 0, 1850, 1050],     // -> GEO
    [950, 4100, 1450, 750, 650, 700, 1150, 450], // -> ECO
    [750, 650, 3800, 750, 850, 0, 1750, 0],      // -> ENG
    [0, 350, 950, 4200, 0, 0, 550, 0],           // -> CLM
    [650, 650, 950, 0, 3900, 0, 950, 300],       // -> AIS
    [0, 550, 0, 1050, 300, 4100, 1150, 0],       // -> BIO
    [1750, 450, 750, 450, 550, 0, 3900, 850],    // -> CNF
    [1050, 1250, 550, 750, 650, 650, 950, 3900], // -> INF
];

/// Nonlinear buffer-erosion stress-gain matrix in `Q1.14` (`[dst][src]`).
/// Applied dynamically as `A_eff[dst][src] = A_base[dst][src] + stress[dst] * A_stress_gain[dst][src]`.
/// Under systemic buffer erosion (`stress = 1.0`), `rho(A_eff) = 1.1988 > 1.05`.
pub const STRESS_HAWKES_GAIN_Q14: [[i16; NUM_FIELDS]; NUM_FIELDS] = [
    // GEO   ECO   ENG   CLM   AIS   BIO   CNF   INF
    [2200, 1300, 1100, 500, 850, 450, 2750, 1850], // -> GEO
    [1550, 2650, 2100, 1350, 1150, 1250, 1850, 1050], // -> ECO
    [1450, 1100, 2300, 1250, 1450, 300, 2650, 450], // -> ENG
    [550, 800, 1650, 2350, 350, 550, 1250, 400],   // -> CLM
    [1250, 1300, 1750, 450, 2450, 300, 1850, 850], // -> AIS
    [550, 1050, 450, 1650, 550, 2500, 1950, 550],  // -> BIO
    [2650, 1150, 1450, 1050, 1150, 650, 2550, 1650], // -> CNF
    [1850, 2100, 1100, 1450, 1250, 1150, 1750, 2450], // -> INF
];

/// Computes `A_eff[dst][src] = A_base[dst][src] + round(stress[dst] * A_stress_gain[dst][src])`
/// in pure symmetric-rounded `Q1.14` integer arithmetic (`[dst][src]`).
pub fn effective_hawkes_matrix_q14(
    base_dst_src: &[[i16; NUM_FIELDS]; NUM_FIELDS],
    stress_gain_dst_src: &[[i16; NUM_FIELDS]; NUM_FIELDS],
    stress_q14: &[i32; NUM_FIELDS],
) -> [[i32; NUM_FIELDS]; NUM_FIELDS] {
    let mut out = [[0i32; NUM_FIELDS]; NUM_FIELDS];
    for dst in 0..NUM_FIELDS {
        let s = stress_q14[dst].clamp(0, Q14_ONE) as i64;
        for src in 0..NUM_FIELDS {
            let gain = round_shift14_i64(s * (stress_gain_dst_src[dst][src] as i64));
            out[dst][src] = (base_dst_src[dst][src] as i32) + gain;
        }
    }
    out
}

/// Zero-allocation O(1) slice of the 10 canonical variables belonging to `field`.
#[inline]
pub fn field_vars(field: FieldId) -> &'static [MacroVarSpec] {
    let start = field.index() * VARS_PER_FIELD;
    &CANONICAL_VARS[start..start + VARS_PER_FIELD]
}

/// Returns all homeostatic dampers / enablers on `field` (for Pearl `do()` levers).
pub fn field_dampers(field: FieldId) -> Vec<&'static MacroVarSpec> {
    field_vars(field)
        .iter()
        .filter(|m| m.is_damper_or_buffer)
        .collect()
}

/// O(1) lookup of a canonical Layer-2 variable by ID (`0..80`).
#[inline]
pub fn canonical_var(id: u16) -> Option<&'static MacroVarSpec> {
    CANONICAL_VARS.get(id as usize)
}

/// Aggregates `CANONICAL_EDGES` into directional `[dst][src]` field-to-field counts.
pub fn canonical_field_edge_counts() -> [[u16; NUM_FIELDS]; NUM_FIELDS] {
    let mut counts = [[0u16; NUM_FIELDS]; NUM_FIELDS];
    for edge in CANONICAL_EDGES {
        let src_f = CANONICAL_VARS[edge.src as usize].primary.index();
        let dst_f = CANONICAL_VARS[edge.dst as usize].primary.index();
        counts[dst_f][src_f] += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::linalg::{
        matvec_8x8_q14, spectral_radius_8x8_i16_q14, spectral_radius_8x8_q14,
    };
    use std::collections::{HashMap, HashSet};

    #[test]
    fn canonical_vars_symmetry_and_zero_cross_axis_keyword_bleed() {
        assert_eq!(CANONICAL_VARS.len(), NUM_CANONICAL_VARS);
        let mut token_owner: HashMap<&str, FieldId> = HashMap::new();

        for (idx, var) in CANONICAL_VARS.iter().enumerate() {
            assert_eq!(var.id as usize, idx);
            assert_eq!(var.primary.index(), idx / VARS_PER_FIELD);
            assert!(!var.title.is_empty());
            assert!(!var.keywords.is_empty());

            let proj = var.projection();
            assert_eq!(proj.sum_q14(), Q14_ONE);
            assert_eq!(proj.primary_field(), var.primary);

            for tok in var.keywords.split_whitespace() {
                if let Some(&prev) = token_owner.get(tok) {
                    assert_eq!(
                        prev, var.primary,
                        "Cross-axis keyword bleed: `{tok}` in both {prev} and {}",
                        var.primary
                    );
                } else {
                    token_owner.insert(tok, var.primary);
                }
            }
        }

        for &f in &FieldId::ALL {
            assert_eq!(field_vars(f).len(), VARS_PER_FIELD);
            assert!(
                field_dampers(f).len() >= 2,
                "Field {f} needs >= 2 homeostatic dampers"
            );
        }

        let cleo = canonical_var(49).expect("node 49 must exist");
        assert_eq!(cleo.primary, FieldId::AiSpace);
        assert!(cleo.is_damper_or_buffer);
        assert!(cleo.keywords.contains("spaceflight"));
        assert!(cleo.keywords.contains("tiangong"));
        assert!(cleo.keywords.contains("isro"));
    }

    #[test]
    fn canonical_edges_graph_integrity_and_zero_blindspots() {
        assert_eq!(CANONICAL_EDGES.len(), NUM_CANONICAL_EDGES);
        let mut seen: HashSet<(u16, u16)> = HashSet::new();
        let mut in_deg = [0u16; NUM_CANONICAL_VARS];
        let mut out_deg = [0u16; NUM_CANONICAL_VARS];

        for edge in CANONICAL_EDGES {
            assert!((edge.src as usize) < NUM_CANONICAL_VARS);
            assert!((edge.dst as usize) < NUM_CANONICAL_VARS);
            assert_ne!(edge.src, edge.dst, "Self-loop on node {}", edge.src);
            assert!(
                seen.insert((edge.src, edge.dst)),
                "Duplicate edge {} -> {}",
                edge.src,
                edge.dst
            );
            assert!(edge.polarity == 1 || edge.polarity == -1);
            assert!(edge.lag_bucket <= 3);
            assert!(edge.weight_q14 >= 2000 && edge.weight_q14 <= 14500);
            assert!(!edge.evidence.is_empty());
            out_deg[edge.src as usize] += 1;
            in_deg[edge.dst as usize] += 1;
        }

        for i in 0..NUM_CANONICAL_VARS {
            assert!(in_deg[i] >= 1, "Node {i} has zero incoming edges");
            assert!(out_deg[i] >= 2, "Node {i} has < 2 outgoing edges");
        }

        let counts = canonical_field_edge_counts();
        let required_pairs = [
            (FieldId::ConflictCorridors, FieldId::GeopoliticsStatecraft),
            (FieldId::ConflictCorridors, FieldId::InfoNarrativeLegitimacy),
            (FieldId::EconomyMonetary, FieldId::AiSpace),
            (FieldId::AiSpace, FieldId::DemographicsBioHealth),
            (FieldId::EconomyMonetary, FieldId::DemographicsBioHealth),
            (FieldId::ClimateWaterFood, FieldId::ConflictCorridors),
            (FieldId::AiSpace, FieldId::ClimateWaterFood),
        ];
        for (src, dst) in required_pairs {
            assert!(
                counts[dst.index()][src.index()] >= 1,
                "Causal blind spot: {src} -> {dst} has 0 edges"
            );
        }

        for dst in 0..NUM_FIELDS {
            for src in 0..NUM_FIELDS {
                if BASE_HAWKES_EQUILIBRIUM_Q14[dst][src] > 0 {
                    assert!(
                        counts[dst][src] >= 1,
                        "Ungrounded A_base[{dst}][{src}] with 0 directed edges"
                    );
                }
            }
        }
    }

    #[test]
    fn hawkes_matrix_orientation_dst_src_directional_proof() {
        let base_i32 = effective_hawkes_matrix_q14(
            &BASE_HAWKES_EQUILIBRIUM_Q14,
            &STRESS_HAWKES_GAIN_Q14,
            &[0; NUM_FIELDS],
        );
        let mut responses = [[0i32; NUM_FIELDS]; NUM_FIELDS];
        for src in 0..NUM_FIELDS {
            let mut e_src = [0i32; NUM_FIELDS];
            e_src[src] = Q14_ONE;
            let y = matvec_8x8_q14(&base_i32, &e_src);
            for dst in 0..NUM_FIELDS {
                assert_eq!(
                    y[dst], BASE_HAWKES_EQUILIBRIUM_Q14[dst][src] as i32,
                    "Matrix orientation violation at [dst={dst}][src={src}]"
                );
            }
            responses[src] = y;
        }

        let g = FieldId::GeopoliticsStatecraft.index();
        let ec = FieldId::EconomyMonetary.index();
        let en = FieldId::EnergyMaterials.index();
        let cl = FieldId::ClimateWaterFood.index();
        let bi = FieldId::DemographicsBioHealth.index();
        let cn = FieldId::ConflictCorridors.index();
        let inf = FieldId::InfoNarrativeLegitimacy.index();

        assert!(
            responses[en][ec] > responses[ec][en],
            "ENG->ECO must exceed ECO->ENG"
        );
        assert!(
            responses[cn][en] > responses[en][cn],
            "CNF->ENG must exceed ENG->CNF"
        );
        assert!(
            responses[cl][bi] > responses[bi][cl],
            "CLM->BIO must exceed BIO->CLM"
        );
        assert!(
            responses[cn][bi] > responses[bi][cn],
            "CNF->BIO must exceed BIO->CNF"
        );
        assert!(
            responses[ec][inf] > responses[inf][ec],
            "ECO->INF must exceed INF->ECO"
        );
        assert!(
            responses[en][cl] > responses[cl][en],
            "ENG->CLM must exceed CLM->ENG"
        );
        assert!(
            responses[bi][ec] > responses[ec][bi],
            "BIO->ECO must exceed ECO->BIO"
        );
        assert!(
            responses[cl][ec] > responses[ec][cl],
            "CLM->ECO must exceed ECO->CLM"
        );
        assert!(
            responses[cn][g] > responses[ec][g],
            "CNF->GEO must exceed ECO->GEO"
        );
    }

    #[test]
    fn hawkes_spectral_bifurcation_and_sparsity_gate() {
        let mut zero_off = 0usize;
        for dst in 0..NUM_FIELDS {
            for src in 0..NUM_FIELDS {
                if dst != src && BASE_HAWKES_EQUILIBRIUM_Q14[dst][src] == 0 {
                    zero_off += 1;
                }
            }
        }
        assert!(
            zero_off >= 12,
            "Expected sparse calm A_base, found only {zero_off} zeros"
        );

        let rho_base = spectral_radius_8x8_i16_q14(&BASE_HAWKES_EQUILIBRIUM_Q14);
        assert!(
            rho_base < 11_469,
            "Gate 2 violation: calm rho(A_base) = {rho_base} >= 0.70"
        );
        assert!(
            rho_base > 7_000,
            "Calm rho(A_base) = {rho_base} unexpectedly collapsed"
        );

        let levels = [0, 4_096, 8_192, 12_288, Q14_ONE];
        let mut prev_rho = 0i32;
        for &lv in &levels {
            let mat = effective_hawkes_matrix_q14(
                &BASE_HAWKES_EQUILIBRIUM_Q14,
                &STRESS_HAWKES_GAIN_Q14,
                &[lv; NUM_FIELDS],
            );
            let rho = spectral_radius_8x8_q14(&mat);
            assert!(
                rho > prev_rho,
                "rho must rise strictly with stress ({rho} <= {prev_rho})"
            );
            prev_rho = rho;
        }
        assert!(
            prev_rho > 17_203,
            "Gate 2 violation: stressed rho(A_eff) = {prev_rho} <= 1.05"
        );
    }

    #[test]
    fn physical_lag_phase_quadrant_separation() {
        for lag in 0u8..4 {
            let pos = physical_lag_phase_q12(1, lag);
            let neg = physical_lag_phase_q12(-1, lag);
            assert!((0..=1536).contains(&pos));
            assert!((2048..=2816).contains(&neg));
            assert!(neg - pos >= 512);
        }
        assert_eq!(physical_lag_phase_q12(0, 2), 1024);
        assert_eq!(
            CANONICAL_EDGES[0].phase_q12(),
            physical_lag_phase_q12(CANONICAL_EDGES[0].polarity, CANONICAL_EDGES[0].lag_bucket)
        );
    }
}
