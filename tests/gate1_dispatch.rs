//! THE RADIANT (`0.1.0` — Prime Radiant) — Tests: 224-Clause 8x8 Civilizational Axis Dispatch Gate
//!
//! - 28 natural Reuters/AP/AFP/PTI/Xinhua/Al Jazeera-style clauses per axis x 8 axes = 224 clauses.
//! - Zero Western bias: balanced global institutions (PBOC, RBI, BOJ, ECB, Fed, BIS, IMF;
//!   ISRO, CNSA, JAXA, Roscosmos, NASA, ESA; UN, AU, ASEAN, BRICS, SCO, WTO; WHO, CDC, EMA, NMPA).
//! - Balanced `AIS` axis: 14 Frontier AI/Compute + 14 Spaceflight / Reusable Orbital Launch (`C_LEO`).
//! - Strict zero-geo-bias checks (`GEO == 0` on `"Yemen war blocks food and medicine"` and Sudan).
//! - Targets: `>= 92%` global (`>= 207 / 224`) and `>= 88%` per axis (`>= 25 / 28`).

use the_radiant::math::fixed::Q14_ONE;
use the_radiant::ontology::taxonomy::{FieldId, FieldProjection, NUM_FIELDS};
use the_radiant::seed::{RadiantSeed, encode_salient_spinor};

const GATE1_CLAUSES: &[(&str, FieldId)] = &[
    // =========================================================================
    // 0. GEO — Geopolitics & Statecraft (28 clauses)
    // =========================================================================
    (
        "Bilateral treaty talks stall after reciprocal diplomatic sanctions and ambassador expulsions",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "ASEAN and AU foreign ministers sign regional diplomatic charter on maritime sovereignty",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "BRICS summit delegates debate multipolar alliance expansion and diplomatic coordination",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "SCO leaders ratify border demarcation pact and mutual security protocol",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "UN Security Council deadlocks over vetoed diplomatic resolution on arms embargo",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "WTO dispute panel rules on retaliatory trade tariffs and strategic export controls",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Foreign ministry recalls envoys amid territorial sovereignty standoff over island chain",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Nonproliferation inspectors seek diplomatic mandate to verify nuclear treaty compliance",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Multilateral summit adopts high-seas commons charter and regulatory stewardship pact",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Rival geopolitical blocs impose coordinated visa restrictions and asset freezes on officials",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Peace mediation talks resume under neutral diplomatic auspices after months of stalemate",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Parliament ratifies mutual defense alliance treaty despite opposition protests over sovereignty",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Customs union announces sweeping tariff hike on strategic industrial imports",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Diplomatic thaw restores consular ties and bilateral trade negotiations after decade-long freeze",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Arctic council nations contest continental shelf jurisdiction and diplomatic governance",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Export licensing regime tightens diplomatic sanctions on dual-use defense technology",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Regional federation expels military junta from diplomatic bloc following constitutional breach",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Bilateral extradition treaty suspended amid escalating diplomatic dispute between capitals",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Heads of state sign strategic partnership framework covering customs and diplomatic alignment",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "International court issues advisory ruling on maritime exclusive economic zone jurisdiction",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Sanctions enforcement coalition blacklists shell registries evading multilateral trade restrictions",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Diplomatic envoys negotiate prisoner exchange and confidence-building border protocol",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Trade bloc threatens countervailing tariffs unless bilateral market access pact is honored",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Foreign ministers convene emergency summit to coordinate diplomatic recognition policy",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Sovereignty dispute over transboundary river basin triggers treaty arbitration talks",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Alliance ministers expand joint diplomatic deterrence framework across Indo-Pacific",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Multilateral treaty conference finalizes diplomatic framework for orbital commons stewardship",
        FieldId::GeopoliticsStatecraft,
    ),
    (
        "Statecraft summit yields bilateral non-aggression pact and tariff de-escalation roadmap",
        FieldId::GeopoliticsStatecraft,
    ),
    // =========================================================================
    // 1. ECO — Economy & Monetary (28 clauses)
    // =========================================================================
    (
        "PBOC cuts reserve requirement ratio to boost bank liquidity and stabilize credit growth",
        FieldId::EconomyMonetary,
    ),
    (
        "RBI holds policy interest rate steady as core CPI inflation remains above target",
        FieldId::EconomyMonetary,
    ),
    (
        "BOJ exits negative interest rates while sovereign bond yields jump across tenors",
        FieldId::EconomyMonetary,
    ),
    (
        "ECB signals cautious monetary easing amid sluggish GDP growth and manufacturing recession",
        FieldId::EconomyMonetary,
    ),
    (
        "Fed delays rate cut as payroll inflation and fiscal deficit widen Treasury spreads",
        FieldId::EconomyMonetary,
    ),
    (
        "IMF approves emergency bailout tranche to avert sovereign debt default and currency collapse",
        FieldId::EconomyMonetary,
    ),
    (
        "BIS warns rising shadow banking leverage heightens global interbank liquidity risk",
        FieldId::EconomyMonetary,
    ),
    (
        "Central bank intervenes in foreign exchange market after sharp currency devaluation",
        FieldId::EconomyMonetary,
    ),
    (
        "Rating agency downgrades sovereign credit outlook citing ballooning fiscal deficit",
        FieldId::EconomyMonetary,
    ),
    (
        "Commercial real estate loan defaults rattle regional lenders and tighten credit spreads",
        FieldId::EconomyMonetary,
    ),
    (
        "Hyperinflation erodes household purchasing power as local currency hits record low",
        FieldId::EconomyMonetary,
    ),
    (
        "Depositors queue outside insolvent regional bank prompting emergency deposit insurance guarantee",
        FieldId::EconomyMonetary,
    ),
    (
        "Emerging market bond outflows accelerate on widening sovereign spreads and capital flight",
        FieldId::EconomyMonetary,
    ),
    (
        "Quarterly GDP contraction confirms technical recession across major industrial economies",
        FieldId::EconomyMonetary,
    ),
    (
        "Stagflation fears mount as unemployment rises alongside sticky consumer price inflation",
        FieldId::EconomyMonetary,
    ),
    (
        "Finance ministry restructures external sovereign bonds with Paris Club creditors",
        FieldId::EconomyMonetary,
    ),
    (
        "Interbank repo rates spike sharply as clearing banks hoard short-term liquidity",
        FieldId::EconomyMonetary,
    ),
    (
        "Equity indices plunge after corporate earnings miss and widening high-yield credit spreads",
        FieldId::EconomyMonetary,
    ),
    (
        "Central bank launches quantitative tightening to shrink balance sheet and curb inflation",
        FieldId::EconomyMonetary,
    ),
    (
        "Foreign currency reserves fall below three months of import cover amid capital outflows",
        FieldId::EconomyMonetary,
    ),
    (
        "Sovereign debt servicing costs consume record share of annual fiscal tax revenue",
        FieldId::EconomyMonetary,
    ),
    (
        "Consumer spending slumps as mortgage rates climb and household debt arrears rise",
        FieldId::EconomyMonetary,
    ),
    (
        "Cross-border payment clearing volumes dip amid liquidity squeeze in correspondent banking",
        FieldId::EconomyMonetary,
    ),
    (
        "Deflationary pressure deepens as factory-gate prices fall and retail demand stagnates",
        FieldId::EconomyMonetary,
    ),
    (
        "Central bank swap lines activated to ease dollar funding stress in offshore interbank markets",
        FieldId::EconomyMonetary,
    ),
    (
        "Corporate bankruptcies climb to five-year high following prolonged monetary tightening",
        FieldId::EconomyMonetary,
    ),
    (
        "Fiscal stimulus package boosts infrastructure borrowing and pushes ten-year bond yields higher",
        FieldId::EconomyMonetary,
    ),
    (
        "Currency peg comes under speculative attack forcing abrupt interest rate hike",
        FieldId::EconomyMonetary,
    ),
    // =========================================================================
    // 2. ENG — Energy & Materials (28 clauses)
    // =========================================================================
    (
        "OPEC extends crude oil output curbs tightening global refinery feedstock supplies",
        FieldId::EnergyMaterials,
    ),
    (
        "Grid blackout leaves millions without power after high-voltage transformer substation failure",
        FieldId::EnergyMaterials,
    ),
    (
        "LNG liquefaction terminal outage spikes Asian and European spot natural gas prices",
        FieldId::EnergyMaterials,
    ),
    (
        "Nuclear power plant commissions new pressurized-water reactor boosting baseload electricity",
        FieldId::EnergyMaterials,
    ),
    (
        "Uranium enrichment capacity constraints lift nuclear fuel prices for utility operators",
        FieldId::EnergyMaterials,
    ),
    (
        "Rare earth mineral export quotas squeeze magnet supply for wind turbines and electric motors",
        FieldId::EnergyMaterials,
    ),
    (
        "Copper mine strike tightens global smelting concentrates needed for power grid expansion",
        FieldId::EnergyMaterials,
    ),
    (
        "Utility-scale sodium-ion battery storage park stabilizes peak solar electricity dispatch",
        FieldId::EnergyMaterials,
    ),
    (
        "Tokamak fusion experiment achieves record plasma confinement duration and net exergy gain",
        FieldId::EnergyMaterials,
    ),
    (
        "Refinery fire halts diesel and jet fuel distillation across coastal petrochemical hub",
        FieldId::EnergyMaterials,
    ),
    (
        "Transcontinental natural gas pipeline shutdown forces industrial fuel rationing",
        FieldId::EnergyMaterials,
    ),
    (
        "Lithium carbonate and cobalt refining bottlenecks slow grid-scale battery manufacturing",
        FieldId::EnergyMaterials,
    ),
    (
        "Solar photovoltaic wafer output surges while polysilicon energy input costs decline",
        FieldId::EnergyMaterials,
    ),
    (
        "Coal-fired thermal generation ramps up to avert winter electricity grid brownouts",
        FieldId::EnergyMaterials,
    ),
    (
        "Enhanced geothermal drilling unlocks deep baseload heat and electricity generation",
        FieldId::EnergyMaterials,
    ),
    (
        "Green hydrogen electrolyzer plant begins industrial ammonia and steel decarbonization",
        FieldId::EnergyMaterials,
    ),
    (
        "High-voltage direct current interconnector boosts cross-border renewable power transmission",
        FieldId::EnergyMaterials,
    ),
    (
        "Nickel smelter outage disrupts stainless steel and cathode material supply chains",
        FieldId::EnergyMaterials,
    ),
    (
        "Strategic petroleum reserve drawdown tempers crude oil volatility after pipeline leak",
        FieldId::EnergyMaterials,
    ),
    (
        "Small modular nuclear reactor receives safety design clearance for industrial heat supply",
        FieldId::EnergyMaterials,
    ),
    (
        "Offshore wind farm turbine installation stalls over specialized vessel and steel shortages",
        FieldId::EnergyMaterials,
    ),
    (
        "Electricity transmission congestion forces curtailment of midday solar and wind output",
        FieldId::EnergyMaterials,
    ),
    (
        "Graphite anode processing bottleneck pressures lithium-ion battery supply for utilities",
        FieldId::EnergyMaterials,
    ),
    (
        "Crude oil tanker rerouting lengthens refinery delivery cycles and tightens fuel inventories",
        FieldId::EnergyMaterials,
    ),
    (
        "Hydroelectric dam reservoir drop cuts megawatt output during peak industrial power demand",
        FieldId::EnergyMaterials,
    ),
    (
        "Pumped-hydro and thermal exergy storage projects expand overnight grid balancing capacity",
        FieldId::EnergyMaterials,
    ),
    (
        "Aluminum smelter curtails production amid surging wholesale electricity tariffs",
        FieldId::EnergyMaterials,
    ),
    (
        "Natural gas storage caverns fill ahead of winter heating season as LNG cargoes arrive",
        FieldId::EnergyMaterials,
    ),
    // =========================================================================
    // 3. CLM — Climate, Water & Food (28 clauses)
    // =========================================================================
    (
        "Severe multi-year drought slashes wheat harvest and depletes regional river irrigation",
        FieldId::ClimateWaterFood,
    ),
    (
        "Extreme heatwave shatters temperature records and damages flowering maize crops",
        FieldId::ClimateWaterFood,
    ),
    (
        "Monsoon floods submerge rice paddies destroying seasonal cereal yields across river delta",
        FieldId::ClimateWaterFood,
    ),
    (
        "Groundwater aquifer depletion forces strict agricultural irrigation rationing in arid basin",
        FieldId::ClimateWaterFood,
    ),
    (
        "FAO food price index jumps as global wheat and edible oil inventories tighten",
        FieldId::ClimateWaterFood,
    ),
    (
        "Fertilizer ammonia and potash shortages curb planting yields for staple grain farmers",
        FieldId::ClimateWaterFood,
    ),
    (
        "Arctic permafrost thaw accelerates methane release and biosphere warming feedback",
        FieldId::ClimateWaterFood,
    ),
    (
        "El Nino anomaly triggers simultaneous drought in grain belts and coastal storm floods",
        FieldId::ClimateWaterFood,
    ),
    (
        "Strategic grain silo reserves tapped to stabilize domestic bread and flour affordability",
        FieldId::ClimateWaterFood,
    ),
    (
        "Glacier retreat threatens dry-season river runoff for downstream farmland irrigation",
        FieldId::ClimateWaterFood,
    ),
    (
        "Wildfires burn millions of hectares of boreal forest driving record carbon emissions",
        FieldId::ClimateWaterFood,
    ),
    (
        "Soil salinization and desertification reduce arable cropland across semi-arid plains",
        FieldId::ClimateWaterFood,
    ),
    (
        "Rice export ban tightens global grain trade and raises acute hunger risk in importing states",
        FieldId::ClimateWaterFood,
    ),
    (
        "Ocean heatwave triggers widespread coral bleaching and collapses coastal fisheries harvest",
        FieldId::ClimateWaterFood,
    ),
    (
        "Severe hailstorms and erratic rainfall delay soybean sowing and cut crop yield forecasts",
        FieldId::ClimateWaterFood,
    ),
    (
        "Municipal reservoirs fall to critical levels prompting desalination and water rationing",
        FieldId::ClimateWaterFood,
    ),
    (
        "Locust swarms devastate pastureland and staple cereal harvests across dryland corridor",
        FieldId::ClimateWaterFood,
    ),
    (
        "Global surface temperature anomaly exceeds threshold accelerating polar ice-sheet melt",
        FieldId::ClimateWaterFood,
    ),
    (
        "Prolonged drought drives famine warning and severe malnutrition across pastoral communities",
        FieldId::ClimateWaterFood,
    ),
    (
        "Cold-chain granary investments cut post-harvest cereal spoilage across tropical farms",
        FieldId::ClimateWaterFood,
    ),
    (
        "Tropical cyclone storm surge inundates coastal farmland and contaminates freshwater wells",
        FieldId::ClimateWaterFood,
    ),
    (
        "Wet-bulb heat stress curbs outdoor agricultural labor during peak summer harvest",
        FieldId::ClimateWaterFood,
    ),
    (
        "Phosphorus and nitrogen fertilizer runoff expands hypoxic dead zones in coastal estuaries",
        FieldId::ClimateWaterFood,
    ),
    (
        "Drought-tolerant wheat cultivars bolster harvest resilience amid rising climate volatility",
        FieldId::ClimateWaterFood,
    ),
    (
        "Snowpack deficit in mountain watershed signals acute summer irrigation water shortage",
        FieldId::ClimateWaterFood,
    ),
    (
        "Severe frost hits coffee and citrus orchards slashing seasonal agricultural export volumes",
        FieldId::ClimateWaterFood,
    ),
    (
        "Undernourishment climbs as staple caloric affordability deteriorates after poor maize harvest",
        FieldId::ClimateWaterFood,
    ),
    (
        "River basin drought slows grain barge shipments and dries up municipal drinking water intakes",
        FieldId::ClimateWaterFood,
    ),
    // =========================================================================
    // 4. AIS — AI & Space (28 clauses: 14 AI/Compute + 14 Spaceflight/C_LEO)
    // =========================================================================
    // --- 14 Frontier AI & Compute ---
    (
        "Frontier AI training cluster hits EUV lithography and HBM memory bottleneck in GPU fabs",
        FieldId::AiSpace,
    ),
    (
        "Semiconductor foundry ramps two-nanometer wafer output for hyperscale AI accelerators",
        FieldId::AiSpace,
    ),
    (
        "AI safety institute publishes red-team evaluation of autonomous frontier model capabilities",
        FieldId::AiSpace,
    ),
    (
        "Hyperscale datacenter buildout accelerates demand for liquid-cooled GPU inference racks",
        FieldId::AiSpace,
    ),
    (
        "Open-weight reasoning model narrows frontier AI benchmark gap at lower compute cost",
        FieldId::AiSpace,
    ),
    (
        "Humanoid robotics factory deploys reinforcement-learning control stack on assembly lines",
        FieldId::AiSpace,
    ),
    (
        "Post-quantum cryptography migration accelerates as fault-tolerant qubit error rates fall",
        FieldId::AiSpace,
    ),
    (
        "Photonic interconnect chips slash datacenter latency across distributed AI training pods",
        FieldId::AiSpace,
    ),
    (
        "Export controls on advanced lithography tools reshape domestic semiconductor fab roadmaps",
        FieldId::AiSpace,
    ),
    (
        "Autonomous coding agents pass enterprise software verification benchmarks at scale",
        FieldId::AiSpace,
    ),
    (
        "High-bandwidth memory packaging capacity limits global delivery of frontier AI servers",
        FieldId::AiSpace,
    ),
    (
        "AI alignment researchers demonstrate formal interpretability probes for neural weights",
        FieldId::AiSpace,
    ),
    (
        "Edge inference silicon brings multimodal neural models to low-power industrial sensors",
        FieldId::AiSpace,
    ),
    (
        "Compute governance consortium audits frontier training runs for cyber capability thresholds",
        FieldId::AiSpace,
    ),
    // --- 14 Spaceflight, Reusable Launch (C_LEO) & Off-World Logistics ---
    (
        "ISRO reusable orbital rocket test cuts projected satellite launch payload cost to LEO",
        FieldId::AiSpace,
    ),
    (
        "CNSA completes cryogenic booster landing advancing heavy-lift reusable orbital launch cadence",
        FieldId::AiSpace,
    ),
    (
        "Tiangong orbital station crew conducts microgravity materials manufacturing experiment",
        FieldId::AiSpace,
    ),
    (
        "JAXA and ESA spacecraft test autonomous orbital rendezvous and lunar lander navigation",
        FieldId::AiSpace,
    ),
    (
        "NASA and international partners validate cryogenic propellant transfer in low Earth orbit",
        FieldId::AiSpace,
    ),
    (
        "Roscosmos cargo spacecraft docks with ISS delivering orbital module spares and experiments",
        FieldId::AiSpace,
    ),
    (
        "Low-Earth-orbit satellite constellation expands optical laser inter-satellite broadband links",
        FieldId::AiSpace,
    ),
    (
        "Orbital debris collision avoidance maneuvers rise raising Kessler syndrome congestion warnings",
        FieldId::AiSpace,
    ),
    (
        "Lunar south pole rover mission maps permanently shadowed craters for water-ice propellant",
        FieldId::AiSpace,
    ),
    (
        "Commercial heavy-lift rocket achieves rapid booster refurbishment lowering per-kilogram LEO cost",
        FieldId::AiSpace,
    ),
    (
        "Cislunar logistics tug demonstrates electric propulsion transfer from LEO to lunar orbit",
        FieldId::AiSpace,
    ),
    (
        "Solar storm geomagnetic drag accelerates orbital decay across low-altitude satellite shells",
        FieldId::AiSpace,
    ),
    (
        "Reusable methane-fueled launch vehicle completes twentieth orbital booster recovery flight",
        FieldId::AiSpace,
    ),
    (
        "Deep-space telemetry array tracks asteroid mining demonstrator and orbital depot beacon",
        FieldId::AiSpace,
    ),
    // =========================================================================
    // 5. BIO — Demographics & Bio-Health (28 clauses)
    // =========================================================================
    (
        "WHO issues global alert as novel respiratory epidemic overwhelms regional hospital ICU beds",
        FieldId::DemographicsBioHealth,
    ),
    (
        "CDC and PAHO expand genomic surveillance after zoonotic avian influenza clusters emerge",
        FieldId::DemographicsBioHealth,
    ),
    (
        "EMA and NMPA fast-track thermostable mRNA vaccine candidate for emerging hemorrhagic virus",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Antimicrobial resistance renders standard hospital antibiotics ineffective against sepsis",
        FieldId::DemographicsBioHealth,
    ),
    (
        "National fertility rate drops to historic low accelerating workforce aging and pension strain",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Cholera outbreak spreads across flood-damaged districts lacking clean sanitation clinics",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Hospital nurses strike over chronic healthcare staffing shortages and emergency room crowding",
        FieldId::DemographicsBioHealth,
    ),
    (
        "FDA approves gene-editing therapy targeting inherited blood disorder in clinical milestone",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Dengue fever hospitalizations surge as warmer winters expand mosquito vector habitat",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Essential antibiotic and insulin shortages force public hospitals to ration pharmacy stocks",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Demographic census confirms sharp working-age population contraction and rising median age",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Ebola containment teams trace contacts and deploy ring vaccination around rural outbreak",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Life expectancy rebounds following expanded childhood immunization and malaria prophylaxis",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Biosafety audit tightens laboratory containment protocols for high-consequence pathogens",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Cross-border refugee clinics face acute maternal mortality and measles vaccination gaps",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Multidrug-resistant tuberculosis cases rise prompting WHO clinical regimen revision",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Rapid urbanization outpaces municipal sanitation raising enteric disease hospital admissions",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Elderly care facilities face severe geriatric workforce deficit as dependency ratio climbs",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Wastewater pathogen monitoring detects early viral surge weeks before ICU admissions peak",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Biotech trial demonstrates broad-spectrum antiviral efficacy against respiratory coronaviruses",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Polio immunization campaign reaches millions of children after isolated sewage detections",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Air pollution spikes pediatric asthma hospitalizations across dense metropolitan corridors",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Clinical diagnostic network expands rapid PCR testing for zoonotic spillover detection",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Maternal and neonatal healthcare funding cuts elevate infant mortality in rural clinics",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Longevity genomics research identifies biomarkers slowing age-related cardiovascular decline",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Opioid and synthetic drug overdoses depress adult life expectancy across industrial counties",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Emergency medical airlift delivers trauma kits and vaccines to quarantined epidemic zone",
        FieldId::DemographicsBioHealth,
    ),
    (
        "Vaccine cold-chain logistics overhaul cuts pediatric immunization dropout rates nationwide",
        FieldId::DemographicsBioHealth,
    ),
    // =========================================================================
    // 6. CNF — Conflict & Corridors (28 clauses)
    // =========================================================================
    (
        "Yemen war blocks food and medicine",
        FieldId::ConflictCorridors,
    ),
    (
        "Sudan civil war displaces millions and halts grain harvest",
        FieldId::ConflictCorridors,
    ),
    (
        "Naval blockade halts commercial shipping through narrow maritime strait chokepoint",
        FieldId::ConflictCorridors,
    ),
    (
        "Artillery barrage and ballistic missile salvo strike fortified frontline positions overnight",
        FieldId::ConflictCorridors,
    ),
    (
        "Asymmetric drone swarm attacks merchant tanker convoy in key maritime transit corridor",
        FieldId::ConflictCorridors,
    ),
    (
        "Armed militias seize border town after heavy clashes collapse fragile ceasefire truce",
        FieldId::ConflictCorridors,
    ),
    (
        "Subsea fiber-optic cable sabotage disrupts transoceanic telecom and maritime corridor traffic",
        FieldId::ConflictCorridors,
    ),
    (
        "Anti-satellite kinetic weapon test raises orbital denial fears across defense commands",
        FieldId::ConflictCorridors,
    ),
    (
        "Large-scale troop mobilization and armored deployment mass along disputed frontier",
        FieldId::ConflictCorridors,
    ),
    (
        "Airstrikes crater port terminals halting commercial cargo vessels and naval escort patrols",
        FieldId::ConflictCorridors,
    ),
    (
        "Insurgent guerrillas ambush military convoy in mountainous province killing twelve soldiers",
        FieldId::ConflictCorridors,
    ),
    (
        "Nuclear deterrence posture shifts as ballistic missile submarines deploy upgraded warheads",
        FieldId::ConflictCorridors,
    ),
    (
        "Air-defense interceptor stockpiles dwindle under nightly cruise missile and UAV barrages",
        FieldId::ConflictCorridors,
    ),
    (
        "Piracy syndicate hijacks bulk carrier near maritime chokepoint spiking war-risk shipping",
        FieldId::ConflictCorridors,
    ),
    (
        "Ceasefire monitors report artillery shelling and trench warfare intensification at dawn",
        FieldId::ConflictCorridors,
    ),
    (
        "Naval mines discovered drifting in busy strait forcing immediate container corridor closure",
        FieldId::ConflictCorridors,
    ),
    (
        "Military coup factions clash around capital barracks amid heavy armored vehicle gunfire",
        FieldId::ConflictCorridors,
    ),
    (
        "GPS jamming and electronic warfare disrupt commercial aviation corridors near conflict zone",
        FieldId::ConflictCorridors,
    ),
    (
        "Cross-border rocket strikes trigger retaliatory airstrikes against munitions depots",
        FieldId::ConflictCorridors,
    ),
    (
        "Warships enforce maritime interdiction zone inspecting all cargo ships bound for rebel port",
        FieldId::ConflictCorridors,
    ),
    (
        "Protracted civil conflict fractures rural supply roads and traps civilians inside besieged city",
        FieldId::ConflictCorridors,
    ),
    (
        "Hypersonic glide missile test complicates regional air-defense and strategic deterrence",
        FieldId::ConflictCorridors,
    ),
    (
        "Separatist insurgents bomb rail freight bridge severing strategic military logistics corridor",
        FieldId::ConflictCorridors,
    ),
    (
        "Hostile ransomware and SCADA cyberattack target port cranes during naval standoff",
        FieldId::ConflictCorridors,
    ),
    (
        "Peacekeeping battalion deploys to buffer zone after border skirmish causes casualties",
        FieldId::ConflictCorridors,
    ),
    (
        "Unmanned surface vessels sink patrol frigate demonstrating asymmetric coastal sea denial",
        FieldId::ConflictCorridors,
    ),
    (
        "Wartime conscription expands reserve infantry brigades as frontline attrition mounts",
        FieldId::ConflictCorridors,
    ),
    (
        "Artillery duels near maritime export terminal freeze commercial shipping insurance coverage",
        FieldId::ConflictCorridors,
    ),
    // =========================================================================
    // 7. INF — Info, Narrative & Legitimacy (28 clauses)
    // =========================================================================
    (
        "Deepfake disinformation campaign floods social networks ahead of disputed national election",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "State censorship agency imposes nationwide internet blackout and BGP routing shutdown",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Mass street protests erupt over contested election recount and eroding civic legitimacy",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Coordinated propaganda botnet amplifies sectarian polarization across messaging platforms",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Whistleblower leak exposes covert surveillance and sparks institutional trust crisis",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Independent newspapers shut down after defamation crackdowns and broadcast license revocations",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Foreign information warfare operation targets voter turnout with synthetic audio clips",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Polling shows record collapse in public trust toward parliament and judicial institutions",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "General strike and nationwide civic demonstrations paralyze capital demanding political reform",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Algorithmic outrage amplification deepens ideological polarization ahead of referendum vote",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Regulators throttle encrypted messaging apps during anti-corruption street demonstrations",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Fact-checkers uncover state-linked media network fabricating viral crisis narratives",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Journalist union condemns arrests of investigative reporters covering municipal graft scandal",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Populist mobilization challenges constitutional court legitimacy during heated election cycle",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Coordinated rumor panic on social media sparks misinformation wave over public utilities",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Electoral commission faces legitimacy crisis after opposition boycotts disputed parliamentary vote",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Digital firewall blocks foreign news outlets and independent civic forums nationwide",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Youth-led protest movement organizes decentralized rallies demanding media freedom",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Synthetic video impersonation of cabinet official triggers brief narrative disinformation storm",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Public broadcaster editorial purge sparks resignations and press freedom outcry",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Grassroots civic referendum coalition demands transparency after leaked lobbying transcripts",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Riot police disperse crowds protesting emergency press censorship decree in city square",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Online conspiracy narrative undermines public confidence in municipal election tallying",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Information operations bureau deploys multilingual troll farms to sway regional public opinion",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "University campus sit-ins expand into broader civil unrest over governance accountability",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Telecom shutdown cuts mobile data during disputed ballot counting sparking fraud allegations",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Polarized partisan media ecosystems deepen societal distrust and legislative deadlock",
        FieldId::InfoNarrativeLegitimacy,
    ),
    (
        "Independent election observers warn disinformation and press intimidation mar campaign fairness",
        FieldId::InfoNarrativeLegitimacy,
    ),
];

fn load_gate1_seed() -> RadiantSeed {
    if let Ok(path) = std::env::var("RADIANT_SEED_PATH") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            let bytes = std::fs::read(trimmed)
                .unwrap_or_else(|e| panic!("failed to read RADIANT_SEED_PATH {trimmed:?}: {e}"));
            return RadiantSeed::from_bytes(&bytes)
                .unwrap_or_else(|e| panic!("failed to decode RDT seed {trimmed:?}: {e:?}"));
        }
    }
    RadiantSeed::from_canonical_mechanisms(1_732_600_000)
}

#[test]
fn gate1_224_clause_8x8_dispatch_matrix() {
    assert_eq!(
        GATE1_CLAUSES.len(),
        224,
        "Gate 1 must have exactly 224 clauses"
    );
    let mut per_axis_total = [0usize; NUM_FIELDS];
    for &(_, expected) in GATE1_CLAUSES {
        per_axis_total[expected.index()] += 1;
    }
    for f in FieldId::ALL {
        assert_eq!(
            per_axis_total[f.index()],
            28,
            "Axis {:?} must have exactly 28 clauses",
            f
        );
    }

    let seed = load_gate1_seed();
    let mut confusion = [[0usize; NUM_FIELDS]; NUM_FIELDS];
    let mut per_axis_ok = [0usize; NUM_FIELDS];
    let mut total_ok = 0usize;
    let mut misses: Vec<(FieldId, FieldId, &str, [i16; NUM_FIELDS])> = Vec::new();

    for &(clause, expected) in GATE1_CLAUSES {
        let proj = seed.project_text(clause);
        assert_eq!(proj.sum_q14(), Q14_ONE, "sum_q14 != Q14_ONE on {clause:?}");
        let got = proj.primary_field();
        confusion[expected.index()][got.index()] += 1;
        if got == expected {
            per_axis_ok[expected.index()] += 1;
            total_ok += 1;
        } else {
            misses.push((expected, got, clause, proj.weights_q14));
        }
    }

    println!("\n=== GATE 1: 224-CLAUSE 8x8 AXIS DISPATCH CONFUSION MATRIX ===");
    print!("TRUE\\PRED");
    for f in FieldId::ALL {
        print!(" {:>4}", f.code());
    }
    println!(" |  ACC");
    for f in FieldId::ALL {
        let r = f.index();
        print!("{:>9}", f.code());
        for c in 0..NUM_FIELDS {
            print!(" {:>4}", confusion[r][c]);
        }
        let pct_x10 = (per_axis_ok[r] * 1000) / 28;
        println!(
            " | {:>2}/28 ({}.{}%)",
            per_axis_ok[r],
            pct_x10 / 10,
            pct_x10 % 10
        );
    }
    let glob_x10 = (total_ok * 1000) / GATE1_CLAUSES.len();
    println!(
        "GLOBAL: {total_ok}/{} ({}.{}%) | Misses: {}",
        GATE1_CLAUSES.len(),
        glob_x10 / 10,
        glob_x10 % 10,
        misses.len()
    );
    for (exp, got, clause, w) in &misses {
        println!(
            "  MISS [exp={} got={}]: {:?} | {:?}",
            exp.code(),
            got.code(),
            clause,
            w
        );
    }

    // Gate 1 empirical thresholds: >= 92% global (207/224) and >= 88% per axis (25/28).
    assert!(
        total_ok * 100 >= 92 * GATE1_CLAUSES.len(),
        "Gate 1 global accuracy {total_ok}/224 below 92% threshold"
    );
    for f in FieldId::ALL {
        assert!(
            per_axis_ok[f.index()] * 100 >= 88 * 28,
            "Gate 1 axis {} accuracy {}/28 below 88% threshold",
            f.code(),
            per_axis_ok[f.index()]
        );
    }
}

#[test]
fn gate1_yemen_sudan_and_zero_geo_bias_invariants() {
    let seed = load_gate1_seed();

    let yemen = seed.project_text("Yemen war blocks food and medicine");
    assert_eq!(yemen.primary_field(), FieldId::ConflictCorridors);
    assert_eq!(yemen.weight_q14(FieldId::GeopoliticsStatecraft), 0);

    let sudan = seed.project_text("Sudan civil war displaces millions and halts grain harvest");
    assert_eq!(sudan.primary_field(), FieldId::ConflictCorridors);
    assert_eq!(sudan.weight_q14(FieldId::GeopoliticsStatecraft), 0);

    // Zero Earth-map / country-name parochialism: country mentions alone must never inject GEO.
    let non_geo_country_clauses = [
        (
            "Brazil drought slashes maize and wheat harvest",
            FieldId::ClimateWaterFood,
        ),
        (
            "India grid blackout hits regional power substations",
            FieldId::EnergyMaterials,
        ),
        (
            "Japan central bank adjusts interest rates and bond yields",
            FieldId::EconomyMonetary,
        ),
        (
            "Kenya hospital clinics expand cholera vaccine campaign",
            FieldId::DemographicsBioHealth,
        ),
        (
            "Germany semiconductor foundry accelerates EUV wafer output",
            FieldId::AiSpace,
        ),
        (
            "Indonesia naval blockade halts shipping in strait",
            FieldId::ConflictCorridors,
        ),
    ];
    for (clause, expected) in non_geo_country_clauses {
        let p = seed.project_text(clause);
        assert_eq!(p.primary_field(), expected, "failed on {clause:?}");
        assert_eq!(
            p.weight_q14(FieldId::GeopoliticsStatecraft),
            0,
            "country mention leaked GEO mass on {clause:?}: {:?}",
            p.weights_q14
        );
    }
}

#[test]
fn gate1_roundtrip_codec_and_uniform_fallback_parity() {
    let seed = load_gate1_seed();
    let wire = seed.to_bytes();
    let decoded = RadiantSeed::from_bytes(&wire).expect("RDT_SD01 decode");

    // Bit-exact projection parity across all 224 clauses after binary codec round-trip.
    for &(clause, _) in GATE1_CLAUSES {
        assert_eq!(
            decoded.project_text(clause),
            seed.project_text(clause),
            "codec round-trip drift on {clause:?}"
        );
    }

    // Zero-signal fallback must remain exact uniform.
    assert_eq!(
        decoded.project_text("zxqv plmrk blorp"),
        FieldProjection::uniform()
    );
    assert_eq!(decoded.project_text(""), FieldProjection::uniform());
}

#[test]
fn gate1_zero_contamination_sport_and_celebrity_noise() {
    let seed = load_gate1_seed();
    let noise_headlines = [
        "Celebrity couple announces birth of twin boys ahead of film premiere",
        "Pop singer and actor welcome newborn baby girl after surprise wedding",
        "Celebrity couple shares first family photo after welcoming baby boy",
        "Hollywood actor marries fashion model at lakeside villa ceremony",
        "Manchester United wins Premier League derby with late penalty goal",
        "Baseball pitcher throws third consecutive strike to seal playoff series",
        "Star striker signs five-year contract transfer with Madrid football club",
        "Youth soccer academy players advance to regional cup semifinals",
        "Airline flight delayed three hours after luggage conveyor belt jam",
        "Pop star announces summer stadium tour and album release dates",
        "Celebrity chef opens vegan bistro serving artisanal pasta and sourdough",
        "Olympic sprinter breaks track record in hundred-meter final",
        "Tennis champion advances to quarterfinals after three-set victory",
        "Basketball guard scores forty points in overtime win against rivals",
        "Formula One driver grabs pole position in rainy qualifying session",
        "World Cup referee awards corner kick during stoppage time thriller",
    ];
    for headline in noise_headlines {
        let proj = seed.project_text(headline);
        assert_eq!(
            proj,
            FieldProjection::uniform(),
            "NOISE CONTAMINATION on {headline:?} -> {:?} ({:?})",
            proj.primary_field(),
            proj.weights_q14
        );
    }
}

#[test]
fn gate1_su2_analog_null_similarity_distribution() {
    let seed = load_gate1_seed();
    if seed.analogs.is_empty() {
        println!("SU(2)^256 analog null check: 0 analogs in canonical seed (skipped)");
        return;
    }

    let fmt_pct = |q14: i32| -> String {
        let x10 = (q14.max(0) as i64 * 1_000) / (Q14_ONE as i64);
        format!("{}.{}%", x10 / 10, x10 % 10)
    };
    let summarize = |tag: &str, vals: &mut Vec<i32>| {
        vals.sort_unstable();
        let n = vals.len();
        let p50 = vals[n / 2];
        let p90 = vals[(n * 90).min((n - 1) * 100) / 100];
        let p95 = vals[(n * 95).min((n - 1) * 100) / 100];
        let max_v = vals[n - 1];
        println!(
            "  {tag:24} (n={n:3}): p50={p50:5} ({:>5}) | p90={p90:5} ({:>5}) | p95={p95:5} ({:>5}) | max={max_v:5} ({:>5})",
            fmt_pct(p50),
            fmt_pct(p90),
            fmt_pct(p95),
            fmt_pct(max_v),
        );
    };

    println!(
        "\n=== SU(2)^256 ANALOG SIMILARITY DISTRIBUTION (pool = {} analogs) ===",
        seed.analogs.len()
    );

    // 1. Calm equilibrium field centroids (fallback query when no live snippet exists)
    let mut centroid_sims = Vec::with_capacity(NUM_FIELDS);
    for f in FieldId::ALL {
        let q = seed.genome.field_centroids[f.index()];
        if let Some(&(idx, sim)) = seed.nearest_analogs(&q, 1).first() {
            assert!(sim as i32 <= Q14_ONE);
            centroid_sims.push(sim as i32);
            println!(
                "    centroid {:>3} -> sim={:5} ({:>5}) | {:?}",
                f.code(),
                sim,
                fmt_pct(sim as i32),
                seed.analog_label(idx).unwrap_or("")
            );
        }
    }
    summarize("field_centroids", &mut centroid_sims);

    // 2. Unrelated calm / off-domain headlines (true semantic null)
    let null_texts = [
        "Local botanical garden opens spring tulip exhibition for weekend visitors",
        "Municipal library extends evening reading hours and adds digital catalog",
        "Regional museum restores nineteenth century ceramic vessels for autumn display",
        "Amateur astronomers gather on hilltop for annual meteor shower viewing",
        "City bakery launches seasonal chestnut bread at neighborhood farmers market",
        "Historic wooden bridge reopens to pedestrians after carpentry refurbishment",
        "University orchestra performs classical symphony in renovated concert hall",
        "Coastal aquarium welcomes rescued sea turtles to rehabilitation pool",
        "Architectural archive digitizes blueprints of early railway stations",
        "Mountain trail volunteers clear fallen pine branches before hiking season",
        "Independent cinema hosts retrospective of silent era European films",
        "Neighborhood choir rehearses winter repertoire at community center",
        "School robotics club builds line following rover for regional showcase",
        "Pottery studio introduces weekend wheel throwing classes for beginners",
        "Public park plants three hundred oak saplings along riverside walkway",
        "Harbor lighthouse museum opens new maritime navigation exhibit",
    ];
    let mut null_sims = Vec::with_capacity(null_texts.len());
    for txt in null_texts {
        let q = encode_salient_spinor(txt);
        if let Some(&(_, sim)) = seed.nearest_analogs(&q, 1).first() {
            assert!(sim as i32 <= Q14_ONE);
            null_sims.push(sim as i32);
        }
    }
    summarize("null_unrelated_text", &mut null_sims);

    // 3. All 224 Gate-1 macro clauses (active signal distribution)
    let mut macro_sims = Vec::with_capacity(GATE1_CLAUSES.len());
    let mut top_hits: Vec<(i32, FieldId, &str, String)> = Vec::new();
    for &(clause, exp) in GATE1_CLAUSES {
        let q = encode_salient_spinor(clause);
        if let Some(&(idx, sim)) = seed.nearest_analogs(&q, 1).first() {
            assert!(sim as i32 <= Q14_ONE);
            macro_sims.push(sim as i32);
            top_hits.push((
                sim as i32,
                exp,
                clause,
                seed.analog_label(idx).unwrap_or("").to_string(),
            ));
        }
    }
    summarize("gate1_macro_clauses", &mut macro_sims);
    top_hits.sort_by(|a, b| b.0.cmp(&a.0));
    println!("  Top-5 macro clause analog matches:");
    for (sim, exp, clause, lbl) in top_hits.iter().take(5) {
        println!(
            "    sim={:5} ({:>5}) [{}] {:?} -> {:?}",
            sim,
            fmt_pct(*sim),
            exp.code(),
            &clause[..clause.len().min(54)],
            lbl
        );
    }
}
