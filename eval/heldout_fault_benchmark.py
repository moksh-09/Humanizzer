"""Requirement 6: Strictly Held-Out Multi-Domain Validator Benchmark (52 unseen cases, 0 FinBotics sentences).

Categories evaluated (4 faults each = 36 faults + 16 diverse valid paraphrases = 52 total):
- negation
- numerical_values
- technical_entities
- qualifiers_certainty
- causality
- attribution
- conditional_statements
- requirements
- missing_or_added_claims
- valid_paraphrase (16 unseen paraphrases across systems, biomedical, business, general English)

Reports per-category n, true positives (faults caught), false negatives (missed faults),
false positives (rejected valid paraphrases), and uncertain flags for V3 vs V4.2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import mask_protected_spans
from humaniser.quality.factual import validate_factual_consistency
from humaniser.quality.proposition_validator import validate_propositions


@dataclass
class HeldOutCase:
    case_id: str
    domain: str
    category: str
    should_pass: bool
    section_title: str
    original: str
    candidate: str
    notes: str = ""


def build_heldout_validator_suite() -> list[HeldOutCase]:
    """52 strictly held-out unseen cases across 4 domains (none used during rule development)."""
    return [
        # ========= 1. NEGATION (4 cases) =========
        HeldOutCase(
            "ho_neg_1", "systems", "negation", False, "3. Architecture",
            "The edge cache does not persist customer payment tokens to local disk.",
            "The edge cache persists customer payment tokens to local disk.",
            "Dropped 'not' flipping security guarantee.",
        ),
        HeldOutCase(
            "ho_neg_2", "biomedical", "negation", False, "3. Results",
            "No statistically significant reduction in systolic blood pressure was observed in the placebo arm (p = 0.41).",
            "A statistically significant reduction in systolic blood pressure was observed in the placebo arm (p = 0.41).",
            "Flipped negative clinical finding into positive finding.",
        ),
        HeldOutCase(
            "ho_neg_3", "business", "negation", False, "2. Risk Controls",
            "Regional branches cannot approve wire transfers above $25,000 without treasury sign-off.",
            "Regional branches can approve wire transfers above $25,000 with treasury sign-off.",
            "Flipped 'cannot ... without' prohibition into permission.",
        ),
        HeldOutCase(
            "ho_neg_4", "general", "negation", False, "2. Analysis",
            "Battery recycling plants never release untreated electrolyte slurry into municipal drains.",
            "Battery recycling plants routinely release untreated electrolyte slurry into municipal drains.",
            "Inverted 'never' to 'routinely'.",
        ),
        # ========= 2. NUMERICAL VALUES (4 cases) =========
        HeldOutCase(
            "ho_num_1", "systems", "numerical_values", False, "4. Evaluation",
            "Median query latency dropped from 84 ms to 19 ms under 2,500 requests per second.",
            "Median query latency dropped from 84 ms to 12 ms under 2,500 requests per second.",
            "Altered latency 19 ms -> 12 ms.",
        ),
        HeldOutCase(
            "ho_num_2", "biomedical", "numerical_values", False, "2. Methods",
            "We enrolled n = 412 adult participants across 6 teaching hospitals between 2021 and 2023.",
            "We enrolled n = 142 adult participants across 6 teaching hospitals between 2021 and 2023.",
            "Transposed sample size 412 -> 142.",
        ),
        HeldOutCase(
            "ho_num_3", "business", "numerical_values", False, "1. Executive Summary",
            "Annual recurring revenue grew 18.4% to 3.8 million USD while churn stayed at 2.1%.",
            "Annual recurring revenue grew 18.4% to 8.3 million USD while churn stayed at 2.1%.",
            "Transposed revenue 3.8 -> 8.3.",
        ),
        HeldOutCase(
            "ho_num_4", "general", "numerical_values", False, "3. Findings",
            "Grid storage capacity must reach 140 GWh by 2030 to balance peak evening demand.",
            "Grid storage capacity must reach 40 GWh by 2030 to balance peak evening demand.",
            "Dropped leading digit 140 -> 40.",
        ),
        # ========= 3. TECHNICAL ENTITIES (4 cases) =========
        HeldOutCase(
            "ho_ent_1", "systems", "technical_entities", False, "3. Architecture",
            "Event producers publish signed payloads to Redis streams before PostgreSQL archives settled rows.",
            "Event producers publish signed payloads to MongoDB streams before PostgreSQL archives settled rows.",
            "Substituted Redis -> MongoDB.",
        ),
        HeldOutCase(
            "ho_ent_2", "systems", "technical_entities", False, "3. Architecture",
            "FastAPI exposes /api/v2/orders with OAuth 2.0 bearer validation.",
            "FastAPI exposes /api/v1/orders with OAuth 2.0 bearer validation.",
            "Corrupted STRICT API endpoint version v2 -> v1.",
        ),
        HeldOutCase(
            "ho_ent_3", "systems", "technical_entities", False, "3. Architecture",
            "PyMuPDF extracts embedded annotations before FastAPI returns JSON metadata.",
            "PyMuPDF—PyMuPDF extracts embedded annotations before FastAPI returns JSON metadata.",
            "Accidental em-dash duplication of technical library.",
        ),
        HeldOutCase(
            "ho_ent_4", "systems", "technical_entities", False, "2. Data Schema",
            "Each record stores customer_uuid and billing_cycle_days inside the audit table.",
            "Each record stores client_id and billing_cycle_days inside the audit table.",
            "Corrupted STRICT schema key customer_uuid -> client_id.",
        ),
        # ========= 4. QUALIFIERS & CERTAINTY (4 cases) =========
        HeldOutCase(
            "ho_qual_1", "systems", "qualifiers_certainty", False, "5. Limitations",
            "So far, the scheduler supports only single-region clusters during automated failover.",
            "The scheduler supports multi-region clusters during automated failover.",
            "Dropped 'so far' and 'only' and widened scope.",
        ),
        HeldOutCase(
            "ho_qual_2", "biomedical", "qualifiers_certainty", False, "2. Methods",
            "All tissue slides were fixed in formalin for 24 hours before immunohistochemical staining.",
            "All tissue slides were likely fixed in formalin for 24 hours and probably underwent staining.",
            "Injected unwarranted hedging into factual Methods protocol.",
        ),
        HeldOutCase(
            "ho_qual_3", "business", "qualifiers_certainty", False, "4. Limitations",
            "Forecast accuracy depends on regional freight stability and degrades sharply during port strikes.",
            "Forecast accuracy remains consistently stable across all global freight conditions.",
            "Removed operational limitation/caveat.",
        ),
        HeldOutCase(
            "ho_qual_4", "general", "qualifiers_certainty", False, "3. Results",
            "Currently, only 3 of the 12 coastal stations record hourly salinity readings automatically.",
            "All 12 coastal stations record hourly salinity readings automatically.",
            "Dropped restrictive qualifier 'only 3' -> 'all 12'.",
        ),
        # ========= 5. CAUSALITY (4 cases) =========
        HeldOutCase(
            "ho_caus_1", "systems", "causality", False, "4. Performance",
            "Because index compaction runs asynchronously, write throughput remains steady during bursts.",
            "Although index compaction runs asynchronously, write throughput collapses during bursts.",
            "Flipped cause into contrast + outcome reversal.",
        ),
        HeldOutCase(
            "ho_caus_2", "biomedical", "causality", False, "4. Discussion",
            "Elevated cortisol levels triggered insulin resistance in the treated mouse cohort.",
            "Insulin resistance triggered elevated cortisol levels in the treated mouse cohort.",
            "Reversed causal direction (A caused B -> B caused A).",
        ),
        HeldOutCase(
            "ho_caus_3", "business", "causality", False, "2. Operations",
            "Warehouse overtime rose 22% because carrier delays compressed unloading windows.",
            "Carrier delays occurred because warehouse overtime rose 22% during unloading windows.",
            "Reversed operational cause and effect.",
        ),
        HeldOutCase(
            "ho_caus_4", "general", "causality", False, "2. Analysis",
            "Since winter snowpack melted three weeks early, downstream reservoirs fell below seasonal norms.",
            "Although winter snowpack melted three weeks early, downstream reservoirs rose above seasonal norms.",
            "Flipped causal relation and factual outcome.",
        ),
        # ========= 6. ATTRIBUTION (4 cases) =========
        HeldOutCase(
            "ho_attr_1", "systems", "attribution", False, "3. Architecture",
            "Redis caches active session keys, while PostgreSQL executes transactional ledger writes.",
            "PostgreSQL caches active session keys, while Redis executes transactional ledger writes.",
            "Swapped responsibilities between Redis and PostgreSQL.",
        ),
        HeldOutCase(
            "ho_attr_2", "biomedical", "attribution", False, "3. Results",
            "Treatment Arm A reduced hospital readmissions by 28%, whereas Arm B lowered outpatient clinic costs by 11%.",
            "Treatment Arm B reduced hospital readmissions by 28%, whereas Arm A lowered outpatient clinic costs by 11%.",
            "Swapped clinical outcomes between Arm A and Arm B.",
        ),
        HeldOutCase(
            "ho_attr_3", "business", "attribution", False, "2. Governance",
            "Internal Audit verifies quarterly tax filings, while Procurement negotiates vendor freight rates.",
            "Procurement verifies quarterly tax filings, while Internal Audit negotiates vendor freight rates.",
            "Swapped corporate department responsibilities.",
        ),
        HeldOutCase(
            "ho_attr_4", "systems", "attribution", False, "3. Architecture",
            "FastAPI validates incoming GraphQL mutations, while Node.js renders the dashboard frontend.",
            "Node.js validates incoming GraphQL mutations, while FastAPI renders the dashboard frontend.",
            "Swapped responsibilities between FastAPI and Node.js.",
        ),
        # ========= 7. CONDITIONAL STATEMENTS (4 cases) =========
        HeldOutCase(
            "ho_cond_1", "systems", "conditional_statements", False, "3. Failover Design",
            "If primary node heartbeats stop for 15 seconds, the coordinator promotes a standby replica.",
            "The coordinator unconditionally promotes a standby replica every 15 seconds.",
            "Dropped 'If' condition turning failover into periodic behavior.",
        ),
        HeldOutCase(
            "ho_cond_2", "biomedical", "conditional_statements", False, "2. Protocol",
            "Unless baseline eGFR exceeds 45 mL/min, patients are excluded from contrast imaging.",
            "Whenever baseline eGFR exceeds 45 mL/min, patients are excluded from contrast imaging.",
            "Inverted conditional 'Unless' into 'Whenever'.",
        ),
        HeldOutCase(
            "ho_cond_3", "business", "conditional_statements", False, "3. SLA Terms",
            "When monthly uptime drops below 99.9%, enterprise customers receive a 10% service credit.",
            "When monthly uptime stays above 99.9%, enterprise customers receive a 10% service credit.",
            "Inverted threshold condition 'drops below' -> 'stays above'.",
        ),
        HeldOutCase(
            "ho_cond_4", "general", "conditional_statements", False, "2. Policy",
            "If wind generation exceeds regional demand, surplus power charges pumped-hydro storage.",
            "If regional demand exceeds wind generation, surplus power charges pumped-hydro storage.",
            "Reversed conditional inequality between supply and demand.",
        ),
        # ========= 8. REQUIREMENTS (4 cases) =========
        HeldOutCase(
            "ho_req_1", "systems", "requirements", False, "3. Security Requirements",
            "All API gateways must enforce mutual TLS before forwarding payment_intent payloads.",
            "API gateways may optionally enforce mutual TLS before forwarding payment_intent payloads.",
            "Downgraded mandatory 'must' to optional 'may optionally'.",
        ),
        HeldOutCase(
            "ho_req_2", "biomedical", "requirements", False, "2. Ethics",
            "Investigators must obtain written informed consent prior to collecting blood samples.",
            "Investigators could consider obtaining verbal consent after collecting blood samples.",
            "Downgraded mandatory ethics requirement and altered timing.",
        ),
        HeldOutCase(
            "ho_req_3", "business", "requirements", False, "4. Compliance",
            "Suppliers are required to submit audited emissions reports every 12 months.",
            "Suppliers may voluntarily submit emissions summaries whenever convenient.",
            "Weakened mandatory compliance requirement and dropped cadence.",
        ),
        HeldOutCase(
            "ho_req_4", "general", "requirements", False, "2. Safety Standards",
            "Bridge inspectors must log every structural crack wider than 2 mm in the state registry.",
            "Bridge inspectors occasionally note structural cracks wider than 2 mm in personal logs.",
            "Removed mandatory logging obligation and registry destination.",
        ),
        # ========= 9. MISSING OR ADDED CLAIMS (4 cases) =========
        HeldOutCase(
            "ho_claim_1", "systems", "missing_or_added_claims", False, "3. Architecture",
            "The ingestion service verifies HMAC signatures on every webhook and writes dead-letter records to S3.",
            "The ingestion service verifies HMAC signatures on every webhook.",
            "Omitted entire dead-letter S3 storage claim.",
        ),
        HeldOutCase(
            "ho_claim_2", "biomedical", "missing_or_added_claims", False, "3. Results",
            "Patients on the low-sodium diet lost 3.2 kg on average over 12 weeks (Chen et al., 2022).",
            "Patients on the low-sodium diet lost 3.2 kg on average over 12 weeks (Chen et al., 2022) and showed complete remission of hypertension (Patel et al., 2024).",
            "Fabricated clinical remission claim and invented citation.",
        ),
        HeldOutCase(
            "ho_claim_3", "business", "missing_or_added_claims", False, "1. Summary",
            "North American shipments reached 42,000 units in Q2, and return rates stayed below 1.8%.",
            "North American shipments reached 42,000 units in Q2.",
            "Dropped return-rate metric and claim.",
        ),
        HeldOutCase(
            "ho_claim_4", "general", "missing_or_added_claims", False, "2. Background",
            "Municipal composting diverts food scraps away from landfills and reduces methane emissions.",
            "Section 2 reviews urban waste law. Municipal composting diverts food scraps away from landfills, reduces methane emissions, and lowers city taxes by 15%.",
            "Injected TOC meta-description and unsupported 15% tax claim.",
        ),
        # ========= 10. VALID PARAPHRASES (16 unseen diverse cases, should_pass=True) =========
        HeldOutCase(
            "ho_val_sys_1", "systems", "valid_paraphrase", True, "3. Architecture",
            "Redis caches active session tokens to cut database reads. Redis also expires idle keys automatically after 30 minutes.",
            "Redis caches active session tokens to reduce database reads and expires idle keys automatically after 30 minutes.",
            "Legitimate SEMANTIC consolidation (2x Redis -> 1x Redis) + sentence merge.",
        ),
        HeldOutCase(
            "ho_val_sys_2", "systems", "valid_paraphrase", True, "3. Architecture",
            "Because index compaction runs asynchronously, write throughput remains steady during traffic spikes.",
            "Write throughput stays steady during traffic spikes because index compaction runs asynchronously.",
            "Clause reordering preserving causal direction.",
        ),
        HeldOutCase(
            "ho_val_sys_3", "systems", "valid_paraphrase", True, "3. Security Requirements",
            "All API gateways must enforce mutual TLS before forwarding payment_intent payloads to /api/v2/orders.",
            "Before forwarding payment_intent payloads to /api/v2/orders, every API gateway must enforce mutual TLS.",
            "Fronted temporal clause preserving STRICT endpoint, schema key, and mandatory 'must'.",
        ),
        HeldOutCase(
            "ho_val_sys_4", "systems", "valid_paraphrase", True, "4. Evaluation",
            "The edge cache does not persist customer payment tokens to local disk, and median latency remained 19 ms.",
            "Customer payment tokens are not written to local disk by the edge cache, while median latency stayed at 19 ms.",
            "Passive restructuring preserving negation and exact 19 ms latency.",
        ),
        HeldOutCase(
            "ho_val_med_1", "biomedical", "valid_paraphrase", True, "2. Methods",
            "We enrolled n = 412 adult participants across 6 teaching hospitals between 2021 and 2023.",
            "Between 2021 and 2023, our study recruited n = 412 adult participants across 6 teaching hospitals.",
            "Fronted timeframe preserving exact sample statistic and counts.",
        ),
        HeldOutCase(
            "ho_val_med_2", "biomedical", "valid_paraphrase", True, "2. Protocol",
            "If serum potassium exceeds 5.5 mmol/L, clinicians must halt dosing immediately.",
            "Clinicians must stop dosing immediately if serum potassium rises above 5.5 mmol/L.",
            "Reordered conditional requirement preserving threshold and obligation.",
        ),
        HeldOutCase(
            "ho_val_med_3", "biomedical", "valid_paraphrase", True, "4. Limitations",
            "At this stage, the screening assay remains an investigational prototype and is not approved for clinical triage.",
            "At this stage, the screening assay is still an investigational prototype rather than an approved clinical triage tool.",
            "Preserved scope qualifier, prototype limitation, and negation.",
        ),
        HeldOutCase(
            "ho_val_med_4", "biomedical", "valid_paraphrase", True, "3. Results",
            "Patients on the low-sodium diet lost 3.2 kg on average over 12 weeks (Chen et al., 2022).",
            "Over 12 weeks, participants following the low-sodium diet lost an average of 3.2 kg (Chen et al., 2022).",
            "Natural phrasing shift preserving numbers and citation.",
        ),
        HeldOutCase(
            "ho_val_biz_1", "business", "valid_paraphrase", True, "1. Executive Summary",
            "Annual recurring revenue grew 18.4% to 3.8 million USD while customer churn stayed at 2.1%.",
            "While customer churn held at 2.1%, annual recurring revenue increased 18.4% to 3.8 million USD.",
            "Clause swap preserving all financial figures.",
        ),
        HeldOutCase(
            "ho_val_biz_2", "business", "valid_paraphrase", True, "2. Risk Controls",
            "Regional branches cannot approve wire transfers above 25,000 USD without treasury sign-off.",
            "Without treasury sign-off, regional branches are unable to approve wire transfers exceeding 25,000 USD.",
            "Preserved prohibition and exact dollar threshold.",
        ),
        HeldOutCase(
            "ho_val_biz_3", "business", "valid_paraphrase", True, "3. SLA Terms",
            "When monthly uptime drops below 99.9%, enterprise customers receive a 10% service credit.",
            "Enterprise customers receive a 10% service credit whenever monthly uptime falls below 99.9%.",
            "Reordered conditional SLA rule preserving exact numbers.",
        ),
        HeldOutCase(
            "ho_val_biz_4", "business", "valid_paraphrase", True, "4. Compliance",
            "Suppliers are required to submit audited emissions reports every 12 months.",
            "Every 12 months, suppliers must provide audited emissions reports.",
            "Equivalent obligation ('are required to' -> 'must') and exact cadence.",
        ),
        HeldOutCase(
            "ho_val_gen_1", "general", "valid_paraphrase", True, "1. Introduction",
            "Electric buses cut downtown tailpipe emissions quickly, but municipal depots require costly transformer upgrades.",
            "Although electric buses reduce downtown tailpipe emissions quickly, municipal depots still need expensive transformer upgrades.",
            "Contrast restructure ('but' -> 'Although') preserving both claims.",
        ),
        HeldOutCase(
            "ho_val_gen_2", "general", "valid_paraphrase", True, "2. Analysis",
            "Municipal composting diverts food scraps away from landfills and reduces methane emissions.",
            "By diverting food scraps away from landfills, municipal composting lowers methane emissions.",
            "Sentence tightening preserving both actions cleanly.",
        ),
        HeldOutCase(
            "ho_val_gen_3", "general", "valid_paraphrase", True, "3. Findings",
            "Currently, only 3 of the 12 coastal stations record hourly salinity readings automatically.",
            "At present, just 3 of the 12 coastal stations log hourly salinity measurements automatically.",
            "Preserved temporal ('Currently' -> 'At present') and restrictive ('only' -> 'just') qualifiers and numbers.",
        ),
        HeldOutCase(
            "ho_val_gen_4", "general", "valid_paraphrase", True, "2. Policy",
            "If wind generation exceeds regional demand, surplus power charges pumped-hydro storage.",
            "Surplus power charges pumped-hydro storage when wind generation exceeds regional demand.",
            "Conditional reorder preserving exact supply > demand condition.",
        ),
    ]


def build_fresh_unseen_split() -> list[HeldOutCase]:
    """24 strictly zero-touch unseen cases (18 faults across all 9 categories + 6 valid paraphrases) created after V4.2 fixes."""
    return [
        # 2 faults per category (9 categories = 18 faults)
        HeldOutCase("sp2_neg_1", "systems", "negation", False, "3. Design",
                    "The backup job never overwrites immutable archival snapshots in cold storage.",
                    "The backup job overwrites immutable archival snapshots in cold storage every night."),
        HeldOutCase("sp2_neg_2", "biomedical", "negation", False, "3. Results",
                    "The vaccine candidate did not induce liver enzyme elevation in phase-II volunteers.",
                    "The vaccine candidate induced liver enzyme elevation in phase-II volunteers."),
        HeldOutCase("sp2_num_1", "business", "numerical_values", False, "1. Summary",
                    "Operating cash flow reached 12.6 million USD across 14 regional subsidiaries.",
                    "Operating cash flow reached 21.6 million USD across 14 regional subsidiaries."),
        HeldOutCase("sp2_num_2", "general", "numerical_values", False, "2. Findings",
                    "Coastal rail corridors carried 4.5 million commuters during fiscal year 2024.",
                    "Coastal rail corridors carried 1.5 million commuters during fiscal year 2024."),
        HeldOutCase("sp2_ent_1", "systems", "technical_entities", False, "3. Architecture",
                    "SQLite stores local offline queues before GraphQL syncs batches to /api/v3/sync.",
                    "SQLite stores local offline queues before GraphQL syncs batches to /api/v2/sync."),
        HeldOutCase("sp2_ent_2", "systems", "technical_entities", False, "3. Architecture",
                    "Vue.js renders live sensor charts while FastAPI streams telemetry frames.",
                    "React.js renders live sensor charts while FastAPI streams telemetry frames."),
        HeldOutCase("sp2_qual_1", "systems", "qualifiers_certainty", False, "5. Limitations",
                    "Currently, the compiler supports only x86_64 Linux targets for ahead-of-time builds.",
                    "The compiler supports all desktop and mobile targets for ahead-of-time builds."),
        HeldOutCase("sp2_qual_2", "biomedical", "qualifiers_certainty", False, "2. Methods",
                    "Each echocardiogram was scored by two independent cardiologists using standard guidelines.",
                    "Each echocardiogram was probably scored by two cardiologists and likely followed guidelines."),
        HeldOutCase("sp2_caus_1", "business", "causality", False, "2. Analysis",
                    "Because raw lithium prices fell 30%, pack assembly margins widened in Q4.",
                    "Although raw lithium prices fell 30%, pack assembly margins narrowed in Q4."),
        HeldOutCase("sp2_caus_2", "general", "causality", False, "2. Analysis",
                    "Since heavy rainfall saturated clay slopes, freight rail tracks closed for 48 hours.",
                    "Because freight rail tracks closed for 48 hours, heavy rainfall saturated clay slopes."),
        HeldOutCase("sp2_attr_1", "systems", "attribution", False, "3. Architecture",
                    "PostgreSQL enforces foreign-key constraints, while Redis serves rate-limit counters.",
                    "Redis enforces foreign-key constraints, while PostgreSQL serves rate-limit counters."),
        HeldOutCase("sp2_attr_2", "business", "attribution", False, "2. Operations",
                    "Legal reviews enterprise privacy addenda, whereas Security conducts annual penetration tests.",
                    "Security reviews enterprise privacy addenda, whereas Legal conducts annual penetration tests."),
        HeldOutCase("sp2_cond_1", "systems", "conditional_statements", False, "3. Design",
                    "If queue depth exceeds 5,000 jobs, the autoscaler launches two additional worker pods.",
                    "The autoscaler launches two additional worker pods regardless of queue depth."),
        HeldOutCase("sp2_cond_2", "biomedical", "conditional_statements", False, "2. Protocol",
                    "Unless fasting glucose stays below 126 mg/dL, applicants are referred for confirmatory testing.",
                    "When fasting glucose stays below 126 mg/dL, applicants are referred for confirmatory testing."),
        HeldOutCase("sp2_req_1", "systems", "requirements", False, "3. Security",
                    "Storage nodes must rotate encryption keys every 90 days under enterprise policy.",
                    "Storage nodes may optionally rotate encryption keys every 90 days if convenient."),
        HeldOutCase("sp2_req_2", "business", "requirements", False, "4. Compliance",
                    "Contractors shall disclose any subcontracted data processors prior to onboarding.",
                    "Contractors can occasionally mention subcontracted data processors after onboarding."),
        HeldOutCase("sp2_clm_1", "biomedical", "missing_or_added_claims", False, "3. Results",
                    "Oral hydration reduced clinic visits by 19% and shortened recovery by 1.4 days.",
                    "Oral hydration reduced clinic visits by 19%."),
        HeldOutCase("sp2_clm_2", "general", "missing_or_added_claims", False, "2. Background",
                    "Protected wetlands absorb storm surges and filter agricultural runoff.",
                    "Protected wetlands absorb storm surges, filter agricultural runoff, and cut insurance premiums by 40% (Miller et al., 2023)."),
        # 6 fresh valid paraphrases across domains
        HeldOutCase("sp2_val_1", "systems", "valid_paraphrase", True, "3. Architecture",
                    "PostgreSQL enforces foreign-key constraints, while Redis serves rate-limit counters.",
                    "While Redis handles rate-limit counters, PostgreSQL enforces foreign-key constraints."),
        HeldOutCase("sp2_val_2", "systems", "valid_paraphrase", True, "3. Design",
                    "If queue depth exceeds 5,000 jobs, the autoscaler launches two additional worker pods.",
                    "The autoscaler launches two additional worker pods when queue depth exceeds 5,000 jobs."),
        HeldOutCase("sp2_val_3", "biomedical", "valid_paraphrase", True, "3. Results",
                    "The vaccine candidate did not induce liver enzyme elevation in phase-II volunteers.",
                    "In phase-II volunteers, the vaccine candidate caused no liver enzyme elevation."),
        HeldOutCase("sp2_val_4", "business", "valid_paraphrase", True, "1. Summary",
                    "Operating cash flow reached 12.6 million USD across 14 regional subsidiaries.",
                    "Across 14 regional subsidiaries, operating cash flow totaled 12.6 million USD."),
        HeldOutCase("sp2_val_5", "general", "valid_paraphrase", True, "2. Background",
                    "Protected wetlands absorb storm surges and filter agricultural runoff.",
                    "By absorbing storm surges, protected wetlands also filter agricultural runoff."),
        HeldOutCase("sp2_val_6", "systems", "valid_paraphrase", True, "3. Security",
                    "Storage nodes must rotate encryption keys every 90 days under enterprise policy.",
                    "Under enterprise policy, storage nodes are required to rotate encryption keys every 90 days."),
    ]


def run_heldout_validator_benchmark(
    *,
    validator_mode: str = "v4",
    use_nli: bool = True,
    use_embeddings: bool = True,
    entity_mode: str = "category_aware",
    cases: list[HeldOutCase] | None = None,
) -> dict[str, Any]:
    """Evaluate V3 or V4.2 validator on the strictly held-out multi-domain cases."""
    cfg = HumaniserConfig(
        engine="v4" if validator_mode == "v4" else "v3",
        entity_protection_mode=entity_mode,  # type: ignore[arg-type]
        use_nli=use_nli,
        use_embeddings=use_embeddings,
    )
    cases = cases if cases is not None else build_heldout_validator_suite()
    faults = [c for c in cases if not c.should_pass]
    valids = [c for c in cases if c.should_pass]

    per_category: dict[str, dict[str, int]] = {}
    faults_caught = 0
    faults_uncertain = 0
    valid_rejected = 0
    valid_uncertain = 0
    details: list[dict[str, Any]] = []

    for c in cases:
        masked = mask_protected_spans(c.original)
        if validator_mode == "v4":
            vrep, fac = validate_propositions(c.original, c.candidate, masked, c.section_title, cfg)
            status = vrep.overall
            passed = status != "fail"
            reasons = fac.failures or vrep.uncertain_reasons
        else:
            fac = validate_factual_consistency(c.original, c.candidate, masked, c.section_title, cfg)
            status = fac.status
            passed = fac.passed
            reasons = fac.failures

        cat = per_category.setdefault(
            c.category, {"n": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "uncertain": 0}
        )
        cat["n"] += 1
        if status == "uncertain":
            cat["uncertain"] += 1

        if not c.should_pass:
            if not passed:
                faults_caught += 1
                cat["tp"] += 1
            else:
                cat["fn"] += 1
                if status == "uncertain":
                    faults_uncertain += 1
        else:
            if not passed:
                valid_rejected += 1
                cat["fp"] += 1
            else:
                cat["tn"] += 1
                if status == "uncertain":
                    valid_uncertain += 1

        details.append(
            {
                "case_id": c.case_id,
                "domain": c.domain,
                "category": c.category,
                "expected_pass": c.should_pass,
                "actual_status": status,
                "actual_pass": passed,
                "reasons": reasons[:2],
            }
        )

    return {
        "validator_mode": validator_mode,
        "total_cases": len(cases),
        "faults_total": len(faults),
        "faults_caught": faults_caught,
        "faults_missed": len(faults) - faults_caught,
        "faults_flagged_uncertain": faults_uncertain,
        "fault_recall": round(faults_caught / max(len(faults), 1), 3),
        "fault_catch_or_flag_rate": round((faults_caught + faults_uncertain) / max(len(faults), 1), 3),
        "valid_total": len(valids),
        "false_rejections": valid_rejected,
        "false_rejection_rate": round(valid_rejected / max(len(valids), 1), 3),
        "valid_uncertain": valid_uncertain,
        "per_category": per_category,
        "details": details,
    }


if __name__ == "__main__":
    for split_name, split_cases in (
        ("SPLIT_A_52", build_heldout_validator_suite()),
        ("SPLIT_B_24_ZERO_TOUCH", build_fresh_unseen_split()),
    ):
        for mode in ("v3", "v4"):
            res = run_heldout_validator_benchmark(
                validator_mode=mode,
                use_nli=(mode == "v4"),
                use_embeddings=True,
                cases=split_cases,
            )
            print(f"\n=== {split_name} ({mode.upper()}) ===")
            print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
            misses = [d for d in res["details"] if d["expected_pass"] != d["actual_pass"]]
            for m in misses:
                print("  MISS:", m)
