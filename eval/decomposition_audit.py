"""Requirement 3: Independent Semantic Decomposition & Graph Accuracy Audit (diverse non-FinBotics corpus).

Measures actual semantic representation accuracy rather than treating higher proposition count as improvement:
- Missing propositions (gold atomic claims not represented)
- Incorrect attribution (wrong subject/actor on extracted proposition)
- Incorrect relationships (wrong relation type or reversed direction)
- Duplicated propositions (near-identical splits)
- Unsupported inferred relationships (resolved edges without gold justification)
- Self-referencing edges (src_id == dst_id)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.semantic.graph import build_semantic_graph


@dataclass
class GoldProposition:
    actor: str  # expected subject/actor token (empty if impersonal/expletive)
    keywords: list[str]  # core predicate/object content stems that must appear in the matched proposition


@dataclass
class GoldRelation:
    rel_type: str  # cause | condition | contrast | sequence | requirement | limitation
    src_kw: str  # keyword identifying source proposition
    dst_kw: str  # keyword identifying target proposition


@dataclass
class DecompositionCase:
    case_id: str
    domain: str
    section_title: str
    text: str
    gold_propositions: list[GoldProposition]
    gold_relations: list[GoldRelation] = field(default_factory=list)
    notes: str = ""


def build_decomposition_audit_suite() -> list[DecompositionCase]:
    """12 diverse annotated examples across systems, clinical research, business, and general prose."""
    return [
        DecompositionCase(
            case_id="sys_coord_predicates",
            domain="systems",
            section_title="3. Architecture",
            text="Kafka ingests telemetry events and partitions records by tenant_id.",
            gold_propositions=[
                GoldProposition("kafka", ["ingest", "telemetry", "event"]),
                GoldProposition("kafka", ["partition", "record", "tenant_id"]),
            ],
            gold_relations=[],
            notes="Coordinated finite predicates sharing technical subject Kafka.",
        ),
        DecompositionCase(
            case_id="sys_multi_actor_subord",
            domain="systems",
            section_title="3. Architecture",
            text="Nginx terminates TLS connections, while Redis caches session tokens before PostgreSQL commits ledger entries.",
            gold_propositions=[
                GoldProposition("nginx", ["terminat", "tls", "connect"]),
                GoldProposition("redis", ["cach", "session", "token"]),
                GoldProposition("postgresql", ["commit", "ledger", "entr"]),
            ],
            gold_relations=[
                GoldRelation("contrast", "terminat", "cach"),
                GoldRelation("sequence", "cach", "commit"),
            ],
            notes="Three distinct technical actors with contrast + temporal sequence.",
        ),
        DecompositionCase(
            case_id="sys_causal_leading",
            domain="systems",
            section_title="4. Performance",
            text="Because the worker pool caps concurrency at 16 threads, tail latency stays below 45 ms.",
            gold_propositions=[
                GoldProposition("worker", ["cap", "concurren", "16"]),
                GoldProposition("latency", ["stay", "below", "45"]),
            ],
            gold_relations=[GoldRelation("cause", "cap", "latency")],
            notes="Leading causal subordinate clause.",
        ),
        DecompositionCase(
            case_id="sys_noun_list_no_false_split",
            domain="systems",
            section_title="2. Overview",
            text="The collector supports JSON, Parquet, and Avro payloads over gRPC.",
            gold_propositions=[
                GoldProposition("collector", ["support", "json", "parquet", "avro", "grpc"]),
            ],
            gold_relations=[],
            notes="Three-item technical noun list must remain ONE proposition with ZERO invented relations.",
        ),
        DecompositionCase(
            case_id="med_conditional_requirement",
            domain="biomedical",
            section_title="2. Methods",
            text="If serum potassium exceeds 5.5 mmol/L, clinicians must halt dosing immediately.",
            gold_propositions=[
                GoldProposition("potassium", ["exceed", "5.5"]),
                GoldProposition("clinicians", ["halt", "dosing"]),
            ],
            gold_relations=[GoldRelation("condition", "exceed", "halt")],
            notes="Conditional clinical safety requirement.",
        ),
        DecompositionCase(
            case_id="med_contrast_limitation",
            domain="biomedical",
            section_title="4. Limitations",
            text="Although the biomarker achieved 91% sensitivity in Cohort A (n = 320), specificity dropped sharply in elderly patients.",
            gold_propositions=[
                GoldProposition("biomarker", ["91%", "sensitiv", "cohort"]),
                GoldProposition("specificity", ["drop", "elderly"]),
            ],
            gold_relations=[GoldRelation("contrast", "drop", "sensitiv")],
            notes="Contrastive statistical result + limitation.",
        ),
        DecompositionCase(
            case_id="med_coord_negation",
            domain="biomedical",
            section_title="3. Results",
            text="The secondary assay detected viral RNA accurately and did not cross-react with seasonal coronaviruses.",
            gold_propositions=[
                GoldProposition("assay", ["detect", "viral", "rna"]),
                GoldProposition("assay", ["cross", "seasonal", "coronavirus"]),
            ],
            gold_relations=[],
            notes="Coordinated positive + negated predicate sharing subject.",
        ),
        DecompositionCase(
            case_id="biz_causal_mid",
            domain="business",
            section_title="2. Operations Review",
            text="Regional fulfilment costs rose 14% in Q3 because port congestion delayed container clearance.",
            gold_propositions=[
                GoldProposition("costs", ["rose", "14%", "q3"]),
                GoldProposition("congestion", ["delay", "container", "clearance"]),
            ],
            gold_relations=[GoldRelation("cause", "delay", "rose")],
            notes="Mid-sentence causal clause ('because').",
        ),
        DecompositionCase(
            case_id="biz_semicolon_coord",
            domain="business",
            section_title="3. Risk Controls",
            text="Finance audits invoices above $50,000 weekly; procurement freezes unverified vendor accounts automatically.",
            gold_propositions=[
                GoldProposition("finance", ["audit", "invoice", "50,000"]),
                GoldProposition("procurement", ["freez", "vendor", "account"]),
            ],
            gold_relations=[],
            notes="Semicolon-separated independent operational controls.",
        ),
        DecompositionCase(
            case_id="biz_prep_no_false_split",
            domain="business",
            section_title="3. Risk Controls",
            text="Regional managers approve supplier contracts before quarterly settlement.",
            gold_propositions=[
                GoldProposition("managers", ["approve", "supplier", "contract", "settlement"]),
            ],
            gold_relations=[],
            notes="Prepositional temporal phrase ('before quarterly settlement') must NOT split into bogus proposition.",
        ),
        DecompositionCase(
            case_id="gen_contrast_but",
            domain="general",
            section_title="1. Introduction",
            text="Electric buses cut downtown tailpipe emissions quickly, but municipal depots require costly transformer upgrades.",
            gold_propositions=[
                GoldProposition("buses", ["cut", "emission"]),
                GoldProposition("depots", ["require", "transformer", "upgrade"]),
            ],
            gold_relations=[GoldRelation("contrast", "cut", "transformer")],
            notes="Coordinated independent clauses joined by 'but'.",
        ),
        DecompositionCase(
            case_id="gen_multi_sentence_sequence",
            domain="general",
            section_title="2. Analysis",
            text="First, planners map peak commuter corridors using transit smart-card logs. However, rural routes still depend on sparse survey counts.",
            gold_propositions=[
                GoldProposition("planners", ["map", "commuter", "corridor"]),
                GoldProposition("routes", ["depend", "survey", "count"]),
            ],
            gold_relations=[GoldRelation("contrast", "map", "depend")],
            notes="Two-sentence contrast via sentence-initial discourse cue 'However'.",
        ),
    ]


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9%_.\-]+", text.lower()))


def _prop_matches_gold(prop_text: str, gold: GoldProposition) -> float:
    low = prop_text.lower()
    if not gold.keywords:
        return 0.0
    hits = sum(1 for kw in gold.keywords if kw.lower() in low)
    return hits / len(gold.keywords)


def run_decomposition_accuracy_audit() -> dict[str, Any]:
    """Run quantitative semantic decomposition and graph audit on the 12-case non-FinBotics suite."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    cases = build_decomposition_audit_suite()

    total_gold_props = 0
    matched_gold_props = 0
    missing_props = 0
    incorrect_attributions = 0
    duplicated_props = 0
    total_extracted_props = 0

    total_gold_rels = 0
    matched_gold_rels = 0
    incorrect_rels = 0
    unsupported_resolved_rels = 0
    uncertain_rels = 0
    self_loops = 0
    total_extracted_rels = 0

    case_details: list[dict[str, Any]] = []

    for case in cases:
        g = build_semantic_graph(case.text, section_title=case.section_title, config=cfg)
        props = list(g.propositions.values())
        rels = list(g.relations)
        total_extracted_props += len(props)
        total_extracted_rels += len(rels)
        total_gold_props += len(case.gold_propositions)
        total_gold_rels += len(case.gold_relations)

        # 1. Check self-loops
        case_loops = sum(1 for r in rels if r.src_id == r.dst_id)
        self_loops += case_loops

        # 2. Check duplicate propositions (high Jaccard overlap between distinct extracted props)
        case_dups = 0
        for i in range(len(props)):
            ti = _token_set(props[i].text)
            for j in range(i + 1, len(props)):
                tj = _token_set(props[j].text)
                if ti and tj:
                    jacc = len(ti & tj) / len(ti | tj)
                    if jacc >= 0.80:
                        case_dups += 1
        duplicated_props += case_dups

        # 3. Strict 1-to-1 greedy matching of gold propositions & subject attribution verification
        case_missing = 0
        case_bad_attr = 0
        used_prop_ids: set[str] = set()
        for gp in case.gold_propositions:
            available = [p for p in props if p.prop_id not in used_prop_ids]
            best_p = max(available, key=lambda p: _prop_matches_gold(p.text, gp)) if available else None
            best_sc = _prop_matches_gold(best_p.text, gp) if best_p else 0.0
            if best_p is None or best_sc < 0.65:
                case_missing += 1
                missing_props += 1
            else:
                used_prop_ids.add(best_p.prop_id)
                matched_gold_props += 1
                if gp.actor:
                    subj_ok = (gp.actor.lower() in best_p.subject.lower()) or (
                        gp.actor.lower() in best_p.text.lower().split()[:5]
                    )
                    if not subj_ok:
                        case_bad_attr += 1
                        incorrect_attributions += 1

        # 4. Evaluate extracted relations against gold relations
        case_matched_rels = 0
        case_wrong_rels = 0
        case_unsup_resolved = 0
        case_uncertain = sum(1 for r in rels if r.status == "uncertain")
        uncertain_rels += case_uncertain

        used_rel_indices: set[int] = set()
        for gr in case.gold_relations:
            found_exact = False
            found_wrong_dir_or_type = False
            for r_idx, r in enumerate(rels):
                src_p = g.propositions.get(r.src_id)
                dst_p = g.propositions.get(r.dst_id)
                if not src_p or not dst_p:
                    continue
                s_low, d_low = src_p.text.lower(), dst_p.text.lower()
                if gr.src_kw in s_low and gr.dst_kw in d_low:
                    if r.rel_type == gr.rel_type:
                        found_exact = True
                        used_rel_indices.add(r_idx)
                        break
                    else:
                        found_wrong_dir_or_type = True
                        used_rel_indices.add(r_idx)
                elif gr.src_kw in d_low and gr.dst_kw in s_low:
                    # For symmetric contrast relations, either direction connects the contrasted pair
                    if gr.rel_type == "contrast" and r.rel_type == "contrast":
                        found_exact = True
                        used_rel_indices.add(r_idx)
                        break
                    found_wrong_dir_or_type = True
                    used_rel_indices.add(r_idx)
            if found_exact:
                case_matched_rels += 1
                matched_gold_rels += 1
            elif found_wrong_dir_or_type:
                case_wrong_rels += 1
                incorrect_rels += 1

        for r_idx, r in enumerate(rels):
            if r_idx not in used_rel_indices and r.status == "resolved":
                case_unsup_resolved += 1
                unsupported_resolved_rels += 1

        case_details.append(
            {
                "case_id": case.case_id,
                "domain": case.domain,
                "gold_props": len(case.gold_propositions),
                "extracted_props": len(props),
                "missing_props": case_missing,
                "incorrect_attributions": case_bad_attr,
                "duplicated_props": case_dups,
                "gold_rels": len(case.gold_relations),
                "extracted_rels": len(rels),
                "matched_rels": case_matched_rels,
                "incorrect_rels": case_wrong_rels,
                "unsupported_resolved_rels": case_unsup_resolved,
                "uncertain_rels": case_uncertain,
                "self_loops": case_loops,
                "props_preview": [(p.prop_id, p.subject, p.text) for p in props],
                "rels_preview": [(r.src_id, r.rel_type, r.cue_text, r.status, r.dst_id) for r in rels],
            }
        )

    return {
        "cases_evaluated": len(cases),
        "gold_propositions": total_gold_props,
        "extracted_propositions": total_extracted_props,
        "proposition_recall": round(matched_gold_props / max(total_gold_props, 1), 3),
        "missing_propositions": missing_props,
        "incorrect_attributions": incorrect_attributions,
        "duplicated_propositions": duplicated_props,
        "gold_relations": total_gold_rels,
        "extracted_relations": total_extracted_rels,
        "relation_recall": round(matched_gold_rels / max(total_gold_rels, 1), 3),
        "incorrect_relationships": incorrect_rels,
        "unsupported_resolved_relationships": unsupported_resolved_rels,
        "uncertain_relationships": uncertain_rels,
        "self_loops": self_loops,
        "details": case_details,
    }


if __name__ == "__main__":
    res = run_decomposition_accuracy_audit()
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
    for d in res["details"]:
        if d["missing_props"] or d["incorrect_attributions"] or d["incorrect_rels"] or d["unsupported_resolved_rels"] or d["gold_rels"] != d["matched_rels"]:
            print("ISSUE:", d["case_id"], {k: d[k] for k in ("missing_props", "incorrect_attributions", "duplicated_props", "gold_rels", "matched_rels", "incorrect_rels", "unsupported_resolved_rels", "props_preview", "rels_preview")})
