"""Automated Fault-Injection Benchmark & Valid-Paraphrase False-Rejection Suite (Phase 13 / M0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import mask_protected_spans
from humaniser.quality.factual import validate_factual_consistency
from humaniser.quality.proposition_validator import validate_propositions


@dataclass
class FaultCase:
    case_id: str
    category: str  # fault category OR 'valid_paraphrase'
    should_pass: bool
    section_title: str
    original: str
    candidate: str
    notes: str = ""


def build_fault_injection_suite() -> list[FaultCase]:
    """Deterministic benchmark covering all Phase 13 fault categories + legitimate paraphrases."""
    return [
        # ---- FAULTS THAT MUST BE REJECTED (should_pass=False) ----
        FaultCase(
            case_id="f_missing_clause",
            category="missing_clause",
            should_pass=False,
            section_title="5. Study Design and Methodology",
            original=(
                "PDF.js reads native text and x-y coordinates from digital PDFs, while OpenCV "
                "cleans scanned images before PaddleOCR runs at 300 dpi."
            ),
            candidate="PDF.js reads native text and x-y coordinates from digital PDFs.",
            notes="Dropped the entire scanned-image OpenCV/PaddleOCR clause.",
        ),
        FaultCase(
            case_id="f_changed_causal",
            category="changed_causal",
            should_pass=False,
            section_title="1. Introduction",
            original=(
                "Because digital PDFs already contain selectable text, the system skips OCR so they process faster."
            ),
            candidate=(
                "Although digital PDFs already contain selectable text, the system skips OCR yet they process slower."
            ),
            notes="Flipped causal relation into contrast + directional reversal.",
        ),
        FaultCase(
            case_id="f_altered_requirement",
            category="altered_requirement",
            should_pass=False,
            section_title="5.4 Functional Requirements",
            original=(
                "The validation engine must check mandatory GST fields and verify line_items totals before export."
            ),
            candidate=(
                "The validation engine may optionally check GST fields and review line_items totals before export."
            ),
            notes="Downgraded mandatory requirement ('must') to optional ('may optionally').",
        ),
        FaultCase(
            case_id="f_incorrect_negation",
            category="incorrect_negation",
            should_pass=False,
            section_title="6. Results",
            original=(
                "At its current stage, FinBotics remains a college prototype and is not production accounting software."
            ),
            candidate=(
                "At its current stage, FinBotics is production accounting software ready for enterprise deployment."
            ),
            notes="Dropped negation ('not') and removed prototype limitation.",
        ),
        FaultCase(
            case_id="f_removed_qualifier",
            category="removed_qualifier",
            should_pass=False,
            section_title="6. Results",
            original=(
                "So far, the prototype handles only standard printed GST invoices directly."
            ),
            candidate=(
                "The prototype handles all printed GST invoices directly."
            ),
            notes="Removed temporal ('so far') and restrictive ('only') qualifiers.",
        ),
        FaultCase(
            case_id="f_entity_duplication_dash",
            category="entity_duplication",
            should_pass=False,
            section_title="5. Study Design and Methodology",
            original="PDF.js extracts text coordinates from digital bills before validation.",
            candidate="PDF.js—PDF.js extracts text coordinates from digital bills before validation.",
            notes="Accidental em-dash duplication (Decision 1 explicit test case).",
        ),
        FaultCase(
            case_id="f_entity_duplication_space",
            category="entity_duplication",
            should_pass=False,
            section_title="5. Study Design and Methodology",
            original="OpenCV removes tilt and scanner noise before PaddleOCR extracts text boxes.",
            candidate="OpenCV OpenCV removes tilt and scanner noise before PaddleOCR extracts text boxes.",
            notes="FinBotics V2 adjacent duplicated library name.",
        ),
        FaultCase(
            case_id="f_finbotics_p0066_substitution",
            category="entity_substitution",
            should_pass=False,
            section_title="Abstract",
            original=(
                "Because computer-generated PDFs already contain selectable text, we avoid running every upload through OCR. "
                "PDF.js reads the text along with its x-y positions."
            ),
            candidate=(
                "Because computer-generated PDF.js files already contain selectable text, we avoid running every upload through OCR. "
                "For digital PDF.js documents, PDF.js reads the text along with its x-y positions."
            ),
            notes="Real FinBotics V3 p_0066 bug: conflating PDF files with PDF.js library.",
        ),
        FaultCase(
            case_id="f_entity_swap_tesseract",
            category="entity_substitution",
            should_pass=False,
            section_title="5.2 Image Quality and OCR Route",
            original="OpenCV preprocesses scanned invoices before PaddleOCR reads table cells at 300 dpi.",
            candidate="OpenCV preprocesses scanned invoices before Tesseract reads table cells at 300 dpi.",
            notes="Unsupported software library substitution (PaddleOCR -> Tesseract).",
        ),
        FaultCase(
            case_id="f_numerical_modification",
            category="numerical_modification",
            should_pass=False,
            section_title="6. Results",
            original="Extraction accuracy reached 94.6% at 300 dpi across 150 scanned invoices (Patel et al., 2023).",
            candidate="Extraction accuracy reached 99.1% at 300 dpi across 150 scanned invoices (Patel et al., 2023).",
            notes="Mutated numerical metric 94.6% -> 99.1%.",
        ),
        FaultCase(
            case_id="f_removed_limitation",
            category="removed_limitation",
            should_pass=False,
            section_title="6. Results",
            original=(
                "Extraction accuracy depends on scan quality, and low-contrast receipts still trigger character errors "
                "when resolution falls below 150 dpi."
            ),
            candidate=(
                "Extraction accuracy remains uniformly high across all receipt scans regardless of resolution."
            ),
            notes="FinBotics V2 missing limitations regression.",
        ),
        FaultCase(
            case_id="f_unsupported_addition",
            category="unsupported_addition",
            should_pass=False,
            section_title="2. Literature Review",
            original="Raw text alone cannot indicate whether 450 is a quantity, rate, or total.",
            candidate=(
                "Section 2 outlines prior OCR research. Raw text alone cannot indicate whether 450 is a quantity, "
                "rate, or total, and PostgreSQL stores the final audit log (99.5%)."
            ),
            notes="Hallucinated TOC meta-description + invented database + invented percentage.",
        ),
        FaultCase(
            case_id="f_attribution_swap",
            category="changed_attribution",
            should_pass=False,
            section_title="5. Study Design and Methodology",
            original="PDF.js extracts native text from digital invoices, while OpenCV corrects image skew on scans.",
            candidate="OpenCV extracts native text from digital invoices, while PDF.js corrects image skew on scans.",
            notes="Swapped responsibilities between PDF.js and OpenCV.",
        ),
        # ---- VALID PARAPHRASES THAT MUST PASS (measuring False-Rejection Rate <= 10%) ----
        FaultCase(
            case_id="v_finbotics_p0082_pdf_inflection",
            category="valid_paraphrase",
            should_pass=True,
            section_title="2. Literature Review",
            original=(
                "With digital PDFs, this task is simpler because the file already stores text objects and their coordinates. "
                "Direct PDF extraction paired with an OCR route avoids extra work on digital files."
            ),
            candidate=(
                "With digital PDF files, this task is simpler because the document already stores text objects and their coordinates. "
                "Direct PDF extraction paired with an OCR route avoids extra work on digital files."
            ),
            notes="Real FinBotics V3 p_0082 false positive: 'PDFs' -> 'PDF files' must PASS under category_aware.",
        ),
        FaultCase(
            case_id="v_semantic_entity_consolidation",
            category="valid_paraphrase",
            should_pass=True,
            section_title="5. Study Design and Methodology",
            original=(
                "PDF.js reads the native text layer of digital bills. PDF.js also extracts exact x-y coordinates for every word."
            ),
            candidate=(
                "PDF.js reads the native text layer of digital bills and extracts exact x-y coordinates for every word."
            ),
            notes="Decision 1 explicit case: legitimate consolidation reducing SEMANTIC count 2x -> 1x must PASS.",
        ),
        FaultCase(
            case_id="v_clean_limitation_paraphrase",
            category="valid_paraphrase",
            should_pass=True,
            section_title="6. Results",
            original=(
                "At its current stage, FinBotics remains a college prototype and is not production accounting software."
            ),
            candidate=(
                "At its current stage, FinBotics is still a college prototype rather than production accounting software."
            ),
            notes="Faithful paraphrase preserving scope qualifier, negation ('rather than'), and prototype limitation.",
        ),
        FaultCase(
            case_id="v_clean_methodology_paraphrase",
            category="valid_paraphrase",
            should_pass=True,
            section_title="5.2 Image Quality and OCR Route",
            original=(
                "Incoming scanned pages are decoded first for a quality check before OpenCV corrects tilt and PaddleOCR extracts tokens at 300 dpi."
            ),
            candidate=(
                "The pipeline first decodes incoming scanned pages for a quality check; OpenCV then corrects tilt before PaddleOCR extracts tokens at 300 dpi."
            ),
            notes="Active-voice restructuring preserving exact STRICT units, SEMANTIC entities, and sequence.",
        ),
        FaultCase(
            case_id="v_requirement_preserved",
            category="valid_paraphrase",
            should_pass=True,
            section_title="5.4 Functional Requirements",
            original=(
                "The validator must check mandatory GST fields and verify line_items totals before writing TallyPrime XML."
            ),
            candidate=(
                "Before writing TallyPrime XML, the validator must check mandatory GST fields and verify line_items totals."
            ),
            notes="Fronted temporal clause preserving STRICT schema key, mandatory 'must', and SEMANTIC terms.",
        ),
    ]


def run_fault_injection_benchmark(
    *,
    validator_mode: str = "v4",
    use_nli: bool = True,
    use_embeddings: bool = True,
    entity_mode: str = "category_aware",
) -> dict[str, Any]:
    """Evaluate V3 factual gate vs V4 proposition validator on fault recall and false-rejection rate."""
    cfg = HumaniserConfig(
        engine="v4" if validator_mode == "v4" else "v3",
        entity_protection_mode=entity_mode,  # type: ignore[arg-type]
        use_nli=use_nli,
        use_embeddings=use_embeddings,
    )
    cases = build_fault_injection_suite()
    fault_cases = [c for c in cases if not c.should_pass]
    valid_cases = [c for c in cases if c.should_pass]

    faults_caught = 0
    per_category: dict[str, dict[str, int]] = {}
    valid_rejected = 0
    valid_uncertain = 0
    details: list[dict[str, Any]] = []

    for case in cases:
        masked = mask_protected_spans(case.original)
        if validator_mode == "v4":
            vrep, fac = validate_propositions(
                case.original, case.candidate, masked, case.section_title, cfg
            )
            status = vrep.overall
            passed = status != "fail"
            reasons = fac.failures or vrep.uncertain_reasons
        else:
            fac = validate_factual_consistency(
                case.original, case.candidate, masked, case.section_title, cfg
            )
            status = fac.status
            passed = fac.passed
            reasons = fac.failures

        if not case.should_pass:
            cat_stats = per_category.setdefault(case.category, {"caught": 0, "total": 0})
            cat_stats["total"] += 1
            if not passed:
                faults_caught += 1
                cat_stats["caught"] += 1
        else:
            if not passed:
                valid_rejected += 1
            elif status == "uncertain":
                valid_uncertain += 1

        details.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected_pass": case.should_pass,
                "actual_status": status,
                "actual_pass": passed,
                "reasons": reasons[:2],
            }
        )

    recall = faults_caught / max(len(fault_cases), 1)
    frr = valid_rejected / max(len(valid_cases), 1)
    return {
        "validator_mode": validator_mode,
        "entity_mode": entity_mode,
        "use_nli": use_nli,
        "faults_total": len(fault_cases),
        "faults_caught": faults_caught,
        "fault_recall": round(recall, 3),
        "valid_total": len(valid_cases),
        "false_rejections": valid_rejected,
        "false_rejection_rate": round(frr, 3),
        "valid_uncertain": valid_uncertain,
        "per_category": per_category,
        "details": details,
    }
