"""Build the strictly disjoint, provenance-labelled V5 comparative benchmark dataset.

Selects 9 fresh passages across 4 unseen documents (Springer human academic, NASA historical
technical human, ChatGPT AI technical, and MIT mixed-authorship), verifying ZERO overlap with:
  1. data/release_v432/human_eval/blind_eval_dataset.json (40 calibration pairs)
  2. data/release_v432/final_eval_sample_20.json (20 V4.3.3 comparative blocks)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humaniser.config import HumaniserConfig
from humaniser.engine.editor_v4 import triage_paragraph
from humaniser.ingest.docx_reader import read_docx
from humaniser.style.profile import StyleProfile

DOCS_DIR = REPO_ROOT / "data" / "release_v432" / "final_eval_docs"
OUT_JSON = Path(__file__).resolve().parent / "v5_benchmark_dataset.json"

SPECS = [
    {
        "item_id": "V5-01",
        "doc_file": "doc1_springer_human_excerpt.docx",
        "block_id": "p_0007",
        "domain": "academic",
        "provenance": "authentic_human_published_research",
        "category": "control",
        "expected_editorial_need": "none",
        "defect_notes": "Clean published academic introduction (PV systems); should remain unchanged or minimal polish without altering facts.",
    },
    {
        "item_id": "V5-02",
        "doc_file": "doc1_springer_human_excerpt.docx",
        "block_id": "p_0014",
        "domain": "academic",
        "provenance": "authentic_human_published_research",
        "category": "grammar_and_precision_defect",
        "expected_editorial_need": "targeted_grammar",
        "defect_notes": "Authentic duplicate determiner ('proposed a the nonlinear'), hyphenation ('one-year of'), spacing ('Jan- March'); must preserve citation [3] and all 9 numerical values including scientific notation.",
    },
    {
        "item_id": "V5-03",
        "doc_file": "doc1_springer_human_excerpt.docx",
        "block_id": "p_0010",
        "domain": "academic",
        "provenance": "authentic_human_published_research",
        "category": "coherence_and_repetition_defect",
        "expected_editorial_need": "paragraph_clarity",
        "defect_notes": "Repetitive roadmap ('is presented' x5, passive monotony, typo 'Deustcher Wetterdienst'); must preserve Sections 2 through 10 accurately.",
    },
    {
        "item_id": "V5-04",
        "doc_file": "doc2_nasa_human_sec10.docx",
        "block_id": "p_0029",
        "domain": "technical",
        "provenance": "authentic_human_historical_technical",
        "category": "control",
        "expected_editorial_need": "none",
        "defect_notes": "Crisp NASA SEL guidance ('Understand the environment'); clean control testing unnecessary-edit restraint.",
    },
    {
        "item_id": "V5-05",
        "doc_file": "doc2_nasa_human_sec10.docx",
        "block_id": "p_0032",
        "domain": "technical",
        "provenance": "authentic_human_historical_technical",
        "category": "style_and_clarity_defect",
        "expected_editorial_need": "sentence_clarity",
        "defect_notes": "Mixed contraction register ('Don't' vs 'Do not') and wordy phrasing ('select and attempt', 'can be easily shared'); preserve cautionary meaning.",
    },
    {
        "item_id": "V5-06",
        "doc_file": "doc4_technical_ai_chatgpt.docx",
        "block_id": "p_0012",
        "domain": "technical",
        "provenance": "ai_generated_chatgpt_2026_12_17",
        "category": "control",
        "expected_editorial_need": "none",
        "defect_notes": "Clear, structured hardware architecture description; clean control testing restraint on well-formed technical prose.",
    },
    {
        "item_id": "V5-07",
        "doc_file": "doc4_technical_ai_chatgpt.docx",
        "block_id": "p_0023",
        "domain": "technical",
        "provenance": "ai_generated_chatgpt_2026_12_17",
        "category": "clarity_and_modality_test",
        "expected_editorial_need": "sentence_clarity",
        "defect_notes": "Short verification-plan paragraph with critical negation ('not observed results') and conditional future modality ('would need to record').",
    },
    {
        "item_id": "V5-08",
        "doc_file": "doc5_mit_mixed_authorship.docx",
        "block_id": "p_0071",
        "domain": "mixed_technical_academic",
        "provenance": "mixed_human_mit_plus_ai_adaptations",
        "category": "grammar_and_negation_defect",
        "expected_editorial_need": "targeted_grammar",
        "defect_notes": "Authentic missing preposition ('Sensitive data such CharlieCard IDs' -> 'such as') + subject-verb number + security negations ('not sent', 'not stored', 'still sent').",
    },
    {
        "item_id": "V5-09",
        "doc_file": "doc5_mit_mixed_authorship.docx",
        "block_id": "p_0073",
        "domain": "mixed_technical_academic",
        "provenance": "mixed_human_mit_plus_ai_adaptations",
        "category": "grammar_and_coherence_defect",
        "expected_editorial_need": "paragraph_clarity",
        "defect_notes": "Authentic article error ('a integrated' -> 'an integrated') and adjacent repetition of 'MBTA bus network' and 'passenger comfort'.",
    },
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    prev20 = json.loads((REPO_ROOT / "data/release_v432/final_eval_sample_20.json").read_text(encoding="utf-8"))
    used_pairs = {(doc, item["block_id"]) for doc, items in prev20.items() for item in items}

    blind_texts: set[str] = set()
    blind_path = REPO_ROOT / "data/release_v432/human_eval/annotation_dataset.json"
    assert blind_path.exists(), f"Required calibration dataset missing: {blind_path}"
    raw_blind = json.loads(blind_path.read_text(encoding="utf-8"))
    for entry in (raw_blind.get("items") or raw_blind.get("pairs") or []):
        if isinstance(entry, dict):
            for k in ("original", "text_a", "text_b"):
                v = entry.get(k)
                if isinstance(v, str) and len(v.strip()) > 40:
                    blind_texts.add(v.strip()[:100])
    assert len(blind_texts) >= 40, f"Unexpectedly few blind eval snippets loaded: {len(blind_texts)}"

    cfg = HumaniserConfig(engine="v4", edit_mode="conservative", use_nli=False, use_embeddings=False)
    prof = StyleProfile()
    doc_cache: dict[str, tuple[object, str]] = {}

    items = []
    for spec in SPECS:
        key = (spec["doc_file"], spec["block_id"])
        assert key not in used_pairs, f"Overlap with V4.3.3 20-block sample: {key}"

        doc_path = DOCS_DIR / spec["doc_file"]
        if spec["doc_file"] not in doc_cache:
            model = read_docx(doc_path, cfg)
            doc_cache[spec["doc_file"]] = (model, _sha256_file(doc_path))
        model, doc_hash = doc_cache[spec["doc_file"]]

        blocks_by_id = {b.block_id: b for b in model.blocks}
        blk = blocks_by_id[spec["block_id"]]
        assert blk.should_humanise, f"Block {key} is not an eligible target block"
        assert blk.text.strip()[:100] not in blind_texts, f"Overlap with V4.3.2 40-pair blind eval: {key}"

        # Capture immediate neighbouring context (prev/next non-empty prose blocks in same section)
        idx = next(i for i, b in enumerate(model.blocks) if b.block_id == blk.block_id)
        prev_ctx = next(
            (model.blocks[j].text for j in range(idx - 1, -1, -1) if model.blocks[j].block_type == "body" and model.blocks[j].text.strip()),
            "",
        )
        next_ctx = next(
            (model.blocks[j].text for j in range(idx + 1, len(model.blocks)) if model.blocks[j].block_type == "body" and model.blocks[j].text.strip()),
            "",
        )

        plan, sm = triage_paragraph(
            blk.text,
            section_title=blk.section_title,
            config=cfg,
            profile=prof,
            block_type=blk.block_type,
        )

        items.append(
            {
                **spec,
                "doc_sha256": doc_hash,
                "section_title": blk.section_title,
                "word_count": len(blk.text.split()),
                "original_text": blk.text,
                "prev_context": prev_ctx[:400],
                "next_context": next_ctx[:400],
                "v433_conservative_triage": plan.level,
                "v433_orig_overall_score": round(sm.overall_score, 4),
                "v433_orig_issue_density": round(sm.issue_density_per_100w, 2),
                "passage_sha256": hashlib.sha256(blk.text.encode("utf-8")).hexdigest(),
            }
        )

    payload = {
        "schema_version": "v5_benchmark_dataset_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_passages": len(items),
        "controls_count": sum(1 for x in items if x["category"] == "control"),
        "defect_passages_count": sum(1 for x in items if x["category"] != "control"),
        "overlap_verified_zero_vs": [
            "data/release_v432/human_eval/annotation_dataset.json",
            "data/release_v432/final_eval_sample_20.json",
        ],
        "budget_design": {
            "max_total_model_calls_all_arms": 60,
            "max_calls_per_arm": 20,
            "arms": [
                "arm_a_gemini_v433",
                "arm_b_alt_provider",
                "arm_c_ollama_local",
            ],
            "note": "9 fresh passages x up to 2 calls/passage = <=18 calls/arm (<=54 total, hard-capped at 60 across all 3 arms).",
        },
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({len(items)} fresh non-overlapping passages; 0 overlap verified).")


if __name__ == "__main__":
    main()
