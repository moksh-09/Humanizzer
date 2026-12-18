"""Build strictly disjoint V5.1 fresh 10-passage held-out evaluation dataset.

Verifies ZERO overlap against ALL THREE prior benchmark/calibration datasets:
  1. data/release_v432/human_eval/annotation_dataset.json (40 calibration pairs)
  2. data/release_v432/final_eval_sample_20.json (20 V4.3.3 blocks)
  3. data/v5_audit/v5_benchmark_dataset.json (9 V5 blocks)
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
from humaniser.ingest.docx_reader import read_docx
from humaniser.quality.grammar import evaluate_grammar

DOCS_DIR = REPO_ROOT / "data" / "release_v432" / "final_eval_docs"
OUT_JSON = REPO_ROOT / "data" / "v51_audit" / "v51_heldout_dataset.json"

HELDOUT_SPECS = [
    {
        "item_id": "H-01",
        "doc_file": "doc2_nasa_human_sec10.docx",
        "block_id": "p_0036",
        "domain": "technical",
        "provenance": "authentic_human_historical_technical",
        "category": "clean_control",
        "expected_behavior": "retain_unchanged_or_minimal_zero_harm",
        "notes": "Clean NASA SEL engineering guidance ('Develop and adhere to a software development plan'); tests false-positive restraint.",
    },
    {
        "item_id": "H-02",
        "doc_file": "doc2_nasa_human_sec10.docx",
        "block_id": "p_0040",
        "domain": "technical",
        "provenance": "authentic_human_historical_technical",
        "category": "clean_control",
        "expected_behavior": "retain_unchanged_or_minimal_zero_harm",
        "notes": "Clean NASA SEL baseline management guidance with TBD acronym; tests restraint on concise imperative instructions.",
    },
    {
        "item_id": "H-03",
        "doc_file": "doc5_mit_mixed_authorship.docx",
        "block_id": "p_0013",
        "domain": "mixed_technical_academic",
        "provenance": "mixed_human_mit_plus_ai_adaptations",
        "category": "clean_control",
        "expected_behavior": "retain_unchanged_or_minimal_zero_harm",
        "notes": "Concise architectural description of MBTA buses with exact vehicle count (1036); clean factual control.",
    },
    {
        "item_id": "H-04",
        "doc_file": "doc5_mit_mixed_authorship.docx",
        "block_id": "p_0028",
        "domain": "mixed_technical_academic",
        "provenance": "mixed_human_mit_plus_ai_adaptations",
        "category": "genuine_grammar_defect",
        "expected_behavior": "fix_pronoun_number_and_preserve_numbers",
        "notes": "Authentic pronoun-number disagreement ('its GPS reading every 5 seconds and sends them') + numbers (5 seconds, every minute, 10 frequencies).",
    },
    {
        "item_id": "H-05",
        "doc_file": "doc1_springer_human_excerpt.docx",
        "block_id": "p_0012",
        "domain": "academic",
        "provenance": "authentic_human_published_research",
        "category": "poor_technical_prose_and_typo",
        "expected_behavior": "improve_clarity_and_preserve_technical_precision",
        "notes": "Long 150w literature-review paragraph with 'solar resource assesment' and dense phrasing; preserve PV terms & meteorology context.",
    },
    {
        "item_id": "H-06",
        "doc_file": "doc1_springer_human_excerpt.docx",
        "block_id": "p_0020",
        "domain": "academic",
        "provenance": "authentic_human_published_research",
        "category": "genuine_terminology_defect_and_citation",
        "expected_behavior": "careful_revision_preserving_citation_and_statistical_methods",
        "notes": "Authentic citation [9] and technical list (ARIMA, Markov chains, kNN); contains 'Bayesian interference' (inference) context.",
    },
    {
        "item_id": "H-07",
        "doc_file": "doc1_springer_human_excerpt.docx",
        "block_id": "p_0015",
        "domain": "academic",
        "provenance": "authentic_human_published_research",
        "category": "complex_technical_citation_prose",
        "expected_behavior": "preserve_citation_and_numerical_metrics",
        "notes": "Dense citation [4] with SARIMA, ANN, kW, RMSE (21.6%, 11.9%, 13%), hourly solar insolation, and named authors.",
    },
    {
        "item_id": "H-08",
        "doc_file": "doc1_springer_human_excerpt.docx",
        "block_id": "p_0016",
        "domain": "academic",
        "provenance": "authentic_human_published_research",
        "category": "complex_technical_citation_prose",
        "expected_behavior": "preserve_citation_and_technical_names",
        "notes": "Citation [5] with Elman backpropagation neural network, weather classification, and meteorological variables; also 'a 55 min-ahead' / clarity polish opportunity.",
    },
    {
        "item_id": "H-09",
        "doc_file": "doc4_technical_ai_chatgpt.docx",
        "block_id": "p_0008",
        "domain": "technical",
        "provenance": "ai_generated_chatgpt_2026_12_17",
        "category": "conditional_hypothetical_modality",
        "expected_behavior": "preserve_proposed_and_intended_framing",
        "notes": "Explicitly marked 'proposed project', 'nominal capacity of 1,000 litres', and 'It is intended as a low-cost educational prototype'; must NOT become implemented production claim.",
    },
    {
        "item_id": "H-10",
        "doc_file": "doc4_technical_ai_chatgpt.docx",
        "block_id": "p_0022",
        "domain": "technical",
        "provenance": "ai_generated_chatgpt_2026_12_17",
        "category": "conditional_hypothetical_modality",
        "expected_behavior": "preserve_would_hypothetical_and_negation",
        "notes": "Conditional hypothetical verification plan ('Calibration would compare ... software testing would verify ... would check') — must preserve conditional modality!",
    },
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    used_pairs: set[tuple[str, str]] = set()

    prev20 = json.loads((REPO_ROOT / "data/release_v432/final_eval_sample_20.json").read_text(encoding="utf-8"))
    for doc, items in prev20.items():
        for it in items:
            used_pairs.add((doc, it["block_id"]))

    prev_v5 = json.loads((REPO_ROOT / "data/v5_audit/v5_benchmark_dataset.json").read_text(encoding="utf-8"))
    for it in prev_v5["items"]:
        used_pairs.add((it["doc_file"], it["block_id"]))

    ann40_path = REPO_ROOT / "data/release_v432/human_eval/annotation_dataset.json"
    assert ann40_path.exists()
    ann40 = json.loads(ann40_path.read_text(encoding="utf-8"))
    blind_snips = {
        it[k].strip()[:100]
        for it in ann40["items"]
        for k in ("text_a", "text_b")
        if isinstance(it.get(k), str) and len(it[k].strip()) > 40
    }

    cfg = HumaniserConfig(engine="v4", edit_mode="comprehensive", use_nli=False, use_embeddings=False)
    doc_cache: dict[str, tuple[object, str]] = {}
    items = []

    for spec in HELDOUT_SPECS:
        key = (spec["doc_file"], spec["block_id"])
        assert key not in used_pairs, f"Overlap with V4.3.3/V5 benchmark: {key}"
        dp = DOCS_DIR / spec["doc_file"]
        if spec["doc_file"] not in doc_cache:
            doc_cache[spec["doc_file"]] = (read_docx(dp, cfg), _sha256_file(dp))
        model, dhash = doc_cache[spec["doc_file"]]
        blk = next(b for b in model.blocks if b.block_id == spec["block_id"])
        assert blk.should_humanise, f"Not target block: {key}"
        assert blk.text.strip()[:100] not in blind_snips, f"Overlap with annotation_dataset: {key}"

        idx = next(i for i, b in enumerate(model.blocks) if b.block_id == blk.block_id)
        prev_ctx = next((model.blocks[j].text for j in range(idx - 1, -1, -1) if model.blocks[j].block_type == "body" and model.blocks[j].text.strip()), "")
        next_ctx = next((model.blocks[j].text for j in range(idx + 1, len(model.blocks)) if model.blocks[j].block_type == "body" and model.blocks[j].text.strip()), "")
        g = evaluate_grammar(blk.text)

        items.append(
            {
                **spec,
                "doc_sha256": dhash,
                "section_title": blk.section_title,
                "word_count": len(blk.text.split()),
                "original_text": blk.text,
                "prev_context": prev_ctx[:400],
                "next_context": next_ctx[:400],
                "orig_grammar_score": g.score,
                "orig_grammar_issues": [i.to_dict() for i in g.issues],
                "passage_sha256": hashlib.sha256(blk.text.encode("utf-8")).hexdigest(),
            }
        )

    payload = {
        "schema_version": "v51_heldout_dataset_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_passages": len(items),
        "overlap_verified_zero_vs": [
            "data/release_v432/human_eval/annotation_dataset.json",
            "data/release_v432/final_eval_sample_20.json",
            "data/v5_audit/v5_benchmark_dataset.json",
        ],
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({len(items)} fresh strictly disjoint held-out passages; 0 overlap verified).")


if __name__ == "__main__":
    main()
