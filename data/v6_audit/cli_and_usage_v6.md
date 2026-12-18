# V6 CLI Reference & Complete 10-Artifact Output Guide

Production default remains `--engine v3 --backend gemini` (`NoProfile`, mandatory human approval). V6 is opt-in via `--engine v6`.

## 1. Run V6 Comprehensive Linguistic & Collaborative Editing
```bash
# Recommended V6 high-quality collaborative mode (Gemini + Groq + Cross-Model Critique)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 \
  --backend hybrid \
  --edit-mode structural \
  --candidates 3 \
  --critique-rounds 1 \
  --max-rounds 1 \
  --max-calls 120

# V6 Gemini-only structural editing (faster, single cloud provider)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 \
  --backend gemini \
  --edit-mode structural \
  --candidates 3 \
  --critique-rounds 0 \
  --max-calls 80

# V6 conservative defect-driven mode (skips genuinely strong paragraphs with 0 calls)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 \
  --backend hybrid \
  --edit-mode conservative \
  --candidates 2 \
  --critique-rounds 1 \
  --max-calls 80

# V6 local offline Apple M4 fallback via Ollama (0 cloud calls, $0.00)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 \
  --backend ollama \
  --model gemma3:4b \
  --edit-mode structural \
  --critique-rounds 0
```

## 2. Human Approval & Safe Final DOCX Export (Original Never Overwritten)
```bash
# Option A: Interactive terminal approval
.venv/bin/python cli.py approve "/path/to/report_humanised_review_manifest.json"

# Option B: Open <name>_humanised_approval.html in a browser, export decisions.json, then apply:
.venv/bin/python cli.py apply "/path/to/report_humanised_review_manifest.json" \
  --decisions "/path/to/decisions.json" \
  -o "/path/to/report_V6_Final.docx"

# Transparent AI-assistance disclosure export
.venv/bin/python cli.py disclosure "/path/to/report_humanised_review_manifest.json" \
  --decisions "/path/to/decisions.json"
```

## 3. Complete 10-Artifact V6 Output Map
| # | Phase 14 Deliverable | Generated File / Path |
| :--- | :--- | :--- |
| 1 | Review manifest JSON (`schema_version="6.0"`) | `<out_stem>_review_manifest.json` |
| 2 | Interactive HTML approval report | `<out_stem>_approval.html` |
| 3 | Final human-approved DOCX (headings, tables, hyperlinks, fields intact) | `<out_stem>.docx` (via `cli.py apply` / `approve`) |
| 4 | Side-by-side L1–L6 linguistic comparison (+ info-only predictability) | `<out_stem>_linguistic_comparison.md` |
| 5 | Sentence reconstruction analysis (flexible sentence count & length CV) | `<out_stem>_sentence_reconstruction.md` |
| 6 | Semantic validation & cross-model critique report | `<out_stem>_semantic_validation.md` |
| 7 | Dataset provenance & licensing report | `data/v6_research/phase7_8_datasets_and_provenance.md` |
| 8 | 4-Arm model comparison report | `data/v6_audit/model_comparison_and_final_report_v6.md` |
| 9 | Apple MLX hardware & fine-tuning feasibility report + QLoRA recipe | `data/v6_research/phase9_hardware_and_mlx_feasibility.md` + `data/v6_research/mlx_sft_preview/mlx_qlora_config.yaml` |
| 10 | API & resource usage report | `<out_stem>_api_resource_usage.json` |
