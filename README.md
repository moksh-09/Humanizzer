# Document Humaniser

A DOCX-native linguistic reconstruction tool for academic and technical writing. It pairs a locally fine-tuned Apple MLX QLoRA model (`Qwen2.5-3B-Instruct-4bit`) with Gemini 3.5 Flash-Lite, Groq (`openai/gpt-oss-120b`), xAI, or Ollama, checks meaning with `L1`–`L6` diagnostics and DeBERTa-v3 NLI gates, protects numbers, citations, and XML formatting, and requires explicit human approval before writing back to `.docx`.

The pipeline avoids paid detector APIs, works without reference documents (`NoProfile` default), and keeps experimental predictability signals isolated from candidate ranking.

## Release baselines and branches

These baselines are recorded in repository tags and evaluation reports under `data/`:

| Release | Branch | Tag | Recorded Tests | Summary |
| :--- | :--- | :--- | :---: | :--- |
| **V6.1 (Latest)** | `main`, `v6-specialized-mlx` | `v6.1-baseline` | 79 / 79 | Apple MLX QLoRA adapter, 8-register dataset, 2–3 sentence-group reconstruction, `comprehensive_paraphrase` mode, tri-model `local_hybrid`, 5-arm benchmark |
| **V6.0** | `v6-linguistic-engine`, `archive/v6.0-baseline` | `v6.0-baseline` | 74 / 74 | 6-level (`L1`–`L6`) analyzer, 5 structural approaches (`A`–`E`), Gemini/Groq critique loop, coordinated future-plan scope checks, 12-dimension ranking |
| **V5.1.1** | `v5-multi-provider-exp`, `archive/v5.1-baseline` | `v5.1-baseline` | 69 / 69 | Context-sensitive spaCy grammar checks, modality safeguards, Groq Unicode normalization, 9-dimension quality matrix |
| **V4.3.3** | *(merged into `main`)* | — | 52 / 52 | Scope-aware proposition decomposition, DeBERTa-v3 NLI three-valued gates (`PASS`/`FAIL`/`UNCERTAIN`), `conservative` vs `comprehensive` modes |
| **V3 (CLI Default)** | `archive/v3-baseline` | `v3-baseline` | — | Conservative CLI default (`--engine v3 --backend gemini`) |

## Architecture

- `cli.py`: Typer CLI entrypoints (`humanise`, `approve`, `apply`, `inspect`, `profile`, `disclosure`, `check-provider`).
- `humaniser/ingest/docx_reader.py` & `humaniser/writeback/docx_writer.py`: XML-safe DOCX extraction and write-back that leaves headers, equations, tables, and protected runs intact.
- `humaniser/protect/`: Category-aware entity masking (`STRICT`/`SEMANTIC`/`FLEXIBLE` via `masker.py`) and Unicode cleanup (`unicode_norm.py`).
- `humaniser/engine/`: V3 optimizer (`optimizer.py`), V4 triage & editor (`triage.py`, `editor_v4.py`), and V6/V6.1 multi-approach sentence-group reconstructor and cross-model critique loop (`reconstructor_v6.py`, `sentence_group_v6.py`, `collaborative_v6.py`).
- `humaniser/linguistic/` & `humaniser/semantic/`: `L1`–`L6` structural analyzer (`multilevel.py`), 8-dimension V6 diagnostics (`diagnostics_v6.py`), proposition decomposer (`decomposer.py`), and local DeBERTa-v3 NLI entailment (`entailment.py`).
- `humaniser/quality/`: Factual, grammar, coverage, table review, ranking, HTML approval reports, and Phase 14 companion reports.
- `humaniser/training/`: 8-register anti-leakage dataset pipeline (`dataset_pipeline.py`) and Apple MLX QLoRA training (`train_mlx.py`, config in `models/v6_mlx_adapter/`).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
```

Configure API keys in `.env` (optional when running offline with `--backend mlx` or `--backend ollama`):

```bash
cp .env.example .env
# Set GEMINI_API_KEY, and optionally GROQ_API_KEY or XAI_API_KEY
```

Check configured providers without exposing secret values:

```bash
.venv/bin/python cli.py check-provider --backend groq --live
```

## CLI usage

```bash
# Inspect document structure, coverage, and protected blocks (0 API calls)
.venv/bin/python cli.py inspect "/path/to/report.docx"

# V6.1 hybrid mode (Gemini + Groq critique loop)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend hybrid --edit-mode structural \
  --candidates 3 --critique-rounds 1 --max-rounds 1 --max-calls 120

# V6.1 comprehensive paraphrasing with local MLX + Gemini + Groq (body, bullets, read-only table prose)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend local_hybrid --edit-mode comprehensive_paraphrase \
  --candidates 3 --critique-rounds 1 --max-rounds 1 --max-calls 120

# Offline local Apple MLX mode (0 cloud calls)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend mlx --edit-mode comprehensive_paraphrase --candidates 2

# V4 hierarchical semantic mode or V3 conservative default
.venv/bin/python cli.py humanise "/path/to/report.docx" --engine v4 --edit-mode conservative --max-calls 80
.venv/bin/python cli.py humanise "/path/to/report.docx" --engine v3 --backend gemini
```

### Approval and disclosure

Runs write a review manifest and an HTML diff report instead of overwriting your source file. Export the final `.docx` after reviewing:

```bash
# Interactive terminal review
.venv/bin/python cli.py approve "/path/to/report_humanised_review_manifest.json" \
  -o "/path/to/report_Final.docx"

# Or apply decisions exported from the HTML approval report
.venv/bin/python cli.py apply "/path/to/report_humanised_review_manifest.json" \
  --decisions "/path/to/decisions.json" \
  -o "/path/to/report_Final.docx"

# Export AI-assistance disclosure (JSON + Markdown)
.venv/bin/python cli.py disclosure "/path/to/report_humanised_review_manifest.json"

# Optional: extract style preferences from your prior writing
.venv/bin/python cli.py profile "/path/to/your_prior_report.docx" -o data/my_style_profile.json
```

## V6.1 training and evaluation

- **Dataset (`data/v6_training/`):** 8 separated register categories (`historical_academic`, `nasa_government_technical`, `professional_engineering_docs`, `professional_articles`, `human_gec_pairs`, `human_editorial_paraphrase_pairs`, plus register-isolated `conversational_forum_reddit` and `social_media_posts`). Verified `0` train/eval overlaps across `1,412` training signatures.
- **MLX QLoRA (`models/v6_mlx_adapter/`):** `mlx-community/Qwen2.5-3B-Instruct-4bit` trained on `707/70/69` anti-copy-bias splits (`rank=16`, `scale=32.0`, `dropout=0.05`, `12` layers, `9.978M` trainable params). Validation loss converged `2.750 -> 0.803`; held-out test loss `0.729` (`ppl 2.074`). Adapter binary weights (`*.safetensors`) are gitignored; training configs, logs, and metrics are committed.
- **5-Arm Benchmark (`data/v61_audit/v61_final_evaluation_report.md`):**
  - `V6 Hybrid` (Gemini + Groq): `3/6` unseen proposed (`2` Clean PASS), `2/2` FinBotics (`1` Clean PASS), L1–L6 defects `13 -> 6` (`-53.8%`), mean V6 quality `0.895 -> 0.917`, `0` factual fails.
  - `Local Hybrid` (`comprehensive_paraphrase`): `6/6` unseen alternatives generated (`2/6` Clean PASS), `100%` alternative-generation coverage (body + bullets + read-only table prose), `0` factual fails, `0` DOCX integrity errors.
  - `Local MLX` alone: `2/6` unseen proposed with `0` cloud calls and `0` factual fails.

### Blind editorial review UI (`data/v61_audit/blind_eval_v61.html`)

![Blind Editorial Quality Preference Review UI](docs/screenshots/blind_eval_v61.png)

## Verification

Verified in this repository check:
- `python3 -m compileall -q humaniser cli.py tests eval` passed with exit code `0` across all source, CLI, test, and evaluation modules.
- `tests/` contains 79 test functions across 6 files (`test_pipeline.py`: 8, `test_v4_hierarchical.py`: 44, `test_v5_providers.py`: 8, `test_v51_editorial.py`: 9, `test_v6_engine.py`: 5, `test_v61_specialized.py`: 5).

After installing `requirements.txt` and `en_core_web_sm` into `.venv`, run the test and evaluation suites:

```bash
.venv/bin/pytest -v
PYTHONPATH=. .venv/bin/python eval/scope_alignment_benchmark.py
PYTHONPATH=. .venv/bin/python eval/heldout_fault_benchmark.py
```

Historical release audit artifacts live in `data/release_v432/`, `data/v5_audit/`, `data/v51_audit/`, `data/v6_audit/`, and `data/v61_audit/`.
