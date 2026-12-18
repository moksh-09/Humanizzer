# Document Humaniser (`V6.1` Latest on `main` | `V6.0`, `V5.1.1`, `V4.3.3`, `V3` Preserved)

A DOCX-native academic and technical linguistic reconstruction engine combining a **locally fine-tuned Apple MLX QLoRA model**, **Gemini 3.5 Flash-Lite**, **Groq (`openai/gpt-oss-120b`)**, **Ollama** offline fallback, **hierarchical `L1`–`L6` semantic & NLI safeguards**, **category-aware entity protection**, **XML-safe DOCX write-back**, and mandatory **human-in-the-loop approval**.

Zero paid third-party detector APIs, zero mandatory reference documents (`NoProfile` default), strict isolation between editorial quality and any optional detector research, and reproducible baselines across every release.

---

## Release Baselines & Branches (Newest First)

| Version | Branch | Git Tag | Tests | Highlights |
| :--- | :--- | :--- | :---: | :--- |
| **V6.1 (Latest)** | **`main`**, `v6-specialized-mlx` | `v6.1-baseline` | `79 / 79` | Local Apple MLX QLoRA fine-tuning (`Qwen2.5-3B-Instruct-4bit`), 8-register human dataset, 2–3 sentence-group reconstruction, `comprehensive_paraphrase` mode (body + bullets + read-only table prose), 5-tier coverage, tri-model `local_hybrid`, 5-arm eval |
| **V6.0** | `v6-linguistic-engine`, `archive/v6.0-baseline` | `v6.0-baseline` | `74 / 74` | 6-level (`L1`–`L6`) linguistic analyzer, 5-approach structural reconstruction, Gemini↔Groq JSON critique loop, coordinated future-plan scope propagation, 12-dim quality ranking, 4 companion reports |
| **V5.1.1** | `v5-multi-provider-exp`, `archive/v5.1-baseline` | `v5.1-baseline` | `69 / 69` | Context-sensitive spaCy grammar evaluator, epistemic/modality safeguards, Groq Unicode normalization, 9-dim quality matrix, hybrid Gemini+Groq, passive-sequence & possessive-voice fixes |
| **V4.3.3** | *(merged into `v5-multi-provider-exp` / `main`)* | — | `52 / 52` | Scope-aware proposition decomposition, DeBERTa-v3 NLI three-valued gates (`PASS`/`FAIL`/`UNCERTAIN`), `conservative` vs `comprehensive` modes, optional list editing, coverage & disclosure exports |
| **V3 (CLI Default)** | `archive/v3-baseline` | `v3-baseline` | — | Frozen V3 baseline (`--engine v3 --backend gemini` retained as conservative CLI default until multi-reviewer blind human ratings confirm promotion) |

---

## Installation & Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
```

Configure API keys in `.env` (or export them in your shell):

```bash
cp .env.example .env
# Set GEMINI_API_KEY=... and optionally GROQ_API_KEY=... inside .env
```

*(For 100% offline local runs with `$0.00` cloud usage, use `--backend mlx` on Apple Silicon or `--backend ollama`.)*

---

## V6.1 — Specialized Linguistic Reconstruction Engine (Latest — `main` / `v6.1-baseline`)

Opt-in via `--engine v6` (`79/79` passing regression tests; preserves `--engine v3 --backend gemini` conservative CLI default).

### Key Capabilities
- **Verified 8-Register Human Dataset & Anti-Leakage Pipeline (`humaniser/training/dataset_pipeline.py`):** Acquires, PII-scrubs, deduplicates, and verifies provenance across 8 separated register corpora (`historical_academic`, `nasa_government_technical`, `professional_engineering_docs`, `professional_articles`, `human_gec_pairs`, `human_editorial_paraphrase_pairs`, plus register-isolated `conversational_forum_reddit` and `social_media_posts`), with **`0` train/eval overlap** verified across `1,412` training signatures.
- **Local Apple MLX QLoRA Fine-Tuning (`humaniser/training/train_mlx.py`, `models/v6_mlx_adapter/`):** Trains `mlx-community/Qwen2.5-3B-Instruct-4bit` (`rank=16`, `scale=32.0`, `dropout=0.05`, `12` layers, `9.978M` trainable params = `0.323%`, `mask_prompt=True`, `grad_checkpoint=True`) on `707/70/69` isolated anti-copy-bias human rewrite splits (`val_loss: 2.750 -> 0.803`, held-out `test_loss: 0.729`, `test_ppl: 2.074`; held-out number preservation `91.7% -> 100.0%`, sentence-length `CV: 0.232 -> 0.312`).
- **Contextual 2–3 Sentence-Group Reconstruction (`humaniser/engine/sentence_group_v6.py`):** Partitions multi-sentence paragraphs into cohesive 2–3 sentence semantic units (zero orphaned tails on `>= 4` sentences), reconstructs with flexible sentence counts/openings/lengths, stitches the paragraph, and validates the complete paragraph holistically.
- **Dedicated Comprehensive Paraphrasing Mode (`--edit-mode comprehensive_paraphrase`):** Generates faithful alternatives for every eligible paragraph (including 0-defect prose), automatically covers prose bullet items while preserving list hierarchy, creates read-only validated alternatives for prose-heavy table cells without touching table XML, and reports all **5 coverage tiers** (`total`, `eligible`, `alternative_generation`, `validated_reconstruction`, `approved_replacement`).
- **Tri-Model Collaboration (`--backend local_hybrid`):** Combines fine-tuned Local Apple MLX (`--backend mlx`), Gemini (`technical_coherence` audit), and Groq (`grammar_syntax` audit) under strengthened factual safeguards (blocking conjunction/parenthetical entity duplication, fabricated numbers, capability-to-mandatory escalation, and coordinated future-plan drift).
- **8-Dimension Diagnostic Linguistics (`humaniser/linguistic/diagnostics_v6.py`):** Reports sentence-length distribution, lexical/syntactic diversity, vocabulary complexity, opening repetition, clause distribution, paragraph rhythm, discourse coherence, and optional informational-only local MLX perplexity (`0.0` weight in ranking/gates).

### V6.1 CLI Commands

```bash
# 1. Inspect document coverage & protected sections (0 API calls)
.venv/bin/python cli.py inspect "/path/to/report.docx"

# 2. Recommended V6.1 Hybrid Collaborative Mode (strongest defect reduction & quality)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend hybrid --edit-mode structural \
  --candidates 3 --critique-rounds 1 --max-rounds 1 --max-calls 120

# 3. V6.1 Comprehensive Paraphrasing with Tri-Model Local MLX + Gemini + Groq (body + bullets + table prose review)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend local_hybrid --edit-mode comprehensive_paraphrase \
  --candidates 3 --critique-rounds 1 --max-rounds 1 --max-calls 120

# 4. Fully Offline Local Fine-Tuned Apple MLX Mode ($0.00, 0 cloud calls)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend mlx --edit-mode comprehensive_paraphrase --candidates 2
```

### Review, Approve, Export & Disclosure (All Versions)

```bash
# Option A — Interactive terminal approval & immediate export
.venv/bin/python cli.py approve "/path/to/report_humanised_review_manifest.json" \
  -o "/path/to/report_Final.docx"

# Option B — Browser HTML review (*_approval.html -> Export Decisions JSON) + CLI apply
.venv/bin/python cli.py apply "/path/to/report_humanised_review_manifest.json" \
  --decisions "/path/to/decisions.json" \
  -o "/path/to/report_Final.docx"

# Export transparent AI-assistance disclosure (JSON + Markdown)
.venv/bin/python cli.py disclosure "/path/to/report_humanised_review_manifest.json"

# Optional: Extract an author style profile from your own prior writing
.venv/bin/python cli.py profile "/path/to/your_prior_report.docx" -o data/my_style_profile.json
```

### V6.1 Five-Arm Evaluation Summary (`data/v61_audit/`)
- **Arm C (`V6 Hybrid`: Gemini + Groq w/ V6.1 specialized critiques):** `3/6` unseen proposed (`2` Clean PASS), `2/2` FinBotics (`1` Clean PASS), grammar issues `2 -> 1`, L1–L6 defects `13 -> 6` (`-53.8%`), mean V6 quality `0.895 -> 0.917`, `0` factual fails, `0/0` numbers/citations lost.
- **Arm E (`Local MLX + Gemini + Groq`, `comprehensive_paraphrase`):** `6/6` unseen alternatives generated (`2/6` Clean PASS), `2/2` FinBotics (`1` Clean PASS), `100%` DOCX alternative-generation coverage (body + bullets + read-only table prose), `0` factual fails, **`0` DOCX integrity errors**.
- **Arm D (`Local MLX` QLoRA alone, `0` cloud calls):** `2/6` unseen proposed (`0` factual fails; outperforms untuned local `gemma3:4b` at `0/6` unseen, while trailing cloud collaboration on complex academic constraints).
- Full reports & blind UI: `data/v61_audit/v61_final_evaluation_report.md`, `data/v61_audit/blind_eval_v61.html`, and `data/v6_training/dataset_audit_report.md`.

---

## V6.0 — Multilevel Linguistic & Structural Engine (`v6.0-baseline`)

Preserved on `v6-linguistic-engine` and `archive/v6.0-baseline` (`74/74` passing regression tests):
- **Phase 4 Multilevel Linguistic Analysis (`humaniser/linguistic/multilevel.py`):** Six-level (`L1` Words -> `L6` Documents) diagnosis of register, nominalizations, clause depth, mismatched connectives (`Although...also`, spurious `, so `), bare demonstrative openers (`This gives...`), flat rhythm, and domain-general terminology variants.
- **Phases 5 & 6 Structural Reconstruction & Cross-Model Critique (`reconstructor_v6.py`, `collaborative_v6.py`):** Five editorial approaches (`A`–`E`), flexible sentence counts, Gemini↔Groq structured JSON critique rounds (`--critique-rounds`), and convergence early stopping.
- **Phase 10 Semantic Validation Upgrades:** Coordinated future-plan scope propagation (`"plan to tune X and let users configure Y"` blocks implemented-fact hallucinations) and passive `followed by`/`preceded by`/`caused by` directional claims.
- **Phases 11, 12 & 14:** 12-dimension quality ranking (`ranking_v6.py`), domain-general document-wide review (`document_review_v6.py`), and 4 companion reports (`linguistic_comparison`, `sentence_reconstruction`, `semantic_validation`, `api_resource_usage`).
- Research & 4-arm evaluation artifacts: `data/v6_research/`, `data/v6_audit/model_comparison_and_final_report_v6.md`, `data/v6_audit/cli_and_usage_v6.md`, and `data/v6_audit/blind_eval_v6.html`.

---

## V5 / V5.1.1 — Editorial Intelligence & Multi-Provider Backends (`v5.1-baseline`)

Preserved on `v5-multi-provider-exp` and `archive/v5.1-baseline` (`69/69` passing regression tests):
- Context-sensitive syntactic grammar evaluation (`humaniser/quality/grammar.py`: `0/80` false positives on V4.3.2 blind-eval texts; caught `V5-02`/`V5-08`, `MIT p_0028` / `H-04`, and coordinated pre-modifier SVA in `p_0121`).
- Epistemic/modality preservation (`humaniser/quality/factual.py`: blocks `intent_to_assertion`, `conditional_to_mandatory`, `proposed_to_implemented`, `recommendation_to_mandatory`, `possibility_to_certainty`).
- Targeted Unicode normalization (`humaniser/protect/unicode_norm.py`: resolves Groq `U+202F`/`U+2011` artifacts without altering math symbols or accents).
- Rebuilt 9-dimension editorial quality matrix (`humaniser/quality/matrix.py`) with original-baseline protection, verified grammar-fix acceptance, and `p_0106` possessive-voice / passive-sequence fixes.
- Optional OpenAI-compatible backends (`--backend groq`, `--backend xai`) and dual-provider `--backend hybrid` + `--difficult-review`.

```bash
# Safely detect GEMINI_API_KEY / GROQ_API_KEY / XAI_API_KEY presence (values are never printed)
.venv/bin/python cli.py check-provider --backend groq --live

# Optional Groq Cloud run (free tier pacing)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --backend groq --model openai/gpt-oss-120b --rpm-limit 4 --rpd-limit 90 --max-calls 40

# Optional Hybrid Gemini + Groq run with difficult-passage review
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --backend hybrid --edit-mode comprehensive --difficult-review --max-calls 40
```

See `data/v5_audit/`, `data/v51_audit/`, and [`data/v51_audit/cli_and_usage_v51.md`](data/v51_audit/cli_and_usage_v51.md) for V5/V5.1 benchmarks and blinded review UI (`data/v51_audit/blind_eval_v51_heldout.html`).

---

## V4.3.3 — Hierarchical Semantic Editing Engine

Accessible via `--engine v4` (`52/52` tests at V4.3.3 freeze):
- **Reference-Independent Operation (`NoProfile` default)** with `--edit-mode conservative` *(0 API calls on clean paragraphs; `0.0%` unnecessary control edits)* and `--edit-mode comprehensive`.
- **Hierarchical Semantic Validation:** Scope-aware spaCy dependency decomposition (`without`, `neither/nor`, `not...or`, `not...but`, `must`/`may`, `only if`, `unless`, `until`, `except`, quantifiers), category-aware protected entities (`STRICT`/`SEMANTIC`/`FLEXIBLE`), local DeBERTa-v3 NLI (`cross-encoder/nli-deberta-v3-xsmall`) + MiniLM embeddings with `PASS`/`FAIL`/`UNCERTAIN` gates, and DOCX plain-text markup & third-person voice guards.
- **V4.3.3 Comparative Highlights (`data/release_v432/`):** `0.0%` unseen factual gate failures vs `43.8%` Direct Gemini; `0.0%` unnecessary clean-control edits vs `100.0%` Direct Gemini; `0` numbers/citations lost; `0` DOCX integrity errors.

```bash
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --edit-mode conservative --max-calls 80
```

---

## V3 — Frozen Conservative Default Baseline (`v3-baseline`)

Preserved on `archive/v3-baseline` (tag `v3-baseline`) and retained as the conservative CLI default (`--engine v3 --backend gemini`) until multi-reviewer blind human preference ratings confirm promoting a newer engine to default.

```bash
.venv/bin/python cli.py humanise "/path/to/report.docx" --engine v3 --backend gemini
```

---

## Verification & Automated Test Suites

```bash
# Run full regression & architectural isolation suite (79 passed: V3/V4/V5/V5.1/V6.0/V6.1)
.venv/bin/pytest -v

# Run 24-case scope propagation & semantic alignment benchmark (24/24, 100% recall, 0% FRR)
PYTHONPATH=. .venv/bin/python eval/scope_alignment_benchmark.py

# Run 76-case held-out fault-injection benchmark (Split A 36/36 + Split B Zero-Touch 18/18, 0% FRR)
PYTHONPATH=. .venv/bin/python eval/heldout_fault_benchmark.py
```
