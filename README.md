# Document Humaniser (`V3` Default + `V4.3.3` Hierarchical Semantic Editing Engine)

A DOCX-native academic and technical editorial revision engine built on **Gemini 3.5 Flash-Lite** (with local **Ollama** fallback), **deterministic + NLI factual safeguards**, **category-aware entity protection**, **XML-safe DOCX write-back**, and mandatory **human-in-the-loop approval**.

Zero paid third-party detector APIs, zero mandatory reference documents (`NoProfile` default), and strict isolation between writing revision and any optional detector research.

---

## Key Capabilities (`V4.3.3`)

- **Reference-Independent Operation (`NoProfile` default):** Works on unseen academic, engineering, biomedical, policy, and business `.docx` documents without mandatory style profiles or reference files.
- **Two Editing Depths (`--engine v4`):**
  - `--edit-mode conservative` *(default)*: Defect-driven adaptive triage retains already-clean paragraphs with **0 API calls** (`0.0%` unnecessary control edits in benchmark evaluation).
  - `--edit-mode comprehensive`: Evaluates all eligible prose for substantive clarity, coherence, and conciseness while keeping the unchanged original as Candidate 0.
- **Hierarchical Semantic Validation:**
  - Scope-aware spaCy dependency decomposition (`without`, `neither/nor`, `not...or`, `not...but`, `must`/`may`, `only if`, `unless`, `until`, `except`, quantifiers).
  - Category-aware protected entities (`STRICT` for numbers/citations/units/endpoints/schema keys; `SEMANTIC` for software/libraries/domain terms; `FLEXIBLE` for ordinary prose).
  - Local DeBERTa-v3 NLI (`cross-encoder/nli-deberta-v3-xsmall`) + local embeddings (`all-MiniLM-L6-v2`) with three-valued gates (`PASS` / `FAIL` / `UNCERTAIN`) and confidence-aware uncertainty diagnostics.
  - Plain-text DOCX markup & voice guards (blocks newly introduced `$...$`/`**...**`/`` `...` `` delimiters and unprompted first-person `we`/`our` drift on third-person sources).
- **Document Integrity & Academic Transparency:**
  - Preserves original `.docx` untouched; XML-safe write-back preserves tables, hyperlinks, numbering, fields, images, headings, citations, and formatting.
  - Optional bullet/list editing (`--humanise-list-items`, off by default), read-only table advisories, complete coverage accounting, and institutional AI-assistance disclosure export (`cli.py disclosure`).

---

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
```

Configure your Gemini API key in `.env` (or export it in your shell):

```bash
cp .env.example .env
# Set GEMINI_API_KEY=your_key_here inside .env
```

*(Alternatively, run fully offline with `--backend ollama`.)*

---

## CLI Usage

### 1. Inspect document coverage & protected sections (0 API calls)
```bash
.venv/bin/python cli.py inspect "/path/to/report.docx"
```

### 2. Run editorial revision (produces Review Manifest JSON + Interactive HTML Report; original untouched)
```bash
# Recommended V4.3.3 conservative mode (NoProfile default)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 \
  --edit-mode conservative \
  --max-calls 80

# Optional flags:
#   --edit-mode comprehensive      Evaluate all eligible prose (still keeps original as Candidate 0)
#   --humanise-list-items          Also revise qualifying bullet/numbered list items (off by default)
#   --style-profile profile.json   Apply an optional author writing-style profile
#   --entity-mode strict           Enforce strict exact-count matching for all protected entities
#   --backend ollama               Use local Ollama fallback instead of Gemini
#   --engine v3                    Use legacy V3 stable default engine
```

### 3. Review, approve, and export final `.docx`

**Option A — Interactive terminal approval & immediate export:**
```bash
.venv/bin/python cli.py approve "/path/to/report_humanised_review_manifest.json" \
  -o "/path/to/report_Final.docx"
```

**Option B — Browser HTML review + CLI apply:**
1. Open the generated `*_approval.html` in any browser, inspect diffs / semantic propositions / uncertainty flags, approve or reject each paragraph, and click **Export Decisions JSON**.
2. Apply only your approved revisions into a new `.docx`:
```bash
.venv/bin/python cli.py apply "/path/to/report_humanised_review_manifest.json" \
  --decisions "/path/to/decisions.json" \
  -o "/path/to/report_Final.docx"
```

### 4. Export transparent AI-assistance disclosure (JSON + Markdown)
```bash
.venv/bin/python cli.py disclosure "/path/to/report_humanised_review_manifest.json"
```

### 5. Optional: Extract an author style profile from your own prior writing
```bash
.venv/bin/python cli.py profile "/path/to/your_prior_report.docx" -o data/my_style_profile.json
```

---

## Verification & Release Benchmarks (`V4.3.3`)

```bash
# Run full regression & architectural isolation suite (66 passed: 60 V3/V4.3.3/V5 + 6 V5.1 tests)
.venv/bin/pytest -v

# Run 24-case scope propagation & semantic alignment benchmark
PYTHONPATH=. .venv/bin/python eval/scope_alignment_benchmark.py

# Run 76-case held-out fault-injection benchmark (Split A 52 + Split B 24)
PYTHONPATH=. .venv/bin/python eval/heldout_fault_benchmark.py
```

Measured `V4.3.3` release verification highlights (full reports in `data/release_v432/`):
- **Regression tests:** `52 / 52` passed at `V4.3.3` freeze (`66 / 66` on `v5-multi-provider-exp`).
- **Offline validator benchmarks (`n = 120` across Splits A/B/C + Scope-24):** `100.0%` hard fault recall (`78/78`), `0.0%` factual escape rate, `2.38%` false-rejection rate (`1/42`).
- **Comparative evaluation vs Direct Gemini (`20`-block pre-registered sample across 4 unseen documents + separate FinBotics regression, `62/100` total calls):**
  - Unseen factual gate failures in output: **`0.0%` (`V4.3.3`) vs `43.8%` (`Direct Gemini`)** (`0.0%` vs `75.0%` on FinBotics).
  - Unnecessary edits on clean controls: **`0.0%` (`V4.3.3`) vs `100.0%` (`Direct Gemini`)**.
  - Numbers/citations lost: **`0` / `0`**; DOCX XML integrity errors: **`0`** across all exported documents.
- **Documented limitation:** Single-reviewer blind evaluation (`n = 40` on `V4.3.2`) achieved `44.4%` (`4/9`) decisive candidate preference on `obvious_defect_proposed` items (`dQ` correlation `r = +0.0373`), below the `80%` release target. `--engine v3` remains the CLI default until multi-reviewer blind preference evaluation confirms `>= 80%` preference.

---

## V5 / V5.1 Editorial Intelligence & Multi-Provider Backends (`v5-multi-provider-exp`)

Default behavior (`--engine v3`, `--backend gemini`, `gemini-3.5-flash-lite`, `NoProfile`, mandatory human approval) is **unchanged**. Experimental V5.1 additions on `v5-multi-provider-exp` include:
- Context-sensitive syntactic grammar evaluation (`humaniser/quality/grammar.py`: `0/80` false positives on V4.3.2 blind-eval texts; caught `V5-02`/`V5-08` and `MIT p_0028` / `H-04`).
- Strengthened epistemic/modality preservation (`humaniser/quality/factual.py`: blocks `intent_to_assertion`, `conditional_to_mandatory`, `proposed_to_implemented`, `recommendation_to_mandatory`, `possibility_to_certainty`).
- Targeted Unicode normalization (`humaniser/protect/unicode_norm.py`: resolves Groq `U+202F`/`U+2011` artifacts without converting math symbols or accents).
- Rebuilt 9-dimension editorial quality matrix (`humaniser/quality/matrix.py`) with original-baseline protection and verified grammar-fix acceptance.
- Optional OpenAI-compatible backends (`--backend groq`, `--backend xai`) and dual-provider `--backend hybrid` + `--difficult-review` via zero extra dependencies (`httpx`) and per-provider token/retry telemetry.

```bash
# Safely detect GEMINI_API_KEY / GROQ_API_KEY / XAI_API_KEY presence (values are never printed)
.venv/bin/python cli.py check-provider --backend groq
.venv/bin/python cli.py check-provider --backend groq --live

# Optional Groq Cloud run (free tier: conservative 4-8 RPM / 100 RPD pacing)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --backend groq --model openai/gpt-oss-120b --rpm-limit 4 --rpd-limit 90 --max-calls 40

# Optional Hybrid Gemini + Groq run with difficult-passage review
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --backend hybrid --edit-mode comprehensive --difficult-review --max-calls 40

# Optional xAI Grok run (prepaid/promotional credits; no permanent free tier)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --backend xai --model grok-4.7 --max-calls 40
```

See `data/v5_audit/`, `data/v51_audit/`, and [`data/v51_audit/cli_and_usage_v51.md`](data/v51_audit/cli_and_usage_v51.md) for V5/V5.1 audit reports, held-out benchmark results (`51/55` calls, `$0.00`), the blinded review UI (`data/v51_audit/blind_eval_v51_heldout.html`), and release recommendation.

---

## V6 / V6.1 Specialized Linguistic Reconstruction Engine (`--engine v6`, Branch: `v6-linguistic-engine`)

Opt-in V6.1 upgrade (`--engine v6`, preserving `--engine v3 --backend gemini` default, `v3-baseline`, and `v5.1-baseline` tags; **`79/79` passing regression tests**):
- **Verified Human Corpus & Apple MLX QLoRA Fine-Tuning (`humaniser/training/`):** Acquires, PII-scrubs, deduplicates, and anti-leakage checks 8 separated register corpora (`IteraTeR`, `CoEdIT`, `ASSET`, `JFLEG`, `PAWS`, pre-2022 NASA NTRS Public Domain, IETF RFCs/Python PEPs, and register-isolated Reddit `SHP` / `tweet_eval`), training a real Apple M4 QLoRA adapter (`models/v6_mlx_adapter`, `Qwen2.5-3B-Instruct-4bit`, `rank=16`, `12` layers, `val_loss: 2.750 -> 0.803`, `test_loss: 0.729`, `100%` held-out number preservation).
- **Contextual 2–3 Sentence-Group Reconstruction (`humaniser/engine/sentence_group_v6.py`):** Partitions multi-sentence paragraphs into cohesive 2–3 sentence semantic units (zero orphaned tails), reconstructs with flexible sentence counts/openings/lengths, and validates the complete stitched paragraph holistically.
- **Dedicated Comprehensive Paraphrasing Mode (`--edit-mode comprehensive_paraphrase`):** Generates validated alternatives for every eligible body paragraph (even with 0 grammar defects), automatically covers prose bullet points, and generates read-only validated alternatives for prose-heavy table cells without mutating protected table XML — with explicit 5-tier coverage reporting.
- **Tri-Model Collaboration (`--backend local_hybrid`):** Combines fine-tuned Local Apple MLX (`--backend mlx`), Gemini (`technical_coherence` audit), and Groq (`grammar_syntax` audit) under strict V6.1 factual safeguards (blocking adjacent/conjunction/parenthetical entity duplication, fabricated numbers, capability-to-mandatory escalation, and coordinated future-plan drift).
- **Diagnostic Linguistic Analysis (`humaniser/linguistic/diagnostics_v6.py`):** 8-dimension diagnostic suite (sentence-length distributions, lexical/syntactic diversity, vocabulary complexity, opening repetition, clause distribution, rhythm, discourse coherence, plus optional informational-only local MLX perplexity).

```bash
# 1. Recommended V6.1 Hybrid Collaborative Mode (strongest defect reduction & quality)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend hybrid --edit-mode structural \
  --candidates 3 --critique-rounds 1 --max-rounds 1 --max-calls 120

# 2. V6.1 Comprehensive Paraphrasing with Tri-Model Local MLX + Gemini + Groq (prose + bullets + table review)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend local_hybrid --edit-mode comprehensive_paraphrase \
  --candidates 3 --critique-rounds 1 --max-rounds 1 --max-calls 120

# 3. Fully Offline Local Fine-Tuned Apple MLX Mode ($0.00, 0 cloud calls)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v6 --backend mlx --edit-mode comprehensive_paraphrase --candidates 2
```

See `data/v6_training/` (dataset provenance & audit), `data/v6_research/` (Phases 1–3, 7–9 research), `data/v6_audit/` (V6.0 4-arm audit), and `data/v61_audit/` (V6.1 5-arm comparative report `v61_final_evaluation_report.md` and zero-leak blind UI `blind_eval_v61.html`).
