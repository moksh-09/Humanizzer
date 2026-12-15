# Document Humaniser v3

End-to-end `.docx` editorial revision pipeline built for academic and engineering reports — with **Gemini 3.5 Flash-Lite**, **separated Mandatory Factual Validation & Clarity Quality Matrix**, **XML-safe paragraph replacement**, **persistent API caching & quota management**, and a **Human-in-the-Loop approval workflow**.

## Core Architecture (v3)

1. **Strict Document Filtering ([docx_reader.py](humaniser/ingest/docx_reader.py))** — automatically skips cover/front matter, declarations, certificates, signatures, table-of-contents entries, lists of tables/figures, abbreviations, keywords, headings, captions, equations (`m:oMath`), screenshot placeholders, previously generated suggestions, and references.
2. **Occurrence-Count Tech & Code Masking ([masker.py](humaniser/protect/masker.py))** — locks citations, numbers/stats, libraries (`PDF.js`, `PaddleOCR`, `OpenCV`, `TallyPrime XML`), XML tags, schema keys, and code while preserving the **exact expected occurrence count** of every protected entity (blocking both dropped terms and duplicated library names).
3. **Gemini 3.5 Flash-Lite Provider ([provider.py](humaniser/llm/provider.py))** — uses the official `google-genai` SDK (`gemini-3.5-flash-lite`) with **preflight model & live quota verification**, persistent SQLite response cache, RPM/RPD quota tracking, exponential backoff, and graceful `QuotaExhaustedError` recovery. Ollama (`--backend ollama`) and offline mode (`--backend none`) remain available.
4. **Separated Mandatory Factual Validation Hard Gate ([factual.py](humaniser/quality/factual.py))** — validates EVERY candidate and EVERY repair round against the **original source paragraph** for:
   - placeholder integrity & protected entity occurrence counts
   - citation and numerical preservation
   - omitted claims & unsupported additions (including hallucinated TOC descriptions)
   - changed requirements (`must`/`required` vs `may`/`optional`)
   - altered certainty & missing limitations/caveats
   - polarity/directional contradictions + embedding semantic floor (`sentence-transformers`)
   - **No factually-failed candidate can ever proceed to write-back.**
5. **Stylistic Quality Matrix & Multi-Candidate Optimizer ([matrix.py](humaniser/quality/matrix.py), [optimizer.py](humaniser/engine/optimizer.py))** — starts with **2 candidates** and at most **2 targeted sentence-repair rounds** (configurable), optimizing strictly for **clarity, readability, coherence, grammatical accuracy, conciseness, and author-approved style preferences** (`cli.py profile`). Experimental statistical signals ([experimental.py](humaniser/quality/experimental.py)) are strictly separated, opt-in, informational-only, and never part of the optimisation objective.
6. **XML-Safe Replacement & Human Approval ([docx_writer.py](humaniser/writeback/docx_writer.py), [approval.py](humaniser/review/approval.py), [report.py](humaniser/quality/report.py))** — replaces paragraphs cleanly in a new `<name>_humanised.docx` copy (never overwriting the original) while preserving `w:pPr`, numbering, bookmarks, hyperlinks, Word fields, citations, and cross-references, backed by an interactive HTML approval report and complete JSON revision history.

## Quick Start

```bash
# 1. Extract your personal author style profile from a prior report
.venv/bin/python cli.py profile /path/to/your_report.docx -o data/style_profile.json

# 2. Preview which paragraphs are targeted vs skipped (declarations, TOC, signatures, etc.)
.venv/bin/python cli.py inspect /path/to/your_report.docx

# 3. Run with Gemini 3.5 Flash-Lite (stages revisions for human approval first)
export GEMINI_API_KEY="your-key"
.venv/bin/python cli.py humanise /path/to/your_report.docx --style-profile data/style_profile.json

# 4. Approve interactively in terminal (or via the generated HTML approval page + `cli.py apply`)
.venv/bin/python cli.py approve /path/to/your_report_humanised_review_manifest.json

# Optional: apply immediately for factually-valid paragraphs, or use local Ollama
.venv/bin/python cli.py humanise /path/to/your_report.docx --auto-approve
.venv/bin/python cli.py humanise /path/to/your_report.docx --backend ollama --auto-approve
```

## Run Tests

```bash
.venv/bin/pytest -v
```
