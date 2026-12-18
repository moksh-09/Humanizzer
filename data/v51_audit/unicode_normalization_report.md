# V5.1 Deliverable 6 — Unicode Compatibility & Normalization Report

## 1. Root Cause Observed in V5
During the V5 comparative benchmark, Groq (`openai/gpt-oss-120b`) regularly emitted typographic Unicode characters inside otherwise identical numerical/hyphenated technical expressions:
- `U+202F` (NARROW NO-BREAK SPACE) inside numbers/units (e.g., `80\u202f%` instead of `80%` or `80 %`)
- `U+2011` (NON-BREAKING HYPHEN) inside compound technical terms and hyphenated expressions (e.g., `real\u2011time`, `pass\u2011or\u2011fail`)

In V4.3.3, literal string/regex matching in entity masking, numerical extraction, and citation validation treated these typographic variants as mismatched tokens, triggering false validation failures.

## 2. Targeted Normalization Design
Created [`humaniser/protect/unicode_norm.py`](../../humaniser/protect/unicode_norm.py) with two strictly scoped functions (avoiding blanket ASCII transliteration):

1. **`normalize_for_validation(text: str, *, reference_text: str | None = None) -> str`**
   - Wired into [`humaniser/protect/masker.py`](../../humaniser/protect/masker.py), [`humaniser/quality/factual.py`](../../humaniser/quality/factual.py), [`humaniser/quality/proposition_validator.py`](../../humaniser/quality/proposition_validator.py), and [`humaniser/quality/matrix.py`](../../humaniser/quality/matrix.py) for comparison-time validation normalization only.
   - Maps narrow/non-breaking/thin/figure spaces (`U+202F`, `U+00A0`, `U+2009`, `U+2007`) to standard ASCII space.
   - Maps non-breaking hyphen (`U+2011`) and Unicode hyphen (`U+2010`) to ASCII hyphen-minus (`-`).
   - Collapses `<digit> %` -> `<digit>%` only when `reference_text` uses unspaced `<digit>%`.
   - **Explicitly preserves:** mathematical operators and symbols (`×`, `−` `U+2212`, `±`, `≤`, `≥`, `≠`, `≈`, `∑`, `μ`, `°C`), superscripts/subscripts (`⁻³`, `²`), accented/international characters (`ü`, `é`, `ö`), em-dashes (`—`), and en-dashes (`–`).

2. **`normalize_llm_typography_artifacts(candidate: str, original: str) -> str`**
   - Wired into [`humaniser/engine/editor_v4.py`](../../humaniser/engine/editor_v4.py) on generated candidates and repair outputs.
   - Cleans LLM-injected `U+202F` / `U+2011` artifacts ONLY when those characters were NOT already present in `original`, preserving intentional source document typography while preventing Groq typography artifacts from entering DOCX write-back.

## 3. Verification Results
- **Regression test (`tests/test_v51_editorial.py::test_v51_unicode_normalization_fixes_groq_artifacts_without_corrupting_math_or_hiding_edits`):** PASSED.
  - Confirmed `U+202F` and `U+2011` variants pass numerical, entity, and citation validation cleanly.
  - Confirmed genuine numerical edits wrapped in `U+202F` (e.g., `"80\u202f%"` -> `"75\u202f%"`) remain **rejected** by factual validation.
  - Confirmed mathematical and international glyphs (`×`, `⁻³`, `≤`, `°C`, `ü`, `—`) remain byte-for-byte intact.
- **Stage 1 cached replay & Stage 2 live held-out benchmark:**
  - Zero false numerical or citation mismatches caused by `U+202F`/`U+2011` across all `24` live Groq calls and `51` cached V5 candidates.
  - Exported DOCX integrity verification recorded `0` XML/character integrity errors.
