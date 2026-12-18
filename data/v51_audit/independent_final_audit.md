# Independent Read-Only Audit Report — `v5-multi-provider-exp` (V5.1)

**Auditor:** Agent E (Read-Only Independent Auditor)  
**Overall Audit Verdict:** **PASS WITH MINOR NOTES** *(All 7 minor documentation notes resolved post-audit — see Section 6.)*  
*(Zero blocking code, security, safeguard, or benchmark-integrity issues.)*

---

## 1. Source Code & Safeguard Integrity — **PASS**

- **Targeted Unicode Normalization (`humaniser/protect/unicode_norm.py`):**
  - `normalize_for_validation(text, *, reference_text=None)` normalizes only `U+202F`, `U+00A0`, `U+2009`, `U+2007` to ASCII space, `U+2011`/`U+2010` to `-`, and `<digit> %` -> `<digit>%` only when `reference_text` uses `<digit>%`. Math symbols (`×`, `⁻³`, `≤`, `°C`), accents (`ü`), and en/em dashes (`–`, `—`) are preserved intact.
  - Verified wired at comparison time in `humaniser/protect/masker.py` (`L16, L157–158, L172, L389–390`), `humaniser/quality/factual.py` (`L20, L84, L90, L480–481`), `humaniser/quality/proposition_validator.py` (`L22, L329–330`), and `humaniser/quality/matrix.py` (`L20, L239–240, L293–294, L308–309`), plus candidate artifact cleanup `normalize_llm_typography_artifacts` in `humaniser/engine/editor_v4.py` (`L28, L443, L561, L748, L863`).
- **Context-Sensitive Grammar (`humaniser/quality/grammar.py`):**
  - Uses local `spaCy` (`en_core_web_sm`) + `nltk.corpus.wordnet.morphy` (`0` API calls) across 8 defect classes (`duplicate_determiner`, `indefinite_article`, `missing_connector`, `subject_verb_agreement`, `pronoun_number_agreement`, `tense_inconsistency`, `incomplete_sentence`, `punctuation_error`, `duplicate_word`, `awkward_construction`, `academic_contraction`). Protects citations, URLs, code spans, and OOV technical verbs.
- **Epistemic & Modality Safeguards (`humaniser/quality/factual.py`):**
  - `_check_epistemic_and_modality_shifts()` (`L204–269`) deterministically checks `intent_to_assertion`, `conditional_to_mandatory`, `proposed_to_implemented`, `recommendation_to_mandatory`, and `possibility_to_certainty`. Enforced inside `_check_altered_certainty_and_limitations()` -> `validate_factual_consistency()` -> `validate_propositions()`.
- **Editorial Matrix, Triage & Hybrid Loop (`matrix.py`, `triage.py`, `models.py`, `editor_v4.py`):**
  - Original paragraph remains Candidate 0 (`r0_c0_original`). `candidate_beats_original()` is only applied when `vrep.overall != "fail"`. Model agreement in Hybrid mode never bypasses `validate_propositions()`, NLI, or DOCX write-back gates (`_is_block_eligible_for_writeback` in `docx_writer.py`).
- **Provider Isolation, Telemetry & Production Defaults (`provider.py`, `pipeline.py`, `config.py`, `cli.py`):**
  - `QuotaTracker` uses provider-namespaced state files (`quota_state_{safe_key}.json`) and tracks `calls_made_session`, `cache_hits_session`, `prompt_tokens_session`, `completion_tokens_session`, `total_tokens_session`, `retries_session`.
  - `create_hybrid_providers()` isolates Gemini (`<=10 RPM`) and Groq (`<=4 RPM`, `<=90 RPD`). `_sanitize_error_text()` scrubs env secrets, Bearer tokens, and API key patterns (`AIza...`, `gsk_...`, `xai-...`, `sk-...`).
  - Production defaults confirmed in `humaniser/config.py` and `cli.py`: `engine="v3"`, `llm_backend="gemini"`, `gemini_model="gemini-3.5-flash-lite"`, `ENGINE_VERSION_V4 == "4.3.3"`, `style_profile_path=None` (`NoProfile`), `require_human_approval=True` (`auto_approve=False`).
- **Detector Isolation:**
  - `humaniser/quality/experimental.py` is strictly informational (`enable_experimental_signals=False` by default, `ai_probability=None`). Regex scan across `humaniser/` (excluding `humaniser/writeback/Downloads/`) found zero detector APIs or optimization hooks, and `test_architectural_isolation_editing_never_imports_detector_research` passes.

---

## 2. Credential Hygiene & Git Hygiene — **PASS**

- **`git check-ignore -v` verified:** `.env` (`.gitignore:1`), `data/v5_audit/.v5_bench_cache/` (`.gitignore:8`), `data/v51_audit/.v51_bench_cache/` (`.gitignore:9`), `data/v51_audit/.v51_docx_verify/` (`.gitignore:10`), and `*.sqlite3` (`.gitignore:11`) are all gitignored.
- **Credential Scan:** Regex scan for `(AIza...|gsk_...|xai-...|sk-...)` across `humaniser/`, `tests/`, `eval/`, `data/v51_audit/`, `cli.py`, and `README.md` (excluding `.env*` and `humaniser/writeback/Downloads/`) returned **only** 5 synthetic unit-test canary strings in `tests/test_v5_providers.py` (`L35–37`, `L317`, `L320`). Zero real API keys or credential-printing statements found in `humaniser/` or `cli.py`.

---

## 3. Numerical Reconciliation Across Deliverables vs Ground-Truth Artifacts — **VERIFIED WITH MINOR DOC NOTES**

- **Pytest Suite:** `.venv/bin/pytest -q` executed live by Agent E -> **`66 passed, 5 warnings in 43.69s`**.
- **Standalone Benchmarks (read-only execution via `.venv/bin/python`):**
  - `eval/scope_alignment_benchmark.py` (`Scope-24`): `24` cases (`12` fault, `12` valid), `hard_fault_recall = 1.0` (`12/12`), `factual_escape_rate = 0.0`, `false_rejection_rate = 0.0` (`0/12`), `valid_pass_rate = 1.0` (`6.483s` live vs `6.038s` earlier run).
  - `eval/heldout_fault_benchmark.py`:
    - `Split A (52)`: V4 `36/36` (`100.0%` recall), `0/16` FRR (`1` valid uncertain); V3 `26/36` (`72.2%` recall), `0/16` FRR.
    - `Split B Zero-Touch (24)`: V4 `18/18` (`100.0%` recall), `0/6` FRR; V3 `13/18` (`72.2%` recall), `0/6` FRR.
- **Stage 1 Cached Replay (`cached_replay_report.md` vs `cached_replay_results.json`):**
  - **100% match:** Controls edited `0/3` across all 4 configs; defects proposed (Clean PASS) `3/6 (3)`, `2/6 (2)`, `1/6 (1)`, `2/6 (2)`; grammar fixed `1/7`, `3/7`, `2/7`, `5/7`; rejected candidates `5`, `7`, `10`, `11`; `V5-02`/`V5-08`/`V5-07` flags match.
- **Stage 2 Held-Out Benchmark (`heldout_benchmark_results.md` & `gemini_groq_comparative_report.md` vs `heldout_benchmark_results.json` & `v51_heldout_dataset.json`):**
  - **100% match:** Total live calls `51 / 55`, `$0.00` cost; Gemini `27` live calls, `7` cache hits, `20,920` prompt tokens, `2,434` completion tokens, `23,354` total tokens, `0` retries, `154` daily remaining; Groq `24` live calls, `6` cache hits, `19,743` prompt tokens, `3,114` completion tokens, `22,857` total tokens, `0` retries, `67` daily remaining.
  - Per-arm summary (`20/20/11` live calls, `0/0/13` cache hits, `19/19/24` logical attempts, `2/3`, `2/3`, `1/3` controls, `3/7 (3)`, `2/7 (2)`, `2/7 (2)` non-controls, `1/1` grammar fixed, `6/7/12` flawed blocked, `0/0` numbers/citations lost, `136.95s / 245.61s / 100.75s`, `1435.9 MB` RSS), all `H-01..H-10` per-item outcomes and `Q` scores, and `docx_export_verification` (`approved_applied=3`, `blocked_factual=0`, `integrity_errors=[]`, `tables_preserved=1`, `paragraphs_count=11`) all match `heldout_benchmark_results.json` exactly.
- **V4.3.2 Owner Blind-Eval Offline Correlation (`editorial_ranking_report.md` vs `data/release_v432/human_eval/blind_eval_owner.json`):**
  - **100% match** when evaluated offline (`use_nli=False, use_embeddings=False`) with `validate_propositions()` gating: `n=10` non-failing decisive (`r = -0.0094`), `n=38` non-unable (`r = +0.0106`), `n=26` decisive (`r = +0.0126`), `14 / 40` accepted (`2 / 7 = 28.6%` decisive wins), and dimension correlations `d_conciseness = +0.2383`, `d_clarity = -0.0461`, `d_technical_precision = -0.0660`, `d_coherence = -0.1233`, `d_author_intent = -0.3195`.

---

## 4. Blind Eval & Evidence Segregation — **PASS WITH MINOR NOTE**

- **`data/v51_audit/blind_eval_v51_heldout.html`:**
  - Verified **`0` leaks** of `gemini`, `groq`, `gpt-oss`, `ollama`, `hybrid`, `arm a`, `arm b`, `arm c`, or `flash-lite`.
  - Covers all **`10` pairs (`H-01..H-10`)** with zero pre-populated or fabricated ratings.
- **Evidence Segregation & Unresolved Limitations:**
  - Reports (`editorial_ranking_report.md`, `final_release_recommendation_v51.md`, `README.md`) clearly distinguish genuine single-reviewer V4.3.2 human feedback (`blind_eval_owner.json`, `n=40`), AI reassessment, and automated scores.
  - All unresolved limitations are candidly disclosed without hype: weak V4.3.2 `r` correlation (`UNMET` `>=80%` gate), `H-01..H-10` human review `PENDING`, Hybrid missing `H-05` (`r0_sentence` bypassed) and relying `3/3` on Gemini on live `H-01..H-10`, `H-01` clean control trimmed by 3 words under `comprehensive` mode in Gemini-only/Groq-only, and spelling typos (`assesment` in `H-05`) / real-word malapropisms (`Bayesian interference` in `H-06`) remaining outside deterministic syntactic grammar scope.

---

## 5. Discrepancies Found by Agent E & Post-Audit Resolution Status

| File | Issue Identified by Agent E | Severity | Resolution Applied Post-Audit |
| :--- | :--- | :---: | :--- |
| `data/v51_audit/editorial_ranking_report.md` (`L14–24`) | Weight table & conciseness band did not match exact `matrix.py` formula (`L533, L565–570, L648–670`). | `minor` | **Resolved:** Updated weights (`0.22/0.22/0.18/0.14/0.10/0.07/0.07` NoProfile; `0.20/0.20/0.17/0.13/0.10/0.07/0.06/0.07` Custom), `coherence = 0.50*discourse_continuity + 0.50*coherence_df`, and `-14%..+12%` (`-26%` w/ fluff) band. |
| `data/v51_audit/grammar_evaluation_report.md` (`L9, L16`) | Outdated `evaluate_grammar` signature and `missing_connector` example (`"informs them to new routing"`). | `minor` | **Resolved:** Updated to exact signature `evaluate_grammar(text: str, *, allow_contractions: bool = False, block_type: str = "body")` and exact `<NOUN> such <PROPN/NOUN>` rule description. |
| `data/v51_audit/unicode_normalization_report.md` (`L13–17`) | Omitted `reference_text`, listed unimplemented `U+200A`/curly quotes, omitted `<digit> %` handling. | `minor` | **Resolved:** Updated `unicode_normalization_report.md` to match `unicode_norm.py` `L16–47` 1:1. |
| `data/v51_audit/semantic_validation_report.md` (`L46`) | Cited `nli-deberta-v3-small` instead of `nli-deberta-v3-xsmall`. | `minor` | **Resolved:** Corrected to `cross-encoder/nli-deberta-v3-xsmall` matching `config.py:93`. |
| `data/v51_audit/cli_and_usage_v51.md` & `README.md` | Referenced `*_review_report.html` instead of `*_approval.html`. | `minor` | **Resolved:** Corrected to `*_approval.html` matching `pipeline.py:119`. |
| `data/v51_audit/editorial_ranking_report.md` & `final_release_recommendation_v51.md` | Referenced `v5_blind_eval_ai_reassessment.json` without clarifying it lives outside the repo. | `minor` | **Resolved:** Clarified exact external path (`/Users/mokshmathukia/Downloads/v5_blind_eval_ai_reassessment.json`, not stored in repository). |
| `data/v51_audit/gemini_groq_comparative_report.md` (`L44`) | Displayed `67 / 100 (Groq RPD)` vs `daily_remaining: 67`. | `info` | **Resolved:** Clarified `67` *(under Groq's documented `100` RPD free tier)*. |
