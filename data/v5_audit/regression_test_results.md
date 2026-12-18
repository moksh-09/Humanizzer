# V5 Deliverable 5 — Regression & Security Test Results

**Date:** 2026-12-18  
**Branch:** `v5-multi-provider-exp`  
**Command:** `.venv/bin/pytest -v`  
**Result:** **`60 passed, 0 failed`** (`34.05s`)

---

## 1. Test Breakdown

| Suite | Count | Status | Coverage |
| :--- | :---: | :---: | :--- |
| `tests/test_pipeline.py` (Frozen V3) | 8 | **8/8 PASS** | V3 amendments 1–13, XML-safe DOCX replacement, quota/preflight, style profile & matrix |
| `tests/test_v4_hierarchical.py` (Frozen V4.0–V4.3.3) | 44 | **44/44 PASS** | Category-aware entities, scope propagation, directional causality, NLI alignment, coverage, bullets, tables, authorship disclosure, markup/voice guards, architectural isolation |
| `tests/test_v5_providers.py` (New V5 Offline Provider & Security Suite) | 8 | **8/8 PASS** | Defaults preserved, zero secret fields on `HumaniserConfig`, factory dispatch & per-provider quota/cache isolation, HTTPS & credential-in-URL refusal, mocked `GET /models` + `POST /chat/completions` preflight (`200/401/404/429`), `<think>` stripping, sequential `400` fallback (`response_format` + `max_completion_tokens`), `Retry-After` backoff & single quota slot per logical call, zero canary secret leakage across `PreflightResult`/`QuotaExhaustedError`/`repr`/SQLite/JSON/HTML/DOCX, and `_run_arm()` + `quota_halted` zero-extra-call short-circuit |

---

## 2. Frozen V4.3.3 Core Integrity Verification (SHA-256)

Verified against `data/release_v432/final_release_checkpoint.json` (`49` core Python files):
- **Byte-for-byte identical to frozen V4.3.3:** **`45 / 49`** files (`factual.py`, `proposition_validator.py`, `docx_writer.py`, `approval.py`, `editor_v4.py`, `matrix.py`, `pipeline.py`, `masker.py`, `entailment.py`, etc. — **0 bytes changed**).
- **Modified strictly for optional provider wiring:** **`4 / 49`** files (`humaniser/config.py`, `humaniser/llm/__init__.py`, `humaniser/llm/provider.py`, `cli.py`).
