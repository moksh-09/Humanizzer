# V5.1 Deliverable 7 — Regression Test & Verification Results

**Verification Run:** Fresh execution after all V5.1 source edits (`pytest` + `eval/` benchmarks + held-out DOCX export check).

## 1. Pytest Regression Suite (`66 / 66` Passed)
```text
$ .venv/bin/pytest -q
66 passed, 5 warnings in 38.06s
```
- `0` failed, `0` skipped, `0` weakened assertions.
- Covers all `60` inherited V3 / V4.3.3 / V5 tests (`tests/test_pipeline.py`, `tests/test_v4_hierarchical.py`, `tests/test_v5_providers.py`, including architectural detector isolation and `ENGINE_VERSION_V4 == "4.3.3"` compatibility) plus `6` new V5.1 tests in [`tests/test_v51_editorial.py`](../../tests/test_v51_editorial.py):
  - Grammar detection across authentic defects (`V5-02`, `V5-08`, `MIT p_0028`) and protection of OOV technical verbs/enumerations.
  - Modality and epistemic shift blocking (`"is intended to isolate"` -> `"isolates"`, `"would need to record"` -> `"must record"`, `"proposed"` -> `"deployed"`, `"should"` -> `"must"`) while preserving valid paraphrases (`"aims to isolate"`).
  - Targeted Unicode normalization (`U+202F` / `U+2011`) preserving `×`, `⁻³`, `≤`, `°C`, `ü`, `—` while still rejecting genuine numerical edits (`"80\u202f%"` -> `"75\u202f%"`).
  - Quality matrix non-regression vetoes (qualifier-deletion `PAIR-36` inflation blocked; `defer_embeddings` consistency).
  - Verified grammar repair acceptance (`cand.grammar_issue_count < orig.grammar_issue_count`).
  - Hybrid Gemini + Groq quota isolation, telemetry capture (`prompt_tokens_session`, `completion_tokens_session`, `total_tokens_session`, `retries_session`), and CLI `--backend hybrid` / `--difficult-review` option wiring.

## 2. Standalone Validator & Alignment Benchmarks
| Benchmark Command | Total Cases | Hard Fault Recall | Factual Escape Rate | False Rejection Rate | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PYTHONPATH=. .venv/bin/python eval/scope_alignment_benchmark.py` | `24` (`12` fault, `12` valid) | **`100.0%` (`12/12`)** | `0.0%` | **`0.0%` (`0/12`)** | `6.038s` (`251.6 ms/case`) |
| `PYTHONPATH=. .venv/bin/python eval/heldout_fault_benchmark.py` — Split A (V4/V5.1) | `52` (`36` fault, `16` valid) | **`100.0%` (`36/36`)** | `0.0%` | **`0.0%` (`0/16`)** *(1 valid uncertain)* | — |
| `PYTHONPATH=. .venv/bin/python eval/heldout_fault_benchmark.py` — Split B Zero-Touch (V4/V5.1) | `24` (`18` fault, `6` valid) | **`100.0%` (`18/18`)** | `0.0%` | **`0.0%` (`0/6`)** | — |

## 3. Real Multi-Element DOCX Export Verification
Verified via [`run_v51_heldout_benchmark.py`](./run_v51_heldout_benchmark.py) -> `docx_export_verification` in [`heldout_benchmark_results.json`](./heldout_benchmark_results.json):
- `exported_docx`: `data/v51_audit/.v51_docx_verify/heldout_bundle_final.docx`
- `approved_applied`: `3`
- `blocked_factual`: `0`
- `integrity_errors`: `[]` (`0` XML/structural errors)
- `tables_preserved`: `1`
- `paragraphs_count`: `11`
