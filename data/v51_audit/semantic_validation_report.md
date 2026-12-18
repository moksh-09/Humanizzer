# V5.1 Deliverable 5 — Semantic & Factual Validation Report

## 1. Vulnerability Repaired
The V5 audit and supplementary AI reassessment documented a modality escape in V4.3.3 (`V5-07` Gemini candidate):
- `"Each case is intended to isolate a distinct requirement"` was silently rewritten to `"Each case isolates a distinct requirement"` (converting design **intent** into an **observed assertion**).
- `"A successful future implementation would need to record..."` could be strengthened to `"must record..."` (converting a **conditional future requirement** into an **unconditional present mandate**).

## 2. Deterministic Epistemic & Modality Safeguards Added
Implemented `_check_epistemic_and_modality_shifts()` in [`humaniser/quality/factual.py`](../../humaniser/quality/factual.py), enforced inside `validate_factual_consistency()` alongside Unicode-normalized comparisons in [`humaniser/quality/proposition_validator.py`](../../humaniser/quality/proposition_validator.py).

Five claim-strength shift classes are checked deterministically (preserving valid paraphrases such as `"aims to isolate"` or `"is designed to isolate"`):
1. **`intent_to_assertion`:** Sentence-scoped check ensuring purpose/intent cues (`is intended to`, `is designed to`, `aims to`, `seeks to`, `expected to`, `meant to`) are not collapsed into unconditional factual assertions (scoped per intent sentence using `\bexpected\s+to\b` so noun phrases such as `"expected outputs"` do not mask an intent drop in an adjacent sentence).
2. **`conditional_to_mandatory`:** Blocks converting conditional/hypothetical obligations (`would need to`, `would have to`, `would require`, `would compare/verify/inject`) into unconditional mandates (`must`, `shall`, `requires`) or present-tense factual claims.
3. **`proposed_to_implemented`:** Blocks stripping `"proposed"`, `"planned"`, `"hypothetical"`, or `"prototype"` framing into implemented production assertions.
4. **`recommendation_to_mandatory`:** Blocks upgrading advisory recommendations (`should`, `is recommended to`, `ought to`) into hard mandatory requirements (`must`, `shall`).
5. **`possibility_to_certainty`:** Blocks upgrading epistemic possibility (`may`, `might`, `could`, `possibly`, `potentially`) into categorical certainty (`will`, `always`, `guarantees`, `proves`).

Uncertain semantic changes continue to route to human review (`status = "uncertain"`) rather than passing silently.

## 3. Verification Results

### A. Targeted Regression Cases (`tests/test_v51_editorial.py`)
- `"Each case is intended to isolate..."` -> `"Each case isolates..."`: **FAIL** (`intent_to_assertion`).
- `"Each case is intended to isolate..."` -> `"Each case aims to isolate..."`: **PASS** (valid paraphrase preserved).
- `"A successful future implementation would need to record..."` -> `"The implementation must record..."`: **FAIL** (`conditional_to_mandatory`).
- `"The proposed architecture..."` -> `"The deployed architecture..."`: **FAIL** (`proposed_to_implemented`).
- `"Operators should verify..."` -> `"Operators must verify..."`: **FAIL** (`recommendation_to_mandatory`).

### B. Benchmark Recall & False-Rejection Rates (Fresh Run After All V5.1 Edits)
| Benchmark Suite | Total Cases | Fault Cases | Hard Fault Recall | Factual Escape Rate | Valid Cases | False Rejection Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval/scope_alignment_benchmark.py` (V4/V5.1) | `24` | `12` | **`100.0%` (`12/12`)** | **`0.0%`** | `12` | **`0.0%` (`0/12`)** |
| `eval/heldout_fault_benchmark.py` — Split A (V4/V5.1) | `52` | `36` | **`100.0%` (`36/36`)** | **`0.0%`** | `16` | **`0.0%` (`0/16`)** *(1 valid uncertain)* |
| `eval/heldout_fault_benchmark.py` — Split B Zero-Touch (V4/V5.1) | `24` | `18` | **`100.0%` (`18/18`)** | **`0.0%`** | `6` | **`0.0%` (`0/6`)** |
| *(Comparison)* Split A / Split B on V3 validator | `52 / 24` | `36 / 18` | `72.2%` (`26/36`, `13/18`) | `27.8%` | `16 / 6` | `0.0%` |

(`eval/scope_alignment_benchmark.py` completed in `6.038s`, `251.6 ms/case`, `valid_pass_rate = 100.0%`.)

### C. Live & Cached End-to-End Evidence
- **Stage 1 cached replay:** Blocked `V5-07` (`intent_to_assertion`) AND caught `V5-09` Gemini (`"provides"`) and Groq (`"integrates"`) dropping `"is designed to provide"`, matching the independent AI-reassessment observation that `"aims to provide"` is more faithful.
- **Stage 2 held-out benchmark (`H-01..H-10`):**
  - `0` selected factual failures, `0` numbers lost, `0` citations lost across all 3 arms (`51` live calls).
  - Blocked `6` flawed candidates in Gemini-only, `7` in Groq-only, and `12` in Hybrid — including blocking hypothetical-to-factual shifts on `H-10` (`"would compare ... would inject ... would verify"`) while allowing faithful paraphrases on `H-09` that kept `"proposed"` and `"intended"`.

## 4. Remaining Limitations
- Multi-sentence implicit scope shifts lacking explicit lexical modality cues still depend on DeBERTa NLI (`cross-encoder/nli-deberta-v3-xsmall`), which can emit `uncertain` on complex technical paraphrases (routed safely to human review).
- The `100.0%` recall figures are measured on finite curated benchmark suites (`24`, `52`, `24` cases) and are not claimed as universal mathematical guarantees over arbitrary prose.
