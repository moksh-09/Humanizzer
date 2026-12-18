# V5.1 Deliverable 3 — Editorial Quality Evaluation & Ranking Report

## 1. Root-Cause Defects Fixed from V4.3.3
The V4.3.3/V5 audits identified five structural flaws in [`humaniser/quality/matrix.py`](../../humaniser/quality/matrix.py), [`humaniser/structure/models.py`](../../humaniser/structure/models.py), and [`humaniser/engine/triage.py`](../../humaniser/engine/triage.py):
1. **Constant grammar score (`0.94`)** gave zero signal for grammatical repairs.
2. **Shrinking-denominator inflation in technical precision** (e.g., `PAIR-36`): computing precision over the candidate's own length rewarded deleting qualifiers or explanatory clauses.
3. **Shortening bias in conciseness & clarity** rewarded mechanical truncation even when technical context was lost.
4. **`style_alignment` noise under `NoProfile`** perturbed ranking when no author style profile was configured.
5. **`defer_embeddings` coherence asymmetry** between `triage_paragraph()` (`defer_embeddings=True`) and `evaluate_stylistic_quality()` (`defer_embeddings=False`) caused clean candidates to fail the `-0.025` coherence non-regression veto whenever `use_embeddings=False`.

## 2. Rebuilt Nine-Dimension Evaluation Framework
`StylisticQualityResult` ([`humaniser/structure/models.py`](../../humaniser/structure/models.py)) and `evaluate_stylistic_quality()` ([`humaniser/quality/matrix.py`](../../humaniser/quality/matrix.py)) compute nine editorial dimensions (`clarity`, `readability`, `coherence`, `discourse_continuity`, `grammar`, `conciseness`, `technical_precision`, `terminology_consistency`, `author_intent_preservation`) plus optional `style_alignment`, while keeping **factual validation strictly separate and mandatory**. In `evaluate_stylistic_quality()` (`matrix.py` L533, L648–670), `discourse_continuity` contributes via `coherence = 0.50 * discourse_continuity + 0.50 * coherence_df`, and `overall_score` uses the exact weights below (minus `structural_defect_penalty`):

| Dimension | Source Field / Implementation | Weight (`NoProfile`) | Weight (Custom Profile) |
| :--- | :--- | :---: | :---: |
| Grammatical correctness | `grammar` (`evaluate_grammar()`, `grammar_issue_count`, `grammar_issues_detail`) | `0.22` | `0.20` |
| Clarity | `clarity` (sentence structure & readability without rewarding blind truncation) | `0.22` | `0.20` |
| Logical coherence *(incl. discourse continuity)* | `coherence` (`0.50 * discourse_continuity + 0.50 * coherence_df`, consistent regardless of `defer_embeddings`) | `0.18` | `0.17` |
| Technical precision | `technical_precision` (source-anchored `_anchored_technical_precision` with `[:4]` stem & qualifier retention) | `0.14` | `0.13` |
| Conciseness without info loss | `conciseness` (symmetric neutral band `-14%..+12%`, or up to `-26%` when explicit fluff is removed; penalizes unexplained `<-14%` cuts) | `0.10` | `0.10` |
| Terminology consistency | `terminology_consistency` | `0.07` | `0.07` |
| Author intent preservation | `author_intent_preservation` (modality, hedging, scope cues) | `0.07` | `0.06` |
| Style alignment | `style_alignment` | `0.00` | `0.07` |
| Factual fidelity *(mandatory gate)* | `FactualValidationResult` + `PropositionValidationResult` (separate gate, never blended into ranking) | Gate | Gate |

### Candidate Selection & Original-Baseline Protection (`candidate_beats_original`)
- The **Original paragraph** is always evaluated as Candidate 0.
- **Hard non-regression vetoes** reject any candidate that regresses grammar, performs heavy unexplained deletion, drops author-intent cues (`author_intent_preservation`), or drops coherence/technical precision beyond strict tolerances.
- **Verified grammar-fix acceptance path:** When `cand.grammar_issue_count < orig.grammar_issue_count` and all factual + non-regression checks pass, the verified grammar repair is accepted without being blocked by an arbitrary style margin.
- **Triage alignment (`humaniser/engine/triage.py`):** Triggers `minimal` grammar editing when `grammar_issue_count > 0` or `grammar < 0.90`, uses a `< 0.72` coherence threshold, and gates uniform-rhythm heuristics to custom style profiles only.

## 3. Empirical Evaluation & Evidence Segregation

### A. Stage 1 Cached Isolation Replay (51 Stored V5 Generations, 0 API Calls)
Replaying the exact same cached raw candidates from V5 ([`cached_replay_results.json`](./cached_replay_results.json)):
- **Grammar repairs accepted:** `frozen_v433_gemini_baseline = 1/7` vs `v51_gemini_only = 3/7`, `v51_groq_only = 2/7`, `v51_hybrid_combined = 5/7`.
- **Clean controls edited:** `0/3` across all configurations.
- **Modality drift blocked (`V5-07` & `V5-09`):** Blocked in all V5.1 configurations (`7`–`11` flawed candidates rejected) vs missed (`V5-07` allowed) in V4.3.3.

### B. Offline Diagnostic Check Against V4.3.2 Genuine Human Annotations (`n = 40`, Single Reviewer)
> **Provenance note:** `data/release_v432/human_eval/blind_eval_owner.json` represents **one** genuine human reviewer's preferences on V4.3.2 pairs (`n = 40`: `26` decisive, `12` equal, `2` unable to judge). It is strictly separated from external supplementary AI reassessment (`/Users/mokshmathukia/Downloads/v5_blind_eval_ai_reassessment.json`, not part of this repository) and automated scores.

Measured offline (`use_embeddings=False, use_nli=False`) on the `40` historical pairs:
- Non-failing decisive subset (`n = 10`): `r = -0.0094`
- All non-unable pairs (`n = 38`): `r = +0.0106`
- All decisive pairs (`n = 26`): `r = +0.0126`
- Candidates accepted by V5.1 ranking: `14 / 40` (`2 / 7 = 28.6%` decisive wins among accepted pairs)
- Dimension correlations on decisive pairs (`n = 26`): `d_conciseness = +0.2383`, `d_clarity = -0.0461`, `d_technical_precision = -0.0660`, `d_coherence = -0.1233`, `d_author_intent = -0.3195`.

**Honest root-cause explanation:** On the historical V4.3.2 dataset, that single human reviewer favored concise cuts (`24` vs `6`) even in cases where candidates dropped soft qualifiers (`"Most"`, `"appears to"`) or compressed explanatory clauses. V5.1 intentionally penalizes qualifier/intent erosion (`d_author_intent = -0.3195` against that reviewer's compression preference) and preserves academic hedging. Consequently, **automated stylistic ranking does NOT achieve meaningful correlation with that single historical reviewer**, and **uncalibrated stylistic scores remain explicitly provisional** — human approval remains mandatory.

### C. Held-Out Control Behavior (`H-01..H-10`, Comprehensive Mode)
On the 10 disjoint held-out passages run in `--edit-mode comprehensive`:
- `H-01` (`clean_control`, NASA): contains a 40-word sentence; trimming `"that will be used"` (`3` words) raised `Q` from `0.8854` to `0.9649` (`+0.0795`) via `r0_sentence` in Gemini-only and `0.9653` in Groq-only, whereas Hybrid retained `H-01` unchanged (`no_quality_gain`).
- `H-02` (`clean_control`, NASA): contains a genuine usage defect (`"each specifications change"` -> `"each specification change"`), which all three arms repaired (`Q: 0.9456 -> 0.9659` Gemini/Hybrid; `0.9624` Groq).
- `H-03` (`clean_control`, MIT): retained unchanged across all three arms.
- A fresh blinded HTML interface ([`blind_eval_v51_heldout.html`](./blind_eval_v51_heldout.html)) with `0` provider/model leaks has been generated for genuine human evaluation of `H-01..H-10`.
