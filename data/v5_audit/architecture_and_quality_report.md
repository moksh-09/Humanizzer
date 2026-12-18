# V5 Deliverable 4 — Architecture Comparison & Quality-Ranking Audit

**Date:** 2026-12-18  
**Branch:** `v5-multi-provider-exp`  
**Scope:** (Part A) Provider-layer architecture comparison; (Part B) Root-cause empirical diagnosis of the V4.3.2/V4.3.3 quality-ranking misalignment (`r = 0.0373` on 40 blind human pairs) and V5 multi-dimensional editorial quality specification.

---

## Part A — Provider Abstraction Architecture Comparison

| Criterion | Option 1: Direct `httpx` `OpenAICompatibleProvider` **(Selected)** | Option 2: Provider Python SDKs (`openai` / `groq`) | Option 3: `BerriAI/litellm` |
| :--- | :--- | :--- | :--- |
| **New Python Dependencies** | **0** (`httpx==0.29.0` already installed) | +2–4 packages (`openai`, `groq`, `distro`, `jiter`) | +10–25 transitive packages (~90–150 MB) |
| **CLI Cold-Start Overhead** | **~0 ms** | ~150–300 ms | ~800–1,200 ms |
| **Exact Retry / Quota Control** | **Full:** single `QuotaTracker.acquire()` per logical request, clamped `Retry-After`, zero hidden retries | Risky unless `max_retries=0` is forced everywhere (SDKs silently retry 429s) | Abstracted retries & callbacks duplicate `DiskResponseCache` and `QuotaTracker` |
| **Live Preflight Model & Rate-Limit Inspection** | **Direct:** `GET /models` + raw `x-ratelimit-*` headers on probe response | Requires raw-response wrappers (`with_raw_response`) | Not uniformly exposed across providers |
| **Security & Error Redaction Surface** | **Minimal & auditable** (~280 LOC in `provider.py`, HTTPS enforced, `_sanitize_error_text` on every path) | Larger vendor surface | Largest surface (proxy/telemetry modules) |
| **Protocol Coverage** | Covers Groq, xAI, and any future OpenAI-compatible endpoint; preserves `google-genai` for Gemini and local HTTP for Ollama | Covers OpenAI-compatible APIs only | Covers 100+ heterogeneous protocols |

**Architectural Verdict:** Direct `httpx` `OpenAICompatibleProvider` is strictly superior for V5. Both Groq and xAI expose standard OpenAI REST endpoints, and zero-dependency reuse keeps the frozen V4.3.3 semantic, factual, NLI, and DOCX write-back architecture untouched.

---

## Part B — Root-Cause Audit of Automated Quality Ranking (`r = 0.0373`)

### 1. Empirical Decomposition on `blind_eval_owner.json` (`n = 40` Genuine Human Pairs)

Re-decoding `data/release_v432/human_eval/blind_eval_owner.json` against `blinding_key.json` and `annotation_dataset.json` (confirmed in `analysis_report_owner.json`) gives **`13` candidate preferred, `13` original preferred, `12` equal, and `2` unable to judge**. The reported `r = +0.0373` comes from `analysis_report_owner.json` across the **`n = 22` non-failing decisive pairs**; re-scoring all pairs with `use_embeddings=False` yields `r = +0.0295` across all `n = 38` non-unable pairs (`{-1, 0, +1}`) and `r = +0.0339` across all `n = 26` decisive pairs (`{-1, +1}`).

Evaluating each component of `humaniser/quality/matrix.py` (`NoProfile` formula at `L511–518`: `0.32 * clarity + 0.30 * coherence + 0.18 * conciseness + 0.16 * technical_precision + 0.04 * style_alignment - structural_defect_penalty`, where `structural_defect_penalty = min(0.32, 0.08 * long_sents + 0.14 * grammar_issues + 0.08 * choppy_introduced)` at `L499`) reveals **four concrete structural defects**:

| `matrix.py` Component | NoProfile Weight (`L511–518`) | Share of Weighted `\|Δ\|` (`n=40`) | Pearson `r` vs Human (`n=38` / `n=26` decisive) | Verified Root Cause |
| :--- | :---: | :---: | :---: | :--- |
| `grammar` (`L396–415`) | `0.00` directly (`-0.14/issue` in `L499` penalty) | **0.0%** | **Undefined (constant `0.94` on 80/80 texts!)** | Surface regex checks (`has_dangling_ending`, duplicate adjacent words, contractions) fired **0 times** across all 80 texts, so `grammar_issues = 0` everywhere. The ranker had **zero signal** on all 18 decisive human grammar preferences (`8` cand vs `10` orig, net `-2`). Even authentic typos in unseen docs (`"proposed a the nonlinear"`, `"such CharlieCard IDs"`, `"is a integrated"`) score `0.94` and get `triage=keep`! |
| `clarity` (`L274–325`) | **0.32** | **54.7%** | **`-0.0348` / `-0.0420`** | Dominates over half of `\|Δoverall\|` via stacked regex penalties (`-0.35` inflated, `-0.18` passive, `-0.14` cliché, `-0.08` wordy, `-0.07` nominalisation, `-0.10` choppy) plus `active_voice` and `specificity`. Rewards aggressive cutting: human-rejected candidates cut **`-12.0%`** of words on average vs **`-5.8%`** for human-preferred candidates (relative length retention correlates **`r = +0.2586`** on `n=38` and **`r = +0.3030`** on `n=26` decisive pairs!). |
| `coherence` (`L370–394`) | **0.30** | **33.4%** | **`-0.0112` / `-0.0131`** | 70% driven by surface `opener_diversity` + consecutive POS-trigram checks (`coherence_df`), only 30% by discourse cohesion. Example: `PAIR-32` gained `+0.3191` coherence solely by altering sentence openings while introducing unsupported notation (`$p < 0.01$`) and `"our assay"`. |
| `conciseness` (`L417–437`) | **0.18** | **6.7%** | **`+0.1907` / `+0.2766`** | Only positively correlated dimension, yet contributes just `6.7%` of weighted `\|Δ\|` because its wide penalty-free band (`-26%` to `+12%`) saturates most pairs near `1.0`. |
| `technical_precision` (`L439–443`) | **0.16** | **5.2%** | **`-0.0791` / `-0.0956`** (inverted!) | `_specificity_signal` (`L205–222`) computes `specific_count / len(words)`. Deleting ordinary words or qualifiers shrinks the denominator and **artificially inflates** precision! Example: `PAIR-36` cut `-24.4%` of words (dropping the quantifier `"Most"`) and gained `+0.1220` technical precision. |
| `style_alignment` (`L445–476`) | **0.04** (`0.10` custom profile) | minor | — | Appropriately capped at 4% under `NoProfile`. |
| `readability` (`L349–368`) | **0.00** (diagnostic; `-0.08/long_sent` in `L499`) | — | `-0.042` (prior V4.2) | Correctly demoted to diagnostic in V4.3 (`readability_df` carries `-0.12 * len(long_sents)` at `L367`); Flesch-Kincaid penalizes legitimate technical terminology. |

**Key Takeaway:** The automated ranker failed not because factual validation was weak (factual validation achieved `100.0%` fault recall on 120 offline cases and `0` unseen escapes), but because `overall_score` allocates **`88.1%` of its effective score movement** to surface regex-deletion (`clarity`) and opener-variation (`coherence`) heuristics while `grammar` is empirically constant (`0.94` across `80/80` texts) and `technical_precision` suffers denominator-shrinking inflation.

---

### 2. Principled V5 Multi-Dimensional Editorial Quality Framework

Rather than collapsing surface heuristics into a single brittle scalar, V5 separates editorial assessment into **five orthogonal dimensions** (to be evaluated against blinded human annotations BEFORE altering frozen V4.3.3 selection thresholds):

1. **Factual Fidelity (Hard Gate + Uncertain Review — Already Strong, Keep Unchanged):**
   - Authoritative deterministic checks (numbers, citations, units, STRICT entities, negation/scope/directional edges, markup/voice guards) + local DeBERTa NLI. Never traded off against style points.
2. **Grammatical Correctness (New Active Dimension + Non-Regression Veto):**
   - Replace the dead `0.94` regex constant with genuine morpho-syntactic checks (using existing `spaCy` dependency/POS parse + targeted rule checks): duplicate determiners (`a the`), indefinite article agreement (`a integrated`), missing prepositions (`such [as]`), subject-verb agreement mismatches, sentence fragments/unclosed punctuation.
   - Any candidate introducing a grammatical regression is vetoed regardless of conciseness gains.
3. **Technical Precision (Source-Anchored, Denominator-Bug Fixed):**
   - Replace `specific / len(words)` with **source-anchored technical noun-phrase & qualifier retention** (fraction of source domain NPs, qualifiers, units, and conditions preserved accurately without vague substitution).
   - Eliminates the `PAIR-36` denominator-shrinking artifact completely.
4. **Clarity (Syntactic & Lexical Smoothness Without Compression Bias):**
   - Measure reduction in nested clause depth, dangling/ambiguous pronoun antecedents, and redundant wordiness **without** rewarding blind word-count deletion beyond ~10–15%.
5. **Coherence (Entity-Grid & Discourse Continuity):**
   - Measure adjacent-sentence topic/entity continuity and verify that logical discourse connectives (`however`, `therefore`, `consequently`, `in contrast`) are not dropped or weakened.
   - Remove `sentence_length_cv` and opener-diversity bonuses from `NoProfile` ranking entirely (they correlate negatively with human academic judgment).

---

### 3. Strict Policy on Perplexity & Authorship Detectors

- **Perplexity (Optional Descriptive Research Statistic Only):** If logged in isolated research scripts (`research/detector_eval/`), token perplexity is strictly an informational descriptive metric — **never** an optimization target, candidate-selection feature, or prompt feedback signal.
- **Authorship Detectors (Strictly Prohibited from Editing Loop):** Turnitin, GPTZero, Copyleaks, SciSpace, and any other AI-text classifiers must NEVER influence prompt wording, candidate generation, quality ranking, validation thresholds, or stopping rules. Architectural isolation remains enforced by automated regression test `test_architectural_isolation_editing_never_imports_detector_research`.
