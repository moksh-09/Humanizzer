# V5.1 Deliverables 12 & 13 — Final Release Decision & Reproducibility Record

**Branch:** `v5-multi-provider-exp` (preserving `v3-baseline` tag `606bda7` and `data/release_v432/final_release_checkpoint.json`)  
**Default CLI Mode (Unchanged):** `--engine v3 --backend gemini` (`NoProfile`, mandatory human approval)  
**Additional Financial Spend:** `$0.00` (`51 / 55` free-tier held-out live calls; `0` retries)

---

## 1. Pre-Registered Acceptance Matrix (Evidence-Verified)

| Acceptance Criterion | Status | Measured Evidence & Caveat |
| :--- | :---: | :--- |
| Full regression suite passes (`>= 60` + V5.1 tests) | **PASS** | `66 / 66` passed in `38.06s` (`0` failed, `0` skipped, `0` weakened safeguards). |
| Context-sensitive grammar evaluator (`8` defect classes) | **PASS** | `0 / 80` (`0.0%`) false positives on V4.3.2 blind-eval texts; caught `V5-02/05/08/09` and `MIT p_0028` (`H-04`); Stage 1 cached replay improved fixes `1/7 -> 5/7` (Hybrid); Stage 2 held-out fixed `1/1` (`H-04`) across all 3 arms. |
| Epistemic & modality preservation (`intent`, `would` conditionals, `proposed`) | **PASS** | `100.0%` hard fault recall & `0.0%` FRR on `Scope-24` (`12/12`), `Split A` (`36/36`), and `Split B Zero-Touch` (`18/18`); blocked `V5-07` & `V5-09` intent drops and `H-10` `"would"` collapses while preserving `H-09`. |
| Targeted Groq Unicode normalization (`U+202F`, `U+2011`) | **PASS** | Resolves narrow spaces & non-breaking hyphens without corrupting math/accents (`×`, `⁻³`, `≤`, `°C`, `ü`, `—`) or masking `"80\u202f%" -> "75\u202f%"` edits; `0` false Unicode mismatches across `24` Groq live calls. |
| Multi-provider isolation, telemetry & free-tier discipline | **PASS** | Separate `QuotaTracker` metrics (`gemini`: `27` live calls / `23,354` tokens; `groq`: `24` live calls / `22,857` tokens; `0` retries); `--backend hybrid` & `--difficult-review` cleanly isolated; `ollama` fallback preserved. |
| Real DOCX export & XML preservation | **PASS** | `heldout_bundle_final.docx`: `approved_applied=3`, `blocked_factual=0`, `integrity_errors=[]`, `tables_preserved=1`, `paragraphs_count=11`. |
| Detector isolation & editorial honesty | **PASS** | Architectural isolation test passes; zero detector APIs, zero detector optimization, strict segregation of genuine human annotations (`n=40`) vs external AI reassessment (`/Users/mokshmathukia/Downloads/v5_blind_eval_ai_reassessment.json`, not stored in repo) vs automated scores. |
| Automated quality ranking agreement with human preference (`>= 80%` target) | **UNMET** | On `n=40` V4.3.2 single-reviewer annotations (`use_embeddings=False, use_nli=False`), `r = +0.0126` (all decisive `n=26`), `r = -0.0094` (non-failing decisive `n=10`), `28.6%` (`2/7`) accepted decisive wins. Root cause: that single reviewer preferred tight compression (`24` vs `6`) even when qualifiers were cut (`d_intent = -0.3195`), which V5.1 intentionally penalizes. |
| Fresh V5.1 held-out genuine human evaluation | **PENDING HUMAN REVIEW** | Blind HTML UI ([`blind_eval_v51_heldout.html`](./blind_eval_v51_heldout.html)) generated (`10` pairs, `0` provider/model leaks), awaiting genuine human reviewer annotations (strictly NOT substituted with AI or automated scores). |
| Hybrid uniformly outperforms Gemini-only on live unseen passages | **PARTIAL / MIXED** | Hybrid won Stage 1 cached grammar complementarity (`5/7` vs `3/7`) and Stage 2 control restraint (`1/3` vs `2/3`), **but** on live `H-01..H-10`, all `3/3` Hybrid winners came from Gemini (`0` from Groq), Hybrid missed `H-05` S2 edit by skipping `r0_sentence`, and Groq incurs `4 RPM` / `100 RPD` free-tier throttling. |
| Comprehensive-mode clean-control restraint (`0/3` target) | **PARTIAL** | `H-03` stayed unchanged (`3/3`), `H-02` fixed a real usage defect (`"each specifications change"`), while `H-01` (40w NASA control) was trimmed by 3 words in Gemini-only & Groq-only (`2/3` controls edited vs `1/3` Hybrid). |
| Spelling typos & real-word malapropisms | **UNRESOLVED SCOPE** | Deterministic syntactic grammar rules do not detect non-word spelling typos (`"assesment"` in `H-05`) or domain malapropisms (`"Bayesian interference"` in `H-06`). |

---

## 2. Final Release Recommendation
1. **Production CLI default stays `--engine v3 --backend gemini`.** Do **NOT** promote `--engine v4` (V5.1) to default yet because the `>= 80%` multi-reviewer human preference gate and `H-01..H-10` blind human annotations remain unverified by humans.
2. **Backend recommendation:** Keep `--backend gemini` (`gemini-3.5-flash-lite`) as the primary single cloud backend; offer `--backend groq` (`openai/gpt-oss-120b`), `--backend hybrid`, and `--backend ollama` as documented optional backends.
3. **Freeze & handoff state:** V5.1 is frozen on `v5-multi-provider-exp` as an engineering-complete, safeguarded editorial engine ready for authentic human review in [`blind_eval_v51_heldout.html`](./blind_eval_v51_heldout.html). Do **NOT** start V5.2/V6, add paid APIs, or initiate supervised fine-tuning unless multi-reviewer human annotations establish a specific reproducible bottleneck.
