# Document Humaniser V6.1 — Specialized Linguistic Reconstruction Engine Evaluation Report

**Branch:** `v6-linguistic-engine` (built incrementally on frozen V6.0 `f0b0f35`, `v5.1-baseline` `8789dc1`, and `v3-baseline` `606bda7`)  
**Default CLI Mode (Unchanged):** `--engine v3 --backend gemini` (`NoProfile`, mandatory human approval required)  
**New V6.1 Opt-In Backends & Modes:** `--backend mlx`, `--backend local_hybrid` (Local MLX + Gemini + Groq), `--edit-mode comprehensive_paraphrase`  
**Total Financial Spend:** `$0.00` (Apple M4 local Metal GPU + free-tier Gemini + free-tier Groq)

---

## 1. Verified Human Dataset Acquisition & Provenance Audit (`data/v6_training/`)

Full audit: [`data/v6_training/dataset_audit_report.md`](../v6_training/dataset_audit_report.md) and [`data/v6_training/dataset_manifest.json`](../v6_training/dataset_manifest.json).

- **8 Separated Register Categories (`data/v6_training/corpus_by_category/`):**
  - `historical_academic` (`130` records, pre-2022 arXiv via `wanyu/IteraTeR_human_doc`, Apache-2.0)
  - `nasa_government_technical` (`68` records, `9,095` words, pre-2022 NASA NTRS API, Public Domain `17 U.S.C. § 105`)
  - `professional_engineering_docs` (`78` records, IETF RFC 7231/8259 + CC0-1.0 Python PEPs 8/484)
  - `professional_articles` (`220` records, pre-2022 news/wiki via `wanyu/IteraTeR_human_doc`, Apache-2.0)
  - `conversational_forum_reddit` (`120` records, pre-2022 `stanfordnlp/SHP` — **strictly register-isolated**, never mixed into academic SFT targets)
  - `social_media_posts` (`120` records, pre-2020 `cardiffnlp/tweet_eval` — **strictly register-isolated**)
  - `human_gec_pairs` (`240` records, `grammarly/coedit` GEC Apache-2.0 + `jhu-clsp/jfleg` CC-BY-NC-SA-4.0)
  - `human_editorial_paraphrase_pairs` (`1,079` records, `IteraTeR_human_doc` 2–3 sentence groups, `IteraTeR_human_sent`, `CoEdIT` clarity/coherence/paraphrase/simplification, `facebook/asset` CC-BY-SA-4.0, `PAWS`)
- **Cleaning, PII & Anti-Leakage Verification:**
  - `8` PII redactions applied (emails, URLs, `u/` handles, `@handles`, phone numbers, IPv4, SSNs).
  - `121` number-altering noisy pairs rejected; `239` corpus duplicates removed; `3,245` noisy/out-of-length items filtered.
  - **`0` train/eval overlaps** verified against `249` exact benchmark hashes, `224` 5-gram benchmark windows, and `1,412` final training signatures.

---

## 2. Apple M4 Metal QLoRA Training Results (`models/v6_mlx_adapter/`)

Config: [`models/v6_mlx_adapter/mlx_v6_train_config.yaml`](../../models/v6_mlx_adapter/mlx_v6_train_config.yaml) | Metrics: [`models/v6_mlx_adapter/training_metrics.json`](../../models/v6_mlx_adapter/training_metrics.json)

- **Hardware & Stack:** Apple M4, 16 GB unified memory, `mlx 0.33.0`, `mlx-lm 0.32.2`, `datasets 5.2.0` (verified via Context7 MCP).
- **Base Model:** `mlx-community/Qwen2.5-3B-Instruct-4bit` (`1.63 GB`, `9.978M` trainable LoRA params = `0.323%`, `12` layers, `rank=16`, `scale=32.0`, `dropout=0.05`, `mask_prompt=True`, `grad_checkpoint=True`, `adamw`, cosine LR `2.5e-5 -> 2.0e-6` with 20 warmup steps, `batch_size=1`, `grad_accumulation_steps=4`).
- **Empirical Anti-Copy-Bias Iteration:**
  - **Run 1 (`1,319` rows, `min_edit_ratio >= 0.07`):** Converged to `val_loss=0.406`, `test_loss=0.519` (`test_ppl=1.680`), but smoke testing revealed copy-edit bias (preserving adjacent sentences verbatim) and Penn-Treebank spacing artifacts (`" ."`) from raw `IteraTeR`/`PAWS` rows.
  - **Run 2 — Production Adapter (`707` train / `70` valid / `69` test across `731` isolated source groups; `min_edit_ratio >= 0.25`, detokenized punctuation, `213` multi-sentence groups, `137` sentence-count changes, `180` iters, `399.6s`):**
    - Monotonic validation loss convergence with zero overfitting: `Iter 1: 2.750` -> `Iter 60: 1.015` -> `Iter 120: 0.839` -> **`Iter 180: 0.803`**.
    - Held-out `test.jsonl`: **`Test loss = 0.729` | `Test ppl = 2.074`**.
    - Saved adapter weights: `models/v6_mlx_adapter/adapters.safetensors` (`38.08 MB` on local disk).
    - **Held-out Generative Comparison (`n = 12` unseen test cases, Base vs Fine-Tuned):**
      - Number preservation: Base `91.7%` -> Fine-Tuned **`100.0%`**
      - Sentence-length variation (`CV`): Base `0.232` -> Fine-Tuned **`0.312`** (`+34.5%`)
      - Opener diversity: **`1.000`**
      - Diagnostic frozen-base reference perplexity: Base `21.25` -> Fine-Tuned **`23.41`**

---

## 3. Five-Arm Comparative Benchmark (`data/v61_audit/v61_benchmark_results.json`)

Evaluated on **6 strictly unseen multi-provenance passages** (NASA Human, Springer Human, 2× ChatGPT Dec-2026, MIT AI-Assisted, live Gemini 3.5 Flash-Lite Raft; `0` train overlap) + **2 FinBotics regression passages** (`FB-p0106`, `FB-p0121`) with full DeBERTa-v3 NLI + MiniLM embeddings active:

| Metric | Arm A: V6 Gemini | Arm B: V6 Groq | Arm C: V6 Hybrid | Arm D: Local MLX (FT) | Arm E: Local MLX+Gemini+Groq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unseen Alts Generated** | `6/6` | `6/6` | `6/6` | `6/6` | `6/6` |
| **Unseen Validated Proposed (Clean PASS)** | `2/6 (1)` | `2/6 (2)` | **`3/6 (2)`** | `2/6 (0)` | **`2/6 (2)`** |
| **FinBotics Proposed (Clean PASS)** | `2/2 (1)` | `1/2 (1)` | **`2/2 (1)`** | `0/2 (0)` | **`2/2 (1)`** |
| **Selected Factual Fails / Blocked** | `0` / `6` | `0` / `7` | `0` / `7` | `0` / `7` | `0` / `12` |
| **Numbers / Citations Lost** | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |
| **Grammar Issues (B -> A)** | `2 -> 2` | `2 -> 2` | **`2 -> 1`** | `2 -> 2` | `2 -> 2` |
| **L1–L6 Defects (B -> A)** | `13 -> 7` | `13 -> 10` | **`13 -> 6`** (`-53.8%`) | `13 -> 13` | `13 -> 10` |
| **Mean V6 Quality (B -> A)** | `0.895 -> 0.914` | `0.895 -> 0.904` | **`0.895 -> 0.917`** | `0.895 -> 0.895` | `0.895 -> 0.906` |
| **Unseen Length CV (B -> A)** | `0.298 -> 0.256` | `0.298 -> 0.291` | `0.298 -> 0.285` | `0.298 -> 0.287` | `0.298 -> 0.290` |
| **Unseen Opener Diversity (B -> A)** | `1.0 -> 1.0` | `1.0 -> 1.0` | `1.0 -> 1.0` | `1.0 -> 0.972` | `1.0 -> 1.0` |
| **Unseen MATTR-50 (B -> A)** | `0.782 -> 0.787` | `0.782 -> 0.787` | `0.782 -> 0.790` | `0.782 -> 0.780` | `0.782 -> 0.780` |
| **Diag Base-MLX Para PPL (B -> A)** | `21.12 -> 21.25` | `21.12 -> 21.69` | `21.12 -> 21.60` | `21.12 -> 21.87` | `21.12 -> 20.71` |
| **Sentence-Count Changes** | `3` | `1` | `2` | `0` | `1` |
| **Cross-Model Critiques** | `0` | `0` | `8` | `0` | `7` |
| **Elapsed Time / Peak RSS** | `21.1s` / `1473.8 MB` | `45.1s` / `1473.8 MB` | `316.0s` / `1473.8 MB` | `63.5s` / `1473.8 MB` | `379.6s` / `1473.8 MB` |

### End-to-End Comprehensive DOCX & 5-Tier Coverage Verification (`Arm E: local_hybrid`, `comprehensive_paraphrase`)
- **1. Total Document Coverage:** `4` paragraphs, `1` table, `137` words
- **2. Eligible Prose Coverage:** `3` blocks (2 body paragraphs incl. 0-defect prose + 1 prose bullet; `109` words, `79.6%`) + `1` prose table cell reviewed
- **3. Alternative-Generation Coverage:** **`100.0%`** (`3/3` eligible blocks + `1` read-only table prose alternative)
- **4. Validated Reconstruction Coverage:** **`66.7%`** (`2/3` Clean PASS blocks + `1` validated read-only table prose alternative)
- **5. Approved Replacement Coverage:** `0` auto-applied (`require_human_approval=True`); **`2` applied post-approval**, **`blocked_factual = 0`**, **`table_xml_intact = True`**, **`integrity_errors = []` (0 errors)**, all `4` Phase 14 companion reports generated.

---

## 4. Scientific Findings, Perplexity Scope Boundary & Honest Limitations

1. **Perplexity Is Strictly Diagnostic — Never an Optimization Target:** Perplexity maximization degrades grammaticality, precision, and factual reliability. Our local MLX model was trained via standard SFT on genuine human revisions (which naturally shifted held-out base-model perplexity from `21.25 -> 23.41` while raising number preservation to `100%` and sentence-length CV `+34.5%`). Even with a discourse prefix, rare technical domain tokens (`MassRTTC`, `AppendEntries`) produce huge raw opening-token perplexity variance (`1,040–11,191`) under a 3B reference LM, empirically confirming Section 7's rule that statistical measurements must remain diagnostic only.
2. **Arm C (`V6 Hybrid`: Gemini + Groq) Currently Leads Automated Editorial Quality:** With V6.1's role-specialized critiques (`Gemini` Technical/Coherence + `Groq` Grammar/Syntax), Arm C delivered the strongest defect reduction (`13 -> 6`, `-53.8%`), resolved a tracked grammar issue (`2 -> 1`), achieved `3/6` unseen proposals (`2` Clean PASS), and scored highest mean V6 quality (`0.917`).
3. **Arm D (`Fine-Tuned Local MLX` 3B) Beats Untuned Local `gemma3:4b` (`2/6` vs `0/6` Unseen), But Trails Cloud Models:** Local 3B QLoRA runs 100% offline with `$0.00` API cost and `0` factual failures, yet produced `0` Clean PASSes on unseen passages (`2` held `uncertain` for human review) and `0/2` on FinBotics, showing 3B parameter capacity still trails Gemini/Groq on multi-constraint academic synthesis.
4. **Arm E (`Local MLX + Gemini + Groq` in `comprehensive_paraphrase`) Delivers Broadest Coverage (`100%` Alt-Gen, `2/6` Clean Unseen PASS, `2/2` FinBotics) at Higher Latency:** Combining MLX sentence-group reconstructions with Gemini/Groq whole-paragraph reconstructions and specialized critiques doubled clean unseen passes over forcing all 3 models into isolated sentence groups, while maintaining `0` factual fails and `0` DOCX integrity errors.
5. **Uncompleted / External-Input Items Honestly Disclosed:**
   - **Genuine Human Preference Ratings on V6.1 Arms:** Zero-leak blind review UI generated at [`data/v61_audit/blind_eval_v61.html`](./blind_eval_v61.html) (key at [`blind_eval_v61_key.json`](./blind_eval_v61_key.json)); human ratings have not yet been collected.
   - **Claude-Authored Test Fixture:** No authentic Claude DOCX or `ANTHROPIC_API_KEY` existed locally; no Claude prose was fabricated.
   - **Binary Adapter Weights in Git:** `models/v6_mlx_adapter/adapters.safetensors` (`38.08 MB`) is saved on disk ready for immediate local execution and gitignored to avoid bloating Git history; `mlx_v6_train_config.yaml`, `adapter_config.json`, `training_metrics.json`, and `training.log` are committed for full reproducibility.
