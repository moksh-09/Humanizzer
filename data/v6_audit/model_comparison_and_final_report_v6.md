# Document Humaniser V6 — Model Comparison, Fine-Tuning Feasibility & Final Engineering Report

**Branch:** `v6-linguistic-engine` (branched from reproducible tag `v5.1-baseline` @ `8789dc1`; `v3-baseline` @ `606bda7` preserved)  
**Default CLI Mode (Unchanged):** `--engine v3 --backend gemini` (`NoProfile`, mandatory human approval required)  
**V6 Opt-In Mode:** `--engine v6 --backend hybrid --edit-mode structural`  
**Total Financial Cost:** `$0.00` (free-tier Gemini + free-tier Groq + local Apple M4 Ollama)

---

## 1. Phase 13 — Four-Arm Comparative Benchmark Results

Evaluated on **6 strictly unseen multi-provenance passages** (`U6-01..U6-06`: verified `0` overlap against all 4 prior project datasets — NASA Human, Springer Human Academic, 2× ChatGPT Dec-2026, MIT Transparently AI-Assisted, 1× live Gemini 3.5 Flash-Lite Raft passage) plus **3 separate FinBotics regression passages** (`FB-p0081`, `FB-p0106`, `FB-p0121`) with full local DeBERTa-v3 NLI + MiniLM embeddings enabled across every arm.

> **Provenance Honesty Note:** No authentic Claude-authored DOCX or `ANTHROPIC_API_KEY` was present in this local workspace. Claude-generated text was **not** fabricated or mislabeled; `data/v6_audit/v6_eval_dataset.json` explicitly documents this scope boundary.

### Summary Metrics (`data/v6_audit/v6_benchmark_results.json`)
| Metric | Arm 1: V5.1 Baseline (`v4` conservative, Gemini) | Arm 2: V6 Structural (`v6`, Gemini-only) | Arm 3: V6 Collaborative (`v6`, Gemini+Groq+Critique) | Arm 4: V6 Local M4 (`v6`, Ollama `gemma3:4b`) |
| :--- | :---: | :---: | :---: | :---: |
| **Unseen Proposed (Clean PASS)** | `2/6 (1)` | `2/6 (1)` | **`2/6 (2)`** | `0/6 (0)` |
| **Unseen Clean Control Edited (`0/1` target)** | `0/1` | `0/1` | `0/1` | `0/1` |
| **FinBotics Regression Proposed (Clean PASS)** | `1/3 (1)` | `1/3 (1)` | **`3/3 (1)`** *(2 held `uncertain` for review)* | `1/3 (1)` |
| **Total L1–L6 Defects (Before -> After)** | `16 -> 13` (`-18.8%`) | `16 -> 12` (`-25.0%`) | **`16 -> 7` (`-56.3%`)** | `16 -> 15` (`-6.3%`) |
| **Structural Defects (Before -> After)** | `14 -> 11` | `14 -> 11` | **`14 -> 5` (`-64.3%`)** | `14 -> 13` |
| **Flexible Sentence-Count Changes** | `1` | `1` | `1` (`FB-p0106`: `3 -> 4` sents) | `0` |
| **Cross-Model Critiques Executed** | `0` | `0` | **`13`** | `0` |
| **Selected Factual Failures** | `0` | `0` | `0` | `0` |
| **Flawed Candidates Blocked by Gates** | `3` | `9` | `8` | `7` |
| **Numbers / Citations Lost** | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| **Cold Live Run Time (Initial Uncached Run)** | `31.05s` (`7` calls) | `116.28s` (`18` calls) | `192.14s` (`28` live + `9` cache) | `120.4s` (`18` local calls) |
| **Cached Verification Replay Time / Peak RSS** | `17.57s` / `941.6 MB` | `7.18s` / `941.6 MB` | `14.17s` / `941.6 MB` | `7.34s` / `941.6 MB` |

### Cumulative API & Resource Ledger (`$0.00` Spend)
- **Gemini (`gemini-3.5-flash-lite`):** `42` cumulative live benchmark calls (`+ 45` cache hits on replay, `0` retries, `148` local daily budget remaining).
- **Groq (`openai/gpt-oss-120b`):** `16` cumulative live benchmark calls (`+ 14` cache hits on replay, `0` retries, `74` daily remaining under `100` RPD free tier).
- **Local Apple M4 Ollama (`gemma3:4b`):** `18` local generations (`0` cloud calls, `$0.00`, `0 GB` additional disk).
- **DOCX Export & Phase 14 Companion Verification:** `v6_bundle_final.docx` applied `1` approved replacement (`blocked_factual=0`, `integrity_errors=[]`, `tables_preserved=1`, table cell `"300 ms"` intact) and emitted all `4` Phase 14 companion reports (`linguistic_comparison_md`, `sentence_reconstruction_md`, `semantic_validation_md`, `api_resource_usage_json`).

### Concrete Measured Wins
1. **`U6-05` (MIT Transparently AI-Assisted, Arm 3 `gate=pass`, `Q: 0.877 -> 0.949`, defects `2 -> 0`):** Eliminated passive bare demonstrative (`"This is used by a central server"` -> `"This central server infrastructure uses the incoming data"`), fixed subtle preposition defect (`"informs them to new routing"` -> `"informs them of new routing"`), and improved clause ordering while preserving `MassRTTC` and every technical fact.
2. **`FB-p0106` (Arm 3 `gate=pass`, `Q: 0.905 -> 0.938`, defects `1 -> 0`, sentences `3 -> 4`):** Cleanly split the 36-word S3 into two crisp sentences, preserved `"Our prototype"`, preserved `"followed by"` sequence direction, and normalized `CV: 0.55 -> 0.36`.
3. **Phase 10 Coordinated Future-Plan Scope Fix:** `"We also plan to tune confidence thresholds and let users configure validation rules"` now accurately propagates `prospective:plan_to` to BOTH coordinated predicates and deterministically blocks Gemini's prior `"The system lets users configure validation rules."` hallucination (`test_v6_phase10_coordinated_future_plan_scope_blocks_implemented_hallucination`).
4. **Cross-Model Critique Efficacy:** On `FB-p0081`, Gemini's automated critique accurately spotted that Groq's `"; nevertheless, it also assigns..."` retained an inappropriate contrastive connective and recommended switching to a coordinating conjunction.

---

## 2. Phase 9 — Local Model & Apple MLX Fine-Tuning Evidence

- **Hardware Profile:** `Apple M4`, `16 GB` unified memory, **`17 GiB` free SSD space**, existing local Ollama `gemma3:4b` (`3.3 GB`) and `qwen:latest` (`2.3 GB`).
- **Empirical Local Baseline (Arm 4 — `gemma3:4b` under V6 safeguards):** Proposed **`0/6`** on unseen passages (`7` flawed candidates rejected by factual/NLI safeguards) and `1/3` on FinBotics (`defects: 16 -> 15`) in `120.4s` — substantially weaker than Gemini + Groq collaborative editing (`2/6` unseen clean pass, `3/3` FinBotics, `defects: 16 -> 7`).
- **Verified Human SFT Data Audit (`humaniser/mlx_recipe.py`):** Filtering the project's genuine human annotations (`data/release_v432/human_eval/blind_eval_owner.json`) for factually-passing human-preferred candidate revisions yields only **`11` unique pairs (`9` train / `2` valid)** (`sufficient_for_production_sft = false`, far below the `>= 500` pair threshold).
- **Evidence-Based Decision:** **Do NOT integrate fine-tuning into default V6 today.** Running QLoRA on `11` pairs from one reviewer on a disk with only `17 GiB` free would overfit while risking SSD pressure. Instead, `humaniser/mlx_recipe.py` and `data/v6_research/mlx_sft_preview/mlx_qlora_config.yaml` provide a Context7-verified, ready-to-run Apple MLX QLoRA recipe (`mlx-community/Qwen2.5-3B-Instruct-4bit`, Apache 2.0, `--batch-size 1 --num-layers 8 --grad-checkpoint`) once `>= 30 GiB` disk space and Apache-2.0 **IteraTeR** human revision pairs are staged.

---

## 3. Honest Remaining Limitations & Unresolved Issues

1. **Defect-vs-Graph Tension on Source Connective Errors (`FB-p0081`, `FB-p0121`):** When the *original* paragraph contains a defective logical connector (`"Although ... it also"`, `", so we intend"`), removing that faulty contrast/cause connector intentionally changes the graph relation, routing those proposals to **`gate=uncertain`** (correctly held for human review, NOT auto-applied). In `FB-p0121`, Groq also introduced `"Furthermore,"` and `"robust"` during critique revision to retain a formal causal marker (`"; consequently,"`) — human review easily catches and trims this, and `multilevel.py` should continue expanding its cliché-introduction penalty if further tuned.
2. **Critique-Induced Over-Transitioning (`U6-03`):** On `U6-03` (ChatGPT technical spec), Groq's critique suggested adding `"To achieve this,"` and `"Consequently,"`, slightly over-signaling S3's transition even though the edit passed all factual gates (`Q: 0.849 -> 0.888`).
3. **Flat-Rhythm Gemini Passage (`U6-06`):** Live Gemini output (`CV=0.10`, 4 uniform sentences) had `0` accepted changes because full-paragraph rhythm edits did not clear NLI/quality thresholds simultaneously without human intervention.
4. **No Genuine Human Ratings on V6 Benchmark Yet:** A zero-provider-leak blind HTML UI ([`blind_eval_v6.html`](./blind_eval_v6.html)) has been generated covering all 9 passages; automated V6 scores remain explicitly provisional (`provisional_v6_multilevel`) until genuine human annotations are recorded.
5. **No Local Claude-Authored Test Corpus:** Claude-generated prose could not be benchmarked live without an authentic Claude document or `ANTHROPIC_API_KEY`.

---

## 4. Default Release Decision
- **Keep `--engine v3 --backend gemini` as the conservative CLI default** until genuine multi-reviewer human annotations via [`blind_eval_v6.html`](./blind_eval_v6.html) confirm human preference gains.
- **Recommended V6 opt-in command for maximum editorial quality:** `--engine v6 --backend hybrid --edit-mode structural --candidates 3 --critique-rounds 1 --max-rounds 1 --max-calls 120` (with mandatory human approval before `cli.py apply`).
