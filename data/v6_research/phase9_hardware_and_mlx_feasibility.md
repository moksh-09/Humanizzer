# Phase 9 — Local Hardware Audit, Open-Weight Model Assessment & Apple MLX Fine-Tuning Feasibility

## 1. Inspected Local MacBook Hardware & Software Profile
Measured directly via `sysctl`, `df`, `ollama list`, and `.venv/bin/python`:

| Resource | Measured Value | Engineering Implication |
| :--- | :--- | :--- |
| **Chip** | **Apple M4 (`arm64`)** | Strong native Metal GPU & unified memory bandwidth; ideal for Apple MLX inference/QLoRA within memory bounds. |
| **Unified Memory** | **`16 GB`** (`17,179,869,184` bytes; ~`10–11 GB` usable headroom after macOS + DeBERTa/MiniLM local validators) | Comfortably supports **3B–4B 4-bit** QLoRA (`--batch-size 1 --grad-checkpoint`); **7B–8B 4-bit** is tight during training when local NLI/embedding models are also resident; **14B+** cannot be fine-tuned locally without heavy swap thrashing. |
| **Available Disk Space (`/`)** | **`17 GiB` free** (`228 GiB` SSD) | **Primary hardware bottleneck.** Installing `mlx` + `mlx-lm` (~200–400 MB) plus downloading a 7B model (~4.5–5.5 GB) + dataset cache + adapter checkpoints risks dropping free APFS space below `10 GiB` (threatening macOS swap headroom). Only compact 3B–4B quantized checkpoints (`~1.8–2.5 GB`) or already-installed Ollama models (`0 GB` extra disk) are safe without user disk cleanup. |
| **Existing Local Models (Ollama)** | `gemma3:4b` (`3.3 GB`), `qwen:latest` (`2.3 GB`) | Immediately available at **`0 GB` additional storage** and **`$0.00` cost** for local Arm B/C/D evaluation! |
| **Python Environment** | `Python 3.13.7 arm64` (`torch`, `transformers`, `sentence-transformers`, `spacy`, `nltk`, `google-genai`, `httpx` installed; `mlx`, `mlx_lm`, `peft`, `datasets` not installed) | Core V6 requires zero new installs; MLX packages remain optional. |

---

## 2. Open-Weight Candidate Model Evaluation (Qwen, Llama, Gemma, Mistral)

| Candidate Model | Parameter Tier (4-bit MLX Size) | License | 16 GB M4 QLoRA Fit | Technical Editorial Capability | Verdict |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`mlx-community/Qwen2.5-3B-Instruct-4bit`** *(or `Qwen2.5-7B-Instruct-4bit`)* | `3B` (`~1.9 GB`) / `7B` (`~4.3 GB`) | **Apache 2.0** (most permissive) | **Excellent (`3B`)** / Tight (`7B`) | Strong instruction following, structured JSON reliability, solid technical terminology preservation. | **#1 Recommended MLX QLoRA Candidate** (Apache 2.0, fits `16 GB` RAM + `17 GiB` disk budget cleanly in `3B` 4-bit). |
| **`mlx-community/gemma-3-4b-it-qat-4bit`** *(already have `gemma3:4b` in Ollama)* | `4B` (`~2.5 GB`) | **Gemma Terms of Use** (custom terms) | **Good** | Fluent prose rewriting; already benchmarked via Ollama (`gemma3:4b`), though weaker on complex multi-clause constraints than 120B Groq or Gemini 3.5 Flash-Lite. | **#2 Local Candidate** (already installed in Ollama — zero extra disk for local baseline evaluation). |
| **`mlx-community/Llama-3.2-3B-Instruct-4bit`** *(or `Llama-3.1-8B-Instruct-4bit`)* | `3B` (`~1.9 GB`) / `8B` (`~4.8 GB`) | **Llama Community License** (custom attribution/MAU terms) | **Good (`3B`)** / Tight (`8B`) | Decent fluency; `3B` weaker than `Qwen2.5-3B` on strict factual-constraint preservation. | **Fallback** behind `Qwen2.5`. |
| **`mlx-community/Mistral-7B-Instruct-v0.3-4bit`** | `7B` (`~4.1 GB`) | **Apache 2.0** | Tight (`16 GB` RAM + `17 GiB` disk) | Good general prose, older generation than Qwen2.5/Gemma 3; `~4.1 GB` consumes ~25% of remaining disk. | **Defer** due to disk & older base quality vs `Qwen2.5`. |

---

## 3. Evidence-Based Feasibility Decision on Supervised Fine-Tuning (Phase 9)

Per Phase 9 instructions (*"Train using verified human-reviewed editorial examples if sufficient suitable data is available... Integrate the local model only if measured results justify it. Do not introduce fine-tuning merely to increase architectural complexity"*):

1. **Current local human-reviewed data sufficiency:**
   - The project's genuine verified human annotations (`data/release_v432/human_eval/blind_eval_owner.json`) contain **`40` total pairs** from **1 reviewer** (only **`14` accepted** pairs — far below the `>= 500–2,000` verified multi-domain editorial pairs required for meaningful LoRA/QLoRA generalization without memorizing surface quirks).
   - Pulling external Apache-2.0 **IteraTeR** (`~30k–100k` human clarity/fluency/coherence revision pairs) + installing `mlx-lm` + downloading a `~2 GB` 4-bit model would consume ~`3–4 GB` of the remaining `17 GiB` SSD and still requires first testing whether **V6's structural reconstruction + Gemini/Groq collaborative critique + local linguistic analysis** already outperforms small local models!
2. **Bounded Phase 9 Execution Plan (Zero Disk Risk, Reproducible):**
   - **Evaluate existing local models (`gemma3:4b` via Ollama, `0 GB` extra disk) directly in the Phase 13 4-arm benchmark:**
     - **Arm A:** V6 Gemini + Groq collaborative editing (without fine-tuning)
     - **Arm B:** Local `gemma3:4b` independently under V6 safeguards
     - **Arm C:** Local `gemma3:4b` generation with Gemini/Groq critique & V6 deterministic validation
     - **Arm D:** Gemini + Groq generation paired with V6's specialized local 6-level linguistic analysis + local DeBERTa NLI & MiniLM semantic validation
   - **Provide an exact, ready-to-run, reproducible MLX QLoRA training recipe & dataset exporter (`humaniser/mlx_recipe.py` / `data/v6_research/mlx_qlora_recipe.yaml`)** verified against Context7 `/ml-explore/mlx-lm` documentation (`mlx_lm.lora --model mlx-community/Qwen2.5-3B-Instruct-4bit --train --batch-size 1 --num-layers 8 --grad-checkpoint --iters 200 --learning-rate 1e-5 --data data/v6_sft/`) so that once the user frees disk headroom (recommended `>= 30 GiB`) and downloads Apache-2.0 `IteraTeR` pairs, QLoRA fine-tuning can be launched with a single command — **without** risking SSD exhaustion or training an overfitted adapter on 14 local pairs!
