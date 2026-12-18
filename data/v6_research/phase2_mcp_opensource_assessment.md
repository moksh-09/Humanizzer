# Phase 2 — MCP & Open-Source Library Assessment (Context7-Verified)

Live documentation retrieved via the installed **`context7_context7` MCP** (`resolve-library-id` + `query-docs`). GitHub MCP is not installed in this environment (confirmed via `<mcp_servers>` list); official repository status and licenses were cross-checked via Context7 and web search.

---

## Library Compatibility, Licensing & Value Assessment

| Library / Tool | Context7 ID & Docs Checked | License | Currently Installed (`.venv`) | Apple M4 (`16 GB` RAM, `17 GiB` Free Disk) Fit | V6 Engineering Verdict |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Google GenAI SDK (`google-genai`)** | `/websites/deepwiki_googleapis_python-genai` (`GenerateContentConfig`, `system_instruction`, `response_mime_type`, `usage_metadata`) | Apache 2.0 | **Yes** | Lightweight cloud client | **REUSE & EXTEND.** Already powers `GeminiProvider`; supports structured JSON schemas and exact token telemetry (`prompt_token_count`, `candidates_token_count`, `total_token_count`). |
| **Groq Python SDK (`groq`)** | `/groq/groq-python` (`with_raw_response`, `response_format: json_schema`, `max_retries`) | Apache 2.0 | No (`httpx` used directly) | Lightweight cloud client | **DEFER (Keep zero-dep `httpx`).** Our `GroqProvider` already captures exact `x-ratelimit-*` headers, token usage, strict HTTPS, secret redaction, and `reasoning_effort="low"` via `httpx` with zero added dependency bloat. |
| **Hugging Face `transformers`** | Local PyTorch + HF backend | Apache 2.0 | **Yes** | Runs compact encoder/LM models (`DeBERTa`, `GPT-2` small for diagnostic PPL) on CPU/MPS | **REUSE.** Powers `cross-encoder/nli-deberta-v3-xsmall` and can optionally compute local reference perplexity as a descriptive research diagnostic (never a selection weight). |
| **Sentence Transformers** | `/huggingface/sentence-transformers` (`CrossEncoder.predict` length-sorted batching, auto `mps` selection) | Apache 2.0 | **Yes** | Auto-selects `mps` / `cpu`; already cached locally | **REUSE.** Already handles dense semantic embeddings and batched DeBERTa NLI inference cleanly. |
| **spaCy** | `/explosion/spacy` (`en_core_web_sm`, `spacy-transformers`) | MIT | **Yes** (`en_core_web_sm`) | Fast (`< 50 ms`/para) on M4 CPU; `en_core_web_trf` adds ~450 MB + latency | **REUSE & EXTEND.** Keep `en_core_web_sm` with explicit structural guards (fixing `xcomp` coordination, `of`-PP SVA, pronoun SVA, and `U.S.` article edge cases) to preserve speed and low disk usage. |
| **Apple MLX & `mlx-lm`** | `/ml-explore/mlx-lm` (`mlx_lm.lora --model ... --train --batch-size 1 --num-layers 16 --grad-checkpoint`) | MIT | **No** | Native Metal GPU on Apple M4 (`16 GB` unified memory fits 3B–4B 4-bit QLoRA comfortably; 7B tight). **Key constraint: only `17 GiB` free SSD space.** | **BOUNDED FEASIBILITY EVALUATION ONLY (Phase 9).** Prefer `mlx-lm` over PyTorch `peft`/`bitsandbytes` on Apple Silicon (`bitsandbytes` QLoRA is CUDA-centric), but gate actual local training strictly on verified human training data volume and disk headroom (`17 GiB`). |
| **Hugging Face `peft` & `datasets`** | `/huggingface/peft` (`BitsAndBytesConfig` FSDP/QLoRA), `/huggingface/datasets` | Apache 2.0 | **No** | `peft` + `bitsandbytes` 4-bit QLoRA targets CUDA; MPS lacks native `bitsandbytes` parity. `datasets` adds Arrow/cache footprint. | **DO NOT ADD TO RUNTIME.** Use `mlx-lm` (not `peft`/`bitsandbytes`) for any Apple Silicon LoRA/QLoRA experiment; use standard JSONL files instead of heavyweight `datasets` cache on a `17 GiB`-free SSD. |
| **LanguageTool (`language_tool_python`)** | Checked locally | LGPL 2.1 | **No** | Requires Java JVM + ~250 MB LanguageTool distribution; higher false positives on domain math/acronyms | **DO NOT ADD.** Extend our deterministic `spaCy` + WordNet grammar evaluator (`humaniser/quality/grammar.py`) to fix the 4 verified V5.1 audit gaps with zero JVM overhead. |
| **Promptfoo** | `/promptfoo/promptfoo` (`promptfooconfig.yaml`, multi-provider `factuality` assertions) | MIT | Optional CLI (`npx`) | Local Node CLI, zero Python deps | **OPTIONAL EXTERNAL HARNESS.** Existing `data/v5_audit/promptfooconfig.example.yaml` already demonstrates multi-provider setup; V6 keeps Python-native reproducible benchmarks so factual/NLI/DOCX invariants are tested directly inside the pipeline. |

---

## Summary Dependency Decision
- **Zero mandatory new Python packages** added to `requirements.txt` for core V6 editing (`google-genai`, `httpx`, `spacy`, `sentence-transformers`, `transformers`, `torch`, `nltk`, `python-docx` already cover Phases 4–6 and 10–14).
- **MLX (`mlx-lm`)** is evaluated strictly as an optional Apple Silicon path (Phase 9) without coupling core V6 runtime to Apple-only packages.
