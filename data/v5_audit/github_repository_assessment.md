# V5 Deliverable 2 — Open-Source GitHub Repository Assessment

**Date:** 2026-12-18  
**Branch:** `v5-multi-provider-exp`  
**Reviewed Repositories:**
1. `https://github.com/BerriAI/litellm`
2. `https://github.com/promptfoo/promptfoo`
3. `https://github.com/upstash/context7`
4. `https://github.com/github/github-mcp-server`

---

## 1. Comparative Repository Matrix

| Repository | Primary Language & Runtime | License | Architecture & Footprint | Compatibility with `new_ai_humaniser` (Python 3.13 + V4.3.3) | Reuse Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`BerriAI/litellm`** | Python SDK + optional FastAPI proxy (`litellm`, plus lean `litellm-core` split in 2026) | MIT (core SDK); commercial/enterprise license for select proxy/enterprise features | Heavy transitive dependency tree in full `litellm` (`openai`, `tiktoken`, `aiohttp`, `jinja2`, `importlib-metadata`, tokenizers; ~90–150 MB disk, ~0.8–1.2s CLI cold import). Normalizes 100+ providers to OpenAI chat schema. | Works on Python 3.13, **but duplicates** our existing `LLMProvider`, `DiskResponseCache` (SQLite), `QuotaTracker` (RPM/RPD JSON), and 2-step `PreflightResult` verification. | **Do NOT adopt in core runtime now.** Zero-dep `httpx` `OpenAICompatibleProvider` covers Groq & xAI cleanly with 0 new packages. Reconsider `litellm-core` only if 5+ incompatible provider protocols (Bedrock, Anthropic, Cohere, Azure) are later required. |
| **`promptfoo/promptfoo`** | TypeScript / Node.js CLI + MCP server (`node v24.14.0` locally available) | MIT | Standalone dev/eval runner driven by `promptfooconfig.yaml`. Supports OpenAI-compatible endpoints (Groq, xAI), Gemini, Ollama, custom Python assertion/provider hooks, HTML/JSON matrix diffs, and an official MCP server (`promptfoo mcp`). | **High value as an optional external benchmark/regression harness**, zero impact on Python runtime dependencies. Keeps evaluation cleanly decoupled from `humaniser/`. | **Adopt optionally (upon user approval)** for offline/CI cross-model comparative matrices (`data/v5_audit/promptfooconfig.example.yaml`), with `PROMPTFOO_DISABLE_TELEMETRY=1`. |
| **`upstash/context7`** | TypeScript MCP server / hosted HTTPS docs index | MIT | Lightweight documentation retrieval service (`resolve-library-id` + `query-docs`) returning version-accurate snippets for SDKs and APIs. | **High value as a developer/agent documentation tool.** Zero runtime dependency on `new_ai_humaniser`. Available via Antigravity Marketplace (`antigravity-plugins-partners/plugin/context7`). | **Adopt as developer MCP tool (upon user approval via Marketplace card)** to avoid stale SDK/model parameter assumptions. |
| **`github/github-mcp-server`** | Go binary / Docker image / hosted MCP endpoint | MIT | Official GitHub MCP server exposing modular toolsets (`repos`, `issues`, `pull_requests`, etc.) with strict read-only mode (`GITHUB_READ_ONLY=1` or `X-MCP-Readonly: true`). | **Moderate-to-high utility for read-only repo inspection & release auditing.** Zero runtime dependency on `new_ai_humaniser`. | **Adopt optionally in read-only mode (upon user approval)** when inspecting upstream repos or managing release tags/PRs. |

---

## 2. Detailed Engineering Rationale

### 2.1 Why `BerriAI/litellm` Is Deferred
1. **Protocol overlap is already solved:** Both Groq (`https://api.groq.com/openai/v1`) and xAI (`https://api.x.ai/v1`) implement the standard OpenAI `/models` and `/chat/completions` HTTP JSON endpoints. `httpx==0.29.0` is already installed in `.venv` (used by `OllamaProvider`).
2. **Preserve V4.3.3 deterministic safeguards:** Our `humaniser/llm/provider.py` already enforces:
   - Two-step live `preflight_check()` (`GET /models` verification + minimal 1-token quota probe),
   - Persistent SQLite response caching (`DiskResponseCache`) keyed by `(provider:model, temp, json_mode, salt, prompts)`,
   - Per-provider sliding-window RPM + daily RPD `QuotaTracker` (`quota_state_{provider}.json`),
   - Credential-redacting error sanitization (`_sanitize_error_text`).
   Wrapping LiteLLM would either bypass these guarantees or add an indirection layer with hidden default retries and telemetry hooks.
3. **Cold-start & footprint discipline:** V4.3.1 specifically optimized cold-start latency via lazy NLP loading; importing full `litellm` adds unnecessary startup latency and dependency churn for only two OpenAI-compatible REST endpoints.

### 2.2 Where `promptfoo/promptfoo` Adds Genuine Value
- `new_ai_humaniser` currently writes custom one-off Python scripts for multi-arm comparisons (`run_final_comparative.py`, `run_v5_benchmark.py`).
- Promptfoo natively supports declarative YAML evaluation grids comparing Gemini, Groq, xAI, and Ollama side-by-side using custom Python assertion scripts (which can invoke our exact `validate_propositions` deterministic + NLI factual validator in `humaniser/quality/proposition_validator.py`), caching responses, and rendering side-by-side diff tables.
- Because it runs strictly out-of-process via Node (`npx`), it adds **zero Python dependencies** to `.venv` and **zero risk** to the frozen V4.3.3 core.

### 2.3 Reuse Summary
- **Runtime dependencies added to `pyproject.toml` / `.venv`:** **0** (reuses existing `httpx`).
- **Developer/eval tooling recommended (approval-gated):** Context7 MCP (Marketplace card), Promptfoo (optional eval harness, telemetry disabled), GitHub MCP (optional read-only mode).
