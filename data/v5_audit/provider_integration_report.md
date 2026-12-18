# V5 Deliverable 3 — Alternative API Provider Integration Report

**Date:** 2026-12-18  
**Branch:** `v5-multi-provider-exp` (isolated from frozen V4.3.3 `main`)  
**Default Provider:** `gemini` (`gemini-3.5-flash-lite`) — **UNCHANGED**

---

## 1. Local Credential Discovery Audit (Safe, Zero-Secret Output)

Checked local process environment, workspace `.env*`, and shell startup files (`~/.zshrc`, `~/.zprofile`, `~/.bashrc`, `~/.bash_profile`) without printing or logging any secret value:

| Environment Variable | Provider | Expected Prefix | Present Locally? | Live Preflight Status |
| :--- | :--- | :--- | :---: | :--- |
| `GEMINI_API_KEY` | Google Gemini (default) | `AIza...` | **YES** (`.env`) | **PASSED** (`models/gemini-3.5-flash-lite`) |
| `GROQ_API_KEY` | Groq Cloud (optional) | `gsk_...` | **YES** (`.env`, prefix verified) | **PASSED** (`openai/gpt-oss-120b`; 11 models listed; live free-tier headers: `100 RPD`, `99` remaining, `8,000 TPM`) |
| `XAI_API_KEY` | xAI Grok (optional) | `xai-...` | **NO** | Not configured (optional) |

**Live Discovered Groq Models (`GET /models`, 11 total):**  
`allam-2-7b`, `canopylabs/orpheus-arabic-saudi`, `canopylabs/orpheus-v1-english`, `meta-llama/llama-prompt-guard-2-22m`, `meta-llama/llama-prompt-guard-2-86m`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `openai/gpt-oss-safeguard-20b`, `qwen/qwen3.8-27b`, `whisper-large-v3`, `whisper-large-v3-turbo`.

**Context7-Verified `gpt-oss-120b` Parameter Handling (`/websites/console_groq`):**  
Groq's official reasoning docs confirm `openai/gpt-oss-120b` (131,072 context / 65,536 max output) accepts `reasoning_effort` (`low`/`medium`/`high`) and `include_reasoning` (`false`/`true`). `GroqProvider` passes `reasoning_effort="low"` and `include_reasoning=False` for `openai/gpt-oss-*` models (with automatic `400` fallback) so hidden reasoning tokens do not truncate completions or exhaust Groq's `8,000 TPM` free-tier window.

---

## 2. Official Provider Documentation Audit (Groq vs. xAI Grok)

| Attribute | Groq Cloud (`--backend groq`) | xAI Grok (`--backend xai`) |
| :--- | :--- | :--- |
| **API Base URL** | `https://api.groq.com/openai/v1` | `https://api.x.ai/v1` |
| **Protocol** | OpenAI-compatible (`GET /models`, `POST /chat/completions`) | OpenAI-compatible (`GET /models`, `POST /chat/completions`) |
| **Auth Header** | `Authorization: Bearer $GROQ_API_KEY` | `Authorization: Bearer $XAI_API_KEY` |
| **Key Prefix** | `gsk_...` | `xai-...` |
| **Free-Tier Eligibility (Verified Docs)** | **YES — Free Developer Tier available** without paid billing. Confirmed current limits for flagship open models: **10 RPM, 100 RPD, 8,000 TPM, 200,000 TPD** (exact model limits returned live in `x-ratelimit-*` headers). | **NO permanent public free tier.** xAI API uses usage-based prepaid credits (~$2/M input, ~$6/M output on flagship Grok 4.x models), unless a promotional credit grant is attached to the account. |
| **Current Production Models** | `openai/gpt-oss-120b` (default, 131k context), `openai/gpt-oss-20b` (131k), `qwen/qwen3.8-27b` (131k), Llama 3.3 / 4 variants via `GET /models` | `grok-4.7` (default), `grok-4.6`, reasoning/fast variants via `GET /models` (up to 500k context) |
| **Parameter Quirks Handled** | Some reasoning models emit `<think>...</think>` blocks or prefer `max_completion_tokens` over `max_tokens`; some reject `response_format: json_object`. | Standard OpenAI chat schema; reasoning variants may emit `<think>` or require `max_completion_tokens`. |

> **Cost Safety Warning:** If your new API key is an **xAI (`xai-`)** key rather than a **Groq (`gsk_`)** key, confirm whether your xAI console has promotional free credits before running the live 60-call benchmark, because xAI does not offer a permanent free tier. If your key starts with `gsk_`, it belongs to **Groq** and fits cleanly inside the free tier (`<= 20` calls for Arm B << `100 RPD`).

---

## 3. Minimal Optional Integration Summary

Implemented on isolated branch `v5-multi-provider-exp` with **zero new external dependencies**:

- **`humaniser/config.py`:**
  - Extended `LLMBackend = Literal["gemini", "groq", "xai", "ollama", "none"]` (default remains `"gemini"`).
  - Added non-secret defaults: `groq_model="openai/gpt-oss-120b"`, `groq_base_url="https://api.groq.com/openai/v1"`, `xai_model="grok-4.7"`, `xai_base_url="https://api.x.ai/v1"`.
  - **Zero secret fields** stored on `HumaniserConfig` so serialized manifests can never contain credentials.
- **`humaniser/llm/provider.py`:**
  - Added `OpenAICompatibleProvider` + thin `GroqProvider` and `XAIProvider` subclasses using existing `httpx.Client`.
  - **Security hardening across ALL providers (including `GeminiProvider`):**
    - HTTPS-only base URL enforcement (refuses `http://` before any socket opens).
    - `Authorization: Bearer` passed strictly per-request in headers (never in URL, query string, body, or static client headers).
    - Private `self._api_key` + safe `__repr__()` hiding keys.
    - `_sanitize_error_text()` scrubs active env secrets, `Bearer ...`, `AIza...`, `gsk_...`, `xai-...`, and `key=/token=/api_key=` before returning `PreflightResult` or raising `QuotaExhaustedError`.
    - Hardened `_load_dotenv_if_present()` (called only when `api_key is None`; supports `export KEY="val" # comment`; never overrides existing `os.environ`).
  - **Reliability & Quota Safety:**
    - Provider-namespaced `QuotaTracker` (`quota_state_gemini.json`, `quota_state_groq.json`, `quota_state_xai.json`) so providers never share or corrupt each other's daily RPD counters.
    - `quota.acquire()` invoked once per logical call (outside transient retry loops).
    - Two-step `preflight_check()`: `GET /models` (verifies configured model exists on the live account and reports available model IDs on mismatch) + minimal `POST /chat/completions` probe (verifies active quota and surfaces safe `x-ratelimit-*` headers).
    - Automatic `<think>...</think>` stripping, `400` fallback for `response_format` and `max_completion_tokens`, and `Retry-After`-respecting backoff raising `QuotaExhaustedError` cleanly on sustained `429`.
- **`cli.py`:**
  - Extended `--backend` (`gemini`, `groq`, `xai`, `ollama`, `none`) and `--model` dispatch.
  - Added read-only `cli.py check-provider` command (`--live` opt-in) to safely identify `GROQ_API_KEY` vs `XAI_API_KEY` and test live preflight without running a document.
- **`.gitignore` & `.env.example`:**
  - Hardened `.gitignore` (`.env`, `.env.*`, `!.env.example`, `*.sqlite3`, `.tmp_*cache/`).
  - Updated `.env.example` with synthetic placeholders for `GEMINI_API_KEY`, `GROQ_API_KEY`, and `XAI_API_KEY`.

---

## 4. Verification Commands (Completed for Groq; Optional for xAI)

1. Place your key in `/Users/mokshmathukia/new_ai_humaniser/.env` (never paste raw keys in chat):
   - If key starts with `gsk_`: add `GROQ_API_KEY=...`
   - If key starts with `xai-`: add `XAI_API_KEY=...`
2. Run safe detection & live preflight (1 minimal probe call):
   ```bash
   .venv/bin/python cli.py check-provider --backend groq --live
   # or, if using xAI with confirmed credits:
   .venv/bin/python cli.py check-provider --backend xai --live
   ```
3. Inspect the discovered live model list and `x-ratelimit-*` headers, then execute the bounded `<= 60`-call comparative benchmark (`data/v5_audit/run_v5_benchmark.py`).
