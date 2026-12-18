# V5 Deliverable 9 — Updated Configuration & CLI Documentation (Experimental Branch)

**Branch:** `v5-multi-provider-exp`  
**Default Engine & Backend:** `--engine v3` and `--backend gemini` (`gemini-3.5-flash-lite`) remain **UNCHANGED**. Optional Groq and xAI providers are opt-in only and are NOT promoted to V5 stable default unless comparative evaluation demonstrates measurable improvement.

---

## 1. Environment Variables (`.env`)

Never commit `.env` or paste raw keys into chat or logs. Copy `.env.example` to `.env` and populate only the provider(s) you intend to use:

```bash
# Default provider (already supported in V3 / V4.3.3)
GEMINI_API_KEY="your-gemini-key"

# Optional Groq Cloud provider (confirmed free developer tier: 10 RPM / 100 RPD)
GROQ_API_KEY="gsk_your-groq-key"

# Optional xAI Grok provider (prepaid/promotional credits; no permanent free tier)
XAI_API_KEY="xai-your-xai-key"
```

- Keys are read exclusively from environment variables or `.env` (never stored in `HumaniserConfig`, manifests, HTML reports, SQLite caches, or exported DOCX files).
- Pre-existing shell environment variables always take precedence over `.env`.

---

## 2. Configuration Fields (`humaniser/config.py`)

| Field | Default | Allowed Values / Notes |
| :--- | :--- | :--- |
| `engine` | `"v3"` | `"v3"` (default) or `"v4"` (Hierarchical Semantic Editing Engine) |
| `llm_backend` | `"gemini"` | `"gemini"` (default), `"groq"`, `"xai"`, `"ollama"`, `"none"` |
| `gemini_model` | `"gemini-3.5-flash-lite"` | Any active Gemini model verified by `models.get()` |
| `groq_model` | `"openai/gpt-oss-120b"` | Any active Groq model returned by `GET /models` |
| `groq_base_url` | `"https://api.groq.com/openai/v1"` | Must be `https://` |
| `xai_model` | `"grok-4.7"` | Any active xAI model returned by `GET /models` |
| `xai_base_url` | `"https://api.x.ai/v1"` | Must be `https://` |
| `ollama_model` | `"gemma3:12b"` | Automatically falls back to installed local Ollama model (e.g. `gemma3:4b`) |
| `style_profile_path` | `None` | `NoProfile` remains the default |
| `require_human_approval` | `True` | Always requires explicit human approval before writing final DOCX |

Quota tracking is automatically namespaced per provider inside `cache_dir`:
- `quota_state_gemini.json`
- `quota_state_groq.json`
- `quota_state_xai.json`

---

## 3. CLI Commands

### 3.1 Safely Detect Alternative Provider Credentials & Run Preflight
```bash
# Offline credential presence & prefix check (0 API calls; values NEVER displayed)
.venv/bin/python cli.py check-provider --backend groq

# Live verification (GET /models + 1 minimal probe call; prints rate-limit headers)
.venv/bin/python cli.py check-provider --backend groq --live
.venv/bin/python cli.py check-provider --backend xai --live
```

### 3.2 Run Frozen V4.3.3 Editing Pipeline With an Optional Provider
```bash
# Default Gemini (unchanged V4.3.3 behavior)
.venv/bin/python cli.py humanise input.docx --engine v4

# Optional Groq Cloud backend (stay within Groq free tier: --rpm-limit 8 --rpd-limit 90)
.venv/bin/python cli.py humanise input.docx \
  --engine v4 \
  --backend groq \
  --model openai/gpt-oss-120b \
  --rpm-limit 8 \
  --rpd-limit 90 \
  --max-calls 40

# Optional xAI Grok backend (requires verified credits)
.venv/bin/python cli.py humanise input.docx \
  --engine v4 \
  --backend xai \
  --model grok-4.7 \
  --max-calls 40

# Local Ollama fallback (offline, zero API cost)
.venv/bin/python cli.py humanise input.docx \
  --engine v4 \
  --backend ollama \
  --model gemma3:4b
```

### 3.3 Human Approval & Safe DOCX Export (Unchanged)
```bash
# Approve interactively in terminal
.venv/bin/python cli.py approve output_v4_review_manifest.json

# Or apply decisions exported from the HTML approval report
.venv/bin/python cli.py apply output_v4_review_manifest.json --decisions approved_decisions.json

# Export transparent AI-assistance disclosure
.venv/bin/python cli.py disclosure output_v4_review_manifest.json --decisions approved_decisions.json
```
