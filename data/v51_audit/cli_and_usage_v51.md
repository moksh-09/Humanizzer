# V5.1 Deliverable 10 — CLI Reference & Operating Guide

All production defaults remain unchanged (`--engine v3 --backend gemini`, `NoProfile`, human approval required). V5.1 capabilities are opt-in via `--engine v4` and optional `--backend` flags.

## 1. Check Provider Credentials & Quotas (Secret-Safe)
```bash
# Offline check of GEMINI_API_KEY, GROQ_API_KEY, or XAI_API_KEY (keys are never printed)
.venv/bin/python cli.py check-provider --backend gemini
.venv/bin/python cli.py check-provider --backend groq

# Optional live preflight check (uses 1 quota check call)
.venv/bin/python cli.py check-provider --backend groq --live
```

## 2. Inspect Document Structure & Protection Coverage
```bash
.venv/bin/python cli.py inspect "/path/to/report.docx"
```

## 3. Run Editorial Processing (Original DOCX Never Overwritten)
**Stable Default (`V3` + Gemini, conservative):**
```bash
.venv/bin/python cli.py humanise "/path/to/report.docx"
```

**V5.1 Editorial Engine (`V4` hierarchical semantics + V5.1 grammar/modality/Unicode fixes):**
```bash
# Conservative defect-driven mode (default)
.venv/bin/python cli.py humanise "/path/to/report.docx" --engine v4

# Comprehensive academic clarity/coherence review (Original retained whenever no clean gain)
.venv/bin/python cli.py humanise "/path/to/report.docx" --engine v4 --edit-mode comprehensive

# Optional Groq backend (free tier: 4-8 RPM conservative pacing, 100 RPD cap)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --backend groq --model openai/gpt-oss-120b --rpm-limit 4 --rpd-limit 90 --max-calls 40

# Optional Hybrid Gemini + Groq backend (dual-provider Round 0 + optional difficult review)
.venv/bin/python cli.py humanise "/path/to/report.docx" \
  --engine v4 --backend hybrid --edit-mode comprehensive --difficult-review --max-calls 40

# Optional local offline fallback (Ollama, zero external API calls)
.venv/bin/python cli.py humanise "/path/to/report.docx" --engine v4 --backend ollama

# Optional bullet/list editing (disabled by default)
.venv/bin/python cli.py humanise "/path/to/report.docx" --engine v4 --humanise-list-items
```

## 4. Mandatory Human Review & DOCX Export
**Terminal interactive review:**
```bash
.venv/bin/python cli.py approve "/path/to/report_humanised_review_manifest.json"
```

**Browser HTML review + apply:**
1. Open the generated `*_approval.html` in a browser, review diffs, grammar findings, propositions, and uncertainty flags, then export `decisions.json`.
2. Export approved revisions to a new DOCX (never auto-applies rejected candidates):
```bash
.venv/bin/python cli.py apply "/path/to/report_humanised_review_manifest.json" \
  --decisions "/path/to/decisions.json" \
  -o "/path/to/report_Final.docx"
```

## 5. Transparent AI-Assistance Disclosure
```bash
.venv/bin/python cli.py disclosure "/path/to/report_humanised_review_manifest.json" \
  --decisions "/path/to/decisions.json"
```
