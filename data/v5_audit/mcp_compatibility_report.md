# V5 Deliverable 1 — MCP Compatibility & Installation Report

**Date:** 2026-12-18  
**Branch:** `v5-multi-provider-exp` (frozen baseline: V4.3.3)  
**Scope:** Audit of installed MCP servers and official compatibility/security review of Context7 MCP, GitHub MCP Server, and Promptfoo MCP prior to any installation or permission grant.

---

## 1. Currently Installed MCP Servers

The active environment currently has four MCP servers configured (including Context7 MCP added by the user):

| MCP Server | Exposed Tools | Role in This Project |
| :--- | :--- | :--- |
| `StitchMCP` | UI/design-system project & screen tools | Not needed for NLP backend or evaluation |
| `data-agent-kit-plugin_dak-data-agent-kit` | `read_resource`, `render_chart` | Optional charting only |
| `data-agent-kit-plugin_dak-notebook` | Notebook cell CRUD/inspection | Optional interactive analysis only |
| `context7_context7` *(added by user)* | `resolve-library-id`, `query-docs` | **Active & Verified:** used live to verify Groq `openai/gpt-oss-120b` (`reasoning_effort`, `include_reasoning`, 131k context / 65k max output) and Promptfoo MCP YAML schemas |

**Finding:** Context7 MCP is now **installed and verified live**. GitHub MCP Server and Promptfoo MCP remain uninstalled awaiting explicit user approval. Local prerequisites verified in the workspace: `node v24.14.0`, `/usr/local/bin/npx`, `/usr/local/bin/docker`, and Python `3.13.7` (`.venv`).

---

## 2. Official MCP Evaluation & Compatibility Matrix

| Server | Official Repository | License | Transport & Auth | Minimum Safe Permissions | Compatibility with Current Setup | Installation Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Context7 MCP** | `upstash/context7` | MIT | Remote HTTPS (`https://mcp.context7.com/mcp`) or local stdio (`npx -y @upstash/context7-mcp`) | Public docs read-only; no repo or filesystem access | **High.** Installed via Antigravity Agent Marketplace (`antigravity-plugins-partners/plugin/context7`). | **INSTALLED & VERIFIED LIVE** (queried `/websites/console_groq` and `/promptfoo/promptfoo`) |
| **GitHub MCP Server** | `github/github-mcp-server` | MIT | Remote hosted (`https://api.githubcopilot.com/mcp/`, OAuth/PAT) or local Docker (`ghcr.io/github/github-mcp-server`) | **Read-only initially:** `GITHUB_READ_ONLY=1` (Docker) or header `X-MCP-Readonly: true` (remote) + fine-grained read-only PAT (`public_repo` / `contents:read`) | **High.** Docker is installed locally; remote hosted option avoids local binary build. | **Awaiting user approval** before installing or configuring a PAT |
| **Promptfoo MCP** | `promptfoo/promptfoo` | MIT | Local stdio (`npx promptfoo@latest mcp --transport stdio`) or HTTP (`--transport http`) | Local CLI execution only; **must NOT receive private manuscripts or raw API keys unless explicitly scoped** | **High** (`node v24.14.0` + `npx` available). Confirmed official MCP server (`list_evaluations`, `run_evaluation`, `validate_promptfoo_config`, `test_assertion`, etc.). | **Awaiting user approval** before invoking `npx promptfoo@latest` |

---

## 3. Verified Official Installation Instructions (Reference Only — Not Executed)

### 3.1 Context7 MCP (`upstash/context7`)
- **Recommended path in Antigravity:** Add the official marketplace plugin (`antigravity-plugins-partners/plugin/context7`) directly from the plugin card presented to the user.
- **Alternative manual stdio CLI (if configured outside marketplace):**
  ```json
  {
    "mcpServers": {
      "context7": {
        "command": "npx",
        "args": ["-y", "@upstash/context7-mcp"]
      }
    }
  }
  ```
- **API key:** Optional (`--api-key YOUR_KEY` raises public rate limits); free anonymous queries work for official SDK docs.
- **Intended project usage:** Query current documentation for `google-genai`, Groq OpenAI-compatible API parameters, xAI Grok API parameters, `httpx`, `spacy`, and `promptfoo` YAML schemas.

### 3.2 GitHub MCP Server (`github/github-mcp-server`)
- **Verified official read-only remote endpoint:** `https://api.githubcopilot.com/mcp/` with header `X-MCP-Readonly: true` (supports OAuth or read-only PAT).
- **Verified official read-only local Docker invocation:**
  ```json
  {
    "mcpServers": {
      "github": {
        "command": "docker",
        "args": [
          "run", "-i", "--rm",
          "-e", "GITHUB_PERSONAL_ACCESS_TOKEN",
          "-e", "GITHUB_READ_ONLY=1",
          "-e", "GITHUB_TOOLSETS=repos,issues,pull_requests",
          "ghcr.io/github/github-mcp-server"
        ]
      }
    }
  }
  ```
- **Security constraint:** Enforce `GITHUB_READ_ONLY=1` / `X-MCP-Readonly: true` initially. Never grant write/admin scopes unless a future task explicitly requires PR/release management.

### 3.3 Promptfoo MCP (`promptfoo/promptfoo`)
- **Verified official local stdio MCP server:**
  ```json
  {
    "mcpServers": {
      "promptfoo": {
        "command": "npx",
        "args": ["-y", "promptfoo@latest", "mcp", "--transport", "stdio"]
      }
    }
  }
  ```
- **Capabilities verified in official docs:** Config validation (`validate_promptfoo_config`), running local cross-model evaluation grids (`run_evaluation`), comparing prompt/provider outputs (`compare_providers`), inspecting results (`get_evaluation_details`), and deterministic/assertion testing (`test_assertion`).
- **Critical boundary for this project:**
  - Keep Promptfoo strictly in the **evaluation harness** (`data/v5_audit/promptfooconfig.example.yaml`), NOT inside `humaniser/` runtime code.
  - Disable Promptfoo telemetry (`PROMPTFOO_DISABLE_TELEMETRY=1`) when evaluating any unpublished student/academic manuscripts.
  - Never pass detector API keys or detector-evasion assertions into Promptfoo configs.

---

## 4. Data Privacy & Security Rules for MCP Services

1. **Zero credential sharing:** Never pass `GEMINI_API_KEY`, `GROQ_API_KEY`, or `XAI_API_KEY` into Context7 or GitHub MCP prompts or tool arguments.
2. **Zero private manuscript exfiltration:** Private DOCX files (e.g., FinBotics, personal drafts) remain local; Context7 and GitHub MCP are restricted to public library/repository queries only.
3. **Approval gate enforced:** Zero MCP servers or npm packages have been installed automatically during this audit. Each integration awaits explicit user approval.
