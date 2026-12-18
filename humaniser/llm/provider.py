"""LLM providers: Gemini, optional Groq/xAI OpenAI-compatible APIs, Ollama, and offline fallback.

Includes persistent SQLite caching, provider-namespaced RPM/RPD quota tracking,
exponential backoff, credential-sanitized error reporting, graceful QuotaExhaustedError
handling, and live preflight model/quota verification.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import re
import sqlite3
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from humaniser.config import PREFERRED_OLLAMA_MODELS, HumaniserConfig


class QuotaExhaustedError(RuntimeError):
    """Raised cleanly when API quota/rate-limits remain exhausted after retries."""


@dataclass
class PreflightResult:
    """Outcome of verifying model identifier and live API quota prior to document processing."""

    ok: bool
    provider: str
    model: str
    model_verified: bool = False
    quota_verified: bool = False
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class DiskResponseCache:
    """Persistent SQLite cache keyed by (provider, model, temp, json_mode, prompts)."""

    def __init__(self, cache_dir: str | Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self._mem: dict[str, str] = {}
        self._db_path: Path | None = None
        if enabled:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            self._db_path = cdir / "llm_cache.sqlite3"
            self._init_db()

    def _init_db(self) -> None:
        assert self._db_path is not None
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT,
                    response TEXT,
                    created_at TEXT
                )
                """
            )

    def get(self, key: str) -> str | None:
        if key in self._mem:
            return self._mem[key]
        if not self.enabled or self._db_path is None:
            return None
        try:
            with sqlite3.connect(self._db_path) as conn:
                row = conn.execute(
                    "SELECT response FROM responses WHERE cache_key = ?", (key,)
                ).fetchone()
                if row:
                    self._mem[key] = row[0]
                    return row[0]
        except Exception:
            return None
        return None

    def set(self, key: str, provider: str, value: str) -> None:
        self._mem[key] = value
        if not self.enabled or self._db_path is None:
            return
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO responses (cache_key, provider, response, created_at) VALUES (?, ?, ?, ?)",
                    (key, provider, value, datetime.datetime.now(datetime.timezone.utc).isoformat()),
                )
        except Exception:
            pass


class QuotaTracker:
    """Tracks sliding-window RPM and daily RPD budget with graceful exhaustion detection."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        rpm_limit: int = 12,
        rpd_limit: int = 200,
        provider_key: str = "default",
    ) -> None:
        self.rpm_limit = max(1, rpm_limit)
        self.rpd_limit = max(1, rpd_limit)
        self.provider_key = provider_key
        self._recent_ts: deque[float] = deque()
        if provider_key == "default":
            state_name = "quota_state.json"
        else:
            safe_key = re.sub(r"[^a-zA-Z0-9_-]", "_", provider_key)
            state_name = f"quota_state_{safe_key}.json"
        self._state_path = Path(cache_dir) / state_name
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self.calls_made_session: int = 0
        self.cache_hits_session: int = 0
        self.prompt_tokens_session: int = 0
        self.completion_tokens_session: int = 0
        self.total_tokens_session: int = 0
        self.retries_session: int = 0

    def record_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        self.prompt_tokens_session += max(0, int(prompt_tokens or 0))
        self.completion_tokens_session += max(0, int(completion_tokens or 0))
        tot = int(total_tokens or 0)
        if tot <= 0 and (prompt_tokens or completion_tokens):
            tot = int(prompt_tokens or 0) + int(completion_tokens or 0)
        self.total_tokens_session += max(0, tot)

    def record_retry(self) -> None:
        self.retries_session += 1

    def _today_key(self) -> str:
        return datetime.date.today().isoformat()

    def _load_daily_count(self) -> int:
        if not self._state_path.exists():
            return 0
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if data.get("date") == self._today_key():
                return int(data.get("count", 0))
        except Exception:
            return 0
        return 0

    def _save_daily_count(self, count: int) -> None:
        try:
            self._state_path.write_text(
                json.dumps({"date": self._today_key(), "count": count}),
                encoding="utf-8",
            )
        except Exception:
            pass

    @property
    def daily_remaining(self) -> int:
        return max(0, self.rpd_limit - self._load_daily_count())

    def acquire(self) -> None:
        """Reserve one API call slot, throttling RPM gently and enforcing daily RPD cap."""
        daily_used = self._load_daily_count()
        if daily_used >= self.rpd_limit:
            raise QuotaExhaustedError(
                f"Configured daily quota limit reached ({daily_used}/{self.rpd_limit} requests today). "
                "Adjust --rpd-limit if you have a higher tier, or resume tomorrow using cached results."
            )

        now = time.monotonic()
        while self._recent_ts and now - self._recent_ts[0] >= 60.0:
            self._recent_ts.popleft()

        if len(self._recent_ts) >= self.rpm_limit:
            wait_s = 60.0 - (now - self._recent_ts[0]) + 0.25
            if wait_s > 0:
                time.sleep(wait_s)
            now = time.monotonic()
            while self._recent_ts and now - self._recent_ts[0] >= 60.0:
                self._recent_ts.popleft()

        self._recent_ts.append(now)
        self.calls_made_session += 1
        self._save_daily_count(daily_used + 1)


_KNOWN_SECRET_ENV_VARS = ("GEMINI_API_KEY", "GROQ_API_KEY", "XAI_API_KEY", "GROK_API_KEY")
_SAFE_RATELIMIT_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "retry-after",
)


def _sanitize_error_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys, bearer tokens, and secret query parameters from error text."""
    sanitized = str(text or "")
    secrets: list[str] = [s for s in extra_secrets if s and len(s) >= 6]
    for env_name in _KNOWN_SECRET_ENV_VARS:
        val = os.environ.get(env_name, "").strip()
        if val and len(val) >= 6:
            secrets.append(val)
    for secret in sorted(set(secrets), key=len, reverse=True):
        sanitized = sanitized.replace(secret, "[REDACTED]")

    sanitized = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", r"\1[REDACTED]", sanitized)
    sanitized = re.sub(
        r"\b(?:AIza[0-9A-Za-z\-_]{16,}|gsk_[0-9A-Za-z\-_]{10,}|xai-[0-9A-Za-z\-_]{10,}|sk-[0-9A-Za-z\-_]{12,})\b",
        "[REDACTED]",
        sanitized,
    )
    sanitized = re.sub(
        r"(?i)((?:api[_-]?)?key|token|authorization|secret)(\s*[:=]\s*[\"']?)[^\s\"'&,;}{]{6,}",
        r"\1\2[REDACTED]",
        sanitized,
    )
    if len(sanitized) > 600:
        sanitized = sanitized[:597] + "..."
    return sanitized


def _clean_llm_output(text: str, *, json_mode: bool = False) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    if json_mode:
        return cleaned.strip()
    cleaned = re.sub(
        r"^(?:here(?:'s| is)\s+(?:the\s+)?(?:revised|rewritten|updated|humanised|humanized|synthesised|synthesized)\s+(?:text|paragraph|sentence|version)\s*:?\s*\n*)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\n+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _is_small_model(model_name: str) -> bool:
    match = re.search(r":(\d+(?:\.\d+)?)b\b", model_name.lower())
    return bool(match and float(match.group(1)) <= 4.5)


class LLMProvider(ABC):
    """Abstract base interface for LLM-assisted paragraph synthesis & sentence repair."""

    name: str = "base"
    is_lightweight_fallback: bool = False
    upgrade_hint: str | None = None

    def __init__(
        self,
        *,
        cache: DiskResponseCache | None = None,
        quota: QuotaTracker | None = None,
    ) -> None:
        self._cache = cache or DiskResponseCache(".humaniser_cache", enabled=False)
        self.quota = quota

    @property
    def available(self) -> bool:
        return True

    def preflight_check(self) -> PreflightResult:
        """Verify model availability and quota before processing a document."""
        return PreflightResult(
            ok=self.available,
            provider=self.name,
            model=self.name,
            model_verified=self.available,
            quota_verified=self.available,
            message="Ready" if self.available else "Unavailable",
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.65,
        max_tokens: int = 900,
        json_mode: bool = False,
        cache_salt: str = "",
    ) -> str | None:
        """Cached generation wrapper with response cleanup and quota accounting."""
        cache_key = hashlib.sha256(
            f"{self.name}|{temperature:.2f}|{json_mode}|{cache_salt}|{system_prompt}|{user_prompt}".encode("utf-8")
        ).hexdigest()
        cached = self._cache.get(cache_key)
        if cached is not None:
            if self.quota is not None:
                self.quota.cache_hits_session += 1
            return cached

        raw = self._call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if raw is None:
            return None

        cleaned = _clean_llm_output(raw, json_mode=json_mode)
        if cleaned:
            self._cache.set(cache_key, self.name, cleaned)
        return cleaned

    @abstractmethod
    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str | None:
        """Perform the underlying provider API call."""


class NullProvider(LLMProvider):
    """Offline deterministic fallback when no LLM backend is selected."""

    name = "none"

    @property
    def available(self) -> bool:
        return False

    def preflight_check(self) -> PreflightResult:
        return PreflightResult(
            ok=True,
            provider="none",
            model="deterministic",
            model_verified=True,
            quota_verified=True,
            message="Offline deterministic mode active (no external API calls).",
        )

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str | None:
        return None


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse a .env value, supporting single/double quotes and unquoted inline comments."""
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] in ('"', "'"):
        quote = val[0]
        end = val.find(quote, 1)
        if end != -1:
            return val[1:end]
        return val[1:].strip()
    # Unquoted value: strip inline comments preceded by whitespace
    val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
    return val


def _load_dotenv_if_present() -> None:
    """Load KEY=VALUE pairs from a project-root .env file without overriding existing env vars."""
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if re.match(r"^export\s+", line):
                    line = re.sub(r"^export\s+", "", line, count=1).strip()
                key, val = line.split("=", 1)
                key = key.strip()
                parsed_val = _parse_dotenv_value(val)
                if key and key not in os.environ:
                    os.environ[key] = parsed_val
        except Exception:
            pass
        break


def detect_alternative_provider_from_env() -> dict[str, Any]:
    """Safely inspect env/.env for GROQ_API_KEY or XAI_API_KEY without exposing any secret value."""
    _load_dotenv_if_present()
    status: dict[str, Any] = {}
    for provider, env_var, expected_prefix in (
        ("groq", "GROQ_API_KEY", "gsk_"),
        ("xai", "XAI_API_KEY", "xai-"),
    ):
        raw = os.environ.get(env_var, "").strip()
        present = bool(raw)
        prefix_ok = raw.startswith(expected_prefix) if present else False
        status[provider] = {
            "env_var": env_var,
            "present": present,
            "expected_prefix_match": prefix_ok,
        }
    return status


class GeminiProvider(LLMProvider):
    """Official google-genai SDK provider for Gemini 3.5 Flash-Lite with caching, backoff & preflight."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        *,
        cache: DiskResponseCache | None = None,
        quota: QuotaTracker | None = None,
        max_backoff_retries: int = 4,
        timeout: float = 90.0,
    ) -> None:
        super().__init__(cache=cache, quota=quota)
        if api_key is None:
            _load_dotenv_if_present()
        self.model = model
        self._api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
        self.max_backoff_retries = max_backoff_retries
        self.timeout = timeout
        self.name = f"gemini:{model}"
        self._client = None

        if self._api_key:
            try:
                from google import genai
                from google.genai import types

                self._client = genai.Client(
                    api_key=self._api_key,
                    http_options=types.HttpOptions(timeout=int(self.timeout * 1000)),
                )
            except Exception:
                self._client = None

    def __repr__(self) -> str:
        return f"GeminiProvider(model={self.model!r}, configured={bool(self._api_key)})"

    @property
    def available(self) -> bool:
        return bool(self._api_key and self._client is not None)

    def preflight_check(self) -> PreflightResult:
        """Amendment 13: Verify Gemini model identifier and actual live API quota before processing."""
        if not self._api_key:
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message="GEMINI_API_KEY environment variable is not set. Export GEMINI_API_KEY or use --backend ollama.",
            )
        if self._client is None:
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message="Failed to initialize google-genai client. Check google-genai installation.",
            )

        # 1. Verify configured model identifier exists on the API
        model_info_name = self.model
        try:
            model_meta = self._client.models.get(model=self.model)
            model_info_name = getattr(model_meta, "name", self.model) or self.model
        except Exception as exc:
            err_str = _sanitize_error_text(str(exc), (self._api_key,))
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message=(
                    f"Configured Gemini model '{self.model}' could not be verified via models.get(): {err_str}. "
                    "Verify the model ID or pass --model with an active Gemini model."
                ),
            )

        # 2. Verify live quota with a minimal 1-token probe (does NOT assume free-tier availability)
        try:
            from google.genai import types

            probe = self._client.models.generate_content(
                model=self.model,
                contents="Reply with OK.",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=4,
                ),
            )
            _ = getattr(probe, "text", "")
        except Exception as exc:
            safe_exc = _sanitize_error_text(str(exc), (self._api_key,))
            err_low = safe_exc.lower()
            if "429" in err_low or "quota" in err_low or "resource_exhausted" in err_low:
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=True,
                    quota_verified=False,
                    message=f"Model '{self.model}' exists, but API quota is currently exhausted: {safe_exc}",
                )
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=True,
                quota_verified=False,
                message=f"Live API probe failed for '{self.model}': {safe_exc}",
            )

        remaining = self.quota.daily_remaining if self.quota else None
        return PreflightResult(
            ok=True,
            provider=self.name,
            model=self.model,
            model_verified=True,
            quota_verified=True,
            message=f"Verified live model '{model_info_name}' and active API quota.",
            details={"resolved_model": model_info_name, "local_daily_budget_remaining": remaining},
        )

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str | None:
        if not self.available or self._client is None:
            return None

        from google.genai import types

        gen_cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if json_mode:
            gen_cfg_kwargs["response_mime_type"] = "application/json"

        gen_cfg = types.GenerateContentConfig(**gen_cfg_kwargs)

        if self.quota is not None:
            self.quota.acquire()

        last_exc: Exception | None = None
        for attempt in range(self.max_backoff_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=gen_cfg,
                )
                usage = getattr(response, "usage_metadata", None)
                if usage is not None and self.quota is not None:
                    self.quota.record_usage(
                        prompt_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                        completion_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                        total_tokens=getattr(usage, "total_token_count", 0) or 0,
                    )
                return getattr(response, "text", None) or ""
            except Exception as exc:
                last_exc = exc
                safe_exc = _sanitize_error_text(str(exc), (self._api_key,))
                err_low = safe_exc.lower()
                is_quota = "429" in err_low or "resource_exhausted" in err_low or "quota" in err_low
                is_transient = is_quota or "503" in err_low or "500" in err_low or "timeout" in err_low

                if not is_transient or attempt >= self.max_backoff_retries:
                    if is_quota:
                        raise QuotaExhaustedError(
                            f"Gemini API quota exhausted after {attempt + 1} attempts: {safe_exc}"
                        ) from None
                    return None

                if self.quota is not None:
                    self.quota.record_retry()
                # Exponential backoff with jitter (1s, 2s, 4s, 8s...)
                delay = (2.0**attempt) + random.uniform(0.15, 0.75)
                time.sleep(delay)

        if last_exc:
            safe_last = _sanitize_error_text(str(last_exc), (self._api_key,))
            raise QuotaExhaustedError(f"Gemini request failed: {safe_last}") from None
        return None


class OpenAICompatibleProvider(LLMProvider):
    """Zero-extra-dependency HTTPS OpenAI-compatible provider (Groq, xAI Grok) over httpx."""

    def __init__(
        self,
        *,
        provider_id: str,
        model: str,
        base_url: str,
        env_var: str,
        api_key: str | None = None,
        cache: DiskResponseCache | None = None,
        quota: QuotaTracker | None = None,
        max_backoff_retries: int = 4,
        timeout: float = 90.0,
        transport: httpx.BaseTransport | None = None,
        allow_insecure_http: bool = False,
    ) -> None:
        super().__init__(cache=cache, quota=quota)
        if api_key is None:
            _load_dotenv_if_present()
        self.provider_id = provider_id
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.env_var = env_var
        self._api_key = (api_key if api_key is not None else os.environ.get(env_var, "")).strip()
        self.max_backoff_retries = max_backoff_retries
        self.timeout = timeout
        self.name = f"{provider_id}:{model}"
        self._url_error: str | None = None
        if not allow_insecure_http and not self.base_url.lower().startswith("https://"):
            self._url_error = (
                f"Refusing insecure base URL for '{provider_id}': HTTPS is required to protect bearer credentials."
            )
        elif "@" in self.base_url or "?" in self.base_url:
            self._url_error = (
                f"Refusing base URL with embedded credentials or query parameters for '{provider_id}'."
            )
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=transport,
        )

    def __repr__(self) -> str:
        safe_url = self.base_url.split("?", 1)[0]
        if "@" in safe_url:
            safe_url = "[REDACTED_URL]"
        return (
            f"{self.__class__.__name__}(provider={self.provider_id!r}, "
            f"model={self.model!r}, base_url={safe_url!r}, configured={bool(self._api_key)})"
        )

    @property
    def available(self) -> bool:
        return bool(self._api_key and self._url_error is None)

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _extract_safe_ratelimit_headers(self, headers: httpx.Headers) -> dict[str, str]:
        safe: dict[str, str] = {}
        for key in _SAFE_RATELIMIT_HEADERS:
            val = headers.get(key)
            if val is not None:
                safe[key] = _sanitize_error_text(val, (self._api_key,))
        return safe

    def _extract_error_detail(self, resp: httpx.Response) -> str:
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or err.get("code") or str(err)
                    return _sanitize_error_text(str(msg), (self._api_key,))
                if err is not None:
                    return _sanitize_error_text(str(err), (self._api_key,))
        except Exception:
            pass
        return _sanitize_error_text(resp.text or f"HTTP {resp.status_code}", (self._api_key,))

    @staticmethod
    def _extract_message_content(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices or not isinstance(choices, list):
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return ""

    def list_models(self) -> list[str]:
        """Query GET /models and return sorted model IDs."""
        if not self.available:
            return []
        resp = self._client.get("/models", headers=self._auth_headers())
        if resp.status_code >= 400:
            detail = self._extract_error_detail(resp)
            raise RuntimeError(
                f"{self.provider_id} /models request failed (HTTP {resp.status_code}): {detail}"
            )
        payload = resp.json()
        entries = payload.get("data", []) if isinstance(payload, dict) else []
        ids = [str(m["id"]) for m in entries if isinstance(m, dict) and m.get("id")]
        return sorted(set(ids))

    def preflight_check(self) -> PreflightResult:
        """Verify credentials, configured model ID via GET /models, and live quota via minimal probe."""
        if self._url_error is not None:
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message=self._url_error,
            )
        if not self._api_key:
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message=(
                    f"{self.env_var} environment variable is not set. "
                    f"Add {self.env_var} to your local .env or shell environment, or use --backend gemini / ollama."
                ),
            )

        # 1. Verify configured model identifier via GET /models
        available_models: list[str] = []
        try:
            resp = self._client.get("/models", headers=self._auth_headers())
            if resp.status_code in (401, 403):
                detail = self._extract_error_detail(resp)
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=False,
                    quota_verified=False,
                    message=f"Authentication failed for {self.provider_id} (HTTP {resp.status_code}): {detail}",
                )
            if resp.status_code == 429:
                detail = self._extract_error_detail(resp)
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=False,
                    quota_verified=False,
                    message=f"{self.provider_id} rate limit reached during model lookup (HTTP 429): {detail}",
                    details={"rate_limit_headers": self._extract_safe_ratelimit_headers(resp.headers)},
                )
            if resp.status_code >= 400:
                detail = self._extract_error_detail(resp)
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=False,
                    quota_verified=False,
                    message=f"Failed to query {self.provider_id} models (HTTP {resp.status_code}): {detail}",
                )
            payload = resp.json()
            entries = payload.get("data", []) if isinstance(payload, dict) else []
            available_models = sorted(
                {str(m["id"]) for m in entries if isinstance(m, dict) and m.get("id")}
            )
            if available_models and self.model not in available_models:
                sample = available_models[:10]
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=False,
                    quota_verified=False,
                    message=(
                        f"Configured {self.provider_id} model '{self.model}' was not found in /models. "
                        f"Pass --model with one of the available models (sample: {', '.join(sample[:5])})."
                    ),
                    details={"available_models_sample": sample, "total_models_listed": len(available_models)},
                )
        except Exception as exc:
            safe_exc = _sanitize_error_text(str(exc), (self._api_key,))
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message=f"Could not reach {self.provider_id} /models endpoint: {safe_exc}",
            )

        # 2. Verify live quota with a minimal chat probe (does NOT assume free-tier availability)
        probe_payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0.0,
            "max_tokens": 8,
        }
        try:
            probe_resp = self._client.post(
                "/chat/completions",
                headers=self._auth_headers(),
                json=probe_payload,
            )
            if probe_resp.status_code == 400:
                body_low = self._extract_error_detail(probe_resp).lower()
                if "max_completion_tokens" in body_low:
                    probe_payload.pop("max_tokens", None)
                    probe_payload["max_completion_tokens"] = 8
                    probe_resp = self._client.post(
                        "/chat/completions",
                        headers=self._auth_headers(),
                        json=probe_payload,
                    )

            rl_headers = self._extract_safe_ratelimit_headers(probe_resp.headers)
            if probe_resp.status_code in (401, 403):
                detail = self._extract_error_detail(probe_resp)
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=True,
                    quota_verified=False,
                    message=f"Authentication failed on live probe for {self.provider_id} (HTTP {probe_resp.status_code}): {detail}",
                )
            if probe_resp.status_code == 404:
                detail = self._extract_error_detail(probe_resp)
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=False,
                    quota_verified=False,
                    message=f"Model '{self.model}' rejected on /chat/completions (HTTP 404): {detail}",
                )
            if probe_resp.status_code == 429:
                detail = self._extract_error_detail(probe_resp)
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=True,
                    quota_verified=False,
                    message=f"Model '{self.model}' exists, but {self.provider_id} quota/rate-limit is exhausted (HTTP 429): {detail}",
                    details={"rate_limit_headers": rl_headers},
                )
            if probe_resp.status_code >= 400:
                detail = self._extract_error_detail(probe_resp)
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=True,
                    quota_verified=False,
                    message=f"Live API probe failed for '{self.model}' (HTTP {probe_resp.status_code}): {detail}",
                    details={"rate_limit_headers": rl_headers},
                )
        except Exception as exc:
            safe_exc = _sanitize_error_text(str(exc), (self._api_key,))
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=True,
                quota_verified=False,
                message=f"Live API probe failed for '{self.model}': {safe_exc}",
            )

        remaining = self.quota.daily_remaining if self.quota else None
        return PreflightResult(
            ok=True,
            provider=self.name,
            model=self.model,
            model_verified=True,
            quota_verified=True,
            message=f"Verified live {self.provider_id} model '{self.model}' and active API quota.",
            details={
                "resolved_model": self.model,
                "local_daily_budget_remaining": remaining,
                "total_models_listed": len(available_models),
                "rate_limit_headers": rl_headers,
            },
        )

    def _extra_chat_params(self) -> dict[str, Any]:
        """Optional provider/model-specific safe parameters for /chat/completions."""
        return {}

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str | None:
        if not self.available:
            return None

        if self.quota is not None:
            self.quota.acquire()

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        payload.update(self._extra_chat_params())
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        param_fallbacks_used = 0
        for attempt in range(self.max_backoff_retries + 1):
            try:
                resp = self._client.post(
                    "/chat/completions",
                    headers=self._auth_headers(),
                    json=payload,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= self.max_backoff_retries:
                    return None
                if self.quota is not None:
                    self.quota.record_retry()
                delay = (2.0**attempt) + random.uniform(0.15, 0.75)
                time.sleep(delay)
                continue
            except Exception:
                return None

            if resp.status_code == 200:
                try:
                    body_json = resp.json()
                    usage = body_json.get("usage") if isinstance(body_json, dict) else None
                    if isinstance(usage, dict) and self.quota is not None:
                        self.quota.record_usage(
                            prompt_tokens=usage.get("prompt_tokens", 0) or 0,
                            completion_tokens=usage.get("completion_tokens", 0) or 0,
                            total_tokens=usage.get("total_tokens", 0) or 0,
                        )
                    return self._extract_message_content(body_json)
                except Exception:
                    return None

            detail = self._extract_error_detail(resp)
            detail_low = detail.lower()

            # Non-transient parameter fallback (e.g., models rejecting json_object and/or max_tokens sequentially)
            while resp.status_code == 400 and param_fallbacks_used < 2:
                changed = False
                if "response_format" in payload and (
                    "response_format" in detail_low or "json_object" in detail_low
                ):
                    payload.pop("response_format", None)
                    changed = True
                if "max_tokens" in payload and "max_completion_tokens" in detail_low:
                    val = payload.pop("max_tokens")
                    payload["max_completion_tokens"] = val
                    changed = True
                for opt_key in ("reasoning_effort", "include_reasoning"):
                    if opt_key in payload and opt_key in detail_low:
                        payload.pop(opt_key, None)
                        changed = True
                if not changed:
                    break
                param_fallbacks_used += 1
                try:
                    resp = self._client.post(
                        "/chat/completions",
                        headers=self._auth_headers(),
                        json=payload,
                    )
                except Exception:
                    return None
                if resp.status_code == 200:
                    try:
                        body_json = resp.json()
                        usage = body_json.get("usage") if isinstance(body_json, dict) else None
                        if isinstance(usage, dict) and self.quota is not None:
                            self.quota.record_usage(
                                prompt_tokens=usage.get("prompt_tokens", 0) or 0,
                                completion_tokens=usage.get("completion_tokens", 0) or 0,
                                total_tokens=usage.get("total_tokens", 0) or 0,
                            )
                        return self._extract_message_content(body_json)
                    except Exception:
                        return None
                detail = self._extract_error_detail(resp)
                detail_low = detail.lower()

            if resp.status_code in (400, 401, 403, 404):
                return None

            is_quota = resp.status_code == 429
            is_transient = is_quota or resp.status_code in (500, 502, 503, 504)
            if not is_transient or attempt >= self.max_backoff_retries:
                if is_quota:
                    raise QuotaExhaustedError(
                        f"{self.provider_id} API quota exhausted after {attempt + 1} attempts (HTTP 429): {detail}"
                    )
                return None

            if self.quota is not None:
                self.quota.record_retry()
            retry_after_raw = resp.headers.get("retry-after")
            delay: float | None = None
            if retry_after_raw:
                try:
                    parsed = float(retry_after_raw.strip())
                    if parsed > 0:
                        delay = min(30.0, max(0.25, parsed))
                except ValueError:
                    delay = None
            if delay is None:
                delay = (2.0**attempt) + random.uniform(0.15, 0.75)
            time.sleep(delay)

        return None


class GroqProvider(OpenAICompatibleProvider):
    """Optional Groq Cloud OpenAI-compatible provider (GROQ_API_KEY)."""

    def __init__(
        self,
        model: str = "openai/gpt-oss-120b",
        api_key: str | None = None,
        *,
        base_url: str = "https://api.groq.com/openai/v1",
        cache: DiskResponseCache | None = None,
        quota: QuotaTracker | None = None,
        max_backoff_retries: int = 4,
        timeout: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_id="groq",
            model=model,
            base_url=base_url,
            env_var="GROQ_API_KEY",
            api_key=api_key,
            cache=cache,
            quota=quota,
            max_backoff_retries=max_backoff_retries,
            timeout=timeout,
            transport=transport,
        )

    def _extra_chat_params(self) -> dict[str, Any]:
        # Verified via Context7 (/websites/console_groq): GPT-OSS supports reasoning_effort + include_reasoning.
        # Using low effort + include_reasoning=False prevents hidden reasoning tokens from exhausting 8k TPM free tier.
        if self.model.startswith("openai/gpt-oss-"):
            return {"reasoning_effort": "low", "include_reasoning": False}
        return {}


class XAIProvider(OpenAICompatibleProvider):
    """Optional xAI Grok OpenAI-compatible provider (XAI_API_KEY)."""

    def __init__(
        self,
        model: str = "grok-4.7",
        api_key: str | None = None,
        *,
        base_url: str = "https://api.x.ai/v1",
        cache: DiskResponseCache | None = None,
        quota: QuotaTracker | None = None,
        max_backoff_retries: int = 4,
        timeout: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_id="xai",
            model=model,
            base_url=base_url,
            env_var="XAI_API_KEY",
            api_key=api_key,
            cache=cache,
            quota=quota,
            max_backoff_retries=max_backoff_retries,
            timeout=timeout,
            transport=transport,
        )


class OllamaProvider(LLMProvider):
    """Local Ollama provider (offline fallback, preferring 8B–14B models)."""

    def __init__(
        self,
        model: str = "gemma3:12b",
        base_url: str = "http://localhost:11434",
        *,
        cache: DiskResponseCache | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(cache=cache, quota=None)
        self.requested_model = model
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"
        self._available = self._check_health()

    @property
    def available(self) -> bool:
        return self._available

    def _check_health(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=3.0)
            if resp.status_code != 200:
                return False
            installed = [m.get("name", "") for m in resp.json().get("models", [])]
            if not installed:
                return False

            if self.requested_model in installed:
                self.model = self.requested_model
            else:
                chosen = next((p for p in PREFERRED_OLLAMA_MODELS if p in installed), None)
                self.model = chosen or installed[0]

            self.name = f"ollama:{self.model}"
            if _is_small_model(self.model):
                self.is_lightweight_fallback = True
                self.upgrade_hint = (
                    f"Using lightweight local model '{self.model}'. For stronger local rewriting, "
                    "pull an 8B–14B model (`ollama pull gemma3:12b`) or set GEMINI_API_KEY for gemini-3.5-flash-lite."
                )
            return True
        except Exception:
            return False

    def preflight_check(self) -> PreflightResult:
        if not self._available:
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message=f"Ollama server unreachable at {self.base_url} or no models installed.",
            )
        return PreflightResult(
            ok=True,
            provider=self.name,
            model=self.model,
            model_verified=True,
            quota_verified=True,
            message=f"Verified local Ollama model '{self.model}' at {self.base_url}.",
        )

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str | None:
        if not self._available:
            return None
        try:
            payload: dict[str, Any] = {
                "model": self.model,
                "stream": False,
                "keep_alive": "5m",
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                payload["format"] = "json"
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content", "")
        except Exception:
            return None


def create_llm_provider(config: HumaniserConfig) -> LLMProvider:
    """Instantiate the configured LLM provider with persistent cache and provider-namespaced quota."""
    cache = DiskResponseCache(config.cache_dir, enabled=config.enable_disk_cache)

    if config.llm_backend == "none":
        return NullProvider(cache=cache)

    if config.llm_backend in ("gemini", "hybrid"):
        quota = QuotaTracker(
            config.cache_dir,
            rpm_limit=config.rpm_limit,
            rpd_limit=config.rpd_limit,
            provider_key="gemini",
        )
        return GeminiProvider(
            model=config.gemini_model,
            cache=cache,
            quota=quota,
            max_backoff_retries=config.max_backoff_retries,
            timeout=config.llm_timeout_seconds,
        )

    if config.llm_backend == "groq":
        quota = QuotaTracker(
            config.cache_dir,
            rpm_limit=config.rpm_limit,
            rpd_limit=config.rpd_limit,
            provider_key="groq",
        )
        return GroqProvider(
            model=config.groq_model,
            base_url=config.groq_base_url,
            cache=cache,
            quota=quota,
            max_backoff_retries=config.max_backoff_retries,
            timeout=config.llm_timeout_seconds,
        )

    if config.llm_backend == "xai":
        quota = QuotaTracker(
            config.cache_dir,
            rpm_limit=config.rpm_limit,
            rpd_limit=config.rpd_limit,
            provider_key="xai",
        )
        return XAIProvider(
            model=config.xai_model,
            base_url=config.xai_base_url,
            cache=cache,
            quota=quota,
            max_backoff_retries=config.max_backoff_retries,
            timeout=config.llm_timeout_seconds,
        )

    if config.llm_backend == "mlx":
        from humaniser.llm.mlx_provider import LocalMLXProvider

        mlx_quota = QuotaTracker(
            config.cache_dir,
            rpm_limit=120,
            rpd_limit=10000,
            provider_key="mlx_local",
        )
        return LocalMLXProvider(
            model=config.mlx_model,
            adapter_path=config.mlx_adapter_path,
            cache=cache,
            quota=mlx_quota,
        )

    if config.llm_backend == "ollama":
        return OllamaProvider(
            model=config.ollama_model,
            base_url=config.ollama_base_url,
            cache=cache,
            timeout=config.llm_timeout_seconds,
        )

    raise ValueError(f"Unsupported llm_backend: {config.llm_backend!r}")


def create_hybrid_providers(config: HumaniserConfig) -> tuple[LLMProvider, LLMProvider]:
    """Instantiate isolated (GeminiProvider, GroqProvider) pair sharing disk cache but separate quotas."""
    cache = DiskResponseCache(config.cache_dir, enabled=config.enable_disk_cache)
    gemini_quota = QuotaTracker(
        config.cache_dir,
        rpm_limit=min(config.rpm_limit, 10),
        rpd_limit=config.rpd_limit,
        provider_key="gemini",
    )
    groq_quota = QuotaTracker(
        config.cache_dir,
        # Cap Groq at <=4 RPM to stay comfortably inside verified 8,000 TPM free developer tier
        rpm_limit=min(config.rpm_limit, 4),
        rpd_limit=min(config.rpd_limit, 90),
        provider_key="groq",
    )
    primary = GeminiProvider(
        model=config.gemini_model,
        cache=cache,
        quota=gemini_quota,
        max_backoff_retries=config.max_backoff_retries,
        timeout=config.llm_timeout_seconds,
    )
    secondary = GroqProvider(
        model=config.groq_model,
        base_url=config.groq_base_url,
        cache=cache,
        quota=groq_quota,
        max_backoff_retries=config.max_backoff_retries,
        timeout=config.llm_timeout_seconds,
    )
    return primary, secondary


def create_tri_hybrid_providers(config: HumaniserConfig) -> tuple[LLMProvider, LLMProvider, LLMProvider]:
    """Instantiate (LocalMLXProvider, GeminiProvider, GroqProvider) for V6.1 tri-model collaboration."""
    from humaniser.llm.mlx_provider import LocalMLXProvider

    cache = DiskResponseCache(config.cache_dir, enabled=config.enable_disk_cache)
    mlx_quota = QuotaTracker(
        config.cache_dir,
        rpm_limit=120,
        rpd_limit=10000,
        provider_key="mlx_local",
    )
    local_mlx = LocalMLXProvider(
        model=config.mlx_model,
        adapter_path=config.mlx_adapter_path,
        cache=cache,
        quota=mlx_quota,
    )
    gemini, groq = create_hybrid_providers(config)
    return local_mlx, gemini, groq
