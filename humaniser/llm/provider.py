"""LLM providers: Gemini 3.5 Flash-Lite (google-genai SDK), Ollama, and offline fallback (v3).

Includes persistent SQLite caching, RPM/RPD quota tracking, exponential backoff,
graceful QuotaExhaustedError handling, and live preflight model/quota verification.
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
    ) -> None:
        self.rpm_limit = max(1, rpm_limit)
        self.rpd_limit = max(1, rpd_limit)
        self._recent_ts: deque[float] = deque()
        self._state_path = Path(cache_dir) / "quota_state.json"
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self.calls_made_session: int = 0
        self.cache_hits_session: int = 0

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


def _clean_llm_output(text: str, *, json_mode: bool = False) -> str:
    cleaned = text.strip()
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
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except Exception:
            pass
        break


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
        _load_dotenv_if_present()
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
        self.max_backoff_retries = max_backoff_retries
        self.timeout = timeout
        self.name = f"gemini:{model}"
        self._client = None

        if self.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def available(self) -> bool:
        return bool(self.api_key and self._client is not None)

    def preflight_check(self) -> PreflightResult:
        """Amendment 13: Verify Gemini model identifier and actual live API quota before processing."""
        if not self.api_key:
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
            err_str = str(exc)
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
            err_low = str(exc).lower()
            if "429" in err_low or "quota" in err_low or "resource_exhausted" in err_low:
                return PreflightResult(
                    ok=False,
                    provider=self.name,
                    model=self.model,
                    model_verified=True,
                    quota_verified=False,
                    message=f"Model '{self.model}' exists, but API quota is currently exhausted: {exc}",
                )
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=True,
                quota_verified=False,
                message=f"Live API probe failed for '{self.model}': {exc}",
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

        last_exc: Exception | None = None
        for attempt in range(self.max_backoff_retries + 1):
            if self.quota is not None:
                self.quota.acquire()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=gen_cfg,
                )
                return getattr(response, "text", None) or ""
            except Exception as exc:
                last_exc = exc
                err_low = str(exc).lower()
                is_quota = "429" in err_low or "resource_exhausted" in err_low or "quota" in err_low
                is_transient = is_quota or "503" in err_low or "500" in err_low or "timeout" in err_low

                if not is_transient or attempt >= self.max_backoff_retries:
                    if is_quota:
                        raise QuotaExhaustedError(
                            f"Gemini API quota exhausted after {attempt + 1} attempts: {exc}"
                        ) from exc
                    return None

                # Exponential backoff with jitter (1s, 2s, 4s, 8s...)
                delay = (2.0**attempt) + random.uniform(0.15, 0.75)
                time.sleep(delay)

        if last_exc:
            raise QuotaExhaustedError(f"Gemini request failed: {last_exc}") from last_exc
        return None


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
    """Instantiate the configured LLM provider with persistent cache and quota management."""
    cache = DiskResponseCache(config.cache_dir, enabled=config.enable_disk_cache)
    quota = QuotaTracker(
        config.cache_dir,
        rpm_limit=config.rpm_limit,
        rpd_limit=config.rpd_limit,
    )

    if config.llm_backend == "none":
        return NullProvider(cache=cache)

    if config.llm_backend == "gemini":
        return GeminiProvider(
            model=config.gemini_model,
            cache=cache,
            quota=quota,
            max_backoff_retries=config.max_backoff_retries,
            timeout=config.llm_timeout_seconds,
        )

    return OllamaProvider(
        model=config.ollama_model,
        base_url=config.ollama_base_url,
        cache=cache,
        timeout=config.llm_timeout_seconds,
    )
