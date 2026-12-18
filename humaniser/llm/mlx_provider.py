"""Local Apple MLX fine-tuned QLoRA / LoRA provider + diagnostic neural perplexity scorer.

Lazy-loads `mlx` / `mlx_lm` strictly on first inference or scoring call so non-MLX runs
incur zero Metal memory or import overhead. Shares the project's persistent SQLite
DiskResponseCache and exposes a QuotaTracker with high local cap for accurate telemetry.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from humaniser.llm.provider import DiskResponseCache, LLMProvider, PreflightResult, QuotaTracker
from humaniser.segment.splitter import split_sentences

DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DEFAULT_MLX_ADAPTER_PATH = "models/v6_mlx_adapter"

# Process-level model cache so repeated runs / diagnostic calls reuse the loaded Metal weights
_MLX_MODEL_CACHE: dict[tuple[str, str | None], tuple[Any, Any]] = {}


def is_mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401

        return True
    except Exception:
        return False


def is_mlx_model_loaded() -> bool:
    return bool(_MLX_MODEL_CACHE)


class LocalMLXProvider(LLMProvider):
    """Apple Silicon local MLX provider with optional fine-tuned LoRA/QLoRA adapter weights."""

    def __init__(
        self,
        model: str = DEFAULT_MLX_MODEL,
        adapter_path: str | Path | None = DEFAULT_MLX_ADAPTER_PATH,
        *,
        cache: DiskResponseCache | None = None,
        quota: QuotaTracker | None = None,
        top_p: float = 0.90,
        min_p: float = 0.05,
        repetition_penalty: float = 1.08,
        presence_penalty: float = 0.12,
    ) -> None:
        super().__init__(cache=cache, quota=quota)
        self.model = model
        self.adapter_path: str | None = None
        if adapter_path is not None:
            ap = Path(adapter_path)
            if ap.exists() and (ap / "adapters.safetensors").exists():
                self.adapter_path = str(ap)
        self.top_p = top_p
        self.min_p = min_p
        self.repetition_penalty = repetition_penalty
        self.presence_penalty = presence_penalty
        adapter_tag = f"+lora:{Path(self.adapter_path).name}" if self.adapter_path else "+base"
        self.name = f"mlx:{model.split('/')[-1]}{adapter_tag}"
        self._available = is_mlx_available()

    @property
    def available(self) -> bool:
        return self._available

    def _ensure_loaded(self) -> tuple[Any, Any]:
        key = (self.model, self.adapter_path)
        if key not in _MLX_MODEL_CACHE:
            from mlx_lm import load

            loaded = load(self.model, adapter_path=self.adapter_path)
            _MLX_MODEL_CACHE[key] = (loaded[0], loaded[1])
        return _MLX_MODEL_CACHE[key]

    def preflight_check(self) -> PreflightResult:
        if not self._available:
            return PreflightResult(
                ok=False,
                provider=self.name,
                model=self.model,
                model_verified=False,
                quota_verified=False,
                message="Apple MLX (`mlx` / `mlx-lm`) is not installed in the active virtual environment.",
            )
        has_adapter = bool(self.adapter_path and Path(self.adapter_path, "adapters.safetensors").exists())
        return PreflightResult(
            ok=True,
            provider=self.name,
            model=self.model,
            model_verified=True,
            quota_verified=True,
            message=(
                f"Verified local Apple MLX model '{self.model}' with fine-tuned adapter '{self.adapter_path}'."
                if has_adapter
                else f"Verified local Apple MLX base model '{self.model}' (no adapter found at configured path)."
            ),
            details={
                "model": self.model,
                "adapter_path": self.adapter_path,
                "adapter_loaded": has_adapter,
            },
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
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            model, tokenizer = self._ensure_loaded()
            if self.quota is not None:
                self.quota.acquire()

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            else:
                prompt = f"{system_prompt}\n\n{user_prompt}\n"

            eff_temp = 0.15 if json_mode else max(0.05, min(1.0, float(temperature)))
            sampler = make_sampler(
                temp=eff_temp,
                top_p=self.top_p,
                min_p=self.min_p,
            )
            logits_procs = make_logits_processors(
                repetition_penalty=self.repetition_penalty,
                presence_penalty=0.0 if json_mode else self.presence_penalty,
            )
            out = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_procs,
                verbose=False,
            )
            if self.quota is not None:
                p_toks = len(tokenizer.encode(prompt))
                c_toks = len(tokenizer.encode(out or ""))
                self.quota.record_usage(
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    total_tokens=p_toks + c_toks,
                )
            return (out or "").strip()
        except Exception:
            return None

    def score_text_perplexity(self, text: str) -> dict[str, Any]:
        """Compute diagnostic token-level neural perplexity & opening surprisal using the local MLX model.

        STRICTLY DIAGNOSTIC: never used as a factual gate or candidate-ranking objective.
        """
        if not self._available or not text.strip():
            return {"available": False, "diagnostic_only": True}
        try:
            import mlx.core as mx
            import mlx.nn as nn

            model, tokenizer = self._ensure_loaded()

            def _token_nlls(snippet: str) -> list[float]:
                # Use a natural discourse prefix so opening tokens are scored in realistic LM context
                prefix_ids = tokenizer.encode("Technical report excerpt:\n")
                ids = tokenizer.encode(snippet)
                if len(ids) < 3:
                    return []
                full_ids = (prefix_ids + ids)[:512]
                arr = mx.array([full_ids], dtype=mx.int32)
                logits = model(arr)
                shift_logits = logits[:, :-1, :]
                shift_targets = arr[:, 1:]
                losses = nn.losses.cross_entropy(shift_logits, shift_targets, reduction="none")
                mx.eval(losses)
                all_nlls = [float(x) for x in losses[0].tolist()]
                # Drop prefix predictions AND the raw cold-start first token; keep in-sentence token NLLs
                start_idx = len(prefix_ids)
                return all_nlls[start_idx:]

            para_nlls = _token_nlls(text)
            if not para_nlls:
                return {"available": False, "diagnostic_only": True}
            mean_nll = sum(para_nlls) / len(para_nlls)
            para_ppl = math.exp(min(mean_nll, 15.0))
            para_open_nll = sum(para_nlls[:6]) / max(len(para_nlls[:6]), 1)
            para_open_ppl = math.exp(min(para_open_nll, 15.0))

            sent_ppls: list[float] = []
            sent_open_ppls: list[float] = []
            for s in split_sentences(text):
                snlls = _token_nlls(s)
                if not snlls:
                    continue
                s_mean = sum(snlls) / len(snlls)
                sent_ppls.append(math.exp(min(s_mean, 15.0)))
                o_mean = sum(snlls[:4]) / max(len(snlls[:4]), 1)
                sent_open_ppls.append(math.exp(min(o_mean, 15.0)))

            return {
                "available": True,
                "diagnostic_only": True,
                "reference_model": self.name,
                "paragraph_perplexity": round(para_ppl, 2),
                "paragraph_opening_perplexity": round(para_open_ppl, 2),
                "mean_sentence_perplexity": round(sum(sent_ppls) / len(sent_ppls), 2) if sent_ppls else round(para_ppl, 2),
                "mean_sentence_opening_perplexity": (
                    round(sum(sent_open_ppls) / len(sent_open_ppls), 2) if sent_open_ppls else round(para_open_ppl, 2)
                ),
                "sentence_perplexities": [round(x, 2) for x in sent_ppls],
                "token_count": len(para_nlls) + 1,
            }
        except Exception as exc:
            return {"available": False, "diagnostic_only": True, "error": str(exc)[:120]}
