"""Configuration models and presets for the Document Humaniser v3."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DomainTone = Literal["academic", "technical", "business", "general"]
WriteBackMode = Literal["replace", "insert_after", "review", "append"]
Intensity = Literal["light", "medium", "strong"]
LLMBackend = Literal["gemini", "ollama", "none"]

DEFAULT_HEDGING_SECTIONS = [
    "discussion",
    "limitations",
    "future work",
    "future scope",
    "conclusion",
    "conclusions",
    "implications",
    "threats to validity",
]

PREFERRED_OLLAMA_MODELS = [
    "gemma3:12b",
    "qwen2.5:14b",
    "qwen2.5:7b",
    "llama3.1:8b",
    "gemma3:4b",
]


class HumaniserConfig(BaseModel):
    """Runtime configuration for the v3 revision, validation, and approval pipeline."""

    domain: DomainTone = "academic"
    writeback_mode: WriteBackMode = "replace"
    intensity: Intensity = "medium"

    # Primary LLM: Gemini 3.5 Flash-Lite (with Ollama / offline fallbacks)
    llm_backend: LLMBackend = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_model: str = "gemma3:12b"
    ollama_base_url: str = "http://localhost:11434"
    llm_timeout_seconds: float = 90.0
    llm_temperature: float = 0.65
    language: str = "en"

    # Multi-candidate & automatic revision loop (Amendment 7: default 2 candidates, max 2 rounds)
    num_candidates: int = 2
    max_rounds: int = 2
    target_stylistic_score: float = 0.88
    min_improvement_delta: float = 0.015

    # API caching & quota management (Amendments 8 & 13)
    cache_dir: str = ".humaniser_cache"
    enable_disk_cache: bool = True
    rpm_limit: int = 12
    rpd_limit: int = 200
    max_backoff_retries: int = 4
    verify_api_preflight: bool = True

    # Section-aware hedging policy (0% factual sections; 0–10% Discussion/Limitations/Future Scope)
    hedge_density_min: float = 0.0
    hedge_density_max: float = 0.10
    hedging_allowed_sections: list[str] = Field(
        default_factory=lambda: list(DEFAULT_HEDGING_SECTIONS)
    )

    # Pointing-out framing disabled on short paragraphs
    pointing_out_min_sentences: int = 5
    pointing_out_max_per_para: int = 1

    # Stylistic quality targets (clarity, readability, coherence, grammar, conciseness, preferences)
    opener_diversity_min: float = 0.80
    length_cv_min: float = 0.35
    adjacent_word_diff_min: int = 4
    max_consecutive_same_syntax: int = 2
    allow_contractions: bool = False
    enable_ai_tell_removal: bool = True

    # Mandatory Factual Validation hard gates (Amendments 1, 4, 6, 9)
    min_semantic_similarity: float = 0.80
    min_claim_coverage: float = 0.55
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_embeddings: bool = True
    max_inflated_words: int = 0
    max_length_drift: float = 0.35

    # Experimental AI-text classifier measurements (Amendment 3: STRICTLY SEPARATED from optimisation)
    enable_experimental_signals: bool = False

    # Human approval & preservation (Amendment 11)
    require_human_approval: bool = True
    style_profile_path: str | None = None

    # Extraction & write-back
    min_paragraph_words: int = 12
    humanise_list_items: bool = False
    insert_prefix: str = ""
    style_inserted_differently: bool = False
    glossary: list[str] = Field(default_factory=list)
    seed: int = 42

    def normalized_writeback_mode(self) -> Literal["replace", "insert_after", "append"]:
        """Map 'review' alias cleanly to 'insert_after'."""
        if self.writeback_mode == "review":
            return "insert_after"
        return self.writeback_mode

    def section_allows_hedging(self, section_title: str) -> bool:
        """Return True ONLY if section_title matches Discussion/Limitations/Future Work/Conclusion."""
        if not section_title:
            return False
        norm = section_title.strip().lower()
        return any(allowed in norm for allowed in self.hedging_allowed_sections)

    @classmethod
    def from_preset(
        cls,
        intensity: Intensity = "medium",
        domain: DomainTone = "academic",
        writeback_mode: WriteBackMode = "replace",
        llm_backend: LLMBackend = "gemini",
        gemini_model: str = "gemini-3.5-flash-lite",
        ollama_model: str = "gemma3:12b",
        **overrides: object,
    ) -> "HumaniserConfig":
        """Build a config tuned for the requested intensity and domain."""
        presets: dict[Intensity, dict[str, object]] = {
            "light": {
                "hedge_density_max": 0.08,
                "length_cv_min": 0.30,
                "min_semantic_similarity": 0.84,
                "llm_temperature": 0.50,
            },
            "medium": {
                "hedge_density_max": 0.10,
                "length_cv_min": 0.35,
                "min_semantic_similarity": 0.80,
                "llm_temperature": 0.65,
            },
            "strong": {
                "hedge_density_max": 0.10,
                "length_cv_min": 0.42,
                "min_semantic_similarity": 0.78,
                "llm_temperature": 0.75,
            },
        }
        data = dict(presets[intensity])
        data["intensity"] = intensity
        data["domain"] = domain
        data["writeback_mode"] = writeback_mode
        data["llm_backend"] = llm_backend
        data["gemini_model"] = gemini_model
        data["ollama_model"] = ollama_model
        data["allow_contractions"] = domain not in ("academic", "technical")
        data.update(overrides)
        return cls(**data)
