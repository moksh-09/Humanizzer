"""Configuration models and presets for Document Humaniser (v3 default + v4 Hierarchical Semantic Editing Engine)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DomainTone = Literal["academic", "technical", "business", "general"]
WriteBackMode = Literal["replace", "insert_after", "review", "append"]
Intensity = Literal["light", "medium", "strong"]
LLMBackend = Literal["gemini", "groq", "xai", "hybrid", "mlx", "local_hybrid", "ollama", "none"]
EngineVersion = Literal["v3", "v4", "v6"]
EntityProtectionMode = Literal["category_aware", "strict"]
EditMode = Literal["conservative", "comprehensive", "structural", "comprehensive_paraphrase"]

ENGINE_VERSION_V3 = "3.0.0"
ENGINE_VERSION_V4 = "4.3.3"
ENGINE_VERSION_V6 = "6.1.0"
PROMPT_VERSION_V6 = "v6.1"
PROMPT_VERSION_V4 = "v4.3.3"
PROMPT_VERSION_V3 = "v3.0"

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
    """Runtime configuration for V3 (stable default) and V4 (--engine v4)."""

    # Decision 6: Keep V3 as stable default temporarily; opt into V4 via --engine v4
    engine: EngineVersion = "v3"
    domain: DomainTone = "academic"
    writeback_mode: WriteBackMode = "replace"
    intensity: Intensity = "medium"

    # Primary LLM: Gemini 3.5 Flash-Lite (with optional Groq, xAI Grok, Ollama, or offline fallbacks)
    # NOTE: API keys are NEVER stored on HumaniserConfig; they are read exclusively from environment variables.
    llm_backend: LLMBackend = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    xai_model: str = "grok-4.7"
    xai_base_url: str = "https://api.x.ai/v1"
    ollama_model: str = "gemma3:12b"
    ollama_base_url: str = "http://localhost:11434"
    mlx_model: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    mlx_adapter_path: str = "models/v6_mlx_adapter"
    llm_timeout_seconds: float = 90.0
    llm_temperature: float = 0.65
    language: str = "en"

    # Category-aware entity protection (Decision 1: STRICT / SEMANTIC / FLEXIBLE + optional strict fallback)
    entity_protection_mode: EntityProtectionMode = "category_aware"

    # Multi-candidate & automatic revision loop (defaults: 2 candidates, max 2 repair rounds)
    num_candidates: int = 2
    max_rounds: int = 2
    target_stylistic_score: float = 0.88
    min_improvement_delta: float = 0.015
    min_v4_improvement_margin: float = 0.03

    # API caching, quota & per-document call budget (Decision 4: default 80 calls/doc, configurable)
    cache_dir: str = ".humaniser_cache"
    enable_disk_cache: bool = True
    rpm_limit: int = 12
    rpd_limit: int = 200
    max_document_api_calls: int = 80
    max_backoff_retries: int = 4
    verify_api_preflight: bool = True

    # Decision 5: Optional LLM judge, LLM summaries, and LLM decomposition disabled by default
    enable_llm_judge: bool = False
    enable_llm_summaries: bool = False
    enable_llm_decomposition: bool = False
    enable_difficult_passage_review: bool = False

    # V6 / V6.1 multilevel reconstruction, sentence-group & multi-model critique settings
    v6_critique_rounds: int = 1
    v6_generate_companion_reports: bool = True
    v6_sentence_group_mode: bool = True
    v6_table_prose_alternatives: bool = False

    # V4 NLI & adaptive triage settings
    edit_mode: EditMode = "conservative"
    use_nli: bool = True
    nli_model_name: str = "cross-encoder/nli-deberta-v3-xsmall"
    nli_entailment_pass: float = 0.55
    nli_entailment_uncertain: float = 0.30
    nli_contradiction_fail: float = 0.65
    triage_keep_max_issue_density: float = 1.5
    early_stop_on_clean_win: bool = True
    enable_section_validation: bool = True
    enable_document_validation: bool = True

    # Section-aware hedging policy (0% factual sections; 0–10% Discussion/Limitations/Future Scope)
    hedge_density_min: float = 0.0
    hedge_density_max: float = 0.10
    hedging_allowed_sections: list[str] = Field(
        default_factory=lambda: list(DEFAULT_HEDGING_SECTIONS)
    )

    # Pointing-out framing disabled on short paragraphs
    pointing_out_min_sentences: int = 5
    pointing_out_max_per_para: int = 1

    # Stylistic quality targets
    opener_diversity_min: float = 0.80
    length_cv_min: float = 0.35
    adjacent_word_diff_min: int = 4
    max_consecutive_same_syntax: int = 2
    allow_contractions: bool = False
    preserve_third_person_voice: bool = True
    enable_ai_tell_removal: bool = True

    # Mandatory Factual Validation hard gates
    min_semantic_similarity: float = 0.80
    min_claim_coverage: float = 0.55
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_embeddings: bool = True
    max_inflated_words: int = 0
    max_length_drift: float = 0.35

    # Experimental AI-text classifier measurements (strictly separated from optimisation)
    enable_experimental_signals: bool = False

    # Human approval & preservation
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
        if self.writeback_mode == "review":
            return "insert_after"
        return self.writeback_mode

    def section_allows_hedging(self, section_title: str) -> bool:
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
        engine: EngineVersion = "v3",
        **overrides: object,
    ) -> "HumaniserConfig":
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
        data["engine"] = engine
        data["intensity"] = intensity
        data["domain"] = domain
        data["writeback_mode"] = writeback_mode
        data["llm_backend"] = llm_backend
        data["gemini_model"] = gemini_model
        data["ollama_model"] = ollama_model
        data["allow_contractions"] = domain not in ("academic", "technical")
        data.update(overrides)
        return cls(**data)
