"""Hierarchical L4–L6 context builder with hash-based disk caching & invalidation (Phase 2)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.protect.masker import mask_protected_spans
from humaniser.segment.splitter import split_sentences
from humaniser.structure.models import ContextPack, DocumentBlock, DocumentModel

_CONTEXT_EXTRACTOR_VERSION = "v4.0"

# Match explicit abbreviation definitions such as "Optical Character Recognition (OCR)" or "Goods and Services Tax (GST)"
_ABBR_DEF_RE = re.compile(
    r"\b([A-Z][A-Za-z]+(?:\s+(?:and|of|for|the|[A-Z][A-Za-z]+)){1,5})\s*\(([A-Z]{2,8})\)"
)

_SECTION_PURPOSE_HINTS: list[tuple[str, str]] = [
    ("abstract", "Concise summary of problem, architecture, and main outcomes."),
    ("introduction", "Motivates the problem, operational context, and high-level solution."),
    ("literature", "Situates prior approaches and identifies existing limitations."),
    ("problem", "Defines concrete failure modes and system requirements."),
    ("novelty", "Explains what differentiates the proposed approach from baseline systems."),
    ("methodology", "Specifies concrete pipeline stages, algorithms, and design choices."),
    ("design", "Specifies concrete pipeline stages, architecture, and implementation details."),
    ("architecture", "Specifies system components, data flows, and interfaces."),
    ("requirement", "States mandatory functional and non-functional system specifications."),
    ("validation", "Describes automated verification rules and error-checking behaviour."),
    ("result", "Reports observed system outcomes, measurements, and current scope limits."),
    ("discussion", "Interprets findings, trade-offs, and boundary conditions."),
    ("limitation", "States explicit constraints, failure cases, and non-goals."),
    ("conclusion", "Synthesizes core takeaways and grounded future scope."),
    ("future", "Outlines concrete next steps grounded in reported limitations."),
]


def _sha256(text: str) -> str:
    return hashlib.sha256(f"{_CONTEXT_EXTRACTOR_VERSION}|{text}".encode("utf-8")).hexdigest()[:20]


class ContextCache:
    """Disk-backed context summary cache keyed by source content hash."""

    def __init__(self, cache_dir: str | Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self._path = Path(cache_dir) / "context_cache.json"
        self._data: dict[str, str] = {}
        if enabled and self._path.exists():
            try:
                self._data = json.loads(self._path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        self._data[key] = value
        if self.enabled:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._path.write_text(
                    json.dumps(self._data, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception:
                pass


def _infer_section_purpose(section_title: str, section_blocks: list[DocumentBlock]) -> str:
    low = section_title.lower()
    hint = next((desc for key, desc in _SECTION_PURPOSE_HINTS if key in low), "Technical explanation.")
    if not section_blocks:
        return hint
    first_sent = (split_sentences(section_blocks[0].text) or [section_blocks[0].text])[0]
    first_short = " ".join(first_sent.split()[:24])
    return f"{hint} Lead point: {first_short}"


def _extract_abbreviations(blocks: list[DocumentBlock]) -> dict[str, str]:
    defined: dict[str, str] = {}
    for b in blocks:
        if not b.text:
            continue
        for full_form, abbr in _ABBR_DEF_RE.findall(b.text):
            if abbr not in defined:
                defined[abbr] = full_form.strip()
    return defined


def _extract_document_glossary(blocks: list[DocumentBlock]) -> dict[str, str]:
    glossary: dict[str, str] = {}
    for b in blocks:
        if not b.should_humanise:
            continue
        masked = mask_protected_spans(b.text)
        for lit, span in masked.entities.items():
            if span.level == "semantic" and span.category in ("software_library", "abbreviation", "glossary"):
                glossary.setdefault(lit, span.category)
    return glossary


def _summarize_paragraph_extractive(text: str, *, take: str = "last") -> str:
    sents = split_sentences(text)
    if not sents:
        return ""
    chosen = sents[-1] if take == "last" else sents[0]
    words = chosen.split()
    return " ".join(words[:28]) + ("..." if len(words) > 28 else "")


def _build_document_summary(
    model: DocumentModel,
    config: HumaniserConfig,
    cache: ContextCache,
    llm: LLMProvider | None = None,
) -> str:
    """Build compact (~80-word) L6 document summary. Extractive (0 API calls) by default."""
    targets = model.target_blocks
    headings = [b.text for b in model.blocks if b.block_type == "heading" and b.text][:10]
    source_sig = _sha256("||".join(headings) + "||" + "||".join(b.text[:160] for b in targets[:3]))
    cache_key = f"doc_sum:{'llm' if config.enable_llm_summaries else 'ext'}:{source_sig}"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    # Extractive L6 summary (zero API calls)
    lead_bits: list[str] = []
    if targets:
        abs_sents = split_sentences(targets[0].text)
        if abs_sents:
            lead_bits.append(abs_sents[0])
    if len(targets) > 1:
        s2 = split_sentences(targets[1].text)
        if s2:
            lead_bits.append(s2[0])
    sec_outline = "; ".join(headings[:7])
    extractive = f"{' '.join(lead_bits)} Sections: {sec_outline}".strip()
    extractive = " ".join(extractive.split()[:85])

    if config.enable_llm_summaries and llm is not None and llm.available:
        llm_sum = llm.generate(
            "Summarize this technical report context in under 65 plain factual words. Do not invent facts.",
            extractive,
            temperature=0.1,
            max_tokens=140,
            cache_salt="l6_doc_summary",
        )
        if llm_sum:
            cache.set(cache_key, llm_sum)
            return llm_sum

    cache.set(cache_key, extractive)
    return extractive


def build_context_packs(
    model: DocumentModel,
    config: HumaniserConfig,
    *,
    llm: LLMProvider | None = None,
) -> dict[str, ContextPack]:
    """Build cached L4–L6 ContextPacks for every target paragraph from original source content."""
    cache = ContextCache(config.cache_dir, enabled=config.enable_disk_cache)
    targets = model.target_blocks
    if not targets:
        return {}

    doc_summary = _build_document_summary(model, config, cache, llm=llm)
    defined_abbrs = dict(model.metadata.get("abbreviations", {}))
    for abbr, full in _extract_abbreviations(model.blocks).items():
        defined_abbrs.setdefault(abbr, full)
    glossary = _extract_document_glossary(model.blocks)

    # Group target blocks by section for L5 section summaries
    by_section: dict[str, list[DocumentBlock]] = {}
    for b in targets:
        by_section.setdefault(b.section_title or "Body", []).append(b)

    section_purposes: dict[str, str] = {}
    for sec_title, sec_blocks in by_section.items():
        sec_hash = _sha256(sec_title + "||" + "||".join(b.text for b in sec_blocks))
        sec_key = f"sec_sum:{'llm' if config.enable_llm_summaries else 'ext'}:{sec_hash}"
        cached = cache.get(sec_key)
        if cached is not None:
            section_purposes[sec_title] = cached
            continue
        purpose = _infer_section_purpose(sec_title, sec_blocks)
        if config.enable_llm_summaries and llm is not None and llm.available:
            snippet = " ".join(b.text[:200] for b in sec_blocks[:3])
            llm_sec = llm.generate(
                "State the purpose of this report section in one crisp sentence (under 25 words).",
                f"Section: {sec_title}\nExcerpt: {snippet}",
                temperature=0.1,
                max_tokens=80,
                cache_salt=f"l5_{sec_hash}",
            )
            if llm_sec:
                purpose = llm_sec
        cache.set(sec_key, purpose)
        section_purposes[sec_title] = purpose

    packs: dict[str, ContextPack] = {}
    for idx, blk in enumerate(targets):
        prev_blk = targets[idx - 1] if idx > 0 else None
        next_blk = targets[idx + 1] if idx + 1 < len(targets) else None

        prev_sum = (
            f"[{prev_blk.section_title or 'Prev'}] {_summarize_paragraph_extractive(prev_blk.text, take='last')}"
            if prev_blk is not None
            else ""
        )
        next_sum = (
            f"[{next_blk.section_title or 'Next'}] {_summarize_paragraph_extractive(next_blk.text, take='first')}"
            if next_blk is not None
            else ""
        )
        sec_title = blk.section_title or "Body"
        sec_purpose = section_purposes.get(sec_title, "Technical explanation.")

        pack_hash = _sha256(
            f"{blk.text}|{sec_title}|{sec_purpose}|{prev_sum}|{next_sum}|{doc_summary}"
        )
        packs[blk.block_id] = ContextPack(
            block_id=blk.block_id,
            section_title=sec_title,
            section_purpose=sec_purpose,
            prev_summary=prev_sum,
            next_summary=next_sum,
            doc_summary=doc_summary,
            glossary=glossary,
            defined_abbreviations=defined_abbrs,
            pack_hash=pack_hash,
        )

    return packs
