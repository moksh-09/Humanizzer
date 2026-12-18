"""Section 4 — Contextual 2-3 Sentence-Group Reconstruction Engine for V6.1.

Partitions multi-sentence paragraphs into semantically cohesive 2-3 sentence groups using
L1-L6 context and semantic-graph edges, reconstructs each group as a combined semantic unit
(supporting splits, merges, flexible sentence counts, varied openings/lengths, and clause
reorganization), stitches the paragraph back together, and hands the COMPLETE paragraph
to holistic validation and editorial evaluation (never evaluating sentences in isolation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.linguistic.multilevel import DocumentLinguisticProfile, MultilevelAnalysis
from humaniser.llm.provider import LLMProvider, QuotaExhaustedError
from humaniser.protect.masker import mask_protected_spans, restore_protected_spans
from humaniser.protect.unicode_norm import normalize_llm_typography_artifacts
from humaniser.segment.splitter import split_sentences, word_count
from humaniser.structure.models import ContextPack, SemanticGraph
from humaniser.training.dataset_pipeline import V61_MLX_SYSTEM_PROMPT

_CONTENT_WORD_RE = re.compile(r"[a-zA-Z]{4,}")


@dataclass
class SentenceGroup:
    """Cohesive 2-3 sentence semantic unit inside a paragraph."""

    group_index: int
    sentence_indices: list[int]
    sentences: list[str]
    text: str
    prev_sentence: str = ""
    next_sentence: str = ""
    propositions: list[str] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    directed_claims: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_index": self.group_index,
            "sentence_indices": self.sentence_indices,
            "sentence_count": len(self.sentences),
            "word_count": word_count(self.text),
            "proposition_count": len(self.propositions),
            "relation_count": len(self.relations),
        }


def _sent_cohesion(s1: str, s2: str, linked_pairs: set[tuple[int, int]], i: int, j: int) -> float:
    score = 0.6 if ((i, j) in linked_pairs or (j, i) in linked_pairs) else 0.0
    w1 = {w.lower() for w in _CONTENT_WORD_RE.findall(s1)}
    w2 = {w.lower() for w in _CONTENT_WORD_RE.findall(s2)}
    if w1 and w2:
        score += len(w1 & w2) / max(min(len(w1), len(w2)), 1)
    return score


def partition_sentence_groups(
    sentences: list[str],
    orig_graph: SemanticGraph,
) -> list[SentenceGroup]:
    """Partition sentences into cohesive 2-3 sentence semantic units (never leaving 1-sentence tails for >=4 sents)."""
    n = len(sentences)
    if n == 0:
        return []
    if n <= 3:
        spans = [list(range(n))]
    else:
        # Map proposition IDs to source sentence indices to keep semantically linked sentences together
        prop_to_sent = {
            pid: (p.source_sentence_ids[0] if p.source_sentence_ids else 0)
            for pid, p in orig_graph.propositions.items()
        }
        linked_pairs: set[tuple[int, int]] = set()
        for rel in orig_graph.relations:
            si = prop_to_sent.get(rel.src_id)
            di = prop_to_sent.get(rel.dst_id)
            if si is not None and di is not None and si != di:
                linked_pairs.add((min(si, di), max(si, di)))

        spans = []
        i = 0
        while i < n:
            rem = n - i
            if rem <= 3:
                spans.append(list(range(i, n)))
                break
            if rem == 4:
                # 4 sentences -> balanced 2 + 2 (never 3 + 1!)
                spans.append([i, i + 1])
                spans.append([i + 2, i + 3])
                break
            if rem == 5:
                # Choose 2+3 vs 3+2 based on stronger internal cohesion across boundary (i+1, i+2) vs (i+2, i+3)
                c_join_third = _sent_cohesion(sentences[i + 1], sentences[i + 2], linked_pairs, i + 1, i + 2)
                c_tail_pair = _sent_cohesion(sentences[i + 2], sentences[i + 3], linked_pairs, i + 2, i + 3)
                if c_join_third >= c_tail_pair:
                    spans.append([i, i + 1, i + 2])
                    spans.append([i + 3, i + 4])
                else:
                    spans.append([i, i + 1])
                    spans.append([i + 2, i + 3, i + 4])
                break
            # rem >= 6: pick group size 2 or 3 based on cohesion between s[i+1] and s[i+2]
            c_23 = _sent_cohesion(sentences[i + 1], sentences[i + 2], linked_pairs, i + 1, i + 2)
            c_34 = _sent_cohesion(sentences[i + 2], sentences[i + 3], linked_pairs, i + 2, i + 3)
            take = 3 if (c_23 >= c_34 and (rem - 3) >= 2) else 2
            spans.append(list(range(i, i + take)))
            i += take

    groups: list[SentenceGroup] = []
    for g_idx, idxs in enumerate(spans):
        idx_set = set(idxs)
        g_sents = [sentences[k] for k in idxs]
        g_props = [
            f"{p.prop_id} [{p.modality}{'|' + ','.join(p.scope_operators) if p.scope_operators else ''}]: {p.text}"
            for p in orig_graph.propositions.values()
            if any(sid in idx_set for sid in (p.source_sentence_ids or [0]))
        ]
        prop_ids_in_group = {
            pid
            for pid, p in orig_graph.propositions.items()
            if any(sid in idx_set for sid in (p.source_sentence_ids or [0]))
        }
        g_rels = [
            f"{r.src_id} --({r.rel_type}: {r.cue_text})--> {r.dst_id}"
            for r in orig_graph.relations
            if r.status == "resolved" and (r.src_id in prop_ids_in_group or r.dst_id in prop_ids_in_group)
        ]
        g_dcs = [
            f"[{dc.rel_type}] '{dc.source_span[:50]}' --({dc.cue_text})--> '{dc.target_span[:50]}'"
            for dc in orig_graph.directed_claims
            if dc.source_sentence_id in idx_set
        ]
        prev_s = sentences[idxs[0] - 1] if idxs[0] > 0 else ""
        next_s = sentences[idxs[-1] + 1] if idxs[-1] + 1 < n else ""
        groups.append(
            SentenceGroup(
                group_index=g_idx,
                sentence_indices=idxs,
                sentences=g_sents,
                text=" ".join(g_sents),
                prev_sentence=prev_s,
                next_sentence=next_s,
                propositions=g_props,
                relations=g_rels,
                directed_claims=g_dcs,
            )
        )
    return groups


def build_sentence_group_prompt(
    group: SentenceGroup,
    masked_group_text: str,
    placeholder_keys: list[str],
    context_pack: ContextPack,
    analysis: MultilevelAnalysis,
    config: HumaniserConfig,
    *,
    is_mlx_finetuned: bool = False,
    comprehensive_paraphrase: bool = False,
    doc_profile: DocumentLinguisticProfile | None = None,
) -> tuple[str, str]:
    """Build prompt for reconstructing a 2-3 sentence semantic group as one combined unit."""
    n_s = len(group.sentences)
    placeholder_note = (
        f"Preserve protected tokens verbatim: {', '.join(placeholder_keys[:20])}."
        if placeholder_keys
        else "Preserve every technical name, acronym, citation, number, and unit verbatim."
    )

    if is_mlx_finetuned:
        # Matches the exact prompt distribution our MLX QLoRA adapter was fine-tuned on!
        objective = (
            "comprehensive_contextual_paraphrase_and_reconstruction"
            if comprehensive_paraphrase
            else "contextual_multi_sentence_reconstruction"
        )
        ctx_bits = [f"SECTION: {context_pack.section_title} ({context_pack.section_purpose})"]
        if group.prev_sentence:
            ctx_bits.append(f"PRECEDING SENTENCE (continuity only — do NOT repeat): {group.prev_sentence[:220]}")
        if group.next_sentence:
            ctx_bits.append(f"FOLLOWING SENTENCE (continuity only — do NOT repeat): {group.next_sentence[:220]}")
        if placeholder_keys:
            ctx_bits.append(f"PROTECTED TOKENS TO KEEP EXACTLY: {', '.join(placeholder_keys[:20])}")
        if analysis.preserved_qualifiers:
            ctx_bits.append(f"HEDGES/QUALIFIERS TO KEEP: {', '.join(analysis.preserved_qualifiers[:10])}")

        user = (
            f"DOMAIN: {config.domain}\n"
            f"EDIT OBJECTIVE: {objective} (contextual {n_s}-sentence group; vary sentence openings and "
            "word counts naturally across sentences, restructure introductory/dependent clauses, "
            "split dense sentences or merge choppy short ones freely, simplify inflated phrasing, "
            "and preserve 100% of facts, numbers, citations, negations, and causal/sequence order)\n"
            + "\n".join(ctx_bits)
            + f"\n\nSOURCE TEXT:\n{masked_group_text}"
        )
        return V61_MLX_SYSTEM_PROMPT, user

    # Rich L1-L6 prompt for Gemini / Groq contextual sentence-group reconstruction
    comp_clause = (
        "COMPREHENSIVE PARAPHRASING MODE: Even if the source group has no grammar mistakes, "
        "produce a genuinely fresh, faithful, natural reconstruction with varied sentence openings "
        "(especially at the start of the paragraph/group), varied sentence lengths (mix concise direct "
        "clauses with well-structured explanatory sentences), and clear precise vocabulary."
        if comprehensive_paraphrase
        else "Reconstruct the group cleanly whenever structure, opening variety, clarity, or rhythm can improve."
    )
    system = (
        f"You are a senior {config.domain} linguistic reconstruction editor processing a cohesive "
        f"{n_s}-sentence contextual group as ONE combined semantic unit.\n"
        f"{comp_clause}\n\n"
        "RECONSTRUCTION CAPABILITIES:\n"
        "- Split overly dense sentences and merge closely related short sentences (flexible sentence count).\n"
        "- Vary sentence lengths naturally across the group and open sentences with context-grounded syntax "
        "(avoid monotonous subject-verb openings, bare 'This/It' openers, or template transitions).\n"
        "- Reorganize supporting explanations where logical progression improves.\n"
        "- Simplify inflated phrasing and redundant adverbs with clear, familiar, precise English.\n\n"
        "NON-NEGOTIABLE FACTUAL INVARIANTS:\n"
        "1. Preserve 100% of factual claims, numbers, units, citations, equations, and technical entities.\n"
        "2. Preserve EVERY causal direction, sequence order, condition, exception, negation, and limitation.\n"
        "3. Preserve epistemic modality and future-plan scope ('plan to', 'is intended to', 'would need to').\n"
        "4. Preserve authorial voice ('we'/'our' vs 3rd person).\n"
        f"5. {placeholder_note}\n"
        "6. Output ONLY the reconstructed sentences — zero commentary, zero markdown quotes."
    )

    parts = [
        f"DOCUMENT CONTEXT: {context_pack.doc_summary or '(standalone document)'}",
        f"SECTION: {context_pack.section_title} — Purpose: {context_pack.section_purpose}",
    ]
    if doc_profile and doc_profile.canonical_glossary:
        parts.append(f"CANONICAL GLOSSARY: {', '.join(doc_profile.canonical_glossary[:16])}")
    if group.prev_sentence:
        parts.append(f"PRECEDING SENTENCE (cohesion only — do NOT repeat):\n{group.prev_sentence}")
    if group.next_sentence:
        parts.append(f"FOLLOWING SENTENCE (cohesion only — do NOT repeat):\n{group.next_sentence}")
    if group.propositions:
        parts.append("ATOMIC PROPOSITIONS IN THIS GROUP:\n" + "\n".join(f"  - {p}" for p in group.propositions[:10]))
    if group.relations or group.directed_claims:
        parts.append(
            "LOGICAL & DIRECTIONAL RELATIONS TO PRESERVE:\n"
            + "\n".join(f"  - {x}" for x in (group.relations[:6] + group.directed_claims[:5]))
        )
    if analysis.preserved_qualifiers:
        parts.append(f"QUALIFIERS/HEDGES TO PRESERVE: {', '.join(analysis.preserved_qualifiers[:12])}")
    parts.append(f"SOURCE {n_s}-SENTENCE GROUP TO RECONSTRUCT:\n{masked_group_text}")
    return system, "\n\n".join(parts)


def _clean_group_output(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-z]*\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
        txt = txt[1:-1].strip()
    # Strip occasional accidental prefix like "Reconstructed text:" and tokenized space-before-punctuation
    txt = re.sub(r"^(?:reconstructed\s+(?:text|paragraph|group)|revised\s+(?:text|paragraph))\s*:\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*\n+\s*", " ", txt)
    txt = re.sub(r"\s+([,.;:!?])", r"\1", txt)
    return re.sub(r"\s+", " ", txt).strip()


def reconstruct_paragraph_by_groups(
    original_text: str,
    orig_graph: SemanticGraph,
    orig_analysis: MultilevelAnalysis,
    context_pack: ContextPack,
    config: HumaniserConfig,
    provider: LLMProvider,
    *,
    remaining_budget: int,
    temperature: float,
    cache_salt_prefix: str,
    comprehensive_paraphrase: bool = False,
    doc_profile: DocumentLinguisticProfile | None = None,
) -> tuple[str | None, list[dict[str, Any]], int, int]:
    """Reconstruct a paragraph via cohesive 2-3 sentence contextual groups and stitch into one complete paragraph.

    Returns (reconstructed_full_paragraph_or_None, group_traces, live_calls_used, logical_attempts).
    Caller MUST validate the returned complete paragraph holistically against `original_text`.
    """
    sents = split_sentences(original_text)
    groups = partition_sentence_groups(sents, orig_graph)
    if not groups:
        return None, [], 0, 0

    is_mlx = provider.name.startswith("mlx:")
    live_used = 0
    logical_attempts = 0
    reconstructed_parts: list[str] = []
    group_traces: list[dict[str, Any]] = []

    for grp in groups:
        if live_used >= remaining_budget:
            # Keep untouched remaining group if budget ran out mid-paragraph
            reconstructed_parts.append(grp.text)
            group_traces.append({**grp.to_dict(), "status": "budget_kept_original"})
            continue

        masked_g = mask_protected_spans(grp.text, glossary=config.glossary)
        sys_p, usr_p = build_sentence_group_prompt(
            grp,
            masked_g.masked,
            sorted(masked_g.mapping.keys()),
            context_pack,
            orig_analysis,
            config,
            is_mlx_finetuned=is_mlx,
            comprehensive_paraphrase=comprehensive_paraphrase,
            doc_profile=doc_profile,
        )
        before_sess = provider.quota.calls_made_session if provider.quota is not None else 0
        try:
            raw = provider.generate(
                sys_p,
                usr_p,
                temperature=temperature,
                max_tokens=min(900, max(260, int(word_count(grp.text) * 3.2))),
                cache_salt=f"{cache_salt_prefix}_g{grp.group_index}_{context_pack.pack_hash}",
            )
        except QuotaExhaustedError:
            raise

        logical_attempts += 1
        if provider.quota is not None:
            if provider.quota.calls_made_session > before_sess:
                live_used += 1
        elif raw:
            live_used += 1

        if not raw:
            reconstructed_parts.append(grp.text)
            group_traces.append({**grp.to_dict(), "status": "empty_fallback_original"})
            continue

        cleaned = _clean_group_output(raw)
        restored, _ = restore_protected_spans(cleaned, masked_g)
        restored = normalize_llm_typography_artifacts(restored, grp.text)
        if not restored:
            reconstructed_parts.append(grp.text)
            group_traces.append({**grp.to_dict(), "status": "restore_fallback_original"})
            continue

        reconstructed_parts.append(restored)
        group_traces.append(
            {
                **grp.to_dict(),
                "status": "reconstructed",
                "output_sentence_count": len(split_sentences(restored)),
                "output_word_count": word_count(restored),
            }
        )

    stitched = re.sub(r"\s+", " ", " ".join(reconstructed_parts)).strip()
    if not stitched or stitched == re.sub(r"\s+", " ", original_text).strip():
        return None, group_traces, live_used, logical_attempts
    return stitched, group_traces, live_used, logical_attempts
