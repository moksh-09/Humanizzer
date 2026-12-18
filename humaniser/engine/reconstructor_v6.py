"""Phase 5 — V6 Structural Reconstruction Prompts & Editorial Approach Definitions.

Implements five independent editorial approaches:
  A. structural_reconstruction      — flexible sentence counts, split/merge, logical reorganization, opening variety
  B. plain_language_simplification  — clear familiar technical phrasing, unpack nominalizations, strip filler
  C. technical_precision            — domain precision, repair mismatched connectives/register, strict hedging/plans
  D. sentence_paragraph_coherence   — explicit noun-headed bridges, topic progression, cross-paragraph continuity
  E. comprehensive_editorial        — holistic reconstruction synthesizing L1-L6 diagnostics after atomic checks

Also builds structured cross-model critique prompts (Phase 6: Gemini critiques Groq & Groq critiques Gemini).
"""

from __future__ import annotations

from humaniser.config import HumaniserConfig
from humaniser.linguistic.multilevel import DocumentLinguisticProfile, MultilevelAnalysis
from humaniser.protect.masker import MaskedText
from humaniser.structure.models import ContextPack, SemanticGraph

V6_APPROACHES: dict[str, tuple[str, str]] = {
    "structural_reconstruction": (
        "Approach A — Structural Reconstruction",
        "Reconstruct sentence and paragraph architecture for maximum readability and natural technical flow. "
        "You MAY change the total number of sentences (split multi-idea long sentences; merge choppy closely related short sentences). "
        "Use short, direct sentences for crisp assertions and longer structured sentences for nuanced explanations. "
        "Reorganize supporting clauses if doing so clarifies logical progression, and eliminate repetitive sentence openings.",
    ),
    "plain_language_simplification": (
        "Approach B — Plain-Language Simplification",
        "Replace unnecessarily complicated words, heavy nominalizations, redundant adverbs, and empty filler with clear, "
        "direct, familiar academic English while keeping every technical term, library name, symbol, and numerical value exact.",
    ),
    "technical_precision": (
        "Approach C — Technical Precision & Register",
        "Maximize technical accuracy, grammatical precision, and formal academic register. Fix colloquial wording, "
        "repair semantically mismatched connectives (e.g., 'Although ... also' or non-causal ', so '), and strictly preserve "
        "all hedging, uncertainty, limitations, conditions, future-work plans, and causal/sequence directions.",
    ),
    "sentence_paragraph_coherence": (
        "Approach D — Sentence & Paragraph Coherence",
        "Strengthen logical progression and cohesion across sentences and with neighbouring paragraphs. Replace ambiguous bare "
        "demonstrative openers ('This gives...', 'It allows...') with concrete noun-headed references ('This unified token format gives...'), "
        "remove redundant transitions, and smooth conceptual bridges.",
    ),
    "comprehensive_editorial": (
        "Approach E — Comprehensive Editorial Revision",
        "Apply full multilevel editing (words -> phrases -> clauses -> sentences -> paragraph flow), then reconstruct the paragraph "
        "as one seamless, authoritative technical unit. Change sentence counts freely wherever clarity improves, never invent claims, "
        "and keep the original author's perspective unless inconsistent.",
    ),
}


def build_v6_approach_prompt(
    approach_id: str,
    masked: MaskedText,
    analysis: MultilevelAnalysis,
    context_pack: ContextPack,
    orig_graph: SemanticGraph,
    config: HumaniserConfig,
    doc_profile: DocumentLinguisticProfile | None = None,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for one V6 editorial approach with full L1-L6 context."""
    title, approach_directive = V6_APPROACHES.get(
        approach_id, V6_APPROACHES["comprehensive_editorial"]
    )
    placeholder_keys = sorted(masked.mapping.keys())
    placeholder_note = (
        f"Every protected token ({', '.join(placeholder_keys[:24])}) MUST appear verbatim and uncorrupted."
        if placeholder_keys
        else "Preserve every technical name, acronym, citation, number, and unit exactly."
    )
    sc_rule = (
        "Flexible sentence count ENABLED: you may split multi-idea sentences or merge closely related short sentences "
        "so the final sentence count naturally matches the ideas, mixing concise direct sentences with richer explanatory ones."
        if analysis.plan.allow_sentence_count_change
        else "Keep sentence count near the original unless a clear split/merge measurably improves clarity."
    )
    comp_note = (
        "\n9. COMPREHENSIVE PARAPHRASE MODE: Produce a genuinely fresh, faithful reconstruction even if the original "
        "has zero grammar errors. Open the paragraph and sentences with varied, context-grounded structures "
        "(avoiding repetitive subject-verb starts and generic transitions) and vary sentence lengths naturally."
        if config.edit_mode == "comprehensive_paraphrase"
        else ""
    )

    system = (
        f"You are a senior technical editor performing {title} on a {config.domain} manuscript.\n"
        f"EDITORIAL DIRECTIVE:\n{approach_directive}\n\n"
        "NON-NEGOTIABLE FACTUAL & EDITORIAL INVARIANTS:\n"
        "1. Preserve 100% of factual claims, numbers, units, citations, equations, and technical terminology.\n"
        "2. Preserve EVERY causal direction ('A causes B'), sequence order ('A followed by B' / 'first A, then B'), "
        "condition ('if'/'only when'/'unless'), negation, exception, and limitation.\n"
        "3. Preserve epistemic modality and future-plan scope: NEVER convert 'is intended to', 'plan to ... and ...', "
        "'would need to', or 'proposed prototype' into implemented present-tense facts or 'must' mandates.\n"
        "4. Preserve authorial agency (keep 'we'/'our' when the author uses active first-person agency; never inject 'we' into 3rd-person text).\n"
        f"5. {placeholder_note}\n"
        f"6. {sc_rule}\n"
        "7. Avoid AI clichés ('delve', 'pivotal', 'robust', 'seamlessly', 'it is important to note') and avoid thesaurus-swapping standard verbs for rare words.\n"
        f"8. Output ONLY the reconstructed paragraph text — zero commentary, zero markdown quotes or bullet framing.{comp_note}"
    )

    prop_lines = [
        f"  - {p.prop_id} [{p.modality}{'|' + ','.join(p.scope_operators) if p.scope_operators else ''}]: {p.text}"
        for p in list(orig_graph.propositions.values())[:12]
    ]
    rel_lines = [
        f"  - {r.src_id} --({r.rel_type}: {r.cue_text})--> {r.dst_id}"
        for r in orig_graph.relations[:8]
        if r.status == "resolved"
    ]
    dc_lines = [
        f"  - [{dc.rel_type}] '{dc.source_span[:55]}' --({dc.cue_text})--> '{dc.target_span[:55]}'"
        for dc in orig_graph.directed_claims[:6]
    ]
    diag_lines = [f"  - {d}" for d in analysis.plan.editorial_diagnostics] or [
        "  - No critical surface errors; refine flow, precision, and conciseness only if genuinely better."
    ]
    glossary_line = (
        ", ".join(doc_profile.canonical_glossary[:18])
        if (doc_profile and doc_profile.canonical_glossary)
        else "(none)"
    )

    user_parts = [
        f"DOCUMENT CONTEXT: {context_pack.doc_summary or '(standalone document)'}",
        f"SECTION: {context_pack.section_title} — Purpose: {context_pack.section_purpose}",
        f"CANONICAL TERMINOLOGY GLOSSARY: {glossary_line}",
    ]
    if context_pack.prev_summary:
        user_parts.append(f"PREVIOUS PARAGRAPH (for cohesion only — do NOT repeat):\n{context_pack.prev_summary[:420]}")
    if context_pack.next_summary:
        user_parts.append(f"NEXT PARAGRAPH (for transition flow only — do NOT repeat):\n{context_pack.next_summary[:420]}")

    user_parts.extend(
        [
            "VERIFIED ATOMIC PROPOSITIONS TO PRESERVE:",
            "\n".join(prop_lines) if prop_lines else "  (preserve all original statements)",
        ]
    )
    if rel_lines or dc_lines:
        user_parts.append("LOGICAL & DIRECTIONAL RELATIONSHIPS TO PRESERVE:\n" + "\n".join(rel_lines + dc_lines))
    if analysis.preserved_qualifiers:
        user_parts.append(f"QUALIFIERS / HEDGES TO PRESERVE: {', '.join(analysis.preserved_qualifiers[:14])}")
    user_parts.append("IDENTIFIED L1-L6 EDITORIAL DIAGNOSTICS:\n" + "\n".join(diag_lines))
    user_parts.append(f"ORIGINAL PARAGRAPH TO RECONSTRUCT:\n{masked.masked}")

    return system, "\n\n".join(user_parts)


def build_v6_cross_critique_prompt(
    original_text: str,
    candidate_text: str,
    candidate_label: str,
    section_title: str,
    orig_graph: SemanticGraph,
    analysis_before: MultilevelAnalysis,
    analysis_after: MultilevelAnalysis,
    *,
    focus: str = "full",
) -> tuple[str, str]:
    """Build structured JSON cross-model critique prompt (supports Gemini technical/coherence & Groq grammar roles)."""
    focus_directive = {
        "technical_coherence": (
            "SPECIALIZED AUDIT ROLE — TECHNICAL ACCURACY & DISCOURSE COHERENCE: "
            "Focus strictly on factual/technical fidelity, causal/sequential direction, preserved qualifiers/limitations, "
            "terminology precision, logical flow across sentence groups, and cross-sentence cohesion."
        ),
        "grammar_syntax": (
            "SPECIALIZED AUDIT ROLE — GRAMMATICAL CONSTRUCTION, SYNTAX & CONCISENESS: "
            "Focus strictly on subject-verb agreement, articles, prepositions, tense consistency, connective semantics, "
            "clause boundaries, sentence-opening diversity, natural length rhythm, and removing unnecessary verbosity."
        ),
    }.get(
        focus,
        "Audit both factual/technical fidelity and grammatical/coherence quality against the original source.",
    )
    system = (
        "You are an independent peer-review editor auditing a proposed paragraph revision against its original source.\n"
        f"{focus_directive}\n"
        "Identify concrete defects ONLY — never invent issues where the revision is already accurate and clear.\n"
        "Respond with a SINGLE valid JSON object containing exactly these keys:\n"
        '  "factual_changes": [list of strings: any altered claims, reversed sequences, dropped limitations, or future-plans turned into implemented facts],\n'
        '  "omissions": [list of strings: any omitted original technical details, numbers, qualifiers, or citations],\n'
        '  "grammar_weaknesses": [list of strings: any remaining or newly introduced grammatical or connective errors],\n'
        '  "coherence_problems": [list of strings: any choppy splits, bare demonstrative openers, awkward transitions, or register lapses],\n'
        '  "actionable_fixes": [list of up to 4 concise revision instructions to produce a strictly better paragraph],\n'
        '  "verdict": "strong" | "needs_revision" | "factual_risk"\n'
        "Return ONLY valid JSON."
    )
    props = "\n".join(f"  - {p.prop_id} [{p.modality}]: {p.text}" for p in list(orig_graph.propositions.values())[:10])
    rem_diags = "\n".join(f"  - {d}" for d in analysis_after.plan.editorial_diagnostics[:6]) or "  (none detected locally)"
    user = (
        f"SECTION: {section_title}\n\n"
        f"ORIGINAL PARAGRAPH ({analysis_before.sentence_count} sentences, {analysis_before.word_count} words):\n{original_text}\n\n"
        f"ORIGINAL PROPOSITIONS:\n{props}\n\n"
        f"CANDIDATE REVISION ({candidate_label}; {analysis_after.sentence_count} sentences, {analysis_after.word_count} words):\n{candidate_text}\n\n"
        f"REMAINING LOCAL DIAGNOSTICS ON CANDIDATE:\n{rem_diags}\n\n"
        "Audit the candidate strictly against the original and return the JSON critique."
    )
    return system, user


def build_v6_critique_revision_prompt(
    masked: MaskedText,
    seed_candidate_masked: str,
    critique_points: list[str],
    validation_issues: list[str],
    analysis_before: MultilevelAnalysis,
    context_pack: ContextPack,
    orig_graph: SemanticGraph,
    config: HumaniserConfig,
) -> tuple[str, str]:
    """Build targeted revision prompt synthesizing cross-model critique + deterministic validation feedback."""
    placeholder_keys = sorted(masked.mapping.keys())
    system = (
        f"You are a senior {config.domain} manuscript editor producing a refined revision that resolves specific "
        "peer-critique and validation findings while preserving 100% of the ORIGINAL paragraph's factual meaning.\n"
        "RULES:\n"
        "1. Anchor every fact, number, citation, causal/sequence order, negation, limitation, and future-plan hedge to the ORIGINAL.\n"
        "2. Apply the listed peer-critique improvements and fix every remaining linguistic or factual issue.\n"
        f"3. Keep every protected token intact ({', '.join(placeholder_keys[:20]) if placeholder_keys else 'all technical entities'}).\n"
        "4. Flexible sentence counts are allowed where they genuinely improve clarity and rhythm.\n"
        "5. Output ONLY the revised paragraph text."
    )
    fb_lines = [f"  - [VALIDATION] {x}" for x in validation_issues[:4]] + [
        f"  - [CRITIQUE] {x}" for x in critique_points[:5]
    ]
    if not fb_lines:
        fb_lines = [f"  - {d}" for d in analysis_before.plan.editorial_diagnostics[:5]]
    user = (
        f"SECTION: {context_pack.section_title} ({context_pack.section_purpose})\n\n"
        f"ORIGINAL PARAGRAPH (AUTHORITATIVE FACTUAL SOURCE):\n{masked.masked}\n\n"
        f"PREVIOUS CANDIDATE DRAFT:\n{seed_candidate_masked}\n\n"
        f"ISSUES & CRITIQUE POINTS TO RESOLVE:\n" + "\n".join(fb_lines) + "\n\n"
        "Produce the improved, factually exact paragraph:"
    )
    return system, user
