"""Stage 4: Vary sentence lengths (burstiness) so neighboring sentences do not match in length."""

from __future__ import annotations

import math
import random
import re

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.segment.splitter import join_sentences, split_sentences, word_count
from humaniser.stages.common import (
    StageResult,
    capitalize_initial,
    ensure_terminal_punctuation,
    has_dangling_ending,
    lowercase_initial_if_safe,
    placeholder_prompt_rule,
    placeholders_preserved,
)

# Clean clause split points for deterministic sentence splitting
_SPLIT_PATTERNS = [
    re.compile(r"^(.{25,}?);\s+(.{15,})$"),
    re.compile(r"^(.{25,}?),\s+(?:and|but|yet|so)\s+(.{18,})$", re.IGNORECASE),
    re.compile(r"^(.{25,}?),\s+(?:while|whereas)\s+(.{18,})$", re.IGNORECASE),
    re.compile(r"^(.{25,}?)\s+[—–]\s+(.{15,})$"),
]


def length_cv(sentences: list[str]) -> float:
    """Coefficient of variation (std / mean) of sentence word counts."""
    if len(sentences) < 2:
        return 0.0
    lengths = [word_count(s) for s in sentences]
    mean = sum(lengths) / len(lengths)
    if mean == 0:
        return 0.0
    variance = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    return math.sqrt(variance) / mean


def adjacent_similar_ratio(sentences: list[str], min_diff: int = 4) -> float:
    """Fraction of adjacent sentence pairs within `min_diff - 1` words of each other."""
    if len(sentences) < 2:
        return 0.0
    lengths = [word_count(s) for s in sentences]
    similar = sum(
        1 for i in range(len(lengths) - 1) if abs(lengths[i] - lengths[i + 1]) < min_diff
    )
    return similar / (len(lengths) - 1)


def _rule_split_sentence(sentence: str) -> list[str] | None:
    """Split a long sentence at a natural clause boundary into two contrasting lengths."""
    for pat in _SPLIT_PATTERNS:
        m = pat.match(sentence.strip())
        if m:
            first = ensure_terminal_punctuation(capitalize_initial(m.group(1).strip()))
            second = ensure_terminal_punctuation(capitalize_initial(m.group(2).strip()))
            if word_count(first) >= 5 and word_count(second) >= 5:
                if abs(word_count(first) - word_count(second)) >= 3:
                    return [first, second]
    return None


def _rule_merge_sentences(s1: str, s2: str) -> str:
    """Merge two adjacent sentences smoothly with a semicolon."""
    left = s1.strip().rstrip(".!?")
    right = lowercase_initial_if_safe(s2.strip())
    return ensure_terminal_punctuation(f"{left}; {right}")


def _llm_adjust_length(
    sentence: str,
    target_mode: str,
    target_words_range: tuple[int, int],
    llm: LLMProvider,
    config: HumaniserConfig,
) -> list[str] | None:
    """Ask the LLM to split, condense, or elaborate a sentence to hit a target length."""
    if not llm.available:
        return None
    low, high = target_words_range
    if target_mode == "split":
        instruction = (
            "Split this sentence into TWO sentences of sharply different lengths: "
            "one longer sentence and one crisp, short academic sentence (6 to 10 words)."
        )
    elif target_mode == "shorten":
        instruction = (
            f"Condense this sentence into a crisp, direct academic sentence of roughly {low} to {high} words "
            "without dropping any core facts or placeholders."
        )
    else:
        instruction = (
            f"Expand this sentence slightly to roughly {low} to {high} words by clarifying its "
            "analytical implication or qualifying clause without inventing new facts or numbers."
        )

    system = (
        "You are an academic prose rhythm editor. Adjust sentence length as instructed.\n"
        "RULES:\n"
        f"- {instruction}\n"
        f"{placeholder_prompt_rule(sentence)}"
        "- Maintain formal academic tone with NO contractions.\n"
        "- Return ONLY the rewritten sentence(s), with no commentary."
    )
    user = f"Original sentence: {sentence}\nRewritten:"
    out = llm.generate(system, user, temperature=min(config.llm_temperature, 0.5), max_tokens=280)
    if not out:
        return None
    if not placeholders_preserved(sentence, out):
        return None
    parts = split_sentences(out)
    if not parts or any(has_dangling_ending(p) for p in parts):
        return None
    if target_mode == "split" and len(parts) == 2:
        return [ensure_terminal_punctuation(capitalize_initial(p)) for p in parts]
    if target_mode in ("shorten", "lengthen") and len(parts) == 1:
        wc = word_count(parts[0])
        # Verify the length actually moved in the desired direction
        orig_wc = word_count(sentence)
        if target_mode == "shorten" and wc <= orig_wc - 3 and wc >= 5:
            return [ensure_terminal_punctuation(capitalize_initial(parts[0]))]
        if target_mode == "lengthen" and wc >= orig_wc + 4:
            return [ensure_terminal_punctuation(capitalize_initial(parts[0]))]
    return None


def _llm_merge_sentences(
    s1: str,
    s2: str,
    llm: LLMProvider,
    config: HumaniserConfig,
) -> str | None:
    """Use the LLM to combine two similar-length sentences into one longer complex sentence."""
    if not llm.available:
        return None
    combined_orig = f"{s1} {s2}"
    system = (
        "You are an academic prose editor. Merge the two consecutive sentences into ONE "
        "well-structured complex academic sentence using subordination, a participial clause, "
        "or a semicolon.\n"
        "RULES:\n"
        f"{placeholder_prompt_rule(combined_orig)}"
        "- Keep formal academic tone with NO contractions.\n"
        "- Return ONLY the single merged sentence."
    )
    user = f"Sentence 1: {s1}\nSentence 2: {s2}\nMerged sentence:"
    out = llm.generate(system, user, temperature=min(config.llm_temperature, 0.5), max_tokens=300)
    if not out:
        return None
    if not placeholders_preserved(combined_orig, out) or has_dangling_ending(out):
        return None
    parts = split_sentences(out)
    if len(parts) != 1:
        return None
    return ensure_terminal_punctuation(capitalize_initial(parts[0]))


def run_length_variation_stage(
    text: str,
    config: HumaniserConfig,
    llm: LLMProvider,
    rng: random.Random,
) -> StageResult:
    """Stage 4: Break uniform sentence lengths to create human-like burstiness."""
    sentences = split_sentences(text)
    if len(sentences) < 2:
        return StageResult(
            stage_name="s4_length_variation",
            text=text,
            metrics={"length_cv": 0.0, "adjacent_similar_ratio": 0.0},
        )

    changes: list[str] = []
    min_diff = config.adjacent_word_diff_min

    # Pass 1: Resolve adjacent sentences with similar word counts
    i = 0
    max_ops = len(sentences) + 2
    ops = 0
    while i < len(sentences) - 1 and ops < max_ops:
        l1 = word_count(sentences[i])
        l2 = word_count(sentences[i + 1])

        if abs(l1 - l2) < min_diff:
            ops += 1
            # Strategy A: Split sentence i+1 if it is long enough
            if l2 >= 18:
                split_res = _rule_split_sentence(sentences[i + 1])
                if split_res is None:
                    split_res = _llm_adjust_length(
                        sentences[i + 1], "split", (6, 10), llm, config
                    )
                if split_res and len(split_res) == 2:
                    # Arrange so the first piece contrasts with l1
                    if abs(word_count(split_res[1]) - l1) > abs(word_count(split_res[0]) - l1):
                        # Only keep natural semantic order; accept if contrast improved
                        pass
                    sentences[i + 1 : i + 2] = split_res
                    changes.append(
                        f"s{i + 2}: split ({l2}w -> {word_count(split_res[0])}w + {word_count(split_res[1])}w)"
                    )
                    i += 2
                    continue

            # Strategy B: Merge two similar medium/short sentences if paragraph stays >= 2 sentences
            # AND merging doesn't accidentally create a new identical-length neighbor!
            if len(sentences) >= 3 and l1 <= 18 and l2 <= 18:
                projected_len = l1 + l2
                prev_len = word_count(sentences[i - 1]) if i > 0 else None
                next_len = word_count(sentences[i + 2]) if i + 2 < len(sentences) else None
                clashes_prev = prev_len is not None and abs(projected_len - prev_len) < min_diff
                clashes_next = next_len is not None and abs(projected_len - next_len) < min_diff
                if not (clashes_prev or clashes_next):
                    merged = _llm_merge_sentences(sentences[i], sentences[i + 1], llm, config)
                    if merged is None:
                        merged = _rule_merge_sentences(sentences[i], sentences[i + 1])
                    if placeholders_preserved(f"{sentences[i]} {sentences[i + 1]}", merged):
                        sentences[i : i + 2] = [merged]
                        changes.append(
                            f"s{i + 1}+s{i + 2}: merged ({l1}w+{l2}w -> {word_count(merged)}w)"
                        )
                        continue

            # Strategy C: Shorten or lengthen sentence i+1 via LLM to create >= 6w gap
            if l1 >= 15:
                short_res = _llm_adjust_length(
                    sentences[i + 1], "shorten", (6, max(8, l1 - 6)), llm, config
                )
                if short_res:
                    sentences[i + 1] = short_res[0]
                    changes.append(f"s{i + 2}: shortened ({l2}w -> {word_count(short_res[0])}w)")
                    i += 1
                    continue
            else:
                long_res = _llm_adjust_length(
                    sentences[i + 1], "lengthen", (l1 + 8, l1 + 14), llm, config
                )
                if long_res:
                    sentences[i + 1] = long_res[0]
                    changes.append(f"s{i + 2}: expanded ({l2}w -> {word_count(long_res[0])}w)")
                    i += 1
                    continue

        i += 1

    # Pass 2: If overall CV is still below threshold, create one strong short/long anchor
    if len(sentences) >= 3 and length_cv(sentences) < config.length_cv_min:
        lengths = [word_count(s) for s in sentences]
        longest_idx = max(range(len(sentences)), key=lambda idx: lengths[idx])
        if lengths[longest_idx] >= 18:
            split_res = _rule_split_sentence(sentences[longest_idx]) or _llm_adjust_length(
                sentences[longest_idx], "split", (6, 10), llm, config
            )
            if split_res and len(split_res) == 2:
                candidate_list = (
                    sentences[:longest_idx] + split_res + sentences[longest_idx + 1 :]
                )
                if length_cv(candidate_list) > length_cv(sentences):
                    sentences = candidate_list
                    changes.append(
                        f"s{longest_idx + 1}: burstiness split -> CV={length_cv(sentences):.2f}"
                    )

    final_text = join_sentences(sentences)
    return StageResult(
        stage_name="s4_length_variation",
        text=final_text,
        changes=changes,
        metrics={
            "length_cv": round(length_cv(sentences), 3),
            "adjacent_similar_ratio": round(adjacent_similar_ratio(sentences, min_diff), 3),
        },
    )
