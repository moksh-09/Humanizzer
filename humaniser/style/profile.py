"""Author writing-style profile extraction from real user-written documents/paragraphs (v3)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from humaniser.config import HumaniserConfig
from humaniser.ingest.docx_reader import read_docx
from humaniser.segment.splitter import split_sentences, word_count

_FIRST_PERSON_PLURAL_RE = re.compile(r"\b(we|our|us)\b", re.IGNORECASE)
_CONNECTORS = [
    "however",
    "yet",
    "by contrast",
    "because",
    "while",
    "although",
    "so",
    "then",
    "instead",
    "for example",
    "in practice",
]


@dataclass
class StyleProfile:
    """Quantitative author-approved writing preferences + brief authentic sample excerpts."""

    name: str = "default_engineering"
    source: str = "builtin"
    provenance_warning: str = ""
    sample_count: int = 0
    mean_sentence_words: float = 17.5
    sentence_length_cv: float = 0.38
    semicolons_per_100w: float = 0.4
    parentheses_per_100w: float = 0.6
    dashes_per_100w: float = 0.3
    first_person_plural_rate: float = 0.25  # fraction of paragraphs using we/our
    preferred_connectors: list[str] = field(default_factory=lambda: ["while", "because", "by contrast", "yet"])
    sample_excerpts: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "StyleProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def to_prompt_guidance(self) -> str:
        """Render concise, positive author-style guidance for synthesis prompts."""
        if self.sample_count <= 0:
            # NoProfile default: NEVER inject a foreign voice ('we'/'our') or artificial length targets!
            return (
                "STYLE GUIDANCE (NoProfile — General Purpose Default):\n"
                "- Preserve the original paragraph's grammatical person and voice (do NOT convert third-person prose into 'we'/'our').\n"
                "- Keep prose plain, direct, concise, and faithful to the document's domain.\n"
                "- Fix only concrete clarity, redundancy, or flow issues; do NOT chop clean sentences solely to change rhythm."
            )

        voice = (
            "first-person plural ('we', 'our') where describing what the team built or tested"
            if self.first_person_plural_rate >= 0.25
            else "direct, active technical voice"
        )
        excerpts_block = ""
        if self.sample_excerpts:
            joined = "\n".join(f'  - "{ex}"' for ex in self.sample_excerpts[:2])
            excerpts_block = f"\nAUTHOR VOICE EXAMPLES (match this clarity and cadence, do not copy facts):\n{joined}"

        return (
            f"AUTHOR STYLE PREFERENCES ({self.name}):\n"
            f"- Aim for average sentence length near {self.mean_sentence_words:.0f} words with natural variation "
            f"(CV ~ {max(0.32, self.sentence_length_cv):.2f}).\n"
            f"- Voice: {voice}.\n"
            f"- Preferred natural transitions: {', '.join(self.preferred_connectors[:5]) or 'because, while, yet'}.\n"
            f"- Keep prose plain, direct, and concise."
            f"{excerpts_block}"
        )


def extract_style_profile_from_paragraphs(
    paragraphs: list[str],
    *,
    name: str = "author_profile",
    source: str = "paragraphs",
) -> StyleProfile:
    """Compute author writing preferences from a list of genuine human-written paragraphs."""
    clean_paras = [p.strip() for p in paragraphs if len(p.strip().split()) >= 15]
    if not clean_paras:
        return StyleProfile(name=name, source=source)

    all_lengths: list[int] = []
    total_words = 0
    semicolons = 0
    parens = 0
    dashes = 0
    we_paras = 0
    conn_counts: Counter[str] = Counter()

    for para in clean_paras:
        sents = split_sentences(para)
        for s in sents:
            wc = word_count(s)
            if wc > 0:
                all_lengths.append(wc)
        pw = word_count(para)
        total_words += pw
        semicolons += para.count(";")
        parens += para.count("(")
        dashes += para.count("—") + para.count("–") + para.count(" - ")
        if _FIRST_PERSON_PLURAL_RE.search(para):
            we_paras += 1
        low = para.lower()
        for c in _CONNECTORS:
            if re.search(rf"\b{re.escape(c)}\b", low):
                conn_counts[c] += 1

    mean_len = sum(all_lengths) / len(all_lengths) if all_lengths else 17.5
    var = sum((x - mean_len) ** 2 for x in all_lengths) / len(all_lengths) if len(all_lengths) > 1 else 0.0
    cv = math.sqrt(var) / mean_len if mean_len > 0 else 0.35
    scale = 100.0 / max(total_words, 1)

    # Pick 2 concise, representative excerpts (35–90 words)
    ranked_excerpts = sorted(
        clean_paras,
        key=lambda p: abs(len(p.split()) - 55),
    )[:2]

    return StyleProfile(
        name=name,
        source=source,
        sample_count=len(clean_paras),
        mean_sentence_words=round(mean_len, 1),
        sentence_length_cv=round(cv, 3),
        semicolons_per_100w=round(semicolons * scale, 2),
        parentheses_per_100w=round(parens * scale, 2),
        dashes_per_100w=round(dashes * scale, 2),
        first_person_plural_rate=round(we_paras / len(clean_paras), 2),
        preferred_connectors=[c for c, _ in conn_counts.most_common(5)] or ["while", "because", "yet"],
        sample_excerpts=ranked_excerpts,
    )


def extract_style_profile_from_docx(
    docx_path: str | Path,
    *,
    name: str | None = None,
) -> StyleProfile:
    """Extract an author style profile from body paragraphs of a reference DOCX document."""
    p = Path(docx_path)
    cfg = HumaniserConfig(min_paragraph_words=18)
    model = read_docx(p, cfg)
    body_paras = [b.text for b in model.target_blocks]
    prof = extract_style_profile_from_paragraphs(
        body_paras,
        name=name or p.stem,
        source=str(p),
    )
    if any(k in p.name.lower() for k in ("humanised", "humanized", "revised")):
        prof.provenance_warning = (
            f"Profile source '{p.name}' appears to be a previously edited document rather than raw pre-AI prose; "
            "treat metrics as soft preferences."
        )
    return prof


def extract_style_profile_from_pdf(
    pdf_path: str | Path,
    *,
    name: str | None = None,
    max_paragraphs: int = 40,
) -> StyleProfile:
    """Extract an author style profile from substantial prose paragraphs of a reference PDF."""
    import pymupdf

    p = Path(pdf_path)
    doc = pymupdf.open(str(p))
    paras: list[str] = []
    for page in doc:
        for blk in page.get_text("blocks"):
            txt = " ".join(str(blk[4]).split())
            # Skip TOC leader lines, captions, and short headers
            if len(txt.split()) < 30 or "...." in txt or ". . ." in txt:
                continue
            if txt.lower().startswith(("table ", "figure ", "list of ", "references")):
                continue
            paras.append(txt)
            if len(paras) >= max_paragraphs:
                break
        if len(paras) >= max_paragraphs:
            break
    doc.close()
    return extract_style_profile_from_paragraphs(
        paras,
        name=name or p.stem,
        source=str(p),
    )
