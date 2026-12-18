# Phase 1 — Linguistic & Empirical Research Study: ChatGPT, Claude, and Gemini

**Scope:** Exclusively examines **ChatGPT (OpenAI)**, **Claude (Anthropic)**, and **Gemini (Google)** against authentic pre-2022 human academic and technical writing.  
**Scientific Guardrail:** Statistical authorship analysis is strictly separated from V6's editorial objective. V6 uses these findings to identify real, general-purpose prose weaknesses (cliché bloat, clause monotony, flat rhythm, repetitive transitions, nominalization) — **never** to build generator-specific evasion heuristics or rank candidates by detector probabilities or perplexity maximization.

---

## 1. Established Peer-Reviewed & Corpus Findings vs. Assumptions

| Dimension | Established Research Evidence | Caveats / Unverified Assumptions (Do NOT Overclaim) |
| :--- | :--- | :--- |
| **Population-level vocabulary shift** | Liang et al. (*Monitoring AI-Modified Content at Scale*, ICML 2024, `arXiv:2403.07183`; *Mapping the Increasing Use of LLMs in Scientific Papers*, `arXiv:2404.01268`, *Nature Human Behaviour* 2025) analyzed nearly 1M preprints/papers (`arXiv`, `bioRxiv`, Nature portfolio) and peer reviews (`ICLR`, `NeurIPS`, `EMNLP`, `CoRL`), documenting population-level lexical shifts (`6.5%–16.9%` of AI peer reviews; up to `17.5%–22%` of CS papers vs `6.3%–9%` in Math/Nature). | Word-frequency estimators work at **corpus scale** (thousands of papers), NOT as reliable single-paragraph authorship proofs; individual human writers legitimately use formal vocabulary too. |
| **Lexical vs. syntactic complexity paradox** | Post-2023 corpus studies of academic preprints and essays consistently observe **higher surface lexical complexity** paired with **lower syntactic complexity / variance** (LLMs favor high-probability coordinate structures, shallow subordination, and safe medium-length sentences around `15–25` words). | Prompting, few-shot examples, and newer model generations (`2024–2026`) significantly reduce naive buzzwords (*delve*, *testament*), as confirmed in our own local `doc4` measurement (`0.0` clichés/1k words!). |
| **Discourse markers & cohesion** | LLMs exhibit "transition-word bloat" and explicit meta-framing (*Furthermore*, *Moreover*, *It is important to note*, *In conclusion*, *Crucially*), whereas expert human technical writing uses implicit conceptual cohesion and restrained logical connectors. | Explicit transitions are not inherently bad — removing necessary logical links (`however`, `because`, `therefore`) harms readability. V6 must repair *redundant* or *semantically mismatched* connectors (`Although ... also`, non-causal `so`). |
| **Perplexity & evaluator-model dependence** | Perplexity (`PPL`) measures token predictability **strictly relative to a specific evaluating language model** (tokenizer, training distribution, and family). Recent `arXiv` 2024–2025 work highlights strong **model dependence and self-enhancement bias** (a GPT-family model assigns lower perplexity / higher fluency to GPT-family cadence than to Claude or Gemini, and vice versa). | **Perplexity maximization is harmful as an editing objective:** blindly swapping common technical verbs for rare synonyms raises PPL while degrading precision, clarity, and factual fidelity. In V6, local LM perplexity / surprisal is computed **only as an informational research diagnostic**, never as a selection weight. |
| **Human–LLM coevolution** | 2025 `arXiv` literature (*Human-LLM Coevolution in Academic Writing*) shows that hybrid human-edited + LLM-assisted drafts blur single-feature separation, making single-metric statistical rules brittle across model versions and domains. | Any editing engine tuned to one model version's lexical quirks becomes obsolete on the next checkpoint; V6 targets **universal editorial quality** instead. |

---

## 2. Comparative Linguistic Profiles: ChatGPT vs. Claude vs. Gemini

| Linguistic Feature | ChatGPT (OpenAI) | Claude (Anthropic) | Gemini (Google) |
| :--- | :--- | :--- | :--- |
| **Sentence construction & openings** | Strong preference for balanced medium-length clauses, parallel 3-item lists, gerund/participial openers, and summary punchlines. | Higher syntactic variety and natural clause rhythm; adapts more closely to prompt tone and handles multi-paragraph narrative coherence cleanly. | Formal, systematic, connector-heavy multi-clause explanations; structured encyclopedic cadence with frequent list/framework patterns. |
| **Vocabulary distribution** | Elevated surface lexical diversity (`MATTR` high) concentrated in predictable high-probability formal clusters; earlier versions overused evaluative adjectives (*crucial*, *robust*, *pivotal*). | Restrained, nuanced register; lower rate of dramatic/promotional transitions; maintains consistent technical voice across long passages. | Dense abstract nouns, nominalizations, and formal domain terminology; occasionally dry or overly compressed. |
| **Paragraph organization** | Uniform paragraph blocks with explicit topic-sentence -> supporting-triad -> concluding-restatement template. | Analytical flow with smoother implicit transitions between paragraphs; less rigid boilerplate closing sentences. | Rigidly structured exposition; clear hierarchy but can stack multiple subordinate clauses inside a single dense sentence. |
| **Recurring editorial weaknesses V6 should address** | Sentence-length uniformity (low CV), parallel triad overuse, boilerplate framing, mild wordiness/filler. | Occasional over-hedging or discursive length when conciseness is needed. | Clause overload (`30–40w` dense multi-clause sentences), nominalization density, occasional voice drift (`Our` -> `The`) or intent compression (`intended to` -> present indicative). |

---

## 3. Empirical Controlled Baseline on Local Project Corpora

Measured directly in this workspace (`humaniser/segment/splitter.py` + `MATTR-50` moving-average type-token ratio, window=50 words, length-invariant):

| Corpus / Provenance | Paragraphs | Sentences | Words | Mean Sent Len | SD Sent Len | Length CV | MATTR-50 | Opener Div | Clichés / 1k w |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human: NASA SEL (Historical Technical)** | `27` | `127` | `1,875` | `14.6` | `7.9` | **`0.54`** | `0.779` | `1.00` | `0.0` |
| **Human: Springer Research (Academic)** | `18` | `83` | `1,594` | `20.2` | `8.9` | **`0.44`** | `0.754` | `0.98` | `1.9` |
| **Mixed: MIT Human + 27% ChatGPT** | `43` | `134` | `2,041` | `15.5` | `7.9` | `0.51` | `0.804` | `0.99` | `1.0` |
| **AI: ChatGPT Dec-2026 (`doc4` Technical)** | `17` | `76` | `1,262` | `16.8` | **`5.3`** | **`0.32`** | **`0.821`** | `0.99` | `0.0` |

**Empirical takeaway matching literature:** Even on modern ChatGPT output (`doc4`) that contains **`0.0` clichés/1k words**, the classic signature remains starkly visible: **higher surface lexical diversity (`MATTR-50 = 0.821` vs `0.754–0.779` human)** combined with **compressed sentence-length variance (`SD = 5.3`, `CV = 0.32` vs `0.44–0.54` human)**!

---

## 4. Direct Editorial Design Implications for V6
1. **Structural reconstruction over lexical spinning:** Split clause-overloaded sentences (`>= 30–35` words or `>= 3` subordinate clauses), merge choppy adjacent fragments where ideas belong together, and allow flexible sentence counts per paragraph.
2. **Repair real discourse & register defects:** Detect semantically mismatched connectives (`Although ... also`, spurious causal `so`), repeated subordinators (`While ... while ...`), bare demonstrative openers (`This gives...`), nominalizations, and colloquial academic phrases.
3. **Preserve meaning and hedging:** Keep factual safeguards, epistemic modality, and coordinated future-plan scope authoritative.
4. **Separate diagnostics from ranking:** Report local reference-model perplexity / lexical predictability only as an informational metric in side-by-side reports — **never** maximize perplexity or select candidates on detector signals.
