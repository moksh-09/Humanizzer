# Document Humaniser v3: Implementation Plan

**Goal:** Original paragraphs get **replaced** (no more duplicates). The rewriting moves to **Gemini 3.5 Flash-Lite**. A **scoring table** with an **automatic loop** keeps measuring each paragraph and rewriting it until every score hits its target.

> [!IMPORTANT]
> **What to expect.** No tool can promise a 0% score on Copyleaks, Turnitin or GPTZero. Each one uses its own private classifier, and they keep retraining. The aim is a large, measurable drop. We measure progress with a local stand-in for those detectors, then you spot-check the results on the detector you actually face. The single biggest factor is **samples of your own writing** (see Phase 3). When an LLM rewrites text with no example of a human voice to copy, the result still reads as LLM text.

---

## 1. Why the v2 output scored 100% AI

| Cause | Effect |
|---|---|
| The rewrite was one pass from one small model (`gemma3:4b`) with a long list of rules | The output read like edited AI text, which is still AI text |
| **No metric measured how detectable the text was.** We checked meaning, sentence-length variation and rare words, but never what detectors actually look at: how predictable each word is, and whether that predictability stays flat | The quality checks could pass while the text stayed 100% detectable |
| Low temperature and one draft per paragraph | Word choices stayed at the most probable option each time, the main thing detectors pick up |
| The page-wide masking tokens made the model write stiffly around `[[P###]]` | Uniform, template-like sentences |
| `insert_after` was the default | Original and rewritten paragraphs sat side by side in the file, so detectors scanned the original AI text too |

---

## 2. Target architecture

```mermaid
flowchart TD
    A["Input DOCX"] --> B["Extract paragraphs, track sections"]
    B --> C["Mask tech terms, citations, numbers"]
    C --> D["Style profile from your writing samples"]
    D --> E["Gemini 3.5 Flash-Lite: 4 different drafts"]
    E --> F["Scoring table: score every draft and sentence"]
    F --> G{"All targets met?"}
    G -- "No (max 4 rounds)" --> H["Turn failed rows into rewrite instructions"]
    H --> I["Rewrite only the worst sentences, in context"]
    I --> F
    G -- Yes --> J["Pick the best draft, unmask"]
    J --> K["Replace the original paragraph in the DOCX"]
    K --> L["Output DOCX, backup of original, HTML report"]
```

---

## 3. Phases

### Phase 1: Replace mode as default (fixes the duplicates)
- In `config.py` and the `cli.py` flag, set `writeback_mode = "replace"` as the default.
- Fix `_replace_paragraph_text` in `docx_writer.py`:
  - also remove `w:hyperlink` and `w:fldSimple` children, not only runs, so no leftover text survives
  - keep the paragraph style, alignment, numbering and dominant font
  - drop the accent border and tint in replace mode
- **Safety:** never overwrite the input file. The output goes to `<name>_humanised.docx`, and the HTML report keeps the original-vs-new diff so you can still review changes.
- `insert_after` stays available as `--mode review`.

### Phase 2: Switch to Gemini 3.5 Flash-Lite
- Install the official `google-genai` SDK. The model is `gemini-3.5-flash-lite`, with the key read from `GEMINI_API_KEY`.
- In `llm/provider.py`, `GeminiProvider` is rewritten to support:
  - several drafts per call (`candidate_count`, with a parallel-call fallback)
  - temperature / `top_p` per call
  - JSON response mode for the sentence-repair round
  - retry with exponential backoff on 429 / 5xx errors
  - a request limiter so the free-tier quota isn't exceeded
- Ollama remains as an offline fallback (`--backend ollama`), but it is no longer the default.
- **Budget:** about 4 drafts plus up to 3 repair calls, so at most about 7 calls per paragraph. A 10-page report has about 40 paragraphs, which comes to roughly 280 calls. That is fine on paid Flash-Lite and tight on the free tier. A `--max-rounds` flag controls cost.

### Phase 3: New rewriting engine

#### 3a. Matching your own writing (the biggest lever)
- New command: `cli.py profile my_old_writing.docx`. It takes 3–10 paragraphs **you wrote yourself before AI tools**.
- It extracts a style profile:
  - sentence-length distribution and its spread
  - how often you use each punctuation mark (commas, semicolons, parentheses, dashes)
  - your usual connecting words, and how often you write "we"/"our" or use passive voice
  - typical paragraph length, and how you open paragraphs
- The profile and 2 short sample excerpts go into every prompt as **style examples** ("write the way this author writes"). Without samples, a built-in "plain engineering report" profile is used.

#### 3b. Four different drafts, not one
Each paragraph gets 4 parallel drafts. Each draft uses a different writing approach and temperature (0.8–1.1):
1. Explaining it to a colleague in your team
2. Lab notebook or design log, written in the first-person plural ("we")
3. Results first, then how they were achieved
4. A plain technical summary, with sentences merged or split freely

Varying the approach and the sampling stops the drafts from settling on the same safe wording.

#### 3c. Shorter, clearer prompts
The 30+ rule list is replaced with:
- the style examples
- 6 core rules
- the protected-term list
- the section policy (hedging allowed only in Discussion/Limitations, 0–10%)

Long "forbidden" lists tend to produce stiff, obviously-edited text.

#### 3d. Sentence-level repair
Instead of rewriting the whole paragraph again, the scoring table finds the **2–3 sentences that look most AI-written**. Only those are sent back, along with the paragraph around them and a specific instruction. The parts that already read well are not touched.

#### 3e. Fixed edits Gemini tends not to make
Applied lightly, and only where the style profile says the author does these things:
- punctuation variety
- occasional parenthetical asides
- "we"/"our" in methodology sections
- splitting one long sentence

On top of that, an expanded list of LLM-typical phrases gets cleaned out, for example "This ensures…", "plays a crucial role", "By doing so", "In essence", "seamlessly", "robust", and paired-adjective clichés.

### Phase 4: Scoring table and automatic rewrite loop (new `quality/matrix.py`)

#### 4a. The scoring table
Every draft and every sentence is scored on each row. If a row fails, its matching instruction is added to the next rewrite prompt automatically.

| # | Metric | How it is computed (all local, free) | Target | Instruction added to the prompt if it fails |
|---|---|---|---|---|
| M1 | **AI-likeness proxy (Fast-DetectGPT score)** | How much more predictable the text is than likely alternatives, under a small local language model (`Qwen2.5-0.5B` or `gpt2-medium` via `transformers`) | Inside the range your own samples get | "Rewrite sentences S2, S5 with less predictable but natural word choices, and restructure them" |
| M2 | **Open-source AI-text classifier** | A RoBERTa-based detector from Hugging Face, chosen in Phase 5 testing | AI probability under 0.30 | "Change the rhythm and structure of the flagged sentences; add a concrete detail from the paragraph" |
| M3 | **Spread in word predictability across sentences** | Variance of each sentence's average word log-probability | At least the value from your samples | "Make S3 noticeably simpler and S4 more complex; don't let every sentence read at the same level" |
| M4 | **Sentence-length spread** | Coefficient of variation of word counts | At least your samples' value (≥ 0.45 by default) | "Split the longest sentence; merge two short adjacent ones" |
| M5 | **Repeated sentence structure** | Opening POS pattern / starting word repeated 2+ times in a row | 0 runs | "S1–S3 all start with 'The system'; restructure S2 and S3" |
| M6 | **LLM-typical phrases** | Count from the expanded list | 0 | "Remove 'This ensures'; state the effect directly" |
| M7 | **Style-profile distance** | Distance between this paragraph's punctuation, connectors and pronoun use and your profile | ≤ 0.25 | "Use more semicolons/parentheses and 'we' as the author does" |
| M8 | **Meaning preserved** *(hard gate)* | `sentence-transformers` embedding similarity to the original | ≥ 0.85 | Draft rejected; regenerate closer to the original meaning |
| M9 | **Protected terms intact** *(hard gate)* | Every masked literal present exactly once | 100% | Draft rejected |
| M10 | **Hedging per section** *(hard gate)* | Hedge density compared with the section policy | 0% factual / ≤10% Discussion | "Remove 'likely' from S2; this is the Methodology section" |
| M11 | **No inflated vocabulary** *(hard gate)* | Thesaurus-word blocklist plus rare-word (Zipf) check | 0 | Draft rejected |

#### 4b. Overall score

$$
H = 0.30\,(1-\hat{M}_1) + 0.25\,(1-\hat{M}_2) + 0.10\,\hat{M}_3 + 0.10\,\hat{M}_4 + 0.10\,\hat{M}_7 + 0.15\,(1-\text{flags})
$$

- Each $\hat{M}_i$ is that metric rescaled to 0–1.
- Hard gates M8–M11 must pass before a draft is ranked at all.
- The weights are set in `config.py` and tuned in Phase 5.

#### 4c. The loop
1. Score all 4 drafts and keep the best that passes the hard gates.
2. If any target fails: turn each failed row into a sentence-specific instruction, using the table's right-hand column.
3. Gemini repairs only the flagged sentences, using JSON mode `{"S2": "...", "S5": "..."}`, and they are spliced back in.
4. Rescore. A change is kept **only if H goes up** and the hard gates still pass; otherwise it is rolled back.
5. Stop when every target passes, H stops improving, or 4 rounds have run (set with `--max-rounds`).
6. Every round is recorded and shown in the HTML report: scores before and after each round, plus which instruction fixed which sentence.

### Phase 5: Calibration and testing
- **Calibration set:**
  - your human samples, plus about 20 human-written public engineering paragraphs
  - about 20 AI-written paragraphs on the same topics
- Pick the M2 classifier and the M1 local model that **separate these two groups best**. Set each target at the 75th percentile of the human group.
- **Checking against your detector:** run 5 paragraphs before and after through Copyleaks, or whichever detector you use, and record the scores in `eval/external_scores.csv`. If the local scores don't match the real detector, re-weight H.
- **Automated tests:**
  - replace mode leaves no duplicated text and keeps the same paragraph count
  - Gemini calls are mocked
  - the loop stops after the maximum number of rounds and always keeps the best version so far
  - each matrix row produces the right repair instruction
  - hard gates reject drafts that change meaning or drop protected terms

### Phase 6: CLI and report
- `cli.py humanise doc.docx`: replace mode by default, the loop enabled, and Gemini 3.5 Flash-Lite.
- Flags: `--style-profile profile.json`, `--max-rounds 4`, `--candidates 4`, `--mode review` (insert_after).
- The report adds the full scoring table for each paragraph, a per-sentence AI-likeness heatmap, and the history of each repair round.

---

## 4. Files

| Change | Files |
|---|---|
| Modified | `config.py`, `cli.py`, `pipeline.py`, `llm/provider.py`, `writeback/docx_writer.py`, `stages/s_paragraph_synthesis.py`, `stages/e1_ai_tells.py`, `quality/report.py`, `tests/test_pipeline.py`, `README.md` |
| New | `style/profile.py` (style-profile extraction), `quality/detector_proxy.py` (M1–M3, local models), `quality/matrix.py` (scoring table, overall score, repair-instruction builder), `engine/optimizer.py` (the loop), `eval/calibrate.py` |
| Dependencies | `google-genai`; `transformers` and `torch` (already installed) |

## 5. Timeline (estimate)
| Phase | Effort |
|---|---|
| 1 Replace mode | 0.5 day |
| 2 Gemini 3.5 Flash-Lite provider | 0.5 day |
| 3 Rewriting engine and style profile | 2 days |
| 4 Scoring table and loop | 2 days |
| 5 Calibration and tests | 1–2 days |
| 6 CLI and report | 0.5 day |

## 6. Risks
| Risk | Mitigation |
|---|---|
| The local stand-in doesn't match Copyleaks/Turnitin | Calibrate on your detector's real scores (Phase 5) and re-weight |
| Gemini quota or cost on long documents | Request limiter, `--max-rounds`, caching, and skipping paragraphs that already pass |
| Meaning drifts over repeated repair rounds | Every round is compared with the **original** (M8), not the previous version; a round that lowers H is rolled back |
| Privacy: document text is sent to the Google API | Protected terms are masked; `--backend ollama` stays available for sensitive files |
| If the source document was itself written fully by AI, it carries a strong AI signal | Your style samples, plus a final manual pass on any paragraph the report flags |

---

## 7. Questions before I build
1. **Writing samples:** can you share 3–10 paragraphs **you wrote yourself** (an older report or assignment)? This has the biggest single effect on the result.
2. **Detector:** which one scored you 100%: Copyleaks, Turnitin, GPTZero, or another? I'll calibrate against it.
3. **API key:** do you have a `GEMINI_API_KEY` from Google AI Studio (free or paid tier)? This affects the request rate and how many rounds are practical.
4. **Output file:** keep writing to `<name>_humanised.docx` with the original untouched (recommended), or overwrite the input file in place?
