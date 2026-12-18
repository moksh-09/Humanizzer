# V5.1 Deliverable 2 — Grammar Evaluation Report

## 1. Problem Addressed
In V4.3.3 and the V5 multi-provider audit, the legacy regex-based grammar diagnostic produced a constant score of `0.94` across all `80` evaluated blind-evaluation texts and failed to recognize genuine grammatical repairs (such as fixing `"a the nonlinear"`, `"informs them to new routing"`, and `"is" -> "are"` plural agreement), causing valid repairs to be discarded as `no_quality_gain`.

## 2. Tool Selection & Architecture
- **Evaluated alternatives:** Local `language_tool_python` / Java LanguageTool server was checked and found absent in the runtime environment (`language_tool_python` not installed; adding a Java runtime + external LanguageTool distribution would introduce heavy dependencies and risk false positives on technical acronyms and equations).
- **Implemented solution:** Created [`humaniser/quality/grammar.py`](../../humaniser/quality/grammar.py) using the already-installed local `spaCy` (`en_core_web_sm`) dependency parser paired with `nltk.corpus.wordnet` (`wordnet.morphy`) for out-of-vocabulary technical-verb verification, requiring **zero new dependencies** and **zero API calls**.
- **Public API:** `evaluate_grammar(text: str, *, allow_contractions: bool = False, block_type: str = "body") -> GrammarAssessment`, returning `score` (`0.0..1.0`, clean baseline `0.96`), `issue_count`, and structured `GrammarIssue` records (`rule_id`, `category`, `sentence_idx`, `span`, `message`, `severity`).

## 3. Eight Covered Defect Classes & Domain Protections
`humaniser/quality/grammar.py` detects eight categories of grammatical defects while protecting citations (`[1]`, `(Author, 2024)`), mathematical notation, technical acronyms, and software/library names:

1. **`duplicate_determiner`** (`"a the nonlinear"`, `"the a model"`).
2. **`indefinite_article`** (`"a artificial"`, `"an network"` with acronym/phonetic exceptions).
3. **`missing_connector`** (checks `<NOUN> such <PROPN/NOUN>` missing `'as'`, e.g., `"data such CharlieCard IDs"` -> `"such as"`).
4. **`subject_verb_agreement`** (including auxiliary/passive heads `aux`/`auxpass`, plural coordinated subjects, and `prep("as"/"like")->pobj->conj` appositive enumerations).
5. **`pronoun_number_agreement` & `tense_inconsistency`** (e.g., `"Each bus stores its GPS reading every 5 seconds and sends them..."` in `H-04` / MIT `p_0028`).
6. **`incomplete_sentence`** (finite-verb check guarded with `wordnet.morphy(tok.lower_, "v")` so technical OOV subjects do not trigger false fragments when spaCy mistags 3rd-singular present verbs like `"OpenCV checks"`, `"Kafka buffers"`, `"specifies"`, or `"communicates"` as `NNS`).
7. **`punctuation_error`** (doubled punctuation, unspaced sentence punctuation, mismatched brackets/quotes).
8. **`duplicate_word` / `awkward_construction` / `academic_contraction`** (accidental repeated words, idiomatic/connector defects flagged in `V5-08`, and informal contractions when `allow_contractions=False`).

## 4. Measured Validation Results
- **99-text diagnostic sweep** (`V5-01..V5-09`, `MIT p_0028`, and all `80` texts from the V4.3.2 blind-evaluation dataset):
  - **False positives on `80` V4.3.2 blind-evaluation texts:** `0 / 80` (`0.0%`).
  - **Clean V5 passages (`V5-01`, `V5-03`, `V5-04`, `V5-06`, `V5-07`):** scored `0.96` with `0` issues (`[]`).
  - **Defective V5 passages caught:**
    - `V5-02`: `0.64` (`3` issues detected).
    - `V5-05`: `0.86` (`1` issue detected).
    - `V5-08`: `0.64` (`2` issues detected).
    - `V5-09`: `0.80` (`1` issue detected).
  - **Held-out authentic defect caught (`H-04` / MIT `p_0028`):** `0.86` (`1` issue: `pronoun_number_agreement` on `"its reading ... them"`).
- **End-to-end repair recognition:**
  - **Stage 1 cached replay (`51` stored V5 candidates, `0` API calls):** Grammar errors fixed improved from `1/7` (`frozen_v433_gemini_baseline`) to `3/7` (`v51_gemini_only`), `2/7` (`v51_groq_only`), and **`5/7`** (`v51_hybrid_combined`, fixing both `V5-02` and `V5-08`).
  - **Stage 2 held-out benchmark (`H-01..H-10`, live calls):** All three arms (`v51_gemini_only`, `v51_groq_only`, `v51_hybrid_gemini_groq`) fixed `1/1` (`100%`) detected grammar error (`H-04`: `grammar_before=1 -> grammar_after=0`, `Q: 0.8047 -> 0.9667`).
- **Automated regression tests:** `tests/test_v51_editorial.py` passes cleanly within the `66/66` pytest suite.

## 5. Honest Remaining Limitations
- **Non-word spelling typos and real-word malapropisms:** Purely syntactic rules do not detect orthographic typos (`"assesment"` in `H-05`) or real-word domain malapropisms (`"Bayesian interference"` instead of `"Bayesian inference"` in `H-06`).
- **Usage-level idiomatic defects:** Subtle usage defects such as `"each specifications change"` (`H-02`) are not flagged as syntactic errors (`orig_grammar_issues=[]`), though LLM candidates can still improve them when evaluated in comprehensive mode.
