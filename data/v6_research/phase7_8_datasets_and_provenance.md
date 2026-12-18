# Phases 7 & 8 — Authentic Human Corpora & Human-Annotated Revision Dataset Provenance

All candidate datasets below are audited for **verified human authorship (pre-2022 cutoff wherever possible)**, **explicit license compliance**, **domain separation**, and **strict train/validation/test deduplication**. Modern unverified social media dumps (post-2022) are explicitly excluded from human ground-truth claims.

---

## 1. Phase 7 — Authentic Human-Written Reference Corpora (4 Separate Register Categories)

| Category | Dataset / Source | Publication Window & Provenance Evidence | License & Training Permission | Quality & Usage Policy in V6 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Academic Writing** | **arXiv Open-Access Preprints (Pre-2022, CC-BY subset)** | Pre-2022 (`2010–2021`); machine-readable `arXiv:YYMM.#####` lineage & author-selected license metadata predating ChatGPT (Nov 2022). | **CC BY 4.0** (explicitly filtered; exclude arXiv non-exclusive distribution-only papers). | High technical rigor, LaTeX-cleaned prose; use for academic register analysis and held-out evaluation. |
| **1. Academic Writing (Local Fixture)** | **Springer Human Research Excerpt (`doc1_springer_human_excerpt.docx`)** | Published peer-reviewed PV forecasting research paper (`SHA-256: 9c475908...`, `18` paras, `1,594` words). | Local research benchmark fixture (evaluation only; not redistributed for commercial training). | Held-out evaluation only; never used in training splits. |
| **2. Professional / Engineering Reports** | **NASA NTRS Historical Technical Reports** (incl. local **NASA SEL `doc2_nasa_human_sec10.docx`**) | Historical US federal engineering reports (pre-2022; local NASA SEL excerpt `SHA-256: d727a9b3...`, `27` paras, `1,875` words). | **US Government Public Domain (17 U.S.C. § 105)** (filter out contractor/grantee copyrighted inclusions via NTRS metadata). | Authoritative, crisp human engineering prose (`CV=0.54`, `0.0` clichés/1k); legally reusable for analysis & evaluation. |
| **2. Professional / Standards** | **NIST / NISTIR Federal Technical Publications (Pre-2022)** | Pre-2022 US federal cybersecurity, metrology, and engineering reports with explicit federal-author attribution. | **US Government Public Domain** (federal employee works only). | High precision on normative language (`shall`/`should`/`may`) and technical definitions. |
| **3. Technical Documentation** | **Python Official Documentation (PSF) & IETF RFCs (Pre-2022)** | Pre-2022 CPython docs (`docs.python.org`) and IETF RFC technical specifications (`rfc-editor.org`). | Python Docs: **CC0 / PSF License**; IETF RFCs: **IETF Trust Legal Provisions** (attribution required). | Ideal benchmark for clear, direct technical documentation without academic inflation. |
| **4. Conversational / Technical Q&A (Register-Contrast Only)** | **StackExchange Data Dump (Pre-2022)** & **Pre-2022 Pushshift Reddit Technical Subreddits** | Pre-2022 timestamp-filtered archives (`2012–2021`) predating modern LLM web pollution. | StackExchange: **CC BY-SA 4.0** (ShareAlike obligation — **do not mix into proprietary weights without license compliance**). Reddit/Pushshift: restricted by Reddit API/ToS & privacy rules (**analysis/research contrast only; NOT used for supervised model fine-tuning**). | Strictly quarantined to register-contrast diagnostics (measuring informal vs academic register) so conversational tone never leaks into formal reports. |

---

## 2. Phase 8 — Verified Human-Annotated Editorial & Revision Datasets

| Task | Dataset | Human Annotation Provenance | License & Permitted Use | Suitability for Supervised Editorial Training (SFT) |
| :--- | :--- | :--- | :--- | :--- |
| **Iterative Editorial Revisions (Multi-Intent)** | **IteraTeR** (`vipulraheja/iterater`, ACL/EMNLP ecosystem, CMU/UMN/Grammarly) | Human-written iterative sentence & document revisions labeled with explicit edit intents (**fluency, coherence, clarity, style, meaning-change**) across Wikipedia, arXiv, and news. | **Apache 2.0** (permissive; allows research and commercial SFT). | **TOP CANDIDATE** for supervised editorial revision training — directly encodes factual-preserving clarity/coherence edits vs meaning-changing edits! |
| **Sentence Simplification & Restructuring** | **ASSET** (`facebookresearch/asset`, ACL 2020) | Crowdsourced multi-reference human simplifications (`10` references/sentence) covering splitting, paraphrasing, reordering, and lexical simplification. | Open-source code + academic research text distribution (**CC BY-NC 4.0** for text data — non-commercial research only). | High-signal evaluation & research benchmark for structural sentence splitting and plain-language simplification. |
| **Grammatical Error Correction (GEC)** | **BEA-2019 (Write & Improve + LOCNESS)** | Expert human GEC annotations spanning CEFR A/B/C and native English essays. | **Non-Commercial Research License** (Cambridge English). | Valuable for evaluating GEC precision/recall; cannot be used for commercial weights. |
| **Large-Scale Simplification (Comparable)** | **WikiLarge** | Aligned English Wikipedia <-> Simple English Wikipedia pairs. | **CC BY-SA** (ShareAlike). | Noisier automatic alignment than IteraTeR/ASSET; filter strictly by entailment before any SFT use. |
| **Project Genuine Human Preference Annotations** | **`data/release_v432/human_eval/blind_eval_owner.json`** | **40 genuine single-reviewer blind human comparisons** (`26` decisive, `12` equal, `2` unable to judge) across clarity, coherence, conciseness, grammar, precision, and factual preservation. | Project-owned internal annotations. | Reusable for **diagnostic calibration & offline evaluation only** (`n=40` from 1 reviewer is far too small for standalone SFT without overfitting; strictly separated from external AI reassessment). |
| **Project Pending Blind Human UI** | **`data/v51_audit/blind_eval_v51_heldout.html`** | `10` strictly disjoint held-out passages (`H-01..H-10`), `0` provider leaks, **0 human ratings collected yet** (never fabricated). | Project-owned internal evaluation harness. | Awaiting genuine human reviewer input; V6 will add a V6 blind review export without fabricating labels. |

---

## 3. Deduplication & Split Hygiene Policy
1. **Strict Hash & Near-Duplicate Deduplication:** Every passage indexed in V6 benchmarks is hashed (`SHA-256` normalized text) and cross-checked for exact and 5-gram Jaccard (`>= 0.50`) overlap against all prior project splits (`annotation_dataset.json`, `final_eval_sample_20.json`, `v5_benchmark_dataset.json`, `v51_heldout_dataset.json`).
2. **Zero Train/Test Contamination:** `FinBotics` remains strictly a regression fixture; unseen V6 evaluation documents are quarantined from all prompt development and threshold tuning.
3. **Human vs. AI Label Segregation:** Genuine human labels (`blind_eval_owner.json`), automated metrics, and cross-model LLM critiques (`Gemini` <-> `Groq`) are stored in separate JSON fields and never conflated.
