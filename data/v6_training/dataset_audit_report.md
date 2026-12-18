# V6.1 Verified Human Dataset Acquisition & Provenance Audit

## 1. Separated Register Corpora (`data/v6_training/corpus_by_category/`)

| Category | Records | Sources | Licenses | Mean Sent Words | Para Length CV | Opener Diversity |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `conversational_forum_reddit` | `120` | stanfordnlp/SHP | Stanford Research / Pre-2022 Reddit Human Corpus (Register-Isolated) | `16.68` | `0.532` | `0.976` |
| `historical_academic` | `130` | wanyu/IteraTeR_human_doc | Apache-2.0 | `23.3` | `0.334` | `0.993` |
| `human_editorial_paraphrase_pairs` | `1079` | facebook/asset, google-research-datasets/paws, grammarly/coedit, wanyu/IteraTeR_human_doc, wanyu/IteraTeR_human_sent | Apache-2.0, CC-BY-SA-4.0, Google Research Free Use | `22.5` | `0.29` | `0.994` |
| `human_gec_pairs` | `240` | grammarly/coedit, jhu-clsp/jfleg | Apache-2.0, CC-BY-NC-SA-4.0 | `20.17` | `0.457` | `1.0` |
| `nasa_government_technical` | `68` | NASA_NTRS_API | Public Domain (17 U.S.C. § 105) | `24.71` | `0.303` | `0.963` |
| `professional_articles` | `220` | wanyu/IteraTeR_human_doc | Apache-2.0 | `21.01` | `0.384` | `0.97` |
| `professional_engineering_docs` | `78` | ietf_rfc7231, ietf_rfc8259, python_pep0008, python_pep0484 | CC0-1.0 Public Domain (PEP 484, 2014), CC0-1.0 Public Domain (PEP 8, 2001), IETF Trust Open Specification (RFC 7231, 2014), IETF Trust Open Specification (RFC 8259, 2017) | `19.69` | `0.393` | `0.988` |
| `social_media_posts` | `120` | cardiffnlp/tweet_eval | Academic Research Benchmark (Pre-2020, Register-Isolated) | `9.35` | `0.826` | `0.996` |

## 2. Supervised MLX SFT Splits (`data/v6_training/mlx_sft/`)
- **Train / Valid / Test:** `1095` / `97` / `127` (`1319` total across `954` isolated source groups — zero group leakage).
- **Contextual 2-3 Sentence Group Pairs:** `468` (`35.5%`).
- **Genuine Sentence-Count Change Pairs (Splits/Merges):** `159`.
- **Register Isolation:** Conversational Reddit (stanfordnlp/SHP) and social media (cardiffnlp/tweet_eval) are stored in isolated register corpora for stylometric diagnostics ONLY and are excluded from formal academic/technical editorial SFT targets.

## 3. PII Scrubbing, Deduplication & Anti-Leakage Audit
- **PII Redactions Applied:** `8`
- **Unseen Benchmark Exclusion Signatures Checked:** `249` exact hashes, `224` 5-gram windows.
- **Filter Counters:** `{"filtered_trivial_or_unrelated": 634, "filtered_number_mismatch": 121, "filtered_extreme_length_drift": 30, "filtered_noisy_or_length": 3245, "dedup_corpus_removed": 239}`
