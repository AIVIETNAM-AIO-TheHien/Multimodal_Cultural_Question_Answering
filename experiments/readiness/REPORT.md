# External data and retrieval probes, 25 December 2026

**Decision.** Keep retrieval and tuning as separate candidates. Test whether retrieved evidence improves answers after blind error analysis. No competition predictions, BERTScore runs or intervention selection here. See the [CLI](LAB.md), [source inventory](DATA.md) and [protocol](../../docs/DECISIONS.md).

## Screening

The 12 original file digests matched. Three local Train IDs, questions and images passed an input smoke check. The screening reference contained 11,000 Train and Dev question strings, without answers. Normalized exact comparison and a character 3–5 gram cosine screen at 0.90 flagged no candidates among 2,252 Saudi and 1,992 text-only entries. The TF-IDF vocabulary fitted on reference questions served overlap detection only and was discarded. Retrieval fitted its own index on external documents. No Devtest questions were read.

FAISS binary search compared the 2,005 distinct Saudi image hashes with 12,000 existing competition fingerprints. No exact SHA-256 match or 64-bit pHash distance at most six remained. We withheld ten at distance ten, both endpoints of 29 internal near pairs at distance at most six, and images shared by multiple entity IDs (92 hashes). These groups overlap. Their union removed 145 hashes. Source-image rights, semantic duplicates and document overlap still need review.

The verified export contains 1,997 rows, 1,860 distinct images and 858 entities. Of those rows, 1,854 are entity-level and 143 property-level. All record IDs are unique. Images remain in the original archive. Each row has two message roles and a quarantine flag. No training split exists. The original 2,252 rows have only 492 distinct normalized questions. The ten most common prompts cover 642 rows. Report both template and entity overlap before any training. Use an image-masked control to detect memorization and keep QCRI text-only supervision separate.

Of 858 entities, 639 occur more than once. With independent 90/10 row assignment, a uniformly chosen row conditional on landing in validation has an estimated 86.05% chance of a training sibling for its entity and 11.94% for the identical image. For a group of size n this probability is 1 − 0.1^(n−1), averaged over rows. This is a counterfactual risk estimate. Group by connected image families and entities before splitting. Also check rendering on the five GIF and five TIFF images with the selected processor.

## Retrieval experiment

Twenty hand-written English alias queries each target one UNESCO site ID. Results measure exact target appearance among three returned documents. One hit changes the result by five percentage points. Related articles can answer the question and still count as misses. All targets favor UNESCO by construction. No model generated answers.

| Indexed material | BM25 | Character TF-IDF | Reciprocal rank fusion |
| --- | ---: | ---: | ---: |
| 101 UNESCO descriptions and 1,428 Diwanpedia articles | 8/20 | 10/20 | 10/20 |
| Same IDs, title repeated in place of body | 9/20 | 11/20 | 12/20 |
| UNESCO alone, 101 non-empty entries | 13/20 | 18/20 | 16/20 |

Removing relevance labels left all rankings and excerpts unchanged. For “old city of Sanaa Yemen”, the combined ranking returned Diwanpedia's Old Sana'a first but missed the UNESCO ID. A post-hoc alternative kept each source's best fused result and the highest distinct combined result. It found 14/20 targets. Validate independently on non-landmark topics with multiple acceptable passages before adopting it.

As a separate diagnostic, FAISS exact inner product on unit length character 3–4 gram vectors capped at 12,000 features found 10/20 using titles and 6/20 using title plus body. Removing the cap with sparse matrix scoring gave 11 and 8 respectively. These use different features from the CLI. Avoid attributing the difference to the search library.

## Next experiments

1. Compare visual candidate retrieval and question-aware reranking as in [EchoSight](https://aclanthology.org/2024.findings-emnlp.83/). Include no-context, shuffled and verified evidence controls on identical locked groups. Measure evidence recall separately from answer quality.
2. Track regional coverage, including North Africa and the Levant. [JEEM](https://aclanthology.org/2026.findings-eacl.18/) motivates cross-region controls, though its dialect tasks differ from English MMQA. Compare Train-only adapters with a screened external mixture, checking Saudi-heavy sampling and image dependence.
3. Resolve each image reference and use the selected model's [multimodal processor](https://huggingface.co/docs/transformers/en/chat_templating_multimodal) before any training. Check image-token count and assistant-only loss masks. Open weights are required throughout inference under the [participation rules](https://mmcultureqa-semeval27.github.io/participate/).

## Reproduction

Local ignored directory `data/external_mena/lab_20261225/` contains the inputs, results, a SHA-256 manifest and a local analysis script. From the repo root run `.venv-research\Scripts\python.exe -B data\external_mena\lab_20261225\replay.py` with the December 21 candidate cache, original tar, local Train/Dev parquet and EDA tables present. It writes a fresh directory. The independent replay at `8884e9b` produced 27 outputs identical byte for byte to the staged runs. The local manifest covers those files, the script and the three-row smoke output. Source snapshots and outputs stay outside Git.

The paired command used 20 synthetic examples in ten groups with a constant difference of 0.005. The estimate and both interval endpoints equalled 0.005 after 2,000 resamples with seed 42. This verifies arithmetic only. Organizer checkout inspected at `962868bc3390b3768bacb1af09ae0b9130e899ee` had local baseline changes and an untracked directory. No checker or scorer was reused.
