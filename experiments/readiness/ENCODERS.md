# External encoder experiments · 25 December 2026

**Recommendation.** Keep image-to-image retrieval as a separate candidate. Avoid discarding images based on predicted category. For text retrieval, retain both lexical and body embeddings until an independent set tests when to use each. These probes measure retrieval only. No VQA model answered a question and no competition inputs were processed.

## Inputs and methods

The [lab report](REPORT.md) describes the frozen external source cache and screening. Both encoders used public safetensors, local CPU inference, no remote code, and the [locked environment](requirements-win-cpu.lock). Verify [participation rules](https://mmcultureqa-semeval27.github.io/participate/) before any later competition run.

- [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) via Transformers, attention-mask mean pooling, maximum 256 tokens, 384 dimensions.
- [LAION CLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/1a25a446712ba5ee05982a381eed697ef9b435cf), PIL processor, 512 dimensions. RGB after EXIF orientation. Tar bytes verified against SHA-256. Only pixels went to the image tower.
- [FAISS utilities](DENSE.md) normalize vectors and rank by cosine. Exact top-three scores agreed with direct NumPy to absolute tolerance 0.000001. Ranking ties use ID. Four alias queries had different title ordering from NumPy input-order sorting at equal or near-equal scores. Count exact source IDs unless explicitly stated.

## Text retrieval

The index contains 1,529 external documents. The first probe has 20 manually authored UNESCO alias queries. The second uses ten manually written clues targeting the ten Diwanpedia articles marked reviewed. These clues were written after seeing the article identities. They omit the exact target names. Source and query style are confounded. The probes are diagnostic, with no independent validation claim.

| Method | UNESCO target in top 3 | Diwanpedia target in top 3 |
| --- | ---: | ---: |
| Lexical fusion from the lab | 10/20 | 7/10 |
| MiniLM title | 13/20 | 2/10 |
| MiniLM title plus body | 13/20 | 9/10 |
| Body embedding ranking fused with lexical ranking | 12/20 | 10/10 |

Fusion uses the top three IDs of each input and reciprocal rank constant 60. Fourteen groups of titles coincide after normalization. Accepting any same-title article for each UNESCO target raised title hit@3 to 14/20. A matching title alone does not establish factual equivalence. The earlier input-order figure of 14/20 for exact title retrieval depended on which source appeared first.

## Image controls

From the screened Saudi rows, keep entities with English names, at least two distinct JPEG/PNG images and one of nine types (mosque, archaeological site, mountain, palace, museum, castle, building, island, stadium). Sort hashes within entity and use the first as query and second as gallery. The 182 hashes are disjoint. Rank against all 91 entities, one positive per query. A matching entity ID is a proxy for visual relevance.

| Query and gallery | Top 1 | Top 3 |
| --- | ---: | ---: |
| Image against another image | 39 | 54 |
| Reverse query and gallery | 41 | 56 |
| Roll query images by one row, keep original targets | 0 | 1 |
| Image against name prompt | 9 | 16 |
| Image against name, type and country prompt | 9 | 17 |
| Fuse top ten image and enriched prompt lists | 25 | 45 |

**Harder control.** Against another image of the same category, the correct match won 87.0% of pairwise comparisons, averaged equally across queries. It beat every same-category rival in 47/91 cases. A uniformly sampled wrong target of the same category would appear in the top three about 10.0% of the time. This is more informative than the single cyclic shuffle alone.

**Reciprocal match diagnostic.** Of 45 top-one pairs that selected each other in both directions, 32 matched the entity. Among the remaining 46 forward queries, seven matched. This uses a closed gallery and a second query index. Check the effect with distractors and unknown entities before using it as a confidence signal.

**Category routing.** Keeping only the true category in the first ten results gave 65/91 top-three hits. This uses privileged metadata for diagnosis. With nine CLIP category prompts, top-one category accuracy was only 51/91. Filtering by predicted category dropped top-three hits to 38/91. Moving the predicted category first while keeping alternatives gave 53/91, losing nine formerly correct first results and recovering two. In the reverse direction, unfiltered, hard-filtered and reordered hit counts were 56, 35 and 55. Keep alternatives available.

## When the entity is absent

Partition the gallery by whether the first byte of SHA-256 of the ASCII entity ID is below 128. Keep one partition, then the other, and run both query directions. In each run all 91 queries remain, but only 36 or 55 have a matching entity. AUROC measures whether a query with its target present scores above one without its target, with half credit for ties. It does not measure whether the top result is correct.

| Direction | Present | Top-one correct | AUROC, highest similarity | AUROC, top-two gap |
| --- | ---: | ---: | ---: | ---: |
| Forward | 36 | 18 | 0.730 | 0.661 |
| Forward | 55 | 26 | 0.631 | 0.494 |
| Reverse | 36 | 22 | 0.775 | 0.712 |
| Reverse | 55 | 24 | 0.604 | 0.593 |

The top-two gap was nearly random on one partition. Avoid a universal rejection threshold. Compare a no-evidence path on independently labelled examples with unknown entities before supplying retrieved context to the answer model. These are correlated controls on the same Saudi entities.

## Local reproduction

From the repo root in PowerShell, the first command verifies the cached results. The second checks absent entities. The third runs encoders on CPU into a fresh directory. All require the local ignored external cache including the previous lab, the Saudi enriched metadata and archive. Check the source licenses before any reuse or redistribution.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
.venv-research\Scripts\python.exe -B -m data.external_mena.dense_20261225.check_all
.venv-research\Scripts\python.exe -B -m data.external_mena.dense_20261225.missing_gallery
.venv-research\Scripts\python.exe -B -m data.external_mena.dense_20261225.rebuild_all
```

The local directories `data/external_mena/encoders_20261225/` and `data/external_mena/dense_20261225/` hold model files and analysis artifacts respectively. Each has a SHA-256 manifest. The analysis ran in stages. The assembled rebuild script was syntax checked only. It does not fetch models. The model weights, data, vectors and local analysis scripts are excluded from Git.
