# MMQA Offline Readiness Lab CLI

`experiments/readiness/lab.py` is a deterministic, CPU-only, offline CLI for three isolated research-readiness checks. It enforces offline/CPU environment flags on import, never reads competition datasets or credentials, never trains models, never computes the official BERTScore metric, and refuses to overwrite existing output files.

## Verification Command (Synthetic Tests Only)

```powershell
.venv-research\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments\readiness\test_lab.py
```

---

## 1. `rag` — Lexical BM25 + Sparse Char (3-5) TF-IDF RRF Retrieval

```powershell
.venv-research\Scripts\python.exe -B experiments\readiness\lab.py rag `
  --docs <docs.jsonl> `
  --queries <queries.jsonl> `
  --out <out.json>
```

Optional flags: `--top-k 3`, `--rrf-k 60`, `--excerpt-chars 240`.

### Input Schemas

- **`--docs` (JSONL, strict keys only — no QA corpus):**
  - Exact keys required: `id`, `title`, `text`, `url` (strings; unique non-empty `id`; indexable non-empty `title`/`text`).
  - Any extra key (e.g., `question`, `answer`, `split`) fails loudly.
- **`--queries` (JSONL):**
  - Required keys: `id` (unique non-empty string), `question` (non-empty string).
  - Optional key: `relevant_ids` (list of non-empty doc ID strings for independent post-hoc probes).
  - Any other key fails loudly. `relevant_ids` is stripped before ranking and never influences scores or order.

### Retrieval & Output Behavior

- **Normalization:** Unicode NFKD diacritic folding, Latin special-letter folding, apostrophe/hamza/ayn removal (`'`, `’`, `ʿ`, `ʾ`, etc.), lowercasing, and whitespace collapse (so `Ṣanʿāʾ` / `Sana'a` / `Sanaa` and `Al-ʿUlā` / `Al-'Ula` / `Al Ula` align cleanly).
- **Scoring:** Inverted-index BM25 (strictly positive Lucene IDF) + sparse `sklearn` `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), norm="l2", sublinear_tf=True)` exact cosine similarity, fused with Reciprocal Rank Fusion (`k=60`).
- **Zero-match suppression:** Documents with score `<= 0` are excluded from each method's rank list and from RRF; unrelated queries return `[]` instead of zero-score noise.
- **Output (`--out` JSON):** Top-3 evidence entries with `id`, `title`, `excerpt`, `url`, per-method ranks/scores, `method_top_k_ids`, and post-hoc `metrics.recall_at_3` by method (`bm25`, `tfidf_char_3_5`, `rrf`) whenever labelled queries are present (`null` otherwise).

---

## 2. `sft` — Quarantined Tar-Backed Saudi Candidate Packaging

```powershell
.venv-research\Scripts\python.exe -B experiments\readiness\lab.py sft `
  --rows <rows.jsonl> `
  --archive <images.tar.gz> `
  --out <quarantined.jsonl>
```

### Input Schema (aligned with `DATA.md`)

- **`--rows` (JSONL):** Required non-empty string fields `entity`, `image` (relative POSIX tar member path), `sha256` (64-char hex digest), `question`, `answer`, `kind`. Rejects split/leakage keys (`split`, `partition`, `fold`, `train_split`, `eval_split`, `devtest`).
- **`--archive` (`.tar` / `.tar.gz` / `.tgz`):** Opened read-only (`tarfile.open(..., "r:*")`). Never calls `extractall` or `extract`. Rejects path traversal (`..`), absolute paths, backslashes, symlinks/hardlinks/non-regular members, oversized members (> 50 MiB), SHA-256 mismatches, pixel bombs (> 25 MP), and corrupt image payloads via bounded Pillow decode.

### Output Schema (`--out` Quarantined JSONL)

- One JSON object per verified example, deterministically grouped contiguously by sorted `entity` (`entity_group_size`, `entity_member_index`), marked `"quarantined": true` and `"quarantine_status": "quarantined_external_unsplit"`.
- Includes `image_ref` (`archive`, `member`, `sha256`, `bytes`, `format`, `width`, `height`, `mode`) resolvable directly to verified raw image bytes via `lab.resolve_image_ref(record["image_ref"])`.
- Includes Hugging Face multimodal `messages` with exactly two turns: `user` (`[{"type": "image"}, {"type": "text", "text": question}]`) and `assistant` (`[{"type": "text", "text": answer}]`).
- Performs no training and creates no implicit train/val/test splits.

---

## 3. `paired` — Seeded Image-Group Paired Bootstrap CI

```powershell
.venv-research\Scripts\python.exe -B experiments\readiness\lab.py paired `
  --baseline <baseline_f1.jsonl> `
  --candidate <candidate_f1.jsonl> `
  [--out <report.json>] [--seed 42] [--n-resamples 2000] [--alpha 0.05]
```

### Input Schema

- **`--baseline` and `--candidate` (JSONL):** Precomputed per-example official F1 rows with required fields `id` (unique non-empty string), `group` (non-empty image-group string), and `f1` (finite float/int, non-boolean).
- Requires exact identical ID sets, identical `group` per `id` across both files, and at least **2 distinct image groups** (`n_groups >= 2`). Does **not** compute official BERTScore F1.

### Bootstrap Method & Output

- Resamples **image groups** with replacement (weighted by group example counts when aggregating each replicate mean difference), streaming one replicate at a time in `O(G + R)` memory with no giant 2D arrays.
- Requires at least **2 distinct image groups** (`n_groups >= 2`) and **`--n-resamples >= 2`**; fewer groups or a single bootstrap replicate fail with `ValueError` before producing a CI.
- Prints deterministic JSON to stdout (and writes `--out` exclusively if provided) containing `baseline_mean_f1`, `candidate_mean_f1`, `observed_diff_f1`, `bootstrap_mean_diff_f1`, `bootstrap_std_diff_f1`, `ci_low`, `ci_high`, `ci_95`, `ci_strictly_above_zero`, and `ci_strictly_below_zero`.
