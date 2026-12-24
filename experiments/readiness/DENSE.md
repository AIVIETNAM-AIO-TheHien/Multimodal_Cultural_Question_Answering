# Dense Vector Retrieval Utilities (`dense.py`)

`experiments/readiness/dense.py` provides small, reusable, offline CPU-only vector utilities built solely on `numpy` and `faiss`. It performs no model loading, network calls, file I/O, or dataset reads.

## Verification Command

```powershell
.venv-research\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments\readiness\test_dense.py
```

---

## API Reference

### 1. `search(queries, corpus, ids, k=3) -> list[list[str]]`

Exact cosine-similarity top-`k` retrieval using L2-normalized vectors and `faiss.IndexFlatIP`.

- **Inputs:**
  - `queries`: Non-empty 2D real numeric array-like of shape `(n_queries, dim)`. Rejects booleans, non-numeric values, `NaN`/`±inf`, and zero-norm rows.
  - `corpus`: Non-empty 2D real numeric array-like of shape `(n_corpus, dim)` matching `queries.shape[1]`. Same finiteness and non-zero validation as `queries`.
  - `ids`: Ordered sequence (or 1D NumPy array) of `n_corpus` unique, non-empty string IDs. Rejects bare `str`/`bytes`, unordered `set`/`dict`, duplicate IDs, and empty/whitespace-only strings.
  - `k`: Positive integer (`>= 1`, non-boolean; default `3`). Capped to `min(k, n_corpus)`.
- **Behavior & Output:**
  - Normalizes `queries` and `corpus` row-wise to unit L2 norm (float64 max-abs scaled before `float32` conversion) and indexes `corpus` in `faiss.IndexFlatIP`.
  - Includes all cosine similarities, including `0.0` and negative scores down to `-1.0`.
  - Breaks exact score ties deterministically by ascending string ID (`(-score, id)`), including ties crossing the `top_k` cutoff.
  - Returns `list[list[str]]` of length `n_queries`, each containing `min(k, n_corpus)` unique IDs.

---

### 2. `evaluate(rankings, relevant) -> dict[str, float]`

Computes macro-averaged top-3 retrieval metrics across queries.

- **Inputs:**
  - `rankings`: Non-empty ordered sequence of per-query ranked ID sequences (`Sequence[Sequence[str]]`). Each inner sequence may be empty `[]`, must contain non-empty strings, and must contain **no duplicate predictions** (duplicates anywhere in a query ranking raise `ValueError`).
  - `relevant`: Non-empty ordered sequence of non-empty sets (`set` / `frozenset`) of non-empty relevant ID strings, with `len(relevant) == len(rankings)`.
- **Output:** Dictionary with exact keys:
  - `"hit@1"`: Fraction of queries whose rank-1 prediction is relevant.
  - `"hit@3"`: Fraction of queries with at least one relevant ID in the top 3.
  - `"MRR@3"`: Mean reciprocal rank (`1 / rank` for the first relevant ID in ranks 1–3, else `0.0`).
  - `"recall@3"`: Mean fraction of each query's relevant set recovered in the top 3 (`|rel ∩ top3| / |rel|`).

---

### 3. `fuse(left, right, k=3) -> list[list[str]]`

Fuses two aligned lists of rankings with Reciprocal Rank Fusion (`RRF_K = 60`).

- **Inputs:**
  - `left`, `right`: Non-empty ordered sequences of equal length, each containing per-query ordered sequences of unique non-empty string IDs. Inner lists may be empty, may differ in length, and may overlap across `left[i]` and `right[i]`. Duplicate IDs within a single list raise `ValueError`.
  - `k`: Positive integer (`>= 1`, non-boolean; default `3`).
- **Behavior & Output:**
  - Scores each candidate ID per query as $\sum_{r \in \{\text{left}, \text{right}\},\, d \in r} \frac{1}{60 + \text{rank}_r(d)}$ using 1-based ranks.
  - Breaks score ties deterministically by ascending string ID (`(-score, id)`).
  - Returns `list[list[str]]` with up to `k` unique IDs per query.

---

## Tiny Synthetic Example

```python
import numpy as np
import dense

ids = ["d1", "d2", "d3"]
corpus = np.array([[1.0, 0.0], [0.6, 0.8], [-1.0, 0.0]], dtype=np.float32)
queries = np.array([[1.0, 0.0]], dtype=np.float32)

ranked = dense.search(queries, corpus, ids, k=3)
fused = dense.fuse(ranked, [["d2", "d1"]], k=3)
metrics = dense.evaluate(fused, [{"d1"}])
```
