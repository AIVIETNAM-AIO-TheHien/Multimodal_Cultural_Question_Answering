# MMCultureQA English/MENA exploratory data analysis

Task 2 · dataset `QCRI/MMCQA-SemEval27` · revision `41c0b5b285778c1bbefceb14bacae683fcacfe9b`

## Run locally

Use a Jupyter Python kernel with NumPy, SciPy, PyArrow, Pillow, Matplotlib, and
scikit-learn. The embedding notebook also needs a PyTorch and Transformers
runtime. The statistical notebooks use CPU. The visual encoder uses CUDA
automatically when available and has a CPU fallback for the pilot.

Run the notebooks under `notebooks/eda/` in numerical order. Launch Jupyter from
the checkout or set its working directory to a directory inside it. The
notebooks use `data/mmcqa` and `results/eda` by default. Override these with
`MMCQA_EDA_DATA` and `MMCQA_EDA_OUTPUT`. The input directory contains
`rows/qa_mena_{train,dev,devtest}_en.parquet` and the extracted `images/`.

Point `MMCQA_EDA_CLIP` to a local directory containing the pinned
[CLIP files](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268).
The approved checkpoint byte size is 605,247,071 and its SHA-256 is
`a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`.
Use `MMCQA_EDA_GPU_PYTHON` when the PyTorch runtime is in another environment.
Notebook 03 defaults to a 32-image train pilot. `MMCQA_EDA_EMBED_MODE=full`
explicitly selects full extraction. Use `MMCQA_EDA_BATCH_SIZE` to override 8
and `MMCQA_EDA_DEVICE` to select `auto`, `cuda`, or `cpu`. Notebook 04 uses
the full split manifests. `MMCQA_EDA_UMAP=1` enables optional UMAP.

Generated tables, examples, cached vectors, and executed notebook outputs
stay in this local directory. The labeled branch contains train and dev data.
The devtest branch contains public inputs. Cross-split comparisons are under
`comparison/` and the shared numeric cache is under `embeddings/`.

## Interpretation

Report coverage at the QA, image-path, and SHA-256 levels. An exact SHA-256
match means identical file bytes. A perceptual hash match is a candidate for
image review. Question text can be shared across unrelated images. Review
duplicate pairs in context before treating an overlap as a leakage issue.

Brightness, contrast, and blur are image-level proxies measured after
orientation correction. Interpret the blur proxy against scene texture and
the preprocessing scale. Cluster themes are observations from reviewed
images. Country and cultural-origin claims require specific evidence.

## Observed dataset findings

| Unit or check | Train | Dev | Devtest |
|---|---:|---:|---:|
| QA rows | 10,000 | 1,000 | 1,000 |
| Image paths decoded | 10,000 | 1,000 | 1,000 |
| Distinct SHA-256 hashes | 10,000 | 999 | 1,000 |
| Distinct normalized questions | 9,279 | 987 | 1,000 |
| Distinct normalized reference answers | 9,901 | 997 | — |
| Median question tokens | 15 | 15 | 15 |
| Mean question tokens | 14.76 | 14.92 | 15.29 |
| Questions starting with What is | 29.55% | 24.40% | 23.20% |

The split counts and text lengths are in
[split_overview.csv](comparison/tables/split_overview.csv) and
[length_stats_comparison.csv](comparison/tables/length_stats_comparison.csv).
All 12,000 IDs are distinct. Required-field issues, missing image paths, and
image decoding errors each number zero. The exact dev pair uses two paths
for one basket photograph, with two closely related questions about materials.
Train–dev has 76 shared normalized question strings and zero shared image
bytes. Each other pair of splits has zero shared normalized question strings
and zero shared image bytes.

At Hamming distance at most 6, pHash surfaced 98 within-train pairs, one pair
in dev, one pair in devtest, 11 train–dev pairs and 10 train–devtest pairs.
The cross-split contact-sheet review found 19 pairs showing the same apparent
scene or image rendition and two train–devtest pairs with similar composition
and distinct foreground content. Several of the 19 pairs also ask closely
related questions. All 21 pairs have different normalized strings. Examples
include stock photos bearing different provider marks and nearly identical
waterwheel images paired with paraphrased questions about function. These
findings support reporting a separate overlap slice for future QA evaluations.
The source of the overlaps and their effect on scores remain unmeasured.
See the [pair review](comparison/tables/cross_split_phash_review.csv) and
[hash counts](comparison/tables/duplicate_images_summary.csv).

The question prefix shift is a surface-form shift. Around 99% of the questions
in each split begin with a form classified as \`what\`. Prefixes do not estimate
the distribution of semantic intents. The devtest answer columns in joint
summary tables are empty by design.

## Definitions and provenance

- Normalize text with NFKC, whitespace collapse, and casefold for matching.
  Count Unicode alphanumeric tokens with internal apostrophes or hyphens.
  Character counts are Unicode code points after NFKC and whitespace collapse.
  Report population SD and linear-interpolated percentiles.
- Keep QA coverage, unique image paths and unique file bytes as different
  denominators. The JPEG decoder fully reads pixels and applies EXIF orientation.
  Image quality uses grayscale luminance and contrast after resizing to fit
  within 224 × 224 pixels. The Laplacian variance flags low detail and is sensitive
  to texture and scale. Quantile cutoffs are fitted on decoded train paths.
- The pHash uses a 32 × 32 grayscale DCT and the median of the 63 AC coefficients
  from the top-left 8 × 8 block. Treat the threshold as a candidate-generation rule. Visual review
  was performed on the full set of 21 cross-split candidates at this threshold.
- The reproducible train sample contains 100 random QA and 20 targeted
  outliers. [Train protocol review](labeled/annotations/train_review_v0.1.md)
  records boundary cases. A first pass on 12 selected dev worksheet rows
  applies v0.1 after reviewing train. [Dev pilot worksheet](labeled/annotations/dev_review_v0.1.csv)
- The run uses seed 42, Python 3.11.18 for the CPU notebooks and Python 3.12.14
  for GPU inference. The full input fingerprints, installed versions, field
  projection, and counts are recorded in the JSON provenance files.
- The organizer's data use is subject to the
  [participation and dataset terms](https://mmcultureqa-semeval27.github.io/participate/).

## CLIP coverage and resume

The RTX 3050 Laptop GPU completed the visual run with FP16 at batch 8.
The 32-image pilot succeeded and its vectors carried into the full run.
The full extraction produced 11,967 additional vectors in 442.1 seconds of
wall time, including 271.8 seconds inside the timed preprocessing and
forward batches. Peak PyTorch allocated memory was 194.4 MiB and peak
reserved memory was 208.0 MiB. These allocator counters are process metrics.

Validated 11,999 finite, 512-dimensional float32 vectors and observed a
maximum L2 norm deviation of 1.2e-7. The full manifests account for 12,000
paths and one shared content hash in dev. A clean-run copy of the cache
processed the complete manifest on resume with 11,999 cache hits, zero
new vectors, and zero failed paths.
[Full extraction](embeddings/full_summary.json) ·
[Resume evidence](embeddings/resume_validation.json)

## Visual neighborhoods and split shifts

PCA, K-means, and cosine UMAP used 10,000 train vectors for fitting. The
fitted models supplied coordinates and assignments for the 999 distinct dev
and 1,000 devtest vectors. The two PCA axes account for 12.64% of train variance.
Using the 2,000-item train silhouette sample and three seeds, K-means selected
four clusters. The mean silhouette was 0.0462 and mean pairwise ARI was 0.9905.
The grouping is stable across those seeds and has weak separation in the
original normalized embedding space.

| Cluster | Train | Dev | Devtest | Themes visible in the reviewed sheets |
|---|---:|---:|---:|---|
| 0 | 19.80% | 15.92% | 17.40% | Skylines, modern towers, coastal city views |
| 1 | 30.50% | 35.34% | 31.50% | Built environments, stone buildings, ruins, and monuments |
| 2 | 31.22% | 24.62% | 24.00% | Crowds, people at events, and flags |
| 3 | 18.48% | 24.12% | 27.10% | Crafts, merchandise, decorated objects, and indoor views |

Themes describe representative and random exemplars. Outlier rows include
archival scans, event graphics, sports images, and product-style images.
Cluster 3 gained 8.62 percentage points from train to devtest and cluster 2
lost 7.22. Total variation in four-cluster share was 0.1048 for dev versus
train and 0.0962 for devtest versus train. Median distance to a train centroid
rounded to 0.681, 0.683, and 0.682 in train, dev, and devtest respectively.
These descriptive differences can inform future evaluation slices. The
cluster shares cannot estimate cultural or national composition.

[Cluster metrics](comparison/clusters/clustering_summary.json) ·
[Selection grid](comparison/clusters/selection_metrics.csv) ·
[PCA](comparison/figures/pca_splits_scatter.pdf) ·
[UMAP](comparison/figures/umap_splits_scatter.pdf)

## Validation

The tested visual dependencies were UMAP 0.6.0 and PyNNDescent 0.7.0.
The UMAP layout selection is explicit for reproducibility. An exhaustive
Hamming-distance cross-check reproduced all 121 distinct-content pHash pairs.
The test suite passed 15 cases. The symlink escape fixture was skipped because
creating a symlink requires elevated Windows privileges in this environment.
The local `executed_notebooks/` directory retains the four clean-kernel runs.
The [validation record](validation.json) reconciles K-means predictions and
exported tables for all 11,999 vectors, verifies fit counts, and checks the
figure and contact-sheet files. The independent PCA comparison uses an absolute
tolerance of 1e-5 for float32 numerical differences between fit and transform.
The first and final clustering runs produced identical selection metrics and
cluster proportions. The coordinate-inclusive assignment CSVs have different
checksums across those runs. The final output pins the UMAP layout option.
