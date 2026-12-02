# MMCultureQA annotation v0.2

This provisional protocol covers the English MENA Train (10,000) and Dev
(1,000) splits. It follows §§4–6 of the
[research report](../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf).
The protocol uses the [EDA review](../results/eda/README.md) as design input. The
older EDA worksheet, draft taxonomy and exploratory labels use v0.1.

## Choose the pass

| Pass | Sample input | Annotation output |
| --- | --- | --- |
| A | Image and question | Subject taxonomy, intent, skills, image and evidence fields, supported country attribution |
| B | Image, question and reference answer | Required claims, evidence and support per claim, incidental reference details, answerability and reference uncertainty |

1. Use the [taxonomy registry](taxonomy/taxonomy_v0.2.json),
   [codebook](taxonomy/codebook_v0.2.md) and matching
   [Pass A](prompts/pass_a_prompt.txt) or [Pass B](prompts/pass_b_prompt.txt)
   prompt. For a Pass A session, use the codebook sections before “Reference
   claims and answerability”. The example table is for protocol development.
2. For a Python workflow, call `prepare_input("a", row)` or
   `prepare_input("b", row)` from `annotation.validator`. The source row
   uses the dataset's `image`, `question` and `answer` keys. To resolve the
   image from a local dataset path, use
   `src.eda.common.validate_safe_image_path` with the data root and supply the
   resolved image to the annotator. The function projects the sample fields.
   The caller retains the ID locally.
3. Complete and save A before opening the reference for B. Attach the trusted
   dataset `sample_id` to each annotation record. Use separate JSON or JSONL
   files for A and B and join by `sample_id` when comparing records. A is the
   original, blind assessment and B records the reference assessment.

## Validate locally

Use the [repository Conda environment](../environment.yml) from the repo
root, or install the CPU-only annotation dependencies in a dedicated Python
environment without modifying GPU packages:

```sh
python -m pip install -r annotation/requirements.txt
```

Validate schemas, exported JSON/JSONL records, and the annotation test suite:

```sh
python -m annotation.validator --check-schemas
python -m annotation.validator --pass a work/pass_a.json
python -m annotation.validator --pass b work/pass_b.jsonl
python -m pytest -q tests/test_annotation_validator.py tests/test_annotation_sampling.py tests/test_annotation_app.py
```

## Local annotation app (two-pass workspace)

The local Streamlit workspace (`annotation/app.py` and `annotation/store.py`)
operates on the Git-ignored frozen manifest directory
(`results/annotation/sampling_v0.2`) produced by Task 1 (`annotation/sampling.py`)
containing `audit.jsonl`, `pilot_round_1.jsonl`, `pilot_round_2.jsonl`,
`exclusion_provenance.json`, and `freeze_metadata.json` (300 unique labeled
`train`/`dev` IDs; `devtest` is excluded), paired with local dataset files under
`data/mmcqa/rows/qa_mena_{train,dev}_en.parquet` and `data/mmcqa/images/`.

### Task 1 sample design and frozen manifests

- **Stratification and allocation:** 8 strata crossing the 4 Train-fit visual
  clusters (`cluster_0`–`cluster_3`) with EDA image quality risk (`clear` vs.
  `flagged` across the 6 EDA quality flags), using a `min(2, N_h)` floor per
  stratum plus Hamilton largest-remainder allocation with iterative capacity
  capping (seed `20261201`).
- **Exclusions and near-duplicate separation:** Prior exposed Train/Dev IDs and
  their exact-SHA-256 / perceptual-hash (`pHash <= 6` Hamming distance)
  connected-component groups are excluded before sampling. **Devtest is
  excluded** (never read or sampled).
- **Targets and verified freeze:** Generates **240 Independent Audit** items
  (**192 Train, 48 Dev**) and **60 Train Pilot** items (**30 Pilot Round 1 +
  30 Pilot Round 2**, drawn from Train after excluding exposed and audit
  groups). The default freeze at `results/annotation/sampling_v0.2` was
  generated and verified with `python -m annotation.sampling` and `--verify`
  against pinned dataset revision `41c0b5…` (eligible frame: **9,754 Train +
  969 Dev**; **277 excluded**).
- **Locked manifest files (`results/annotation/sampling_v0.2/`):**
  `audit.jsonl`, `pilot_round_1.jsonl`, `pilot_round_2.jsonl`,
  `exclusion_provenance.json`, and `freeze_metadata.json`.
- **Probability scope:** Inclusion probabilities and design weights estimate
  only the **eligible unexposed Train/Dev frame** (excluding prior-exposed and
  near-duplicate-linked items, and excluding Devtest). Pilot Round 1 and Pilot
  Round 2 probabilities are **conditional** on the remaining Train pool after
  excluding exposed and audit groups.

1. **Generate and verify frozen manifests** (Task 1 sampler CLI; defaults to
   `results/annotation/sampling_v0.2`):

   ```sh
   python -m annotation.sampling
   python -m annotation.sampling --verify
   ```

2. **Launch the local annotation app** (loopback only):

   ```sh
   python -m streamlit run annotation/app.py --server.address 127.0.0.1
   ```

   Optional path arguments may be passed after `--` (shown with their defaults):

   ```sh
   python -m streamlit run annotation/app.py --server.address 127.0.0.1 -- \
     --manifest-dir results/annotation/sampling_v0.2 \
     --data-dir data/mmcqa \
     --db-path results/annotation/runtime/annotation.sqlite3 \
     --export-dir results/annotation/exports
   ```

   Pass `--allow-archived-protocol` (or choose the UI recovery action) to reopen
   an existing SQLite database using the exact archived protocol bytes stored in
   the database if on-disk protocol files later change.

3. **Workflow, blindness, and audit gate**:

   - Start in **Pilot Round 1** and **Pilot Round 2** (`pilot_round_1`,
     `pilot_round_2`). **Human Audit** (`audit`) is visible in the batch
     selector, but audit annotation remains blocked at both the UI and SQLite
     store layers until both pilot rounds are 100% completed and an explicit
     reviewer protocol freeze is persisted.
   - **Pass A** reads only the Arrow column projection `("id", "image", "question")`
     via `prepare_input("a", row)` and never invokes the reference loader or
     retains manifest risk strata or model labels in session state or widgets.
     The Pass A codebook pane displays only sections preceding *Reference claims
     and answerability* alongside the vetted synthetic Pass A example below.
   - Locking **Pass A** validates against `pass_a_schema.json` and makes the
     Pass A record durably immutable in SQLite. Only after that lock can
     **Pass B** read the selected sample's reference answer.
   - Use the independent per-sample feedback panel to log pilot calibration notes
     without altering the schema-validated Pass A or Pass B JSON records.

### Timing, concurrency, and export caveats

- **Active elapsed timing:** Per-pass `elapsed_seconds` estimates the time a
  draft is open in a connected session. The app checks in every 15 seconds and
  caps individual intervals at 60 seconds. This measure can include idle time
  with the connected tab open.
- **Single-tab editing & CAS protection:** Avoid editing the same sample in
  multiple browser tabs simultaneously. Every SQLite save and stage transition
  checks a compare-and-swap (CAS) version token. A stale write preserves the
  database record, keeps the unsaved widget input, and offers reload or retry.
- **Single-snapshot paired exports:** Exports read from a single SQLite
  transaction, include only completed `(Pass A, Pass B)` pairs with identical
  ordered `sample_id`s and zero duplicates, and validate every record against
  its bound schema before download. Download the paired ZIP (`pass_a.jsonl`,
  `pass_b.jsonl`, `feedback.jsonl`, `export_manifest.json`) or the matching
  individual JSONLs from the same prepared snapshot, then verify exported
  files with `python -m annotation.validator --pass a/b`.

Provide one object in a `.json` file or one object per nonblank line in a
`.jsonl` file. Each record carries `sample_id`, `taxonomy_version` equal to `"0.2"`
and `pass` equal to `"A"` or `"B"`. Invalid records cause a nonzero exit.
Use the record line and field path in the diagnostic to locate each issue. Use
`python -m annotation.validator --write-schemas` after an intentional taxonomy
or schema design edit, then review the schema diff and run the tests.
The [A schema](taxonomy/pass_a_schema.json) validates domain–subcategory pairs
by itself. The [B schema](taxonomy/pass_b_schema.json) validates the
reference assessment independently.

### Small synthetic records

Pass A for a plain dish question:

```json
{
  "sample_id": "example",
  "taxonomy_version": "0.2",
  "pass": "A",
  "domain": "food_beverage",
  "subcategory": "dish_beverage",
  "intent_primary": "identification",
  "intent_secondary": null,
  "compound": false,
  "skills": ["visual_perception"],
  "evidence": ["direct_visual"],
  "evidence_notes": "A serving of sliced fruit is visible.",
  "country": {"name": null, "attributed_to": null, "source": "none", "basis": null},
  "image_attributes": {"type": "photo", "subject_count": 1, "flags": []}
}
```

Pass B for the same question with a matching reference:

```json
{
  "sample_id": "example",
  "taxonomy_version": "0.2",
  "pass": "B",
  "answer_type": "name",
  "required_claims": [
    {
      "claim": "The serving is sliced fruit.",
      "evidence": ["direct_visual"],
      "support": "grounded",
      "notes": "The slices are visible on the plate."
    }
  ],
  "extra_reference_details": [],
  "answerability": "answerable",
  "reference_uncertainty": "none_observed",
  "disagreement_notes": null
}
```

## Design choices and research handoff

- The registry gives the report's categories stable machine-readable codes.
  A known domain can use its own `unknown` subcategory.
  `other_or_unknown/out_of_scope` means the subject is clear and outside the
  taxonomy. `other_or_unknown/unknown` means the subject is unresolved.
- v0.1 Cultural knowledge, Historical knowledge and Geographical knowledge
  map to `cultural_historical_geographical_knowledge`. The report's illustrative
  shortcuts `read_text` and `entity_linking` map to Visual perception and
  Entity recognition. OCR is also captured as an evidence type.
- The report's evidence and answer fields are operationalized with an
  explicit country referent and basis, and with claim-level evidence, support,
  and uncertainty. Image type, count and quality flags record observable
  attributes. In Train example `56714b1b…`, the original image label names
  extra virgin olive oil. The label supports the oil type and leaves the
  complete preservation process open.
- The validator checks structure, taxonomy membership and local consistency.
  Annotation accuracy, claim truth, country corroboration and readability
  judgments still need review. Treat the example decisions as provisional.
- The next research step is two separate rounds of 30 Train items to refine
  the codebook. Freeze the protocol before the independent, stratified
  **Human Audit of 240 samples (192 Train and 48 Dev)**. Track Train example
  IDs and Dev rows already used for protocol development. Use independent
  items for the audit, separating near-duplicate groups from development
  examples. Devtest is excluded from this annotation protocol.
