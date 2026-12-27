# MMCultureQA annotation v0.2

This provisional protocol covers `qa_mena_en` in SemEval-2027 Task 6, Task 2
(Textual Visual QA). Use Train for optional protocol calibration and its portion of the
independent audit. Use the 1,000-item labeled Dev split, which has official
reference answers, for bulk labeling and error analysis after the audit. Devtest
is outside this annotation protocol. The original design draws on §§4–6 of the
[research report](../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf).
The protocol uses the [EDA review](../results/eda/README.md) as design input. The
older EDA worksheet, draft taxonomy and exploratory labels use v0.1.

## Contents

1. [Quick start](#1-quick-start)
2. [Sampling and frozen manifests](#2-sampling-and-frozen-manifests)
3. [Pilot and audit workflow](#3-pilot-and-audit-workflow)
4. [Progress and exports](#4-progress-and-exports)
5. [Validation and examples](#5-validation-and-examples)
6. [Design choices and research handoff](#6-design-choices-and-research-handoff)

## 1. Quick start

From the repo root in an active Python 3.11 environment, use the local Train and
Dev Parquet files and extracted images under `data/mmcqa/`. The sampler also
needs the existing EDA outputs under `results/eda/`. [Dataset layout](../README.md#61-dataset) · [EDA runbook](../results/eda/README.md)

```sh
python -m pip install -r annotation/requirements.txt
python -m annotation.sampling --verify
python -m streamlit run annotation/app.py --server.address 127.0.0.1
```

Use the existing frozen manifests for this study and verify them before launch.
Open the local URL and select **Gán nhãn thủ công → Human Audit · Train + Dev**.
The sampler and app run on CPU. Check the database path before resuming. The
[recorded freeze and progress](../docs/STATUS.md#human-audit-progress) belong
to one local database. A fresh database has its own state.

### 1.1 Local paths and options

| App argument | Default path |
| --- | --- |
| `--data-dir` | `data/mmcqa/` |
| `--manifest-dir` | `results/annotation/sampling_v0.2/` |
| `--db-path` | `results/annotation/runtime/annotation.sqlite3` |
| `--export-dir` | `results/annotation/exports/` |

Pass app arguments after `--`. For example, use a separate database for a test session.

```sh
python -m streamlit run annotation/app.py --server.address 127.0.0.1 -- --db-path results/annotation/runtime/smoke.sqlite3
```

If local protocol files later change, `--allow-archived-protocol` or the app's
recovery action can reopen the exact protocol snapshot saved in SQLite.

## 2. Sampling and frozen manifests

| Set | Train | Dev | Manifest |
| --- | ---: | ---: | --- |
| Pilot Round 1 | 30 | 0 | `pilot_round_1.jsonl` |
| Pilot Round 2 | 30 | 0 | `pilot_round_2.jsonl` |
| Human Audit | 192 | 48 | `audit.jsonl` |

- The audit draws without replacement using seed `20261201`. Each split has
  eight strata formed from four Train-fit visual clusters and two quality
  levels. `flagged` means at least one of the six EDA image quality flags is set.
  The sampler applies a `min(2, N_h)` floor per stratum and allocates the rest
  with Hamilton largest remainder, capped at stratum capacity.
- The sampler excludes prior-exposed Train and Dev IDs and their connected
  exact-SHA-256 and pHash groups (Hamming distance ≤ 6). It draws the pilot
  after excluding audit groups. Devtest is outside the sampling frame.
- The verified local freeze excluded **277 IDs**, leaving **9,754 Train and
  969 Dev** QA rows eligible for the audit. Audit weights represent this
  eligible frame. Pilot probabilities are conditional on the Train groups
  left after the audit draw.

The private repository tracks only the five frozen sampling files: the three manifests plus
`exclusion_provenance.json` and `freeze_metadata.json`. The manifests record
the seed, dataset revision, strata, inclusion probabilities and weights.
Verify the locked set with `python -m annotation.sampling --verify`.

## 3. Pilot and audit workflow

The manual workspace runs locally. Open **Hướng dẫn** for the overview or
**Gán nhãn thủ công** to work. The default batch is **Human Audit · Train + Dev**.

1. **Check the freeze.** The sampling freeze fixes the IDs. A separate reviewer
   freeze binds the working protocol to those manifests. If the audit is locked
   on a new workspace, the reviewer enters a note, checks the confirmation and
   selects **Lưu freeze protocol và mở Human Audit**. The two 30-item Train
   pilots are optional. SQLite records the completed pairs in each round at
   freeze time, even when both counts are zero. Resume an existing freeze as is.
2. **Choose a queue.** Select the assignee tab or **Người gán nhãn** on older
   Streamlit versions. Positions follow the frozen manifest in order.

   | Queue | Audit positions | Items |
   | --- | --- | ---: |
   | Hiển | 1–120 | 120 |
   | Phát | 121–240 | 120 |

3. **Resume.** Select **Tiếp tục mẫu chưa xong** in that queue. Drafts remain
   tied to the original sample IDs in the configured SQLite database. The
   assignment divides the workload. It does not provide two ratings per item
   or sync separate databases.

### Vietnamese help and country verification

- **Tra nhãn Pass A** and **Tra nhãn Pass B** appear beside the relevant form
  and in **Hướng dẫn**. The [lookup tables](label_guide_vi.json) give the original
  code, Vietnamese label, usage and example. Both passes share the evidence group.
- Both passes retain the English question and display the matching Vietnamese
  translation underneath. The [pilot](question_translations_vi.json) and
  [audit](question_translations_audit_vi.json) dictionaries use the SHA-256 of
  the exact UTF-8 English text. Repeated questions share a translation. If no
  match exists, read the English original.
- In Pass A, **Tra cứu quốc gia** opens an offline directory of flags, names,
  capitals or administrative centers and symbols. A flag can identify the
  country represented. The location of the photo needs separate evidence.
- To defer an uncertain case, select **Có manh mối nhưng chưa nhận diện được**,
  choose at least one clue type, describe the observation and select
  **Đánh dấu cần xác minh và chuyển câu tiếp theo**. Reopen it under
  **Cần xác minh quốc gia**. Complete the attribution fields or choose `none`
  for insufficient evidence, then select **Đã xử lý xác minh**. Pending review
  blocks the Pass A lock. Clues and notes stay in the draft.

### Complete a pair

| Pass | Sample input | Annotation output |
| --- | --- | --- |
| A | Image and question | Subject taxonomy, intent, skills, evidence, supported country attribution and image attributes |
| B | Image, question and reference answer | Required claims, claim-level evidence and support, incidental reference details, answerability and reference uncertainty |

1. Complete blind Pass A using only the image and question. Use the relevant
   codebook sections and synthetic example. Resolve any pending country review.
2. Select **Khóa Pass A và mở đáp án (Pass B)**. The app validates and locks
   Pass A in SQLite before loading the reference.
3. Separate required claims from incidental details, assess support and
   answerability, then select **Hoàn tất Pass B**. Record ambiguous cases in
   **Góp ý hiệu chỉnh và lịch sử mẫu**. Keep the frozen protocol unchanged.

For a Python workflow, use the matching prompt and prepare the source row with
`prepare_input("a", row)` or `prepare_input("b", row)` from
`annotation.validator`. For Pass A use only codebook sections before
“Reference claims and answerability”. Resolve the image path with
`src.eda.common.validate_safe_image_path`, attach the trusted `sample_id` to
each saved record, and join the two pass files by `sample_id`. [Taxonomy registry](taxonomy/taxonomy_v0.2.json) · [Codebook](taxonomy/codebook_v0.2.md) · [Pass A prompt](prompts/pass_a_prompt.txt) · [Pass B prompt](prompts/pass_b_prompt.txt)

### 3.1 Model calibration and audit

Compare these open-weight image models through DeepInfra.

| Model ID | Total parameters | Active parameters |
| --- | ---: | ---: |
| `XiaomiMiMo/MiMo-V2.6-Flash` | 309B | 15B |
| `Qwen/Qwen3.5-397B-A17B` | 397B | 17B |

These candidates apply to annotation. Qwen3.6-27B remains a QA baseline, and
the paired Train experiment retains its existing configuration.

1. Keep both optional Train pilot sets separate from the audit. The current
   [reviewer freeze](../docs/STATUS.md#human-audit-progress) preceded any
   completed pilot pairs. Document this limitation when reporting results.
   Any later live Train comparison needs locked human labels, separate
   approval and the same Train IDs for both candidates. Keep cost-pilot
   outputs and model suggestions hidden until human labels lock. Taxonomy
   or schema changes require approval.
2. Use the same 192 Train and 48 Dev audit IDs and the same frozen protocol for
   both candidates. Keep model suggestions hidden from the human auditor. Score
   each model against the human labels. Use the audit only for evaluation and
   model selection. Any later protocol revision needs a fresh independent audit
   before its scores can support qualification.
3. Report schema-valid counts and rates for both passes, domain accuracy,
   subcategory macro-F1, and accepted country-label precision with coverage.
   Show the relevant numerators and denominators, including audit items
   attempted, country labels emitted and country labels accepted as correct.
   Report actual billed token counts and cost, request latency, and the
   uncertainty called for in the [research roadmap](../docs/ROADMAP.md).
   Apply the roadmap's existing thresholds to each model. If neither qualifies,
   stop before bulk annotation and report the blocker.

For every model run, Pass A receives only the image and question as sample inputs.
Pass B may additionally receive the official reference answer. Keep all Pass A
requests free of reference content.

#### API Cost Pilot

Start the [annotation app](#1-quick-start) and choose **API Cost Pilot** under
**Không gian làm việc** in the sidebar. Change the seed to preview 10 unique English–MENA
Train IDs sampled from Pilot Rounds 1 and 2. Adjust the preview token assumptions
to estimate the cost for each model. The input assumption includes image tokens.

Set `DEEPINFRA_API_KEY` in the app process environment or in the top level of your
user-level Streamlit `%USERPROFILE%\.streamlit\secrets.toml` on Windows.
For a custom secrets file, pass `--secrets.files "E:/Private/MMQA/secrets.toml"`
as a Streamlit option before any app arguments.
**Chạy pilot thật · tối đa 40 request có tính phí** sends the same 10 images and questions
to both models using the existing prompts, codebook sections, taxonomy and
JSON schemas. Pass A is blind. The runner validates Pass A and persists it
under the pilot's `records/` directory before loading the official Train
reference for that model and ID. Pass B uses the same image and question, plus
that reference. If Pass A fails, the report records Pass B as blocked.
The app verifies the frozen dataset and selected images against the recorded
Train image hashes before it sends any requests. The organizer allows hosted
open-weight inference for this non-commercial research dataset.
[Participation rules](https://mmcultureqa-semeval27.github.io/participate/) ·
[Dataset card](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27/blob/main/README.md)

Choose **Strict A+B · Báo cáo gốc** for the original run. It uses the same default
seed and reserves `results/annotation/api_cost_pilot/live-strict-ab/` when the
Run button is clicked. **Lượt thử structured schema** and **Báo cáo live cũ**
open the saved reports in `live-structured/` and `live/`, respectively. Use
**Strict A+B · Báo cáo chạy tiếp** for the consolidated report after a resume.
An individual transport or transient server error blocks Pass B for that
`(model, split, sample_id)` pair without stopping the other model or remaining
samples. Auth/billing (`401`/`402`/`403`) and model/config mismatches stop the
run and remain stopped on resume; `429` rate limits, repeated consecutive
transport errors, report/ledger write errors, or reaching the cumulative
40-attempt cap also stop safely without auto-retry. Only safe exception class
names are stored, never raw messages or keys. Each original run has one
canonical resume directory (`live-strict-ab-resume/`), one lock file, and one
cumulative attempts ledger; alternate resume paths and missing or regressed
checkpoints are rejected before any POST. Pre-POST dispatch reservations count
toward the 40-attempt cap and display as `unknown` if interrupted, even when no
work remains to resume. Pass B loads the reference only after Pass A passes
schema validation and matches its run-bound record hash. Before resuming in the
app, review the planned model/ID/Pass preview and max request count; under the
run lock, any plan hash drift blocks dispatch and requires re-confirmation.
The pilot requests `reasoning_effort: "none"` for both models. Output caps are
1,024 tokens for A and 2,048 for B. Both passes request strict `json_schema`
decoding for their fields and types. The full protocol schema still validates
each record locally, including uniqueness and conditional requirements.
Failure diagnostics record the JSON/response category or trusted schema
paths and keywords. The reports omit rejected model content.
[DeepInfra reasoning](https://docs.deepinfra.com/chat/reasoning) ·
[DeepInfra structured outputs](https://docs.deepinfra.com/chat/structured-outputs)

Costs use DeepInfra's `usage.estimated_cost` when
available or standard list rates checked on 2026-12-11. If the cache count is
unavailable, the list-rate calculation assumes a cache miss. Failure costs
appear in the report where available.

For each model, the projected cost for 1,000 Dev samples is 1,000 times the mean
combined cost of a validated A+B pair. This projection needs all 10 pairs and
known costs for both passes. It estimates one model and excludes GPU fees.
Train and Dev may differ in image sizes, reference lengths and token usage.
The API Cost Pilot measures API cost and schema feasibility only and is
independent of annotation quality or audit qualification. Sample overlap alone
does not establish annotator exposure. Keep pilot outputs hidden from human
annotators until human annotations lock.
[MiMo API](https://deepinfra.com/XiaomiMiMo/MiMo-V2.6-Flash/api) ·
[Qwen API](https://deepinfra.com/Qwen/Qwen3.5-397B-A17B/api)

#### Qwen Reasoning Pilot (mock)

Open **Không gian làm việc → Qwen Reasoning Pilot · Mock** in the annotation app. **Chạy mock
smoke** simulates two Pass A requests on one synthetic Train ID. **Chạy mock
comparison** simulates 20 requests on 10 fixed synthetic Train IDs. Each button
runs only its own stage. The app displays the verified checksum and offers
downloads for the synthetic label snapshot and mock reports.

The simulated OFF and ON payloads share the image, question, existing Pass A
prompt, strict structural schema and output cap of 2,048 tokens. The local
validator enforces the full Pass A schema. ON uses a mock-only placeholder.
The demo compares domain and subcategory by exact match over all planned IDs.
Mock USD per valid record includes failed attempts and is unavailable when any
attempt cost is unknown or zero records validate. The reports contain simulated
telemetry and charges. Neither stage has a live transport.

A future paid smoke needs separate authorization and must verify the exact
Qwen endpoint accepts an image with strict schema and applies the proposed
nonzero reasoning level. A paid comparison also needs 10 independently locked
human Pass A labels, a fixed scoring contract, and separate authorization.

### 3.2 Single-model bulk Dev and error analysis

- After the audit, recommend one qualifying model and require its explicit
  model ID when launching bulk annotation for all 1,000 Dev items. The bulk
  run uses that model alone for both passes. The other candidate has no bulk
  role as an ensemble member, judge, fallback or reranker.
- Store bulk machine labels separately from human/audit labels and the official
  reference answers. The 48 Dev audit IDs also occur in bulk Dev. Their audit
  predictions remain audit artifacts.
- Scope findings to Dev error analysis. When evaluating QA answers, exclude the
  model that generated the answers from judging them. If Dev is later used for
  tuning, reserve a separate held-out subset for confirmation.

### Offline machine runner

Run these commands from the repo root in the annotation Python environment.
The demo creates one synthetic Train item and one synthetic Dev item and uses
a local fake client. It requires no network or API key.

```sh
python -m annotation.runner --mode audit --demo --dry-run --output-dir results/annotation/machine/demo
python -m annotation.runner --mode audit --demo --output-dir results/annotation/machine/demo
python -m pytest -q -ra tests/test_annotation_runner.py
```

Dry-run prints the planned IDs and models with zero requests and no output
files. The demo saves four validated pairs under `synthetic/audit/` in the
requested output directory. Repeating the command skips those pairs.
An invalid response produces a diagnostic and exit code 1. A valid Pass A
can be reused when retrying Pass B. The run metadata records the protocol
fingerprint and selected IDs. Records are grouped by model and split, keyed
by the SHA-256 of the sample ID. The runner never opens the human SQLite store.

For a single-model demo, use `--mode bulk --demo --split dev --model MODEL_ID`
with either `XiaomiMiMo/MiMo-V2.6-Flash` or `Qwen/Qwen3.5-397B-A17B`
and an explicit `--output-dir`.
That model ID only configures the fake client run. To inspect local dataset IDs,
omit `--demo` and include `--dry-run`. Audit uses the verified frozen audit
manifest, and bulk lists all 1,000 labeled Dev IDs. Devtest is rejected.
Offline runner preparation is complete. Independent of past cost-only API pilot
runs, the approval-gated live qualification smoke on already-human-labeled Train
items remains pending to verify live image input, JSON schema support, billed
tokens, and latency before live model evaluation.

## 4. Progress and exports

- SQLite stores drafts, revision history and pilot feedback. Use the queue or
  **Tiếp tục mẫu chưa xong** to continue. If two tabs edit the same draft, a
  stale save keeps the newer database record and offers recovery for the
  unsaved input.
- Per-pass `elapsed_seconds` estimates the time a draft is open in a connected
  session. The app checks in every 15 seconds and caps individual intervals at
  60 seconds. Connected idle time can contribute to the estimate.
- From a Pass B or completed item, open **Xuất các cặp hoàn tất từ một snapshot SQLite**.
  Set **Lọc theo đợt** to **Human Audit · Train + Dev** for audit-only results,
  then select **Chuẩn bị tệp xuất**. This filter covers both assignee queues
  in the current database. One SQLite snapshot supplies
  schema-validated completed pairs with matching `sample_id`s. Download the
  paired ZIP or both JSONLs from the same prepared snapshot. The ZIP also
  contains `feedback.jsonl` and `export_manifest.json`.

## 5. Validation and examples

Use **Lưu kết quả vào thư mục xuất** in the app or extract the ZIP
under `results/annotation/exports/`. From the repo root, validate the schemas
and both export files.

```sh
python -m annotation.validator --check-schemas
python -m annotation.validator --pass a results/annotation/exports/pass_a.jsonl
python -m annotation.validator --pass b results/annotation/exports/pass_b.jsonl
```

To run the offline annotation tests in a dedicated CPU environment matching
[annotation-ci.yml](../.github/workflows/annotation-ci.yml), install pytest
alongside the app dependencies:

```sh
python -m pip install pytest
python -m pytest -q -ra tests/test_annotation_validator.py tests/test_annotation_sampling.py tests/test_annotation_app.py
python -m pytest -q -ra tests/test_reasoning_pilot.py
python -m pytest -q -ra tests/test_annotation_runner.py
```

In [annotation-ci.yml](../.github/workflows/annotation-ci.yml), a layout guard
runs before test collection. On the current feature tree, CI runs shared tests
and requires both the reasoning pilot suite and the runner suite plus fake CLI
smoke check. Documented legacy `EDA` layouts lacking `annotation/api_cost_pilot.py`
run shared tests plus runner checks and explicitly skip reasoning tests.
Documented legacy `main` layouts lacking the runner and dependent features run
shared tests only and explicitly skip runner and reasoning checks.

Provide one object in a `.json` file or one object per nonblank line in a
`.jsonl` file. Each record carries `sample_id`, `taxonomy_version` equal to `"0.2"`
and `pass` equal to `"A"` or `"B"`. Invalid records cause a nonzero exit.
Use the record line and field path in the diagnostic to locate each issue. Use
`python -m annotation.validator --write-schemas` after an intentional taxonomy
or schema design edit, then review the schema diff and run the tests.
The [A schema](taxonomy/pass_a_schema.json) validates domain–subcategory pairs
by itself. The [B schema](taxonomy/pass_b_schema.json) validates the
reference assessment independently.

### 5.1 Small synthetic records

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

## 6. Design choices and research handoff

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
- Continue the stratified **Human Audit of 240 samples (192 Train and 48 Dev)**
  under the [recorded protocol](../docs/DECISIONS.md). Keep development IDs
  and their near-duplicate groups separate. Verify all 240 paired IDs against
  the frozen audit manifest before using human labels for model comparison.
  Devtest stays outside annotation.
