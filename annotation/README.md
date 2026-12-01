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
root. An existing environment can install `jsonschema>=4.18` separately.

```sh
python -m annotation.validator --check-schemas
python -m annotation.validator --pass a work/pass_a.json
python -m annotation.validator --pass b work/pass_b.jsonl
python -m pytest -q tests/test_annotation_validator.py
```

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
