# Architecture and task navigation

Choose the row for the symptom or deliverable. Paths are relative to the repository root. The [README](../README.md) owns environment setup, stage selection and Colab commands.

| Task | Start here | Follow the data and verify |
| --- | --- | --- |
| Select a model, GPU or stage | [GPU notebooks](../notebooks/) and [T4, L4, A100 profiles](../configs/) | The notebook selects a profile and invokes [benchmark orchestration](../src/benchmark.py). Inspect model revisions and precision in the selected YAML. Verify the notebook checkout branch and commit before attributing a run. |
| Diagnose input selection or generation | [Data loader](../src/data_loader.py) | Split rows, ID selection and image resolution feed [inference](../src/inference.py) with the [model loader](../src/model_loader.py). Inspect the stage, processor and generation settings together. [Benchmark tests](../tests/test_phase1.py) |
| Diagnose resume, export or scoring | [Benchmark](../src/benchmark.py) | [Worker output](../src/worker_output.py) relays progress. [Artifacts](../src/artifacts.py) handles journals, prediction export and leaderboard aggregation. [Evaluation](../src/evaluation.py) calls the organizer checker and labelled-dev scorer. Compare [saved predictions](../results/predictions/) to [recorded metrics](../results/leaderboard.csv). |
| Investigate split quality or visual overlap | [EDA runbook and evidence](../results/eda/README.md) | Local Parquet rows and JPEGs feed [EDA notebooks 01–04](../notebooks/eda/). In [src/eda](../src/eda/), common, statistics and images handle loading, text and image checks. Embeddings cache CLIP vectors by content. Clustering fits on Train and transforms the other splits. Generated tables and vectors may exist only locally. [Core tests](../tests/test_eda_core.py) · [Visual tests](../tests/test_eda_visual.py) |
| Change or evaluate an annotation field | [Annotation protocol](../annotation/README.md) | [Registry, codebook and schemas](../annotation/taxonomy/) define v0.2. [Pass-specific prompts](../annotation/prompts/) consume the projected fields. The caller attaches the trusted sample ID to each separate pass record. [Validator](../annotation/validator.py) checks records and schema consistency. [Validator tests](../tests/test_annotation_validator.py) |
| Interpret a pilot or design the next comparison | [Research report](../output/pdf/MMCultureQA_Task2_English_Research_Report.pdf) | §§3–9 document measurements, pilot conditions and audit design. §§10–14 describe hypotheses, costs and research gates. Consult [ROADMAP](ROADMAP.md) before treating a proposed comparison as a deliverable. |

The [EDA annotation helper](../src/eda/annotation.py) belongs to the exploratory v0.1 worksheet workflow. The v0.2 protocol lives under [annotation](../annotation/). The [local environment](../environment.yml) and [Colab dependencies](../requirements.txt) serve different runtimes.

Update when entry points, module responsibilities, data boundaries or test locations change. Keep run commands in the owning runbook.
