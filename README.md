# Multimodal Cultural Question Answering

**SemEval 2027 | MMCultureQA | Task 2 — English Track**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-blue)

## Contents

1. [Overview](#1-overview)
2. [Research roadmap](#2-research-roadmap)
3. [Repository structure](#3-repository-structure)
4. [Phase 1 zero-shot benchmarking](#4-phase-1-zero-shot-benchmarking)
5. [Evaluation and results](#5-evaluation-and-results)
6. [Getting started](#6-getting-started) · [Dataset](#61-dataset) · [Local Conda setup](#62-local-conda-setup) · [Phase 2 annotation](#63-phase-2-sampling-and-annotation)
7. [Official resources](#7-official-resources)

## 1. Overview

This repository develops and evaluates open-weight vision-language models on written English questions about images from the Middle East and North Africa (`qa_mena_en`). It contains the Colab benchmark, exploratory data analysis, and a local two-pass annotation workspace.

## 2. Research roadmap

| Phase | Status |
| --- | --- |
| 1 · Zero-shot benchmarking and EDA | Public Devtest scores and predictions are recorded for ten configurations. Local EDA produced image-quality tables and four Train-fit visual clusters. |
| 2 · Annotation and Dev error analysis | Human Audit is underway on 240 frozen IDs (192 Train, 48 Dev). The two 30-item Train pilots are optional. Compare both candidates against completed human labels. Bulk labeling of the 1,000-item Dev split depends on selecting one model that meets the audit gates. |
| 3–5 · Paired baselines, interventions and confirmation | The roadmap records the proposed experiments, evidence requirements and promotion criteria. |

See [current status](docs/STATUS.md), the [research roadmap](docs/ROADMAP.md), and the [research report](output/pdf/MMCultureQA_Task2_English_Research_Report.pdf).

## 3. Repository structure

| Path | Contents |
| --- | --- |
| [`notebooks/`](notebooks/) and [`configs/`](configs/) | Colab notebooks for T4, L4 and A100, GPU profiles, and [EDA notebooks](notebooks/eda/) |
| [`src/`](src/) | Dataset loading, inference, benchmarking, evaluation and EDA |
| [`annotation/`](annotation/) | Sampler, local Streamlit app, annotation protocol and schemas |
| [`results/`](results/) | Saved predictions, benchmark scores, [EDA findings](results/eda/README.md), and Git-ignored local annotation outputs |
| [`tests/`](tests/) | Benchmark, EDA, sampler, validator and app tests |
| [`docs/`](docs/) | Status, architecture, research decisions and active plans |

## 4. Phase 1 zero-shot benchmarking

Choose the notebook that matches your allocated GPU. Notebooks 01–03 default to cloning `main`, while `04_zeroshot_L4_extended.ipynb` defaults to cloning `EDA` (requiring the cloned branch to include the extended L4 benchmark files); all notebooks print the checkout commit, fetch the dataset in Colab, and store results and resume journals on Drive. Run one notebook at a time against the same Drive results folder.

| GPU | Notebook |
| --- | --- |
| T4 | [01_zeroshot_T4](notebooks/01_zeroshot_T4.ipynb) |
| L4 | [02_zeroshot_L4](notebooks/02_zeroshot_L4.ipynb) |
| A100 | [03_zeroshot_A100](notebooks/03_zeroshot_A100.ipynb) |
| L4 (extended) | [04_zeroshot_L4_extended](notebooks/04_zeroshot_L4_extended.ipynb) |

| Stage | Items | Purpose |
| --- | ---: | --- |
| `smoke` (default) | 20 labelled Dev | Check generation, latency and VRAM |
| `screening` | 200 labelled Dev | Compare configurations on the same questions |
| `full-dev` | 1,000 labelled Dev | Evaluate with the official scorer |
| `devtest` | 1,000 public questions | Export predictions for leaderboard scoring |

The Dev stages use nested samples shuffled with seed 42. Generation is greedy with a 64-token cap and uses each model's processor and chat template with the shared user text `f"{question}\n{PROMPT}"` (historical `Qwen2.5-Omni-3B` additionally prepends its native `OMNI_SYSTEM` system prompt). `04_zeroshot_L4_extended.ipynb` uses [l4_extended.yaml](configs/l4_extended.yaml) (Gemma 4 E4B BF16, Ministral 3 8B NF4 with empty system role, and Phi-4-multimodal BF16 in an isolated `phi4mm` worker, plus explicit-only Ministral 3 3B fallback), clones `REPO_BRANCH = "EDA"` in a clean Colab runtime (requiring branches to include the extended L4 feature), and blocks `devtest` until matching-protocol `smoke` passes. Set `MODELS` and `PRECISION_OVERRIDES` to select configurations. Set `CU_PER_HOUR` and `PRIOR_CU` to reflect the Colab rate and usage outside the notebook. [GPU profiles](configs/)

## 5. Evaluation and results

Recorded public Devtest scores, ordered by BERTScore F1. All ten prediction files cover the 1,000 public Devtest IDs. Local `full-dev` scoring uses the separate labelled Dev split. [Score records](results/zeroshot_results.csv) · [Leaderboard](results/leaderboard.csv) · [Saved predictions](results/predictions/)

| Model | GPU | Precision | BERTScore F1 |
| --- | --- | --- | ---: |
| Qwen3.6-27B | L4 | NF4 | **0.829986** |
| Qwen3.8-27B | L4 | NF4 | 0.821187 |
| Qwen3-VL-8B-Instruct | T4 | NF4 | 0.820864 |
| Qwen3-VL-4B-Instruct | T4 | NF4 | 0.820047 |
| Qwen3.5-9B | T4 | NF4 | 0.818256 |
| Ministral-3-8B-Instruct-2512-BF16 | L4 | NF4 | 0.810673 |
| gemma-4-E4B-it | L4 | BF16 | 0.803794 |
| InternVL3_5-8B-HF | T4 | INT8 | 0.785399 |
| Qwen2.5-Omni-3B | T4 | NF4 | 0.741957 |
| Phi-4-multimodal-instruct | L4 | BF16 | 0.691135 |

## 6. Getting started

### 6.1 Dataset

The local copy uses the organizer revision `41c0b5b285778c1bbefceb14bacae683fcacfe9b`. The EDA run checked coverage for all 12,000 image paths. [Pinned dataset release](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27/tree/41c0b5b285778c1bbefceb14bacae683fcacfe9b) · [EDA evidence](results/eda/README.md)

| Split | Questions | Reference answers |
| --- | ---: | --- |
| Train | 10,000 | Yes |
| Dev | 1,000 | Yes |
| Devtest (public) | 1,000 | No |

Place the extracted images under `data/mmcqa/images/` and the Parquet rows under `data/mmcqa/rows/` as `qa_mena_train_en.parquet`, `qa_mena_dev_en.parquet`, and `qa_mena_devtest_en.parquet`. Resolve each row's image path relative to `data/mmcqa`.

### 6.2 Local Conda setup

Use the Python 3.11 Conda environment for local checks and the full test suite. Colab uses a separate dependency list for inference. [Conda environment](environment.yml) · [Colab dependencies](requirements.txt)

Run from the repository root in PowerShell with Conda available.

```powershell
$env:CONDA_PKGS_DIRS = Join-Path (Resolve-Path ..).Path ".phase1-tools/conda-pkgs"
conda env create --prefix ../.phase1-tools/conda-envs/mmcultureqa --file environment.yml
$mmcqaEnv = (Resolve-Path ../.phase1-tools/conda-envs/mmcultureqa).Path
$env:MMCQA_TEST_DATA = (Resolve-Path data/mmcqa).Path
$testTemp = Join-Path (Resolve-Path ../.phase1-tools).Path ("pytest-conda-" + [guid]::NewGuid().ToString("N"))
conda run --prefix $mmcqaEnv python -m pip install -r annotation/requirements.txt
conda run --prefix $mmcqaEnv python -m pytest -q --basetemp $testTemp
```

For the checker tests, keep the organizer checkout at `../mmcultureqa` or set `MMCQA_TEST_OFFICIAL`. To check a saved prediction against every public Devtest ID with the sibling checkout, run the command below. [Organizer repository](https://github.com/mmcultureqa-semeval27/mmcultureqa)

```powershell
conda run --prefix $mmcqaEnv python ../mmcultureqa/format_checker/check_format.py --pred results/predictions/prediction_Qwen3.6-27B.json --lang en --ids data/mmcqa/rows/qa_mena_devtest_en.parquet
```

### 6.3 Phase 2 sampling and annotation

Use a Python 3.11 environment with the local Train and Dev files. Verify the existing frozen manifests before opening the app. The sampler and app run on CPU. [EDA inputs](results/eda/README.md) · [Annotation runbook](annotation/README.md)

```powershell
python -m pip install -r annotation/requirements.txt
python -m annotation.sampling --verify
python -m streamlit run annotation/app.py --server.address 127.0.0.1
```

Open **Gán nhãn thủ công → Human Audit · Train + Dev**. The reviewer must save the protocol freeze before audit labeling. Both Train pilots are optional. The [current workspace](docs/STATUS.md#human-audit-progress) already has a freeze.

Choose **Hiển** (1–120) or **Phát** (121–240) and select **Tiếp tục mẫu chưa xong**. Lock blind Pass A before opening the reference in Pass B. See the [annotation workflow](annotation/README.md#3-pilot-and-audit-workflow) for Vietnamese lookups, country verification and paired exports.

## 7. Official resources

- [Task and evaluation](https://mmcultureqa-semeval27.github.io/tasks/)
- [Participation guide](https://mmcultureqa-semeval27.github.io/participate/)
- [Organizer repository](https://github.com/mmcultureqa-semeval27/mmcultureqa)
- [Dataset repository](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27)
