# Multimodal Cultural Question Answering

SemEval 2027 MMCultureQA · Task 2 Textual Visual QA · English/MENA (qa_mena_en)

The system answers written English questions about images. Phase 1 has public devtest leaderboard scores and saved predictions for seven zero-shot configurations.

## Local Conda setup

Use this Python 3.11 environment for data checks, submission validation, and tests. The Colab notebooks manage GPU inference dependencies separately using [requirements.txt](requirements.txt).

From the repository root in PowerShell, with Conda available:

~~~powershell
$env:CONDA_PKGS_DIRS = Join-Path (Resolve-Path ..).Path ".phase1-tools/conda-pkgs"
conda env create --prefix ../.phase1-tools/conda-envs/mmcultureqa --file environment.yml
$mmcqaEnv = (Resolve-Path ../.phase1-tools/conda-envs/mmcultureqa).Path
$env:MMCQA_TEST_DATA = (Resolve-Path data/mmcqa).Path
$testTemp = Join-Path (Resolve-Path ../.phase1-tools).Path ("pytest-conda-" + [guid]::NewGuid().ToString("N"))
conda run --prefix $mmcqaEnv python -m pytest -q --basetemp $testTemp
~~~

The environment lives beside the checkout, on drive E on the current machine. For the official checker tests, keep the [organizer checkout](https://github.com/mmcultureqa-semeval27/mmcultureqa) at ../mmcultureqa or set MMCQA_TEST_OFFICIAL.

## Dataset

The local copy comes from the [pinned organizer release](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27/tree/41c0b5b285778c1bbefceb14bacae683fcacfe9b). All three Parquet checksums match the release and all 12,000 rows have a matching JPEG.

| Split | Questions | Reference answers |
| --- | ---: | --- |
| train | 10,000 | Yes |
| dev | 1,000 | Yes |
| devtest (public) | 1,000 | No |

The Git-ignored data/mmcqa directory contains:

- **rows/** — qa_mena_train_en.parquet, qa_mena_dev_en.parquet, and qa_mena_devtest_en.parquet.
- **images/** — extracted JPEGs. Resolve each row's image path relative to data/mmcqa.
- **archives/** — the dev and devtest ZIPs moved from the Hugging Face cache.

## Phase 1 Colab workflow

Choose the notebook for the allocated GPU: [T4](notebooks/01_zeroshot_T4.ipynb), [L4](notebooks/02_zeroshot_L4.ipynb), or [A100](notebooks/03_zeroshot_A100.ipynb). The notebooks default to the phase1-colab branch and print the checkout commit. They fetch the dataset in Colab and store results and resume journals on Drive. Run one notebook at a time against the same Drive results folder.

| Stage | Items | Purpose |
| --- | ---: | --- |
| smoke (default) | 20 labelled dev | Check generation, latency, and VRAM |
| screening | 200 labelled dev | Compare configurations on the same questions |
| full-dev | 1,000 labelled dev | Evaluate with the official scorer |
| devtest | 1,000 public questions | Export predictions for leaderboard scoring |

The dev stages use nested samples shuffled with seed 42. The benchmark uses greedy generation with a 64-token cap and each model's processor and chat template. Set MODELS to choose configurations and PRECISION_OVERRIDES to change precision. Set CU_PER_HOUR and PRIOR_CU to reflect the Colab rate and usage outside the notebook. GPU profiles are in [configs](configs/).

To check a saved prediction against every public devtest ID:

~~~powershell
conda run --prefix $mmcqaEnv python ../mmcultureqa/format_checker/check_format.py --pred results/predictions/prediction_Qwen3.6-27B.json --lang en --ids data/mmcqa/rows/qa_mena_devtest_en.parquet
~~~

## Recorded public devtest results

| Model | GPU | Precision | BERTScore F1 |
| --- | --- | --- | ---: |
| Qwen3.6-27B | L4 | NF4 | **0.829986** |
| Qwen3.8-27B | L4 | NF4 | 0.821187 |
| Qwen3-VL-8B-Instruct | T4 | NF4 | 0.820864 |
| Qwen3-VL-4B-Instruct | T4 | NF4 | 0.820047 |
| Qwen3.5-9B | T4 | NF4 | 0.818256 |
| InternVL3_5-8B-HF | T4 | INT8 | 0.785399 |
| Qwen2.5-Omni-3B | T4 | NF4 | 0.741957 |

All seven runs report 100% coverage. These public leaderboard scores use the devtest split. The local full-dev stage evaluates on labelled dev. See [full metrics](results/zeroshot_results.csv), [saved predictions](results/predictions/), and [benchmark source](src/).

Error analysis, prompt experiments, retrieval, and model adaptation are later phases.

The provisional [annotation v0.2 protocol](annotation/README.md) defines the two-pass workflow and offline validator for English MENA Train and Dev.

[Official task and evaluation](https://mmcultureqa-semeval27.github.io/tasks/) · [Participation guide](https://mmcultureqa-semeval27.github.io/participate/)
