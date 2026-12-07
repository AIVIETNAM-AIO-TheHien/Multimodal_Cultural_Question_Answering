# L4 Extended Zero-Shot Benchmark (Gemma 4 E4B, Ministral 3 8B, Phi-4-multimodal)

## Goal and scope

- **Observable outcome:** Add a single Colab L4 notebook ([04_zeroshot_L4_extended.ipynb](../../../notebooks/04_zeroshot_L4_extended.ipynb)) and profile ([l4_extended.yaml](../../../configs/l4_extended.yaml)) running three pinned zero-shot vision-language models in exact default order on native L4 (`bf16` compute, no offload, one subprocess per model, Drive persistence, `smoke` default, matching-protocol smoke gate before public `devtest`, 1,000-ID official checker export, no saved public Devtest scores), plus an explicit-only Ministral 3 3B fallback.
- **Branch and starting revision:** `EDA` at `d6f1086` (preserving existing dirty `AGENTS.md` and local caches).
- **Owner:** MMQA benchmark workflow contributor.
- **Files affected:**
  - Config and notebook: [configs/l4_extended.yaml](../../../configs/l4_extended.yaml), [notebooks/04_zeroshot_L4_extended.ipynb](../../../notebooks/04_zeroshot_L4_extended.ipynb).
  - Core runner and loader: [src/worker_env.py](../../../src/worker_env.py), [src/model_loader.py](../../../src/model_loader.py), [src/benchmark.py](../../../src/benchmark.py).
  - Tests: [tests/test_l4_extended.py](../../../tests/test_l4_extended.py), [tests/test_phase1.py](../../../tests/test_phase1.py).
  - Docs: [README.md](../../../README.md), [docs/ARCHITECTURE.md](../../ARCHITECTURE.md), [docs/STATUS.md](../../STATUS.md), this active plan.
- **Run scope:** Local implementation and verification, with Colab L4 inference and public submission tracked as later milestones.

## Inputs and constraints

- **Controlling protocol and decisions:** [Benchmark runbook](../../../README.md#4-phase-1-zero-shot-benchmarking) and [DECISIONS](../../DECISIONS.md).
- **Shared benchmark invariants:** Pinned dataset `QCRI/MMCQA-SemEval27` at `41c0b5b285778c1bbefceb14bacae683fcacfe9b`, pinned organizer checker/scorer at `7ec66a47acb82195a288525560c4acb26cb8b7ba`, seed `42`, `MAX_PIXELS = 512 * 28 * 28` RGB EXIF-transposed single-image loading (never batching multiple images), greedy decoding with `max_new_tokens = 64`, suffix-only decoding.
- **Historical prompt parity:** Verified unchanged `PROMPT` in [src/data_loader.py](../../../src/data_loader.py) (`"Answer the question about the image in one or two sentences, in English. Give only the answer."`) and byte-identical `f"{question}\n{instruction}"` across all seven historical recording commits (`2812bb8`, `4aa30ac`, `24b85de`, `021010e`, `bc63170`, `2491cc4`, `109f176`). Historical `Qwen2.5-Omni-3B` additionally prepends its native `OMNI_SYSTEM` system prompt (`family == "omni"`); the new L4 extended models do not inject a system persona.
- **Pinned Hugging Face model revisions:**
  1. `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) — `bf16`, `family: gemma` (existing nonthinking branch, `enable_thinking=False`).
  2. `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`) — `nf4` with `bf16` compute, `family: ministral` (`PixtralProcessor`, `[IMG]` token, explicit empty string system role `{"role": "system", "content": ""}` suppressing the dynamic default system prompt in the official Jinja template).
  3. `microsoft/Phi-4-multimodal-instruct` (`93f923e1a7727d1c4f446756212d9d3e8fcc5d81`) — `bf16`, `family: phi4mm`, isolated `phi4mm` worker environment (`transformers==4.48.2`, `accelerate==1.3.0`, `peft==0.13.2`, `backoff==2.2.1`, `scipy==1.15.1`, `einops==0.8.0`, `soundfile==0.13.1`, `huggingface-hub==0.28.1`, `tokenizers==0.21.1` over Colab's CUDA `torch`/`torchvision` via `--system-site-packages`), `trust_remote_code=True`, `torch_dtype=torch.bfloat16`, eager attention (`attn_implementation="eager"`) to avoid `flash-attn`, vision LoRA adapter verification, `<|user|><|image_1|>{question}\n{instruction}<|end|><|assistant|>`, `input_image_embeds` + integer `input_mode == 1` checks.
  4. Explicit-only fallback: `mistralai/Ministral-3-3B-Instruct-2512-BF16` (`ef287ce8b4b5f858eaf679e9d6402265beb8624f`) — `bf16`, `explicit_only: true`, selectable only via explicit `MODELS`, distinct run/export identity, never silently substituted.
- **Cold Colab source provenance:** `04_zeroshot_L4_extended.ipynb` uses `02_zeroshot_L4.ipynb`'s `git clone --depth 1` bootstrap with `REPO_BRANCH = "EDA"` (so a clean Colab clones `EDA`, requiring branches to include the extended L4 feature), validates the checkout path and `configs/l4_extended.yaml`, prints the commit revision, and removes upload mode and manual source/archive/ref parameters.
- **Hardware constraint:** Local workstation has an RTX 3050 6 GB GPU (no local L4). CUDA loading and inference smoke must be executed on Colab L4.

## Steps and exit checks

| Step | Action | Acceptance / exit check | Status |
| --- | --- | --- | --- |
| 1. Profile and isolated worker module | Add `configs/l4_extended.yaml` and `src/worker_env.py` with pinned revisions and worker package provenance. | Local tests cover model order, fallback selection, and stable run identities. | **Tested locally** |
| 2. Loader and runner extensions | Use the fixed user prompt in each checkpoint's native template and require full answer coverage for the extended profile. | Real processors accept one Dev image and the fixed prompt. Mocked tests cover decoding, resume, smoke gating, and 1,000-ID export. | **Tested locally** |
| 3. Colab notebook | Use the L4 notebook's `git clone --depth 1` bootstrap with `REPO_BRANCH = "EDA"`, shared runner, and a separate Phi worker. | Notebook schema and code parse, matching `02_zeroshot_L4.ipynb`'s clone/setup/run pattern with `worker_pythons`. | Updated (pending pytest) |
| 4. Local regression suite | Run `tests/test_phase1.py` and `tests/test_l4_extended.py` in the Python 3.11 Conda environment. | All 17 Phase 1 and extended L4 tests pass. | **Tested locally** |
| 5. Colab L4 `smoke` run | Run `04_zeroshot_L4_extended.ipynb` with `STAGE = "smoke"` on a Colab L4 GPU for Gemma 4 E4B, Ministral 3 8B NF4, and Phi-4-multimodal BF16. | All three complete 20/20 Dev smoke with non-empty answers, verified VRAM/attention/adapter telemetry in `gpu.json`, and official Dev smoke scores. | Pending (requires Colab L4) |
| 6. Colab L4 `devtest` export | After matching-protocol `smoke` passes, run `STAGE = "devtest"` on Colab L4 for verified models. | Official 1,000-ID checker passes, validated prediction JSONs download and persist to Drive with no public Devtest scores saved. | **Recorded and Parquet-verified at `6f8a8b2` (smoke/telemetry unverified)** |

## Execution notes

- **2026-12-04:** Local verification passed 17 Phase 1 and extended L4 tests using a short `--basetemp` path on Windows. On the same real Dev image, Gemma and both Ministral processors passed with Transformers 5.14.1, and Phi passed with Transformers 4.48.2. The Phi processor emitted `input_mode=1` and nonempty `input_image_embeds`. The model skeleton initialized with eager attention, and the published checkpoint index contained all 256 vision LoRA keys it expected.
- **2026-12-07 (at `6f8a8b2`):** Public Devtest scores and prediction files for the three default L4 extended models were recorded in [zeroshot_results.csv](../../../results/zeroshot_results.csv), [leaderboard.csv](../../../results/leaderboard.csv), and [predictions/](../../../results/predictions/): `Ministral-3-8B-Instruct-2512-BF16` (`0.810673`, NF4), `gemma-4-E4B-it` (`0.803794`, BF16), and `Phi-4-multimodal-instruct` (`0.691135`, BF16). Maintainer validation passed for all ten recorded Devtest prediction files against the local devtest Parquet (exact 1,000 unique IDs, nonempty answers tagged `en`, and all six numeric metrics matching between `zeroshot_results.csv` and `leaderboard.csv`). Colab L4 smoke logs, run/code/scorer provenance fields, and GPU timing/VRAM telemetry remain unrecorded in the repository.
- **Next unchecked step:** Record or verify Colab L4 smoke logs, run/scorer provenance, and GPU timing/VRAM telemetry before closing this plan.

## Closure

*In progress.* Public Devtest scores and prediction JSONs are recorded and Parquet-verified at `6f8a8b2`. Colab smoke evidence, run/scorer provenance, and GPU telemetry remain open before moving this plan to [completed](../completed/).
