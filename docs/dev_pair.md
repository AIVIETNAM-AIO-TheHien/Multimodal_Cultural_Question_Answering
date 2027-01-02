# Dev Pair on L4 · Qwen3-VL 8B versus 4B

**Live execution requires approval.** The [experiment plan](plans/active/2027-01-02-qwen3vl-8b-4b.md) records the pins, input checks and evidence. Run the two models sequentially. A is the 4B control and B is the 8B primary model. A positive paired delta favors 8B. Never import checkpoints from an earlier pair, including those for the control.

This runbook documents the offline-tested **Dev-only** paired evaluation pipeline for comparing the two fixed L4 models (`Qwen/Qwen3-VL-4B-Instruct` and `Qwen/Qwen3-VL-8B-Instruct`) on the 1,000-item English MENA Dev split, followed by separate CPU per-ID BERTScore F1 scoring and strict ID-level paired analysis against Neon `dev1000.jsonl`.

## 1. Fixed Pins, Scope, and Boundaries

- **Split scope**: **Dev only** (`dev`). `devtest` and `train` are rejected everywhere.
- **Stage workflow**: **ONLY `smoke` (20) -> automatic `full-dev` (1,000)** per fixed model. There is **no 200-item screening stage**.
  - Both stages share the exact same ordered Dev ID list (baseline `sorted(rows, key=lambda r: r["id"])` shuffled with `random.Random(42)`) and the same per-model manifest hash.
  - If `smoke` (20/20) fails (any worker error, OOM, incomplete count, duplicate/drift, or empty answer), the runner **stops before `full-dev`**.
  - When `smoke` succeeds, `full-dev` launches automatically in a fresh isolated model process, **reuses the 20 successful smoke checkpoints**, and performs **only 980 new calls**.
- **Pinned models** (`configs/dev_pair_l4.yaml`, cross-verified at runtime against `configs/t4.yaml`):
  - `Qwen/Qwen3-VL-4B-Instruct` (from `configs/t4.yaml`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, `family: qwen`, `L4 BF16 NF4`, `max_new_tokens: 128`, `seed: 42`, greedy)
  - `Qwen/Qwen3-VL-8B-Instruct` (from `configs/t4.yaml`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, `family: qwen`, `L4 BF16 NF4`, `max_new_tokens: 128`, `seed: 42`, greedy)
- **Exact baseline reuse**: Inference imports and calls `src.data_loader.PROMPT` (pinned SHA-256 `20f0848494c73dfed871c89aff360da94d1d60136824254b51065281e8354c0e`), `src.data_loader.load_image`, `src.model_loader.load_model`, and `src.model_loader.generate` directly without altering any baseline files.
- **Input-only projection (no leakage)**: The worker request receives strictly `{"id", "image", "question"}` per sample—never reference answers, labels, or the other model's predictions.
- **Verified Dev Parquet pins**:
  - Repo layout: `data/mmcqa/rows/qa_mena_dev_en.parquet` + `data/mmcqa/images/`
  - Colab layout: `<data_root>/qa/mena/dev_en.parquet` + `<data_root>/images/`
  - Exact file SHA-256: `767f7e732d9174e236fd8f978db8033615b92c8326ec5c05d7c42c212ea00f43`
  - Exact 1,000 string IDs SHA-256 (concatenating each ID + `\n` in parquet order): `29c173f540fb770d5d085411651333c0000bd5a1325ee08abc78364233d2d92a`
- **Pinned official scorer**:
  - `src.evaluation.OFFICIAL_REVISION`: `7ec66a47acb82195a288525560c4acb26cb8b7ba`
  - `backbone.HUB_MODEL`: `jhu-clsp/mmBERT-base`
  - `backbone.HUB_REVISION`: `c5955035435e2bf121cde7f3c8863ef52ff35d82`
- **Neon `dev1000.jsonl` contract**:
  - `split == "dev"`, `model == "gemini-4-neon-high"`, `protocol_fingerprint == "106c3938f38712aaf79fffa2ca683321bf4c04c10776bf9dfffe761702ae150c"`
  - `provenance` JSON object, `pass_a` & `pass_b` with matching `sample_id` validated via `annotation.store.validate_payload`
  - `pass_a_sha256` and `pass_b_sha256` matching SHA-256 of the raw Windows-saved record file bytes: `json.dumps(payload, ensure_ascii=False, indent=2)` with CRLF line endings, no trailing newline, preserving key insertion order.

---

## 2. Verify the local Colab release

From the repository root, reproduce the input lock without running a model. Compare the digests against the [dated plan](plans/active/2027-01-02-qwen3vl-8b-4b.md).

```powershell
python -m src.dev_pair_runner generate-manifest --data-root data/mmcqa --output results/dev_pair/qwen3vl_8b_4b/check-manifest.json
```

Check the original ZIP before uploading. Notebook 06 pins its exact bytes. Repacking changes timestamps and produces a different hash. Keep any future rebuild in a separate directory and review it before updating the notebook pin.

```powershell
Get-FileHash results/dev_pair/qwen3vl_8b_4b/mmqa_dev_pair_8b_4b.zip -Algorithm SHA256
```

After approval, select an L4 runtime in [notebook 06](../notebooks/06_dev_pair_L4.ipynb). Use only `results/dev_pair/qwen3vl_8b_4b/mmqa_dev_pair_8b_4b.zip`. Upload it when prompted or place it in `MyDrive/MMCultureQA_DevPair/`. Allow Drive access for durable outputs. Copy the contents of `MyDrive/MMCultureQA_DevPair/L4_128_8B_4B/` to `results/dev_pair/qwen3vl_8b_4b/run/` for local scoring and analysis. Keep the journal and stage telemetry together.

---

## 3. Run Paired Inference on Colab L4 (Explicit Opt-In)

1. In `notebooks/06_dev_pair_L4.ipynb`, check `ZIP_FILENAME` and keep `WORKFLOW_MODE = "smoke_then_full"`. The notebook only accepts a local bundle. Compare the printed source digest with the offline manifest.
2. Explicitly set `ALLOW_COLAB_LIVE_RUN = True` in Cell 1 (defaults to `False` to prevent accidental runs).
3. Run Cells 1–4. For each model, the notebook:
   - Installs pinned baseline dependencies from `requirements.txt`.
   - Prepares only the `dev` split and checks both exact Dev parquet SHA-256 hashes.
   - Enforces `manifest.json`, `config_sha256`, and `prompt_sha256` on Drive (refusing to resume across drifted settings).
   - Runs `smoke` (20) in an isolated subprocess, verifies the actual L4 and requires 20/20 nonempty answers. Any smoke error blocks automatic promotion for that run, even after a successful retry. Inspect the error journal before restarting. A blank smoke answer leaves that ID pending. The next attempt reuses successful checkpoints under the same lock.
   - Automatically launches `full-dev` (1,000) in a fresh isolated subprocess, reusing the 20 checkpoints and performing only 980 new calls.
   - Appends durable per-sample records (`predictions.jsonl`) with CUDA-synchronized latency and peak allocated/reserved VRAM. Inspect failures in `errors.jsonl` and stage totals in `telemetry_*.json`. The two stages share a model cache within the same run.
   - Atomically exports `predictions/prediction_<slug>_dev_full-dev_L4_128.json` and `.manifest.json`.

Direct CLI equivalent (only on an L4 machine with explicit opt-in):

```powershell
python -m src.dev_pair_runner run `
  --data-root data/mmcqa `
  --output-dir results/dev_pair/qwen3vl_8b_4b/run `
  --config configs/dev_pair_l4.yaml `
  --mode smoke_then_full `
  --allow-live-run
```

---

## 4. Separate CPU Per-ID BERTScore F1 Scoring

The optional CPU scoring cell requires `RUN_SEPARATE_CPU_SCORING = True`. Keep it disabled for inference only. Run scoring after both prediction exports and before reading Neon labels.

Scoring runs **exclusively on CPU** (`CUDA_VISIBLE_DEVICES=""`) inside a **separate scorer Python environment** against a **clean organizer checkout pinned at `7ec66a47acb82195a288525560c4acb26cb8b7ba`**.

Prepare a clean pinned checkout and isolated scorer venv (e.g., via `src.evaluation.official_checkout` + `src.evaluation.setup_scorer`), then run once per model:

```powershell
python -m src.dev_pair_score score `
  --official <clean_pinned_official_dir> `
  --scorer-python <isolated_scorer_venv_python> `
  --parquet data/mmcqa/rows/qa_mena_dev_en.parquet `
  --pred results/dev_pair/qwen3vl_8b_4b/run/predictions/prediction_Qwen3-VL-4B-Instruct_dev_full-dev_L4_128.json `
  --prediction-manifest results/dev_pair/qwen3vl_8b_4b/run/predictions/prediction_Qwen3-VL-4B-Instruct_dev_full-dev_L4_128.manifest.json `
  --model-id Qwen/Qwen3-VL-4B-Instruct `
  --model-revision ebb281ec70b05090aa6165b016eac8ec08e71b17 `
  --stage full-dev `
  --out results/dev_pair/qwen3vl_8b_4b/run/scores/scores_Qwen3-VL-4B-Instruct_dev_full-dev_L4_128.json
```

Repeat for `Qwen/Qwen3-VL-8B-Instruct` (`revision: 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`).

Verify saved score provenance at any time:

```powershell
python -m src.dev_pair_score verify `
  --scores results/dev_pair/qwen3vl_8b_4b/run/scores/scores_Qwen3-VL-4B-Instruct_dev_full-dev_L4_128.json `
  --pred results/dev_pair/qwen3vl_8b_4b/run/predictions/prediction_Qwen3-VL-4B-Instruct_dev_full-dev_L4_128.json `
  --parquet-sha256 767f7e732d9174e236fd8f978db8033615b92c8326ec5c05d7c42c212ea00f43 `
  --model-id Qwen/Qwen3-VL-4B-Instruct
```

---

## 5. Strict Join, Paired Analysis, Plots, and Human Review Sheet

Once both per-ID score JSONs and Neon `../neon-dev-1120/dev1000.jsonl` exist, run the strict join with an **explicit user-supplied** `--weak-cutoff`. The 0.70 example illustrates routing to human review only. Agree on the cutoff before interpreting counts. Keep a separate copy of completed human reviews before regenerating reports.

```powershell
python -m src.dev_pair_analyze `
  --parquet data/mmcqa/rows/qa_mena_dev_en.parquet `
  --pred-a results/dev_pair/qwen3vl_8b_4b/run/predictions/prediction_Qwen3-VL-4B-Instruct_dev_full-dev_L4_128.json `
  --scores-a results/dev_pair/qwen3vl_8b_4b/run/scores/scores_Qwen3-VL-4B-Instruct_dev_full-dev_L4_128.json `
  --pred-b results/dev_pair/qwen3vl_8b_4b/run/predictions/prediction_Qwen3-VL-8B-Instruct_dev_full-dev_L4_128.json `
  --scores-b results/dev_pair/qwen3vl_8b_4b/run/scores/scores_Qwen3-VL-8B-Instruct_dev_full-dev_L4_128.json `
  --neon-jsonl ../neon-dev-1120/dev1000.jsonl `
  --weak-cutoff 0.70 `
  --output-dir results/dev_pair/qwen3vl_8b_4b/run/analysis
```

Outputs created under `--output-dir`:
- `summary.json`: overall paired statistics, provenance, weak-cutoff triage counts (`both_weak`, `only_a_weak`, `only_b_weak`, `one_weak`, `neither_weak`), unattributed/empty-list counts (no fabricated labels), and stratified metrics across `domain`, `subcategory`, `domain_subcategory`, `skills`, `answerability`, and all other Pass A/B labels.
- `joined_per_id.csv` & `joined_per_id.json`: strictly joined per-ID F1s, paired delta (`8B - 4B`), triage bucket, and Pass A/B labels (marked `machine_provisional=True`).
- `stratified_metrics.csv`: flat table of `n`, `mean_f1_a`, `mean_f1_b`, `mean_delta_f1`, and triage counts per axis/label.
- `plots/*.svg`: deterministic SVG plots (`paired_f1_scatter.svg`, `paired_delta_f1_hist.svg`, `domain_mean_f1.svg`, `answerability_mean_f1.svg`).
- `human_review_required_claims.csv` & `.json`: required-claims human review worksheet for `recognition`, `cultural_knowledge`, `missing`, `unsupported`, and `reasoning`. Machine-provisional `suspect_*` triage columns are strictly separated from blank `verified_*` columns reserved exclusively for human reviewers.

---

## 6. Offline Synthetic Verification Tests

Run the complete offline synthetic test suite (no GPU, no network, no model downloads, no raw dataset content in output):

```powershell
../.phase1-tools/conda-envs/mmcultureqa/python.exe -m pytest -q tests/test_dev_pair_pipeline.py tests/test_dev_pair_score_analyze.py
```
