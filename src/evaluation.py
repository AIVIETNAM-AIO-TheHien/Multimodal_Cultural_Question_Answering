"""Run the organizer's format checker and its pinned, isolated scorer."""
import json
import os
import subprocess
import sys
from pathlib import Path

from .artifacts import METRICS, atomic_write

OFFICIAL_URL = "https://github.com/mmcultureqa-semeval27/mmcultureqa.git"
OFFICIAL_REVISION = "7ec66a47acb82195a288525560c4acb26cb8b7ba"


def official_checkout(path: Path) -> Path:
    if not path.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        OFFICIAL_URL, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach",
                        OFFICIAL_REVISION], check=True)
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision != OFFICIAL_REVISION:
        raise ValueError(f"{path} must be checked out at {OFFICIAL_REVISION}")
    clean = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain",
                                     "--", "scorer", "format_checker", "requirements.txt"], text=True)
    if clean.strip():
        raise ValueError(f"Official checker/scorer checkout is modified: {path}")
    return path


def setup_scorer(official: Path, environment: Path):
    executable = environment / "bin/python"
    stamp = environment / ".mmcqa-scorer"
    if executable.exists() and stamp.exists() and stamp.read_text() == OFFICIAL_REVISION:
        return executable
    subprocess.run(["uv", "venv", "--allow-existing", "--python", "3.11", str(environment)],
                   check=True)
    # Newer wheels require NumPy 2; keep the organizer's NumPy <2 environment importable.
    constraints = environment / "constraints.txt"
    atomic_write(constraints, "pyarrow==23.0.1\npandas==2.2.3\n")
    subprocess.run(["uv", "pip", "install", "--python", str(executable),
                    "--index-strategy", "unsafe-best-match", "--torch-backend", "cpu",
                    "-r", str(official / "requirements.txt"), "-c", str(constraints)], check=True)
    atomic_write(stamp, OFFICIAL_REVISION)
    return executable


def check_submission(official: Path, parquet: Path, prediction: Path):
    subprocess.run([sys.executable, str(official / "format_checker/check_format.py"),
                    "--pred", str(prediction), "--lang", "en", "--ids", str(parquet)], check=True)


def score_dev(official: Path, python: Path, parquet: Path, ids: list[str],
              prediction: Path, output: Path, stage: str):
    import pyarrow.parquet as pq

    wanted = set(ids)
    # The CLI penalizes unanswered gold rows. Materialize the same subset as inference.
    table = pq.read_table(parquet, columns=["id", "answer"])
    gold = [row for row in table.to_pylist() if row["id"] in wanted]
    if len(gold) != len(ids) or {row["id"] for row in gold} != wanted:
        raise ValueError("Gold and inference IDs do not match")
    gold_path = output.with_name(f"gold_{stage}_en.jsonl")
    atomic_write(gold_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in gold))
    # Colab's inline backend belongs to the notebook kernel, not the scorer venv.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg"}
    env.pop("MMCQA_MODEL_DIR", None)
    completed = subprocess.run(
        [str(python), str(official / "scorer/score.py"), "--gold", str(gold_path),
         "--pred", str(prediction), "--lang", "en", "--phase", stage, "--out", str(output)],
        check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
        encoding="utf-8", errors="replace")
    atomic_write(output.with_suffix(".log"), completed.stdout)
    print(completed.stdout)
    completed.check_returncode()
    if "using 'intl'" in completed.stdout:
        raise RuntimeError("Official scorer fell back from flores200; see the scorer log")
    result = json.loads(output.read_text(encoding="utf-8"))
    try:
        values = next(block["en"] for block in result["result"] if "en" in block)
        return {name: values[label] for label, name in METRICS.items()}
    except (KeyError, StopIteration) as exc:
        raise ValueError(f"Official scorer output is missing expected English metrics: {output}") from exc
