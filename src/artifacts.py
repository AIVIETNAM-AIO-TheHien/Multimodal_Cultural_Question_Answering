"""Run journals, validated exports and the shared leaderboard."""
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

METRICS = {"BERTScore-F1": "bert_score_f1", "BERTScore-P": "bert_score_precision",
           "BERTScore-R": "bert_score_recall", "BLEU": "bleu", "ROUGE-L": "rouge_l",
           "Coverage": "coverage"}
FIELDS = (
    "rank", "run_id", "stage", "split", "status", "model_id", "model_revision",
    "gpu", "gpu_gib", "precision", "compute_dtype", "quantized_layers", "expert_dtypes",
    "sample_count", "completed", "scored_count", "coverage",
    "bert_score_f1", "bert_score_precision", "bert_score_recall", "bleu", "rouge_l",
    "avg_latency_ms", "p95_latency_ms", "peak_allocated_gib", "peak_reserved_gib",
    "worker_seconds", "dataset_revision", "protocol_id", "code_revision", "scorer_revision",
    "prediction_path", "score_path", "error",
)


def fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_write(path: Path, payload: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                            newline="", delete=False) as temporary:
        stage = Path(temporary.name)
        try:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary.close()
            stage.unlink(missing_ok=True)
            raise
    try:
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)


def atomic_json(path: Path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def load_journal(path: Path, valid_ids: set[str]) -> dict:
    if not path.exists():
        return {}
    result = {}
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                # A record is committed only when its final newline has been written.
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            line = json.loads(raw)
            if (not isinstance(line, dict) or line.get("id") not in valid_ids
                    or not isinstance(line.get("answer"), str)
                    or not isinstance(line.get("latency_ms"), (float, int))
                    or line["latency_ms"] < 0):
                raise ValueError(f"{path}: invalid record at byte {offset}")
            if line["id"] in result:
                raise ValueError(f"{path}: duplicate ID {line['id']}")
            result[line["id"]] = line
    return result


def append_record(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def submission_rows(ids: list[str], predictions: dict) -> list[dict]:
    if len(ids) != len(set(ids)) or set(ids) != set(predictions):
        raise ValueError("Prediction IDs must match the selected split exactly")
    return [{"id": key, "answer": predictions[key]["answer"], "lang": "en"} for key in ids]


def publish_submission(results: Path, name: str, run_id: str, rows: list[dict], validate):
    exports = results / "predictions"
    exports.mkdir(parents=True, exist_ok=True)
    path = exports / f"prediction_{name}.json"
    # Validate the bytes to be published, then use an atomic rename on the Drive mount.
    with FileLock(str(path) + ".lock", timeout=10):
        marker = path.with_suffix(".manifest.json")
        source = {"run_id": run_id, "sha256": fingerprint({"rows": rows})}
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != source:
            raise ValueError(f"{path} belongs to a different run. Choose a distinct export name.")
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != rows:
            raise ValueError(f"{path} already has different predictions. Choose a distinct export name.")
        staged = path.with_suffix(".pending.json")
        try:
            atomic_json(staged, rows)
            validate(staged)
            atomic_json(marker, source)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return path


def rebuild_leaderboard(results: Path):
    path = results / "leaderboard.csv"
    with FileLock(str(path) + ".lock", timeout=20):
        return _write_leaderboard(results, path)


def _write_leaderboard(results: Path, path: Path):
    from io import StringIO

    rows = [json.loads(item.read_text(encoding="utf-8"))
            for item in sorted(results.glob("runs/*/summary_*.json"))]
    rows.sort(key=lambda row: (
        row["stage"], row.get("protocol_id", ""),
        -row.get("bert_score_f1", -1), row["model_id"], row["run_id"],
    ))
    ranks = {}
    for row in rows:
        if row["stage"] == "full-dev" and row["status"] == "complete" and "bert_score_f1" in row:
            protocol = row["protocol_id"]
            ranks[protocol] = ranks.get(protocol, 0) + 1
            row["rank"] = ranks[protocol]
    csv_buffer = StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, csv_buffer.getvalue())
    return rows
