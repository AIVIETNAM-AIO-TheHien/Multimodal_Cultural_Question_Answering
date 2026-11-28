"""One process per model, with a durable prediction journal."""
import argparse
import gc
import json
import time
import traceback
from pathlib import Path

from .artifacts import append_record, atomic_json, load_journal
from .data_loader import MAX_NEW_TOKENS, PROMPT, SEED, load_image


def infer(request: dict):
    import torch
    from transformers import set_seed

    from .model_loader import generate, load_model

    directory = Path(request["directory"])
    journal = directory / "predictions.jsonl"
    telemetry = directory / "gpu.json"
    rows = request["samples"]
    known = load_journal(journal, set(request["valid_ids"]))
    remaining = [row for row in rows if row["id"] not in known]
    completed = len(rows) - len(remaining)
    model_id = request["spec"]["id"]
    if not remaining:
        return

    start = time.perf_counter()
    evidence = json.loads(telemetry.read_text(encoding="utf-8")) if telemetry.exists() else {}
    model = processor = None
    phase = "load"
    active_id = None
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("One CUDA GPU must be visible to the model worker")
        set_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        print(f"{model_id}: loading model ({completed}/{len(rows)} already saved)", flush=True)
        model, processor, loaded = load_model(request["spec"])
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
        evidence.update(loaded)
        evidence["load_seconds"] = max(load_seconds, evidence.get("load_seconds", 0))
        print(f"{model_id}: loaded in {load_seconds:.1f}s, generating answers", flush=True)
        phase = "inference"
        latency_total = sum(record["latency_ms"] for record in known.values())
        with journal.open("a", encoding="utf-8", newline="\n") as stream, torch.inference_mode():
            for index, row in enumerate(remaining, 1):
                if request["deadline"] is not None:
                    average = latency_total / (len(known) * 1000) if known else 0
                    if time.time() + average >= request["deadline"]:
                        evidence.update(status="budget_deferred", stopped_id=row["id"])
                        break
                active_id = row["id"]
                image = load_image(Path(request["media"]) / row["image"])
                torch.cuda.synchronize()
                began = time.perf_counter()
                answer = generate(model, processor, request["spec"], image, row["question"],
                                  PROMPT, MAX_NEW_TOKENS)
                torch.cuda.synchronize()
                record = {"id": active_id, "answer": answer,
                          "latency_ms": (time.perf_counter() - began) * 1000}
                append_record(stream, record)
                known[active_id] = record
                latency_total += record["latency_ms"]
                if index == 1 or index % 20 == 0 or index == len(remaining):
                    print(f"{model_id}: {completed + index}/{len(rows)} saved (+{index} this run)",
                          flush=True)
            else:
                evidence.update(status="complete", stopped_id=None)
    except torch.cuda.OutOfMemoryError as exc:
        evidence.update(status="oom", stopped_id=active_id, error=f"{phase}: {exc}")
        traceback.print_exc()
    except Exception as exc:
        evidence.update(status="failed", stopped_id=active_id, error=f"{phase}: {exc}")
        traceback.print_exc()
    finally:
        if torch.cuda.is_available():
            for label, peak in (("peak_allocated_gib", torch.cuda.max_memory_allocated),
                                ("peak_reserved_gib", torch.cuda.max_memory_reserved)):
                evidence[label] = max(peak() / 2**30, evidence.get(label, 0))
        evidence["worker_seconds"] = evidence.get("worker_seconds", 0) + time.perf_counter() - start
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        atomic_json(telemetry, evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    options = parser.parse_args()
    infer(json.loads(options.request.read_text(encoding="utf-8")))
