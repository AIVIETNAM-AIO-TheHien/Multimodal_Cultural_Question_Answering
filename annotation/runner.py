"""Run the two-pass annotation protocol with a local client."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from annotation.store import (
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST_DIR,
    AnnotationStoreError,
    DatasetRepository,
    canonical_json,
    get_pass_a_codebook_sections,
    get_pass_b_codebook_sections,
    load_frozen_manifests,
    load_protocol_snapshot,
    sha256_bytes,
    strict_loads,
    validate_payload,
)

MODELS = ("XiaomiMiMo/MiMo-V2.6-Flash", "Qwen/Qwen3.5-397B-A17B")
DEMO_ITEMS = (("train", "demo-train"), ("dev", "demo-dev"))


@dataclass(frozen=True)
class RunPlan:
    mode: str
    models: tuple[str, ...]
    items: tuple[tuple[str, str], ...]
    source: str

    def __post_init__(self):
        allowed_splits = {"dev"}
        if self.mode == "audit":
            if self.models != MODELS:
                raise ValueError("Audit requires both candidate models.")
            allowed_splits.add("train")
        elif self.mode != "bulk" or len(self.models) != 1 or self.models[0] not in MODELS:
            raise ValueError("Bulk requires exactly one explicit candidate model.")
        ids = set()
        for split, sample_id in self.items:
            if split not in allowed_splits:
                raise ValueError(f"Split {split!r} is outside {self.mode} scope.")
            if (
                not isinstance(sample_id, str)
                or not sample_id
                or sample_id != sample_id.strip()
                or sample_id in ids
            ):
                raise ValueError("Expected unique, nonblank sample IDs.")
            ids.add(sample_id)
        if not ids:
            raise ValueError("Annotation queue is empty.")

    def describe(self):
        return {
            "mode": self.mode,
            "models": list(self.models),
            "source": self.source,
            "items": [{"split": split, "sample_id": sample_id} for split, sample_id in self.items],
        }


def _publish_json(path, value):
    """Publish a complete file within the locked run directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write((canonical_json(value) + "\n").encode("utf-8"))
            temp.flush()
            os.fsync(temp.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@contextmanager
def _lock_run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Cannot lock run directory {output_dir}: {exc}") from exc
        yield


def _read_json(path):
    return strict_loads(path.read_text(encoding="utf-8"))


def _validate_record(pass_name, sample_id, record, schemas):
    if not isinstance(record, dict) or record.get("sample_id") != sample_id:
        raise ValueError("Expected a JSON object with the trusted sample_id.")
    issues = validate_payload(pass_name, record, schemas)
    if issues:
        raise ValueError(" | ".join(issues))


def _decode_record(content, sample_id):
    record = strict_loads(content)
    if not isinstance(record, dict):
        raise ValueError("Expected model output to be a JSON object.")
    record["sample_id"] = sample_id
    return record


def _assemble_record(content, pass_name, sample_id, schemas):
    record = _decode_record(content, sample_id)
    _validate_record(pass_name, sample_id, record, schemas)
    return record


def run_annotations(plan, dataset, client, output_dir):
    """Validate and persist each pass, with the stored Pass A gating reference access."""
    with _lock_run(output_dir):
        return _run_annotations(plan, dataset, client, output_dir)


def _run_annotations(plan, dataset, client, output_dir):
    protocol = load_protocol_snapshot()
    context = {
        "a": get_pass_a_codebook_sections(protocol.codebook_markdown),
        "b": get_pass_b_codebook_sections(protocol.codebook_markdown),
    }
    run_path = output_dir / "run.json"
    run_info = {**plan.describe(), "protocol_fingerprint": protocol.protocol_fingerprint}
    if not run_path.exists():
        _publish_json(run_path, run_info)
    if _read_json(run_path) != run_info:
        raise ValueError(f"{run_path} belongs to a different run. Use a fresh output directory.")

    counts = dict(completed=0, skipped=0, failed=0, requests=0)
    for model in plan.models:
        for split, sample_id in plan.items:
            sample_path = output_dir / model / split / sha256_bytes(sample_id.encode("utf-8"))
            requested = False
            for name in ("a", "b"):
                path = sample_path / f"pass_{name}.json"
                try:
                    if path.exists():
                        _validate_record(name, sample_id, _read_json(path), protocol.schemas)
                        continue
                    if name == "a":
                        row = dataset.load_pass_a_input(sample_id, split)
                    else:
                        # A is valid and on disk, including when resuming a partial pair.
                        row = dataset._load_reference_input(sample_id, split)
                    sample = {"image": row["image_path"].read_bytes(), "question": row["question"]}
                    if name == "b":
                        sample["reference_answer"] = row["reference_answer"]
                    requested = True
                    counts["requests"] += 1
                    content = client.complete(
                        model=model,
                        pass_name=name,
                        prompt=protocol.prompts[name],
                        codebook=context[name],
                        taxonomy=protocol.taxonomy,
                        schema=protocol.schemas[name],
                        sample=sample,
                    )
                    record = _assemble_record(content, name, sample_id, protocol.schemas)
                    _publish_json(path, record)
                except (AnnotationStoreError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    counts["failed"] += 1
                    print(f"{model} {split}/{sample_id} Pass {name.upper()}: {exc}", file=sys.stderr)
                    break
            else:
                counts["completed" if requested else "skipped"] += 1
    return counts


class FakeClient:
    """Return deterministic, synthetic JSON for the two demo fixtures."""

    def complete(self, *, pass_name, sample, **_context):
        if pass_name == "a":
            fields = {
                "domain": "food_beverage",
                "subcategory": "dish_beverage",
                "intent_primary": "identification",
                "intent_secondary": None,
                "compound": False,
                "skills": ["visual_perception"],
                "evidence": ["direct_visual"],
                "evidence_notes": "Synthetic fixture response.",
                "country": {"name": None, "attributed_to": None, "source": "none", "basis": None},
                "image_attributes": {"type": "document_or_graphic", "subject_count": 1, "flags": []},
            }
        else:
            fields = {
                "answer_type": "attribute",
                "required_claims": [{
                    "claim": sample["reference_answer"],
                    "evidence": ["direct_visual"],
                    "support": "grounded",
                    "notes": "Synthetic fixture response.",
                }],
                "extra_reference_details": [],
                "answerability": "answerable",
                "reference_uncertainty": "none_observed",
                "disagreement_notes": None,
            }
        return canonical_json({"taxonomy_version": "0.2", "pass": pass_name.upper(), **fields})


def _demo_dataset(data_dir, items):
    (data_dir / "images").mkdir()
    (data_dir / "rows").mkdir()
    for split, sample_id in items:
        image = f"images/{sample_id}.png"
        color = "orange" if split == "train" else "purple"
        Image.new("RGB", (24, 24), color).save(data_dir / image)
        table = pa.table({
            "id": [sample_id],
            "image": [image],
            "question": [f"What color is the {split} fixture?"],
            "answer": [f"The {split} fixture is {color}."],
        })
        pq.write_table(table, data_dir / "rows" / f"qa_mena_{split}_en.parquet")
    return DatasetRepository(data_dir)


def _build_plan(args):
    if args.demo:
        items = DEMO_ITEMS if args.mode == "audit" else DEMO_ITEMS[1:]
        return RunPlan(args.mode, args.models, items, "synthetic-v1")
    if args.mode == "audit":
        manifest = load_frozen_manifests(DEFAULT_MANIFEST_DIR, data_dir=DEFAULT_DATA_DIR)
        items = tuple((item.split, item.sample_id) for item in manifest.by_batch["audit"])
        return RunPlan("audit", args.models, items, manifest.manifest_fingerprint)
    path = DEFAULT_DATA_DIR / "rows" / "qa_mena_dev_en.parquet"
    ids = pq.read_table(path, columns=["id"]).column("id").to_pylist()
    if len(ids) != 1000:
        raise ValueError(f"Expected 1,000 labeled Dev IDs, found {len(ids)}.")
    return RunPlan("bulk", args.models, tuple(("dev", sample_id) for sample_id in ids), "labeled-dev")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=("audit", "bulk"))
    parser.add_argument("--split", choices=("dev",), help="Required for bulk.")
    parser.add_argument("--model", action="append", choices=MODELS, help="Exactly one for bulk.")
    parser.add_argument("--demo", action="store_true", help="Use only the built-in synthetic fixtures.")
    parser.add_argument("--dry-run", action="store_true", help="List IDs and models without annotating.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "audit":
        if args.model or args.split:
            parser.error("Audit uses both models and its fixed splits.")
        args.models = MODELS
    else:
        if args.split != "dev" or len(args.model or []) != 1:
            parser.error("Bulk requires --split dev and exactly one --model.")
        args.models = tuple(args.model)
    if not args.demo and not args.dry_run:
        parser.error("The offline CLI executes only synthetic demos. Use --dry-run to inspect dataset IDs.")

    try:
        plan = _build_plan(args)
        if args.dry_run:
            print(json.dumps({**plan.describe(), "dry_run": True, "requests": 0}))
            return 0
        with TemporaryDirectory(prefix="mmqa-runner-") as tmp:
            dataset = _demo_dataset(Path(tmp), plan.items)
            counts = run_annotations(plan, dataset, FakeClient(), args.output_dir / "synthetic" / plan.mode)
        print(json.dumps({"mode": plan.mode, "source": plan.source, **counts}))
        return int(counts["failed"] > 0)
    except (AnnotationStoreError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
