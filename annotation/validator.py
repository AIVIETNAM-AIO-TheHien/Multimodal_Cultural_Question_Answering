"""Generate and validate the local MMCultureQA annotation schemas."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError


TAXONOMY_DIR = Path(__file__).resolve().parent / "taxonomy"
SCHEMA_PATHS = {
    name: TAXONOMY_DIR / f"pass_{name}_schema.json"
    for name in ("a", "b")
}
NONBLANK = {"type": "string", "pattern": r"\S"}
NULL = {"type": "null"}


def _strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number {raw!r}")
    return value


def _load_json(text):
    return json.loads(
        text, object_pairs_hook=_strict_pairs,
        parse_constant=_finite_float, parse_float=_finite_float,
    )


def load_taxonomy():
    return _load_json((TAXONOMY_DIR / "taxonomy_v0.2.json").read_text(encoding="utf-8-sig"))


def _object(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _distinct(items, min_items=0):
    return {"type": "array", "items": items, "uniqueItems": True, "minItems": min_items}


def _when(condition, requirements):
    return {"if": {"properties": condition}, "then": {"properties": requirements}}


def build_schemas(taxonomy):
    """Build self-contained schemas with label enumerations from the registry."""
    axes = taxonomy["axes"]
    domains = axes["domains"]

    def labels(axis):
        return {"enum": list(axes[axis])}

    evidence = _distinct(labels("evidence"), min_items=1)
    intent = labels("intents")
    country_values = {
        key: {"anyOf": [NONBLANK, NULL]} for key in ("name", "attributed_to", "basis")
    }
    country = _object({**country_values, "source": labels("country_sources")})
    country["if"] = {"properties": {"source": {"const": "none"}}}
    country["then"] = {"properties": dict.fromkeys(country_values, NULL)}
    country["else"] = {"properties": dict.fromkeys(country_values, NONBLANK)}

    def record(pass_name, properties):
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": f"MMCultureQA annotation Pass {pass_name}",
            **_object({
                "sample_id": NONBLANK,
                "taxonomy_version": {"const": taxonomy["version"]},
                "pass": {"const": pass_name},
                **properties,
            }),
        }

    pass_a = record("A", {
        "domain": labels("domains"),
        "subcategory": {"type": "string"},
        "intent_primary": intent,
        "intent_secondary": {"anyOf": [intent, NULL]},
        "compound": {"type": "boolean"},
        "skills": _distinct(labels("skills")),
        "evidence": evidence,
        "evidence_notes": NONBLANK,
        "country": country,
        "image_attributes": _object({
            "type": labels("image_types"),
            "subject_count": {"anyOf": [{"type": "integer", "minimum": 0}, NULL]},
            "flags": _distinct(labels("image_flags")),
        }),
    })
    pass_a["allOf"] = [
        _when({"domain": {"const": code}}, {"subcategory": {"enum": list(domain["subcategories"])}})
        for code, domain in domains.items()
    ] + [
        _when({"compound": {"const": False}}, {"intent_secondary": NULL})
    ] + [
        _when({"intent_primary": {"const": code}}, {"intent_secondary": {"not": {"const": code}}})
        for code in axes["intents"]
    ]

    pass_b = record("B", {
        "answer_type": labels("answer_types"),
        "required_claims": {
            "type": "array",
            "items": _object({
                "claim": NONBLANK,
                "evidence": evidence,
                "support": labels("support"),
                "notes": NONBLANK,
            }),
        },
        "extra_reference_details": _distinct(NONBLANK),
        "answerability": labels("answerability"),
        "reference_uncertainty": labels("reference_uncertainty"),
        "disagreement_notes": {"anyOf": [NONBLANK, NULL]},
    })
    pass_b.update({
        "if": {"properties": {"reference_uncertainty": {"const": "missing_or_unusable"}}},
        "then": {"properties": {"answer_type": {"const": "unknown"}}},
        "else": {"properties": {"required_claims": {"minItems": 1}}},
    })
    return {"a": pass_a, "b": pass_b}


def prepare_input(pass_name, row):
    """Project sample fields, reading the reference only in Pass B."""
    name = pass_name.lower()
    if name not in SCHEMA_PATHS:
        raise ValueError("Pass must be 'a' or 'b'")
    payload = {key: row.get(key) for key in ("image", "question")}
    for key, value in payload.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Input {key!r} must be a nonblank string")
    if name == "b":
        answer = row["answer"]
        if answer is not None and not isinstance(answer, str):
            raise ValueError("Input 'answer' must be a string or null")
        payload["reference_answer"] = "" if answer is None else answer
    return payload


def _schema_files(write=False):
    for name, schema in build_schemas(load_taxonomy()).items():
        path = SCHEMA_PATHS[name]
        Draft202012Validator.check_schema(schema)
        if write:
            path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8", newline="\n")
            continue
        if _load_json(path.read_text(encoding="utf-8-sig")) != schema:
            raise ValueError(f"{path.name} differs from the generated schema. Run --write-schemas.")
    print("Pass A and Pass B schemas written." if write else "Pass A and Pass B schemas match the taxonomy.")


def _check_record(validator, path, line, text):
    try:
        record = _load_json(text)
    except json.JSONDecodeError as exc:
        print(f"{path}:{line + exc.lineno - 1}: $: {exc.msg} (column {exc.colno})", file=sys.stderr)
        return False
    except ValueError as exc:
        print(f"{path}:{line}: $: {exc}", file=sys.stderr)
        return False
    issues = list(validator.iter_errors(record))
    for issue in issues:
        print(f"{path}:{line}: {issue.json_path}: {issue.message}", file=sys.stderr)
    return not issues


def _validate_file(name, path):
    if path.suffix.lower() not in {".json", ".jsonl"}:
        raise ValueError("Expected a .json or .jsonl annotation file")
    schema = _load_json(SCHEMA_PATHS[name].read_text(encoding="utf-8-sig"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    valid = total = 0
    with path.open(encoding="utf-8-sig") as stream:
        records = enumerate(stream, 1) if path.suffix.lower() == ".jsonl" else [(1, stream.read())]
        for line, text in records:
            if text.strip():
                total += 1
                valid += _check_record(validator, path, line, text)
    if not total:
        print(f"{path}:1: $: No annotation records", file=sys.stderr)
    print(f"Pass {name.upper()}: {valid}/{total} records valid")
    return 0 if total and valid == total else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pass", dest="pass_name", choices=tuple(SCHEMA_PATHS))
    mode.add_argument("--write-schemas", action="store_true")
    mode.add_argument("--check-schemas", action="store_true")
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args(argv)
    if bool(args.pass_name) != bool(args.path):
        parser.error("Provide a file path only with --pass.")
    try:
        if args.pass_name:
            return _validate_file(args.pass_name, args.path)
        _schema_files(write=args.write_schemas)
        return 0
    except (OSError, ValueError, KeyError, SchemaError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
